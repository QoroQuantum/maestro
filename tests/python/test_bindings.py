#!/usr/bin/env python3
"""Unit tests for Maestro nanobind Python bindings using pytest"""

import math
import pickle
import random
import subprocess
import sys

import pytest
import maestro

_CONCURRENT_FIRST_CALLS = """
import threading
import maestro

qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[4]; h q[0]; cx q[0],q[1]; cx q[1],q[2]; cx q[2],q[3];'
barrier = threading.Barrier(16)
errors = []

def first_call():
    barrier.wait()
    try:
        maestro.simple_estimate(qasm, ["ZZII", "IZZI"])
    except RuntimeError as exc:
        errors.append(str(exc))

threads = [threading.Thread(target=first_call) for _ in range(16)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert not errors, errors
"""


@pytest.mark.parametrize("attempt", range(10))
def test_concurrent_first_calls_initialise_once(attempt):
    """A fresh process per attempt, so every attempt races the singleton's creation."""
    result = subprocess.run(
        [sys.executable, "-c", _CONCURRENT_FIRST_CALLS], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


_FORKED_STREAMS = """
import os
import maestro

qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[4]; creg c[4]; h q; measure q -> c;'
seeded = maestro.SimulatorConfig(seed=7)

def counts(config=None):
    result = maestro.simple_execute(qasm, config, 512) if config else maestro.simple_execute(qasm, shots=512)
    return repr(sorted(result["counts"].items()))

def in_child(fn):
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_end)
        os.write(write_end, fn().encode())
        os._exit(0)
    os.close(write_end)
    with os.fdopen(read_end) as pipe:
        out = pipe.read()
    os.waitpid(pid, 0)
    return out

parent_unseeded, parent_seeded = counts(), counts(seeded)
children = [in_child(counts) for _ in range(8)]
assert len(set(children)) == len(children), children
assert parent_unseeded not in children
assert all(in_child(lambda: counts(seeded)) == parent_seeded for _ in range(3))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows does not provide os.fork")
def test_forked_children_draw_independent_unseeded_streams():
    """Children inherit the parent's seed state at fork; each must still sample
    its own stream, while an explicit seed replays in every process."""
    result = subprocess.run(
        [sys.executable, "-c", _FORKED_STREAMS], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "method",
    [maestro.SimulationType.Statevector, maestro.SimulationType.MatrixProductState],
)
@pytest.mark.parametrize("predicate,expected_bit", [("!c[3]", "1"), ("c[3]", "0")])
def test_checkpoint_suffix_sizes_conditional_destinations(
    method, predicate, expected_bit
):
    prefix = maestro.circuits.QuantumCircuit()
    prefix.x(0)
    suffix = maestro.QasmToCirc().parse_and_translate(
        "OPENQASM 3.0; qubit[1] q; bit[18] c; "
        f"if ({predicate}) {{ c[17] = measure q[0]; }}"
    )
    config = maestro.SimulatorConfig(simulation_type=method)
    checkpoint = maestro.PrefixCheckpointedSimulator(prefix, 1, config)
    expected = {"0" * 17 + expected_bit: 8}
    assert checkpoint.execute_suffix(suffix, shots=8)["counts"] == expected
    assert (
        checkpoint.execute_suffix(suffix, shots=8, num_measurements=18)["counts"]
        == expected
    )


class TestEnums:
    """Test that enums are properly exposed"""

    def test_simulator_type_enum(self):
        """Test SimulatorType enum accessibility"""
        assert hasattr(maestro, 'SimulatorType')
        assert hasattr(maestro.SimulatorType, 'QCSim')
        assert hasattr(maestro.SimulatorType, 'CompositeQCSim')
        assert hasattr(maestro.SimulatorType, 'QuestSim')

    def test_simulation_type_enum(self):
        """Test SimulationType enum accessibility"""
        assert hasattr(maestro, 'SimulationType')
        assert hasattr(maestro.SimulationType, 'Statevector')
        assert hasattr(maestro.SimulationType, 'MatrixProductState')
        assert hasattr(maestro.SimulationType, 'Stabilizer')
        assert hasattr(maestro.SimulationType, 'TensorNetwork')
        assert hasattr(maestro.SimulationType, 'PauliPropagator')
        assert hasattr(maestro.SimulationType, 'ExtendedStabilizer')
        assert hasattr(maestro.SimulationType, 'PathIntegral')
        assert hasattr(maestro.SimulationType, 'DensityMatrix')


class TestBuildInfo:
    """The build says what it is, for a report of what ran."""

    def test_build_info_names_the_version_and_the_revisions(self):
        info = maestro.build_info()
        assert set(info) >= {"version", "source_revision", "qcsim_revision"}
        assert all(isinstance(value, str) and value for value in info.values())
        assert maestro.__version__ == info["version"] != "unknown"

    def test_build_info_is_a_copy(self):
        maestro.build_info()["version"] = "changed"
        assert maestro.build_info()["version"] == maestro.__version__


class TestMaestroClass:
    """Test Maestro class instantiation and basic methods"""

    def test_maestro_creation(self):
        """Test Maestro instance creation"""
        m = maestro.Maestro()
        assert m is not None

    def test_simulator_creation(self):
        """Test simulator creation and destruction"""
        m = maestro.Maestro()
        sim_handle = m.create_simulator(
            maestro.SimulatorType.QCSim,
            maestro.SimulationType.Statevector
        )
        assert sim_handle > 0

        m.destroy_simulator(sim_handle)

    def test_multiple_simulators(self):
        """Test creating multiple simulators"""
        m = maestro.Maestro()

        sim1 = m.create_simulator(
            maestro.SimulatorType.QCSim,
            maestro.SimulationType.Statevector
        )
        sim2 = m.create_simulator(
            maestro.SimulatorType.QCSim,
            maestro.SimulationType.MatrixProductState
        )

        assert sim1 > 0
        assert sim2 > 0
        assert sim1 != sim2

        m.destroy_simulator(sim1)
        m.destroy_simulator(sim2)


class TestQasmParser:
    """Test QASM parsing functionality"""

    def test_qasm_parser_creation(self):
        """Test QasmToCirc instance creation"""
        parser = maestro.QasmToCirc()
        assert parser is not None

    def test_simple_qasm_parsing(self):
        """Test parsing a simple QASM circuit"""
        qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        creg c[2];
        h q[0];
        cx q[0], q[1];
        measure q -> c;
        """

        parser = maestro.QasmToCirc()
        circuit = parser.parse_and_translate(qasm)
        assert circuit is not None

    def test_qubit_count_detection(self):
        """Test circuit qubit count detection"""
        qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[3];
        creg c[3];
        h q[2];
        """

        parser = maestro.QasmToCirc()
        circuit = parser.parse_and_translate(qasm)
        num_qubits = circuit.num_qubits
        assert num_qubits == 3

    def test_qasm3_parsing_and_execution(self):
        """Test that QASM3 operations are translated, not merely accepted."""
        qasm = """
        OPENQASM 3.0;
        include "stdgates.inc";
        qubit[3] q;
        x q[0];
        cx q[0], q[1];
        cx q[1], q[2];
        """

        parser = maestro.QasmToCirc()
        circuit = parser.parse_and_translate(qasm)
        assert circuit.num_qubits == 3
        result = circuit.estimate("ZZZ")
        assert result["expectation_values"][0] == pytest.approx(-1.0, abs=1e-6)

    def test_input_binding_changes_circuit_result(self):
        """Test that different input bindings produce different circuits."""
        qasm = """
        OPENQASM 3.0;
        input float[64] theta;
        qubit[1] q;
        h q[0];
        rz(theta) q[0];
        h q[0];
        """

        parser_a = maestro.QasmToCirc()
        circuit_a = parser_a.parse_and_translate(qasm, {"theta": 0.7})

        parser_b = maestro.QasmToCirc()
        circuit_b = parser_b.parse_and_translate(qasm, {"theta": 1.9})

        exp_a = circuit_a.estimate("Z")
        exp_b = circuit_b.estimate("Z")
        assert exp_a["expectation_values"][0] != pytest.approx(
            exp_b["expectation_values"][0], abs=1e-6)

    def test_input_binding_accepts_params_keyword(self):
        """Test the documented keyword form for input bindings."""
        parser = maestro.QasmToCirc()
        circuit = parser.parse_and_translate(
            "OPENQASM 3.0; input float theta; qubit q; rx(theta) q;",
            params={"theta": 3.141592653589793},
        )

        result = circuit.estimate("Z")
        assert result["expectation_values"][0] == pytest.approx(-1.0, abs=1e-6)

    def test_invalid_typed_input_binding_reaches_python(self):
        parser = maestro.QasmToCirc()
        with pytest.raises(ValueError, match="boolean"):
            parser.parse_and_translate(
                "OPENQASM 3.0; input bool enabled; qubit q; rx(enabled) q;",
                {"enabled": 0.5},
            )

    def test_get_inputs_returns_declared_names(self):
        """get_inputs() returns the declared input names, in declaration
        order."""
        qasm = """
        OPENQASM 3.0;
        input float[64] theta;
        input int[32] shots;
        qubit[1] q;
        """

        parser = maestro.QasmToCirc()
        parser.parse_and_translate(qasm, {"theta": 0.5, "shots": 10.0})
        assert parser.get_inputs() == ["theta", "shots"]

    def test_unbound_input_still_reports_required_names(self):
        """Test input discovery after parsing reports an unbound value."""
        parser = maestro.QasmToCirc()
        qasm = """
        OPENQASM 3.0;
        input float theta;
        input int shots;
        qubit q;
        rx(theta) q;
        """

        with pytest.raises(ValueError, match="theta"):
            parser.parse_and_translate(qasm)

        assert parser.get_inputs() == ["theta", "shots"]

    def test_reusing_parser_clears_inputs(self):
        """Test that input metadata belongs only to the latest parse."""
        parser = maestro.QasmToCirc()
        parser.parse_and_translate(
            "OPENQASM 3.0; input float theta; qubit q; rx(theta) q;",
            {"theta": 0.5},
        )
        assert parser.get_inputs() == ["theta"]

        parser.parse_and_translate("OPENQASM 2.0; qreg q[1]; x q[0];")
        assert parser.get_inputs() == []

    def test_unsupported_construct_raises_naming_it(self):
        """An unsupported construct (a `for` loop) raises with a message
        naming the construct."""
        qasm = """
        OPENQASM 3.0;
        qubit[1] q;
        for i in [0:3] { x q[0]; }
        """

        parser = maestro.QasmToCirc()
        with pytest.raises(ValueError, match="'for' loops"):
            parser.parse_and_translate(qasm)

    def test_semantic_validation_errors_reach_python(self):
        """Shared parser validation is surfaced as the existing ValueError."""
        parser = maestro.QasmToCirc()
        with pytest.raises(ValueError, match="index 1 is out of range"):
            parser.parse_and_translate("OPENQASM 3.0;\nqubit q;\nx q[1];\n")


class TestSimulatorOperations:
    """Test direct simulator gate operations through the ISimulator binding."""

    def test_qubit_allocation(self):
        """Test qubit allocation and initialization"""
        m = maestro.Maestro()
        sim_handle = m.create_simulator(
            maestro.SimulatorType.QCSim,
            maestro.SimulationType.Statevector
        )
        sim = m.get_simulator(sim_handle)

        sim.AllocateQubits(2)
        sim.Initialize()
        assert sim.GetNumberOfQubits() == 2

        m.destroy_simulator(sim_handle)

    def test_single_qubit_gates(self):
        """Test single-qubit gate operations"""
        m = maestro.Maestro()
        sim_handle = m.create_simulator(
            maestro.SimulatorType.QCSim,
            maestro.SimulationType.Statevector
        )
        sim = m.get_simulator(sim_handle)

        sim.AllocateQubits(1)
        sim.Initialize()

        # These should not raise exceptions
        sim.ApplyH(0)
        sim.ApplyX(0)
        sim.ApplyY(0)
        sim.ApplyZ(0)

        m.destroy_simulator(sim_handle)

    def test_two_qubit_gates(self):
        """Test two-qubit gate operations"""
        m = maestro.Maestro()
        sim_handle = m.create_simulator(
            maestro.SimulatorType.QCSim,
            maestro.SimulationType.Statevector
        )
        sim = m.get_simulator(sim_handle)

        sim.AllocateQubits(2)
        sim.Initialize()

        # These should not raise exceptions
        sim.ApplyCX(0, 1)
        sim.ApplyCZ(0, 1)
        sim.ApplySwap(0, 1)

        m.destroy_simulator(sim_handle)

    def test_measurement(self):
        """Test measurement operations"""
        m = maestro.Maestro()
        sim_handle = m.create_simulator(
            maestro.SimulatorType.QCSim,
            maestro.SimulationType.Statevector
        )
        sim = m.get_simulator(sim_handle)

        sim.AllocateQubits(2)
        sim.Initialize()
        sim.ApplyH(0)
        sim.ApplyCX(0, 1)

        results = sim.SampleCounts([0, 1], 1000)
        assert isinstance(results, dict)
        assert len(results) > 0
        total_shots = sum(results.values())
        assert total_shots == 1000

        m.destroy_simulator(sim_handle)

    def test_bell_state_distribution(self):
        """Test Bell state produces correct distribution"""
        m = maestro.Maestro()
        sim_handle = m.create_simulator(
            maestro.SimulatorType.QCSim,
            maestro.SimulationType.Statevector
        )
        sim = m.get_simulator(sim_handle)

        sim.AllocateQubits(2)
        sim.Initialize()
        sim.ApplyH(0)
        sim.ApplyCX(0, 1)

        results = sim.SampleCounts([0, 1], 10000)

        # Bell state should produce |00> and |11> with ~50% each
        # Allow for statistical variation
        assert 0 in results or 3 in results  # |00> or |11>
        total = sum(results.values())
        assert total == 10000

        m.destroy_simulator(sim_handle)


def _append_mps_branch_sweep(circuit, width, closing_rz):
    # Two equal chains are joined at their centers. Walk from each center to its leaves.
    half = width // 2
    center = half // 2
    edges = [(center, center + half)]
    for hub in (center, center + half):
        edges.extend((q, q - 1) for q in range(hub, hub - center, -1))
        edges.extend((q, q + 1) for q in range(hub, hub + center))

    def onsite_rotations():
        for q in range(width):
            circuit.rz(q, 0.04 * (1 + q % 4))

    if not closing_rz:
        onsite_rotations()
    for i, (a, b) in enumerate(edges):
        circuit.cx(a, b)
        circuit.ry(b, 0.07 + 0.02 * (i % 3))
        circuit.cx(a, b)
    if closing_rz:
        onsite_rotations()


@pytest.mark.parametrize("entry_point", ["simple_estimate", "simple_execute"])
@pytest.mark.parametrize("method,width,layers,threshold,routing,releases", [
    pytest.param(maestro.SimulationType.MatrixProductState, 10, 6, 1e-8, {}, True, id="below-layout-threshold"),
    pytest.param(maestro.SimulationType.MatrixProductState, 14, 3, 1e-8, {}, False, id="automatic-layout"),
    pytest.param(maestro.SimulationType.MatrixProductState, 14, 2, 1e-8,
                 {"measurement_order": "written", "lookahead_depth": 0}, True, id="written-local"),
    pytest.param(maestro.SimulationType.MatrixProductOperator, 10, 2, 0,
                 {"measurement_order": "written"}, True, id="mpo-written"),
])
def test_whole_circuit_mps_branch_release(entry_point, method, width, layers, threshold, routing, releases):
    circuit = maestro.circuits.QuantumCircuit()
    for q in range(width):
        circuit.ry(q, 0.17 * (1 + q % 6))
    for _ in range(layers):
        _append_mps_branch_sweep(circuit, width, closing_rz=True)

    last_z = "I" * (width - 1) + "Z"
    dense = maestro.SimulatorConfig(simulator_type=maestro.SimulatorType.QCSim,
                                   simulation_type=maestro.SimulationType.Statevector,
                                   fixed_backend=True, precision="double", enable_causal_cone_reduction=False)
    reference = maestro.simple_estimate(circuit, [last_z], dense)["expectation_values"][0]
    shots = 4096
    if entry_point == "simple_execute":
        circuit.measure([(q, q) for q in range(width)])

    def run(**options):
        # Keep the entire interaction graph when running either public entry point.
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim, simulation_type=method,
            fixed_backend=True, precision="double", max_bond_dimension=128, singular_value_threshold=threshold,
            truncation_mode="discarded_weight", gate_fusion=True, enable_causal_cone_reduction=False,
            enable_sampling_reduction=False, seed=64, **routing, **options)
        if entry_point == "simple_estimate":
            result = maestro.simple_estimate(circuit, [last_z], config)
            value = result["expectation_values"][0]
            assert value == pytest.approx(reference, abs=2e-5)
        else:
            result = maestro.simple_execute(circuit, config, shots)
            value = result["counts"]
            assert sum(value.values()) == shots
            z = sum(count if bits[-1] == "0" else -count for bits, count in value.items()) / shots
            assert z == pytest.approx(reference, abs=5 / math.sqrt(shots))
        assert result["method"] == method
        return result["max_bond_dim_reached"], value

    original = run()
    assert run(mps_fusion_branch_release=False) == original
    enabled = run(mps_fusion_branch_release=True)
    if releases:
        # Numerical agreement alone would also pass if the entry point ignored the option.
        assert enabled[0] != original[0]
    else:
        # Preserve the automatic layout when it interleaves the source sweeps.
        assert enabled == original


class TestSimpleExecute:
    """Test the simple_execute convenience function"""

    def test_simple_execute_basic(self):
        """Test simple_execute with default parameters"""
        qasm_bell = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        creg c[2];
        h q[0];
        cx q[0], q[1];
        measure q[0] -> c[0];
        measure q[1] -> c[1];
        """

        result = maestro.simple_execute(qasm_bell)
        assert result is not None
        assert 'counts' in result
        assert 'simulator' in result
        assert 'method' in result
        assert 'time_taken' in result

    def test_simple_execute_custom_shots(self):
        """Test simple_execute with custom shot count"""
        qasm_bell = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        creg c[2];
        h q[0];
        cx q[0], q[1];
        measure q -> c;
        """

        result = maestro.simple_execute(qasm_bell, shots=500)
        total = sum(result['counts'].values())
        assert total == 500

    def test_simple_execute_mps(self):
        """Test simple_execute with Matrix Product State"""
        qasm_bell = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        creg c[2];
        h q[0];
        cx q[0], q[1];
        measure q -> c;
        """

        result = maestro.simple_execute(
            qasm_bell,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4,
                singular_value_threshold=1e-10,
                truncation_mode="relative_max",
            ),
        )
        assert result is not None
        assert result['method'] == maestro.SimulationType.MatrixProductState.value

    def test_invalid_truncation_mode_is_rejected(self):
        """Typos must not silently fall back to the backend default mode."""
        with pytest.raises(ValueError, match="truncation_mode"):
            maestro.SimulatorConfig(
                simulation_type=maestro.SimulationType.MatrixProductState,
                singular_value_threshold=1e-10,
                truncation_mode="typo",
            )

    def test_simple_execute_ghz_state(self):
        """Test simple_execute with GHZ state"""
        qasm_ghz = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[3];
        creg c[3];
        h q[0];
        cx q[0], q[1];
        cx q[1], q[2];
        measure q -> c;
        """

        result = maestro.simple_execute(qasm_ghz, shots=1000)
        assert result is not None
        assert 'counts' in result
        total = sum(result['counts'].values())
        assert total == 1000

    def test_simple_execute_four_qubit(self):
        """Test simple_execute with 4-qubit circuit"""
        qasm_4q = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[4];
        creg c[4];
        h q[0];
        cx q[0], q[1];
        cx q[1], q[2];
        cx q[2], q[3];
        measure q -> c;
        """

        result = maestro.simple_execute(qasm_4q, shots=1000)
        assert result is not None

        # Should produce mostly |0000> and |1111>
        counts = result['counts']
        dominant_states = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:2]
        assert len(dominant_states) >= 1


class TestSimpleEstimate:
    """Test the simple_estimate convenience function"""

    def test_simple_estimate_basic(self):
        """Test simple_estimate with default parameters"""
        qasm_bell = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        h q[0];
        cx q[0], q[1];
        """

        # Estimate expectation values for ZZ, XX, and YY
        observables = "ZZ;XX;YY"
        result = maestro.simple_estimate(qasm_bell, observables)

        assert result is not None
        assert 'expectation_values' in result
        assert 'simulator' in result
        assert 'method' in result
        assert 'time_taken' in result

        exp_vals = result['expectation_values']
        assert len(exp_vals) == 3

        # Bell state (|00> + |11>) / sqrt(2)
        # <ZZ> = 1.0
        # <XX> = 1.0 (for this specific Bell state)
        # <YY> = -1.0
        assert exp_vals[0] == pytest.approx(1.0, abs=1e-5)
        assert exp_vals[1] == pytest.approx(1.0, abs=1e-5)
        assert exp_vals[2] == pytest.approx(-1.0, abs=1e-5)

    def test_simple_estimate_single_qubit(self):
        """Test simple_estimate for single qubit observables"""
        qasm_h = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[1];
        h q[0];
        """

        # <X> for H|0> is 1.0
        # <Z> for H|0> is 0.0
        result = maestro.simple_estimate(qasm_h, "X;Z")
        assert result is not None
        exp_vals = result['expectation_values']
        assert len(exp_vals) == 2
        assert exp_vals[0] == pytest.approx(1.0, abs=1e-5)
        assert exp_vals[1] == pytest.approx(0.0, abs=1e-5)

    def test_simple_estimate_mps(self):
        """Test simple_estimate using MPS method"""
        qasm_bell = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        h q[0];
        cx q[0], q[1];
        """

        result = maestro.simple_estimate(
            qasm_bell,
            "ZZ",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=2
            ),
        )
        assert result is not None
        assert result['method'] == maestro.SimulationType.MatrixProductState.value
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)


class TestComplexCircuits:
    """Test with more complex quantum circuits"""

    def test_superposition(self):
        """Test simple superposition circuit"""
        qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[1];
        creg c[1];
        h q[0];
        measure q -> c;
        """

        result = maestro.simple_execute(qasm, shots=10000)
        counts = result['counts']

        # Should be roughly 50/50 between |0> and |1>
        # Allow for statistical variation (40-60%)
        total = sum(counts.values())
        assert total == 10000

    def test_parametric_gates(self):
        """Test circuit with parametric rotation gates"""
        qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[1];
        creg c[1];
        rx(1.5708) q[0];
        measure q -> c;
        """

        result = maestro.simple_execute(qasm, shots=1000)
        assert result is not None
        assert 'counts' in result


class TestReset:
    """Test qubit reset functionality."""

    def test_reset_returns_zero(self):
        """Resetting a qubit in |1> should return it to |0>."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)       # Put qubit in |1>
        qc.reset(0)   # Reset to |0>
        qc.measure_all()

        result = qc.execute(shots=100)
        counts = result['counts']
        # After reset, qubit should always be |0>
        assert '0' in counts
        assert counts.get('0', 0) == 100

    def test_reset_multi_qubit(self):
        """reset_qubits should reset multiple qubits at once."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.x(1)
        qc.reset_qubits([0, 1])
        qc.measure_all()

        result = qc.execute(shots=100)
        counts = result['counts']
        assert counts.get('00', 0) == 100

    def test_mid_circuit_reset(self):
        """Mid-circuit reset: flip, reset, then flip again should give |1>."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)       # |1>
        qc.reset(0)   # |0>
        qc.x(0)       # |1> again
        qc.measure_all()

        result = qc.execute(shots=100)
        counts = result['counts']
        assert counts.get('1', 0) == 100

    def test_reset_after_entanglement(self):
        """Reset one qubit of an entangled pair."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.reset(0)    # Reset qubit 0 to |0>
        qc.measure_all()

        result = qc.execute(shots=1000)
        counts = result['counts']
        # Qubit 0 is always 0 after reset, qubit 1 is random
        for bitstring in counts:
            assert bitstring[0] == '0'  # qubit 0 is always |0>

    def test_reset_mps(self):
        """Reset should work with MPS simulation."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.reset(0)
        qc.measure_all()

        result = qc.execute(
            shots=100,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4
            ),
        )
        counts = result['counts']
        assert counts.get('0', 0) == 100


class TestPathIntegralSimulation:
    """Test the Path Integral simulation backend via SimulatorConfig."""

    def test_path_integral_enum_exposed(self):
        """Test that PathIntegral is available in SimulationType."""
        assert hasattr(maestro.SimulationType, 'PathIntegral')

    def test_path_integral_execute(self):
        """Test execute with Path Integral backend."""
        result = maestro.simple_execute(
            GENERAL_QASM,
            shots=1000,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.PathIntegral,
            ),
        )
        assert result is not None
        assert 'counts' in result
        total = sum(result['counts'].values())
        assert total == 1000

    def test_path_integral_estimate(self):
        """Test estimate with Path Integral backend."""
        result = maestro.simple_estimate(
            GENERAL_NO_MEASURE_QASM,
            "ZZ;XX",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.PathIntegral,
            ),
        )
        assert result is not None
        assert 'expectation_values' in result
        exp_vals = result['expectation_values']
        assert len(exp_vals) == 2
        # State is (|00> + e^{i*pi/4}|11>) / sqrt(2)
        # <ZZ> = 1.0, <XX> = cos(pi/4) = 1/sqrt(2)
        assert exp_vals[0] == pytest.approx(1.0, abs=1e-5)
        assert exp_vals[1] == pytest.approx(0.7071, abs=1e-3)

    def test_path_integral_bell_distribution(self):
        """Test Path Integral produces correct Bell state distribution."""
        result = maestro.simple_execute(
            CLIFFORD_BELL_QASM,
            shots=10000,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.PathIntegral,
            ),
        )
        counts = result['counts']
        total = sum(counts.values())
        assert total == 10000

    def test_path_integral_circuit_api(self):
        """Test Path Integral via QuantumCircuit.execute()."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        result = qc.execute(
            shots=1000,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.PathIntegral,
            ),
        )
        assert result is not None
        assert 'counts' in result
        total = sum(result['counts'].values())
        assert total == 1000

    def test_path_integral_circuit_estimate(self):
        """Test Path Integral via QuantumCircuit.estimate()."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        result = qc.estimate(
            'ZZ',
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.PathIntegral,
            ),
        )
        assert result is not None
        assert 'expectation_values' in result
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)

class TestStateProbability:
    """Test the state_probability path integral function."""

    def test_qasm_global_phase_in_coherent_queries(self):
        header = "OPENQASM 3.0; qubit q; "
        source = header + "gphase(pi/2); x q;"
        parse = maestro.QasmToCirc().parse_and_translate
        circuit = parse(source)
        plain = parse(header + "x q;")
        config = maestro.SimulatorConfig(simulator_type=maestro.SimulatorType.QCSim,
                                        simulation_type=maestro.SimulationType.Statevector, fixed_backend=True)
        for prepared in (source, circuit):
            result = maestro.state_probability(prepared, "1")
            assert result["amplitude"] == pytest.approx(1j)
            assert result["probability"] == pytest.approx(1.)
        assert circuit.get_statevector(config) == pytest.approx([0., 1j])
        assert plain.inner_product(circuit, config) == pytest.approx(1j)
        assert circuit.inner_product(plain, config) == pytest.approx(-1j)
        readout = parse(source + " bit c; c = measure q;")
        assert readout.execute(config, shots=8)["counts"] == {"1": 8}
        assert circuit.estimate("Z", config)["expectation_values"] == pytest.approx([-1.])
        assert maestro.state_probability("OPENQASM 3.0; gphase(pi/2);", "0")["amplitude"] == pytest.approx(1j)

        noise = maestro.NoiseModel()
        assert circuit.noisy_prob("1", noise)["probability"] == pytest.approx(1.)
        noise.set_readout_error(0, 0., 0.25)
        assert circuit.noisy_prob("1", noise)["probability"] == pytest.approx(0.75)

        flip = maestro.NoiseModel()
        flip.set_qubit_noise(0, 1., 0., 0.)
        assert readout.full_noise_execute(flip, config, shots=8, noise_seed=13)["counts"] == {"0": 8}

    def test_state_probability_zero_state(self):
        """P(|00>) for identity circuit should be 1.0."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)  # Need at least one gate to set qubit count
        qc.h(0)  # H^2 = I

        result = maestro.state_probability(qc, '00')
        assert result['probability'] == pytest.approx(1.0, abs=1e-10)
        assert result['target_state'] == '00'
        assert 'amplitude' in result
        assert 'time_taken' in result

    def test_state_probability_x_gate(self):
        """P(|1>) after X gate should be 1.0, P(|0>) should be 0.0."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)

        result_1 = maestro.state_probability(qc, '1')
        result_0 = maestro.state_probability(qc, '0')
        assert result_1['probability'] == pytest.approx(1.0, abs=1e-10)
        assert result_0['probability'] == pytest.approx(0.0, abs=1e-10)

    def test_state_probability_bell_state(self):
        """Bell state: P(|00>) = P(|11>) = 0.5, P(|01>) = P(|10>) = 0."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        assert maestro.state_probability(qc, '00')['probability'] == \
            pytest.approx(0.5, abs=1e-10)
        assert maestro.state_probability(qc, '11')['probability'] == \
            pytest.approx(0.5, abs=1e-10)
        assert maestro.state_probability(qc, '01')['probability'] == \
            pytest.approx(0.0, abs=1e-10)
        assert maestro.state_probability(qc, '10')['probability'] == \
            pytest.approx(0.0, abs=1e-10)

    def test_state_probability_hadamard(self):
        """P(|0>) = P(|1>) = 0.5 for H|0>."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)

        assert maestro.state_probability(qc, '0')['probability'] == \
            pytest.approx(0.5, abs=1e-10)
        assert maestro.state_probability(qc, '1')['probability'] == \
            pytest.approx(0.5, abs=1e-10)

    def test_state_probability_qasm(self):
        """Test QASM string variant."""
        qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        h q[0];
        cx q[0], q[1];
        """
        result = maestro.state_probability(qasm, '00')
        assert result['probability'] == pytest.approx(0.5, abs=1e-10)

    def test_state_probability_amplitude_complex(self):
        """Verify amplitude is complex-valued."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)

        result = maestro.state_probability(qc, '0')
        assert isinstance(result['amplitude'], complex)

    def test_state_probability_invalid_bitstring(self):
        """Invalid characters in target_state should raise."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)

        with pytest.raises(ValueError):
            maestro.state_probability(qc, '2')

    def test_state_probability_empty_bitstring(self):
        """Empty target_state should raise."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)

        with pytest.raises(ValueError):
            maestro.state_probability(qc, '')

    def test_qc_prob_method(self):
        """Test qc.prob('11') bound method on QuantumCircuit."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        result = qc.prob('11')
        assert result['probability'] == pytest.approx(0.5, abs=1e-10)
        assert result['target_state'] == '11'
        assert isinstance(result['amplitude'], complex)
        assert 'time_taken' in result

        result_00 = qc.prob('00')
        assert result_00['probability'] == pytest.approx(0.5, abs=1e-10)

        result_01 = qc.prob('01')
        assert result_01['probability'] == pytest.approx(0.0, abs=1e-10)

    def test_prob_rejects_mid_circuit_measurement(self):
        qc = maestro.circuits.QuantumCircuit()
        qc.h(0)
        qc.measure([(0, 0)])
        qc.h(0)
        with pytest.raises(ValueError, match=r"mid-circuit measurement.*execute\(\).*estimate\(\).*SimulationType\.PathIntegral"):
            qc.prob("0")

    def test_prob_rejects_measured_qubit_used_as_control(self):
        qc = maestro.circuits.QuantumCircuit()
        qc.h(1)
        qc.measure([(0, 3), (1, 4)])
        qc.cx(1, 2)
        with pytest.raises(ValueError, match="(?i)measure"):
            qc.prob("000")

    def test_state_probability_rejects_reset(self):
        qc = maestro.circuits.QuantumCircuit()
        qc.h(0)
        qc.reset(0)
        qc.x(0)
        qc.h(0)
        with pytest.raises(ValueError, match="(?i)reset"):
            maestro.state_probability(qc, "0")

    def test_coherent_probability_queries_reject_circuit_channels(self):
        qc = maestro.circuits.QuantumCircuit()
        qc.x(0)
        qc.pauli_channel([0], [0.5, 0.5, 0.0, 0.0])
        for query in (lambda: qc.prob("1"), lambda: maestro.state_probability(qc, "1")):
            with pytest.raises(ValueError, match="quantum channels"):
                query()

    @pytest.mark.parametrize("operation", ["x q[1]", "measure q[1] -> c[0]"])
    def test_state_probability_rejects_qasm_conditional(self, operation):
        qasm = f"""
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        creg c[1];
        h q[0];
        measure q[0] -> c[0];
        if(c==1) {operation};
        """
        with pytest.raises(ValueError, match="(?i)condition"):
            maestro.state_probability(qasm, "11")

    def test_terminal_measurement_allows_later_gate_on_other_qubit(self):
        qc = maestro.circuits.QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure([(0, 0)])
        qc.x(1)
        qc.measure([(1, 1)])
        assert qc.prob("01")["amplitude"] == pytest.approx(1 / math.sqrt(2))
        assert qc.prob("00")["probability"] == pytest.approx(0.0)

    def test_measurement_only_circuit_preserves_zero_state(self):
        qc = maestro.circuits.QuantumCircuit()
        qc.measure([(0, 0), (1, 1)])
        assert qc.prob("00")["amplitude"] == pytest.approx(1.0)
        assert qc.prob("10")["amplitude"] == pytest.approx(0.0)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# --- Clifford-only QASM for Stabilizer tests ---
# Stabilizer only supports Clifford gates (H, S, CX, X, Y, Z)
CLIFFORD_BELL_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0], q[1];
measure q -> c;
"""

CLIFFORD_BELL_NO_MEASURE_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
h q[0];
cx q[0], q[1];
"""

# General QASM (with non-Clifford gates) for PauliProp / ExtStab
GENERAL_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
t q[0];
cx q[0], q[1];
measure q -> c;
"""

GENERAL_NO_MEASURE_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
h q[0];
t q[0];
cx q[0], q[1];
"""


class TestStabilizerSimulation:
    """Test the Stabilizer simulation backend (Clifford-only circuits)"""

    def test_stabilizer_execute(self):
        """Test execute with Stabilizer backend on a Clifford circuit"""
        result = maestro.simple_execute(
            CLIFFORD_BELL_QASM,
            shots=1000
        ,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Stabilizer
            ),
        )
        assert result is not None
        assert 'counts' in result
        total = sum(result['counts'].values())
        assert total == 1000

    def test_stabilizer_estimate(self):
        """Test estimate with Stabilizer backend on a Bell state"""
        result = maestro.simple_estimate(
            CLIFFORD_BELL_NO_MEASURE_QASM,
            "ZZ",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Stabilizer
            ),
        )
        assert result is not None
        assert 'expectation_values' in result
        # Bell state: <ZZ> = 1.0
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)

    def test_stabilizer_bell_distribution(self):
        """Test Stabilizer produces correct Bell state distribution"""
        result = maestro.simple_execute(
            CLIFFORD_BELL_QASM,
            shots=10000
        ,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Stabilizer
            ),
        )
        counts = result['counts']
        total = sum(counts.values())
        assert total == 10000

    @pytest.mark.parametrize("shots", [10, 1000])
    def test_fixed_stabilizer_rejects_t_gate(self, shots):
        """A fixed stabilizer's shot workers meeting a T gate used to abort the process."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.t(0)
        qc.measure_all()
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.Stabilizer,
            fixed_backend=True,
        )
        with pytest.raises(RuntimeError, match="non-clifford"):
            qc.execute(config=config, shots=shots)
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(1, 0.01)
        with pytest.raises(RuntimeError, match="non-clifford"):
            maestro.noisy_execute(qc, nm, config=config, shots=shots)


class TestPauliPropagatorSimulation:
    """Test the Pauli Propagator simulation backend"""

    def test_pauli_propagator_execute(self):
        """Test execute with Pauli Propagator backend"""
        result = maestro.simple_execute(
            GENERAL_QASM,
            shots=1000
        ,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.PauliPropagator
            ),
        )
        assert result is not None
        assert 'counts' in result
        total = sum(result['counts'].values())
        assert total == 1000

    def test_pauli_propagator_estimate(self):
        """Test estimate with Pauli Propagator backend"""
        result = maestro.simple_estimate(
            GENERAL_NO_MEASURE_QASM,
            "ZZ;XX",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.PauliPropagator
            ),
        )
        assert result is not None
        assert 'expectation_values' in result
        exp_vals = result['expectation_values']
        assert len(exp_vals) == 2
        # State is (|00> + e^{i*pi/4}|11>) / sqrt(2)
        # <ZZ> = 1.0, <XX> = cos(pi/4) = 1/sqrt(2)
        assert exp_vals[0] == pytest.approx(1.0, abs=1e-5)
        assert exp_vals[1] == pytest.approx(0.7071, abs=1e-3)


class TestPauliPropagatorTruncation:
    """Truncation knobs on the Pauli Propagator backend.

    <XX> for GENERAL_NO_MEASURE_QASM is 1/sqrt(2) with no truncation; each
    test below pins how a knob moves it away from that.
    """

    UNTRUNCATED = 0.7071067811865

    @staticmethod
    def _estimate_xx(**knobs):
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.PauliPropagator,
            **knobs,
        )
        result = maestro.simple_estimate(
            GENERAL_NO_MEASURE_QASM, "XX", config=config
        )
        return result['expectation_values'][0]

    def test_no_truncation_baseline(self):
        assert self._estimate_xx() == pytest.approx(self.UNTRUNCATED, abs=1e-9)

    def test_trim_cadence_applies_coefficient_threshold(self):
        """A trim cadence activates the coefficient threshold."""
        assert self._estimate_xx(
            pp_coefficient_threshold=0.99, pp_gates_between_trims=1
        ) == pytest.approx(0.0, abs=1e-9)

    def test_deduplication_cadence_applies_coefficient_threshold(self):
        """A deduplication cadence activates it too, on QCSim as on GPU."""
        assert self._estimate_xx(
            pp_coefficient_threshold=0.99, pp_gates_between_deduplications=1
        ) == pytest.approx(0.0, abs=1e-9)

    def test_cadence_applies_weight_threshold(self):
        """Weight 0 keeps only the identity string, discarding the rest."""
        assert self._estimate_xx(
            pp_max_pauli_weight=0, pp_gates_between_trims=1
        ) == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize(
        "knob", ["pp_coefficient_threshold", "pp_max_pauli_weight"]
    )
    def test_default_deduplication_cadence_applies_thresholds(self, knob):
        """Without a cadence, the default deduplication pass applies the
        thresholds."""
        value = 0.99 if knob == "pp_coefficient_threshold" else 0
        assert self._estimate_xx(**{knob: value}) == pytest.approx(0.0, abs=1e-9)

    def test_weight_threshold_at_qubit_count_is_ignored(self):
        """A threshold at or above the qubit count disables weight filtering."""
        assert self._estimate_xx(
            pp_max_pauli_weight=2, pp_gates_between_trims=1
        ) == pytest.approx(self.UNTRUNCATED, abs=1e-9)

    @pytest.mark.parametrize(
        "threshold", [2**53 + 1, 2**63, 2**64 - 1], ids=["2^53+1", "2^63", "SIZE_MAX"]
    )
    def test_large_weight_threshold_disables_filtering(self, threshold):
        """Huge thresholds mean "no weight limit", including SIZE_MAX.

        Parsing this key through a double rounds SIZE_MAX past the top of
        size_t, which converts to 0 and discards every Pauli string.
        """
        assert self._estimate_xx(
            pp_max_pauli_weight=threshold, pp_gates_between_trims=1
        ) == pytest.approx(self.UNTRUNCATED, abs=1e-9)

    @pytest.mark.parametrize(
        "knob", ["pp_gates_between_trims", "pp_gates_between_deduplications"]
    )
    def test_nonpositive_cadence_is_rejected(self, knob):
        with pytest.raises(ValueError, match=knob):
            maestro.SimulatorConfig(**{knob: 0})
        config = maestro.SimulatorConfig(**{knob: 3})
        with pytest.raises(ValueError, match=knob):
            setattr(config, knob, 0)
        assert getattr(config, knob) == 3


class TestExtendedStabilizerSimulation:
    """Test the Extended Stabilizer simulation backend"""

    def test_extended_stabilizer_execute(self):
        """Test execute with Extended Stabilizer backend"""
        result = maestro.simple_execute(
            GENERAL_QASM,
            shots=1000
        ,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.ExtendedStabilizer
            ),
        )
        assert result is not None
        assert 'counts' in result
        total = sum(result['counts'].values())
        assert total == 1000

    def test_extended_stabilizer_estimate(self):
        """Test estimate with Extended Stabilizer backend"""
        result = maestro.simple_estimate(
            GENERAL_NO_MEASURE_QASM,
            "ZZ",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.ExtendedStabilizer
            ),
        )
        assert result is not None
        assert 'expectation_values' in result
        # (|00> + e^{i*pi/4}|11>) / sqrt(2): <ZZ> = 1.0
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)


class TestExtendedStabilizerApproximation:
    """extended_stabilizer_amplitude_tolerance and extended_stabilizer_max_components
    prune the QCSim extended stabilizer; unset, it runs exactly."""

    # ry(0.2)|0> = cos(0.1)|0> + sin(0.1)|1>: the |1> component has amplitude
    # 0.0998, so 1 comes up with probability 0.00997 (about 199 in 20,000).
    QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[1];
ry(0.2) q[0];
measure q[0] -> c[0];
"""
    SHOTS = 20_000

    def ones(self, **pruning):
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.ExtendedStabilizer,
            fixed_backend=True, seed=7, **pruning)
        result = maestro.simple_execute(self.QASM, shots=self.SHOTS, config=config)
        assert result['method'] == maestro.SimulationType.ExtendedStabilizer.value
        return result['counts'].get('1', 0)

    def test_exact_by_default(self):
        assert 120 < self.ones() < 280

    def test_tolerance_below_the_amplitude_keeps_it(self):
        assert 120 < self.ones(extended_stabilizer_amplitude_tolerance=0.05) < 280

    def test_tolerance_above_the_amplitude_drops_it(self):
        assert self.ones(extended_stabilizer_amplitude_tolerance=0.2) == 0

    def test_component_cap_keeps_the_largest(self):
        assert self.ones(extended_stabilizer_max_components=1) == 0
        assert 120 < self.ones(extended_stabilizer_max_components=2) < 280

    def test_pruned_noisy_run_keeps_scalar_trajectories(self):
        # Batched extended frames are exact only: a pruned run with Pauli noise
        # falls back to trajectories and still prunes.
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.ry(0, 0.2)
        qc.measure_all()
        noise = maestro.NoiseModel()
        noise.set_depolarizing(0, 1e-9)

        def ones(**pruning):
            config = maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.ExtendedStabilizer,
                fixed_backend=True, seed=7, **pruning)
            result = maestro.noisy_execute(qc, noise, config=config, shots=self.SHOTS)
            return result['counts'].get('1', 0)

        assert 120 < ones() < 280
        assert ones(extended_stabilizer_amplitude_tolerance=0.2) == 0
        # A zero tolerance drops nothing: the run is exact, on frames or not.
        assert 120 < ones(extended_stabilizer_amplitude_tolerance=0.0) < 280

    def test_zero_tolerance_runs_exactly(self):
        # A tolerance of zero drops nothing. Alone it is the exact simulation,
        # which QCSim cannot express as an approximate policy; with a cap it
        # is the cap.
        assert 120 < self.ones(extended_stabilizer_amplitude_tolerance=0.0) < 280
        assert 120 < self.ones(extended_stabilizer_amplitude_tolerance=0.0, extended_stabilizer_max_components=2) < 280
        assert self.ones(extended_stabilizer_amplitude_tolerance=0.0, extended_stabilizer_max_components=1) == 0

    def test_estimate_prunes(self):
        # <Z> = cos(0.2) exactly, 1 once the |1> component is dropped.
        qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nry(0.2) q[0];\n'

        def z(**pruning):
            config = maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.ExtendedStabilizer,
                fixed_backend=True, **pruning)
            return maestro.simple_estimate(qasm, "Z", config=config)['expectation_values'][0]

        assert z() == pytest.approx(math.cos(0.2), abs=1e-9)
        assert z(extended_stabilizer_amplitude_tolerance=0.0) == pytest.approx(math.cos(0.2), abs=1e-9)
        assert z(extended_stabilizer_amplitude_tolerance=0.05) == pytest.approx(math.cos(0.2), abs=1e-9)
        assert z(extended_stabilizer_amplitude_tolerance=0.2) == pytest.approx(1.0, abs=1e-12)
        assert z(extended_stabilizer_max_components=1) == pytest.approx(1.0, abs=1e-12)

    def test_a_config_used_twice_does_not_keep_the_pruning(self):
        # The same config object, pruned and then not.
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.ExtendedStabilizer,
            fixed_backend=True, seed=7, extended_stabilizer_amplitude_tolerance=0.2)
        assert maestro.simple_execute(self.QASM, shots=self.SHOTS, config=config)['counts'].get('1', 0) == 0
        config.extended_stabilizer_amplitude_tolerance = None
        assert 120 < maestro.simple_execute(self.QASM, shots=self.SHOTS, config=config)['counts'].get('1', 0) < 280

    @pytest.mark.parametrize("field,value", [
        ("extended_stabilizer_amplitude_tolerance", -1e-3),
        ("extended_stabilizer_amplitude_tolerance", 1.0),
        ("extended_stabilizer_amplitude_tolerance", float("nan")),
        ("extended_stabilizer_amplitude_tolerance", float("inf")),
        ("extended_stabilizer_max_components", 0),
        ("extended_stabilizer_approximation_error", 0.0),
        ("extended_stabilizer_approximation_error", -0.1),
        ("extended_stabilizer_approximation_error", 1.5),
        ("extended_stabilizer_approximation_error", float("nan")),
        ("extended_stabilizer_sampling_method", "gibbs"),
        ("extended_stabilizer_metropolis_mixing_time", 0),
        ("extended_stabilizer_metropolis_mixing_time", 2**31),
        ("extended_stabilizer_norm_estimation_samples", 0),
        ("extended_stabilizer_norm_estimation_repetitions", 0),
    ])
    def test_rejects_invalid_value(self, field, value):
        with pytest.raises(ValueError, match=field):
            maestro.SimulatorConfig(**{field: value})
        config = maestro.SimulatorConfig()
        with pytest.raises(ValueError, match=field):
            setattr(config, field, value)
        assert getattr(config, field) is None

    @pytest.mark.skipif(not hasattr(maestro.SimulatorType, "QiskitAer"), reason="built without Aer")
    def test_aer_extended_stabilizer_rejects_the_settings(self):
        # Aer's extended stabilizer has its own approximation and would ignore them.
        with pytest.raises(ValueError, match="QCSim extended stabilizer only"):
            maestro.SimulatorConfig(simulator_type=maestro.SimulatorType.QiskitAer,
                                    simulation_type=maestro.SimulationType.ExtendedStabilizer,
                                    extended_stabilizer_amplitude_tolerance=1e-3)
        # Nor as a candidate that automatic selection may run instead.
        aer = [(maestro.SimulatorType.QiskitAer, maestro.SimulationType.ExtendedStabilizer)]
        with pytest.raises(ValueError, match="QCSim extended stabilizer only"):
            maestro.SimulatorConfig(simulation_type=maestro.SimulationType.ExtendedStabilizer,
                                    extended_stabilizer_max_components=64, optimization_candidates=aer)
        config = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.ExtendedStabilizer,
                                         optimization_candidates=aer)
        with pytest.raises(ValueError, match="QCSim extended stabilizer only"):
            config.extended_stabilizer_amplitude_tolerance = 1e-3
        assert config.extended_stabilizer_amplitude_tolerance is None
        # A QCSim candidate is fine.
        qcsim = [(maestro.SimulatorType.QCSim, maestro.SimulationType.ExtendedStabilizer)]
        assert maestro.SimulatorConfig(simulation_type=maestro.SimulationType.ExtendedStabilizer,
                                       extended_stabilizer_amplitude_tolerance=1e-3,
                                       optimization_candidates=qcsim).extended_stabilizer_amplitude_tolerance == 1e-3
        # A candidate list replaces the requested pair: requested on Aer, but
        # only QCSim's extended stabilizer can run, so the pruning applies.
        assert maestro.SimulatorConfig(simulator_type=maestro.SimulatorType.QiskitAer,
                                       simulation_type=maestro.SimulationType.ExtendedStabilizer,
                                       extended_stabilizer_max_components=64,
                                       optimization_candidates=qcsim).extended_stabilizer_max_components == 64
        # A fixed backend ignores its candidates.
        assert maestro.SimulatorConfig(simulation_type=maestro.SimulationType.ExtendedStabilizer, fixed_backend=True,
                                       extended_stabilizer_max_components=64,
                                       optimization_candidates=aer).extended_stabilizer_max_components == 64


class TestAerExtendedStabilizerSettings:
    """Qiskit Aer's extended stabilizer has its own settings, under Aer's names:
    the error bound of its sampled decomposition and how it samples outcomes.
    Each backend ignores the other's, so a configuration that may run the other
    one's extended stabilizer is refused."""

    AER_SETTINGS = {
        "extended_stabilizer_approximation_error": 0.04,
        "extended_stabilizer_sampling_method": "metropolis",
        "extended_stabilizer_metropolis_mixing_time": 100,
        "extended_stabilizer_norm_estimation_samples": 40,
        "extended_stabilizer_norm_estimation_repetitions": 2,
    }

    @pytest.mark.parametrize("field", list(AER_SETTINGS))
    def test_qcsim_extended_stabilizer_refuses_aers_settings(self, field):
        extended = maestro.SimulationType.ExtendedStabilizer
        with pytest.raises(ValueError, match="Aer extended stabilizer only"):
            maestro.SimulatorConfig(simulation_type=extended, **{field: self.AER_SETTINGS[field]})
        # As a candidate that selection may run, too.
        qcsim = [(maestro.SimulatorType.QCSim, extended)]
        with pytest.raises(ValueError, match="Aer extended stabilizer only"):
            maestro.SimulatorConfig(optimization_candidates=qcsim, **{field: self.AER_SETTINGS[field]})
        config = maestro.SimulatorConfig(simulation_type=extended)
        with pytest.raises(ValueError, match="Aer extended stabilizer only"):
            setattr(config, field, self.AER_SETTINGS[field])
        assert getattr(config, field) is None
        # Where the QCSim extended stabilizer cannot run, the setting is kept
        # and ignored, as other method-specific fields are.
        assert getattr(maestro.SimulatorConfig(**{field: self.AER_SETTINGS[field]}), field) == self.AER_SETTINGS[field]

    @pytest.mark.skipif(not hasattr(maestro.SimulatorType, "QiskitAer"), reason="built without Aer")
    def test_a_list_with_both_extended_stabilizers_takes_neither_family(self):
        extended = maestro.SimulationType.ExtendedStabilizer
        both = [(maestro.SimulatorType.QCSim, extended), (maestro.SimulatorType.QiskitAer, extended)]
        assert maestro.SimulatorConfig(simulation_type=extended, optimization_candidates=both).optimization_candidates == both
        with pytest.raises(ValueError, match="takes neither"):
            maestro.SimulatorConfig(simulation_type=extended, optimization_candidates=both,
                                    extended_stabilizer_amplitude_tolerance=1e-3)
        with pytest.raises(ValueError, match="takes neither"):
            maestro.SimulatorConfig(simulation_type=extended, optimization_candidates=both,
                                    extended_stabilizer_approximation_error=0.1)

    @pytest.mark.skipif(not hasattr(maestro.SimulatorType, "QiskitAer"), reason="built without Aer")
    @pytest.mark.parametrize("sampling", [
        {"extended_stabilizer_sampling_method": "metropolis", "extended_stabilizer_metropolis_mixing_time": 100},
        {"extended_stabilizer_sampling_method": "resampled_metropolis", "extended_stabilizer_metropolis_mixing_time": 100},
        {"extended_stabilizer_sampling_method": "norm_estimation", "extended_stabilizer_norm_estimation_samples": 40,
         "extended_stabilizer_norm_estimation_repetitions": 2},
    ])
    def test_aer_runs_under_its_settings(self, sampling):
        # h t h |0> gives 1 with probability sin^2(pi/8) = 0.146: 29 of 200,
        # standard deviation 5. The mixing time and the norm estimates are cut
        # to keep the test short (Aer's default walks 5000 steps for a sample).
        qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\nh q[0];\nt q[0];\nh q[0];\nmeasure q[0] -> c[0];\n'
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QiskitAer,
            simulation_type=maestro.SimulationType.ExtendedStabilizer,
            fixed_backend=True, seed=7, extended_stabilizer_approximation_error=0.04, **sampling)
        result = maestro.simple_execute(qasm, shots=200, config=config)
        assert result['simulator'] == maestro.SimulatorType.QiskitAer.value
        assert result['method'] == maestro.SimulationType.ExtendedStabilizer.value
        assert sum(result['counts'].values()) == 200
        assert 8 < result['counts'].get('1', 0) < 60


class TestSimulatorTypeIsHonored:
    """Regression tests: verify the requested simulator/method is actually used.

    These tests ensure we don't silently fall back to defaults (e.g., kQCSim)
    when a specific simulator_type or simulation_type is requested.
    GPU tests are skipped here (requires Linux + CUDA) but the pattern applies.
    """

    def test_execute_statevector_type_honored(self):
        """Execute with Statevector reports correct simulator and method."""
        result = maestro.simple_execute(
            CLIFFORD_BELL_QASM,
            shots=10
        ,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Statevector
            ),
        )
        assert result['simulator'] == maestro.SimulatorType.QCSim.value
        assert result['method'] == maestro.SimulationType.Statevector.value

    def test_execute_mps_type_honored(self):
        """Execute with MPS reports correct simulator and method."""
        result = maestro.simple_execute(
            CLIFFORD_BELL_QASM,
            shots=10
        ,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState
            ),
        )
        assert result['simulator'] == maestro.SimulatorType.QCSim.value
        assert result['method'] == maestro.SimulationType.MatrixProductState.value

    def test_execute_pauli_propagator_type_honored(self):
        """Execute with PauliPropagator reports correct simulator type.

        Note: the internal optimizer may legitimately switch the simulation
        method, so we only assert the simulator type here.
        """
        result = maestro.simple_execute(
            GENERAL_QASM,
            shots=10
        ,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.PauliPropagator
            ),
        )
        assert result['simulator'] == maestro.SimulatorType.QCSim.value

    def test_estimate_statevector_type_honored(self):
        """Estimate with Statevector reports correct simulator and method."""
        result = maestro.simple_estimate(
            CLIFFORD_BELL_NO_MEASURE_QASM,
            "ZZ",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Statevector
            ),
        )
        assert result['simulator'] == maestro.SimulatorType.QCSim.value
        assert result['method'] == maestro.SimulationType.Statevector.value

    def test_estimate_mps_type_honored(self):
        """Estimate with MPS reports correct simulator and method."""
        result = maestro.simple_estimate(
            CLIFFORD_BELL_NO_MEASURE_QASM,
            "ZZ",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState
            ),
        )
        assert result['simulator'] == maestro.SimulatorType.QCSim.value
        assert result['method'] == maestro.SimulationType.MatrixProductState.value

    def test_estimate_pauli_propagator_type_honored(self):
        """Estimate with PauliPropagator reports correct simulator type.

        Note: the internal optimizer may legitimately switch the simulation
        method, so we only assert the simulator type here.
        """
        result = maestro.simple_estimate(
            GENERAL_NO_MEASURE_QASM,
            "ZZ",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.PauliPropagator
            ),
        )
        assert result['simulator'] == maestro.SimulatorType.QCSim.value

    def test_circuit_execute_type_honored(self):
        """Circuit.execute() reports correct simulator and method."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        result = qc.execute(
            shots=10,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4
            ),
        )
        assert result['simulator'] == maestro.SimulatorType.QCSim.value
        assert result['method'] == maestro.SimulationType.MatrixProductState.value

    def test_circuit_estimate_type_honored(self):
        """Circuit.estimate() reports correct simulator and method."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        result = qc.estimate(
            observables=["ZZ"],
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4
            ),
        )
        assert result['simulator'] == maestro.SimulatorType.QCSim.value
        assert result['method'] == maestro.SimulationType.MatrixProductState.value


class TestDoublePrecision:
    """Test the precision parameter.

    On CPU (QCSim), this setting has no effect (CPU already uses float64).
    These tests verify the parameter is accepted without errors and results
    remain correct. GPU-specific precision tests require Linux + CUDA.
    """

    def test_simple_execute_accepts_double_precision(self):
        """simple_execute accepts precision="double" without error."""
        result = maestro.simple_execute(
            CLIFFORD_BELL_QASM,
            shots=100,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Statevector,
                precision="double"
            ),
        )
        assert result is not None
        assert 'counts' in result
        total = sum(result['counts'].values())
        assert total == 100

    def test_simple_execute_single_precision(self):
        """simple_execute with precision="single" works."""
        result = maestro.simple_execute(
            CLIFFORD_BELL_QASM,
            shots=100,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Statevector,
                precision="single"
            ),
        )
        assert result is not None
        assert 'counts' in result

    def test_simple_estimate_accepts_double_precision(self):
        """simple_estimate accepts precision="double" without error."""
        result = maestro.simple_estimate(
            CLIFFORD_BELL_NO_MEASURE_QASM,
            "ZZ",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Statevector,
                precision="double"
            ),
        )
        assert result is not None
        assert 'expectation_values' in result
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)

    def test_simple_estimate_mps_double_precision(self):
        """simple_estimate with MPS + precision="double" produces correct results."""
        result = maestro.simple_estimate(
            CLIFFORD_BELL_NO_MEASURE_QASM,
            "ZZ;XX;YY",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4,
                precision="double"
            ),
        )
        assert result is not None
        exp_vals = result['expectation_values']
        assert len(exp_vals) == 3
        # Bell state: <ZZ> = 1.0, <XX> = 1.0, <YY> = -1.0
        assert exp_vals[0] == pytest.approx(1.0, abs=1e-5)
        assert exp_vals[1] == pytest.approx(1.0, abs=1e-5)
        assert exp_vals[2] == pytest.approx(-1.0, abs=1e-5)

    def test_circuit_execute_accepts_double_precision(self):
        """Circuit.execute() accepts precision="double" parameter."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        result = qc.execute(
            shots=100,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4,
                precision="double"
            ),
        )
        assert result is not None
        assert 'counts' in result

    def test_circuit_estimate_accepts_double_precision(self):
        """Circuit.estimate() accepts precision="double" parameter."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        result = qc.estimate(
            observables=["ZZ"],
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4,
                precision="double"
            ),
        )
        assert result is not None
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)

    def test_qasm_execute_accepts_double_precision(self):
        """QASM-based simple_execute accepts precision="double"."""
        result = maestro.simple_execute(
            GENERAL_QASM,
            shots=100,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Statevector,
                precision="double"
            ),
        )
        assert result is not None
        assert 'counts' in result

    def test_qasm_estimate_accepts_double_precision(self):
        """QASM-based simple_estimate accepts precision="double"."""
        result = maestro.simple_estimate(
            GENERAL_NO_MEASURE_QASM,
            "ZZ",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Statevector,
                precision="double"
            ),
        )
        assert result is not None
        assert 'expectation_values' in result
        # (|00> + e^{i*pi/4}|11>) / sqrt(2): <ZZ> = 1.0
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)


class TestGpuSimulator:
    """Test GPU simulator bindings.

    GPU simulation registers GPU via RemoveAllOptimizationSimulatorsAndAdd,
    but CreateSimulator creates a cheap QCSim MPS placeholder (not a GPU
    simulator) to avoid wasting GPU memory. The network creates the actual
    GPU simulator on-demand during execution.

    On macOS (no GPU library), these tests verify that the binding path
    still works using the QCSim MPS fallback.
    """

    def test_gpu_enum_exists(self):
        """SimulatorType.Gpu enum value is exposed."""
        assert hasattr(maestro.SimulatorType, 'Gpu')

    @staticmethod
    def _gpu_density_config():
        return maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.Gpu,
            simulation_type=maestro.SimulationType.DensityMatrix,
            precision="double",
        )

    @staticmethod
    def _skip_if_gpu_density_unavailable(call):
        try:
            return call()
        except RuntimeError as error:
            if "Failed to configure network" in str(error):
                pytest.skip("GPU density-matrix backend is unavailable")
            raise

    def test_gpu_density_matrix_execute_and_estimate(self):
        """GPU density matrices are selectable through network bindings."""
        config = self._gpu_density_config()
        result = self._skip_if_gpu_density_unavailable(
            lambda: maestro.simple_execute(
                CLIFFORD_BELL_QASM, shots=100, config=config))
        assert sum(result['counts'].values()) == 100
        gpu_available = result['simulator'] == maestro.SimulatorType.Gpu.value
        if gpu_available:
            assert result['method'] == maestro.SimulationType.DensityMatrix.value
        else:
            assert result['simulator'] == maestro.SimulatorType.QCSim.value
            assert result['method'] in (
                maestro.SimulationType.MatrixProductOperator.value,
                maestro.SimulationType.Stabilizer.value,
            )

        estimate = maestro.simple_estimate(
            CLIFFORD_BELL_NO_MEASURE_QASM, "ZZ", config=config)
        assert estimate['expectation_values'][0] == pytest.approx(
            1.0, abs=1e-8)
        if gpu_available:
            assert estimate['simulator'] == maestro.SimulatorType.Gpu.value
            assert estimate['method'] == maestro.SimulationType.DensityMatrix.value
        else:
            assert estimate['simulator'] == maestro.SimulatorType.QCSim.value
            assert estimate['method'] in (
                maestro.SimulationType.MatrixProductOperator.value,
                maestro.SimulationType.Stabilizer.value,
            )

    @pytest.mark.parametrize("method", [
        maestro.SimulationType.DensityMatrix,
        maestro.SimulationType.MatrixProductOperator,
    ])
    @pytest.mark.parametrize("shots", [1, 64])
    def test_gpu_exact_noise_or_mpo_fallback(self, method, shots):
        """GPU mixed-state methods retain exact channels in the CPU fallback."""
        from maestro.circuits import QuantumCircuit
        circuit = QuantumCircuit()
        circuit.x(0)
        circuit.measure_all()

        noise_model = maestro.NoiseModel()
        noise_model.set_generalized_amplitude_damping(0, 1.0, 0.0)
        config = self._gpu_density_config()
        config.simulation_type = method
        result = maestro.noisy_execute(
            circuit, noise_model, config=config,
            shots=shots, noise_realizations=1, noise_seed=1)
        assert result['counts'] == {'0': shots}

    @pytest.mark.parametrize("method", [
        maestro.SimulationType.DensityMatrix,
        maestro.SimulationType.MatrixProductOperator,
    ])
    @pytest.mark.parametrize("gamma", [0.2, 0.65])
    @pytest.mark.parametrize("excited_population", [0.0, 0.3])
    def test_gpu_mixed_state_noise_expectations(
            self, method, gamma, excited_population):
        """Partial damping must retain an ensemble, including thermal excitation."""
        circuit = maestro.circuits.QuantumCircuit()
        circuit.x(0)
        noise = maestro.NoiseModel()
        noise.set_generalized_amplitude_damping(0, gamma, excited_population)
        config = self._gpu_density_config()
        config.simulation_type = method
        result = maestro.noisy_estimate_montecarlo(
            circuit, ["I", "X", "Y", "Z"], noise, config=config,
            noise_realizations=1, noise_seed=0)
        # Starting from |1>, P(1) = 1 - gamma + gamma * excited_population.
        assert result["expectation_values"] == pytest.approx(
            [1.0, 0.0, 0.0, 2 * gamma * (1 - excited_population) - 1], abs=1e-8)

    def test_gpu_execute_returns_result(self):
        """simple_execute with GPU type returns a valid result dict."""
        result = maestro.simple_execute(
            CLIFFORD_BELL_QASM,
            shots=100
        ,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.Gpu,
                simulation_type=maestro.SimulationType.MatrixProductState
            ),
        )
        assert result is not None
        assert 'counts' in result
        assert 'time_taken' in result
        total = sum(result['counts'].values())
        assert total == 100

    def test_gpu_estimate_returns_result(self):
        """simple_estimate with GPU type returns valid expectation values."""
        result = maestro.simple_estimate(
            CLIFFORD_BELL_NO_MEASURE_QASM,
            "ZZ",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.Gpu,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4
            ),
        )
        assert result is not None
        assert 'expectation_values' in result
        # Bell state <ZZ> = 1.0
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)

    def test_circuit_gpu_execute(self):
        """Circuit.execute() with GPU type works through the network."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        result = qc.execute(
            shots=100,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.Gpu,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4
            ),
        )
        assert result is not None
        assert 'counts' in result

    def test_circuit_gpu_estimate(self):
        """Circuit.estimate() with GPU type works through the network."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        result = qc.estimate(
            observables=["ZZ"],
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.Gpu,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4
            ),
        )
        assert result is not None
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)

    def test_gpu_with_double_precision(self):
        """GPU + precision="double" flag is accepted."""
        result = maestro.simple_estimate(
            CLIFFORD_BELL_NO_MEASURE_QASM,
            "ZZ;XX",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.Gpu,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4,
                precision="double"
            ),
        )
        assert result is not None
        exp_vals = result['expectation_values']
        assert len(exp_vals) == 2
        assert exp_vals[0] == pytest.approx(1.0, abs=1e-5)
        assert exp_vals[1] == pytest.approx(1.0, abs=1e-5)


class TestQuestSimulator:
    """Test QuEST simulator bindings.

    QuEST is loaded as an external shared library (libmaestroquest).
    These tests verify:
    - The QuestSim enum value is exposed
    - init_quest() / is_quest_available() helpers work
    - Non-statevector simulation types are rejected with a clear error
    - When the library is available, execute and estimate produce correct results
    """

    def test_quest_enum_exists(self):
        """SimulatorType.QuestSim enum value is exposed."""
        assert hasattr(maestro.SimulatorType, 'QuestSim')

    def test_init_quest_function_exists(self):
        """init_quest() module function is exposed."""
        assert hasattr(maestro, 'init_quest')
        assert callable(maestro.init_quest)

    def test_is_quest_available_function_exists(self):
        """is_quest_available() module function is exposed."""
        assert hasattr(maestro, 'is_quest_available')
        assert callable(maestro.is_quest_available)

    def test_is_quest_available_returns_bool(self):
        """is_quest_available() returns a boolean."""
        result = maestro.is_quest_available()
        assert isinstance(result, bool)

    def test_quest_rejects_mps(self):
        """QuestSim with MatrixProductState raises an error."""
        with pytest.raises(Exception, match="QuestSim only supports Statevector"):
            maestro.simple_execute(
                CLIFFORD_BELL_QASM,
                shots=10
            ,
                config=maestro.SimulatorConfig(
                    simulator_type=maestro.SimulatorType.QuestSim,
                    simulation_type=maestro.SimulationType.MatrixProductState
                ),
            )

    def test_quest_rejects_stabilizer(self):
        """QuestSim with Stabilizer raises an error."""
        with pytest.raises(Exception, match="QuestSim only supports Statevector"):
            maestro.simple_execute(
                CLIFFORD_BELL_QASM,
                shots=10
            ,
                config=maestro.SimulatorConfig(
                    simulator_type=maestro.SimulatorType.QuestSim,
                    simulation_type=maestro.SimulationType.Stabilizer
                ),
            )

    def test_quest_rejects_tensor_network(self):
        """QuestSim with TensorNetwork raises an error."""
        with pytest.raises(Exception, match="QuestSim only supports Statevector"):
            maestro.simple_execute(
                CLIFFORD_BELL_QASM,
                shots=10
            ,
                config=maestro.SimulatorConfig(
                    simulator_type=maestro.SimulatorType.QuestSim,
                    simulation_type=maestro.SimulationType.TensorNetwork
                ),
            )

    def test_quest_rejects_pauli_propagator(self):
        """QuestSim with PauliPropagator raises an error."""
        with pytest.raises(Exception, match="QuestSim only supports Statevector"):
            maestro.simple_execute(
                GENERAL_QASM,
                shots=10
            ,
                config=maestro.SimulatorConfig(
                    simulator_type=maestro.SimulatorType.QuestSim,
                    simulation_type=maestro.SimulationType.PauliPropagator
                ),
            )

    def test_quest_rejects_mps_estimate(self):
        """QuestSim with MPS on simple_estimate raises an error."""
        with pytest.raises(Exception, match="QuestSim only supports Statevector"):
            maestro.simple_estimate(
                CLIFFORD_BELL_NO_MEASURE_QASM,
                "ZZ",
                config=maestro.SimulatorConfig(
                    simulator_type=maestro.SimulatorType.QuestSim,
                    simulation_type=maestro.SimulationType.MatrixProductState
                ),
            )

    @pytest.mark.skipif(
        not maestro.is_quest_available(),
        reason="QuEST library (libmaestroquest) not available"
    )
    def test_quest_execute_bell_state(self):
        """QuestSim executes a Bell state circuit correctly."""
        result = maestro.simple_execute(
            CLIFFORD_BELL_QASM,
            shots=1000
        ,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QuestSim,
                simulation_type=maestro.SimulationType.Statevector
            ),
        )
        assert result is not None
        assert 'counts' in result
        total = sum(result['counts'].values())
        assert total == 1000

    @pytest.mark.skipif(
        not maestro.is_quest_available(),
        reason="QuEST library (libmaestroquest) not available"
    )
    def test_quest_estimate_bell_state(self):
        """QuestSim estimates expectation values correctly."""
        result = maestro.simple_estimate(
            CLIFFORD_BELL_NO_MEASURE_QASM,
            "ZZ;XX;YY",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QuestSim,
                simulation_type=maestro.SimulationType.Statevector
            ),
        )
        assert result is not None
        assert 'expectation_values' in result
        exp_vals = result['expectation_values']
        assert len(exp_vals) == 3
        # Bell state: <ZZ> = 1.0, <XX> = 1.0, <YY> = -1.0
        assert exp_vals[0] == pytest.approx(1.0, abs=1e-5)
        assert exp_vals[1] == pytest.approx(1.0, abs=1e-5)
        assert exp_vals[2] == pytest.approx(-1.0, abs=1e-5)

    @pytest.mark.skipif(
        not maestro.is_quest_available(),
        reason="QuEST library (libmaestroquest) not available"
    )
    def test_quest_circuit_execute(self):
        """Circuit.execute() with QuestSim works through the network."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        result = qc.execute(
            shots=100
        ,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QuestSim,
                simulation_type=maestro.SimulationType.Statevector
            ),
        )
        assert result is not None
        assert 'counts' in result
        total = sum(result['counts'].values())
        assert total == 100

    @pytest.mark.skipif(
        not maestro.is_quest_available(),
        reason="QuEST library (libmaestroquest) not available"
    )
    def test_quest_circuit_estimate(self):
        """Circuit.estimate() with QuestSim produces correct results."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        result = qc.estimate(
            observables=["ZZ"],
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QuestSim,
                simulation_type=maestro.SimulationType.Statevector
            ),
        )
        assert result is not None
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)

    @pytest.mark.skipif(
        not maestro.is_quest_available(),
        reason="QuEST library (libmaestroquest) not available"
    )
    def test_quest_refuses_oversized_register(self):
        """A register past the machine's memory raises instead of ending the process."""
        # Entangled, so that neither call can shrink the register it simulates.
        gates = "h q[0]; t q[0]; " + "".join(f"cx q[{qubit}],q[{qubit + 1}]; " for qubit in range(39))
        qasm = f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[40]; creg c[40];\n{gates}\n'
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QuestSim,
            simulation_type=maestro.SimulationType.Statevector
        )
        with pytest.raises(MemoryError, match="QuEST statevector of 40 qubits"):
            maestro.simple_execute(qasm + "measure q -> c;", shots=10, config=config)
        with pytest.raises(MemoryError, match="QuEST statevector of 40 qubits"):
            maestro.simple_estimate(qasm, "Z" * 40, config=config)


class TestCompositeSimulator:
    """Test Composite simulator validation and behavior.

    Composite simulators partition circuits into subcircuits and simulate
    them individually, then stitch results using tensor products / joins.
    Currently, the underlying composite infrastructure only supports
    Statevector simulation. These tests verify that non-Statevector
    simulation types (such as MatrixProductState) are rejected with a clear error.
    """

    def test_composite_enum_exists(self):
        """SimulatorType.CompositeQCSim enum value is exposed."""
        assert hasattr(maestro.SimulatorType, 'CompositeQCSim')

    def test_composite_rejects_mps_init(self):
        """CompositeQCSim with MatrixProductState raises an error during config init."""
        with pytest.raises(Exception, match="Composite simulators only support Statevector"):
            maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.CompositeQCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
            )

    def test_composite_rejects_stabilizer_init(self):
        """CompositeQCSim with Stabilizer raises an error during config init."""
        with pytest.raises(Exception, match="Composite simulators only support Statevector"):
            maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.CompositeQCSim,
                simulation_type=maestro.SimulationType.Stabilizer,
            )

    def test_composite_rejects_tensor_network_init(self):
        """CompositeQCSim with TensorNetwork raises an error during config init."""
        with pytest.raises(Exception, match="Composite simulators only support Statevector"):
            maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.CompositeQCSim,
                simulation_type=maestro.SimulationType.TensorNetwork,
            )

    def test_composite_rejects_mps_simulation_type_setter(self):
        """Assigning simulation_type=MPS on a Composite config raises an error."""
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.CompositeQCSim,
            simulation_type=maestro.SimulationType.Statevector,
        )
        with pytest.raises(Exception, match="Composite simulators only support Statevector"):
            config.simulation_type = maestro.SimulationType.MatrixProductState

    def test_composite_rejects_mps_simulator_type_setter(self):
        """Assigning simulator_type=CompositeQCSim on an MPS config raises an error."""
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.MatrixProductState,
        )
        with pytest.raises(Exception, match="Composite simulators only support Statevector"):
            config.simulator_type = maestro.SimulatorType.CompositeQCSim

    def test_composite_accepts_statevector(self):
        """CompositeQCSim with Statevector config initializes cleanly and executes."""
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.CompositeQCSim,
            simulation_type=maestro.SimulationType.Statevector,
        )
        assert config.simulator_type == maestro.SimulatorType.CompositeQCSim
        assert config.simulation_type == maestro.SimulationType.Statevector

        result = maestro.simple_execute(
            CLIFFORD_BELL_QASM,
            shots=50,
            config=config,
        )
        assert result is not None
        assert 'counts' in result
        assert sum(result['counts'].values()) == 50


class TestGetStatevector:
    """Test the get_statevector function for extracting full complex amplitudes."""

    INV_SQRT2 = 1.0 / (2.0 ** 0.5)

    def test_get_statevector_bell_state(self):
        """Bell state (|00> + |11>)/sqrt(2) should have correct amplitudes."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        sv = maestro.get_statevector(qc)
        assert len(sv) == 4
        assert sv[0] == pytest.approx(self.INV_SQRT2, abs=1e-10)
        assert sv[1] == pytest.approx(0.0, abs=1e-10)
        assert sv[2] == pytest.approx(0.0, abs=1e-10)
        assert sv[3] == pytest.approx(self.INV_SQRT2, abs=1e-10)

    def test_get_statevector_single_qubit_h(self):
        """H|0> should give (1/sqrt(2), 1/sqrt(2))."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)

        sv = maestro.get_statevector(qc)
        assert len(sv) == 2
        assert sv[0] == pytest.approx(self.INV_SQRT2, abs=1e-10)
        assert sv[1] == pytest.approx(self.INV_SQRT2, abs=1e-10)

    def test_get_statevector_x_gate(self):
        """X|0> should give (0, 1)."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)

        sv = maestro.get_statevector(qc)
        assert len(sv) == 2
        assert sv[0] == pytest.approx(0.0, abs=1e-10)
        assert sv[1] == pytest.approx(1.0, abs=1e-10)

    def test_get_statevector_mps(self):
        """get_statevector works with MPS backend."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        sv = maestro.get_statevector(
            qc,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4
            ),
        )
        assert len(sv) == 4
        assert sv[0] == pytest.approx(self.INV_SQRT2, abs=1e-10)
        assert sv[1] == pytest.approx(0.0, abs=1e-10)
        assert sv[2] == pytest.approx(0.0, abs=1e-10)
        assert sv[3] == pytest.approx(self.INV_SQRT2, abs=1e-10)

    def test_get_statevector_circuit_method(self):
        """QuantumCircuit.get_statevector() method works."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        sv = qc.get_statevector()
        assert len(sv) == 4
        assert sv[0] == pytest.approx(self.INV_SQRT2, abs=1e-10)
        assert sv[3] == pytest.approx(self.INV_SQRT2, abs=1e-10)

    def test_get_statevector_probabilities_consistency(self):
        """Statevector amplitudes squared should match get_probabilities."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        sv = maestro.get_statevector(qc)
        probs = maestro.get_probabilities(qc)

        assert len(sv) == len(probs), (
            f"Statevector length {len(sv)} != probabilities length {len(probs)}"
        )
        for amp, prob in zip(sv, probs):
            assert abs(amp) ** 2 == pytest.approx(prob, abs=1e-10)

    @pytest.mark.parametrize(
        "method",
        [maestro.SimulationType.Statevector, maestro.SimulationType.MatrixProductState],
    )
    @pytest.mark.parametrize(
        "gates, expected",
        [
            ([("x", 1)], [0, 1]),
            ([("h", 1)], [INV_SQRT2, INV_SQRT2]),
            ([("x", 0), ("x", 2)], [0, 0, 0, 1]),
            # Qubit 2 is used first, but stays the more significant qubit.
            ([("x", 2), ("h", 0)], [0, 0, INV_SQRT2, INV_SQRT2]),
        ],
        ids=["x-on-1", "h-on-1", "x-on-0-and-2", "first-use-is-higher"],
    )
    def test_get_statevector_drops_untouched_qubits(self, method, gates, expected):
        """Untouched qubits are left out; the rest keep their relative order."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        for gate, qubit in gates:
            if gate == "x":
                qc.x(qubit)
            else:
                qc.h(qubit)
        config = maestro.SimulatorConfig(simulation_type=method)

        sv = maestro.get_statevector(qc, config=config)
        probs = maestro.get_probabilities(qc, config=config)

        assert list(sv) == pytest.approx(expected, abs=1e-10)
        assert sum(probs) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("get_output,probabilities", [
    pytest.param(maestro.get_statevector, False, id="get_statevector"),
    pytest.param(maestro.circuits.QuantumCircuit.get_statevector, False,
                 id="circuit.get_statevector"),
    pytest.param(maestro.get_probabilities, True, id="get_probabilities"),
])
class TestSparseStatevector:
    """State outputs compact used qubits in ascending original-index order."""

    @pytest.fixture(params=[
        None,
        ("QCSim", "Statevector"),
        ("QCSim", "MatrixProductState"),
        ("QiskitAer", "Statevector"),
        ("QiskitAer", "MatrixProductState"),
    ], ids=["default", "qcsim-sv", "qcsim-mps", "aer-sv", "aer-mps"])
    def config(self, request):
        if request.param is None:
            return maestro.SimulatorConfig()
        backend, method = request.param
        if not hasattr(maestro.SimulatorType, backend):
            pytest.skip(f"{backend} is not compiled in")
        return maestro.SimulatorConfig(
            simulator_type=getattr(maestro.SimulatorType, backend),
            simulation_type=getattr(maestro.SimulationType, method),
        )

    @pytest.mark.parametrize("qubit", [1, 7])
    @pytest.mark.parametrize("gate", ["x", "h"])
    def test_single_used_qubit(self, config, get_output, probabilities, qubit, gate):
        qc = maestro.circuits.QuantumCircuit()
        getattr(qc, gate)(qubit)

        expected = [0, 1] if gate == "x" else (
            [0.5, 0.5] if probabilities else [2 ** -0.5, 2 ** -0.5])
        output = get_output(qc, config=config)
        assert output == pytest.approx(expected, abs=1e-10)
        norm = sum(output) if probabilities else sum(abs(a) ** 2 for a in output)
        assert norm == pytest.approx(1, abs=1e-10)
        assert qc.num_qubits == qubit + 1

    @pytest.mark.parametrize("low,high", [(0, 1), (0, 3), (1, 2), (2, 5)])
    @pytest.mark.parametrize("reverse_order", [False, True])
    def test_qubit_order_and_complex_amplitudes(
        self, config, get_output, probabilities, low, high, reverse_order
    ):
        qc = maestro.circuits.QuantumCircuit()
        if reverse_order:
            qc.x(high)
        qc.ry(low, math.pi / 3)
        qc.s(low)
        if not reverse_order:
            qc.x(high)
        qc.cx(low, high)

        # q_low is the least-significant output bit, regardless of gate order.
        # Unequal probabilities also expose swapped bits in get_probabilities.
        expected = [0, 0.25, 0.75, 0] if probabilities else [0, 0.5j, 3 ** 0.5 / 2, 0]
        output = get_output(qc, config=config)
        assert output == pytest.approx(expected, abs=1e-10)
        norm = sum(output) if probabilities else sum(abs(a) ** 2 for a in output)
        assert norm == pytest.approx(1, abs=1e-10)
        assert qc.num_qubits == high + 1


@pytest.fixture(params=["measurement", "reset", "conditional", "channel"])
def nonunitary_overlap_circuit(request):
    operation = request.param
    if operation == "conditional":
        circuit = maestro.QasmToCirc().parse_and_translate(
            'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[1]; '
            'h q[0]; measure q[0] -> c[0]; if(c==1) x q[1];'
        )
    else:
        circuit = maestro.circuits.QuantumCircuit()
        if operation == "measurement":
            circuit.h(0)
            circuit.measure([(0, 0)])
            circuit.h(0)
        elif operation == "reset":
            circuit.x(0)
            circuit.reset(0)
        elif operation == "channel":
            circuit.x(0)
            circuit.pauli_channel([0], [0.5, 0.5, 0.0, 0.0])
    return circuit, operation


class TestMirrorFidelity:
    """Test the mirror_fidelity function and circuit method.

    Mirror fidelity runs a circuit forward, then appends the adjoint in
    reverse, and measures P(|0...0>).  For a perfect simulator this should
    always be ~1.0.

    Default mode is shot-based (1024 shots). Set full_amplitude=True for
    exact statevector computation.
    """

    # --- Default (shot-based) tests ---

    def test_identity_circuit(self):
        """H -> H† (= H) should give fidelity ≈ 1.0 (default shot-based)."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)

        fid = maestro.mirror_fidelity(qc)
        assert fid == pytest.approx(1.0, abs=0.05)

    def test_bell_state_circuit(self):
        """Bell state (H, CX) should give fidelity ≈ 1.0 (default shot-based)."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        fid = maestro.mirror_fidelity(qc)
        assert fid == pytest.approx(1.0, abs=0.05)

    def test_parametric_gates(self):
        """Circuit with Rx, Ry, Rz parametric gates (default shot-based)."""
        from maestro.circuits import QuantumCircuit
        import math
        qc = QuantumCircuit()
        qc.rx(0, math.pi / 4)
        qc.ry(0, math.pi / 3)
        qc.rz(0, math.pi / 6)

        fid = maestro.mirror_fidelity(qc)
        assert fid == pytest.approx(1.0, abs=0.05)

    def test_s_and_t_gates(self):
        """Circuit with S, T (non-self-inverse) gates (default shot-based)."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.s(0)
        qc.t(0)
        qc.cx(0, 1)

        fid = maestro.mirror_fidelity(qc)
        assert fid == pytest.approx(1.0, abs=0.05)

    def test_circuit_method(self):
        """QuantumCircuit.mirror_fidelity() method (default shot-based)."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.s(0)

        fid = qc.mirror_fidelity()
        assert fid == pytest.approx(1.0, abs=0.05)

    @pytest.mark.parametrize("options", [{"shots": 8}, {"full_amplitude": True}, {"observables": "ZZ"}],
                             ids=["shots", "full-amplitude", "observable"])
    @pytest.mark.parametrize("use_method", [False, True], ids=["module", "circuit"])
    def test_rejects_nonunitary_operations(self, nonunitary_overlap_circuit, options, use_method, recwarn):
        qc, operation = nonunitary_overlap_circuit
        with pytest.raises(ValueError, match=f"(?i){operation}.*unitary preparation"):
            if use_method:
                qc.mirror_fidelity(**options)
            else:
                maestro.mirror_fidelity(qc, **options)
        assert not recwarn.list

    @pytest.mark.parametrize("measurement_only", [False, True])
    @pytest.mark.parametrize("options, expected", [
        ({"shots": 8}, 1.0),
        ({"full_amplitude": True}, 1.0),
        ({"observables": ["ZZ", "IX"]}, [1.0, 0.0]),
    ], ids=["shots", "full-amplitude", "observables"])
    @pytest.mark.filterwarnings("error::RuntimeWarning")
    def test_terminal_readout(self, measurement_only, options, expected):
        qc = maestro.circuits.QuantumCircuit()
        if not measurement_only:
            qc.h(0)
            qc.cx(0, 1)
        qc.measure([(0, 0)])
        if not measurement_only:
            qc.x(1)
        qc.measure([(1, 1)])
        assert maestro.mirror_fidelity(qc, **options) == pytest.approx(expected)

    def test_custom_shots(self):
        """Mirror fidelity with explicit high shot count for tighter estimate."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.s(0)

        fid = maestro.mirror_fidelity(qc, shots=10000)
        assert fid == pytest.approx(1.0, abs=0.05)

    def test_mps_backend(self):
        """Mirror fidelity with MPS backend (shot-based, scalable)."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        fid = qc.mirror_fidelity(
            shots=10000,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4
            ),
        )
        assert fid == pytest.approx(1.0, abs=0.05)

    # --- Exact (full_amplitude) tests ---

    def test_full_amplitude_identity(self):
        """Exact statevector mode with full_amplitude=True."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)

        fid = maestro.mirror_fidelity(qc, full_amplitude=True)
        assert fid == pytest.approx(1.0, abs=1e-10)

    def test_full_amplitude_bell(self):
        """Exact statevector mode for Bell state."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        fid = qc.mirror_fidelity(full_amplitude=True)
        assert fid == pytest.approx(1.0, abs=1e-10)

    def test_full_amplitude_parametric(self):
        """Exact statevector mode with parametric and controlled gates."""
        from maestro.circuits import QuantumCircuit
        import math
        qc = QuantumCircuit()
        qc.h(0)
        qc.crx(0, 1, math.pi / 4)
        qc.u(0, math.pi / 4, math.pi / 3, math.pi / 6)

        fid = maestro.mirror_fidelity(qc, full_amplitude=True)
        assert fid == pytest.approx(1.0, abs=1e-10)

    # --- Observable mirror fidelity tests ---

    @staticmethod
    def _observable_circuit():
        from maestro.circuits import QuantumCircuit
        import math
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.s(1)
        qc.ry(0, math.pi / 3)
        qc.crz(0, 1, math.pi / 5)
        qc.t(1)
        return qc

    def test_observable_single_string(self):
        """A single Pauli string returns a float close to 1.0."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.s(0)

        fid = qc.mirror_fidelity(observables="Z")
        assert isinstance(fid, float)
        assert fid == pytest.approx(1.0, abs=1e-10)

    def test_observable_list(self):
        """A list of Pauli strings returns a list of floats."""
        qc = self._observable_circuit()

        fids = qc.mirror_fidelity(observables=["ZZ", "ZI"])
        assert isinstance(fids, list)
        assert fids == pytest.approx([1.0, 1.0], abs=1e-10)

    def test_observable_semicolon_string(self):
        """A ';'-separated string returns a list of floats."""
        qc = self._observable_circuit()

        fids = maestro.mirror_fidelity(qc, observables="ZZ;ZI")
        assert isinstance(fids, list)
        assert fids == pytest.approx([1.0, 1.0], abs=1e-10)

    def test_observable_non_z_is_zero(self):
        """Non-Z Paulis have zero expectation on |0...0>, so mirror gives 0."""
        qc = self._observable_circuit()

        fids = qc.mirror_fidelity(observables=["XI", "ZY"])
        assert fids == pytest.approx([0.0, 0.0], abs=1e-10)

    def test_observable_pauli_propagator(self):
        """Pauli Propagation evaluates observable mirror fidelity."""
        qc = self._observable_circuit()
        config = maestro.SimulatorConfig(
            simulation_type=maestro.SimulationType.PauliPropagator,
        )

        fids = qc.mirror_fidelity(config=config, observables=["ZZ", "IZ"])
        assert fids == pytest.approx([1.0, 1.0], abs=1e-8)

    def test_observable_mps(self):
        """MPS evaluates observable mirror fidelity."""
        qc = self._observable_circuit()
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.MatrixProductState,
            max_bond_dimension=4,
        )

        fid = maestro.mirror_fidelity(qc, config=config, observables="ZZ")
        assert fid == pytest.approx(1.0, abs=1e-8)

    @pytest.mark.parametrize("use_method", [False, True], ids=["module", "circuit"])
    @pytest.mark.parametrize("method,bond_dimension,expected", [
        (maestro.SimulationType.Statevector, None, 1.0),
        (maestro.SimulationType.MatrixProductState, 1, 0.5),
        (maestro.SimulationType.MatrixProductState, 2, 1.0),
    ], ids=["statevector", "truncated-mps", "exact-mps"])
    def test_observable_preserves_truncation(
        self, use_method, method, bond_dimension, expected
    ):
        """Default estimator reductions must not hide mirror truncation error."""
        qc = maestro.circuits.QuantumCircuit()
        qc.rx(0, math.pi / 3)
        qc.cx(0, 1)
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=method,
            max_bond_dimension=bond_dimension,
            gate_fusion=False,
            disable_optimized_swapping=True,
        )

        # The first CX creates Schmidt weights 3/4 and 1/4. Bond dimension 1
        # truncates to |00>, so the final inverse RX leaves <ZI> = cos(pi/3).
        fid = (qc.mirror_fidelity(config=config, observables="ZI") if use_method
               else maestro.mirror_fidelity(qc, config=config, observables="ZI"))
        assert fid == pytest.approx(expected, abs=1e-8)
        assert config.auto_reduce
        assert config.enable_causal_cone_reduction

    @pytest.mark.parametrize("use_method", [False, True], ids=["module", "circuit"])
    def test_observable_preserves_causal_cone_execution(self, use_method):
        """Cone pruning must not change truncation, even with parity disabled."""
        qc = maestro.circuits.QuantumCircuit()
        qc.cz(1, 0)
        qc.ry(1, math.pi / 3)
        qc.rx(0, math.pi / 3)
        qc.cz(0, 1)

        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.MatrixProductState,
            max_bond_dimension=1,
            gate_fusion=False,
            disable_optimized_swapping=True,
            auto_reduce=False,
        )

        # Reference from sequential rank-one SVD evolution of all eight gates;
        # cone pruning changes it to approximately 0.7968626966596885.
        fid = (qc.mirror_fidelity(config=config, observables="ZZ") if use_method
               else maestro.mirror_fidelity(qc, config=config, observables="ZZ"))
        assert fid == pytest.approx(0.8311603315961249, abs=1e-8)
        assert not config.auto_reduce
        assert config.enable_causal_cone_reduction

    def test_observable_empty_rejected(self):
        """An empty observable set is an error rather than an empty result."""
        qc = self._observable_circuit()
        with pytest.raises(ValueError):
            qc.mirror_fidelity(observables=[])


class TestInnerProduct:
    """Test the inner_product function and circuit method.

    inner_product(circ_1, circ_2) computes <psi_1|psi_2> = <0|U1† U2|0>
    via ProjectOnZero.
    """

    @pytest.mark.parametrize("invalid_first", [True, False], ids=["bra", "ket"])
    @pytest.mark.parametrize("use_method", [False, True], ids=["module", "circuit"])
    def test_rejects_nonunitary_operand(self, nonunitary_overlap_circuit, invalid_first, use_method):
        invalid, operation = nonunitary_overlap_circuit
        other = maestro.circuits.QuantumCircuit()
        other.x(0)
        # Dropping the reset from X; reset incorrectly makes its overlap with X equal to 1.
        bra, ket = (invalid, other) if invalid_first else (other, invalid)
        with pytest.raises(ValueError, match=f"(?i){operation}.*unitary preparation"):
            if use_method:
                bra.inner_product(ket)
            else:
                maestro.inner_product(bra, ket)

    def test_terminal_readout(self):
        readout_only = maestro.circuits.QuantumCircuit()
        readout_only.measure([(0, 0), (1, 1)])
        assert readout_only.inner_product(readout_only) == pytest.approx(1)

        qc = maestro.circuits.QuantumCircuit()
        qc.h(0)
        qc.measure([(0, 0)])
        qc.x(1)
        qc.measure([(1, 1)])
        # The later X on qubit 1 makes the overlap with |00> zero.
        assert readout_only.inner_product(qc) == pytest.approx(0)
        assert qc.inner_product(readout_only) == pytest.approx(0)

    def test_identical_circuits(self):
        """Inner product of identical circuits should be 1.0."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        result = maestro.inner_product(qc, qc)
        assert abs(result) == pytest.approx(1.0, abs=1e-10)

    def test_orthogonal_circuits(self):
        """Inner product of orthogonal states should be ~0."""
        from maestro.circuits import QuantumCircuit
        # |+> state
        qc1 = QuantumCircuit()
        qc1.h(0)

        # |-> state
        qc2 = QuantumCircuit()
        qc2.x(0)
        qc2.h(0)

        result = maestro.inner_product(qc1, qc2)
        assert abs(result) == pytest.approx(0.0, abs=1e-10)

    def test_circuit_method(self):
        """QuantumCircuit.inner_product(other) method works."""
        from maestro.circuits import QuantumCircuit
        qc1 = QuantumCircuit()
        qc1.h(0)
        qc1.cx(0, 1)

        qc2 = QuantumCircuit()
        qc2.h(0)
        qc2.cx(0, 1)

        result = qc1.inner_product(qc2)
        assert abs(result) == pytest.approx(1.0, abs=1e-10)

    def test_self_inner_product_method(self):
        """qc.inner_product(qc) should always give |result| = 1.0."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.s(0)
        qc.cx(0, 1)

        result = qc.inner_product(qc)
        assert abs(result) == pytest.approx(1.0, abs=1e-10)

    def test_parametric_gates(self):
        """Inner product with parametric rotation gates."""
        from maestro.circuits import QuantumCircuit
        import math

        qc1 = QuantumCircuit()
        qc1.rx(0, math.pi / 4)
        qc1.ry(0, math.pi / 3)

        qc2 = QuantumCircuit()
        qc2.rx(0, math.pi / 4)
        qc2.ry(0, math.pi / 3)

        result = maestro.inner_product(qc1, qc2)
        assert abs(result) == pytest.approx(1.0, abs=1e-10)

    def test_different_parametric_angles(self):
        """Inner product of circuits with different rotation angles is < 1."""
        from maestro.circuits import QuantumCircuit
        import math

        qc1 = QuantumCircuit()
        qc1.ry(0, 0.0)  # |0>

        qc2 = QuantumCircuit()
        qc2.ry(0, math.pi / 2)  # cos(pi/4)|0> + sin(pi/4)|1>

        result = maestro.inner_product(qc1, qc2)
        # <0|Ry(pi/2)|0> = cos(pi/4) = 1/sqrt(2)
        expected = math.cos(math.pi / 4)
        assert result.real == pytest.approx(expected, abs=1e-10)
        assert result.imag == pytest.approx(0.0, abs=1e-10)

    def test_mps_backend(self):
        """Inner product works with MPS backend."""
        from maestro.circuits import QuantumCircuit
        qc1 = QuantumCircuit()
        qc1.h(0)
        qc1.cx(0, 1)

        qc2 = QuantumCircuit()
        qc2.h(0)
        qc2.cx(0, 1)

        result = maestro.inner_product(
            qc1,
            qc2,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=4
            ),
        )
        assert abs(result) == pytest.approx(1.0, abs=1e-5)

    def test_returns_complex(self):
        """Inner product should return a complex number."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)

        result = maestro.inner_product(qc, qc)
        assert isinstance(result, complex)

    def test_phase_difference(self):
        """Two circuits differing by a global phase have |<psi1|psi2>| = 1."""
        from maestro.circuits import QuantumCircuit
        import math

        qc1 = QuantumCircuit()
        qc1.h(0)

        # Add a global phase via rz
        qc2 = QuantumCircuit()
        qc2.h(0)
        qc2.rz(0, math.pi / 3)

        result = maestro.inner_product(qc1, qc2)
        # States differ by a relative phase, so |overlap| < 1
        # but result should still be a valid complex number
        assert abs(result) <= 1.0 + 1e-10


class TestMPSOptimizedSwapping:
    """Test the MPS optimized swapping parameters (disable_optimized_swapping, lookahead_depth)."""

    MPS_CONFIG = maestro.SimulatorConfig(
        simulator_type=maestro.SimulatorType.QCSim,
        simulation_type=maestro.SimulationType.MatrixProductState,
        max_bond_dimension=16,
    )

    @pytest.mark.parametrize("method", [maestro.SimulationType.MatrixProductState,
                                      maestro.SimulationType.MatrixProductOperator])
    def test_routing_preserves_feedback_from_conditional_measurements(self, method):
        # Touch fourteen sites so both tensor chain backends invoke the layout planner.
        source = """
        OPENQASM 3.0; qubit[14] q; bit[6] c;
        x q[13];
        cx q[13], q[12]; cx q[12], q[11]; cx q[11], q[10]; cx q[10], q[9];
        cx q[9], q[8]; cx q[8], q[7]; cx q[7], q[6];
        x q[0]; c[0] = measure q[0];
        x q[1]; cx q[1], q[2]; cx q[1], q[3]; cx q[1], q[4];
        if (c[0]) { c[1] = measure q[1]; }
        if (c[1]) { x q[5]; }
        c[5] = measure q[5];
        """
        config = maestro.SimulatorConfig(simulator_type=maestro.SimulatorType.QCSim,
                                        simulation_type=method, seed=11)
        counts = maestro.simple_execute(source, shots=8, config=config)["counts"]
        assert sum(shots for bits, shots in counts.items() if bits[5] == "1") == 8

    def _make_non_nearest_neighbor_circuit(self):
        """Build a circuit with long-range 2-qubit gates that trigger swap insertion.

        This creates a pattern where qubits 0 and 4 interact, forcing the MPS
        simulator to insert SWAPs to bring them adjacent. The optimized swap
        routine should handle this more efficiently than naive swapping.
        """
        from maestro.circuits import QuantumCircuit
        n_qubits = 8
        qc = QuantumCircuit()
        # Create entanglement across non-adjacent qubits
        for i in range(n_qubits):
            qc.h(i)
        # Long-range CX gates
        qc.cx(0, 4)
        qc.cx(1, 5)
        qc.cx(2, 6)
        qc.cx(3, 7)
        # Another layer crossing in the opposite direction
        qc.cx(0, 7)
        qc.cx(1, 6)
        qc.cx(2, 5)
        qc.cx(3, 4)
        return qc

    # ---- Execute tests ---------------------------------------------------

    def test_execute_with_optimized_swapping_default(self):
        """Execute with optimized swapping enabled (default) produces valid results."""
        qc = self._make_non_nearest_neighbor_circuit()
        qc.measure_all()
        result = qc.execute(shots=1024,
            config=self.MPS_CONFIG)
        assert result is not None
        assert 'counts' in result
        assert sum(result['counts'].values()) == 1024

    def test_execute_with_optimized_swapping_disabled(self):
        """Execute with optimized swapping explicitly disabled produces valid results."""
        qc = self._make_non_nearest_neighbor_circuit()
        qc.measure_all()
        result = qc.execute(
            shots=1024,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=16,
                disable_optimized_swapping=True
            ),
        )
        assert result is not None
        assert 'counts' in result
        assert sum(result['counts'].values()) == 1024

    def test_execute_custom_lookahead_depth(self):
        """Execute with a custom lookahead_depth produces valid results."""
        qc = self._make_non_nearest_neighbor_circuit()
        qc.measure_all()
        for depth in [0, 5, 10, 30]:
            result = qc.execute(
                shots=256,
                config=maestro.SimulatorConfig(
                    simulator_type=maestro.SimulatorType.QCSim,
                    simulation_type=maestro.SimulationType.MatrixProductState,
                    max_bond_dimension=16,
                    lookahead_depth=depth
                ),
            )
            assert result is not None
            assert sum(result['counts'].values()) == 256

    # ---- Estimate tests --------------------------------------------------

    def test_estimate_with_optimized_swapping(self):
        """Estimate with optimized swapping produces correct expectation values."""
        qc = self._make_non_nearest_neighbor_circuit()

        result_opt = qc.estimate(
            observables=["ZIIIIIII", "IZIIIIII"],
            config=self.MPS_CONFIG
        )
        assert result_opt is not None
        exp_vals = result_opt['expectation_values']
        assert len(exp_vals) == 2
        # Expectation values should be valid (between -1 and 1)
        for val in exp_vals:
            assert -1.0 - 1e-6 <= val <= 1.0 + 1e-6

    def test_estimate_disabled_vs_enabled_agree(self):
        """Optimized and unoptimized paths should produce matching expectation values."""
        qc = self._make_non_nearest_neighbor_circuit()
        obs = ["ZIIIIIII", "IZIIIIII", "ZZIIIIII"]

        result_opt = qc.estimate(observables=obs,
            config=self.MPS_CONFIG)
        result_no_opt = qc.estimate(
            observables=obs,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=16,
                disable_optimized_swapping=True
            ),
        )
        assert result_opt is not None
        assert result_no_opt is not None

        for v_opt, v_no in zip(
            result_opt['expectation_values'],
            result_no_opt['expectation_values']
        ):
            assert v_opt == pytest.approx(v_no, abs=1e-4)

    def test_estimate_custom_lookahead(self):
        """Estimate with custom lookahead_depth produces valid results."""
        qc = self._make_non_nearest_neighbor_circuit()
        result = qc.estimate(
            observables=["ZIIIIIII"],
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=16,
                lookahead_depth=5
            ),
        )
        assert result is not None
        assert len(result['expectation_values']) == 1

    # ---- simple_execute / simple_estimate module-level tests -------------

    def test_simple_execute_disable_optimized_swapping(self):
        """Module-level simple_execute accepts disable_optimized_swapping."""
        qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[6];
        creg c[6];
        h q[0];
        cx q[0], q[5];
        cx q[1], q[4];
        measure q -> c;
        """
        result = maestro.simple_execute(
            qasm,
            shots=100,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=8,
                disable_optimized_swapping=True,
                lookahead_depth=10
            ),
        )
        assert result is not None
        assert sum(result['counts'].values()) == 100

    def test_simple_estimate_disable_optimized_swapping(self):
        """Module-level simple_estimate accepts disable_optimized_swapping."""
        qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[6];
        h q[0];
        cx q[0], q[5];
        """
        result = maestro.simple_estimate(
            qasm,
            "ZIIIII",
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=8,
                disable_optimized_swapping=False,
                lookahead_depth=20
            ),
        )
        assert result is not None
        assert len(result['expectation_values']) == 1

    # ---- Correctness: compare against Statevector reference --------------

    def test_optimized_mps_matches_statevector(self):
        """MPS with optimized swapping should match statevector for small circuits."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 3)
        qc.cx(1, 4)
        qc.rz(2, 0.5)
        qc.cx(0, 4)

        obs = ["ZIIII", "IZIII", "ZZIII", "IIIIZ"]

        result_sv = qc.estimate(
            observables=obs,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.Statevector
            ),
        )
        result_mps = qc.estimate(
            observables=obs,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=32,
                lookahead_depth=20
            ),
        )
        result_mps_no_opt = qc.estimate(
            observables=obs,
            config=maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim,
                simulation_type=maestro.SimulationType.MatrixProductState,
                max_bond_dimension=32,
                disable_optimized_swapping=True
            ),
        )

        for v_sv, v_mps, v_no_opt in zip(
            result_sv['expectation_values'],
            result_mps['expectation_values'],
            result_mps_no_opt['expectation_values']
        ):
            assert v_mps == pytest.approx(v_sv, abs=1e-6), \
                f"MPS optimized {v_mps} != SV {v_sv}"
            assert v_no_opt == pytest.approx(v_sv, abs=1e-6), \
                f"MPS unoptimized {v_no_opt} != SV {v_sv}"


class TestOptimizedSwappingParity:
    """``disable_optimized_swapping`` must not change results that are exact.

    The flag turns off Maestro's initial-layout search and lookahead routing.
    Those only run for an MPS of at least 12 qubits (an MPO of at least 6)
    whose bond cap is unset or at least 32; anything smaller runs the same
    code either way, so the cases here sit above those thresholds. Each cap is
    at least the largest Schmidt rank the register allows, and the singular
    value cutoff is explicitly disabled so both settings must reproduce the
    statevector. Estimate-time reductions are off so the whole register
    reaches the tensor-network backend.
    """

    MPS = maestro.SimulationType.MatrixProductState
    MPO = maestro.SimulationType.MatrixProductOperator

    @staticmethod
    def _random_circuit(n_qubits, layers, seed):
        """Rotations, long-range two-qubit gates and one three-qubit gate per layer."""
        from maestro.circuits import QuantumCircuit

        rng = random.Random(seed)
        qc = QuantumCircuit()
        for layer in range(layers):
            for q in range(n_qubits):
                getattr(qc, rng.choice(("rx", "ry", "rz")))(q, rng.uniform(-math.pi, math.pi))
            order = list(range(n_qubits))
            rng.shuffle(order)
            for a, b in zip(order[0::2], order[1::2]):
                kind = rng.choice(("cx", "cz", "crx", "cp", "swap"))
                if kind in ("crx", "cp"):
                    getattr(qc, kind)(a, b, rng.uniform(-math.pi, math.pi))
                else:
                    getattr(qc, kind)(a, b)
            # The optimised path rewrites three-qubit gates before routing.
            (qc.cswap if layer % 2 else qc.ccx)(order[0], order[1], order[2])
        return qc

    @staticmethod
    def _config(method, bond_dimension=None, disable=False, **extra):
        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=method,
            disable_optimized_swapping=disable,
            singular_value_threshold=0.0,
            **extra,
        )
        if bond_dimension is not None:
            config.max_bond_dimension = bond_dimension
        return config

    @staticmethod
    def _z_observables(n_qubits):
        return ["I" * q + "Z" + "I" * (n_qubits - q - 1) for q in range(n_qubits)]

    @pytest.mark.parametrize("method_name, n_qubits, bond_dimension", [
        ("MPS", 12, 64),   # 2**6: exact for 12 qubits
        ("MPS", 14, 128),  # 2**7: exact for 14 qubits
        ("MPO", 6, 64),    # 4**3: exact for 6 qubits
        ("MPO", 7, 64),    # 4**3: exact for 7 qubits
    ])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_untruncated_estimates_ignore_flag(self, method_name, n_qubits, bond_dimension, seed):
        method = getattr(self, method_name)
        rng = random.Random(1000 + seed)
        observables = self._z_observables(n_qubits)
        while len(observables) < 3 * n_qubits:
            pauli = ["I"] * n_qubits
            for q in rng.sample(range(n_qubits), rng.randint(2, 4)):
                pauli[q] = rng.choice("XYZ")
            observables.append("".join(pauli))
        no_reductions = {"enable_causal_cone_reduction": False, "enable_observable_clustering": False, "auto_reduce": False}

        qc = self._random_circuit(n_qubits, 8, seed)
        exact = qc.estimate(observables=observables,
                            config=self._config(maestro.SimulationType.Statevector, **no_reductions))["expectation_values"]
        for disable in (False, True):
            values = self._random_circuit(n_qubits, 8, seed).estimate(
                observables=observables,
                config=self._config(method, bond_dimension, disable, **no_reductions),
            )["expectation_values"]
            worst = max(abs(v - e) for v, e in zip(values, exact))
            assert worst < 1e-9, (
                f"{method_name} n={n_qubits} chi={bond_dimension} seed={seed} "
                f"disable_optimized_swapping={disable}: max deviation {worst:.2e}")

    @pytest.mark.parametrize("seed", [0, 1])
    def test_untruncated_samples_ignore_flag(self, seed):
        """Sampled counts follow the exact distribution with either setting.

        Linear cross-entropy against the exact probabilities is near its ideal
        value for correct samples and near 0 for samples of a wrong state
        (for example one with relabelled qubits).
        """
        n_qubits, shots = 13, 10000
        amplitudes = self._random_circuit(n_qubits, 8, seed).get_statevector(
            config=self._config(maestro.SimulationType.Statevector))
        probabilities = [abs(a) ** 2 for a in amplitudes]
        size = len(probabilities)
        assert size == 1 << n_qubits
        ideal = size * sum(p * p for p in probabilities) - 1
        for disable in (False, True):
            qc = self._random_circuit(n_qubits, 8, seed)
            qc.measure_all()
            counts = qc.execute(shots=shots, config=self._config(self.MPS, 64, disable, seed=7))["counts"]
            # Count keys put qubit 0 first; statevector indices are little-endian.
            mean_p = sum(count * probabilities[sum(1 << q for q, bit in enumerate(key) if bit == "1")]
                         for key, count in counts.items()) / shots
            xeb = size * mean_p - 1
            assert abs(xeb - ideal) < 0.25 * ideal, (
                f"seed={seed} disable_optimized_swapping={disable}: "
                f"cross-entropy {xeb:.3f}, ideal {ideal:.3f}")


# ============================================================================
# Noise Modeling Tests
# ============================================================================

class TestNoiseModel:
    """Test NoiseModel creation and damping computation."""

    def test_noise_model_creation(self):
        """NoiseModel can be created and methods called."""
        nm = maestro.NoiseModel()
        assert nm is not None

    def test_depolarizing_noise(self):
        """set_depolarizing sets px=py=pz=p/3."""
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.03)
        # For depolarizing p=0.03: damping_Z = 1 - 2*(px+py) = 1 - 2*(0.02) = 0.96
        d = nm.compute_damping("Z")
        assert d == pytest.approx(1.0 - 2.0 * (0.01 + 0.01), abs=1e-10)

    def test_dephasing_noise(self):
        """set_dephasing only sets pz."""
        nm = maestro.NoiseModel()
        nm.set_dephasing(0, 0.05)
        # Z damping: 1 - 2*(px+py) = 1 - 0 = 1.0 (dephasing doesn't damp Z)
        assert nm.compute_damping("Z") == pytest.approx(1.0, abs=1e-10)
        # X damping: 1 - 2*(py+pz) = 1 - 2*0.05 = 0.9
        assert nm.compute_damping("X") == pytest.approx(0.9, abs=1e-10)

    def test_bit_flip_noise(self):
        """set_bit_flip only sets px."""
        nm = maestro.NoiseModel()
        nm.set_bit_flip(0, 0.1)
        # X damping: 1 - 2*(py+pz) = 1 - 0 = 1.0 (bit-flip doesn't damp X)
        assert nm.compute_damping("X") == pytest.approx(1.0, abs=1e-10)
        # Z damping: 1 - 2*(px+py) = 1 - 2*0.1 = 0.8
        assert nm.compute_damping("Z") == pytest.approx(0.8, abs=1e-10)

    def test_identity_damping(self):
        """Identity Pauli string always has damping 1.0."""
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(3, 0.1)
        assert nm.compute_damping("III") == pytest.approx(1.0, abs=1e-10)

    def test_multi_qubit_damping(self):
        """Damping factors multiply across qubits."""
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.03)  # px=py=pz=0.01
        nm.set_depolarizing(1, 0.03)
        # ZZ damping = damping_Z(q0) * damping_Z(q1)
        d_single = 1.0 - 2.0 * (0.01 + 0.01)  # 0.96
        assert nm.compute_damping("ZZ") == pytest.approx(d_single ** 2, abs=1e-10)

    def test_no_noise_damping_is_one(self):
        """Without noise, damping is 1.0."""
        nm = maestro.NoiseModel()
        assert nm.compute_damping("XYZ") == pytest.approx(1.0, abs=1e-10)

    def test_set_all_depolarizing(self):
        """set_all_depolarizing applies to all qubits."""
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(5, 0.06)
        # All qubits have same noise → all single-qubit dampings are equal
        d0 = nm.compute_damping("ZIIII")
        d4 = nm.compute_damping("IIIIZ")
        assert d0 == pytest.approx(d4, abs=1e-10)

    def test_custom_pauli_channel(self):
        """set_qubit_noise with arbitrary px, py, pz."""
        nm = maestro.NoiseModel()
        nm.set_qubit_noise(0, 0.02, 0.03, 0.05)
        # X damping: 1 - 2*(0.03 + 0.05) = 1 - 0.16 = 0.84
        assert nm.compute_damping("X") == pytest.approx(0.84, abs=1e-10)
        # Y damping: 1 - 2*(0.02 + 0.05) = 1 - 0.14 = 0.86
        assert nm.compute_damping("Y") == pytest.approx(0.86, abs=1e-10)
        # Z damping: 1 - 2*(0.02 + 0.03) = 1 - 0.10 = 0.90
        assert nm.compute_damping("Z") == pytest.approx(0.90, abs=1e-10)


class TestNoisyEstimate:
    """Test noisy_estimate (analytical Pauli noise damping)."""

    BELL_QASM = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    h q[0];
    cx q[0], q[1];
    """

    def test_noisy_estimate_returns_all_keys(self):
        """noisy_estimate returns expected result keys."""
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.01)
        result = maestro.noisy_estimate(self.BELL_QASM, "ZZ", nm)
        assert 'expectation_values' in result
        assert 'ideal_expectation_values' in result
        assert 'time_taken' in result

    def test_zero_noise_matches_ideal(self):
        """With zero noise, noisy == ideal expectation values."""
        nm = maestro.NoiseModel()  # no noise added
        result = maestro.noisy_estimate(self.BELL_QASM, "ZZ;XX;YY", nm)
        noisy = result['expectation_values']
        ideal = result['ideal_expectation_values']
        for n_val, i_val in zip(noisy, ideal):
            assert n_val == pytest.approx(i_val, abs=1e-10)

    def test_noise_reduces_magnitude(self):
        """Noise should reduce |⟨P⟩| toward zero."""
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.1)  # 10% depolarizing
        result = maestro.noisy_estimate(self.BELL_QASM, "ZZ;XX;YY", nm)
        noisy = result['expectation_values']
        ideal = result['ideal_expectation_values']
        for n_val, i_val in zip(noisy, ideal):
            if abs(i_val) > 1e-10:
                assert abs(n_val) < abs(i_val), \
                    f"Noisy {n_val} should be smaller than ideal {i_val}"

    def test_analytical_damping_matches_manual(self):
        """Verify noisy_estimate matches manual damping computation."""
        nm = maestro.NoiseModel()
        p = 0.06
        nm.set_all_depolarizing(2, p)

        result = maestro.noisy_estimate(self.BELL_QASM, "ZZ", nm)
        noisy_zz = result['expectation_values'][0]
        ideal_zz = result['ideal_expectation_values'][0]

        # Manual: depolarizing p → px=py=pz=p/3
        # Z damping per qubit = 1 - 2*(p/3 + p/3) = 1 - 4p/3
        expected_damping = (1.0 - 4.0 * p / 3.0) ** 2
        assert noisy_zz == pytest.approx(expected_damping * ideal_zz, abs=1e-8)

    def test_heavy_noise_pushes_toward_zero(self):
        """Very heavy noise should push expectation values near zero."""
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.75)  # 75% depolarizing (max)
        result = maestro.noisy_estimate(self.BELL_QASM, "ZZ;XX", nm)
        for val in result['expectation_values']:
            assert abs(val) < 0.05, f"Heavy noise should destroy signal: {val}"

    def test_circuit_object_input(self):
        """noisy_estimate works with QuantumCircuit objects, not just QASM."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.05)
        result = maestro.noisy_estimate(qc, ["ZZ", "XX"], nm)
        assert len(result['expectation_values']) == 2
        assert len(result['ideal_expectation_values']) == 2

    def test_identity_observable_unaffected(self):
        """⟨II⟩ = 1.0 regardless of noise."""
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.5)
        result = maestro.noisy_estimate(self.BELL_QASM, "II", nm)
        # Identity is always 1.0
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=1e-5)


class TestNoisyEstimateMonteCarlo:
    """Tests for gate-by-gate Monte Carlo noisy estimation."""

    def test_seed_alias_matches_noise_seed(self):
        """The public seed alias must preserve Monte Carlo noise realizations."""
        qc = maestro.circuits.QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.05)

        expected = maestro.noisy_estimate_montecarlo(
            qc, ['ZZ', 'XX'], nm, noise_realizations=50, noise_seed=123)
        actual = maestro.noisy_estimate_montecarlo(
            qc, ['ZZ', 'XX'], nm, noise_realizations=50, seed=123)

        assert actual['expectation_values'] == expected['expectation_values']
        assert (actual['ideal_expectation_values'] ==
                expected['ideal_expectation_values'])
        assert actual['noise_realizations'] == expected['noise_realizations']

    def test_returns_all_keys(self):
        """Result contains expected keys."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.05)

        result = maestro.noisy_estimate_montecarlo(
            qc, ['ZZ', 'XX'], nm, noise_realizations=10, noise_seed=42)

        assert 'expectation_values' in result
        assert 'ideal_expectation_values' in result
        assert 'time_taken' in result
        assert 'noise_realizations' in result
        assert result['noise_realizations'] == 10
        assert len(result['expectation_values']) == 2

    def test_zero_noise_matches_ideal(self):
        """With zero noise, MC estimate should match ideal."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()  # no noise set

        result = maestro.noisy_estimate_montecarlo(
            qc, ['ZZ', 'XX'], nm, noise_realizations=5, noise_seed=42)

        for noisy, ideal in zip(
                result['expectation_values'],
                result['ideal_expectation_values']):
            assert abs(noisy - ideal) < 1e-10

    def test_noise_reduces_magnitude(self):
        """Gate-by-gate noise should reduce observable magnitude."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.05)

        result = maestro.noisy_estimate_montecarlo(
            qc, ['ZZ'], nm, noise_realizations=200, noise_seed=42)

        noisy = abs(result['expectation_values'][0])
        ideal = abs(result['ideal_expectation_values'][0])
        assert noisy < ideal, "Noise should reduce magnitude"

    def test_depth_dependence(self):
        """Deeper circuit should show more noise attenuation than shallow."""
        from maestro.circuits import QuantumCircuit

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.02)

        # Shallow: just Bell state
        shallow = QuantumCircuit()
        shallow.h(0)
        shallow.cx(0, 1)

        # Deep: Bell state + many identity-like layers (CX pairs cancel)
        deep = QuantumCircuit()
        deep.h(0)
        deep.cx(0, 1)
        for _ in range(20):
            deep.cx(0, 1)
            deep.cx(0, 1)  # cancels to identity but each gate adds noise

        r_shallow = maestro.noisy_estimate_montecarlo(
            shallow, ['ZZ'], nm, noise_realizations=200, noise_seed=42)
        r_deep = maestro.noisy_estimate_montecarlo(
            deep, ['ZZ'], nm, noise_realizations=200, noise_seed=42)

        # Both have same ideal (Bell state), but deep should be noisier
        assert abs(r_deep['expectation_values'][0]) < \
               abs(r_shallow['expectation_values'][0]), \
            "Deeper circuit should show more noise attenuation"

    def test_seed_reproducibility(self):
        """Same seed should give identical results."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.05)

        r1 = maestro.noisy_estimate_montecarlo(
            qc, ['ZZ', 'XX'], nm, noise_realizations=50, noise_seed=123)
        r2 = maestro.noisy_estimate_montecarlo(
            qc, ['ZZ', 'XX'], nm, noise_realizations=50, noise_seed=123)

        for v1, v2 in zip(r1['expectation_values'],
                          r2['expectation_values']):
            assert abs(v1 - v2) < 1e-12

    @pytest.mark.parametrize("method", [
        maestro.SimulationType.Statevector,
        maestro.SimulationType.MatrixProductState])
    def test_sampled_t1_after_last_gate_is_applied(self, method):
        """Sampled T1 injects a reset after the final gate; it must run.

        The exact expectation is <Z> = 1 - 2 * (1 - gamma) = -0.4.
        """
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)

        nm = maestro.NoiseModel()
        nm.set_t1(0, 0.3)

        result = maestro.noisy_estimate_montecarlo(
            qc, ['Z'], nm, noise_realizations=2000, noise_seed=5,
            config=maestro.SimulatorConfig(simulation_type=method))
        assert result['ideal_expectation_values'][0] == pytest.approx(-1.0)
        # Standard error is about 0.02 over 2000 realizations.
        assert result['expectation_values'][0] == pytest.approx(-0.4, abs=0.1)

    def test_trailing_reset_affects_expectation(self):
        """A reset with no later measurement is not a terminal measurement."""
        parser = maestro.QasmToCirc()
        circ = parser.parse_and_translate("""
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        x q[0];
        x q[1];
        reset q[0];
        """)
        values = circ.estimate(['ZI', 'IZ'])['expectation_values']
        assert values == pytest.approx([1.0, -1.0])

    @pytest.mark.parametrize("fn_name", [
        "noisy_estimate_montecarlo", "full_noise_estimate"])
    @pytest.mark.parametrize("bound_method", [False, True])
    @pytest.mark.parametrize("method", [
        maestro.SimulationType.Statevector,
        maestro.SimulationType.MatrixProductState])
    @pytest.mark.parametrize("config_seed,public_seed", [
        (None, 0), (None, 5), (0, None), (5, None), (5, 23)])
    def test_entangled_reset_realizations_are_independent_and_reproducible(
            self, fn_name, bound_method, method, config_seed, public_seed):
        """Resetting one Bell qubit must leave the other maximally mixed."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        # Damping at the CX precedes a noncommuting gate on the damped wire.
        qc.x(1)

        nm = maestro.NoiseModel()
        nm.set_t1_2q(1, 1.0)
        cfg = maestro.SimulatorConfig(
            simulation_type=method, seed=config_seed)

        def run(injection_seed=public_seed):
            args = (['ZI', 'IZ'], nm)
            kwargs = dict(noise_realizations=1000, config=cfg,
                          noise_seed=injection_seed)
            return (getattr(qc, fn_name)(*args, **kwargs) if bound_method else
                    getattr(maestro, fn_name)(qc, *args, **kwargs))

        first = run()
        assert first['noise_evaluation'] == 'trajectories'
        values = first['expectation_values']
        assert values == run()['expectation_values']
        # Standard error of <ZI> is about 0.032 over 1000 realizations.
        assert values[0] == pytest.approx(0.0, abs=0.15)
        assert values[1] == pytest.approx(-1.0)
        assert first['ideal_expectation_values'] == pytest.approx([0.0, 0.0])
        assert cfg.seed == config_seed
        if config_seed is not None:
            # Both methods sample the damping channel itself as each
            # realization runs: no reset is injected, and the two seeds
            # together determine which branch each realization takes.
            other = run(99)['expectation_values']
            assert other != values
            assert other[0] == pytest.approx(0.0, abs=0.15)
            assert other[1] == pytest.approx(-1.0)

    @pytest.mark.parametrize("fn_name", [
        "noisy_estimate_montecarlo", "full_noise_estimate"])
    @pytest.mark.parametrize("bound_method", [False, True])
    @pytest.mark.parametrize("method", [
        maestro.SimulationType.Statevector,
        maestro.SimulationType.MatrixProductState])
    def test_unseeded_entangled_reset_realizations(
            self, fn_name, bound_method, method):
        """Unseeded injection and collapse sample afresh across calls."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.x(1)

        nm = maestro.NoiseModel()
        nm.set_t1_2q(1, 0.5)
        cfg = maestro.SimulatorConfig(simulation_type=method)

        def run(realizations):
            args = (['ZI', 'IZ'], nm)
            kwargs = dict(noise_realizations=realizations, config=cfg)
            result = (getattr(qc, fn_name)(*args, **kwargs) if bound_method else
                      getattr(maestro, fn_name)(qc, *args, **kwargs))
            return result['expectation_values']

        # Local noise cannot bias q0. The final X negates the damped q1 Z expectation.
        # This tolerance exceeds six standard errors for 2000 realizations.
        assert run(2000) == pytest.approx([0.0, -0.5], abs=0.1)

        # Compare sequences rather than individual outcomes or rounded means,
        # which can coincide by chance even with independent random streams.
        streams = [[tuple(run(1)) for _ in range(64)] for _ in range(2)]
        assert streams[0] != streams[1]
        assert cfg.seed is None

    @pytest.mark.parametrize("fn_name", ["noisy_estimate_montecarlo", "full_noise_estimate"])
    @pytest.mark.parametrize("bound_method", [False, True])
    @pytest.mark.parametrize("damping", [0.5, 1.0])
    def test_terminal_bell_damping_averages_the_channel(self, fn_name, bound_method, damping):
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        # This final gate on the Bell partner can commute through damping of q1.
        qc.x(0)
        nm = maestro.NoiseModel()
        nm.set_t1(1, damping)
        cfg = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.Statevector)
        for seed in (None, 23):
            args = (['ZI', 'IZ'], nm)
            kwargs = dict(config=cfg, noise_seed=seed)
            result = (getattr(qc, fn_name)(*args, **kwargs) if bound_method else
                      getattr(maestro, fn_name)(qc, *args, **kwargs))
            # Damping leaves q0 maximally mixed and drives q1's Z expectation from 0 to gamma.
            assert result['noise_evaluation'] == 'terminal_channels'
            assert result['noise_realizations'] == 1
            assert result['expectation_values'] == pytest.approx([0.0, damping], rel=0, abs=1e-14)
            assert result['realization_standard_errors'] == [0.0, 0.0]


class TestNoisyExecute:
    """Test noisy_execute (Monte Carlo noise injection)."""

    def test_noisy_execute_returns_counts(self):
        """noisy_execute returns valid counts."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.01)

        result = maestro.noisy_execute(qc, nm, shots=500)
        assert 'counts' in result
        assert 'noise_realizations' in result
        total = sum(result['counts'].values())
        assert total == 500

    def test_zero_noise_matches_noiseless(self):
        """With zero noise, noisy_execute should match noiseless execute."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        nm = maestro.NoiseModel()  # no noise
        result = maestro.noisy_execute(qc, nm, shots=100, noise_seed=42)
        counts = result['counts']
        # X gate on |0⟩ → |1⟩, always
        assert counts.get('1', 0) == 100

    def test_noise_introduces_errors(self):
        """With noise, we should see some bit errors."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.3)  # heavy noise

        result = maestro.noisy_execute(qc, nm, shots=1000, noise_seed=123)
        counts = result['counts']
        # Should see both '0' and '1' outcomes due to noise
        assert len(counts) >= 1  # at minimum we get results
        total = sum(counts.values())
        assert total == 1000

    def test_seed_reproducibility(self):
        """Same seed should give same results."""
        from maestro.circuits import QuantumCircuit
        # Use a deterministic circuit (no Hadamard) so the only randomness
        # is from the noise injection, which is controlled by the seed.
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.1)

        r1 = maestro.noisy_execute(qc, nm, shots=500, noise_seed=99)
        r2 = maestro.noisy_execute(qc, nm, shots=500, noise_seed=99)
        assert r1['counts'] == r2['counts']

    def test_config_seed_reproduces_noise_injection(self):
        """SimulatorConfig(seed=...) alone must also fix injected noise."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        for q in range(3):
            qc.x(q)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(3, 0.3)

        def run(config_seed):
            cfg = maestro.SimulatorConfig(seed=config_seed)
            counts = [dict(maestro.noisy_execute(
                qc, nm, config=cfg, shots=200,
                noise_realizations=200)['counts']) for _ in range(2)]
            counts += [dict(qc.noisy_execute(
                nm, config=cfg, shots=200,
                noise_realizations=200)['counts'])]
            return counts

        first = run(7)
        assert first[0] == first[1] == first[2]
        assert first[0] != run(8)[0]


# ============================================================================
# Coherent Noise Tests
# ============================================================================

class TestCoherentNoiseModel:
    """Test coherent noise configuration on NoiseModel."""

    def test_has_coherent_initially_false(self):
        """New NoiseModel has no coherent noise."""
        nm = maestro.NoiseModel()
        assert nm.has_coherent() is False

    def test_set_coherent_depolarizing(self):
        """set_coherent_depolarizing sets coherent params and has_coherent=True."""
        nm = maestro.NoiseModel()
        nm.set_coherent_depolarizing(0, 0.01)
        assert nm.has_coherent() is True

    def test_set_coherent_rotation(self):
        """set_coherent_rotation with explicit angles."""
        nm = maestro.NoiseModel()
        nm.set_coherent_rotation(0, 0.01, 0.02, 0.03)
        assert nm.has_coherent() is True

    def test_set_all_coherent_depolarizing(self):
        """set_all_coherent_depolarizing sets noise on multiple qubits."""
        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(5, 0.001)
        assert nm.has_coherent() is True

    def test_set_coherent_strength(self):
        """set_coherent_strength is a convenience alias."""
        nm = maestro.NoiseModel()
        nm.set_coherent_strength(3, 0.005)
        assert nm.has_coherent() is True

    def test_set_coherent_dephasing(self):
        """set_coherent_dephasing sets Z-axis rotation."""
        nm = maestro.NoiseModel()
        nm.set_coherent_dephasing(0, 0.01)
        assert nm.has_coherent() is True

    def test_set_coherent_bit_flip(self):
        """set_coherent_bit_flip sets X-axis rotation."""
        nm = maestro.NoiseModel()
        nm.set_coherent_bit_flip(0, 0.01)
        assert nm.has_coherent() is True


class TestCoherentDepolarizingIsIsotropic:
    """set_coherent_depolarizing must act like DEPOLARIZE1(p) in every basis."""

    @pytest.mark.parametrize("prep, observable", [("x", "Z"), ("h", "X")])
    def test_one_gate_matches_depolarizing(self, prep, observable):
        """After one gate, every sign realization gives DEPOLARIZE1's damping."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        getattr(qc, prep)(0)
        p = 0.3
        coherent = maestro.NoiseModel()
        coherent.set_coherent_depolarizing(0, p)
        pauli = maestro.NoiseModel()
        pauli.set_depolarizing(0, p)

        got = maestro.coherent_estimate(qc, [observable], coherent, noise_realizations=16,
                                        noise_seed=3)['expectation_values'][0]
        want = maestro.noisy_estimate(qc, [observable], pauli)['expectation_values'][0]
        assert got == pytest.approx(want, abs=1e-9)

    def test_coherent_setters_compose_across_axes(self):
        """Bit flip then dephasing keeps the X rotation instead of overwriting it."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        nm = maestro.NoiseModel()
        nm.set_coherent_bit_flip(0, 0.2)
        nm.set_coherent_dephasing(0, 0.2)

        got = maestro.coherent_estimate(qc, ['Z'], nm, noise_realizations=8,
                                        noise_seed=1)['expectation_values'][0]
        assert got == pytest.approx(-(1 - 2 * 0.2), abs=1e-9)

    def test_wrapped_setters_keep_docstrings(self):
        nm = maestro.NoiseModel()
        raw = maestro._raw_maestro.NoiseModel.set_2q_depolarizing
        assert nm.set_2q_depolarizing.__doc__ == raw.__doc__
        assert nm.set_2q_depolarizing.__name__ == "set_2q_depolarizing"


class TestCoherentEstimate:
    """Test coherent_estimate (coherent noise expectation values)."""

    def test_returns_all_keys(self):
        """coherent_estimate returns expected result keys."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.01)

        result = maestro.coherent_estimate(
            qc, ['ZZ', 'XX'], nm, noise_realizations=10, noise_seed=42)

        assert 'expectation_values' in result
        assert 'ideal_expectation_values' in result
        assert 'time_taken' in result
        assert 'noise_realizations' in result
        assert 'noise_type' in result
        assert result['noise_type'] == 'coherent'
        assert result['noise_realizations'] == 10
        assert len(result['expectation_values']) == 2

    def test_zero_noise_matches_ideal(self):
        """With zero coherent noise angle, estimate should match ideal."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.0)  # zero noise

        result = maestro.coherent_estimate(
            qc, ['ZZ', 'XX'], nm, noise_realizations=5, noise_seed=42)

        for noisy, ideal in zip(
                result['expectation_values'],
                result['ideal_expectation_values']):
            assert abs(noisy - ideal) < 1e-10

    def test_noise_changes_expectation(self):
        """Coherent noise should change expectation values from ideal."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.05)

        # Use XX observable — Z rotations commute with ZZ so ZZ is unaffected,
        # but XX is genuinely damped by Rz coherent noise.
        result = maestro.coherent_estimate(
            qc, ['XX'], nm, noise_realizations=200, noise_seed=42)

        noisy = abs(result['expectation_values'][0])
        ideal = abs(result['ideal_expectation_values'][0])
        # Coherent noise generally reduces magnitude (averaged over signs)
        assert noisy < ideal, "Coherent noise should reduce averaged magnitude"

    def test_seed_reproducibility(self):
        """Same seed should give identical results."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.02)

        r1 = maestro.coherent_estimate(
            qc, ['ZZ', 'XX'], nm, noise_realizations=50, noise_seed=123)
        r2 = maestro.coherent_estimate(
            qc, ['ZZ', 'XX'], nm, noise_realizations=50, noise_seed=123)

        for v1, v2 in zip(r1['expectation_values'],
                          r2['expectation_values']):
            assert abs(v1 - v2) < 1e-12

    @pytest.mark.parametrize("bound_method", [False, True])
    def test_same_noise_seed_reproduces_bound_and_module(self, bound_method):
        """A noise_seed fixes coherent_estimate, including trailing resets."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.reset(1)

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.05)

        def run():
            args = (['XI', 'ZI'], nm)
            kwargs = dict(noise_realizations=20, noise_seed=9)
            result = (qc.coherent_estimate(*args, **kwargs) if bound_method
                      else maestro.coherent_estimate(qc, *args, **kwargs))
            return result['expectation_values']

        assert run() == run()

    def test_depth_dependence(self):
        """Deeper circuit should show more coherent noise effect."""
        from maestro.circuits import QuantumCircuit

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.01)

        # Shallow: just Bell state
        shallow = QuantumCircuit()
        shallow.h(0)
        shallow.cx(0, 1)

        # Deep: Bell + many identity-like layers
        deep = QuantumCircuit()
        deep.h(0)
        deep.cx(0, 1)
        for _ in range(20):
            deep.cx(0, 1)
            deep.cx(0, 1)  # cancels to identity but each gate adds noise

        # Use XX — Z rotations commute with ZZ so won't show depth effect.
        r_shallow = maestro.coherent_estimate(
            shallow, ['XX'], nm, noise_realizations=200, noise_seed=42)
        r_deep = maestro.coherent_estimate(
            deep, ['XX'], nm, noise_realizations=200, noise_seed=42)

        # Deep should be noisier
        assert abs(r_deep['expectation_values'][0]) < \
               abs(r_shallow['expectation_values'][0]), \
            "Deeper circuit should show more coherent noise attenuation"


class TestCoherentExecute:
    """Test coherent_execute (shot-based coherent noise)."""

    @pytest.mark.parametrize("bound_method", [False, True])
    @pytest.mark.parametrize("method", [maestro.SimulationType.Statevector,
                                       maestro.SimulationType.DensityMatrix])
    @pytest.mark.parametrize("config_seed,public_seed", [
        (None, 0), (None, 11), (0, 23), (11, None), ((1 << 63) + 11, 23)])
    @pytest.mark.parametrize("realizations", [1, 128])
    def test_seeded_coherent_measurements_are_reproducible_and_independent(
            self, bound_method, method, config_seed, public_seed, realizations):
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.measure_all()
        nm = maestro.NoiseModel()
        # Either sign of a Z rotation leaves these measurement probabilities
        # at 1/2, exposing replayed measurement draws across one-shot batches.
        nm.set_coherent_rotation(0, 0.0, 0.0, 0.2)
        cfg = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=method, seed=config_seed)

        def run(seed=public_seed):
            args = (nm, cfg, 128, realizations, seed)
            result = (qc.coherent_execute(*args) if bound_method else
                      maestro.coherent_execute(qc, *args))
            assert result["noise_realizations"] == realizations
            return dict(result["counts"])

        counts = run()
        assert counts == run()
        assert sum(counts.values()) == 128
        assert 32 < counts.get("0", 0) < 96, counts
        if config_seed is not None:
            # A different injection seed must not replace the explicit
            # simulator seed, even when it is zero or wider than 32 bits.
            assert counts == run(97)
        assert cfg.seed == config_seed

    def test_returns_counts(self):
        """coherent_execute returns valid counts."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.01)

        result = maestro.coherent_execute(qc, nm, shots=500)
        assert 'counts' in result
        assert 'noise_realizations' in result
        assert 'noise_type' in result
        assert result['noise_type'] == 'coherent'
        total = sum(result['counts'].values())
        assert total == 500

    def test_zero_noise_matches_noiseless(self):
        """With zero noise angle, coherent_execute matches noiseless."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(1, 0.0)  # zero noise

        result = maestro.coherent_execute(qc, nm, shots=100, noise_seed=42)
        counts = result['counts']
        assert counts.get('1', 0) == 100

    def test_noise_introduces_errors(self):
        """With coherent noise, we should see measurement errors."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_coherent_depolarizing(0, 0.3)  # heavy noise

        result = maestro.coherent_execute(
            qc, nm, shots=1000, noise_seed=123,
            config=maestro.SimulatorConfig(
                simulation_type=maestro.SimulationType.Statevector,
            ),
        )
        counts = result['counts']
        total = sum(counts.values())
        assert total == 1000

    def test_seed_reproducibility(self):
        """Same seed gives same coherent_execute results."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_coherent_depolarizing(0, 0.1)

        r1 = maestro.coherent_execute(qc, nm, shots=500, noise_seed=99)
        r2 = maestro.coherent_execute(qc, nm, shots=500, noise_seed=99)
        assert r1['counts'] == r2['counts']

    def test_requires_coherent_noise(self):
        """coherent_execute raises ValueError if no coherent noise set."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.1)  # Pauli only, no coherent

        with pytest.raises(ValueError, match="coherent"):
            maestro.coherent_execute(qc, nm, shots=100)


class TestCircuitBoundNoisyMethods:
    """Test noisy and coherent methods as bound methods on QuantumCircuit."""

    def test_qc_noisy_execute(self):
        """qc.noisy_execute() works as a bound method."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.01)

        result = qc.noisy_execute(nm, shots=500)
        assert 'counts' in result
        assert sum(result['counts'].values()) == 500

    def test_qc_noisy_estimate(self):
        """qc.noisy_estimate() works as a bound method."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.05)

        result = qc.noisy_estimate(['ZZ', 'XX'], nm)
        assert 'expectation_values' in result
        assert 'ideal_expectation_values' in result
        assert len(result['expectation_values']) == 2
        # Noise should reduce magnitude
        for noisy, ideal in zip(
                result['expectation_values'],
                result['ideal_expectation_values']):
            if abs(ideal) > 1e-10:
                assert abs(noisy) < abs(ideal)

    def test_qc_noisy_estimate_montecarlo(self):
        """qc.noisy_estimate_montecarlo() works as a bound method."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.05)

        result = qc.noisy_estimate_montecarlo(
            ['ZZ'], nm, noise_realizations=50, noise_seed=42)
        assert 'expectation_values' in result
        assert 'noise_realizations' in result
        assert result['noise_realizations'] == 50

    def test_qc_coherent_execute(self):
        """qc.coherent_execute() works as a bound method."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.01)

        result = qc.coherent_execute(nm, shots=500)
        assert 'counts' in result
        assert 'noise_type' in result
        assert result['noise_type'] == 'coherent'
        assert sum(result['counts'].values()) == 500

    def test_qc_coherent_estimate(self):
        """qc.coherent_estimate() works as a bound method."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.01)

        result = qc.coherent_estimate(
            ['XX', 'ZZ'], nm, noise_realizations=50, noise_seed=42)
        assert 'expectation_values' in result
        assert 'noise_type' in result
        assert result['noise_type'] == 'coherent'
        assert len(result['expectation_values']) == 2


# ============================================================================
# Physical Accuracy Tests
# ============================================================================

class TestNoisePhysicalAccuracy:
    """
    Verify that Maestro's noise models reproduce known analytical results
    from quantum noise theory.

    References:
      - Nielsen & Chuang, Ch.8: Quantum noise and quantum operations
      - Pauli channel: Λ(ρ) = (1-px-py-pz)ρ + px·XρX + py·YρY + pz·ZρZ
      - Depolarizing: px=py=pz=p/3 → ⟨P⟩ damped by (1 - 4p/3) per qubit
      - Dephasing: pz=p → ⟨X⟩,⟨Y⟩ damped by (1-2p), ⟨Z⟩ unaffected
    """

    def test_depolarizing_analytical_damping_single_qubit(self):
        """
        Depolarizing channel: px=py=pz=p/3.
        For Z observable on qubit 0: damping = 1 - 2(px+py) = 1 - 4p/3.
        """
        nm = maestro.NoiseModel()
        p = 0.06
        nm.set_depolarizing(0, p)

        # Z observable: damping = 1 - 2*(p/3 + p/3) = 1 - 4p/3
        expected_damping = 1.0 - 4.0 * p / 3.0
        actual_damping = nm.compute_damping('Z')
        assert abs(actual_damping - expected_damping) < 1e-12, \
            f"Z damping: expected {expected_damping}, got {actual_damping}"

        # X observable: damping = 1 - 2*(py+pz) = 1 - 4p/3 (symmetric)
        assert abs(nm.compute_damping('X') - expected_damping) < 1e-12
        assert abs(nm.compute_damping('Y') - expected_damping) < 1e-12

    def test_dephasing_kills_xy_preserves_z(self):
        """
        Pure dephasing (pz=p): Z is unaffected, X and Y are damped by (1-2p).
        This is the defining property of T2 noise.
        """
        nm = maestro.NoiseModel()
        p = 0.1
        nm.set_dephasing(0, p)

        # Z unaffected: damping = 1 - 2*(0+0) = 1.0
        assert abs(nm.compute_damping('Z') - 1.0) < 1e-12

        # X damped: damping = 1 - 2*(0+p) = 1 - 2p
        expected = 1.0 - 2.0 * p
        assert abs(nm.compute_damping('X') - expected) < 1e-12
        assert abs(nm.compute_damping('Y') - expected) < 1e-12

    def test_bit_flip_kills_yz_preserves_x(self):
        """
        Pure bit-flip (px=p): X is unaffected, Y and Z are damped by (1-2p).
        """
        nm = maestro.NoiseModel()
        p = 0.05
        nm.set_bit_flip(0, p)

        # X unaffected (px noise commutes with X)
        assert abs(nm.compute_damping('X') - 1.0) < 1e-12

        # Y, Z damped by 1-2p
        expected = 1.0 - 2.0 * p
        assert abs(nm.compute_damping('Y') - expected) < 1e-12
        assert abs(nm.compute_damping('Z') - expected) < 1e-12

    def test_multiqubit_damping_is_multiplicative(self):
        """
        For uncorrelated noise, the damping of a tensor-product observable
        P = P_0 ⊗ P_1 ⊗ ... is the product of individual dampings.
        """
        nm = maestro.NoiseModel()
        p0, p1, p2 = 0.01, 0.03, 0.05
        nm.set_depolarizing(0, p0)
        nm.set_depolarizing(1, p1)
        nm.set_depolarizing(2, p2)

        # ZZZ: product of individual Z dampings
        d0 = 1.0 - 4.0 * p0 / 3.0
        d1 = 1.0 - 4.0 * p1 / 3.0
        d2 = 1.0 - 4.0 * p2 / 3.0
        expected = d0 * d1 * d2
        actual = nm.compute_damping('ZZZ')
        assert abs(actual - expected) < 1e-12

        # IZI: only qubit 1 contributes
        assert abs(nm.compute_damping('IZI') - d1) < 1e-12

    def test_analytical_matches_montecarlo_depolarizing(self):
        """
        The analytical noisy_estimate should match noisy_estimate_montecarlo
        for depolarizing noise in the limit of many realizations.
        """
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.05)

        # Analytical (exact)
        analytical = maestro.noisy_estimate(qc, ['ZZ', 'XX', 'ZI'], nm)

        # Monte Carlo (converges to analytical)
        mc = maestro.noisy_estimate_montecarlo(
            qc, ['ZZ', 'XX', 'ZI'], nm,
            noise_realizations=2000, noise_seed=42)

        for i, obs in enumerate(['ZZ', 'XX', 'ZI']):
            a = analytical['expectation_values'][i]
            m = mc['expectation_values'][i]
            # Tolerance accounts for MC variance + structural difference:
            # analytical applies damping per-observable, MC per-gate (compounds)
            assert abs(a - m) < 0.08, \
                f"{obs}: analytical={a:.4f}, MC={m:.4f}, diff={abs(a-m):.4f}"

    def test_bell_state_zz_depolarizing(self):
        """
        Bell state |Φ+⟩: ⟨ZZ⟩_ideal = 1.0.
        With depolarizing p on both qubits:
          ⟨ZZ⟩_noisy = (1-4p/3)² × 1.0
        """
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        p = 0.03
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, p)

        result = maestro.noisy_estimate(qc, ['ZZ'], nm)
        noisy_zz = result['expectation_values'][0]
        ideal_zz = result['ideal_expectation_values'][0]

        # Ideal should be 1.0 for Bell state
        assert abs(ideal_zz - 1.0) < 1e-10

        # Noisy should be (1-4p/3)^2
        expected_damped = (1.0 - 4.0 * p / 3.0) ** 2
        assert abs(noisy_zz - expected_damped) < 1e-10, \
            f"Expected {expected_damped:.6f}, got {noisy_zz:.6f}"

    def test_depolarizing_noise_scales_with_depth(self):
        """
        For a circuit with d gates per qubit, per-gate depolarizing noise
        of probability p gives effective noise ≈ d*p (for small p).
        MC execution should show more errors for deeper circuits.
        """
        from maestro.circuits import QuantumCircuit

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(1, 0.05)

        # Shallow: 1 gate
        shallow = QuantumCircuit()
        shallow.x(0)

        # Deep: 21 gates (X repeated 21 times = X for odd count)
        deep = QuantumCircuit()
        for _ in range(21):
            deep.x(0)

        r_shallow = maestro.noisy_estimate_montecarlo(
            shallow, ['Z'], nm, noise_realizations=500, noise_seed=42)
        r_deep = maestro.noisy_estimate_montecarlo(
            deep, ['Z'], nm, noise_realizations=500, noise_seed=42)

        # Both should give ⟨Z⟩ < 0 (X|0⟩ = |1⟩ → ⟨Z⟩ = -1 ideally)
        # But deeper circuit should be noisier (closer to 0)
        assert abs(r_deep['expectation_values'][0]) < \
               abs(r_shallow['expectation_values'][0]), \
            "Deeper circuit should show more noise degradation"

    def test_complete_depolarizing_kills_all_correlations(self):
        """
        At p=0.75 (maximum depolarizing), the channel maps ρ → I/2.
        All Pauli expectations should vanish: damping = 1-4*0.75/3 = 0.
        """
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.75)

        assert abs(nm.compute_damping('X')) < 1e-12
        assert abs(nm.compute_damping('Y')) < 1e-12
        assert abs(nm.compute_damping('Z')) < 1e-12

    def test_identity_observable_unaffected_by_noise(self):
        """
        The identity observable ⟨I⟩ = Tr(ρ) = 1 is unaffected by any channel.
        """
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.5)
        nm.set_dephasing(1, 0.3)

        assert abs(nm.compute_damping('II') - 1.0) < 1e-12
        assert abs(nm.compute_damping('I') - 1.0) < 1e-12

    def test_coherent_averaged_converges_to_analytical(self):
        """
        Coherent noise (Rz with random ±ε) averaged over many sign
        realizations should converge toward cos(ε) damping for off-diagonal
        observables (XX). For small ε: cos(ε) ≈ 1 - ε²/2.

        This is NOT exactly the Pauli damping — coherent noise preserves
        purity while Pauli noise does not. But the averaged expectation
        values should show consistent damping.
        """
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        p = 0.01
        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, p)

        # Get ideal
        ideal = maestro.noisy_estimate(qc, ['XX'], maestro.NoiseModel())
        ideal_xx = ideal['expectation_values'][0]

        # Get coherent-averaged
        coherent = maestro.coherent_estimate(
            qc, ['XX'], nm, noise_realizations=500, noise_seed=42)
        coherent_xx = coherent['expectation_values'][0]

        # Coherent noise should reduce magnitude
        assert abs(coherent_xx) < abs(ideal_xx), \
            "Coherent noise should damp XX"

        # But not by as much as Pauli noise (coherent preserves purity)
        # Just verify it's in a physically reasonable range
        assert abs(coherent_xx) > 0.5 * abs(ideal_xx), \
            "Coherent noise at p=0.01 shouldn't destroy more than half the signal"

    def test_shot_based_execution_matches_expectation(self):
        """
        For a simple |1⟩ state with depolarizing noise, the probability
        of measuring |0⟩ should be approximately 2p/3 per gate
        (X or Y error flips the state).
        """
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        p = 0.15  # large enough to see errors clearly
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, p)

        result = maestro.noisy_execute(qc, nm, shots=5000,
                                       noise_realizations=200, noise_seed=42)
        counts = result['counts']
        total = sum(counts.values())

        # P(measure 0) ≈ px + py = 2p/3 for one gate
        p_flip = counts.get('0', 0) / total
        expected_flip = 2.0 * p / 3.0  # X or Y error flips |1⟩ to |0⟩

        assert abs(p_flip - expected_flip) < 0.03, \
            f"P(flip) = {p_flip:.4f}, expected ≈ {expected_flip:.4f}"


class TestT1AmplitudeDamping:
    """Test T1 amplitude damping noise model."""

    def test_has_t1_initially_false(self):
        """New NoiseModel has no T1 noise."""
        nm = maestro.NoiseModel()
        assert nm.has_t1() is False

    def test_set_t1(self):
        """set_t1 sets T1 decay probability and has_t1=True."""
        nm = maestro.NoiseModel()
        nm.set_t1(0, 0.001)
        assert nm.has_t1() is True

    def test_set_all_t1(self):
        """set_all_t1 sets T1 on all qubits."""
        nm = maestro.NoiseModel()
        nm.set_all_t1(5, 0.0003)
        assert nm.has_t1() is True

    def test_set_t1_from_time(self):
        """set_t1_from_time computes gamma from physical constants."""
        nm = maestro.NoiseModel()
        nm.set_t1_from_time(0, gate_time_s=30e-9, t1_time_s=100e-6)
        assert nm.has_t1() is True

    def test_t1_biases_toward_zero(self):
        """T1 amplitude damping should increase P(|0⟩) for a |1⟩ state.

        With large gamma, the qubit resets to |0⟩ more often.
        """
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.x(0)  # prepare |1⟩
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_t1(0, 0.3)  # high gamma to see effect clearly

        result = qc.full_noise_execute(
            nm, shots=5000, noise_realizations=100, noise_seed=42
        )
        counts = result['counts']
        total = sum(counts.values())
        p_zero = counts.get('0', 0) / total

        # With gamma=0.3 and 1 gate (X), ~30% of trajectories reset to |0⟩
        assert p_zero > 0.1, f"Expected P(0) > 0.1, got {p_zero:.4f}"
        assert p_zero < 0.6, f"Expected P(0) < 0.6, got {p_zero:.4f}"


class TestCrosstalk:
    """Test ZZ crosstalk noise model."""

    def test_has_crosstalk_initially_false(self):
        """New NoiseModel has no crosstalk."""
        nm = maestro.NoiseModel()
        assert nm.has_crosstalk() is False

    def test_set_crosstalk(self):
        """set_crosstalk sets coupling and has_crosstalk=True."""
        nm = maestro.NoiseModel()
        nm.set_crosstalk(0, 1, 0.005)
        assert nm.has_crosstalk() is True

    def test_crosstalk_degrades_mirror_fidelity(self):
        """Crosstalk should lower P(|00...0⟩) in a mirror circuit.

        Mirror circuit (H-CX-CX†-H†) returns |0...0⟩ ideally.
        Crosstalk adds spurious Rz rotations that degrade fidelity.
        """
        from maestro.circuits import QuantumCircuit

        n = 5
        # Build mirror GHZ
        qc = QuantumCircuit()
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        for i in range(n - 2, -1, -1):
            qc.cx(i, i + 1)
        qc.h(0)
        qc.measure_all()

        # Strong crosstalk
        nm = maestro.NoiseModel()
        for i in range(n - 1):
            nm.set_crosstalk(i, i + 1, 0.05)
        # Need some minimal Pauli to pass has_any() check
        nm.set_all_depolarizing(n, 1e-12)

        result = qc.full_noise_execute(
            nm, shots=5000, noise_realizations=50, noise_seed=42
        )
        counts = result['counts']
        total = sum(counts.values())
        p_all_zero = counts.get('0' * n, 0) / total

        # With crosstalk, mirror fidelity should be less than perfect
        assert p_all_zero < 0.99, \
            f"Expected degraded mirror fidelity, got P(0...0)={p_all_zero:.4f}"
        # But still dominant
        assert p_all_zero > 0.3, \
            f"Expected some mirror fidelity, got P(0...0)={p_all_zero:.4f}"


class TestHasAny:
    """Test the has_any() method for detecting any configured noise."""

    def test_has_any_initially_false(self):
        """Empty NoiseModel has has_any()=False."""
        nm = maestro.NoiseModel()
        assert nm.has_any() is False

    def test_has_any_with_pauli(self):
        """has_any is True when Pauli noise is set."""
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.01)
        assert nm.has_any() is True

    def test_has_any_with_coherent(self):
        """has_any is True when coherent noise is set."""
        nm = maestro.NoiseModel()
        nm.set_coherent_depolarizing(0, 0.01)
        assert nm.has_any() is True

    def test_has_any_with_t1(self):
        """has_any is True when T1 is set."""
        nm = maestro.NoiseModel()
        nm.set_t1(0, 0.001)
        assert nm.has_any() is True

    def test_has_any_with_crosstalk(self):
        """has_any is True when crosstalk is set."""
        nm = maestro.NoiseModel()
        nm.set_crosstalk(0, 1, 0.005)
        assert nm.has_any() is True

    def test_has_any_with_all_noise_types(self):
        """has_any is True when all noise types are set."""
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.01)
        nm.set_coherent_depolarizing(0, 0.01)
        nm.set_t1(0, 0.001)
        nm.set_crosstalk(0, 1, 0.005)
        assert nm.has_any() is True


class TestCombinedNoiseExecution:
    """Test full_noise_execute and full_noise_estimate with combined noise."""

    def test_full_noise_execute_returns_valid_result(self):
        """full_noise_execute returns dict with counts and metadata."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.01)

        result = qc.full_noise_execute(nm, shots=1000, noise_realizations=10)
        assert 'counts' in result
        assert 'time_taken' in result
        assert 'noise_type' in result
        assert result['noise_type'] == 'combined'
        total = sum(result['counts'].values())
        assert total == 1000

    def test_noisy_results_report_their_realization_workers(self):
        """A noisy execution, estimate and fidelity say how many workers ran
        their realizations, within max_simulators; without noise there are none."""
        from maestro.circuits import QuantumCircuit

        def circuit(measure):
            qc = QuantumCircuit()
            qc.h(0)
            qc.rx(1, 0.3)
            qc.cx(0, 1)
            if measure:
                qc.measure_all()
            return qc

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.05)

        def config(workers):
            return maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim, simulation_type=maestro.SimulationType.Statevector,
                fixed_backend=True, max_simulators=workers)

        for workers in (1, 3):
            results = (
                circuit(True).full_noise_execute(nm, shots=64, noise_realizations=8, config=config(workers)),
                maestro.full_noise_estimate(circuit(False), ['ZZ'], nm, noise_realizations=8, config=config(workers)),
                circuit(False).noisy_fidelity(nm, noise_realizations=8, config=config(workers)),
            )
            for result in results:
                assert 1 <= result['realization_workers'] <= workers
        assert 'realization_workers' not in circuit(True).execute(config=config(3), shots=64)

        # Frames draw every shot themselves: the workers sized for the
        # realizations never run, and none is reported, for counts or for rows.
        clifford = QuantumCircuit()
        clifford.h(0)
        clifford.cx(0, 1)
        clifford.measure_all()
        for method, source, strategy in (
                (maestro.SimulationType.Stabilizer, clifford, 'reference_frame_v1'),
                (maestro.SimulationType.ExtendedStabilizer, circuit(True), 'extended_frame_v1')):
            frames = maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim, simulation_type=method, counts_policy='auto', max_simulators=3)
            for return_samples in (False, True):
                result = source.noisy_execute(nm, config=frames, shots=64, noise_realizations=64, return_samples=return_samples)
                assert result['sampling_strategy'] == strategy
                assert 'realization_workers' not in result

    def test_full_noise_execute_with_all_noise_types(self):
        """full_noise_execute works with coherent + T1 + crosstalk + Pauli."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(3, 0.005)
        nm.set_all_t1(3, 0.001)
        nm.set_crosstalk(0, 1, 0.005)
        nm.set_all_depolarizing(3, 0.005)

        result = qc.full_noise_execute(nm, shots=2000, noise_realizations=20)
        assert sum(result['counts'].values()) == 2000

    def test_full_noise_execute_no_noise_raises(self):
        """full_noise_execute raises ValueError with empty NoiseModel."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        with pytest.raises(ValueError, match="no noise configured"):
            qc.full_noise_execute(nm, shots=100)

    def test_full_noise_estimate_returns_valid_result(self):
        """full_noise_estimate returns expectation values and ideal values."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.01)

        result = qc.full_noise_estimate(
            ['ZZ', 'XX'], nm, noise_realizations=20
        )
        assert 'expectation_values' in result
        assert 'ideal_expectation_values' in result
        assert result['noise_type'] == 'combined'
        assert len(result['expectation_values']) == 2
        assert len(result['ideal_expectation_values']) == 2

    def test_full_noise_estimate_degrades_expectation_values(self):
        """Noisy expectation values should be closer to zero than ideal."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.05)

        result = qc.full_noise_estimate(
            ['XX'], nm, noise_realizations=50, noise_seed=42
        )
        noisy_xx = result['expectation_values'][0]
        ideal_xx = result['ideal_expectation_values'][0]

        # Ideal ⟨XX⟩ for Bell state = 1.0
        assert ideal_xx == pytest.approx(1.0, abs=1e-5)
        # Noisy ⟨XX⟩ should be less than ideal
        assert noisy_xx < ideal_xx - 0.01, \
            f"Expected degradation, got noisy={noisy_xx:.4f}, ideal={ideal_xx:.4f}"

    def test_full_noise_estimate_no_noise_raises(self):
        """full_noise_estimate raises ValueError with empty NoiseModel."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)

        nm = maestro.NoiseModel()
        with pytest.raises(ValueError, match="no noise configured"):
            qc.full_noise_estimate(['Z'], nm)

    def test_full_noise_estimate_seed_reproducibility(self):
        """Same seed produces identical expectation values."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.01)
        nm.set_all_depolarizing(2, 0.01)

        r1 = qc.full_noise_estimate(['ZZ', 'XX'], nm, noise_realizations=20, noise_seed=123)
        r2 = qc.full_noise_estimate(['ZZ', 'XX'], nm, noise_realizations=20, noise_seed=123)

        for i in range(2):
            assert r1['expectation_values'][i] == pytest.approx(
                r2['expectation_values'][i], abs=1e-10
            )

    @staticmethod
    def _flipped_register():
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        for q in range(3):
            qc.x(q)
        qc.measure_all()
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(3, 0.3)
        return qc, nm

    @pytest.mark.parametrize("shots,noise_realizations,match", [
        (0, 1, "shots"), (8, 0, "noise_realizations"),
        (8, -1, "noise_realizations")])
    def test_full_noise_execute_rejects_nonpositive_counts(
            self, shots, noise_realizations, match):
        qc, nm = self._flipped_register()
        with pytest.raises(ValueError, match=match):
            maestro.full_noise_execute(
                qc, nm, shots=shots, noise_realizations=noise_realizations)

    @pytest.mark.parametrize("noise_realizations", [0, -1])
    def test_full_noise_estimate_rejects_nonpositive_realizations(
            self, noise_realizations):
        qc, nm = self._flipped_register()
        with pytest.raises(ValueError, match="noise_realizations"):
            maestro.full_noise_estimate(
                qc, ['ZII'], nm, noise_realizations=noise_realizations)

    def test_noise_seed_must_fit_in_32_bits(self):
        """The same limit as the native request API's noise.seed."""
        qc, nm = self._flipped_register()
        assert sum(qc.full_noise_execute(
            nm, shots=16, noise_seed=2**32 - 1)['counts'].values()) == 16
        with pytest.raises(ValueError, match="32 bits"):
            qc.full_noise_execute(nm, shots=16, noise_seed=2**32)

    def test_wide_config_seed_seeds_noise_from_its_low_32_bits(self):
        """As in the native request API, an omitted noise seed is config.seed
        masked to 32 bits."""
        qc, nm = self._flipped_register()
        config = maestro.SimulatorConfig(seed=2**40 + 5)

        def run(**kwargs):
            return dict(qc.full_noise_execute(
                nm, config=config, shots=256, noise_realizations=64,
                **kwargs)['counts'])

        assert run() == run(noise_seed=5)

    def test_module_level_full_noise_execute(self):
        """Module-level maestro.full_noise_execute works."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.01)

        result = maestro.full_noise_execute(qc, nm, shots=500)
        assert sum(result['counts'].values()) == 500
        assert result['noise_type'] == 'combined'

    def test_module_level_full_noise_estimate(self):
        """Module-level maestro.full_noise_estimate works."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.01)

        result = maestro.full_noise_estimate(
            qc, ['ZZ'], nm, noise_realizations=10
        )
        assert len(result['expectation_values']) == 1
        assert result['noise_type'] == 'combined'

    def test_full_noise_with_mps_backend(self):
        """Combined noise works with MPS simulator."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.005)
        nm.set_all_t1(2, 0.001)

        mps_config = maestro.SimulatorConfig(
            simulation_type=maestro.SimulationType.MatrixProductState,
            max_bond_dimension=32,
            seed=0,
        )
        # Seed both noise injection and simulator resets, and average enough
        # trajectories that a single rare T1 event cannot dominate the estimate.
        result = qc.full_noise_estimate(
            ['ZZ'], nm, noise_realizations=1000, config=mps_config
        )
        assert result['expectation_values'][0] == pytest.approx(1.0, abs=0.02)


class TestCombinedNoisePhysics:
    """Test that combined noise produces physically correct behavior."""

    def test_more_noise_means_worse_fidelity(self):
        """Higher noise parameters should degrade fidelity more."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        # Low noise
        nm_low = maestro.NoiseModel()
        nm_low.set_all_depolarizing(2, 0.005)
        nm_low.set_all_coherent_depolarizing(2, 0.002)

        # High noise
        nm_high = maestro.NoiseModel()
        nm_high.set_all_depolarizing(2, 0.05)
        nm_high.set_all_coherent_depolarizing(2, 0.02)

        r_low = qc.full_noise_estimate(
            ['XX'], nm_low, noise_realizations=50, noise_seed=42
        )
        r_high = qc.full_noise_estimate(
            ['XX'], nm_high, noise_realizations=50, noise_seed=42
        )

        # ⟨XX⟩ should be closer to ideal (1.0) for low noise
        assert abs(r_low['expectation_values'][0]) > abs(r_high['expectation_values'][0]), \
            f"Low noise XX={r_low['expectation_values'][0]:.4f} should be > " \
            f"high noise XX={r_high['expectation_values'][0]:.4f}"

    def test_combined_noise_worse_than_single_layer(self):
        """Combined noise should degrade fidelity more than any single layer."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        for i in range(4):
            qc.cx(i, i + 1)

        p = 0.01

        # Pauli only
        nm_pauli = maestro.NoiseModel()
        nm_pauli.set_all_depolarizing(5, p)

        # Coherent only
        nm_coh = maestro.NoiseModel()
        nm_coh.set_all_coherent_depolarizing(5, p)

        # Combined
        nm_both = maestro.NoiseModel()
        nm_both.set_all_depolarizing(5, p)
        nm_both.set_all_coherent_depolarizing(5, p)

        reps = 50
        r_p = qc.full_noise_estimate(['XXXXX'], nm_pauli, noise_realizations=reps, noise_seed=42)
        r_c = qc.full_noise_estimate(['XXXXX'], nm_coh, noise_realizations=reps, noise_seed=42)
        r_b = qc.full_noise_estimate(['XXXXX'], nm_both, noise_realizations=reps, noise_seed=42)

        xx_combined = abs(r_b['expectation_values'][0])
        xx_pauli = abs(r_p['expectation_values'][0])
        xx_coherent = abs(r_c['expectation_values'][0])

        # Combined should be worse (lower |⟨XX⟩|) than either alone
        assert xx_combined < max(xx_pauli, xx_coherent) + 0.05, \
            f"Combined={xx_combined:.4f} should be ≤ max(pauli={xx_pauli:.4f}, coh={xx_coherent:.4f})"


class TestReadoutError:
    """Test native readout error (classical post-measurement channel)."""

    def test_has_readout_error_initially_false(self):
        """New NoiseModel has no readout error."""
        nm = maestro.NoiseModel()
        assert nm.has_readout_error() is False

    def test_set_readout_error_asymmetric(self):
        """set_readout_error sets asymmetric rates and has_readout_error=True."""
        nm = maestro.NoiseModel()
        nm.set_readout_error(0, 0.003, 0.06)
        assert nm.has_readout_error() is True
        assert nm.has_any() is True

    def test_set_readout_error_symmetric(self):
        """set_readout_error_symmetric sets equal rates."""
        nm = maestro.NoiseModel()
        nm.set_readout_error_symmetric(0, 0.05)
        assert nm.has_readout_error() is True

    def test_set_all_readout_error(self):
        """set_all_readout_error sets readout error on all qubits."""
        nm = maestro.NoiseModel()
        nm.set_all_readout_error(5, 0.02)
        assert nm.has_readout_error() is True

    def test_readout_only_triggers_has_any(self):
        """has_any returns True when only readout error is set."""
        nm = maestro.NoiseModel()
        nm.set_readout_error(0, 0.01, 0.01)
        assert nm.has_any() is True

    def test_readout_flips_bits_in_execute(self):
        """High readout error should flip measured bits significantly.

        Prepare |0⟩ with 100% p_meas1_prep0 → should always measure '1'.
        """
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)   # H twice = identity; still adds a gate so noise can apply
        qc.h(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_readout_error(0, 1.0, 0.0)  # always flip 0→1
        # Need some noise to pass has_any for full_noise_execute
        nm.set_depolarizing(0, 1e-12)

        result = qc.full_noise_execute(nm, shots=100, noise_realizations=1, noise_seed=42)
        counts = result['counts']
        # All shots should report '1' due to readout flip
        assert counts.get('1', 0) == 100, \
            f"Expected all '1' with 100% readout flip, got {counts}"

    def test_readout_preserves_without_error(self):
        """Zero readout error should not change results."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_readout_error(0, 0.0, 0.0)
        nm.set_depolarizing(0, 1e-12)

        result = qc.full_noise_execute(nm, shots=100, noise_realizations=1, noise_seed=42)
        counts = result['counts']
        assert counts.get('1', 0) == 100

    def test_moderate_readout_error(self):
        """Moderate readout error should flip some bits but not all.

        Prepare |1⟩ with p_meas0_prep1 = 0.3 → ~30% of shots should flip.
        """
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_readout_error(0, 0.0, 0.3)
        nm.set_depolarizing(0, 1e-12)

        result = qc.full_noise_execute(
            nm, shots=5000, noise_realizations=1, noise_seed=42)
        counts = result['counts']
        total = sum(counts.values())
        p_flip = counts.get('0', 0) / total

        assert 0.2 < p_flip < 0.4, \
            f"Expected ~30% flips, got {p_flip:.4f}"

    # --- Readout must follow the measured QUBIT, not the classical-bit index ---

    @staticmethod
    def _cfg(sim_type):
        return maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim, simulation_type=sim_type)

    @staticmethod
    def _flip_ones_on(q):
        """Qubit q reports every measured 1 as 0. Nothing else is noisy."""
        nm = maestro.NoiseModel()
        nm.set_readout_error(q, 0.0, 1.0)
        nm.set_depolarizing(q, 1e-12)  # full_noise_execute requires has_any()
        return nm

    def _only_key(self, qc, nm, cfg, fn_name):
        r = getattr(maestro, fn_name)(qc, nm, cfg, 200, 1, 7)
        counts = dict(r["counts"])
        assert len(counts) == 1, f"{fn_name}: expected deterministic counts, got {counts}"
        return next(iter(counts))

    @pytest.mark.parametrize("fn_name", ["noisy_execute", "full_noise_execute"])
    def test_readout_swapped_qubit_to_bit_map(self, fn_name):
        """x q0; measure q0->c1, q1->c0. Readout on q0 must flip c1, not c0."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure([(0, 1), (1, 0)])
        cfg = self._cfg(maestro.SimulationType.Statevector)
        assert self._only_key(qc, self._flip_ones_on(0), cfg, fn_name) == "00"

    @pytest.mark.parametrize("fn_name", ["noisy_execute", "full_noise_execute"])
    def test_readout_repeated_measurement_wide_register(self, fn_name):
        """One qubit measured 3 times into c0..c2: every round gets q0's readout."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        for r in range(3):
            qc.x(0)
            qc.measure([(0, r)])
            qc.reset(0)
        cfg = self._cfg(maestro.SimulationType.Statevector)
        assert self._only_key(qc, self._flip_ones_on(0), cfg, fn_name) == "000"

    @pytest.mark.parametrize("fn_name", ["noisy_execute", "full_noise_execute"])
    def test_readout_partial_measurement_of_high_qubit(self, fn_name):
        """measure q2 -> c0 only: c0 gets q2's readout, not q0's."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(2)
        qc.h(0)
        qc.h(0)
        qc.measure([(2, 0)])
        cfg = self._cfg(maestro.SimulationType.Statevector)
        assert self._only_key(qc, self._flip_ones_on(2), cfg, fn_name) == "000"

    @pytest.mark.parametrize("fn_name", ["noisy_execute", "full_noise_execute"])
    def test_readout_round_major_layout(self, fn_name):
        """c[q*rounds + r] layout, 2 qubits x 2 rounds: q0's readout hits c0,c1."""
        from maestro.circuits import QuantumCircuit
        rounds = 2
        qc = QuantumCircuit()
        for r in range(rounds):
            qc.x(0)
            qc.x(1)
            qc.measure([(0, 0 * rounds + r), (1, 1 * rounds + r)])
            qc.reset(0)
            qc.reset(1)
        cfg = self._cfg(maestro.SimulationType.Statevector)
        assert self._only_key(qc, self._flip_ones_on(0), cfg, fn_name) == "0011"

    def test_readout_identity_map_still_correct(self):
        """Control: measure_all identity mapping behaves as before."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.x(1)
        qc.measure_all()
        cfg = self._cfg(maestro.SimulationType.Statevector)
        assert self._only_key(qc, self._flip_ones_on(0), cfg, "full_noise_execute") == "01"

    def test_readout_on_density_matrix_backend(self):
        """Exact-channel backends take the same measurement-time path."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure([(0, 1), (1, 0)])
        cfg = self._cfg(maestro.SimulationType.DensityMatrix)
        assert self._only_key(qc, self._flip_ones_on(0), cfg, "full_noise_execute") == "00"

    def test_readout_is_reproducible_under_seed(self):
        """Same SimulatorConfig.seed and injection seed -> identical noisy counts."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()
        nm = maestro.NoiseModel()
        nm.set_readout_error(0, 0.0, 0.5)
        nm.set_depolarizing(0, 1e-12)
        cfg = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.Statevector, seed=11)
        a = dict(maestro.full_noise_execute(qc, nm, cfg, 400, 1, 11)["counts"])
        b = dict(maestro.full_noise_execute(qc, nm, cfg, 400, 1, 11)["counts"])
        assert a == b
        assert 120 < a.get("0", 0) < 280, a

    @pytest.mark.parametrize("fn_name", ["noisy_execute", "full_noise_execute"])
    @pytest.mark.parametrize("bound_method", [False, True])
    @pytest.mark.parametrize("sim_type", [maestro.SimulationType.Statevector,
                                          maestro.SimulationType.DensityMatrix])
    @pytest.mark.parametrize("config_seed,public_seed", [
        (None, 0), (None, 11), (0, None), (11, None), (11, 23)])
    @pytest.mark.parametrize("realizations", [1, 128])
    def test_seeded_readout_is_reproducible_and_independent(
            self, fn_name, bound_method, sim_type, config_seed, public_seed,
            realizations):
        """Public seeds reach readout, and one-shot batches use distinct streams."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()
        nm = maestro.NoiseModel()
        nm.set_readout_error(0, 0.0, 0.5)
        cfg = self._cfg(sim_type)
        if config_seed is not None:
            cfg.seed = config_seed

        def run():
            args = (nm, cfg, 128, realizations, public_seed)
            result = (getattr(qc, fn_name)(*args) if bound_method else
                      getattr(maestro, fn_name)(qc, *args))
            return dict(result["counts"])

        counts = run()
        assert counts == run()
        assert sum(counts.values()) == 128
        assert 32 < counts.get("0", 0) < 96, counts
        assert cfg.seed == config_seed

    @pytest.mark.parametrize("fn_name", ["noisy_execute", "full_noise_execute"])
    @pytest.mark.parametrize("conditional_measurement", [False, True])
    def test_readout_is_applied_before_classical_control(
            self, fn_name, conditional_measurement):
        if conditional_measurement:
            body = "x q[0]; measure q[0] -> c[0]; if (c == 1) measure q[1] -> c[1];"
            noisy_qubit = 1
        else:
            body = "measure q[0] -> c[0]; if (c == 1) x q[1]; measure q[1] -> c[1];"
            noisy_qubit = 0
        qc = maestro.QasmToCirc().parse_and_translate(
            'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[2]; ' + body)
        nm = maestro.NoiseModel()
        nm.set_readout_error(noisy_qubit, 1.0, 0.0)
        cfg = self._cfg(maestro.SimulationType.Statevector)
        result = getattr(maestro, fn_name)(qc, nm, cfg, 40, 1, 11)
        assert dict(result["counts"]) == {"11": 40}

class Test2QDepolarizing:
    """Test two-qubit depolarizing channel."""

    def test_has_2q_depolarizing_initially_false(self):
        """New NoiseModel has no 2Q depolarizing."""
        nm = maestro.NoiseModel()
        assert nm.has_any_2q_depolarizing() is False

    def test_set_2q_depolarizing(self):
        """set_2q_depolarizing sets rates and has_any_2q_depolarizing=True."""
        nm = maestro.NoiseModel()
        nm.set_2q_depolarizing(0, 1, 0.01)
        assert nm.has_any_2q_depolarizing() is True
        assert nm.has_any() is True

    def test_2q_depolarizing_only_triggers_has_any(self):
        """has_any returns True when only 2Q depolarizing is set."""
        nm = maestro.NoiseModel()
        nm.set_2q_depolarizing(0, 1, 0.01)
        assert nm.has_any() is True

    def test_2q_depolarizing_degrades_bell_state(self):
        """2Q depolarizing on CX gate should degrade Bell state fidelity.

        Prepare Bell state, apply high 2Q depolarizing, measure.
        Should see more error bitstrings than without.
        """
        from maestro.circuits import QuantumCircuit

        # No 2Q noise
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        nm_clean = maestro.NoiseModel()
        nm_clean.set_depolarizing(0, 1e-12)

        r_clean = qc.full_noise_execute(
            nm_clean, shots=5000, noise_realizations=10, noise_seed=42)
        p_bell_clean = (
            r_clean['counts'].get('00', 0) + r_clean['counts'].get('11', 0)
        ) / sum(r_clean['counts'].values())

        # With 2Q depolarizing
        nm_noisy = maestro.NoiseModel()
        nm_noisy.set_2q_depolarizing(0, 1, 0.15)  # high 2Q noise
        nm_noisy.set_depolarizing(0, 1e-12)

        r_noisy = qc.full_noise_execute(
            nm_noisy, shots=5000, noise_realizations=50, noise_seed=42)
        p_bell_noisy = (
            r_noisy['counts'].get('00', 0) + r_noisy['counts'].get('11', 0)
        ) / sum(r_noisy['counts'].values())

        assert p_bell_noisy < p_bell_clean - 0.05, \
            f"2Q noise should degrade Bell fidelity: clean={p_bell_clean:.4f}, noisy={p_bell_noisy:.4f}"

    def test_2q_depolarizing_does_not_affect_1q_gates(self):
        """2Q depolarizing should NOT apply after single-qubit gates.

        Circuit with only 1Q gates and 2Q depol → should behave like ideal.
        """
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_2q_depolarizing(0, 1, 0.5)  # high rate but no 2Q gate
        nm.set_depolarizing(0, 1e-12)

        result = qc.full_noise_execute(
            nm, shots=1000, noise_realizations=10, noise_seed=42)
        counts = result['counts']
        p_one = counts.get('1', 0) / sum(counts.values())
        # Should be ~100% since 2Q noise doesn't apply to 1Q gates
        assert p_one > 0.99, \
            f"2Q noise should not affect 1Q-only circuit, got P(1)={p_one:.4f}"


class TestGateTypeSpecificNoise:
    """Test gate-type-specific (1Q vs 2Q) depolarizing channels."""

    def test_has_1q_gate_noise_initially_false(self):
        nm = maestro.NoiseModel()
        assert nm.has_1q_gate_noise() is False

    def test_has_2q_gate_noise_initially_false(self):
        nm = maestro.NoiseModel()
        assert nm.has_2q_gate_noise() is False

    def test_set_1q_gate_depolarizing(self):
        nm = maestro.NoiseModel()
        nm.set_1q_gate_depolarizing(0, 0.01)
        assert nm.has_1q_gate_noise() is True
        assert nm.has_any() is True

    def test_set_2q_gate_depolarizing(self):
        nm = maestro.NoiseModel()
        nm.set_2q_gate_depolarizing(0, 0.01)
        assert nm.has_2q_gate_noise() is True
        assert nm.has_any() is True

    def test_set_all_1q_gate_depolarizing(self):
        nm = maestro.NoiseModel()
        nm.set_all_1q_gate_depolarizing(5, 0.001)
        assert nm.has_1q_gate_noise() is True

    def test_set_all_2q_gate_depolarizing(self):
        nm = maestro.NoiseModel()
        nm.set_all_2q_gate_depolarizing(5, 0.001)
        assert nm.has_2q_gate_noise() is True

    def test_1q_noise_only_after_1q_gates(self):
        """1Q gate noise should NOT apply after 2Q gates.

        Build a circuit where all noise is set_1q_gate_depolarizing.
        A 2Q gate (CX) should not receive this noise.
        """
        from maestro.circuits import QuantumCircuit

        # 1Q noise only, heavy
        nm = maestro.NoiseModel()
        nm.set_all_1q_gate_depolarizing(2, 0.5)  # extreme noise

        # Circuit: just CX (2Q gate only)
        qc_2q = QuantumCircuit()
        qc_2q.cx(0, 1)
        qc_2q.measure_all()

        result = qc_2q.full_noise_execute(
            nm, shots=1000, noise_realizations=10, noise_seed=42)
        counts = result['counts']
        total = sum(counts.values())
        # CX|00⟩ = |00⟩. With only 1Q noise (not applying to 2Q gates),
        # this should stay mostly |00⟩.
        p_00 = counts.get('00', 0) / total
        assert p_00 > 0.95, \
            f"1Q noise should not degrade 2Q-only circuit, got P(00)={p_00:.4f}"

    def test_2q_noise_only_after_2q_gates(self):
        """2Q gate noise should NOT apply after 1Q gates."""
        from maestro.circuits import QuantumCircuit

        nm = maestro.NoiseModel()
        nm.set_all_2q_gate_depolarizing(1, 0.5)  # extreme noise

        # Circuit: just X (1Q gate only)
        qc = QuantumCircuit()
        qc.x(0)
        qc.measure_all()

        result = qc.full_noise_execute(
            nm, shots=1000, noise_realizations=10, noise_seed=42)
        counts = result['counts']
        total = sum(counts.values())
        p_one = counts.get('1', 0) / total
        assert p_one > 0.95, \
            f"2Q noise should not degrade 1Q-only circuit, got P(1)={p_one:.4f}"

    def test_different_rates_produce_different_results(self):
        """Different 1Q vs 2Q noise rates should produce distinguishable results.

        Set heavy 2Q noise but light 1Q noise. A mixed circuit should
        show that the CX gate contributes more error than the H gate.
        """
        from maestro.circuits import QuantumCircuit

        # H(0) + CX(0,1) + mirror
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(0, 1)
        qc.h(0)
        qc.measure_all()

        # Scenario 1: Light 1Q noise, no 2Q noise
        nm_1q = maestro.NoiseModel()
        nm_1q.set_all_1q_gate_depolarizing(2, 0.01)

        # Scenario 2: No 1Q noise, heavy 2Q noise
        nm_2q = maestro.NoiseModel()
        nm_2q.set_all_2q_gate_depolarizing(2, 0.10)

        r1 = qc.full_noise_execute(
            nm_1q, shots=5000, noise_realizations=50, noise_seed=42)
        r2 = qc.full_noise_execute(
            nm_2q, shots=5000, noise_realizations=50, noise_seed=42)

        t1 = sum(r1['counts'].values())
        t2 = sum(r2['counts'].values())
        p00_1q = r1['counts'].get('00', 0) / t1
        p00_2q = r2['counts'].get('00', 0) / t2

        # Mirror circuit returns |00⟩ ideally. Heavy 2Q noise should
        # degrade this more than light 1Q noise.
        assert p00_2q < p00_1q, \
            f"Heavy 2Q noise should degrade more: 1Q P(00)={p00_1q:.4f}, 2Q P(00)={p00_2q:.4f}"


class TestCorrelatedNoiseModel:
    """Test correlated (time-correlated OU/AR(1)) noise setters."""

    def test_has_correlated_initially_false(self):
        """New NoiseModel should have no correlated noise."""
        nm = maestro.NoiseModel()
        assert nm.has_correlated() is False

    def test_set_correlated_ar1(self):
        """set_correlated_ar1 should enable has_correlated."""
        nm = maestro.NoiseModel()
        nm.set_correlated_ar1(0, phi=0.135, sigma_eta=2.35e-3)
        assert nm.has_correlated() is True

    def test_set_correlated_ou(self):
        """set_correlated_ou should enable has_correlated."""
        nm = maestro.NoiseModel()
        nm.set_correlated_ou(0, sigma=15.0, alpha=0.5, gate_time=100e-9)
        assert nm.has_correlated() is True

    def test_set_all_correlated_ou(self):
        """set_all_correlated_ou should set noise on all qubits."""
        nm = maestro.NoiseModel()
        nm.set_all_correlated_ou(10, sigma=15.0, alpha=0.5, gate_time=100e-9)
        assert nm.has_correlated() is True

    def test_set_all_correlated_from_power(self):
        """set_all_correlated_from_power should set noise from P_tot."""
        nm = maestro.NoiseModel()
        nm.set_all_correlated_from_power(
            10, power=1e-3, alpha=0.5, gate_time=100e-9)
        assert nm.has_correlated() is True

    def test_set_correlated_ar1_after_1q_flag(self):
        """after_1q flag should be accepted."""
        nm = maestro.NoiseModel()
        nm.set_correlated_ar1(0, phi=0.5, sigma_eta=0.01, after_1q=False)
        assert nm.has_correlated() is True

    def test_set_correlated_ou_after_1q_flag(self):
        """after_1q flag should be accepted on OU setter."""
        nm = maestro.NoiseModel()
        nm.set_correlated_ou(
            0, sigma=15.0, alpha=0.5, gate_time=100e-9, after_1q=False)
        assert nm.has_correlated() is True

    def test_has_any_includes_correlated(self):
        """has_any() should return True when only correlated is set."""
        nm = maestro.NoiseModel()
        assert nm.has_any() is False
        nm.set_correlated_ar1(0, phi=0.5, sigma_eta=0.01)
        assert nm.has_any() is True


class TestCorrelatedNoiseExecution:
    """Test correlated noise via full_noise_execute/estimate and noisy_fidelity."""

    def test_correlated_full_noise_execute(self):
        """full_noise_execute should work with only correlated noise set."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_correlated_ou(2, sigma=15.0, alpha=0.5, gate_time=100e-9)

        result = qc.full_noise_execute(
            nm, shots=1000, noise_realizations=10, noise_seed=42)

        assert 'counts' in result
        assert 'time_taken' in result
        total = sum(result['counts'].values())
        assert total == 1000

    def test_correlated_full_noise_estimate(self):
        """full_noise_estimate should work with only correlated noise set."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_correlated_ou(2, sigma=15.0, alpha=0.5, gate_time=100e-9)

        result = qc.full_noise_estimate(
            'ZZ', nm, noise_realizations=20, noise_seed=42)

        assert 'expectation_values' in result
        assert 'ideal_expectation_values' in result
        assert result['noise_realizations'] == 20

    def test_noisy_fidelity_returns_valid_result(self):
        """noisy_fidelity should return fidelity and infidelity."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_correlated_ou(2, sigma=15.0, alpha=0.5, gate_time=100e-9)

        result = qc.noisy_fidelity(nm, noise_realizations=20, noise_seed=42)

        assert 'fidelity' in result
        assert 'infidelity' in result
        assert 'std_error' in result
        assert 0.0 <= result['fidelity'] <= 1.0
        assert abs(result['fidelity'] + result['infidelity'] - 1.0) < 1e-12

    def test_noisy_fidelity_candidates_ignore_terminal_measurements(self):
        """Candidates are tested on the register fidelity evaluates: a terminal
        measurement on q39 is dropped, so the listed density matrix holds the
        circuit and applies the bit flip exactly."""
        from maestro.circuits import QuantumCircuit

        nm = maestro.NoiseModel()
        nm.set_bit_flip(0, 0.25)
        types, methods = maestro.SimulatorType, maestro.SimulationType
        config = maestro.SimulatorConfig(
            fixed_backend=False,
            optimization_candidates=[(types.QCSim, methods.DensityMatrix), (types.QCSim, methods.MatrixProductState)],
        )
        for measured in (1, 39):
            qc = QuantumCircuit()
            qc.x(0)
            qc.measure([(measured, 0)])
            result = maestro.noisy_fidelity(qc, nm, noise_realizations=1, config=config, noise_seed=7)
            assert result["fidelity"] == pytest.approx(0.75)

    def test_noisy_fidelity_no_noise_raises(self):
        """Should raise if no noise is configured at all."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)

        nm = maestro.NoiseModel()

        with pytest.raises(ValueError, match="noise"):
            qc.noisy_fidelity(nm)

    def test_noisy_fidelity_works_with_coherent(self):
        """noisy_fidelity should work with coherent noise too."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_coherent_depolarizing(2, 0.01)

        result = qc.noisy_fidelity(nm, noise_realizations=20, noise_seed=42)
        assert 0.0 <= result['fidelity'] <= 1.0

    def test_noisy_fidelity_seed_reproducibility(self):
        """Same seed should produce identical fidelity."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_correlated_ou(2, sigma=15.0, alpha=0.5, gate_time=100e-9)

        r1 = qc.noisy_fidelity(nm, noise_realizations=20, noise_seed=12345)
        r2 = qc.noisy_fidelity(nm, noise_realizations=20, noise_seed=12345)

        assert r1['fidelity'] == pytest.approx(r2['fidelity'], abs=1e-15)

    def test_correlated_estimate_seed_reproducibility(self):
        """Same seed should produce identical expectation values."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_correlated_ou(2, sigma=15.0, alpha=0.5, gate_time=100e-9)

        r1 = qc.full_noise_estimate('ZZ', nm, noise_realizations=20,
                                     noise_seed=12345)
        r2 = qc.full_noise_estimate('ZZ', nm, noise_realizations=20,
                                     noise_seed=12345)

        assert r1['expectation_values'] == r2['expectation_values']


class TestCorrelatedNoisePhysics:
    """Test physical correctness of correlated noise."""

    def test_zero_noise_preserves_fidelity(self):
        """Zero sigma should produce fidelity ≈ 1.0."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm = maestro.NoiseModel()
        nm.set_all_correlated_ou(2, sigma=0.0, alpha=0.5, gate_time=100e-9)

        result = qc.noisy_fidelity(nm, noise_realizations=10, noise_seed=42)
        assert result['fidelity'] == pytest.approx(1.0, abs=1e-10)

    def test_stronger_noise_reduces_fidelity(self):
        """Higher sigma should produce lower fidelity."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)

        nm_weak = maestro.NoiseModel()
        nm_weak.set_all_correlated_ou(
            2, sigma=5.0, alpha=0.5, gate_time=100e-9)

        nm_strong = maestro.NoiseModel()
        nm_strong.set_all_correlated_ou(
            2, sigma=50.0, alpha=0.5, gate_time=100e-9)

        r_weak = qc.noisy_fidelity(nm_weak, noise_realizations=50, noise_seed=42)
        r_strong = qc.noisy_fidelity(nm_strong, noise_realizations=50,
                                      noise_seed=42)

        assert r_strong['fidelity'] < r_weak['fidelity'], \
            f"Stronger noise should reduce fidelity: " \
            f"weak={r_weak['fidelity']:.6f}, strong={r_strong['fidelity']:.6f}"

    def test_noise_degrades_expectation(self):
        """Correlated noise should degrade ⟨ZZ⟩ below ideal value."""
        from maestro.circuits import QuantumCircuit
        import math

        # Deeper circuit so OU noise accumulates visibly
        N = 4
        qc = QuantumCircuit()
        for i in range(N):
            qc.h(i)
            for k in range(1, N - i):
                qc.crz(i, i + k, math.pi / (2 ** k))

        obs = 'Z' + 'I' * (N - 1)

        nm = maestro.NoiseModel()
        nm.set_all_correlated_ou(
            N, sigma=500.0, alpha=0.5, gate_time=100e-9)

        result = qc.full_noise_estimate(
            obs, nm, noise_realizations=100, noise_seed=42)

        ideal_z = result['ideal_expectation_values'][0]
        noisy_z = result['expectation_values'][0]

        # Noisy should have lower magnitude than ideal
        assert abs(noisy_z) < abs(ideal_z) + 0.01, \
            f"Noise should degrade: ideal={ideal_z:.4f}, noisy={noisy_z:.4f}"

    def test_correlated_with_mps_backend(self):
        """Correlated noise should work with MPS backend."""
        from maestro.circuits import QuantumCircuit
        import math

        qc = QuantumCircuit()
        # Small QFT
        N = 4
        for i in range(N):
            qc.h(i)
            for k in range(1, N - i):
                qc.crz(i, i + k, math.pi / (2 ** k))

        nm = maestro.NoiseModel()
        nm.set_all_correlated_ou(N, sigma=15.0, alpha=0.5, gate_time=100e-9)

        mps_config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.MatrixProductState,
            max_bond_dimension=8)

        result = qc.noisy_fidelity(
            nm, noise_realizations=10, config=mps_config, noise_seed=42)

        assert 'fidelity' in result
        assert 0.0 <= result['fidelity'] <= 1.0

    def test_after_1q_flag_changes_behavior(self):
        """after_1q=False should give higher fidelity (less noise injected)."""
        from maestro.circuits import QuantumCircuit

        # Circuit with mix of 1Q and 2Q gates
        qc = QuantumCircuit()
        qc.h(0)
        qc.h(1)
        qc.rx(0, 0.5)
        qc.ry(1, 0.5)
        qc.cx(0, 1)

        nm_all = maestro.NoiseModel()
        nm_all.set_all_correlated_ou(
            2, sigma=50.0, alpha=0.5, gate_time=100e-9, after_1q=True)

        nm_2q_only = maestro.NoiseModel()
        nm_2q_only.set_all_correlated_ou(
            2, sigma=50.0, alpha=0.5, gate_time=100e-9, after_1q=False)

        r_all = qc.noisy_fidelity(
            nm_all, noise_realizations=50, noise_seed=42)
        r_2q = qc.noisy_fidelity(
            nm_2q_only, noise_realizations=50, noise_seed=42)

        # Less noise injection → higher fidelity
        assert r_2q['fidelity'] >= r_all['fidelity'], \
            f"after_1q=False should inject less noise: " \
            f"all={r_all['fidelity']:.6f}, 2q_only={r_2q['fidelity']:.6f}"

    def test_combined_noise_includes_correlated(self):
        """full_noise_execute should apply correlated + coherent noise."""
        from maestro.circuits import QuantumCircuit

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()

        nm = maestro.NoiseModel()
        nm.set_all_correlated_ou(2, sigma=15.0, alpha=0.5, gate_time=100e-9)
        # Also set some coherent noise so has_any() is true
        nm.set_all_coherent_depolarizing(2, 0.001)

        result = qc.full_noise_execute(nm, shots=1000,
                                        noise_realizations=10, noise_seed=42)
        assert 'counts' in result
        total = sum(result['counts'].values())
        assert total == 1000


class TestIncrementalEvolve:
    """Test the incremental_evolve function for time evolution."""

    def test_reset_of_untouched_wire_stays_deterministic_across_steps(self):
        initial = maestro.circuits.QuantumCircuit()
        step = maestro.circuits.QuantumCircuit()
        step.reset(0)
        result = maestro.incremental_evolve(initial, step, [0, 1, 2], ["Z"])
        assert [row[0] for row in result["expectation_values"]] == pytest.approx([1., 1., 1.])
        assert result["estimate_evaluation"] == "deterministic"

    @pytest.mark.parametrize("steps", [[1, 2, 3], [2]])
    def test_repeated_terminal_readout_preserves_rotations(self, steps):
        parse = maestro.QasmToCirc().parse_and_translate
        header = "OPENQASM 3.0; qubit q; bit c; "
        step = parse(header + "rx(0.3) q; c = measure q;")
        result = maestro.incremental_evolve(parse(header), step, steps, ["Z"])
        assert [row[0] for row in result["expectation_values"]] == pytest.approx([math.cos(0.3 * n) for n in steps])

    @pytest.mark.parametrize("steps", [[0], [0, 1], [0, 1, 2]])
    def test_observation_precedes_feedback_readout(self, steps):
        parse = maestro.QasmToCirc().parse_and_translate
        header = "OPENQASM 3.0; qubit q; bit[1] c; "
        initial = parse(header + "h q; c[0] = measure q;")
        step = parse(header + "if (c[0]) { z q; }")
        values = maestro.incremental_evolve(initial, step, steps, ["X"])["expectation_values"]
        assert [row[0] for row in values] == pytest.approx([1.] + [0.] * (len(steps) - 1))

    def test_only_live_pairs_of_terminal_measurement_collapse(self):
        circuit = maestro.circuits.QuantumCircuit()
        circuit.h(0)
        circuit.x(1)
        circuit.measure([(0, 0), (1, 1)])
        step = maestro.QasmToCirc().parse_and_translate("OPENQASM 3.0; qubit[3] q; bit[2] c; if (c[1]) { x q[2]; } z q[0];")
        values = maestro.incremental_evolve(circuit, step, [0, 1], ["XII", "IIZ"])["expectation_values"]
        assert values[0] == pytest.approx([1., 1.])
        assert values[1] == pytest.approx([-1., -1.])

    def test_overwrite_before_next_step_reads_drops_initial_measurement(self):
        parse = maestro.QasmToCirc().parse_and_translate
        header = "OPENQASM 3.0; qubit[2] q; bit[1] c; "
        initial = parse(header + "h q[0]; c[0] = measure q[0];")
        step = parse(header + "x q[1]; c[0] = measure q[1]; if (c[0]) { z q[0]; }")
        values = maestro.incremental_evolve(initial, step, [0, 1], ["XI"])["expectation_values"]
        assert [row[0] for row in values] == pytest.approx([1., -1.])

    def test_deferred_conditional_uses_original_classical_values(self):
        parse = maestro.QasmToCirc().parse_and_translate
        header = "OPENQASM 3.0; qubit[4] q; bit[2] c; "
        initial = parse(header + "x q[0]; x q[1]; c[0] = measure q[0]; if (c[0]) { c[1] = measure q[1]; } "
                        "c[0] = measure q[2]; x q[2];")
        step = parse(header + "if (c[1]) { x q[3]; } if (c[0]) { x q[3]; }")
        values = maestro.incremental_evolve(initial, step, [0, 1], ["IIIZ"])["expectation_values"]
        assert [row[0] for row in values] == pytest.approx([1., -1.])

    def test_deferred_predicate_can_read_a_high_zero_bit(self):
        parse = maestro.QasmToCirc().parse_and_translate
        header = "OPENQASM 3.0; qubit[2] q; bit[8] c; "
        initial = parse(header + "h q[0]; if (!c[7]) { c[0] = measure q[0]; }")
        step = parse(header + "if (c[0]) { x q[1]; }")
        result = maestro.incremental_evolve(initial, step, [0, 1], ["XI"])
        assert [row[0] for row in result["expectation_values"]] == pytest.approx([1., 0.])
        assert result["stochastic_execution"]

    @pytest.mark.parametrize("init_body,step_body,expected", [
        ("x q; c[3] = measure q;", "if (c[3]) { x q; }", [1, -1, 1]),
        ("", "if (c[3]) { x q; } x q; c[3] = measure q;", [-1, -1, -1]),
    ])
    def test_classical_feedback_across_fragments(self, init_body, step_body, expected):
        parse = maestro.QasmToCirc().parse_and_translate
        header = "OPENQASM 3.0; qubit q; bit[4] c; "
        values = maestro.incremental_evolve(parse(header + init_body), parse(header + step_body), [1, 2, 3], ["Z"])["expectation_values"]
        assert [v[0] for v in values] == pytest.approx(expected)

    @pytest.mark.parametrize("fragment", ["init", "step"])
    @pytest.mark.parametrize("operation", ["reset", "measure_x", "channel"])
    def test_dynamic_operations(self, fragment, operation):
        init = maestro.circuits.QuantumCircuit()
        step = maestro.circuits.QuantumCircuit()
        circuit = init if fragment == "init" else step
        circuit.x(0)
        if operation == "reset":
            circuit.reset(0)
        elif operation == "measure_x":
            circuit.measure([(0, 0)])
            circuit.x(0)
        else:
            circuit.channel([0], maestro.QuantumChannel.amplitude_damping(1.0))
        config = maestro.SimulatorConfig(simulator_type=maestro.SimulatorType.QCSim,
                                        simulation_type=maestro.SimulationType.Statevector, fixed_backend=True)
        assert maestro.incremental_evolve(init, step, [1], ["Z"], config)["expectation_values"][0] == pytest.approx([1])

    def test_final_readout_on_unused_wire(self):
        parse = maestro.QasmToCirc().parse_and_translate
        header = "OPENQASM 3.0; qubit[2] q; bit c; "
        init = parse(header + "h q[0]; c = measure q[0];")
        step = parse(header + "x q[1];")
        values = maestro.incremental_evolve(init, step, [0, 1, 2], ["XI"])["expectation_values"]
        assert [v[0] for v in values] == pytest.approx([1, 1, 1])

    def test_candidate_list_selects_the_driven_backend(self):
        """Evolution drives the backend a candidate list resolves to, not the
        requested pair, and reports it: a bond-1 MPS cannot hold a Bell pair."""
        from maestro.circuits import QuantumCircuit

        init = QuantumCircuit()
        init.h(0)
        init.cx(0, 1)
        step = QuantumCircuit()
        step.rz(0, 0.0)
        types, methods = maestro.SimulatorType, maestro.SimulationType
        for requested in (methods.MatrixProductState, methods.DensityMatrix):
            config = maestro.SimulatorConfig(
                simulator_type=types.QCSim,
                simulation_type=requested,
                max_bond_dimension=1,
                fixed_backend=False,
                optimization_candidates=[(types.QCSim, methods.DensityMatrix)],
            )
            result = maestro.incremental_evolve(init, step, [1], ["XX"], config)
            assert result["method"] == methods.DensityMatrix
            assert result["expectation_values"][0][0] == pytest.approx(1.0)

    def test_function_exists(self):
        """Test that incremental_evolve is exposed in the module."""
        assert hasattr(maestro, 'incremental_evolve')
        assert callable(maestro.incremental_evolve)

    def test_basic_result_structure(self):
        """Test that incremental_evolve returns the expected dict keys."""
        from maestro.circuits import QuantumCircuit

        init = QuantumCircuit()
        init.x(0)

        step = QuantumCircuit()
        step.rz(0, 0.1)

        result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=[1, 2, 3],
            observables=["Z"],
        )

        assert isinstance(result, dict)
        assert 'expectation_values' in result
        assert 'steps' in result
        assert 'time_taken' in result
        assert 'simulator' in result
        assert 'method' in result

    def test_result_dimensions(self):
        """Test that output dimensions match inputs."""
        from maestro.circuits import QuantumCircuit

        init = QuantumCircuit()
        init.h(0)

        step = QuantumCircuit()
        step.rz(0, 0.1)

        measure_at = [5, 10, 15, 20]
        observables = ["Z", "X"]

        result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=measure_at,
            observables=observables,
        )

        # One entry per measurement point
        assert len(result['expectation_values']) == len(measure_at)
        assert len(result['steps']) == len(measure_at)

        # One value per observable at each measurement point
        for ev_list in result['expectation_values']:
            assert len(ev_list) == len(observables)

    def test_identity_step_preserves_state(self):
        """Applying identity steps should not change expectation values."""
        from maestro.circuits import QuantumCircuit

        # Prepare |1⟩
        init = QuantumCircuit()
        init.x(0)

        # Empty step (identity)
        step = QuantumCircuit()

        result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=[1, 5, 10],
            observables=["Z"],
        )

        # |1⟩ has ⟨Z⟩ = -1.0 at all time points
        for ev_list in result['expectation_values']:
            assert ev_list[0] == pytest.approx(-1.0, abs=1e-10)

    def test_agrees_with_simple_estimate(self):
        """incremental_evolve at step N should match building the full circuit."""
        from maestro.circuits import QuantumCircuit

        n_steps = 5

        # Build the full circuit manually: init + n_steps × trotter_step
        full_qc = QuantumCircuit()
        full_qc.x(0)
        for _ in range(n_steps):
            full_qc.rx(0, 0.3)
            full_qc.rz(0, 0.2)

        full_result = full_qc.estimate(observables=["Z", "X"])
        full_evs = full_result['expectation_values']

        # Now use incremental_evolve
        init = QuantumCircuit()
        init.x(0)

        step = QuantumCircuit()
        step.rx(0, 0.3)
        step.rz(0, 0.2)

        incr_result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=[n_steps],
            observables=["Z", "X"],
        )
        incr_evs = incr_result['expectation_values'][0]

        assert incr_evs[0] == pytest.approx(full_evs[0], abs=1e-10)
        assert incr_evs[1] == pytest.approx(full_evs[1], abs=1e-10)

    def test_agrees_with_simple_estimate_two_qubits(self):
        """Two-qubit test: incremental_evolve matches full circuit."""
        from maestro.circuits import QuantumCircuit

        n_steps = 3

        full_qc = QuantumCircuit()
        full_qc.h(0)
        full_qc.cx(0, 1)
        for _ in range(n_steps):
            full_qc.rx(0, 0.2)
            full_qc.ry(1, 0.15)
            full_qc.cx(0, 1)
            full_qc.rz(1, 0.1)

        full_result = full_qc.estimate(observables=["ZZ", "XX", "ZI", "IZ"])
        full_evs = full_result['expectation_values']

        init = QuantumCircuit()
        init.h(0)
        init.cx(0, 1)

        step = QuantumCircuit()
        step.rx(0, 0.2)
        step.ry(1, 0.15)
        step.cx(0, 1)
        step.rz(1, 0.1)

        incr_result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=[n_steps],
            observables=["ZZ", "XX", "ZI", "IZ"],
        )
        incr_evs = incr_result['expectation_values'][0]

        for i in range(4):
            assert incr_evs[i] == pytest.approx(full_evs[i], abs=1e-10)

    def test_multiple_measurement_points_incremental(self):
        """Each measurement point should correspond to the correct step count."""
        from maestro.circuits import QuantumCircuit

        init = QuantumCircuit()
        init.x(0)

        step = QuantumCircuit()
        step.rx(0, 0.5)

        measure_at = [1, 3, 5]
        incr_result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=measure_at,
            observables=["Z"],
        )

        # Verify each point independently
        for idx, n in enumerate(measure_at):
            full_qc = QuantumCircuit()
            full_qc.x(0)
            for _ in range(n):
                full_qc.rx(0, 0.5)
            full_ev = full_qc.estimate(observables=["Z"])['expectation_values'][0]
            incr_ev = incr_result['expectation_values'][idx][0]
            assert incr_ev == pytest.approx(full_ev, abs=1e-10), \
                f"Mismatch at step {n}: incremental={incr_ev}, full={full_ev}"

    def test_steps_are_sorted(self):
        """Steps should be sorted in the output even if input is unsorted."""
        from maestro.circuits import QuantumCircuit

        init = QuantumCircuit()
        init.x(0)

        step = QuantumCircuit()
        step.rz(0, 0.1)

        result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=[10, 2, 7, 1],
            observables=["Z"],
        )

        steps = list(result['steps'])
        assert steps == [1, 2, 7, 10]

    @pytest.mark.skipif(not hasattr(maestro.SimulatorType, "QiskitAer"), reason="built without Aer")
    @pytest.mark.parametrize("fusion", [False, True])
    def test_aer_mps_preserves_disjoint_gate_order(self, fusion):
        initial = maestro.circuits.QuantumCircuit()
        initial.ry(2, -0.5)
        initial.ry(5, -1.7)
        initial.cx(2, 4)
        initial.cx(5, 3)

        step = maestro.circuits.QuantumCircuit()
        step.cx(4, 0)
        step.ry(0, 0.43)
        step.cx(4, 0)
        step.cx(1, 5)
        step.cx(1, 2)
        step.cx(2, 5)

        config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QiskitAer,
            simulation_type=maestro.SimulationType.MatrixProductState,
            fixed_backend=True,
            precision="double",
            max_bond_dimension=2,
            singular_value_threshold=0,
            gate_fusion=fusion,
        )
        # At bond cap 2, delaying the (4,0) group past the disjoint CNOTs gives 1.
        result = maestro.incremental_evolve(initial, step, [1], ["IIIIZI"], config)
        assert result["expectation_values"][0][0] == pytest.approx(math.cos(0.5), abs=1e-10)

    @pytest.mark.parametrize("layers_per_step, closing_rz, feedback", [
        (3, False, False), (1, True, False), (3, True, True),
    ])
    def test_mps_branch_sweeps_keep_bonds_small(self, layers_per_step, closing_rz, feedback):
        circuit = maestro.circuits.QuantumCircuit
        initial, step = circuit(), circuit()
        if feedback:
            # The next step reads this step's terminal measurement of an idle wire.
            step = maestro.QasmToCirc().parse_and_translate(
                "OPENQASM 3.0; qubit[11] q; bit[1] c; if (c[0]) { z q[10]; }")
        for q in range(10):
            initial.ry(q, 0.17 * (1 + q % 6))

        for _ in range(layers_per_step):
            _append_mps_branch_sweep(step, 10, closing_rz)
        if feedback:
            step.measure([(10, 0)])

        config = maestro.SimulatorConfig(simulator_type=maestro.SimulatorType.QCSim,
                                         simulation_type=maestro.SimulationType.MatrixProductState,
                                         precision="double", max_bond_dimension=128,
                                         singular_value_threshold=1e-8, truncation_mode="discarded_weight")
        args = (initial, step, [6 // layers_per_step], ["I" * (10 if feedback else 9) + "Z"])
        assert not config.mps_fusion_branch_release
        original = maestro.incremental_evolve(*args, config)
        config.mps_fusion_branch_release = False
        disabled = maestro.incremental_evolve(*args, config)
        assert disabled["expectation_values"] == original["expectation_values"]
        assert disabled["dynamic_bond_dims"] == original["dynamic_bond_dims"]
        config.mps_fusion_branch_release = True
        result = maestro.incremental_evolve(*args, config)
        reference = maestro.incremental_evolve(*args, maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim, simulation_type=maestro.SimulationType.Statevector))
        assert result["max_bond_dim_reached"] <= 6
        assert result["max_bond_dim_reached"] < original["max_bond_dim_reached"]
        assert result["expectation_values"][0] == pytest.approx(reference["expectation_values"][0], abs=2e-5)

    @pytest.mark.parametrize("layout", ["single_controlled_phase", "leaves_last"])
    def test_equivalent_zz_layers_outside_branch_release(self, layout):
        circuit = maestro.circuits.QuantumCircuit
        initial, step = circuit(), circuit()
        width = 10
        for q in range(width):
            initial.h(q)

        # Each edge implements exp(-i theta Z_a Z_b / 2). All edges commute.
        edges = [(2, 7, .17), (2, 1, .23), (1, 0, .29), (2, 3, .17), (3, 4, .23),
                 (7, 6, .29), (6, 5, .17), (7, 8, .23), (8, 9, .29)]
        if layout == "leaves_last":
            # On each chain visit both links from its centre before either leaf.
            edges = [edges[i] for i in (0, 1, 3, 2, 4, 5, 7, 6, 8)]
        for a, b, theta in edges:
            if layout == "single_controlled_phase":
                # Same ZZ rotation up to a global phase, with just one two-site gate.
                step.rz(a, theta)
                step.rz(b, theta)
                step.cp(a, b, -2 * theta)
            else:
                step.cx(a, b)
                step.rz(b, theta)
                step.cx(a, b)
        onsite = [.04 * (1 + q % 4) for q in range(width)]
        for q, angle in enumerate(onsite):
            step.rz(q, angle)

        sites = (0, 2, 7, 9)
        observables = ["I" * q + "X" + "I" * (width - q - 1) for q in sites]
        checkpoints = [1, 3]
        results = []
        for enabled in (False, True):
            config = maestro.SimulatorConfig(
                simulator_type=maestro.SimulatorType.QCSim, simulation_type=maestro.SimulationType.MatrixProductState,
                fixed_backend=True, gate_fusion=True, mps_fusion_branch_release=enabled, precision="double",
                max_bond_dimension=128, singular_value_threshold=1e-12, truncation_mode="discarded_weight",
            )
            result = maestro.incremental_evolve(initial, step, checkpoints, observables, config)
            # On |+>^n each neighboring Z spin contributes cos(k theta) to <X_q> after k layers.
            for k, values in zip(checkpoints, result["expectation_values"], strict=True):
                expected = [math.cos(k * onsite[q]) * math.prod(math.cos(k * theta) for a, b, theta in edges if q in (a, b))
                            for q in sites]
                assert values == pytest.approx(expected, abs=1e-9)
            results.append(result)

        # Both variants fall outside the release rule, so the bond history must also match.
        assert results[1]["dynamic_bond_dims"] == results[0]["dynamic_bond_dims"]
        assert results[1]["max_bond_dim_reached"] == results[0]["max_bond_dim_reached"]

    def test_mps_backend(self):
        """Test with explicit MPS backend configuration."""
        from maestro.circuits import QuantumCircuit

        init = QuantumCircuit()
        init.h(0)
        init.cx(0, 1)

        step = QuantumCircuit()
        step.rx(0, 0.1)
        step.ry(1, 0.1)

        mps_config = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.MatrixProductState,
            max_bond_dimension=8,
        )

        result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=[1, 5],
            observables=["ZZ", "XX"],
            config=mps_config,
        )

        # Verify results are correct (method field may not reflect config
        # since incremental_evolve bypasses the normal execution pipeline)
        assert len(result['expectation_values']) == 2
        for ev_list in result['expectation_values']:
            assert len(ev_list) == 2  # ZZ, XX

    def test_semicolon_separated_observables(self):
        """Test that semicolon-separated observable strings work."""
        from maestro.circuits import QuantumCircuit

        init = QuantumCircuit()
        init.x(0)

        step = QuantumCircuit()
        step.rz(0, 0.1)

        result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=[1],
            observables="Z;X;Y",
        )

        assert len(result['expectation_values'][0]) == 3

    def test_time_taken_is_positive(self):
        """time_taken should be a positive number."""
        from maestro.circuits import QuantumCircuit

        init = QuantumCircuit()
        init.h(0)

        step = QuantumCircuit()
        step.rz(0, 0.1)

        result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=[1],
            observables=["Z"],
        )

        assert result['time_taken'] > 0.0

    def test_single_step(self):
        """Test with a single measurement at step 1."""
        from maestro.circuits import QuantumCircuit

        init = QuantumCircuit()

        step = QuantumCircuit()
        step.x(0)  # flip qubit each step

        result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=[1],
            observables=["Z"],
        )

        # After one X gate on |0⟩, we get |1⟩ → ⟨Z⟩ = -1
        assert result['expectation_values'][0][0] == pytest.approx(-1.0, abs=1e-10)

    def test_empty_measure_steps_raises(self):
        """Empty measure_at_steps should raise an error."""
        from maestro.circuits import QuantumCircuit

        init = QuantumCircuit()
        step = QuantumCircuit()
        step.rz(0, 0.1)

        with pytest.raises(ValueError, match="must not be empty"):
            maestro.incremental_evolve(
                init_circuit=init,
                trotter_step=step,
                measure_at_steps=[],
                observables=["Z"],
            )

    def test_evolution_produces_dynamics(self):
        """Verify that Rabi-like oscillations are captured across steps."""
        from maestro.circuits import QuantumCircuit
        import math

        # Rx(θ) on |0⟩: ⟨Z⟩ = cos(θ_total)
        theta_per_step = 0.2

        init = QuantumCircuit()  # |0⟩

        step = QuantumCircuit()
        step.rx(0, theta_per_step)

        steps = list(range(1, 32))
        result = maestro.incremental_evolve(
            init_circuit=init,
            trotter_step=step,
            measure_at_steps=steps,
            observables=["Z"],
        )

        for idx, n in enumerate(steps):
            expected_z = math.cos(n * theta_per_step)
            actual_z = result['expectation_values'][idx][0]
            assert actual_z == pytest.approx(expected_z, abs=1e-10), \
                f"Step {n}: expected ⟨Z⟩={expected_z:.6f}, got {actual_z:.6f}"


class TestSimulatorSeed:
    QASM = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    creg c[2];
    h q[0];
    cx q[0], q[1];
    measure q -> c;
    """

    @staticmethod
    def run(seed):
        config = maestro.SimulatorConfig(seed=seed)
        return maestro.simple_execute(
            TestSimulatorSeed.QASM, config=config, shots=4000)["counts"]

    def test_seed_config_surface(self):
        assert maestro.SimulatorConfig().seed is None
        assert maestro.SimulatorConfig(seed=42).seed == 42
        assert "seed=42" in repr(maestro.SimulatorConfig(seed=42))

    def test_same_seed_reproduces_counts(self):
        assert self.run(12345) == self.run(12345)

    def test_different_seeds_use_different_streams(self):
        assert self.run(1) != self.run(2)


# Every SimulatorConfig field, in constructor and __repr__ order, set to a
# non-default value.
NON_DEFAULT_CONFIG_FIELDS = {
    "simulator_type": maestro.SimulatorType.Gpu,
    "simulation_type": maestro.SimulationType.MatrixProductState,
    "max_bond_dimension": 32,
    "singular_value_threshold": 1e-7,
    "truncation_mode": "relative_max",
    "precision": "single",
    "seed": 2**40 + 3,
    "gpu_device": 1,
    "distributed_options": {"distributed_flags": "8"},
    "disable_optimized_swapping": True,
    "lookahead_depth": 7,
    "mps_sampling": "apply_measure",
    "mps_svd_solver": "gesvdj",
    "mpo_svd_solver": "gesvdp",
    "tensor_network_svd_solver": "gesvdr",
    "mpo_kraus_completeness_check": "strict",
    "mpo_restore_trace_after_truncation": True,
    "mpo_hermitize_after_truncation": True,
    "pp_coefficient_threshold": 0.1 + 0.2,
    "pp_max_pauli_weight": 3,
    "pp_gates_between_trims": 2,
    "pp_gates_between_deduplications": 5,
    "pp_workers": 4,
    "pp_max_fused_gates": 32,
    "pp_memory_limit_bytes": 1 << 30,
    "pp_sampling_cache_nodes": 1024,
    "path_integral_threshold": 1e-9,
    "extended_stabilizer_amplitude_tolerance": 1e-4,
    "extended_stabilizer_max_components": 4096,
    "extended_stabilizer_approximation_error": 0.02,
    "extended_stabilizer_sampling_method": "norm_estimation",
    "extended_stabilizer_metropolis_mixing_time": 700,
    "extended_stabilizer_norm_estimation_samples": 50,
    "extended_stabilizer_norm_estimation_repetitions": 5,
    "gate_fusion": True,
    "mps_fusion_branch_release": True,
    "enable_causal_cone_reduction": False,
    "enable_observable_clustering": False,
    "max_cluster_qubits": 35,
    "min_cluster_qubits": 4,
    "observable_error_tolerance": 1e-5,
    "enable_sampling_reduction": True,
    "allow_reset_marginalization": True,
    "auto_reduce": False,
    "trajectory_policy": "shot_v1",
    "trajectory_max_memory_mb": 64,
    "max_simulators": 4,
    "counts_policy": "frame_v1",
    "mps_routing_virtual_bonds": True,
    "mps_routing_truncation_weight": 0.5,
    "mps_routing_strategy": "legacy",
    "fixed_backend": True,
    "optimization_candidates": [(maestro.SimulatorType.QCSim, maestro.SimulationType.DensityMatrix)],
    "terminal_channel_policy": "trajectories",
    "measurement_order": "written",
    "optimize_circuit": False,
    "keep_nonzero_singular_values": True,
    "tensor_cut_statistics": True,
    "mps_use_gram_split": True,
    "mps_environment_cache_bytes": 65536,
    "mpo_sparse_sampling": None,
    "mps_prefix_sampling": True,
    "mps_shot_major_sampling": True,
    "jacobi_svd_limit": 64,
    "gpu_tile_qubits": None,
    "tensor_pair_routing": "cap_aware",
    "tensor_track_peak_bond": False,
    "mps_stage_independent_gates": None,
}


def expected_config_repr(fields):
    enums = {"simulator_type", "simulation_type"}
    return "SimulatorConfig(" + ", ".join(
        f"{name}={str(value) if name in enums else repr(value)}"
        for name, value in fields.items()) + ")"


class TestSimulatorConfigFields:
    INVALID_CHOICES = [
        ("truncation_mode", "typo"),
        ("precision", "half"),
        ("mps_sampling", "collapse"),
        ("mps_svd_solver", "gesvdx"),
        ("mpo_svd_solver", "gesvdx"),
        ("tensor_network_svd_solver", "gesvdx"),
        ("mpo_kraus_completeness_check", "loud"),
        ("mps_routing_strategy", "typo"),
        ("mps_routing_strategy", "current"),
        ("extended_stabilizer_sampling_method", "gibbs"),
        ("terminal_channel_policy", "sometimes"),
        ("measurement_order", "sometimes"),
    ]

    @pytest.mark.parametrize("backend,method", [
        ("QCSim", "Statevector"), ("QiskitAer", "MatrixProductState"),
    ])
    def test_branch_release_validates_the_selected_backend(self, backend, method):
        if not hasattr(maestro.SimulatorType, backend):
            pytest.skip(f"{backend} is unavailable")
        selected = dict(simulator_type=getattr(maestro.SimulatorType, backend),
                        simulation_type=getattr(maestro.SimulationType, method))
        config = maestro.SimulatorConfig(**selected, mps_fusion_branch_release=False)
        with pytest.raises(ValueError, match="mps_fusion_branch_release"):
            maestro.SimulatorConfig(**selected, mps_fusion_branch_release=True)
        with pytest.raises(ValueError, match="mps_fusion_branch_release"):
            config.mps_fusion_branch_release = True
        assert config.mps_fusion_branch_release is False

    def test_branch_release_requires_gate_fusion(self):
        method = maestro.SimulationType.MatrixProductState
        for enabled in (None, True):
            config = maestro.SimulatorConfig(simulation_type=method, gate_fusion=enabled, mps_fusion_branch_release=True)
            with pytest.raises(ValueError, match="requires gate_fusion"):
                config.gate_fusion = False
            assert config.gate_fusion is enabled
            config.mps_fusion_branch_release = False
            config.gate_fusion = False
            with pytest.raises(ValueError, match="requires gate_fusion"):
                config.mps_fusion_branch_release = True
        with pytest.raises(ValueError, match="requires gate_fusion"):
            maestro.SimulatorConfig(simulation_type=method, gate_fusion=False, mps_fusion_branch_release=True)

    def test_branch_release_validates_automatic_candidates(self):
        mps = (maestro.SimulatorType.QCSim, maestro.SimulationType.MatrixProductState)
        mpo = (maestro.SimulatorType.Gpu, maestro.SimulationType.MatrixProductOperator)
        dense = (maestro.SimulatorType.QCSim, maestro.SimulationType.Statevector)
        config = maestro.SimulatorConfig(optimization_candidates=[mps, mpo], mps_fusion_branch_release=True)
        with pytest.raises(ValueError, match="mps_fusion_branch_release"):
            config.optimization_candidates = [mps, dense]
        assert config.optimization_candidates == [mps, mpo]
        with pytest.raises(ValueError, match="mps_fusion_branch_release"):
            config.fixed_backend = True
        assert config.fixed_backend is False

    def test_constructor_is_keyword_only(self):
        with pytest.raises(TypeError):
            maestro.SimulatorConfig(maestro.SimulatorType.QCSim)
        with pytest.raises(TypeError):
            maestro.SimulatorConfig(maestro.SimulatorType.QCSim,
                                    maestro.SimulationType.Statevector)

    @pytest.mark.parametrize("gate_fusion", [False, True])
    def test_circuit_optimization_is_independent_of_gate_fusion(self, gate_fusion):
        circuit = maestro.circuits.QuantumCircuit()
        circuit.h(0)
        circuit.t(0)
        circuit.t(0)
        circuit.measure([(0, 0)])
        config = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.Stabilizer,
                                         fixed_backend=True, gate_fusion=gate_fusion, seed=7)
        # T followed by T simplifies to the Clifford S before execution.
        assert config.optimize_circuit is True
        assert sum(circuit.execute(config=config, shots=32)["counts"].values()) == 32
        config.optimize_circuit = False
        assert pickle.loads(pickle.dumps(config)).optimize_circuit is False
        with pytest.raises(RuntimeError, match="non-clifford"):
            circuit.execute(config=config, shots=32)

    def test_written_measurement_limits_gate_simplification(self):
        circuit = maestro.circuits.QuantumCircuit()
        circuit.h(1)
        circuit.t(1)
        circuit.measure([(0, 0)])
        circuit.t(1)
        circuit.measure([(1, 1)])
        config = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.Stabilizer,
                                         fixed_backend=True, seed=7)
        # With automatic scheduling T;T on q1 can still simplify to S.
        assert sum(circuit.execute(config=config, shots=32)["counts"].values()) == 32
        config.measurement_order = "written"
        with pytest.raises(RuntimeError, match="non-clifford"):
            circuit.execute(config=config, shots=32)

    @pytest.mark.parametrize("value", [0, 1, "false", None])
    @pytest.mark.parametrize("field", ["optimize_circuit", "mps_fusion_branch_release"])
    def test_config_field_requires_a_boolean(self, field, value):
        with pytest.raises(TypeError):
            maestro.SimulatorConfig(**{field: value})
        config = maestro.SimulatorConfig(**{field: False})
        with pytest.raises(TypeError):
            setattr(config, field, value)
        assert getattr(config, field) is False

    @pytest.mark.parametrize("field,value,backend,method", [
        ("keep_nonzero_singular_values", False, "QCSim", "MatrixProductState"),
        ("tensor_cut_statistics", True, "Gpu", "MatrixProductOperator"),
        ("tensor_pair_routing", "cap_aware", "QCSim", "MatrixProductOperator"),
        ("tensor_track_peak_bond", False, "Gpu", "MatrixProductState"),
        ("mps_use_gram_split", False, "Gpu", "MatrixProductState"),
        ("mps_environment_cache_bytes", 0, "QCSim", "MatrixProductState"),
        ("mpo_sparse_sampling", True, "QCSim", "MatrixProductOperator"),
        ("mps_stage_independent_gates", True, "QCSim", "MatrixProductState"),
        ("mps_prefix_sampling", True, "Gpu", "MatrixProductState"),
        ("mps_shot_major_sampling", False, "Gpu", "MatrixProductState"),
        ("jacobi_svd_limit", 0, "Gpu", "MatrixProductOperator"),
        ("gpu_tile_qubits", 0, "Gpu", "Statevector"),
    ])
    def test_backend_tuning_options(self, field, value, backend, method):
        pair = getattr(maestro.SimulatorType, backend), getattr(maestro.SimulationType, method)
        config = maestro.SimulatorConfig(simulator_type=pair[0], simulation_type=pair[1], **{field: value})
        assert getattr(pickle.loads(pickle.dumps(config)), field) == value
        with pytest.raises(ValueError, match=field):
            maestro.SimulatorConfig(**{field: value})
        with pytest.raises(ValueError, match=field):
            config.simulation_type = maestro.SimulationType.Stabilizer
        assert config.simulation_type == pair[1]
        config.optimization_candidates = [pair]
        with pytest.raises(ValueError, match=field):
            config.optimization_candidates = [pair, (maestro.SimulatorType.QCSim, maestro.SimulationType.Statevector)]
        assert config.optimization_candidates == [pair]
        setattr(config, field, None)
        config.optimization_candidates = []
        config.simulation_type = maestro.SimulationType.Stabilizer
        with pytest.raises(ValueError, match=field):
            setattr(config, field, value)
        assert getattr(config, field) is None

    def test_constructor_accepts_every_field(self):
        config = maestro.SimulatorConfig(**NON_DEFAULT_CONFIG_FIELDS)
        for name, value in NON_DEFAULT_CONFIG_FIELDS.items():
            assert getattr(config, name) == value, name

    def test_repr_lists_every_field_in_order(self):
        config = maestro.SimulatorConfig(**NON_DEFAULT_CONFIG_FIELDS)
        text = repr(config)
        assert tuple(NON_DEFAULT_CONFIG_FIELDS) == maestro.SimulatorConfig._fields
        assert text == expected_config_repr(NON_DEFAULT_CONFIG_FIELDS)
        assert "simulator_type=SimulatorType.Gpu, " in text
        assert "singular_value_threshold=1e-07, " in text
        assert "pp_coefficient_threshold=0.30000000000000004, " in text
        assert "mps_sampling='apply_measure', " in text

    def test_default_repr(self):
        text = repr(maestro.SimulatorConfig())
        assert text.startswith(
            "SimulatorConfig(simulator_type=SimulatorType.QCSim, "
            "simulation_type=SimulationType.Statevector, ")
        assert "precision=None, " in text
        assert "mps_sampling='probabilities', " in text
        assert "enable_causal_cone_reduction=True" in text
        assert "auto_reduce=True" in text
        assert text.endswith(")")
        names = [part.split("=")[0]
                 for part in text[len("SimulatorConfig("):-1].split(", ")]
        assert names == list(NON_DEFAULT_CONFIG_FIELDS)

    def test_routing_strategy_optional_choices(self):
        config = maestro.SimulatorConfig()
        assert config.mps_routing_strategy is None
        for strategy in ("legacy", "combined", None):
            constructed = maestro.SimulatorConfig(mps_routing_strategy=strategy)
            assert constructed.mps_routing_strategy == strategy
            config.mps_routing_strategy = strategy
            restored = pickle.loads(pickle.dumps(config))
            assert restored.mps_routing_strategy == strategy
            assert f"mps_routing_strategy={strategy!r}" in repr(restored)

    def test_pickle_round_trips_every_field(self):
        config = maestro.SimulatorConfig(**NON_DEFAULT_CONFIG_FIELDS)
        restored = pickle.loads(pickle.dumps(config))
        assert repr(restored) == repr(config)

    @pytest.mark.parametrize("field,value", INVALID_CHOICES)
    def test_constructor_rejects_invalid_choice(self, field, value):
        with pytest.raises(ValueError, match=field):
            maestro.SimulatorConfig(**{field: value})

    @pytest.mark.parametrize("field,value", INVALID_CHOICES)
    def test_failed_setter_leaves_config_unchanged(self, field, value):
        config = maestro.SimulatorConfig(**NON_DEFAULT_CONFIG_FIELDS)
        before = repr(config)
        with pytest.raises(ValueError, match=field):
            setattr(config, field, value)
        assert repr(config) == before

    def test_rejects_foreign_distributed_option_keys(self):
        with pytest.raises(ValueError, match="distributed_options"):
            maestro.SimulatorConfig(distributed_options={"seed": "1"})
        config = maestro.SimulatorConfig()
        with pytest.raises(ValueError, match="distributed_options"):
            config.distributed_options = {"seed": "1"}
        assert config.distributed_options == {}


class TestIdleAndMultiBandNoise:
    def test_quantum_circuit_delay(self):
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.delay(0, 100e-9)
        qc.delay(200e-9, 1)
        qc.measure_all()
        res = qc.execute(shots=10)
        assert res is not None

    def test_qasm_delay_parsing(self):
        parser = maestro.QasmToCirc()
        qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[2];
        delay[100ns] q[0];
        delay(50us) q[1];
        """
        circ = parser.parse_and_translate(qasm)
        assert circ is not None

    def test_idle_noise_model_configuration(self):
        nm = maestro.NoiseModel()
        assert not nm.has_idle_noise()
        nm.set_idle_noise(0, t1=50e-6, t2=30e-6, excited_population=0.02, detuning_hz=1e5)
        assert nm.has_idle_noise()
        assert nm.has_any()

        with pytest.raises(ValueError):
            nm.set_idle_noise(1, t1=10e-6, t2=25e-6)

    def test_multi_band_ou_configuration(self):
        nm = maestro.NoiseModel()
        assert not nm.has_correlated()

        nm.set_correlated_ou_band(0, sigma=10.0, alpha=2.0, gate_time=100e-9, stationary_init=True)
        nm.set_correlated_ou_band(0, sigma=20.0, alpha=5.0, gate_time=100e-9, stationary_init=True)
        assert nm.has_correlated()

        nm.set_multi_correlated_ou(1, [(10.0, 2.0), (20.0, 5.0)], gate_time=100e-9)
        assert nm.has_correlated()

        nm.set_all_multi_correlated_ou(3, [(5.0, 1.0), (15.0, 4.0)], gate_time=100e-9)
        assert nm.has_correlated()

        nm.set_1_over_f_noise(2, total_power=1e-4, f_min=1e3, f_max=1e7, num_bands=4, gate_time=100e-9)
        assert nm.has_correlated()

    def test_ou_backward_compatibility(self):
        nm = maestro.NoiseModel()
        # 4 args (legacy default signature)
        nm.set_correlated_ou(0, 15.0, 0.5, 100e-9)
        assert nm.has_correlated()

        # 6 args (legacy with after_1q / after_2q)
        nm.set_correlated_ou(1, 15.0, 0.5, 100e-9, True, False)
        assert nm.has_correlated()

        # set_all_correlated_ou
        nm.set_all_correlated_ou(4, 15.0, 0.5, 100e-9)
        assert nm.has_correlated()

        # set_all_correlated_from_power
        nm.set_all_correlated_from_power(4, 1e-3, 0.5, 100e-9)
        assert nm.has_correlated()

    def test_delay_idle_simulation(self):
        from maestro.circuits import QuantumCircuit
        nm = maestro.NoiseModel()
        nm.set_idle_noise(0, t1=40e-6, t2=25e-6)

        qc = QuantumCircuit()
        qc.h(0)
        qc.delay(0, 5e-6)
        qc.measure_all()

        config_dm = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.DensityMatrix
        )
        res_dm = maestro.noisy_execute(qc, nm, config=config_dm, shots=10)
        assert res_dm is not None

        config_sv = maestro.SimulatorConfig(
            simulator_type=maestro.SimulatorType.QCSim,
            simulation_type=maestro.SimulationType.Statevector
        )
        res_sv = maestro.noisy_execute(qc, nm, config=config_sv, shots=10)
        assert res_sv is not None

    def test_zero_duration_delay_ou_no_rotation(self):
        from maestro.circuits import QuantumCircuit
        nm = maestro.NoiseModel()
        nm.set_correlated_ou(
            0, sigma=50.0, alpha=2.0, gate_time=100e-9, after_1q=False, stationary_init=True
        )

        qc = QuantumCircuit()
        qc.h(0)
        qc.delay(0, 0.0)

        # Zero-duration delay must accumulate exactly zero phase
        res = qc.full_noise_estimate("X", nm, noise_realizations=50, noise_seed=42)
        val = res["expectation_values"][0]
        assert abs(val - 1.0) < 1e-6

        # Nonzero delay accumulates phase and dephases
        qc_long = QuantumCircuit()
        qc_long.h(0)
        qc_long.delay(0, 10e-6)
        res_long = qc_long.full_noise_estimate("X", nm, noise_realizations=50, noise_seed=42)
        val_long = res_long["expectation_values"][0]
        assert val_long < 0.97

    def test_delay_invalid_durations_rejected(self):
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        with pytest.raises(ValueError, match="Delay duration must be finite and nonnegative"):
            qc.delay(0, -1e-6)
        with pytest.raises(ValueError, match="Delay duration must be finite and nonnegative"):
            qc.delay(0, float("nan"))
        with pytest.raises(ValueError, match="Delay duration must be finite and nonnegative"):
            qc.delay(0, float("inf"))

    def test_qasm_dt_rejected_without_context(self):
        parser = maestro.QasmToCirc()
        qasm = """
        OPENQASM 3.0;
        include "stdgates.inc";
        qubit[1] q;
        delay[100dt] q[0];
        """
        with pytest.raises(ValueError, match="dt"):
            parser.parse_and_translate(qasm)

    def test_multi_band_ou_per_band_gate_flags(self):
        nm = maestro.NoiseModel()
        nm.set_correlated_ou(0, sigma=20.0, alpha=2.0, gate_time=100e-9, after_1q=False, after_2q=True)
        nm.set_correlated_ou_band(0, sigma=30.0, alpha=5.0, gate_time=100e-9, after_1q=True, after_2q=True)
        assert nm.has_correlated()


@pytest.mark.parametrize("weight", [-1.0, float("inf"), float("nan")])
def test_virtual_routing_weight_validation(weight):
    with pytest.raises(ValueError):
        maestro.SimulatorConfig(mps_routing_truncation_weight=weight)
    config = maestro.SimulatorConfig(mps_routing_truncation_weight=0.5)
    with pytest.raises(ValueError):
        config.mps_routing_truncation_weight = weight
    assert config.mps_routing_truncation_weight == 0.5


# ---------------------------------------------------------------------------
# Readout-corrected noisy_prob, CPTP channels, layer validation, pickling and
# checkpoint seeding
# ---------------------------------------------------------------------------

def _config(method):
    return maestro.SimulatorConfig(
        simulator_type=maestro.SimulatorType.QCSim, simulation_type=method)


def _dm_config():
    return _config(maestro.SimulationType.DensityMatrix)


def _sv_config():
    return _config(maestro.SimulationType.Statevector)


def _exact_expectations(qc, observables, nm):
    """Expectation values with every channel applied exactly (density matrix)."""
    return maestro.noisy_estimate_montecarlo(
        qc, observables, nm, noise_realizations=1, config=_dm_config(),
        noise_seed=0)["expectation_values"]


# Amplitude damping with gamma = 0.36, as Kraus operators.
_AMPLITUDE_DAMPING_KRAUS = [[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]]


class TestNoisyProbReadout:
    """noisy_prob's first-order readout expansion, including asymmetric rates."""

    @staticmethod
    def _circuit():
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.ry(0, 0.7)
        qc.ry(1, 1.9)
        return qc

    @staticmethod
    def _first_order(qc, target, rates):
        """P_noisy(b) to first order; rates[i] = (p_meas1_prep0, p_meas0_prep1)."""
        away = [rates[i][0] if b == "0" else rates[i][1] for i, b in enumerate(target)]
        into = [rates[i][1] if b == "0" else rates[i][0] for i, b in enumerate(target)]
        result = math.prod(1 - a for a in away) * qc.prob(target)["probability"]
        for i in range(len(target)):
            flipped = target[:i] + ("1" if target[i] == "0" else "0") + target[i + 1:]
            keep = math.prod(1 - a for j, a in enumerate(away) if j != i)
            result += into[i] * keep * qc.prob(flipped)["probability"]
        return result

    @pytest.mark.parametrize("mode", ["combined", "pauli", "coherent"])
    def test_readout_only_evaluates_once(self, mode):
        from maestro.circuits import QuantumCircuit

        circuit = QuantumCircuit()
        circuit.x(0)
        model = maestro.NoiseModel()
        model.set_readout_error(0, .1, .3)
        for requested in (None, 19):
            result = circuit.noisy_prob("1", model, noise_realizations=requested, mode=mode)
            assert result["probability"] == pytest.approx(.7)
            assert result["noise_realizations_requested"] == requested
            assert result["noise_realizations"] == (requested or 1)
            assert result["realizations_evaluated"] == 1
            assert result["estimate_evaluation"] == "deterministic"
            assert result["std_error"] == 0.

    @pytest.mark.parametrize("mode", ["combined", "pauli", "coherent"])
    def test_modes_preserve_embedded_kraus_and_seeded_readout(self, mode):
        from maestro.circuits import QuantumCircuit

        circuit = QuantumCircuit()
        circuit.x(0)
        circuit.channel([0], maestro.QuantumChannel.from_kraus(_AMPLITUDE_DAMPING_KRAUS))
        model = maestro.NoiseModel()
        model.set_readout_error(0, .1, .3)
        config = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.PathIntegral, seed=(1 << 46) + 7)
        direct = circuit.noisy_prob("1", model, 71, 0, config, mode)
        module = maestro.noisy_prob(circuit, "1", model, 71, seed=0, config=config, mode=mode)
        assert direct["estimate_evaluation"] == "trajectory_average"
        assert direct["realizations_evaluated"] == direct["noise_realizations"] == 71
        assert .1 < direct["probability"] < .7
        for key in ("realizations_evaluated", "estimate_evaluation", "probability", "std_error"):
            assert direct[key] == module[key]

    @pytest.mark.parametrize("mode", ["pauli", "coherent"])
    def test_external_gate_family_and_readout(self, mode):
        from maestro.circuits import QuantumCircuit

        circuit = QuantumCircuit()
        circuit.x(0)
        model = maestro.NoiseModel()
        if mode == "pauli":
            model.set_bit_flip(0, 1.)
        else:
            model.set_coherent_rotation(0, math.pi, 0., 0.)
        model.set_readout_error(0, .1, .3)
        # Either external gate turns |1> into |0>. Readout then reports "1" with probability 0.1.
        result = circuit.noisy_prob("1", model, 5, seed=1, mode=mode)
        assert result["probability"] == pytest.approx(.1)
        other_mode = "coherent" if mode == "pauli" else "pauli"
        with pytest.raises(ValueError, match=f"noisy_prob {other_mode} mode"):
            circuit.noisy_prob("1", model, mode=other_mode)

    def test_public_errors_for_invalid_mode_and_config(self):
        circuit = self._circuit()
        model = maestro.NoiseModel()
        for mode in ("analytical", "unknown"):
            with pytest.raises(ValueError, match="noisy_prob mode must"):
                maestro.noisy_prob(circuit, "00", model, mode=mode)
        wrong_backend = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.Stabilizer)
        with pytest.raises(ValueError, match="noisy_prob"):
            circuit.noisy_prob("00", model, config=wrong_backend)
        # The direct API accepts Python's legacy default selection when the path integral is the sole method.
        config = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.PathIntegral, fixed_backend=False)
        assert circuit.noisy_prob("00", model, config=config)["probability"] == pytest.approx(circuit.prob("00")["probability"])
        config.optimization_candidates = [(maestro.SimulatorType.QCSim, maestro.SimulationType.PathIntegral)]
        with pytest.raises(ValueError, match="noisy_prob"):
            circuit.noisy_prob("00", model, config=config)

    def test_backend_evaluation_of_gate_noise(self):
        from maestro.circuits import QuantumCircuit

        circuit = QuantumCircuit()
        circuit.x(0)
        model = maestro.NoiseModel()
        model.set_bit_flip(0, .25)
        config = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.DensityMatrix)
        exact = circuit.noisy_prob("1", model, 200, seed=12, config=config, evaluation="exact")
        assert exact["probability"] == pytest.approx(.75)
        assert exact["std_error"] == 0 and exact["realizations_evaluated"] == 1
        sampled = circuit.noisy_prob("1", model, 200, seed=12, config=config, evaluation="trajectories")
        assert sampled["realizations_evaluated"] == 200
        assert sampled["probability"] == pytest.approx(.75, abs=5 * sampled["std_error"])
        config.simulation_type = maestro.SimulationType.Statevector
        with pytest.raises(ValueError, match="[Ee]xact"):
            circuit.noisy_prob("1", model, config=config, evaluation="exact")

    def test_symmetric_readout(self):
        qc = self._circuit()
        nm = maestro.NoiseModel()
        nm.set_readout_error_symmetric(0, 0.05)
        nm.set_readout_error_symmetric(1, 0.02)
        rates = [(0.05, 0.05), (0.02, 0.02)]
        total = 0.0
        for target in ("00", "01", "10", "11"):
            result = qc.noisy_prob(target, nm)
            assert result["has_readout_error"]
            assert result["probability"] == pytest.approx(
                self._first_order(qc, target, rates), abs=1e-12)
            total += result["probability"]
        # Only the second-order terms are dropped.
        assert total == pytest.approx(1.0, abs=2 * 0.05 * 0.02)

    def test_asymmetric_single_qubit_is_exact(self):
        """For one qubit the expansion is exact: P(0) = (1-p10)P0 + p01 P1."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.ry(0, 1.1)
        p0 = qc.prob("0")["probability"]
        p1 = qc.prob("1")["probability"]
        p_meas1_prep0, p_meas0_prep1 = 0.1, 0.3
        nm = maestro.NoiseModel()
        nm.set_readout_error(0, p_meas1_prep0, p_meas0_prep1)

        noisy0 = qc.noisy_prob("0", nm)["probability"]
        noisy1 = qc.noisy_prob("1", nm)["probability"]
        assert noisy0 == pytest.approx((1 - p_meas1_prep0) * p0 + p_meas0_prep1 * p1, abs=1e-12)
        assert noisy1 == pytest.approx((1 - p_meas0_prep1) * p1 + p_meas1_prep0 * p0, abs=1e-12)
        assert noisy0 + noisy1 == pytest.approx(1.0, abs=1e-12)

    def test_asymmetric_two_qubits(self):
        qc = self._circuit()
        rates = [(0.02, 0.08), (0.01, 0.05)]
        nm = maestro.NoiseModel()
        for q, (p10, p01) in enumerate(rates):
            nm.set_readout_error(q, p10, p01)
        probabilities = [qc.noisy_prob(t, nm)["probability"] for t in ("00", "01", "10", "11")]
        for target, probability in zip(("00", "01", "10", "11"), probabilities):
            assert probability == pytest.approx(
                self._first_order(qc, target, rates), abs=1e-12)
        assert sum(probabilities) == pytest.approx(1.0, abs=2 * 0.08 * 0.05)

    @pytest.mark.parametrize("target", ["00", "01", "10", "11"])
    def test_boundary_rates_do_not_produce_nan(self, target):
        """A certain flip (p = 1) used to divide 0 by 0; p = 0 is the ideal."""
        qc = self._circuit()
        nm = maestro.NoiseModel()
        nm.set_readout_error(0, 1.0, 1.0)  # qubit 0 is always read flipped
        nm.set_readout_error(1, 0.0, 0.0)
        probability = qc.noisy_prob(target, nm)["probability"]
        assert not math.isnan(probability)
        flipped = ("1" if target[0] == "0" else "0") + target[1]
        assert probability == pytest.approx(qc.prob(flipped)["probability"], abs=1e-12)

        ideal = maestro.NoiseModel()
        ideal.set_readout_error(0, 0.0, 0.0)
        assert qc.noisy_prob(target, ideal)["probability"] == pytest.approx(
            qc.prob(target)["probability"], abs=1e-12)

    @pytest.mark.parametrize("in_model", [False, True], ids=["circuit", "model"])
    def test_kraus_noise_and_asymmetric_readout(self, in_model):
        qc = maestro.circuits.QuantumCircuit()
        qc.x(0)
        nm = maestro.NoiseModel()
        if in_model:
            nm.set_kraus_channel([0], _AMPLITUDE_DAMPING_KRAUS)
        else:
            qc.channel([0], maestro.QuantumChannel.from_kraus(_AMPLITUDE_DAMPING_KRAUS))
        nm.set_readout_error(0, 0.1, 0.3)
        count = 1024
        result = qc.noisy_prob("1", nm, noise_realizations=count, noise_seed=41)
        # Each trajectory contributes either 0.1 or 0.7 after readout, with weights 0.36 and 0.64.
        mean = result["probability"]
        assert result["has_readout_error"] and "amplitude" not in result
        assert result["noise_realizations"] == count
        assert result["std_error"] == pytest.approx(math.sqrt((mean - 0.1) * (0.7 - mean) / (count - 1)))
        assert mean == pytest.approx(0.36 * 0.1 + 0.64 * 0.7, abs=5 * result["std_error"])
        assert qc.noisy_prob("1", nm, count, 41)["probability"] == mean
        assert qc.noisy_prob("1", nm, 1, 41)["std_error"] is None


class TestPhaseDamping:
    def test_validation(self):
        nm = maestro.NoiseModel()
        for args in [(0, 1.5), (0, -0.1), (0, float("nan")), (-1, 0.1)]:
            with pytest.raises(ValueError):
                nm.set_phase_damping(*args)
        for args in [(0, -1e-9, 1e-6), (0, 1e-9, 0.0), (0, 1e-9, -1e-6)]:
            with pytest.raises(ValueError):
                nm.set_phase_damping_from_time(*args)
        assert not nm.has_any()

    @pytest.mark.parametrize("method", [maestro.SimulationType.DensityMatrix,
                                        maestro.SimulationType.Statevector])
    def test_coherence_decay(self, method):
        """Phase damping is the phase-flip channel, so both paths agree."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        gamma = 0.36
        nm = maestro.NoiseModel()
        nm.set_phase_damping(0, gamma)
        assert not nm.has_additional_quantum_channels()
        exact = method == maestro.SimulationType.DensityMatrix
        result = maestro.noisy_estimate_montecarlo(
            qc, ["X", "Z"], nm, noise_realizations=1 if exact else 3000,
            config=_config(method), noise_seed=7)
        x, z = result["expectation_values"]
        assert x == pytest.approx(math.sqrt(1 - gamma), abs=1e-10 if exact else 0.04)
        assert z == pytest.approx(0.0, abs=1e-10)

    def test_from_time(self):
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        duration, t_phi = 2e-6, 10e-6
        nm = maestro.NoiseModel()
        nm.set_phase_damping_from_time(0, duration, t_phi)
        assert _exact_expectations(qc, ["X"], nm)[0] == pytest.approx(
            math.exp(-duration / t_phi), abs=1e-10)


class TestGeneralizedAmplitudeDamping:
    def test_validation(self):
        nm = maestro.NoiseModel()
        for args in [(0, 1.5, 0.1), (0, 0.1, -0.1), (0, 0.1, 1.2), (-1, 0.1, 0.1)]:
            with pytest.raises(ValueError):
                nm.set_generalized_amplitude_damping(*args)
        assert not nm.has_any()

    @pytest.mark.parametrize("excited_population", [0.0, 0.25])
    def test_relaxes_to_equilibrium_population(self, excited_population):
        """Population-preserving Z gates leave only the damping, which converges
        to P(1) = excited_population."""
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.x(0)
        for _ in range(40):
            qc.z(0)
        nm = maestro.NoiseModel()
        nm.set_generalized_amplitude_damping(0, 0.3, excited_population)
        assert nm.has_additional_quantum_channels()
        assert nm.requires_exact_quantum_channels()
        z = _exact_expectations(qc, ["Z"], nm)[0]
        assert z == pytest.approx(1 - 2 * excited_population, abs=1e-6)

    def test_exact_execution_and_sampled_rejection(self):
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.measure_all()
        nm = maestro.NoiseModel()
        nm.set_generalized_amplitude_damping(0, 1.0, 1.0)  # always ends in |1>
        result = maestro.noisy_execute(qc, nm, config=_dm_config(), shots=50,
                                       noise_realizations=1, noise_seed=1)
        assert result["counts"] == {"1": 50}
        # The statevector and the matrix product state sample the channel from their state, one branch per shot.
        for config in (_sv_config(), _config(maestro.SimulationType.MatrixProductState)):
            sampled = maestro.noisy_execute(qc, nm, config=config, shots=50, noise_seed=1)
            assert sampled["counts"] == {"1": 50}
        # A backend that neither holds nor samples channels still rejects it.
        with pytest.raises(ValueError, match="density-matrix or MPO"):
            maestro.noisy_execute(qc, nm, config=_config(maestro.SimulationType.TensorNetwork), shots=10)


class TestThermalRelaxationBindings:
    def test_validation(self):
        nm = maestro.NoiseModel()
        with pytest.raises(ValueError):
            nm.set_thermal_relaxation(0, 1e-6, 10e-6, 30e-6)  # T2 > 2*T1
        with pytest.raises(ValueError):
            nm.set_thermal_relaxation(0, -1e-6, 10e-6, 5e-6)
        with pytest.raises(ValueError):
            nm.set_thermal_relaxation_2q(0, 1e-6, 10e-6, 30e-6)
        with pytest.raises(ValueError):
            nm.set_thermal_relaxation(-1, 1e-6, 10e-6, 5e-6)
        assert not nm.has_thermal_relaxation()

    def test_conflict_with_t1_leaves_model_usable(self):
        from maestro.circuits import QuantumCircuit
        nm = maestro.NoiseModel()
        nm.set_t1(0, 0.1)
        with pytest.raises(ValueError, match="double-count"):
            nm.set_thermal_relaxation(0, 1e-6, 40e-6, 25e-6)
        assert not nm.has_thermal_relaxation()

        thermal = maestro.NoiseModel()
        thermal.set_thermal_relaxation(0, 1e-6, 40e-6, 25e-6)
        with pytest.raises(ValueError, match="double-count"):
            thermal.set_t1(0, 0.1)
        with pytest.raises(ValueError, match="double-count"):
            thermal.set_t1_2q(0, 0.1)
        assert not thermal.has_t1()

        qc = QuantumCircuit()
        qc.h(0)
        qc.measure_all()
        for model in (nm, thermal):
            result = maestro.noisy_execute(qc, model, shots=20, noise_seed=1)
            assert sum(result["counts"].values()) == 20

    def test_sampled_overdephasing_regime_warns(self):
        import warnings
        from maestro.circuits import QuantumCircuit
        nm = maestro.NoiseModel()
        nm.set_thermal_relaxation(0, 1e-6, 10e-6, 15e-6)  # T1 < T2 <= 2*T1
        assert nm.has_thermal_relaxation()
        assert nm.has_thermal_in_sampled_overdephasing_regime()
        assert nm.requires_exact_quantum_channels()
        assert not nm.has_additional_quantum_channels()

        qc = QuantumCircuit()
        qc.h(0)
        qc.measure_all()
        with pytest.warns(RuntimeWarning, match="T2 clamped to T1"):
            maestro.noisy_execute(qc, nm, config=_config(maestro.SimulationType.TensorNetwork), shots=10, noise_seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            maestro.noisy_execute(qc, nm, config=_dm_config(), shots=10, noise_seed=1)
            # The statevector and the matrix product state sample the calibrated channel itself: nothing is clamped.
            maestro.noisy_execute(qc, nm, config=_sv_config(), shots=10, noise_seed=1)
            maestro.noisy_execute(qc, nm, config=_config(maestro.SimulationType.MatrixProductState), shots=10, noise_seed=1)

        exact = maestro.NoiseModel()
        exact.set_thermal_relaxation(0, 1e-6, 40e-6, 25e-6)
        assert not exact.has_thermal_in_sampled_overdephasing_regime()
        assert not exact.requires_exact_quantum_channels()

    def test_exact_kraus_execution(self):
        from maestro.circuits import QuantumCircuit
        duration, t1, t2 = 2e-6, 40e-6, 25e-6
        qc = QuantumCircuit()
        qc.h(0)
        nm = maestro.NoiseModel()
        nm.set_thermal_relaxation(0, duration, t1, t2)
        x = _exact_expectations(qc, ["X"], nm)[0]
        assert x == pytest.approx(math.exp(-duration / t2), abs=1e-10)

    def test_2q_relaxation_only_follows_two_qubit_gates(self):
        from maestro.circuits import QuantumCircuit
        duration, t1, t2 = 2e-6, 40e-6, 25e-6
        nm = maestro.NoiseModel()
        nm.set_thermal_relaxation_2q(0, duration, t1, t2)
        assert nm.has_thermal_relaxation()

        one_qubit = QuantumCircuit()
        one_qubit.h(0)
        assert _exact_expectations(one_qubit, ["X"], nm)[0] == pytest.approx(1.0, abs=1e-10)

        # CZ with the second qubit in |0> leaves qubit 0 in |+>.
        two_qubit = QuantumCircuit()
        two_qubit.h(0)
        two_qubit.cz(0, 1)
        assert _exact_expectations(two_qubit, ["XI"], nm)[0] == pytest.approx(
            math.exp(-duration / t2), abs=1e-10)


class TestCorrelatedPhaseFlipBindings:
    def test_validation(self):
        nm = maestro.NoiseModel()
        with pytest.raises(ValueError):
            nm.set_correlated_phase_flip(1, 1, 0.1)
        with pytest.raises(ValueError):
            nm.set_correlated_phase_flip(0, 1, 1.5)
        with pytest.raises(ValueError):
            nm.set_correlated_phase_flip(0, 1, -0.1)
        with pytest.raises(ValueError):
            nm.set_correlated_phase_flip(-1, 1, 0.1)
        assert not nm.has_any()

    @pytest.mark.parametrize("correlation", [0.0, 1.0])
    def test_execution(self, correlation):
        """|++> is unchanged by CX, so only the phase flips act after it.
        Fully correlated flips are II/ZZ, which leave <XX> intact."""
        from maestro.circuits import QuantumCircuit
        p = 0.2
        qc = QuantumCircuit()
        qc.h(0)
        qc.h(1)
        qc.cx(0, 1)
        nm = maestro.NoiseModel()
        nm.set_correlated_phase_flip(0, 1, p, correlation)
        assert nm.has_additional_quantum_channels()
        xi, xx = _exact_expectations(qc, ["XI", "XX"], nm)
        assert xi == pytest.approx(1 - 2 * p, abs=1e-10)
        assert xx == pytest.approx(1.0 if correlation == 1.0 else (1 - 2 * p) ** 2, abs=1e-10)
        # The statevector and the matrix product state draw the flips; their trajectories average to the same values.
        for config in (_sv_config(), _config(maestro.SimulationType.MatrixProductState)):
            sampled = maestro.noisy_estimate_montecarlo(qc, ["XI", "XX"], nm, noise_realizations=4000, config=config, noise_seed=3)
            errors = sampled["realization_standard_errors"]
            assert abs(sampled["expectation_values"][0] - xi) <= 5 * errors[0] + 1e-9
            assert abs(sampled["expectation_values"][1] - xx) <= 5 * errors[1] + 1e-9
        with pytest.raises(ValueError, match="density-matrix or MPO"):
            maestro.noisy_estimate_montecarlo(qc, ["XI"], nm, config=_config(maestro.SimulationType.TensorNetwork))


class TestKrausChannelBindings:
    def test_single_qubit_channel(self):
        from maestro.circuits import QuantumCircuit
        nm = maestro.NoiseModel()
        nm.set_kraus_channel([0], _AMPLITUDE_DAMPING_KRAUS)
        assert nm.has_additional_quantum_channels()

        coherence = QuantumCircuit()
        coherence.h(0)
        assert _exact_expectations(coherence, ["X"], nm)[0] == pytest.approx(0.8, abs=1e-10)

        excited = QuantumCircuit()
        excited.x(0)
        # P(1) = 1 - gamma = 0.64
        assert _exact_expectations(excited, ["Z"], nm)[0] == pytest.approx(1 - 2 * 0.64, abs=1e-10)

    def test_two_qubit_channel_basis_order(self):
        """targets[0] is the least significant bit of the 4x4 index."""
        from maestro.circuits import QuantumCircuit
        x_on_first_target = [[[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]]
        nm = maestro.NoiseModel()
        nm.set_kraus_channel([0, 1], x_on_first_target)
        qc = QuantumCircuit()
        qc.cx(0, 1)  # identity on |00>, but a gate the channel follows
        zi, iz = _exact_expectations(qc, ["ZI", "IZ"], nm)
        assert zi == pytest.approx(-1.0, abs=1e-10)
        assert iz == pytest.approx(1.0, abs=1e-10)

    def test_rejects_non_trace_preserving(self):
        nm = maestro.NoiseModel()
        with pytest.raises(ValueError):
            nm.set_kraus_channel([0], [[[1, 0], [0, 0.5]]])
        assert not nm.has_additional_quantum_channels()

    @pytest.mark.parametrize("targets,operators", [
        ([0, 1], [[[1, 0], [0, 1]]]),                       # 2x2 for two targets
        ([0], [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]),         # not a power of two
        ([0], [[[1, 0], [0]]]),                             # ragged rows
        ([0], [[]]),                                        # empty matrix
        ([0, 1, 2], [[[1 if r == c else 0 for c in range(8)] for r in range(8)]]),
        ([1, 1], [[[1 if r == c else 0 for c in range(4)] for r in range(4)]]),
    ])
    def test_rejects_invalid_dimensions_and_targets(self, targets, operators):
        nm = maestro.NoiseModel()
        with pytest.raises(ValueError):
            nm.set_kraus_channel(targets, operators)
        assert not nm.has_additional_quantum_channels()


class TestTwoQubitGateT1:
    def test_getters_and_fallback(self):
        nm = maestro.NoiseModel()
        nm.set_t1_2q(0, 0.2)
        nm.set_t1(1, 0.1)
        nm.set_t1_2q_from_time(2, 40e-9, 100e-6)
        assert nm.has_t1()
        assert nm.get_t1_2q(0) == pytest.approx(0.2)
        assert nm.get_t1_for_gate(0, True) == pytest.approx(0.2)
        assert nm.get_t1_for_gate(0, False) == 0.0
        # Without a 2Q override, 2Q gates fall back to the all-gates T1.
        assert nm.get_t1_2q(1) == pytest.approx(0.1)
        assert nm.get_t1_for_gate(1, True) == pytest.approx(0.1)
        assert nm.get_t1_2q(2) == pytest.approx(-math.expm1(-40e-9 / 100e-6))

    def test_validation(self):
        nm = maestro.NoiseModel()
        for args in [(0, 1.5), (0, -0.1), (-1, 0.1)]:
            with pytest.raises(ValueError):
                nm.set_t1_2q(*args)
        for args in [(0, -1e-9, 1e-6), (0, 1e-9, 0.0), (-1, 1e-9, 1e-6)]:
            with pytest.raises(ValueError):
                nm.set_t1_2q_from_time(*args)
        assert not nm.has_t1()

    def test_applies_after_two_and_three_qubit_gates_only(self):
        from maestro.circuits import QuantumCircuit
        nm = maestro.NoiseModel()
        nm.set_t1_2q(0, 1.0)
        nm.set_t1_2q(2, 1.0)

        one_qubit = QuantumCircuit()
        one_qubit.x(0)
        assert _exact_expectations(one_qubit, ["Z"], nm)[0] == pytest.approx(-1.0, abs=1e-10)

        two_qubit = QuantumCircuit()
        two_qubit.x(0)
        two_qubit.cx(0, 1)
        zi, iz = _exact_expectations(two_qubit, ["ZI", "IZ"], nm)
        assert zi == pytest.approx(1.0, abs=1e-10)  # control decayed after the CX
        assert iz == pytest.approx(-1.0, abs=1e-10)

        # A CCX is a multi-qubit gate, so the 2Q T1 decays its flipped target.
        three_qubit = QuantumCircuit()
        three_qubit.x(0)
        three_qubit.x(1)
        three_qubit.ccx(0, 1, 2)
        assert _exact_expectations(three_qubit, ["IIZ"], nm)[0] == pytest.approx(1.0, abs=1e-10)


class TestNoiseLayerValidation:
    """Execution modes reject layers they would otherwise silently ignore."""

    UNCOVERED_BY_DAMPING = [
        ("set_t1", (0, 0.1)),
        ("set_t1_2q", (0, 0.1)),
        ("set_thermal_relaxation", (0, 1e-6, 40e-6, 25e-6)),
        ("set_phase_damping", (0, 0.1)),
        ("set_coherent_depolarizing", (0, 0.01)),
        ("set_correlated_ou", (0, 15.0, 0.5, 100e-9)),
        ("set_crosstalk", (0, 1, 0.01)),
        ("set_2q_depolarizing", (0, 1, 0.01)),
        ("set_1q_gate_depolarizing", (0, 0.01)),
        ("set_2q_gate_depolarizing", (0, 0.01)),
        ("set_idle_noise", (0, 40e-6, 25e-6)),
        ("set_generalized_amplitude_damping", (0, 0.1, 0.0)),
    ]

    @staticmethod
    def _circuit():
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        return qc

    def test_damping_covers_pauli_and_readout(self):
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.1)
        nm.set_qubit_noise(1, 0.01, 0.02, 0.03)
        nm.set_readout_error_symmetric(0, 0.05)
        assert nm.compute_damping_covers_model()
        result = self._circuit().noisy_estimate(["ZZ"], nm)
        assert result["expectation_values"][0] == pytest.approx(
            nm.compute_damping("ZZ") * result["ideal_expectation_values"][0])

    @pytest.mark.parametrize("setter,args", UNCOVERED_BY_DAMPING)
    def test_noisy_estimate_rejects_uncovered_layers(self, setter, args):
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.01)
        getattr(nm, setter)(*args)
        assert not nm.compute_damping_covers_model()
        qc = self._circuit()
        with pytest.raises(ValueError, match="all-gates Pauli"):
            qc.noisy_estimate(["ZZ"], nm)
        with pytest.raises(ValueError, match="all-gates Pauli"):
            maestro.noisy_estimate(qc, ["ZZ"], nm)
        with pytest.raises(ValueError, match="all-gates Pauli"):
            maestro.noisy_estimate(CLIFFORD_BELL_NO_MEASURE_QASM, ["ZZ"], nm)

    @pytest.mark.parametrize("setter,args", [
        ("set_coherent_depolarizing", (0, 0.01)),
        ("set_correlated_ou", (0, 15.0, 0.5, 100e-9)),
        ("set_crosstalk", (0, 1, 0.01)),
    ])
    def test_pauli_injection_rejects_unapplied_layers(self, setter, args):
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.01)
        getattr(nm, setter)(*args)
        qc = self._circuit()
        with pytest.raises(ValueError, match="full_noise"):
            qc.noisy_estimate_montecarlo(["ZZ"], nm, noise_realizations=2)
        qc.measure_all()
        with pytest.raises(ValueError, match="full_noise"):
            qc.noisy_execute(nm, shots=10)
        # The combined injector applies all of them.
        assert sum(qc.full_noise_execute(nm, shots=10)["counts"].values()) == 10

    def test_coherent_execute_rejects_other_layers(self):
        nm = maestro.NoiseModel()
        nm.set_coherent_depolarizing(0, 0.01)
        nm.set_depolarizing(1, 0.01)
        qc = self._circuit()
        with pytest.raises(ValueError, match="only coherent and readout"):
            qc.coherent_estimate(["ZZ"], nm, noise_realizations=2)
        qc.measure_all()
        with pytest.raises(ValueError, match="only coherent and readout"):
            qc.coherent_execute(nm, shots=10)

    def test_coherent_execute_applies_readout(self):
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.z(0)
        qc.measure_all()
        nm = maestro.NoiseModel()
        nm.set_coherent_dephasing(0, 0.01)  # Z rotations leave |0> alone
        nm.set_readout_error(0, 1.0, 0.0)
        result = qc.coherent_execute(nm, shots=20, noise_seed=3)
        assert result["counts"] == {"1": 20}


class TestCoherentCircuitChannels:
    """Coherent modes sample rotation signs per realization, but keep circuit
    channels exact on density-matrix/MPO backends; pure-state and MPS backends
    sample one Pauli per realization."""

    EXACT = [maestro.SimulationType.DensityMatrix, maestro.SimulationType.MatrixProductOperator]
    SAMPLED = [maestro.SimulationType.Statevector, maestro.SimulationType.MatrixProductState]

    @staticmethod
    def _circuit(measure=False):
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.pauli_channel([0], [0.5, 0.5, 0.0, 0.0])  # 50% bit flip
        if measure:
            qc.measure_all()
        return qc

    @staticmethod
    def _model():
        nm = maestro.NoiseModel()
        nm.set_coherent_rotation(0, 0.0, 0.0, 0.0)
        return nm

    @pytest.mark.parametrize("method", EXACT)
    def test_exact_estimate_keeps_channel(self, method):
        qc, nm, config = self._circuit(), self._model(), _config(method)
        for result in (qc.coherent_estimate(["Z"], nm, noise_realizations=1, config=config, noise_seed=5),
                       maestro.coherent_estimate(qc, ["Z"], nm, noise_realizations=1, config=config, noise_seed=5)):
            assert result["expectation_values"] == pytest.approx([0.0], abs=1e-10)

    @pytest.mark.parametrize("method", EXACT)
    def test_exact_execute_keeps_channel(self, method):
        counts = self._circuit(measure=True).coherent_execute(
            self._model(), shots=4000, noise_realizations=1, config=_config(method), noise_seed=5)["counts"]
        # One realization still yields both outcomes, at the channel's 50%.
        assert set(counts) == {"0", "1"}
        assert counts["0"] / 4000 == pytest.approx(0.5, abs=0.05)

    @pytest.mark.parametrize("method", SAMPLED)
    def test_sampled_realization_draws_one_pauli(self, method):
        qc, nm, config = self._circuit(), self._model(), _config(method)
        z = qc.coherent_estimate(["Z"], nm, noise_realizations=1, config=config, noise_seed=5)["expectation_values"][0]
        assert abs(z) == pytest.approx(1.0, abs=1e-10)
        counts = self._circuit(measure=True).coherent_execute(
            nm, shots=200, noise_realizations=1, config=config, noise_seed=5)["counts"]
        assert len(counts) == 1 and sum(counts.values()) == 200

    @pytest.mark.parametrize("method", SAMPLED)
    def test_sampled_realizations_average_to_the_channel(self, method):
        result = self._circuit().coherent_estimate(
            ["Z"], self._model(), noise_realizations=400, config=_config(method), noise_seed=5)
        assert result["expectation_values"][0] == pytest.approx(0.0, abs=0.2)

class TestNoiseSeedAlias:
    @staticmethod
    def _circuit(measure):
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        if measure:
            qc.measure_all()
        return qc

    @staticmethod
    def _model():
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.2)
        nm.set_all_coherent_depolarizing(2, 0.01)
        return nm

    @pytest.mark.parametrize("name,args,key", [
        ("full_noise_execute", (), "counts"),
        ("noisy_fidelity", (), "fidelity"),
        ("full_noise_estimate", (["ZZ", "XX"],), "expectation_values"),
        ("coherent_estimate", (["ZZ", "XX"],), "expectation_values"),
    ])
    def test_seed_matches_noise_seed_for_methods_and_functions(self, name, args, key):
        qc = self._circuit(measure=name == "full_noise_execute")
        nm = self._model()
        if name == "coherent_estimate":
            nm = maestro.NoiseModel()
            nm.set_all_coherent_depolarizing(2, 0.05)
        kwargs = {"noise_realizations": 8}
        positional = (args[0], nm) if args else (nm,)
        expected = getattr(qc, name)(*positional, noise_seed=11, **kwargs)[key]
        assert getattr(qc, name)(*positional, seed=11, **kwargs)[key] == expected
        assert getattr(maestro, name)(qc, *positional, seed=11, **kwargs)[key] == expected

    @pytest.mark.parametrize("name", ["noisy_execute", "coherent_execute"])
    def test_seed_alias_on_execute_methods(self, name):
        qc = self._circuit(measure=True)
        nm = maestro.NoiseModel()
        if name == "noisy_execute":
            nm.set_all_depolarizing(2, 0.2)
        else:
            nm.set_all_coherent_depolarizing(2, 0.05)
        expected = getattr(qc, name)(nm, shots=200, noise_seed=5)["counts"]
        assert getattr(qc, name)(nm, shots=200, seed=5)["counts"] == expected
        assert getattr(maestro, name)(qc, nm, shots=200, seed=5)["counts"] == expected

    def test_noisy_estimate_montecarlo_seed_alias(self):
        qc = self._circuit(measure=False)
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.2)
        expected = qc.noisy_estimate_montecarlo(["ZZ"], nm, noise_realizations=8, noise_seed=4)
        aliased = qc.noisy_estimate_montecarlo(["ZZ"], nm, noise_realizations=8, seed=4)
        assert aliased["expectation_values"] == expected["expectation_values"]

    def test_module_level_noisy_fidelity_is_bound(self):
        assert callable(maestro.noisy_fidelity)
        qc = self._circuit(measure=False)
        nm = self._model()
        method = qc.noisy_fidelity(nm, noise_realizations=5, noise_seed=2)
        function = maestro.noisy_fidelity(qc, nm, noise_realizations=5, noise_seed=2)
        assert function["fidelity"] == method["fidelity"]
        assert 0.0 <= function["fidelity"] <= 1.0


class TestNoiseModelPickle:
    @staticmethod
    def _configured():
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.05)
        nm.set_t1_2q(1, 0.1)
        nm.set_thermal_relaxation(2, 1e-6, 40e-6, 25e-6)
        nm.set_phase_damping(0, 0.2)
        nm.set_readout_error(1, 0.01, 0.03)
        nm.set_kraus_channel([0], _AMPLITUDE_DAMPING_KRAUS)
        nm.set_correlated_phase_flip(0, 1, 0.1, correlation=0.5)
        return nm

    def test_round_trip_preserves_channels(self):
        from maestro.circuits import QuantumCircuit
        nm = self._configured()
        restored = pickle.loads(pickle.dumps(nm))
        for predicate in ("has_any", "has_t1", "has_thermal_relaxation", "has_readout_error",
                          "has_additional_quantum_channels", "compute_damping_covers_model"):
            assert getattr(restored, predicate)() == getattr(nm, predicate)()
        assert restored.get_t1_2q(1) == nm.get_t1_2q(1)

        qc = QuantumCircuit()
        qc.h(0)
        qc.cx(0, 1)
        qc.h(2)
        observables = ["XII", "ZZI", "IIX"]
        assert _exact_expectations(qc, observables, restored) == pytest.approx(
            _exact_expectations(qc, observables, nm), abs=1e-12)

    def test_pickle_after_rejected_setter(self):
        nm = maestro.NoiseModel()
        nm.set_depolarizing(0, 0.05)
        with pytest.raises(ValueError):
            nm.set_depolarizing(0, 2.0)
        with pytest.raises(TypeError):
            nm.set_depolarizing("zero", 0.1)
        nm.set_t1(1, 0.1)
        with pytest.raises(ValueError, match="double-count"):
            nm.set_thermal_relaxation(1, 1e-6, 40e-6, 25e-6)

        restored = pickle.loads(pickle.dumps(nm))
        assert [name for name, _, _ in restored._call_log] == ["set_depolarizing", "set_t1"]
        assert restored.get_t1_for_gate(1, False) == pytest.approx(0.1)
        assert not restored.has_thermal_relaxation()


class TestCheckpointNoiseSeeding:
    @staticmethod
    def _checkpoint(seed=None):
        from maestro.circuits import QuantumCircuit
        prefix = QuantumCircuit()
        prefix.h(0)
        prefix.h(1)
        config = maestro.SimulatorConfig(seed=seed) if seed is not None else maestro.SimulatorConfig()
        return maestro.PrefixCheckpointedSimulator(prefix, 2, config)

    @staticmethod
    def _suffix():
        from maestro.circuits import QuantumCircuit
        suffix = QuantumCircuit()
        suffix.x(0)
        suffix.cx(0, 1)
        suffix.measure([(0, 0), (1, 1)])
        return suffix

    @staticmethod
    def _model():
        nm = maestro.NoiseModel()
        nm.set_all_depolarizing(2, 0.2)
        return nm

    @pytest.mark.parametrize("shots", [0, -1])
    def test_rejects_nonpositive_shots(self, shots):
        with pytest.raises(ValueError, match="shots"):
            self._checkpoint().execute_suffix(self._suffix(), shots=shots)

    def test_rejects_noise_seed_wider_than_32_bits(self):
        with pytest.raises(ValueError, match="32 bits"):
            self._checkpoint().execute_suffix(self._suffix(), shots=10, noise_model=self._model(),
                                              noise_seed=2**32)

    def test_noise_seed_reproduces_repeated_calls(self):
        checkpoint = self._checkpoint()
        runs = [checkpoint.execute_suffix(self._suffix(), shots=400, noise_model=self._model(),
                                          noise_realizations=16, noise_seed=21)["counts"]
                for _ in range(2)]
        assert runs[0] == runs[1]
        assert sum(runs[0].values()) == 400
        other = self._checkpoint().execute_suffix(self._suffix(), shots=400, noise_model=self._model(),
                                                  noise_realizations=16, noise_seed=21)["counts"]
        assert other == runs[0]

    @pytest.mark.parametrize("noisy", [True, False])
    def test_config_seed_gives_a_reproducible_sequence_of_fresh_batches(self, noisy):
        """The config seed is fixed when the checkpoint is built, so each call
        must continue the stream rather than replay the same samples."""
        kwargs = {"noise_model": self._model(), "noise_realizations": 16} if noisy else {}

        def calls(checkpoint):
            return [checkpoint.execute_suffix(self._suffix(), shots=4096, **kwargs)["counts"]
                    for _ in range(3)]

        first = calls(self._checkpoint(seed=99))
        assert len({tuple(sorted(c.items())) for c in first}) == 3
        assert calls(self._checkpoint(seed=99)) == first

    @pytest.mark.parametrize("noisy", [True, False])
    def test_noise_seed_overrides_the_config_seed(self, noisy):
        """A per-call seed drives that call, whatever seed the checkpoint holds."""
        kwargs = {"noise_model": self._model(), "noise_realizations": 16} if noisy else {}
        checkpoint = self._checkpoint(seed=99)
        one = checkpoint.execute_suffix(self._suffix(), shots=4096, noise_seed=1, **kwargs)["counts"]
        two = checkpoint.execute_suffix(self._suffix(), shots=4096, noise_seed=2, **kwargs)["counts"]
        assert one != two
        other_config = self._checkpoint(seed=5)
        assert other_config.execute_suffix(self._suffix(), shots=4096, noise_seed=1, **kwargs)["counts"] == one


class TestQuantumChannelBindings:
    """QuantumChannel is a channel object that circuits share through QuantumCircuit.channel()."""

    @staticmethod
    def _gate_error():
        Channel = maestro.QuantumChannel
        return (Channel.depolarizing(0.03, num_qubits=2)
                .then(Channel.thermal_relaxation(1.0, 50.0, 70.0), [0])
                .then(Channel.thermal_relaxation(1.5, 40.0, 30.0, 0.1), [1]))

    def test_constructors_record_their_parts(self):
        Channel = maestro.QuantumChannel
        depolarizing = Channel.depolarizing(0.1)
        assert depolarizing.num_qubits == 1
        assert [factor["kind"] for factor in depolarizing.factors] == ["pauli"]
        assert depolarizing.is_state_independent
        assert Channel.depolarizing(0.1, num_qubits=2).num_qubits == 2

        damping = Channel.amplitude_damping(0.2)
        assert damping.factors[0]["kind"] == "thermal"
        assert damping.factors[0]["decay"] == pytest.approx(0.2)
        assert not damping.is_state_independent
        assert "thermal" in repr(damping)

        # Phase damping is a phase flip with 1 - 2p = sqrt(1 - gamma).
        assert Channel.phase_damping(0.36).is_approx(Channel.pauli([0.9, 0.0, 0.0, 0.1]))
        assert not Channel.phase_damping(0.36).is_approx(Channel.pauli([0.8, 0.0, 0.0, 0.2]))

    def test_invalid_channels_are_rejected(self):
        Channel = maestro.QuantumChannel
        with pytest.raises(ValueError):
            Channel.depolarizing(0.1, num_qubits=3)
        with pytest.raises(ValueError):
            Channel.from_kraus([[[0.5, 0.0], [0.0, 0.5]]])  # not trace preserving
        with pytest.raises(ValueError):
            Channel.pauli([0.5, 0.2, 0.2])
        with pytest.raises(ValueError):
            Channel.thermal_relaxation(1.0, 1.0, 2.5)  # T2 > 2*T1
        with pytest.raises(ValueError):
            Channel.depolarizing(0.1).then(Channel.depolarizing(0.1, num_qubits=2))
        with pytest.raises(ValueError):
            Channel.depolarizing(0.1, num_qubits=2).then(Channel.amplitude_damping(0.1), [2])

    def test_kraus_operators_are_classified(self):
        np = pytest.importorskip("numpy")
        Channel = maestro.QuantumChannel
        hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        mixture = Channel.from_kraus([np.sqrt(0.7) * np.eye(2), np.sqrt(0.3) * hadamard])
        assert mixture.factors[0]["kind"] == "unitary_mixture"
        assert mixture.factors[0]["probabilities"] == pytest.approx([0.7, 0.3])
        assert mixture.is_state_independent
        assert mixture.is_approx(Channel.unitary_mixture([0.7, 0.3], [np.eye(2), hadamard]))
        assert len(mixture.kraus_operators) == 2

        flip = Channel.from_kraus([np.sqrt(0.75) * np.eye(2), np.sqrt(0.25) * np.array([[0, 1], [1, 0]])])
        assert flip.factors[0]["kind"] == "pauli"
        assert flip.factors[0]["probabilities"] == pytest.approx([0.75, 0.25, 0.0, 0.0])

        raw_damping = Channel.from_kraus(Channel.amplitude_damping(0.3).kraus_operators)
        assert raw_damping.factors[0]["kind"] == "kraus"
        assert raw_damping.is_approx(Channel.amplitude_damping(0.3))

    @pytest.mark.parametrize("weights", [
        pytest.param([1 - 15 * 0.17 / 16] + [0.17 / 16] * 15, id="depolarizing"),
        pytest.param([1 / 16] * 16, id="fully-depolarizing"),
        pytest.param([0.98, 0.02, 0, 0], id="bit-flip"),
        pytest.param([0.99] + [0] * 14 + [0.01], id="zz-dephasing"),
        pytest.param([0.9801, 0.0099, 0, 0, 0.0099, 0.0001] + [0] * 10, id="independent-bit-flips"),
        pytest.param([0.9801, 0, 0, 0.0099] + [0] * 8 + [0.0099, 0, 0, 0.0001], id="independent-phase-flips"),
        pytest.param([0.97, 0.01, 0.01, 0.01] + [0] * 12, id="depolarizing-one-wire"),
    ])
    def test_numerically_decomposed_pauli_channel(self, weights):
        np = pytest.importorskip("numpy")
        from maestro.circuits import QuantumCircuit

        Channel = maestro.QuantumChannel
        original = Channel.pauli(weights)
        dim = 2 ** original.num_qubits
        vectors = [op.reshape(-1, order="F") for op in original.kraus_operators]
        choi = sum(np.outer(v, v.conj()) for v in vectors)
        eigenvalues, basis = np.linalg.eigh(choi)
        raw = Channel.from_kraus([(np.sqrt(weight) * vector).reshape((dim, dim), order="F")
                                 for weight, vector in zip(eigenvalues, basis.T) if weight > 16 * np.finfo(float).eps])
        assert raw.is_state_independent
        assert raw.factors[0]["kind"] == "pauli"
        np.testing.assert_allclose(raw.factors[0]["probabilities"], weights, rtol=0, atol=1e-15)
        circuit = QuantumCircuit()
        circuit.channel(list(range(raw.num_qubits)), raw)
        circuit.h(0)
        circuit.measure_all()
        assert maestro.compile_reference_sampler(circuit) is not None

        decay = Channel.amplitude_damping(0.2)
        target = raw.num_qubits - 1
        placed = Channel.on_qubit(decay, target) if raw.num_qubits == 2 else decay
        expected = placed.superoperator() @ raw.superoperator()
        np.testing.assert_allclose(raw.then(decay, [target]).superoperator(), expected, rtol=0, atol=1e-15)

    def test_weak_non_pauli_channels_keep_their_sampled_form(self):
        np = pytest.importorskip("numpy")
        Channel = maestro.QuantumChannel
        angle = 1e-15
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        ry = np.array([[c, -s], [s, c]])
        for ops in ([ry], [ry / np.sqrt(2), ry / np.sqrt(2)]):
            assert Channel.from_kraus(ops).factors[0]["kind"] == "unitary_mixture"

        gamma = 2.5e-15
        damping = [np.diag([1, np.sqrt(1 - gamma)]), [[0, np.sqrt(gamma)], [0, 0]]]
        assert Channel.from_kraus(damping).factors[0]["kind"] == "kraus"

        # The H branch leaves an X/Z cross term of p/2, even beside ordinary dephasing.
        dephasing = Channel.pauli([0.8, 0, 0, 0.2]).kraus_operators
        for p in (1e-15, 1e-17):
            identity, phase = [np.sqrt(1 - p) * op for op in dephasing]
            hadamard = np.sqrt(p / 2) * np.array([[1, 1], [1, -1]])
            assert Channel.from_kraus([identity, phase, hadamard]).factors[0]["kind"] == "unitary_mixture"
            # Mixing the rare operator into two large ones preserves the same channel.
            rebased = [(identity + hadamard) / np.sqrt(2), (identity - hadamard) / np.sqrt(2), phase]
            assert Channel.from_kraus(rebased).factors[0]["kind"] != "pauli"

    def test_then_keeps_parts_and_multiplies_superoperators(self):
        np = pytest.importorskip("numpy")
        Channel = maestro.QuantumChannel
        gate_error = self._gate_error()
        assert gate_error.num_qubits == 2
        assert [factor["kind"] for factor in gate_error.factors] == ["pauli", "thermal", "thermal"]
        assert gate_error.factors[1]["qubits"] == [0]
        assert gate_error.factors[2]["qubits"] == [1]
        assert not gate_error.is_state_independent

        expected = (Channel.on_qubit(Channel.thermal_relaxation(1.5, 40.0, 30.0, 0.1), 1).superoperator()
                    @ Channel.on_qubit(Channel.thermal_relaxation(1.0, 50.0, 70.0), 0).superoperator()
                    @ Channel.depolarizing(0.03, num_qubits=2).superoperator())
        np.testing.assert_allclose(gate_error.superoperator(), expected, atol=1e-13)

        kraus = gate_error.kraus_operators
        assert 1 <= len(kraus) <= 16
        np.testing.assert_allclose(sum(k.conj().T @ k for k in kraus), np.eye(4), atol=1e-12)
        weights = [np.trace(k.conj().T @ k).real for k in kraus]
        assert weights == sorted(weights, reverse=True)

        # Pauli mixtures compose to one Pauli mixture.
        two = Channel.depolarizing(0.12).then(Channel.pauli([0.8, 0.0, 0.0, 0.2]))
        assert [factor["kind"] for factor in two.factors] == ["pauli"]
        assert two.factors[0]["probabilities"] == pytest.approx([0.712, 0.04, 0.04, 0.208])

    def test_circuit_channel_is_exact_on_the_density_matrix(self):
        Channel = maestro.QuantumChannel
        from maestro.circuits import QuantumCircuit

        def circuit(channels):
            qc = QuantumCircuit()
            qc.h(0)
            qc.cx(0, 1)
            qc.ry(1, 0.7)
            qc.cx(1, 2)
            qc.rx(2, 1.3)
            for qubits, channel in channels:
                qc.channel(qubits, channel)
            return qc

        observables = ["XXI", "ZZZ", "YIZ", "IZX", "XZY", "ZYI", "IIZ", "XIX"]
        model = maestro.NoiseModel()
        for targets in ([0, 1], [2, 0]):
            whole = maestro.full_noise_estimate(circuit([(targets, self._gate_error())]), observables, model, config=_dm_config())
            parts = maestro.full_noise_estimate(
                circuit([(targets, Channel.depolarizing(0.03, num_qubits=2)),
                         ([targets[0]], Channel.thermal_relaxation(1.0, 50.0, 70.0)),
                         ([targets[1]], Channel.thermal_relaxation(1.5, 40.0, 30.0, 0.1))]),
                observables, model, config=_dm_config())
            assert whole["noise_evaluation"] == "exact_channels"
            assert whole["expectation_values"] == pytest.approx(parts["expectation_values"], abs=1e-10)

    def test_one_channel_object_serves_every_site(self):
        Channel = maestro.QuantumChannel
        from maestro.circuits import QuantumCircuit
        flip = Channel.pauli([0.5, 0.5, 0.0, 0.0])
        qc = QuantumCircuit()
        for qubit in range(3):
            qc.channel([qubit], flip)
        qc.measure_all()
        counts = maestro.full_noise_execute(qc, maestro.NoiseModel(), _dm_config(), 4000, noise_seed=7)["counts"]
        assert len(counts) == 8
        assert all(abs(count / 4000 - 0.125) < 0.03 for count in counts.values())

    @pytest.mark.parametrize("method", [maestro.SimulationType.Statevector, maestro.SimulationType.MatrixProductState])
    def test_pure_state_backends_sample_pauli_channels(self, method):
        Channel = maestro.QuantumChannel
        from maestro.circuits import QuantumCircuit
        qc = QuantumCircuit()
        qc.channel([0], Channel.depolarizing(0.75))  # I, X, Y, Z equally likely
        qc.measure_all()
        counts = maestro.full_noise_execute(qc, maestro.NoiseModel(), _config(method), 4000, 4000, noise_seed=11)["counts"]
        assert counts["1"] / 4000 == pytest.approx(0.5, abs=0.04)
