"""Low-level simulator operations corresponding to maestrolib/Interface.h."""

import cmath
import math

import maestro
import pytest


@pytest.fixture
def simulator():
    owner = maestro.Maestro()
    handle = owner.create_simulator(
        maestro.SimulatorType.QCSim, maestro.SimulationType.Statevector)
    sim = owner.get_simulator(handle)
    try:
        sim.AllocateQubits(3)
        sim.InitializeSimulator()
        sim.set_seed(123)
        yield sim
    finally:
        owner.destroy_simulator(handle)


S = math.sqrt(0.5)
THETA, PHI, LAMBDA, GAMMA = 0.73, -0.31, 0.49, 0.22
C, T = math.cos(THETA / 2), math.sin(THETA / 2)
U = tuple(tuple(cmath.exp(1j * GAMMA) * v for v in row) for row in (
    (C, -cmath.exp(1j * LAMBDA) * T),
    (cmath.exp(1j * PHI) * T, cmath.exp(1j * (PHI + LAMBDA)) * C),
))
GATES = [
    ("X", (), ((0, 1), (1, 0))),
    ("Y", (), ((0, -1j), (1j, 0))),
    ("Z", (), ((1, 0), (0, -1))),
    ("H", (), ((S, S), (S, -S))),
    ("S", (), ((1, 0), (0, 1j))),
    ("SDG", (), ((1, 0), (0, -1j))),
    ("T", (), ((1, 0), (0, cmath.exp(1j * math.pi / 4)))),
    ("TDG", (), ((1, 0), (0, cmath.exp(-1j * math.pi / 4)))),
    ("SX", (), (((1 + 1j) / 2, (1 - 1j) / 2),
                ((1 - 1j) / 2, (1 + 1j) / 2))),
    ("SXDG", (), (((1 - 1j) / 2, (1 + 1j) / 2),
                  ((1 + 1j) / 2, (1 - 1j) / 2))),
    ("K", (), ((S, -1j * S), (1j * S, -S))),
    ("P", (THETA,), ((1, 0), (0, cmath.exp(1j * THETA)))),
    ("Rx", (THETA,), ((C, -1j * T), (-1j * T, C))),
    ("Ry", (THETA,), ((C, -T), (T, C))),
    ("Rz", (THETA,), ((cmath.exp(-1j * THETA / 2), 0),
                       (0, cmath.exp(1j * THETA / 2)))),
    ("U", (THETA, PHI, LAMBDA, GAMMA), U),
]
CONTROLLED_GATES = [case for case in GATES if case[0] in {
    "X", "Y", "Z", "H", "SX", "SXDG", "P", "Rx", "Ry", "Rz", "U",
}]


def apply_matrix(matrix, state):
    return [sum(a * b for a, b in zip(row, state)) for row in matrix]


@pytest.mark.parametrize("name,args,matrix", GATES, ids=[g[0] for g in GATES])
def test_single_qubit_gate_amplitudes(simulator, name, args, matrix):
    # A complex superposition distinguishes phase gates and inverse gates.
    simulator.ApplyH(1)
    simulator.ApplyT(1)
    initial = [S, S * cmath.exp(1j * math.pi / 4)]

    getattr(simulator, "Apply" + name)(1, *args)

    expected = [0j] * 8
    expected[0], expected[2] = apply_matrix(matrix, initial)
    assert [simulator.Amplitude(i) for i in range(8)] == pytest.approx(expected)


@pytest.mark.parametrize("name,args,matrix", CONTROLLED_GATES,
                         ids=[g[0] for g in CONTROLLED_GATES])
def test_controlled_gate_amplitudes(simulator, name, args, matrix):
    # Keep both control sectors populated and use nonadjacent, reversed indices.
    simulator.ApplyH(2)
    simulator.ApplyH(0)
    simulator.ApplyT(0)
    initial = [0.5, 0.5 * cmath.exp(1j * math.pi / 4)]

    getattr(simulator, "ApplyC" + name)(2, 0, *args)

    expected = [0j] * 8
    expected[0], expected[1] = initial
    expected[4], expected[5] = apply_matrix(matrix, initial)
    assert [simulator.Amplitude(i) for i in range(8)] == pytest.approx(expected)


@pytest.mark.parametrize("gate,qubits,ones,outcome", [
    ("ApplySwap", (0, 2), [0], 4),
    ("ApplyCSwap", (1, 0, 2), [0, 1], 6),
    ("ApplyCSwap", (1, 0, 2), [0], 1),
    ("ApplyCCX", (2, 0, 1), [0, 2], 7),
    ("ApplyCCX", (2, 0, 1), [2], 4),
])
def test_swap_and_three_qubit_gates(simulator, gate, qubits, ones, outcome):
    for qubit in ones:
        simulator.ApplyX(qubit)
    getattr(simulator, gate)(*qubits)
    assert simulator.Probability(outcome) == pytest.approx(1)


def test_configuration_and_backend_queries(simulator):
    assert isinstance(simulator, maestro.Simulator)
    assert simulator.GetSimulatorType() == maestro.SimulatorType.QCSim
    assert simulator.GetSimulationType() == maestro.SimulationType.Statevector
    assert simulator.IsQcsim() is True
    assert simulator.GetConfiguration("method") == "statevector"
    simulator.ConfigureSimulator(key="max_bond_dimension", value="32")
    assert simulator.GetConfiguration("max_bond_dimension") == "32"
    simulator.Configure("max_bond_dimension", "64")
    assert simulator.GetConfiguration("max_bond_dimension") == "64"
    assert simulator.GetConfiguration("unknown_option") == ""
    simulator.SetMultithreading(False)
    assert simulator.GetMultithreading() is False
    simulator.SetMultithreading()
    assert simulator.GetMultithreading() is True


def test_probabilities_amplitudes_and_sampling(simulator):
    simulator.ApplyH(0)
    simulator.ApplyCX(0, 1)
    simulator.ApplyS(0)
    simulator.FlushSimulator()

    probabilities = simulator.AllProbabilities()
    assert probabilities == pytest.approx([0.5, 0, 0, 0.5, 0, 0, 0, 0])
    assert simulator.Probabilities([3, 0, 1]) == pytest.approx([0.5, 0.5, 0])
    assert simulator.Amplitude(0) == pytest.approx(S)
    assert simulator.Amplitude(3) == pytest.approx(1j * S)
    assert isinstance(simulator.Amplitude(3), complex)
    counts = simulator.SampleCounts(qubits=[0, 1], shots=512)
    assert set(counts) == {0, 3}
    assert sum(counts.values()) == 512
    assert sum(simulator.SampleCounts([0, 1]).values()) == 1000
    assert simulator.AllProbabilities() == pytest.approx(probabilities)

    # A returned list remains a snapshot after the native state changes.
    simulator.ResetSimulator()
    assert probabilities[0] == pytest.approx(0.5)
    assert simulator.Probability(0) == pytest.approx(1)


def test_measurement_order_and_reset(simulator):
    simulator.ApplyX(0)
    simulator.ApplyX(2)
    assert simulator.MeasureNoCollapse() == 5
    assert simulator.SampleCounts([2, 0, 1], 32) == {3: 32}
    assert simulator.Measure([2, 0, 1]) == 3
    simulator.ApplyReset([2])
    assert simulator.Probability(1) == pytest.approx(1)
    simulator.Reset()
    assert simulator.Probability(0) == pytest.approx(1)


def test_tensor_configuration_and_statistics(simulator):
    with pytest.raises(ValueError, match="tensor_cut_statistics"):
        simulator.Configure("tensor_cut_statistics", "false")
    owner = maestro.Maestro()
    handle = owner.create_simulator(maestro.SimulatorType.QCSim, maestro.SimulationType.MatrixProductState)
    try:
        sim = owner.get_simulator(handle)
        sim.ConfigureSimulator("tensor_cut_statistics", "true")
        sim.AllocateQubits(2)
        sim.Initialize()
        sim.ApplyH(0)
        sim.ApplyCX(0, 1)
        stats = sim.tensor_statistics()
        assert stats["peak_bond"] >= 2
        assert stats["cuts"] > 0
        assert stats["squared_norm"] == pytest.approx(1)
        sim.Configure("tensor_track_peak_bond", "false")
        sim.Configure("tensor_cut_statistics", "false")
        stats = sim.tensor_statistics()
        assert "peak_bond" not in stats and "cuts" not in stats
    finally:
        owner.destroy_simulator(handle)


def test_clear_and_reallocate(simulator):
    assert simulator.GetNumberOfQubits() == 3
    simulator.ClearSimulator()
    assert simulator.GetNumberOfQubits() == 0
    assert simulator.AllocateQubits(num_qubits=2) == 0
    simulator.Initialize()
    assert simulator.GetNumberOfQubits() == 2
    assert simulator.Probability(0) == pytest.approx(1)
    simulator.Clear()
    assert simulator.GetNumberOfQubits() == 0


def test_save_restore_and_flush(simulator):
    simulator.ApplyH(0)
    simulator.ApplyS(0)
    simulator.SaveState()
    simulator.Reset()
    simulator.RestoreState()
    simulator.Flush()
    assert simulator.Amplitude(0) == pytest.approx(S)
    assert simulator.Amplitude(1) == pytest.approx(1j * S)
    simulator.ApplyX(2)
    simulator.RestoreState()
    assert simulator.Probability(4) == pytest.approx(0)


@pytest.mark.parametrize("backend_name, method_name", [
    ("QCSim", "Statevector"), ("QCSim", "MatrixProductState"),
    ("QiskitAer", "Statevector"), ("QiskitAer", "MatrixProductState")])
def test_probabilities_take_basis_states_on_every_backend(backend_name, method_name):
    if not hasattr(maestro.SimulatorType, backend_name):
        pytest.skip(f"{backend_name} is not compiled in")
    owner = maestro.Maestro()
    handle = owner.create_simulator(getattr(maestro.SimulatorType, backend_name),
                                    getattr(maestro.SimulationType, method_name))
    sim = owner.get_simulator(handle)
    try:
        sim.AllocateQubits(3)
        sim.InitializeSimulator()
        sim.ApplyH(0)
        sim.ApplyCX(0, 1)
        sim.FlushSimulator()
        # Basis-state indices, one value each (Aer's statevector and MPS used to return the
        # marginal of the indices read as qubits, and crashed for an index of 3 or more).
        assert sim.Probabilities([3, 0, 1, 7]) == pytest.approx([0.5, 0.5, 0, 0])
        with pytest.raises(IndexError):
            sim.Probabilities([0, 8])
        with pytest.raises(IndexError):
            sim.Probability(8)
        # An index that does not fit 64 bits is refused by the argument conversion.
        with pytest.raises(TypeError):
            sim.Probabilities([2**64])
        # The distribution of qubits: the first listed the least significant bit.
        assert sim.MarginalProbabilities([1, 2]) == pytest.approx([0.5, 0.5, 0, 0])
        assert sim.MarginalProbabilities([0, 1]) == pytest.approx([0.5, 0, 0, 0.5])
    finally:
        owner.destroy_simulator(handle)


@pytest.mark.parametrize("backend_name", ["QCSim", "QiskitAer"])
def test_empty_marginal_is_the_total_probability(backend_name):
    if not hasattr(maestro.SimulatorType, backend_name):
        pytest.skip(f"{backend_name} is not compiled in")
    owner = maestro.Maestro()
    handle = owner.create_simulator(getattr(maestro.SimulatorType, backend_name),
                                    maestro.SimulationType.Statevector)
    sim = owner.get_simulator(handle)
    try:
        sim.AllocateQubits(2)
        sim.InitializeSimulator()
        sim.ApplyH(0)
        # A projection onto |0> leaves half the weight, and nothing renormalizes the state.
        sim.ApplyGenericOneQubitGate(0, [[1, 0], [0, 0]])
        assert sum(sim.AllProbabilities()) == pytest.approx(0.5)
        assert sim.MarginalProbabilities([]) == pytest.approx([0.5])
        assert sum(sim.MarginalProbabilities([1])) == pytest.approx(0.5)
    finally:
        owner.destroy_simulator(handle)


@pytest.mark.parametrize("backend_name", ["QCSim", "QiskitAer"])
def test_matrix_product_state_stays_normalized_after_a_non_unitary_matrix(backend_name):
    if not hasattr(maestro.SimulatorType, backend_name):
        pytest.skip(f"{backend_name} is not compiled in")
    owner = maestro.Maestro()
    backend = getattr(maestro.SimulatorType, backend_name)

    def make(qubits):
        handle = owner.create_simulator(backend, maestro.SimulationType.MatrixProductState)
        sim = owner.get_simulator(handle)
        sim.AllocateQubits(qubits)
        sim.InitializeSimulator()
        return handle, sim

    handle, sim = make(2)
    try:
        sim.ApplyH(0)
        sim.ApplyCX(0, 1)
        # Half of the Bell pair is projected away: the chain is renormalized, and the other qubit
        # is zero in every read and in every shot (it was sampled as one half the time).
        sim.ApplyGenericOneQubitGate(0, [[1, 0], [0, 0]])
        assert sim.AllProbabilities() == pytest.approx([1, 0, 0, 0])
        assert sim.MarginalProbabilities([]) == pytest.approx([1.0])
        assert sim.MarginalProbabilities([1]) == pytest.approx([1.0, 0.0])
        assert dict(sim.SampleCounts([1], 128)) == {0: 128}
        # A save leaves the state as it is.
        sim.SaveState()
        assert sim.Probability(0) == pytest.approx(1.0)
        sim.RestoreState()
        assert sim.Probability(0) == pytest.approx(1.0)
        # Nothing is left of |00> projected onto |1>: refused, and the state is as it was.
        with pytest.raises(RuntimeError):
            sim.ApplyGenericOneQubitGate(1, [[0, 0], [0, 1]])
        assert sim.AllProbabilities() == pytest.approx([1, 0, 0, 0])
    finally:
        owner.destroy_simulator(handle)

    # Both chains can read one site even when the full distribution is too large.
    handle, sim = make(40 if backend_name == "QCSim" else 70)
    try:
        sim.ApplyX(5)
        sim.ApplyGenericOneQubitGate(0, [[1, 0], [0, 0]])
        assert sim.Probability(32) == pytest.approx(1.0)
        assert sim.MarginalProbabilities([]) == pytest.approx([1.0])
        assert sim.MarginalProbabilities([5]) == pytest.approx([0.0, 1.0])
    finally:
        owner.destroy_simulator(handle)


def test_marginal_too_wide_to_list_raises_value_error():
    # QCSim is always compiled in (the simulator fixture above relies on it); skipped as the
    # parametrized tests are, should that change.
    if not hasattr(maestro.SimulatorType, "QCSim"):
        pytest.skip("QCSim is not compiled in")
    owner = maestro.Maestro()
    handle = owner.create_simulator(maestro.SimulatorType.QCSim, maestro.SimulationType.MatrixProductState)
    sim = owner.get_simulator(handle)
    try:
        sim.AllocateQubits(40)
        sim.InitializeSimulator()
        assert sim.MarginalProbabilities([0]) == pytest.approx([1.0, 0.0])
        assert sim.tensor_statistics()["squared_norm"] == pytest.approx(1.0)
        with pytest.raises(ValueError):
            sim.MarginalProbabilities(list(range(40)))
        assert sim.MarginalProbabilities([]) == pytest.approx([1.0])
    finally:
        owner.destroy_simulator(handle)


@pytest.mark.parametrize("backend_name", ["QCSim", "QiskitAer"])
def test_amplitude_on_a_method_without_amplitudes(backend_name):
    if not hasattr(maestro.SimulatorType, backend_name):
        pytest.skip(f"{backend_name} is not compiled in")
    owner = maestro.Maestro()
    handle = owner.create_simulator(getattr(maestro.SimulatorType, backend_name),
                                    maestro.SimulationType.DensityMatrix)
    sim = owner.get_simulator(handle)
    try:
        sim.AllocateQubits(3)
        sim.InitializeSimulator()
        sim.FlushSimulator()
        # The method has no amplitudes: RuntimeError, whatever the index, on every backend.
        for index in (0, 8):
            with pytest.raises(RuntimeError):
                sim.Amplitude(index)
        with pytest.raises(IndexError):
            sim.Probability(8)
    finally:
        owner.destroy_simulator(handle)


@pytest.mark.parametrize("backend_name", ["QCSim", "QiskitAer"])
def test_internal_state_save_restore(backend_name):
    if not hasattr(maestro.SimulatorType, backend_name):
        pytest.skip(f"{backend_name} is not compiled in")
    owner = maestro.Maestro()
    backend = getattr(maestro.SimulatorType, backend_name)
    handle = owner.create_simulator(backend, maestro.SimulationType.Statevector)
    sim = owner.get_simulator(handle)
    try:
        sim.AllocateQubits(2)
        sim.InitializeSimulator()
        sim.ApplyX(1)
        sim.FlushSimulator()
        sim.SaveStateToInternalDestructive()
        assert sim.MeasureNoCollapse() == 2
        sim.RestoreInternalDestructiveSavedState()
        sim.ApplyX(0)
        sim.FlushSimulator()
        assert sim.Probability(3) == pytest.approx(1)
        assert sim.GetSimulatorType() == backend
    finally:
        owner.destroy_simulator(handle)


def test_u_keyword_arguments_and_default_phase(simulator):
    simulator.ApplyU(qubit=0, theta=math.pi, phi=0, lambda_=0)
    simulator.ApplyCU(control_qubit=0, target_qubit=2,
                      theta=math.pi, phi=0, lambda_=0)
    assert simulator.Probability(5) == pytest.approx(1)


def test_negative_unsigned_arguments_rejected(simulator):
    with pytest.raises(TypeError):
        simulator.ApplyX(-1)
    with pytest.raises(TypeError):
        simulator.Measure([-1])
    with pytest.raises(TypeError):
        simulator.SampleCounts([0], shots=-1)
