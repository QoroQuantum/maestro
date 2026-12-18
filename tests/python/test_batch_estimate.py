"""Independent circuit batches preserve ordering, backend semantics and accuracy."""
import math

import maestro
import pytest


def qaoa_ring(n, gamma, beta):
    lines = [f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[{n}];\ncreg c[{n}];\n']
    lines += [f"h q[{i}];\n" for i in range(n)]
    lines += [f"rzz({gamma}) q[{i}],q[{(i + 1) % n}];\n" for i in range(n)]
    lines += [f"rx({beta}) q[{i}];\n" for i in range(n)]
    lines += ["measure q -> c;\n"]
    return "".join(lines)


def zz(n, a, b):
    pauli = ["I"] * n
    pauli[a] = pauli[b] = "Z"
    return "".join(pauli)


def statevector():
    return maestro.SimulatorConfig(simulator_type=maestro.SimulatorType.QCSim, simulation_type=maestro.SimulationType.Statevector)


@pytest.mark.parametrize("workers", [1, 4])
def test_per_circuit_seeds_match_individual_stochastic_estimates(workers):
    source = (
        'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[2]; '
        'h q[0]; measure q[0] -> c[0]; cx q[0],q[1];'
    )
    options = dict(fixed_backend=True, auto_reduce=False, enable_causal_cone_reduction=False, terminal_channel_policy="trajectories")
    # The wider row is scheduled first with parallel workers.
    circuits = [source, source.replace("qreg q[2]", "qreg q[3]") + " x q[2];", source]
    seeds = [5, 17, 5]
    expected = [
        maestro.simple_estimate(circuit, ["II", "IZ"], maestro.SimulatorConfig(seed=seed, **options))
        for circuit, seed in zip(circuits, seeds, strict=True)
    ]
    actual = maestro.batch_estimate(
        circuits, ["II", "IZ"], maestro.SimulatorConfig(seed=97, **options),
        seeds=seeds, max_workers=workers,
    )
    assert actual["expectation_values"] == [row["expectation_values"] for row in expected]


STOCHASTIC = (
    'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[2]; '
    'h q[0]; measure q[0] -> c[0]; cx q[0],q[1];'
)


def test_a_none_seed_draws_fresh_randomness_despite_the_config_seed():
    config = maestro.SimulatorConfig(terminal_channel_policy="trajectories", seed=97)
    fresh = {maestro.batch_estimate([STOCHASTIC], ["IZ"], config, seeds=[None])["expectation_values"][0][0] for _ in range(5)}
    pinned = {maestro.batch_estimate([STOCHASTIC], ["IZ"], config)["expectation_values"][0][0] for _ in range(3)}
    assert len(fresh) > 1
    assert len(pinned) == 1


@pytest.mark.parametrize("count,seeds", [(0, [1]), (1, []), (2, [1])])
def test_per_circuit_seed_count_is_validated(count, seeds):
    source = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; h q[0];'
    with pytest.raises(ValueError, match="seed"):
        maestro.batch_estimate([source] * count, ["Z"] if count else [], seeds=seeds)


@pytest.mark.parametrize("name,value", [
    ("keep_nonzero_singular_values", True),
    ("tensor_pair_routing", "bond_cost"),
    ("tensor_track_peak_bond", False),
    ("mps_stage_independent_gates", True),
    ("tensor_cut_statistics", False),
    ("mps_use_gram_split", True),
    ("mps_environment_cache_bytes", 0),
])
def test_mps_tuning_stays_on_mps_when_batch_uses_dense_cones(name, value):
    circuit = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[6]; ry(0.2) q[0]; ry(0.3) q[1]; cx q[0],q[1]; ry(0.7) q[5];'
    config = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.MatrixProductState, **{name: value})
    result = maestro.batch_estimate([circuit], ["ZZIIII"], config)
    assert result["backend"] == "cpu_batched" and result["batched_jobs"] == 1
    assert result["expectation_values"][0] == pytest.approx([math.cos(0.3)])
    assert getattr(config, name) == value
    whole = maestro.batch_estimate([circuit], ["ZZIIII"], config, execution_mode="whole")
    assert whole["expectation_values"][0] == pytest.approx(result["expectation_values"][0])


def test_matches_simple_estimate_per_circuit():
    n = 10
    circuits = [qaoa_ring(n, 0.7, 0.9), qaoa_ring(n, 0.2, 1.3)]
    terms = [zz(n, i, (i + 1) % n) for i in range(n)] + ["X" + "I" * (n - 1), "I" * 3 + "Y" + "I" * (n - 4)]
    result = maestro.batch_estimate(circuits, terms, statevector())
    for circuit, values in zip(circuits, result["expectation_values"]):
        assert values == pytest.approx(maestro.simple_estimate(circuit, terms, statevector())["expectation_values"], abs=1e-10)
    assert result["backend"] == "cpu_batched"
    assert 0 < result["batched_jobs"] <= result["batched_terms"] == len(circuits) * len(terms)
    assert result["fallback_circuits"] == 0


def test_per_circuit_observables_keep_their_order():
    n = 6
    circuits = [qaoa_ring(n, 0.5, 0.4), qaoa_ring(n, 1.1, 0.8)]
    observables = [[zz(n, 0, 1), "Z" + "I" * (n - 1)], ["I" * (n - 1) + "X"]]
    result = maestro.batch_estimate(circuits, observables)
    assert [len(values) for values in result["expectation_values"]] == [2, 1]
    for circuit, terms, values in zip(circuits, observables, result["expectation_values"]):
        assert values == pytest.approx(maestro.simple_estimate(circuit, terms)["expectation_values"], abs=1e-10)


@pytest.mark.parametrize("mode", ["auto", "cones"])
def test_sweep_rebinds_cones_with_parameter_ties_and_mixed_layouts(mode):
    def row(left, right, reverse=False):
        c = maestro.circuits.QuantumCircuit()
        for i, angle in [(0, left), (2, right)]:
            c.h(i)
            c.h(i + 1)
            control, target = (i + 1, i) if reverse else (i, i + 1)
            c.cx(control, target)
            c.rz(target, angle)
            c.cx(control, target)
            c.rx(i, 0.4)
        return c

    terms = ["ZZII", "IIZZ", "YIII", "IIYI", "ZZII"]
    circuits = [row(0.3, 0.3), row(0.9, 0.9), row(0, math.pi), row(0.1, 0.8, reverse=True), row(-0.2, -0.2)]
    per_row = [terms, terms, terms, terms[::-1], terms]
    reference = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.Statevector,
                                        fixed_backend=True, auto_reduce=False, enable_causal_cone_reduction=False)
    batch = maestro.batch_estimate(circuits, per_row, statevector(), execution_mode=mode)
    for circuit, paulis, actual in zip(circuits, per_row, batch["expectation_values"]):
        assert actual == pytest.approx(maestro.simple_estimate(circuit, paulis, reference)["expectation_values"], abs=1e-12)
    assert batch["expectation_values"][0][0] != pytest.approx(batch["expectation_values"][1][0])


def test_far_apart_ring_term_reduces_to_four_qubits():
    n = 100
    circuit = qaoa_ring(n, 0.7, 0.9)
    result = maestro.batch_estimate([circuit], [zz(n, 0, n - 1), zz(n, 40, 41)], statevector())
    assert result["max_cone_qubits"] == 4
    assert result["expectation_values"][0][0] == pytest.approx(result["expectation_values"][0][1], abs=1e-10)


def test_simple_estimate_reduces_a_far_apart_ring_term():
    n = 100
    config = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.Statevector, enable_causal_cone_reduction=True)
    values = maestro.simple_estimate(qaoa_ring(n, 0.7, 0.9), [zz(n, 0, n - 1)], config)["expectation_values"]
    reference = maestro.simple_estimate(qaoa_ring(n, 0.7, 0.9), [zz(n, 40, 41)], config)["expectation_values"]
    assert values == pytest.approx(reference, abs=1e-10)


def test_clustered_wide_ring_matches_full_statevector():
    config = maestro.SimulatorConfig(
        simulation_type=maestro.SimulationType.Statevector,
        enable_causal_cone_reduction=True,
        enable_observable_clustering=True,
        max_cluster_qubits=8,
    )
    terms = [zz(100, q, (q + 1) % 100) for q in range(100)]
    values = maestro.simple_estimate(qaoa_ring(100, 0.7, 0.9), terms, config)[
        "expectation_values"
    ]
    reference_config = maestro.SimulatorConfig(
        simulation_type=maestro.SimulationType.Statevector,
        enable_causal_cone_reduction=False,
    )
    reference = maestro.simple_estimate(
        qaoa_ring(8, 0.7, 0.9), [zz(8, 0, 1)], reference_config
    )["expectation_values"][0]
    assert values == pytest.approx([reference] * 100, abs=1e-10)


def test_empty_and_identity():
    assert maestro.batch_estimate([], [])["expectation_values"] == []
    result = maestro.batch_estimate([qaoa_ring(4, 0.3, 0.3)], ["IIII"])
    assert result["expectation_values"] == [[1.0]]
    assert result["batched_jobs"] == 0


def test_invalid_inputs_are_rejected():
    circuit = qaoa_ring(3, 0.3, 0.3)
    with pytest.raises(ValueError, match="Invalid Pauli"):
        maestro.batch_estimate([circuit], ["ZIA"])
    with pytest.raises(ValueError, match="one list of Pauli strings per circuit"):
        maestro.batch_estimate([circuit, circuit], [["ZII"]])
    with pytest.raises(ValueError, match="Failed to parse"):
        maestro.batch_estimate(["not qasm"], ["Z"])
    with pytest.raises(TypeError, match="batch index 1"):
        maestro.batch_estimate([circuit, None], ["Z"])
    with pytest.raises(TypeError, match="Per-circuit observables"):
        maestro.batch_estimate([circuit, circuit], [["Z"], "X"])
    with pytest.raises(TypeError, match="list of Pauli strings"):
        maestro.batch_estimate([circuit, circuit], ["X", ["Z"]])


TEMPLATE = """OPENQASM 3.0;
input float[64] theta;
qubit[3] q;
ry(theta) q[0];
cx q[0], q[1];
cx q[1], q[2];
"""


def test_parameter_sweep_and_bound_circuits_agree():
    rows = [{"theta": value} for value in (0.1, 1.7, -0.4, 0.1)]
    terms = [["XXX", "YXY", "Z", "III"], [], ["ZZ", "XXX"], ["XXX", "XXX"]]
    config = statevector()
    sweep = maestro.batch_estimate(TEMPLATE, terms, config, parameter_sets=rows, execution_mode="whole", max_workers=2)
    parser = maestro.QasmToCirc()
    bound = [parser.parse_and_translate(TEMPLATE, params=row) for row in rows]
    result = maestro.batch_estimate(bound, terms, config, execution_mode="whole", max_workers=2)
    assert sweep["expectation_values"] == result["expectation_values"]
    assert sweep["expectation_values"][0] == pytest.approx(
        [math.sin(0.1), -math.sin(0.1), math.cos(0.1), 1], abs=1e-10
    )
    assert sweep["expectation_values"][1] == []
    assert sweep["batched_jobs"] == 0
    assert sweep["fallback_workers"] <= 2


@pytest.mark.parametrize("kwargs", [
    {"execution_mode": "invalid"}, {"max_workers": 1025}, {"memory_budget_mb": 0},
])
def test_invalid_batch_options(kwargs):
    with pytest.raises(ValueError):
        maestro.batch_estimate([], [], **kwargs)


def test_invalid_parameter_sweep():
    with pytest.raises(ValueError, match="template"):
        maestro.batch_estimate([TEMPLATE], ["ZZZ"], parameter_sets=[{"theta": 0.3}])
    with pytest.raises(ValueError, match="Failed to parse"):
        maestro.batch_estimate(TEMPLATE, ["ZZZ"], parameter_sets=[{}])
    assert maestro.batch_estimate(TEMPLATE, ["ZZZ"], parameter_sets=[])["expectation_values"] == []


def test_mixed_circuit_and_qasm_inputs_keep_order_and_error_indices():
    parser = maestro.QasmToCirc()
    bound = parser.parse_and_translate(TEMPLATE, params={"theta": 0.3})
    literal = TEMPLATE.replace("input float[64] theta;", "").replace("theta", "0.8")
    actual = maestro.batch_estimate([bound, literal, bound], ["XXX"], execution_mode="whole", max_workers=2)
    assert [row[0] for row in actual["expectation_values"]] == pytest.approx(
        [math.sin(0.3), math.sin(0.8), math.sin(0.3)], abs=1e-10
    )
    with pytest.raises(ValueError, match="batch index 1"):
        maestro.batch_estimate([bound, "invalid qasm"], ["XXX"])


@pytest.mark.parametrize("workers", [1, 4])
def test_parallel_parsing_reports_first_invalid_qasm_row(workers):
    valid = maestro.circuits.QuantumCircuit()
    header = "OPENQASM 2.0; qreg q[1];"
    slow = header + "h q[0];" * 1000 + "bad_first q[0];"
    fast = header + "bad_second q[0];"
    with pytest.raises(ValueError, match="batch index 1:.*bad_first"):
        maestro.batch_estimate([valid, slow, fast], ["Z"], max_workers=workers)


@pytest.mark.parametrize("workers", [1, 4])
def test_earliest_invalid_row_across_python_conversion_and_parsing(workers):
    bad = "OPENQASM 2.0; qreg q[1]; bad_gate q[0];"
    valid = maestro.circuits.QuantumCircuit()
    with pytest.raises(ValueError, match="batch index 0:.*bad_gate"):
        maestro.batch_estimate([bad, None], ["Z"], max_workers=workers)
    with pytest.raises(TypeError, match="batch index 0:.*Expected a circuit"):
        maestro.batch_estimate([None, bad], ["Z"], max_workers=workers)
    with pytest.raises(ValueError, match="batch index 0:.*Invalid Pauli"):
        maestro.batch_estimate([valid, bad], [["?"], ["Z"]], max_workers=workers)
    with pytest.raises(ValueError, match="batch index 0:.*bad_gate"):
        maestro.batch_estimate([bad, valid], [["?"], None], max_workers=workers)


@pytest.mark.parametrize("workers", [1, 4])
def test_earliest_invalid_sweep_row_across_bindings_and_observables(workers):
    with pytest.raises(ValueError, match="Failed to parse QASM at batch index 0"):
        maestro.batch_estimate(TEMPLATE, ["Z"], parameter_sets=[{}, None], max_workers=workers)
    with pytest.raises(TypeError, match="batch index 0:.*parameter_sets"):
        maestro.batch_estimate(TEMPLATE, ["Z"], parameter_sets=[None, {}], max_workers=workers)
    with pytest.raises(ValueError, match="batch index 0:.*Invalid Pauli"):
        maestro.batch_estimate(TEMPLATE, [["?"], ["Z"]], parameter_sets=[{"theta": 0.1}, {}], max_workers=workers)


def test_batch_shape_error_precedes_row_validation():
    with pytest.raises(ValueError, match="one list of Pauli strings per circuit"):
        maestro.batch_estimate(["bad qasm", None], [["Z"]])


def test_mps_sweep_runs_whole_at_100_qubits():
    n = 100
    template = f"OPENQASM 3.0; input float theta; qubit[{n}] q; ry(theta) q[0];\n"
    template += "\n".join(f"cx q[{q-1}],q[{q}];" for q in range(1, n))
    rows = [{"theta": value} for value in (0.2, 0.7, 1.1)]
    config = maestro.SimulatorConfig(
        simulator_type=maestro.SimulatorType.QCSim,
        simulation_type=maestro.SimulationType.MatrixProductState,
        max_bond_dimension=2,
        auto_reduce=False,
        enable_causal_cone_reduction=False,
    )
    result = maestro.batch_estimate(template, ["X" * n, "Z"], config,
                                    parameter_sets=rows, execution_mode="whole", max_workers=2)
    assert result["batched_jobs"] == 0
    assert result["fallback_circuits"] == len(rows)
    for row, values in zip(rows, result["expectation_values"]):
        assert values == pytest.approx([math.sin(row["theta"]), math.cos(row["theta"])], abs=1e-10)


def grid_qaoa(side):
    n = side * side
    edges = [(r * side + c, r * side + c + 1)
             for r in range(side) for c in range(side - 1)]
    edges += [(r * side + c, (r + 1) * side + c)
              for r in range(side - 1) for c in range(side)]
    source = f'OPENQASM 2.0; include "qelib1.inc"; qreg q[{n}];\n'
    source += "\n".join(f"h q[{q}];" for q in range(n))
    source += "\n" + "\n".join(f"rzz(0.7) q[{a}],q[{b}];" for a, b in edges)
    source += "\n" + "\n".join(f"rx(0.9) q[{q}];" for q in range(n))
    return source, [zz(n, a, b) for a, b in edges]


@pytest.mark.parametrize("release", [False, True])
def test_automatic_mps_oversized_observable_routes_entire_row_to_fallback(release):
    source = (
        'OPENQASM 2.0; include "qelib1.inc"; qreg q[24]; '
        + " ".join(f"h q[{q}];" for q in range(24))
        + " "
        + " ".join(f"cx q[{q}],q[{q + 1}];" for q in range(6, 23))
    )
    config = maestro.SimulatorConfig(
        simulation_type=maestro.SimulationType.MatrixProductState,
        max_bond_dimension=16,
        max_cluster_qubits=4,
        mps_fusion_branch_release=release,
    )
    local = "X" + "I" * 23
    fits = maestro.batch_estimate([source], ["y" * 4 + "i" * 20, local], config)
    assert fits["fallback_circuits"] == 0
    assert fits["batched_terms"] == 2

    terms = ["y" * 5 + "i" * 19, local]
    automatic = maestro.batch_estimate([source], terms, config)
    explicit = maestro.batch_estimate([source], terms, config, execution_mode="cones")
    ordinary = maestro.simple_estimate(source, terms, config)
    assert automatic["fallback_circuits"] == explicit["fallback_circuits"] == 1
    assert automatic["batched_terms"] == 0
    assert explicit["batched_terms"] == 1
    for result in (automatic, explicit):
        assert result["expectation_values"][0] == pytest.approx(ordinary["expectation_values"], abs=1e-10)

    for workers in (1, 2):
        mixed = maestro.batch_estimate(
            [source, source], [["y" * 4 + "i" * 20, local], terms], config, max_workers=workers
        )
        assert mixed["fallback_circuits"] == 1
        assert mixed["batched_terms"] == 2
        assert mixed["expectation_values"] == fits["expectation_values"] + automatic["expectation_values"]


def test_automatic_mps_grid_selects_exact_cpu_cones():
    source, terms = grid_qaoa(6)
    config = maestro.SimulatorConfig(
        simulation_type=maestro.SimulationType.MatrixProductState,
        max_bond_dimension=64,
    )
    actual = maestro.batch_estimate([source], terms, config)
    exact = maestro.batch_estimate([source], terms, statevector(), execution_mode="cones")
    assert actual["fallback_circuits"] == 0
    assert 0 < actual["batched_jobs"] < actual["batched_terms"] == len(terms)
    assert actual["expectation_values"][0] == pytest.approx(
        exact["expectation_values"][0], abs=1e-10
    )


def test_fixed_mps_keeps_ordinary_estimation_semantics():
    source, terms = grid_qaoa(3)
    config = maestro.SimulatorConfig(
        simulation_type=maestro.SimulationType.MatrixProductState,
        max_bond_dimension=2, fixed_backend=True, auto_reduce=False,
    )
    actual = maestro.batch_estimate([source], terms, config)
    expected = maestro.simple_estimate(source, terms, config)["expectation_values"]
    assert actual["batched_jobs"] == 0
    assert actual["fallback_circuits"] == 1
    assert actual["expectation_values"][0] == pytest.approx(expected, abs=1e-10)


def test_impossible_whole_statevector_is_rejected_before_allocation():
    with pytest.raises(ValueError, match="exceeds memory_budget_mb.*exceeds the addressable size"):
        maestro.batch_estimate(
            [qaoa_ring(100, 0.2, 0.4)], ["X" * 100], statevector(),
            execution_mode="whole", memory_budget_mb=64,
        )


@pytest.mark.parametrize("mode", ["auto", "whole", "cones"])
def test_wide_identity_needs_no_state_allocation(mode):
    source = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[100]; h q[99];'
    actual = maestro.batch_estimate(
        [source], ["I" * 100], statevector(),
        execution_mode=mode, memory_budget_mb=1,
    )
    assert actual["expectation_values"] == [[1.0]]
    assert actual["fallback_circuits"] == 0


def test_resolved_identity_padding_does_not_expand_fallback_state():
    source = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; ry(0.7) q[0]; h q[1];'
    actual = maestro.batch_estimate(
        [source], ["ZI", "I" * 100], statevector(),
        execution_mode="whole", memory_budget_mb=1,
    )
    assert actual["expectation_values"][0] == pytest.approx([math.cos(0.7), 1.0], abs=1e-10)


def test_default_budget_admits_a_register_over_a_gibibyte():
    n = 27
    source = f'OPENQASM 2.0; include "qelib1.inc"; qreg q[{n}]; h q[0]; ' + " ".join(
        f"cx q[{i - 1}],q[{i}];" for i in range(1, n))
    result = maestro.batch_estimate([source], ["Z" * n, "X" * n], statevector(), execution_mode="whole")
    assert result["expectation_values"][0] == pytest.approx([0.0, 1.0], abs=1e-10)


@pytest.mark.parametrize("batch_mb,trajectory_mb,limiting", [
    (1, None, "memory_budget_mb"),
    (1, 8, "memory_budget_mb"),
    (8, 1, "trajectory_max_memory_mb"),
    (1, 1, "memory_budget_mb and trajectory_max_memory_mb"),
])
def test_dense_budget_boundary_for_one_planned_register(batch_mb, trajectory_mb, limiting):
    # A 17-qubit statevector needs 2 MiB at 16 bytes per amplitude.
    source = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[17]; x q[16];'
    def config(trajectory):
        return maestro.SimulatorConfig(simulation_type=maestro.SimulationType.Statevector,
                                       fixed_backend=True, auto_reduce=False,
                                       trajectory_max_memory_mb=trajectory)

    terms = ["I" * 16 + "Z"]
    with pytest.raises(ValueError) as error:
        maestro.batch_estimate([source, source], [["I"], terms], config(trajectory_mb), execution_mode="whole", memory_budget_mb=batch_mb)
    assert f"At batch index 1: 17-qubit statevector exceeds {limiting} (effective budget 1 MiB)" in str(error.value)
    assert f"This register requires 2 MiB. Increase {limiting}" in str(error.value)
    result = maestro.batch_estimate([source], terms, config(2), execution_mode="whole", memory_budget_mb=2)
    assert result["expectation_values"] == [[-1.0]]


@pytest.mark.parametrize("method", [
    maestro.SimulationType.MatrixProductState, maestro.SimulationType.MatrixProductOperator,
])
@pytest.mark.parametrize("candidate_list", [False, True])
def test_small_uncapped_tensor_registers_share_the_batch_worker_pool(method, candidate_list):
    rows = [qaoa_ring(4, 0.3, 0.5)] * 8
    terms = ["ZIZI"]

    def run(config):
        return maestro.batch_estimate(rows, terms, config, execution_mode="whole", max_workers=8)

    dense = run(statevector())
    if candidate_list:
        backend = maestro.SimulatorType.QCSim
        config = maestro.SimulatorConfig(optimization_candidates=[
            (backend, method), (backend, maestro.SimulationType.Statevector),
        ])
    else:
        config = maestro.SimulatorConfig(simulation_type=method, fixed_backend=True)
    tensor = run(config)
    assert tensor["fallback_workers"] == dense["fallback_workers"]
    for row, expected in zip(tensor["expectation_values"], dense["expectation_values"]):
        assert row == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("method,width,default_limit,one_worker_mb,two_workers_mb", [
    (maestro.SimulationType.MatrixProductState, 20, 2, 896, 920),
    (maestro.SimulationType.MatrixProductOperator, 8, 8, 192, 224),
])
def test_tensor_workers_follow_cut_ranks_and_budget(method, width, default_limit, one_worker_mb, two_workers_mb):
    source = f'OPENQASM 2.0; include "qelib1.inc"; qreg q[{width}]; h q[0]; ' + " ".join(
        f"cx q[{i - 1}],q[{i}];" for i in range(1, width))
    rows = [source] * 8
    terms = ["Z" * width]

    def run(budget=1024, **options):
        config = maestro.SimulatorConfig(simulation_type=method, fixed_backend=True, auto_reduce=False, **options)
        result = maestro.batch_estimate(rows, terms, config, execution_mode="whole", max_workers=8, memory_budget_mb=budget)
        for values in result["expectation_values"]:
            assert values == pytest.approx([1.0], abs=1e-10)
        return result["fallback_workers"]

    available = run(max_bond_dimension=2)
    assert run() == min(available, default_limit)
    assert run(one_worker_mb) == 1
    assert run(two_workers_mb) == min(available, 2)


def test_explicit_cones_overrides_scalar_reduction_setting():
    source = qaoa_ring(6, 0.3, 0.5)
    config = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.Statevector,
                                    fixed_backend=True, enable_causal_cone_reduction=False)
    ordinary = maestro.batch_estimate([source], ["ZZ"], config)
    cones = maestro.batch_estimate([source], ["ZZ"], config, execution_mode="cones")
    assert ordinary["fallback_circuits"] == 1
    assert cones["batched_jobs"] == 1 and cones["fallback_circuits"] == 0
    assert cones["expectation_values"][0] == pytest.approx(ordinary["expectation_values"][0])
