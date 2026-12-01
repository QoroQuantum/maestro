"""Time QASM2 estimation end to end on QAOA sweeps and mixed circuit layouts.

    python tests/python/benchmark_batch_estimate.py
    python tests/python/benchmark_batch_estimate.py --methods exact batch mps
    python tests/python/benchmark_batch_estimate.py --methods exact --grid-side 4 --ring-qubits 16

The last command also runs on builds predating batch_estimate. Use a small
register on those builds because their ordinary RZZ cone can span the register.
The default includes QASM parsing. Use --input circuits to measure pre-parsed
circuit objects. Circuit generation, reference checks, and creation of the
Python thread pool are outside the timed interval.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import math
import multiprocessing
import os
import random
from statistics import median
from time import perf_counter


def graph(workload, side, ring_size):
    if workload == "ring-p1":
        return ring_size, [(q, (q + 1) % ring_size) for q in range(ring_size)], 1
    edges = [(q, q + 1) for q in range(side**2) if q % side < side - 1]
    edges += [(q, q + side) for q in range(side * (side - 1))]
    return side**2, edges, 1 if workload == "grid-p1" else 2


def circuit(width, edges, angles):
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{width}];']
    lines.extend(f"h q[{q}];" for q in range(width))
    for gamma, beta in angles:
        lines.extend(f"rzz({gamma}) q[{a}],q[{b}];" for a, b in edges)
        lines.extend(f"rx({beta}) q[{q}];" for q in range(width))
    return "\n".join(lines)


def zz(width, edge):
    return "".join("Z" if q in edge else "I" for q in range(width))


def mixed_circuits(rows, rng):
    """Interleave two repeated layouts and a different wire permutation every third row."""
    width = 12
    terms = ["I" * q + "XYZ"[q % 3] + "I" * (width - q - 1) for q in range(width)]
    terms += [zz(width, (q, q + 1)) for q in range(0, width - 1, 2)]
    circuits = []
    for row in range(rows):
        layout = row % 3
        wires = list(range(width))
        if layout == 2:
            rng.shuffle(wires)
        lines = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{width}];']
        for layer in range(2 + layout):
            rotation = ("rx", "ry", "rz")[layer % 3]
            for q in wires:
                lines.append(f"{rotation}({rng.uniform(-1.5, 1.5)}) q[{q}];")
            for i in range(layer % 2, width - 1, 2):
                a, b = wires[i], wires[i + 1]
                lines.append(f"cx q[{a}],q[{b}];" if layout != 1 else f"cz q[{b}],q[{a}];")
        circuits.append("\n".join(lines))
    return width, terms, circuits


def reference_values(maestro, edges, angles, config):
    # Each cost layer can grow a ZZ observable by at most one graph hop.
    # Simulate that neighborhood directly with all Maestro reductions disabled.
    references = {}
    for term in sorted({0, len(edges) // 3, len(edges) - 1}):
        support = set(edges[term])
        for _ in angles[0]:
            support |= {q for edge in edges if support.intersection(edge) for q in edge}
        index = {q: i for i, q in enumerate(sorted(support))}
        local_edges = [(index[a], index[b]) for a, b in edges if a in index and b in index]
        observable = zz(len(index), tuple(index[q] for q in edges[term]))
        for row in sorted({0, len(angles) - 1}):
            source = circuit(len(index), local_edges, angles[row])
            result = maestro.simple_estimate(source, [observable], config)
            value = result["expectation_values"][0]
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite unreduced statevector reference for row {row}, term {term}")
            references[row, term] = value
    return references


def time_method(workload, method, args):
    # Native batch workers share the OpenMP budget. The Python baseline
    # schedules its own workers, each using a single-threaded simulator.
    os.environ["OMP_NUM_THREADS"] = str(args.workers) if method == "batch" else "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import maestro

    rng = random.Random(71)
    common = dict(simulator_type=maestro.SimulatorType.QCSim, fixed_backend=True,
                  auto_reduce=False, precision="double", gate_fusion=True)
    dense = dict(**common, simulation_type=maestro.SimulationType.Statevector)
    exact = maestro.SimulatorConfig(**dense, enable_observable_clustering=True, max_cluster_qubits=8)
    batch = maestro.SimulatorConfig(**dense, max_cluster_qubits=args.batch_max_cluster_qubits)
    mps = maestro.SimulatorConfig(**common, simulation_type=maestro.SimulationType.MatrixProductState,
                                 max_bond_dimension=64, enable_causal_cone_reduction=False)
    reference = maestro.SimulatorConfig(**dense, enable_causal_cone_reduction=False)
    if workload == "mixed-12":
        width, terms, circuits = mixed_circuits(args.rows, rng)
        references = {(r, t): value for r, source in enumerate(circuits)
                      for t, value in enumerate(maestro.simple_estimate(source, terms, reference)["expectation_values"])}
        if any(not math.isfinite(value) for value in references.values()):
            raise ValueError("Nonfinite unreduced statevector reference for a mixed circuit")
    else:
        width, edges, depth = graph(workload, args.grid_side, args.ring_qubits)
        angles = [[(rng.uniform(.2, 1.4), rng.uniform(.2, 1.4)) for _ in range(depth)] for _ in range(args.rows)]
        circuits = [circuit(width, edges, row) for row in angles]
        terms = [zz(width, edge) for edge in edges]
        references = reference_values(maestro, edges, angles, reference)
    if args.input == "circuits":
        parser = maestro.QasmToCirc()
        circuits = [parser.parse_and_translate(source) for source in circuits]
    samples = []
    plan_stats = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for trial in range(1 + args.repeats):
            start = perf_counter()
            if method == "batch":
                result = maestro.batch_estimate(circuits, terms, batch, max_workers=args.workers)
                rows = result["expectation_values"]
            else:
                config = exact if method == "exact" else mps
                responses = list(pool.map(lambda source: maestro.simple_estimate(source, terms, config), circuits))
                rows = [response["expectation_values"] for response in responses]
            elapsed = (perf_counter() - start) * 1000
            if method == "batch":
                plan_stats = {key: result[key] for key in ("batched_jobs", "batched_terms", "fallback_circuits", "max_cone_qubits")}
            elif method == "exact":
                plan_stats = dict(cluster_counts=sorted({r["clusters_count"] for r in responses}),
                                  max_cluster_qubits=max(r["largest_cluster_qubits"] for r in responses))
            if len(rows) != len(circuits) or any(len(row) != len(terms) for row in rows):
                raise ValueError(f"{method} returned the wrong number of rows or terms")
            if any(not math.isfinite(value) for row in rows for value in row):
                raise ValueError(f"{method} returned a nonfinite value")
            error = max(abs(rows[r][t] - value) for (r, t), value in references.items())
            if method != "mps" and error > 1e-10:
                raise ValueError(f"{method} disagrees with the unreduced statevector by {error}")
            if trial:
                samples.append(round(elapsed, 3))
    print(json.dumps(dict(workload=workload, method=method, input=args.input, qubits=width, terms=len(terms),
                          rows=args.rows, workers=args.workers, median_ms=median(samples),
                          trials_ms=samples, max_reference_error=error, **plan_stats)), flush=True)
    return rows


def benchmark(workload, args):
    values = {}
    for method in args.methods:
        # A fresh process ensures OpenMP and BLAS see the method's thread limit
        # before the Python extension initializes either runtime.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as process:
            values[method] = process.submit(time_method, workload, method, args).result()
    if "exact" not in values:
        return
    for method, rows in values.items():
        if method == "exact":
            continue
        error = max(abs(v - e) for row, ref in zip(rows, values["exact"]) for v, e in zip(row, ref))
        if method == "batch" and error > 1e-10:
            raise ValueError(f"batch disagrees with exact by {error}")
        print(json.dumps(dict(workload=workload, method=method, max_error_vs_exact=error)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", choices=("exact", "batch", "mps"), default=("exact", "batch"))
    parser.add_argument("--input", choices=("qasm", "circuits"), default="qasm")
    workloads = ("grid-p1", "grid-p2", "ring-p1")
    parser.add_argument("--workloads", nargs="+", choices=(*workloads, "mixed-12"), default=workloads)
    parser.add_argument("--grid-side", type=int, default=10)
    parser.add_argument("--ring-qubits", type=int, default=100)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-max-cluster-qubits", type=int,
                        help="Set the native batch cone limit and ordinary fallback clustering budget (default: backend policy).")
    args = parser.parse_args()
    if min(args.rows, args.workers, args.repeats) < 1 or args.grid_side < 2 or args.ring_qubits < 3:
        parser.error("Use positive row, worker and trial counts, a grid side >= 2 and a ring width >= 3.")
    for workload in args.workloads:
        benchmark(workload, args)


if __name__ == "__main__":
    main()
