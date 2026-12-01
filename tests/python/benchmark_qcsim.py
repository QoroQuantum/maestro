"""Compare installed Maestro builds by running the same command in each environment.

    python tests/python/benchmark_qcsim.py > candidate.jsonl
    python tests/python/benchmark_qcsim.py --workloads statevector mps-sparse-wide --repeats 7
    python tests/python/benchmark_qcsim.py --workloads extended-stabilizer-4q extended-stabilizer-10q mps-sparse-few-shots --repeats 15
    python tests/python/benchmark_qcsim.py --mps-sites 3 30 58 --qubits 60 --shots 1 20 200 500 --repeats 21

One warm-up precedes the measured trials. Each workload runs in a fresh process
with four OpenMP workers (one for tensor sampling) and one OpenBLAS worker.
"""

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
from time import perf_counter


# name: (Maestro method, register width)
WORKLOADS = {
    "statevector": ("Statevector", 22),
    "density-matrix": ("DensityMatrix", 11),
    "mps": ("MatrixProductState", 16),
    "mpo": ("MatrixProductOperator", 10),
    "mps-sparse": ("MatrixProductState", 16),
    "mps-sparse-wide": ("MatrixProductState", 96),
    "mps-sparse-few-shots": ("MatrixProductState", 60),
    "stabilizer": ("Stabilizer", 2048),
    "stabilizer-measure": ("Stabilizer", 2048),
    "extended-stabilizer": ("ExtendedStabilizer", 1024),
    "extended-stabilizer-4q": ("ExtendedStabilizer", 4),
    "extended-stabilizer-10q": ("ExtendedStabilizer", 10),
    "pauli-propagator": ("PauliPropagator", 128),
    "path-integral": ("PathIntegral", 18),
}


def time_trials(measure, action, check, *, before=None, **parameters):
    times = []
    digest = hashlib.sha256()
    for i in range(measure["repeats"] + 1):
        if before:
            before()
        start = perf_counter()
        result = action()
        elapsed = (perf_counter() - start) * 1000
        # Extract and validate the result outside the timed interval.
        verified = check(result)
        digest.update(json.dumps(verified, separators=(",", ":"), allow_nan=False).encode() + b"\n")
        if i:
            times.append(elapsed)
    print(json.dumps({
        **measure, **parameters, "median_ms": round(statistics.median(times), 6),
        "runs_ms": [round(t, 6) for t in times], "result_digest": digest.hexdigest()[:16],
    }), flush=True)


def dense(maestro, sim, measure):
    width = measure["qubits"]
    mixed = measure["method"] == "DensityMatrix"
    channel = maestro.QuantumChannel.amplitude_damping(.007) if mixed else None

    def evolve():
        for layer in range(4):
            for q in range(width):
                sim.ApplyRy(q, .37 + .14 * (q % 5))
                sim.ApplyRz(q, .53 + .11 * layer)
            for q in range(layer % 2, width - 1, 2):
                sim.ApplyCX(q, q + 1)
            if mixed:
                sim.ApplyQuantumChannel([layer + 2], channel)
        sim.Flush()

    # Scalar reference probabilities at basis states spanning the register.
    reference = (
        (0.00217470103364, 8.57299453091e-5, 0.000113862080401, 0.000314226074605, 5.61386262233e-5, 6.85094817890e-5)
        if mixed else
        (4.53395776606e-6, 1.70362360021e-7, 2.09074672523e-7, 6.64305066668e-7, 9.65221746399e-8, 1.02142722044e-10)
    )

    def check(_):
        values = [sim.Probability(row) for row in (0, 1, 3, 7, 15, (1 << width) - 1)]
        if not all(math.isclose(p, ref, rel_tol=1e-8, abs_tol=1e-15) for p, ref in zip(values, reference)):
            raise ValueError(f"Incorrect dense probabilities: {values}")
        return [round(p, 14) for p in values]

    time_trials(measure, evolve, check, before=sim.Reset, layers=4, entry="evolution")


def tensor(maestro, sim, measure, sites=None, shot_counts=None):
    width = measure["qubits"]
    depth = 3 if measure["method"] == "MatrixProductOperator" else 4
    sparse = "sparse" in measure["workload"]
    selected = sites
    if selected is None:
        selected = [width - 1, width - 3] if sparse else list(reversed(range(width)))
    repeat_reads = sites is not None or measure["workload"] == "mps-sparse-few-shots"
    if shot_counts is None:
        shot_counts = [200] if repeat_reads else [8192 if sparse else 2048]
    circuit = maestro.circuits.QuantumCircuit()
    for layer in range(depth):
        for q in range(width):
            ry, rz = .27 * (q + 1) + .117 * layer, .31 + .07 * q
            sim.ApplyRy(q, ry)
            sim.ApplyRz(q, rz)
            circuit.ry(q, ry)
            circuit.rz(q, rz)
        for q in range(layer % 2, width - 1, 2):
            sim.ApplyCX(q, q + 1)
            circuit.cx(q, q + 1)
    sim.Flush()
    circuit.measure([(q, bit) for bit, q in enumerate(selected)])
    config = maestro.SimulatorConfig(
        simulator_type=maestro.SimulatorType.QCSim, simulation_type=getattr(maestro.SimulationType, measure["method"]),
        fixed_backend=True, max_simulators=1, seed=771,
    )

    def pack(key):
        # Circuit count strings list classical bit zero first and can include unused trailing bits.
        if isinstance(key, str):
            return int(key[::-1], 2)
        if isinstance(key, tuple):
            return sum(int(bit) << i for i, bit in enumerate(key))
        return key

    def check(counts):
        if sum(counts.values()) != shots or any(n <= 0 for n in counts.values()):
            raise ValueError("Incorrect shot total or nonpositive count")
        packed = sorted((pack(k), n) for k, n in counts.items())
        if any(not 0 <= k < (1 << len(selected)) for k, _ in packed):
            raise ValueError("Outcome exceeds the requested subset width")
        return packed

    if repeat_reads:
        sim.SaveState()
    read_counts = sim.SampleCounts if len(selected) <= 64 else sim.SampleCountsMany
    for shots in shot_counts:
        params = dict(layers=depth, shots=shots, measured=selected)

        def read():
            return read_counts(selected, shots)

        if repeat_reads:
            def prepare_second_read():
                sim.RestoreState()
                read()

            time_trials(measure, read, check, before=sim.RestoreState, entry="first-direct-counts", **params)
            time_trials(measure, read, check, before=prepare_second_read, entry="second-direct-counts", **params)
        time_trials(measure, read, check, before=None if repeat_reads else lambda: sim.set_seed(771),
                    entry="direct-counts", **params)
        time_trials(measure, lambda: maestro.simple_execute(circuit, config=config, shots=shots)["counts"],
                    check, entry="circuit-counts", **params)


def stabilizer_measure(sim, measure):
    # Twelve independent GHZ states interleaved across the register. Measuring
    # one end of each group leaves all its other qubits in the same basis state.
    width, groups = measure["qubits"], 12
    for q in range(groups):
        sim.ApplyH(q)
    for q in range(groups, width):
        sim.ApplyCX(q % groups, q)
    sim.SaveState()

    ends = list(range(width - groups, width))
    roots = [q % groups for q in ends]
    selected = ends + roots
    # A third site in each group is deliberately absent from the measurement.
    witnesses = ["I" * (groups + q) + "Z" for q in roots]
    if sim.expectation_values(witnesses) != [0.] * groups:
        raise ValueError("Expected equiprobable GHZ outcomes before measurement")

    def restore_and_measure():
        sim.RestoreState()
        return sim.MeasureMany(selected)

    def check(bits):
        if len(bits) != len(selected) or bits[:groups] != bits[groups:]:
            raise ValueError("Measured GHZ ends disagree")
        if sim.expectation_values(witnesses) != [(-1. if bit else 1.) for bit in bits[:groups]]:
            raise ValueError("Measurement did not collapse the unmeasured GHZ sites")
        return bits

    time_trials(measure, restore_and_measure, check, entry="restore-and-measure", measured=selected)


def other(sim, measure):
    width = measure["qubits"]
    method = measure["method"]
    if method == "PathIntegral":
        def propagate():
            sim.Reset()
            for q in range(width):
                sim.ApplyH(q)
            for q in range(width):
                sim.ApplyCX(q, (q + 1) % width)
                sim.ApplyT(q)
            return [sim.Probability(i) for i in (0, 1, 123, (1 << width) - 1)]

        def uniform(values):
            if not all(math.isclose(p, 2.0 ** -width, rel_tol=1e-10) for p in values):
                raise ValueError(f"Path-integral probabilities are not uniform: {values}")
            return [round(p, 13) for p in values]

        time_trials(measure, propagate, uniform, entry="propagation-and-read")
        return

    if method == "ExtendedStabilizer":
        sim.ApplyRy(0, .73)
        for q in range(1, width, 2):
            sim.ApplyH(q)
            sim.ApplyCX(q, q - 1)
        sim.SaveState()

        def bell_pairs(bits):
            if len(bits) != width or any(bits[q] != bits[q + 1] for q in range(2, width, 2)):
                raise ValueError("Non-collapsing measurement lost a Bell-pair correlation")
            return bits

        if width <= 10:
            # Time groups of short calls so timer resolution does not hide the crossover.
            calls = 256
            time_trials(measure, lambda: [sim.MeasureNoCollapseMany() for _ in range(calls)],
                        lambda rows: [bell_pairs(bits) for bits in rows], entry="wide-readout", calls=calls)
            time_trials(measure, lambda: [sim.MeasureNoCollapse() for _ in range(calls)],
                        lambda rows: [bell_pairs([bool(word & (1 << q)) for q in range(width)]) for word in rows],
                        entry="packed-readout", calls=calls)
        else:
            time_trials(measure, sim.MeasureNoCollapseMany, bell_pairs, entry="measure-no-collapse")
        return

    if method == "Stabilizer":
        for q in range(width):
            sim.ApplyH(q)
        rng = random.Random(25)
        words = ["".join(rng.choice("XI") for _ in range(width)) for _ in range(32)]
        expected = [1.] * len(words)
    else:
        sim.Configure("pauli_propagator_workers", "4")
        for layer in range(12):
            for q in range(width):
                sim.ApplyS(q)
                sim.ApplyCX(q, (q + 1 + layer) % width)
        words = ["I" * (i % width) + "ZIXY"[i // width] for i in range(4 * width)]
        expected = [1. if word[-1] in "IZ" else 0. for word in words]
    sim.Flush()

    def expectations(values):
        if values != expected:
            raise ValueError(f"Incorrect {method} expectation values")
        return values

    time_trials(measure, lambda: sim.expectation_values(words), expectations, entry="expectations", observables=len(words))


def run(name, repeats, method, width, sites=None, shot_counts=None):
    is_tensor = method in ("MatrixProductState", "MatrixProductOperator")
    threads = 1 if is_tensor else 4
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import maestro  # The native runtimes read their settings when first loaded.

    measure = dict(workload=name, method=method, qubits=width, build=maestro.build_info(),
                   omp_threads=threads, openblas_threads=1, repeats=repeats)
    owner = maestro.Maestro()
    handle = owner.create_simulator(maestro.SimulatorType.QCSim, getattr(maestro.SimulationType, method))
    try:
        sim = owner.get_simulator(handle)
        sim.AllocateQubits(width)
        sim.Initialize()
        sim.set_seed(1031)
        sim.SetMultithreading(not is_tensor)
        if is_tensor:
            tensor(maestro, sim, measure, sites, shot_counts)
        elif method in ("Statevector", "DensityMatrix"):
            dense(maestro, sim, measure)
        elif name == "stabilizer-measure":
            stabilizer_measure(sim, measure)
        else:
            other(sim, measure)
    finally:
        owner.destroy_simulator(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    cases.add_argument("--mps-sites", type=int, nargs="+", help="Benchmark first, second, repeated and circuit reads of these sites")
    parser.add_argument("--qubits", type=int, help="Register width for --mps-sites (default: 60)")
    parser.add_argument("--shots", type=int, nargs="+", help="Shot counts for --mps-sites (default: 200)")
    parser.add_argument("--repeats", type=int, default=5, help="Measured trials after one warm-up (default: 5)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.mps_sites is not None:
        width = 60 if args.qubits is None else args.qubits
        if min(args.mps_sites) < 0 or max(args.mps_sites) >= width:
            parser.error("every measured site must be inside the register")
        if args.shots and min(args.shots) < 1:
            parser.error("--shots must contain positive integers")
        run("mps-subset", args.repeats, "MatrixProductState", width, args.mps_sites, args.shots)
    elif args.qubits is not None or args.shots is not None:
        parser.error("--qubits and --shots require --mps-sites")
    elif len(args.workloads) == 1:
        run(args.workloads[0], args.repeats, *WORKLOADS[args.workloads[0]])
    else:
        for name in args.workloads:
            subprocess.run([sys.executable, __file__, "--workloads", name, "--repeats", str(args.repeats)], check=True)
