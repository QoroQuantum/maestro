"""Measure GPU integration costs on an installed or staged Release build.

Run the same script and GPU plugin against both builds, for example
    python tests/gpu_integration_performance.py --case dense --case collapse
    python tests/gpu_integration_performance.py --case noise --shots 2000

Results are JSON lines. Timings include planning and the final readback.
Use --repeat 1 for a quick check and larger samples for performance comparisons.
"""
import argparse
import json
import random
import statistics
import time

import maestro as m
from maestro.circuits import QuantumCircuit


SV = m.SimulationType.Statevector
MPS = m.SimulationType.MatrixProductState
MPO = m.SimulationType.MatrixProductOperator
DM = m.SimulationType.DensityMatrix
PP = m.SimulationType.PauliPropagator


def config(method, **kwargs):
    return m.SimulatorConfig(simulator_type=m.SimulatorType.Gpu, simulation_type=method,
                             fixed_backend=True, seed=182, **kwargs)


def layers(width, depth, shuffle=False):
    rng = random.Random(33)
    circuit = QuantumCircuit()
    for layer in range(depth):
        for q in range(width):
            circuit.ry(q, rng.uniform(.1, 2.4))
            circuit.rz(q, rng.uniform(-2.2, 2.2))
        order = list(range(width))
        if shuffle:
            rng.shuffle(order)
        for q in range(layer % 2, width - 1, 2):
            circuit.cx(order[q], order[q + 1])
    circuit.measure_all()
    return circuit


def measure(args, case, width, cfg, circuit, shots, model=None, realizations=None, **details):
    def run(count):
        if model is None:
            return circuit.execute(config=cfg, shots=count)
        return circuit.noisy_execute(model, config=cfg, shots=count, noise_realizations=realizations, noise_seed=9)

    run(min(shots, 8))
    times = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        result = run(shots)
        times.append((time.perf_counter() - start) * 1000)
        if sum(result["counts"].values()) != shots or result["method"] != cfg.simulation_type or result["simulator"] != cfg.simulator_type:
            raise RuntimeError("Unexpected shot count or simulator")
    print(json.dumps(dict(case=case, qubits=width, method=cfg.simulation_type.name, shots=shots,
                          requested=realizations, effective=result.get("noise_realizations"),
                          evaluation=result.get("noise_evaluation"), median_ms=statistics.median(times),
                          times_ms=times, p_zero=sum(n for bits, n in result["counts"].items() if "1" not in bits) / shots, **details)), flush=True)


def dense(args):
    for method, width, precision, shuffle in (
        (SV, 22, "double", False), (SV, 24, "double", False), (SV, 26, "double", False),
        (SV, 25, "double", True), (SV, 26, "single", False), (DM, 12, "double", False),
    ):
        circuit = layers(width, 6, shuffle)
        for tile in ([None, 0, -1] if hasattr(m.SimulatorConfig(), "gpu_tile_qubits") else [None]):
            options = {} if tile is None else dict(gpu_tile_qubits=tile)
            cfg = config(method, precision=precision, **options)
            measure(args, "dense", width, cfg, circuit, args.shots or 128, precision=precision,
                    tile=tile, shuffled=shuffle)


def noise(args):
    for method, width, shots in ((SV, 6, 2000), (SV, 12, 1000), (MPS, 6, 2000)):
        model = m.NoiseModel()
        model.set_all_t1(width, .016)
        measure(args, "T1", width, config(method), layers(width, 2), args.shots or shots, model, 64)
    model = m.NoiseModel()
    model.set_all_depolarizing(6, .015)
    for method in (SV, MPS, PP):
        measure(args, "depolarizing", 6, config(method), layers(6, 2), args.shots or 256, model)
    measure(args, "depolarizing", 6, config(PP), layers(6, 2), args.shots or 256, model, 64)


def trajectories(args):
    # Compare equal numbers of trajectories. Older builds still implement
    # T1 as a sampled reset, so also check the separate accuracy case.
    for method in (SV, MPS):
        shots = args.shots or 128
        model = m.NoiseModel()
        model.set_all_t1(6, .016)
        measure(args, "independent_T1", 6, config(method), layers(6, 2), shots, model, shots)


def routing(args):
    for width in (6, 8):
        for shuffled in (False, True):
            circuit = layers(width, 5, shuffled)
            for fused in (False, True):
                measure(args, "routing", width, config(MPS, gate_fusion=fused), circuit,
                        args.shots or 256, fused=fused, shuffled=shuffled)


def accuracy(args):
    # With damping gamma after each H, P(1) = (1-gamma) * (1-sqrt(1-gamma)) / 2.
    circuit = QuantumCircuit()
    circuit.h(0)
    circuit.h(0)
    circuit.measure_all()
    model = m.NoiseModel()
    model.set_t1(0, .5)
    shots = args.shots or 2048
    for method in (SV, MPS, DM):
        measure(args, "damping_accuracy", 1, config(method, precision="double"), circuit, shots,
                model, 1 if method == DM else shots, expected_p_zero=1 - .25 * (1 - .5 ** .5))


def collapse(args):
    for method in (SV, MPS, DM, MPO):
        for order in ("auto", "written"):
            for final in (1, 2, 5, 6):
                circuit = QuantumCircuit()
                for q in range(6):
                    circuit.ry(q, 1.3 + .06 * q)
                for q in range(5):
                    circuit.cx(q, q + 1)
                circuit.measure([(0, 0)])
                circuit.ry(0, .48)
                circuit.cx(0, 5)
                circuit.measure([(q, 1 + q) for q in range(final)])
                measure(args, "collapse", 6, config(method, measurement_order=order), circuit,
                        args.shots or 300, final=final, order=order)


if __name__ == "__main__":
    cases = {fn.__name__: fn for fn in (dense, noise, trajectories, routing, accuracy, collapse)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=cases)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--shots", type=int)
    args = parser.parse_args()
    if args.repeat < 1 or (args.shots is not None and args.shots < 1):
        parser.error("shots and repeat must be positive")
    if not m.is_gpu_available():
        parser.error("GPU plugin and device required")
    print(json.dumps(dict(build=m.build_info() if hasattr(m, "build_info") else m.__file__)), flush=True)
    for name in args.case or cases:
        cases[name](args)
