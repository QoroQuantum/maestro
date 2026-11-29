---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# A Stim repetition code under amplitude damping

Take a repetition-code circuit from [Stim](https://github.com/quantumlib/Stim),
check that Maestro's samples match Stim's, then run it under amplitude
damping, a noise channel Stim cannot simulate. Compare the result with the
Pauli-twirled approximation that a Stim simulation would have to use.

```bash
pip install "qoro-maestro[sinter]" pymatching
```

## Same circuit, same answer

`stim.Circuit.generated` builds a distance-*d* repetition-code memory experiment
with *d* rounds of parity checks and circuit-level noise of strength *p*.
`MaestroCompiledSampler` samples its detection events, and PyMatching decodes
them using Stim's detector error model. The same decoding runs on Stim's own
samples:

```{code-cell} python
import math
import time

import numpy as np
import pymatching
import stim

import maestro
from maestro.sinter import MaestroCompiledSampler


def logical_error_rate(dem, detectors, observables):
    predictions = pymatching.Matching.from_detector_error_model(dem).decode_batch(detectors)
    return np.mean(np.any(predictions != observables, axis=1))


def repetition_code(distance, p=0.0):
    return stim.Circuit.generated(
        "repetition_code:memory", distance=distance, rounds=distance,
        after_clifford_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


shots = 20_000
distances = [3, 5, 7]
error_rates = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
rates = {"maestro": {}, "stim": {}}

start = time.perf_counter()
for d in distances:
    for p in error_rates:
        circuit = repetition_code(d, p)
        dem = circuit.detector_error_model(decompose_errors=True)
        detectors, flips = MaestroCompiledSampler(circuit, seed=1).sample_detection_events(shots=shots)
        rates["maestro"][d, p] = logical_error_rate(dem, detectors, flips)
        detectors, flips = circuit.compile_detector_sampler(seed=1).sample(shots, separate_observables=True)
        rates["stim"][d, p] = logical_error_rate(dem, detectors, flips)
print(f"{len(distances) * len(error_rates)} settings x 2 samplers x {shots:,} shots "
      f"in {time.perf_counter() - start:.1f} s\n")

print("   p   " + "".join(f"     d = {d} (Maestro / Stim)" for d in distances))
for p in error_rates:
    row = "".join(f"     {rates['maestro'][d, p]:.4f} / {rates['stim'][d, p]:.4f}  " for d in distances)
    print(f"{p:5.2f} {row}")
```

```{code-cell} python
:tags: [hide-input]

import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#00b894"]

fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for d, color in zip(distances, SERIES):
    stim_rates = [rates["stim"][d, p] for p in error_rates]
    maestro_rates = [rates["maestro"][d, p] for p in error_rates]
    ax.plot(error_rates, stim_rates, color=color, linewidth=2, label=f"d = {d}, Stim")
    ax.plot(error_rates, maestro_rates, color=color, linestyle="none", marker="o", markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"d = {d}, Maestro")
    ax.annotate(f"d = {d}", (error_rates[0], stim_rates[0]), xytext=(-8, 0),
                textcoords="offset points", ha="right", va="center", color=INK)

ax.set_yscale("log", nonpositive="mask")
ax.set_xlim(0.005, 0.125)
ax.set_title("Repetition code: logical error rate per experiment", loc="left", color=INK)
ax.set_xlabel("Physical error rate p", color=MUTED)
ax.set_ylabel("Logical error rate", color=MUTED)
ax.grid(axis="y", color=GRID, linewidth=1, which="major")
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, which="both")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(frameon=False, loc="lower right", labelcolor=INK, ncols=3, fontsize=8)
fig.tight_layout()
```

Lines are Stim and points are Maestro: the two agree within sampling error. For
a Clifford circuit with Pauli noise, Maestro does what Stim does, compiling
noisy-Clifford reference frames and sampling them natively. Below the threshold
crossing, near p = 0.08 for this noise model, a larger code gives a lower
logical error rate. Above it, a larger code is worse.

## Amplitude damping

Real qubits relax: |1⟩ decays to |0⟩, and |0⟩ stays put. This amplitude damping
is not a mixture of Pauli errors, so Stim cannot represent it. The standard way
around this is the *Pauli twirl*, the Pauli channel that matches it on average:

pₓ = p_y = γ/4,  p_z = (1 − γ/2 − √(1 − γ)) / 2

Maestro can apply the channel itself. Take the noiseless Stim circuit and give
Maestro a `NoiseModel` with decay probability γ after every gate on every qubit
(`set_all_t1`). Alongside, build the Stim twirl of the same model by inserting a
`PAULI_CHANNEL_1` after the same gates, `CX` and `X`. Its detector error model is
the decoder you would build if you trusted the twirl.

A memory experiment can store logical |0⟩, the generated circuit, or logical
|1⟩, by flipping every data qubit after the initial reset. The data qubits are
the even-numbered ones. Detectors compare each measurement with its noiseless
value, so they need no change.

```{code-cell} python
def with_noise_after(circuit, gates, probabilities):
    """Copy of circuit with PAULI_CHANNEL_1 after every listed gate, on its targets."""
    noisy = stim.Circuit()
    for instruction in circuit:
        if isinstance(instruction, stim.CircuitRepeatBlock):
            body = with_noise_after(instruction.body_copy(), gates, probabilities)
            noisy.append(stim.CircuitRepeatBlock(instruction.repeat_count, body))
            continue
        noisy.append(instruction)
        if instruction.name in gates:
            noisy.append("PAULI_CHANNEL_1", instruction.targets_copy(), probabilities)
    return noisy


def store(logical, distance):
    circuit = repetition_code(distance)
    if logical == 0:
        return circuit
    data = range(0, 2 * distance - 1, 2)
    return circuit[:1] + stim.Circuit(f"X {' '.join(map(str, data))}") + circuit[1:]


def twirl(gamma):
    return [gamma / 4, gamma / 4, (1 - gamma / 2 - math.sqrt(1 - gamma)) / 2]


statevector = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.Statevector)
d, shots = 5, 10_000
gammas = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14]
damping = {0: [], 1: []}
twirled = {0: [], 1: []}

for gamma in gammas:
    for logical in (0, 1):
        circuit = store(logical, d)
        stim_twirl = with_noise_after(circuit, {"CX", "X"}, twirl(gamma))
        dem = stim_twirl.detector_error_model(decompose_errors=True)

        detectors, flips = stim_twirl.compile_detector_sampler(seed=2).sample(shots, separate_observables=True)
        twirled[logical].append(logical_error_rate(dem, detectors, flips))

        noise = maestro.NoiseModel()
        noise.set_all_t1(circuit.num_qubits, gamma)
        sampler = MaestroCompiledSampler(circuit, noise_model=noise, config=statevector, seed=2)
        detectors, flips = sampler.sample_detection_events(shots=shots)
        damping[logical].append(logical_error_rate(dem, detectors, flips))

print("gamma   twirl |0>  twirl |1>   damping |0>  damping |1>")
for i, gamma in enumerate(gammas):
    print(f"{gamma:5.2f}   {twirled[0][i]:9.4f}  {twirled[1][i]:9.4f}   "
          f"{damping[0][i]:11.4f}  {damping[1][i]:11.4f}")
```

```{code-cell} python
:tags: [hide-input]

BLUE, ORANGE = "#2a78d6", "#eb6834"

fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for logical, color in [(0, BLUE), (1, ORANGE)]:
    ax.plot(gammas, damping[logical], color=color, linewidth=2, marker="o", markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=1.5,
            label=f"|{logical}⟩, amplitude damping (Maestro)")
    ax.plot(gammas, twirled[logical], color=color, linewidth=1.5, linestyle="--",
            label=f"|{logical}⟩, Pauli twirl (Stim)")
ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
ax.annotate("random guess", (0.085, 0.5), xytext=(0, 5), textcoords="offset points", color=MUTED)
ax.annotate("|1⟩, damping", (gammas[-1], damping[1][-1]), xytext=(-6, 8),
            textcoords="offset points", ha="right", color=INK)
ax.annotate("|0⟩, damping", (gammas[-1], damping[0][-1]), xytext=(-6, 8),
            textcoords="offset points", ha="right", color=INK)
ax.annotate("Pauli twirl, either state", (gammas[-1], twirled[1][-1]), xytext=(-6, 10),
            textcoords="offset points", ha="right", color=INK)

ax.set_title(f"Distance-{d} repetition code, decoded with the twirled prior", loc="left", color=INK)
ax.set_xlabel("Decay probability per gate γ", color=MUTED)
ax.set_ylabel("Logical error rate", color=MUTED)
ax.set_ylim(-0.02, 0.8)
ax.grid(axis="y", color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.92), labelcolor=INK, fontsize=8)
fig.tight_layout()
```

The twirl gives both logical states about the same error rate. Amplitude damping
splits them apart:

- **Logical |0⟩ never fails.** Every qubit stays in |0⟩ for the whole
  experiment, since a CX with its control in |0⟩ does nothing, and amplitude
  damping leaves |0⟩ alone.
- **Logical |1⟩ fails far more often than the twirl predicts.** Its data qubits
  sit in |1⟩, and after each gate they decay with probability γ, twice the
  twirl's bit-flip probability pₓ + p_y = γ/2. A decayed qubit also stays decayed,
  whereas two Pauli flips cancel. Over five rounds the decays pile up, and once
  most data qubits have decayed, the decoder concludes |0⟩: past γ ≈ 0.12 it
  does worse than a random guess.

Averaging over the two logical states hides this, and the average still differs
from the twirl. A decoder or threshold estimate built on the twirled model can
therefore be badly wrong for a qubit that mostly relaxes.

## Checking the simulation

Two checks support the comparison. Maestro running the twirled Pauli model on
the noiseless circuit should reproduce Stim's twirled circuit, which confirms
that the `NoiseModel` adds noise after exactly the same gates. And the
statevector, which samples one decay branch per shot, should agree with an MPS
and with an exact density-matrix simulation. These runs use a distance-3 code,
small enough for the density matrix:

```{code-cell} python
d, gamma, shots = 3, 0.10, 20_000
circuit = store(1, d)
stim_twirl = with_noise_after(circuit, {"CX", "X"}, twirl(gamma))
dem = stim_twirl.detector_error_model(decompose_errors=True)

pauli_model = maestro.NoiseModel()
for q in range(circuit.num_qubits):
    pauli_model.set_qubit_noise(q, *twirl(gamma))
twirl_runs = {
    "Stim, twirled circuit": stim_twirl.compile_detector_sampler(seed=3).sample(shots, separate_observables=True),
    "Maestro, twirled NoiseModel": MaestroCompiledSampler(circuit, noise_model=pauli_model, seed=3)
    .sample_detection_events(shots=shots),
}
for name, (detectors, flips) in twirl_runs.items():
    print(f"{name:32s} {logical_error_rate(dem, detectors, flips):.4f}")

damping_model = maestro.NoiseModel()
damping_model.set_all_t1(circuit.num_qubits, gamma)
for method in ["Statevector", "MatrixProductState", "DensityMatrix"]:
    config = maestro.SimulatorConfig(simulation_type=getattr(maestro.SimulationType, method))
    sampler = MaestroCompiledSampler(circuit, noise_model=damping_model, config=config, seed=3)
    detectors, flips = sampler.sample_detection_events(shots=shots)
    print(f"Amplitude damping, {method:18s} {logical_error_rate(dem, detectors, flips):.4f}")
```

Each rate has a standard error of about 0.003 at 20,000 shots, so the
difference between two independent runs has one of about 0.0045. The
differences within each group are sampling noise.

## Next steps

- {doc}`/user-guide/qec-sinter` covers the Maestro samplers, `sinter.collect`
  with a decoder, and how Stim circuits are translated.
- {ref}`py_noise_cptp` lists the channels beyond Pauli noise that a
  `NoiseModel` can apply, including generalized amplitude damping and Kraus
  channels.
- {doc}`/getting-started/deltakit` runs Deltakit error-correction circuits on
  Maestro.
