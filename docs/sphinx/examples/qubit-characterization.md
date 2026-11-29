---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T1, Ramsey and echo on a simulated qubit

Run the three standard single-qubit characterization experiments on a qubit
that relaxes, is detuned and has a slowly drifting frequency. Then watch a Hahn
echo undo the drift that a Ramsey experiment cannot.

## The qubit

The noise model combines two layers that act during `delay` instructions:

- **Idle noise** (`set_idle_noise`) gives the qubit an energy-relaxation time
  T1, a coherence time T2 and a fixed detuning of its drive.
- **Correlated dephasing** (`set_correlated_ou`) adds a frequency that wanders
  as an Ornstein-Uhlenbeck process. Its correlation time here is 1 ms, far
  longer than any experiment below, so within one shot the frequency is
  almost constant, but it differs from shot to shot.

`set_correlated_ou` describes the process per gate time: `alpha` is the
correlation time in gate times, and the process is a phase per gate time. The
helper below converts a drift given as an rms frequency and a correlation time
into those parameters. Note that here `T2 = 100 µs > T1 = 80 µs`: Maestro's
default CPU statevector samples thermal relaxation channels directly, so it
preserves `T1 < T2 ≤ 2·T1` faithfully instead of clamping `T2` to `T1` (see
{ref}`py_noise_thermal`). By default `set_correlated_ou` also injects a tiny
phase kick after 1-qubit gates (`after_1q=True`, negligible here at 50 ns
versus 60 µs delays; pass `after_1q=False` to isolate pure idle drift).

```{code-cell} python
import math

import numpy as np

import maestro
from maestro.circuits import QuantumCircuit

T1, T2 = 80e-6, 100e-6  # seconds
DETUNING = 200e3  # Hz
DRIFT_RMS, DRIFT_CORRELATION = 10e3, 1e-3  # Hz, seconds
GATE_TIME = 50e-9


def ou_parameters(rms_hz, correlation_time, gate_time):
    """sigma and alpha for set_correlated_ou, from an rms frequency drift."""
    phase_rms = 2 * math.pi * rms_hz * gate_time  # stationary rms phase per gate time
    sigma = phase_rms * math.sqrt(2 / correlation_time)
    return sigma, correlation_time / gate_time


sigma, alpha = ou_parameters(DRIFT_RMS, DRIFT_CORRELATION, GATE_TIME)
qubit = maestro.NoiseModel()
qubit.set_idle_noise(qubit=0, t1=T1, t2=T2, detuning_hz=DETUNING)
qubit.set_correlated_ou(qubit=0, sigma=sigma, alpha=alpha, gate_time=GATE_TIME)
print(f"sigma = {sigma:.4f}, alpha = {alpha:.0f}")
```

## The experiments

Each experiment is a short circuit with a variable delay τ:

| Experiment | Circuit | Measures |
|------------|---------|----------|
| T1 | X, wait τ, measure | How fast \|1⟩ decays to \|0⟩ |
| Ramsey | H, wait τ, H, measure | Phase coherence, plus the detuning as fringes |
| Hahn echo | H, wait τ/2, X, wait τ/2, H, measure | Coherence with slow frequency noise refocused |

`full_noise_execute` samples each circuit under the model. Each noise realization
draws its own relaxation events and its own drift, and the shots of a
realization share them. A real experiment sees a fresh draw on every shot, so
`noise_realizations=shots` gives each shot its own realization.

```{code-cell} python
def t1_experiment(tau):
    qc = QuantumCircuit()
    qc.x(0)
    qc.delay(0, tau)
    return qc


def ramsey(tau):
    qc = QuantumCircuit()
    qc.h(0)
    qc.delay(0, tau)
    qc.h(0)
    return qc


def echo(tau):
    qc = QuantumCircuit()
    qc.h(0)
    qc.delay(0, tau / 2)
    qc.x(0)
    qc.delay(0, tau / 2)
    qc.h(0)
    return qc


def probability_of_zero(experiment, delays, model, shots=1000):
    p0 = []
    for seed, tau in enumerate(delays):
        qc = experiment(tau)
        qc.measure_all()
        counts = qc.full_noise_execute(model, shots=shots, noise_realizations=shots, seed=seed)["counts"]
        p0.append(counts.get("0", 0) / shots)
    return np.array(p0)


delays = np.linspace(0, 60e-6, 121)
p1_t1 = 1 - probability_of_zero(t1_experiment, delays, qubit)
p0_ramsey = probability_of_zero(ramsey, delays, qubit)
p0_echo = probability_of_zero(echo, delays, qubit)
```

## Fit the data

An excited qubit survives a wait τ with probability e^(−τ/T1). The echo's
signal 2P(0) − 1 decays almost as e^(−τ/T2), because the X pulse halfway
through reverses the phase that the detuning and the drift add, so the second
half cancels the first. Over `delays` up to 60 µs < T2, both signals stay well
above their asymptotes so a log-linear fit works cleanly (for longer delays or
fewer shots where `2P(0) - 1` can dip below zero, fit the exponential directly
with `scipy.optimize.curve_fit`):

```{code-cell} python
t1_fit = -1 / np.polyfit(delays, np.log(p1_t1), 1)[0]
t2_fit = -1 / np.polyfit(delays, np.log(2 * p0_echo - 1), 1)[0]
print(f"T1 fitted {t1_fit * 1e6:5.1f} us   (model {T1 * 1e6:.0f} us)")
print(f"T2 fitted {t2_fit * 1e6:5.1f} us   (model {T2 * 1e6:.0f} us, from the echo)")

t2_star = math.sqrt(2) / (2 * math.pi * DRIFT_RMS)
print(f"T2* from the drift: {t2_star * 1e6:.1f} us")
```

Ramsey has no echo, so the drift is not refocused. Averaged over shots, a
Gaussian spread of frequencies with rms δf turns the e^(−τ/T2) decay into

P(0) = ½ [1 + e^(−τ/T2) · e^(−(2πδf τ)²/2) · cos(2πΔτ)]

The second factor sets a much shorter dephasing time, T2* = √2 / (2πδf),
against the T2 the echo recovers.

```{code-cell} python
:tags: [hide-input]

import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"

micro = delays * 1e6
smooth = np.linspace(0, delays[-1], 1200)
envelope = np.exp(-smooth / T2) * np.exp(-((2 * math.pi * DRIFT_RMS * smooth) ** 2) / 2)
ramsey_model = 0.5 * (1 + envelope * np.cos(2 * math.pi * DETUNING * smooth))
echo_model = 0.5 * (1 + np.exp(-smooth / T2))


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel("Delay τ (µs)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE,
                                  gridspec_kw={"width_ratios": [1, 1.6]})

style(left, "T1", "P(1)")
left.plot(micro, p1_t1, color=BLUE, linestyle="none", marker="o", markersize=4, label="Simulated")
left.plot(smooth * 1e6, np.exp(-smooth / t1_fit), color=INK, linewidth=1.5,
          label=f"Fit, T1 = {t1_fit * 1e6:.0f} µs")
left.set_ylim(0, 1.05)
left.legend(frameon=False, loc="lower left", labelcolor=INK)

style(right, "Ramsey and Hahn echo", "P(0)")
right.plot(smooth * 1e6, ramsey_model, color=BLUE, linewidth=1, alpha=0.6)
right.plot(micro, p0_ramsey, color=BLUE, linestyle="none", marker="o", markersize=4, label="Ramsey")
right.plot(smooth * 1e6, echo_model, color=ORANGE, linewidth=1.5)
right.plot(micro, p0_echo, color=ORANGE, linestyle="none", marker="o", markersize=4,
           markeredgecolor=SURFACE, markeredgewidth=0.8, label="Echo")
right.annotate(r"Echo: $e^{-\tau/T_2}$", (micro[-1], echo_model[-1]), xytext=(-4, 14),
               textcoords="offset points", ha="right", color=INK)
right.annotate(f"Ramsey: T2* ≈ {t2_star * 1e6:.0f} µs", (40, 0.5), xytext=(0, -40),
               textcoords="offset points", ha="center", color=INK)
right.set_ylim(0, 1.05)
right.legend(frameon=False, loc="lower left", labelcolor=INK, ncols=2)
fig.tight_layout()
```

Lines are the formulas above with the model's parameters, and points are the
simulated experiments. The Ramsey fringes oscillate at the 200 kHz detuning and
wash out within about 40 µs, while the echo, with the same qubit and the same
drift, keeps more than half its contrast at 60 µs.

## Why the echo comes up short

The echo points sit slightly below e^(−τ/T2), and the fitted T2 is a little
under the model's. An echo cancels only the part of the drift that stays the
same through the sequence. With a 1 ms correlation time the frequency moves a
little during a 60 µs echo, and that part survives. Make the drift ten times
slower and the fit recovers T2:

```{code-cell} python
slow_sigma, slow_alpha = ou_parameters(DRIFT_RMS, 10e-3, GATE_TIME)
slow_drift = maestro.NoiseModel()
slow_drift.set_idle_noise(qubit=0, t1=T1, t2=T2, detuning_hz=DETUNING)
slow_drift.set_correlated_ou(qubit=0, sigma=slow_sigma, alpha=slow_alpha, gate_time=GATE_TIME)

p0_slow = probability_of_zero(echo, delays, slow_drift)
slow_fit = -1 / np.polyfit(delays, np.log(2 * p0_slow - 1), 1)[0]
print(f"echo T2 with a 1 ms drift:  {t2_fit * 1e6:5.1f} us")
print(f"echo T2 with a 10 ms drift: {slow_fit * 1e6:5.1f} us   (model {T2 * 1e6:.0f} us)")
```

Drift that changes during the sequence is what longer dynamical-decoupling
sequences, with several refocusing pulses, are designed to suppress.

## Next steps

- {ref}`py_noise_idle` covers idle noise during delays, and
  {ref}`py_noise_correlated` the Ornstein-Uhlenbeck and 1/f models, including
  several bands at once.
- {ref}`py_noise_combined` adds gate noise, readout error and crosstalk to the
  same model.
- {doc}`noise-modes` compares Maestro's fast analytical noise estimate with
  Monte Carlo sampling.
