---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

(py_noise)=
# Noise models and channels

Add a noise model to a circuit, then estimate or sample under noise, from
zero-cost analytical damping to exact density-matrix and MPO channels. For error
correction with Stim and Sinter, see {doc}`qec-sinter`. For deep backend
scheduling and numerical guarantees, see {doc}`execution-model`.

```{code-cell} python
import math

import maestro
from maestro.circuits import QuantumCircuit

bell = QuantumCircuit()
bell.h(0)
bell.cx(0, 1)

noise = maestro.NoiseModel()
noise.set_all_depolarizing(num_qubits=2, p=0.05)

result = maestro.noisy_estimate(bell, ["ZZ", "XX", "YY"], noise)
print("noisy:", result["expectation_values"])
print("ideal:", result["ideal_expectation_values"])
```

`noisy_estimate` runs the circuit once without noise and damps each expectation
value analytically, so it costs nothing extra. The other functions trade speed
for more physical detail:

| Function | Cost | Noise mechanism | Use for |
|----------|------|-----------------|---------|
| `noisy_estimate` | One noiseless run | Analytical Pauli damping | Screening many circuits quickly |
| `noisy_estimate_montecarlo` | N noisy runs | Random Pauli errors after each gate | Noise that builds up with depth |
| `noisy_execute` | N noisy runs | Gate-by-gate Pauli errors, plus shot noise | Sampled counts under noise |
| `coherent_estimate` | N noisy runs | Systematic rotation errors (random sign per realization) | Calibration errors |
| `coherent_execute` | N noisy runs | Coherent errors, plus shot noise | Sampled counts under coherent errors |
| `full_noise_estimate` | N noisy runs | Every configured noise layer | Device-level expectation values |
| `full_noise_execute` | N noisy runs | Every configured noise layer, plus shot noise | Device-level sampling |
| `noisy_fidelity` | N inner products | Every noise layer | Fidelity to the ideal state |
| `qc.noisy_prob` | Channel-capable simulators | Ensemble channels or trajectories, first-order readout correction | Single-outcome probabilities |

N is the effective `noise_realizations`. Its default, `None`, selects one
realization for deterministic density-matrix/MPO evolution, and for Pauli-type
noise on the QCSim or current GPU Pauli propagator (see {ref}`py_noise_cptp`). Sampled noise
normally uses 64 realizations for execution and 100 for estimation/fidelity.
A positive count sets the number of shared realizations up to `shots`.
On the GPU Pauli propagator, identical deterministic exact-channel realizations
share one evaluation. The result still reports the scheduled count. All shots
sample the ensemble using the same stream as a single realization, so seeded
counts and rows can differ from previous versions. Sampled disturbances and
mid-circuit branching keep their separate batches.

When all the noise can be drawn as the circuit runs and a channel needs the
quantum state, every shot has its own trajectory. For example, with T1 damping
on a current GPU statevector or MPS plugin, 2,000 shots and
`noise_realizations=64` give `noise_realizations_requested=64` and
`noise_realizations=2000`. Depolarizing noise alone can still share 64 draws.
See {ref}`py_exec_channel_backends` for exceptions and seed handling.

Noisy estimates also
compute an ideal baseline. {doc}`/examples/noise-modes` compares the analytical
and Monte Carlo modes on one circuit.

(py_noise_model)=
## Building a noise model

`NoiseModel` holds error rates per qubit. By default, Pauli noise set with
`set_depolarizing`, `set_dephasing`, `set_bit_flip`, or `set_qubit_noise`
applies after **every** gate that touches the qubit. Here each of four flipped
qubits gets a different channel, and ⟨Z⟩ shows which ones the channel disturbs:

```{code-cell} python
nm = maestro.NoiseModel()
nm.set_depolarizing(qubit=0, p=0.01)  # X, Y and Z each with probability p/3
nm.set_dephasing(qubit=1, p=0.02)  # Z errors, which leave <Z> alone
nm.set_bit_flip(qubit=2, p=0.01)  # X errors
nm.set_qubit_noise(qubit=3, px=0.005, py=0.002, pz=0.01)  # any Pauli channel

flipped4 = QuantumCircuit()
for q in range(4):
    flipped4.x(q)
print(maestro.noisy_estimate(flipped4, ["ZIII", "IZII", "IIZI", "IIIZ"], nm)["expectation_values"])
```

`set_all_depolarizing(num_qubits, p)` sets the same depolarizing rate on every
qubit. Note that Maestro's `p` is the total Pauli error probability (`p/3` each
for X, Y, Z), which corresponds to `3λ/4` in Qiskit Aer's convention (see
{ref}`py_conventions_noise`).

### Separate 1-qubit and 2-qubit gate error rates

Real devices typically have much higher 2-qubit gate error rates than 1-qubit
rates. Maestro distinguishes three gate-specific depolarizing setters:

| Setter | Where it applies | Channel |
|--------|------------------|---------|
| `set_1q_gate_depolarizing(q, p)` / `set_all_1q_gate_depolarizing(n, p)` | After 1-qubit gates only | Single-qubit `DEPOLARIZE1(p)` |
| `set_2q_gate_depolarizing(q, p)` / `set_all_2q_gate_depolarizing(n, p)` | After 2-qubit gates touching `q` | Independent single-qubit `DEPOLARIZE1(p)` on each qubit of the gate |
| `set_2q_depolarizing(q1, q2, p)` | After 2-qubit gates on pair `(q1, q2)` | Correlated two-qubit `DEPOLARIZE2(p)` (`p/15` for each of the 15 non-identity Paulis) |

```{code-cell} python
hw = maestro.NoiseModel()
hw.set_all_1q_gate_depolarizing(num_qubits=2, p=1e-3)
hw.set_all_2q_gate_depolarizing(num_qubits=2, p=1e-2)  # independent 1Q channel per qubit
hw.set_t1_2q(qubit=0, gamma=2e-3)  # separate T1 decay probability after 2Q gates
print("1Q noise:", hw.has_1q_gate_noise(), "2Q noise:", hw.has_2q_gate_noise())
```

Use `set_2q_depolarizing(q1, q2, p)` when you want correlated two-qubit Pauli
errors matching Stim's `DEPOLARIZE2(p)` (see {ref}`py_noise_crosstalk`).

(py_circuit_noise)=
## Noise at a point in the circuit

A Pauli channel can also sit at a fixed point in the circuit, like a Stim noise
instruction. `probabilities` has `4**len(qubits)` entries; base-4 digit *k* of
an index selects I, X, Y or Z on `qubits[k]`.

```{code-cell} python
p = 0.01
channel = QuantumCircuit()
channel.h(0)
channel.cx(0, 1)
channel.pauli_channel([0], [1 - p, p / 3, p / 3, p / 3])  # DEPOLARIZE1(p)
channel.pauli_channel([0, 1], [1 - p] + [p / 15] * 15)  # DEPOLARIZE2(p)
channel.measure_all()

# Statevector and MPS draw one Pauli per noise realization.
counts = channel.full_noise_execute(maestro.NoiseModel(), shots=1000, noise_realizations=1000)["counts"]
print(counts)
```

To keep a gate out of a `NoiseModel`'s gate noise, pass `noiseless=True` to `h`,
`s`, `sdg`, `cx`, `cy`, `cz` or `swap`. That suits a basis change that belongs
to a measurement or reset, or the leading gates of a decomposed operation whose
noise should act once, after its last gate.

(py_noise_mc)=
## Gate-by-gate Monte Carlo

`noisy_estimate_montecarlo` injects random Pauli errors after each gate and
averages over many noisy runs, so noise accumulates with circuit depth.
`noisy_execute` does the same for sampled counts:

```{code-cell} python
mc = maestro.noisy_estimate_montecarlo(
    bell, ["ZZ", "XX"], noise, noise_realizations=200, noise_seed=42
)
print("Monte Carlo:", mc["expectation_values"])

measured = QuantumCircuit()
measured.h(0)
measured.cx(0, 1)
measured.measure_all()
print(maestro.noisy_execute(measured, noise, shots=1024, noise_realizations=64, noise_seed=42)["counts"])
```

In estimate functions, `noise_realizations` is the number of independent noise
samples averaged. In execute functions, it is the number of batches the shots
are split into (capped at `shots`); pass `noise_realizations=shots` for an
independent noise draw on every shot. On QCSim and CPU Qiskit Aer statevectors
and MPS, realizations run across worker threads within `max_simulators` and
`trajectory_max_memory_mb`, with per-realization streams so seeded results do
not depend on worker count (reported as `realization_workers`).

With `return_samples=True` and one realization per shot, `counts_policy="auto"`
automatically accelerates Clifford circuits with Pauli, readout and
phase-damping noise using native reference frames (`reference_frame_v1`), and
eligible `ExtendedStabilizer` circuits using batched Pauli frames
(`extended_frame_v1`). Non-Pauli channels, classical control, and `T2 > T1`
thermal relaxation use direct trajectories; see {ref}`py_reference_frame_sampler`
and {ref}`py_exec_checkpoints_cpp`.

(py_noise_coherent)=
## Coherent errors

Coherent noise models systematic over/under-rotations and phase bias that
accumulate coherently across a circuit instead of cancelling like a random walk.

:::{important}
**Random sign per realization:** `set_coherent_rotation(qubit, rx, ry, rz)`
applies `Rx(±rx), Ry(±ry), Rz(±rz)` after every gate on `qubit`, and
`set_coherent_depolarizing(qubit, p)` rotates by `ε = 2·arcsin(√p)` about a
body diagonal `(±1, ±1, ±1)/√3` (whose Pauli twirl is `DEPOLARIZE1(p)`). In
all coherent setters, each `±` sign is drawn **randomly once per qubit per noise
realization** and then held fixed throughout the circuit. That is why
`coherent_estimate` averages over `noise_realizations`. If you need a strictly
fixed-sign rotation (for example, always `+0.05 rad`), add an explicit rotation
gate or a deterministic `QuantumChannel.unitary_mixture([1.0], [U])`.
:::

```{code-cell} python
coherent = maestro.NoiseModel()
coherent.set_coherent_depolarizing(qubit=0, p=0.01)  # body-diagonal rotation, twirl = DEPOLARIZE1(p)
coherent.set_coherent_dephasing(qubit=1, p=0.01)  # Rz(±epsilon)
coherent.set_coherent_rotation(qubit=0, rx=0.01, ry=0.0, rz=0.05)  # explicit angles (radians)

print(maestro.coherent_estimate(bell, ["ZZ", "XX"], coherent, noise_realizations=100)["expectation_values"])
```

Each setter replaces only the component it names, so qubit 0 above carries both
the diagonal rotation and the explicit X/Y/Z angles.

(py_noise_thermal)=
## Thermal relaxation (T1 and T2)

Thermal relaxation models energy decay (T1) and dephasing (T2) from gate
durations:

```{code-cell} python
thermal = maestro.NoiseModel()
thermal.set_thermal_relaxation(qubit=0, gate_time_s=30e-9, t1_s=100e-6, t2_s=80e-6)  # 1-qubit gates
thermal.set_thermal_relaxation_2q(qubit=0, gate_time_s=300e-9, t1_s=100e-6, t2_s=80e-6)  # 2-qubit gates
print(thermal.has_thermal_relaxation())
```

T2 must satisfy `T2 ≤ 2·T1`:

- `DensityMatrix` and `MatrixProductOperator` apply the exact thermal channel.
- Channel-sampling pure-state backends (QCSim, Aer and current GPU `Statevector` and
  `MatrixProductState`, QCSim `PathIntegral`) sample it faithfully per shot,
  preserving `T1 < T2 ≤ 2·T1` (see {ref}`py_noise_sampled_channels`).
- Remaining pure-state methods (`Stabilizer`, `ExtendedStabilizer`,
  `TensorNetwork`, QuEST) use gates and resets only: exact for `T2 ≤ T1`,
  and clamped to `T2 = T1` with a `RuntimeWarning` for `T1 < T2 ≤ 2·T1`.

(py_noise_cptp)=
## Channels beyond Pauli noise

Channels that are not mixtures of Paulis — amplitude damping, generalized
amplitude damping, correlated phase flips, and arbitrary Kraus channels — run
exactly on `DensityMatrix` and `MatrixProductOperator`:

```{code-cell} python
exact = maestro.NoiseModel()
exact.set_phase_damping(qubit=0, gamma=0.05)
exact.set_generalized_amplitude_damping(qubit=1, gamma=0.02, excited_population=0.05)
exact.set_correlated_phase_flip(q1=0, q2=1, probability=0.01, correlation=0.8)

# Any channel given as Kraus operators with sum_k E_k^† E_k = I, here a bit flip.
p_flip = 0.01
exact.set_kraus_channel([0], [
    [[math.sqrt(1 - p_flip), 0], [0, math.sqrt(1 - p_flip)]],
    [[0, math.sqrt(p_flip)], [math.sqrt(p_flip), 0]],
])

flipped = QuantumCircuit()
flipped.x(0)
flipped.cx(0, 1)
for method in ["DensityMatrix", "MatrixProductOperator"]:
    config = maestro.SimulatorConfig(simulation_type=getattr(maestro.SimulationType, method), fixed_backend=True)
    print(method, flipped.full_noise_estimate(["ZI", "IZ"], exact, config=config)["expectation_values"])
```

`set_phase_damping_from_time(qubit, gate_time_s, t_phi_s)` sets phase damping
from a pure-dephasing time. Set `fixed_backend=True` when benchmarking DM or
MPO on Clifford circuits so Maestro does not auto-switch to a reference-frame
sampler.

The QCSim or current GPU `PauliPropagator` can also evaluate exact channels in the Heisenberg
picture without building a density matrix; see {ref}`py_exec_pauli_prop_noise`.

(py_noise_sampled_channels)=
### Sampled channels on pure-state backends

Channel-sampling pure-state backends (QCSim and Aer `Statevector` and
`MatrixProductState`, QCSim `PathIntegral`, and composite statevectors) sample
one Kraus branch per channel per shot as a quantum trajectory, averaging to the
exact channel. `set_t1` runs as true amplitude damping, thermal/idle relaxation
keeps `T1 < T2 ≤ 2·T1`, and arbitrary Kraus channels run without ancilla qubits:

```{code-cell} python
measured = QuantumCircuit()
measured.x(0)
measured.cx(0, 1)
measured.measure_all()
for method in ["Statevector", "MatrixProductState", "PathIntegral"]:
    config = maestro.SimulatorConfig(simulation_type=getattr(maestro.SimulationType, method), seed=7)
    result = measured.full_noise_execute(exact, config=config, shots=2000, noise_seed=11)
    print(method, result["noise_evaluation"], result["noise_realizations"], sorted(result["counts"].items()))
```

GPU statevectors and MPS also sample Kraus trajectories with a current
plugin. The simulator seed controls branch selection independently of readout.
Check `SamplesQuantumChannels()` on the simulator when using older plugins.

Other pure-state methods (`Stabilizer`, `ExtendedStabilizer`, `TensorNetwork`,
QuEST) only draw state-independent channels, approximate `set_t1` by a
reset with probability `gamma` and `T2 > T1` by `T2 = T1`, and raise
`ValueError` for generalized amplitude damping, correlated phase flips and
general Kraus channels.

On QCSim, Aer and current GPU statevectors, the default `terminal_channel_policy="auto"`
analytically averages eligible final channel layers for Pauli estimates and
samples terminal counts from one prepared state; pass
`SimulatorConfig(terminal_channel_policy="trajectories")` to draw every terminal
branch explicitly. For backend-by-backend trajectory details, chain-order
scheduling, and numerical tolerances, see {ref}`py_exec_channel_backends`.

(py_noise_channel_instructions)=
### Channels as circuit instructions

`maestro.QuantumChannel` defines a reusable one- or two-qubit CPTP map, and
`QuantumCircuit.channel(qubits, ch)` places it anywhere in a circuit. Build each
distinct channel once (the circuit shares the object), and compose channels with
`then` to mirror hardware calibration (e.g., two-qubit depolarizing followed by
single-qubit relaxation on each qubit):

```{code-cell} python
Channel = maestro.QuantumChannel
relaxation = Channel.thermal_relaxation(duration=300e-9, t1=100e-6, t2=120e-6)
gate_error = Channel.depolarizing(0.01, num_qubits=2).then(relaxation, [0]).then(relaxation, [1])

noisy_bell = QuantumCircuit()
noisy_bell.h(0)
noisy_bell.channel([0], Channel.amplitude_damping(0.02))
noisy_bell.cx(0, 1)
noisy_bell.channel([0, 1], gate_error)
noisy_bell.measure_all()

print([part["kind"] for part in gate_error.factors])
for method in ["DensityMatrix", "Statevector"]:
    config = maestro.SimulatorConfig(simulation_type=getattr(maestro.SimulationType, method), seed=3)
    print(method, sorted(noisy_bell.execute(config=config, shots=2000)["counts"].items()))
```

Mixed-state methods apply each instruction exactly, and channel-sampling
pure-state backends draw a branch per shot in plain `execute` as well as in
noise functions. Other factories include `pauli`, `unitary_mixture`,
`phase_damping`, `generalized_amplitude_damping`, `from_kraus`, and `on_qubit`.
For two-qubit matrices, `qubits[0]` is the least significant bit of the 4×4
index (`B ⊗ A` for `A` on `qubits[0]` and `B` on `qubits[1]`; see
{ref}`py_conventions_ordering`).

`maestro.get_probabilities(circuit, config)` returns the exact mixed-state
distribution on DM/MPO or the sampled branch distribution on pure-state
backends; `get_statevector` raises on mixed-state methods.

(py_noise_crosstalk)=
## Spectator-Z crosstalk and two-qubit depolarizing errors

```{code-cell} python
pairwise = maestro.NoiseModel()
pairwise.set_crosstalk(q1=0, q2=1, strength=0.005)  # spectator Rz(0.005 rad) on neighbor
pairwise.set_2q_depolarizing(q1=0, q2=1, p=1.8e-3)  # correlated DEPOLARIZE2 after 2Q gates on (0, 1)
print(pairwise.has_crosstalk(), pairwise.has_any_2q_depolarizing())
```

`set_crosstalk(q1, q2, strength)` models **spectator-Z crosstalk**: whenever a
noisy gate acts on `q1`, Maestro applies a single-qubit `Rz(strength)` rotation
(in radians) to `q2`, and vice versa. It is a local spectator phase kick, not a
two-qubit entangling ZZ interaction. A neighbor that the circuit never touches
stays in `|0⟩`, where `Rz` is only a global phase; Maestro simulates only the
circuit's active qubits and pads count keys with zeros up to the highest
spectator.

(py_noise_readout)=
## Readout error

Readout error flips the classical result when a measurement writes its bit.
Rates follow the measured qubit, and later classical conditions see the noisy
result:

```{code-cell} python
readout = maestro.NoiseModel()
readout.set_readout_error(qubit=0, p_meas1_prep0=0.003, p_meas0_prep1=0.06)  # asymmetric
readout.set_readout_error(qubit=1, p_meas1_prep0=0.003, p_meas0_prep1=0.06)

ones = QuantumCircuit()
ones.x(0)
ones.x(1)
ones.measure_all()
print(maestro.noisy_execute(ones, readout, shots=2000, noise_seed=7)["counts"])

# Probability of reading "11" once readout error is included, from the path integral
print(bell.noisy_prob("11", readout)["probability"])  # 0.5 * (1 - 0.06)**2
```

`set_all_readout_error(num_qubits, p_error)` sets a symmetric rate on every
qubit. `noisy_prob` expands to first order in the readout error rates (outcomes
two flips away do not contribute). For circuit channels or gate noise,
`noisy_prob` averages trajectories on pure-state simulators or reads the
ensemble directly on DM, MPO and `PauliPropagator` (with no `config`, it uses
QCSim `PathIntegral`):

```{code-cell} python
decay = QuantumCircuit()
decay.x(0)
decay.channel([0], maestro.QuantumChannel.amplitude_damping(0.36))
result = decay.noisy_prob("1", maestro.NoiseModel(), noise_realizations=1000, seed=7)
print(result["probability"], result["std_error"])

config = maestro.SimulatorConfig(simulation_type=maestro.SimulationType.DensityMatrix)
exact_prob = decay.noisy_prob("1", maestro.NoiseModel(), config=config)
print(exact_prob["probability"], exact_prob["realizations_evaluated"])  # 0.64, 1
```

`noisy_prob` accepts `mode` (`"combined"`, `"pauli"`, or `"coherent"`) and
`evaluation` (`"auto"`, `"exact"`, or `"trajectories"`). Place any idle `delay`
before the measurement of its qubit. For noiseless coherent amplitudes, use
`qc.prob` or `maestro.state_probability` ({ref}`py_statevectors_probs`).

### Seeding noisy runs

`noise_seed` (also accepted as `seed`, including by
`PrefixCheckpointedSimulator.execute_suffix`) is an unsigned 32-bit integer. It
seeds noise injection and, unless `SimulatorConfig.seed` is set, measurement and
readout randomness as well. An explicit `config.seed` takes precedence for
simulator randomness. Each noise realization derives its own simulator seed, so
seeded runs reproduce without repeating readout draws across batches.

(py_noise_correlated)=
## Time-correlated dephasing

Real hardware has non-Markovian phase drift from background fluctuators.
Maestro models it as an Ornstein-Uhlenbeck (OU) process,
`dX = -θ·X·dt + σ·dW`, discretized as an AR(1) phase error `Rz(X)` after each
gate:

| Parameter | Meaning | Units |
|-----------|---------|-------|
| `sigma` | OU diffusion coefficient `σ` | `rad / √s` |
| `alpha` | Correlation time in gate-time units (`τ_c / gate_time`), setting `θ = 1 / (α · gate_time)` | Dimensionless |
| `gate_time` | Gate duration used to convert `alpha` to seconds | Seconds |
| `stationary_init` | Sample step 0 from the stationary distribution `Var(X) = σ² / (2θ)` | `bool` (default `True`) |
| `after_1q`, `after_2q` | Inject after 1-qubit / 2-qubit gates | `bool` (default `True`) |

To convert a physical rms frequency drift `δf` (in Hz) and correlation time
`τ_c` (in seconds) into `(sigma, alpha)`, use `phase_rms = 2π · δf · gate_time`,
`sigma = phase_rms · √(2 / τ_c)`, and `alpha = τ_c / gate_time`. See
{doc}`/examples/qubit-characterization` for a full Ramsey and Hahn echo example.

```{code-cell} python
drift = maestro.NoiseModel()
drift.set_correlated_ou(qubit=0, sigma=15.0, alpha=0.5, gate_time=100e-9, stationary_init=True)
drift.set_all_correlated_ou(num_qubits=5, sigma=15.0, alpha=0.5, gate_time=100e-9)
print(drift.has_correlated())
```

(py_noise_multiband)=
### Several bands and 1/f noise

Superpose independent OU bands on a qubit to reproduce a 1/f spectrum over
several decades of frequency:

```{code-cell} python
spectrum = maestro.NoiseModel()
spectrum.set_correlated_ou_band(qubit=0, sigma=10.0, alpha=0.1, gate_time=100e-9)
spectrum.set_correlated_ou_band(qubit=0, sigma=5.0, alpha=1.0, gate_time=100e-9)
spectrum.set_multi_correlated_ou(qubit=1, bands=[(10.0, 0.1), (5.0, 1.0)], gate_time=100e-9)
spectrum.set_1_over_f_noise(
    qubit=2, total_power=1e-3, f_min=1e3, f_max=1e7, num_bands=6,
    gate_time=100e-9, stationary_init=True,
)
print(spectrum.has_correlated())
```

(py_noise_idle)=
## Idle noise during delays

`set_idle_noise` configures relaxation, dephasing and coherent detuning that act
during `qc.delay(qubit, duration)`. Active OU processes also evolve through the
delay:

```{code-cell} python
idle = maestro.NoiseModel()
idle.set_idle_noise(
    qubit=0,
    t1=100e-6,  # seconds
    t2=80e-6,  # at most 2 * t1
    excited_population=0.01,
    detuning_hz=5e3,
)

ramsey = QuantumCircuit()
ramsey.h(0)
ramsey.delay(0, 20e-6)
ramsey.h(0)
ramsey.measure_all()
print(ramsey.full_noise_execute(idle, shots=1024, seed=3)["counts"])
```

(py_noise_combined)=
## Every layer together

`full_noise_execute`, `full_noise_estimate` and `noisy_fidelity` apply every
configured layer in physical order. After each gate, configured channels act in
order: correlated dephasing, coherent rotations, spectator-Z crosstalk on
neighbor qubits, relaxation and damping (T1, thermal relaxation and phase
damping) on each gate qubit, single-qubit Pauli noise, exact Kraus/CPTP
channels, and two-qubit depolarizing on two-qubit gates; `noisy_execute` and
`noisy_estimate_montecarlo` apply the incoherent subset in the same order:

```{code-cell} python
device = maestro.NoiseModel()
device.set_all_correlated_ou(num_qubits=2, sigma=15.0, alpha=0.5, gate_time=100e-9)
device.set_all_coherent_depolarizing(num_qubits=2, p=0.002)
device.set_all_readout_error(num_qubits=2, p_error=0.01)

print("counts:", measured.full_noise_execute(device, shots=1024, noise_realizations=64, seed=5)["counts"])
print("values:", bell.full_noise_estimate(["ZZ", "XX"], device, noise_realizations=100, seed=5)["expectation_values"])
fid = bell.noisy_fidelity(device, noise_realizations=100, seed=5)
print(f"fidelity: {fid['fidelity']:.4f} +/- {fid['std_error']:.4f}")
```

## Error correction with Stim and Sinter

To sample Stim circuits through Maestro, including from `sinter collect` with a
decoder, see {doc}`qec-sinter`. To run Deltakit circuits, see
{doc}`/getting-started/deltakit`.
