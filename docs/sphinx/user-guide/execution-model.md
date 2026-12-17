(py_execution_model)=
# Execution model and internals

Detailed scheduling, trajectory, truncation, and backend guarantees behind
{doc}`sampling-and-shots` and {doc}`noise-and-qec`. Day-to-day scripts rarely
need these controls; consult this page when auditing reproducibility,
truncation sensitivity, or C++ / native-request parity.

(py_exec_scheduling)=
## Shot scheduling and `measurement_order`

Rows from `return_samples=True` always keep each shot's classical record
together:

- Reference frames (`reference_frame_v1`), batched extended frames
  (`extended_frame_v1`), and direct dynamic trajectories (`trajectory_v1`) keep
  shot order.
- Terminal sampling (`terminal_v1`), including eligible mixed-state checkpoint
  suffixes, and network histogram sampling shuffle complete records within each
  noise realization, so those rows are exchangeable rather than chronological.
- Dynamic raw sampling reuses deterministic prefixes while retaining the
  complete per-shot measurement history. Nested circuits are inlined first, so
  one that ends in measurements counts as terminal.

### Dependency-based gate sharing (MPS, MPO, Pauli propagation)

MPS and MPO use quantum-wire and classical-bit dependencies to share gates
across shots. An early measurement can join a bulk terminal readout even if its
qubit was entangled, provided later gates leave that qubit alone and classical
feedback that reads its bit waits for the measurement. A sampled channel or a
reset on an entangled pure-state qubit draws a branch per shot, while
independent gates on other wires can still share a preparation.

Under a finite bond dimension or singular-value cutoff (or tight Pauli
propagation pruning), changing the execution order of commuting operations on
different wires can change where truncation lands — for instance, moving a gate
ahead of a measurement on another qubit can temporarily raise the bond
dimension. In exact arithmetic, all legal schedules give the same distribution
(though seeded shot sequences can differ). Raising the bond cap or loosening
the cutoff lets you verify convergence.

- `measurement_order="auto"` (default) uses each backend's standard planner
  (including moving eligible early measurements into the terminal block on MPS,
  MPO, and QCSim `PauliPropagator`).
- `measurement_order="written"` keeps any measurement before a later gate in
  place, even on another qubit, while still allowing a trailing measurement
  block to sample in bulk.
- `optimize_circuit=False` disables gate-cancellation passes (such as cancelling
  consecutive `X` gates) independently of `measurement_order` and `gate_fusion`.

### Low-level `sampling_policy` (C++ / native API)

While Python's `SimulatorConfig` exposes `counts_policy` and `trajectory_policy`
({ref}`py_counts_policy`), the lower-level `sampling_policy` setting
(`"reproducible_v1"` or `"legacy"`) for statevector, density-matrix and
path-integral samplers is configured through C++ `SimulatorConfig::native_options`
or `Simulator.Configure("sampling_policy", ...)`:

- `sampling_policy="reproducible_v1"` permits adaptive multinomial counts.
- `sampling_policy="legacy"` explicitly selects the ordinary low-level sampler.

(py_exec_channel_backends)=
## Sampled-channel mechanics per backend

These rules apply to QCSim, Qiskit Aer and current GPU
`Statevector` and `MatrixProductState`, QCSim `PathIntegral`, and
`CompositeQCSim` / `CompositeQiskitAer`, across execute/estimate functions,
`noisy_fidelity`, checkpoint suffixes, and native requests.

- **Realization and seed accounting:** Execute functions and native `execute`
  requests report the shot count as `noise_realizations` when per-shot channels
  are drawn (`PrefixCheckpointedSimulator.execute_suffix` keeps its realization
  count while still drawing per-shot branches). `noise_seed` and `config.seed`
  together determine channel branches. Noise layers drawn per realization
  (coherent signs, OU and 1/f disturbances) keep the realization schedule: each
  realization holds the channels, and its shots draw branches from both seeds.
- A current GPU plugin can reuse one prepared circuit for independent
  statevector and MPS trajectories. The shared setup preserves the separate
  branch draws. Requesting fewer realizations does not select the older
  reset approximation for T1. Repeat a seeded run with the same build,
  plugin, configuration and measurement order to replay it. A different
  draw order can change individual bitstrings across builds.
- **State-independent vs state-dependent draws:** Pauli/depolarizing channels,
  unitary mixtures, and thermal relaxation with T2 ≤ T1 are drawn without
  reading the state. Thermal relaxation with T2 > T1, amplitude damping,
  generalized amplitude damping, and general Kraus channels read the state.
- **Single-branch channels are gates:** A unitary mixture with one unitary, a
  Pauli channel with one nonzero term, a single Kraus operator, or zero damping
  has `QuantumChannel.is_deterministic == True`. Circuits containing only such
  channels evolve once for all shots.
- **Terminal channel optimization (`terminal_channel_policy`):** Under the
  default `terminal_channel_policy="auto"` on QCSim, Aer and current GPU statevectors
  (including CPU composites):
  - *Expectation values:* Maestro applies the adjoint of eligible final channels
    to each Pauli observable and evaluates the resulting Pauli sum on the
    preceding state (e.g., final T1 decay with probability `p` maps ⟨Z⟩ to
    `(1 - p) * ⟨Z⟩ + p`), eliminating sampling variance on that layer. If the
    Pauli expansion grows too large, Maestro falls back to sampling that
    observable while still averaging the others.
  - *Terminal counts and shot rows:* After a deterministic prefix, Maestro
    samples joint populations once and applies eligible final channels to the
    counts, preserving correlations with unmeasured targets and shot noise.
  - *Forcing explicit trajectories:* Set
    `SimulatorConfig(terminal_channel_policy="trajectories")` (or C++
    `SimulatorConfig::terminal_channel_policy`, native
    `network->Configure("terminal_channel_policy", "trajectories")`, or JSON
    `simulator.options.terminal_channel_policy`).
- **QCSim `PathIntegral`:** With positive `path_integral_threshold`, ordinary
  gates and non-identity Pauli/unitary branches can prune paths, while a sampled
  identity preserves retained amplitudes. For state-dependent Kraus operators,
  all retained amplitudes contribute to branch probabilities and the selected
  branch is normalized before later gates resume pruning. At any positive
  threshold, a sampled channel preserves gate order across it; without sampled
  channels, thresholds above `1e-15` also preserve deferred measurement/reset
  order.
- **QCSim `Statevector`:** Kraus operators with at most one nonzero entry per
  row (such as amplitude damping) resolve branch probabilities from a single
  population pass; general operators compute the local density matrix. With gate
  fusion, a block of gates and channels on up to 3 qubits resolves from one read
  and applies as one matrix. When the no-jump branch dominates, Maestro tries
  applying the block first and inspects the resulting norm to avoid an upfront
  read (disabled after a non-unitary generic matrix applied via a low-level
  handle).
- **Qiskit Aer:** Aer draws state-dependent Kraus branches from the same RNG
  stream as measurements, keeping Kraus operations in Aer's native operation
  buffer (two-target families with an identity spectator reduce to one qubit).
  Inserting a channel into a seeded Aer circuit therefore shifts downstream
  measurement draws, whereas QCSim uses a separate stream for channel branches.
- **QCSim and Aer `MatrixProductState`:** After a non-unitary operator, the
  chain keeps bond environments explicitly instead of sweeping back to canonical
  form, so channels cost a few matrix products and 2-qubit gates truncate as in
  canonical form. A non-unitary generic gate applied via a low-level handle
  leaves the chain normalized. Maestro rejects zero-weight outcomes. A small
  population can still be resolved when the projection is well conditioned.
- **GPU `MatrixProductState` and `Statevector`** use a separate random stream
  for channel branches. Current GPU MPS plugins apply and normalize a local
  filter in one call. Gauge repair preserves the retained bond dimensions.
- **MPS/MPO chain-order scheduling:** When every 2-qubit gate and channel acts
  on neighboring qubits (or on a non-cyclic 1D line of device qubits, starting
  at 12 qubits for MPS and 6 for MPO), QCSim MPS and MPO schedule operations to
  stay local along the chain without swaps. In exact arithmetic this preserves
  the joint distribution; under finite bond dimension or cutoff, changing the
  schedule can alter which terms are truncated.
- **Composite statevectors:** Single-qubit channels (and 2-qubit Kraus sets that
  act as identity on one target) execute inside the active component; genuine
  2-qubit couplings merge components.
- **Sparse Pauli detection on `QuantumChannel.from_kraus`:** A Choi-derived
  Pauli channel with floating-point residuals on zero-weight axes can still use
  Pauli-frame sampling, while exact channel calculations retain the original
  Kraus operators.

(py_exec_pauli_prop_noise)=
## Exact noisy channels on `PauliPropagator`

The QCSim or current GPU `PauliPropagator` applies the adjoint of each channel directly to the
propagated observable. Maestro checks for both reset and Kraus support in the
GPU plugin before treating resets as deterministic. Older plugins still measure
and conditionally flip the qubit.

- **Pauli-type noise** (Pauli, depolarizing, dephasing, phase damping,
  correlated phase flips) is diagonal in the Pauli basis and only scales terms,
  so the default is one exact realization instead of 64 or 100 sampled ones.
- **T1, thermal, and idle relaxation toward unequal populations:**
  - *Without truncation:* kept as sampled realizations, because mapping Z toward
    I fills up to `4^width` operator terms in the lightcone.
  - *With truncation* (`pp_coefficient_threshold > 0` or `pp_max_pauli_weight`
    below circuit width): `auto` applies relaxation as exact channels in one
    propagation. Pass `evaluation="trajectories"` in native requests to force
    sampled realizations.
  - Zero T1 probability, equal-population relaxation (`excited_population=0.5`),
    and relaxation on untouched qubits (or idle noise with no delay) stay exact
    with calibrated T2.
- **Generalized amplitude damping and general Kraus channels** (which the
  propagator cannot sample) always run as exact channels.

Exact means without a positive `pp_coefficient_threshold` and without
`pp_max_pauli_weight` below the register width; with either active, the result
is truncated like any pruned propagation.

(py_exec_checkpoints_cpp)=
## Mixed-state execution, branch averaging, checkpoints and C++ notes

- **Deterministic vs stochastic realizations:** With `noise_realizations=None`,
  purely Markovian channels evolve once on DM, MPO, and eligible `PauliPropagator`
  runs, and terminal counts/rows sample from that prepared state with
  independent classical readout errors. Unrecorded resets are deterministic on
  mixed-state backends and `PauliPropagator`. Coherent error signs and OU/1/f
  disturbances still require multiple realizations on DM/MPO. Result dicts
  report `noise_realizations_requested`, `noise_realizations_policy`,
  `noise_evaluation`, `stochastic_noise`, and `stochastic_execution`.
- **Recorded mid-circuit measurements and feedback in `estimate`:** For circuits
  with mid-circuit measurements or classical control, `qc.estimate` averages 100
  measurement trajectories (reporting `estimate_evaluation="trajectory_average"`
  and `realization_standard_errors`, or `None` for 1 realization). Use
  `qc.noisy_estimate_montecarlo(observables, maestro.NoiseModel(), ...)` to set
  the trajectory count explicitly. The analytical `qc.noisy_estimate` rejects
  such circuits. On pure-state backends, a leading reset on a fresh qubit is not
  a branch; a later reset is. `noisy_fidelity` requires a unitary ideal circuit
  (terminal measurements are ignored; leading resets and gate-only nested
  circuits are allowed).
- **Model injector scope:** The noise-model injector does not attach gate noise
  to classically controlled gates or recurse into nested circuits; flatten
  composite circuits before model injection.
- **Reference frames and `ExtendedFrameSampler` memory:** Both
  `ReferenceFrameSampler` and `ExtendedFrameSampler` share
  `trajectory_max_memory_mb` across batches as a soft budget (a single shot that
  exceeds the budget still runs alone), and sampled rows do not depend on the
  budget or `max_simulators`. On `ExtendedStabilizer`, circuits with classical
  control, non-Pauli noise, thermal relaxation with `T2 > T1`, or relaxation
  drawn as resets when shots share a realization fall back to scalar
  trajectories (`ExtendedFrameSampler` raises `ValueError` if
  `noise_realizations < shots` with reset-drawn relaxation). Compiled samplers
  apply channels without clamping T2 to T1.
- **`PrefixCheckpointedSimulator` noise and prefixes:**
  `PrefixCheckpointedSimulator(prefix, n, config, prefix_noise_model=model)`
  accepts only deterministic prefix noise (raising `ValueError` for stochastic
  noise or multi-branch channels in the prefix; place stochastic channels in
  suffixes). With `measurement_order="auto"`, trailing measurements on unused
  wires are dropped from the prefix; with `"written"`, only trailing
  measurements are dropped, so earlier mid-circuit measurements collapse the
  saved state once for all suffix shots. Dynamic suffixes evolve their
  deterministic head once per realization when all four retained states (saved
  prefix, live state, copy, and saved head) fit within
  `trajectory_max_memory_mb`.
- **Sinter mixed-state checkpoints:** On DM/MPO, Sinter retains in-circuit Pauli
  channels, resets before the first measurement, and deterministic external
  noise models in the prefix checkpoint so they evolve once per sampler.
- **C++ `noise::NoiseAdd`:** Infers exact channels from the backend the network
  will run (a fixed simulator, or the candidate an auto-selecting network
  always picks; `ConfigureNetwork` with `fixed_backend=false` keeps only a
  placeholder beside it). Its `seed` and the network's configured seed together
  determine state-dependent channel branches, matching `noise_seed` and
  `config.seed` in Python.
