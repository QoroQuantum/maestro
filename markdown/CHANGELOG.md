# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.20] - 2026-12-21

### Added

- Tensor and tile tuning options with the same names in Python and C++
  `SimulatorConfig`, native `simulator.options`, the `SimpleExecute` and
  `SimpleEstimate` JSON configuration and `ConfigureSimulator`:
  `keep_nonzero_singular_values`, `tensor_cut_statistics`,
  `tensor_pair_routing`, `tensor_track_peak_bond`, `mps_use_gram_split`,
  `mps_environment_cache_bytes`, `mps_stage_independent_gates`,
  `mpo_sparse_sampling`, `mps_prefix_sampling`, `mps_shot_major_sampling`,
  `jacobi_svd_limit` and `gpu_tile_qubits`. An explicit value must apply to the
  selected method, or to every candidate under automatic selection. Native
  capabilities report each option's bounds.
- The `tensor_statistics` diagnostic, Python `simulator.tensor_statistics()`,
  C++ `GetTensorStatistics()` and C `MaestroGetTensorStatistics` report
  batched gates, the peak bond, cut counts and discarded weights, and the SVD
  algorithm of the last GPU split.
- With gate fusion on and `tensor_track_peak_bond=False`, MPS and MPO chains
  submit adjacent gates in ordered batches. QCSim MPS also needs
  `mps_stage_independent_gates=True`.
- Native capabilities list `noise.gpu_plugin_requirements`, the plugin symbols
  each GPU channel path needs. Request validation checks the installed plugin
  before selecting those paths.

### Changed

- QCSim and GPU MPS/MPO users can opt in to early release of fused chain
  branches with `mps_fusion_branch_release=True`. This reduces routing work on
  Anderson impurity circuits, including grouped Trotter layers and closing
  one-qubit rotations. The default retains the existing fusion order.
- With a current GPU plugin, GPU statevectors and MPS sample Kraus channels as
  quantum trajectories, exactly for thermal relaxation with `T1 < T2 ≤ 2·T1`,
  and `terminal_channel_policy` applies to GPU statevectors. The GPU Pauli
  propagator applies channels exactly, including adjoint one- and two-site
  channels and resets.
- Seeded noisy results on GPU differ from 0.3.19. GPU statevector and MPS draw
  channel branches from a separate random stream. On the GPU Pauli propagator,
  identical deterministic exact-channel realizations share one evaluation and
  all shots sample on the stream of a single realization.
- GPU MPS and MPO routing chooses virtual bond estimates automatically: lookahead
  enables them when a measurement or reset of a possibly entangled site precedes
  another multi-site operation, and terminal readout alone keeps the physical
  cost model. `mps_routing_virtual_bonds=False` or `mps_routing_legacy_cap=True`
  disables this.
- Double-precision GPU statevectors run untiled unless `gpu_tile_qubits` is set.
  Gate batching stays enabled.
- GPU density matrices and MPOs fuse channels into native superoperators, and
  GPU collapse, tensor sampling and dense fusion output run in bulk. GPU MPS
  applies and normalizes a local filter in one call, and gauge repair keeps the
  retained bond dimensions.
- The GPU plugin documentation covers cuQuantum 26.12 with cuPauliProp 0.6.0,
  cuTENSOR 2.9, and plugin builds for glibc 2.28 and 2.35.
- QCSim is updated. A LAPACKE build of QCSim also needs `zheevd`, `zgeqrf` and
  `zungqr`. Linux builds use Boost 1.92.0.

### Fixed

- A noiseless native `execute` request returns the same seeded counts as Python
  `simple_execute` and C++ `SampleCircuit` with the same configuration, as noisy
  requests and shot rows already did. Seeded noiseless request counts differ
  from 0.3.19.
- Windows C++ consumers can link the prepared-source observable clustering,
  support packing and estimation group tightening functions.
- GPU MPS and MPO routing with `mps_routing_virtual_bonds` keeps its bond
  estimates across a controlled gate that the GPU library applies without
  routing, as it does for a control in an isolated basis state. Such a gate
  used to discard the estimates recorded so far.
- QCSim and GPU MPS and MPO routing preserve virtual bond estimates when
  the backend exchanges qubit labels for `i × SWAP` or leaves the qubit map
  unchanged for `i × I`. This applies to any global phase.
- When QCSim applies a product such as `X ⊗ Z` as two local operations,
  Maestro keeps the intervening bond estimates and any pending MPO rank
  adjustments from measurements or resets.
- QCSim MPS routing now handles a local filter consistently with or without
  an idle second qubit. A successful projection lowers the target's estimated
  rank to one, including for rotated projectors whose determinants vanish
  only to roundoff. Filters such as `diag(1, 1e-18)` preserve the bond estimates.
- Maestro keeps the local bond-cost rule for CPU MPS and MPO routing after
  QCSim changed its default to the leftmost smallest bond. This preserves
  routing decisions when lookahead supplies no meeting position.
- On Linux, installing a `build.sh` build also installs the Boost libraries
  that build produced, beside `libmaestro.so`, and the installed `maestro`
  executable looks for them there. The installed library, executables and
  Python module no longer need the same Boost version installed system-wide.

## [0.3.19] - 2026-12-02

### Changed

- Automatic batch estimation stops tracing observable cones once a single
  whole-circuit run is cheaper, so many-term observables on small dense
  registers no longer pay for cones they discard.

## [0.3.18] - 2026-12-01

### Added

- Python `maestro.batch_estimate` and C++ `EstimateCircuitBatch` accept
  per-circuit seeds for reproducible stochastic estimates.

### Changed

- Batch estimation defaults its memory budget to half the memory available
  under system limits, with a 1024 MiB default when memory is unknown.
- CPU cone jobs and whole-circuit fallbacks use separate worker limits.
  Automatic MPS planning skips cone tracing for rows with oversized
  observables.

## [0.3.17] - 2026-12-01

### Added

- `maestro.batch_estimate`, C++ `EstimateCircuitBatch` and the native
  `batch_estimate` request evaluate Pauli expectations for up to 256
  independent circuits, given as circuit objects, OpenQASM 2 or OpenQASM 3,
  or as one OpenQASM 3 template bound to a list of `parameter_sets`.
  Observables are shared across the batch or given per circuit, and results
  keep circuit and observable order. On eligible QCSim CPU circuits, exact
  statevector cones are simulated once and reused for every term they serve;
  other rows use the configured estimator. `execution_mode` selects `auto`,
  `cones` or `whole`, and `max_workers` and `memory_budget_mb` bound
  concurrency and dense register size. Errors name the earliest invalid row
  by its zero-based index. Native capabilities report the operation.
- User guide pages on conventions and the execution model, sections on
  statevectors and probabilities, adjoint observables and prefix
  checkpointing, method overviews for `QuantumCircuit` and `Simulator`, and
  a benchmarks page.
- Six example notebooks in the Python documentation, grouped by topic on the
  examples page: a Stim repetition code under amplitude damping, compared with
  its Pauli twirl; training in PennyLane and running in Qiskit; VQE with adjoint
  gradients; QAOA for MaxCut; MPS dynamics on a 50-qubit chain, checked against
  the exact solution; and T1, Ramsey and echo experiments under slow frequency
  drift.

### Changed

- QCSim statevector and density-matrix simulators can apply batches of fused
  operations on cache-sized tiles. Density-matrix batches can include local
  noise channels.
- QCSim MPS and MPO sampling reuses conditional probabilities across shots.
  Builds with LAPACKE can also accelerate larger tensor bond splits.
- QCSim Pauli propagation can evaluate multiple observables on its configured
  worker pool. The updated dependency also speeds up Clifford operations,
  extended-stabilizer readout, and path-integral evolution on densely occupied
  registers.

## [0.3.16] - 2026-11-27

### Added

- The QCSim `path_integral` simulator supports one- and two-qubit Kraus
  channels, Pauli channels, unitary mixtures and composed factors by sampling
  quantum trajectories from the current sparse state across execution,
  estimation, incremental evolution and checkpoint suffixes. With pruning
  enabled, prefix sharing preserves operation order around branching channels;
  readout-only probability queries keep direct endpoint evaluation.
- Bare OpenQASM 3 `gphase(angle)` preserves the complex phase through circuit
  composition, statevectors, path-integral amplitudes, inner products and
  QASM 3 export (controlled forms and QASM 2 export of phase-bearing circuits
  raise explicit errors).
- Legacy C instruction arrays honor `conditional_reg` on measurements, and both
  legacy and schema-v2 instruction arrays accept symmetric or asymmetric
  measurement `readout_error`.
- `maestro.sinter` translates the rest of Stim's one- and two-qubit Clifford
  gates, which raised "Unsupported Stim instruction": `ISWAP`, `ISWAP_DAG`,
  `CXSWAP`, `CZSWAP`, `SWAPCX`, `SQRT_XX`, `SQRT_XX_DAG`, `SQRT_YY`,
  `SQRT_YY_DAG`, `SQRT_ZZ`, `SQRT_ZZ_DAG`, `XCX`, `XCY`, `XCZ`, `YCX`, `YCY`,
  `YCZ`, `II`, `C_XYZ`, `C_ZYX`, `C_NXYZ`, `C_XNYZ`, `C_XYNZ`, `C_NZYX`,
  `C_ZNYX`, `C_ZYNX`, `H_XY`, `H_YZ`, `H_NXY`, `H_NXZ` and `H_NYZ`. Circuits
  such as the iSWAP syndrome extraction of directional codes can now run under
  the `NoiseModel` layers Stim cannot simulate, such as coherent
  over-rotations and T1. Each gate is built from Maestro gates, and only the
  last of them is noisy, so a `NoiseModel` adds the gate's noise once, after
  the whole gate, as it does for a native gate: the two-qubit layers on its
  pair and the per-qubit layers on each of its qubits. Noise before trailing
  local gates would be equivalent only for noise those gates leave unchanged,
  such as depolarizing noise: an `X` error before an `H` becomes a `Z` error,
  and coherent over-rotations and T1 differ too. `II`, like `I`, is a
  zero-duration idle. `SQRT_XX`,
  `SQRT_YY`, `XCX`, `XCY`, `YCX`, `YCY` and their inverses take two Maestro
  entangling gates, because the noisy last gate must be one of Maestro's
  two-qubit gates, which all have a Z on one side.
- `QuantumCircuit.cx`, `cy`, `cz` and `swap` take `noiseless=True`, as `h`, `s`
  and `sdg` do: a `NoiseModel` adds no gate noise after the gate. Their
  arguments now have names (`control_qubit` and `target_qubit`, `qubit1` and
  `qubit2`), as on the simulator's `ApplyCX` and `ApplySwap`.

- `qc.noisy_prob`, `maestro.noisy_prob`, C++ `NoisyStateProbability` and the
  JSON `noisy_prob` request now evaluate basis probabilities on fixed
  backends that support quantum channels. These include QCSim and Aer
  statevectors, MPS and density matrices, composite statevectors, QCSim path
  integral and Pauli propagator, and supported MPOs. Python's `evaluation`
  argument and JSON's `noise.evaluation` select `auto`, `exact` or
  `trajectories`. Results report the number of realizations evaluated and
  the standard error of a trajectory average.
- Aer density matrices support trace, purity, trace of the square,
  Hermiticity checks and partial trace in diagnostics requests.
- All simulators accept `measurement_order="written"` to preserve the order
  of measurements relative to later operations. A trailing measurement block
  can still use bulk sampling. The default `"auto"` uses the backend's
  usual scheduler. Tight pruning can make the two distributions differ.
- Python, legacy execution and estimation, and the command line now expose
  `optimize_circuit`, the existing C++ and JSON circuit simplification
  control. It defaults to true and is independent of gate fusion.
- `extended_stabilizer_amplitude_tolerance` and
  `extended_stabilizer_max_components` select QCSim's approximate extended
  stabilizer, which until now no caller could reach. They are
  `SimulatorConfig` fields (Python and C++), options of a native request,
  keys of the legacy `SimpleExecute` and `SimpleEstimate` configuration, and
  keys of `Configure` on a simulator handle. After each non-Clifford gate and
  measurement the simulator drops the components whose amplitude is at most
  the tolerance times the state's norm, then keeps at most the cap of the
  largest. Unset, the extended stabilizer runs exactly, as before. A
  tolerance of 0 drops nothing: alone it is the exact simulation, and with a
  cap it is the cap. Batched extended frames run exactly, so a request with
  a positive tolerance or a cap keeps scalar trajectories:
  `compile_reference_sampler` returns `None` for one,
  `MaestroCreateReferenceFrameSampler` refuses it, and the `noise.approximations`
  of a native request list `extended_stabilizer_pruning`. A network handle or
  a legacy handle that is configured again without the settings goes back to
  the exact simulation. Pruning drops error branches, so it lowers error
  rates; check a result by tightening the tolerance. Small coherent errors on
  a QEC circuit are where it pays: exactly, a rotated d=3 surface code with
  coherent over-rotations fills all 2^17 components; at a tolerance of 1e-4
  it holds about 20,000 and matches the exact detection rate.
- Qiskit Aer's extended stabilizer takes its own settings, under Aer's names
  and on the same paths: `extended_stabilizer_approximation_error` (in
  (0, 1], Aer's default 0.05: Aer samples a decomposition of about
  extent / error² terms), `extended_stabilizer_sampling_method`
  (`resampled_metropolis`, `metropolis` or `norm_estimation`),
  `extended_stabilizer_metropolis_mixing_time`,
  `extended_stabilizer_norm_estimation_samples` and
  `extended_stabilizer_norm_estimation_repetitions`. Until now it always ran
  with Aer's defaults, except through `Configure` on a simulator handle.
  There, a value Aer cannot read is now an error (Aer dropped it silently),
  and a setting made after `Initialize` reaches the state that exists.
- QCSim's pruning and Aer's settings are different quantities, and each
  backend ignores those of the other. A configuration is therefore rejected
  when it sets one family and may run the other backend's extended
  stabilizer, as the requested pair or as a candidate of automatic selection:
  a candidate list with both extended stabilizers takes neither family. A
  candidate list replaces the requested pair, and a fixed backend ignores its
  candidates.

### Changed

- Aer MPS uses one native batch for full-register probability sampling.
  Seeded partial-register readout and `apply_measure` can distribute shots
  over workers and reproduce the same results across worker counts with the
  default sampling policy.
- Terminal sampling reads a repeated qubit once and maps its physical result
  to each requested classical destination. This also fixes QCSim Pauli
  propagator requests that failed when two destinations recorded the same
  qubit.
- `Probabilities(outcomes)` takes basis-state indices and returns one
  probability per index on every backend, as documented. On the Qiskit Aer
  statevector, MPS and stabilizer it returned Aer's marginal distribution of
  the indices read as qubits: 2^k values, and a read past the state or a crash
  for an index of the qubit count or more. The marginal of some qubits is
  `MarginalProbabilities(qubits)`, new on every backend (C++, Python, C API):
  2^k values, the first listed qubit the least significant bit, computed
  directly by Aer and from the whole distribution elsewhere (on a tensor
  network, one basis state at a time).
- `Probability`, `Amplitude` and `Probabilities` throw `std::out_of_range`
  (Python `IndexError`) for a basis state of 2^n or more on every backend.
  It was 0 on some, the probability of the index's low bits on others (QCSim
  MPS and path integral, Aer MPS and stabilizer), and a read past the state
  on the QCSim statevector. `Probability` and `Amplitude` on the QCSim
  statevector and MPS no longer cut the index to 32 bits, which on an MPS of
  more than 32 qubits read another basis state.
- `Probabilities` now works on the QCSim stabilizer and tensor network, from
  their `Probability`; the composite simulator's components no longer read
  the outcomes as qubits.
- Basis-state queries at the edges of the register: a register without
  qubits throws `std::runtime_error` (`RuntimeError` in Python), where most
  backends read a state that was never created; a full distribution too
  wide to list throws `std::length_error` before it is listed (QCSim MPS at
  32 qubits returned nothing; the path integral, Pauli propagator, composite
  and Aer stabilizer one value at 64; the composite at 63 grew its list
  without end; QCSim's MPS past 31 and stabilizer past 32 qubits refuse
  before QCSim throws its own error), so a marginal no longer sums it to
  zero; an empty marginal is the total probability of the state, which a
  generic gate with a non-unitary matrix can leave below 1, read at any
  width where the backend has it (Aer's dense methods, the tensor network
  over each of its independent groups of qubits, the path integral over the
  paths its threshold keeps, the composite as the product of its
  components; 1 on the MPOs, which normalize by the trace and throw where it
  cannot, where the state cannot be left unnormalized, and on a matrix
  product state, see below); a statevector given to Aer must hold the
  register's amplitudes (a shorter one was read past its end);
  `Probabilities`
  with no outcomes throws on a register without qubits too; an index on 65
  qubits or more no longer reads qubit 64 as qubit 0 (Aer MPS, through the
  pin, and the path integral read basis state 1 as 0); QuEST refuses an
  index past its signed 64-bit range; `Amplitude` on a method without
  amplitudes throws
  `std::runtime_error` before the index is checked, on every backend; and the
  QCSim MPS reads an index through its bits, never cutting it to `size_t`;
  the Aer extended stabilizer's `Amplitude` refuses a statevector too large
  to allocate, where from 60 qubits Aer's byte count wrapped and it wrote
  past its buffer.
  `AllProbabilities` on a register without qubits throws too, on every
  backend, and `AllocateQubits(0)` on Aer no longer reads past an empty list
  of qubit ids.
- A matrix product state stays normalized after a generic gate whose matrix
  is not unitary (QCSim, Aer, GPU). Such a matrix left the Schmidt values of
  the chain's other bonds stale, not only a weight: a qubit of a Bell pair
  whose other qubit had been projected onto zero was read, by Aer, and
  sampled, by Aer and QCSim, as one half the time; Aer's `SaveState` and
  `Clone`, which sort the qubits with swaps, renormalized the live state;
  and the weight a one-qubit matrix left lasted only until the next
  two-qubit update on its site. The matrix is now applied as the one operator
  of a channel: the chain is renormalized and its reads, samples and saves
  follow the state, so the total probability of an MPS is 1 at any width and
  Aer's MPS reads the marginal of a qubit at any width (QCSim does it
  through the environments it keeps after a Kraus operator, QCSim b96ca88; Aer
  through the sweep it does after one, the matrix scaled by the weight it
  leaves, read as a sum of positive terms so that a small one is as exact as
  a large one; the GPU library rebuilds its canonical form). Dense backends
  are unchanged: they keep the weight the matrix leaves.
  - A matrix that leaves nothing of the state throws `std::runtime_error`
    and the state is as it was, on the three of them (the GPU tries a matrix
    that could on a copy of the chain first; Aer's chain could not be split
    and crashed). "Nothing" is a weight the chain cannot tell from none:
    within the rounding of amplitudes that cancel, (64 epsilon)^2 of what the
    matrix could leave (2e-28 in double precision, 6e-11 on a GPU chain kept
    in single precision), and on an Aer chain of two qubits or more, which
    drops Schmidt weights below 1e-16 at every update (and below a larger
    `matrix_product_state_truncation_threshold` when one is set), within 16
    times that (1.6e-15 by default; 1.4e-14, the rounding of the Pauli
    expectation values it is read from, for a two-qubit matrix that is not
    along the basis, which is not weighed by turning the pair on the live
    chain: a bond limit could cut the state there, and a refusal would not
    give it back). A projection onto a state that holds 9e-14 of the chain is
    applied. On the GPU the rule covers one-qubit matrices; for two-qubit
    ones the library refuses an exact zero. The weight is taken from the
    singular values of the matrix, not from those of its square, where a
    small one is lost in rounding.
  - The Aer simulator checks the targets of a generic gate (in range, each
    once) and throws `std::invalid_argument`, as the bindings do before they
    call: Aer itself reads its tables at whatever index it is given.
  - Matrices each within 1e-10 of unitary add up, on whatever qubits they
    act, and the chain is brought up to date once their sum passes that (on
    Aer from every qubit a matrix has met since the last time, whatever
    weight it has: `diag(1 + e, 1 - e)` shifts probabilities without moving
    it). On Aer that draws from its stream, once for each such qubit, as a
    channel does.
  - A GPU library that does not export `MPSReCanonicalize` refuses a matrix
    that is not unitary before the chain changes, and applies the others as
    it did.
- `InitializeState` (a list of amplitudes) on the Aer matrix product state
  and stabilizers throws `std::runtime_error` and keeps the state, as on
  QCSim and the GPU. Aer's initializer builds a dense statevector whatever
  the method, so such a simulator went on as a dense state under its own
  name, without its bond limit.
- The tensor network's total probability is one contraction of each
  independent group of qubits after one pass over the network, and the
  contractor finds a cached plan by its fingerprint: both went through the
  whole network (or the whole cache) once per group, quadratic in the number
  of qubits that no gate connects (seconds at 8192 qubits, now milliseconds).
- On the Aer extended stabilizer, `Probabilities` is one `Probability` per
  index, Aer's estimate (the exact amplitude of the decomposition over a
  sampled estimate of its norm); it read the statevector of the
  decomposition, normalized exactly as `AllProbabilities` is, and so
  disagreed with `Probability`.

- Noisy trajectories on the Qiskit Aer statevector and matrix product state
  run on realization workers, as on QCSim, from the Python noisy functions,
  C++ callers (`ExecuteNoisy`, `EstimateNoisy`) and native requests. They ran
  one after another before, each on a multithreaded Aer state, and were up to
  12x (statevector) and 30x (MPS) slower than Aer running the same noise
  model itself. With 200 shots: QFT 16 statevector 28.4 s -> 2.4 s (Aer
  2.9 s), GHZ 20 statevector 75 s -> 8.9 s (Aer 9.0 s), QFT 16 MPS
  24.9 s -> 1.4 s (Aer 1.1 s); a noisy Python estimate went from 14.7 s
  (statevector) and 22.7 s (MPS) to 1.5 s and 1.7 s. The single worker that
  QCSim keeps for statevectors from 20 qubits does not apply to Aer, whose
  shots in parallel stay ahead there.
- On the Aer statevector, one-qubit Kraus channels on two qubits (each
  qubit's relaxation after a two-qubit gate) are applied as one two-qubit
  Kraus operation when their operators multiply into at most 16, as two
  relaxations do. Aer renormalizes after every Kraus operation, so this
  halves that work, as Aer's own noise sampling does. Factors with more
  operators are applied one by one. The distribution is unchanged; a seeded
  run draws different samples than before.
- `trajectory_max_memory_mb` applies to the CPU Aer statevector and MPS: to
  their realization workers and to the network's shot workers, which had no
  memory limit on Aer, and native requests accept the option for them (they
  answered `unsupported_capability`). Without it, their trajectories may use
  half of the machine's memory instead of 1 GiB, within the limit of the
  process's cgroup or of a group above it. Aer runs as many shots at once as
  its memory holds; 1 GiB held 22 qubits to five workers, at twice Aer's
  time (GHZ 22: 22.5 s -> 12.5 s, Aer 11.7 s; QAOA 22: 33.4 s -> 20.0 s, Aer
  21.9 s). QCSim's default is unchanged. A prepared state that the shot
  workers clone is counted in the budget, and each worker clones it when it
  starts a job instead of every queued job holding a clone (20 qubits, seven
  shots, 128 MiB: peak 473 MiB -> 297 MiB). An Aer MPS without a bond limit
  has no known size: under an explicit budget its shots keep one worker;
  without one they are not limited. A bond limit above what the register
  can reach (2^(qubits/2)) counts as that. The budget counts two copies of the
  state per worker; a measurement of many qubits at once on the Aer
  statevector allocates up to two more for its duration.
- On the Aer matrix product state, a channel with any part that reads the
  state through Kraus operators is applied as one Kraus operation, with its
  canonical Kraus set, as Aer applies a gate's error. Drawn as Pauli gates
  followed by each qubit's damping, the trajectories cost more to renormalize
  (22% more SVDs, on larger bonds): QFT 16 1.44 s -> 0.87 s (Aer 0.86 s),
  QFT 24 32.4 s -> 15.3 s, random 12 22.2 s -> 15.6 s, 200 shots. Pauli and
  unitary-mixture channels, and relaxation with T2 <= T1, keep their cheaper
  draws. Only the targets the channel acts on are sent: a channel given on
  two targets that leaves one alone does not make Aer move that one (under a
  bond limit the move truncated the state), also when it has a Pauli part,
  which is stored over both targets, or when the other target carries a
  part that changes nothing (a damping of strength zero, a relaxation of
  zero duration). A drawn branch of a unitary mixture that is the identity
  on a target is not applied there either: the identity, or a one-qubit
  gate given as a two-qubit unitary, no longer moves the other qubit, also
  when it is combined with a Kraus part; the same on QCSim's MPS, whose
  routing could truncate for it too. A branch that is a phase times the
  identity keeps its phase in the amplitudes. Kraus operators given on two
  targets that are the identity on one are applied on the other alone, as
  given and in their order, on both backends; a set of Kraus operators
  placed on other targets (`Placed`, `OnQubit`) keeps its operators too,
  where it was replaced by the canonical operators of the same channel.
  In general a target a channel leaves alone does not change the operation,
  seeded trajectories included, wherever it is given: the channel without
  it keeps every part, with its kind, operators, order, probabilities,
  phase and random draw, and the Kraus operators of a channel are those of
  that reduced form with the identity on the removed target. This is about
  idle targets only: exchanging the targets of a channel that acts on both
  keeps the distribution, but on the Aer MPS a seed may draw another
  trajectory (the canonical operators of the exchanged channel are found
  again, and can be another set where their weights are equal). The distribution is unchanged;
  seeded runs draw differently. This
  needs the pinned Aer: before it, a Kraus operation on qubits apart in the
  chain left the tensors between them stale, and expectation values on
  those qubits wrong.
- Noisy `estimate` requests run their realizations on realization workers, as
  Python's estimate does. They are summed in realization order, each as soon
  as the earlier ones are in, so the sums do not depend on the scheduling and
  memory does not grow with the number of realizations. A realization's own
  value can still depend on the threads its simulator uses: on Aer
  statevectors from 14 qubits a single worker lets Aer thread its loops, and
  values differed from four workers' by 7e-17. Aer statevector GHZ 20 with 64
  realizations: 7.1 s -> 1.3 s; QCSim MPS QFT 16: 0.50 s -> 0.06 s.
  `realization_workers`, there and in Python's estimate, is the number of
  workers available after the first realization, which warms the estimation
  cache alone: an upper bound on what overlaps, so two realizations report
  1. A noisy fidelity still runs its
  realizations one after another and reports 1.
- QCSim is pinned to QoroQuantum/QCSim 92d269b (including the merged real-gate
  kernels, channel/path-integral updates and dense Kraus kernels). On its
  density matrix, a one-qubit gate that is not diagonal is applied as its 4x4
  superoperator in one pass over the matrix instead of two, from 11 qubits
  for dense gates (1.5-1.9x per gate) and from 5 for antidiagonal ones such
  as X and Y (1.1-2x). Smaller registers and two-qubit gates keep the two
  passes, which are faster there. With gate fusion, which hands the density
  matrix fused two-qubit blocks, run times do not change; with `gate_fusion`
  off they were 5-15% shorter (random 13 qubits: 45.7 s -> 39.1 s).
  Dense two-qubit Kraus channels are faster too. In QCSim's own single-thread
  timings (18-qubit statevector, 9-qubit density matrix), sampling one on a
  statevector ran 1.85-2.2x faster and applying one to a density matrix
  1.8-3.3x faster. Dense two- and three-qubit density-matrix gates ran
  1.2-1.5x faster on adjacent qubits and at the same speed on qubits far
  apart.
- Qiskit Aer is pinned to QoroQuantum/qiskit-aer 0acd866, and the wheel
  builds and `build.sh` check out that revision too, where they cloned Aer's
  default branch. It fixes the MPS SVD (`csvd`) looping forever on a zero
  matrix; noisy MPS runs could reach one while renormalizing the chain, and
  then hung. It renormalizes the chain from where the qubits are after a
  Kraus operation on qubits that were apart: before, a six-qubit GHZ state
  with a two-qubit Kraus on qubits 0 and 5 gave `<Z>` = 0 on the qubits in
  between, where its probabilities give 0.34. The MPS settings (threads,
  sample-measure algorithm, swap direction, LAPACK and others) belong to
  each simulator instead of being shared by the process, so simulators on
  different threads no longer write them concurrently; the temporary copy
  an MPS makes of itself to answer a query has no bond limit, so a
  bond-limited state is not truncated by being queried. Under a bond limit,
  a Kraus operation on qubits apart weighs and applies its operator on the
  state after the qubits are moved together (it could pick an operator the
  truncated state gave no weight, and crash), and a gate on three qubits
  stays within the limit, and a basis state with qubit 63 set is read as
  itself (on 64 qubits its probability and amplitude read as 0), as is one on
  65 qubits or more (basis state 1 read as 0; several amplitudes read at once
  also shared one string between threads). It inlines
  the statevector index helpers, which the compiler had left out of line in
  Maestro's build (a CX took about 5x the kernel's time), and runs diagonal
  gates on up to five qubits on the scalar kernels, which beat the AVX2 one
  there (3.7x on one qubit). Maestro -> Aer statevector trajectories, 200
  shots: random 14 with Pauli noise 0.84 s -> 0.31 s (Aer 0.56 s), with
  relaxation 2.27 s -> 1.54 s (Aer 2.38 s), GHZ 20 9.19 s -> 7.85 s (Aer
  8.53 s). It also merges upstream qiskit-aer main through 5cb4a838,
  including rx, ry, rzz, rxx, ryy and rzx at Clifford angles on the
  extended stabilizer.
- On the QCSim Pauli propagator, `auto` noise evaluation applies relaxation
  (T1, thermal or idle noise towards unequal populations) as exact channels
  when a truncation threshold is in effect: a positive
  `pp_coefficient_threshold`, or a `pp_max_pauli_weight` below the circuit.
  It ran 100 sampled trajectories there before. With a threshold the
  propagated operator stays bounded, and one exact propagation was faster and
  more accurate on every case measured: QAOA and QFT of 8 to 27 qubits under
  depolarizing noise and relaxation at `pp_coefficient_threshold` 1e-4 took
  0.007 to 0.5 s instead of 0.3 s to over 120 s, about 5e-4 from the exact
  values where the trajectories' sampling error was 2e-2 to 5e-2. Without a
  threshold relaxation keeps its trajectories, which stay cheaper on wide
  circuits there. The Python noisy functions, native requests and C++ callers
  share the rule (`InjectsExactChannels`), which also holds when a candidate
  list may select the propagator. `evaluation:"trajectories"` still selects
  sampled realizations; an explicit `noise_realizations` only sets how many
  times the circuit runs, and with exact channels each run gives the same
  values.
- Terminal noise and local Kraus evolution on QCSim, Qiskit Aer and their
  composite statevectors are optimized: eligible final channels evolve Pauli
  observables through their adjoints (expanding deterministic prefixes up to
  256 Pauli terms through 16 qubits and up to 512 on wider registers), eligible
  mixed estimates share one live statevector under QCSim's default fusion,
  phase-damping and numerically decomposed sparse Pauli channels are recognized
  for frame samplers, and two-target channels that act trivially on one wire
  keep disconnected composite components separate.
- `PrefixCheckpointedSimulator` and `checkpoint_batch` honor MPS and MPO
  routing settings (`disable_optimized_swapping` and `lookahead_depth`),
  resolve suffix lookahead once per call instead of once per noise realization,
  and reuse routing choices across identical routing problems. QCSim MPS and
  MPO routing models measurements, resets and untouched product-state qubits,
  requiring a predicted gain of 100 for searched checkpoint prefix layouts and
  2 for MPS circuits with mid-circuit measurements or resets.
- QCSim MPS and MPO drop singular values below `1e-15` when no
  `singular_value_threshold` is set. They kept everything above Eigen's
  numerical rank threshold before, and the tiny components that survived
  could inflate bond dimensions. `GetConfiguration` reports the effective
  threshold, and an explicit value, `0` included, replaces it. Automatic
  backend selection passes on only an explicit threshold, so each backend
  keeps its own default; reconfiguring a `ConfigureNetwork` handle without a
  threshold restores the default unless `native_options` gives one. On the
  MPO, a bond-dimension limit alone no longer turns off exact marginal
  sampling of terminal counts: that waits until an operation could have
  truncated the state.

### Fixed

- Path-integral amplitude queries (`state_probability`, `QuantumCircuit.prob`,
  `noisy_prob` and native `SetCircuit`), `inner_product`, `mirror_fidelity` and
  C++ `RealizationFidelity` validate the full circuit before execution and
  reject mid-circuit measurements, resets, classical control, explicit
  channels, unsupported nested circuits and uninvertible gates instead of
  silently ignoring them; a failed native `SetCircuit` preserves any previously
  installed circuit.
- `incremental_evolve` records each step before its terminal readout, preserves
  mid-circuit measurements, resets and classical feedback across steps, and
  reports `single_trajectory` metadata when sampling channels. Checkpoints
  restore classical bits written in the prefix for every suffix and shot, and
  MPS/MPO routing preserves classical read/write ordering.
- Automatic parity reduction preserves named Clifford gates for stabilizer
  backends and validates full Pauli observables before reduction. QASM export
  preserves reset-to-one and sub-microsecond delays, reports unrepresentable
  readout errors and rejects classically guarded delays. Sinter computes
  detector and observable references from the full noiseless non-Clifford
  circuit on first demand and supports vacuous decoders without a detector
  error model. Legacy C expectation returns `nullptr` on execution error, and
  single-GPU adapters propagate named-gate failures to the caller.
- `maestro.sinter` accepts Stim's other gate names (`ZCX`, `ZCY`, `ZCZ`,
  `SWAPCZ`, `H_XZ`) in circuit text and instruction tuples, as it already did
  in a `stim.Circuit`, which reports the canonical name. In text they raised
  "Unsupported Stim instruction".
- Stim circuit text and instruction tuples raise `ValueError` for arguments
  on fixed Clifford gates, such as `SQRT_ZZ(0) 0 1`, and for a pair that
  repeats a qubit, such as `CX 1 1`.
- A two-qubit gate with no targets counts as zero gates when the Sinter
  sampler decides whether to checkpoint a prefix.
- Fixed stabilizer validation in written measurement order when sampling
  reduction is enabled. QCSim and Aer stabilizers recognize and execute
  Clifford phase shifts consistently, including a phase produced by gate
  simplification. QCSim reference frames now accept those phases, including
  JSON `id` and `u1`. Parity reduction handles wrapped Clifford phases and
  preserves the original angle when a statevector can run.
- Aer MPS checkpoints and clones preserve native tensors, bond values and
  qubit ordering. Standalone request validation and diagnostic validation
  recognize supported channel instructions on trajectory backends.
- A QuEST statevector too large for the machine's memory is refused with an
  error instead of ending the process. QuEST does not report such a register:
  its validation prints a message and exits, which no caller could catch.
  Maestro now checks the size first, by QuEST's own rule (16 bytes per
  amplitude against the physical memory, 59 qubits at most), and raises
  `MemoryError` in Python, `Utils::MemoryLimitError` (a `std::bad_alloc`) in
  C++ and `insufficient_resources` in a native request, each with the sizes.
  An automatic candidate list then moves on to its next candidate.
- On Windows a process that had loaded the QuEST plugin sometimes ended with
  an access violation (exit code 0xC0000005) after its work was done, in 3%
  to 16% of the runs measured. At exit the plugin is detached first and destroys its
  own instance; Maestro's library then called the plugin's `Finalize`, which
  destroyed it again. Maestro no longer calls into a plugin, or frees it,
  while the process is exiting.
- The same second `Finalize` on Linux: there the plugin's static objects are
  destroyed before Maestro's library object, so a process that had the QuEST
  plugin loaded ended with glibc's `double free detected` abort, or never
  exited at all (the current plugin locks a mutex of its destroyed instance),
  most visibly when it had run no circuit. Maestro now finalizes the plugin
  from an exit handler registered right after loading it, which runs while
  the plugin is intact, so QuEST is still shut down properly (MPI builds
  included).
- On Windows, freeing the last module that uses the OpenMP runtime no longer
  crashes the process. The runtime's worker threads outlive the parallel
  regions that started them, and Windows unloaded the runtime under them when
  a host freed `maestro.dll` (`FreeLibrary`, right after a multithreaded run)
  or when a Maestro built without OpenMP freed a plugin that uses it. Maestro
  now pins the runtime (`Utils::KeepOpenMPRuntimeLoaded`), so it stays loaded
  until the process exits. A host that frees `maestro.dll` must first destroy
  the simulators it created and must call `FreeLibrary` once per load: each
  live simulator keeps a worker thread, which holds the library loaded.

## [0.3.15] - 2026-11-15

### Added

- `execution_metadata.realization_workers` is also reported for shot rows
  that realization workers drew. Noisy `estimate` and `noisy_fidelity`
  requests, which run their realizations one after another, report 1. The
  Python noisy execute, estimate and fidelity functions report the number as
  `realization_workers` in their result.
- `maestro.build_info()` returns the identity of the build: `version`,
  `source_revision` and `qcsim_revision`, the Git revision of the QCSim
  sources it was compiled against. `maestro.__version__` is the version. The
  native capabilities report the QCSim revision as `build.qcsim_revision`.
- Noise channels on pure states, sampled from the state. The QCSim and Qiskit
  Aer `statevector` and `matrix_product_state` and the composite statevector
  take a channel as one sampled branch, a quantum trajectory: each time the
  circuit runs, a channel applies one of its Kraus operators with the
  probability the state gives it, on the circuit's own qubits. Amplitude
  damping (`set_t1`), generalized amplitude damping, thermal and idle
  relaxation with T2 > T1, correlated phase flips and Kraus channels therefore
  run as they are on these methods, where trajectories approximated them (T1
  as a reset, T2 clamped to T1) or the call was rejected. This holds in
  `execute`, `estimate`, the noisy execute and estimate functions,
  `noisy_fidelity`, checkpoint suffixes and native requests. With such noise
  every shot is a realization of its own: results report the shot count as the
  number of realizations, and the noise seed and the simulator seed together
  determine the draws, so either alone changes them. A noise layer drawn per
  realization beside the channels (coherent signs, OU or 1/f disturbances)
  keeps the realization schedule, and the two seeds together determine the
  branches there as well. The C++ `NoiseAdd` follows the same rule: its
  `seed` joins a seed configured on the network for those branches, where the
  configured seed alone decided them. It keeps channels for the backend only
  on a network that runs a circuit's operations as they are
  (`kSimpleDisconnectedNetwork`, `kSimpleNetwork`): a network kind that
  translates the circuit first (netqasm, discrete events) has no instruction
  for a channel and gets realizations made of gates and resets, as before.
  On a 24-core desktop with
  a device-like noise model, these trajectories ran 1.6 to 5.3 times as fast as
  Qiskit Aer's on the statevector at 8 to 20 qubits, and took 0.25 s, 2.6 s and
  18.6 s on the matrix product state at 8, 12 and 16 qubits (bond limit 64, 200
  shots) where Aer took 2.5 s, 25 s and 320 s.
- `maestro.QuantumChannel` describes one channel on one or two qubits (in C++,
  `Simulators::QuantumChannel`). Factories: `pauli`, `depolarizing`,
  `amplitude_damping`, `phase_damping`, `generalized_amplitude_damping`,
  `thermal_relaxation`, `unitary_mixture`, `from_kraus`, `on_qubit` and
  `placed`. `then` composes channels and keeps their parts (`factors`), so a
  trajectory draws a Pauli or unitary-mixture part without reading its state.
  `kraus_operators`, `superoperator`, `choi`, `is_state_independent`,
  `is_deterministic` and `is_approx` describe a channel.
  `QuantumCircuit.channel(qubits, channel)` places it in a circuit, which
  shares the object with every instruction that uses it.
- Native requests accept a `channel` circuit instruction: a structured channel
  given by its `factors` (`pauli`, `unitary_mixture`, `kraus`, `depolarizing`,
  `amplitude_damping`, `phase_damping`, `generalized_amplitude_damping`,
  `thermal_relaxation`), the request form of `QuantumChannel`. The
  capabilities list the instruction and its `channel_factors`.
- Simulator handles apply a channel directly: `ApplyQuantumChannel` (also
  `apply_channel`) in Python and `MaestroApplyKrausChannel` in the C ABI.
  `SupportsQuantumChannels` says whether the simulator applies it exactly and
  `SamplesQuantumChannels` whether it applies one sampled branch
  (`MaestroSupportsQuantumChannels`, `MaestroSamplesQuantumChannels`).
  `MaestroGetTrajectoryBlockStatistics` reports how many fused blocks of
  sampled channels a statevector applied before reading its state.

### Changed

- The density matrix and the MPO apply a channel as one superoperator in one
  pass, and with gate fusion a channel and the gates around it on up to two
  qubits become one superoperator. A 12-qubit density-matrix run with a
  device-like noise model (1,000 shots, 24-core desktop) took 3.6 s, against
  5.4 s for Qiskit Aer.
- With gate fusion, the statevector resolves a block of gates and sampled
  channels on up to three qubits from one read of their reduced density matrix
  and applies it as one matrix. Where the channels of a block most probably do
  nothing, the block is applied first and the state is read only when
  something happened.
- After an operator that is not unitary, the QCSim matrix product state keeps
  the environments of its bonds instead of being swept back into canonical
  form, so a channel costs a few matrix products. Two-qubit Kraus channels act
  on any pair of qubits.
- On the QCSim `matrix_product_state` and `matrix_product_operator`, a circuit
  whose two-qubit gates and channels all act on neighbouring qubits runs in an
  order that stays close along the chain once a channel has acted. It is the
  same circuit; on the matrix product state a seeded trajectory depends on
  that order. A circuit laid out on a line whose qubit indices are not in
  order, such as a line of a device, is placed along that line without swaps
  (from 12 qubits on the state and 6 on the operator).
- The pure-state methods that neither hold nor sample channels (tensor
  network, path integral, stabilizer, extended stabilizer, and the GPU and
  QuEST backends) draw, in a noise realization, every channel whose branches
  need no state: Pauli channels, one-qubit mixtures of unitaries and
  relaxation with T2 <= T1, also as circuit instructions. They still
  approximate `set_t1` and relaxation with T2 > T1, and reject generalized
  amplitude damping, correlated phase flips and Kraus channels.
- A channel with one branch only, a unitary (`QuantumChannel.is_deterministic`),
  is a gate: nothing is drawn for it, and a circuit whose channels are all of
  that kind evolves once for all its shots. A damping of zero
  (`amplitude_damping(0)`, `generalized_amplitude_damping(0, p)`) is one: it
  is the identity, and a Kraus operator that is zero is no branch.
- Channel instructions run on `statevector` and `matrix_product_state` in a
  plain `execute` or `estimate`, with or without a noise model. A query of one
  state (`get_statevector`, `get_probabilities`, and the native `statevector`,
  `amplitudes`, `probabilities` and `state_probability` requests) returns the
  state of one branch and reports `stochastic_execution`.
- `noisy_fidelity` accepts channel instructions in its circuit, as noise the
  ideal circuit does not have, and a reset before any other operation on its
  qubit.
- A checkpoint prefix that holds channel instructions with a branch to draw
  raises `ValueError` on a method that samples channels, since every suffix
  shot would share the one branch drawn: put those channels in the suffixes. A
  channel with one branch is a gate and may stay in the prefix.
- A checkpoint prefix follows one set of rules in `PrefixCheckpointedSimulator`
  and in `checkpoint_batch` requests. A request's prefix took gates only
  (`checkpoint_batch prefix requires a unitary circuit`); it now takes resets,
  channel instructions (by the rule above) and measurements that later
  operations of the prefix follow or read, which run once. The end measurements
  of a prefix are removed in both, since only suffixes are sampled: a prefix
  that is a whole program, as one parsed from OpenQASM is, no longer collapses
  the saved state in `PrefixCheckpointedSimulator`, where it did once for every
  suffix shot. Plain execution keeps its measurements.
- `noisy_execute` warns that T2 is clamped to T1 only for qubits whose
  relaxation the circuit draws.
- Seeded noisy results on the statevector, the matrix product state and the
  composite statevector differ from 0.3.14, since the noise is drawn in
  another way.

### Fixed

- `get_probabilities` answers on every simulation type. It squared the
  statevector, so it raised where a state has none to read: a density matrix,
  a matrix product operator, a tensor network, the Pauli propagator and the
  extended stabilizer, on all of which a native `probabilities` request
  answers. On the mixed-state methods it returns the distribution of the
  state that channel instructions leave. Python and the request now read the
  probabilities through one function (`Simulators::BasisProbabilities`;
  Python reaches it through the new `INetwork::ExecuteOnHostProbabilities`),
  and neither runs the circuit's end measurements. A measured qubit that
  nothing executed acts on (only those measurements use it, or its gates
  cancel) keeps its place in the result, in |0>.
- With sampled noise on a method that samples no channels (tensor network,
  path integral, stabilizer and the like), a one-qubit mixture of unitaries
  among the circuit's channel instructions was counted as drawn from the
  state while the circuit runs. It is drawn into a gate when the realization
  is built, as a Pauli channel is, and counts as one now: `execute`,
  `estimate` and checkpoint suffixes no longer report `stochastic_execution`
  for it, in Python and in requests, and on the path integral its realizations
  are scheduled as the prepared states they are. A relaxation still counts,
  since it may be drawn into a reset, which reads the state.
- A `checkpoint_batch` suffix without a noise block reported
  `stochastic_execution: false` for a Pauli channel instruction on a method
  that samples channels, although each shot draws it: nothing is injected
  without noise, so the suffix runs as it is. It reports `true` now.
- On a matrix product state without a bond limit, `noisy_execute`,
  `full_noise_execute` and requests that return samples ran the shots of a
  noisy circuit one after another when the backend draws all the noise while
  the circuit runs (channel instructions): realization workers are budgeted
  by the size of a state, and that state has none. Every shot runs the same
  circuit there, so the network now executes it once for all the shots, on
  its shot workers, as a request's counts and `NoiseAdd` already did: 8 to
  17 times as fast on 12 and 14 qubits. Seeded results of those calls differ
  from before. With a bond limit nothing changes.
- `NoiseAdd` on a network kind that translates its circuits (netqasm,
  discrete events) with a density matrix or a matrix product operator chose
  exact channels by itself, and the network, which has no instruction for a
  channel, failed with any noise model. Exact channels are no longer chosen
  for such a network: the mixed-state methods run sampled realizations there,
  as the pure states do. `set_exact_channels(true)` is refused with a message
  once a realization would hold a channel.


## [0.3.14] - 2026-11-11

### Added

- `SimulatorConfig` exposes the Pauli propagation tuning options that native
  requests already accept: `pp_workers`, `pp_max_fused_gates`,
  `pp_memory_limit_bytes` and `pp_sampling_cache_nodes`. Each defaults to `None`,
  which keeps the backend default. `pp_workers` lets GPU PauliPropagator estimates
  spread independent observables across up to 64 workers, each on its own CUDA
  stream; before this change, Python estimates always ran with one GPU worker.
  Out-of-range values raise `ValueError` when the config is built or a field is
  set, using the same limits as native requests.

- The QCSim `pauli_propagator` evaluates noise channels exactly in one
  execution. It applies the adjoint of each channel to the observable it
  propagates, so expectation values, probabilities and samples describe the
  noisy ensemble without trajectories. Pauli-type noise (Pauli, depolarizing,
  dephasing, phase damping, correlated phase flips) now resolves to one exact
  realization there instead of 64 or 100 sampled ones. Generalized amplitude
  damping, Kraus channels and circuit `kraus`/`pauli_channel` instructions,
  previously rejected on this method, are accepted. `noisy_fidelity` requests
  run on it up to 24 qubits, and a deterministic noisy checkpoint prefix
  (`prefix_noise_model`, `noise.prefix`) is evolved once on it.
  `noise.exact_configurations` in the capabilities lists it.
- Native `execute` results report `execution_metadata.realization_workers`,
  the number of workers that ran the noise realizations.

- Fast noisy sampling, shot rows and parallel realizations (`Execution/ReferenceFrameSampler`,
  `Execution/SampleRecords`, `Execution/NoisyEstimation`, `Execution/PrefixCheckpoint`,
  `Utils/Threads/RealizationWorkers`):
  - Reference-frame (Pauli-frame) sampler for noisy Clifford circuits, used for
    counts under `counts_policy` (`auto`, `legacy`, `frame_v1`), for shot rows,
    and as a reusable compiled sampler (`compile_reference_sampler` /
    `ReferenceFrameSampler` in Python and `MaestroCreateReferenceFrameSampler`
    in the C ABI). Pauli-mixture Kraus channels such as phase damping compile to
    frames.
  - Shot rows (`return_samples=True` in Python, `execution.return_samples` in the
    native JSON API, and `MaestroRunRequestSamples` in the C ABI) returning
    per-shot classical bit matrices.
  - Direct trajectory sessions, a precompiled `NoiseInjectionPlan`, and parallel
    realization workers sharing `trajectory_max_memory_mb`; seeded results do
    not depend on the worker count.
- Batched Pauli-frame sampling for noisy QCSim `extended_stabilizer` circuits
  (`ExtendedFrameBatch`, `ExtendedFrameSampler`, `extended_frame_v1`), exposed
  through `ExecuteNoisy`, `PrefixCheckpoint`, native `execute` and
  `checkpoint_batch`, `compile_reference_sampler`, and `maestro.sinter`.
- Adaptive multinomial terminal count sampling (`Utils/Sampling/Multinomial.h`,
  `counts_policy="multinomial_v1"`, and automatic unseeded selection under
  `counts_policy="auto"`), drawing terminal histograms directly from outcome
  probabilities via sequential binomial splits with rare-outcome grouping on
  QCSim statevectors, density matrices, path integrals, 1-qubit MPS/MPO
  marginals and up to 8-bit extended-stabilizer marginals.
- Automatic realization policy (`Execution/NoisePolicy.h`) and prepared-state
  reuse (`Execution/TerminalSampling.h`):
  - Omitted `noise_realizations` (`None` in Python; omitted, `null` or `"auto"`
    in JSON) resolves to 1 realization when exact density-matrix or MPO channels
    make evolution deterministic, and 64 (counts) or 100 (estimates and
    fidelity) otherwise.
  - Terminal measurements on mixed-state backends and eligible QCSim
    statevector, stabilizer and MPS runs sample one prepared state per
    realization (`terminal_v1` / `mixed_v1`), including checkpoint suffixes and
    exact prefix noise (`prefix_noise_model` / `noise.prefix`).
  - `SimulatorConfig.optimization_candidates` bound in Python.
- `INetwork::CaptureSimulatorSettings()` copies the settings made directly on
  the network's simulator into the network, for code that re-creates the
  simulator. Composer's parallel scheduler calls it, so a setting made only on
  the simulator (a bond cap) holds for every scheduled run, not just the
  first.

### Changed

- A seed fixes the random streams of a request and no longer selects its
  sampler. Under `counts_policy="auto"`, seeded requests take every path an
  unseeded one would: reference frames, extended-stabilizer frames, direct
  trajectory sessions, adaptive terminal sampling (for counts, shot rows and
  checkpoint suffixes) and parallel realization workers. A seeded request
  reproduces its result for the same request, seed, configuration and Maestro
  version. Seeded results differ from 0.3.13 and may change between versions.
  `counts_policy="legacy"`, `sampling_policy="legacy"` and
  `trajectory_policy="block_v1"` remain as algorithm choices, without the
  sequences of earlier releases.
- QCSim stabilizer, extended-stabilizer, MPS and MPO dynamic circuits default
  to `trajectory_policy="shot_v1"`, as the dense methods do, so their seeded
  counts no longer depend on the worker count. Their terminal sampling evolves
  the circuit once and draws fixed logical batches, also independently of the
  worker count.
- The native `sampling_policy="reproducible_v1"` option no longer disables
  adaptive multinomial counts; only `"legacy"` does.
- QCSim seeds its random engines directly instead of through `std::seed_seq`.
  Reseeding a simulator costs about 0.6 µs instead of 10 µs, which removes
  most of the per-shot cost of `shot_v1` trajectories.
- An unrecorded reset on the QCSim `pauli_propagator` is a deterministic
  channel: it draws no random number and inserts no projector. Circuits with
  mid-circuit resets no longer replay per shot or average measurement
  trajectories there, and seeded runs that contain a reset give different
  (still valid) samples than before.
- T1, thermal or idle relaxation that acts on the circuit keeps sampled
  realizations on the `pauli_propagator` under automatic evaluation, since
  exact relaxation without a truncation threshold fills the operator space of
  the observable's light cone. `evaluation: "exact"` (requests) or
  `NoiseAdd::set_exact_channels(true)` applies it exactly, with the calibrated
  T2. Relaxation is judged by the channel it applies: a zero T1 probability,
  relaxation towards equal populations (`excited_population` 0.5) and
  relaxation on qubits the circuit never gates or delays are exact. A circuit
  `kraus` instruction beside relaxation makes the whole request exact.
- `checkpoint_batch` and `PrefixCheckpointedSimulator` suffixes on the QCSim
  `pauli_propagator` sample terminal measurements from the saved prefix
  instead of replaying every shot. Under `counts_policy` `auto`, seeded counts
  with readout error and seeded raw rows therefore differ from earlier
  releases (both remain valid samples). `legacy` keeps the per-shot replay.
- `amplitudes`, `statevector`, `inner_product` and `mirror_fidelity` (without
  observables) requests on `pauli_propagator` are rejected when the request is
  validated, with `unsupported_capability`, instead of failing in the backend.
- `noise.approximations` lists `Pauli_truncation` when a `pauli_propagator`
  request runs with a positive `pp_coefficient_threshold` or a
  `pp_max_pauli_weight` below the register.
- `noisy_execute` and `full_noise_execute` keep `counts_policy="auto"` for
  shared-realization count batches when the request may run `CompositeQCSim`
  (fixed, or in a candidate list), so its components sample them adaptively,
  as native requests already did. Only a realization that could itself take
  reference frames (Clifford, with the QCSim stabilizer listed) keeps the
  per-shot sampler. Seeded `auto` histograms of such runs change.
- The help of the noisy execute functions, the Qiskit migration guide and the
  errors for channels that cannot be sampled name the QCSim `pauli_propagator`
  beside density matrix and MPO.

- A network's simulator is documented and treated as a backend template
  (`INetwork::CreateSimulator`). Executions size their own register.
  `kBackendPlaceholderQubits` (2) is the width to create a backend that only
  selects execution, and configured backends are created at that width.
- Without a cost model, a configured candidate list decides automatic
  selection. The network simulator's backend runs first when it is listed,
  then the others in the order they were added, on the register the circuit
  maps to. A simulator outside a configured list never runs. The list a
  network starts with is not configured, so its simulator still decides.
  `GetOptimizationCandidates()` returns the configured list. Either way, and
  with or without a seed, a Clifford circuit may move to a stabilizer backend
  the list admits (QCSim's or Aer's for the default list); this is now
  documented.

### Fixed

- Count-only checkpoint suffixes no longer build a permutation of all shots
  (8 bytes per shot), whatever the counts policy. With deterministic readout
  they add each occupied outcome once; with readout errors they add the shots
  one at a time, drawing the errors in the order the row path draws them.
- An explicitly seeded classical random instruction replays its bits in an
  unseeded request; only unseeded instructions draw fresh entropy.
- Realization workers honor `max_simulators` when it is given as a native
  option (`simulator.options` in native requests), as they do the typed setting.
- `noisy_fidelity` and `PrefixCheckpointedSimulator.execute_suffix` decide the
  "T2 clamped to T1" warning from the backend a candidate list resolves to.
  A list such as density matrix then statevector ran exact channels and warned
  all the same, which failed the call under `warnings.simplefilter("error")`.
  `noisy_fidelity` with a candidate list, which it resolves inside the call,
  now warns after the run; every other call still warns before it.

- An exception thrown by a network's shot worker (a stabilizer meeting a T
  gate) terminated the process. `Utils::ThreadsPool` now keeps the first one,
  skips the jobs still queued and rethrows it from `WaitForFinish()`, so
  Python raises `RuntimeError` and a native request returns `native_failure`.
  A native request for a fixed `stabilizer` method whose circuit has a
  non-Clifford gate, after the network's optimizer (`T;T` runs as `S`), is
  rejected before any shot runs with `unsupported_capability`. Estimates and
  disjoint sampling, which run only the gates in their cones, keep the
  simulator's own error.
- Candidate lists were tested at the declared width. One active qubit of a
  40-qubit circuit now runs on a listed density matrix. A requested MPO with a
  lone density-matrix candidate no longer fails with a size overflow.
- `incremental_evolve` drives, and reports, the backend a candidate list
  resolves to, not the requested pair.
- Automatic GPU requests accept an explicit `gpu_device`, and their metadata
  reports the device that ran.
- Executing a network without a simulator no longer creates one. A failed run
  restores the network's state and keeps its simulator.
- Clones, and the noise helpers that run on them, keep settings made directly
  on the network's simulator. Execution clones no longer copy a large register,
  and noisy-run worker budgets count only the registers that stay allocated.
- `noise::NoiseAdd::last_execution()` reports the backend a noisy run used
  (Composer binds it as `NoiseAdd.last_execution()`). It reports nothing for
  a run that executed no network: zero shots, or observables that planning
  resolved.
- With a cost model, a configured candidate list still runs one of its own
  candidates when the model cannot rank the list, chooses nothing, or picks a
  candidate that cannot be created, allocate the register or run the start of
  the circuit (a statevector at 70 qubits falls back to a listed MPO).
- A network simulator created as a stabilizer no longer makes the cost model
  rank stabilizer backends for a non-Clifford circuit.
- A configured list whose candidates cannot run reports the first failure, in
  any order. Before, with QuEST not loaded, `[density matrix, QuEST]` (when the
  density matrix could not hold the register) and `[stabilizer, QuEST]` (for a
  non-Clifford circuit) ran the network's own simulator, outside the list.
- A zero-shot `RepeatedExecute` or `RepeatedExecuteOnHost` runs nothing and
  leaves the network's simulator, with its register and state, as it was. It
  reset them before.
- `Schedulers::ExecuteJob` keeps what its host network threw (`error`) instead
  of terminating the worker thread, so a scheduler can report it.
- A network that has a scheduler is freed when its last reference goes. The
  scheduler, which the network owns through its controller, held the network
  strongly, so neither was ever destroyed. `IScheduler` now holds it weakly, and
  `GetNetwork()` returns null once the network is gone.
- Selection never runs a listed stabilizer for a non-Clifford circuit: it
  counts as a failed candidate, after the others. When it is the only reason
  a list cannot run, the error is a runtime error, like the stabilizer's own
  rejection of a non-Clifford gate (Python `RuntimeError`, request API
  `native_failure`). The capabilities' `automatic_selection` states this rule
  and the first-failure rule. NetQASM and discrete-event
  networks, which do not run the circuit's start while selecting, installed it
  and failed only in the shots, reporting that error instead of the first
  candidate's. Selection also moves on when a candidate cannot run the start of
  the circuit, as it does when one cannot allocate the register.
- A run that throws leaves the network's simulator with the backend and
  creation width it had. NetQASM and discrete-event networks kept the backend
  selection had installed (a retry with automatic selection off then ran on
  it), and a simple network kept a cleared register. A simulator the failed run
  did not touch stays as it is, and an MPI distributed one is re-created only
  when the run left none, since that is collective across ranks.
- Seeded or exact-channel noise turns off the cost model on its execution
  clones (`SetCostModelEnabled`) instead of pinning one backend, so a listed
  candidate that fits (an MPO or MPS where a density matrix cannot) still
  runs.
- Noisy fidelity tests candidates on the register it evaluates: a terminal
  measurement on an otherwise unused qubit no longer rejects a listed density
  matrix. Its backend probe no longer outlives the first realization.
- Realization workers are sized for the largest register a candidate list
  may need, for the crosstalk spectators injection adds, and on networks that
  run on their whole layout. Noisy expectation values (`NoiseAdd` and
  `EstimateNoisy`) also count the idle qubits an observable names, which the
  host executor allocates.
- A whole-network `Execute()` on a NetQASM or discrete-event network under
  automatic selection starts from |0>, as on a simple network: only fixed
  selection continues a prepared state.
- Removing a network option keeps the settings made directly on its
  simulator.
- Distributed request metadata describes the placement of the register that
  ran.

## [0.3.13] - 2026-11-05

### Added

- The native request API (and so the local server and QRMI) reaches the newer
  Python features:
  - `adjoint_expectation_values`, `adjoint_jacobian` and `adjoint_vjp` run
    `AdjointProgram` on the CPU statevector, with Pauli, weighted-sum and
    probability readouts, batched `parameter_rows` and VJP `cotangents`.
  - `mirror_fidelity` accepts `observables` and returns their expectations on
    the mirror state, as Python's `mirror_fidelity(observables=...)` does.
  - Instruction arrays accept `rxx` and `rzz` (expanded as in QASM), `noiseless`
    on gates, `readout_error` on measurements (symmetric or asymmetric), and
    `pauli_channel`. Mixed-state methods apply Pauli channels exactly; pure-state
    methods sample them per realization from a trajectory `noise` block, whose
    `channels` may then be omitted.
  - Capabilities list the instruction format (`instructions`) and the adjoint
    operations (`adjoint`), so clients can detect these features.
  - An adjoint request whose state would exceed the machine's memory fails with
    `insufficient_resources` and the reason.
- `NoiseModel.native_channels(num_qubits, include_readout=True)` returns a Python
  noise model as the `channels` of a native request's `noise` block, built from
  its recorded setter calls, so the same model runs through the native API, the
  local server and QRMI. Channels on qubits beyond `num_qubits` are left out, a
  later setting replaces an earlier one on the same channel and targets, and
  `include_readout=False` drops readout errors for estimates, which reject them.
  A model that re-sets T1 around thermal relaxation can depend on the order of
  those calls, which the channels do not keep, and the native request then
  rejects it.

## [0.3.12] - 2026-11-03

### Added

- GPU Pauli propagation takes `pp_memory_limit_bytes`, a memory budget (default
  90% of available GPU memory), and `pp_max_fused_gates`, the largest fused block
  (1–256, default 64; one disables fusion). `pp_workers` (1–64 on GPU, default
  one) and `pp_sampling_cache_nodes` (default 8192, zero disables caching) now
  apply to the GPU backend as well as QCSim.

### Fixed

- Unseeded calls no longer read hardware entropy for every simulator they build.
  A `simple_estimate`, `simple_execute` or `get_statevector` call constructed
  `std::random_device` about 13 times; on x86 Linux each one executes RDSEED,
  which all cores share, so a small-circuit call cost about 0.5 ms and parallel
  processes slowed each other down. Entropy is now drawn once per process, and
  again in a forked child. A small-circuit call takes about 45 µs, and 8
  concurrent processes take about 65 µs per call instead of 4.3 ms. Seeded
  results are unchanged.

## [0.3.11] - 2026-11-01

### Changed

- Result dictionaries report `simulator`, `method` and `cluster_methods` as
  `SimulatorType` and `SimulationType` members instead of bare integers, so
  `print(result["simulator"])` shows `SimulatorType.QCSim`. Both enums are now
  integer enums, so the members still compare equal to the old values and
  `result["method"] == 0` keeps working.
- The Python documentation moved from the Doxygen site to a new site at the
  documentation root, with a user guide, examples and API reference whose code
  examples run when the site is built. The C++ reference is now under `/cpp/`,
  and the old C++ and Python guide URLs redirect.
- macOS wheels need macOS 15 or later, up from 14, because GitHub retired its
  macOS 14 build machines. They remain Apple Silicon (arm64) only.

### Fixed

- Docstrings in the Python bindings and `maestro.sinter` that contained text such
  as `|0>` or `<psi|phi>` no longer produce reStructuredText warnings and errors
  in the generated API reference.

## [0.3.10] - 2026-10-30

### Added

- The QASM parser accepts qelib1.inc's `rzz` and `rxx`, expanding them into `cx`,
  `rz`, `cx` (between `h` gates for `rxx`), so the gates no longer need
  decomposing before they reach Maestro.
- `maestro.sinter` runs Stim's own noise. `DEPOLARIZE1/2`, `X/Y/Z_ERROR` and
  `PAULI_CHANNEL_1/2` translate to the new `QuantumCircuit.pauli_channel`, and
  measurement flips such as `M(p)` to the new `measure(..., readout_error=p)`, so a
  noisy Stim circuit such as SI1000 needs no `NoiseModel`. Pure-state and MPS
  backends draw one Pauli per noise realization; density-matrix and MPO backends
  apply the channel exactly. `E` and heralded noise still raise.
- `MaestroCompiledSampler.sample_measurements(shots, seed=None)` returns the raw
  measurement record.
- `MaestroSinterSampler(noise_model=...)` also accepts a picklable
  `task -> NoiseModel` callable, so one sampler serves a noise-strength sweep.
- `QuantumCircuit.h/s/sdg(..., noiseless=True)` exempts a basis change from a
  NoiseModel's gate noise.

### Changed

- **Breaking:** `set_coherent_depolarizing` (and `set_all_coherent_depolarizing`,
  `set_coherent_strength`) is now isotropic: it rotates by ε = 2·arcsin(√p) about a
  body diagonal (±1, ±1, ±1)/√3, whose Pauli twirl is exactly DEPOLARIZE1(p). It was
  a Z rotation, so Z-basis logicals never saw it. `set_coherent_dephasing` keeps the
  old behaviour.
- Coherent setters replace only the component they name, so
  `set_coherent_bit_flip` followed by `set_coherent_dephasing` keeps both axes.
- **Breaking:** `MaestroSinterSampler` raises ValueError when no decoder resolves.
  Under `sinter.collect`, `task.decoder` is the `custom_decoders` key; the key
  `"maestro"` used to mean "undecoded" silently. Pass `decoder="pymatching"`, or
  `decoder="vacuous"` for the undecoded rate.
- The basis changes `maestro.sinter` inserts for `RX`, `RY`, `MX`, `MY`, `MRX` and
  `MRY` are noiseless, so a NoiseModel adds gate noise only where Stim has gates.
  `CLEAN_CIRCUIT_API_VERSION` is now 2.
- A NoiseModel's readout error composes with a measurement's own readout error
  instead of replacing it.

### Fixed

- Noise-model call logs record only successful setters and snapshot mutable
  arguments, preserving their configured values during pickle and call-log replay.
- Conflicting T1 and thermal-relaxation settings are rejected before changing the
  noise model, including uniform T1 updates across multiple qubits.
- `NoiseModel` setters accessed on an instance keep their docstrings.
- The docstrings of `set_2q_depolarizing` (Stim's DEPOLARIZE2, after any 2-qubit
  gate on the pair) and `set_2q_gate_depolarizing` (independent single-qubit
  depolarizing) now say how they differ.

## [0.3.9] - 2026-10-28

### Added

- `mps_routing_strategy` for CPU MPS/MPO automatic swap routing. The default
  `"legacy"` preserves the existing routing behavior; opt-in `"combined"` uses
  bounded forecasts from live tensor ranks when automatic lookahead is zero.
  Combined prepares its gate table on first use and shares prepared immutable
  metadata between clones. It has measured runtime and finite-cap accuracy
  tradeoffs, so it is not selected automatically. Existing optimization thresholds,
  explicit lookahead settings, initial layouts, and GPU routing are preserved.

### Changed

- CPU MPS/MPO setup and cloning reuse valid fusion routing metadata, avoiding
  repeated preparation while keeping each clone's execution state independent.
- x86 builds with GCC and Clang pass `-ffp-contract=off`, so the compiler no longer
  fuses multiplies and adds on its own. Serial and multithreaded runs now give
  bit-identical results with GCC 15; floating-point results can differ from 0.3.8 in
  the last bits.

### Fixed

- Concurrent first calls from several threads no longer fail with
  `Failed to create simulator handle`. The library instance is now initialised once,
  and threads that arrive during initialisation wait for it. 0.3.8 exposed the race by
  creating simulator handles with the GIL released.
- Source builds find OpenBLAS on systems whose OpenBLAS CMake package lists a library
  that does not exist, such as Ubuntu 26.04, by falling back to `FindBLAS`.

## [0.3.8] - 2026-10-26

### Added

- Adjoint differentiation engine (`AdjointProgram`) supporting exact Jacobians,
  Vector-Jacobian Products (VJP), and batched expectation values for parametrized
  statevector circuits.
- Probability readouts for `AdjointProgram`.
- Observable clustering with configurable lightcone size budget (`cluster_budget`)
  to group commuting observables during expectation value evaluation.
- Added `observables` parameter to `mirror_fidelity` for expectation-based mirror
  fidelity computations, preserving state truncation.
- The QASM parser accepts qelib1.inc's `u0`, a parametrised idle that adds no operation.
- Accepted `seed` as an alias for `noise_seed` in noise execution helpers.

### Changed

- MPS/MPO swap routing improved with a multi-policy rollout portfolio, adaptive
  lookahead depth, and Schmidt-rank-based bond growth estimations derived from gate
  unitaries instead of fixed upper bounds.
- The MPS initial-layout search keeps the circuit's qubit order unless another layout
  is predicted to be at least four times cheaper (`MPSDummySimulator::setMinLayoutGain`).
  MPO layouts are unchanged.
- Circuits are compacted to continuous qubit indices in ascending order, not in order of
  first use. Seeded samples of circuits that first touch their qubits out of order can
  differ from earlier releases; their distributions do not.
- Worker threads in the shot execution pool are now retained between successive
  executions instead of being respawned each run.
- Trajectory execution thread counts for large states are capped at QCSim's team size.
- Prebuilt Windows dependencies and `abi3` wheel builds for faster CI.
- Updated `qcsim` dependency pin.

### Fixed

- Two race conditions in the persistent worker thread pool.
- MPS QFT at 64 qubits took 20 s instead of 0.2 s and truncated: the layout search
  scrambled the qubit order, and whether a run recovered depended on its random seed.
- macOS compilation errors from `qubit_t` and `size_t` type differences, and mixed-type
  template deduction in `Sampling.cpp`.
- Adjoint differentiation guarded against physical memory exhaustion and cgroup limits
  on Linux and Windows, with validation for cotangent shapes and qubit ranges.
- Potential crash during test shutdown caused by duplicate simulator factory globals.
- Single-qubit GPU tensor estimates defaulting to statevector backend.
- Missing GPU device metadata for identity-only expectation estimates.

## [0.3.7] - 2026-10-19

### Added

- `Circuit::RemoveEndMeasurements`, exposed in Python as `QuantumCircuit.remove_end_measurements`.

### Changed

- Expectation estimation strips terminal measurements before execution, across the
  Python, native request and noisy estimation paths.

### Fixed

- `get_statevector` and `get_probabilities` lost amplitudes or swapped qubit order for
  circuits that leave lower-indexed qubits untouched; `x(1)` alone returned `[0, 0]`.

## [0.3.6] - 2026-10-12

### Added

- Automatic parity reduction transform (`ParityReductionTransform` / `parity_reduction`)
  for observable estimation, reducing active qubit count by exploiting Z2 symmetries (#40).
- Automatic causal-cone reduction transform (`CausalConeReductionTransform` / `causal_cone_reduction`)
  for observable estimation, stripping non-causal operations and spectator qubits (#39).
- Pre-execution transform configuration fields in `SimulatorConfig`: `causal_cone_reduction`
  and `parity_reduction`.
- Batched tensor expectations across public C and Python APIs.
- Native diagnostic capabilities and build metadata reporting.
- Modular nanobind Python bindings split into translation units under `bindings/python/` (#38).
- Workflow input option in GitHub Actions to conditionally run the complete test suite.

### Changed

- QCSim trajectory performance improvements, defaulting to per-shot execution.
- Improved reproducible sampling across QCSim backends.
- C++ codebase organization: grouped Maestro headers into functional subfolders and
  normalized native source filenames to `UpperCamelCase`.
- Optional, path-configurable Composer integration.
- Expanded `README.md` with feature overview, Python quickstart, and HPC execution guide.
- Updated Python reference documentation for pre-execution transforms and reduction config options.

### Fixed

- Restored simulator validity retention before execution for Composer compatibility.
- Trajectory threading and terminal density sampling dispatch.

### Dependencies

- Updated QCSim pin to `217c60953795` with improved extended stabilizer and Pauli propagation
  simulators and additional non-Clifford gates.

## [0.3.5] - 2026-10-02

### Added

- Gate fusion for the QCSim and GPU backends, controlled by `gate_fusion`
  in `SimulatorConfig` and exposed through the simulator, network, C and
  native request interfaces with fusion statistics.
  `SimulatorConfig.gate_fusion` is optional: `None` means unset, and
  `GetConfiguration("gate_fusion")` then reports `"auto"`.
- Native MPO queries on the QCSim and GPU backends: bit-vector probabilities,
  density matrix elements, dense density-matrix output, complex Pauli
  expectations and local operators `A rho A†`, through `IState`, the C
  interface, the Python bindings and the native request API.
- `trim()` and `recanonicalize()` for matrix-product states, and the `trim`
  and `recanonicalize` maintenance actions for MPS in the request API.
- Swap optimization (look-ahead routing) for MPOs, and
  `disable_optimized_swapping` and `lookahead_depth` for MPO requests.

### Changed

- **Breaking:** the Python methods `trim_mpo` and `recanonicalize_mpo` are
  renamed `trim` and `recanonicalize`; they now work on MPS as well as MPO.
- When `gate_fusion` is not set, QCSim statevectors below 11 qubits and density
  matrices below 5 qubits run unfused, as fusion is slower there. An explicit
  `true` or `false` still forces fusion on or off at any size.
- MPO `max_bond_dimension` accepts zero for unlimited, and the trace-restore
  and hermitize options now apply to GPU MPO too.
- `precision` and `use_double_precision` are aliases kept in sync. Qiskit Aer
  honours single precision for initialization and state export, and the
  network no longer forces single precision.
- Faster CPU fused circuits, from the vectorized dense gate kernels and a
  cheaper fusion cache.
- The GPU diagnostics operation accepts an MPS for maintenance. An MPS reports
  no diagnostics by default.

### Fixed

- Circuit layering no longer moves a measurement ahead of an earlier write to
  the same classical bit, or ahead of a conditional gate still reading it.
  Routed MPS/MPO runs returned wrong distributions for circuits that write a
  bit twice.
- Single-shot network calls keep the shot's classical bits when the executed
  circuit is narrower than the network allocation; `ExecuteOnHost` reported all
  zeros.
- MPS look-ahead routing survives gate fusion, so fused MPS circuits with
  mid-circuit measurements no longer fall back to local routing.
- `FlushSimulator` waits for queued GPU statevector and density-matrix work, and
  fusion boundaries no longer stall the GPU.
- Multithreading flags are forwarded to QCSim MPS and MPO simulators.
- Tensor network clones are isolated from the original.
- GPU, distributed GPU, Aer and composite simulators ignore a precision set
  after initialization instead of throwing. A new precision takes effect after
  `Clear` and the next `Initialize`.
- CI build installs apt packages after refreshing the package index.

### Dependencies

- QCSim pin bumped to 1edb647: vectorized dense gate kernels, MPS
  recanonicalization fixes, MPO long-chain scaling, MPS sampling and input
  validation fixes, and Windows compile fixes.

## [0.3.4] - 2026-09-26

### Changed

- **Breaking:** `SimulatorConfig` takes keyword arguments only and has one name
  per option, in Python and in the native JSON API:
  - `use_double_precision` → `precision` (`"single"` or `"double"`, Qiskit Aer
    and the GPU backends)
  - `mps_measure_no_collapse` / `mps_sample_measure_algorithm` → `mps_sampling`
    (`"probabilities"` or `"apply_measure"`)
  - `{mps,mpo,tensor_network}_use_gesvd{,j,p,r}` → `mps_svd_solver`,
    `mpo_svd_solver`, `tensor_network_svd_solver` (`"gesvd"`, `"gesvdj"`,
    `"gesvdp"` or `"gesvdr"`)
  - `pp_pauli_weight_threshold` → `pp_max_pauli_weight`
  - `pp_steps_between_trims` / `pp_steps_between_deduplications` →
    `pp_gates_between_trims` / `pp_gates_between_deduplications`
- **Breaking:** the noisy execution and estimation functions take `noise_seed`
  instead of `seed`, and `config` now comes before `shots`/`noise_realizations`.
  `noise_seed` must fit in 32 bits; when it is unset, the low 32 bits of
  `config.seed` are used. Zero shots or zero realisations are rejected.
- **Breaking:** `NoiseModel.add_correlated_ou_band` is renamed
  `set_correlated_ou_band`.
- Pauli propagation deduplicates every 10 operations when
  `pp_gates_between_deduplications` is unset. Deduplication alone leaves
  results unchanged; an explicit cadence still takes precedence.

### Fixed

- Pickled noise models keep their correlated OU bands.
- Each noise realisation gets its own seed.
- Qiskit Aer ignores configuration settings it rejects instead of throwing, and
  no longer records them, so a cloned simulator does not replay them and they
  cannot change its reported simulation type.
- GPU Pauli propagation applies its settings after creating the native state,
  so thresholds and cadences take effect. A deduplication cadence also sets the
  truncation cadence unless one is given.

## [0.3.3] - 2026-09-24

### Fixed

- Linux wheels import again. The 0.3.2 wheels failed with
  `ImportError: libgfortran-83c28eba.so.5.0.0` because the bundled OpenBLAS
  could not locate its own bundled dependencies.
- Distributed expectation queries reset reused simulators before a new circuit,
  preventing state from leaking between Composer noise realizations when
  automatic simulator selection is disabled.
- Distributed reset splitting preserves target states and execution delays.
- Host mapping selects the current circuit even when its qubit IDs already fit
  the host, avoiding stale or missing circuits in Composer's NetQASM path.
- Python `coherent_execute` now seeds measurement execution from the public seed
  unless `SimulatorConfig.seed` overrides it, and derives a separate simulator
  stream for each realization.
- Direct simulator `Configure("seed", ...)` calls seed readout randomness as well
  as quantum sampling. Reapplying the same seed restarts both streams.
- A reset with no later measurement on its qubit is no longer dropped by the
  terminal-measurement execution path. Expectation values and state queries
  previously ignored such resets, so sampled T1/thermal-relaxation noise after
  the last gate had no effect on `noisy_estimate_montecarlo` or native
  `estimate` requests on pure-state methods.
- Python noisy execution and estimation (`noisy_execute`,
  `noisy_estimate_montecarlo`, `noisy_fidelity`, and the `coherent_*` and
  `full_noise_*` variants) fall back to `SimulatorConfig.seed` for noise injection when no `seed`
  argument is given, matching the native JSON API. Previously a configured
  simulator seed alone did not make the injected noise reproducible.
- Python `noisy_estimate_montecarlo` and `full_noise_estimate` use a separate
  simulator seed for each realization. Resets of entangled qubits now sample
  independent collapse outcomes while remaining reproducible from a public
  seed or `SimulatorConfig.seed`.

### Changed

- QCSim pinned to `3ea2ea1`, which seeds unseeded MPS/MPO simulators with
  `std::random_device` entropy as well as the clock.

### Removed

- Removed `NoiseAdd::apply_readout_error_to_counts` (`MAESTRO_NOISE_ADD_VERSION`
  is now 4). Attach readout rates with `noise::attach_readout_error` before
  execution, or use the noisy/full execution helpers. Composer must be updated
  together with Maestro to remove its bindings to this method.

## [0.3.2] - 2026-09-18

### Added
- **Native Qiskit Aer Integration**: Enabled Qiskit Aer backend by default in CMake (`ENABLE_QISKIT_AER=ON`), automatically fetching the fork from `https://github.com/QoroQuantum/qiskit-aer` and linking against OpenBLAS. Exposed `SimulatorType.QiskitAer` and `SimulatorType.CompositeQiskitAer` in the Python bindings.

### Fixed
- Native JSON requests accept sampled thermal relaxation with `T1 < T2 <= 2*T1`, using effective `T2 = T1` with a warning and approximation metadata, matching Python. Exact density-matrix/MPO execution preserves calibrated T2.
- Native readout noise applies at measurement time, including conditional measurements and noisy outcomes consumed by classical control.
- Native measurement/readout randomness follows the explicit simulator seed or falls back to `noise.seed`, independently of circuit-noise injection.
- Legacy `SimpleExecute` and `SimpleEstimate` honor `config.seed`, including zero and the full uint64 range, and reject invalid seeds.

### Changed
- Python package version bumped to `0.3.2`.

## [0.3.1] - 2026-09-10

### Added
- **Native Delay & Idle Operation**: Added first-class `Delay` instruction across Circuit IR, Factory, Python bindings (`qc.delay`), and OpenQASM 2/3 parsers with duration validation in seconds.
- **Idle Channel Decoherence**: Introduced idle channel simulation via `set_idle_noise(qubit, t1, t2, excited_population, detuning_hz)` to model thermal relaxation, phase decay, and coherent detuning rotation accumulated over idling intervals.
- **Continuous OU Noise Integration**: Integrated continuous-time Ornstein-Uhlenbeck (OU) dephasing during delays, analytically propagating correlated frequency fluctuations across arbitrary idle durations.
- **Multi-Band OU & 1/f Spectrum Noise**: Added multi-band OU dephasing support (`add_correlated_ou_band`, `set_multi_correlated_ou`, `set_all_multi_correlated_ou`), synthetic 1/f noise generation (`set_1_over_f_noise`), and stationary equilibrium initialization (`stationary_init`).
- **Sinter Integration**: Added `maestro.sinter` module with `MaestroSinterSampler` and `MaestroCompiledSampler` implementing Sinter's sampling interface for Stim-based quantum error correction (QEC) benchmarking.
- **GPU SVD Algorithm Selection**: Added configuration parameters in `SimulatorConfig` to select specialized GPU SVD solvers (`gesvd`, `gesvdj`, `gesvdp`, `gesvdr`) for MPS, MPO, and Tensor Network backends.

### Changed
- Python package version bumped to `0.3.1`.


## [0.3.0] - 2026-09-07

### Added
- **GPU Density Matrix Simulator**: Added full density matrix simulation on GPU (`SimulationType.kDensityMatrix` with `SimulatorType.kGpuSim`) for exact mixed-state quantum simulation.
- **GPU Matrix Product Operator (MPO) Simulator**: Added GPU-accelerated MPO simulation (`SimulationType.kMatrixProductOperator` with `SimulatorType.kGpuSim`), supporting non-unitary noise, truncation thresholding, trimming, and recanonicalization.
- **QCSim Extended Stabilizer Simulator**: Added extended stabilizer simulation backend support in QCSim for near-Clifford circuit execution.
- **CPTP Quantum Channels & Exact Noise Models**: Introduced `QuantumChannel` and `QuantumChannelOperation` classes supporting general Kraus representations, along with predefined channels (bit-flip, phase-flip, depolarizing, amplitude damping, phase damping, and thermal relaxation).
- **Deterministic Simulation Seeding**: Exposed `seed` parameter in `SimulatorConfig` and across simulator backends for reproducible stochastic simulations.
- **GPU Device Selection**: Added interface to select the target GPU device for GPU simulator backends.
- **OpenQASM 3 Support**: Added OpenQASM 3 import and export capabilities.
- **Documentation Rework**: Restructured Python API documentation into dedicated guides for backends, HPC execution, noise simulation, algorithms, and quickstart reference.

### Fixed
- **Bond Dimension Capping & Synchronization**: Configured default MPS and MPO bond dimension to 128 in `GpuState` and GPU plugin to prevent unbounded device memory allocation.
- **Mirror Fidelity Validation**: Added validation in `mirror_fidelity` to raise informative errors if simulation yields zero measurement samples or zero shots instead of failing silently.
- **Pauli Propagation**: Fixed GPU Pauli destructive state hooks and truncation configuration propagation.

### Changed
- Python package version bumped to `0.3.0`.


## [0.2.18] - 2026-08-13

### Added
- Bond dimension tracking per time step in `incremental_evolve`
- Simulators and networks Configuration classes and refactoring

### Fixed
- Misaligned time step guard handling in network evolution

### Changed
- Python package version bumped to `0.2.18`


## [0.2.17] - 2026-08-11

### Added
- **Bond Dimension Callback & Max Bond Dimension Tracking** — exposed maximum bond dimension reached during MPS simulation across `execute`, `estimate`, and `incremental_evolve` Python return dictionaries (`max_bond_dim_reached`)
- Integrated QCSim bond dimension callback support and GPU MPS simulator bond dimension callback
- Added simulator `Configuration` class to standardise parameter delivery across simulator backends

### Changed
- Python package version bumped to `0.2.17`


## [0.2.13] - 2026-05-02

### Added
- **Asymmetric readout error** — `set_readout_error(q, p_meas1_prep0, p_meas0_prep1)`, `set_readout_error_symmetric(q, p)`, `set_all_readout_error(n, p)` for per-qubit classical measurement error modelling. Applied as a post-measurement channel in `noisy_execute` and `full_noise_execute`
- **Two-qubit depolarizing channel** — `set_2q_depolarizing(q1, q2, p)` for correlated 15-Pauli noise applied after CX/CZ gates on specific qubit pairs
- **Gate-type-specific depolarizing** — `set_1q_gate_depolarizing(q, p)` and `set_2q_gate_depolarizing(q, p)` for separate noise rates after single-qubit vs two-qubit gates, with bulk setters `set_all_1q_gate_depolarizing` and `set_all_2q_gate_depolarizing`
- **`qc.noisy_prob(target, nm)`** — readout-corrected path integral probability using first-order analytic expansion (n+1 PI evaluations instead of Monte Carlo)
- Readout error, two-qubit depolarizing, gate-type-specific noise, and `noisy_prob` sections in `python.dox` (Doxygen) and `TUTORIAL.md`
- Complete `NoiseModel` method reference table in both documentation sources

### Changed
- Python package version bumped to `0.2.13`
- Fixed `set_pauli_channel` documentation to use correct binding name `set_qubit_noise`

## [0.2.12] - 2026-04-28

### Added
- **Path Integral simulation backend** — new exact-amplitude simulator (`kPathIntegral`) integrated into the QCSim common interface, supporting amplitudes, measurements, sampling, and Pauli-string expectation values. Exposed through the factory and the `SimulatorConfig(simulator_type="path_integral")` Python API
- **Path Integral Python bindings** — `amplitude_from_zero()` and `amplitude()` methods on `QuantumCircuit` for computing exact transition amplitudes via path integrals
- `IsBranching()` method on all quantum gate types, used by the path integral simulator to identify branching operations
- **Path Integral via Network interface** — `SimpleDisconnectedNetwork` now dispatches path integral jobs; multithreading is disabled for path integral simulators in networks when measurements are only at the end
- **Coherent noise model** — `NoiseModel` now supports deterministic rotation-gate noise injection (Rx/Ry/Rz) alongside stochastic Pauli channels. Coherent angle is derived from error probability via ε = 2·arcsin(√p) to match per-gate infidelity
- Coherent noise setters: `set_coherent_depolarizing()`, `set_coherent_dephasing()`, `set_coherent_bit_flip()`, `set_coherent_rotation()`, `set_all_coherent_depolarizing()`
- **T1 amplitude damping noise** — `set_t1()`, `set_all_t1()`, `set_t1_from_time()` for per-qubit T1 decay with physical time-constant conversion (γ = 1 − e^(−t_gate/T₁))
- **ZZ crosstalk noise** — `set_crosstalk()` for pairwise qubit coupling injection
- **`coherent_execute`** / **`coherent_estimate`** — Python bindings for executing circuits and estimating expectation values with coherent rotation noise
- **`full_noise_execute`** / **`full_noise_estimate`** — combined noise pipeline applying coherent + crosstalk + T1 + Pauli noise in a single call
- Comprehensive test suites: 600+ lines of path integral C++ tests (random circuits, amplitudes, measurements, sampling, Pauli strings), 290+ lines of network simulator tests, 1200+ lines of new Python binding tests covering all noise modes
- Noise simulation and path integral sections in `TUTORIAL.md` with usage examples

### Changed
- `NoiseModel` header expanded to support Pauli, coherent, T1, and crosstalk noise in a unified model — both modes can be configured on the same instance
- `QCSimSimulator` routes all gate types through the path integral backend when `kPathIntegral` simulation type is selected
- `QCSimState` extended with path integral simulator state management, amplitude computation, and measurement support
- Doxygen upgraded to latest version; docs CI workflow updated
- Python package version bumped to `0.2.12`

### Fixed
- Missing `public:` access specifier on `PathIntegralSimulator` class methods
- Include path issues for Linux compilation in network simulator tests
- Compile warnings in `NetworkJob.h` and `SimpleDisconnectedNetwork.h`

## [0.2.11] - 2026-04-20

### Added
- **Python 3.13 and 3.14 wheels** published to PyPI for Linux, macOS, and Windows
- `QasmToCirc.failed()` and `QasmToCirc.get_error_message()` Python bindings for inspecting parser state after a failed parse
- QASM parser: `id` gates and unrecognised no-op instructions are now silently skipped instead of raising

### Changed
- **`SimulatorConfig` struct** — all execution, estimation, and fidelity functions now accept a single `config=maestro.SimulatorConfig(...)` parameter instead of repeating `simulator_type`, `simulation_type`, `max_bond_dimension`, `singular_value_threshold`, `use_double_precision`, `disable_optimized_swapping`, `lookahead_depth`, and `mps_measure_no_collapse` as individual keyword arguments. Create a config once and reuse it across calls.
- Updated all Python examples to use the new `SimulatorConfig` API
- Updated `python.dox` and `TUTORIAL.md` documentation with `SimulatorConfig` usage
- `QasmToCirc.parse_and_translate` now raises `ValueError` carrying the parser error message when QASM input is invalid, instead of returning a bad circuit silently
- Build toolchain: `cibuildwheel` upgraded from `v2.22.0` to `v3.4.1`; default Linux manylinux image moved from `manylinux2014` to `manylinux_2_28` (wheels now require glibc 2.28+, i.e. RHEL 8 / Ubuntu 20.04 / Debian 10 or newer)
- MPS swap optimization: `growthFactorGate` heuristic tuned from `0.7` to `0.65` across QCSim, GPU, MPSDummy, and SimpleDisconnectedNetwork — may shift swap-vs-gate planning decisions on large circuits

### Fixed
- `simple_execute` (QASM variant) was not forwarding `mps_measure_no_collapse` to the simulator
- `noisy_estimate_montecarlo` was not forwarding `mps_measure_no_collapse` to noisy runs
- `mirror_fidelity` returned incorrect values because the circuit optimizer cancelled the mirror's paired gate/adjoint operations before execution. Circuit optimization and MPS swap optimization are now disabled for the mirror run, and non-gate operations (e.g. measurements) are skipped during the adjoint reverse pass
- `SampleCountsMany` on the Qiskit Aer MPS backend returned bits in ascending-qubit-index order rather than the caller-requested qubit order, silently misaligning outcomes. Bits are now remapped to match the caller order (consistent with the statevector backend)
- `singular_value_threshold` values below ~1e-4 were truncated to `0` when serialized to the MPS backend (via `std::to_string`'s default 6-digit precision), effectively disabling entanglement truncation. Serialization now uses `max_digits10` (17 significant digits)

## [0.2.10] - 2026-04-16

### Added
- **Noise simulation API** — `NoiseModel` class for per-qubit Pauli noise channels (depolarizing, dephasing, bit-flip, custom)
- **`noisy_estimate`** — analytical Pauli channel damping with zero simulation overhead for fast ansatz noise screening
- **`noisy_estimate_montecarlo`** — gate-by-gate Monte Carlo noisy estimation for accurate depth-dependent noise simulation
- **`noisy_execute`** — Monte Carlo shot-based noisy circuit execution with batched noise realizations
- Noise model helpers: `set_depolarizing`, `set_dephasing`, `set_bit_flip`, `set_pauli_channel`, `set_all_depolarizing`
- Comprehensive noise test suite (25 tests covering NoiseModel, analytical damping, Monte Carlo estimation, and execution)
- Noise simulation section in TUTORIAL.md with usage examples and parameter reference

### Changed
- Default `lookahead_depth` changed from `20` to `-1` (auto-tuning) to prevent hangs on larger MPS circuits

### Fixed
- MPS swap optimization hang on larger circuits caused by hardcoded `lookahead_depth=20` bypassing the C++ auto-tuning heuristic

## [0.2.7] - 2026-03-27

### Added
- **Inner product** — compute ⟨ψ₁|ψ₂⟩ between two circuits via `ProjectOnZero` (`maestro.inner_product(circ_1, circ_2)` and `qc.inner_product(other)`)
- Python documentation for `inner_product` in `python.dox`
- Comprehensive test suite for inner product (9 tests covering identical, orthogonal, parametric, MPS, and phase-difference cases)

## [0.2.6] - 2026-03-25

### Added
- **`ProjectOnZero`** — efficient ⟨0|ψ⟩ projection for all simulator backends (QCSim MPS, GPU MPS, statevector, composite)
- `ExecuteOnHostProjectOnZero` network-level method with qubit remapping support
- `ExecuteOnHostAmplitudes` with proper qubit remapping for statevector extraction
- **Mirror fidelity** — `maestro.mirror_fidelity()` and `qc.mirror_fidelity()` with shot-based and exact statevector modes
- **Statevector access** — `maestro.get_statevector()` and `qc.get_statevector()` Python bindings
- **Probability access** — `maestro.get_probabilities()` Python binding
- MPS swap optimization with lookahead heuristics and initial qubit mapping
- Classically controlled gate support for MPS lookahead swap optimization
- Improved QCSim MPS sampling for partial qubit measurements
- ProjectOnZero C++ tests across all simulator backends

### Fixed
- Linux GPU library compilation (missing include)
- MPS optimization test adjusted from 20 to 12 qubits for stability

## [0.2.5] - 2026-03-18

### Added
- **Windows wheel support** — pre-built wheels for Windows AMD64 (Python 3.10, 3.11, 3.12) published to PyPI
- vcpkg-based dependency management for Windows CI builds
- Dry-run Windows CI workflow

### Fixed
- Eigen type mismatch between Windows and Linux (`Eigen::Index` → `long long int`)
- OpenMP configuration on Windows
- Compile warnings in MPS simulator and QCSim

## [0.2.4] - 2026-03-12

### Changed
- Split Python version builds into separate CI matrix elements for faster Windows builds
- Code styling and minor CI workflow improvements

## [0.2.3] - 2026-03-07

### Added
- Exposed setting the initial qubits map from the Python API
- MPS swap cost optimization with improved heuristics

### Fixed
- Linux wheel repair (`auditwheel`) patching for `libmaestro` linkage
- rpath configuration (`$ORIGIN`) for reliable library resolution in wheels

## [0.2.2] - 2026-03-01

### Fixed
- Bundled excluded `libmaestro` shared library with Python wheel
- macOS build issues

## [0.2.1] - 2026-02-25

### Fixed
- PyPI package metadata issue
- Version bump for initial stable release

### Added
- **Python bindings** via nanobind with `QuantumCircuit` model and GPU support
- **PyPI distribution** with `scikit-build-core` and `cibuildwheel` for Linux & macOS
- **Pauli propagator simulator** — CPU and GPU implementations with non-Clifford gate decomposition
- **Extended stabilizer simulator** with support for > 64 qubits
- **QuEST simulator** integration with factory function and tests
- **GPU stabilizer simulator** exposed through the library API
- **Rydberg atom array** simulation examples (adiabatic preparation, phase diagrams, spatial correlations)
- MPS parameters passthrough in the `SimpleExecute` flow
- Expectation value estimation via Python (`SimpleEstimate`)
- Maestro executable support for new simulators (Pauli propagator, extended stabilizer, QuEST)
- Double-precision toggle from Python bindings
- ccache support for faster rebuilds
- Doxygen documentation GitHub Actions workflow

### Changed
- Refactored GitHub Actions CI workflow for better dependency caching
- Build system configured for PyPI distribution (rpath, install targets)
- Improved GPU precision handling with placeholder params

### Fixed
- macOS OpenMP/install build issues
- Linux GPU compilation errors
- Circuit distribution crash when no distributor is present in disconnected networks
- Build warnings suppressed for third-party dependencies

## [0.1.0] - 2026-01-18

### Added
- **Core simulation engine** with multi-backend support (QCSim statevector, MPS tensor network, Qiskit Aer, Clifford)
- **Composite simulator** for automatic circuit distribution across backends
- **GPU tensor network simulator** with statevector and stabilizer support
- Maestro shared library (`libmaestro`) with `SimpleExecute` JSON/QASM API
- Maestro standalone executable with command-line interface
- QASM 2.0 parser (string → circuit conversion) with standard gate support
- Expectation value estimation framework
- Network-based job scheduling and execution
- OpenMP parallelization with SIMD (AVX2/FMA) acceleration
- Boost serialization support
- Doxygen API documentation with GitHub Pages deployment
- GitHub Actions CI (Ubuntu build + test)
- Pre-commit hooks with clang-format code formatting
- `CITATION.cff`, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `INSTALL.md`

[Unreleased]: https://github.com/QoroQuantum/maestro/compare/v0.3.20...HEAD
[0.3.20]: https://github.com/QoroQuantum/maestro/compare/v0.3.19...v0.3.20
[0.3.19]: https://github.com/QoroQuantum/maestro/compare/v0.3.18...v0.3.19
[0.3.18]: https://github.com/QoroQuantum/maestro/compare/v0.3.17...v0.3.18
[0.3.17]: https://github.com/QoroQuantum/maestro/compare/v0.3.16...v0.3.17
[0.3.16]: https://github.com/QoroQuantum/maestro/compare/v0.3.15...v0.3.16
[0.3.15]: https://github.com/QoroQuantum/maestro/compare/v0.3.14...v0.3.15
[0.3.14]: https://github.com/QoroQuantum/maestro/compare/v0.3.13...v0.3.14
[0.3.13]: https://github.com/QoroQuantum/maestro/compare/v0.3.12...v0.3.13
[0.3.12]: https://github.com/QoroQuantum/maestro/compare/v0.3.11...v0.3.12
[0.3.11]: https://github.com/QoroQuantum/maestro/compare/v0.3.10...v0.3.11
[0.3.10]: https://github.com/QoroQuantum/maestro/compare/v0.3.9...v0.3.10
[0.3.9]: https://github.com/QoroQuantum/maestro/compare/v0.3.8...v0.3.9
[0.3.8]: https://github.com/QoroQuantum/maestro/compare/v0.3.7...v0.3.8
[0.3.7]: https://github.com/QoroQuantum/maestro/compare/v0.3.6...v0.3.7
[0.3.6]: https://github.com/QoroQuantum/maestro/compare/v0.3.5...v0.3.6
[0.3.5]: https://github.com/QoroQuantum/maestro/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/QoroQuantum/maestro/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/QoroQuantum/maestro/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/QoroQuantum/maestro/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/QoroQuantum/maestro/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/QoroQuantum/maestro/compare/v0.2.18...v0.3.0
[0.2.18]: https://github.com/QoroQuantum/maestro/compare/v0.2.17...v0.2.18
[0.2.17]: https://github.com/QoroQuantum/maestro/compare/v0.2.13...v0.2.17
[0.2.13]: https://github.com/QoroQuantum/maestro/compare/v0.2.12...v0.2.13
[0.2.12]: https://github.com/QoroQuantum/maestro/compare/v0.2.11...v0.2.12
[0.2.11]: https://github.com/QoroQuantum/maestro/compare/v0.2.10...v0.2.11
[0.2.10]: https://github.com/QoroQuantum/maestro/compare/v0.2.7...v0.2.10
[0.2.7]: https://github.com/QoroQuantum/maestro/compare/v0.2.6...v0.2.7
[0.2.6]: https://github.com/QoroQuantum/maestro/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/QoroQuantum/maestro/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/QoroQuantum/maestro/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/QoroQuantum/maestro/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/QoroQuantum/maestro/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/QoroQuantum/maestro/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/QoroQuantum/maestro/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/QoroQuantum/maestro/releases/tag/v0.1.0
