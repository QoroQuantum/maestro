# GPU integration performance checks

Use the same CUDA device, QCSim revision, compiler, Release flags and Python
environment for both builds. Pin the simulator and record the plugin revision
separately. Check the libraries loaded by the process when testing a staged
package. For a comparison of Maestro changes alone, use the same plugin.
For the end-to-end comparison below, each build used its matching plugin.

Run from an environment importing the build under test. The script warms each
case, verifies the backend and shot total and emits each timing in milliseconds.

```sh
python tests/gpu_integration_performance.py --case dense --case collapse --case routing --repeat 3
python tests/gpu_integration_performance.py --case noise --case trajectories --case accuracy --repeat 3
```

## Plugin deployment

Build and deploy the GPU plugin with the checked scalar measurement changes
through `be0f95e` before updating Maestro. For a local checkout with an existing
Release build, run the following command from the Maestro repository.

```sh
cmake --build ../maestro-gpu-simulators/build --target maestro_gpu_simulators --parallel 4
```

Restart processes that have already loaded the plugin. On Linux, check the
path of `libmaestro_gpu_simulators.so` in `/proc/<pid>/maps` after the first
GPU call. Older plugins still run written-order measurements correctly, but
can pay the cost of a bulk measurement for every single site. Compare
`--case collapse` with the same build and both plugins to isolate that cost.

The noise benchmark includes GPU Pauli depolarizing noise with both automatic
and 64 explicit realizations. Compare those rows with equal shot counts.
Both should use exact channels on a current plugin. They share the same
deterministic evolution cost even though they report different schedules.

## Local comparison

Medians of three runs on one RTX 5090, with GCC 13, Release
(`-O3 -DNDEBUG` for both Maestro libraries), Aer enabled and QCSim
`98055d3`. The baseline was Maestro `6e36a20` with GPU plugin `ab79734`.
The integration used the execution changes through `7fc0988` with plugin
`be0f95e`. These measurements describe the circuits in the script. Hardware,
driver scheduling and gate mix affect the crossover for tiling.

| Circuit | main (ms) | Integration (ms) |
| --- | ---: | ---: |
| FP64 statevector, 24 qubits, brickwork | 33.4 | 33.4 |
| FP64 statevector, 26 qubits, brickwork | 108.7 | 116.7 |
| FP64 statevector, 25 qubits, shuffled | 64.0 | 61.1 |
| FP32 statevector, 26 qubits, brickwork | 45.3 | 36.9 |
| FP64 density matrix, 12 qubits | 51.2 | 38.2 |
| Statevector, mid-circuit, six final sites, written order | 119.7 | 99.7 |
| MPS, mid-circuit, six final sites, automatic order | 1540.8 | 787.9 |
| Statevector, six qubits, T1, 128 independent trajectories | 870.0 | 160.3 |
| MPS, six qubits, T1, 128 independent trajectories | 2385.2 | 1341.9 |
| Statevector, six qubits, T1, 2000 shots, 64 requested | 642.6 | 2645.9 |
| Statevector, twelve qubits, T1, 1000 shots, 64 requested | 749.3 | 1803.5 |
| MPS, six qubits, T1, 2000 shots, 64 requested | 4468.1 | 21350.0 |

On the 26-qubit FP64 case, explicitly selecting the plugin threshold
(`gpu_tile_qubits=-1`) took 151.3 ms and explicitly disabling tiling took
108.7 ms. The latter uses the same path as the new default. Retest both
overrides with representative circuits before changing defaults on other GPUs.

### Follow-up checks

With the same Release settings and GPU, the six-qubit, 256-shot Pauli
depolarizing case took 2,273 ms with 64 explicit realizations on Maestro
`1221b9b`. After sharing deterministic evolution it took 167 ms, compared
with 172 ms in automatic mode. These are medians of two and four timings,
respectively, using the same GPU plugin revision. The explicit request
still reports 64 realizations.

For the MPS comparison, alternate the two builds in both orders with the
same plugin (`be0f95e`). With fusion off, 256 shots and shuffled pairs, the
median times over ten runs differed by at most 1.5% for widths 6, 8, 10 and
12 (depths 5, 5, 7 and 5). With automatic measurement order, measuring the
last group of five or six sites in the six-qubit collapse benchmark took
344 and 254 ms for 100 shots, against 402 and 419 ms on `main`. These
measurements do not establish a general crossover for short chains.

For legacy C calls, reuse a two-qubit QCSim statevector handle and issue
`SimpleExecute` with 16 shots on a measured Bell pair or `SimpleEstimate`
with `ZZ` on the unmeasured pair. Include `FreeResult` in the timing. After
25 warmups, take the median of seven groups of 500 calls. In three launches
per build, the median per-call times on `main` were 82 and 72 µs. The
corresponding times after skipping absent settings were 87 and 76 µs.

### Damping and setup costs

The last three rows measure different amounts of work. The baseline shared
64 sampled reset realizations. The integration uses a state-dependent Kraus
trajectory per shot. Compare equal trajectory counts separately and check the
reported effective count. For two Hadamards with damping probability 0.5
after each, the exact probability of one is 0.07322. In 2048 shots, the
statevector and MPS estimates changed from 0.1206 and 0.1333 to 0.0835 and
0.0767. Repeating the same seed measures runtime variation only.

To inspect setup in Nsight Systems, warm the plugin, then capture just one
six-qubit, two-layer T1 call with 32 shots and eight requested realizations.
Count CUDA runtime calls within that range. From the pre-fix integration
(`6e0f61a`) to this branch, Python `cudaMalloc` calls fell from 512 to 17
on statevector and from 3069 to 109 on MPS. Both went from 96 stream
creations to three. The new counts matched the native JSON execution path.
