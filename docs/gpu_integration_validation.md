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
