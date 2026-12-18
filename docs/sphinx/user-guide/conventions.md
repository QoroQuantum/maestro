---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

(py_conventions)=
# Conventions and gotchas

One reference for Maestro's qubit ordering, gate matrices, noise parameter
definitions, and common pitfalls when moving code between Maestro, Qiskit,
PennyLane and NumPy.

(py_conventions_ordering)=
## Qubit, bit and matrix ordering

Maestro uses **qubit 0 on the left** for strings, and **qubit 0 as the least
significant bit (LSB)** for statevector indices, packed integer outcomes, and
multi-qubit matrices:

| Object | Qubit 0 position | 2-qubit example (qubit 0 in \|1⟩, qubit 1 in \|0⟩) | Same as Qiskit? | Same as PennyLane? |
|--------|------------------|-----------------------------------------------------|-----------------|--------------------|
| Count bitstrings (`result["counts"]`) | Leftmost character (index `0`) | `"10"` | No (reversed) | Yes |
| Raw shot arrays (`result["samples"]`) | Column `0` | `[1, 0]` | — | Yes |
| Pauli strings (`estimate(["ZI"])`) | Leftmost character (index `0`) | `"ZI"` acts on qubit 0 | No (reversed) | Yes |
| Statevector amplitudes (`get_statevector`) | Least significant bit (`1 << 0`) | Index `1` (`[0, 1, 0, 0]`) | Yes | No (reversed) |
| Low-level `SampleCounts` integer keys | Least significant bit (`1 << 0`) | Key `1` | Yes | No |
| 2-qubit `QuantumChannel` 4×4 matrices | Least significant bit (`qubits[0]`) | `A` on `qubits[0]`, `B` on `qubits[1]` is `np.kron(B, A)` | Yes | No |

```{code-cell} python
import numpy as np
from maestro.circuits import QuantumCircuit

qc = QuantumCircuit()
qc.x(0)   # flip qubit 0
qc.h(1)   # touch qubit 1 so it stays in the statevector
qc.h(1)   # undo H -> qubit 1 is |0>

sv = np.asarray(qc.get_statevector())
qc.measure([(0, 0), (1, 1)])
counts = qc.execute(shots=10)["counts"]

print("counts (bit 0 on left):  ", counts)
print("statevector (qubit 0 LSB):", np.round(sv, 6), "-> nonzero at index", int(np.argmax(np.abs(sv))))
```

(py_conventions_gates)=
## Gate definitions

All angles are in **radians**. Single-qubit rotations follow the standard
exponential convention `exp(-i * theta * P / 2)`:

| Gate | Method | Matrix / definition |
|------|--------|---------------------|
| Pauli-X, Y, Z | `x`, `y`, `z` | Standard Pauli matrices |
| Hadamard | `h` | `(X + Z) / √2` |
| S, S† | `s`, `sdg` | `diag(1, i)`, `diag(1, -i)` |
| T, T† | `t`, `tdg` | `diag(1, exp(iπ/4))`, `diag(1, exp(-iπ/4))` |
| √X, √X† | `sx`, `sxdg` | `[[1+i, 1-i], [1-i, 1+i]] / 2`, and its adjoint (`exp(iπ/4) · Rx(π/2)`) |
| K (`H_YZ`) | `k` | `(Y + Z) / √2 = [[1, -i], [i, -1]] / √2` (Hermitian Clifford gate swapping Y and Z, mapping X → −X) |
| Phase | `p(q, λ)` | `diag(1, exp(iλ))` |
| Rx | `rx(q, θ)` | `[[cos(θ/2), -i sin(θ/2)], [-i sin(θ/2), cos(θ/2)]]` |
| Ry | `ry(q, θ)` | `[[cos(θ/2), -sin(θ/2)], [sin(θ/2), cos(θ/2)]]` |
| Rz | `rz(q, θ)` | `diag(exp(-iθ/2), exp(iθ/2))` |
| U | `u(q, θ, φ, λ)` | `[[cos(θ/2), -exp(iλ) sin(θ/2)], [exp(iφ) sin(θ/2), exp(i(φ+λ)) cos(θ/2)]]` |
| CU | `cu(c, t, θ, φ, λ, γ)` | Applies `exp(iγ) · U(θ, φ, λ)` to `t` when `c` is \|1⟩ (same 4-angle convention as Qiskit's `CU`) |

The docs build verifies the non-obvious gate matrices against the simulator:

```{code-cell} python
:tags: [hide-input]

def single_qubit_matrix(apply_gate):
    cols = []
    for basis in (0, 1):
        c = QuantumCircuit()
        if basis:
            c.x(0)
        apply_gate(c)
        cols.append(np.asarray(c.get_statevector()))
    return np.column_stack(cols)

k_expected = np.array([[1, -1j], [1j, -1]], dtype=complex) / np.sqrt(2)
sx_expected = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex) / 2
theta, phi, lam = 0.7, 0.3, 0.5
u_expected = np.array([
    [np.cos(theta / 2), -np.exp(1j * lam) * np.sin(theta / 2)],
    [np.exp(1j * phi) * np.sin(theta / 2), np.exp(1j * (phi + lam)) * np.cos(theta / 2)],
])

assert np.allclose(single_qubit_matrix(lambda c: c.k(0)), k_expected)
assert np.allclose(single_qubit_matrix(lambda c: c.sx(0)), sx_expected)
assert np.allclose(single_qubit_matrix(lambda c: c.u(0, theta, phi, lam)), u_expected)
print("Verified K, SX, and U matrix conventions.")
```

(py_conventions_noise)=
## Noise parameter conventions

- **Depolarizing probability `p`:** `set_depolarizing(q, p)` and
  `QuantumChannel.depolarizing(p, num_qubits=1)` use the **total Pauli error
  probability**: `I` with probability `1 - p`, and each of `X`, `Y`, `Z` with
  probability `p / 3` (or each of the 15 non-identity two-qubit Paulis with
  `p / 15` for `num_qubits=2`). Qiskit Aer's `depolarizing_error(λ, 1)` uses
  the channel parameter `λ`, which corresponds to `p = 3λ / 4` (for 2 qubits,
  `p = 15λ / 16`).
- **1Q vs 2Q gate depolarizing:**
  - `set_depolarizing(q, p)` applies after **every** gate touching `q`.
  - `set_1q_gate_depolarizing(q, p)` applies only after 1-qubit gates on `q`.
  - `set_2q_gate_depolarizing(q, p)` applies an **independent** 1-qubit
    `DEPOLARIZE1(p)` on `q` after 2-qubit gates involving `q`.
  - `set_2q_depolarizing(q1, q2, p)` applies a **correlated** 2-qubit
    `DEPOLARIZE2(p)` on `(q1, q2)` after 2-qubit gates on that pair.
- **Coherent error sign convention:** `set_coherent_depolarizing(q, p)` rotates
  by `ε = 2·arcsin(√p)` about a Bloch-sphere body diagonal `(±1, ±1, ±1)/√3`,
  whose Pauli twirl is `DEPOLARIZE1(p)`. Both it and
  `set_coherent_rotation(q, rx, ry, rz)` draw each `±` sign randomly **once per
  qubit per noise realization** and hold it fixed across the circuit.
- **Spectator-Z crosstalk:** `set_crosstalk(q1, q2, strength)` applies a local
  single-qubit `Rz(strength)` (in radians) to the spectator qubit whenever a
  noisy gate acts on its partner. It is not a two-qubit entangling ZZ gate.
- **Ornstein-Uhlenbeck (OU) phase drift:** `set_correlated_ou(q, sigma, alpha, gate_time)`
  discretizes `dX = -θ·X·dt + σ·dW` with `θ = 1 / (α · gate_time)`, where `X`
  is the phase per gate time (radians), `α` is the correlation time in units of
  `gate_time`, and `σ` has units of `rad / √s`.

(py_gotchas)=
## Common pitfalls

- **Automatic backend substitution (`fixed_backend=False`):** By default,
  Maestro may run a Clifford circuit on the stabilizer engine or reference
  frames even if you asked for `MatrixProductState` or `DensityMatrix`. Results
  are equivalent, and `result["simulator"]` / `result["method"]` report what
  actually ran. Set `SimulatorConfig(fixed_backend=True)` when benchmarking a
  specific method or testing truncation convergence on a Clifford circuit.
- **`get_statevector()` omits untouched qubits:** A circuit that acts only on
  qubits `0` and `2` returns a 4-amplitude statevector (for the two active
  qubits), not an 8-amplitude one.
- **Default `noise_realizations` in `noisy_execute`:** Unless channels are
  evaluated deterministically (DM, MPO, or Pauli propagator for Pauli-type
  noise) or sampled state-dependently per shot, `noisy_execute` splits `shots`
  across 64 realizations by default. Shots within a realization share the same
  gate-error draw, which increases count variance compared to Qiskit Aer. Pass
  `noise_realizations=shots` for independent noise on every shot.
- **Thermal relaxation with `T2 > T1`:** Exact on `DensityMatrix`,
  `MatrixProductOperator`, and channel-sampling pure-state backends (QCSim, Aer and current GPU
  `Statevector` and `MatrixProductState`, QCSim `PathIntegral`). Non-channel
  pure-state methods (`Stabilizer`, `ExtendedStabilizer`, `TensorNetwork`, GPU,
  QuEST) clamp `T2` to `T1` and emit a `RuntimeWarning`.
- **Memory in parallel parameter sweeps:** `qiskit-maestro` runs multiple
  parameter sets concurrently (one statevector per worker thread), which is fast
  but multiplies peak RAM at 24+ qubits. Lower `max_parallel_experiments` in
  `qiskit-maestro` (or `trajectory_max_memory_mb` / `max_simulators` in
  `SimulatorConfig`) to trade throughput for memory.
