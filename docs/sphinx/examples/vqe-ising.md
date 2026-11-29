---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Ground-state energy with exact gradients

Find the ground-state energy of a 10-qubit transverse-field Ising chain with a
variational circuit. `AdjointProgram` returns the energy and its derivative with
respect to every circuit parameter in a single call, so plain gradient descent
needs nothing else.

## The Hamiltonian

The transverse-field Ising model on an open chain of *n* spins is

H = −J Σᵢ ZᵢZᵢ₊₁ − h Σᵢ Xᵢ

At J = h it sits at its quantum critical point, where the ground state is
hardest to approximate. Maestro takes a Hamiltonian as a list of
`(coefficient, Pauli string)` terms and evaluates the whole sum as one
observable. Ten qubits is small enough to diagonalize exactly, which gives the
target energy.

```{code-cell} python
import time

import numpy as np

import maestro
from maestro.circuits import QuantumCircuit

n, J, h = 10, 1.0, 1.0


def pauli(ops):
    """Pauli string with ops = {qubit: "X" | "Z"}; character q acts on qubit q."""
    return "".join(ops.get(q, "I") for q in range(n))


hamiltonian = [(-J, pauli({q: "Z", q + 1: "Z"})) for q in range(n - 1)]
hamiltonian += [(-h, pauli({q: "X"})) for q in range(n)]

# Exact reference: build the 1024 x 1024 matrix and take its lowest eigenvalue.
single = {"I": np.eye(2), "X": np.array([[0.0, 1.0], [1.0, 0.0]]), "Z": np.diag([1.0, -1.0])}
matrix = 0
for coefficient, string in hamiltonian:
    term = np.array([[1.0]])
    for p in string:
        term = np.kron(term, single[p])
    matrix = matrix + coefficient * term
exact_energy = np.linalg.eigvalsh(matrix)[0]

print(f"{len(hamiltonian)} terms, exact ground-state energy {exact_energy:.6f}")
```

## The variational circuit

The ansatz mirrors the Hamiltonian. It starts in |+…+⟩, the ground state of the
field term alone, and each layer applies a ZZ rotation to every neighbouring pair
(CX, RZ, CX) followed by an RX on every qubit. Each rotation has its own angle.

`AdjointProgram` compiles the circuit once. Its parameters are the angles of the
rotation gates in circuit order, so the angles written into the circuit are
placeholders, and each call supplies a full row of new ones.

```{code-cell} python
def ansatz(layers):
    qc = QuantumCircuit()
    for q in range(n):
        qc.h(q)
    for _ in range(layers):
        for q in range(n - 1):
            qc.cx(q, q + 1)
            qc.rz(q + 1, 0.0)
            qc.cx(q, q + 1)
        for q in range(n):
            qc.rx(q, 0.0)
    return qc


program = maestro.AdjointProgram(ansatz(layers=2))
print("parameters:", program.num_params)

result = program.jacobian([hamiltonian], np.zeros((1, program.num_params)))
print("energy:", result["expectation_values"].shape)  # (rows, observables)
print("gradient:", result["jacobian"].shape)  # (rows, observables, parameters)
```

## Optimize

Each step makes one `jacobian` call for the energy and the full gradient, then
takes an [Adam](https://arxiv.org/abs/1412.6980) step, written out in a few lines
of NumPy. The loop runs once for each circuit depth from one to five layers:

```{code-cell} python
def minimize(program, steps=1000, learning_rate=0.05, seed=0):
    theta = np.random.default_rng(seed).normal(0, 0.1, program.num_params)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    energies = []
    for t in range(1, steps + 1):
        result = program.jacobian([hamiltonian], theta[None, :])
        energies.append(result["expectation_values"][0, 0])
        grad = result["jacobian"][0, 0]
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        theta -= learning_rate * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return theta, np.array(energies)


histories = {}
for layers in range(1, 6):
    program = maestro.AdjointProgram(ansatz(layers))
    start = time.perf_counter()
    theta, histories[layers] = minimize(program)
    elapsed = time.perf_counter() - start
    error = (histories[layers][-1] - exact_energy) / abs(exact_energy)
    print(f"{layers} layers, {program.num_params:3d} parameters: "
          f"E = {histories[layers][-1]:.5f}, relative error {error:.1e}, {elapsed:.1f} s")
```

```{code-cell} python
:tags: [hide-input]

import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DEPTH_COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # light to dark

fig, ax = plt.subplots(figsize=(7, 4), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for (layers, energies), color in zip(histories.items(), DEPTH_COLORS):
    error = (energies - exact_energy) / abs(exact_energy)
    ax.plot(error, color=color, linewidth=2, label=f"{layers} layer{'s' if layers > 1 else ''}")
    ax.annotate(f"{layers}", (len(error) - 1, error[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=INK)

ax.set_yscale("log")
ax.set_title("Relative energy error, by number of layers", loc="left", color=INK)
ax.set_xlabel("Optimizer step", color=MUTED)
ax.set_ylabel("(E − E₀) / |E₀|", color=MUTED)
ax.grid(axis="y", color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(frameon=False, loc="lower left", labelcolor=INK)
fig.tight_layout()
```

The deeper the circuit, the closer it gets. Each layer lets correlations spread
one site further in each direction, so it takes about n/2 = 5 layers before the
two ends of the chain can be correlated.

## Why adjoint gradients

The usual way to differentiate a circuit on hardware is the parameter-shift
rule. For a rotation gate it evaluates the circuit at θ ± π/2 for each parameter
in turn, so a gradient costs 2P circuit runs. The adjoint method gets the same
numbers from one forward and one backward sweep through the statevector.

Both approaches can use the program compiled above. Here `expectation_values`
evaluates all 2P shifted parameter rows in one batched call:

```{code-cell} python
P = program.num_params

start = time.perf_counter()
adjoint = program.jacobian([hamiltonian], theta[None, :])["jacobian"][0, 0]
adjoint_time = time.perf_counter() - start

shifted = np.vstack([theta + np.pi / 2 * np.eye(P), theta - np.pi / 2 * np.eye(P)])
start = time.perf_counter()
values = program.expectation_values([hamiltonian], shifted)["expectation_values"][:, 0]
shift_time = time.perf_counter() - start
parameter_shift = (values[:P] - values[P:]) / 2

print(f"largest difference: {np.abs(adjoint - parameter_shift).max():.1e}")
print(f"adjoint:         {adjoint_time * 1e3:6.2f} ms")
print(f"parameter shift: {shift_time * 1e3:6.2f} ms for {2 * P} circuits")
```

The two gradients agree to machine precision, and the gap in cost grows with the
number of parameters.

## Next steps

- {ref}`py_sweeps` covers `AdjointProgram`, `vjp` and `adjoint_jacobian`.
- {doc}`/getting-started/pennylane` runs a VQE through PennyLane, where the
  plugin uses the same adjoint gradients.
- {doc}`qaoa-maxcut` shares one angle across many gates, applying the chain rule
  to the per-gate gradients.
