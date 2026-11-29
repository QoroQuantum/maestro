---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# QAOA for MaxCut

Solve MaxCut on a 12-node graph with the Quantum Approximate Optimization
Algorithm (QAOA). Map the whole one-layer landscape in one batched call, train
deeper circuits with exact gradients, then sample the circuit for candidate cuts.

## The problem

MaxCut splits the nodes of a graph into two groups so that as many edges as
possible run between the groups. The graph here is 3-regular: every node has
three neighbours. With 12 nodes there are only 4,096 ways to split it, so brute
force gives the true answer to compare against.

```{code-cell} python
import itertools
import time

import numpy as np

import maestro
from maestro.circuits import QuantumCircuit

n = 12
edges = [
    (0, 3), (0, 9), (0, 11), (1, 6), (1, 7), (1, 11), (2, 4), (2, 6), (2, 9),
    (3, 7), (3, 10), (4, 8), (4, 10), (5, 6), (5, 7), (5, 11), (8, 9), (8, 10),
]

assignments = np.array(list(itertools.product([0, 1], repeat=n)))
cut_sizes = sum(assignments[:, i] != assignments[:, j] for i, j in edges)
max_cut = cut_sizes.max()
print(f"{len(edges)} edges, maximum cut {max_cut}, "
      f"reached by {np.sum(cut_sizes == max_cut)} of {len(assignments)} assignments")
```

## Cost observable and circuit

Measuring qubit *i* as 0 or 1 puts node *i* in one group or the other. Edge
(*i*, *j*) is cut when the two bits differ, which is when (1 − ZᵢZⱼ)/2 = 1, so
the expected cut size is the observable

C = Σ₍ᵢ,ⱼ₎ (1 − ZᵢZⱼ) / 2

written as `(coefficient, Pauli string)` terms, with the constant as an all-`I`
term.

A depth-*p* QAOA circuit starts in |+…+⟩ and alternates *p* times between
e^(−iγC), one ZZ rotation per edge, and e^(−iβB), an RX on every qubit, with
B = Σᵢ Xᵢ.

```{code-cell} python
def zz(i, j):
    return "".join("Z" if q in (i, j) else "I" for q in range(n))


cut = [(len(edges) / 2, "I" * n)] + [(-0.5, zz(i, j)) for i, j in edges]


def qaoa(gammas, betas):
    qc = QuantumCircuit()
    for q in range(n):
        qc.h(q)
    for gamma, beta in zip(gammas, betas):
        for i, j in edges:  # exp(-i gamma (1 - Z_i Z_j) / 2), up to a global phase
            qc.cx(i, j)
            qc.rz(j, -gamma)
            qc.cx(i, j)
        for q in range(n):  # exp(-i beta X_q)
            qc.rx(q, 2 * beta)
    return qc
```

## Sharing parameters

`AdjointProgram` gives every rotation gate its own parameter, but QAOA uses only
2*p* angles: every edge shares γ and every qubit shares β within a layer. A
matrix `share` maps the QAOA angles (γ₁…γₚ, β₁…βₚ) onto the per-gate angles,
`per_gate = share @ angles`. By the chain rule, the gradient with respect to the
QAOA angles is then the per-gate gradient times `share`.

```{code-cell} python
def share(p):
    per_layer = len(edges) + n
    matrix = np.zeros((p * per_layer, 2 * p))
    for layer in range(p):
        first = layer * per_layer
        matrix[first : first + len(edges), layer] = -1.0  # rz(-gamma) on each edge
        matrix[first + len(edges) : first + per_layer, p + layer] = 2.0  # rx(2 beta) on each qubit
    return matrix
```

## The one-layer landscape

With one layer there are only two angles, so the full landscape fits on a grid.
All 3,600 points go to `expectation_values` as one batch, one parameter row per
point:

```{code-cell} python
program = maestro.AdjointProgram(qaoa([0.0], [0.0]))

gammas = np.linspace(0, np.pi, 60)
betas = np.linspace(0, np.pi / 2, 60)
grid = np.array([(g, b) for g in gammas for b in betas])

start = time.perf_counter()
landscape = program.expectation_values([cut], grid @ share(1).T)["expectation_values"][:, 0]
elapsed = time.perf_counter() - start

best = grid[landscape.argmax()]
print(f"{len(grid)} points in {elapsed:.2f} s")
print(f"best: gamma = {best[0]:.3f}, beta = {best[1]:.3f}, "
      f"expected cut {landscape.max():.3f} of {max_cut}")
```

```{code-cell} python
:tags: [hide-input]

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
blues = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
)

fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
image = ax.imshow(
    landscape.reshape(len(gammas), len(betas)).T, origin="lower", aspect="auto", cmap=blues,
    extent=[gammas[0], gammas[-1], betas[0], betas[-1]],
)
ax.plot(*best, marker="o", markersize=9, color="#eb6834", markeredgecolor=SURFACE, markeredgewidth=2)
ax.annotate("best", best, xytext=(10, 0), textcoords="offset points", va="center", color=INK)

colorbar = fig.colorbar(image, ax=ax)
colorbar.set_label("Expected cut size", color=MUTED)
colorbar.outline.set_visible(False)
colorbar.ax.tick_params(colors=MUTED)
ax.set_title("One-layer QAOA landscape", loc="left", color=INK)
ax.set_xlabel("γ", color=MUTED)
ax.set_ylabel("β", color=MUTED)
ax.tick_params(colors=MUTED)
for side in ax.spines.values():
    side.set_visible(False)
fig.tight_layout()
```

The landscape has two equally good maxima, mirror images of each other, and
the grid search returns one of them.

## Deeper circuits

More layers mean more angles than a grid can cover, so optimize them with
gradients instead. Each step makes one `jacobian` call and maps the per-gate
gradient back to the QAOA angles through `share`. The starting angles follow a
linear ramp, γ growing and β shrinking layer by layer, the shape of a slow
anneal from the mixer to the cost:

```{code-cell} python
def maximize(p, steps=300, learning_rate=0.02):
    matrix = share(p)
    program = maestro.AdjointProgram(qaoa([0.0] * p, [0.0] * p))
    ramp = (np.arange(p) + 0.5) / p
    angles = np.concatenate([0.8 * ramp, 0.8 * (1 - ramp)])
    m, v = np.zeros_like(angles), np.zeros_like(angles)
    for t in range(1, steps + 1):
        result = program.jacobian([cut], (matrix @ angles)[None, :])
        grad = -result["jacobian"][0, 0] @ matrix  # minimize -C
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        angles -= learning_rate * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return angles, result["expectation_values"][0, 0]


trained = {}
for p in range(1, 5):
    start = time.perf_counter()
    trained[p], expected = maximize(p)
    print(f"p = {p}: expected cut {expected:.3f}, approximation ratio {expected / max_cut:.3f}, "
          f"{time.perf_counter() - start:.1f} s")
```

The approximation ratio, the expected cut divided by the maximum cut, rises with
every layer.

## Sample candidate cuts

On hardware, QAOA ends by measuring the circuit and keeping the best bitstring
it returns. Build the trained depth-4 circuit with its angles, measure every
qubit, and score the samples:

```{code-cell} python
p = 4
circuit = qaoa(trained[p][:p], trained[p][p:])
circuit.measure_all()
counts = circuit.execute(shots=2000, config=maestro.SimulatorConfig(seed=7))["counts"]


def cut_size(bits):
    return sum(bits[i] != bits[j] for i, j in edges)


print("most frequent samples:")
for bits, count in sorted(counts.items(), key=lambda item: -item[1])[:5]:
    print(f"  {bits}  cut {cut_size(bits)}  ({count} shots)")

optimal = sum(count for bits, count in counts.items() if cut_size(bits) == max_cut)
print(f"P(sample is a maximum cut) = {optimal / 2000:.3f}, "
      f"against {np.sum(cut_sizes == max_cut) / len(assignments):.4f} for a random guess")
```

Character *k* of each bitstring is qubit *k*, so `"0101…"` puts node 0 in
group 0 and node 1 in group 1. Every cut appears twice, once with the group
labels swapped.

## Next steps

- {ref}`py_sweeps` covers `AdjointProgram` and batched parameter rows.
- {doc}`vqe-ising` trains a circuit whose every gate has its own parameter.
- {doc}`/user-guide/sampling-and-shots` explains seeds, bit order and raw shot
  records.
