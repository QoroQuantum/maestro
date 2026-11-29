---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Dynamics on a 50-qubit chain

Evolve a 50-qubit spin chain in time with a matrix product state, and check
every value against the exact solution. A statevector of this size would need
2⁵⁰ amplitudes, 16 PiB of memory.

## The model

The XX chain lets neighbouring spins swap excitations:

H = (J/2) Σᵢ (XᵢXᵢ₊₁ + YᵢYᵢ₊₁)

Start from a domain wall, with the left half of the chain in |1⟩ and the right
half in |0⟩. The wall melts: excitations spread into the empty half, and the
front moves at a speed of at most 2J sites per unit time. The model maps onto
free fermions, so ⟨Zᵢ(t)⟩ has an exact solution at any size, which makes it a
good test of a simulator at a scale no statevector reaches.

## The Trotter step

The pair term e^(−iθ(XX+YY)/2) is an XX rotation followed by a YY rotation,
which commute. A symmetric (second-order) Trotter step applies half a step on
the even bonds, a full step on the odd bonds and another half step on the even
bonds, which keeps the Trotter error at O(dt²).

```{code-cell} python
import math
import time

import numpy as np

import maestro
from maestro.circuits import QuantumCircuit

n, J, dt = 50, 1.0, 0.1


def zz_rotation(qc, a, b, theta):
    """exp(-i theta Z_a Z_b / 2)."""
    qc.cx(a, b)
    qc.rz(b, theta)
    qc.cx(a, b)


def hop(qc, a, b, theta):
    """exp(-i theta (X_a X_b + Y_a Y_b) / 2), as an XX rotation then a YY rotation."""
    qc.h(a)  # H maps X onto Z
    qc.h(b)
    zz_rotation(qc, a, b, theta)
    qc.h(a)
    qc.h(b)
    qc.rx(a, math.pi / 2)  # RX(pi/2) maps Y onto Z
    qc.rx(b, math.pi / 2)
    zz_rotation(qc, a, b, theta)
    qc.rx(a, -math.pi / 2)
    qc.rx(b, -math.pi / 2)


def trotter_step(theta):
    step = QuantumCircuit()
    for q in range(0, n - 1, 2):
        hop(step, q, q + 1, theta / 2)
    for q in range(1, n - 1, 2):
        hop(step, q, q + 1, theta)
    for q in range(0, n - 1, 2):
        hop(step, q, q + 1, theta / 2)
    return step


domain_wall = QuantumCircuit()
for q in range(n // 2):
    domain_wall.x(q)
```

## Evolve

`incremental_evolve` runs the initial circuit once, then applies the Trotter step
repeatedly to one persistent MPS. At each listed step it records ⟨Zᵢ⟩ on all 50
sites, so the run never restarts from t = 0:

```{code-cell} python
observables = ["I" * q + "Z" + "I" * (n - 1 - q) for q in range(n)]
steps = list(range(5, 101, 5))  # t = 0.5, 1.0, ..., 10.0
times = np.array(steps) * dt


def evolve(max_bond_dimension):
    config = maestro.SimulatorConfig(
        simulation_type=maestro.SimulationType.MatrixProductState,
        max_bond_dimension=max_bond_dimension,
    )
    start = time.perf_counter()
    result = maestro.incremental_evolve(
        init_circuit=domain_wall,
        trotter_step=trotter_step(J * dt),
        measure_at_steps=steps,
        observables=observables,
        config=config,
    )
    return np.asarray(result["expectation_values"]), time.perf_counter() - start


z, elapsed = evolve(max_bond_dimension=16)
print(f"{len(steps)} time points x {n} sites in {elapsed:.2f} s")
```

## Compare with the exact solution

A Jordan-Wigner transformation turns the chain into free fermions hopping with
amplitude J, with |1⟩ as an occupied site. Every fermion then moves
independently under the 50 × 50 single-particle propagator U(t) = e^(−iht), so
the occupation of site *i* is the sum of |Uᵢⱼ(t)|² over the initially occupied
sites *j*, and ⟨Zᵢ⟩ = 1 − 2⟨nᵢ⟩.

```{code-cell} python
hopping = J * (np.eye(n, k=1) + np.eye(n, k=-1))
energies, modes = np.linalg.eigh(hopping)


def exact_z(t):
    propagator = modes @ np.diag(np.exp(-1j * energies * t)) @ modes.T
    occupation = (np.abs(propagator[:, : n // 2]) ** 2).sum(axis=1)
    return 1 - 2 * occupation


exact = np.array([exact_z(t) for t in times])
print(f"largest error over all sites and times: {np.abs(z - exact).max():.4f}")
```

```{code-cell} python
:tags: [hide-input]

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
diverging = LinearSegmentedColormap.from_list(
    "blue_red", ["#1b64be", "#84b9f3", "#efefef", "#f5a3a3", "#c93a3b"]
)

fig, (heat, profile) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE,
                                    gridspec_kw={"width_ratios": [1.15, 1]})

heat.set_facecolor(SURFACE)
image = heat.imshow(
    np.vstack([exact_z(0.0), z]), origin="lower", aspect="auto",
    cmap=diverging, vmin=-1, vmax=1, extent=[-0.5, n - 0.5, -dt * 2.5, times[-1] + dt * 2.5],
)
front = np.linspace(0, times[-1], 50)
for sign in (-1, 1):  # the 2J light cone from the wall
    heat.plot(n / 2 - 0.5 + sign * 2 * J * front, front, color=INK, linewidth=1, linestyle="--")
heat.set_xlim(-0.5, n - 0.5)
heat.set_ylim(0, times[-1])
heat.annotate("2J front", (n / 2 - 0.5 + 2 * J * 7, 7), xytext=(6, 0),
              textcoords="offset points", va="center", color=INK)
colorbar = fig.colorbar(image, ax=heat)
colorbar.set_label("⟨Z⟩", color=MUTED)
colorbar.outline.set_visible(False)
colorbar.ax.tick_params(colors=MUTED)
heat.set_title("⟨Zᵢ(t)⟩ from the MPS", loc="left", color=INK)
heat.set_xlabel("Site i", color=MUTED)
heat.set_ylabel("Time t", color=MUTED)
heat.tick_params(colors=MUTED)
for side in heat.spines.values():
    side.set_visible(False)

profile.set_facecolor(SURFACE)
sites = np.arange(n)
profile.plot(sites, exact[-1], color=BLUE, linewidth=2, label="Exact (free fermions)")
profile.plot(sites, z[-1], color=ORANGE, linestyle="none", marker="o", markersize=7,
             markeredgecolor=SURFACE, markeredgewidth=1.5, label="Maestro MPS, χ = 16")
profile.set_title(f"Profile at t = {times[-1]:.0f}", loc="left", color=INK)
profile.set_xlabel("Site i", color=MUTED)
profile.set_ylabel("⟨Zᵢ⟩", color=MUTED)
profile.grid(axis="y", color=GRID, linewidth=1)
profile.set_axisbelow(True)
profile.tick_params(colors=MUTED)
for side in ("top", "right", "left"):
    profile.spines[side].set_visible(False)
profile.spines["bottom"].set_color(GRID)
profile.legend(frameon=False, loc="upper left", labelcolor=INK)
fig.tight_layout()
```

The magnetization changes only inside the light cone, and the profile at
t = 10 matches the exact curve site by site, including the ripples near the
front. The remaining error is the second-order Trotter error and the MPS
truncation.

## How large a bond dimension?

An MPS is exact while its bond dimension χ can hold the entanglement of the
state. A melting domain wall builds entanglement only slowly, logarithmically in
time, so a small χ goes a long way. Too small, though, and truncation dominates
the error:

```{code-cell} python
for chi in [4, 8, 16]:
    z_chi, seconds = evolve(max_bond_dimension=chi)
    print(f"chi = {chi:2d}: largest error {np.abs(z_chi - exact).max():.4f}  ({seconds:.2f} s)")
```

At χ = 16 what remains is a mix of truncation and Trotter error. Raising χ
reduces the first, and a smaller `dt` the second. A quench that builds
entanglement faster, such as a global quench from a product state, needs χ to
grow exponentially with time, and that is where an MPS runs out.

## Next steps

- {ref}`py_incremental_evolve` lists the `incremental_evolve` parameters.
- {doc}`/user-guide/choosing-a-method` compares MPS with the other methods,
  including how to check truncation with mirror fidelity.
- {doc}`/getting-started/gpu-access` runs the same MPS on a GPU for larger bond
  dimensions.
