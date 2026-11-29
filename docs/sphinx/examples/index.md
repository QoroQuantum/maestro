# Examples

Each example is a notebook that runs when the docs are built, so the code and
its output always match the current release. Open one to read it, or copy the
cells into your own notebook.

## Simulation methods

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} One circuit, three simulation methods
:link: ghz-across-methods
:link-type: doc

Run a GHZ state on a statevector, an MPS and a stabilizer simulator, from 20 to
1,000 qubits.
:::

:::{grid-item-card} Dynamics on a 50-qubit chain
:link: domain-wall-dynamics
:link-type: doc

Melt a domain wall with an MPS and incremental time evolution, checked against
the exact free-fermion solution.
:::
::::

## Variational algorithms

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Ground-state energy with exact gradients
:link: vqe-ising
:link-type: doc

Train a variational circuit for the transverse-field Ising model with adjoint
gradients, and compare them with the parameter-shift rule.
:::

:::{grid-item-card} QAOA for MaxCut
:link: qaoa-maxcut
:link-type: doc

Map a QAOA landscape in one batched call, train deeper circuits with shared
parameters, and sample candidate cuts.
:::

:::{grid-item-card} Train in PennyLane, run in Qiskit
:link: pennylane-and-qiskit
:link-type: doc

Train a circuit through pennylane-maestro, pass it to Qiskit as OpenQASM, and
estimate its energy from shots with qiskit-maestro.
:::
::::

## Noise

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Analytical and Monte Carlo noise
:link: noise-modes
:link-type: doc

Sweep a depolarizing rate and see why the two noise modes disagree on deeper
circuits.
:::

:::{grid-item-card} T1, Ramsey and echo on a simulated qubit
:link: qubit-characterization
:link-type: doc

Characterize a qubit with relaxation, detuning and slow frequency drift, and
watch a Hahn echo refocus the drift.
:::
::::

## Error correction

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} A Stim repetition code under amplitude damping
:link: stim-amplitude-damping
:link-type: doc

Match Stim's sampler on a repetition code, then run it under amplitude damping,
which Stim can only approximate with a Pauli twirl.
:::
::::

:::{toctree}
:hidden:

ghz-across-methods
domain-wall-dynamics
vqe-ising
qaoa-maxcut
pennylane-and-qiskit
noise-modes
qubit-characterization
stim-amplitude-damping
:::
