---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Train in PennyLane, run in Qiskit

The [pennylane-maestro](https://github.com/QoroQuantum/pennylane-maestro) and
[qiskit-maestro](https://github.com/QoroQuantum/qiskit-maestro) plugins put
Maestro behind both frameworks. This example uses both on one problem. It trains
a variational circuit in PennyLane, with gradients computed by Maestro, then
hands the trained circuit to Qiskit as OpenQASM and estimates its energy from
shots, as a hardware workflow would.

```bash
pip install pennylane-maestro qiskit-maestro
```

## One Hamiltonian, two frameworks

The problem is the ground state of a 6-qubit transverse-field Ising chain with
field h = 0.5. Each term is written once as `(Pauli letters, qubits,
coefficient)`, the format of Qiskit's `SparsePauliOp.from_sparse_list`, and
PennyLane builds its Hamiltonian from the same list. Both frameworks then index
qubits by number, so neither needs a reversed string.

```{code-cell} python
import numpy as np
import pennylane as qp
from pennylane import numpy as pnp

n, h = 6, 0.5
terms = [("ZZ", [q, q + 1], -1.0) for q in range(n - 1)] + [("X", [q], -h) for q in range(n)]

hamiltonian = qp.Hamiltonian(
    [coefficient for _, _, coefficient in terms],
    [qp.prod(*(getattr(qp, p)(q) for p, q in zip(paulis, qubits))) for paulis, qubits, _ in terms],
)
exact_energy = min(qp.eigvals(hamiltonian))
print(f"exact ground-state energy: {exact_energy:.6f}")
```

## Train in PennyLane

The `maestro.qubit` device runs the QNode on Maestro's CPU statevector, and
`qp.grad` and PennyLane's optimizers get their gradients from Maestro's adjoint
method:

```{code-cell} python
dev = qp.device("maestro.qubit", wires=n)


def ansatz(params):
    for layer in params:
        for q in range(n):
            qp.RY(layer[q], wires=q)
        for q in range(n - 1):
            qp.CNOT(wires=[q, q + 1])


@qp.qnode(dev)
def energy(params):
    ansatz(params)
    return qp.expval(hamiltonian)


params = pnp.array(np.random.default_rng(0).normal(0, 0.1, (3, n)), requires_grad=True)
optimizer = qp.AdamOptimizer(stepsize=0.1)
for step in range(100):
    params, value = optimizer.step_and_cost(energy, params)
    if step % 25 == 0:
        print(f"step {step:3d}: energy {value:.4f}")

trained_energy = energy(params)
print(f"trained energy {trained_energy:.6f}, exact {exact_energy:.6f}")
```

## Hand the circuit to Qiskit

`qp.to_openqasm` writes the trained circuit, with its angles filled in, as
OpenQASM 2.0, and Qiskit reads it back with `QuantumCircuit.from_qasm_str`:

```{code-cell} python
from qiskit import QuantumCircuit


@qp.qnode(dev)
def prepared(params):
    ansatz(params)
    return qp.state()


qasm = qp.to_openqasm(prepared, measure_all=False)(params)
circuit = QuantumCircuit.from_qasm_str(qasm)
print(circuit.num_qubits, "qubits,", dict(circuit.count_ops()))
```

`MaestroEstimator` evaluates the same Hamiltonian, now a `SparsePauliOp`, on the
Qiskit circuit. Both frameworks run the same engine, so the energy matches
PennyLane's to rounding error:

```{code-cell} python
from qiskit.quantum_info import SparsePauliOp
from qiskit_maestro import MaestroEstimator

operator = SparsePauliOp.from_sparse_list(terms, num_qubits=n)
qiskit_energy = MaestroEstimator().run([(circuit, operator)]).result()[0].data.evs
print(f"PennyLane {trained_energy:.12f}")
print(f"Qiskit    {float(qiskit_energy):.12f}")
```

## Estimate the energy from shots

Hardware returns counts, not expectation values. The ZZ terms all commute with
measurement in the Z basis, and the X terms with measurement in the X basis, so
two circuits cover the whole Hamiltonian: the trained circuit measured as it
is, and the same circuit with an H on every qubit first. `MaestroSampler` runs
both in one call:

```{code-cell} python
from qiskit_maestro import MaestroSampler

shots = 4000
z_basis = circuit.measure_all(inplace=False)
rotated = circuit.copy()
rotated.h(range(n))
x_basis = rotated.measure_all(inplace=False)

result = MaestroSampler(seed=1).run([z_basis, x_basis], shots=shots).result()
z_counts = result[0].data.meas.get_counts()
x_counts = result[1].data.meas.get_counts()
print("most frequent Z-basis outcomes:", sorted(z_counts.items(), key=lambda kv: -kv[1])[:3])
```

Qiskit writes qubit 0 as the **last** character of a bitstring. Each term's
value on one shot is the parity of its qubits' bits. Averaging the summed terms
over the shots of each basis gives the energy, with a standard error from the
shot-to-shot spread:

```{code-cell} python
def basis_estimate(counts, basis_terms):
    """Mean of the summed terms over shots, and the variance of that mean."""
    values, weights = [], []
    for bits, count in counts.items():
        value = sum(coefficient * (-1) ** sum(bits[-1 - q] == "1" for q in qubits)
                    for qubits, coefficient in basis_terms)
        values.append(value)
        weights.append(count)
    values, weights = np.array(values), np.array(weights)
    mean = np.average(values, weights=weights)
    return mean, np.average((values - mean) ** 2, weights=weights) / weights.sum()


zz_mean, zz_variance = basis_estimate(z_counts, [(q, c) for p, q, c in terms if p == "ZZ"])
x_mean, x_variance = basis_estimate(x_counts, [(q, c) for p, q, c in terms if p == "X"])
shot_energy = zz_mean + x_mean
standard_error = np.sqrt(zz_variance + x_variance)
print(f"from {2 * shots} shots: {shot_energy:.4f} +/- {standard_error:.4f}")
print(f"exact value for this circuit: {float(qiskit_energy):.4f}")
```

## The same circuit on Maestro directly

The OpenQASM program also runs on Maestro's own API. There the character at
position *q* of a Pauli string acts on qubit *q*, the reverse of Qiskit's
labels, so the strings are built from the same term list:

```{code-cell} python
import maestro

strings = ["".join(dict(zip(qubits, paulis)).get(q, "I") for q in range(n)) for paulis, qubits, _ in terms]
values = maestro.simple_estimate(qasm, ";".join(strings))["expectation_values"]
print(f"Maestro   {sum(c * v for (_, _, c), v in zip(terms, values)):.12f}")
```

Three front ends, one engine, one energy.

## Next steps

- {doc}`/getting-started/pennylane` covers the PennyLane device, its options and
  when it falls back to parameter-shift gradients.
- {doc}`/getting-started/coming-from-qiskit` covers the Qiskit backend and
  primitives, MPS options and time evolution.
- {doc}`vqe-ising` trains a larger circuit with Maestro's own adjoint API.
