"""Exercise the installed wheel's Aer statevector and QCSim tensor backends."""

import math
import os

# QCSim permits OpenBLAS for intermediate bond splits with one BLAS worker.
# Set the limits before loading the native module and its numerical libraries.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import maestro


def check_bell_pairs(method, pairs, expected_bond):
    # Separate the halves of adjacent Bell pairs using nearest-neighbor gates.
    # Each pair crossing the middle cut doubles Schmidt rank (MPO rank x4).
    circuit = maestro.circuits.QuantumCircuit()
    for pair in range(pairs):
        circuit.h(2 * pair)
        circuit.t(2 * pair)
        circuit.cx(2 * pair, 2 * pair + 1)
        for right in range(2 * pair, pair, -1):
            left = right - 1
            circuit.cx(left, right)
            circuit.cx(right, left)
            circuit.cx(left, right)

    width = 2 * pairs
    words = []
    expected = []
    # T gives each pair a relative phase of pi/4 before its tensor splits.
    overlap = math.sqrt(0.5)
    for left, right, value in [("X", "X", overlap), ("Y", "Y", -overlap),
                               ("X", "Y", overlap), ("Z", "Z", 1)]:
        for q in range(pairs):
            word = ["I"] * width
            word[q], word[q + pairs] = left, right
            words.append("".join(word))
            expected.append(value)
    words.append("Z" + "I" * (width - 1))
    expected.append(0)

    for backend, simulation in [(maestro.SimulatorType.QiskitAer, maestro.SimulationType.Statevector),
                                (maestro.SimulatorType.QCSim, method)]:
        config = maestro.SimulatorConfig(
            simulator_type=backend, simulation_type=simulation, fixed_backend=True,
            gate_fusion=False, disable_optimized_swapping=True, enable_causal_cone_reduction=False,
            max_bond_dimension=expected_bond, singular_value_threshold=1e-12,
        )
        result = maestro.simple_estimate(circuit, words, config=config)
        assert result["simulator"] == backend.value and result["method"] == simulation.value, result
        assert len(result["expectation_values"]) == len(expected)
        for word, actual, value in zip(words, result["expectation_values"], expected):
            assert math.isclose(actual, value, abs_tol=1e-9), (simulation, word, actual, value)
        if backend == maestro.SimulatorType.QCSim:
            assert result["max_bond_dim_reached"] == expected_bond, result


if __name__ == "__main__":
    check_bell_pairs(maestro.SimulationType.MatrixProductState, pairs=5, expected_bond=32)
    check_bell_pairs(maestro.SimulationType.MatrixProductOperator, pairs=3, expected_bond=64)
