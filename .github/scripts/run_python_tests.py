"""Run the Python test selection that CI or the wheel builds use.

Usage:
    python run_python_tests.py ci        Linux CI, against the module built in the tree
    python run_python_tests.py windows   Windows CI bindings build
    python run_python_tests.py wheel     every built wheel, on every CPython

TEST_DLL_DIRS (os.pathsep-separated) adds DLL directories on Windows.
"""

import os
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[2] / "tests" / "python"
SAMPLING = sorted(TESTS.glob("test_sampling_*.py"))
WHEEL_SAMPLING = [TESTS / f"test_sampling_{name}.py"
                  for name in ("counts", "samples", "checkpoint", "statistics", "replay")]

# Each entry is one pytest run; a suite stops at its first failing run.
SUITES = {
    "ci": [[
        *(TESTS / f"test_{name}.py" for name in (
            "bindings", "adjoint", "expectation_batches", "batch_estimate", "lightcone_report",
            "pauli_propagation_config", "truncation_config", "sinter", "sinter_clifford_gates")),
        *SAMPLING,
    ]],
    "windows": [[
        *(TESTS / f"test_{name}.py" for name in ("adjoint", "batch_estimate", "pauli_propagation_config")),
        *SAMPLING,
    ]],
    "wheel": [
        [TESTS / "test_bindings.py", "-k",
         "TestGetStatevector or TestSparseStatevector or TestSimulatorConfigFields"],
        [TESTS / "test_adjoint.py"],
        WHEEL_SAMPLING,
    ],
}


def main() -> int:
    runs = SUITES[sys.argv[1]]
    if os.name == "nt":
        for directory in filter(None, os.environ.get("TEST_DLL_DIRS", "").split(os.pathsep)):
            os.add_dll_directory(directory)
    for args in runs:
        exit_code = pytest.main([*map(str, args), "-q", "-rs"])
        if exit_code:
            return int(exit_code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
