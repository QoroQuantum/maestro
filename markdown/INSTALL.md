# Installation Guide

## Quick Start

### Python Package (Recommended)

Install the Python bindings via pip. Pre-built wheels are available — **no compiler or build tools required**.

```bash
pip install qoro-maestro
```

**Supported platforms (pre-built wheels):**

| Platform | Architecture | Python |
|----------|-------------|--------|
| Linux | x86_64 | 3.10, 3.11, 3.12 |
| macOS | arm64 (Apple Silicon) | 3.10, 3.11, 3.12 |
| Windows | AMD64 | 3.10, 3.11, 3.12 |

That's it — you're ready to `import maestro` and run quantum simulations. See [TUTORIAL.md](https://github.com/QoroQuantum/maestro/blob/main/markdown/TUTORIAL.md) for usage examples.

### C++ Library

To build the C++ library and executable:

```bash
git clone https://github.com/QoroQuantum/maestro.git
cd maestro
./build.sh
```

The `build.sh` script automatically downloads and builds required dependencies (Eigen, QCSim, etc.) locally.

To install the result, run `sudo make install` in `build/`, or `cmake --install build --prefix <dir>` for another location. The library goes to the prefix, the executables to `bin/` and the Python package to `maestro/`. On Linux the Boost libraries that `build.sh` built are installed beside `libmaestro.so`, so the installation does not need the same Boost version to be installed system-wide.

---

## Building from Source

If you need to build from source (e.g., for a platform without pre-built wheels, or to enable optional features like Qiskit Aer), follow these instructions.

### System Requirements

Install these packages before building from source:

**Ubuntu/Debian:**

```bash
sudo apt-get install build-essential cmake libfftw3-dev libboost-all-dev libopenblas-dev git curl
```

**Fedora/RHEL:**

```bash
sudo dnf install gcc-c++ cmake fftw-devel boost-devel openblas-devel git curl
```

**macOS:**

```bash
brew install cmake fftw boost openblas
```

**Windows:**

Windows builds use [vcpkg](https://vcpkg.io/) for dependency management. Required packages:

```
boost-json boost-program-options boost-container boost-serialization openblas
```

### Building the Python Package from Source

From the root of the Maestro repository:

```bash
pip install .
```

This will compile the C++ core and install the `maestro` Python package.

### Advanced Build Options

#### Qiskit Aer Support

Qiskit Aer support is enabled by default. CMake automatically fetches the bug-fixed fork from `https://github.com/QoroQuantum/qiskit-aer` during the build if not already present.

- **Requirements**: BLAS library (e.g. `openblas`, `libopenblas-dev`, or Accelerate framework on macOS).
- **Custom Aer Source**: You can point to a local checkout using `AER_INCLUDE_DIR`:
  ```bash
  export AER_INCLUDE_DIR=/path/to/qiskit-aer/src
  pip install .
  ```
- **Disable Aer**: If you wish to build without Qiskit Aer:
  ```bash
  export NO_QISKIT_AER=1
  pip install .
  ```

#### Custom Dependency Paths

CPU MPS and MPO simulations can use LAPACKE for larger bond decompositions.
CMake checks for the `lapacke.h` header and the `LAPACKE_zgesdd` function, and
uses Eigen when either is unavailable. The older Windows x64 OpenBLAS 0.3.23
DLL that fails valid MPO decompositions also selects Eigen. On Debian or Ubuntu, install
`liblapacke-dev` alongside `libopenblas-dev` to enable this path.
To require LAPACKE or select a provider outside the default search paths, use

```bash
cmake -S . -B build -DQCSIM_USE_LAPACKE=ON -DOpenBLAS_ROOT=/path/to/openblas
```

Use `-DQCSIM_USE_LAPACKE=OFF` for Eigen throughout. If both Aer and QCSim are
enabled, select the same BLAS provider for both. With pthread OpenBLAS, setting
`OPENBLAS_NUM_THREADS=1` before launching Maestro enables the single-worker
LAPACKE path even when simulator multithreading is disabled. The setting
applies to every OpenBLAS client in the process.

If you have dependencies installed in non-standard locations, you can override the automatic fetching:

```bash
export EIGEN5_INCLUDE_DIR=/path/to/eigen
export BOOST_ROOT=/path/to/boost
export QCSIM_INCLUDE_DIR=/path/to/QCSim/QCSim
pip install .
```

## Troubleshooting

- **`maestro.so` not found**: Add the installation path to your library path:

  ```bash
  export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
  ```

- **Build fails on dependencies**: Ensure you have the `-dev` or `-devel` packages installed (e.g., `libfftw3-dev`), as the build process requires header files.

- **Windows build issues**: Make sure vcpkg packages are installed for `x64-windows` and the vcpkg toolchain file is passed to CMake.
