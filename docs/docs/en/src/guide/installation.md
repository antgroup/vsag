# Installation

VSAG can be installed as a C++ library, a Python package (`pyvsag`), or a Node.js/TypeScript
package (`vsag`).

## Using Docker (Recommended for Development)

The official development image includes the full toolchain (GCC 13, CMake 3.18+,
`clang-format`/`clang-tidy` 20, HDF5, etc.):

```bash
docker pull vsaglib/vsag:ubuntu
docker run -it --rm -v $(pwd):/work -w /work vsaglib/vsag:ubuntu bash
```

## Building from Source

### Requirements

- **Operating System**: Ubuntu 20.04+, CentOS 7+, or macOS 15+ on Apple Silicon
- **Compiler**: GCC 10.5.0+, Clang 13.0.0+, or Apple Clang from Xcode Command Line Tools
- **CMake**: 3.18.0+
- **clang-format / clang-tidy**: exactly version **20** (enforced by `make fmt` / `make lint`)

### Build

```bash
git clone https://github.com/antgroup/vsag.git
cd vsag
./scripts/deps/install_deps.sh
make release
```

The dependency script detects Linux versus macOS. On macOS it installs or locates the
Homebrew dependencies and uses Apple's Accelerate framework where appropriate. The supported
macOS path includes native arm64 C++ and Python builds. Published C++ archives and production
PyPI wheels remain Linux-only; macOS wheels are available through [TestPyPI](pyvsag.md#nightly-builds-testpypi).

Other common Makefile targets:

- `make debug` — plain debug build (no sanitizers; tests/tools/examples disabled by default).
- `make dev` — developer configuration: debug + tests + tools + examples.
- `make test` — build with tests enabled and run the unit + functional suites.
- `make cov` — build with coverage instrumentation; run tests afterwards to generate the report.
- `make asan` / `make tsan` — sanitizer-enabled builds.
- `make pyvsag` — build the Python wheel.
- `make dist-pre-cxx11-abi` / `dist-cxx11-abi` / `dist-libcxx` — build redistributable tarballs.

See [Building](../development/building.md) for details.

## Python (pyvsag)

```bash
pip install pyvsag
```

The wheel is `py3-none-manylinux_2_28`: Linux `x86_64` or `aarch64` with glibc 2.28 or later, and
CPython 3.10 or later. See [pyvsag](pyvsag.md) for requirements, building from source, and usage.

## Node.js / TypeScript

```bash
npm install vsag
```

The bindings source lives under `typescript/` and the npm package name is `vsag`.

## Optional Features

Enable or disable at CMake configure time with these cache options:

- `ENABLE_INTEL_MKL=ON` — Intel MKL acceleration.
- `ENABLE_LIBAIO=ON` — Linux AIO for the `async_io` data-cell backend.
- `ENABLE_LIBURING=ON` — Linux `io_uring` backend; requires liburing.
- `ENABLE_TOOLS=ON` — build tools under `tools/` (including `eval_performance`).
- `ENABLE_EXAMPLES=ON` — build sample programs under `examples/cpp/`.

If you build through the project Makefile, the corresponding environment variables are
`VSAG_ENABLE_INTEL_MKL=ON`, `VSAG_ENABLE_LIBAIO=ON`, `VSAG_ENABLE_TOOLS=ON`, and
`VSAG_ENABLE_EXAMPLES=ON`. `ENABLE_LIBURING` is currently a direct CMake option; configure it
with `cmake -S . -B build-release -DENABLE_LIBURING=ON`.

## C++ client compatibility

Full VSAG source builds use C++20 internally; installed public headers and APIs support C++17 clients. CUDA, Node.js bindings and standalone Lite remain C++17. The Ubuntu installer requires Ubuntu 24.04+ for GCC 13 and LLVM 20. Older distributions require a manually prepared toolchain. Prebuilt packages retain their existing glibc baselines; match `_GLIBCXX_USE_CXX11_ABI` to the selected package.
