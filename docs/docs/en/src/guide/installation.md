<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python, c, typescript
-->

# Installation

Install VSAG from prebuilt packages for Python (`pyvsag`), Node.js (`vsag`, when published), or Linux `x86_64` C++ and C applications, or compile the library from source on Linux and Apple Silicon macOS. Prebuilt C++ archives and installed headers support C++17 client applications without requiring a C++20 consumer toolchain.

| Path | Best for | Supported platforms | Entry point |
| --- | --- | --- | --- |
| Prebuilt packages | Application development in Python, C++17+, C11+, or Node.js without compiling VSAG | Python wheels on Linux (`x86_64`, `aarch64`) and macOS 15+ (`arm64`); C++/C archives on Linux `x86_64`; Node.js 22+ with matching platform packages | `pip install pyvsag`, `npm install vsag` (after publication), or [GitHub Releases](https://github.com/antgroup/vsag/releases) |
| Docker dev container | Contributing to VSAG or running tests with a pre-configured toolchain | Linux container hosts | `docker pull vsaglib/vsag:ubuntu` |
| Building from source | Custom CMake flags (`ENABLE_INTEL_MKL`, `ENABLE_LIBURING`, `ENABLE_CUDA`), static linking, or custom Linux baselines | Linux (`x86_64`, `aarch64`) and macOS 15+ (`arm64` on Apple Silicon) | `./scripts/deps/install_deps.sh` and `make release` |

## Prebuilt packages

### Python (`pyvsag`)

```bash
pip install pyvsag
```

`pyvsag` calls the VSAG C ABI (`libvsag_c`) through `cffi`, so a single `py3-none` wheel per CPU architecture serves every supported CPython version without depending on the CPython or NumPy C ABI:

- **Platforms**: Linux `x86_64` and `aarch64` with glibc 2.28+ (`manylinux_2_28_x86_64`, `manylinux_2_28_aarch64`), and macOS 15+ `arm64` on Apple Silicon (`macosx_15_0_arm64`). Earlier stable PyPI releases shipped Linux `manylinux_2_28` wheels only, whereas the current release and weekly development workflows (plus nightly [TestPyPI](pyvsag.md#nightly-builds-testpypi) builds and local `make pyvsag`) also build `macosx_15_0_arm64` wheels. Windows and musl-based distributions (such as Alpine) have no prebuilt wheels.
- **Python**: CPython 3.10+ (tested on 3.10–3.14). `numpy` and `cffi` install automatically, and the wheel bundles its OpenMP runtime.

See [Python (pyvsag)](pyvsag.md) for TestPyPI installation, local wheel builds, and Python API details.

### Node.js / TypeScript (`vsag`)

Use Node.js 22+ with npm. The prebuild CI targets Linux x64/arm64 (Ubuntu 24.04, glibc 2.39+) and Apple Silicon (macOS 15+). These are test targets, not a public release announcement. Only after the matching platform packages and `vsag` are published to your trusted registry, run `npm install vsag` with optional dependencies enabled. For source builds, install the C++ prerequisites and Node headers, then run:

```bash
cd typescript
npm ci
npm run build
npm test
```

See `examples/typescript/103_index_hgraph.ts`. Dense operations take `Float32Array` and block the calling thread. Call `close()` to release the index.

#### Breaking changes for JavaScript users

- `build` and `add` return failed IDs as a `BigInt64Array`. `getMinMaxId()` returns `bigint` fields. Pass a signed 64-bit `bigint` or a safe integer to `checkIdExist`.
- Catch exceptions and inspect `error.code`. Wrong argument types can raise `TypeError` (`INVALID_ARGUMENT`); native failures raise `Error`. `remove` now throws on failure, so `0` means no vectors were removed. `calcDistancesById` throws `INTERNAL_ERROR` if the native distance count differs from the number of IDs.

### Standalone C++ and C archives

[GitHub Releases](https://github.com/antgroup/vsag/releases) provides three prebuilt archives for **Linux `x86_64`**:

| Archive | Target ABI and glibc baseline | Contents |
| --- | --- | --- |
| `vsag-vX.Y.Z-cxx11-abi.tar.gz` | C++ `libstdc++` ABI 1 (`-D_GLIBCXX_USE_CXX11_ABI=1`), glibc 2.28+ (`manylinux_2_28`) | `include/vsag/`, `lib/libvsag.so`, `lib/libvsag_static.a`, and CMake package `vsag::vsag` |
| `vsag-vX.Y.Z-pre-cxx11-abi.tar.gz` | C++ `libstdc++` ABI 0 (`-D_GLIBCXX_USE_CXX11_ABI=0`), glibc 2.17+ (`manylinux2014`) | Same headers, libraries, and `vsag::vsag` CMake package for pre-C++11 ABI toolchains |
| `vsag-c-vX.Y.Z-linux-x86_64.tar.gz` | Pure C ABI, glibc 2.28+ (`manylinux_2_28`) | `include/vsag/vsag_c_api.h`, `include/vsag/vsag_eval_c_api.h`, and `lib/libvsag_c.so` |

Client integration requirements:

- **Installed public C++ headers support C++17 clients**: Although VSAG compiles its internal implementation as C++20, all public headers under `include/vsag/` and the exported `vsag::vsag` CMake target require only C++17 (`-std=c++17` or newer).
- **Match `_GLIBCXX_USE_CXX11_ABI`**: Compile C++ clients with `-D_GLIBCXX_USE_CXX11_ABI=1` or `0` matching the extracted C++ archive; mismatched `std::string` ABI symbols fail at link time.
- **Runtime libraries**: `libvsag.so` links `libstdc++` statically and requires `glibc` (2.17+ or 2.28+ per archive), `libgomp.so.1`, and `libaio.so.1` at runtime (on Ubuntu 24.04+, `libaio1t64` installs `libaio.so.1t64`; create a `libaio.so.1` symlink if missing). The standalone C archive links both `libstdc++` and `libgcc` statically, requiring only `glibc` 2.28+ and `libgomp.so.1` — see [C API](c_api.md).

After extracting a C++ archive (or running `make install`), link via CMake with `CMAKE_PREFIX_PATH` pointed at the install prefix:

```cmake
find_package(vsag CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE vsag::vsag)
```

## Building from source

### Official Docker image

The development container ships with GCC 13, Clang/LLVM 20 (including `clang-format` 20 and `clang-tidy` 20), CMake 3.18+, Ninja, and HDF5 pre-installed:

```bash
docker pull vsaglib/vsag:ubuntu
docker run -it --rm -v "$(pwd)":/work -w /work vsaglib/vsag:ubuntu bash
```

### Host requirements

- **Language standards**: Full VSAG CPU builds compile internally as **C++20**. Installed public headers (`include/vsag/`) and `vsag::vsag` remain **C++17-compatible**. Optional CUDA targets (`ENABLE_CUDA=ON`, CUDA Toolkit 11.8+), Node.js bindings (`ENABLE_NODE_BINDS=ON`), and standalone [VSAG Lite](../development/lite_first.md) (`lite/CMakeLists.txt`) compile as **C++17**.
- **Compilers**: Minimum verified source-build baseline is **GCC 10.5.0+** or **Clang 13.0.0+** on Linux, or **Apple Clang** from Xcode Command Line Tools on macOS. Active Linux development and CI use **GCC 13** and **Clang 20**.
- **Operating systems and `./scripts/deps/install_deps.sh`**:
  - **Ubuntu 24.04+ (`x86_64`, `aarch64`)**: `./scripts/deps/install_deps.sh` automatically provisions GCC 13, LLVM 20 (`clang-20`, `clang-format-20`, `clang-tidy-20`, `lld-20`, `libomp-20-dev`), CMake, Ninja, `ccache`, OpenBLAS, LAPACKE, `libaio-dev`, `liburing-dev`, `libcurl4-openssl-dev`, `python3-dev`, and `intel-mkl` on `x86_64` (set `VSAG_INSTALL_INTEL_MKL=OFF` to skip MKL).
  - **Older or RHEL-family Linux distributions (`x86_64`, `aarch64`)**: Automatic Ubuntu toolchain setup requires Ubuntu 24.04+. On CentOS, RHEL, Rocky, AlmaLinux, Alibaba Cloud Linux, or Anolis, `scripts/deps/install_deps_centos.sh` installs system libraries (`openblas-devel`, `lapack-devel`, `libaio-devel`, `libcurl-devel`, `libgomp`, `python3-devel`) via `yum` without upgrading the compiler. On older distributions such as Ubuntu 20.04/22.04 or CentOS 7 / RHEL 8, prepare GCC 10.5.0+ (or Clang 13.0.0+) and CMake 3.18+ manually.
  - **macOS 15+ on Apple Silicon (`arm64`)**: Requires Xcode Command Line Tools (`xcode-select --install`) and [Homebrew](https://brew.sh/). `./scripts/deps/install_deps.sh` installs Homebrew `cmake`, `ninja`, `ccache`, `llvm@20`, `libomp`, `openblas`, and `gcc` (`gfortran`), while CMake builds with Apple Clang (`libc++`) and Apple's **Accelerate** framework for LAPACK. macOS 14 and Intel Macs are not supported.
- **CMake and generator**: **CMake 3.18+** (local macOS `make pyvsag` wheel builds require **CMake 3.20+** and `perl` on `PATH`). `Makefile` targets prefer **Ninja** automatically when `ninja` is available and fall back to `Unix Makefiles`.
- **Formatting and linting tools**: `clang-format` and `clang-tidy` must be **version 20** exactly when running `make fmt` or `make lint` (not required for `make release`).

### Build steps and `Makefile` targets

```bash
git clone https://github.com/antgroup/vsag.git
cd vsag
./scripts/deps/install_deps.sh
make release
sudo make install   # optional: installs into CMAKE_INSTALL_PREFIX (default /usr/local/)
```

Common `Makefile` targets:

| Target | Purpose |
| --- | --- |
| `make release` | Reproducible Release build in `build-release/` (`ENABLE_CCACHE=OFF`; tests, tools, and examples `OFF`). |
| `make install` | Installs headers, libraries, and CMake package files from `build-release/` into `CMAKE_INSTALL_PREFIX`. |
| `make debug` | Plain Debug build in `build/` (`ENABLE_CCACHE=ON`, no sanitizers; tests, tools, and examples `OFF`). |
| `make dev` | Full developer Debug build in `build/` with tests, Python C bindings, tools, and examples enabled. |
| `make test` | Builds Debug test binaries and runs the unit and functional test suites. |
| `make pyvsag` | Builds a `py3-none` Python wheel into `wheelhouse/` via `scripts/python/local_build_wheel.sh`. |
| `make dist-cxx11-abi` / `make dist-pre-cxx11-abi` / `make dist-libcxx` | Builds redistributable Release binaries for `_GLIBCXX_USE_CXX11_ABI=1`, `0`, or `libc++`. |
| `make asan` / `make tsan` / `make cov` | Builds with AddressSanitizer, ThreadSanitizer, or code-coverage instrumentation. |
| `make fmt` / `make lint` | Formats code with `clang-format` 20 or runs `clang-tidy` 20 static checks. |

See [Building](../development/building.md) for parallel job tuning and sanitizer workflows, and [Offline / Air-gapped Builds](../development/offline_build.md) for `VSAG_THIRDPARTY_*` mirror configuration.

### Optional CMake and `Makefile` feature flags

| `Makefile` variable | CMake cache option | Default | Effect |
| --- | --- | --- | --- |
| `VSAG_ENABLE_INTEL_MKL` | `ENABLE_INTEL_MKL` | `OFF` | Uses Intel MKL for BLAS operations (`x86_64` only). |
| `VSAG_ENABLE_LIBAIO` | `ENABLE_LIBAIO` | `ON` (Linux) / `OFF` (macOS) | Enables Linux `libaio` for the `async_io` disk backend. |
| *(via `EXTRA_DEFINED`)* | `ENABLE_LIBURING` | `OFF` | Enables the Linux `io_uring` (`uring_io`) backend; requires `liburing`, otherwise falls back to `buffer_io`. See [Disk-Backed Search](../scenarios/disk_search.md). |
| `VSAG_ENABLE_TOOLS` | `ENABLE_TOOLS` | `OFF` | Builds CLI utilities under `tools/` (including `eval_performance`; requires `ENABLE_CXX11_ABI=ON`). |
| `VSAG_ENABLE_EXAMPLES` | `ENABLE_EXAMPLES` | `OFF` | Builds C++ sample programs under `examples/cpp/`. |
| *(via `EXTRA_DEFINED`)* | `ENABLE_CUDA` | `OFF` | Builds the optional CUDA backend (C++17; requires CUDA Toolkit 11.8+). |

Pass `VSAG_ENABLE_*` variables or `EXTRA_DEFINED` to `make`, or configure CMake directly:

```bash
make release VSAG_ENABLE_TOOLS=ON VSAG_ENABLE_EXAMPLES=ON EXTRA_DEFINED="-DENABLE_LIBURING=ON"
# Or with CMake directly:
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_INTEL_MKL=ON -DENABLE_LIBURING=ON
cmake --build build-release --parallel 6
```

## Next steps

- [5-Minute Quickstart](quickstart.md) — build, search, save, and reload your first `hgraph` index in Python or C++.
- [Core Concepts](core_concepts.md) — review `Dataset` ownership, metric distance formulas, quantization pipelines, and JSON parameters.
- [Python (pyvsag)](pyvsag.md), [C API](c_api.md), and [Node.js / TypeScript (vsag)](../api/typescript.md) — explore language-specific packaging and runtime details.
- [Building](../development/building.md) — configure offline mirrors, custom build directories, and developer test targets.
