<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# Building

This page explains how to build VSAG from source, package it, and publish a release.

## Prerequisites

- **OS**: Ubuntu 20.04+, CentOS 7+, or macOS 15+ on Apple Silicon.
- **Compiler**: GCC 10.5.0+, Clang 13.0.0+, or Apple Clang from Xcode Command Line Tools.
- **CMake**: 3.18.0+.
- **Ninja**: preferred when available; Unix Makefiles are the fallback.
- **clang-format / clang-tidy**: exactly version 20 (CI enforces this).
- Optional: HDF5 (for `tools/eval/eval_performance`), libaio (`async_io` backend), liburing (`uring_io` on Linux), and Intel MKL.

The official Docker dev image already contains the matching toolchain:

```bash
docker pull vsaglib/vsag:ubuntu
```

## Quick start

```bash
git clone https://github.com/antgroup/vsag.git
cd vsag
./scripts/deps/install_deps.sh
make release
```

The dependency script picks the installer for your Linux distribution or macOS. Prebuilt `pyvsag` wheels are published for Linux (`manylinux_2_28_x86_64`, `manylinux_2_28_aarch64`) and Apple Silicon macOS 15+ (`macosx_15_0_arm64`), while standalone C++ and C release archives target Linux `x86_64`. A plain `make release` writes `build-release/src/libvsag.{a,so}` (`.dylib` on macOS).

## Makefile targets

Run `make help` for the full list. Common targets:

```text
debug       Debug build (tests/tools/examples OFF by default)
release     Release build (tests/tools/examples OFF by default)
dev         Developer build: debug + tests + tools + examples
test        Build with tests enabled and run unit + functional tests
cov         Build with coverage instrumentation
asan / tsan Build with AddressSanitizer / ThreadSanitizer
test_asan / test_tsan  Run unit tests under the sanitizer
fmt         Run clang-format
lint        Run clang-tidy
fix-lint    Apply clang-tidy fix-its in place (destructive)
pyvsag      Build the pyvsag py3-none wheel
dist-pre-cxx11-abi / dist-cxx11-abi / dist-libcxx  Build redistributable tarballs
clean / clean-release  Remove build trees
```

The targets use Ninja when a usable `ninja` exists, otherwise Unix Makefiles. An explicit generator wins, for example `make debug CMAKE_GENERATOR='Unix Makefiles'`. Build trees are generator-specific, so run the matching clean target before you switch generators.

Pass `DEBUG_BUILD_DIR` as a plain path, such as `make asan DEBUG_BUILD_DIR="custom build"`. The recipes quote it for CMake, so do not embed literal quotes.

## Environment variables / CMake options

The Makefile maps `VSAG_ENABLE_*` variables to CMake cache options (`ENABLE_*`). Defaults match a plain `make release`.

| Makefile variable | CMake option | Default | Effect |
| --- | --- | --- | --- |
| `VSAG_ENABLE_INTEL_MKL` | `ENABLE_INTEL_MKL` | `OFF` | Use Intel MKL for BLAS; OpenBLAS otherwise |
| `VSAG_ENABLE_LIBAIO` | `ENABLE_LIBAIO` | `ON` on Linux | Enable the `async_io` backend via libaio |
| `VSAG_ENABLE_TOOLS` | `ENABLE_TOOLS` | `OFF` | Build utilities under `tools/` |
| `VSAG_ENABLE_EXAMPLES` | `ENABLE_EXAMPLES` | `OFF` | Build samples under `examples/cpp/` |
| n/a | `ENABLE_LIBURING` | `OFF` | Enable the Linux `uring_io` backend when liburing is installed |
| n/a | `ENABLE_CUDA` | `OFF` | Build the optional CUDA backend; needs an NVIDIA toolkit |
| n/a | `CMAKE_BUILD_TYPE` | set by target | Debug or Release |

Other Makefile variables: `COMPILE_JOBS` (default `6`), `DEBUG_BUILD_DIR` (default `./build/`), `RELEASE_BUILD_DIR` (default `./build-release/`), `CMAKE_INSTALL_PREFIX`, and `CMAKE_GENERATOR`.

When you call CMake directly, use the cache option names:

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_INTEL_MKL=ON
cmake --build build-release -j
```

Without liburing, or on non-Linux systems, a `uring_io` configuration logs a one-time warning and falls back to `buffer_io`. With `ENABLE_CUDA=OFF`, VSAG compiles a stub that exports the same symbols, so callers link unconditionally and check for a device at run time.

### Datacell compile parallelism

`COMPILE_JOBS` limits the whole build. `DATACELL_COMPILE_JOBS=0` (the default) adds no separate cap. On memory-limited Ninja builders, set a positive cap shared by the datacell and RaBitQ factory object libraries:

```bash
make asan COMPILE_JOBS=24                         # all sources share 24 jobs
make asan COMPILE_JOBS=3 DATACELL_COMPILE_JOBS=1   # ARM CI: at most one datacell compile
```

Direct CMake callers use `-DVSAG_DATACELL_COMPILE_JOBS=N`. The cap applies to all build modes and cannot exceed the global limit. Positive values require Ninja; other generators use `0`. The ARM Linux/macOS ASan jobs set `1`; other jobs inherit the global limit.

### Build performance benchmark

The weekly build benchmark runs as a profile of the nightly workflow. Dispatch it from `main` with `main` or a full commit SHA from `main` history:

```bash
gh workflow run nightly-ci.yml --ref main -f profile=build-performance -f ref=main
gh workflow run nightly-ci.yml --ref main -f profile=build-performance -f ref=<full-main-history-sha>
```

## Offline / air-gapped builds

VSAG downloads third-party libraries at configure and build time. In restricted networks, set the per-dependency `VSAG_THIRDPARTY_*` variables to a local path or an internal mirror. See [Offline / Air-gapped Builds](offline_build.md).

## C++ standard and compiler validation

Full VSAG CPU targets build with C++20. Installed public headers and the `vsag::vsag` target support C++17 clients. CUDA translation units, Node.js bindings, and standalone Lite stay on C++17.

Linux development uses GCC 13 as the primary compiler and Clang 20 as the second compiler. The GCC 10.5.0 / Clang 13.0.0 baseline stays a compatibility target: Nightly CI compiles the library and tests with it, and releases re-check the library only. The Ubuntu installer requires Ubuntu 24.04+ and installs GCC 13 and LLVM 20; other distributions need a matching toolchain. CI images use Ubuntu 26.04, and Ubuntu 24.04 stays a development and runtime target. Published packages keep their manylinux/glibc baselines, and clients do not need a C++20 compiler.

Use a separate build directory per compiler:

```bash
make test DEBUG_BUILD_DIR=build_gcc13 EXTRA_DEFINED="-DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13"
make test DEBUG_BUILD_DIR=build_clang20 EXTRA_DEFINED="-DCMAKE_C_COMPILER=clang-20 -DCMAKE_CXX_COMPILER=clang++-20"
```

For CUDA, pick a host compiler that the installed toolkit supports. CMake defaults `CMAKE_CUDA_HOST_COMPILER` to the CPU compiler; override it with `EXTRA_DEFINED="-DENABLE_CUDA=ON -DCMAKE_CUDA_HOST_COMPILER=/path/to/toolkit-supported-g++"`. CPU-only checks do not validate CUDA builds.

## Python wheel (pyvsag)

```bash
make pyvsag
pip install wheelhouse/pyvsag-*.whl
```

- The wheel is `py3-none`: one build per architecture serves every CPython 3.10+.
- `make pyvsag` runs `scripts/python/local_build_wheel.sh` and writes to `wheelhouse/`.
- On Linux with Docker, cibuildwheel builds in the `manylinux_2_28` image and runs part of `tests/python`. Then `scripts/python/check_wheel_libs.py` fails if the wheel bundles or links libgfortran, libquadmath, libaio, or liburing. The check is skipped unless `VSAG_USE_SYSTEM_DEPS=OFF`.
- On Linux without Docker, or on Apple Silicon macOS 15+ (`arm64`), the script builds a native wheel (`linux_<arch>` on Linux, `macosx_15_0_arm64` on macOS with statically linked OpenBLAS and LLVM OpenMP 20.1.8), installs the wheel into the active virtual environment (or a new `.venv/`), and runs `tests/python`.
- The wheel ships `libvsag_c`, built with `ENABLE_PYBINDS=ON` and `ENABLE_LIBAIO=OFF`. A non-Docker build accepts `VSAG_ENABLE_LIBAIO=ON python -m build --wheel python`.

See [pyvsag](../guide/pyvsag.md) for installation and runtime behavior.

## Distribution tarballs

```bash
make dist-pre-cxx11-abi   # _GLIBCXX_USE_CXX11_ABI=0
make dist-cxx11-abi       # _GLIBCXX_USE_CXX11_ABI=1
make dist-libcxx          # libc++ (Clang)
```

Each tarball holds headers, static and shared libraries, and version metadata. For a local dry run of the release packaging script:

```bash
COMPILE_JOBS=6 bash ./scripts/release/dist.sh
VSAG_THIRDPARTY_ENV_FILE="/path/to/dependency urls.env" bash ./scripts/release/dist.sh
```

`VSAG_THIRDPARTY_ENV_FILE` is optional. It holds ASCII `VSAG_THIRDPARTY_<NAME>=URL` lines, including [pin-qualified names](offline_build.md). Values are literal: no `export`, quotes, or inline comments. Duplicate keys and invalid lines fail before the image build. An explicitly empty or unreadable path is an error. Raise `COMPILE_JOBS` only if the machine has enough memory.

### Standalone C archive

`bash scripts/release/dist_c.sh` builds `dist/vsag-c-<tag>-linux-x86_64.tar.gz` in the `manylinux_2_28` image. Docker is required. It uses the `vsag_c` options of `python/setup.py`, so it ships the same library that `pyvsag` loads. The archive contains `include/vsag/vsag_c_api.h`, `include/vsag/vsag_eval_c_api.h`, `lib/libvsag_c.so` (with `libstdc++` and `libgcc` linked statically and only `vsag_*` exported), a `README.txt` with runtime requirements, and `LICENSE` and `NOTICE` when present.

It needs Linux x86_64 with glibc 2.28+ and `libgomp.so.1`, but no C++ runtime:

```bash
cc -std=c11 -I<prefix>/include client.c -L<prefix>/lib -lvsag_c
```

`bash scripts/release/check_c_archive.sh <archive> <tag>` checks the layout, glibc symbol versions, exported symbols, `DT_NEEDED`, `RPATH`, and the exact `VSAG_RELEASE_VERSION=<tag>` marker. It then builds and runs `tests/c_client/vsag_c_client.c` as a pure C client. The release workflow runs it in an AlmaLinux 8 (glibc 2.28) container.

### Release C++ archives

A release builds two Linux x86_64 archives once from the pinned `source_sha`: `vsag-vX.Y.Z-pre-cxx11-abi.tar.gz` (glibc 2.17 baseline) and `vsag-vX.Y.Z-cxx11-abi.tar.gz` (glibc 2.28 baseline). `scripts/release/tag_source.sh` tags the checkout first, so `libvsag.so` and `BUILD_INFO` carry the release version.

Each archive is installed in a clean Ubuntu 24.04 environment and tested with GCC 13 and Clang 20 for its libstdc++ ABI. Clients need a C++17 toolchain with the matching `-D_GLIBCXX_USE_CXX11_ABI` value. Runtime libraries are glibc at the baseline, `libaio.so.1`, `libgomp.so.1`, `libm`, and `libgcc_s`; the C++ standard library is linked statically. Ubuntu 24.04+ ships `libaio.so.1t64`, so create a `libaio.so.1` compatibility link there.

## Release publishing

Only users with the `Maintain` or `Admin` role can run the `Release` workflow (`.github/workflows/release.yml`), and only from `main`. Every job builds the pinned commit. Prereleases are not supported.

### Stable release (operation=release)

Inputs: `release_version` (`X.Y.Z` without the `v` prefix; tag `vX.Y.Z` must not exist yet) and `source_sha` (a full 40-character SHA reachable from `main`, where `src/vsag.cpp` contains the `VSAG_RELEASE_VERSION` marker line).

The run builds and verifies six files: `vsag-vX.Y.Z-pre-cxx11-abi.tar.gz`, `vsag-vX.Y.Z-cxx11-abi.tar.gz`, `vsag-c-vX.Y.Z-linux-x86_64.tar.gz`, `pyvsag-X.Y.Z-py3-none-manylinux_2_28_x86_64.whl`, `pyvsag-X.Y.Z-py3-none-manylinux_2_28_aarch64.whl`, and `pyvsag-X.Y.Z-py3-none-macosx_15_0_arm64.whl`. Each wheel must report version `X.Y.Z`, embed the exact `VSAG_RELEASE_VERSION=vX.Y.Z` marker, and pass install tests on its target platform.

### Sealing the verified release files

After all gates pass, the `release-manifest` job writes `release-manifest.json` with `scripts/release/make_release_manifest.py create` (recording each file's size and SHA-256) and uploads `release-bundle-vX.Y.Z` (the six files plus the manifest) and `release-reports-vX.Y.Z` (all validation reports) with 30-day retention. The run summary shows the recovery deadline; after it expires, start a new release run. To re-check a downloaded bundle:

```bash
python3 scripts/release/make_release_manifest.py verify --manifest release-manifest.json --files-dir files [--version X.Y.Z --tag vX.Y.Z --source-sha <sha>]
```

### Approving and publishing a release

- Sealing records the package index from the repository variable `VSAG_RELEASE_PYPI` (`testpypi` by default, or `pypi`). Later changes to the variable do not affect that run.
- The `publish` job waits for a reviewer of the protected `release` environment.
- After approval it re-verifies the bundle, then creates tag `vX.Y.Z` at `source_sha`.
- It uploads the six files and the manifest to a draft GitHub Release, uploads the wheels with PyPI Trusted Publishing, and makes the release public. Matching files are skipped; conflicts stop the run.
- With `testpypi`, the GitHub Release stays a draft.
- `publish-verify` checks the public assets on all three platforms and runs `scripts/release/smoke_pyvsag.py`.

This workflow is the only publishing path; it uses no PyPI API token. The tag push does not trigger the compatibility index, so dispatch it after a public release:

```bash
gh workflow run release.yml -f operation=index -f version=vX.Y.Z
```

To switch production to PyPI: finish the [rehearsal](#rehearsing-the-release), register a PyPI Trusted Publisher for `pyvsag` (workflow `release.yml`, environment `release`), restrict `release` to `main`, set `VSAG_RELEASE_PYPI=pypi`, and run the first release. Then delete the `PYPI_API_TOKEN` secret and revoke the token.

### Recovering an interrupted publication

If `publish` stops partway, do not start a new release while the bundle is still available:

```bash
gh workflow run release.yml -f operation=recover -f original_run_id=<release run id>
```

The original run must have sealed successfully and must have exactly one unexpired bundle and its publish intent. `publish` runs again after a fresh approval and uploads only missing files. A hash conflict or a tag on another commit stops it.

### Development releases (operation=dev)

A `Maintain` or `Admin` can publish the pyvsag wheels of one `main` commit as a dev release:

```bash
gh workflow run release.yml --ref main -f operation=dev
gh workflow run release.yml --ref main -f operation=dev -f source_sha=<sha>
```

- The version is `X.(Y+1).0.devN`, where `vX.Y.Z` is the nearest stable tag and `N` counts the commits since it. For example, `v1.1.0` plus 240 commits gives `1.2.0.dev240`.
- A tagged commit is rejected; use `operation=release` for it.
- A dev run publishes only wheels. It creates no tag or GitHub Release and skips the archives and the compatibility and concurrency gates.
- A version can be published once. The nightly TestPyPI workflow uses the same scheme, so a `testpypi` dev run for a commit it already published fails early.
- Users install with `pip install --pre pyvsag`. For TestPyPI:

```bash
pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ pyvsag==<version>
```

### Weekly development release

`release.yml` publishes the `main` head as a dev release every Monday at 02:00 UTC, only in `antgroup/vsag`. It skips when the head is tagged or its version already exists. The scheduled run uses the `dev-release` environment, which has no reviewers, allows only `main`, and rejects non-dev versions. It needs a second PyPI Trusted Publisher for environment `dev-release`. To pause it, an Admin adds a required reviewer to `dev-release`.

### Handling a defective release

Never delete or move a published tag or GitHub Release.

1. Edit the release title and notes to state the defect and the replacement version.
2. Decide whether to [yank](https://docs.pypi.org/project-management/yanking/) the version. Yank a wheel that installs incorrectly.
3. Never reuse a version number. Publish `X.Y.(Z+1)` through a new release run.

### Rehearsing the release

Before the first production release, rehearse in a fork against TestPyPI. Register a TestPyPI Trusted Publisher for workflow `release.yml` and environment `release`, keep `VSAG_RELEASE_PYPI=testpypi`, use an unused version, and adapt `REPOSITORY` and `REF` in the fork's `scripts/release/release_candidate.py`. Test normal publication, interruption plus `operation=recover`, and a hash conflict that must stop `publish`. Record the run links in [#3541](https://github.com/antgroup/vsag/issues/3541).
