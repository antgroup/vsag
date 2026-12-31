<!-- agent-hints
canonical: docs/agents/build-and-test.md
purpose: Build, test, and development environment rules for VSAG
key-facts:
  - clang-format and clang-tidy must be version 20 exactly
  - Preferred build path is the published Docker image
  - Use the make targets listed below instead of raw cmake
related:
  - ../../DEVELOPMENT.md
  - ../docs/en/src/development/building.md
last-reviewed: 2026-12-22
-->

# Build And Test

## Preferred commands

```bash
make debug
make test
make test-module MODULE=datacell
make fmt
make lint
make fix-lint
make cov
make release
make pyvsag
```

Prefer these targets over invoking `cmake` directly so behavior matches CI.

`make pyvsag` writes the wheel to `wheelhouse/`; install it into a clean virtual environment before
running `tests/python`. See the [pyvsag guide](../docs/en/src/guide/pyvsag.md).

For OSS agent changes, run `python -m pytest tests/python/test_agent_*.py` with the
installed wheel and the `[agent]` HTTP dependencies. The base wheel includes the
native OSS client. No Python OSS SDK or cloud credentials are needed. Loopback tests
verify signed requests, ranges, acknowledgement handling and concurrent publication.

With `ENABLE_PYBINDS=ON`, the wheel and C archive build the native client into
`libvsag_c`. Install libcurl 7.55+ development files and, on Linux, OpenSSL development
files before building. The Linux client loads `libcurl.so.4` and `libcrypto.so.3`
or `libcrypto.so.1.1` when opening an OSS agent. macOS supplies both HTTP and signing
through system libraries. The Linux C ABI build uses a pinned
`lonesha256` archive for checksums. An offline build can set
`VSAG_THIRDPARTY_LONESHA256` to its local `file://` URL.
The suite includes raw CFFI validation, recovery of Python-generated snapshots
and process termination during pending maintenance.

To validate the optional standalone C++ agent, use a Python environment with the built
`pyvsag` wheel for the loopback tests.
The interoperability test exits the C++ writer without flushing, then alternates
Python and C++ checkpoints and verifies recovery in both directions.

```bash
cmake -S . -B build-agent -DENABLE_TESTS=ON -DENABLE_PERSON_AGENT=ON
cmake --build build-agent --parallel 4 --target person_agent_tests oss_store_test agent_interop
build-agent/tests/person_agent_tests
python tests/agent/oss_stub.py build-agent/tests/oss_store_test
python tests/agent/interop.py build-agent/tests/agent_interop
```

For an opt-in end-to-end test on real OSS, install the matching wheel and
`ossutil` v2. Use a private scratch prefix that supports append, read, list
and delete. Export `OSS_BUCKET`, `OSS_REGION`, `OSS_PREFIX`, `OSS_ACCESS_KEY_ID`
and `OSS_ACCESS_KEY_SECRET` in the process environment. For STS include
`OSS_SESSION_TOKEN`. Use `OSS_ENDPOINT` for a custom HTTPS endpoint. The
default is V4. Set `OSS_SIGNATURE_VERSION=v1` only on a legacy service that
requires it.

```bash
cmake --build build-agent --parallel 4 --target live_oss_writer
python tests/agent/live_oss.py build-agent/tests/live_oss_writer
```

This command creates synthetic records under a fresh UUID, incurs OSS charges
and kills four child processes. It checks recovery before the first snapshot,
a lost append response, automatic snapshots and foreground progress during
publication. It counts recovery requests and compares retries with the
parent's receipts. The driver uses `ossutil`
to inspect snapshots and remove only this run's keys, even on assertion failure.
If the driver itself is interrupted, inspect the printed run ID under `OSS_PREFIX`.
Versioned buckets can retain previous versions. The regular test suite never
requires a live bucket.

`make test-module MODULE=<name>` is the local acceleration path for one unit-test subsystem. The maintained module names are `gpu`, `simd`, `common`, `algorithm`, `factory`, `attr`, `datacell`, `layout`, `quantization`, `storage`, `io`, `utils`, and `impl`. It accepts the same `CASE` and `SHARD` runtime arguments as `make test`; use the aggregate `make test` path before submitting changes.

## Development environment

- Recommended: use the published Docker development image
  (`vsaglib/vsag:ubuntu`).
- Hosted CI on main uses [`ci-main-*` platform tags](../../docker/README.md)
  for OpenBLAS (amd64 and arm64) and MKL (amd64). Hosted jobs pull these
  images from GHCR; adjacent Docker Hub comments retain the alternative addresses
  for debugging. Lite and Lint validate preinstalled LLVM 20 tools instead of
  installing packages at job runtime. These images are
  published to both `vsaglib/vsag` on Docker Hub and
  `ghcr.io/antgroup/vsag` on GitHub Container Registry.
- Supported local environments include Ubuntu 20.04+, CentOS 7+, and macOS 15+ (`arm64`).
- Compiler baseline: GCC 10.5.0+ or Clang 13.0.0+. Development/CI uses GCC 13 and Clang 20.
- Build baseline: CMake 3.18.0+.

See [`DEVELOPMENT.md`](../../DEVELOPMENT.md) for the full setup walkthrough.

## Required tool versions

- `clang-format` must be version **20** exactly.
- `clang-tidy` must be version **20** exactly.

Do not assume newer versions are acceptable; the repository enforces these
versions for consistent formatting and diagnostics. CI will fail otherwise.

## Testing expectations

- New features should include tests.
- Bug fixes should include regression coverage.
- Contributions are expected to maintain at least **90% code coverage** on the
  C++ library code (sources under `src/` and public headers under `include/`).
  `make test` builds and runs the unit + functional suite but does **not**
  enable coverage instrumentation. To produce the coverage report locally use
  the `make cov` flow (which configures the build with `ENABLE_COVERAGE=ON`)
  followed by `VSAG_TEST_SEED=424242 bash scripts/testing/test_parallel_bg.sh`
  and `bash scripts/coverage/collect_cpp_coverage.sh`. The C++ report combines the
  non-daily unit and functional suites, but measures only maintained production
  sources under `src/` and `include/`; it excludes the generated
  `src/version.h` and vendored `include/vsag/expected.hpp`. Python sources and
  platform paths not compiled by the coverage job are not part of this metric.

### Adding a functional index test

Use a normal Catch2 `TEST_CASE` with `[ft]` and the index tag (for example,
`[ivf]`). Add a configuration in the owning case; for a positive dense
build + KNN check, reuse [`TestBuildAndSearch`](../../tests/fixtures/build_and_search.h).
[`test_ivf_build.cpp`](../../tests/index/ivf/test_ivf_build.cpp) shows how to join that check without
editing the helper or a registry.

Put feature-specific cases in the owning file under `tests/index/<index>/`.
For a new feature file, use `test_*.cpp`; the `functests` build picks it up
automatically, including in nested directories. See the [IVF batch tests](../../tests/index/ivf/test_ivf_batch_search.cpp)
for an independent parameterized example.

### Find a compiled case by behavior

```bash
python3 scripts/testing/team_test_shards.py find-cases --tag hgraph user defined io
```

Only cases in the current binary can match. `name`, `tags` and `run_argv` use
its original Catch2 identity. `title` and `capabilities` include local
[discovery aliases](../../scripts/testing/functional_case_aliases.json) for legacy
names. Use `--tag` for exact registered tags or `--capability` for the extended
set, e.g. `find-cases --tag ivf --capability batch`. Words also search titles,
capabilities and source basenames (including variants like `filter`/`filters`).
These hints describe a case, not every parameter combination. They never select
CI shards or change Daily ownership. For new cases prefer a descriptive Catch2
name and existing tags; add aliases only when preserving an existing identity.
`daily_owner` is an ownership classification, not a planned run.
Execute `run_argv` as-is to save a report in a new temporary directory.
Same-name cases get separate commands
when Catch2 tags can distinguish them (`--with-tag` / `--without-tag`). Otherwise
no command is emitted; local filtering does not change CI shard grouping.

### Verify one edited case

Rebuild before checking: the runner verifies the binary, not the source tree.
For an existing `build` directory configured with tests enabled:

```bash
cmake --build build --target functests -j 8
python3 scripts/testing/team_test_shards.py run-case 'IVF Batch Search Statistics' \
  --output-dir "$(mktemp -d)/case" --show-assertions
```

`run-case` prints the compiled source location and tags, fails on zero or ambiguous
matches or an incomplete, failed, or skipped execution, and saves the XML report.
`--show-assertions` includes `CAPTURE` values for inspecting generator combinations;
listing the case only proves registration. Omit the option for a smaller report.
For a named `SECTION`, add `--require-section 'exact section name'` (repeatable).
This still runs the full case and fails unless the XML records a successful assertion
in a non-skipped section with that exact name (top-level or nested). A skip
still fails the replay, even if the section also recorded successful assertions.
The check does not verify generator values.

For routing, PR functional shards normally exclude `[daily]`. The functional Daily
planner also includes ordinary non-hidden cases in its core; `[pr]` does not mean
PR-only. When moving `DAILY_GENERATE` cases, preserve their
[Daily adapter routing](../../scripts/testing/daily_parameters.py).

## C++ standard and compiler validation

Full VSAG CPU implementation targets require C++20; installed public headers and the `vsag::vsag` target support C++17 clients. CUDA translation units, Node.js bindings, and standalone Lite stay on C++17. Linux development uses GCC 13 as the primary compiler and Clang 20 as the second compiler. Use separate build directories:

```bash
make test DEBUG_BUILD_DIR=build_gcc13 EXTRA_DEFINED="-DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13"
make test DEBUG_BUILD_DIR=build_clang20 EXTRA_DEFINED="-DCMAKE_C_COMPILER=clang-20 -DCMAKE_CXX_COMPILER=clang++-20"
```

The Ubuntu dependency installer requires Ubuntu 24.04+ and installs GCC 13 and LLVM 20 (using apt.llvm.org if needed). Other distributions need a matching toolchain prepared manually. Compiler requirements concern source builds, not the glibc baseline of prebuilt packages. Existing manylinux release baselines and both libstdc++ ABI choices are preserved. Installing a package does not require a C++20 client compiler.

Maintained CI container images use Ubuntu 26.04 with GCC 13 and LLVM 20. Ubuntu 24.04 remains a development and runtime compatibility target. Published packages retain their existing manylinux/glibc baselines; validate their Ubuntu 24.04 runtime compatibility separately from the Ubuntu 26.04 CI build.

TSan CI sets `OPENBLAS_NUM_THREADS=1` because the system OpenBLAS library is not instrumented. This keeps BLAS work on the calling thread while VSAG thread pools and concurrent tests remain enabled; sanitizer failures still fail the job.

See [Daily regression budgets and seven-day rotation](daily-regression.md) for the opt-in Daily profile, reproduction, and acceptance boundaries.
