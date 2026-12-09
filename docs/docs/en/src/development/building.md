# Building

This page documents how to build VSAG from source.

## Build phase and cache reporting

The collector preserves Ninja history for clean, warm-cache, and unchanged no-op phases.
A no-op is verified only when available Ninja telemetry records zero build edges and the
command succeeds; missing telemetry is explicitly unverified. Every observed category,
including nested production modules such as datacell, tools, examples, and unclassified
work, appears in JSON and Markdown. Multi-output edges count once. Cumulative edge time
sums overlapping parallel durations and is not wall time; nested ExternalProject work
is included in its parent edge rather than individually timed.

Cacheable-request hit rate is `hits / (hits + misses)`. Available uncacheable reasons,
including `could_not_use_precompiled_header`, are reported separately; missing counters
and zero denominators are `null` in JSON and `n/a` in Markdown. Overall cache coverage is
unavailable because compiler invocations bypassing ccache are not measured. Raw counters
remain in JSON. This reporting does not change PCH or cache correctness settings.

Dependency preparation timers cover source preparation and archive restoration before
configure, not all dependency work: further downloads, configuration, compilation and
installation occur in configure/build phases. Peak RSS from `/usr/bin/time -v` is the
maximum resident set size reported for the timed command and waited-for children, not
the sum of simultaneously resident build processes.

## Prerequisites

- **OS**: Ubuntu 20.04+, CentOS 7+, or macOS 15+ on Apple Silicon
- **Compiler**: GCC 10.5.0+, Clang 13.0.0+, or Apple Clang from Xcode Command Line Tools
- **CMake**: 3.18.0+
- **Ninja**: preferred when available; Unix Makefiles are used as the fallback
- **clang-format / clang-tidy**: exactly version 20 (enforced)
- Optional: HDF5 (for `tools/eval/eval_performance`), libaio (for the `async_io` data-cell backend),
  liburing (for `uring_io` on Linux), Intel MKL.

We recommend using the official Docker dev image, which already contains the matching toolchain:

```bash
docker pull vsaglib/vsag:ubuntu
```

## Makefile Targets

Running `make help` prints a concise list; the most common targets are:

```text
debug       Build debug binaries (no sanitizers; tests/tools/examples OFF by default)
release     Build release binaries (tests/tools/examples OFF by default)
dev         Developer build: debug + tests + tools + examples
test        Build with tests enabled and run unit + functional tests
cov         Build with coverage instrumentation enabled
asan        Build with AddressSanitizer
tsan        Build with ThreadSanitizer
fmt         Run clang-format
lint        Run clang-tidy
fix-lint    Apply clang-tidy fix-its in-place (destructive)
pyvsag      Build the pyvsag py3-none wheel
dist-pre-cxx11-abi  Build redistributable tarball (pre-C++11 ABI)
dist-cxx11-abi      Build redistributable tarball (C++11 ABI)
dist-libcxx         Build redistributable tarball (libc++)
clean       Remove build trees
```

These targets prefer Ninja when a usable `ninja` executable is available. Otherwise they fall back
to Unix Makefiles. An explicit generator always wins; for example, use
`make debug CMAKE_GENERATOR='Unix Makefiles'` to request the fallback directly. Because CMake build
trees are generator-specific, run the matching clean target before changing the generator for an
existing build directory.

For configure/build targets, pass `DEBUG_BUILD_DIR` as a plain path, for example
`make asan DEBUG_BUILD_DIR="custom build"`. The shell removes these command-line quotes;
the recipes quote the path when invoking CMake. Do not embed literal quote characters in the variable.

## Dependency size metrics

The build metrics JSON uses schema version 3. Each dependency's `local_bytes` (the Markdown
report's **Local size**) is an aggregate of file sizes, not allocated disk space. It replaces
`source_bytes` and `build_bytes`: HDF5 and OpenBLAS build in their source trees, and ANTLR4's
binary directory is nested under its source tree, so those categories cannot be separated reliably.

For ExternalProject dependencies, the aggregate counts the entire dependency prefix once,
including source, build, install, and any metadata inside that prefix. Shared `BUILD_INFO_DIR`
files (by default `.vsag-build-info`: temporary files, stamps, logs, and metadata) are excluded
from both `local_bytes` and the preparation table's `external_build_bytes`; neither measures all
ExternalProject storage. For FetchContent dependencies, it
sums the sibling `<name>-src` and `<name>-build` trees. Symlink entries are excluded. Separately
cached ExternalProject archives are reported in the preparation table, not added to `local_bytes`.
System dependencies show zero because host installations are not measured; unclassified or missing
trees also contribute zero. This is a snapshot of the measured local trees, not a source-only size
or a measurement of generated build artifacts alone.
## PR ASan builds and standalone build benchmarks

> **Legacy no-op measurements are not trustworthy until [#2899](https://github.com/antgroup/vsag/pull/2899).** The standalone workflow deliberately fails its preflight on collectors without the supported schema 3 `true_noop` reporting. Separating PR builds does not itself fix the collector. While the prerequisite is unmerged, scheduled runs fail clearly instead of publishing misleading legacy baselines.

PR CI's **ASan Build X86** runs one `make asan COMPILE_JOBS=3`, with Ninja, compile commands, system OpenBLAS, examples and tools enabled. The Makefile still enables tests, Sanitize and ASan/UBSan; changed-source lint, downstream tests, compatibility checks and build artifacts retain their existing contracts. `ccache --zero-stats` resets counters, **not cached objects**. The build step logs elapsed time, and an always-run step prints verbose/fallback cache diagnostics without hiding a build failure. ccache stays enabled in its default directory on the disposable GitHub-hosted VM; no compiler cache is restored or saved between jobs. PR X86 dependency archives intentionally change from restore-and-save to **restore-only** (`actions/cache/restore@v5`), preventing PR contexts from writing archives back to the shared cache; this policy is not limited to the standalone benchmark.

The **Nightly CI / Build Performance X86** profile (`.github/workflows/nightly-ci.yml`, `profile=build-performance`) runs weekly on Mondays at 03:23 UTC on upstream `main`, or manually from Actions. It is not a PR required check and uses separate concurrency, an Ubuntu 24.04 hosted runner, a 180-minute timeout and 14-day report retention. Once the workflow is on the default branch, for example:

```bash
gh workflow run nightly-ci.yml --ref main -f profile=build-performance -f ref=main
# Or use a full 40-character commit SHA reachable from this repository's main:
gh workflow run nightly-ci.yml --ref main -f profile=build-performance -f ref=<full-main-history-sha>
```

The workflow must itself be dispatched from `main` (other workflow branches are skipped). It explicitly checks out `antgroup/vsag` upstream `main`, accepts only `main` or a full SHA in that fetched upstream history, and records the actual checked-out SHA (not the dispatch event SHA) and the main baseline in `target.txt`. PR refs, arbitrary branches and unmerged feature commits are intentionally rejected. Therefore a draft migration branch cannot benchmark itself through this entry point; hosted dispatch and end-to-end validation remain pending until the workflow and supported collector are available on main. Scheduled execution is disabled on forks.

Security is deliberately conservative: read-only contents permission, no business secrets, no persisted checkout credentials, quoted environment input with SHA/ancestry validation, and a fixed workflow-owned Ubuntu package list instead of privileged installation scripts from the selected ref. Packages match the PR's OpenBLAS-only host setup; keep these lists synchronized. Dependencies are checked out at pinned revisions by the existing composite action; download archives are restored **without saving**. There is no compiler-cache restore/save. The fresh benchmark job owns `build/` and `.benchmark-ccache`; `--clear-ccache` never touches the normal PR cache. Default `build/` retains compatibility with the existing collector/Makefile API.

“Cold” means a clean build with an empty **compiler cache**, not a cold network or dependency-source download. The collector's existing CLI measures configure → cold build → clean → warm ccache rebuild → no-op without another clean between warm and no-op. Reports include JSON, Markdown, phase logs, peak RSS, Ninja statistics and ccache details; `toolchain.txt` records tool versions and actual workflow environment values, while `collector-command.txt` records the shell-escaped collector invocation executed by the workflow. The collector's phase logs remain authoritative for the underlying build commands/options; dependency preparation time/cache metadata remain in its report. The compiler-cache key is descriptive metadata, not evidence of restored cache. Parallel cumulative edge time is not wall time, and cache hit rates do not cover bypassed/PCH/link work; missing telemetry must not be read as zero.

The preflight checks the known schema 3 capability without executing the collector; it is not a proof of measurement correctness. After collection, the workflow additionally requires success, available Ninja telemetry, `true_noop: true` and zero build edges. #2899 can report a false no-op without failing collection, so this workflow fails such runs and preserves their raw reports for diagnosis. Residual generated/check edges require inspecting the logs and the collector's build-edge classification. Unknown future schemas fail closed until reviewed. This trades temporary red/absent baselines for avoiding confidently mislabeled measurements; do not bypass the gate to restore legacy reports. Recheck #2899's final API and tests after merge, including missing logs, rewritten history, multi-output edges and source/header rebuilds. This migration does not modify the collector, PCH, compiler flags or persistent caching.

## Step-by-Step

```bash
git clone https://github.com/antgroup/vsag.git
cd vsag
./scripts/deps/install_deps.sh
make release
```

The dependency script selects the matching Linux distribution or macOS installer. macOS support
currently targets the arm64 C++ build; published archives and Python wheels remain Linux-focused.

Resulting binaries from a plain `make release`:

- Library: `build-release/src/libvsag.{a,so}`

Examples and tools are not built by default. To include them, either use `make dev`, or enable
the corresponding Makefile variables (`VSAG_ENABLE_EXAMPLES=ON`, `VSAG_ENABLE_TOOLS=ON`) or the
underlying CMake cache options (`-DENABLE_EXAMPLES=ON`, `-DENABLE_TOOLS=ON`).

## Environment Variables / CMake Options

The Makefile exposes a few `VSAG_ENABLE_*` environment variables that are translated into CMake
cache options (`ENABLE_*`). Defaults below reflect a plain `make release`.

| Makefile env var | CMake option | Default | Effect |
|------------------|--------------|---------|--------|
| `VSAG_ENABLE_INTEL_MKL` | `ENABLE_INTEL_MKL` | `OFF` | Use Intel MKL for BLAS kernels |
| `VSAG_ENABLE_LIBAIO` | `ENABLE_LIBAIO` | `ON` on Linux | Enable the `async_io` data-cell backend via libaio |
| `VSAG_ENABLE_TOOLS` | `ENABLE_TOOLS` | `OFF` | Build utilities under `tools/` |
| `VSAG_ENABLE_EXAMPLES` | `ENABLE_EXAMPLES` | `OFF` | Build sample programs under `examples/cpp/` |
| n/a | `ENABLE_LIBURING` | `OFF` | Enable the Linux `uring_io` backend when liburing is installed |
| n/a | `ENABLE_CUDA` | `OFF` | Build the optional CUDA backend; requires an NVIDIA toolkit |
| n/a | `CMAKE_BUILD_TYPE` | driven by Makefile target | Debug / Release |

When invoking CMake directly instead of using `make`, use the underlying CMake cache option names:

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_INTEL_MKL=ON
cmake --build build-release -j
```

To enable `io_uring`, install liburing and add `-DENABLE_LIBURING=ON`. On non-Linux systems or
when liburing is unavailable, VSAG compiles without native `io_uring` support; a configuration
that requests `uring_io` then logs a one-time warning and falls back to `buffer_io`.

## Offline / Air-gapped Builds

VSAG downloads its third-party libraries at configure/build time. In offline or
restricted-network environments, set the per-dependency `VSAG_THIRDPARTY_*`
environment variables to fetch each archive from a local path or an internal
mirror (internal HTTP server, object storage, etc.). See
[Offline / Air-gapped Builds](offline_build.md) for the full list of variables
and worked examples.

## Python Wheel (pyvsag)

```bash
make pyvsag
pip install wheelhouse/pyvsag-*.whl
```

The wheel is a `py3-none` package, so one build per architecture serves every supported CPython
(3.10+). `make pyvsag` runs `scripts/python/local_build_wheel.sh` from the repository root and
writes the wheel to `wheelhouse/`. With Docker it builds inside the `manylinux_2_28` image (via
cibuildwheel) and runs part of `tests/python` there, leaving the host environment untouched. It then runs `scripts/python/check_wheel_libs.py`, which fails if the wheel bundles or links libgfortran, libquadmath, libaio, or liburing (skipped when `VSAG_USE_SYSTEM_DEPS` is not `OFF`, since system OpenBLAS pulls in libgfortran). Without
Docker it falls back to a plain `python -m build`, installs the wheel into the active virtual
environment and runs `tests/python` against it; that wheel carries a `linux_<arch>` tag instead of
`manylinux_2_28`. Outside an active virtual environment the script creates `.venv/` in the
repository.

The wheel contains `libvsag_c`, built with `ENABLE_PYBINDS=ON` and `ENABLE_LIBAIO=OFF`. In a build
without Docker, `VSAG_ENABLE_LIBAIO=ON` overrides this (for example
`VSAG_ENABLE_LIBAIO=ON python -m build --wheel python`); the variable is not forwarded into the
Docker build. See [pyvsag](../guide/pyvsag.md) for installing the wheel, running against an in-tree
build, and the runtime behavior.

## Distribution Tarballs

For ABI-compatible redistribution use one of:

```bash
make dist-pre-cxx11-abi   # _GLIBCXX_USE_CXX11_ABI=0
make dist-cxx11-abi       # _GLIBCXX_USE_CXX11_ABI=1
make dist-libcxx          # libc++ (Clang)
```

The produced tarballs contain headers, static/shared libraries, and version metadata.

## Release Publishing

To publish a new GitHub Release, run the `Release` workflow from `main` in the GitHub Actions tab
with `operation=release` and these inputs:

- `release_version`: the stable release version as `X.Y.Z` without the `v` prefix. The workflow
  derives the tag `vX.Y.Z`, which must not already exist on the remote.
- `source_sha`: the full 40-character commit SHA to release; it must be a commit reachable from
  `main`. The candidate gate (`Require release entry points in the candidate`) only requires that
  `src/vsag.cpp` contains the `VSAG_RELEASE_VERSION` marker line and that every candidate-side
  build entry point exists at `source_sha`, so an older candidate commit can be released as long
  as it has them.

Release tooling is split by what it touches. Verifiers that only inspect finished artifacts
(`release_candidate.py`, `tag_source.sh`, `fetch_compatibility_fixtures.py` with
`compatibility_fixtures.json`, `check_concurrency_report.py`, `check_c_archive.sh`,
`check_cxx_archive.sh`, `check_verified_digests.sh`, `check_release_wheels.py` and
`make_release_manifest.py`) run from the workflow commit (`github.workflow_sha`), extracted
outside the source tree, so fixing a verifier does not require a new release source; note that
`check_c_archive.sh` still compiles the candidate's own `tests/c_client`. Build steps and checks
that build the candidate's own sources (`dist.sh`, `dist_c.sh`, the wheel build/test composite
actions and the compatibility tests) come from the candidate.

Only users with the `Maintain` or `Admin` repository role may start the workflow. Any other
initiator, a non-`main` ref, an invalid version, or a commit outside `main` is rejected before any
build starts. Every job builds from the pinned commit, so the release keeps that SHA even if `main`
advances during the run. Prereleases are not supported.

### pyvsag release wheels

The same `operation=release` run also builds the three final pyvsag wheels from the pinned
commit: Linux x86_64, Linux aarch64 (manylinux 2.28) and macOS 15 arm64. The checkout is tagged
`vX.Y.Z` before the build, so the wheel metadata and the bundled `libvsag_c` both report exactly
`X.Y.Z`, and a verification job accepts exactly these three files:

- `pyvsag-X.Y.Z-py3-none-manylinux_2_28_x86_64.whl`
- `pyvsag-X.Y.Z-py3-none-manylinux_2_28_aarch64.whl`
- `pyvsag-X.Y.Z-py3-none-macosx_15_0_arm64.whl`

That job checks each wheel's `METADATA` name/version, its `WHEEL` tag, the required
`pyvsag/_version.py` member (which must declare `X.Y.Z`) and the delimited
`VSAG_RELEASE_VERSION=vX.Y.Z` marker embedded in the native library, and records
its SHA-256 and size. The marker must match exactly, including its `VSAG_RELEASE_VERSION=` prefix
and its NUL terminator, so a library carrying `vX.Y.Z0` or `vX.Y.Z-dirty` is rejected. Every wheel
is then installed and exercised on its target platform (Linux x86_64, Linux aarch64 and macOS 15
arm64), and the installed `pyvsag.__version__` must equal `X.Y.Z`. The verified wheels are then
sealed into the release bundle and, once the release is approved, published as GitHub Release
assets and to the package index; see [Approving and publishing a release](#approving-and-publishing-a-release).

For a local dry run of the same packaging script, run:

```bash
COMPILE_JOBS=6 bash ./scripts/release/dist.sh
```

For accelerated dependency downloads in both ABI containers, optionally set
`VSAG_THIRDPARTY_ENV_FILE` to a readable regular file on the host (quote paths containing spaces):

```bash
VSAG_THIRDPARTY_ENV_FILE="/path/to/dependency urls.env" bash ./scripts/release/dist.sh
```

Use ASCII `VSAG_THIRDPARTY_<NAME>=URL` lines, with uppercase letters, digits and underscores
in names, including [pin-qualified names](offline_build.md). URLs must start with a scheme
such as `https://` and contain no whitespace; do not use `export`, quotes or inline comments.
Blank lines and full-line `#` comments are allowed; LF, CRLF and a missing final newline work.
Values are literal: `=`, `&`, `#` and `$` are preserved without shell expansion. Duplicate keys,
invalid entries and lines longer than 65,534 bytes (excluding line endings) fail before image builds.
File values override image defaults; host dependency variables are not forwarded or modified.
CMake prefers pinned names over legacy names and retains default URLs as download fallbacks.
An unset path preserves existing behavior; an explicitly empty or unreadable path is an error.

You can increase `COMPILE_JOBS` if your machine has enough memory, but the default is conservative
to avoid out-of-memory failures in CI runners.

### Standalone C archive

`bash scripts/release/dist_c.sh` builds `dist/vsag-c-<tag>-linux-x86_64.tar.gz`, a C-only
package for hosts that have no C++ toolchain. Docker is required. The archive is built in
the same `manylinux_2_28` image as the C++ packages, with the `vsag_c` options of
`python/setup.py` (`ENABLE_PYBINDS=ON`), so it ships exactly the library `pyvsag` loads.
`COMPILE_JOBS` and the optional `VSAG_THIRDPARTY_ENV_FILE` behave as in `dist.sh`.

The tarball contains:

- `include/vsag/vsag_c_api.h`: the public C ABI (`vsag_*` functions and opaque handles).
- `include/vsag/vsag_eval_c_api.h`: the evaluation extension of the same ABI.
- `lib/libvsag_c.so`: the shared library. `libstdc++` and `libgcc` are linked statically and
  only `vsag_*` symbols are exported.
- `README.txt`: the runtime requirements of that exact binary.
- `LICENSE` and `NOTICE` when the source tree provides them.

Runtime requirements are Linux x86_64 with glibc >= 2.28, plus the `DT_NEEDED` libraries
listed in `README.txt` (the C library and the GCC OpenMP runtime `libgomp.so.1`). No C++
runtime package is needed, so a C client builds with:

```bash
cc -std=c11 -I<prefix>/include client.c -L<prefix>/lib -lvsag_c
```

`bash scripts/release/check_c_archive.sh <archive> <tag>` validates an archive without a
build tree. It checks the layout, that every required glibc symbol version is at most
`VSAG_MAX_GLIBC` (default `2.28`), that every shipped header preprocesses cleanly against the
packaged `include/` directory (a compiler failure fails the check), that every exported dynamic
symbol starts with `vsag_` and that every function declared by those headers is exported, that
`DT_NEEDED` stays within the runtime allowlist (no `libstdc++`, `libgcc_s`, `libgfortran`,
`libaio` or `liburing`), that no absolute `RPATH`/`RUNPATH` leaked, and that the library
contains the exact NUL-terminated marker string `VSAG_RELEASE_VERSION=<tag>`. That line must
match in full, so `v1.2.30` or `v1.2.3-dirty` never satisfies a `v1.2.3` archive. It then
compiles `tests/c_client/vsag_c_client.c` against the packaged headers and library as a pure C
client (`-std=c11`, no `-lstdc++`, linked with `-lm`), and runs it. The `Release` workflow runs
that verifier in an AlmaLinux 8 (glibc 2.28) container, so the archive is proven on its
oldest supported glibc. The archive is then sealed into the release bundle and published with
the other verified files.

### Release C++ archives

The two Linux x86_64 C++ archives, `vsag-vX.Y.Z-pre-cxx11-abi.tar.gz` and
`vsag-vX.Y.Z-cxx11-abi.tar.gz`, are built exactly once from the pinned `source_sha`. Before the
container build, `scripts/release/tag_source.sh` tags the checked-out commit with the final
version and asserts that `git describe` resolves to that tag alone, so the version embedded in
`libvsag.so` and recorded in `BUILD_INFO` is the release version. Each archive must contain the
exact, delimited marker `VSAG_RELEASE_VERSION=<tag>`; a library built from another revision (for
example `v9.9.90` or `v9.9.9-dirty`) fails instead of matching the tag as a substring.

Each archive is then verified the way users receive it: downloaded into a clean Ubuntu 24.04
environment, installed, and exercised once per supported libstdc++ ABI with GCC 13 and Clang 20.
For every combination the workflow checks that

- a C++17 client compiles, links and runs against the archive with the matching
  `_GLIBCXX_USE_CXX11_ABI` value;
- the highest required glibc symbol version stays within the archive baseline: 2.17 for the
  pre-C++11 ABI (manylinux2014) and 2.28 for the C++11 ABI (manylinux_2_28);
- `libvsag.so` exports `vsag::init()`, `vsag::version()` and `vsag::Factory::CreateIndex(...)`,
  embeds the exact `VSAG_RELEASE_VERSION=vX.Y.Z` marker, and ships the public headers, the `vsag`
  CMake package and a `BUILD_INFO` whose tag, version and commit match;
- every `NEEDED` entry resolves and no build-machine path leaks into `RPATH`/`RUNPATH`.

Two independent gates must pass before anything is published. The source-build check builds the
pinned commit from source with GCC 13 and Clang 20 for both libstdc++ ABI values, runs the
existing unit tests, audits the C++ standard level of the debug and release objects, and runs a
C++17 client against the installed library. The archive check exercises the two produced
archives the way users receive them, as described above. Only when both gates succeed does the
workflow seal the archives for publication, and sealing requires the archive bytes to match the
SHA-256 digests recorded by each successful archive verification job: every verification job
records the digest of the archive it verified, and the `release-manifest` job asserts that all
four records exist, that each archive has two matching records, and that every recorded digest
equals the digest of the file it seals. Publication therefore only uploads archives that the
verification jobs themselves digested; it is not a byte-for-byte reproducibility claim about
independent rebuilds.

Both archives need a C++17 toolchain configured for the matching ABI
(`-D_GLIBCXX_USE_CXX11_ABI=0` or `1`; a mismatch fails to link) and the following runtime
libraries, which mainstream distributions provide: glibc at or above the baseline above,
`libaio` (`libaio.so.1`), the GNU OpenMP runtime (`libgomp.so.1`), `libm` and `libgcc_s`. The
C++ standard library is linked into `libvsag.so` statically, so the archive adds no `libstdc++`
runtime dependency; your client still links the standard library from its own toolchain.
Ubuntu 24.04 and later ship only the time64 rebuild of `libaio` as `libaio.so.1t64`; there the
archive needs a `libaio.so.1` compatibility link, which the verification environments create.

### Sealing the verified release files

After every gate passes — compatibility, HGraph concurrency, C archive verification, the C++
archive verification matrix, toolchain checks, and the wheel checks and install tests — the
`release-manifest` job ("Seal the verified release files") downloads the six final files:
`vsag-vX.Y.Z-pre-cxx11-abi.tar.gz`, `vsag-vX.Y.Z-cxx11-abi.tar.gz`,
`vsag-c-vX.Y.Z-linux-x86_64.tar.gz`, and the three
`pyvsag-X.Y.Z-py3-none-{manylinux_2_28_x86_64,manylinux_2_28_aarch64,macosx_15_0_arm64}.whl`
wheels. It re-checks the two C++ archives against the digests recorded by the verification jobs,
and the C archive against the digest recorded by the glibc 2.28 verification job, then writes
`release-manifest.json` with `scripts/release/make_release_manifest.py create`.

The manifest records `schema_version` (`1`), `repository`, `version`, `tag`, `source_sha`,
`run_id`, `run_attempt` and `files`, in that fixed order; every entry in `files` lists `name`,
`kind` (`cxx-archive`, `c-archive` or `wheel`), `size` and `sha256`:

```json
{
  "schema_version": 1,
  "repository": "antgroup/vsag",
  "version": "X.Y.Z",
  "tag": "vX.Y.Z",
  "source_sha": "<40-character commit sha>",
  "run_id": 1234567890,
  "run_attempt": 1,
  "files": [
    {"name": "vsag-vX.Y.Z-pre-cxx11-abi.tar.gz", "kind": "cxx-archive",
     "size": 96234051, "sha256": "<64 lowercase hex characters>"},
    ...
  ]
}
```

The run summary shows that manifest table, a table with the result of every gate job, the
artifact IDs and the recovery deadline.

The job uploads `release-bundle-vX.Y.Z`, which holds a `files/` directory with exactly the six
files plus `release-manifest.json`, and `release-reports-vX.Y.Z`, which holds every validation
report — including the Linux wheel install-test reports and the installed-client toolchain
reports — plus the manifest, one directory per source artifact. Both are kept for 30 days from
upload. The recovery deadline is the earlier of the two artifacts' actual `expires_at`, and the
job fails if the repository's artifact retention limit would make it shorter than 29 days.
Publication and recovery must use this bundle before the deadline; after it expires, start a new
release run.

Anyone can re-check a downloaded bundle against the manifest, which enforces the exact six-file
set, every size and every SHA-256:

```bash
python3 scripts/release/make_release_manifest.py verify --manifest release-manifest.json --files-dir files [--version X.Y.Z --tag vX.Y.Z --source-sha <sha>]
```

`publish` now waits for the sealed bundle and for approval in the `release` environment, so
nothing is published unless the bundle was created and re-verified.

### Approving and publishing a release

The "Seal the verified release files" job resolves the package index from the repository variable
`VSAG_RELEASE_PYPI` (`testpypi` by default, or `pypi`) as soon as the release is sealed, and
records it in the `release-publish-intent-vX.Y.Z` artifact next to `release-bundle-vX.Y.Z`.
Changing `VSAG_RELEASE_PYPI` after sealing therefore does not affect that run: publication, and any
recovery started from the same sealed bundle, always use the recorded index.

Once `release-manifest` succeeds, the `publish` job ("Publish the approved release") waits for a
required reviewer of the protected GitHub environment `release` to approve the run. Repository
admins designate the reviewers; "Prevent self-review" is left disabled, so an eligible initiator
who is also a reviewer may approve their own run, and mandatory second-person approval is
deferred.

After approval the job downloads `release-bundle-vX.Y.Z` and `release-publish-intent-vX.Y.Z` by
artifact ID, re-verifies the bundle with `make_release_manifest.py verify` before contacting any
external service, and checks that the intent belongs to the same tag and the same run. It then:

- publishes to the index recorded in the publication intent, so a changed `VSAG_RELEASE_PYPI`
  cannot redirect an approved release;
- creates the tag `vX.Y.Z` at the pinned `source_sha`; an existing tag must already point to it;
- creates or reuses a draft GitHub Release and uploads the six files plus `release-manifest.json`.
  Assets that already match are skipped, incomplete uploads are replaced, and a conflicting asset
  stops the run;
- uploads the three wheels with PyPI Trusted Publishing: existing identical files are skipped and a
  different file with the same name stops the run. It then polls the index JSON until all three
  files match the manifest;
- makes the GitHub Release public.

On `antgroup/vsag`, a run whose index is `testpypi` keeps the GitHub Release as a draft; only a
production release published to PyPI becomes public. Publication of one tag is serialized by a
concurrency group per tag. `publish-report` always runs after a publication attempt and writes
the tag, release, asset and index state to the run summary, so a partial publication is visible.

This workflow is the only publishing path: publishing a GitHub Release by hand no longer builds
or uploads wheels, and no PyPI API token is used.

Prerequisites: the `release` environment must exist; a Trusted Publisher must be registered on
the target index for repository `antgroup/vsag`, workflow `release.yml` and environment
`release`, which is separate from the publisher used by `pyvsag-testpypi.yml`; and the
repository variable `VSAG_RELEASE_PYPI` must be set.

### Switching production to PyPI

`VSAG_RELEASE_PYPI` defaults to `testpypi`, so while it stays `testpypi` every release on
`antgroup/vsag` remains a draft. To switch production publishing to PyPI:

1. Complete the TestPyPI rehearsal (see [Rehearsing the release](#rehearsing-the-release)).
2. Register a PyPI Trusted Publisher for project `pyvsag`: owner `antgroup`, repository `vsag`,
   workflow `release.yml`, environment `release`.
3. Restrict the `release` environment's deployment branches to `main`.
4. Set the repository variable `VSAG_RELEASE_PYPI` to `pypi`.
5. Run the first production release and confirm that `publish` and all three `publish-verify`
   jobs succeed and that the GitHub Release is public.
6. Only then delete the repository secret `PYPI_API_TOKEN` and revoke that token on PyPI.

### Verifying the published release

`publish-verify` runs on Linux x86_64, Linux aarch64 and macOS 15 arm64 after a publication. Each
job checks that the public tag points at `source_sha` and that the release is public, then
downloads the public `release-manifest.json` (its hash must equal the sealed one) and, on x86_64,
every asset, comparing size and SHA-256. Each job then installs `pyvsag==X.Y.Z` from the index
with `pip`, retrying while the CDN catches up, checks that the file is the manifest wheel for
that platform with the same SHA-256 and that the installed version is `X.Y.Z`, and runs the smoke
test `scripts/release/smoke_pyvsag.py`.

The tag is created with the workflow's `GITHUB_TOKEN`, which does not trigger the `push: tags`
compatibility-index generation. After a public release, dispatch it explicitly to add the
compatibility index for that tag. Set `version` to the tag that was just released. The workflow
defines no default for `version` and rejects any value that is not an existing `vX.Y.Z` tag, so a
dispatch that forgets it fails instead of building an index for the wrong tag:

```bash
gh workflow run release.yml -f operation=index -f version=vX.Y.Z
```

### Recovering an interrupted publication

If `publish` stops partway through, do not start a new release run while `release-bundle-vX.Y.Z`
is still available. Dispatch the same workflow with `operation=recover` and `original_run_id` set
to the release run whose bundle should be published:

```bash
gh workflow run release.yml -f operation=recover -f original_run_id=<release run id>
```

`recover-locate` checks that the initiator has the `Maintain` or `Admin` role, that the original
run is a completed `workflow_dispatch` run of `release.yml` on `main` whose "Seal the verified
release files" job succeeded, and that exactly one non-expired `release-bundle-v*` artifact
exists. An expired bundle, or more than one candidate bundle, is rejected; start a new release
run instead.

`recover-locate` also requires the `release-publish-intent-v*` artifact of that same run: recovery
publishes to the index recorded there, so a run without an intent is rejected. The intent is
written by the seal job, so every run whose "Seal the verified release files" job succeeded has
one; a run that never sealed has to be replaced by a new release run.

`publish` then runs again with a fresh approval and skips everything already published with
matching hashes — the tag, existing release assets and existing wheels — uploading only what is
missing. It stops on a hash conflict or on a tag that points to a different commit. Recovery must
start before the recovery deadline shown in the original run's summary; the bundle, its reports and
the intent are all kept for 30 days.

### Development releases (operation=dev)

To let users try unreleased `main` changes, a `Maintain` or `Admin` can manually publish the
pyvsag wheels of one `main` commit to the package index. Users then install them with
`pip install --pre pyvsag` for the newest dev build, or `pip install pyvsag==<version>` for a
specific one.

Start the `Release` workflow from `main` with `operation=dev` and leave `release_version` empty.
`source_sha` is optional: empty means the current `main` head, otherwise it must be a full
40-character SHA reachable from `main`.

```bash
gh workflow run release.yml --ref main -f operation=dev
gh workflow run release.yml --ref main -f operation=dev -f source_sha=<sha>
```

The version is computed automatically as `X.(Y+1).0.devN`, where `vX.Y.Z` is the nearest stable
tag reachable from the commit and `N` is the number of commits since it; for example `v1.1.0`
plus 240 commits becomes `1.2.0.dev240`. This is the same scheme as the nightly TestPyPI builds.
A commit that already carries a tag is rejected, so use `operation=release` for it. Dev versions
are prereleases, so a plain `pip install pyvsag` keeps installing the latest stable release.
When `VSAG_RELEASE_PYPI` selects TestPyPI (or is unset), the wheels exist only there, so point
pip at that index and keep PyPI for the dependencies:

```bash
pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ pyvsag==<version>
```

The workflow run summary prints the exact command for the index it published to.

### Weekly development release

`release.yml` also runs on a schedule every Monday at 02:00 UTC (10:00 Asia/Shanghai) and publishes
the current `main` head as a dev release, using the same version scheme, wheel validation and
post-publish verification as a manual `operation=dev` run. It only runs in `antgroup/vsag`.

The run is skipped — and reported as successful with a "Dev release skipped" summary — when the
`main` head already carries a tag, or when its version already exists on the index, i.e. no new
commits landed on `main` since the last dev release.

Approval differs from a manual run: a manual dev run waits for approval in the `release`
environment, while the scheduled run publishes through the `dev-release` environment, which has no
required reviewers and only allows the `main` branch. Only the dev publish job may use
`dev-release`, and it refuses to upload anything whose version is not a development version
(`X.Y.0.devN`), so the environment cannot publish a stable release.

Maintainers must set this up once: create the `dev-release` environment (deployment branches:
`main` only, no required reviewers), and on PyPI add a second Trusted Publisher for the `pyvsag`
project with repository `antgroup/vsag`, workflow `release.yml` and environment `dev-release`.
Without it the scheduled upload fails at the Trusted Publishing step.

The schedule cannot be paused on its own without disabling the whole workflow; instead, an Admin
can temporarily block it by adding a required reviewer to `dev-release`, after which the run waits
for approval like a manual one.

A dev run starts with the candidate checks (role, `main` reachability and a version that is not
already on the index), builds the three wheels (Linux x86_64, Linux aarch64, macOS arm64), checks
them (version metadata and the native `git describe` marker matching the commit) and installs and
tests each one. The `dev-publish` job then waits for approval in the `release` environment and
uploads through Trusted Publishing to the index selected by the repository variable
`VSAG_RELEASE_PYPI` (`pypi` or `testpypi`; `testpypi` by default). Finally every platform
downloads and smoke-tests the published wheel.

A dev run does not create a git tag or a GitHub Release, does not build the C or C++ archives, and
skips the compatibility and concurrency gates.

A version can be published only once, so re-running the workflow for the same commit fails at the
candidate check; publish a newer `main` commit instead. Because the nightly pyvsag TestPyPI
workflow already uploads `main` builds with the same version scheme, a dev run targeting
`testpypi` for a commit the nightly already published fails early by design.

### Handling a defective release

Never delete the published tag or the GitHub Release record: users and mirrors may already hold
it, and a moved or removed tag breaks reproducibility. Instead:

1. Edit the GitHub Release title and notes to state that the release is defective, what is wrong,
   and which version replaces it.
2. Decide whether to yank the version on the index: see
   [Yanking](https://docs.pypi.org/project-management/yanking/). Yanking keeps existing pinned
   installs working while new resolution avoids the version, so a wheel that installs incorrectly
   should be yanked.
3. Never reuse a version number. Publish a fixed `X.Y.(Z+1)` through a new release run.

### Rehearsing the release

Rehearse the whole flow after the workflow is merged and before the first production release, in
a test repository (a fork) against TestPyPI:

- Register a TestPyPI Trusted Publisher for that repository, workflow `release.yml` and
  environment `release`, and create the `release` environment there.
- Keep `VSAG_RELEASE_PYPI=testpypi`.
- Use a version not yet used on TestPyPI. `scripts/release/release_candidate.py` only accepts
  `antgroup/vsag` and `refs/heads/main`, so the test repository must adapt `REPOSITORY` and `REF`
  in its copy of that script. If it dispatches from a branch other than `main`, `REF` must name
  that branch, and the `release` environment must allow it.
- Scenario 1, normal publication: run `operation=release`, approve `publish`, and confirm the
  release, assets, wheels and all three `publish-verify` jobs.
- Scenario 2, interruption and recovery: cancel `publish` after some assets were uploaded, then
  run `operation=recover` and confirm that only the missing files are uploaded.
- Scenario 3, hash conflict: replace one draft asset with a different file, run
  `operation=recover`, and confirm that `publish` stops instead of overwriting it.

Record the run links in [#3541](https://github.com/antgroup/vsag/issues/3541).

### Datacell compile parallelism

`COMPILE_JOBS` controls the whole build. `DATACELL_COMPILE_JOBS=0` (the default)
adds no separate cap: datacell and RaBitQ factory files use that same global job budget.
On memory-limited Ninja builders, set a positive limit shared by both object libraries:

```bash
make asan COMPILE_JOBS=24                         # all sources share 24 jobs
make asan COMPILE_JOBS=3 DATACELL_COMPILE_JOBS=1   # ARM CI: at most one datacell compile
```

Direct CMake callers use `-DVSAG_DATACELL_COMPILE_JOBS=N`. The cap applies to all build
modes, does not change compiler flags or test scope, and cannot exceed the global job limit.
Positive values require Ninja; other generators use `0` and their global parallelism.
The ARM Linux/macOS ASan jobs set `1` explicitly; other jobs inherit the global limit.
Higher parallelism needs more memory. This scheduling option does not fix cache misses.

## C++ standard and compiler validation

Full VSAG CPU implementation targets require C++20; installed public headers and the `vsag::vsag` target support C++17 clients. CUDA translation units, Node.js bindings, and standalone Lite stay on C++17. Linux development uses GCC 13 as the primary compiler and Clang 20 as the second compiler. Use separate build directories:

```bash
make test DEBUG_BUILD_DIR=build_gcc13 EXTRA_DEFINED="-DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13"
make test DEBUG_BUILD_DIR=build_clang20 EXTRA_DEFINED="-DCMAKE_C_COMPILER=clang-20 -DCMAKE_CXX_COMPILER=clang++-20"
```

The Ubuntu dependency installer requires Ubuntu 24.04+ and installs GCC 13 and LLVM 20 (using apt.llvm.org if needed). Other distributions need a matching toolchain prepared manually. Compiler requirements concern source builds, not the glibc baseline of prebuilt packages. Existing manylinux release baselines and both libstdc++ ABI choices are preserved. Installing a package does not require a C++20 client compiler.

The development toolchain versions are not minimum consumer compiler requirements. The existing GCC 10.5.0 / Clang 13.0.0 source baseline remains a compatibility validation target. Nightly CI compiles both the library and its test sources with these compilers, while releases re-check the library only. C++20 mode here describes the standard used to build this library, not full support for every C++20 feature in those older compilers.

When enabling CUDA, choose a host compiler supported by the installed CUDA toolkit independently of the CPU compiler. CMake defaults `CMAKE_CUDA_HOST_COMPILER` to the CPU compiler; override it with `EXTRA_DEFINED="-DENABLE_CUDA=ON -DCMAKE_CUDA_HOST_COMPILER=/path/to/toolkit-supported-g++"` when that pair is unsupported. C++17 CUDA mode does not change nvcc's host-compiler support. CUDA builds still require validation with the actual toolkit; the CPU-only checks do not verify them.

Maintained CI container images use Ubuntu 26.04 with GCC 13 and LLVM 20. Ubuntu 24.04 remains a development and runtime compatibility target. Published packages retain their existing manylinux/glibc baselines; validate their Ubuntu 24.04 runtime compatibility separately from the Ubuntu 26.04 CI build.
