<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# Offline / Air-gapped Builds

VSAG downloads third-party libraries at CMake configure and build time via `ExternalProject_Add` and `FetchContent`. On an air-gapped machine or restricted network, point each required dependency at a local archive or internal mirror (`http(s)://` server, object storage, or Artifactory) so the build runs offline.

## How third-party downloads are resolved

For each downloaded dependency, VSAG builds an ordered candidate URL list and stops at the first source that succeeds. Using `antlr4` ([`extern/antlr4/antlr4.cmake`](https://github.com/antgroup/vsag/blob/main/extern/antlr4/antlr4.cmake)) as an example:

```cmake
set (antlr4_urls
    https://github.com/antlr/antlr4/archive/refs/tags/4.13.2.tar.gz
)
vsag_resolve_thirdparty_override (ANTLR4 4.13.2 antlr4_urls)

ExternalProject_Add (antlr4
    URL ${antlr4_urls}
    URL_HASH MD5=3b75610fc8a827119258cba09a068be5
    ...)
```

CMake tries sources in this order:

1. **Pinned variable** `VSAG_THIRDPARTY_<LIB>_<PIN_SUFFIX>` matching the branch's exact dependency pin.
2. **Legacy unversioned variable** `VSAG_THIRDPARTY_<LIB>` (deprecated fallback; ignored when the pinned variable is set).
3. **Upstream URLs** declared in `extern/<lib>/<lib>.cmake`.

VSAG does not host a project mirror. Because CMake reads only the pinned variable for the active branch's exact pin, you can keep pins for multiple VSAG branches exported in one CI image or shell profile.

## Pinned-variable names

The `<PIN_SUFFIX>` comes from the pinned identifier:

- **Numeric releases** strip one leading `v`/`V` and any dependency-name prefix before the version, uppercase ASCII letters, and collapse non-alphanumeric runs to `_`. Thus `10.2.1` and `v10.2.1` become `10_2_1`, `hdf5_1.14.4` becomes `1_14_4`, and `yaml-cpp-0.9.0` becomes `0_9_0`.
- **Commit hashes** become `COMMIT_<12_HEX>`, such as `VSAG_THIRDPARTY_CPUINFO_COMMIT_CA678952A9A8`.
- **Other tags or refs** become `TAG_<NORMALIZED>_H<12_HEX>`, where `<12_HEX>` is the uppercase SHA-256 prefix of the exact case-sensitive identifier.
- If two pins of one dependency collide at 12 hex characters, both names extend one hex character at a time; configuration fails if the full digest still cannot separate them.

## Key facts before you start

- **Local path or URL:** pass an absolute file path (`/data/deps/fmt-10.2.1.tar.gz`), a `file://` URL, or an `http(s)://` URL.
- **Byte-identical archive required:** CMake still verifies `URL_HASH` (MD5 or SHA-256). Download the upstream archive once and host or copy it unchanged.
- **Evaluated at configure time:** after changing an override variable, re-run CMake configure or run `make clean`.
- **Never export an empty string:** CMake treats `export VSAG_THIRDPARTY_FMT_10_2_1=` as defined and prepends an empty URL. Use `unset` to remove an override.
- **Per-dependency configuration:** there is no single global mirror variable. Mirror only what your build options pull in (see [Which dependencies do I need?](#which-dependencies-do-i-need)).
- **Safe logging:** CMake logs the dependency, pin, and selected variable name, without printing the URL value (which may hold credentials).

## Environment variables

| Pinned variable on `main` | Library | Upstream archive to mirror | Pulled in when |
| --- | --- | --- | --- |
| `VSAG_THIRDPARTY_JSON_3_11_3` | nlohmann/json 3.11.3 | `github.com/nlohmann/json/.../v3.11.3.tar.gz` | Always |
| `VSAG_THIRDPARTY_ANTLR4_4_13_2` | ANTLR4 runtime 4.13.2 | `github.com/antlr/antlr4/.../4.13.2.tar.gz` | Always |
| `VSAG_THIRDPARTY_OPENBLAS_0_3_34` | OpenBLAS 0.3.34 | `github.com/OpenMathLib/OpenBLAS/.../OpenBLAS-0.3.34.tar.gz` | Default BLAS (unless system OpenBLAS or MKL) |
| `VSAG_THIRDPARTY_CPUINFO_COMMIT_CA678952A9A8` | pytorch/cpuinfo | `github.com/pytorch/cpuinfo/archive/ca678952...tar.gz` | Always |
| `VSAG_THIRDPARTY_FMT_10_2_1` | fmt 10.2.1 | `github.com/fmtlib/fmt/.../10.2.1.tar.gz` | Always (unless system `fmt`) |
| `VSAG_THIRDPARTY_THREAD_POOL_COMMIT_3507796E172D` | log4cplus/ThreadPool | `github.com/log4cplus/ThreadPool/archive/3507796e...tar.gz` | Always |
| `VSAG_THIRDPARTY_TSL_1_4_0` | Tessil/robin-map 1.4.0 | `github.com/Tessil/robin-map/.../v1.4.0.tar.gz` | Always |
| `VSAG_THIRDPARTY_ROARINGBITMAP_3_0_1` | CRoaring 3.0.1 | `github.com/RoaringBitmap/CRoaring/.../v3.0.1.tar.gz` | Always |
| `VSAG_THIRDPARTY_CATCH2_3_7_1` | Catch2 3.7.1 | `github.com/catchorg/Catch2/.../v3.7.1.tar.gz` | `ENABLE_TESTS=ON` |
| `VSAG_THIRDPARTY_HDF5_1_14_4` | HDF5 1.14.4 | `github.com/HDFGroup/hdf5/.../hdf5_1.14.4.tar.gz` | `ENABLE_TOOLS=ON` and `ENABLE_CXX11_ABI=ON` |
| `VSAG_THIRDPARTY_ARGPARSE_3_1` | p-ranav/argparse 3.1 | `github.com/p-ranav/argparse/.../v3.1.tar.gz` | `ENABLE_TOOLS=ON` and `ENABLE_CXX11_ABI=ON` |
| `VSAG_THIRDPARTY_YAML_CPP_0_9_0` | yaml-cpp 0.9.0 | `github.com/jbeder/yaml-cpp/.../yaml-cpp-0.9.0.tar.gz` | `ENABLE_TOOLS=ON` and `ENABLE_CXX11_ABI=ON` |
| `VSAG_THIRDPARTY_TABULATE_COMMIT_3A58301067BB` | p-ranav/tabulate | `github.com/p-ranav/tabulate/archive/3a583010...tar.gz` | `ENABLE_TOOLS=ON` and `ENABLE_CXX11_ABI=ON` |
| `VSAG_THIRDPARTY_HTTPLIB_0_35_0` | cpp-httplib 0.35.0 | `github.com/yhirose/cpp-httplib/.../v0.35.0.tar.gz` | `ENABLE_TOOLS=ON` and `ENABLE_CXX11_ABI=ON` |

Each [`extern/<lib>/<lib>.cmake`](https://github.com/antgroup/vsag/tree/main/extern) file is the authoritative source for the exact upstream URL and `URL_HASH`. Intel MKL is not downloaded; CMake locates it on the host with `find_path`.

## Which dependencies do I need?

- **Core library** (`make debug` / `make release`): `JSON`, `ANTLR4`, `OPENBLAS`, `CPUINFO`, `FMT`, `THREAD_POOL`, `TSL`, `ROARINGBITMAP`. `OPENBLAS` is skipped when using Intel MKL (`ENABLE_INTEL_MKL=ON` on x86_64) or system OpenBLAS; `FMT` is skipped when system `fmt` is used.
- **Tests** (`make test` or `ENABLE_TESTS=ON`): add `CATCH2`.
- **Tools** (`ENABLE_TOOLS=ON` **and** `ENABLE_CXX11_ABI=ON`): add `HDF5`, `ARGPARSE`, `YAML_CPP`, `TABULATE`, and `HTTPLIB` (see [`cmake/VSAGThirdParty.cmake`](https://github.com/antgroup/vsag/blob/main/cmake/VSAGThirdParty.cmake)).

## Examples

### A. Internal HTTP server or object storage (recommended)

```bash
export VSAG_MIRROR=https://mirror.corp.example.com/vsag-thirdparty

export VSAG_THIRDPARTY_JSON_3_11_3=$VSAG_MIRROR/v3.11.3.tar.gz
export VSAG_THIRDPARTY_ANTLR4_4_13_2=$VSAG_MIRROR/antlr4-4.13.2.tar.gz
export VSAG_THIRDPARTY_OPENBLAS_0_3_34=$VSAG_MIRROR/OpenBLAS-0.3.34.tar.gz
export VSAG_THIRDPARTY_CPUINFO_COMMIT_CA678952A9A8=$VSAG_MIRROR/cpuinfo-ca678952.tar.gz
export VSAG_THIRDPARTY_FMT_10_2_1=$VSAG_MIRROR/fmt-10.2.1.tar.gz
export VSAG_THIRDPARTY_THREAD_POOL_COMMIT_3507796E172D=$VSAG_MIRROR/thread_pool-3507796e.tar.gz
export VSAG_THIRDPARTY_TSL_1_4_0=$VSAG_MIRROR/robin-map-1.4.0.tar.gz
export VSAG_THIRDPARTY_ROARINGBITMAP_3_0_1=$VSAG_MIRROR/CRoaring-3.0.1.tar.gz

make release
```

### B. Pre-downloaded local files (fully air-gapped)

Copy the upstream archives onto the machine (for example `/data/vsag-deps`) and point variables at absolute paths or `file://` URLs:

```bash
export VSAG_THIRDPARTY_JSON_3_11_3=/data/vsag-deps/v3.11.3.tar.gz
export VSAG_THIRDPARTY_ANTLR4_4_13_2=/data/vsag-deps/antlr4-4.13.2.tar.gz
export VSAG_THIRDPARTY_OPENBLAS_0_3_34=/data/vsag-deps/OpenBLAS-0.3.34.tar.gz
export VSAG_THIRDPARTY_CPUINFO_COMMIT_CA678952A9A8=/data/vsag-deps/cpuinfo-ca678952.tar.gz
export VSAG_THIRDPARTY_FMT_10_2_1=/data/vsag-deps/fmt-10.2.1.tar.gz
export VSAG_THIRDPARTY_THREAD_POOL_COMMIT_3507796E172D=/data/vsag-deps/thread_pool-3507796e.tar.gz
export VSAG_THIRDPARTY_TSL_1_4_0=/data/vsag-deps/robin-map-1.4.0.tar.gz
export VSAG_THIRDPARTY_ROARINGBITMAP_3_0_1=/data/vsag-deps/CRoaring-3.0.1.tar.gz

make release
```

### C. Override a single dependency

```bash
export VSAG_THIRDPARTY_OPENBLAS_0_3_34=https://mirror.example.com/OpenBLAS-0.3.34.tar.gz
make release
```

### D. Keep several branch pins exported

Variables for different release lines can coexist; each branch reads only its own pin:

```bash
export VSAG_THIRDPARTY_OPENBLAS_0_3_23=/data/vsag-deps/OpenBLAS-0.3.23.tar.gz
export VSAG_THIRDPARTY_OPENBLAS_0_3_34=/data/vsag-deps/OpenBLAS-0.3.34.tar.gz
export VSAG_THIRDPARTY_YAML_CPP_0_8_0=/data/vsag-deps/yaml-cpp-0.8.0.tar.gz
export VSAG_THIRDPARTY_YAML_CPP_0_9_0=/data/vsag-deps/yaml-cpp-0.9.0.tar.gz

git switch main   # selects OpenBLAS 0.3.34 and yaml-cpp 0.9.0
make release
```

## Alternative: reuse system libraries

To reuse libraries installed on the host instead of downloading archives, set `VSAG_USE_SYSTEM_DEPS=ON` or per-dependency `VSAG_USE_SYSTEM_<DEP>=ON`. See [`DEVELOPMENT.md`](https://github.com/antgroup/vsag/blob/main/DEVELOPMENT.md#system-third-party-dependencies) for supported libraries.

## Troubleshooting

- **`HASH mismatch` error:** the local or mirrored file differs from upstream. Re-download the exact archive and verify `URL_HASH` in `extern/<lib>/<lib>.cmake`.
- **Override appears ignored:** export the variable in the shell running `make` or `cmake`, then re-run configure or `make clean`. Check the `Third-party override` log line for the selected variable name.
- **Build still accesses the network:** check enabled options (`ENABLE_TESTS`, `ENABLE_TOOLS`, Python bindings) against [Which dependencies do I need?](#which-dependencies-do-i-need).

## Version availability

Pinned variables are available on `main`; release branches own separate pins. Deprecated unversioned `VSAG_THIRDPARTY_<LIB>` overrides (introduced in PR #1606 and backported via [#2308](https://github.com/antgroup/vsag/issues/2308)), upstream URL fallbacks, and [system-library reuse](#alternative-reuse-system-libraries) remain compatible.
