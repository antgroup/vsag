<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# Code Structure

This page maps the top-level directories, internal C++ subsystems, and default build trees in the VSAG repository.

## Top-Level Directories

| Path | Contents |
| --- | --- |
| `include/vsag/` | Public C++17 and C ABI headers (`index.h`, `engine.h`, `dataset.h`, `resource.h`, `constants.h`, `vsag_c_api.h`) |
| `src/` | Core C++ implementation and colocated unit tests (`*_test.cpp`) |
| `tests/` | Catch2 functional, regression, compatibility, C client, Python, and Node.js test suites |
| `examples/cpp/` | Runnable C++ examples |
| `examples/python/` | Runnable Python examples |
| `examples/typescript/` | Runnable Node.js / TypeScript examples |
| `python/` | `pyvsag` Python package (cffi bindings and wheel packaging) |
| `typescript/`, `node_bindings/` | Node.js and TypeScript bindings (npm package `vsag`) |
| `lite/` | Standalone C++17 `VSAG Lite` subset |
| `tools/` | Evaluation, auto-tuning, diagnosis, and compatibility utilities (`eval_performance`, `tools/autotune/`, `check_compatibility`) |
| `extern/` | Third-party CMake dependency recipes (do not modify unless updating dependencies) |
| `cmake/`, `scripts/`, `docker/` | CMake modules, build/test/release helper scripts, and container images |
| `docs/` | Website documentation (`docs/docs/{en,zh}/src/`), blog posts, JSON schemas, and agent guides |

## Core Subsystems (`src/`)

- **`src/index/` and `src/algorithm/`**: public `Index` adapter (`IndexImpl<T>`) and concrete index algorithms (`hgraph`, `ivf`, `sindi_v2`, `simq`, `pyramid`, `lazy_hgraph`, `brute_force`, `warp`, and legacy `sindi`).
- **`src/datacell/`**: modular storage cells for graph topology, inverted lists, vector codes, attributes, and extra info.
- **`src/quantization/`**: dense and sparse quantizers (`fp32`, `fp16`, `bf16`, `sq8`, `sq8_uniform`, `sq4_uniform`, `rabitq`, `pq`, `pqfs`, `saq`) and vector transforms.
- **`src/simd/`**: runtime-dispatched SIMD distance and quantization kernels for x86_64 and AArch64.
- **`src/attr/` and `src/impl/`**: attribute inverted indexes, filter evaluation, allocators, thread pools, clustering, and graph utilities.
- **`src/io/` and `src/storage/`**: memory and disk I/O backends (`memory_io`, `buffer_io`, `async_io`, `uring_io`) plus serialization readers and writers.
- **`src/factory/`**: index registry, common parameter parsing, and factory creators.

## Naming Conventions

- Public C++ APIs live in `include/vsag/` under the `vsag` namespace.
- Implementation files live in `src/` under `vsag` unless an isolated module requires otherwise, and always use `.cpp` (never `.cc`).
- See [C++ Coding Guide](coding_style.md) for formatting, naming, and `clang-tidy` rules.

## Build Artifacts

- `make debug`, `make dev`, `make test`, `make asan`, and `make tsan` write debug build trees to `build/` (`DEBUG_BUILD_DIR`).
- `make release` writes optimized binaries and libraries to `build-release/` (`RELEASE_BUILD_DIR`).
- `make pyvsag` writes Python wheels to `wheelhouse/`.
