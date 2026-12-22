<!-- vsag-doc
tier: 3
category: api
status: experimental
languages: cpp
-->

# VSAG Lite (Experimental)

> **[Experimental]** `libvsag-lite` (`vsag::lite::Index`) is a standalone, single-threaded C++17 dense L2 vector library with minimal dependencies and its own binary snapshot formats (`VSAGLT01` / `VSAGLQ01`). It does not link `libvsag` and is **not** ABI-compatible or snapshot-compatible with full [`vsag::Index`](../api/).

| Item | Details |
| --- | --- |
| Tier / Status | Tier 3 — `[Experimental]` standalone C++17 subset |
| Public headers | `include/vsag/lite/index.h` (optional `include/vsag/lite/persistent_index.h`) |
| CMake package / target | `find_package(vsag-lite CONFIG REQUIRED)` -> `vsag::lite` (`libvsag-lite`) |
| Input & distances | `float32` input vectors + `int64_t` IDs; exact/FP16 squared L2 or `RABITQ8` quantized L2 estimate |
| Storage backends | `BackendKind::BRUTE_FORCE` (`FP32` default) and `BackendKind::GRAPH` (`FP32`, `FP16`, opt-in `RABITQ8`) |
| Snapshot formats | Little-endian `VSAGLT01` (`FP32` flat v1, `FP32` graph v2, `FP16` graph v3) and `VSAGLQ01` v1 (`RABITQ8`) |
| Concurrency | Single-threaded per instance; callers must externally serialize all reads and writes |

## Build and CMake integration

Configure and install `libvsag-lite` (both shared and static libraries) from the `lite/` subdirectory. Set `-DENABLE_RABITQ_LITE_BACKEND=ON` to compile the optional 8-bit RaBitQ graph backend (`VectorStorage::RABITQ8`):

```bash
cmake -S lite -B build-lite -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_RABITQ_LITE_BACKEND=ON
cmake --build build-lite -j
cmake --install build-lite --prefix "$PWD/install-lite"
```

Downstream C++17 projects consume the installed package via `vsag::lite` (`lite/example/CMakeLists.txt`, `lite/example/main.cpp`, and `lite/example/rabitq_example.cpp`):

```cmake
cmake_minimum_required(VERSION 3.18)
project(lite_consumer LANGUAGES CXX)
find_package(vsag-lite CONFIG REQUIRED)
add_executable(lite_app main.cpp)
target_link_libraries(lite_app PRIVATE vsag::lite)
```

## Public `vsag::lite::Index` lifecycle

| Method | Signature / return | Behavior |
| --- | --- | --- |
| `Index::Create` | `Create(uint64_t dim)` -> `tl::expected<std::unique_ptr<Index>, Error>` | Creates an empty `FP32` `BRUTE_FORCE` index (`dim > 0`). |
| `Add` / `Update` | `(int64_t id, const float* vector, uint64_t dim)` -> `tl::expected<void, Error>` | `Add` rejects duplicate IDs; `Update` requires an existing ID and finite values. |
| `Remove` | `Remove(int64_t id)` -> `bool` | Physically deletes `id` (compacting slots); returns `false` if missing or on allocation failure. |
| `BuildGraph` | `BuildGraph([VectorStorage,] max_degree = 16, ef_search = 128)` -> `tl::expected<void, Error>` | Explicitly converts to a single-layer graph (`2 <= max_degree <= 64`, `ef_search >= max_degree`). |
| `Search` / `SearchWithOptions` | `(query, dim, k, [options,] [filter])` -> `tl::expected<std::vector<Neighbor>, Error>` | Returns up to `k` `{id, distance}` pairs passing `IdFilter`; `options.ef_search = 0` uses default. |
| `Save` / `Load` | `Save(std::ostream&)` / `Index::Load(std::istream&)` | Streams or restores a complete snapshot (seekable `istream` with zero trailing bytes). |
| Introspection | `Size()`, `Dim()`, `ActiveBackend()`, `ActiveVectorStorage()` | Inspects live vector count, dimension, and active backend/storage mode. |

```cpp
#include <vsag/lite/index.h>

#include <cstdio>
#include <fstream>
#include <iostream>

int main() {
    auto created = vsag::lite::Index::Create(3);
    if (!created) return 1;
    auto& index = **created;

    const float v1[]{1.0F, 2.0F, 3.0F};
    const float v2[]{2.0F, 3.0F, 4.0F};
    if (!index.Add(10, v1, 3) || !index.Add(20, v2, 3)) return 1;
    if (!index.BuildGraph(vsag::lite::VectorStorage::FP16, 4, 32)) return 1;
    if (!index.Update(10, v2, 3) || !index.Add(30, v1, 3) || !index.Remove(20)) return 1;

    auto hits = index.SearchWithOptions(
        v1, 3, 2, vsag::lite::SearchOptions{64}, [](int64_t id) { return id != 10; });
    if (!hits || hits->empty()) return 1;
    std::cout << "top id=" << hits->front().id << " l2=" << hits->front().distance << "\n";

    const char* tmp_path = "/tmp/lite_snapshot.vsag.tmp";
    const char* final_path = "/tmp/lite_snapshot.vsag";
    {
        std::ofstream out(tmp_path, std::ios::binary);
        if (!out || !index.Save(out)) return 1;
        out.close();
        if (!out) return 1;
    }
    if (std::rename(tmp_path, final_path) != 0) return 1;

    std::ifstream in(final_path, std::ios::binary);
    auto loaded = vsag::lite::Index::Load(in);
    return (loaded && (*loaded)->Size() == 2) ? 0 : 1;
}
```

## Optional persistent Add

On POSIX filesystems, building with `-DENABLE_LITE_PERSISTENT_ADD=ON` installs `include/vsag/lite/persistent_index.h` (`vsag::lite::PersistentIndex`). Call `PersistentIndex::Create(new_directory, std::move(seed_index))` to initialize a directory holding `checkpoint.vsag` and an append-only `add.log` (`12 + 4 * dim` bytes per synced `Add`), or `PersistentIndex::Open(directory)` after process exit to replay complete checksummed records and discard any torn trailing record. Each directory is owned exclusively by one externally serialized handle supporting `Add`, `Search`, `Size`, and `Save` (which exports a standard Lite snapshot). Any append or sync failure invalidates the handle; reopen the directory and check whether the external ID was recovered before retrying.

## Operational constraints

- **No Full `libvsag` compatibility**: `libvsag-lite` omits JSON `Factory` configs, multi-threaded execution, `sq8`, `mmap`, sparse or multi-vector indexes, and Python/C/TypeScript bindings. Snapshots (`VSAGLT01` and `VSAGLQ01`) cannot be loaded by `vsag::Index`; see the [C++ API Reference](../api/) for full deployments.
- **External call serialization**: One `vsag::lite::Index` instance does not permit concurrent calls, including concurrent `Search` readers. Borrowed `const float*` buffers need only stay valid until the call returns.
- **Explicit graph conversion and distances**: Indexes never auto-convert by row count. Failed `BuildGraph` or graph allocation transactions roll back logical contents (retaining any grown allocator capacity). `VectorStorage::RABITQ8` requires non-empty data at `BuildGraph`, does not retain raw `float32` vectors, and returns quantized L2 estimates rather than exact squared L2.
- **Atomic snapshot replacement & error mapping**: `Save` performs raw stream writes without `fsync`, checksums, or atomic replacement; always write to a temporary file, verify `ostream` close success, and rename atomically. Exceptions thrown inside `IdFilter` map `std::bad_alloc` / `std::length_error` to `NO_ENOUGH_MEMORY` and all other exceptions to `INTERNAL_ERROR` without mutating index state.
