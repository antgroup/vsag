<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# Factory & Engine

Every C++ workflow obtains an `Index` instance through one of two entry points:

- [`Factory`](#factory) — stateless static helpers for creating an index, local-file or callback readers, and user-defined IO adapters with a default or caller-supplied allocator.
- [`Engine`](#engine) — explicit resource coordinator that binds a [`Resource`](resource.md#resource) (or [`SearchResource`](resource.md#searchresource)) so multiple indexes share one allocator and thread-pool configuration.

This page also covers the process-level [initialization helpers](#library-initialization).

## Library initialization

```cpp
#include <string>
#include <vsag/vsag.h>

void
init_vsag() {
    vsag::init();                       // call once before other VSAG APIs
    std::string ver = vsag::version();  // git-derived build string
    (void)ver;
}
```

| Function | Signature | Notes |
| --- | --- | --- |
| `vsag::init` | `bool init()` | Performs one-time process initialization and returns `true`. |
| `vsag::version` | `std::string version()` | Returns the build version string derived from the git revision. |

## Factory

Declared in `include/vsag/factory.h`. `Factory` exposes static factory functions only and cannot be instantiated.

### `CreateIndex`

```cpp
static tl::expected<std::shared_ptr<Index>, Error>
CreateIndex(const std::string& name,
            const std::string& parameters,
            Allocator* allocator = nullptr);

static tl::expected<std::shared_ptr<Index>, Error>
CreateIndex(const std::string& name,
            const std::string& parameters,
            const UserDefinedIOSet& user_defined_ios,
            Allocator* allocator = nullptr);
```

Creates an index configured by `name` and JSON `parameters`.

| Parameter | Description |
| --- | --- |
| `name` | Factory name such as `"hgraph"`, `"ivf"`, `"sindi_v2"`, `"simq"`, `"lazy_hgraph"`, `"pyramid"`, `"brute_force"`, `"warp"`, or legacy `"sindi"`. |
| `parameters` | JSON configuration string specifying `dtype`, `metric_type`, `dim`, and `index_param`. See [Indexes](../indexes/) and [Index Parameters](../resources/index_parameters.md). |
| `user_defined_ios` | Optional [`UserDefinedIOSet`](serialization.md#userdefinedioset) binding named external `Reader` + `Writer` pairs for `"user_defined_io"` storage. |
| `allocator` | Optional [`Allocator`](resource.md#allocator). Pass `nullptr` for the built-in allocator; external allocators must outlive the returned index. |

- Retired factory names (`"hnsw"`, `"fresh_hnsw"`, `"diskann"`) return `ErrorType::UNSUPPORTED_INDEX`; malformed JSON parameters return `ErrorType::INVALID_ARGUMENT`.

```cpp
#include <iostream>
#include <memory>
#include <vsag/vsag.h>

std::shared_ptr<vsag::Index>
make_hgraph() {
    auto index = vsag::Factory::CreateIndex("hgraph", R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "precise_quantization_type": "fp32",
            "use_reorder": true
        }
    })");
    if (not index.has_value()) {
        std::cerr << index.error().message << '\n';
        return nullptr;
    }
    return index.value();
}
```

### `CreateLocalFileReader`

```cpp
static std::shared_ptr<Reader>
CreateLocalFileReader(const std::string& filename, int64_t base_offset, int64_t size);
```

Creates a [`Reader`](serialization.md#reader) over a byte window `[base_offset, base_offset + size)` of a local file. Callers use it to populate a [`ReaderSet`](serialization.md#readerset) or [`LoadParameters`](serialization.md#loadparameters) for on-demand disk reads without loading the entire file into memory.

### `CreateReadFuncReader` and `CreateUserDefinedIO`

Declared in `include/vsag/factory.h` alongside three callback type aliases:

```cpp
using ReadFunc = std::function<void(uint64_t, uint64_t, void*)>;
using WriteFunc = std::function<void(uint64_t, uint64_t, const void*)>;
using ResizeFunc = std::function<void(uint64_t)>;

static std::shared_ptr<Reader>
CreateReadFuncReader(ReadFunc read_func, uint64_t size);

static std::shared_ptr<Reader>
CreateReadFuncReader(ReadFunc read_func, uint64_t base_offset, uint64_t size);

static UserDefinedIOPair
CreateUserDefinedIO(ReadFunc read_func,
                    WriteFunc write_func,
                    ResizeFunc resize_func,
                    uint64_t initial_size);
```

| Helper | Return type | Purpose |
| --- | --- | --- |
| `CreateReadFuncReader(read_func, size)` | `std::shared_ptr<Reader>` | Wraps a synchronous `(offset, len, dest)` callback as a `Reader` of `size` bytes. |
| `CreateReadFuncReader(read_func, base_offset, size)` | `std::shared_ptr<Reader>` | Adds `base_offset` to every read offset before invoking `read_func`. |
| `CreateUserDefinedIO(read_func, write_func, resize_func, initial_size)` | [`UserDefinedIOPair`](serialization.md#userdefinedioset) | Creates a paired `Reader` and `Writer` sharing one synchronized storage adapter. |

- `CreateUserDefinedIO` invokes `read_func`, `write_func`, and `resize_func` under an internal mutex; those callbacks must not re-enter the returned `Reader` or `Writer` (including `Reader::Size()`) and must throw on storage failure.
- Register the returned pair in a [`UserDefinedIOSet`](serialization.md#userdefinedioset) and pass it to `CreateIndex`. See [User-defined IO and custom Reader](../tuning/runtime_integration.md#user-defined-io) and `examples/cpp/200_user_defined_io.cpp`.

## Engine

Declared in `include/vsag/engine.h`. `Engine` binds a caller-managed [`Resource`](resource.md#resource) (or [`SearchResource`](resource.md#searchresource)) so all indexes created through the engine share the same allocator, thread pool, and optional query execution context. `Engine` borrows the `Resource*` pointer and never deletes it; keep the `Resource` object alive while the `Engine` is in use.

```cpp
#include <vsag/vsag.h>

void
engine_example(const char* params) {
    auto allocator = vsag::Engine::CreateDefaultAllocator();
    auto pool = vsag::Engine::CreateThreadPool(4).value();
    vsag::Resource resource(allocator, pool);
    vsag::Engine engine(&resource);

    auto index = engine.CreateIndex("hgraph", params);
    (void)index;

    engine.Shutdown();  // release engine references; warns if external handles outlive shutdown
}
```

### Constructor & lifecycle

| Member | Signature | Description |
| --- | --- | --- |
| Constructor | `explicit Engine(Resource* resource)` | Binds an externally owned `Resource` (or `nullptr` to allocate a default internal resource). |
| `Shutdown` | `void Shutdown()` | Releases engine-held resource references and logs a warning if external references remain active. |

### `CreateIndex`

```cpp
[[nodiscard]] tl::expected<std::shared_ptr<Index>, Error>
CreateIndex(const std::string& name, const std::string& parameters);

[[nodiscard]] tl::expected<std::shared_ptr<Index>, Error>
CreateIndex(const std::string& name,
            const std::string& parameters,
            const UserDefinedIOSet& user_defined_ios);
```

Matches [`Factory::CreateIndex`](#createindex), except the created index binds the engine's shared `Resource` (allocator, thread pool, and optional `SearchResource` query pools) instead of a standalone allocator pointer.

### Static resource helpers

| Member | Signature | Description |
| --- | --- | --- |
| `CreateDefaultAllocator` | `static std::shared_ptr<Allocator> CreateDefaultAllocator()` | Creates VSAG's default allocator; returns an empty `std::shared_ptr` on failure, so check for null. |
| `CreateThreadPool` | `static tl::expected<std::shared_ptr<ThreadPool>, Error> CreateThreadPool(uint32_t num_threads)` | Creates a worker pool with `num_threads` threads, or returns `Error` when `num_threads` is invalid. |

See [Resource Management](resource.md) for `Resource`, `SearchResource`, `Allocator`, and `ThreadPool` details, plus runnable samples in `examples/cpp/201_custom_allocator.cpp` and `examples/cpp/203_custom_thread_pool.cpp`.

## See also

- [Index](index_class.md) — lifecycle, search, persistence, and diagnostic methods on `vsag::Index`.
- [Resource Management](resource.md) — `Allocator`, `ThreadPool`, `Resource`, and `SearchResource`.
- [Serialization Types](serialization.md) — `Reader`, `ReaderSet`, `Writer`, and `UserDefinedIOSet`.
- [Index Parameters](../resources/index_parameters.md) — JSON configuration keys accepted by `CreateIndex`.
