<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# Resource Management

VSAG lets host applications control memory allocation, background worker threads, and logging. This page covers [`Allocator`](#allocator) (plus `AllocatorWrapper<T>`), [`ThreadPool`](#threadpool), [`Resource`](#resource), [`SearchResource`](#searchresource), the process-wide [`Options`](#options) singleton, and the pluggable [`Logger`](#logger).

Runnable samples: `examples/cpp/201_custom_allocator.cpp`, `examples/cpp/202_custom_logger.cpp`, and `examples/cpp/203_custom_thread_pool.cpp`. See also [Memory and resource management](../tuning/runtime_integration.md#memory-and-resource-management) and [Logging and runtime extensibility](../tuning/runtime_integration.md#extensibility).

## `Allocator`

Declared in `include/vsag/allocator.h`. Abstract interface for custom memory management. Implement `Allocator` to route index or search allocations through an application pool, arena, or quota tracker, then pass it to [`Factory::CreateIndex`](factory_engine.md#createindex), [`Resource`](#resource), or [`SearchRequest::search_allocator_`](search.md#resource--iterator-fields).

```cpp
class Allocator {
public:
    virtual ~Allocator() = default;
    virtual std::string Name() = 0;
    virtual void* Allocate(uint64_t size) = 0;
    virtual void Deallocate(void* p) = 0;
    virtual void* Reallocate(void* p, uint64_t size) = 0;

    template <typename T, typename... Args>
    T* New(Args&&... args);  // Allocate + placement construct

    template <typename T>
    void Delete(T* p);       // destruct + Deallocate
};
```

| Member | Description |
| --- | --- |
| `Name()` | Identifier string for this allocator implementation. |
| `Allocate(size)` | Allocates a block of at least `size` bytes. |
| `Deallocate(p)` | Frees a block previously allocated by this allocator. |
| `Reallocate(p, size)` | Resizes a block allocated by this allocator while preserving prefix contents. |
| `New<T>(args...)` | Allocates and placement-constructs `T`; frees memory and rethrows if `T(...)` throws. |
| `Delete<T>(p)` | Runs `p->~T()` and frees storage (`nullptr`-safe). |

- An external `Allocator` passed to an index or `Dataset` must outlive every object using it, and must be thread-safe when concurrent builds, searches, or `ParallelDeserialize` share it.
- Create VSAG's default allocator via [`Engine::CreateDefaultAllocator`](factory_engine.md#static-resource-helpers).
- `include/vsag/allocator.h` also provides `template <typename T> class AllocatorWrapper`, an STL-compatible allocator adapter backed by `Allocator*` (used by [`RPTPartitionResult`](types.md#utility-functions)).

## `ThreadPool`

Declared in `include/vsag/thread_pool.h`. Abstract task executor allowing VSAG to schedule concurrent work onto an application-managed thread pool instead of spawning private threads.

```cpp
class ThreadPool {
public:
    virtual ~ThreadPool() = default;
    virtual void WaitUntilEmpty() = 0;
    virtual void SetQueueSizeLimit(std::uint64_t limit) = 0;
    virtual void SetPoolSize(std::uint64_t limit) = 0;
    virtual std::future<void> Enqueue(std::function<void(void)> task) = 0;
};
```

| Member | Description |
| --- | --- |
| `WaitUntilEmpty()` | Blocks until all currently enqueued tasks finish executing. |
| `SetQueueSizeLimit(limit)` | Sets the maximum pending task queue capacity. |
| `SetPoolSize(limit)` | Sets the maximum worker thread count. |
| `Enqueue(task)` | Submits `task` for asynchronous execution and returns its `std::future<void>`. |

Obtain VSAG's built-in thread pool with [`Engine::CreateThreadPool`](factory_engine.md#static-resource-helpers).

## `Resource`

Declared in `include/vsag/resource.h`. Bundles an [`Allocator`](#allocator) and a [`ThreadPool`](#threadpool) so an [`Engine`](factory_engine.md#engine) and all indexes created from it share one resource configuration.

```cpp
class Resource {
public:
    explicit Resource(Allocator* allocator, ThreadPool* thread_pool);
    explicit Resource(const std::shared_ptr<Allocator>& allocator,
                      const std::shared_ptr<ThreadPool>& thread_pool);
    explicit Resource();  // default allocator and default thread pool
    virtual ~Resource() = default;

    virtual std::shared_ptr<Allocator> GetAllocator() const;
    virtual std::shared_ptr<ThreadPool> GetThreadPool() const;
};
```

| Constructor / method | Description |
| --- | --- |
| `Resource(Allocator*, ThreadPool*)` | Borrows caller-owned raw pointers (`nullptr` leaves that resource unset without creating a default; pass `Engine::CreateDefaultAllocator()` when binding only a custom pool). |
| `Resource(shared_ptr, shared_ptr)` | Shares ownership of `allocator` and `thread_pool` (`nullptr` leaves that resource unset without creating a default). |
| `Resource()` | Creates and owns both a default allocator and a default thread pool. |
| `GetAllocator()` | Returns the bound allocator (`std::shared_ptr<Allocator>`), or `nullptr` when none was configured. |
| `GetThreadPool()` | Returns the bound thread pool, or `nullptr` when none was configured. |

```cpp
#include <vsag/vsag.h>

void
shared_resource_example(const char* params) {
    auto alloc = vsag::Engine::CreateDefaultAllocator();
    auto pool = vsag::Engine::CreateThreadPool(4).value();
    vsag::Resource resource(alloc, pool);
    vsag::Engine engine(&resource);
    auto index = engine.CreateIndex("hgraph", params);
    (void)index;
    engine.Shutdown();
}
```

## `SearchResource`

Declared in `include/vsag/search_resource.h`. Optional `Resource` subclass that attaches shared background query helpers and isolated blocking-read worker pools to an [`Engine`](factory_engine.md#engine) without changing the base `Resource` ABI:

```cpp
struct SearchResourceOptions {
    std::optional<uint32_t> max_background_workers;  // omitted: visible CPUs - 1 (<= 512); 0: no helpers
};

struct SearchIOResourceOptions {
    std::optional<uint32_t> workers;  // omitted: min(32, max(4, 2 * CPUs)); 0: caller-thread reads
};

enum class SearchHelperPolicy { ONCE, ELASTIC };

struct SearchExecutionOptions {
    SearchHelperPolicy helper_policy{SearchHelperPolicy::ONCE};
    std::optional<SearchIOResourceOptions> io;
};

class SearchResource : public Resource {
public:
    explicit SearchResource(const Resource& common_resources,
                            const SearchResourceOptions& options = {});
    SearchResource(const Resource& common_resources,
                   const SearchResourceOptions& options,
                   const SearchExecutionOptions& execution_options);
    SearchResource(const Resource& common_resources, const SearchResource& shared_search);
    ~SearchResource() override;
};
```

- Keep `SearchResource` alive while any `Engine` borrows `&search_resource`; indexes created by that engine retain the shared query execution context.
- Use `SearchResource(common_resources, shared_search)` to share one query worker group across multiple engines that use distinct allocators or build thread pools.

## `Options`

Declared in `include/vsag/options.h`. Thread-safe process-wide singleton accessed through `Options::Instance()` (`Option` is a compatibility type alias for `Options`).

```cpp
#include <vsag/vsag.h>

void
configure_global_options(vsag::Logger* my_logger) {
    vsag::Options::Instance().set_num_threads_building(8);
    vsag::Options::Instance().set_logger(my_logger);
}
```

| Setting | Accessors | Default | Meaning |
| --- | --- | --- | --- |
| Build threads | `num_threads_building()` / `set_num_threads_building(n)` | `4` | Default worker threads for disk-backed build stages (`1`–`200`). |
| Block size limit | `block_size_limit()` / `set_block_size_limit(bytes)` | `128 MiB` | Maximum bytes per internal memory block (`>= 256 KiB`, i.e., `262144` bytes). |
| Direct-IO alignment | `direct_IO_object_align_bit()` / `set_direct_IO_object_align_bit(bits)` | `9` | Direct-IO alignment exponent in bits (`<= 21`, up to `2 MiB`; set at most once). |
| Logger | `logger()` / `set_logger(Logger*)` | Built-in default logger | Active process-wide [`Logger`](#logger); `logger()` lazily initializes and returns the built-in default logger (pass `nullptr` to restore it; `set_logger` returns `true`). |

## `Logger`

Declared in `include/vsag/logger.h`. Abstract logging sink registered via `Options::Instance().set_logger(&logger)` to forward VSAG diagnostics into an application logger.

The built-in logger defaults to `info`. Set `VSAG_LOG_LEVEL` before the built-in logger initializes to choose `trace`, `debug`, `info`, `warn` / `warning`, `error`, `critical`, or `off` (invalid strings keep the default; explicit `SetLevel` calls override the environment variable).

### Startup init banner

VSAG logs a startup hardware/SIMD banner when `vsag::init()` runs (including during static library initialization). Set `VSAG_SUPPRESS_INIT_BANNER` in the environment before starting the process to silence that banner in services, tests, or CI jobs:

- Truthy values are `1`, `on`, and `true` (case-insensitive for `on` and `true`).
- The banner's `instance spec` field reports `<cores>C<GiB>G` (floor-divided physical memory in GiB, or `?G` if memory detection fails) alongside active SIMD capabilities (`sse`, `avx2`, `avx512`, `neon`, `sve`).

```bash
VSAG_SUPPRESS_INIT_BANNER=1 ./your_vsag_app
```

```cpp
class Logger {
public:
    virtual ~Logger() = default;

    enum Level : int {
        kTRACE = 0,
        kDEBUG = 1,
        kINFO = 2,
        kWARN = 3,
        kERR = 4,
        kCRITICAL = 5,
        kOFF = 6,
        kN_LEVELS
    };

    virtual void SetLevel(Level log_level) = 0;
    virtual void Trace(const std::string& msg) = 0;
    virtual void Debug(const std::string& msg) = 0;
    virtual void Info(const std::string& msg) = 0;
    virtual void Warn(const std::string& msg) = 0;
    virtual void Error(const std::string& msg) = 0;
    virtual void Critical(const std::string& msg) = 0;
};
```

| Member | Description |
| --- | --- |
| `SetLevel(log_level)` | Emits only messages at or above `log_level`; `kOFF` disables logging. |
| `Trace` / `Debug` / `Info` / `Warn` / `Error` / `Critical` | Emits one log message at the corresponding severity level. |

See `examples/cpp/202_custom_logger.cpp`.

## See also

- [Factory & Engine](factory_engine.md) — binding `Resource` or `SearchResource` to `Engine`.
- [Index](index_class.md) — per-call allocators on `OpenSearchSession`, `GetRawVectorByIds`, `Clone`, and `Index::Load`.
- [Search Request & Filters](search.md#resource--iterator-fields) — `SearchRequest::search_allocator_`.
