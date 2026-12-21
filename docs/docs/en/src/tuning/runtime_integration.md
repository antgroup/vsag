<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp
-->

# Production Runtime Integration

Database kernels and online serving engines embedding `libvsag` (such as OceanBase or multi-tenant storage nodes) manage memory quotas, worker threads, block caches, and logging centrally. VSAG exposes C++17 abstract interfaces and process-level options so host runtimes can bind those subsystems without patching the library, alongside `check_compatibility` to gate upgrades against persisted snapshots. See also [Persistence and Loading](../scenarios/persistence.md), [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md), and [Online Optimization and Diagnostics](diagnostics.md).

| Hook | Public header | Wiring entry point | Lifecycle scope |
| --- | --- | --- | --- |
| `vsag::Allocator` (index-level) | `include/vsag/allocator.h` | `vsag::Resource` -> `vsag::Engine(&resource)` (or `Factory::CreateIndex`, `Index::Load`, `Index::Clone`) | Outlives every bound `Index` and any `Dataset` owning buffers allocated from it. |
| `vsag::Allocator` (per-search) | `include/vsag/search_request.h` | `SearchRequest::search_allocator_` -> `Index::SearchWithRequest` (or `OpenSearchSession`) | Scoped to one query or session; outlives the returned `Dataset` when result buffers use it. |
| `vsag::ThreadPool` & `SearchResource` | `include/vsag/thread_pool.h`, `include/vsag/search_resource.h` | `vsag::Resource` / `vsag::SearchResource` -> `vsag::Engine(&resource)` | Shared worker pool for parallel builds, `ParallelDeserialize`, and query/IO helpers; outlives bound indexes. |
| `vsag::Reader` & `UserDefinedIOSet` | `include/vsag/readerset.h`, `include/vsag/load_parameters.h` | `Index::Deserialize(ReaderSet)`, `LoadParameters::SetReader`, or `Engine::CreateIndex(..., UserDefinedIOSet)` | Retained via `std::shared_ptr` by the index for on-demand reads or HGraph precise-code writes. |
| `vsag::Logger` & `vsag::Options` | `include/vsag/logger.h`, `include/vsag/options.h` | `vsag::Options::Instance().set_logger(&logger)` and `set_*` setters | Process-wide singleton; non-owning `Logger*` stays valid until cleared with `set_logger(nullptr)`. |
| `vsag::Filter` | `include/vsag/filter.h` | `SearchRequest::filter_` (`enable_filter_ = true`) or `KnnSearch` / `RangeSearch` | Request-scoped inclusion predicate; see [Filtering and Hybrid Search](../advanced/filtered_search.md). |

## Memory and resource management

Attach a host memory pool and task scheduler by implementing `vsag::Allocator` and `vsag::ThreadPool`, bundling them in a `vsag::Resource`, and passing `&resource` to `vsag::Engine` (`examples/cpp/201_custom_allocator.cpp`, `examples/cpp/203_custom_thread_pool.cpp`):

- **`vsag::Allocator` (`include/vsag/allocator.h`)**: Override `Name()`, `Allocate(uint64_t size)`, `Deallocate(void* p)`, and `Reallocate(void* p, uint64_t size)` (note `uint64_t` rather than `size_t`). `Reallocate(nullptr, size)` must behave identically to `Allocate(size)`. Index-level allocators must be thread-safe because multi-threaded `Build`, `Add`, `ParallelDeserialize`, and concurrent searches invoke them across worker threads. `Allocator` also provides `New<T>(args...)`, `Delete<T>(p)`, and the STL adapter `AllocatorWrapper<T>`.
- **`vsag::ThreadPool` (`include/vsag/thread_pool.h`)**: Override `WaitUntilEmpty()`, `SetQueueSizeLimit(uint64_t)`, `SetPoolSize(uint64_t)`, and `Enqueue(std::function<void(void)>)`. When you do not need a custom executor, `Engine::CreateDefaultAllocator()` and `Engine::CreateThreadPool(uint32_t num_threads)` (`1`–`512` threads) return built-in instances.
- **`vsag::Resource` and `vsag::SearchResource`**: The default constructor `Resource()` creates both built-in defaults (`Allocator` and `ThreadPool`). The parameterized constructors `Resource(Allocator*, ThreadPool*)` (borrowed raw pointers) and `Resource(const std::shared_ptr<Allocator>&, const std::shared_ptr<ThreadPool>&)` (shared ownership) do **not** synthesize a fallback allocator when `allocator` is null—pass `Engine::CreateDefaultAllocator()` explicitly when binding only a custom `ThreadPool` (for example `vsag::Resource(vsag::Engine::CreateDefaultAllocator(), custom_pool)`), whereas passing a null `thread_pool` leaves no external pool attached. To isolate background query CPU helpers and blocking-read IO workers across index groups, pass a `vsag::SearchResource` (`include/vsag/search_resource.h`, a `Resource` subclass configured with `SearchResourceOptions` and `SearchExecutionOptions`).
- **Strict teardown order**: `vsag::Engine(&resource)` holds a **non-owning** pointer to `Resource`, and `Dataset` / `Index` destructors call `Allocator::Deallocate`. Always destroy objects in reverse dependency order: **(1)** all `Dataset` instances (inputs using `Owner(true, &allocator)` and search results) and open `SearchSession` handles -> **(2)** all `Index` instances -> **(3)** `engine.Shutdown()` -> **(4)** `Resource`, `ThreadPool`, and `Allocator`.

### Process-wide settings (`vsag::Options`)

`vsag::Options::Instance()` (`include/vsag/options.h`) configures process-global defaults that do not belong to a single index. Set them once during host process startup before creating indexes:

| Accessor pair | Default | Constraint and behavior |
| --- | --- | --- |
| `set_block_size_limit(uint64_t)` / `block_size_limit()` | `134217728` (128 MiB) | Caps single block allocations in `block_memory_io`. Must be `>= 262144` (256 KiB). |
| `set_num_threads_building(uint64_t)` / `num_threads_building()` | `4` | Thread count (`1`–`200`) for disk-backed build stages; does not override per-index keys like HGraph `build_thread_count`. |
| `set_direct_IO_object_align_bit(uint64_t)` / `direct_IO_object_align_bit()` | `9` (512 B) | Direct-IO alignment exponent (`<= 21`, up to 2 MiB); only the first call per process takes effect. |
| `set_logger(Logger*)` / `logger()` | Built-in logger | Installs a non-owning global `Logger*`; pass `nullptr` to restore the built-in logger. |

To size capacity before ingestion or monitor live index bytes (`EstimateMemory`, `GetMemoryUsage`, `GetMemoryUsageDetail` gated by `SUPPORT_ESTIMATE_MEMORY` and `SUPPORT_GET_MEMORY_USAGE`), see [Online Optimization and Diagnostics](diagnostics.md#index-introspection) (`examples/cpp/308_feature_estimate_memory.cpp`, `examples/cpp/319_feature_get_memory_usage.cpp`).

```cpp
#include <vsag/vsag.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <future>
#include <string>
#include <vector>

class HostAllocator : public vsag::Allocator {
public:
    std::string Name() override { return "host_tenant_allocator"; }
    void* Allocate(uint64_t size) override {
        void* ptr = std::malloc(std::max<std::size_t>(1, static_cast<std::size_t>(size)));
        if (ptr != nullptr) active_.fetch_add(1, std::memory_order_relaxed);
        return ptr;
    }
    void Deallocate(void* p) override {
        if (p != nullptr) {
            active_.fetch_sub(1, std::memory_order_relaxed);
            std::free(p);
        }
    }
    void* Reallocate(void* p, uint64_t size) override {
        return p == nullptr
                   ? Allocate(size)
                   : std::realloc(p, std::max<std::size_t>(1, static_cast<std::size_t>(size)));
    }
private:
    std::atomic<uint64_t> active_{0};
};

class HostThreadPool : public vsag::ThreadPool {
public:
    explicit HostThreadPool(uint32_t n) : pool_(vsag::Engine::CreateThreadPool(n).value()) {}
    void WaitUntilEmpty() override { pool_->WaitUntilEmpty(); }
    void SetQueueSizeLimit(std::uint64_t limit) override { pool_->SetQueueSizeLimit(limit); }
    void SetPoolSize(std::uint64_t limit) override { pool_->SetPoolSize(limit); }
    std::future<void> Enqueue(std::function<void(void)> task) override {
        return pool_->Enqueue(std::move(task));
    }
private:
    std::shared_ptr<vsag::ThreadPool> pool_;
};

int main() {
    vsag::init();
    vsag::Options::Instance().set_block_size_limit(64ULL * 1024 * 1024);
    vsag::Options::Instance().set_num_threads_building(4);

    HostAllocator allocator;
    HostThreadPool pool(4);
    vsag::Resource resource(&allocator, &pool);
    vsag::Engine engine(&resource);

    constexpr int64_t n = 64, d = 16;
    std::vector<int64_t> ids(n);
    std::vector<float> vecs(n * d, 0.25F);
    for (int64_t i = 0; i < n; ++i) ids[i] = i;

    auto index = engine.CreateIndex("hgraph", R"({
        "dtype": "float32", "metric_type": "l2", "dim": 16,
        "index_param": {"base_quantization_type": "sq8", "max_degree": 16, "ef_construction": 64}
    })").value();
    auto base = vsag::Dataset::Make();
    base->NumElements(n)->Dim(d)->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    index->Build(base).value();

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(d)->Float32Vectors(vecs.data())->Owner(false);
    auto result = index->KnnSearch(query, /*k=*/5, R"({"hgraph": {"ef_search": 32}})").value();

    // Destroy Datasets and Index before shutting down Engine or destroying Resource/Allocator.
    result.reset();
    query.reset();
    base.reset();
    index.reset();
    engine.Shutdown();
    return 0;
}
```

<a id="per-search-allocator"></a>
## Per-search temporary allocator

High-concurrency serving threads can isolate transient query allocations from the index's long-lived heap by passing a per-call `vsag::Allocator*` via `SearchRequest::search_allocator_` (`include/vsag/search_request.h`) to `Index::SearchWithRequest`. When `search_allocator_` is `nullptr`, the index falls back to its `Resource` allocator.

- **Supported entry points**: `Index::SearchWithRequest(req)` is implemented by `hgraph`, `ivf`, `brute_force`, `warp`, `sindi_v2`, `sindi`, and `pyramid` across `SearchMode::KNN_SEARCH`, `SearchMode::RANGE_SEARCH`, and HGraph iterator queries (`enable_iterator_search_ = true`). Continuation sessions (`OpenSearchSession(query, allocator)` in `include/vsag/search_session.h`) and vector fetches (`GetRawVectorByIds(ids, count, specified_allocator)`) also accept an optional `Allocator*`. The legacy `SearchParam::allocator` overload (`include/vsag/search_param.h`, `examples/cpp/314_feature_hgraph_search_allocator.cpp`) is deprecated; plain `KnnSearch(query, k, params_str)` and dedicated `RangeSearch` overloads always use the index allocator.

| Call surface | Query scratch memory | Returned result `Dataset` buffers |
| --- | --- | --- |
| `SearchWithRequest` on HGraph, IVF, Pyramid, SINDI_V2, SINDI | Uses `search_allocator_` when non-null; otherwise index allocator. | Non-empty `ids` / `distances` are owned via `search_allocator_` and freed by `~Dataset()`. |
| `SearchWithRequest` on BruteForce, WARP | Uses `search_allocator_` for selected temporary buffers. | Owned via the index allocator and freed by `~Dataset()`. |
| `OpenSearchSession` (HGraph) | Traversal state uses `allocator` (must outlive session). | Independently owned buffers; may outlive both session and index. |
| Empty results / `KnnSearch(query, k, params_str)` | Index allocator. | Shared empty dataset or index allocator. |

1. **Never manually `Deallocate` result pointers**: `Dataset` owns `GetIds()` and `GetDistances()` and frees them in its destructor. Manual deallocation causes a double free.
2. **Destroy results before resetting an arena**: Reclaim or destroy a per-query or per-batch arena only after every `Dataset` (and any `IteratorContext` or `SearchSession`) backed by that arena has gone out of scope.
3. **Synchronization**: A thread-local arena needs no mutex when queries execute on one thread and result `Dataset` objects are destroyed on that same thread before `Reset()`. Share an allocator across threads only if `Allocate`, `Deallocate`, and `Reallocate` are thread-safe.

```cpp
#include <vsag/search_request.h>
#include <vsag/vsag.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

class ThreadArenaAllocator : public vsag::Allocator {
public:
    explicit ThreadArenaAllocator(uint64_t cap_bytes)
        : buf_(cap_bytes / kUnit + (cap_bytes % kUnit != 0 ? 1 : 0)) {}
    std::string Name() override { return "thread_arena"; }
    void* Allocate(uint64_t size) override {
        if (off_ < buf_.size() && size <= (buf_.size() - off_ - 1) * kUnit) {
            uint64_t units = 1 + (size + kUnit - 1) / kUnit;
            auto* hdr = buf_.data() + off_;
            off_ += units;
            std::memcpy(hdr, &size, sizeof(size));
            return hdr + 1;
        }
        return std::malloc(std::max<std::size_t>(1, static_cast<std::size_t>(size)));
    }
    void Deallocate(void* p) override {
        if (p != nullptr && !InArena(p)) std::free(p);
    }
    void* Reallocate(void* p, uint64_t size) override {
        if (p == nullptr) return Allocate(size);
        if (!InArena(p)) {
            return std::realloc(p, std::max<std::size_t>(1, static_cast<std::size_t>(size)));
        }
        uint64_t old_size = 0;
        std::memcpy(&old_size, static_cast<std::max_align_t*>(p) - 1, sizeof(old_size));
        void* next = Allocate(size);
        uint64_t copy_bytes = std::min(old_size, size);
        if (next != nullptr && copy_bytes > 0) {
            std::memcpy(next, p, static_cast<std::size_t>(copy_bytes));
        }
        return next;
    }
    void Reset() noexcept { off_ = 0; }
private:
    static constexpr uint64_t kUnit = sizeof(std::max_align_t);
    static_assert(kUnit >= sizeof(uint64_t), "header unit must fit uint64_t size");
    bool InArena(const void* p) const noexcept {
        if (buf_.empty()) return false;
        std::less<const void*> lt;
        return !lt(p, buf_.data()) && lt(p, buf_.data() + buf_.size());
    }
    std::vector<std::max_align_t> buf_;
    uint64_t off_{0};
};

void ServeQueryBatch(const vsag::IndexPtr& index, const std::vector<vsag::DatasetPtr>& queries) {
    thread_local ThreadArenaAllocator arena(4ULL * 1024 * 1024);
    for (const auto& q : queries) {
        vsag::SearchRequest req;
        req.query_ = q;
        req.mode_ = vsag::SearchMode::KNN_SEARCH;
        req.topk_ = 10;
        req.params_str_ = R"({"hgraph": {"ef_search": 64}})";
        req.search_allocator_ = &arena;
        auto result = index->SearchWithRequest(req).value();
        (void)result->GetDim();  // ~Dataset() runs before loop step ends while arena is valid.
    }
    arena.Reset();
}
```

<a id="user-defined-io"></a>
## User-defined IO and custom Reader

Host storage engines can serve index bytes directly from database macroblocks, buffer pools, or object stores without staging temporary local files. Choose the IO boundary that matches your lifecycle stage:

| Lifecycle stage | Public API | Supported indexes and role |
| --- | --- | --- |
| Streaming load-time `reader_io` | Subclass `vsag::Reader` (optional `ReaderPrefetcher`) or `Factory::CreateReadFuncReader` -> `LoadParameters::SetReader` | `Index::Load` on HGraph and IVF (`"precise_io_type": "reader_io"`); read-only on-demand serving ([Persistence and Loading](../scenarios/persistence.md)). |
| Segment deserialization | Populate `vsag::ReaderSet` -> `Index::Deserialize(const ReaderSet&)` (or `DeserializeReader` for `ParallelDeserialize`) | Footer-format indexes supporting `SUPPORT_DESERIALIZE_READER_SET` ([Serialization Types](../api/serialization.md)). |
| Build-time writable `user_defined_io` | `Factory::CreateUserDefinedIO` (or `Reader` + `Writer`) -> `UserDefinedIOSet::Set` -> `Engine::CreateIndex(..., storages)` | HGraph only (`sq8` in `block_memory_io` + `use_reorder: true` + `fp32` in `user_defined_io`). |

### Implementing `vsag::Reader`, `ReaderPrefetcher`, and `user_defined_io`

- **`vsag::Reader` (`include/vsag/readerset.h`)**: Implement thread-safe `Read(uint64_t offset, uint64_t len, void* dest)` (guard `offset > Size() || len > Size() - offset` against overflow and throw `std::exception` on bounds or IO failure), `AsyncRead(uint64_t offset, uint64_t len, void* dest, vsag::CallBack callback)` (invoking `callback` with `IOErrorCode::IO_SUCCESS`, `IO_ERROR`, or `IO_TIMEOUT`), and `Size() const`. Optionally override `MultiRead(uint8_t* dests, const uint64_t* lens, const uint64_t* offsets, uint64_t count)` for batched scatter-gather reads, and inherit `vsag::ReaderPrefetcher` (`Prefetch(uint64_t offset, uint64_t len)`) for non-blocking readahead hints when `"precise_enable_prefetch_hint": true` is enabled (`examples/cpp/408_feature_reader_prefetch.cpp`, [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md)).
- **Build-time writable `user_defined_io` (`examples/cpp/200_user_defined_io.cpp`)**: Wrap synchronous `ReadFunc`, `WriteFunc`, and `ResizeFunc` callbacks with `Factory::CreateUserDefinedIO(read_fn, write_fn, resize_fn, initial_size)` (`0` for a fresh store), register under a unique non-empty logical name in `vsag::UserDefinedIOSet` (`storages.Set("hgraph_precise", pair.reader, pair.writer)`), and pass `storages` to `engine.CreateIndex("hgraph", build_params, storages)` with `"base_quantization_type": "sq8"`, `"use_reorder": true`, `"precise_quantization_type": "fp32"`, `"precise_io_type": "user_defined_io"`, and `"precise_user_defined_io": "hgraph_precise"`. Completed writes must be immediately readable; callbacks execute under the adapter's mutex and must not re-enter the adapter; throw on failure. Callback storage is excluded from `EstimateMemory` / `GetMemoryUsage` and offers no crash durability or rollback.

```cpp
#include <vsag/load_parameters.h>
#include <vsag/vsag.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

class BlockPoolReader : public vsag::Reader, public vsag::ReaderPrefetcher {
public:
    explicit BlockPoolReader(std::vector<uint8_t> bytes) : bytes_(std::move(bytes)) {}
    void Read(uint64_t offset, uint64_t len, void* dest) override {
        if (offset > bytes_.size() || len > bytes_.size() - offset) {
            throw std::out_of_range("BlockPoolReader read out of bounds");
        }
        if (len > 0) std::memcpy(dest, bytes_.data() + offset, static_cast<std::size_t>(len));
    }
    void AsyncRead(uint64_t offset, uint64_t len, void* dest, vsag::CallBack cb) override {
        try {
            Read(offset, len, dest);
            cb(vsag::IOErrorCode::IO_SUCCESS, "ok");
        } catch (const std::exception& e) {
            cb(vsag::IOErrorCode::IO_ERROR, e.what());
        }
    }
    [[nodiscard]] uint64_t Size() const override { return bytes_.size(); }
    void Prefetch(uint64_t /*offset*/, uint64_t /*len*/) override {}
private:
    std::vector<uint8_t> bytes_;
};

void ConfigureCustomIO(vsag::Engine& engine, std::vector<uint8_t> precise_segment) {
    auto reader = std::make_shared<BlockPoolReader>(std::move(precise_segment));
    vsag::LoadParameters load_params;
    load_params.Set("precise_io_type", "reader_io")
        .Set("precise_enable_prefetch_hint", true)
        .SetReader("precise_reader", reader);

    auto store = std::make_shared<std::vector<uint8_t>>();
    auto mtx = std::make_shared<std::mutex>();
    auto pair = vsag::Factory::CreateUserDefinedIO(
        [store, mtx](uint64_t off, uint64_t len, void* dst) {
            std::lock_guard<std::mutex> lock(*mtx);
            if (off > store->size() || len > store->size() - off) throw std::out_of_range("oob");
            if (len > 0) std::memcpy(dst, store->data() + off, static_cast<std::size_t>(len));
        },
        [store, mtx](uint64_t off, uint64_t len, const void* src) {
            std::lock_guard<std::mutex> lock(*mtx);
            if (off > UINT64_MAX - len) throw std::overflow_error("overflow");
            if (off + len > store->size()) store->resize(static_cast<std::size_t>(off + len));
            if (len > 0) std::memcpy(store->data() + off, src, static_cast<std::size_t>(len));
        },
        [store, mtx](uint64_t n) {
            std::lock_guard<std::mutex> lock(*mtx);
            store->resize(static_cast<std::size_t>(n));
        },
        /*initial_size=*/0);
    vsag::UserDefinedIOSet storages;
    storages.Set("hgraph_precise", pair.reader, pair.writer);
    (void)engine.CreateIndex("hgraph", R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"base_quantization_type": "sq8", "use_reorder": true,
            "precise_quantization_type": "fp32", "precise_io_type": "user_defined_io",
            "precise_user_defined_io": "hgraph_precise"}
    })", storages);
}
```

<a id="extensibility"></a>
## Logging and runtime extensibility

Route internal VSAG diagnostics into your host logging sink by subclassing `vsag::Logger` (`include/vsag/logger.h`) and installing a non-owning pointer via `vsag::Options::Instance().set_logger(&logger)` (`examples/cpp/202_custom_logger.cpp`):

- **Required overrides and lifetime**: Implement thread-safe `SetLevel(Level)` (`kTRACE`, `kDEBUG`, `kINFO`, `kWARN`, `kERR`, `kCRITICAL`, `kOFF`) and `Trace`, `Debug`, `Info`, `Warn`, `Error`, and `Critical`. VSAG does not own the `Logger*`; keep it alive across all VSAG calls and reset `vsag::Options::Instance().set_logger(nullptr)` before destroying a scoped logger. For the built-in logger, set `VSAG_LOG_LEVEL` (`trace`, `debug`, `info`, `warn`, `error`, `critical`, `off`) before logger initialization, and export `VSAG_SUPPRESS_INIT_BANNER=1` (or `true` / `on`) before process launch to silence the static-initialization hardware/SIMD banner.

```cpp
#include <vsag/vsag.h>
#include <atomic>
#include <iostream>
#include <string>

class HostLogger : public vsag::Logger {
public:
    void SetLevel(Level lvl) override { level_.store(static_cast<int>(lvl)); }
    void Trace(const std::string& msg) override { Emit(kTRACE, "TRACE", msg); }
    void Debug(const std::string& msg) override { Emit(kDEBUG, "DEBUG", msg); }
    void Info(const std::string& msg) override { Emit(kINFO, "INFO", msg); }
    void Warn(const std::string& msg) override { Emit(kWARN, "WARN", msg); }
    void Error(const std::string& msg) override { Emit(kERR, "ERROR", msg); }
    void Critical(const std::string& msg) override { Emit(kCRITICAL, "CRIT", msg); }
private:
    void Emit(Level sev, const char* tag, const std::string& msg) {
        if (static_cast<int>(sev) >= level_.load()) {
            std::clog << "[vsag][" << tag << "] " << msg << "\n";
        }
    }
    std::atomic<int> level_{static_cast<int>(kINFO)};
};

int main() {
    HostLogger host_logger;
    host_logger.SetLevel(vsag::Logger::kWARN);
    vsag::Options::Instance().set_logger(&host_logger);
    auto idx = vsag::Factory::CreateIndex("hgraph", R"({
        "dtype": "float32", "metric_type": "l2", "dim": 8,
        "index_param": {"base_quantization_type": "sq8"}
    })");
    idx.value().reset();
    vsag::Options::Instance().set_logger(nullptr);
    return 0;
}
```

- **Request predicates (`vsag::Filter`)**: Subclass `vsag::Filter` (`include/vsag/filter.h`) by implementing `CheckValid(int64_t id) const` (returns `true` to **keep** the candidate, unlike `Bitset` exclusion polarity) plus optional planner hints (`CheckValid(const char* data) const`, `ValidRatio() const`, `FilterDistribution() const`, `GetValidIds(...) const`, `GetValidBitmap(uint64_t* size) const`). Attach via `req.enable_filter_ = true; req.filter_ = filter;` (`examples/cpp/301_feature_filter.cpp`); see [Filtering and Hybrid Search](../advanced/filtered_search.md).
- **Closed internal surfaces**: Quantizer codecs, built-in vector metrics (`l2`, `ip`, `cosine`, `hamming` — use `SearchRequest::distance_batch_func_` for per-request custom external-ID scoring), and internal cell layouts are not publicly subclassable. `include/vsag/vsag_ext.h` (`IndexHandler`, `DatasetHandler`) is an FFI handle layer for language bindings; C++ hosts should target `vsag::Index` and `vsag::Engine`.

## Binary compatibility verification

Before rolling out a newer `libvsag` build over persisted production snapshots, build and run `check_compatibility` (`VSAG_ENABLE_TOOLS=ON`, CMake `-DENABLE_TOOLS=ON -DENABLE_CXX11_ABI=ON`) to verify that the new binary deserializes historical index artifacts and preserves exact top-1 self-retrieval:

```bash
VSAG_ENABLE_TOOLS=ON make release
./build-release/tools/check_compatibility/check_compatibility v1.1.0_hgraph /path/to/fixtures
COMPATIBILITY_INDEX_DIR=/path/to/fixtures BUILD_DIR=./build-release \
  bash scripts/check_compatibility.sh
```

When the directory argument is omitted, `check_compatibility` reads `COMPATIBILITY_INDEX_DIR` (default `/tmp`). Each `<tag>_<algo_name>` case expects four non-empty files in that directory:

| Fixture file | Required content |
| --- | --- |
| `<tag>_<algo_name>.index` | Serialized index snapshot generated by the older VSAG release. |
| `<tag>_<algo_name>_build.json` | JSON object containing the `CreateIndex` parameters for `<algo_name>`. |
| `<tag>_<algo_name>_search.json` | JSON object containing the `KnnSearch` parameters used during verification. |
| `random_512d_10K.bin` | Exact `20,480,000`-byte vector fixture (`10,000` vectors x `512` `float32` values). |

`check_compatibility` constructs an empty index from `<tag>_<algo_name>_build.json`, calls `Deserialize(std::istream&)`, runs top-1 `KnnSearch` over the first `500` vectors from `random_512d_10K.bin`, and exits `0` (`<identifier> success`) only when every query returns its original ID. `scripts/check_compatibility.sh` pre-validates JSON sidecars and fixture byte sizes with Python 3, skips retired `_hnsw`, `_fresh_hnsw`, and `_diskann` files, and requires `All compatibility checks passed`. Official release gates pin fixture asset IDs and SHA-256 digests in `scripts/release/compatibility_fixtures.json` (fetched via `scripts/release/fetch_compatibility_fixtures.py`).

## Common pitfalls

- **Destroying `Allocator` or `Resource` before `Index` and `Dataset`**: `Engine(&resource)` does not own `Resource`, and `Index` / `Dataset` destructors invoke `Allocator::Deallocate`. Destroy all `Dataset`, `SearchSession`, and `Index` handles before calling `engine.Shutdown()` and destroying `Resource` or `Allocator`.
- **Resetting a per-search arena while result `Dataset` objects are alive**: On HGraph, IVF, Pyramid, and SINDI_V2/SINDI, `SearchWithRequest` allocates non-empty `ids` and `distances` buffers from `search_allocator_`. Consume and destroy each result `Dataset` before resetting the arena.
- **Leaving a stack-allocated `Logger` registered at shutdown**: Always call `vsag::Options::Instance().set_logger(nullptr)` before a non-static `vsag::Logger` object is destroyed.
- **Half-configuring two-step hooks**: `SearchRequest::filter_` is ignored unless `enable_filter_ = true`, and `precise_user_defined_io` has no effect unless `"precise_io_type": "user_defined_io"` is also set alongside a matching `UserDefinedIOSet` entry.

## Next steps

- Choose index families, quantizers, and build/search envelopes in the [Index and Quantizer Selection Guide](selection_guide.md).
- Benchmark recall, QPS, and parameter sweeps with [Automated Tuning and Evaluation](autotune_and_eval.md).
- Monitor memory usage (`GetMemoryUsage`, `GetMemoryUsageDetail`, `EstimateMemory`) and query health in [Online Optimization and Diagnostics](diagnostics.md).
- Review streaming vs. segment persistence and `LoadParameters` in [Persistence and Loading](../scenarios/persistence.md) and [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md).
- Integrate custom allowlist/blocklist predicates in [Filtering and Hybrid Search](../advanced/filtered_search.md).
