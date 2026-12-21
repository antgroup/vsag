<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp
-->

# 生产运行时与内核集成

将 `libvsag` 嵌入数据库内核或在线检索服务（例如 OceanBase 或多租户存储节点）时，宿主进程通常需要统一接管内存配额、工作线程池、块缓存与日志输出。VSAG 通过一组稳定的 C++17 抽象基类与进程级配置暴露这些运行时挂载点，无需修改库源码即可接入宿主基础设施，并配套 `check_compatibility` 工具在升级动态库前校验历史索引快照的二进制兼容性。另见[持久化与加载](../scenarios/persistence.md)、[磁盘与低内存检索](../scenarios/disk_search.md)与[在线调优与索引诊断](diagnostics.md)。

| 扩展接口 | 公开头文件 | 注入入口 | 生命周期与作用范围 |
| --- | --- | --- | --- |
| `vsag::Allocator`（索引级） | `include/vsag/allocator.h` | `vsag::Resource` -> `vsag::Engine(&resource)`（或 `Factory::CreateIndex`、`Index::Load`、`Index::Clone`） | 跨索引共享；必须晚于所有绑定它的 `Index` 及持有其缓冲区的 `Dataset` 析构。 |
| `vsag::Allocator`（查询级） | `include/vsag/search_request.h` | `SearchRequest::search_allocator_` -> `Index::SearchWithRequest`（或 `OpenSearchSession`） | 单次查询或会话级作用域；当结果缓冲区由其分配时，必须晚于结果 `Dataset` 析构。 |
| `vsag::ThreadPool` 与 `SearchResource` | `include/vsag/thread_pool.h`、`include/vsag/search_resource.h` | `vsag::Resource` / `vsag::SearchResource` -> `vsag::Engine(&resource)` | 承载并行构建、`ParallelDeserialize` 及查询/IO 辅助任务；必须晚于所有绑定的索引析构。 |
| `vsag::Reader` 与 `UserDefinedIOSet` | `include/vsag/readerset.h`、`include/vsag/load_parameters.h` | `Index::Deserialize(ReaderSet)`、`LoadParameters::SetReader` 或 `Engine::CreateIndex(..., UserDefinedIOSet)` | 由索引通过 `std::shared_ptr` 持有，用于按需读取分段或构建期直接写入 HGraph 精确码。 |
| `vsag::Logger` 与 `vsag::Options` | `include/vsag/logger.h`、`include/vsag/options.h` | `vsag::Options::Instance().set_logger(&logger)` 与各 `set_*` 方法 | 进程级单例；`Logger*` 为非持有裸指针，销毁前须调用 `set_logger(nullptr)` 解绑。 |
| `vsag::Filter` | `include/vsag/filter.h` | `SearchRequest::filter_`（配合 `enable_filter_ = true`）或 `KnnSearch` / `RangeSearch` | 请求级白名单过滤谓词；详见[过滤与混合搜索](../advanced/filtered_search.md)。 |

## 内存与资源管理

接入宿主内存池与调度器时，实现 `vsag::Allocator` 与 `vsag::ThreadPool`，将其组装为 `vsag::Resource` 后把 `&resource` 传给 `vsag::Engine`（`examples/cpp/201_custom_allocator.cpp`、`examples/cpp/203_custom_thread_pool.cpp`）：

- **`vsag::Allocator`（`include/vsag/allocator.h`）**：重写 `Name()`、`Allocate(uint64_t size)`、`Deallocate(void* p)` 与 `Reallocate(void* p, uint64_t size)`（注意入参类型为 `uint64_t` 而非 `size_t`）。内部容器依赖 `Reallocate(nullptr, size)` 与 `Allocate(size)` 等价的契约。由于多线程 `Build`、`Add`、`ParallelDeserialize` 及并发检索会同时调用索引分配器，实现必须保证线程安全。基类同时提供 `New<T>(args...)`、`Delete<T>(p)` 以及面向 STL 容器的 `AllocatorWrapper<T>`。
- **`vsag::ThreadPool`（`include/vsag/thread_pool.h`）**：重写 `WaitUntilEmpty()`、`SetQueueSizeLimit(uint64_t)`、`SetPoolSize(uint64_t)` 与 `Enqueue(std::function<void(void)>)`。若无需接入外部调度器，可直接调用 `Engine::CreateDefaultAllocator()` 与 `Engine::CreateThreadPool(uint32_t num_threads)`（有效线程数 `1`–`512`）。
- **`vsag::Resource` 与 `vsag::SearchResource`**：无参构造 `Resource()` 会同时创建内置默认 `Allocator` 与 `ThreadPool`；而带参构造 `Resource(Allocator*, ThreadPool*)`（借用裸指针）和 `Resource(const std::shared_ptr<Allocator>&, const std::shared_ptr<ThreadPool>&)`（共享所有权）在 `allocator` 为空时**不会**自动补齐默认分配器——若仅需自定义 `ThreadPool`，请显式传入 `Engine::CreateDefaultAllocator()`（例如 `vsag::Resource(vsag::Engine::CreateDefaultAllocator(), custom_pool)`）；`thread_pool` 传空则不绑定外部线程池。若需要为不同租户或索引组隔离后台查询 CPU 线程与阻塞读 IO 线程，可传入 `Resource` 的派生类 `vsag::SearchResource`（`include/vsag/search_resource.h`，通过 `SearchResourceOptions` 与 `SearchExecutionOptions` 配置）。
- **严格的逆序析构契约**：`vsag::Engine(&resource)` 仅借用 `Resource*` 而不接管其所有权，且 `Dataset` 与 `Index` 在析构阶段会回调 `Allocator::Deallocate`。宿主必须严格按逆依赖顺序释放对象：**（1）** 全部 `Dataset`（包括设置了 `Owner(true, &allocator)` 的输入数据集与查询返回的结果集）及打开的 `SearchSession` -> **（2）** 全部 `Index` 实例 -> **（3）** `engine.Shutdown()` -> **（4）** `Resource`、`ThreadPool` 与 `Allocator`。

### 进程级全局配置（`vsag::Options`）

`vsag::Options::Instance()`（`include/vsag/options.h`）管理不属于单个索引的进程级参数，应在进程启动阶段、创建任何索引前完成初始化：

| 读写接口 | 默认值 | 约束与生效范围 |
| --- | --- | --- |
| `set_block_size_limit(uint64_t)` / `block_size_limit()` | `134217728`（128 MiB） | `block_memory_io` 单块分配上限；必须 `>= 262144`（256 KiB）。 |
| `set_num_threads_building(uint64_t)` / `num_threads_building()` | `4` | 磁盘索引构建阶段的全局线程数（`1`–`200`）；不覆盖 HGraph `build_thread_count` 等索引级参数。 |
| `set_direct_IO_object_align_bit(uint64_t)` / `direct_IO_object_align_bit()` | `9`（512 B） | Direct-IO 对齐位宽指数（`<= 21`，最大 2 MiB）；进程内仅首次调用生效。 |
| `set_logger(Logger*)` / `logger()` | 内置日志器 | 注入非持有的全局 `Logger*`；传入 `nullptr` 恢复内置日志器。 |

若需在入库前推算容量或实时采集索引内存占用（通过 `SUPPORT_ESTIMATE_MEMORY`、`SUPPORT_GET_MEMORY_USAGE` 检查后调用 `EstimateMemory`、`GetMemoryUsage`、`GetMemoryUsageDetail`），请参见[在线调优与索引诊断](diagnostics.md#索引自省)（`examples/cpp/308_feature_estimate_memory.cpp`、`examples/cpp/319_feature_get_memory_usage.cpp`）。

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

    // 必须先释放所有 Dataset 与 Index，再执行 engine.Shutdown() 并销毁 Resource / Allocator。
    result.reset();
    query.reset();
    base.reset();
    index.reset();
    engine.Shutdown();
    return 0;
}
```

## 单次查询分配器

高并发检索线程可通过 `SearchRequest::search_allocator_`（`include/vsag/search_request.h`）向 `Index::SearchWithRequest` 传入线程局部或请求级 `vsag::Allocator*`，将单次查询的临时工作区与索引常驻内存池隔离，消除跨线程锁争用与内存碎片。`search_allocator_` 为 `nullptr` 时自动回退至索引所属 `Resource` 的分配器。

- **支持的调用入口**：`hgraph`、`ivf`、`brute_force`、`warp`、`sindi_v2`、`sindi` 与 `pyramid` 均实现了 `Index::SearchWithRequest(req)`，覆盖 `SearchMode::KNN_SEARCH`、`SearchMode::RANGE_SEARCH` 以及 HGraph 迭代检索（`enable_iterator_search_ = true`）。此外，续查会话 `OpenSearchSession(query, allocator)`（`include/vsag/search_session.h`）与原始向量读取 `GetRawVectorByIds(ids, count, specified_allocator)` 也支持传入可选 `Allocator*`。旧版 `SearchParam::allocator` 重载（`include/vsag/search_param.h`、`examples/cpp/314_feature_hgraph_search_allocator.cpp`）已弃用；不带 `SearchRequest` 的 `KnnSearch(query, k, params_str)` 与专用 `RangeSearch` 重载始终使用索引级分配器。

| 调用路径 | 查询临时工作区 | 返回结果 `Dataset` 缓冲区归属 |
| --- | --- | --- |
| HGraph、IVF、Pyramid、SINDI_V2、SINDI 的 `SearchWithRequest` | `search_allocator_` 非空时使用该分配器，否则用索引分配器。 | 非空结果的 `ids` / `distances` 由 `search_allocator_` 分配，随 `~Dataset()` 释放。 |
| BruteForce、WARP 的 `SearchWithRequest` | 部分临时缓冲区使用 `search_allocator_`。 | 结果缓冲区由索引分配器分配，随 `~Dataset()` 释放。 |
| `OpenSearchSession`（HGraph） | 遍历状态使用传入的 `allocator`（须长于会话存活）。 | 结果缓冲区独立持有，可晚于会话与索引析构。 |
| 空结果集或 `KnnSearch(query, k, params_str)` | 索引分配器。 | 共享空数据集或索引分配器。 |

1. **严禁手动调用 `Deallocate` 释放结果指针**：`Dataset` 自动持有 `GetIds()` 与 `GetDistances()` 并在析构函数中释放，手动释放会触发双重释放（double free）。
2. **先销毁结果 `Dataset`，再重置 Arena**：只有在引用该 Arena 的全部结果 `Dataset`（以及关联的 `IteratorContext` 或 `SearchSession`）离开作用域析构后，才能对线程局部 Arena 执行 `Reset()` 或销毁。
3. **并发同步要求**：当单线程查询且结果 `Dataset` 在同一线程内于 `Reset()` 前析构时，线程局部 Arena 无需加锁；若结果跨线程传递，或单个查询内部跨多线程共享该分配器，则 `Allocate`、`Deallocate` 与 `Reallocate` 必须线程安全。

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
        (void)result->GetDim();  // ~Dataset() 在本轮循环结束时执行，此时 arena 仍然有效。
    }
    arena.Reset();
}
```

## 自定义 IO

宿主存储引擎可以直接从数据库宏块、Buffer Pool 或对象存储按需供给索引字节，无需落地临时本地文件。请按索引所处的生命周期阶段选择对应的自定义 IO 接口：

| 生命周期阶段 | 公开接口 | 支持范围与用途 |
| --- | --- | --- |
| 流式加载按需读（`reader_io`） | 继承 `vsag::Reader`（可选 `ReaderPrefetcher`）或调用 `Factory::CreateReadFuncReader` -> `LoadParameters::SetReader` | HGraph 与 IVF 的 `Index::Load`（`"precise_io_type": "reader_io"`），提供只读按需加载（见[持久化与加载](../scenarios/persistence.md)）。 |
| 分段反序列化按需读 | 构造 `vsag::ReaderSet` -> `Index::Deserialize(const ReaderSet&)`（或用 `DeserializeReader` 执行 `ParallelDeserialize`） | 支持 `SUPPORT_DESERIALIZE_READER_SET` 的分段格式索引（见[序列化类型](../api/serialization.md)）。 |
| 构建期直写外部存储（`user_defined_io`） | `Factory::CreateUserDefinedIO`（或自定义 `Reader` + `Writer`） -> `UserDefinedIOSet::Set` -> `Engine::CreateIndex(..., storages)` | 仅 HGraph（`sq8` 置于 `block_memory_io` + `use_reorder: true` + `fp32` 精确码置于 `user_defined_io`）。 |

### 实现 `vsag::Reader`、`ReaderPrefetcher` 与 `user_defined_io`

- **`vsag::Reader`（`include/vsag/readerset.h`）**：实现线程安全的 `Read(uint64_t offset, uint64_t len, void* dest)`（检查 `offset > Size() || len > Size() - offset` 防止无符号溢出，越界或 IO 失败时抛出 `std::exception` 派生异常）、`AsyncRead(uint64_t offset, uint64_t len, void* dest, vsag::CallBack callback)`（完成后回调 `IOErrorCode::IO_SUCCESS`、`IO_ERROR` 或 `IO_TIMEOUT`）以及 `Size() const`。可选重写 `MultiRead(uint8_t* dests, const uint64_t* lens, const uint64_t* offsets, uint64_t count)` 支持批量聚散读，并多继承 `vsag::ReaderPrefetcher`（实现 `Prefetch(uint64_t offset, uint64_t len)`）以在开启 `"precise_enable_prefetch_hint": true` 时接收非阻塞预取提示（`examples/cpp/408_feature_reader_prefetch.cpp`，见[磁盘与低内存检索](../scenarios/disk_search.md)）。
- **构建期直写 `user_defined_io`（`examples/cpp/200_user_defined_io.cpp`）**：用 `Factory::CreateUserDefinedIO(read_fn, write_fn, resize_fn, initial_size)` 封装同步读写与扩缩容回调（空存储传 `0`），在 `vsag::UserDefinedIOSet` 中以唯一非空逻辑名注册（`storages.Set("hgraph_precise", pair.reader, pair.writer)`），并在 `index_param` 中同时指定 `"base_quantization_type": "sq8"`、`"use_reorder": true`、`"precise_quantization_type": "fp32"`、`"precise_io_type": "user_defined_io"` 与 `"precise_user_defined_io": "hgraph_precise"` 后调用 `engine.CreateIndex("hgraph", build_params, storages)`。写入返回后须立即可供 `Read` 读取；回调在内部互斥锁下执行，禁止重入同一个适配器；失败须抛异常。外部存储不计入 `EstimateMemory` / `GetMemoryUsage`，也不提供崩溃持久化或事务回滚。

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

## 日志与扩展接口

继承 `vsag::Logger`（`include/vsag/logger.h`）并通过 `vsag::Options::Instance().set_logger(&logger)` 注册裸指针，即可将 VSAG 内部日志转发至宿主日志框架（`examples/cpp/202_custom_logger.cpp`）：

- **纯虚方法与指针生命周期**：实现线程安全的 `SetLevel(Level)`（`kTRACE`、`kDEBUG`、`kINFO`、`kWARN`、`kERR`、`kCRITICAL`、`kOFF`）以及 `Trace`、`Debug`、`Info`、`Warn`、`Error`、`Critical` 六个方法。VSAG 不接管 `Logger*` 所有权；非静态生命周期的日志器在销毁前务必调用 `vsag::Options::Instance().set_logger(nullptr)` 解绑。使用内置日志器时，可在其初始化前通过环境变量 `VSAG_LOG_LEVEL`（`trace`、`debug`、`info`、`warn`、`error`、`critical`、`off`）指定日志级别；进程启动前导出 `VSAG_SUPPRESS_INIT_BANNER=1`（或 `true` / `on`）可静默静态初始化阶段的硬件规格与 SIMD 指令集横幅。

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

- **查询过滤接口（`vsag::Filter`）**：继承 `vsag::Filter`（`include/vsag/filter.h`），至少实现 `CheckValid(int64_t id) const`（返回 `true` 表示**保留**该候选，与 `Bitset` 的黑名单极性相反），并可按需重写 `CheckValid(const char* data) const`、`ValidRatio() const`、`FilterDistribution() const`、`GetValidIds(...) const` 与 `GetValidBitmap(uint64_t* size) const`。查询时须同时设置 `req.enable_filter_ = true` 与 `req.filter_ = filter`（`examples/cpp/301_feature_filter.cpp`），详见[过滤与混合搜索](../advanced/filtered_search.md)。
- **不开放继承扩展的内部模块**：量化编解码器、内置向量距离度量（固定为 `l2`、`ip`、`cosine`、`hamming`；若需请求级自定义外部 ID 打分，可使用 `SearchRequest::distance_batch_func_`）与内部存储单元均不支持用户子类化。`include/vsag/vsag_ext.h`（`IndexHandler`、`DatasetHandler`）仅供多语言绑定与 FFI 内部封装使用，C++ 宿主应用应直接调用 `vsag::Index` 与 `vsag::Engine`。

## 二进制兼容性校验

生产环境跨版本升级 `libvsag` 前，应编译并运行 `check_compatibility`（开启 `VSAG_ENABLE_TOOLS=ON`，对应 CMake `-DENABLE_TOOLS=ON -DENABLE_CXX11_ABI=ON`），对历史持久化索引快照执行反序列化与 top-1 自检索回归校验：

```bash
VSAG_ENABLE_TOOLS=ON make release
./build-release/tools/check_compatibility/check_compatibility v1.1.0_hgraph /path/to/fixtures
COMPATIBILITY_INDEX_DIR=/path/to/fixtures BUILD_DIR=./build-release \
  bash scripts/check_compatibility.sh
```

省略第二个目录参数时，`check_compatibility` 读取环境变量 `COMPATIBILITY_INDEX_DIR`（默认 `/tmp`）。每组 `<tag>_<algo_name>` 用例要求同一目录下具备以下四个非空文件：

| 样本文件 | 内容要求 |
| --- | --- |
| `<tag>_<algo_name>.index` | 旧版 VSAG 生成的序列化索引文件。 |
| `<tag>_<algo_name>_build.json` | 构造空目标索引所需的 `CreateIndex` JSON 参数对象。 |
| `<tag>_<algo_name>_search.json` | 回归检索阶段传给 `KnnSearch` 的 JSON 参数对象。 |
| `random_512d_10K.bin` | 长度固定为 `20,480,000` 字节的测试向量集（`10,000` 条 `512` 维 `float32` 向量）。 |

执行校验时，工具先按 `_build.json` 创建空索引并调用 `Deserialize(std::istream&)` 加载旧索引，随后取 `random_512d_10K.bin` 的前 `500` 条向量依次执行 top-1 `KnnSearch`，仅当所有查询均命中原始 ID 时输出 `<identifier> success` 并返回 `0`。批量脚本 `scripts/check_compatibility.sh` 会先通过 Python 3 核验所有 JSON 配套文件与向量文件字节数，自动跳过已下线的 `_hnsw`、`_fresh_hnsw` 与 `_diskann` 样本，全部通过后输出 `All compatibility checks passed`。官方发布门禁将样本资产 ID 与 SHA-256 摘要固定在 `scripts/release/compatibility_fixtures.json` 中（由 `scripts/release/fetch_compatibility_fixtures.py` 拉取并校验）。

## 常见陷阱

- **早于 `Index` 或 `Dataset` 销毁 `Allocator` / `Resource`**：`Engine(&resource)` 不持有 `Resource` 所有权，且 `Index` 与 `Dataset` 析构时会调用 `Allocator::Deallocate`。务必先释放全部 `Dataset`、`SearchSession` 与 `Index`，再调用 `engine.Shutdown()` 并销毁底层资源。
- **结果 `Dataset` 尚未析构就重置查询 Arena**：在 HGraph、IVF、Pyramid 与 SINDI_V2/SINDI 上，`SearchWithRequest` 会用 `search_allocator_` 分配非空结果的 `ids` 与 `distances`。必须在消费并析构所有结果 `Dataset` 后再调用 Arena 的 `Reset()`。
- **退出前未解绑局部 `Logger`**：非静态生命周期的 `vsag::Logger` 在离开作用域前必须调用 `vsag::Options::Instance().set_logger(nullptr)`，否则进程退出阶段的日志输出会访问悬垂指针。
- **遗漏二阶段开关**：传入 `SearchRequest::filter_` 时必须同时设置 `enable_filter_ = true`；配置 `precise_user_defined_io` 时必须同时将 `"precise_io_type"` 设为 `"user_defined_io"` 并在 `UserDefinedIOSet` 中注册同名读写对。

## 下一步

- 在[索引与量化选型指南](selection_guide.md)中确定适合业务负载的索引族、量化方案与构建/检索参数。
- 使用[自动调优与性能评估](autotune_and_eval.md)执行离线召回率、QPS 压测与约束参数搜索。
- 在[在线调优与索引诊断](diagnostics.md)中查看实时内存占用自省（`GetMemoryUsage`、`GetMemoryUsageDetail`、`EstimateMemory`）与查询归因诊断。
- 在[持久化与加载](../scenarios/persistence.md)与[磁盘与低内存检索](../scenarios/disk_search.md)中了解流式/分段序列化格式与 `LoadParameters` 放置策略。
- 在[过滤与混合搜索](../advanced/filtered_search.md)中查阅自定义过滤谓词与属性过滤详情。
