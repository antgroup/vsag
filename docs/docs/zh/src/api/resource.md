<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# 资源管理

VSAG 支持宿主应用接管内存分配、后台并发线程池与日志输出。本页介绍 [`Allocator`](#allocator)（含 `AllocatorWrapper<T>`）、[`ThreadPool`](#threadpool)、[`Resource`](#resource)、[`SearchResource`](#searchresource)、进程级 [`Options`](#options) 单例，以及可插拔的 [`Logger`](#logger)。

可运行示例：`examples/cpp/201_custom_allocator.cpp`、`examples/cpp/202_custom_logger.cpp` 与 `examples/cpp/203_custom_thread_pool.cpp`。另见[内存与资源管理](../tuning/runtime_integration.md#内存与资源管理)与[日志与扩展接口](../tuning/runtime_integration.md#日志与扩展接口)。

## `Allocator`

声明于 `include/vsag/allocator.h`。自定义内存管理的抽象基类。继承实现后可将索引或单次查询的内存分配统一接入业务内存池、arena 或配额统计层，并传给 [`Factory::CreateIndex`](factory_engine.md#createindex)、[`Resource`](#resource) 或 [`SearchRequest::search_allocator_`](search.md#资源与迭代器字段)。

```cpp
class Allocator {
public:
    virtual ~Allocator() = default;
    virtual std::string Name() = 0;
    virtual void* Allocate(uint64_t size) = 0;
    virtual void Deallocate(void* p) = 0;
    virtual void* Reallocate(void* p, uint64_t size) = 0;

    template <typename T, typename... Args>
    T* New(Args&&... args);  // 分配内存并原地构造

    template <typename T>
    void Delete(T* p);       // 调用析构并释放内存
};
```

| 成员 | 说明 |
| --- | --- |
| `Name()` | 返回分配器实现的标识名称。 |
| `Allocate(size)` | 分配至少 `size` 字节的内存块。 |
| `Deallocate(p)` | 释放此前由该分配器分配的内存块。 |
| `Reallocate(p, size)` | 调整该分配器已分配内存块的大小并保留原有前缀数据。 |
| `New<T>(args...)` | 分配并构造 `T`；若 `T` 的构造函数抛出异常则自动回收内存并重新抛出。 |
| `Delete<T>(p)` | 调用 `p->~T()` 并释放底层存储（对 `nullptr` 安全）。 |

- 传给索引或 `Dataset` 的外部 `Allocator` 生命周期必须覆盖所有引用它的对象；在并发构建、并发检索或 `ParallelDeserialize` 场景下必须保证线程安全。
- 可通过 [`Engine::CreateDefaultAllocator`](factory_engine.md#静态资源辅助方法) 创建 VSAG 内置分配器。
- `include/vsag/allocator.h` 同时提供 `template <typename T> class AllocatorWrapper`，用于将 `Allocator*` 适配为标准 STL 容器分配器（例如 [`RPTPartitionResult`](types.md#工具函数)）。

## `ThreadPool`

声明于 `include/vsag/thread_pool.h`。抽象并发任务执行器，可让 VSAG 复用宿主应用的线程池，而非自行启动独立工作线程。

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

| 成员 | 说明 |
| --- | --- |
| `WaitUntilEmpty()` | 阻塞等待当前队列中所有已提交任务执行完毕。 |
| `SetQueueSizeLimit(limit)` | 设置待执行任务队列的最大容量上限。 |
| `SetPoolSize(limit)` | 设置工作线程数量上限。 |
| `Enqueue(task)` | 提交异步任务并返回对应的 `std::future<void>`。 |

可通过 [`Engine::CreateThreadPool`](factory_engine.md#静态资源辅助方法) 创建内置线程池。

## `Resource`

声明于 `include/vsag/resource.h`。将 [`Allocator`](#allocator) 与 [`ThreadPool`](#threadpool) 组合在一起，使 [`Engine`](factory_engine.md#engine) 及其创建的所有索引共享同一套资源实例。

```cpp
class Resource {
public:
    explicit Resource(Allocator* allocator, ThreadPool* thread_pool);
    explicit Resource(const std::shared_ptr<Allocator>& allocator,
                      const std::shared_ptr<ThreadPool>& thread_pool);
    explicit Resource();  // 默认 allocator 与默认线程池
    virtual ~Resource() = default;

    virtual std::shared_ptr<Allocator> GetAllocator() const;
    virtual std::shared_ptr<ThreadPool> GetThreadPool() const;
};
```

| 构造函数 / 方法 | 说明 |
| --- | --- |
| `Resource(Allocator*, ThreadPool*)` | 借用调用方持有的裸指针（传 `nullptr` 时保持对应资源为空，不会自动创建默认实例；仅自定义线程池时请显式传入 `Engine::CreateDefaultAllocator()`）。 |
| `Resource(shared_ptr, shared_ptr)` | 以 `std::shared_ptr` 共享持有分配器与线程池（传 `nullptr` 时同样保持为空，不自动创建默认实例）。 |
| `Resource()` | 创建并持有内置默认分配器与默认线程池。 |
| `GetAllocator()` | 返回关联的分配器（`std::shared_ptr<Allocator>`）；未配置时返回空 `std::shared_ptr`。 |
| `GetThreadPool()` | 返回关联的线程池；未配置时返回空 `std::shared_ptr`。 |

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

声明于 `include/vsag/search_resource.h`。`Resource` 的可选派生类，在不改变基础 `Resource` ABI 的前提下为 [`Engine`](factory_engine.md#engine) 注入跨索引共享的后台查询计算线程组与独立阻塞读 I/O 线程池：

```cpp
struct SearchResourceOptions {
    std::optional<uint32_t> max_background_workers;  // 缺省：可见 CPU 数 - 1（上限 512）；0：无后台计算线程
};

struct SearchIOResourceOptions {
    std::optional<uint32_t> workers;  // 缺省：min(32, max(4, 2 * 可见 CPU 数))；0：仅调用线程直读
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

- 在 `Engine` 借用 `&search_resource` 期间必须保持该对象存活；由该 `Engine` 创建的索引会共享持有底层查询执行上下文。
- 当不同索引分组需要各自独立的 `Allocator` 或构建线程池，但希望共用同一套查询执行线程池时，可使用 `SearchResource(common_resources, shared_search)` 共享构造函数。

## `Options`

声明于 `include/vsag/options.h`。线程安全的进程级全局配置单例，通过 `Options::Instance()` 访问（`Option` 为兼容保留的类型别名）。

```cpp
#include <vsag/vsag.h>

void
configure_global_options(vsag::Logger* my_logger) {
    vsag::Options::Instance().set_num_threads_building(8);
    vsag::Options::Instance().set_logger(my_logger);
}
```

| 配置项 | 访问接口 | 默认值 | 含义 |
| --- | --- | --- | --- |
| 构建线程数 | `num_threads_building()` / `set_num_threads_building(n)` | `4` | 磁盘构建阶段默认使用的线程数（范围 `1`–`200`）。 |
| 内存块大小上限 | `block_size_limit()` / `set_block_size_limit(bytes)` | `128 MiB` | 单次内部分配块的最大字节数（必须 `>= 256 KiB`，即 `262144` 字节）。 |
| Direct-IO 对齐位数 | `direct_IO_object_align_bit()` / `set_direct_IO_object_align_bit(bits)` | `9` | Direct-IO 对象对齐指数位（`<= 21`，最大 `2 MiB`；进程内最多设置一次）。 |
| 日志实例 | `logger()` / `set_logger(Logger*)` | 内置默认 logger | 当前生效的进程级 [`Logger`](#logger)；`logger()` 延迟初始化并返回内置默认日志器（传 `nullptr` 恢复默认；`set_logger` 返回 `true`）。 |

## `Logger`

声明于 `include/vsag/logger.h`。抽象日志输出接口，通过 `Options::Instance().set_logger(&logger)` 注册即可将 VSAG 日志转发至宿主应用的日志框架。

内置 logger 默认级别为 `info`。在内置 logger 初始化前设置环境变量 `VSAG_LOG_LEVEL`，可指定 `trace`、`debug`、`info`、`warn` / `warning`、`error`、`critical` 或 `off`（非法取值会被忽略并保持默认级别；显式调用 `SetLevel` 会覆盖环境变量设置）。

### 启动 init banner

`vsag::init()` 执行时（包含动态库静态初始化阶段）会输出一条包含硬件规格与 SIMD 能力的启动横幅。若服务、测试或 CI 任务需要静默启动日志，请在进程启动前设置环境变量 `VSAG_SUPPRESS_INIT_BANNER`：

- 真值取值为 `1`、`on` 与 `true`（`on` 与 `true` 不区分 ASCII 大小写）。
- 横幅中的 `instance spec` 字段按 `<核心数>C<GiB>G` 报告 CPU 核心数与向下取整的物理内存 GiB 数（查询失败时显示 `?G`），同时列出当前启用的 SIMD 指令集（`sse`、`avx2`、`avx512`、`neon`、`sve`）。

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

| 成员 | 说明 |
| --- | --- |
| `SetLevel(log_level)` | 仅输出严重级别不低于 `log_level` 的日志；`kOFF` 关闭全部日志输出。 |
| `Trace` / `Debug` / `Info` / `Warn` / `Error` / `Critical` | 按对应严重级别输出一条日志文本。 |

见 `examples/cpp/202_custom_logger.cpp`。

## 参见

- [Factory 与 Engine](factory_engine.md) —— 将 `Resource` 或 `SearchResource` 绑定到 `Engine`。
- [Index](index_class.md) —— `OpenSearchSession`、`GetRawVectorByIds`、`Clone` 与 `Index::Load` 上的按调用分配器参数。
- [搜索请求与过滤器](search.md#资源与迭代器字段) —— `SearchRequest::search_allocator_`。
