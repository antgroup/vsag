<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# Factory 与 Engine

每个 C++ 工作流都通过以下两个入口之一获取 `Index` 实例：

- [`Factory`](#factory) —— 无状态的静态工具类，使用默认或调用方传入的 `Allocator` 创建索引、本地文件或回调 `Reader`，以及自定义 IO 适配器。
- [`Engine`](#engine) —— 显式绑定 [`Resource`](resource.md#resource)（或 [`SearchResource`](resource.md#searchresource)）的资源协调器，让多个索引共享同一套内存分配器与线程池。

本页同时说明进程级的[库初始化](#库初始化)辅助函数。

## 库初始化

```cpp
#include <string>
#include <vsag/vsag.h>

void
init_vsag() {
    vsag::init();                       // 在调用其他 VSAG API 前执行一次
    std::string ver = vsag::version();  // 由 git 版本生成的构建字符串
    (void)ver;
}
```

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `vsag::init` | `bool init()` | 执行进程级一次性初始化，固定返回 `true`。 |
| `vsag::version` | `std::string version()` | 返回由构建时 git 版本号派生的版本字符串。 |

## Factory

声明于 `include/vsag/factory.h`。`Factory` 仅包含静态工厂方法，不可实例化。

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

按索引类型名 `name` 与 JSON 配置 `parameters` 创建索引实例。

| 参数 | 说明 |
| --- | --- |
| `name` | 索引工厂名，如 `"hgraph"`、`"ivf"`、`"sindi_v2"`、`"simq"`、`"lazy_hgraph"`、`"pyramid"`、`"brute_force"`、`"warp"` 或旧版 `"sindi"`。 |
| `parameters` | 描述 `dtype`、`metric_type`、`dim` 与 `index_param` 的 JSON 字符串，详见[索引](../indexes/)与[索引参数](../resources/index_parameters.md)。 |
| `user_defined_ios` | 可选的 [`UserDefinedIOSet`](serialization.md#userdefinedioset)，为 `"user_defined_io"` 存储绑定具名外部 `Reader` + `Writer` 对。 |
| `allocator` | 可选的自定义 [`Allocator`](resource.md#allocator)。传 `nullptr` 时使用内置默认分配器；外部分配器的生命周期必须长于返回的索引。 |

- 已移除的历史名称（`"hnsw"`、`"fresh_hnsw"`、`"diskann"`）返回 `ErrorType::UNSUPPORTED_INDEX`；非法 JSON 参数返回 `ErrorType::INVALID_ARGUMENT`。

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

为本地文件的 `[base_offset, base_offset + size)` 字节窗口创建 [`Reader`](serialization.md#reader)。常用于组装 [`ReaderSet`](serialization.md#readerset) 或 [`LoadParameters`](serialization.md#loadparameters)，在不将整份文件载入内存的情况下按需读取磁盘索引数据。

### `CreateReadFuncReader` 与 `CreateUserDefinedIO`

`include/vsag/factory.h` 同时提供基于回调的 `Reader` 与读写配对适配器：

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

| 静态方法 | 返回类型 | 用途 |
| --- | --- | --- |
| `CreateReadFuncReader(read_func, size)` | `std::shared_ptr<Reader>` | 将同步 `(offset, len, dest)` 读回调封装为逻辑长度 `size` 字节的 `Reader`。 |
| `CreateReadFuncReader(read_func, base_offset, size)` | `std::shared_ptr<Reader>` | 每次读取在偏移上叠加 `base_offset` 后调用 `read_func`。 |
| `CreateUserDefinedIO(read_func, write_func, resize_func, initial_size)` | [`UserDefinedIOPair`](serialization.md#userdefinedioset) | 创建共享同一同步存储对象的配对 `Reader` 与 `Writer`。 |

- `CreateUserDefinedIO` 在持有内部互斥锁期间调用 `read_func`、`write_func` 与 `resize_func`；回调内部不得重入返回的 `Reader` 或 `Writer`（包括 `Reader::Size()`），且遇到存储错误时必须抛出异常。
- 将返回的读写对注册进 [`UserDefinedIOSet`](serialization.md#userdefinedioset) 后即可传给 `CreateIndex`，详见[自定义 IO](../tuning/runtime_integration.md#自定义-io) 与 `examples/cpp/200_user_defined_io.cpp`。

## Engine

声明于 `include/vsag/engine.h`。`Engine` 绑定调用方管理的 [`Resource`](resource.md#resource)（或 [`SearchResource`](resource.md#searchresource)），使通过该 `Engine` 创建的所有索引共享同一分配器、线程池及可选的查询执行资源。`Engine` 仅借用 `Resource*` 指针而不负责析构，调用方需在 `Engine` 存活期间保持 `Resource` 有效。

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

    engine.Shutdown();  // 释放 engine 持有的引用；若外部仍持有资源引用会输出告警
}
```

### 构造与生命周期

| 成员 | 签名 | 说明 |
| --- | --- | --- |
| 构造函数 | `explicit Engine(Resource* resource)` | 绑定外部持有的 `Resource`（传 `nullptr` 时内部创建默认资源）。 |
| `Shutdown` | `void Shutdown()` | 释放 `Engine` 持有的资源引用；若外部仍保留对该资源的引用则记录告警日志。 |

### `CreateIndex`

```cpp
[[nodiscard]] tl::expected<std::shared_ptr<Index>, Error>
CreateIndex(const std::string& name, const std::string& parameters);

[[nodiscard]] tl::expected<std::shared_ptr<Index>, Error>
CreateIndex(const std::string& name,
            const std::string& parameters,
            const UserDefinedIOSet& user_defined_ios);
```

参数与返回契约同 [`Factory::CreateIndex`](#createindex)，区别在于新创建的索引会绑定 `Engine` 关联的共享 `Resource`（分配器、线程池及可选的 `SearchResource` 查询工作池），而非单次调用的独立分配器指针。

### 静态资源辅助方法

| 成员 | 签名 | 说明 |
| --- | --- | --- |
| `CreateDefaultAllocator` | `static std::shared_ptr<Allocator> CreateDefaultAllocator()` | 创建 VSAG 默认分配器；失败时返回空 `std::shared_ptr`，使用前需判空。 |
| `CreateThreadPool` | `static tl::expected<std::shared_ptr<ThreadPool>, Error> CreateThreadPool(uint32_t num_threads)` | 创建含 `num_threads` 个工作线程的线程池；线程数非法时返回 `Error`。 |

`Resource`、`SearchResource`、`Allocator` 与 `ThreadPool` 的详细配合方式见[资源管理](resource.md)，可运行示例见 `examples/cpp/201_custom_allocator.cpp` 与 `examples/cpp/203_custom_thread_pool.cpp`。

## 参见

- [Index](index_class.md) —— `vsag::Index` 的构建、搜索、持久化与诊断接口。
- [资源管理](resource.md) —— `Allocator`、`ThreadPool`、`Resource` 与 `SearchResource`。
- [序列化类型](serialization.md) —— `Reader`、`ReaderSet`、`Writer` 与 `UserDefinedIOSet`。
- [索引参数](../resources/index_parameters.md) —— `CreateIndex` 接受的 JSON 配置项说明。
