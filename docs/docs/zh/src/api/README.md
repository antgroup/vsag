<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

<a id="api-参考"></a>

# C++ API 参考

本章记录安装在 `include/vsag/` 下的 VSAG 公开 C++17 API，按职责分组介绍应用程序直接调用的类、结构体、枚举与自由函数，并结合公开头文件说明缓冲区所有权、生命周期与调用契约。

| 项目 | 说明 |
| --- | --- |
| 统一入口头文件 | `#include <vsag/vsag.h>`（`include/vsag/vsag.h`） |
| 命名空间与标准 | `vsag` 命名空间，要求 C++17 及以上 |
| 相关文档 | [5 分钟快速上手](../guide/quickstart.md)、[核心概念](../guide/core_concepts.md)、[索引](../indexes/)、[索引参数](../resources/index_parameters.md) |

> 如需查阅索引构建与搜索的 JSON 配置项（`index_param`、量化器与运行期参数），请参见[索引](../indexes/)、[量化](../quantization/)与[索引参数](../resources/index_parameters.md)。其他语言绑定请参见 [Python（`pyvsag`）](../guide/pyvsag.md)、[C API](../guide/c_api.md) 与 [Node.js / TypeScript（vsag）](typescript.md)。

## 头文件与命名空间

包含单个总入口头文件 `<vsag/vsag.h>` 即可引入全部公开 C++ 接口，所有公开符号均位于 `vsag` 命名空间下：

```cpp
#include <string>
#include <vsag/vsag.h>

int
main() {
    vsag::init();                       // 进程级一次性初始化
    std::string ver = vsag::version();  // 由 git 版本派生的版本字符串
    return ver.empty() ? 1 : 0;
}
```

| 自由函数 | 头文件 | 说明 |
| --- | --- | --- |
| `bool vsag::init()` | `include/vsag/vsag.h` | 初始化 VSAG 库。在调用其他 API 前执行一次，固定返回 `true`。 |
| `std::string vsag::version()` | `include/vsag/vsag.h` | 返回由构建时 git 版本号生成的版本字符串。 |

## 错误处理模型

绝大多数可能失败的接口均返回 `tl::expected<T, Error>`（声明于 `include/vsag/expected.hpp`），不通过异常传递常规错误。少数历史统计查询接口在当前索引未实现时仍会抛出 `std::runtime_error`，这些方法已在 [Index](index_class.md) 页面逐一标明。

```cpp
#include <iostream>
#include <memory>
#include <string>
#include <vsag/vsag.h>

void
create_example(const std::string& params) {
    auto result = vsag::Factory::CreateIndex("hgraph", params);
    if (not result.has_value()) {
        const vsag::Error& err = result.error();
        std::cerr << "create failed (" << static_cast<int>(err.type) << "): " << err.message
                  << '\n';
        return;
    }
    std::shared_ptr<vsag::Index> index = result.value();
    (void)index;
}
```

`Error` 包含机器可判定的错误码 `type` 与可读诊断文本 `message`：

```cpp
struct Error {
    ErrorType type;
    std::string message;
};
```

### `ErrorType`

声明于 `include/vsag/errors.h`，枚举值从 `1` 开始（`0` 为保留值）。

| 类别 | 取值 | 含义 |
| --- | --- | --- |
| 通用 | `UNKNOWN_ERROR` | 未归类的未知错误。 |
| 通用 | `INTERNAL_ERROR` | 算法内部错误或状态不变量异常。 |
| 通用 | `INVALID_ARGUMENT` | 参数取值非法，或指定的目标 ID 不存在。 |
| 行为 | `WRONG_STATUS` | 索引当前状态不允许执行该操作。 |
| 行为 | `BUILD_TWICE` | 索引已完成构建，不能重复调用 `Build`。 |
| 行为 | `INDEX_NOT_EMPTY` | 在非空索引实例上调用 `Deserialize` 或 `DeserializeStreaming`。 |
| 行为 | `UNSUPPORTED_INDEX` | 请求创建的索引类型名称不受支持。 |
| 行为 | `UNSUPPORTED_INDEX_OPERATION` | 当前索引类型未实现所调用的可选方法。 |
| 行为 | `DIMENSION_NOT_EQUAL` | 输入向量维度与索引维度不一致。 |
| 行为 | `INDEX_EMPTY` | 索引为空，无法执行搜索或序列化。 |
| 运行时 | `NO_ENOUGH_MEMORY` | 内存分配失败。 |
| 运行时 | `READ_ERROR` | 从二进制数据或 `Reader` 读取失败。 |
| 运行时 | `MISSING_FILE` | 反序列化期间缺少必需的外部索引文件。 |
| 运行时 | `INVALID_BINARY` | 序列化文件头、块布局或二进制内容损坏。 |

大多数 `Index` 虚函数的基类默认实现返回 `UNSUPPORTED_INDEX_OPERATION`，表示具体索引未提供该项可选能力。调用前可通过 [`Index::CheckFeature`](index_class.md#checkfeature) 提前探测能力支持情况。

## 头文件映射

| 公开头文件 | 核心符号 | 参考页面 |
| --- | --- | --- |
| `include/vsag/factory.h`、`include/vsag/engine.h`、`include/vsag/vsag.h` | `Factory`、`Engine`、`init`、`version` | [Factory 与 Engine](factory_engine.md) |
| `include/vsag/index.h` | `Index`、`IndexType`、`RemoveMode`、`MergeUnit`、`StreamingIndexMetadata` | [Index](index_class.md) |
| `include/vsag/dataset.h`、`include/vsag/search_metrics.h` | `Dataset`、`SparseVector`、`MultiVector`、`MultiVector16`、`SearchResultMetrics` | [Dataset](dataset.md) |
| `include/vsag/search_request.h`、`include/vsag/search_session.h`、`include/vsag/search_profile.h`、`include/vsag/filter.h`、`include/vsag/concurrent_filter.h`、`include/vsag/bitset.h`、`include/vsag/iterator_context.h`、`include/vsag/search_param.h` | `SearchRequest`、`SearchSession`、`SearchProfile`、`Filter`、`ConcurrentFilterProvider`、`Bitset`、`IteratorContext` | [搜索请求与过滤器](search.md) |
| `include/vsag/binaryset.h`、`include/vsag/readerset.h`、`include/vsag/load_parameters.h`、`include/vsag/serialize_writer.h`、`include/vsag/deserialize_reader.h` | `BinarySet`、`Binary`、`Reader`、`Writer`、`ReaderSet`、`UserDefinedIOSet`、`LoadParameters`、`SerializeWriter`、`DeserializeReader` | [序列化类型](serialization.md) |
| `include/vsag/resource.h`、`include/vsag/search_resource.h`、`include/vsag/allocator.h`、`include/vsag/thread_pool.h`、`include/vsag/options.h`、`include/vsag/logger.h` | `Resource`、`SearchResource`、`Allocator`、`AllocatorWrapper`、`ThreadPool`、`Options`、`Logger` | [资源管理](resource.md) |
| `include/vsag/attribute.h`、`include/vsag/index_features.h`、`include/vsag/index_detail_info.h`、`include/vsag/utils.h`、`include/vsag/constants.h` | `Attribute`、`AttributeSet`、`IndexFeature`、`IndexDetailInfo`、`RPTPartitionParams` | [辅助类型](types.md) |

## 本章内容

- [Factory 与 Engine](factory_engine.md) —— 创建索引、本地文件或回调 `Reader` 及自定义 IO 句柄，或通过 `Engine` 共享资源。
- [Index](index_class.md) —— 构建、训练、搜索、增量更新、合并、序列化、流式加载与状态自省。
- [Dataset](dataset.md) —— 组装稠密、稀疏与多向量输入，读取检索结果与单次查询距离统计。
- [搜索请求与过滤器](search.md) —— 配置 `SearchRequest`、`SearchSession`、`Filter`、`Bitset` 与自定义打分回调。
- [序列化类型](serialization.md) —— 使用 `LoadParameters`、`BinarySet`、`ReaderSet`、`UserDefinedIOSet` 与分块读写接口。
- [资源管理](resource.md) —— 定制 `Allocator`、`ThreadPool`、`Resource`、`SearchResource`、`Options` 与 `Logger`。
- [辅助类型](types.md) —— 使用 `AttributeSet`、`IndexFeature`、`IndexDetailInfo`、`utils.h` 工具函数与 `constants.h` 字符串常量。
