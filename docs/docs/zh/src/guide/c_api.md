# C API

VSAG 在 `include/vsag/vsag_c_api.h` 中导出 C ABI。它封装了与 C++ API 相同的索引实现，是各语言
绑定（`pyvsag` 即基于它构建）的基础，也适合需要不透明句柄和纯 C 函数的应用。该头文件可同时被 C
和 C++ 包含。

`libvsag_c`（共享库，需 `ENABLE_PYBINDS=ON` 构建）只导出 `vsag_*` 符号。C API 通过
`VSAG_C_API_VERSION` 标识版本，当前为 `4`；绑定在加载库时应将其与 `vsag_c_api_version()`
比较。版本 2 新增了下文描述的索引检查、分析与文件加载函数；版本 1 中没有这些函数。版本 3 新增了
带回失败 ID 的构建/写入入口、用于上报序列化/反序列化文件 I/O 失败的 `VSAG_FILE_IO_PREFIX`
消息前缀，并明确了 `vsag_index_knn_search` 的 k/空索引契约。版本 4 新增了用于二进制向量的
`vsag_dataset_set_binary_vectors` 与 `vsag_index_get_dim`。

面向 Linux x86_64 的独立 C 产物包（`vsag-c-<version>-linux-x86_64.tar.gz`）包含 C 头文件、
`libvsag_c.so` 及其运行时依赖说明，纯 C 程序无需 C++ 工具链即可使用 VSAG。参见
[独立 C 产物包](../development/building.md#独立-c-产物包)。

## 约定

- **不透明句柄：** `vsag_index_t`、`vsag_dataset_t`、`vsag_filter_t`、`vsag_search_result_t` 和
  `vsag_error_t` 都是不透明类型，每种恰有一个 `_destroy` 函数，销毁 `NULL` 不做任何事。
- **错误：** 所有可能失败的函数返回 `vsag_error_t*`：成功为 `NULL`，否则返回错误对象，调用方用
  `vsag_error_code` 和 `vsag_error_message` 读取，并用 `vsag_error_destroy` 释放。异常不会越过
  边界，也不保存线程局部的错误状态。
- **借用缓冲区：** 向量、id 和过滤器数据不会被库复制或释放。传给某次调用的缓冲区只需在该调用期间
  有效；挂到 dataset 或 bitmap 过滤器上的缓冲区需在该句柄使用期间保持有效。
- **返回的指针：** 从句柄读取的指针在该句柄销毁前有效。
- **返回的字符串：** 写入 `char**` 输出参数的字符串由调用方持有，用 `vsag_string_destroy`
  释放；调用失败时为 `NULL`。
- **类型：** 签名中只使用定宽整数；标志位为 `int32_t`（0 表示假）。
- **参数：** 索引参数和搜索参数与 C++ API 一样是 JSON 字符串。
- **线程：** 索引可被并发搜索。dataset、过滤器和搜索结果可并发读取，但在其他线程使用时不得修改
  或销毁。

## 生命周期

```c
#include <vsag/vsag_c_api.h>

const char* params =
    "{\"dtype\":\"float32\",\"metric_type\":\"l2\",\"dim\":128,"
    "\"index_param\":{\"base_quantization_type\":\"fp32\","
    "\"max_degree\":32,\"ef_construction\":200}}";

vsag_index_t* index = NULL;
vsag_error_t* error = vsag_index_create("hgraph", params, &index);
if (error != NULL) {
    /* vsag_error_code(error)、vsag_error_message(error) */
    vsag_error_destroy(error);
    return;
}

vsag_dataset_t* base = NULL;
vsag_dataset_create(&base);
vsag_dataset_set_num_elements(base, count);
vsag_dataset_set_dim(base, 128);
vsag_dataset_set_ids(base, ids);
vsag_dataset_set_float32_vectors(base, vectors);
error = vsag_index_build(index, base);
vsag_dataset_destroy(base);

vsag_index_destroy(index);
```

## Dataset

dataset 是对调用方内存的视图，既可描述底库数据，也可描述查询。先设置元素个数，再用下列形式之一
设置向量：

- `vsag_dataset_set_float32_vectors`、`vsag_dataset_set_float16_vectors`（bfloat16 也使用它，
  传入原始 `uint16` 位）和 `vsag_dataset_set_int8_vectors`，并配合 `vsag_dataset_set_dim`。
- `vsag_dataset_set_binary_vectors`：`dtype: "binary"` 索引的按位打包向量，`vsag_dataset_set_dim`
  给出 bit 数，每个向量占 `ceil(dim / 8)` 字节（见[二进制向量](binary_vectors.md)）。
- `vsag_dataset_set_sparse_vectors`：CSR 行，第 `i` 行拥有
  `indices[index_pointers[i] .. index_pointers[i + 1])` 及对应的值。

构建和添加需要 `vsag_dataset_set_ids`。稠密与稀疏数据使用相同的 `vsag_index_build`、
`vsag_index_add` 和 `vsag_index_knn_search`。

## 搜索

`vsag_index_knn_search` 和 `vsag_index_range_search` 接收只含一条查询的 dataset，返回
`vsag_search_result_t`。用 `vsag_search_result_count`、`vsag_search_result_ids`、
`vsag_search_result_distances` 和 `vsag_search_result_statistics`（JSON 字符串）读取，再用
`vsag_search_result_destroy` 释放，指针可零拷贝包装。`vsag_index_range_search` 的 `limit` 限制
结果数量，`-1` 表示不限。

对于稠密 float32 查询，`vsag_index_knn_search_float32` 是低开销路径：一次调用、无需句柄，输出
缓冲区 `out_ids`/`out_distances` 由调用方分配，大小为 `num_queries * k`。

## 过滤器

过滤器是纯数据，因此每个候选点都不会跨越语言边界：

- `vsag_filter_create_id_list`：保留（`VSAG_FILTER_ALLOW`）或排除（`VSAG_FILTER_DENY`）一组 id。
- `vsag_filter_create_bitmap`：当调用方持有的 bitmap 第 `i` 位为 1 时保留 id `i`。
- `vsag_filter_create_id_range`：保留闭区间内的 id。

将过滤器（或 `NULL`）传给搜索函数。面向宿主的逐候选点回调另有提供（见“回调过滤器”），但 `pyvsag` 不暴露它：
每个候选点都会产生一次 GIL 获取。

## 日志

`vsag_set_log_level` 设置最低日志级别（`VSAG_LOG_*`）。宿主可通过
`vsag_set_logger(log_fn, user_data)` 将库的日志转发到自己的日志系统，传入 `NULL` 则恢复内置
日志器。回调可能在任意线程并发调用（包括库创建的线程），因此必须线程安全，不得抛出异常或展开
到库内，返回后不得保留消息指针。`user_data` 需在日志器被替换前保持有效。第一次传入非 `NULL` 回调时会安装转发日志器，应在其他线程
开始打日志之前完成；之后的调用只替换回调，在其他线程打日志时也是安全的。

## API 分组

- **创建与销毁：** `vsag_index_create`、`vsag_index_destroy`。
- **写入：** `vsag_index_build`、`vsag_index_train`、`vsag_index_add`。
- **修改：** `vsag_index_remove`、`vsag_index_update_ids`、`vsag_index_update_vector`。
- **搜索：** `vsag_index_knn_search`、`vsag_index_range_search`、`vsag_index_knn_search_float32`。
- **读取：** `vsag_index_calc_distances_by_ids`、`vsag_index_get_vectors_by_ids`、
  `vsag_index_get_num_elements`、`vsag_index_get_dim`、`vsag_index_get_memory_usage`、
  `vsag_index_check_id_exist` 和 `vsag_index_get_min_max_id`。`vsag_index_get_dim` 返回所存向量的
  维度（二进制索引按 bit 计）；反序列化会恢复保存时的维度，它可能与创建索引时给定的维度不同。
- **复制与复用：** `vsag_index_clone`、`vsag_index_export_model`。
- **持久化：** `vsag_index_serialize_file`、`vsag_index_deserialize_file`；对于把索引字节放在自有
  存储中的宿主，还有 `vsag_index_serialize_writer` 和 `vsag_index_deserialize_reader`。
- **检查与分析：** `vsag_index_get_stats`、`vsag_index_analyze_by_search`、
  `vsag_index_check_feature`、`vsag_inspect_index_file`、`vsag_index_load_file`。

是否支持仍取决于所选索引，不支持的操作返回 `VSAG_UNSUPPORTED_INDEX_OPERATION`。请检查返回的
错误码是否为 `VSAG_READ_ERROR`、`VSAG_MISSING_FILE` 等非成功值，不要假定文件操作一定完成。

## 检查、分析与加载

这些函数无需 C++ API 即可描述并重新打开索引。

`vsag_index_get_stats(index, &json)` 渲染与 `Index::GetStats()` 相同的文档：一个 JSON 对象，
描述已加载到内存中的索引的运行时统计信息。不支持静态分析的索引返回
`VSAG_UNSUPPORTED_INDEX_OPERATION`。

`vsag_index_analyze_by_search(index, query, k, parameters, filter, &json)` 用一组查询（可含
多条）搜索索引，每条查询最多保留 `k` 个近邻，并返回描述搜索行为的 JSON 报告：平均距离、有
ground truth 时的召回率、耗时，以及 `_analysis` 元数据块。`parameters` 是搜索参数，`k` 须在
1 到 4294967295 之间。`filter` 为保留参数，必须传 `NULL`：分析目前不应用过滤条件，传入非
`NULL` 的 filter 返回 `VSAG_UNSUPPORTED_INDEX_OPERATION`。`query` 为 `NULL` 或 `k` 不在
[1, 4294967295] 范围内时返回 `VSAG_INVALID_ARGUMENT`。

`vsag_inspect_index_file(file_path, &json)` 读取序列化索引文件的 footer，返回 JSON 描述——
`index_name`、`build_params`、`dim`、`data_type`、`metric_type`、`extra_info_size`、
`has_footer`、`metadata_complete` 等——而无需重建索引。文件不存在返回 `VSAG_MISSING_FILE`，
没有可用 footer 的文件返回 `VSAG_INVALID_BINARY`。返回的 `build_params` 用于描述文件，可能是
内部的 `index_param` 形式，因此不能作为 `vsag_index_create` 或 `vsag_index_load_file` 的构建参数；
重新打开这类文件时传 `NULL` 构建参数即可。

`vsag_index_load_file(file_path, build_parameter, &index)` 加载文件中存储的 HGraph 索引，返回的
句柄与 `vsag_index_create` 创建的句柄用法完全相同。索引类型不是 HGraph 的文件返回
`VSAG_UNSUPPORTED_INDEX_OPERATION`，错误信息中会指明文件中记录的索引类型。`build_parameter`
可为 `NULL`：此时索引按文件 footer 中记录的参数重建。传入 `build_parameter` 时优先生效。对于带 footer 的文件，索引类型来自
footer，因此传入与 `vsag_index_create` 相同的参数即可；对于没有 footer 的文件，参数必须自行
指明索引类型（例如带 `"type"` 字段）。对于未记录足够元数据、无法自行重建的文件（例如 footer
尚未保存构建参数时写出的旧文件），必须传入构建参数。与 `vsag_index_create` 一样，加载出的索引使用进程默认的分配器和线程池。出错时
`*out_index` 为 `NULL`。

三个 JSON 结果都是由库 `malloc` 分配、由调用方持有的字符串。用 `vsag_string_destroy` 释放
（它也接受 `NULL`），并按需一直保留；它们不依赖索引或文件。

```c
char* info = NULL;
vsag_error_t* error = vsag_inspect_index_file("my.index", &info);
if (error != NULL) {
    vsag_error_destroy(error);   /* info 为 NULL */
} else {
    /* 使用 info */
    vsag_string_destroy(info);
}
```

### 特性名称

`vsag_index_check_feature(index, name, &supported)` 报告索引是否支持某个特性：
`*out_supported` 为 `1` 或 `0`。名称是稳定的字符串——即 `include/vsag/index_features.h`
中的 C++ 枚举去掉 `SUPPORT_` 前缀并转为小写——因此绑定不依赖数值枚举值。未知名称返回
`VSAG_INVALID_ARGUMENT`。

| 名称 | 特性 |
| --- | --- |
| `need_train` | 使用前需要训练 |
| `build` | 从数据集构建 |
| `add_after_build` | 构建后继续添加向量 |
| `add_from_empty` | 向空索引添加向量 |
| `knn_search` | k 近邻搜索 |
| `knn_search_with_id_filter` | 带 id 过滤的 knn 搜索 |
| `range_search` | 范围搜索 |
| `range_search_with_id_filter` | 带 id 过滤的范围搜索 |
| `knn_iterator_filter_search` | 基于迭代器的过滤搜索 |
| `delete_by_id` | 按 id 删除向量 |
| `batch_search` | 批量搜索 |
| `metric_type_l2` | L2 距离度量 |
| `metric_type_inner_product` | 内积距离度量 |
| `metric_type_cosine` | 余弦距离度量 |
| `serialize_file` | 序列化到文件 |
| `serialize_binary_set` | 序列化到 binary set |
| `serialize_write_func` | 通过写回调序列化 |
| `deserialize_file` | 从文件反序列化 |
| `deserialize_binary_set` | 从 binary set 反序列化 |
| `deserialize_reader_set` | 从 reader set 反序列化 |
| `reset` | 重置索引 |
| `feedback` | 反馈 |
| `cal_distance_by_id` | 按 id 计算距离 |
| `train_with_multi_thread` | 多线程训练 |
| `build_with_multi_thread` | 多线程构建 |
| `batch_add_with_multi_thread` | 多线程批量添加 |
| `search_one_with_multi_thread` | 多线程单条搜索 |
| `batch_search_with_multi_thread` | 多线程批量搜索 |
| `add_concurrent` | 并发添加 |
| `update_id_concurrent` | 并发更新 id |
| `update_vector_concurrent` | 并发更新向量 |
| `update_extra_info_concurrent` | 并发更新 extra info |
| `search_concurrent` | 并发搜索 |
| `delete_concurrent` | 并发删除 |
| `add_search_concurrent` | 并发添加与搜索 |
| `add_delete_concurrent` | 并发添加与删除 |
| `search_delete_concurrent` | 并发搜索与删除 |
| `add_search_delete_concurrent` | 并发添加、搜索与删除 |
| `estimate_memory` | 按数据量估算内存 |
| `get_memory_usage` | 报告内存占用 |
| `check_id_exist` | 检查 id 是否存在 |
| `merge_index` | 合并同类型索引 |
| `get_extra_info_by_id` | 按 id 读取 extra info |
| `get_raw_vector_by_ids` | 按 id 读取原始向量 |
| `get_data_by_ids` | 按 id 读取数据 |
| `export_ids` | 导出 id |
| `knn_search_with_ex_filter` | 带 extra info 过滤的 knn 搜索 |
| `clone` | 克隆索引 |
| `export_model` | 导出模型 |
| `tune` | 调优索引 |
| `batch_calc_distance_by_id` | 按 id 批量计算距离 |
| `continue_search_session` | 续搜会话 |
| `get_stats` | 通过 `vsag_index_get_stats` 进行静态分析 |
| `analyze_index_by_search` | 通过 `vsag_index_analyze_by_search` 进行查询分析 |
| `metric_type_hamming` | 按位打包的二进制向量使用的 Hamming 距离度量 |

```c
int32_t supported = 0;
if (vsag_index_check_feature(index, "get_stats", &supported) == NULL && supported == 1) {
    char* stats = NULL;
    if (vsag_index_get_stats(index, &stats) == NULL) {
        /* 使用 stats */
        vsag_string_destroy(stats);
    }
}
```

## 宿主存储回调

`vsag_index_serialize_writer(index, write_fn, user_data)` 把序列化后的字节交给
`write_fn(user_data, offset, size, data)`。`vsag_index_deserialize_reader(index, read_fn,
size_fn, user_data)` 通过 `read_fn(user_data, offset, size, dest)` 和 `size_fn(user_data)` 读回；
两个回调都必须提供，因为反序列化会定位到输入的末尾。回调成功返回 `0`，其他值表示失败，此时调用
会返回错误：写回调失败返回 `VSAG_INTERNAL_ERROR`（目前没有专门的写错误码），读回调失败返回
`VSAG_READ_ERROR`。回调在调用线程上同步执行，不得抛出异常或展开到库内，也不得保留收到的指针。
`user_data` 只需在该调用期间保持有效。

## 宿主 allocator 与线程池

engine 创建的索引会使用宿主提供的内存和线程：

```c
vsag_engine_options_t* options = NULL;
vsag_engine_options_create(&options);
vsag_engine_options_set_allocator(options, "host", allocate, deallocate, reallocate, host);
vsag_engine_options_set_thread_pool(options, submit, host);

vsag_engine_t* engine = NULL;
vsag_engine_create(options, &engine);   /* options 可为 NULL，使用默认实现 */
vsag_engine_options_destroy(options);   /* engine 已复制所需内容 */

vsag_index_t* index = NULL;
vsag_engine_create_index(engine, "hgraph", params, &index);
vsag_engine_destroy(engine);            /* 索引会让这些资源继续存活 */
```

allocator 回调对应 `malloc`、`free` 和 `realloc`；对非零大小返回 `NULL` 时，调用方会收到
`VSAG_NO_ENOUGH_MEMORY`。`submit(user_data, task, task_data)` 必须在
任意线程上恰好执行一次 `task(task_data)` 并返回 `0`；返回非零表示拒绝，此时库会在调用线程上
执行该任务。线程池由宿主持有，库不会调整其大小。这些回调都可能在任意线程并发调用，不得抛出
异常或展开到库内，且 `user_data` 需在 engine 及其创建的所有索引销毁之前保持有效。

## 回调过滤器

`vsag_filter_create_callback(filter_fn, user_data, &filter)` 是数据型过滤器之外、面向宿主的选择：
`filter_fn(user_data, id)` 返回非零表示保留该 id。搜索考察的每个候选点都会调用它，且可能并发，
因此必须线程安全、足够轻量，并且不得回调 VSAG。只要事先知道有效 id，就优先使用数据型过滤器。

## 参考

`include/vsag/vsag_c_api.h` 是签名和错误码的完整源码参考。搜索参数使用对应
[索引页面](../indexes/)中记录的 JSON 对象。
