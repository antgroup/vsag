<!-- vsag-doc
tier: 2
category: api
status: specialized
languages: c
-->

# C API

VSAG 在 `include/vsag/vsag_c_api.h` 中导出版本化的纯 C ABI，由共享库 `libvsag_c` 提供运行时符号。该接口封装了与 [C++ API](../api/) 相同的底层索引实现，既可供纯 C 应用程序直接调用，也作为多语言 FFI 绑定（如 [Python（`pyvsag`）](pyvsag.md)、Go、Rust、Java）的基础层。

| 项目 | 说明 |
| --- | --- |
| 头文件与动态库 | `#include <vsag/vsag_c_api.h>`，动态库 `libvsag_c`（需开启 `ENABLE_PYBINDS=ON`） |
| 层级 / 状态 | Tier 2 — 面向纯 C 集成与跨语言 FFI 的专用接口 |
| ABI 版本号 | `VSAG_C_API_VERSION`（当前为 `3`），加载动态库时应校验 `vsag_c_api_version()` |
| 语言标准 | C11+（仅使用 `<stdint.h>` 定宽整数；同时兼容 C++17+） |
| 预编译归档包 | Linux `x86_64` `vsag-c-vX.Y.Z-linux-x86_64.tar.gz`（glibc 2.28+，仅依赖 `libgomp.so.1`） |
| 相关文档 | [安装](installation.md)、[C++ API 参考](../api/)、[在线调优与索引诊断](../tuning/diagnostics.md) |

## ABI 约定与错误处理

`libvsag_c` 仅导出 `vsag_*` 符号。动态加载共享库时，请先校验 `vsag_c_api_version() == VSAG_C_API_VERSION`：

- **不透明句柄：** `vsag_index_t`、`vsag_dataset_t`、`vsag_filter_t`、`vsag_search_result_t`、`vsag_id_list_t`、`vsag_engine_options_t`、`vsag_engine_t`、`vsag_agent_t` 与 `vsag_error_t` 均为不透明指针，各自对应唯一的 `*_destroy` 函数；向销毁函数传入 `NULL` 安全无副作用。
- **显式错误返回：** 所有可能失败的函数均返回 `vsag_error_t*`（成功返回 `NULL`）。出错时通过 `vsag_error_code(err)` 与 `vsag_error_message(err)` 读取错误码和消息，并调用 `vsag_error_destroy(err)` 释放；C++ 异常绝不跨越 ABI 边界，也不依赖线程局部错误状态。
- **文件 I/O 错误前缀契约：** `vsag_index_serialize_file` 与 `vsag_index_deserialize_file` 遇到文件打开或流读写失败时，错误消息固定以 `VSAG_FILE_IO_PREFIX`（`"file I/O: "`）开头，便于上层绑定区分操作系统 I/O 错误与索引格式错误。
- **借用输入缓冲区：** 数据集与过滤器接口借用调用方传入的向量、ID 与位图内存。绑定到 `vsag_dataset_t` 或位图 `vsag_filter_t` 的缓冲区必须在该句柄存活期间保持有效。
- **返回的指针与字符串：** 从句柄读取的只读指针（如 `vsag_search_result_ids`、`vsag_id_list_data`）在所属句柄销毁前有效。通过 `char**` 输出参数返回的 JSON 字符串归调用方所有，必须用 `vsag_string_destroy(str)` 释放（调用失败时输出为 `NULL`）。
- **并发安全性：** 同一个 `vsag_index_t` 支持多线程并发检索；`vsag_dataset_t`、`vsag_filter_t` 与 `vsag_search_result_t` 可并发只读访问，但被其他线程使用时不得修改或销毁。

### 错误码参考

| 宏名称 | 数值 | 含义 |
| --- | --- | --- |
| `VSAG_SUCCESS` | `0` | 调用成功（`vsag_error_code(NULL)` 同样返回 `0`）。 |
| `VSAG_UNKNOWN_ERROR` | `-1` | 未分类的未知异常。 |
| `VSAG_INTERNAL_ERROR` | `-2` | 引擎内部错误，或宿主 `vsag_write_fn` 写回调返回非零失败。 |
| `VSAG_INVALID_ARGUMENT` | `-3` | 必填指针为空、JSON 参数不合法或参数取值越界。 |
| `VSAG_WRONG_STATUS` | `-4` | 索引当前状态不允许执行请求的操作。 |
| `VSAG_BUILD_TWICE` | `-5` | 对已构建完成的索引重复调用 `vsag_index_build`。 |
| `VSAG_INDEX_NOT_EMPTY` | `-6` | 目标操作要求索引为空。 |
| `VSAG_UNSUPPORTED_INDEX` | `-7` | 未知的索引工厂名称。 |
| `VSAG_UNSUPPORTED_INDEX_OPERATION` | `-8` | 当前索引类型不支持该操作。 |
| `VSAG_DIMENSION_NOT_EQUAL` | `-9` | 数据集或查询向量维度与索引维度不一致。 |
| `VSAG_INDEX_EMPTY` | `-10` | 空索引无法执行该操作。 |
| `VSAG_NO_ENOUGH_MEMORY` | `-11` | 内存分配失败（含宿主 `vsag_allocate_fn` 返回 `NULL`）。 |
| `VSAG_READ_ERROR` | `-12` | 流读取失败，或宿主 `vsag_read_fn` 读回调返回非零失败。 |
| `VSAG_MISSING_FILE` | `-13` | 指定的文件路径不存在。 |
| `VSAG_INVALID_BINARY` | `-14` | 二进制快照损坏或缺少序列化 footer 元信息。 |
| `VSAG_AGENT_WRITE_CONFLICT` | `-15` | 其他写入方已更新日志或清单，请刷新后再重试。 |
| `VSAG_AGENT_TIMEOUT` | `-16` | 等待超时，后台任务仍在执行。 |
| `VSAG_AGENT_CALLBACK_ERROR` | `-17` | 宿主回调失败或返回无效响应。 |

## 最小可运行示例

编译源码时开启 `-DENABLE_PYBINDS=ON`（或从[安装](installation.md)下载 Linux `x86_64` 独立 C 归档包），链接 `-lvsag_c`：

```c
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <vsag/vsag_c_api.h>

static int
check_vsag(vsag_error_t* err, const char* step) {
    if (err == NULL) {
        return 0;
    }
    fprintf(stderr, "%s failed (%d): %s\n",
            step, vsag_error_code(err), vsag_error_message(err));
    vsag_error_destroy(err);
    return -1;
}

int
run_hgraph_demo(const float* vectors, const int64_t* ids, int64_t count, const float* query) {
    const char* build_params =
        "{\"dtype\":\"float32\",\"metric_type\":\"l2\",\"dim\":128,"
        "\"index_param\":{\"base_quantization_type\":\"sq8\","
        "\"precise_quantization_type\":\"fp32\",\"use_reorder\":true,"
        "\"max_degree\":32,\"ef_construction\":200}}";

    vsag_index_t* index = NULL;
    if (check_vsag(vsag_index_create("hgraph", build_params, &index), "create") != 0) {
        return -1;
    }

    vsag_dataset_t* base = NULL;
    vsag_id_list_t* failed = NULL;
    vsag_error_t* err = vsag_dataset_create(&base);
    if (err == NULL) err = vsag_dataset_set_num_elements(base, count);
    if (err == NULL) err = vsag_dataset_set_dim(base, 128);
    if (err == NULL) err = vsag_dataset_set_ids(base, ids);
    if (err == NULL) err = vsag_dataset_set_float32_vectors(base, vectors);
    if (err == NULL) err = vsag_index_build_with_failed_ids(index, base, &failed);
    vsag_dataset_destroy(base);
    if (check_vsag(err, "build") != 0) {
        vsag_index_destroy(index);
        return -1;
    }
    printf("failed IDs: %" PRIu64 "\n", vsag_id_list_count(failed));
    vsag_id_list_destroy(failed);

    int64_t out_ids[10];
    float out_dists[10];
    int64_t out_count = 0;
    err = vsag_index_knn_search_float32(
        index, query, 1, 128, 10, "{\"hgraph\":{\"ef_search\":100}}",
        NULL, out_ids, out_dists, &out_count);
    if (check_vsag(err, "knn_search_float32") != 0) {
        vsag_index_destroy(index);
        return -1;
    }
    for (int64_t i = 0; i < out_count; ++i) {
        printf("hit[%" PRId64 "] id=%" PRId64 " dist=%.4f\n", i, out_ids[i], out_dists[i]);
    }

    vsag_index_destroy(index);
    return 0;
}
```

## Dataset 数据集视图

`vsag_dataset_t` 是指向调用方内存的零拷贝视图，同时用于底库写入和查询输入。先调用 `vsag_dataset_set_num_elements` 设置条数，写入操作再调用 `vsag_dataset_set_ids`，最后挂载对应模态的向量指针：

| 函数 | 参数摘要 | 说明 |
| --- | --- | --- |
| `vsag_dataset_create` / `vsag_dataset_destroy` | `(vsag_dataset_t** out)` / `(vsag_dataset_t* ds)` | 创建和销毁轻量视图句柄，不释放调用方缓冲区。 |
| `vsag_dataset_set_num_elements` | `(vsag_dataset_t* ds, int64_t num_elements)` | 向量条数（单条查询检索时设为 `1`）。 |
| `vsag_dataset_set_dim` | `(vsag_dataset_t* ds, int64_t dim)` | 稠密向量维度；稀疏 CSR 数据集可省略。 |
| `vsag_dataset_set_ids` | `(vsag_dataset_t* ds, const int64_t* ids)` | 借用 `num_elements` 个 64 位整数 ID（`build` 与 `add` 必填）。 |
| `vsag_dataset_set_float32_vectors` | `(vsag_dataset_t* ds, const float* vectors)` | 行优先连续 `num_elements * dim` 个 `float`（对应 `dtype: "float32"`）。 |
| `vsag_dataset_set_float16_vectors` | `(vsag_dataset_t* ds, const uint16_t* vectors)` | 原始 16 位元素缓冲区，用于 `dtype: "float16"` 或 `"bfloat16"` 索引。 |
| `vsag_dataset_set_int8_vectors` | `(vsag_dataset_t* ds, const int8_t* vectors)` | 行优先连续 `num_elements * dim` 个 `int8_t`（对应 `dtype: "int8"`）。 |
| `vsag_dataset_set_sparse_vectors` | `(vsag_dataset_t* ds, const uint32_t* ptrs, const uint32_t* idx, const float* vals)` | CSR 稀疏向量：`ptrs` 含 `num_elements + 1` 个偏移量且首元素为 `0`。 |

## 索引生命周期与变更操作

| 函数 | 用途 |
| --- | --- |
| `vsag_index_create(name, param, &index)` | 使用进程默认分配器与线程池创建索引。 |
| `vsag_index_destroy(index)` | 销毁索引句柄（传入 `NULL` 无操作）。 |
| `vsag_index_build(index, base)` | 使用 `base` 构建索引（忽略被拒绝的 ID 明细）。 |
| `vsag_index_build_with_failed_ids(index, base, &failed)` | 构建索引并通过 `vsag_id_list_t*` 返回未能插入的 ID 列表。 |
| `vsag_index_train(index, data)` | 在分批调用 `vsag_index_add` 前预先训练量化器或聚类参数。 |
| `vsag_index_add(index, base, &failed_count)` | 增量写入向量；`failed_count`（可为 `NULL`）接收失败条数。 |
| `vsag_index_add_with_failed_ids(index, base, &failed)` | 增量写入向量并通过 `vsag_id_list_t*` 返回失败 ID 列表。 |
| `vsag_id_list_count` / `vsag_id_list_data` / `vsag_id_list_destroy` | 读取失败 ID 数量与 `const int64_t*` 数组（空列表为 `NULL`），并释放句柄。 |
| `vsag_index_remove(index, ids, count, &removed)` | 删除 `count` 个 ID，向 `removed` 写入实际删除条数。 |
| `vsag_index_update_ids(index, old_ids, new_ids, count)` | 批量重命名 `count` 个已有 ID，遇到首个失败即停止。 |
| `vsag_index_update_vector(index, id, vector, force)` | 用单元素 `vector` 替换指定 `id` 的向量（`force` 取 `0` 或 `1`）。 |
| `vsag_index_clone(index, &out)` / `vsag_index_export_model(index, &out)` | 完整克隆索引，或导出共享已训练参数的空白模型句柄。 |

## 检索、过滤与数据读取

### 检索与结果句柄

| 函数 | 用途 |
| --- | --- |
| `vsag_index_knn_search(index, query, k, params, filter, &res)` | 单查询 k 近邻检索（非空索引要求 `k > 0`，空索引支持 `k == 0`）；`filter` 可传 `NULL`。 |
| `vsag_index_range_search(index, query, radius, limit, params, filter, &res)` | 单查询范围检索，返回距离在 `radius` 内的近邻（`limit == -1` 表示不限制返回条数）。 |
| `vsag_index_knn_search_float32(index, queries, nq, dim, k, params, filter, out_ids, out_dists, out_counts)` | 稠密 `float32` 零分配快速检索通道，将 `nq` 条查询结果直接写入 `nq * k` 调用方数组。 |
| `vsag_search_result_count` / `ids` / `distances` / `statistics` / `destroy` | 读取命中数量、`int64_t*` ID、`float*` 距离及统计信息 JSON，随后销毁结果句柄。 |
| `vsag_index_calc_distances_by_ids(index, query, ids, count, out_dists)` | 计算单条 `query` 到 `count` 个候选 ID 的距离并写入 `out_dists`（缺失 ID 为 `NaN`）。 |
| `vsag_index_get_vectors_by_ids(index, ids, count, out_vectors)` | 将 `count` 条存储的 `float32` 向量（共 `count * dim` 个 `float`）复制到 `out_vectors`。 |
| `vsag_index_get_num_elements` / `get_memory_usage` / `check_id_exist` / `get_min_max_id` | 读取元素总数、内存占用字节数、ID 存在性（`0`/`1`）或最小/最大有效 ID。 |

`vsag_index_knn_search_float32` 写入说明：普通 k-NN 检索时，`out_counts[i] <= k`，每行超出 `min(out_counts[i], k)` 的槽位保持不变。若启用了 IVF 分桶路由（`ivf.disable_bucket_scan` 配合 `ivf.scan_buckets_count`），`out_counts[i]` 表示路由出的分桶总数，但每行最多只拷出前 `k` 个元素；当 `scan_buckets_count > k` 时请相应调大 `k` 或改用 `vsag_index_knn_search`。

### 过滤器句柄

数据型过滤器直接在 C++ 层内完成判定，无需为每个候选点跨越 FFI 边界：

- `vsag_filter_create_id_list(ids, count, mode, &filter)` — 复制 `ids` 列表，按 `VSAG_FILTER_ALLOW`（白名单）或 `VSAG_FILTER_DENY`（黑名单）过滤。
- `vsag_filter_create_bitmap(bitmap, num_ids, &filter)` — 借用调用方 `bitmap`，当 `(bitmap[i / 8] >> (i % 8)) & 1` 非零时保留 `[0, num_ids)` 内的 ID `i`；`bitmap` 生命周期须长于 `filter`。
- `vsag_filter_create_id_range(min_id, max_id, &filter)` — 保留闭区间 `[min_id, max_id]` 内的 ID。
- `vsag_filter_create_callback(filter_fn, user_data, &filter)` — 对每个候选点调用 `filter_fn(user_data, id)`（返回非零保留）。检索可能多线程并发触发回调，因此 `filter_fn` 必须线程安全、轻量、不抛异常且不得重入调用 VSAG。

所有过滤器使用完毕后通过 `vsag_filter_destroy(filter)` 释放。

## 序列化与宿主自定义存储回调

- **本地文件持久化：** `vsag_index_serialize_file(index, file_path)` 与 `vsag_index_deserialize_file(index, file_path)` 读写标准 VSAG 单文件二进制流。
- **宿主自定义存储：** `vsag_index_serialize_writer(index, write_fn, user_data)` 将字节块同步推送给 `write_fn(user_data, offset, size, data)`；`vsag_index_deserialize_reader(index, read_fn, size_fn, user_data)` 通过 `read_fn(user_data, offset, size, dest)` 与 `size_fn(user_data)` 按偏移量读取。由于反序列化需要定位流末尾的 footer 元信息，`read_fn` 与 `size_fn` 缺一不可。回调返回 `0` 表示成功；返回非零会中止操作并分别上报 `VSAG_INTERNAL_ERROR`（写失败）或 `VSAG_READ_ERROR`（读失败）。

## OSS 共享 IVF 中心

分配容纳 `buckets_count * dim` 个 float 的缓冲区，调用 `vsag_oss_ivf_train_centroids`，
传入元素数和两个接收行数的指针。JSON 参数包括 `oss`（bucket、region、prefix 和可选的 endpoint）、
`dim`、`buckets_count`、`shards`（有序的相对键数组）、`format` 和全新的输出键 `key`。
各分片用 `oss`、`key`、`dim` 和 `buckets_count` 调用 `vsag_oss_ivf_load_centroids`。
将矩阵包装为 float32 数据集，用 `vsag_index_train` 导入 [IVF 预计算中心](../indexes/ivf.md)，再写入本地行。

## 个人 Agent 回调

[个人 Agent 记忆](../scenarios/person_agent.md) 使用以下 C ABI。从旧版 v3 动态库升级时，请同步更新头文件和动态库。

1. 使用阿里云 OSS 时调用 `vsag_agent_create_oss(options, callback, user_data, &agent)`。最简配置为 `{"oss":{"bucket":"my-private-bucket","region":"cn-hangzhou"}}`，可在 `oss` 内指定 `prefix` 和 `endpoint`。按 [OSS 指南](../scenarios/person_agent.md) 设置凭据环境变量。原生客户端负责签名和所有对象操作，回调仅接收 `embed` 和 `warning`。关闭 `embed` 时可传入空回调。如果宿主自行提供存储，使用 `vsag_agent_create` 和头文件中声明的对象回调。两种构造方式共用集合和日志参数。响应函数会同步复制传入的字节。回调可能在后台线程上执行，请勿在回调中再次调用同一个 Agent。
2. 调用 `vsag_agent_call(agent, request, vectors, rows, dim, &json)`。例如，`{"op":"add_batch","ids":["a","b"],"texts":["tea",null],"metadatas":["{}","{}"]}` 对应两行按行优先排列的 FP32 向量。缓冲区需保持有效直至调用返回。只有 `add_batch` 和 `search_vector` 需要向量缓冲区，其他操作传入 `NULL, 0, 0`。每条元数据和检索过滤条件 `where` 均使用 JSON 对象字符串。
3. 使用 `vsag_string_destroy` 释放成功返回的 JSON 结果。若回调失败，可在 `vsag_error_destroy` 前调用 `vsag_agent_callback_tag` 读取宿主提供的错误标识。回调和上下文需保持有效，直至 `vsag_agent_destroy(agent)` 等待后台任务完成并返回。

## 索引诊断、特性探测与文件直载

下列函数无需依赖 C++ 头文件即可检查序列化文件、加载快照并获取诊断报告。所有返回的 `char*` JSON 字符串均须调用 `vsag_string_destroy` 释放：

| 函数 | 行为说明 |
| --- | --- |
| `vsag_index_get_stats(index, &json)` | 输出与 `Index::GetStats()` 一致的静态图结构及健康度 JSON；不支持的索引返回 `VSAG_UNSUPPORTED_INDEX_OPERATION`。 |
| `vsag_index_analyze_by_search(index, query, k, params, filter, &json)` | 对查询集 `query` 执行质量分析（`1 <= k <= 4294967295`，`filter` 必须传 `NULL`），返回召回率、耗时及 `_analysis` JSON。 |
| `vsag_index_check_feature(index, feature_name, &supported)` | 检查索引是否支持小写特性名（`supported` 输出 `1` 或 `0`）；未知名称返回 `VSAG_INVALID_ARGUMENT`。 |
| `vsag_inspect_index_file(file_path, &json)` | 仅读取文件 footer 元信息（`index_name`、`dim`、`data_type`、`metric_type`、`has_footer` 等），不重建索引。 |
| `vsag_index_load_file(file_path, build_parameter, &index)` | 重新加载已保存的 `hgraph` 快照文件（footer 元信息完整时 `build_parameter` 可传 `NULL`）；其他索引类型返回 `VSAG_UNSUPPORTED_INDEX_OPERATION`。 |

```c
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <vsag/vsag_c_api.h>

int
inspect_and_diagnose(const char* path) {
    char* meta_json = NULL;
    vsag_error_t* err = vsag_inspect_index_file(path, &meta_json);
    if (err != NULL) {
        vsag_error_destroy(err);
        return -1;
    }
    printf("footer: %s\n", meta_json);
    vsag_string_destroy(meta_json);

    vsag_index_t* index = NULL;
    err = vsag_index_load_file(path, NULL, &index);
    if (err != NULL) {
        vsag_error_destroy(err);
        return -1;
    }

    int32_t supported = 0;
    if (vsag_index_check_feature(index, "get_stats", &supported) == NULL && supported == 1) {
        char* stats_json = NULL;
        if (vsag_index_get_stats(index, &stats_json) == NULL) {
            printf("stats: %s\n", stats_json);
            vsag_string_destroy(stats_json);
        }
    }
    vsag_index_destroy(index);
    return 0;
}
```

### `vsag_index_check_feature` 特性名称表

特性字符串对应 `include/vsag/index_features.h` 中的 `vsag::IndexFeature` 枚举（去掉 `SUPPORT_` 前缀并转为小写）：

| 类别 | 特性名称列表 |
| --- | --- |
| 构建与变更 | `need_train`、`build`、`add_after_build`、`add_from_empty`、`delete_by_id`、`reset`、`merge_index`、`clone`、`export_model`、`tune` |
| 检索与过滤 | `knn_search`、`knn_search_with_id_filter`、`knn_search_with_ex_filter`、`knn_iterator_filter_search`、`range_search`、`range_search_with_id_filter`、`batch_search`、`continue_search_session`、`feedback` |
| 距离度量 | `metric_type_l2`、`metric_type_inner_product`、`metric_type_cosine` |
| 序列化 | `serialize_file`、`serialize_binary_set`、`serialize_write_func`、`deserialize_file`、`deserialize_binary_set`、`deserialize_reader_set` |
| 数据与距离计算 | `cal_distance_by_id`、`batch_calc_distance_by_id`、`estimate_memory`、`get_memory_usage`、`check_id_exist`、`get_extra_info_by_id`、`get_raw_vector_by_ids`、`get_data_by_ids`、`export_ids` |
| 单操作多线程 | `train_with_multi_thread`、`build_with_multi_thread`、`batch_add_with_multi_thread`、`search_one_with_multi_thread`、`batch_search_with_multi_thread` |
| 并发操作 | `add_concurrent`、`update_id_concurrent`、`update_vector_concurrent`、`update_extra_info_concurrent`、`search_concurrent`、`delete_concurrent`、`add_search_concurrent`、`add_delete_concurrent`、`search_delete_concurrent`、`add_search_delete_concurrent` |
| 诊断能力 | `get_stats`、`analyze_index_by_search` |

## 宿主日志、内存分配器与线程池集成

- **日志转发：** 调用 `vsag_set_log_level(level)` 设置最低日志级别（`VSAG_LOG_TRACE` `0` 至 `VSAG_LOG_OFF` `6`）。在其他线程开始打日志前调用 `vsag_set_logger(log_fn, user_data)` 可将日志接管至宿主线程安全回调；传 `NULL` 恢复内置日志器。
- **自定义 Engine 资源：** 通过 `vsag_engine_options_t` 注册宿主 `malloc`/`free`/`realloc` 语义的分配器回调及线程池 `submit_fn(user_data, task, task_data)` 回调（接收任务返回 `0`，返回非零时由调用线程同步执行）。`user_data` 必须在 Engine 及其创建的所有索引全部销毁前保持有效：

```c
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <vsag/vsag_c_api.h>

static void*
host_alloc(void* user_data, uint64_t size) {
    (void)user_data;
    return malloc((size_t)size);
}

static void
host_free(void* user_data, void* ptr) {
    (void)user_data;
    free(ptr);
}

static void*
host_realloc(void* user_data, void* ptr, uint64_t size) {
    (void)user_data;
    return realloc(ptr, (size_t)size);
}

static int32_t
host_submit(void* user_data, vsag_task_fn task, void* task_data) {
    (void)user_data;
    task(task_data);
    return 0;
}

vsag_error_t*
create_with_host_engine(const char* params, void* host_ctx, vsag_index_t** out_index) {
    vsag_engine_options_t* options = NULL;
    vsag_error_t* err = vsag_engine_options_create(&options);
    if (err != NULL) return err;

    err = vsag_engine_options_set_allocator(
        options, "host_alloc", host_alloc, host_free, host_realloc, host_ctx);
    if (err == NULL) {
        err = vsag_engine_options_set_thread_pool(options, host_submit, host_ctx);
    }

    vsag_engine_t* engine = NULL;
    if (err == NULL) {
        err = vsag_engine_create(options, &engine);
    }
    vsag_engine_options_destroy(options);
    if (err != NULL) return err;

    err = vsag_engine_create_index(engine, "hgraph", params, out_index);
    vsag_engine_destroy(engine);
    return err;
}
```

## 下一步

- [安装](installation.md) — 下载 Linux `x86_64` 独立 C 预编译归档包，或开启 `VSAG_ENABLE_PYBINDS=ON` 本地编译 `libvsag_c`。
- [索引总览](../indexes/) — 查阅各索引类型的 JSON 构建参数与检索参数。
- [在线调优与索引诊断](../tuning/diagnostics.md) — 查看 `vsag_index_get_stats` 与 `vsag_index_analyze_by_search` 返回的 `_analysis` 报告结构。
- [C++ API 参考](../api/)、[Python（`pyvsag`）](pyvsag.md) 与 [Node.js / TypeScript（`vsag`）](../api/typescript.md) — 对比各语言绑定能力。
