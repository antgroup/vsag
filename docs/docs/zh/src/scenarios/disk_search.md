<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 磁盘与低内存检索

当向量规模超出单机内存容量时，VSAG 支持按索引组件分层配置存储后端：将高频访问的导航结构保留在内存中，将体量最大的精确编码或倒排链下沉到 SSD。图遍历与粗筛路由仅访问常驻内存，磁盘 I/O 被收敛到查询末尾的有限批次重排或按词项定向拉取。

![磁盘分层 HGraph 结构概览](../figures/resources/disk-index-overview.svg)

| 速览项 | 说明 |
| --- | --- |
| 稠密检索默认方案 | [HGraph](../indexes/hgraph.md)（`"hgraph"`）：`sq8` 常驻内存遍历，`fp32` 或 `fp16` 精确码通过 `async_io` 落盘重排 |
| 超低内存稠密方案 | [RaBitQ x+y Split](../quantization/rabitq_split.md)：`1`–`4` bit 过滤码常驻 `block_memory_io`，`y` bit 补充码置于 `async_io` |
| 稀疏与多向量落盘 | [SINDI_V2](../indexes/sindi_v2.md)（`term_io` 落盘、`rerank_io` 留内存）与 [SIMQ](../indexes/simq.md)（`base_io_type` 落盘） |
| 语言支持 | C++17+（`include/vsag/vsag.h`）与 Python 3.10+（`pyvsag` 支持 JSON 内存/文件 IO，`reader_io` 仅限 C++） |
| 关联指南 | [持久化与加载](persistence.md)、[稠密向量检索](dense_search.md)、[索引生命周期与增量更新](index_lifecycle.md) |

## IO 后端对比与选型

各索引将内部数据拆分为独立存储槽位（如 [HGraph](../indexes/hgraph.md) 与 [IVF](../indexes/ivf.md) 的 `base_io_type` / `precise_io_type`、[SINDI_V2](../indexes/sindi_v2.md) 的 `term_io` / `rerank_io`、[SIMQ](../indexes/simq.md) 的 `base_io_type`），每个槽位可独立选用下列 IO 后端：

| IO 后端 | 常驻内存占用 | 页缓存与 Direct / 异步 IO 行为 | 平台与语言绑定支持 |
| --- | --- | --- | --- |
| `memory_io` | 单块连续堆内存承载全部组件数据。 | 纯内存指针访问；不涉及文件句柄、系统页缓存或块读缓存。 | 全平台；C++ 与 `pyvsag` JSON。 |
| `block_memory_io` | 按固定大小分块分配全部内存（默认内存后端）。 | 纯内存分块寻址；扩容时按块追加，无需搬移已有内存块。 | 全平台；C++ 与 `pyvsag` JSON。 |
| `mmap_io` | 仅占虚拟地址映射；物理内存随活跃系统页缓存浮动。 | 由操作系统页缓存负责换入与淘汰；忽略 VSAG 内部块读缓存。 | POSIX 文件系统（必填 `*_file_path`）；C++ 与 `pyvsag` JSON。 |
| `buffer_io` | 仅保留文件句柄状态及可选的 128 KiB LRU 读缓存。 | 基于同步 POSIX `pread` 读取，经过操作系统页缓存。 | 全平台（必填 `*_file_path`）；C++ 与 `pyvsag` JSON。 |
| `async_io` | 池化 100 槽位 AIO 上下文及可选 128 KiB LRU 读缓存。 | 基于 `libaio` 的批量内核异步直读（`O_DIRECT`，绕过页缓存）；无 `libaio` 时回退带缓冲读取。 | Linux + `libaio`（必填 `*_file_path`，其他环境自动回退）；C++ 与 `pyvsag` JSON。 |
| `uring_io` | 池化 512 深度提交环及可选 128 KiB LRU 读缓存。 | 基于 `io_uring` 批量异步读，默认走页缓存，设 `*_direct_read: true` 时启用 `O_DIRECT`。 | Linux + `-DENABLE_LIBURING=ON`（必填 `*_file_path`，未开启时回退 `buffer_io`）；C++ 与 `pyvsag` JSON。 |
| `reader_io` | 调用方 `Reader` 对象开销及可选 128 KiB LRU 读缓存。 | 只读按需回调调用方注入的 `vsag::Reader`（支持可选 `ReaderPrefetcher`）。 | 全平台，仅限 C++（通过 `ReaderSet` 或 `LoadParameters::SetReader` 绑定，不可用于 `Build` 写入）。 |

- **Linux 编译开关与 Python Wheel 说明**：C++ 在 Linux 下默认开启 `ENABLE_LIBAIO=ON`（`Makefile` 传入 `VSAG_ENABLE_LIBAIO=ON`），而 `ENABLE_LIBURING=OFF` 需显式传入 `cmake -DENABLE_LIBURING=ON` 开启（见 `examples/cpp/325_feature_uring_io.cpp`）。若编译期未链接对应库或宿主机内核受限，VSAG 会打印一次性告警并回退至带缓冲的文件读取。官方预编译 `pyvsag` Wheel 为保证跨发行版兼容默认关闭 `libaio`（`ENABLE_LIBAIO=OFF`），如需在 Python 中启用原生 `libaio` 批量直读，请在 Linux 上执行 `VSAG_ENABLE_LIBAIO=ON pip install python/` 从源码安装。
- **自定义回调 IO（`user_defined_io`）**：C++ 调用方还可在 HGraph（内存 `sq8` 基础码 + `fp32` 精确重排）上设置 `"precise_io_type": "user_defined_io"` 与 `"precise_user_defined_io"`，详见[自定义 IO](../tuning/runtime_integration.md#自定义-io)。
- **页缓存预取提示**：文件型 IO 对象与 `reader_io` 支持 `"enable_prefetch_hint": true`（在 HGraph 与 IVF 的 `LoadParameters` 中对应 `"precise_enable_prefetch_hint": true`，见 `examples/cpp/408_feature_reader_prefetch.cpp`），可在检索时向内核发出预读建议或触发 `ReaderPrefetcher::Prefetch`。`O_DIRECT` 直读路径绕过页缓存，会忽略此提示。

## HGraph 内存粗排 + 磁盘精排与读缓存

[HGraph](../indexes/hgraph.md) 将索引存储划分为 `graph`、`base`、`precise` 与 `raw_vector` 四个组件，分别通过 `<component>_io_type`（默认 `"block_memory_io"`）、`<component>_file_path`、`<component>_enable_read_cache`（默认 `false`）和 `<component>_cache_total_size`（默认 `268435456`，即 256 MiB）配置，并针对 `uring_io` 提供 `base_direct_read` 与 `precise_direct_read`。

生产环境通常将 `graph` 邻接表与 `sq8` `base` 编码保留在内存，将 `fp32`（或 `fp16`）`precise` 编码通过 `async_io`（或 `buffer_io`）落盘，使单次查询的磁盘读取仅限于重排入围候选：

- **`build_by_base` 构建权衡**：开启 `use_reorder: true` 时，HGraph 默认使用 `precise` 编码计算建图距离（`build_by_base: false`）。若构建期 `precise_io_type` 已指向磁盘，每次插入连边都会触发大量随机读盘。设置 `"build_by_base": true` 后，建图阶段改用内存中的 `base` 编码寻路，磁盘上的 `precise` 编码仅顺序写入并服务查询期重排，以极小的图质量折损换取纯内存级建图速度。若希望保留 `precise` 建图精度又避免构建期读盘，可先在全内存模式下构建并流式序列化，再通过 `LoadParameters` 在加载期将 `precise_io_type` 切换为磁盘后端（见[持久化与加载](persistence.md)）。
- **128 KiB LRU 块读缓存**：设置 `"precise_enable_read_cache": true` 会在进程内启用以 128 KiB（`131072` 字节）为页粒度的 LRU 读缓存，总容量受 `"precise_cache_total_size"` 限制（向下取整到整页，小于 `131072` 时缓存不生效）。该缓存作用于 `async_io`、`uring_io`、`buffer_io` 与 `reader_io`（`memory_io`、`block_memory_io` 和 `mmap_io` 自动忽略），在查询存在热点倾斜或启用 `O_DIRECT` 绕过系统页缓存时能显著削减重复 SSD I/O。

### C++17

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
    vsag::init();

    constexpr int64_t kNumVectors = 1000;
    constexpr int64_t kDim = 128;
    std::mt19937 rng(47);
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);

    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
    }
    for (float& v : vectors) {
        v = dist(rng);
    }

    const std::string precise_path = "/tmp/vsag_hgraph_precise.data";
    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "base_io_type": "block_memory_io",
            "max_degree": 32,
            "ef_construction": 200,
            "use_reorder": true,
            "build_by_base": true,
            "precise_quantization_type": "fp32",
            "precise_io_type": "async_io",
            "precise_file_path": ")" + precise_path + R"(",
            "precise_enable_read_cache": true,
            "precise_cache_total_size": 67108864
        }
    })";

    auto index_res = vsag::Factory::CreateIndex("hgraph", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kNumVectors)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(vectors.data())->Owner(false);
    auto res = index->KnnSearch(query, /*k=*/10, R"({"hgraph": {"ef_search": 100}})");
    if (!res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }
    std::cout << "top-1 id=" << res.value()->GetIds()[0]
              << " dist=" << res.value()->GetDistances()[0] << "\n";

    std::error_code ec;
    std::filesystem::remove(precise_path, ec);
    return 0;
}
```

### Python（`pyvsag`）

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 1000
rng = np.random.default_rng(47)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

build_params = json.dumps({
    "dtype": "float32", "metric_type": "l2", "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8", "base_io_type": "block_memory_io",
        "max_degree": 32, "ef_construction": 200,
        "use_reorder": True, "build_by_base": True,
        "precise_quantization_type": "fp32", "precise_io_type": "buffer_io",
        "precise_file_path": "/tmp/pyvsag_hgraph_precise.data",
        "precise_enable_read_cache": True, "precise_cache_total_size": 67108864,
    },
})
index = pyvsag.Index("hgraph", build_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)
hit_ids, hit_dists = index.knn_search(
    vector=vectors[0], k=10, parameters='{"hgraph": {"ef_search": 100}}'
)
```

包含序列化、恢复与检索的完整 C++ 示例可参考 `examples/cpp/406_feature_read_cache.cpp`。

## RaBitQ x+y 拆分存储（内存过滤码 + 磁盘补充码）

当单向量 `1 * dim` 字节的 `sq8` 基础码仍超出内存预算时，[RaBitQ x+y Split](../quantization/rabitq_split.md) 可将 `(x + y)` bit 编码（满足 `x + y <= 8` 且 `"rabitq_bits_per_dim_query": 32`）拆为两段：高 `x` 位过滤码（常取 `1`–`4` bit，位平面约占 `x * ceil(dim / 8)` 字节及少量范数/误差元数据）常驻内存服务图遍历，低 `y` 位补充码落盘并仅在重排阶段按批读取：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "use_reorder": true,
        "rabitq_bits_per_dim_query": 32,
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_error_rate": 1.9,
        "base_io_type": "block_memory_io",
        "base_supplement_io_type": "async_io",
        "base_file_path": "/data/vsag/hgraph_rabitq_split",
        "max_degree": 32,
        "ef_construction": 400
    }
}
```

HGraph 查询时开启下界过滤路径（在拆分索引上，`"rabitq_one_bit_search": true` 会使用配置的全部 `x` 位过滤码；IVF 拆分桶则默认自动扫描 `x` 位过滤码）：

```json
{"hgraph": {"ef_search": 200, "rabitq_one_bit_search": true}}
```

普通拆分存储的混合内存/磁盘模式固定搭配 `"base_io_type": "block_memory_io"` 与 `"base_supplement_io_type": "async_io"`（缺少 `libaio` 时自动回退带缓冲读取）；若未显式指定 `"base_supplement_file_path"`，VSAG 会自动派生 `<base_file_path>_supplement`。HGraph 在 `l2` 与 `ip` 度量下还提供缓存行对齐的融合外置补充码布局（`"rabitq_fused_datacell": true`、`"rabitq_fused_layout": "external_supplement"`），详见 [RaBitQ x+y Split](../quantization/rabitq_split.md) 与 `examples/cpp/323_index_hgraph_rabitq_split.cpp`。

## 稀疏与多向量索引落盘

### 稀疏词项优先倒排落盘（`sindi_v2`）

[SINDI_V2](../indexes/sindi_v2.md) 按词项（Term）组织稀疏倒排窗口，查询仅需按命中的查询词项从磁盘拉取对应倒排表。推荐将 `term_io` 放到磁盘（支持 `"async_io"`、`"buffer_io"` 或 `"mmap_io"` 并指定 `"file_path"`，可配合 `"posting_cache_capacity_bytes"` 在内存中用 LRU 缓存已解析的热点倒排表），同时将 `rerank_io` 保留在 `"block_memory_io"` 内存中（或放到独立磁盘路径，省略 `file_path` 时自动派生为 `<term_io.file_path>.rerank`）：

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 30000,
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": true,
        "use_reorder": true,
        "remap_term_ids": true,
        "posting_cache_capacity_bytes": 134217728,
        "term_io": {
            "type": "async_io",
            "file_path": "/data/vsag/sindi_v2.terms"
        },
        "rerank_io": {
            "type": "block_memory_io"
        }
    }
}
```

词项剪枝与检索参数详见[稀疏向量检索](sparse_search.md)与 [SINDI_V2](../indexes/sindi_v2.md)。

### 多向量 Token 存储落盘（`simq`）

[SIMQ](../indexes/simq.md)（仅限 C++）将量化后的代表点 HGraph 常驻内存用于粗排聚类路由，而将体量庞大的文档级多向量 Token 编码存放在 `base_io_type`（默认 `"async_io"`）指向的 `base_file_path` 磁盘文件中；开启 `base_enable_read_cache` 与 `base_cache_total_size`（128 KiB 页粒度）可在 MaxSim 精排阶段缓存高频文档的 Token 数据：

```json
{
    "dtype": "float32",
    "metric_type": "ip",
    "dim": 128,
    "index_param": {
        "base_io_type": "async_io",
        "base_file_path": "/data/vsag/simq_tokens.data",
        "base_enable_read_cache": true,
        "base_cache_total_size": 268435456,
        "quantization_type": "fp16",
        "init_cluster_ratio": 0.1,
        "max_cluster_size": 160,
        "split_start_idx": 80,
        "coarse_k": 50,
        "rerank_k": 1000
    }
}
```

`Dataset::MultiVectors` 组装与 `rabitq_split` 精排模式详见[多向量检索](multi_vector_search.md)与 [SIMQ](../indexes/simq.md)。

## 部署与系统调优要点

- **配备本地 NVMe SSD 并核查内核队列上限**：重排阶段受限于 4 KiB–16 KiB 随机读延迟，应优先挂载本地 NVMe SSD 而非网络块存储。Linux 下 `async_io` 使用单上下文 100 并发槽位的 `libaio`（`O_DIRECT`），`uring_io` 使用 512 深度提交环：单机承载多实例 `async_io` 分片时建议调高 `sysctl fs.aio-max-nr`（如 `1048576`）；使用 `uring_io` 时需确认容器 seccomp 策略允许 `io_uring_setup` 且 `RLIMIT_MEMLOCK` 充足。
- **全内存构建 + 加载期按策略绑定 IO（`LoadParameters`）**：除非开启 `build_by_base: true`，否则直接基于磁盘组件建图会显著拖慢吞吐。C++ 服务可在 `block_memory_io` 下全内存高速建图并通过 `SerializeStreaming` 导出单文件快照，上线加载时向 `Index::Load` 传入 `vsag::LoadParameters`（`include/vsag/load_parameters.h`）动态覆盖 `precise_io_type` / `precise_file_path` 或注入 `precise_reader`（见 `examples/cpp/325_feature_uring_io.cpp`、`examples/cpp/408_feature_reader_prefetch.cpp` 与[持久化与加载](persistence.md)）。
- **核算内存与磁盘容量并预热页缓存**：单条向量编码约占 `4 * dim`（`fp32`）、`2 * dim`（`fp16`）、`1 * dim`（`sq8`）或 `ceil(dim * b / 8)`（`b`-bit `rabitq`，另加范数与误差元数据）字节，平坦 HGraph 邻接表约占每节点 `4 * max_degree` 字节。使用 `mmap_io` 或 `buffer_io` 时，加载完成后应先顺序扫描后端文件或执行预热查询，避免切流初期出现冷页缺页毛刺。
- **常见排错与避坑**：
  - **多个索引共用默认的 `"./default_file_path"`**：所有磁盘组件默认路径均为 `"./default_file_path"`，务必为每个索引实例和组件分配唯一 `*_file_path`，并在重建前清理旧文件。
  - **直接落盘建图却遗漏 `build_by_base: true`**：`precise_io_type` 落盘且 `build_by_base: false` 会导致建图每跳都随机读盘；请开启 `build_by_base: true`，或先在内存建图再在加载期重绑 IO（见[持久化与加载](persistence.md)）。
  - **`*_cache_total_size` 小于单页 128 KiB**：块读缓存按 `131072` 字节整页切分，若 `precise_cache_total_size` 或 `base_cache_total_size` 小于 `131072`，即使 `*_enable_read_cache: true` 也不会缓存任何页面。
  - **在 `Build` 或 `Add` 阶段选用 `reader_io`**：`reader_io` 仅支持已持久化快照的只读外部数据源访问（`include/vsag/readerset.h`）；只读冻结与在线更新边界请参考[索引生命周期与增量更新](index_lifecycle.md)。

## 下一步

- [持久化与加载](persistence.md) — 使用 `SerializeStreaming` / `Index::Load` 持久化快照并通过 `LoadParameters` 按需切换 IO 后端。
- [索引生命周期与增量更新](index_lifecycle.md) — 管理增量 `Add` / `Remove` 更新，并通过 `SetImmutable()` 冻结只读服务实例。
- [自动调优与性能评估](../tuning/autotune_and_eval.md#性能评估工具) 与 [在线调优（`Index::Tune`）](../tuning/diagnostics.md#在线调优) — 在真实查询分布上评测召回率与磁盘延迟并自动寻优搜索参数。

## 异步写入持久化

使用 `async_io` 时，写入成功不代表数据已落盘。VSAG 将 `fdatasync` 推迟到读取同一有待写回数据的后端，或执行显式刷新时（例如序列化或合并期间）。未访问该后端的查询不能保证数据落盘。延迟写回错误（如 `ENOSPC`、`EIO`）可能在同步时才上报。同步前退出可能丢失最近的写入，不要依赖进程退出刷新数据。
