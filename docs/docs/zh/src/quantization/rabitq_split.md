<!-- vsag-doc
tier: 1
category: quantizer
status: recommended
languages: cpp, python
-->

# RaBitQ x+y 拆分存储

RaBitQ `x+y` 拆分存储（Split）将每条低比特向量编码拆分为两段记录：图遍历或 IVF 桶扫描阶段仅读取高 `x` 位**过滤记录（filter record）**，进入重排的候选才按需读取低 `y` 位**补充记录（supplement record）**（满足 `1 <= x, y <= 8` 且 `x + y <= 8`）。这种布局在保持 `x+y` 比特完整 RaBitQ 排序精度的同时，将遍历热数据带宽压缩至每维 `x` 比特，并支持将访问较冷的 `y` 位补充记录放置到 SSD。

| 能力项 | 取值 |
| --- | --- |
| `base_quantization_type` | `"rabitq"`，同时设置 `precise_quantization_type: "rabitq"` 与 `rabitq_bits_per_dim_precise` |
| 分级 / 状态 | Tier 1 —— 推荐默认项（`rabitq_fused_*` 融合布局属于 Tier 3 `[Experimental]`） |
| 每维位数 | `x` 过滤位 + `y` 补充位（`1 <= x, y <= 8` 且 `x + y <= 8`；编码负载约 `(x + y) * dim / 8` 字节） |
| 需要训练 | 是（`NEED_TRAIN` 为 `true`） |
| 支持度量 | `l2`、`ip`、`cosine`（Tier 3 `rabitq_fused_datacell` 仅支持 `l2` 与 `ip`） |
| 支持索引 | `hgraph`、`ivf`、`lazy_hgraph`（图阶段）、`pyramid`（以及 `simq` 的 `rerank_quantization_type: "rabitq_split"`） |
| 推荐重排搭配 | 内置两阶段重排（`use_reorder: true` 合并 `x` 位过滤码与 `y` 位补充码计算完整 `x+y` 位距离） |

## 适用场景与选型边界

- **选用纯内存 `3+5` 或 `2+6` 拆分**：希望总编码体积保持在每维约 1 字节且获得多比特高召回，无需额外维护独立的 `fp16` 或 `fp32` 精确副本。
- **选用“内存过滤码 + 磁盘补充码”混合 IO**（`base_io_type: "block_memory_io"` + `base_supplement_io_type: "async_io"`）：大规模向量集下让 `x` 位遍历常驻内存，仅在精排时从 SSD 批量读取 `y` 位补充码（见[磁盘与低内存检索](../scenarios/disk_search.md#rabitq-xy-拆分存储内存过滤码--磁盘补充码)）。
- **在 [IVF](../indexes/ivf.md) 上选用 `1+7` 拆分**：利用 32 向量 SIMD FastScan 分桶布局追求最高粗排扫描吞吐，同时容忍相比 `2+6` 或 `3+5` 的小幅召回折衷。
- **改选标准 1 比特 [RaBitQ](rabitq.md) + `fp16` / `fp32` 重排**：当精排阶段必须使用真实浮点距离时。

## 标准 JSON 配置示例

在 [HGraph](../indexes/hgraph.md)、[IVF](../indexes/ivf.md) 或 [Pyramid](../indexes/pyramid.md) 上将基础与精确量化类型均设为 `"rabitq"`，开启 `use_reorder: true`，并指定 `rabitq_bits_per_dim_base`（`x`）与 `rabitq_bits_per_dim_precise`（`y`）：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 960,
    "index_param": {
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "use_reorder": true,
        "rabitq_bits_per_dim_query": 32,
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_error_rate": 1.9,
        "rabitq_use_fht": true,
        "max_degree": 64,
        "ef_construction": 400
    }
}
```

查询时，在 HGraph 或 Pyramid 上开启 `x` 位过滤与下界剪枝检索路径（IVF 分桶扫描会自动使用 `x` 个过滤位，并保留 `ivf.factor * topk` 个候选进入 `y` 位补充码重排）：

```json
{
    "hgraph": {
        "ef_search": 200,
        "rabitq_one_bit_search": true,
        "rabitq_error_rate": 1.9
    }
}
```

```json
{
    "ivf": {
        "scan_buckets_count": 32,
        "factor": 10.0
    }
}
```

### C++17 示例

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 512;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>((i * 11 + d) % 43) * 0.02F;
        }
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "use_reorder": true,
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 3,
            "rabitq_bits_per_dim_precise": 5,
            "rabitq_use_fht": true,
            "max_degree": 32,
            "ef_construction": 200
        }
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)->Dim(dim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    index->Build(base);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    const std::string search_params = R"({
        "hgraph": {
            "ef_search": 100,
            "rabitq_one_bit_search": true,
            "rabitq_error_rate": 1.9
        }
    })";
    auto res = index->KnnSearch(query, 5, search_params).value();
    std::cout << "top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

从同一份快照分别以纯内存、纯磁盘与混合 IO 加载检索的完整示例参见 `examples/cpp/323_index_hgraph_rabitq_split.cpp`。

## 参数说明

### 构建参数（`index_param`）

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | 设为 `"rabitq"` 以启用 RaBitQ 基础编码。 |
| `precise_quantization_type` | string | `"fp32"` | 与 `rabitq_bits_per_dim_precise` 一同设为 `"rabitq"` 以启用 `x+y` 拆分存储。 |
| `use_reorder` | bool | `false` | 建议设为 `true`，使最终候选排序合并全部 `x + y` 比特距离。 |
| `rabitq_bits_per_dim_base` | int | `1` | 图跳变或分桶扫描阶段读取的过滤位数 `x`（`1 <= x <= 8`）。 |
| `rabitq_bits_per_dim_precise` | int | 未设置 | 重排阶段按需读取的补充位数 `y`（`1 <= y <= 8` 且 `x + y <= 8`）。 |
| `rabitq_bits_per_dim_query` | int | `32` | 查询向量量化位宽；拆分存储必须固定为 `32`。 |
| `rabitq_error_rate` | float | `1.9` | `x` 位下界误差项的默认正数倍率。 |
| `rabitq_use_fht` | bool | `false` | 使用 `O(dim log dim)` 快速 Hadamard 旋转替代稠密随机正交矩阵。 |
| `rabitq_pca_dim` | int | `0` | RaBitQ 编码使用的 PCA 维度。融合布局要求此项为 `0`，开启 PCA 导航时也要保持该值。 |
| `fast_encode_rabitq` | bool | `true` | 通过 CAQ 快速编码与标量 SIMD 构图加速多比特索引构建。 |
| `fast_encode_rabitq_rounds` | int | `6` | `fast_encode_rabitq: true` 时的 CAQ 坐标微调轮数，范围 `[1, 32]`。 |
| `base_io_type` | string | `"block_memory_io"` | `x` 位过滤存储的 IO 后端（未设置 `base_supplement_io_type` 时补充存储亦共用此后端）。 |
| `base_supplement_io_type` | string | 未设置 | 为 `y` 位补充存储单独指定的 IO 后端（例如 `"async_io"` 或 `"buffer_io"`）。 |
| `base_file_path` | string | `""` | 落盘过滤记录与默认派生补充记录的基础文件路径前缀。 |
| `base_supplement_file_path` | string | `""` | 为落盘 `y` 位补充记录显式指定的独立文件路径。 |

### 搜索参数

| 参数 | 所属对象 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `rabitq_one_bit_search` | `hgraph`、`pyramid` | bool | `false`（`hgraph`）、`true`（`pyramid` 拆分） | 启用 `x` 位过滤遍历与几何下界剪枝（实际使用配置的全部 `x` 个过滤位）。 |
| `rabitq_error_rate` | `hgraph`、`pyramid` | float | 构建期 `rabitq_error_rate` | 按单次查询覆盖下界误差正数倍率，无需重建索引。 |
| `factor` | `ivf` | float | `2.0` | IVF 扫描桶后按过滤距离保留 `factor * topk` 个候选进入 `y` 位补充码重排。 |

在 [SIMQ](../indexes/simq.md) 多向量索引上，可通过 `"rerank_quantization_type": "rabitq_split"` 搭配 `rabitq_bits_per_dim_base`（`[1, 7]`）、`rabitq_bits_per_dim_precise`（`[1, 7]`，`x + y <= 8`）与查询期 `"rabitq_pruning": true` 启用静态多向量拆分精排。

## 内存、磁盘与混合 IO 模式

未单独指定 `base_supplement_io_type` 时，过滤记录与补充记录共用 `base_io_type`：

1. **纯内存模式**（最低检索延迟）：
   ```json
   {
       "base_io_type": "block_memory_io"
   }
   ```
2. **纯磁盘模式**（普通拆分存储；VSAG 自动为过滤与补充记录创建独立底层文件，环境缺少 `libaio` 时自动从 `async_io` 回退至缓冲文件 IO）：
   ```json
   {
       "base_io_type": "async_io",
       "base_file_path": "/data/hgraph_rabitq_split"
   }
   ```
3. **内存过滤码 + 磁盘补充码混合模式**（推荐的大规模省内存形态——`x` 位图跳变或 IVF FastScan 块常驻内存，精排阶段仅批量读取 `y` 位补充记录）：
   ```json
   {
       "base_io_type": "block_memory_io",
       "base_supplement_io_type": "async_io",
       "base_file_path": "/data/hgraph_rabitq_split",
       "base_supplement_file_path": "/data/hgraph_rabitq_split.supplement"
   }
   ```

使用标准索引持久化接口（`SerializeStreaming` / `Index::Load` 或 `Serialize` / `Deserialize`，见[持久化与序列化](../scenarios/persistence.md)）即可将两段存储打包为单一快照保存与加载。向预创建的索引执行 `Deserialize` 时，保持 `dim`、`metric_type`、`x`、`y` 与 `rabitq_bits_per_dim_query: 32` 一致，即可灵活切换目标 IO 模式。

## 工作原理

![RaBitQ：按坐标相对随机超平面的符号进行编码](../figures/quantization/rabitq-hyperplane.svg)

每个 `B = x + y` 比特无符号码字 `u_i = 2^y * f_i + s_i` 按位平面拆分为连续的高 `x` 个有效位平面（过滤记录：含 `x * ceil(d / 8)` 字节位平面及模长、下界误差标量）与低 `y` 个位平面（补充记录：含 `y * ceil(d / 8)` 字节位平面及完整码元数据）。在 HGraph 与 Pyramid（`rabitq_one_bit_search: true`）中，SIMD 字节查表或 `popcount` 内核评估 `x` 位过滤距离，并利用几何下界（`rabitq_error_rate`）安全剪枝候选；在 `x` 为 `1..3` 的 IVF 中，桶内每 32 条候选转置打包为 SIMD FastScan 块（需满足 `buckets_per_data: 1` 且 `graph_build_threshold: 0`），筛选前 `factor * topk` 个候选。进入重排后，`x >= 2` 路径直接复用粗排阶段算出的 `x` 位内积项，仅读取并计算 `y` 个补充位平面即可合成完整 `x+y` 位距离。

## 约束与常见问题

- **位宽与查询约束**：必须满足 `1 <= x <= 8`、`1 <= y <= 8`、`x + y <= 8` 且 `rabitq_bits_per_dim_query: 32`。若省略 `rabitq_bits_per_dim_precise`，索引会退回单记录标准 [RaBitQ](rabitq.md) 路径。
- **保持 `use_reorder: true`**：关闭重排会跳过 `y` 位补充记录读取，仅凭 `x` 位近似过滤距离返回结果。
- **重建与运行时调参边界**：修改 `x`、`y`、`metric_type`、`rabitq_use_fht` 或 `rabitq_pca_dim` 必须重建索引；修改查询参数中的 `hgraph.rabitq_error_rate`、`pyramid.rabitq_error_rate` 或 `ivf.factor` 无需重建。

## 实验性与旧版变体（Tier 3）

### 图与拆分编码融合布局（`rabitq_fused_*`）`[Experimental]`

在 [HGraph](../indexes/hgraph.md) 与 [Pyramid](../indexes/pyramid.md) 上，可显式开启融合布局，将底层图（或根图）邻接表与拆分 RaBitQ 编码并入 64 字节对齐的同一记录，使单次缓存行预取同时加载邻居 ID 与过滤位：

| 参数 | 所在位置 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `rabitq_fused_datacell` | `index_param` | bool | `false` | `[Experimental]` 在 `hgraph` 或 `pyramid` 上启用图与拆分 RaBitQ 融合存储。 |
| `rabitq_fused_layout` | `index_param` | string | `"inline"`（`hgraph`）、`"external_supplement"`（`pyramid`） | `[Experimental]` `"inline"` 将邻居、`x` 位与 `y` 位同存于内存（仅 `hgraph`）；`"external_supplement"` 将 `y` 位外置到内存或磁盘。 |
| `rabitq_fused_train_type` | `index_param` | string | `"kmeans"` | `[Experimental]` 16 簇残差编码器训练算法（`"kmeans"` 或 `"e_means"`）。 |
| `rabitq_fused_pca_dim` | `index_param` | int | `0` | `[Experimental]` HGraph 底层图的 PCA 导航维度。需同时启用 PiPNN Alpha-CNG 和 `"external_supplement"`。设为 `0` 关闭。 |
| `rabitq_rerank_candidates` | `hgraph` 查询参数 | int | 未设置 | `[Experimental]` `external_supplement` 模式下单次查询执行完整 `x+y` 评分的候选数硬上限（`>= topk`）。 |

融合布局约束：

- **位宽与度量限制**：要求 `1 <= x <= 4`、`y >= 1`、`x + y <= 8`、`metric_type` 为 `"l2"` 或 `"ip"`（不支持 `"cosine"` 与 `rabitq_pca_dim > 0`），且图存储必须驻留内存（`flat`）。
- **HGraph `"inline"` 生命周期**：图、`x` 位过滤码与 `y` 位补充码均驻留内存；支持构建后 `Add`、`MARK_REMOVE`、原地更新、范围/迭代器/过滤检索，以及可选 [HGraph MCI 伴随索引](../indexes/hgraph_mci_companion.md)（`use_mci: true`，见 [HGraph fused 与 MCI 路由](../indexes/hgraph.md#fused-rabitq-与-mci-按通过率路由)）。确认只读后调用 `SetImmutable()` 可移除节点锁。不支持 `FORCE_REMOVE`、`deduplicate_storage`、`use_reverse_edges`、`Merge`、`Tune` 与 `Clone`。
- **`"external_supplement"` 生命周期**：融合邻居与 `x` 位过滤码驻留内存，`y` 位补充码可放内存或磁盘（`base_supplement_io_type: "async_io"`）。在 HGraph 上需开启 `use_reorder: true`，单次查询以单线程展开图，不支持范围或迭代器检索；启用 `search_no_lock: true` 前须先调用 `SetImmutable()` 并设置 `parallelism: 1`（若存在共轭图需设 `use_conjugate_graph_search: false`）。Pyramid 根图融合拆分配置与 `examples/cpp/115_index_pyramid_fused_split.cpp` 详见 [Pyramid fused split](../indexes/pyramid.md#pyramid-fused-split)。

<a id="pca-navigation"></a>

### HGraph 的 PCA 导航 `[Experimental]`

对使用 `l2` 的 `float32` 向量，设定 `rabitq_fused_datacell: true`、`rabitq_fused_layout: "external_supplement"`、`graph_type: "pipnn"` 和 `pipnn_cng_reverse: true`。建图时可选 `pipnn_build_quantization_type: "sq8_local"` 或默认的 `"fp32"`。PCA 导航不支持 `pipnn_build_quantization_type: "rabitq"`。保留 `use_reorder: true`、`reorder_source: "base"` 和 `rabitq_pca_dim: 0`。

将 `index_param.rabitq_fused_pca_dim` 设为 `1` 到 `dim - 1` 之间的整数。例如，960 维向量可以选用 240 维导航。PCA 训练至少需要两条向量，索引会保存投影矩阵和均值。切换开关或调整维度都需要重建索引。

每个底层节点额外保存一份 SQ8 Local 导航码。选用 240 维时，计入元数据和对齐开销，每个节点增加 256 字节。查询向量只需投影一次，即可与导航码计算距离。建图、上层路由和 RaBitQ 重排仍使用原始维度。重排阶段先为最终候选重新计算过滤距离与下界，再按需读取补充码。用 `hgraph.ef_search` 调整召回率，用 `hgraph.rabitq_rerank_candidates` 限制完整编码的打分次数。

## 相关页面

- [量化总览](./)
- [RaBitQ](rabitq.md)
- [磁盘与低内存检索](../scenarios/disk_search.md)
- [HGraph](../indexes/hgraph.md) · [IVF](../indexes/ivf.md) · [Pyramid](../indexes/pyramid.md)
