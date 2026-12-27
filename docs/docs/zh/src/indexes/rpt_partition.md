<!-- vsag-doc
tier: 3
category: index
status: experimental
languages: cpp
-->

# 随机投影树分区（实验性）

`vsag::rpt_partition` 是声明在 `include/vsag/utils.h` 中的 `[Experimental]` 独立 C++ 工具函数，利用随机投影树（Random Projection Tree，RPT）将稠密 `float32` 向量数组切分为容量接近均匀且保持空间局部性的分桶。它不会创建索引，也不会持有输入缓冲区，适合在构建分片索引前做数据预分片或均衡并行构图任务负载。

> [!NOTE]
> **`[Experimental]`（实验性，Tier 3）** — `vsag::rpt_partition` 是纯 C++ 数据切分辅助函数，并非可通过工厂创建的检索索引。若需要自带粗分桶路由、量化与持久化的可检索分区索引，请直接使用 **[IVF](ivf.md)**（`"ivf"`）。

| 能力项 | 取值 |
| --- | --- |
| C++ 公开头文件 | `include/vsag/utils.h`（`vsag::rpt_partition`、`vsag::RPTPartitionParams`） |
| 层级 / 状态 | Tier 3 — `[Experimental]` |
| 输入数据要求 | 行优先 `const float*` 连续数组（`n * d` 个元素，`n <= 2^32 - 1`，由调用方持有） |
| 适用几何空间 | 欧氏空间（`l2`）；若下游使用 `cosine` 相似度，调用前请先对输入向量做 L2 归一化 |
| 容量硬保证（`n > 0`） | 固定产出 `K = ceil(n / bucket_size)` 个分桶，每桶恰好含 `floor(n / K)` 或 `ceil(n / K)` 个行下标 |
| 可运行示例 | `examples/cpp/601_utils_rpt_partition.cpp` |

## 适用场景与选型边界

- **使用 `vsag::rpt_partition`**：需要将大规模 `float32` 向量预切分为容量严格受控（单桶 `<= bucket_size`，且 `n >= bucket_size` 时最大桶不超过最小桶的 2 倍）且比随机哈希具有更高欧氏局部性的行下标分桶。
- **改选 [IVF](ivf.md)（`"ivf"`）**：需要直接构建并持久化支持 K-Means 或 GNO-IMI 分桶路由、量化压缩与在线检索的倒排分区索引。
- **改选 [HGraph](hgraph.md)（`"hgraph"`）**：无需外部预分片，直接在单张分层近邻图内完成高召回检索。

## 快速示例

```cpp
#include <vsag/vsag.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    vsag::init();
    constexpr uint64_t dim = 32;
    constexpr uint64_t num_vectors = 250;
    std::vector<float> data(num_vectors * dim, 0.5F);
    for (uint64_t i = 0; i < num_vectors; ++i) {
        data[i * dim] = static_cast<float>(i);
    }

    vsag::RPTPartitionParams params;
    params.bucket_size = 64;
    params.max_depth = 64;
    params.seed = 42;

    auto res = vsag::rpt_partition(dim, num_vectors, data.data(), params);
    if (!res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    const auto& partitions = res.value();
    std::cout << "partitions=" << partitions.size()
              << " bucket0_size=" << partitions[0].size() << "\n";
    return 0;
}
```

## 参数与函数签名

函数与结构体声明位于 `include/vsag/utils.h`：

```cpp
#include <vsag/utils.h>

// 标准库 std::vector 返回值重载：
// tl::expected<std::vector<std::vector<int64_t>>, vsag::Error>
// vsag::rpt_partition(uint64_t d, uint64_t n, const float* x,
//                     const vsag::RPTPartitionParams& params);

// 接入 VSAG Allocator 内存统计的重载（allocator 生命周期须长于返回结果）：
// tl::expected<vsag::RPTPartitionResult, vsag::Error>
// vsag::rpt_partition(uint64_t d, uint64_t n, const float* x,
//                     const vsag::RPTPartitionParams& params,
//                     vsag::Allocator* allocator);
```

| 参数 / 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `d` | `uint64_t` | 必填 | 向量维度（必须 `> 0`）。 |
| `n` | `uint64_t` | 必填 | 向量条数（`0` 返回空结果；上限为 `2^32 - 1`）。 |
| `x` | `const float*` | 必填 | 行优先存放的 `n * d` 浮点缓冲区，由调用方持有，函数不修改也不保留该指针。 |
| `params.bucket_size` | `uint64_t` | `1000` | 目标单桶容量上限 `L`（必须 `> 0`）；每个输出分桶最多包含 `L` 个行下标。 |
| `params.max_depth` | `uint64_t` | `64` | 树递归深度上限（设为 `0` 时跳过投影切分，直接按初始下标顺序均分连续块）。 |
| `params.seed` | `uint64_t` | `0` | 确定性随机种子；需要生成彼此独立的随机分区时请更换不同 `seed`。 |
| `allocator` | `Allocator*` | 可选 | 仅五参数重载：非空 VSAG 分配器，用于托管外层与内层返回容器的内存分配。 |

返回结果中每个内层数组存放对应分桶向量在 `x` 中的 `int64_t` 行下标（范围 `[0, n)`）。

## 容量保证与工作原理

当 `n > 0`、目标桶上限 `L = params.bucket_size` 时，记 `K = ceil(n / L)`。无论数据分布、重复向量比例或随机种子如何，`vsag::rpt_partition` 在构造上始终满足：

- **精确分桶数量**：恰好生成 `K` 个非空分区；
- **严格容量上下界**：每个分区包含 `floor(n / K)` 或 `ceil(n / K)` 个行下标（绝不超过 `L`；当 `n >= L` 时不少于 `floor(L / 2)`，最大桶与最小桶的元素数之比不超过 `2`）。

对于包含 `n_node` 个点、目标产出 `k = ceil(n_node / L)` 个叶子的树节点（记 `n_node = q * k + r`），算法由 `(params.seed, 节点位置)` 哈希派生出确定性随机投影方向，计算内积投影后通过 `std::nth_element` 将 `ceil(k / 2)` 个叶子对应的 `q * ceil(k / 2) + min(r, ceil(k / 2))` 个点划入左子树。投影并列时按行下标稳定打破平局（`NaN` 排在末尾）。除输入 `x` 外，额外工作内存仅为 `8 * n + 4 * d` 字节（`n` 个 32 位下标、`n` 个投影浮点值与 `d` 维方向向量），全程零向量拷贝。

## 约束与错误码

- **余弦相似度预处理**：随机内积投影假设欧氏几何且不会归一化输入；若下游使用 `cosine` 度量，请在调用 `rpt_partition` 前先对每条输入向量做 L2 归一化。
- **种子独立性**：由于节点投影方向由 `(seed, 节点位置)` 唯一决定，仅修改 `n` 或 `bucket_size` 仍会复用上层投影方向；需要独立随机划分时请传入不同 `seed`。

| 非法输入条件 | 返回错误码 |
| --- | --- |
| `d == 0` 或 `params.bucket_size == 0` | `ErrorType::INVALID_ARGUMENT` |
| `n > 0` 且 `x == nullptr` | `ErrorType::INVALID_ARGUMENT` |
| `n > 2^32 - 1`（超出 `UINT32_MAX`） | `ErrorType::INVALID_ARGUMENT` |
| 五参数重载传入 `allocator == nullptr` | `ErrorType::INVALID_ARGUMENT` |

<a id="benchmark-input"></a>

## 基准测试输入

基准工具 `rpt_bench` 的 `--bucket_sizes`（`-L`）选项接收逗号分隔的正整数列表（`[1, UINT64_MAX]`，数字前后允许空白字符）；空项或非法格式会在加载数据集前直接报错并指出错误项。
