<!-- vsag-doc
tier: 3
category: guide
status: specialized
languages: cpp
-->

# 聚类基准（`cluster_benchmark`）

`cluster_benchmark` 在同一批向量上比较 IVF 的两种训练方式 `kmeans` 与 `balanced_kmeans`：报告簇大小的均匀程度、聚类损失、训练时间，以及训练器分配的峰值内存；加上 `--ivf` 时，它会分别用两种训练方式构建 IVF 索引并执行检索。

聚类比较使用固定种子，`balanced_kmeans` 每次得到完全相同的结果。`kmeans` 按索引构建时的方式运行，各块的累加和按完成顺序合并，所以它的数字在不同运行之间略有差异。`--ivf` 的构建走公开接口，该接口不接受种子。

均衡训练器的原理见 [IVF：均衡 k-means 训练](../indexes/ivf.md#均衡-k-means-训练)，用本工具测得的数字见[实测结果](#实测结果)。

## 构建

```bash
VSAG_ENABLE_TOOLS=ON make release
# 产物：./build-release/tools/cluster_benchmark/cluster_benchmark
```

## 聚类对比

```bash
# 均匀、偏斜、不能整除三种合成数据，两种训练方式
./build-release/tools/cluster_benchmark/cluster_benchmark --dataset suite \
    --count 100000 --dim 64 -k 256 --threads 32

# 分量相互重叠的偏斜混合
./build-release/tools/cluster_benchmark/cluster_benchmark --dataset skewed --spread 0.5 \
    --count 100000 --dim 64 -k 256 --threads 32

# 取 ann-benchmarks 文件的前 262144 条向量，按 IVF 的规模测试
./build-release/tools/cluster_benchmark/cluster_benchmark \
    --dataset sift-128-euclidean.hdf5 --count 262144 -k 4096 --threads 32
```

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--dataset` | `suite` | `uniform`、`skewed`、`indivisible`、`suite`（三者全部），或 `.hdf5`（ann-benchmarks 的 `train` 部分）、`.fvecs` 文件 |
| `--count` | `100000` | 向量数（合成数据），或从文件读取的最大条数 |
| `--dim` | `64` | 合成数据的维度 |
| `-k`、`--clusters` | `256` | 簇数（IVF 桶数） |
| `--iterations` | `25` | 两种训练方式的 Lloyd 迭代次数 |
| `--threads` | `16` | 共享线程池的线程数 |
| `--seed` | `2870` | 数据与两种训练方式的随机种子 |
| `--algorithms` | `kmeans,balanced_kmeans` | 要运行的训练方式 |
| `--candidates` | `16` | `balanced_kmeans`：每条向量记住的簇数 |
| `--init` | `random` | `balanced_kmeans`：初始化方式，`random` 或 `kmeans++` |
| `--epsilon` | `1e-4` | `balanced_kmeans`：拍卖容差，相对代价差 |
| `--work-budget` | `1` | `balanced_kmeans`：每次分配工作量上限的倍数；`inf` 永不切换到两级分解，`0` 总是切换 |
| `--spread` | `4` | 偏斜数据：混合分量中心所在立方体的半宽（噪声为 0.25） |
| `--duplicates` | `0.05` | 偏斜数据：重复 8 条热点向量之一的行所占比例 |
| `--json` | 无 | 同时把结果写入该文件 |

合成数据集分别为：`uniform`，在 `[0, 1)^dim` 中均匀分布；`skewed`，64 个按 Zipf 权重（指数 1.2）混合的高斯分量，中心在 `[-spread, spread]^dim` 中均匀分布，外加重复的热点向量；`indivisible`，向量数比 `k` 的整数倍多 `k / 2` 的均匀数据。

输出的每一行对应一种训练方式：

| 列 | 含义 |
| --- | --- |
| `min`、`max`、`mean`、`std`、`CV` | 簇大小及其变异系数（`std / mean`） |
| `loss (MSE)` | 每条向量到其中心的均方距离 |
| `time (s)` | 训练时间 |
| `peak MiB` | 训练器通过 VSAG 分配器分配的内存峰值，不含输入向量 |
| `bids/n`、`rescored` | `balanced_kmeans`：每条向量的拍卖出价次数，以及重新打分的向量数 |
| `path` | `balanced_kmeans`：`flat`，或工作量上限触发两级分解时为 `two-level` |

## IVF 对比

加上 `--ivf` 时，工具读取 ann-benchmarks 文件（`train`、`test` 与 `neighbors`），用公共 API为每种训练方式各构建一个 IVF 索引，并在多个 `scan_buckets_count` 取值下检索：

```bash
./build-release/tools/cluster_benchmark/cluster_benchmark --ivf \
    --dataset sift-128-euclidean.hdf5 --metric l2 -k 4096 --scan 8,16,32,64 --threads 32
```

它报告构建时间、`GetStats()` 给出的桶大小、相对文件中真值的 recall@10、每秒查询数，以及平均每次查询的距离计算次数（随被扫描桶中的向量数增长）。

在有多个 NUMA 节点的机器上，请把它限定在一个节点上运行（`numactl --cpunodebind=0 --membind=0 ./build-release/...`）。否则两个索引的内存可能落在不同节点上，二者 QPS 的差距会超出距离计算次数所能解释的范围。

## 实测结果

聚类对比使用一个 NUMA 节点上的 32 个线程，迭代 25 轮。损失为向量到所属质心的均方距离，峰值内存为训练器在输入之外分配的内存。每一行取三次运行中时间居中的那一次。

| 数据（`n x d`，`k`） | 训练方式 | 簇大小 | CV | 损失 | 时间 | 峰值内存 |
| --- | --- | --- | --- | --- | --- | --- |
| 均匀（100,000 x 64，256） | `kmeans` | 334–464 | 0.050 | 4.5992 | 0.99 s | 64.4 MiB |
| | `balanced_kmeans` | 390–391 | 0.001 | 4.6001 | 0.85 s | 19.0 MiB |
| 不能整除（99,968 x 64，256） | `kmeans` | 328–444 | 0.047 | 4.5963 | 0.96 s | 64.4 MiB |
| | `balanced_kmeans` | 390–391 | 0.001 | 4.5971 | 0.86 s | 19.0 MiB |
| 偏斜、重叠（100,000 x 64，256） | `kmeans` | 5–1327 | 0.393 | 3.5829 | 0.98 s | 64.4 MiB |
| | `balanced_kmeans` | 390–391 | 0.001 | 3.7468 | 3.96 s | 19.0 MiB |
| 偏斜、分离且含重复（100,000 x 64，256） | `kmeans` | 2–811 | 0.526 | 3.5804 | 0.98 s | 64.4 MiB |
| | `balanced_kmeans`（两级） | 390–391 | 0.001 | 19.2413 | 4.24 s | 41.8 MiB |
| SIFT1M 前 262,144 条（128，4096） | `kmeans` | 1–355 | 0.525 | 43694 | 54.6 s | 1027 MiB |
| | `balanced_kmeans` | 64–64 | 0 | 43818 | 13.9 s | 60.4 MiB |
| GloVe-100 前 262,144 条（100，4096） | `kmeans` | 1–733 | 1.297 | 21.370 | 40.0 s | 1027 MiB |
| | `balanced_kmeans` | 64–64 | 0 | 21.145 | 22.6 s | 59.9 MiB |
| 偏斜、重叠（262,144 x 128，4096） | `kmeans` | 1–1698 | 1.305 | 6.9021 | 53.6 s | 1027 MiB |
| | `balanced_kmeans`（两级） | 64–64 | 0 | 6.9825 | 32.8 s | 96.2 MiB |

偏斜数据集是 Zipf 加权的高斯混合。“分离”把 64 个分量放得很远，许多小分量必须共用簇，并且有 5% 的行重复8 条热点向量。

- 均衡训练器的簇大小在所有数据集上都是精确的。普通 k-means 的最大簇是均值的 1.1 到 26.5 倍，在 4096个簇时还会留下只有一条向量的簇。
- 速度并非来自播种方式：改用 `--init kmeans++` 时，均衡训练器在 SIFT 上用时 13.2 s，损失高 0.05%。

IVF 对比使用完整的 SIFT1M（`l2`）与 GloVe-100（`cosine`）文件、4096 个桶和 `fp32` 编码构建索引，再用一个NUMA 节点上的 32 个线程，在 `scan_buckets_count` 为 16 / 64 / 128 时检索。每一行取三次运行中构建时间居中的那一次。

| 数据 | 训练方式 | 构建 | 桶大小 | Recall@10 | 每次查询的距离计算 | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| SIFT1M | `kmeans` | 65.6 s | 1–1861 | 0.836 / 0.971 / 0.993 | 5256 / 19491 / 37355 | 125k / 38.4k / 20.8k |
| | `balanced_kmeans` | 27.9 s | 244–245 | 0.826 / 0.971 / 0.992 | 4149 / 16175 / 32061 | 148k / 45.8k / 23.9k |
| GloVe-100 | `kmeans` | 56.0 s | 0–2766 | 0.777 / 0.900 / 0.939 | 12137 / 44194 / 83099 | 79.4k / 24.5k / 13.3k |
| | `balanced_kmeans` | 44.5 s | 288–289 | 0.698 / 0.854 / 0.907 | 4991 / 19451 / 38512 | 142k / 45.1k / 23.8k |

查询与数据同分布，因此普通 k-means 下被探测的桶比平均桶更大。`scan_buckets_count` 相同时，它在 SIFT 上多做17% 到 27% 的距离计算，在 GloVe 上做 2.2 到 2.4 倍，并在 GloVe 上换来更高的召回率。吞吐相近时，均衡索引的召回率持平或更高（GloVe：0.907 @ 23.8k QPS，普通 k-means 为 0.900 @ 24.5k；SIFT：0.992 @ 23.9k，普通 k-means 为 0.993 @ 20.8k）。
