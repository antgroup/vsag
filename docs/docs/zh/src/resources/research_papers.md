<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# 科研论文

本页介绍已集成到 VSAG 中的相关学术论文，并给出对应的索引或功能文档入口。

## 1. Effective and General Distance Computation for Approximate Nearest Neighbor Search [[ICDE'25]](https://arxiv.org/abs/2404.16322)

在高维近似 K 最近邻（AKNN）检索中，距离计算占据了主要查询耗时。以 ADSampling 为代表的投影方法在距离近似与误差校正两个阶段都依赖随机投影，在不同数据分布下的精度和通用性受限。

本文利用数据分布构造正交投影以改进距离估计，并采用独立的数据驱动流程完成距离误差校正，实现近似与校正的解耦。在真实数据集上的实验表明，该方法在取得更高召回率的同时，相比 ADSampling 获得了 1.6 至 2.1 倍的查询加速。

> 已作为 BSA 渐进式精排能力集成到 VSAG 中，用于减少磁盘索引的高精度向量读取量，参见[磁盘与低内存检索](../scenarios/disk_search.md)。

## 2. VSAG: An Optimized Search Framework for Graph-based Approximate Nearest Neighbor Search [[VLDB'25]](https://arxiv.org/abs/2503.17911)

基于图的近似最近邻检索（ANNS）在生产环境中常受制于随机访存延迟、距离计算开销，以及手动调参需要反复重建索引的高昂成本。

本文系统介绍了在蚂蚁集团生产环境部署的 VSAG 检索框架，包含三项核心技术：

- 通过软件预取与缓存友好的向量内存布局降低图遍历时的 L3 缓存未命中率；
- 支持无需重建索引的在线自动参数调优；
- 结合现代硬件 SIMD 指令集、标量量化与低精度粗筛加速距离计算。

在真实数据集上，VSAG 在同等召回率下相比 HNSWlib 最高可获得 4 倍查询吞吐提升。

> 已实现在 [HGraph](../indexes/hgraph.md) 中，在线调优能力通过 [`Tune`](../tuning/diagnostics.md#在线调优) 接口启用（早期称为 ELP Optimizer，对应 `use_elp_optimizer` 配置键）。

## 3. EnhanceGraph: A Continuously Enhanced Graph-based Index for High-dimensional Approximate Nearest Neighbor Search [[TKDE]](https://ieeexplore.ieee.org/document/11663430)

静态邻近图索引在生命周期内会产生大量构建日志与查询日志，但传统图索引并未利用这些信号。

EnhanceGraph 将两类日志整合进辅助**共轭图**（conjugate graph）结构中以改善检索质量：

- 针对查询日志，共轭图记录从局部最优节点指向全局最近邻的跨区边，帮助搜索跳出局部极值；
- 针对构建日志，共轭图保留邻近图裁边阶段被剪除的关键边，补偿 top-`k` 扩展时的近邻召回。

在公开与工业数据集上，EnhanceGraph 在不增加搜索延迟的前提下显著提升困难查询的召回率（最高从 41.74% 提升至 93.42%）。

> 已集成到 HGraph 中，可通过 [`use_conjugate_graph`](../indexes/enhance_graph.md) 参数启用。

## 4. SINDI: an Efficient Index for Approximate Maximum Inner Product Search on Sparse Vectors [[arXiv]](https://arxiv.org/abs/2509.08395)

稀疏向量最大内积检索（MIPS）是检索增强生成（RAG）多路召回的关键环节。现有倒排与图算法在生产中常受限于重复的文档 ID 查找、对原始稀疏向量的随机访存，以及压缩稀疏格式难以发挥 SIMD 向量化优势。

本文提出稀疏倒排非冗余距离索引（SINDI），结合了三项改进：

- 利用 SIMD 批量累加内积，消除重复的标识符查找；
- 用倒排表顺序扫描替代对原始向量的随机内存访问，降低访存延迟；
- 按幅值剪枝仅保留高权重非零词项，在保持召回精度的同时提高查询吞吐。

在 MS MARCO 数据集上，当 Recall@50 超过 99% 时，SINDI 的单线程 QPS 达到 SEISMIC 与 PyANNs 的 4.2 至 26.4 倍。

> 已作为稀疏索引集成到 VSAG 中，推荐使用 [`sindi_v2`](../indexes/sindi_v2.md)（同时保留旧版 [`sindi`](../indexes/sindi.md)）。
