<!-- vsag-doc
tier: 2
category: api
status: specialized
languages: python
-->

# LangChain 集成

`pyvsag.langchain.VSAGVectorStore` 基于 `pyvsag.Index` 实现 LangChain 的
`VectorStore` 接口，仅支持稠密向量和同步操作。

## 安装

```bash
pip install "pyvsag[langchain]"
```

该 extra 安装 `langchain-core>=0.3.77,<2`；`pip install pyvsag`
不会安装 LangChain。未安装 extra 时导入 `pyvsag.langchain` 会抛出
`ImportError`，并提示上述安装命令。

集成遵循 [pyvsag 平台要求](pyvsag.md)，需要 CPython 3.10 或更高版本。
支持 `langchain-core` 0.3 系列中的 0.3.77 及更高版本，以及 1.x 系列。


## 快速开始

```python
from langchain_core.embeddings import DeterministicFakeEmbedding
from pyvsag.langchain import VSAGVectorStore

store = VSAGVectorStore.from_texts(
    ["HGraph 是图索引", "SQ8 压缩稠密向量"],
    DeterministicFakeEmbedding(size=64),  # 仅演示接口；随机向量无语义
    metadatas=[{"topic": "index"}, {"topic": "quantization"}],
    ids=["doc-1", "doc-2"],
)

store.similarity_search("图索引", k=1)
store.as_retriever(search_kwargs={"k": 1}).invoke("向量压缩")
```

标准 `VectorStore` 方法 `from_texts`、`from_documents`、`add_texts`、
`add_documents`、`get_by_ids`、`delete`、`similarity_search`、
`similarity_search_with_score`、`similarity_search_by_vector`、
`similarity_search_with_score_by_vector` 和 `as_retriever` 均遵循 LangChain
接口约定。

## 配置

```python
store = VSAGVectorStore(
    embedding,                                     # LangChain Embeddings
    index_type="hgraph",                           # hgraph、ivf、brute_force 等
    metric_type="l2",                              # l2、ip、cosine
    index_param={"max_degree": 32},                # 用于构造 pyvsag.Index
    search_params={"hgraph": {"ef_search": 100}},  # 传给 Index.knn_search()
)
```

- `index_param` 和 `search_params` 接受 dict 或 JSON 字符串。
- 索引在第一次非空 `add_texts()` 时创建，维度取自 embedding 且必须大于零。
- metadata 必须是映射或 `None`，非法条目会抛出 `TypeError`。
- `hgraph` 和 `brute_force` 有默认搜索参数；`ivf` 和 `lazy_hgraph` 必须显式传入
  `search_params`（例如 `{"ivf": {"scan_buckets_count": 16}}` 或
  `{"hgraph": {"ef_search": 100}}`）。
- `hgraph` 和 `lazy_hgraph` 的 `ef_search` 可在每次搜索时覆盖，默认值为
  `max(k, 100)`。
- `hgraph` 和 `lazy_hgraph` 以 `support_remove=true` 构建，`delete()` 和 upsert
  依赖该选项。

## ID 映射

LangChain 字符串 ID 映射为 store 内部的 `int64` ID，且永不复用。未提供 ID 时用
`uuid4()` 生成；同一批次内重复 ID 会抛出 `ValueError`。写入已存在的 ID 为
upsert：先加入新向量，再删除旧向量。`delete()` 忽略未知 ID，`delete(ids=None)`
删除全部文档。

delete 或 upsert 中删除失败时，对应文档保持不变，操作抛出 `RuntimeError`。
批量操作可能部分成功，可重试失败的 ID。尚未发布的向量不参与搜索，后续写操作
会重试清理。搜索会扩大候选范围，跳过失效向量。

## 分数语义

`similarity_search_with_score()` 返回 VSAG 原始距离，按升序排列：

| `metric_type` | 分数                       |
|---------------|----------------------------|
| `l2`          | 平方 L2 距离               |
| `ip`          | `1 - dot(query, document)` |
| `cosine`      | `1 - cosine_similarity`    |

分数未归一化，不能跨 metric 比较。详见[度量语义](core_concepts.md#度量语义)。

## 已知限制

- 仅支持稠密 `float32` embedding 与纯内存 IO（`memory_io` / `block_memory_io`），不支持稀疏向量（SINDI / SINDI_V2）、多向量索引（SIMQ / WARP）、FP16/BF16 输入及磁盘或自定义 IO 配置。
- Python 绑定不提供 Pyramid 索引所需的路径 metadata。
- 不支持 metadata 过滤、extra-info 载荷、MMR、范围/距离阈值搜索、IVF 桶路由模式（`disable_bucket_scan`）和原生异步：`filter`、`where_document`、`score_threshold`、`threshold`、`fetch_k`、`lambda_mult` 和 `similarity` 以外的搜索类型会抛出 `NotImplementedError`，异步方法使用 LangChain 的线程池回退，其他未知关键字参数忽略。
- `similarity_search_with_relevance_scores()` 会抛出 `NotImplementedError`。
- 文档正文、metadata 和 ID 映射保存在内存中；`store.index.save(path)` 只持久化
  VSAG 索引。
- 删除为 tombstone 机制，删除时不做 compaction（仅在写操作失败恢复时于内存中重建已提交快照）。
- 搜索和写操作串行化，以保证向量和文档映射一致。

## 示例

[`examples/python/111_langchain_vector_store.py`](https://github.com/antgroup/vsag/blob/main/examples/python/111_langchain_vector_store.py)
