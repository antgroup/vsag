<!-- vsag-doc
tier: 2
category: api
status: specialized
languages: python
-->

# LangChain Integration

`pyvsag.langchain.VSAGVectorStore` implements LangChain's `VectorStore` interface
on top of `pyvsag.Index`. Dense embeddings and synchronous operations only.

## Installation

```bash
pip install "pyvsag[langchain]"
```

The extra installs `langchain-core>=0.3.77,<2`; `pip install pyvsag`
does not install LangChain. Importing `pyvsag.langchain` without the extra raises
`ImportError` with this install command.

The integration follows the [pyvsag platform requirements](pyvsag.md), including
CPython 3.10 or later. It supports `langchain-core` 0.3.77 and later in the 0.3
series, as well as the 1.x series.

## Quick Start

```python
from langchain_core.embeddings import DeterministicFakeEmbedding
from pyvsag.langchain import VSAGVectorStore

store = VSAGVectorStore.from_texts(
    ["HGraph is a graph index", "SQ8 compresses dense vectors"],
    DeterministicFakeEmbedding(size=64),  # wiring demo; fake vectors carry no semantics
    metadatas=[{"topic": "index"}, {"topic": "quantization"}],
    ids=["doc-1", "doc-2"],
)

store.similarity_search("graph index", k=1)
store.as_retriever(search_kwargs={"k": 1}).invoke("vector compression")
```

The standard `VectorStore` methods — `from_texts`, `from_documents`,
`add_texts`, `add_documents`, `get_by_ids`, `delete`, `similarity_search`,
`similarity_search_with_score`, `similarity_search_by_vector`,
`similarity_search_with_score_by_vector` and `as_retriever` — follow LangChain's
contracts.

## Configuration

```python
store = VSAGVectorStore(
    embedding,                                     # LangChain Embeddings
    index_type="hgraph",                           # hgraph, ivf, brute_force, ...
    metric_type="l2",                              # l2, ip, cosine
    index_param={"max_degree": 32},                # used to construct pyvsag.Index
    search_params={"hgraph": {"ef_search": 100}},  # passed to Index.knn_search()
)
```

- `index_param` and `search_params` accept a dict or a JSON string.
- The index is built by the first non-empty `add_texts()`; the dimension comes
  from the embeddings and must be greater than zero.
- Metadata entries must be mappings or `None`; invalid entries raise `TypeError`.
- `hgraph` and `brute_force` have default search parameters. `ivf` and
  `lazy_hgraph` require `search_params` (for example
  `{"ivf": {"scan_buckets_count": 16}}` or `{"hgraph": {"ef_search": 100}}`).
- `ef_search` can be overridden per search on `hgraph` and `lazy_hgraph`; the
  default is `max(k, 100)`.
- `hgraph` and `lazy_hgraph` are built with `support_remove=true`; `delete()`
  and upsert rely on it.

## IDs

LangChain string IDs map to store-local `int64` IDs that are never reused. Missing
IDs are generated with `uuid4()`; duplicates within one batch raise `ValueError`.
Adding an existing ID is an upsert: the new vector is added, then the old one
removed. `delete()` ignores unknown IDs, and `delete(ids=None)` removes all
documents.

If removal fails during delete or upsert, the affected documents stay unchanged
and the operation raises `RuntimeError`. Batches may partially succeed; retry the
failed IDs. Unpublished vectors are excluded from search and retried for cleanup
on later writes. Searches expand the candidate count to skip stale vectors.

## Scores

`similarity_search_with_score()` returns the raw VSAG distance, sorted ascending:

| `metric_type` | Score                      |
|---------------|----------------------------|
| `l2`          | squared L2 distance        |
| `ip`          | `1 - dot(query, document)` |
| `cosine`      | `1 - cosine_similarity`    |

Scores are not normalized and are not comparable across metrics. See
[Metric Semantics](core_concepts.md#metric-semantics).

## Limitations

- Dense `float32` embeddings and in-memory IO (`memory_io` / `block_memory_io`)
  only; sparse vectors (SINDI / SINDI_V2), multi-vector indexes (SIMQ / WARP),
  FP16/BF16 inputs, and disk-backed or custom IO settings are not supported.
- Pyramid indexes require path metadata that the Python bindings do not provide.
- No metadata filtering, extra-info payloads, MMR, range/threshold search, IVF
  bucket-routing mode (`disable_bucket_scan`), or native async. `filter`,
  `where_document`, `score_threshold`, `threshold`, `fetch_k`, `lambda_mult` and
  search types other than `similarity` raise `NotImplementedError`; async
  methods use LangChain's thread-pool fallback; other unknown keyword arguments
  are ignored.
- `similarity_search_with_relevance_scores()` raises `NotImplementedError`.
- Document text, metadata and ID mappings are kept in memory.
  `store.index.save(path)` persists only the VSAG index.
- Removal is tombstone based; deletes do not compact (an in-memory rebuild is
  used only to recover committed state after a failed write).
- Searches and writes are serialized to keep vectors and document mappings consistent.

## Example

[`examples/python/111_langchain_vector_store.py`](https://github.com/antgroup/vsag/blob/main/examples/python/111_langchain_vector_store.py)
