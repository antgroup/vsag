<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# Sparse Vector Search

Sparse vector search retrieves documents encoded as variable-length `(term_id, weight)` pairs from lexical BM25 scorers or learned sparse models such as SPLADE and BGE-M3. Start with [SINDI_V2](../indexes/sindi_v2.md) (`"sindi_v2"`), which evaluates inner-product similarity (`distance = 1 - inner_product`) over a term-first inverted layout for both in-memory and disk-backed deployments.

| At a glance | Details |
| --- | --- |
| Recommended default | [SINDI_V2](../indexes/sindi_v2.md) (`"sindi_v2"`) |
| Legacy index | [SINDI](../indexes/sindi.md) (`"sindi"`, `[Legacy]`) |
| Required `dtype` / `metric_type` | `"sparse"` / `"ip"` |
| Distance formula | `1 - inner_product` (ascending sort; values are negative when `inner_product > 1`) |
| Languages | C++17+ (`vsag::SparseVector`), Python 3.10+ (`pyvsag` CSR arrays), and [C API](../guide/c_api.md) |
| Related | [Filtering and Hybrid Search](../advanced/filtered_search.md), [Query Modes](query_modes.md), [Extra Info](../advanced/extra_info.md) |

## Why SINDI_V2 is the default

Both `"sindi_v2"` and `"sindi"` group documents into fixed-size windows (`window_size`) and score postings by inner product, but they organize persisted inverted lists differently:

| Capability | [SINDI_V2](../indexes/sindi_v2.md) (`"sindi_v2"`) | [SINDI](../indexes/sindi.md) (`"sindi"`, `[Legacy]`) |
| --- | --- | --- |
| Postings layout | Term-first: stores only non-empty windows per term and reads only queried terms. | Window-first: serializes all term lists window by window in memory. |
| Posting I/O (`term_io`) | In-memory (`memory_io`) or disk-backed (`buffer_io`, `mmap_io`, `async_io`, `reader_io`). | In-memory only (no disk-backed posting I/O). |
| Rerank I/O (`rerank_io`) | In-memory (`block_memory_io`) or disk-backed (`buffer_io`, `mmap_io`, `async_io`, `reader_io`). | In-memory forward store only. |
| Hybrid memory and disk storage | [Place postings and rerank vectors on different backends](../indexes/sindi_v2.md#hybrid-memory-and-disk-storage). | Both stay in memory. |
| Persistence | `SerializeStreaming` / `Index::Load` and `Serialize` / `Deserialize`. | `SerializeStreaming` / `Index::Load` and `Serialize` / `Deserialize`. |
| Extra Info payload | Supported (`extra_info_size > 0`). | Unsupported (`extra_info_size > 0` fails with `INVALID_ARGUMENT`). |

Use `"sindi_v2"` for new indexes. To migrate a `"sindi"` snapshot, rebuild from the original sparse vectors and review the [migration notes](../indexes/sindi_v2.md#migrating-from-sindi).

## Minimal working example

### Python (`pyvsag`)

`pyvsag` accepts sparse batches in Compressed Sparse Row (CSR) format (`index_pointers`, `indices`, `values`):

```python
import json
import numpy as np
import pyvsag

# Three sparse documents in CSR format: row i spans indices[ptrs[i] : ptrs[i + 1]].
index_pointers = np.array([0, 3, 7, 10], dtype=np.uint32)
indices = np.array([0, 3, 12, 1, 2, 12, 25, 0, 1, 2], dtype=np.uint32)
values = np.array(
    [1.0, 2.0, 0.4, 1.5, 1.0, 0.8, 3.0, 0.8, 0.9, 1.1], dtype=np.float32
)
ids = np.array([1001, 1002, 1003], dtype=np.int64)

build_params = json.dumps({
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 128,
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": "fp16",
        "use_reorder": True,
        "rerank_type": "fp32",
        "term_io": {"type": "memory_io"},
        "rerank_io": {"type": "block_memory_io"},
    },
})

index = pyvsag.Index("sindi_v2", build_params)
failed_ids = index.build(
    index_pointers=index_pointers, indices=indices, values=values, ids=ids
)
assert failed_ids == []

# Sparse knn_search accepts 1 or more CSR query rows and returns (num_queries, k) arrays.
q_ptrs = np.array([0, 2, 4], dtype=np.uint32)
q_indices = np.array([0, 3, 1, 25], dtype=np.uint32)
q_values = np.array([1.0, 1.5, 1.0, 2.0], dtype=np.float32)
search_params = '{"sindi_v2": {"n_candidate": 50, "query_prune_ratio": 0.0}}'

res_ids, res_dists = index.knn_search(
    index_pointers=q_ptrs,
    indices=q_indices,
    values=q_values,
    k=2,
    parameters=search_params,
)
for q_idx in range(res_ids.shape[0]):
    print(f"query {q_idx}: ids={res_ids[q_idx].tolist()} dists={res_dists[q_idx].tolist()}")

index.save("sindi_v2.index")
reloaded = pyvsag.Index("sindi_v2", build_params)
reloaded.load("sindi_v2.index")
```

For sparse HDF5 evaluation datasets, `python/pyvsag/sparse.py` provides `load_sparse_hdf5` and `decode_sparse_bytes`. See `examples/python/109_index_sindi.py` and `examples/python/110_index_sindi_sq8_dmq_reorder.py` for dictionary-to-CSR conversion helpers.

### C++

In C++, each element is a `vsag::SparseVector` (`len_`, `ids_`, `vals_` in `include/vsag/dataset.h`) attached via `Dataset::SparseVectors(...)`:

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int
main() {
    vsag::init();

    // Three sparse documents with ascending, unique uint32_t term IDs per document.
    std::vector<int64_t> ids = {1001, 1002, 1003};
    std::vector<uint32_t> doc0_ids = {0, 3, 12};
    std::vector<float> doc0_vals = {1.0F, 2.0F, 0.4F};
    std::vector<uint32_t> doc1_ids = {1, 2, 12, 25};
    std::vector<float> doc1_vals = {1.5F, 1.0F, 0.8F, 3.0F};
    std::vector<uint32_t> doc2_ids = {0, 1, 2};
    std::vector<float> doc2_vals = {0.8F, 0.9F, 1.1F};

    std::vector<vsag::SparseVector> base_vecs = {
        {static_cast<uint32_t>(doc0_ids.size()), doc0_ids.data(), doc0_vals.data()},
        {static_cast<uint32_t>(doc1_ids.size()), doc1_ids.data(), doc1_vals.data()},
        {static_cast<uint32_t>(doc2_ids.size()), doc2_ids.data(), doc2_vals.data()},
    };

    const std::string build_params = R"({
        "dtype": "sparse",
        "metric_type": "ip",
        "dim": 128,
        "index_param": {
            "term_id_limit": 30000,
            "window_size": 50000,
            "doc_prune_ratio": 0.1,
            "use_quantization": "fp16",
            "use_reorder": true,
            "rerank_type": "fp32",
            "term_io": {"type": "memory_io"},
            "rerank_io": {"type": "block_memory_io"}
        }
    })";
    auto index = vsag::Factory::CreateIndex("sindi_v2", build_params).value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(static_cast<int64_t>(base_vecs.size()))
                    ->Ids(ids.data())
                    ->SparseVectors(base_vecs.data())
                    ->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << "Build failed: " << built.error().message << "\n";
        return 1;
    }

    std::vector<uint32_t> q_ids = {0, 3};
    std::vector<float> q_vals = {1.0F, 1.5F};
    vsag::SparseVector query_vec{static_cast<uint32_t>(q_ids.size()), q_ids.data(), q_vals.data()};

    auto query = vsag::Dataset::Make()->NumElements(1)->SparseVectors(&query_vec)->Owner(false);
    const std::string search_params =
        R"({"sindi_v2": {"n_candidate": 50, "query_prune_ratio": 0.0, "term_prune_ratio": 0.0}})";
    auto res = index->KnnSearch(query, /*k=*/2, search_params).value();
    for (int64_t i = 0; i < res->GetDim(); ++i) {
        std::cout << "id=" << res->GetIds()[i]
                  << " distance=" << res->GetDistances()[i] << "\n";
    }

    {
        std::ofstream out("sindi_v2.streaming", std::ios::binary);
        if (auto saved = index->SerializeStreaming(out); !saved.has_value()) {
            std::cerr << "SerializeStreaming failed: " << saved.error().message << "\n";
            return 1;
        }
    }
    std::ifstream in("sindi_v2.streaming", std::ios::binary);
    auto reloaded = vsag::Index::Load(in).value();
    auto res2 = reloaded->KnnSearch(query, /*k=*/2, search_params).value();
    std::cout << "reloaded hits=" << res2->GetDim() << "\n";
    return 0;
}
```

See `examples/cpp/109_index_sindi.cpp` for an additional C++ sparse dataset setup example.

### Disk-backed postings with in-memory reranking

When the inverted lists exceed available RAM, offload term postings on load via a file-backed `term_io` (`"buffer_io"`, `"mmap_io"`, or `"async_io"`) while keeping `rerank_io` in memory (`"block_memory_io"`):

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": 250000,
        "window_size": 50000,
        "use_quantization": true,
        "use_reorder": true,
        "rerank_type": "fp16",
        "posting_cache_capacity_bytes": 268435456,
        "term_io": {
            "type": "async_io",
            "file_path": "/var/lib/vsag/sindi_v2.terms"
        },
        "rerank_io": {
            "type": "block_memory_io"
        }
    }
}
```

If you also move `rerank_io` to a file-backed backend and omit its `file_path`, VSAG writes rerank vectors to `<term_io.file_path>.rerank`.

## Tuning accuracy, memory, and latency

### Build parameters (`index_param`)

| Parameter | Type | Default | Effect and guidance |
| --- | --- | --- | --- |
| `term_id_limit` | int | `1000000` | Vocabulary upper bound in `(0, 50000000]`. Allow your largest term ID (`>= max_term_id`). |
| `remap_term_ids` | bool | `false` | Compacts sparse or hashed 32-bit term IDs into dense internal IDs bounded by `term_id_limit`. |
| `window_size` | int | `50000` | Documents per window (`[10000, 60000]`), sized to fit per-window distance scratch in CPU cache. |
| `doc_prune_ratio` | float | `0.0` | Fraction `[0.0, 1.0)` of lowest-weight document mass dropped from postings during build. |
| `term_prune_ratio` | float | `0.0` | Fraction `[0.0, 1.0)` of lowest-weight postings permanently trimmed per term per window during `Build`. |
| `term_retain_threshold` | uint64 | `0` | Build-time posting cap per term across windows (`0` disables). Pair build pruning with `use_reorder: true`. |
| `use_quantization` | bool or string | `false` | Posting value format: `false` (FP32), `"fp16"` (2x smaller, no calibration), or `true` (SQ8, 4x smaller). |
| `use_reorder` | bool | `false` | Stores a forward copy of unpruned vectors to rescore coarse candidates and recover pruning/quantization loss. |
| `rerank_type` | string | `"fp32"` | Forward-store format when `use_reorder: true`: `"fp32"`, `"fp16"`, or `"dmq8"` (8-bit codebook compression; disables `Add`). |
| `immutable` | bool | `false` | Compacts windows during `Build` to lower peak memory and disables incremental `Add`. |

### Search parameters (`{"sindi_v2": {...}}`)

| Parameter | Type | Default | Effect and guidance |
| --- | --- | --- | --- |
| `n_candidate` | int | `0` | Coarse candidate pool size. `0` uses `500 * k`; set an explicit value in `[k, 500 * k]` (such as `100`–`500`) to bound rerank cost. |
| `query_prune_ratio` | float | `0.0` | Skips the lowest-weight fraction `[0.0, 1.0)` of query terms. Values `0.05`–`0.2` cut latency on long queries. |
| `term_prune_ratio` | float | `0.0` | Skips the lowest-value tail `[0.0, 1.0)` of each scanned posting list at query time. |
| `term_retain_threshold` | uint64 | `0` | Caps scanned postings per term to `max(1, floor(threshold / window_count))` per window (`0` disables). |
| `filter_callback_limit` | uint64 | `0` | Caps user `Filter::CheckValid` calls per filtered query (`0` disables); returns partial matches once reached. |
| `timeout_ms` | int | omitted | Soft elapsed-time budget in milliseconds over window scans. Root-level `"threshold"` also filters KNN distances. |

## Constraints and pitfalls

- **Strictly `"dtype": "sparse"` and `"metric_type": "ip"`**: Both `sindi_v2` and `sindi` reject `l2`, `cosine`, and dense vector inputs. For BM25-style retrieval, store document-side term-frequency weights in base vectors and query-side IDF weights in query vectors.
- **`dim` does not size the vocabulary**: Top-level `dim` is optional for sparse indexes (defaulting to `4096`) and does not bound term IDs. Always size `term_id_limit` to your vocabulary (`>= max_term_id`), or enable `"remap_term_ids": true` when external term IDs have large gaps (keeping total distinct terms `<= term_id_limit`).
- **Unique, non-empty, sorted term IDs**: Each `SparseVector` (or CSR row) must have `len_ >= 1` and unique term IDs. Empty vectors are skipped into `failed_ids` on `Build`/`Add` and rejected on search; duplicate term IDs within one vector corrupt merge-scan reranking. Sort `ids_` in ascending order before insertion to avoid per-vector sorting overhead.
- **`term_io` backend names and snapshot incompatibility**: `term_io` accepts `"memory_io"`, `"reader_io"` (default), `"buffer_io"`, `"mmap_io"`, or `"async_io"` — passing `"block_memory_io"` to `term_io` fails validation (`"block_memory_io"` is valid on `rerank_io`). Snapshots written by `"sindi"` cannot be loaded into `"sindi_v2"`, and vice versa.
- **Negative distances and single-query C++ calls**: Because distance is `1 - inner_product`, unnormalized weights with `inner_product > 1` return negative distances (more negative is closer), whereas `RangeSearch` requires `radius >= 0.0`. C++ `KnnSearch` and `RangeSearch` require `query->NumElements(1)`; `pyvsag` `knn_search` loops over multi-row CSR queries and pads unfilled slots with `id = -1` and `+inf` (see [Query Modes](query_modes.md)).
