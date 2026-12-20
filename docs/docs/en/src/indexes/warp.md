<!-- vsag-doc
tier: 2
category: index
status: specialized
languages: cpp
-->

# WARP

WARP is VSAG's exact multi-vector search index for late-interaction models such as ColBERT. It stores each document as a variable-length set of token embeddings and scores every stored document exhaustively with MaxSim distance.

| Capability | Value |
| --- | --- |
| Factory name | `"warp"` |
| Tier / Status | Tier 2 — Specialized |
| Supported `dtype` | `float32` (`Dataset::MultiVectors`), `float16` (`Dataset::Float16MultiVectors`) |
| Supported `metric_type` | `ip`, `l2` (`cosine` unsupported) |
| Base quantizers | `fp32`, `fp16`, `bf16`, `sq8_uniform`, `int8` |
| Operations | `Build`, `Train`, `Add`, `Remove` (`MARK_REMOVE` only), `KnnSearch`, `RangeSearch` (`fp32` / `bf16`), `CalcDistanceById` (`DatasetPtr`), `Clone` |
| Persistence | `SerializeStreaming` / `Index::Load` and `Serialize` / `Deserialize` |

## When to choose

- **Choose WARP** to compute exact MaxSim recall ground truth or to serve modest multi-vector collections (thousands of documents) where zero routing loss matters more than sub-linear latency.
- **Choose [SIMQ](simq.md)** for larger multi-vector collections under `"ip"` that need sub-linear two-stage representative-graph routing and MaxSim reranking; see [Multi-Vector Search](../scenarios/multi_vector_search.md).
- **Choose [BruteForce](brute_force.md)** when each item is represented by a single dense embedding rather than a token set.

## Quick start

Multi-vector dataset types (`vsag::MultiVector`, `vsag::MultiVector16`, and `Dataset::MultiVectorDim`) are currently C++-only (`include/vsag/dataset.h`). Place search options such as `"parallelism"` directly at the JSON root.

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 32;
    constexpr int64_t num_docs = 100;
    constexpr uint32_t tokens_per_doc = 6;

    std::vector<int64_t> ids(num_docs);
    std::vector<float> token_pool(num_docs * tokens_per_doc * dim, 0.1F);
    std::vector<vsag::MultiVector> docs(num_docs);
    for (int64_t i = 0; i < num_docs; ++i) {
        ids[i] = i;
        docs[i].len_ = tokens_per_doc;
        docs[i].vectors_ = token_pool.data() + i * tokens_per_doc * dim;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "ip",
        "dim": 32
    })";
    auto index_res = vsag::Factory::CreateIndex("warp", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_docs)
        ->Dim(dim)
        ->Ids(ids.data())
        ->MultiVectors(docs.data())
        ->MultiVectorDim(dim)
        ->Owner(false);
    if (auto res = index->Build(base); !res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    vsag::MultiVector query_mv{tokens_per_doc, token_pool.data()};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->MultiVectors(&query_mv)
        ->MultiVectorDim(dim)
        ->Owner(false);

    auto result = index->KnnSearch(query, /*topk=*/5, R"({"parallelism": 4})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Runnable examples

- Standalone multi-vector exact search: `examples/cpp/110_index_warp.cpp`.
- Side-by-side comparison with [SIMQ](simq.md): [Multi-Vector Search](../scenarios/multi_vector_search.md).

## Build parameters

Top-level common fields require positive integer `dim` (token dimensionality), `dtype` (`"float32"` or `"float16"`), and `metric_type` (`"ip"` or `"l2"`). `index_param` is optional and accepts **only** the four keys below; any other key (including single-vector BruteForce keys such as `precise_*`, `base_pq_dim`, `thread_count`, `store_raw_vector`, `use_attribute_filter`, or `use_residual`) fails validation with `invalid config param`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | Token storage codec: `fp32`, `fp16`, `bf16`, `sq8_uniform`, or `int8` (`fp16`, `sq8_uniform`, and `int8` calibrate during `Build` or `Train`). |
| `base_io_type` | string | `"block_memory_io"` | Token store IO backend: `block_memory_io`, `memory_io`, `buffer_io`, `async_io`, `uring_io`, `mmap_io`, or `reader_io`. |
| `base_file_path` | string | `"./default_file_path"` | Backing file path for disk-backed `base_io_type`; assign a distinct path per index. |
| `resize_increase_count_bit` | int | `10` | `log2` of capacity growth batch size (`[1, 31]`; `10` grows in 1024-document increments). |

- **Half-precision input (`dtype: "float16"`)**: populate `vsag::MultiVector16` rows containing IEEE 754 FP16 `uint16_t` bit patterns, attach them via `Dataset::Float16MultiVectors(...)`, and set `MultiVectorDim(dim)` across `Build`, `Add`, search, and `CalcDistanceById`.
- **Prefer `sq8_uniform` or `fp16` over `int8`**: for floating-point token inputs, use `sq8_uniform`, `fp16`, or `bf16` when compressing stored tokens.

## Search parameters

Write search parameters at the JSON root (for example `{"parallelism": 4}`), or under `"brute_force"`. **Do not** nest keys inside `{"warp": {...}}`—`"warp"` is not a recognized sub-object, so nested keys inside it are ignored.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `parallelism` | int | `1` | Intra-query worker threads scanning documents in parallel (`<= 0` clamps to `1`; requires an `Engine` thread-pool `Resource`). |
| `threshold` | float | unset | Finite root-level `KnnSearch` distance ceiling; documents with `distance > threshold` are discarded. |
| `enable_reorder`, `factor`, `timeout_ms`, `use_extra_info_filter` | bool / float / int / bool | `true` / `0.0` / unlimited / `false` | Accepted by the shared parser for compatibility, but unused by WARP (no reorder or extra-info store). |

## How it works

WARP appends variable-length multi-vector documents sequentially into a flat token store, storing each document's `uint32` token count followed by its encoded token embeddings. At query time, WARP decodes every live document passing optional ID filters and computes exact MaxSim distance: for each query token $q_i$, it selects the minimum token distance across all tokens $d_j$ in the document ($1 - \langle q_i, d_j \rangle$ under `"ip"` or $\|q_i - d_j\|^2$ under `"l2"`) and sums those minima over all query tokens. Smaller returned distances always indicate closer matches (`"ip"` distances can be negative when dot products exceed `1.0`). When created on an `Engine` with a thread pool and queried with `parallelism > 1`, WARP splits the document scan across worker threads and merges per-thread top-`k` heaps.

## Constraints and pitfalls

- **Root-level search JSON**: placing `"parallelism"` inside `{"warp": {"parallelism": 4}}` silently leaves `parallelism` at `1`; write `{"parallelism": 4}` at the JSON root instead.
- **Buffer ownership and non-empty documents**: every document and query must have `len_ >= 1` and `MultiVectorDim(dim)` equal to top-level `dim`. Pass `Owner(false)` whenever `vectors_` pointers borrow slices of a shared allocation, because `Owner(true)` calls `delete[]` on each element's `vectors_` pointer separately.
- **Single-query calls and distance scaling**: `KnnSearch`, `RangeSearch`, and `CalcDistanceById` (`DatasetPtr` overload) require `query->GetNumElements() == 1`. Because total MaxSim distance sums $|Q|$ per-token terms, scale `RangeSearch` `radius` and `KnnSearch` `threshold` proportionally to query token count $|Q|$.
- **Trained codecs disable `RangeSearch` and `Add` from empty**: `fp32` and `bf16` codecs allow `Add` on an empty index and `RangeSearch`, whereas `fp16`, `sq8_uniform`, and `int8` set `NEED_TRAIN` (requiring `Build` or `Train` first) and do not advertise `RangeSearch`.
- **Mutations and filtering**: `Remove` supports `RemoveMode::MARK_REMOVE` only (`FORCE_REMOVE` and `UpdateVector` return errors; duplicate IDs in `Add` return in `failed_ids`). Attribute filtering and `extra_info` are unavailable—use ID filters (`Bitset`, callback, `vsag::Filter`) instead; see [Filtering and Hybrid Search](../advanced/filtered_search.md). `EstimateMemory` assumes an average of 10 `fp32` tokens per document as a rough heuristic.
