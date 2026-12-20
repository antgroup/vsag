<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp
-->

# Multi-Vector Search

Late-interaction retrieval models such as ColBERT represent each document and query as a variable-length set of token vectors rather than a single pooled embedding, scoring relevance with MaxSim across token pairs. Start with [SIMQ](../indexes/simq.md) (`"simq"`) for sub-linear two-stage retrieval on production corpora, and use [WARP](../indexes/warp.md) (`"warp"`) for exact exhaustive MaxSim scoring on small collections or recall evaluations.

| At a glance | Details |
| --- | --- |
| Recommended default | [SIMQ](../indexes/simq.md) (`"simq"`) |
| Exact baseline | [WARP](../indexes/warp.md) (`"warp"`) |
| Dataset payload | `vsag::MultiVector` (`MultiVectors`) or `vsag::MultiVector16` (`Float16MultiVectors`) + `MultiVectorDim(dim)` |
| Supported `dtype` / `metric_type` | `"float32"` or `"float16"`; `"ip"` on `simq`, `"ip"` or `"l2"` on `warp` (`"cosine"` unsupported) |
| Languages | C++17+ only (`include/vsag/dataset.h`; not yet bound in `pyvsag`, C API, or TypeScript) |
| Related | [Filtering and Hybrid Search](../advanced/filtered_search.md), [Query Modes](query_modes.md), [RaBitQ x+y Split](../quantization/rabitq_split.md) |

## Choosing between SIMQ and WARP

Both indexes consume the same `Dataset` multi-vector payload, making it easy to benchmark approximate `simq` recall directly against exact `warp` results:

| Capability | [SIMQ](../indexes/simq.md) (`"simq"`) | [WARP](../indexes/warp.md) (`"warp"`) |
| --- | --- | --- |
| Search pipeline | Two-stage: representative-graph token routing (`coarse_k`) + MaxSim candidate reranking (`rerank_k`). | Exhaustive scan evaluating MaxSim over every stored document (`parallelism` threads). |
| Supported `metric_type` | `"ip"` only. | `"ip"` and `"l2"`. |
| Token storage & I/O | `fp32`, `fp16`, `bf16`, `sq8_uniform`, or static `rabitq_split`; defaults `base_io_type` to `"async_io"`. | `fp32`, `fp16`, `bf16`, or `sq8_uniform`; defaults `base_io_type` to `"block_memory_io"`. |
| Mutations | `Build`, `Add` (except after `SetImmutable` or with `rabitq_split`); no `Remove` or `UpdateVector`. | `Build`, `Add`, and `Remove` (`MARK_REMOVE` only); no `UpdateVector`. |
| Persistence | `Serialize` / `Deserialize` (`SetImmutable()` writes compact v4 format); no `SerializeStreaming`. | `Serialize` / `Deserialize` and `SerializeStreaming` / `Index::Load`. |
| Primary use case | Production late-interaction retrieval over medium-to-large multi-vector collections. | Small collections (thousands of documents) and exact MaxSim recall ground-truth generation. |

Multi-vector types (`vsag::MultiVector`, `vsag::MultiVector16`, and `Dataset::MultiVectorDim`) are currently C++-only. Python `pyvsag`, the [C API](../guide/c_api.md), and TypeScript bindings do not yet expose multi-vector datasets.

## Minimal working example

Each `vsag::MultiVector` (`include/vsag/dataset.h`) holds `len_` (number of tokens in that document or query) and `vectors_` (`len_ * dim` contiguous floats). The example below builds and queries an in-memory `"simq"` index, then swaps in `"warp"` on the same `base` and `query` datasets to compute exact MaxSim ground truth:

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int
main() {
    vsag::init();

    constexpr int64_t num_docs = 200;
    constexpr int64_t dim = 32;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> val_dist(0.0F, 1.0F);
    std::uniform_int_distribution<uint32_t> tok_dist(4, 16);

    std::vector<int64_t> ids(num_docs);
    std::vector<uint32_t> doc_lens(num_docs);
    uint64_t total_tokens = 0;
    for (int64_t i = 0; i < num_docs; ++i) {
        ids[i] = i;
        doc_lens[i] = tok_dist(rng);
        total_tokens += doc_lens[i];
    }

    // Store all document tokens in one flat buffer and borrow slices with Owner(false).
    std::vector<float> token_pool(total_tokens * static_cast<uint64_t>(dim));
    for (float& v : token_pool) {
        v = val_dist(rng);
    }
    std::vector<vsag::MultiVector> base_mvs(num_docs);
    float* cursor = token_pool.data();
    for (int64_t i = 0; i < num_docs; ++i) {
        base_mvs[i].len_ = doc_lens[i];
        base_mvs[i].vectors_ = cursor;
        cursor += static_cast<uint64_t>(doc_lens[i]) * static_cast<uint64_t>(dim);
    }

    auto base = vsag::Dataset::Make()
                    ->NumElements(num_docs)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->MultiVectors(base_mvs.data())
                    ->MultiVectorDim(dim)
                    ->Owner(false);

    const std::string simq_build_params = R"({
        "dtype": "float32",
        "metric_type": "ip",
        "dim": 32,
        "index_param": {
            "base_io_type": "memory_io",
            "quantization_type": "fp16",
            "init_cluster_ratio": 0.2,
            "max_cluster_size": 64,
            "split_start_idx": 32,
            "coarse_k": 8,
            "rerank_k": 50
        }
    })";
    auto simq = vsag::Factory::CreateIndex("simq", simq_build_params).value();
    if (auto built = simq->Build(base); !built.has_value()) {
        std::cerr << "SIMQ Build failed: " << built.error().message << "\n";
        return 1;
    }

    // Query with a 5-token multi-vector (NumElements must be 1).
    constexpr uint32_t query_tokens = 5;
    std::vector<float> query_buf(static_cast<uint64_t>(query_tokens) * dim);
    for (float& v : query_buf) {
        v = val_dist(rng);
    }
    vsag::MultiVector query_mv{query_tokens, query_buf.data()};
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->MultiVectors(&query_mv)
                     ->MultiVectorDim(dim)
                     ->Owner(false);

    auto approx = simq->KnnSearch(
        query, /*k=*/5, R"({"simq": {"coarse_k": 16, "rerank_k": 80}})").value();
    for (int64_t i = 0; i < approx->GetDim(); ++i) {
        std::cout << "simq id=" << approx->GetIds()[i]
                  << " distance=" << approx->GetDistances()[i] << "\n";
    }

    // 3-line swap to WARP on the same datasets for exact MaxSim ground truth:
    auto warp = vsag::Factory::CreateIndex(
        "warp", R"({"dtype": "float32", "metric_type": "ip", "dim": 32})").value();
    warp->Build(base).value();
    auto exact = warp->KnnSearch(query, /*k=*/5, R"({"parallelism": 4})").value();
    std::cout << "warp exact top-1 id=" << exact->GetIds()[0]
              << " distance=" << exact->GetDistances()[0] << "\n";

    // Freeze and persist SIMQ via Serialize / Deserialize (compact v4 layout).
    if (auto frozen = simq->SetImmutable(); !frozen.has_value()) {
        std::cerr << "SetImmutable failed: " << frozen.error().message << "\n";
        return 1;
    }
    {
        std::ofstream out("simq.index", std::ios::binary);
        if (auto saved = simq->Serialize(out); !saved.has_value()) {
            std::cerr << "Serialize failed: " << saved.error().message << "\n";
            return 1;
        }
    }
    return 0;
}
```

See `examples/cpp/114_index_simq.cpp` and `examples/cpp/110_index_warp.cpp` for standalone examples. For IEEE 754 binary16 inputs (`"dtype": "float16"`), populate `vsag::MultiVector16` (`uint16_t* vectors_`) and attach via `Dataset::Float16MultiVectors(...)` while keeping `MultiVectorDim(dim)`.

## MaxSim distance semantics and tuning

### Per-query-token distance aggregation

VSAG converts MaxSim into a distance so results sort in **ascending** order (smaller distance means a closer match):

- **Inner product (`"ip"`, supported by `simq` and `warp`)**: for each query token $q_i$ ($i = 1 \dots |Q|$), VSAG takes the minimum token distance $\min_{d_j \in D}(1 - \langle q_i, d_j \rangle) = 1 - \max_{d_j \in D}\langle q_i, d_j \rangle$ and sums across query tokens:
  `distance = sum_{i=1..|Q|} (1 - max_{j=1..|D|} dot(q_i, d_j))`. When dot products exceed `1.0`, the returned distance can be negative.
- **Squared Euclidean (`"l2"`, supported by `warp` only)**: sums the nearest squared L2 token distance per query token:
  `distance = sum_{i=1..|Q|} min_{j=1..|D|} ||q_i - d_j||^2` (non-negative).

Because total distance sums $|Q|$ per-token terms, its magnitude scales linearly with the query token count $|Q|$. Account for $|Q|$ whenever choosing a `RangeSearch` `radius` or a root-level `"threshold"` on `KnnSearch`.

### Tuning SIMQ recall, memory, and I/O

| Parameter | Scope | Default | Effect and tuning guidance |
| --- | --- | --- | --- |
| `coarse_k` | `index_param` & `"simq"` search | `8` (build) / `-1` (use build) | Representative partitions probed per query token. Raise (`16`–`64+`) when target documents miss coarse routing. |
| `rerank_k` | `index_param` & `"simq"` search | `100` (build) / `-1` (use build) | Max candidate documents decoded for MaxSim reranking. Primary recall and I/O latency lever; keep `>= topk`. |
| `init_cluster_ratio` | `index_param` | `0.2` | Fraction `(0, 1]` of tokens sampled as initial partition seeds (`0.1`–`0.2` is a practical starting range). |
| `max_cluster_size` / `split_start_idx` | `index_param` | `64` / `32` | Token-count split threshold (`> 1`) and split offset in `(1, max_cluster_size)`; keep `max_cluster_size ~ 2 * split_start_idx`. |
| `quantization_type` | `index_param` | `"fp32"` | Token storage codec: `"fp32"`, `"fp16"` (2x smaller), `"bf16"`, or `"sq8_uniform"` (4x smaller). |
| `rerank_quantization_type` | `index_param` | `"fp32"` | Set `"rabitq_split"` with `rabitq_bits_per_dim_base` + `rabitq_bits_per_dim_precise <= 8` on static FP32 builds to prune disk reads. |
| `base_io_type` / `base_file_path` | `index_param` | `"async_io"` / `"./default_file_path"` | Use `"memory_io"` or `"block_memory_io"` in RAM; for disk corpora use `"async_io"` with a dedicated `base_file_path` and optional `base_enable_read_cache`. |

Inspect `result->GetStatistics({"simq_coarse_candidate_count", "simq_rerank_candidate_count"})` during tuning to verify whether recall loss stems from narrow `coarse_k` routing or from the `rerank_k` cap.

## Constraints and pitfalls

- **Set `MultiVectorDim(dim)` and exactly one payload**: Both base and query datasets must set `MultiVectorDim(dim)` matching top-level `dim`, and must populate either `MultiVectors` (`"float32"`) or `Float16MultiVectors` (`"float16"`), never both. Every document and query must contain at least one token (`len_ >= 1`).
- **Pass `Owner(false)` for slices of a shared buffer**: With `Dataset::Owner(true)` (the default), `Dataset` calls `delete[]` on **each** element's `vectors_` pointer separately. Slicing a shared `std::vector<float>` without `->Owner(false)` triggers an invalid `delete[]`.
- **Single-query calls only (`NumElements(1)`)**: Both `simq` and `warp` reject batched queries (`query->GetNumElements() > 1`) in `KnnSearch`, `RangeSearch`, and `CalcDistanceById`. Issue one multi-vector query per call, and use the `DatasetPtr` overload for [Calculate Distance by ID](query_modes.md).
- **`SIMQ` default `async_io` path and serialization format**: Because `simq` defaults `base_io_type` to `"async_io"` at `"./default_file_path"`, always set `"base_io_type": "memory_io"` (or `"block_memory_io"`) for in-memory builds or supply a distinct `"base_file_path"` per disk-backed index. Persist `simq` with `Serialize` / `Deserialize` (calling `SetImmutable()` beforehand drops build-only arrays); `simq` does not support `SerializeStreaming` or `Index::Load` (`warp` supports both).
- **WARP root search JSON and mutation rules**: `warp` ignores parameters nested inside `{"warp": {...}}`; place `"parallelism"` and `"threshold"` at the JSON root (`{"parallelism": 4}`). `warp` supports `RemoveMode::MARK_REMOVE` only, while `simq` does not support `Remove` or `UpdateVector` (and disables `Add` after `SetImmutable()` or under `"rabitq_split"`). Avoid `"int8"` quantization on FP32 multi-vector inputs; use `"sq8_uniform"` or `"fp16"` for token compression.
