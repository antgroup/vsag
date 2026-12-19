---
name: vsag-usage
description: Build, search, filter, quantize, and persist vector indexes with VSAG in Python (pyvsag), C++17 (libvsag / vsag/vsag.h), C (vsag_c_api.h), or Node.js/TypeScript (npm vsag). Trigger whenever writing, reviewing, tuning, or debugging code or JSON configs for VSAG dense, sparse, binary (Hamming), multi-vector (ColBERT/MaxSim), or multi-tenant vector similarity search.
---

# VSAG Usage Guide (`vsag-usage`)

Use this skill whenever configuring or calling **VSAG** (`pyvsag`, C++17 `#include <vsag/vsag.h>`, C `vsag_c_api.h`, or npm `vsag`). Default strictly to **Tier 1** indexes and quantizers; **never** select Tier 3 experimental or legacy options unless the user explicitly asks for them.

## 1. Index & Quantizer Selection Rules

### Index selection by modality and workload

| Modality / Workload | Factory Name | Tier | `dtype` & `metric_type` | Binding Support & Selection Rule |
| --- | --- | --- | --- | --- |
| Dense single-vector (general default) | `"hgraph"` | **Tier 1** | `float32`, `float16`, `bfloat16`, `int8`; `l2`, `ip`, `cosine` | C++, Python, C, Node.js. Default for `1K`–`100M+` vectors, online `Add`/`Remove`, and SSD reorder. |
| Dense single-vector (partitioned / batch) | `"ivf"` | **Tier 1** | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | C++, Python, C. Pick for `100M+` tight-RAM corpora (no graph edges) or high batch QPS (`buckets_count` ~ `sqrt(N)`–`4*sqrt(N)`). |
| Dense tables starting tiny with growth | `"lazy_hgraph"` | Tier 2 | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | C++, Python. Exact flat scan below `transition_threshold`; promotes in place to `hgraph` automatically. |
| Dense exact baseline / small tables | `"brute_force"` | Tier 2 | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | C++, Python, C, Node.js. 100% recall ground truth or small collections (`< 50K` rows). |
| Bit-packed binary vectors | `"hgraph"`, `"brute_force"` | Tier 2 | `binary`; `hamming` | C++, Python, C. `dim` counts bits; rows are `ceil(dim / 8)` bytes in `np.packbits` order. `"hgraph"` is approximate, `"brute_force"` exact; omit quantization types. |
| Sparse lexical / learned (`BM25`, `SPLADE`) | `"sindi_v2"` | **Tier 1** | `sparse`; `ip` (`1 - dot`) | C++, Python (CSR). Term-first inverted index in RAM or on SSD. **NEVER default to legacy `"sindi"`.** |
| Multi-vector MaxSim (`ColBERT`, ANN) | `"simq"` | **Tier 1** | `float32`, `float16`; `ip` | C++ only (`Dataset::MultiVectors` / `Float16MultiVectors`). Two-stage representative graph (`coarse_k`) + MaxSim rerank (`rerank_k`). |
| Multi-vector MaxSim (exact baseline) | `"warp"` | Tier 2 | `float32`, `float16`; `ip`, `l2` | C++ only (`Dataset::MultiVectors`). Exhaustive MaxSim scan for small corpora or ground truth. |
| Multi-tenant `/` path hierarchies | `"pyramid"` | Tier 2 | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | C++ (`Dataset::Paths`). Dedicated sub-graphs per `/` path prefix (`"no_build_levels": [0]` skips global root). |

### Dense quantization defaults (inside `"index_param"`)

- **2x RAM, zero training (`"fp16"`)**: `"base_quantization_type": "fp16"`, `"use_reorder": false`. Near-lossless recall; supports `Add` on an empty index without `Train`.
- **2.5x–4x RAM recommended baseline (`"sq8"` / `"sq8_uniform"` + reorder)**: `"base_quantization_type": "sq8"` (or `"sq8_uniform"`), `"use_reorder": true`, `"precise_quantization_type": "fp16"` (or `"fp32"`). Set `"precise_io_type": "async_io"` + `"build_by_base": true` to keep `precise` on SSD for full 4x RAM savings.
- **~4x RAM with no float copy (RaBitQ `3+5` split)**: `"base_quantization_type": "rabitq"`, `"precise_quantization_type": "rabitq"`, `"use_reorder": true`, `"rabitq_bits_per_dim_base": 3`, `"rabitq_bits_per_dim_precise": 5`, `"rabitq_bits_per_dim_query": 32`. Query `"hgraph"` / `"pyramid"` with `"rabitq_one_bit_search": true`.
- **Tier 2 specialized quantizers**: `"bf16"`, `"sq4_uniform"`, `"pq"` / `"pqfs"` (`base_pq_dim` must divide `dim`), `"saq"` (`saq_avg_bits`), `"tq"` (`tq_chain`).
- **Avoid Tier 3 legacy/experimental options unless explicitly requested**: legacy `"sindi"`, HGraph `"use_mci"` / `"use_pathseer"` / `"use_hybrid_traversal"`, `"graph_type": "pipnn"`, `"adaptive_pruning"`, `"rabitq_fused_datacell"`, `"use_conjugate_graph"`, `"rpt"`, `"lite_first"`.

## 2. Minimal Self-Contained Recipes

### Python (`pyvsag`)

```python
import json
import numpy as np
import pyvsag

dim, n, k = 128, 2000, 10
rng = np.random.default_rng(42)
vectors = np.ascontiguousarray(rng.random((n, dim), dtype=np.float32))
ids = np.arange(n, dtype=np.int64)
query = np.ascontiguousarray(rng.random(dim, dtype=np.float32))

build_params = json.dumps({
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8",
        "use_reorder": True,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 200,
    },
})
search_params = '{"hgraph": {"ef_search": 100}}'

index = pyvsag.Index("hgraph", build_params)
failed_ids = index.build(vectors=vectors, ids=ids, num_elements=n, dim=dim)
assert failed_ids == []

hit_ids, hit_dists = index.knn_search(vector=query, k=k, parameters=search_params)
index.save("hgraph.index")

# Reload into a matching empty Index (works for all pyvsag indexes), or use Index.from_file("hgraph.index") on HGraph.
reloaded = pyvsag.Index("hgraph", build_params)
reloaded.load("hgraph.index")
```

- **Sparse (`"sindi_v2"`) in `pyvsag`**: pass 1D CSR arrays (`index_pointers` and `indices` as `np.uint32`, `values` as `np.float32`, `ids` as `np.int64`) to `index.build(...)` and `index.knn_search(...)`.
- **Node.js / TypeScript (`npm install vsag`)**: `new Index("hgraph", buildJson)` takes flat `Float32Array` vectors and `BigInt64Array` IDs (`index.build(vectors, ids, n, dim)`, `index.knnSearch(query, k, searchJson)`).

### C++17 (`#include <vsag/vsag.h>`, compile with `-std=c++17 -lvsag`)

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kNum = 2000;
    constexpr int64_t kDim = 128;
    constexpr int64_t kTopK = 10;

    std::vector<int64_t> ids(kNum);
    std::vector<float> vectors(kNum * kDim, 0.1F);
    for (int64_t i = 0; i < kNum; ++i) {
        ids[i] = i;
        vectors[i * kDim] = static_cast<float>(i) * 0.001F;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "cosine",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 200
        }
    })";
    const std::string search_params = R"({"hgraph": {"ef_search": 100}})";

    auto created = vsag::Factory::CreateIndex("hgraph", build_params);
    if (!created.has_value()) {
        std::cerr << created.error().message << "\n";
        return 1;
    }
    auto index = created.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kNum)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }
    if (auto imm = index->SetImmutable(); !imm.has_value()) {
        std::cerr << imm.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(vectors.data())->Owner(false);
    auto searched = index->KnnSearch(query, kTopK, search_params);
    if (!searched.has_value()) {
        std::cerr << searched.error().message << "\n";
        return 1;
    }
    auto res = searched.value();
    for (int64_t i = 0; i < res->GetDim(); ++i) {
        std::cout << res->GetIds()[i] << ": " << res->GetDistances()[i] << "\n";
    }

    {
        std::ofstream out("hgraph.streaming", std::ios::binary);
        if (auto saved = index->SerializeStreaming(out); !saved.has_value()) {
            std::cerr << saved.error().message << "\n";
            return 1;
        }
    }
    std::ifstream in("hgraph.streaming", std::ios::binary);
    auto loaded = vsag::Index::Load(in);
    return loaded.has_value() ? 0 : 1;
}
```

## 3. Top 8 Critical Pitfalls (Preventing 95% of VSAG Bugs)

1. **JSON envelope nesting (Build vs. Search)**:
   - **Build JSON**: put `"dtype"`, `"metric_type"`, and `"dim"` at the root (`"dim"` is optional only when `"dtype": "sparse"`), and nest algorithm options inside `"index_param": {...}`. **Exception**: `"lazy_hgraph"` uses top-level `"lazy_hgraph": {"transition_threshold": 1000, "hgraph": {...}}` (also accepted under `"index_param"`). On `"sindi_v2"`, always set `"term_io": {"type": "memory_io"}` (or a writable file-backed IO) inside `"index_param"` when calling `Build`, because `term_io` defaults to read-only `"reader_io"`.
   - **Search JSON**: nest query knobs under the index key: `{"hgraph": {"ef_search": 100}}` (used by **both** `"hgraph"` and `"lazy_hgraph"`), `{"ivf": {"scan_buckets_count": 32}}`, `{"sindi_v2": {"n_candidate": 100}}`, `{"simq": {"coarse_k": 50, "rerank_k": 500}}`, `{"pyramid": {"ef_search": 100}}`. By contrast, `"brute_force"` and `"warp"` take search keys at the JSON root (`{"parallelism": 4}` or `"{}"` — `"brute_force"` also accepts `"brute_force"`, whereas `{"warp": {...}}` is **silently ignored**). Optional distance cutoff `"threshold"` always sits at the search JSON root.

2. **`Filter` boolean polarity inversion & `Bitset` 32-bit ID mask**:
   - **Blocklist polarity (`true` EXCLUDES `id`)**: C++ `vsag::Bitset::Set(id)` / `Test(id) == true` and `std::function<bool(int64_t)>` filter callbacks (any callback-based filter returning `true` drops the ID). Furthermore, `vsag::Bitset` masks IDs with `0xFFFFFFFF` (`0 <= id < 2^32` only; IDs `>= 2^32` collide!).
   - **Allowlist polarity (`true` KEEPS `id`)**: C++ `vsag::Filter::CheckValid(id)` (plus `ValidRatio()`) and C API `vsag_filter_fn` / `vsag_filter_create_bitmap` (`vsag_filter_create_id_list` takes `VSAG_FILTER_ALLOW` or `VSAG_FILTER_DENY`).
   - **`pyvsag` status**: `pyvsag.Index.knn_search` / `range_search` do not currently accept a `filter` argument; run filtered or `AttributeSet` (`"use_attribute_filter": true` + `SearchWithRequest`) queries from C++ (or ID filters from the C API).

3. **`Dataset::Owner(false)` vs. `Owner(true)` default**:
   - `vsag::Dataset::Make()` defaults to **`Owner(true)`**, which frees attached vector, ID, `SparseVector`, `MultiVector`, and `AttributeSet` pointers with `delete[]` when `DatasetPtr` leaves scope. **NEVER** pass `std::vector::data()`, stack addresses, or slices of a shared pool without `->Owner(false)`. Returned `KnnSearch` / `RangeSearch` result `DatasetPtr`s already own and free their own buffers.

4. **Metric distance polarity (`smaller = closer`, `"l2"` is squared)**:
   - Results are always sorted ascending by distance: `"l2"` computes **squared** Euclidean distance (`L2Sqr`, no `sqrt`), so `RangeSearch` `radius` and `KnnSearch` root `"threshold"` must be **squared** (`r * r`); `"ip"` computes `1 - dot(q, x)` (negative when `dot > 1`); `"cosine"` computes `1 - cos_sim(q, x)`; `"hamming"` counts differing bits and goes only with `"dtype": "binary"`. `metric_type` is immutable after creation; `"sindi_v2"` and `"simq"` require `"ip"`.

5. **`tl::expected<void, vsag::Error>` has NO `.value()`**:
   - Void methods (`Train`, `Serialize(ostream)`, `Serialize(WriteFuncType)`, `SerializeStreaming`, `Deserialize`, `DeserializeStreaming`, `ParallelDeserialize`, `UpdateAttribute`, `Merge`, `SetImmutable`) return `tl::expected<void, vsag::Error>`. Check `.has_value()` (or `if (!res)`) and inspect `.error().message` — **calling `.value()` fails to compile**. (`Build` and `Add` return `tl::expected<std::vector<int64_t>, vsag::Error>` listing rejected IDs.)

6. **Persistence format split (Streaming TLV vs. Footer format — NOT interchangeable)**:
   - **C++ Streaming TLV**: `SerializeStreaming(ostream)` -> static `vsag::Index::Load(istream, LoadParameters)` (or `DeserializeStreaming`). Header-first `"vsagstm0"` format; `Index::Load` creates the index from file metadata without pre-creating an empty instance and supports load-time `LoadParameters` IO overrides. **Unsupported** on `"simq"`, `"lazy_hgraph"`, and `"hgraph"`/`"pyramid"` with `use_mci` or incremental PiPNN (`"simq"` and `"warp"` multi-vector datasets are also C++-only).
   - **Footer segment/stream**: `Serialize` / `Deserialize` (`BinarySet`, `ReaderSet`, `iostream`, `ParallelDeserialize`) and `pyvsag` `save()` / `load()` (plus HGraph-only `pyvsag.Index.from_file()`). `Deserialize` and `pyvsag.load` require a pre-created **empty** index with matching parameters. Never cross-load across the two formats.

7. **`ef_search >= k` and strict `pyvsag` NumPy dtypes/contiguity**:
   - `"hgraph"`, `"lazy_hgraph"`, and `"pyramid"` require `ef_search >= k` (always pass `"hgraph": {"ef_search": ...}` on `"lazy_hgraph"` so post-promotion queries succeed). In `pyvsag`, dense vectors are zero-copy and must be C-contiguous with exact dtype (`np.float32`, `np.float16`, `np.uint16` raw bits for `"bfloat16"`, or packed `np.uint8` rows for `"binary"`) and 1D `np.int64` `ids`.

8. **Train before `Add` on lossy quantizers & disk IO path safety**:
   - Trained quantizers (`sq8*`, `sq4*`, `pq`, `pqfs`, `rabitq`, `saq`) and `"ivf"` cannot call `Add` from empty until `Train(sample)` (`>= 512` vectors) or `Build(base)` runs (`pyvsag` has no standalone `train()` — call `build()` on an initial batch before `add()`). When building directly with disk-backed `precise_io_type`, set `"build_by_base": true` and unique `*_file_path` paths (never share default `"./default_file_path"`).

## 4. Validated JSON Recipes, Schemas & Online Docs

- **Bundled Build & Search JSON templates**: read [`references/json-recipes.md`](references/json-recipes.md) for copy-ready configurations covering `hgraph`, `ivf`, `sindi_v2`, `simq`, `pyramid`, `lazy_hgraph`, `brute_force`, disk-backed `async_io`, RaBitQ `3+5` split, `Attribute Filter`, and binary vectors (discoverable via `pyvsag.get_skill_path()` or `pyvsag skill --path`).
- **Online AI context bundle & docs index**: `https://vsag.io/llms-core.txt` and `https://vsag.io/llms.txt`.
- **JSON Schemas (Draft 2020-12)**: `https://vsag.io/docs/schemas/index-build.schema.json` and `https://vsag.io/docs/schemas/index-search.schema.json` (in-repo at `docs/schemas/`).
