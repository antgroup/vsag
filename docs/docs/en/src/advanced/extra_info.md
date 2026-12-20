<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp
-->

# Extra Info

`extra_info` stores a fixed-size byte payload next to each vector inside the index. Use it to keep small per-vector metadata such as category ids, timestamps, or permission tags, read it back by id or with search results, update it in place, and filter on it during search.

| At a glance | Summary |
| --- | --- |
| Enable with | Top-level build key `extra_info_size`: payload bytes per vector, fixed when the index is created |
| Full support | [HGraph](../indexes/hgraph.md), [LazyHGraph](../indexes/lazy_hgraph.md), and [BruteForce](../indexes/brute_force.md) |
| Languages | C++17 and later only; `pyvsag` does not expose `extra_info` |
| Public headers | `include/vsag/dataset.h`, `include/vsag/index.h`, `include/vsag/filter.h`, `include/vsag/index_features.h` |
| Examples | `examples/cpp/320_feature_extra_info.cpp`, `examples/cpp/324_feature_lazy_hgraph_extra_info.cpp` |
| Related | [Filtering and Hybrid Search](filtered_search.md), [Persistence and Loading](../scenarios/persistence.md) |

## Index support

| Index | Store on `Build` / `Add` | `GetExtraInfoByIds` | `UpdateExtraInfo` | Payload in search results | `use_extra_info_filter` |
| --- | :---: | :---: | :---: | :---: | :---: |
| [HGraph](../indexes/hgraph.md) (`"hgraph"`) | Yes | Yes | Yes | Yes | Yes |
| [LazyHGraph](../indexes/lazy_hgraph.md) (`"lazy_hgraph"`) | Yes | Yes | Yes | Yes | Yes |
| [BruteForce](../indexes/brute_force.md) (`"brute_force"`) | Yes | Yes | Yes | Yes | Yes |
| [Pyramid](../indexes/pyramid.md) (`"pyramid"`) | Yes | Yes | Yes | Yes | No (1) |
| [SINDI_V2](../indexes/sindi_v2.md) (`"sindi_v2"`) | Yes | Yes | No | No | No |
| [IVF](../indexes/ivf.md) (`"ivf"`) | Yes | No | No | No | No |
| [SINDI](../indexes/sindi.md) (`"sindi"`) `[Legacy]` | No (2) | No | No | No | No |

1. Pyramid sets `SUPPORT_KNN_SEARCH_WITH_EX_FILTER`, but its search does not read `use_extra_info_filter`. A `vsag::Filter` passed to Pyramid receives ids through `CheckValid(int64_t)`.
2. Creating a `sindi` index with `extra_info_size > 0` fails with `INVALID_ARGUMENT`. Use `sindi_v2` when sparse vectors need a payload.

Indexes that support an operation set the matching capability flag when `extra_info_size > 0`. Check the flag with `index->CheckFeature(...)` before you call the operation:

| Capability flag | Meaning |
| --- | --- |
| `vsag::SUPPORT_GET_EXTRA_INFO_BY_ID` | `GetExtraInfoByIds` returns stored payloads. |
| `vsag::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT` | `UpdateExtraInfo` replaces one payload and is thread-safe. |
| `vsag::SUPPORT_KNN_SEARCH_WITH_EX_FILTER` | The index accepts `use_extra_info_filter` (see note 1 for Pyramid). |

## Enable extra info

Add the top-level integer key `extra_info_size` to the build parameters. Omitting it or setting it to `0` disables the feature. The size cannot change after the index is created; see [Persistence and memory](#persistence-and-memory) for index and format persistence rules.

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "extra_info_size": 8,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 26,
        "ef_construction": 100
    }
}
```

LazyHGraph also reads `extra_info_size` from the top level. Do not nest it under `lazy_hgraph` or `hgraph`:

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "extra_info_size": 8,
    "lazy_hgraph": {
        "transition_threshold": 1000,
        "hgraph": {
            "base_quantization_type": "sq8",
            "max_degree": 26,
            "ef_construction": 100
        }
    }
}
```

## Minimal working example

The following C++17 program builds an HGraph index with an 8-byte payload (`uint32_t` category id followed by a `uint32_t` timestamp), reads payloads by id, updates one payload, and runs a search that filters on the category id. `examples/cpp/320_feature_extra_info.cpp` is the full runnable version.

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

// Caller-defined layout: bytes 0-3 hold the category id, bytes 4-7 hold a timestamp.
constexpr int64_t kExtraInfoSize = 8;

class CategoryFilter : public vsag::Filter {
public:
    CategoryFilter(uint32_t lo, uint32_t hi) : lo_(lo), hi_(hi) {
    }

    // Not called when use_extra_info_filter is true.
    [[nodiscard]] bool
    CheckValid(int64_t /*id*/) const override {
        return true;
    }

    // Receives the candidate's payload; return true to keep the candidate.
    [[nodiscard]] bool
    CheckValid(const char* data) const override {
        uint32_t category_id = 0;
        std::memcpy(&category_id, data, sizeof(category_id));
        return category_id >= lo_ && category_id <= hi_;
    }

    [[nodiscard]] float
    ValidRatio() const override {
        return 0.5F;
    }

private:
    uint32_t lo_;
    uint32_t hi_;
};

int
main() {
    vsag::init();
    const int64_t num_vectors = 1000;
    const int64_t dim = 128;

    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim);
    std::vector<char> extra_infos(num_vectors * kExtraInfoSize);
    std::mt19937 rng(47);
    std::uniform_real_distribution<float> dist;
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        const uint32_t category_id = static_cast<uint32_t>(i % 10) + 1;
        const uint32_t timestamp = 1700000000U + static_cast<uint32_t>(i);
        char* payload = extra_infos.data() + i * kExtraInfoSize;
        std::memcpy(payload, &category_id, sizeof(category_id));
        std::memcpy(payload + sizeof(category_id), &timestamp, sizeof(timestamp));
    }
    for (auto& value : vectors) {
        value = dist(rng);
    }

    // Vector i's payload starts at byte offset i * kExtraInfoSize.
    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->ExtraInfos(extra_infos.data())
        ->ExtraInfoSize(kExtraInfoSize)
        ->Owner(false);

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "extra_info_size": 8,
        "index_param": {
            "base_quantization_type": "sq8",
            "max_degree": 26,
            "ef_construction": 100
        }
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
    if (!index->Build(base).has_value()) {
        return 1;
    }

    // Read payloads by id into a caller-owned buffer of count * kExtraInfoSize bytes.
    if (index->CheckFeature(vsag::SUPPORT_GET_EXTRA_INFO_BY_ID)) {
        const std::vector<int64_t> lookup_ids = {0, 1, 2};
        const auto count = static_cast<int64_t>(lookup_ids.size());
        std::vector<char> out(count * kExtraInfoSize);
        if (!index->GetExtraInfoByIds(lookup_ids.data(), count, out.data()).has_value()) {
            return 1;
        }
    }

    // Replace the payload of one vector without touching the vector itself.
    if (index->CheckFeature(vsag::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT)) {
        int64_t id = 0;
        std::vector<char> payload(kExtraInfoSize, 0);
        const uint32_t new_category = 5;
        std::memcpy(payload.data(), &new_category, sizeof(new_category));
        auto update = vsag::Dataset::Make();
        update->NumElements(1)
            ->Ids(&id)
            ->ExtraInfos(payload.data())
            ->ExtraInfoSize(kExtraInfoSize)
            ->Owner(false);
        auto updated = index->UpdateExtraInfo(update);
        if (!updated.has_value() || !updated.value()) {
            return 1;
        }
    }

    // Filter on payload bytes during traversal and read payloads from the result.
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    const std::string search_params = R"({
        "hgraph": {"ef_search": 100, "use_extra_info_filter": true}
    })";
    vsag::FilterPtr filter = std::make_shared<CategoryFilter>(3, 7);
    auto result = index->KnnSearch(query, 10, search_params, filter);
    if (!result.has_value()) {
        return 1;
    }
    const char* infos = result.value()->GetExtraInfos();
    const int64_t info_size = result.value()->GetExtraInfoSize();
    for (int64_t i = 0; infos != nullptr && i < result.value()->GetDim(); ++i) {
        uint32_t category_id = 0;
        std::memcpy(&category_id, infos + i * info_size, sizeof(category_id));
        std::cout << result.value()->GetIds()[i] << " category=" << category_id << "\n";
    }
    return 0;
}
```

## Key concepts

### Payload layout and ownership

- VSAG treats the payload as opaque bytes and copies it by offset. You define the layout, byte order, and encoding.
- The `ExtraInfos` buffer must be contiguous and hold `NumElements * extra_info_size` bytes. Vector `i` starts at byte offset `i * extra_info_size`.
- Set `ExtraInfoSize` on the dataset to the index's `extra_info_size`. HGraph, SINDI_V2, and `UpdateExtraInfo` reject a mismatch.
- With `Owner(false)`, the caller keeps ownership of the buffer. VSAG copies the bytes during the call.

### Reading payloads

- **From search results:** supported indexes fill the result `Dataset` with one payload per returned id. Read it with `GetExtraInfos()` and use `GetExtraInfoSize()` as the stride.
- **By id:** `GetExtraInfoByIds(ids, count, out)` writes `count * extra_info_size` bytes into a caller-owned buffer. Indexes without the feature return `UNSUPPORTED_INDEX_OPERATION`.

### Updating payloads

`UpdateExtraInfo` takes a dataset with exactly one element (`NumElements(1)`), its id, and a payload of `extra_info_size` bytes. It returns `false` when the id is not in the index. The vector and graph structure stay unchanged.

### Filtering on payloads

- Set `"use_extra_info_filter": true` in the `hgraph` block of the search parameters and pass a `vsag::FilterPtr` to `KnnSearch`. BruteForce also reads the key from a `brute_force` block or from the top level.
- With the key enabled, the search calls `CheckValid(const char* data)` with each candidate's payload instead of `CheckValid(int64_t id)`. Return `true` to keep the candidate.
- Rejected candidates never enter the result set, so you avoid the recall loss of post-filtering top-`k` results.
- Keep the fields you filter on near the start of the payload and keep the payload small, because the search reads it for every candidate it checks.

### LazyHGraph

- Payloads written during the flat phase move into the internal HGraph when the index transitions.
- `GetExtraInfoByIds`, `UpdateExtraInfo`, payloads in search results, and `use_extra_info_filter` work before and after the transition. Before the transition, the filter runs during an exact scan.
- A serialized LazyHGraph index keeps its current phase and all stored payloads. See `examples/cpp/324_feature_lazy_hgraph_extra_info.cpp`.

### Persistence and memory

- **Footer-based `Serialize` / `Deserialize`:** HGraph, LazyHGraph, BruteForce, Pyramid, and SINDI_V2 persist `extra_info_size` and all stored payloads; recreate the target index with a matching `extra_info_size` before calling `Deserialize`. IVF holds payloads only in memory and writes `extra_info_size` as `0`.
- **Streaming `SerializeStreaming` / `Index::Load` (and `DeserializeStreaming`):** HGraph, Pyramid, and SINDI_V2 persist `extra_info_size` and the payload block in streaming snapshots. **BruteForce does not persist `extra_info_size` or payloads in `SerializeStreaming`**: restoring a streaming BruteForce snapshot via `Index::Load` or `DeserializeStreaming` yields `extra_info_size == 0`, loses all payloads, and causes `use_extra_info_filter` searches to fall back to ID filtering (`CheckValid(int64_t)`). Always use footer-based `Serialize` / `Deserialize` when BruteForce carries `extra_info` (especially for permission or access-control tags). LazyHGraph does not support streaming serialization (`UNSUPPORTED_INDEX_OPERATION`).
- Payload storage costs `extra_info_size * num_elements` bytes. Indexes that support memory estimation include it in `EstimateMemory`.

## Common pitfalls

- VSAG reads `extra_info_size` only from the top level of the build parameters, not from `index_param`, `lazy_hgraph`, or `hgraph`.
- Saving a BruteForce index with `extra_info_size > 0` via `SerializeStreaming` drops its payloads on restore and falls back from payload filtering to ID filtering; use footer-based `Serialize` / `Deserialize` instead.
- A dataset whose `ExtraInfoSize` differs from the index's `extra_info_size` is rejected by HGraph, SINDI_V2, and `UpdateExtraInfo`. Keep both values identical for every index.
- Enabling `use_extra_info_filter` without overriding `CheckValid(const char*)` keeps every candidate, because the default implementation returns `true`.
- Calling `UpdateExtraInfo` with more than one element fails. Update payloads one id at a time.
- Expecting `extra_info` in `pyvsag` fails: the feature is C++ only.

## Next steps

- [Filtering and Hybrid Search](filtered_search.md): compare `extra_info` filters with ID filters and attribute filters.
- [HGraph](../indexes/hgraph.md) and [LazyHGraph](../indexes/lazy_hgraph.md): build and search parameters for the indexes with full support.
- [Persistence and Loading](../scenarios/persistence.md): save and restore indexes that carry payloads.
