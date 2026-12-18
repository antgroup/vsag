<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# New Index Integration Checklist

Use this checklist when adding a new index implementation to VSAG. Keep the first pass focused: wire the index into the public factory, implement the lifecycle methods it supports, and advertise `IndexFeature` flags only after the behavior is implemented and tested.

## Required

- [ ] **Choose the public index name and type.**
  - Add the index name constant in `include/vsag/constants.h` or `src/inner_string_params.h` when needed.
  - Add an `IndexType` enum entry in `include/vsag/index.h` when callers distinguish the index via `Index::GetIndexType()`.
  - Keep the factory name stable; `src/factory/index_registry.cpp` normalizes names to lower case before lookup.

- [ ] **Implement the index behind `IndexImpl<T>`.**
  - Subclass `InnerIndexInterface` under `src/algorithm/<name>/` and wrap it with `IndexImpl<T>` (`src/index/index_impl.h`).
  - Implement `static CheckAndMappingExternalParam(const JsonType&, const IndexCommonParam&)` to validate external JSON and build the internal parameter object.
  - Implement `GetName()`, `GetIndexType()`, `GetNumElements()`, `Add()`, `KnnSearch()`, `Serialize(StreamWriter&)`, and `Deserialize(StreamReader&)`, plus `Build()` if supported. `InnerIndexInterface::Add()` is pure virtual: if the index is build-only, override `Add()` to throw `UNSUPPORTED_INDEX_OPERATION` and leave the add feature flag off.
  - Keep unsupported operations on base-class defaults instead of advertising them.

- [ ] **Wire factory and engine creation.**
  - Add a creator in `src/factory/index_creators.cpp` and register it in `register_all_index_creators()`.
  - Parse shared envelope fields (`dtype`, `metric_type`, `dim`, optional `extra_info_size`, allocator, thread pool) via `IndexCommonParam::CheckAndCreate()` in `src/index_common_param.cpp`.
  - Test valid creation, invalid values, and rejected parameter shapes in `src/factory/factory_test.cpp` or a colocated test.

- [ ] **Add CMake targets.**
  - Add `src/algorithm/<name>/CMakeLists.txt` and include it from `src/algorithm/CMakeLists.txt`.
  - Attach `.cpp` sources to the closest existing build target; do not edit `extern/` unless adding a third-party dependency.

- [ ] **Define and validate parameters.**
  - Place index-specific parameters in `<name>_parameter.{h,cpp}` with JSON parsing, `ToJson()`, and `CheckCompatibility()`.
  - Reject invalid dimensions, metric/dtype pairs, missing required blocks, and unknown modes with `ErrorType::INVALID_ARGUMENT` via `CHECK_ARGUMENT` / `VsagException`.
  - Document user-facing keys in [Index Parameters](../resources/index_parameters.md), `docs/schemas/`, and the index reference page under `docs/docs/{en,zh}/src/indexes/`.

- [ ] **Define lifecycle and mutation semantics.**
  - Decide support for `Train()`, `Build()`, `ContinueBuild()`, post-build `Add()`, empty-index `Add()`, `Remove()`, `UpdateId()`, `UpdateVector()`, `UpdateAttribute()`, and `UpdateExtraInfo()`.
  - Test empty inputs, duplicate IDs, missing IDs, `SetImmutable()` behavior, and post-mutation search accuracy.
  - Keep `InitFeatures()` strictly aligned with implemented operations.

- [ ] **Implement search and result packing.**
  - Support the advertised `KnnSearch()` overloads (`BitsetPtr`, callback filter, `FilterPtr`) and `SearchWithRequest()` when applicable.
  - Populate `Dataset` IDs, distances, `num_elements`, result dimension, and optional statistics consistently.
  - Nest runtime search parameters under the index's factory name key, matching existing indexes such as `hgraph`.

- [ ] **Implement serialization round-trips.**
  - Implement `Serialize(StreamWriter&)` and `Deserialize(StreamReader&)`; `InnerIndexInterface` adapts them to `SerializeStreaming`, `BinarySet`, and `ReaderSet`.
  - Persist enough metadata (including parameter compatibility and `extra_info_size`) to reject incompatible binaries cleanly.
  - Test round-trips across supported persistence modes and update compatibility fixtures if an existing format changes.

- [ ] **Add unit and functional tests.**
  - Cover parameter validation, build/add/search, serialization, feature flags, memory estimation, and error paths in colocated `*_test.cpp` unit tests.
  - Cover end-to-end `Factory::CreateIndex()` flows under `tests/`, keeping C++ line coverage over `src/` and `include/` at or above 90%.

## Optional Adaptation Points

Enable the matching `IndexFeature` flags in `InitFeatures()` only when these capabilities are implemented and tested:

- [ ] **Extra info (`extra_info_size`):** parse via `IndexCommonParam`, validate `Dataset::GetExtraInfoSize()` in `Build()` / `Add()` / `UpdateExtraInfo()`, implement `GetExtraInfoByIds()`, and wire `Filter::CheckValid(const char*)` if extra-info filtering is supported. See [Extra Info](../advanced/extra_info.md) and `examples/cpp/320_feature_extra_info.cpp`.
- [ ] **Diagnostics and statistics:** implement `GetStats()` for static structure metrics, `AnalyzeIndexBySearch(const SearchRequest&)` for query-driven probes, and `Dataset::Statistics()` when per-query counters help. Keep JSON outputs compatible with [Diagnostics](../tuning/diagnostics.md); extend `pyvsag.analyze` if `pyvsag-analyze-index` should support the new index.
- [ ] **Range search:** override the pure-virtual `RangeSearch(..., const FilterPtr&, ...)` (throwing `UNSUPPORTED_INDEX_OPERATION` if unsupported). Implement additional overloads only when radius and `limited_size` semantics hold, and test unlimited, limited, filtered, and empty results. See [Query Modes](../scenarios/query_modes.md).
- [ ] **Filters and attributes:** wire `BitsetPtr`, `std::function<bool(int64_t)>`, `FilterPtr`, and attribute schemas as supported, testing bitset exclusion versus `Filter::CheckValid()` inclusion semantics.
- [ ] **Resource and concurrency integration:** allocate long-lived memory through `IndexCommonParam::allocator_`, dispatch parallel work through the `Resource` thread pool, and advertise concurrency flags only after concurrent add/search/update/delete tests pass.
- [ ] **Memory and introspection APIs:** implement `EstimateMemory()`, `EstimateBuildMemory()`, `GetMemoryUsage()`, `GetMemoryUsageDetail()`, and ID/vector getters (`CheckIdExist()`, `ExportIDs()`, `GetVectorByIds()`, `GetDataByIds()`, `GetMinAndMaxId()`) when backing storage supports them.
- [ ] **Clone, model export, merge, tune, and cache:** implement `Clone()`, `ExportModel()`, `Merge()`, `Tune()`, `ExportCache()`, and `ImportCache()` only with explicit parameter checks and dedicated tests.
- [ ] **Bindings, examples, and docs:** add C++ examples under `examples/cpp/`, Python tests under `tests/python/` (most `pyvsag` workflows work automatically through factory names and JSON), benchmark configs under `benchs/` when needed, and bilingual docs under `docs/docs/{en,zh}/src/`.

## Review Checklist

- [ ] `Factory::CreateIndex()` and `Engine::CreateIndex()` create the index by its documented name.
- [ ] `CheckFeature()` returns `true` only for implemented, tested operations; unsupported calls return `UNSUPPORTED_INDEX_OPERATION`.
- [ ] Serialization round-trips preserve IDs, vectors/codes, parameters, deletions, attributes, and extra info.
- [ ] Search results stay accurate across every supported lifecycle transition.
- [ ] Bilingual documentation covers parameters, supported `dtype` and `metric_type` values, and unsupported operations.
- [ ] `make fmt`, `make lint`, `make test`, `node .github/scripts/check-docs.mjs`, and `git diff --check` pass.
