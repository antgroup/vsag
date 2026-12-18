<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# 新索引接入检查清单

在 VSAG 中新增索引实现时可按本清单逐项核对。首版应控制范围：打通公开工厂创建路径，实现所声明的生命周期方法，并在功能实现且测试通过后再开启对应的 `IndexFeature` 标志。

## 必做项

- [ ] **确定公开索引名称与类型。**
  - 按需在 `include/vsag/constants.h` 或 `src/inner_string_params.h` 中添加索引名称常量。
  - 若调用方需通过 `Index::GetIndexType()` 区分该索引，在 `include/vsag/index.h` 中新增 `IndexType` 枚举值。
  - 保持公开名称稳定；`src/factory/index_registry.cpp` 会在查找前将名称统一转为小写。

- [ ] **基于 `IndexImpl<T>` 实现索引。**
  - 在 `src/algorithm/<name>/` 下实现 `InnerIndexInterface` 子类 `T`，并通过 `src/index/index_impl.h` 中的 `IndexImpl<T>` 封装对外接口。
  - 实现 `static CheckAndMappingExternalParam(const JsonType&, const IndexCommonParam&)`，完成外部 JSON 校验与内部参数对象构造。
  - 实现 `GetName()`、`GetIndexType()`、`GetNumElements()`、`Add()`、`KnnSearch()`、`Serialize(StreamWriter&)`、`Deserialize(StreamReader&)`，以及支持全量构建时的 `Build()`。`InnerIndexInterface::Add()` 为纯虚函数：仅支持 `Build()` 的索引也必须重写 `Add()` 并抛出 `UNSUPPORTED_INDEX_OPERATION`，同时不要开启对应的添加 feature flag。
  - 未支持的操作保留基类默认返回，切勿提前声明支持。

- [ ] **接入工厂与 Engine 创建路径。**
  - 在 `src/factory/index_creators.cpp` 中添加 creator，并注册到 `register_all_index_creators()`。
  - 使用 `src/index_common_param.cpp` 中的 `IndexCommonParam::CheckAndCreate()` 解析公共字段（`dtype`、`metric_type`、`dim`、可选 `extra_info_size`、allocator、thread pool）。
  - 在 `src/factory/factory_test.cpp` 或实现同目录测试中覆盖合法名称、非法参数与不支持的参数形态。

- [ ] **接入 CMake 构建系统。**
  - 新建 `src/algorithm/<name>/CMakeLists.txt`，并由 `src/algorithm/CMakeLists.txt` 引入。
  - 将 `.cpp` 源文件挂入最接近的现有构建目标；非第三方依赖变更不要修改 `extern/`。

- [ ] **定义并校验索引参数。**
  - 独立参数放在 `<name>_parameter.{h,cpp}`，实现 JSON 解析、`ToJson()` 与 `CheckCompatibility()`。
  - 对非法维度、不支持的 metric/dtype 组合、缺失必填块和未知模式，通过 `CHECK_ARGUMENT` / `VsagException` 返回 `ErrorType::INVALID_ARGUMENT`。
  - 若参数面向用户公开，同步更新[索引参数汇总](../resources/index_parameters.md)、`docs/schemas/` 以及 `docs/docs/{en,zh}/src/indexes/` 下的索引参考页。

- [ ] **明确定义生命周期与变更语义。**
  - 明确是否支持 `Train()`、`Build()`、`ContinueBuild()`、构建后 `Add()`、空索引 `Add()`、`Remove()`、`UpdateId()`、`UpdateVector()`、`UpdateAttribute()` 和 `UpdateExtraInfo()`。
  - 对每类支持的写操作，测试空输入、重复 ID、不存在的 ID、`SetImmutable()` 后的行为以及变更后的搜索准确性。
  - 保持 `InitFeatures()` 与实际已实现的操作严格一致。

- [ ] **实现搜索与结果封装。**
  - 支持所声明的 `KnnSearch()` 重载（`BitsetPtr`、回调过滤、`FilterPtr`），以及支持新请求接口时的 `SearchWithRequest()`。
  - 一致填充返回 `Dataset` 的 ID、距离、`num_elements`、结果维度与可选统计信息。
  - 运行时搜索参数沿用嵌套在索引名称键下的约定（与 `hgraph` 等现有索引一致）。

- [ ] **实现序列化与兼容性校验。**
  - 实现 `Serialize(StreamWriter&)` 和 `Deserialize(StreamReader&)`；基类 `InnerIndexInterface` 会自动适配 `SerializeStreaming`、`BinarySet` 与 `ReaderSet`。
  - 写入必要的校验元数据（含参数兼容性及启用 extra info 时的 `extra_info_size`），以便拒绝不兼容的二进制文件。
  - 为支持的持久化路径补充 round-trip 测试；若既有二进制格式变更，同步更新兼容性测试与迁移说明。

- [ ] **在开启特性前补齐测试。**
  - 同目录 `*_test.cpp` 单元测试覆盖参数校验、构建/添加/搜索、序列化、feature flag、内存估算及错误分支。
  - `tests/` 功能测试覆盖通过 `Factory::CreateIndex()` 触达的端到端行为，保持 `src/` 与 `include/` 的 C++ 行覆盖率不低于 90%。

## 可选适配点

仅在索引实际实现并验证对应能力后，才在 `InitFeatures()` 中开启相应 `IndexFeature`：

- [ ] **Extra info（`extra_info_size`）：** 通过 `IndexCommonParam` 解析，在 `Build()` / `Add()` / `UpdateExtraInfo()` 中校验 `Dataset::GetExtraInfoSize()`，实现 `GetExtraInfoByIds()`；如支持 extra info 过滤，记录并测试切换到 `Filter::CheckValid(const char*)` 的搜索参数。参考[附加信息（Extra Info）](../advanced/extra_info.md)与 `examples/cpp/320_feature_extra_info.cpp`。
- [ ] **统计与诊断：** 为静态结构统计实现 `GetStats()`，按需为查询驱动探测实现 `AnalyzeIndexBySearch(const SearchRequest&)` 及 `Dataset::Statistics()`。JSON 结构保持与[搜索诊断与指标分析](../tuning/diagnostics.md)一致；如需 `pyvsag-analyze-index` 支持新索引，还需扩展 `pyvsag.analyze`。
- [ ] **范围搜索：** 重写纯虚主接口 `RangeSearch(..., const FilterPtr&, ...)`（不支持时抛出 `UNSUPPORTED_INDEX_OPERATION`）；仅在满足半径与 `limited_size` 语义时实现其余重载，并测试不限量、限量、带过滤及空结果场景。参考[查询模式](../scenarios/query_modes.md)。
- [ ] **过滤器与属性：** 按实际接入范围支持 `BitsetPtr`、`std::function<bool(int64_t)>`、`FilterPtr` 及属性过滤存储/更新路径，测试 bitset 排除语义与 `Filter::CheckValid()` 保留语义的差异。
- [ ] **资源管理与并发：** 长生命周期结构通过 `IndexCommonParam::allocator_` 分配，并行构建与搜索复用 `Resource` 线程池；仅在并发增删改查测试通过后再标记并发特性。
- [ ] **内存估算与自省接口：** 在底层存储支持时实现 `EstimateMemory()`、`EstimateBuildMemory()`、`GetMemoryUsage()`、`GetMemoryUsageDetail()` 及 ID/向量查询接口（`CheckIdExist()`、`ExportIDs()`、`GetVectorByIds()`、`GetDataByIds()`、`GetMinAndMaxId()`）。
- [ ] **克隆、模型导出、合并、调优与缓存：** 仅在参数校验与语义清晰且具备专项测试时实现 `Clone()`、`ExportModel()`、`Merge()`、`Tune()`、`ExportCache()` 与 `ImportCache()`。
- [ ] **多语言绑定、示例与文档：** 在 `examples/cpp/` 补充 C++ 示例，在 `tests/python/` 补充 Python 测试（`pyvsag` 默认即可通过名称与 JSON 调用新索引），按需在 `benchs/` 添加评测配置，并在 `docs/docs/{en,zh}/src/` 下同步补充中英文文档。

<a id="review-checklist"></a>

## 审查清单

- [ ] `Factory::CreateIndex()` 与 `Engine::CreateIndex()` 能按文档名称创建该索引。
- [ ] `CheckFeature()` 仅对已实现且已测试的能力返回 `true`，未支持操作返回 `UNSUPPORTED_INDEX_OPERATION`。
- [ ] 序列化 round-trip 完整保留 ID、向量或压缩码、参数、删除状态、属性与 extra info。
- [ ] 所有受支持的生命周期转换后搜索结果依然准确。
- [ ] 中英文文档完整列出用户参数、支持的 `dtype` / `metric_type` 以及不支持的操作。
- [ ] `make fmt`、`make lint`、`make test`、`node .github/scripts/check-docs.mjs` 与 `git diff --check` 全部通过。
