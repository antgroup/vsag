// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "generic.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <unordered_set>

#include "algorithm/hgraph/hgraph.h"
#include "algorithm/ivf/ivf.h"
#include "algorithm/lazy_hgraph/lazy_hgraph.h"
#include "impl/filter/black_list_filter.h"
#include "index_feature_list.h"
#include "inner_string_params.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "utils/search_threshold.h"

namespace vsag {
namespace {

constexpr uint64_t LAZY_ENVELOPE_VERSION = 1;

std::shared_ptr<GenericLazyParameter>
checked(const ParamPtr& param) {
    auto result = std::dynamic_pointer_cast<GenericLazyParameter>(param);
    CHECK_ARGUMENT(result != nullptr, "invalid generic lazy parameter");
    return result;
}

LazyIndex::TargetFactory
factory(const std::string& name) {
    if (name == INDEX_HGRAPH) {
        return [](const ParamPtr& p, const IndexCommonParam& c) -> InnerIndexPtr {
            return std::make_shared<HGraph>(p, c);
        };
    }
    CHECK_ARGUMENT(name == INDEX_IVF, "unsupported lazy target");
    return [](const ParamPtr& p, const IndexCommonParam& c) -> InnerIndexPtr {
        return std::make_shared<IVF>(p, c);
    };
}
// IVF does not reject duplicate labels itself. Compact only when necessary and keep
// the owned buffers alive through synchronous Build/Add. This adapter is only used
// for the supported single-vector FP32 IVF configuration without extra information.
DatasetPtr
unique_ivf_rows(const DatasetPtr& data,
                const InnerIndexInterface& active,
                std::vector<int64_t>& failed,
                int64_t dim) {
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        data != nullptr && data->GetDim() == dim && dim > 0,
        "invalid lazy IVF dataset dimension");
    CHECK_ARGUMENT(data->GetExtraInfoSize() == 0, "lazy IVF does not support extra info");
    CHECK_ARGUMENT(data->GetExtraInfos() == nullptr, "lazy IVF does not support extra info");
    const auto count = data->GetNumElements();
    const auto* ids = data->GetIds();
    const auto* vectors = data->GetFloat32Vectors();
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        count >= 0 && (count == 0 || (ids != nullptr && vectors != nullptr)),
        "invalid lazy IVF dataset");
    CHECK_ARGUMENT(static_cast<uint64_t>(count) <=
                       static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
                           sizeof(float) / static_cast<uint64_t>(dim),
                   "lazy IVF dataset size overflows");
    std::unordered_set<int64_t> seen;
    std::vector<int64_t> rows;
    rows.reserve(count);
    for (int64_t i = 0; i < count; ++i) {
        if (!seen.insert(ids[i]).second || active.CheckIdExist(ids[i])) {
            failed.push_back(ids[i]);
        } else {
            rows.push_back(i);
        }
    }
    if (failed.empty()) {
        return data;
    }
    // Dataset owns arrays allocated with new[].
    auto selected_ids = std::make_unique<int64_t[]>(rows.size());
    auto selected_vectors = std::make_unique<float[]>(rows.size() * dim);
    for (size_t i = 0; i < rows.size(); ++i) {
        selected_ids[i] = ids[rows[i]];
        std::copy_n(vectors + rows[i] * dim, dim, selected_vectors.get() + i * dim);
    }
    auto result =
        Dataset::Make()->NumElements(static_cast<int64_t>(rows.size()))->Dim(dim)->Owner(true);
    result->Ids(selected_ids.get());
    selected_ids.release();
    result->Float32Vectors(selected_vectors.get());
    selected_vectors.release();
    return result;
}
}  // namespace

void
GenericLazyParameter::FromJson(const JsonType& json) {
    InnerIndexParameter::FromJson(json);
    target_name = json["target_name"].GetString();
    transition_threshold = json["transition_threshold"].GetUint64();
    CHECK_ARGUMENT(transition_threshold > 0, "invalid lazy threshold");
    flat_param = std::make_shared<BruteForceParameter>();
    flat_param->FromJson(json["flat"]);
    if (target_name == INDEX_HGRAPH) {
        target_param = std::make_shared<HGraphParameter>();
    } else {
        CHECK_ARGUMENT(target_name == INDEX_IVF, "unsupported lazy target");
        target_param = std::make_shared<IVFParameter>();
    }
    target_param->FromJson(json["target"]);
}

JsonType
GenericLazyParameter::ToJson() const {
    auto json = InnerIndexParameter::ToJson();
    json["type"].SetString("lazy_index");
    json["target_name"].SetString(target_name);
    json["transition_threshold"].SetUint64(transition_threshold);
    json["flat"].SetJson(flat_param->ToJson());
    json["target"].SetJson(target_param->ToJson());
    return json;
}

bool
GenericLazyParameter::CheckCompatibility(const ParamPtr& other) const {
    auto p = std::dynamic_pointer_cast<GenericLazyParameter>(other);
    return p && InnerIndexParameter::CheckCompatibility(other) && target_name == p->target_name &&
           transition_threshold == p->transition_threshold &&
           flat_param->CheckCompatibility(p->flat_param) &&
           target_param->CheckCompatibility(p->target_param);
}

namespace {
void
validate_extra_info(const DatasetPtr& data, int64_t width) {
    CHECK_ARGUMENT(data != nullptr, "lazy HGraph requires a dataset");
    if (width > 0 && data->GetNumElements() > 0) {
        CHECK_ARGUMENT(data->GetExtraInfos() != nullptr, "extra_infos is nullptr");
        CHECK_ARGUMENT(data->GetExtraInfoSize() == width, "extra_infos size mismatch");
    }
}

// IVF needs atomic deduplication before backend mutation and rejects extra info.
class GenericLazyIVFIndex final : public GenericLazyIndex {
public:
    GenericLazyIVFIndex(const std::shared_ptr<GenericLazyParameter>& param,
                        const IndexCommonParam& common)
        : GenericLazyIndex(param, common) {
    }

    std::vector<int64_t>
    Build(const DatasetPtr& data) override {
        return controller_.BuildPrepared(
            data, [this](const auto& input, const auto& active, auto& failed) {
                return unique_ivf_rows(input, active, failed, common_param_.dim_);
            });
    }

    std::vector<int64_t>
    Add(const DatasetPtr& data) override {
        return controller_.AddPrepared(
            data, [this](const auto& input, const auto& active, auto& failed) {
                return unique_ivf_rows(input, active, failed, common_param_.dim_);
            });
    }
};
}  // namespace

InnerIndexPtr
GenericLazyIndex::Make(const ParamPtr& param, const IndexCommonParam& common) {
    auto generic = checked(param);
    if (generic->target_name == INDEX_IVF) {
        return std::make_shared<GenericLazyIVFIndex>(generic, common);
    }
    return InnerIndexPtr(new GenericLazyIndex(generic, common));
}

GenericLazyIndex::GenericLazyIndex(const std::shared_ptr<GenericLazyParameter>& param,
                                   const IndexCommonParam& common)
    : LazyIndex(param,
                common,
                param->transition_threshold,
                param->flat_param,
                param->target_param,
                factory(param->target_name)),
      target_name_(param->target_name) {
}

InnerIndexPtr
GenericLazyIndex::Fork(const IndexCommonParam& common) {
    return Make(create_param_ptr_, common);
}

std::vector<int64_t>
GenericLazyIndex::Build(const DatasetPtr& data) {
    validate_extra_info(data, common_param_.extra_info_size_);
    return LazyIndex::Build(data);
}

std::vector<int64_t>
GenericLazyIndex::Add(const DatasetPtr& data) {
    validate_extra_info(data, common_param_.extra_info_size_);
    return LazyIndex::Add(data);
}

IndexType
GenericLazyIndex::GetIndexType() const {
    return target_name_ == INDEX_HGRAPH ? IndexType::HGRAPH : IndexType::IVF;
}

std::string
GenericLazyIndex::GetName() const {
    return target_name_;
}

void
GenericLazyIndex::WriteSnapshot(StreamWriter& writer, const InnerIndexInterface& index) const {
    // Native HGraph snapshots omit tombstones. Fail before writing the envelope
    // rather than resurrecting marked labels on restore or clone.
    if (target_name_ == INDEX_HGRAPH && GetPhase() == Phase::MATERIALIZED &&
        index.GetNumberRemoved() != 0) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "lazy HGraph cannot snapshot marked deletions");
    }
    StreamWriter::WriteObj(writer, GENERIC_LAZY_MAGIC);
    StreamWriter::WriteObj(writer, LAZY_ENVELOPE_VERSION);
    StreamWriter::WriteObj(writer, static_cast<uint8_t>(GetIndexType()));
    StreamWriter::WriteObj(writer, static_cast<uint8_t>(GetPhase()));
    const auto config = create_param_ptr_->ToJson().Dump();
    StreamWriter::WriteString(writer, config);
    StreamWriter::WriteObj(writer, common_param_.dim_);
    StreamWriter::WriteObj(writer, common_param_.metric_);
    StreamWriter::WriteObj(writer, common_param_.data_type_);
    StreamWriter::WriteObj(writer, common_param_.extra_info_size_);
    class RelativeWriter final : public StreamWriter {
    public:
        explicit RelativeWriter(StreamWriter& writer) : writer_(writer) {
        }
        void
        Write(const char* data, uint64_t size) override {
            writer_.Write(data, size);
            bytes_written_ += size;
        }

    private:
        StreamWriter& writer_;
    } payload(writer);
    index.Serialize(payload);
}

void
GenericLazyIndex::Deserialize(StreamReader& reader) {
    uint64_t magic = 0;
    uint64_t version = 0;
    uint8_t target = 0;
    uint8_t phase = 0;
    StreamReader::ReadObj(reader, magic);
    StreamReader::ReadObj(reader, version);
    StreamReader::ReadObj(reader, target);
    StreamReader::ReadObj(reader, phase);
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        magic == GENERIC_LAZY_MAGIC && version == LAZY_ENVELOPE_VERSION &&
            target == static_cast<uint8_t>(GetIndexType()) && phase <= 1,
        "invalid lazy index envelope");
    const auto config = create_param_ptr_->ToJson().Dump();
    uint64_t length = 0;
    StreamReader::ReadObj(reader, length);
    CHECK_ARGUMENT(length == config.size(), "incompatible lazy configuration");
    std::string stored(length, '\0');
    reader.Read(stored.data(), length);
    CHECK_ARGUMENT(stored == config, "incompatible lazy configuration");
    auto common = common_param_;
    StreamReader::ReadObj(reader, common.dim_);
    StreamReader::ReadObj(reader, common.metric_);
    StreamReader::ReadObj(reader, common.data_type_);
    StreamReader::ReadObj(reader, common.extra_info_size_);
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        common.dim_ == common_param_.dim_ && common.metric_ == common_param_.metric_ &&
            common.data_type_ == common_param_.data_type_ &&
            common.extra_info_size_ == common_param_.extra_info_size_,
        "incompatible lazy common parameters");
    CHECK_ARGUMENT(reader.GetCursor() <= reader.Length(), "invalid lazy payload");
    auto payload = reader.Slice(reader.GetCursor(), reader.Length() - reader.GetCursor());
    controller_.Restore(static_cast<Phase>(phase), payload, [this] {
        return std::make_shared<BruteForce>(flat_param_, common_param_);
    });
}

ParamPtr
GenericLazyIndex::CheckAndMappingExternalParam(const JsonType& external,
                                               const IndexCommonParam& common) {
    auto result = std::make_shared<GenericLazyParameter>();
    result->target_name = external["target_name"].GetString();
    result->transition_threshold = external["transition_threshold"].GetUint64();
    auto target = external["target"];
    CHECK_ARGUMENT(target.IsObject(), "lazy target parameters must be an object");
    const bool dense = common.data_type_ == DataTypes::DATA_TYPE_FLOAT ||
                       common.data_type_ == DataTypes::DATA_TYPE_FP16 ||
                       common.data_type_ == DataTypes::DATA_TYPE_BF16;
    CHECK_ARGUMENT(dense, "lazy requires dense floating point vectors");
    for (const auto& [key, value] : target.GetInnerJson()->items()) {
        CHECK_ARGUMENT(key != "lazy" && key != "transition_threshold" && key != "flat",
                       "conflicting lazy configuration");
        if (key.find("io_type") != std::string::npos) {
            CHECK_ARGUMENT(
                value == IO_TYPE_VALUE_MEMORY_IO || value == IO_TYPE_VALUE_BLOCK_MEMORY_IO,
                "lazy only supports independent in-memory IO");
        }
    }
    if (result->target_name == INDEX_HGRAPH) {
        CHECK_ARGUMENT(result->transition_threshold > 0, "invalid lazy threshold");
        auto mapped = MapLazyHGraphBackends(target, result->transition_threshold, common, false);
        auto g = mapped->graph_param;
        // These settings are not represented by HGraphParameter::ToJson in the envelope.
        CHECK_ARGUMENT(g->graph_type != GRAPH_TYPE_VALUE_ODESCENT,
                       "lazy HGraph does not support graph_type=odescent");
        CHECK_ARGUMENT(!g->build_by_base, "lazy HGraph does not support build_by_base=true");
        // The v0.14 payload omits separate raw-vector storage. Ignoring reorder also
        // mutates the live graph during serialization and drops its precise codes.
        CHECK_ARGUMENT(!common.use_old_serial_format_,
                       "lazy HGraph requires the current serialization format");
        CHECK_ARGUMENT(!g->ignore_reorder, "lazy HGraph does not support ignore_reorder=true");
        // Temporary SQ8 build codes are unavailable to subsequent Add calls.
        const auto quantizer = g->base_codes_param->quantizer_parameter->GetTypeName();
        if (GetBaseQuantizerName(quantizer) == QUANTIZATION_TYPE_VALUE_RABITQ &&
            g->raw_vector_param == nullptr) {
            CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
                g->use_reorder && g->reorder_source != HGRAPH_REORDER_SOURCE_BASE,
                "lazy RaBitQ requires raw vectors or precise reorder for subsequent Add");
        }
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            !g->use_attribute_filter && !g->rabitq_fused_datacell &&
                !g->pipnn_param.incremental_add && !g->mci_parameters.enabled,
            "unsupported lazy HGraph configuration");
        result->flat_param = mapped->flat_param;
        result->target_param = g;
    } else {
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            result->target_name == INDEX_IVF && common.data_type_ == DataTypes::DATA_TYPE_FLOAT &&
                common.extra_info_size_ == 0,
            "lazy IVF requires float32 without extra info");
        auto ivf = std::dynamic_pointer_cast<IVFParameter>(
            IVF::CheckAndMappingExternalParam(target, common));
        const auto partition = ivf->ivf_partition_strategy_parameter;
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            ivf->bucket_param->quantizer_parameter->ToJson()["type"].GetString() ==
                    QUANTIZATION_TYPE_VALUE_FP32 &&
                !ivf->bucket_param->use_residual_ && !ivf->use_reorder &&
                !ivf->use_attribute_filter && ivf->graph_build_threshold == 0 &&
                ivf->buckets_per_data == 1 &&
                partition->partition_strategy_type == IVFPartitionStrategyType::IVF &&
                partition->partition_train_type == IVFNearestPartitionTrainerType::KMeansTrainer &&
                !partition->enable_gpu_build,
            "unsupported lazy IVF configuration");
        const auto buckets = ivf->bucket_param->buckets_count;
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            buckets > 0 && result->transition_threshold >= static_cast<uint64_t>(buckets) &&
                ivf->train_sample_count >= buckets,
            "lazy IVF threshold and train sample count must cover every bucket");
        result->flat_param = std::dynamic_pointer_cast<BruteForceParameter>(
            BruteForce::CheckAndMappingExternalParam(JsonType{}, common));
        result->target_param = ivf;
    }
    // Generic promotion must replay the original rows, not unit vectors, even when
    // the target does not export raw data (e.g. IVF trains centroids on these rows).
    if (common.data_type_ == DataTypes::DATA_TYPE_FLOAT &&
        common.metric_ == MetricType::METRIC_TYPE_COSINE) {
        auto quantizer = std::dynamic_pointer_cast<FP32QuantizerParameter>(
            result->flat_param->base_codes_param->quantizer_parameter);
        CHECK_ARGUMENT(quantizer != nullptr, "lazy cosine replay requires fp32 flat storage");
        // Intentionally incompatible with earlier generic cosine flat snapshots:
        // normalized rows cannot recover their original norms. Legacy v1 is unchanged.
        quantizer->hold_molds = true;
    }
    return result;
}

void
GenericLazyIndex::InitFeatures() {
    this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_BUILD,
                                            IndexFeature::SUPPORT_ADD_FROM_EMPTY,
                                            IndexFeature::SUPPORT_ADD_AFTER_BUILD,
                                            IndexFeature::SUPPORT_KNN_SEARCH,
                                            IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
                                            IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID,
                                            IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID,
                                            IndexFeature::SUPPORT_SEARCH_CONCURRENT,
                                            IndexFeature::SUPPORT_ADD_CONCURRENT,
                                            IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
                                            IndexFeature::SUPPORT_DESERIALIZE_FILE,
                                            IndexFeature::SUPPORT_DESERIALIZE_READER_SET,
                                            IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
                                            IndexFeature::SUPPORT_SERIALIZE_FILE,
                                            IndexFeature::SUPPORT_SERIALIZE_WRITE_FUNC,
                                            IndexFeature::SUPPORT_GET_MEMORY_USAGE,
                                            IndexFeature::SUPPORT_CLONE});
    if (target_name_ == INDEX_HGRAPH) {
        this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_DELETE_BY_ID,
                                                IndexFeature::SUPPORT_DELETE_CONCURRENT,
                                                IndexFeature::SUPPORT_ESTIMATE_MEMORY,
                                                IndexFeature::SUPPORT_CHECK_ID_EXIST,
                                                IndexFeature::SUPPORT_UPDATE_VECTOR_CONCURRENT});
        if (common_param_.extra_info_size_ > 0) {
            this->index_feature_list_->SetFeatures(
                {IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID,
                 IndexFeature::SUPPORT_KNN_SEARCH_WITH_EX_FILTER,
                 IndexFeature::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT});
        }
        auto graph = std::dynamic_pointer_cast<HGraphParameter>(target_param_);
        const auto quantizer = graph->base_codes_param->quantizer_parameter->GetTypeName();
        const bool no_train = quantizer == QUANTIZATION_TYPE_VALUE_FP32 ||
                              quantizer == QUANTIZATION_TYPE_VALUE_FP16 ||
                              quantizer == QUANTIZATION_TYPE_VALUE_BF16 ||
                              quantizer == QUANTIZATION_TYPE_VALUE_SQ8_LOCAL ||
                              quantizer == QUANTIZATION_TYPE_VALUE_SQ4_LOCAL;
        if (no_train) {
            this->index_feature_list_->SetFeatures(
                {IndexFeature::SUPPORT_RANGE_SEARCH,
                 IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER});
        }
        if (quantizer == QUANTIZATION_TYPE_VALUE_FP32 &&
            common_param_.metric_ != MetricType::METRIC_TYPE_COSINE &&
            common_param_.data_type_ == DataTypes::DATA_TYPE_FLOAT) {
            this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS);
        }
    } else {
        this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_RANGE_SEARCH,
                                                IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER});
    }
}

void
GenericLazyIndex::SerializeStreaming(std::ostream& out_stream) const {
    static_cast<void>(out_stream);
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        "lazy does not support streaming serialization");
}
void
GenericLazyIndex::DeserializeStreaming(std::istream& in_stream) {
    static_cast<void>(in_stream);
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        "lazy does not support streaming deserialization");
}
uint32_t
GenericLazyIndex::Remove(const std::vector<int64_t>& ids, RemoveMode mode) {
    if (target_name_ != INDEX_HGRAPH) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "lazy IVF does not support remove");
    }
    return LazyIndex::Remove(ids, mode);
}
bool
GenericLazyIndex::UpdateVector(int64_t id, const DatasetPtr& data, bool force) {
    if (target_name_ != INDEX_HGRAPH) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "lazy IVF does not support update vector");
    }
    return LazyIndex::UpdateVector(id, data, force);
}

void
GenericLazyIndex::Deserialize(const BinarySet& binary) {
    CHECK_ARGUMENT(binary.Contains("lazy_index"), "missing lazy index payload");
    BinarySet adapted;
    adapted.Set(GetName(), binary.Get("lazy_index"));
    InnerIndexInterface::Deserialize(adapted);
}
void
GenericLazyIndex::Deserialize(const ReaderSet& readers) {
    CHECK_ARGUMENT(readers.Contains("lazy_index"), "missing lazy index payload");
    ReaderSet adapted;
    adapted.Set(GetName(), readers.Get("lazy_index"));
    InnerIndexInterface::Deserialize(adapted);
}
void
GenericLazyIndex::Deserialize(std::istream& input) {
    IOStreamReader reader(input);
    Deserialize(reader);
}

void
GenericLazyIndex::validate_lazy_search(const DatasetPtr& query) const {
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        query != nullptr && query->GetNumElements() == 1,
        "lazy supports only single-query search");
    ValidateQueryVectors(query);
}

namespace {
BruteForceSearchParameters
flat_hgraph_search_params(const JsonType& parameters, bool knn, MetricType metric) {
    const auto hgraph = HGraphSearchParameters::FromParsedJson(parameters);
    CHECK_ARGUMENT(hgraph.ef_search >= 1, "ef_search must be at least 1");
    if (hgraph.early_stop) {
        CHECK_ARGUMENT(knn, "distance early stop requires built-in KNN distance");
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            metric == MetricType::METRIC_TYPE_L2SQR || metric == MetricType::METRIC_TYPE_COSINE,
            "distance early stop requires l2 or cosine");
    }
    BruteForceSearchParameters flat;
    static_cast<IndexSearchParameter&>(flat) = hgraph;
    flat.use_extra_info_filter = hgraph.use_extra_info_filter;
    return flat;
}

BruteForceSearchParameters
flat_ivf_search_params(const JsonType& parameters) {
    const auto ivf = IVFSearchParameters::FromParsedJson(parameters);
    CHECK_ARGUMENT(!ivf.disable_bucket_scan, "lazy IVF does not support disable_bucket_scan");
    // The flat phase is exhaustive: only parallelism applies, not routing/reorder/timeout.
    // Unrelated root or HGraph/BruteForce fields must not change the IVF filter semantics.
    BruteForceSearchParameters flat;
    flat.parallel_search_thread_count = ivf.parallel_search_thread_count;
    return flat;
}

void
validate_materialized_ivf_search(const std::string& parameters) {
    // The target parses and validates its own parameters. Only enforce the lazy restriction.
    auto param = JsonType::Parse(parameters);
    if (param.Contains(INDEX_IVF)) {
        auto ivf = param[INDEX_IVF];
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            !ivf.Contains(IVF_SEARCH_PARAM_DISABLE_BUCKET_SCAN) ||
                !ivf[IVF_SEARCH_PARAM_DISABLE_BUCKET_SCAN].GetBool(),
            "lazy IVF does not support disable_bucket_scan");
    }
}
}  // namespace
DatasetPtr
GenericLazyIndex::KnnSearch(const DatasetPtr& query,
                            int64_t k,
                            const std::string& parameters,
                            const FilterPtr& filter) const {
    return knn_search(query, k, parameters, filter, nullptr, std::nullopt);
}

DatasetPtr
GenericLazyIndex::KnnSearchWithParsedParameters(const DatasetPtr& query,
                                                int64_t k,
                                                const std::string& parameters,
                                                const JsonType& json,
                                                std::optional<float> threshold,
                                                const FilterPtr& filter) const {
    return knn_search(query, k, parameters, filter, &json, threshold);
}

DatasetPtr
GenericLazyIndex::knn_search(const DatasetPtr& query,
                             int64_t k,
                             const std::string& parameters,
                             const FilterPtr& filter,
                             const JsonType* parsed,
                             std::optional<float> threshold) const {
    CHECK_ARGUMENT(k > 0, "lazy KNN requires positive k");
    CHECK_ARGUMENT(!parameters.empty(), "lazy KNN requires target search parameters");
    validate_lazy_search(query);
    auto index = controller_.Read();
    if (GetPhase() == Phase::FLAT) {
        std::optional<JsonType> local_json;
        if (parsed == nullptr) {
            local_json.emplace(JsonType::Parse(parameters));
            parsed = &*local_json;
        }
        const auto flat = target_name_ == INDEX_IVF
                              ? flat_ivf_search_params(*parsed)
                              : flat_hgraph_search_params(*parsed, true, common_param_.metric_);
        SearchRequest request;
        request.query_ = query;
        request.topk_ = k;
        request.threshold_ = local_json ? ParseSearchThresholdFromJson(*parsed) : threshold;
        request.filter_ = filter;
        return static_cast<BruteForce*>(index.operator->())
            ->SearchWithParsedParameters(request, flat);
    }
    if (target_name_ == INDEX_IVF) {
        validate_materialized_ivf_search(parameters);
    }
    return index->KnnSearch(query, k, parameters, filter);
}

DatasetPtr
GenericLazyIndex::KnnSearchWithParsedParameters(const DatasetPtr& query,
                                                int64_t k,
                                                const std::string& parameters,
                                                const JsonType& json,
                                                std::optional<float> threshold,
                                                const BitsetPtr& invalid) const {
    FilterPtr filter;
    if (invalid != nullptr) {
        filter = std::make_shared<BlackListFilter>(invalid, this->label_table_->GetTotalCount());
    }
    return KnnSearchWithParsedParameters(query, k, parameters, json, threshold, filter);
}

DatasetPtr
GenericLazyIndex::KnnSearchWithParsedParameters(const DatasetPtr& query,
                                                int64_t k,
                                                const std::string& parameters,
                                                const JsonType& json,
                                                std::optional<float> threshold,
                                                const std::function<bool(int64_t)>& invalid) const {
    FilterPtr filter;
    if (invalid != nullptr) {
        filter = std::make_shared<BlackListFilter>(invalid);
    }
    return KnnSearchWithParsedParameters(query, k, parameters, json, threshold, filter);
}
DatasetPtr
GenericLazyIndex::RangeSearch(const DatasetPtr& query,
                              float radius,
                              const std::string& parameters,
                              const FilterPtr& filter,
                              int64_t limited_size) const {
    CHECK_ARGUMENT(!parameters.empty(), "lazy range search requires target search parameters");
    validate_lazy_search(query);
    if (!CheckFeature(IndexFeature::SUPPORT_RANGE_SEARCH)) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "lazy index does not support range search");
    }
    auto index = controller_.Read();
    if (GetPhase() == Phase::FLAT) {
        const auto json = JsonType::Parse(parameters);
        const auto flat = target_name_ == INDEX_IVF
                              ? flat_ivf_search_params(json)
                              : flat_hgraph_search_params(json, false, common_param_.metric_);
        SearchRequest request;
        request.mode_ = SearchMode::RANGE_SEARCH;
        request.query_ = query;
        request.radius_ = radius;
        request.limited_size_ = limited_size;
        request.filter_ = filter;
        return static_cast<BruteForce*>(index.operator->())
            ->SearchWithParsedParameters(request, flat);
    }
    if (target_name_ == INDEX_IVF) {
        validate_materialized_ivf_search(parameters);
    }
    return index->RangeSearch(query, radius, parameters, filter, limited_size);
}
bool
GenericLazyIndex::UpdateId(int64_t old_id, int64_t new_id) {
    static_cast<void>(old_id);
    static_cast<void>(new_id);
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "lazy does not support UpdateId");
}
std::vector<IndexDetailInfo>
GenericLazyIndex::GetIndexDetailInfos() const {
    auto index = controller_.Read();
    return index->GetIndexDetailInfos();
}
DetailDataPtr
GenericLazyIndex::GetDetailDataByName(const std::string& name, IndexDetailInfo& info) const {
    auto index = controller_.Read();
    return index->GetDetailDataByName(name, info);
}
}  // namespace vsag
