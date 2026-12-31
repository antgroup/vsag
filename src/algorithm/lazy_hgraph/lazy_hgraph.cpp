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

#include "lazy_hgraph.h"

#include <fmt/format.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <vector>

#include "algorithm/lazy_index/lazy_index_storage.h"
#include "analyzer/analyzer.h"
#include "dataset_impl.h"
#include "impl/graph_build_helper.h"
#include "index_common_param.h"
#include "index_feature_list.h"
#include "inner_string_params.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "vsag/constants.h"

namespace vsag {

namespace {

const char* const LAZY_HGRAPH_TRANSITION_THRESHOLD = "transition_threshold";
const char* const LAZY_HGRAPH_HGRAPH = "hgraph";

constexpr uint64_t LAZY_HGRAPH_MAGIC = 0x4C415A5948475246ULL;  // "LAZYHGRF"
constexpr uint64_t LAZY_HGRAPH_VERSION = 1;

void
reject_flat_param(const JsonType& external_param, const char* key) {
    CHECK_ARGUMENT(
        not external_param.Contains(key),
        fmt::format("lazy_hgraph flat phase is fixed to fp32 and does not accept {}", key));
}

uint64_t
parse_transition_threshold(const JsonType& threshold_json) {
    CHECK_ARGUMENT(threshold_json.IsNumberInteger(),
                   "lazy_hgraph transition_threshold must be an integer");
    if (threshold_json.IsNumberUnsigned()) {
        const auto threshold_value = threshold_json.GetUint64();
        CHECK_ARGUMENT(threshold_value > 0, "lazy_hgraph transition_threshold must be positive");
        return threshold_value;
    }
    const auto threshold_value = threshold_json.GetInt();
    CHECK_ARGUMENT(threshold_value > 0, "lazy_hgraph transition_threshold must be positive");
    return static_cast<uint64_t>(threshold_value);
}

JsonType
make_lazy_inner_json(uint64_t transition_threshold,
                     const ParamPtr& flat_param,
                     const ParamPtr& graph_param) {
    JsonType inner_json;
    inner_json["type"].SetString(INDEX_LAZY_HGRAPH);
    inner_json[LAZY_HGRAPH_TRANSITION_THRESHOLD].SetUint64(transition_threshold);
    inner_json["flat"].SetJson(flat_param->ToJson());
    inner_json[LAZY_HGRAPH_HGRAPH].SetJson(graph_param->ToJson());
    return inner_json;
}

LazyHGraphParameterPtr
checked_lazy_hgraph_param(const ParamPtr& param) {
    auto lazy_param = std::dynamic_pointer_cast<LazyHGraphParameter>(param);
    CHECK_ARGUMENT(lazy_param != nullptr, "lazy_hgraph parameter must be LazyHGraphParameter");
    return lazy_param;
}

const LazyHGraphParameterPtr&
checked_lazy_hgraph_param(const LazyHGraphParameterPtr& param) {
    CHECK_ARGUMENT(param != nullptr, "lazy_hgraph parameter must be LazyHGraphParameter");
    // EstimateMemory creates a temporary graph with the same backend parameters.
    // Reject before promotion or any temporary instance can reopen live files.
    if (param->graph_param && param->graph_param->HasExternalGDAQStorage()) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "lazy_hgraph requires in-memory GDAQ storage");
    }
    // Constructor callers pass an owned parameter lvalue and consume this reference immediately.
    // NOLINTNEXTLINE(bugprone-return-const-ref-from-parameter)
    return param;
}

}  // namespace

ParamPtr
LazyHGraph::CheckAndMappingExternalParam(const JsonType& external_param,
                                         const IndexCommonParam& common_param) {
    const bool supported_dtype = common_param.data_type_ == DataTypes::DATA_TYPE_FLOAT or
                                 common_param.data_type_ == DataTypes::DATA_TYPE_FP16 or
                                 common_param.data_type_ == DataTypes::DATA_TYPE_BF16;
    CHECK_ARGUMENT(supported_dtype,
                   "lazy_hgraph only supports float32, float16 or bfloat16 vectors");
    reject_flat_param(external_param, INDEX_BRUTE_FORCE);
    reject_flat_param(external_param, "bruteforce");
    reject_flat_param(external_param, "flat");
    reject_flat_param(external_param, "flat_quantization_type");
    reject_flat_param(external_param, "flat_base_quantization_type");

    uint64_t transition_threshold = 1000;
    if (external_param.Contains(LAZY_HGRAPH_TRANSITION_THRESHOLD)) {
        transition_threshold =
            parse_transition_threshold(external_param[LAZY_HGRAPH_TRANSITION_THRESHOLD]);
    }
    CHECK_ARGUMENT(transition_threshold > 0, "lazy_hgraph transition_threshold must be positive");

    JsonType hgraph_json;
    if (external_param.Contains(LAZY_HGRAPH_HGRAPH)) {
        hgraph_json = external_param[LAZY_HGRAPH_HGRAPH];
    }

    // Precise FP32 user-defined IO pairs cannot be reused across temporary HGraph instances
    // that LazyHGraph creates during EstimateMemory. Those
    // temporaries share the same Reader/Writer pair, resize the backing store to a small
    // initial capacity, and permanently truncate the live index's remaining codes. Reject
    // this backend until the pair can supply independent storage for transient instances.
    //
    // Check every possible placement of the io type key so an outer default like
    // "block_memory_io" does not mask a nested "user_defined_io" in index_param.hgraph.
    {
        std::string pt;
        if (external_param.Contains("precise_io_type")) {
            pt = external_param["precise_io_type"].GetString();
        }
        if (!pt.empty() && pt == IO_TYPE_VALUE_USER_DEFINED_IO) {
            throw VsagException(
                ErrorType::UNSUPPORTED_INDEX_OPERATION,
                "lazy_hgraph does not support user_defined_io: its temporary instances "
                "would share the Reader/Writer pair and truncate the backing store");
        }
        pt.clear();
        if (hgraph_json.Contains("precise_io_type")) {
            pt = hgraph_json["precise_io_type"].GetString();
        }
        if (!pt.empty() && pt == IO_TYPE_VALUE_USER_DEFINED_IO) {
            throw VsagException(
                ErrorType::UNSUPPORTED_INDEX_OPERATION,
                "lazy_hgraph does not support user_defined_io: its temporary instances "
                "would share the Reader/Writer pair and truncate the backing store");
        }
    }

    return MapLazyHGraphBackends(hgraph_json, transition_threshold, common_param, true);
}

LazyHGraphParameterPtr
MapLazyHGraphBackends(const JsonType& hgraph_json,
                      uint64_t threshold,
                      const IndexCommonParam& common_param,
                      bool preserve_legacy_roundtrip) {
    JsonType flat_json;
    if ((common_param.data_type_ == DataTypes::DATA_TYPE_FP16 or
         common_param.data_type_ == DataTypes::DATA_TYPE_BF16) and
        common_param.metric_ == MetricType::METRIC_TYPE_COSINE) {
        // Replay the original half values, not half-rounded normalized codes.
        flat_json[STORE_RAW_VECTOR].SetBool(true);
    }
    auto flat_param = BruteForce::CheckAndMappingExternalParam(flat_json, common_param);
    auto graph_param = HGraph::CheckAndMappingExternalParam(hgraph_json, common_param);

    auto lazy_param = std::make_shared<LazyHGraphParameter>();
    if (preserve_legacy_roundtrip) {
        // HGraphParameter::ToJson omits some fields (e.g. build_by_base and graph_type
        // for ODescent). Do not silently change the behavior of the legacy entry point.
        lazy_param->FromJson(make_lazy_inner_json(threshold, flat_param, graph_param));
    } else {
        lazy_param->transition_threshold = threshold;
        lazy_param->flat_param = std::static_pointer_cast<BruteForceParameter>(flat_param);
        lazy_param->graph_param = std::static_pointer_cast<HGraphParameter>(graph_param);
        // The legacy JSON roundtrip resets this non-serialized field.
        lazy_param->graph_param->data_type = DataTypes::DATA_TYPE_FLOAT;
    }
    return lazy_param;
}

LazyHGraph::LazyHGraph(const ParamPtr& param, const IndexCommonParam& common_param)
    : LazyHGraph(checked_lazy_hgraph_param(param), common_param) {
}

LazyHGraph::LazyHGraph(const LazyHGraphParameterPtr& param, const IndexCommonParam& common_param)
    : LazyIndex(checked_lazy_hgraph_param(param),
                common_param,
                param->transition_threshold,
                param->flat_param,
                param->graph_param,
                [](const ParamPtr& target, const IndexCommonParam& common) -> InnerIndexPtr {
                    return std::make_shared<HGraph>(target, common);
                }) {
}

void
LazyHGraph::WriteSnapshot(StreamWriter& writer, const InnerIndexInterface& index) const {
    StreamWriter::WriteObj(writer, LAZY_HGRAPH_MAGIC);
    StreamWriter::WriteObj(writer, LAZY_HGRAPH_VERSION);
    StreamWriter::WriteObj(writer, static_cast<uint8_t>(GetPhase()));
    index.Serialize(writer);
}

void
LazyHGraph::Deserialize(StreamReader& reader) {
    uint64_t magic = 0;
    uint64_t version = 0;
    StreamReader::ReadObj(reader, magic);
    StreamReader::ReadObj(reader, version);
    CHECK_ARGUMENT(magic == LAZY_HGRAPH_MAGIC, "invalid lazy_hgraph magic");
    CHECK_ARGUMENT(version == LAZY_HGRAPH_VERSION, "unsupported lazy_hgraph version");

    uint8_t phase_value = 0;
    StreamReader::ReadObj(reader, phase_value);
    CHECK_ARGUMENT(phase_value <= static_cast<uint8_t>(Phase::GRAPH), "invalid lazy_hgraph phase");
    auto phase = static_cast<Phase>(phase_value);
    controller_.Restore(
        phase, reader, [this] { return std::make_shared<BruteForce>(flat_param_, common_param_); });
}

void
LazyHGraph::InitFeatures() {
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_ADD_FROM_EMPTY,
        IndexFeature::SUPPORT_BUILD,
        IndexFeature::SUPPORT_ADD_AFTER_BUILD,
        IndexFeature::SUPPORT_DELETE_BY_ID,
        IndexFeature::SUPPORT_KNN_SEARCH,
        IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
        IndexFeature::SUPPORT_RANGE_SEARCH,
        IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER,
        IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID,
        IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID,
        IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS,
        IndexFeature::SUPPORT_SEARCH_CONCURRENT,
        IndexFeature::SUPPORT_ADD_CONCURRENT,
        IndexFeature::SUPPORT_DELETE_CONCURRENT,
        IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_DESERIALIZE_FILE,
        IndexFeature::SUPPORT_DESERIALIZE_READER_SET,
        IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_SERIALIZE_FILE,
        IndexFeature::SUPPORT_SERIALIZE_WRITE_FUNC,
        IndexFeature::SUPPORT_ESTIMATE_MEMORY,
        IndexFeature::SUPPORT_GET_MEMORY_USAGE,
        IndexFeature::SUPPORT_CHECK_ID_EXIST,
        IndexFeature::SUPPORT_CLONE,
        IndexFeature::SUPPORT_UPDATE_VECTOR_CONCURRENT,
    });
    if (this->common_param_.extra_info_size_ > 0) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_KNN_SEARCH_WITH_EX_FILTER);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT);
    }
}

}  // namespace vsag
