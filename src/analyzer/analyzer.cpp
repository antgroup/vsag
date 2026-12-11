
// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use hgraph_ file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "analyzer.h"

#include <chrono>
#include <nlohmann/json.hpp>
#include <utility>

#include "analyze_options.h"
#include "hgraph_analyzer.h"
#include "inner_string_params.h"
#include "pyramid_analyzer.h"
#include "simq_analyzer.h"
#include "sindi_analyzer.h"

namespace vsag {

AnalyzerBasePtr
CreateAnalyzer(const InnerIndexInterface* index, const AnalyzerParam& param) {
    if (index == nullptr) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "Index pointer is null when creating analyzer");
    }
    auto* index_no_const = const_cast<InnerIndexInterface*>(index);
    if (dynamic_cast<HGraph*>(index_no_const) != nullptr) {
        auto* hgraph = dynamic_cast<HGraph*>(index_no_const);
        return std::make_shared<HGraphAnalyzer>(hgraph, param);
    }
    if (dynamic_cast<Pyramid*>(index_no_const) != nullptr) {
        auto* pyramid = dynamic_cast<Pyramid*>(index_no_const);
        return std::make_shared<PyramidAnalyzer>(pyramid, param);
    }
    if (dynamic_cast<SINDI*>(index_no_const) != nullptr) {
        auto* sindi = dynamic_cast<SINDI*>(index_no_const);
        return std::make_shared<SINDIAnalyzer>(sindi, param);
    }
    if (dynamic_cast<SIMQ*>(index_no_const) != nullptr) {
        auto* simq = dynamic_cast<SIMQ*>(index_no_const);
        return std::make_shared<SIMQAnalyzer>(simq, param);
    }
    throw VsagException(
        ErrorType::UNSUPPORTED_INDEX_OPERATION,
        fmt::format("Unsupported index type ({}) for analyzer creation", index->GetName()));
}

void
AddAnalysisMetadata(JsonType& stats,
                    const std::string& index_type,
                    const std::string& analysis_type,
                    const std::string& status,
                    uint64_t sample_count,
                    int64_t topk) {
    auto metadata = stats["_analysis"];
    for (const auto& [name, value] : stats.GetInnerJson()->items()) {
        if (name != "_analysis" && value.is_object() && value.contains("skipped_reason") &&
            value["skipped_reason"].is_string()) {
            metadata["skipped"][name].SetString(value["skipped_reason"].get<std::string>());
        }
    }
    const bool has_skipped = metadata.GetInnerJson()->is_object() && metadata.Contains("skipped") &&
                             not metadata["skipped"].GetInnerJson()->empty();
    const auto effective_status = status == "complete" && has_skipped ? "partial" : status;
    metadata["schema_version"].SetInt(1);
    metadata["index_type"].SetString(index_type);
    metadata["analysis_type"].SetString(analysis_type);
    metadata["status"].SetString(effective_status);
    metadata["consistency"].SetString("weak_snapshot");
    // Analyzers that compute a recall reference overwrite this with exact/approximate.
    if (not metadata.Contains("reference")) {
        metadata["reference"].SetString(analysis_reference::kNone);
    }
    if (sample_count > 0) {
        metadata["sample_count"].SetUint64(sample_count);
    }
    if (topk > 0) {
        metadata["topk"].SetInt64(topk);
    }
}

void
SetAnalysisReference(JsonType& stats, const std::string& reference) {
    stats["_analysis"]["reference"].SetString(reference);
}

bool
CodesAreLossless(const FlattenInterfacePtr& codes, DataTypes data_type, MetricType metric) {
    if (codes == nullptr) {
        return false;
    }
    // Native fp16/bf16 inputs reach fp32 storage through a QuantizerAdapter, which keeps them
    // exact; the adapter prefix is stripped before classifying the underlying quantizer. The int8
    // quantizer only stores int8 input and copies its bytes unchanged, and the binary quantizer
    // only stores binary input and keeps its bits.
    const std::string quantizer_name = codes->GetQuantizerName();
    const auto name = GetBaseQuantizerName(quantizer_name);
    if (name == QUANTIZATION_TYPE_VALUE_FP32 or name == QUANTIZATION_TYPE_VALUE_INT8) {
        return true;
    }
    if (name == QUANTIZATION_TYPE_VALUE_BINARY) {
        return data_type == DataTypes::DATA_TYPE_BINARY;
    }
    // Matching half-precision storage copies native fp16/bf16 input bytes unchanged, except under
    // cosine, where the input is normalized and re-rounded before it is stored.
    if (metric == MetricType::METRIC_TYPE_COSINE) {
        return false;
    }
    return (name == QUANTIZATION_TYPE_VALUE_FP16 and data_type == DataTypes::DATA_TYPE_FP16) or
           (name == QUANTIZATION_TYPE_VALUE_BF16 and data_type == DataTypes::DATA_TYPE_BF16);
}

BasicIndexAnalyzer::BasicIndexAnalyzer(const InnerIndexInterface* index, const AnalyzerParam& param)
    : AnalyzerBase(param.allocator, 0), index_(index) {
}

BasicIndexAnalyzer::BasicIndexAnalyzer(const InnerIndexInterface* index,
                                       const AnalyzerParam& param,
                                       AnalyzeOptionSupport analyze_support)
    : AnalyzerBase(param.allocator, 0),
      index_(index),
      analyze_support_(std::move(analyze_support)) {
}

JsonType
BasicIndexAnalyzer::GetStats() {
    JsonType stats;
    std::string status = "complete";
    const auto live_count = index_->GetNumElements();
    stats["total_count"].SetInt64(live_count);
    stats["live_count"].SetInt64(live_count);
    try {
        const auto deleted_count = index_->GetNumberRemoved();
        stats["deleted_count"].SetInt64(deleted_count);
        stats["total_count"].SetInt64(live_count + deleted_count);
    } catch (const VsagException&) {
        status = "partial";
        stats["_analysis"]["skipped"]["deleted_count"].SetString(
            "index does not expose deleted count");
    }
    AddAnalysisMetadata(stats, index_->GetName(), "stats", status);
    return stats;
}

JsonType
BasicIndexAnalyzer::AnalyzeIndexBySearch(const SearchRequest& request) {
    CHECK_ARGUMENT(request.query_ != nullptr, "analysis query cannot be null");
    CHECK_ARGUMENT(request.topk_ > 0, "analysis topk must be greater than 0");
    const auto query_count = request.query_->GetNumElements();
    CHECK_ARGUMENT(query_count > 0, "analysis query must contain at least one vector");
    JsonType stats;
    // The generic analyzer has no access to analyze input files, so every requested
    // analyze path is reported as skipped instead of being silently ignored.
    ReportUnsupportedAnalyzeOptions(
        stats, AnalyzeOptions::Parse(request.params_str_), analyze_support_);
    if (index_->GetNumElements() == 0) {
        stats["_analysis"]["skipped"]["search"].SetString("index is empty");
        AddAnalysisMetadata(
            stats, index_->GetName(), "search", "not_applicable", query_count, request.topk_);
        return stats;
    }
    const auto begin = std::chrono::steady_clock::now();
    DatasetPtr result;
    try {
        result = index_->SearchWithRequest(request);
    } catch (const VsagException& exception) {
        if (exception.error_.type != ErrorType::UNSUPPORTED_INDEX_OPERATION) {
            throw;
        }
        result =
            index_->KnnSearch(request.query_, request.topk_, request.params_str_, request.filter_);
    }
    const auto elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    stats["time_cost_query"].SetFloat(
        static_cast<float>(elapsed / static_cast<double>(query_count)));
    stats["result_count"].SetInt64(result == nullptr ? 0 : result->GetDim());
    stats["_analysis"]["skipped"]["recall_query"].SetString("ground truth was not requested");
    AddAnalysisMetadata(stats, index_->GetName(), "search", "partial", query_count, request.topk_);
    return stats;
}

}  // namespace vsag
