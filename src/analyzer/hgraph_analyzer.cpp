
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

#include "hgraph_analyzer.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "data_type.h"
#include "datacell/rabitq_split_datacell.h"
#include "impl/heap/standard_heap.h"
#include "inner_string_params.h"
#include "simd/basic_func.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "simd/normalize.h"
#include "utils/half_input.h"
#include "utils/search_threshold.h"
#include "vsag/constants.h"

namespace vsag {

namespace {

/// Mirrors the `hgraph.use_extra_info_filter` search parameter, so the reference applies the
/// request filter the same way the search does.
bool
uses_extra_info_filter(const std::string& search_params) {
    if (search_params.empty()) {
        return false;
    }
    // Malformed or mistyped parameters are left to the search, which reports them as
    // INVALID_ARGUMENT through the analysis error path.
    try {
        const auto params = JsonType::Parse(search_params);
        const auto* json = params.GetInnerJson();
        if (not json->is_object() or not json->contains(INDEX_HGRAPH)) {
            return false;
        }
        const auto& hgraph = (*json)[INDEX_HGRAPH];
        return hgraph.is_object() and hgraph.contains(HGRAPH_USE_EXTRA_INFO_FILTER) and
               hgraph[HGRAPH_USE_EXTRA_INFO_FILTER].is_boolean() and
               hgraph[HGRAPH_USE_EXTRA_INFO_FILTER].get<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace

namespace {

/// Reported when every sampled query has an empty recall reference (for example when a filter
/// rejects every reference neighbor).
constexpr const char* NO_GROUNDTRUTH_REASON = "no ground-truth neighbors pass the filter";

void
mark_duplicate_ids(const GraphInterfacePtr& graph,
                   InnerIdType total_count,
                   Vector<bool>& visited,
                   Vector<bool>* is_duplicate_ids = nullptr) {
    for (InnerIdType i = 0; i < total_count; ++i) {
        if (visited[i]) {
            continue;
        }

        const auto duplicate_ids = graph->GetDuplicateIds(i);
        if (duplicate_ids.empty()) {
            continue;
        }

        for (const auto& duplicate_id : duplicate_ids) {
            if (duplicate_id < total_count) {
                visited[duplicate_id] = true;
                if (is_duplicate_ids != nullptr) {
                    (*is_duplicate_ids)[duplicate_id] = true;
                }
            }
        }
    }
}

/// Causes of one missed reference neighbor, derived from the recorded reasoning trace only.
enum class MissedRecallCause : uint8_t {
    NEVER_REACHED = 0,
    EVICTED_FROM_CANDIDATES,
    LOST_IN_REORDER,
    TOPK_CUT,
    UNKNOWN,
};

const char*
missed_recall_cause_name(MissedRecallCause cause) {
    switch (cause) {
        case MissedRecallCause::NEVER_REACHED:
            return "never_reached";
        case MissedRecallCause::EVICTED_FROM_CANDIDATES:
            return "evicted_from_candidates";
        case MissedRecallCause::LOST_IN_REORDER:
            return "lost_in_reorder";
        case MissedRecallCause::TOPK_CUT:
            return "topk_cut";
        case MissedRecallCause::UNKNOWN:
            break;
    }
    return "unknown";
}

/// Flags the reasoning report records for one expected label the search did not return. The
/// eviction flags the report carries are informational: the cause is read from the candidate pool
/// probe, because the search also drops candidates without recording an eviction.
struct MissedTraceFlags {
    bool visited{false};
    int32_t visited_at_hop{-1};
    bool filter_rejected{false};
};

/// The evidence a reasoning report gives about the expected labels it missed.
struct ReasoningEvidence {
    bool trusted{false};
    std::unordered_map<int64_t, MissedTraceFlags> traces;
};

/// The report is trusted only when the search succeeded and the route records its events. Only
/// the plain bottom-graph traversal tags visits, so the MCI, hybrid traversal and brute-force
/// routes cannot explain a miss and their evidence is discarded. Every label the report lists was
/// missed by definition, so the flags read here describe missed targets.
ReasoningEvidence
read_reasoning_evidence(const std::string& reasoning_report, const std::string& statistics) {
    ReasoningEvidence evidence;
    const auto report = nlohmann::json::parse(reasoning_report, nullptr, false);
    if (report.is_discarded() or not report.is_object()) {
        return evidence;
    }
    const auto meta = report.find("meta");
    if (meta == report.end() or not meta->is_object()) {
        return evidence;
    }
    const auto status = meta->find("status");
    if (status == meta->end() or not status->is_string() or status->get<std::string>() != "ok") {
        return evidence;
    }
    const auto route_stats = nlohmann::json::parse(statistics, nullptr, false);
    if (not route_stats.is_discarded() and route_stats.is_object()) {
        const auto route = route_stats.find("mci_hybrid_route");
        if (route != route_stats.end() and route->is_string()) {
            const auto name = route->get<std::string>();
            if (name != "hgraph" and name != "disabled") {
                return evidence;
            }
        }
    }
    const auto analysis = report.find("expected_analysis");
    if (analysis == report.end() or not analysis->is_object()) {
        return evidence;
    }
    const auto missed = analysis->find("missed_targets");
    if (missed == analysis->end() or not missed->is_array()) {
        return evidence;
    }
    try {
        for (const auto& item : *missed) {
            if (not item.is_object()) {
                continue;
            }
            const auto label = item.find("label");
            if (label == item.end() or not label->is_number_integer()) {
                continue;
            }
            MissedTraceFlags flags;
            flags.visited = item.value("was_visited", false);
            flags.visited_at_hop = item.value("visited_at_hop", -1);
            flags.filter_rejected = item.value("filter_rejected", false);
            evidence.traces[label->get<int64_t>()] = flags;
        }
    } catch (const std::exception&) {
        return ReasoningEvidence{};
    }
    evidence.trusted = true;
    return evidence;
}

}  // namespace

DatasetPtr
HGraphAnalyzer::make_query_dataset(const float* native_query) const {
    auto query = Dataset::Make()->Dim(dim_)->NumElements(1)->Owner(false);
    // Sample rows hold native values inside float-sized scratch storage.
    if (hgraph_->data_type_ == DataTypes::DATA_TYPE_FP16 or
        hgraph_->data_type_ == DataTypes::DATA_TYPE_BF16) {
        query->Float16Vectors(reinterpret_cast<const uint16_t*>(native_query));
    } else if (hgraph_->data_type_ == DataTypes::DATA_TYPE_INT8) {
        query->Int8Vectors(reinterpret_cast<const int8_t*>(native_query));
    } else if (hgraph_->data_type_ == DataTypes::DATA_TYPE_BINARY) {
        query->BinaryVectors(reinterpret_cast<const uint8_t*>(native_query));
    } else {
        query->Float32Vectors(native_query);
    }
    return query;
}

FlattenInterfacePtr
HGraphAnalyzer::select_precise_codes() const {
    auto codes = hgraph_->has_precise_reorder() ? hgraph_->high_precise_codes_
                                                : hgraph_->basic_flatten_codes_;
    if (hgraph_->create_new_raw_vector_ and hgraph_->raw_vector_ != nullptr) {
        codes = hgraph_->raw_vector_;
    }
    return codes == nullptr ? hgraph_->basic_flatten_codes_ : codes;
}

Vector<int64_t>
HGraphAnalyzer::GetComponentCount() {
    // graph connection
    Vector<bool> visited(total_count_, false, allocator_);
    Vector<int64_t> component_sizes(allocator_);
    if (hgraph_->support_duplicate_) {
        mark_duplicate_ids(hgraph_->bottom_graph_, hgraph_->total_count_, visited);
    }
    for (int64_t i = 0; i < total_count_; ++i) {
        if (not visited[i] and not hgraph_->label_table_->IsRemoved(i)) {
            int64_t component_size = 0;
            std::queue<int64_t> q;
            q.push(i);
            visited[i] = true;
            while (not q.empty()) {
                auto node = q.front();
                q.pop();
                component_size++;
                Vector<InnerIdType> neighbors(allocator_);
                hgraph_->bottom_graph_->GetNeighbors(node, neighbors);
                for (const auto& nb : neighbors) {
                    if (not visited[nb] and not hgraph_->label_table_->IsRemoved(nb)) {
                        visited[nb] = true;
                        q.push(nb);
                    }
                }
            }
            component_sizes.push_back(component_size);
        }
    }
    return component_sizes;
}

void
HGraphAnalyzer::calculate_base_groundtruth() {
    if (not base_ground_truth_.empty()) {
        return;
    }
    is_duplicate_ids_.resize(this->total_count_, false);
    Vector<bool> visited(this->total_count_, false, allocator_);
    if (this->hgraph_->support_duplicate_) {
        mark_duplicate_ids(hgraph_->bottom_graph_, this->total_count_, visited, &is_duplicate_ids_);
    }

    {
        base_sample_ids_.resize(this->total_count_);
        std::iota(base_sample_ids_.begin(), base_sample_ids_.end(), 0);
        std::random_device rd;
        std::mt19937 rng(rd());
        std::shuffle(base_sample_ids_.begin(), base_sample_ids_.end(), rng);
        Vector<InnerIdType> unique_sample_ids(allocator_);
        for (const auto& id : base_sample_ids_) {
            if (not is_duplicate_ids_[id]) {
                unique_sample_ids.push_back(id);
            }
            if (unique_sample_ids.size() >= static_cast<size_t>(this->base_sample_size_)) {
                break;
            }
        }
        this->base_sample_size_ = unique_sample_ids.size();
        base_sample_ids_.swap(unique_sample_ids);
    }
    base_sample_datas_.resize(static_cast<std::vector<float>::size_type>(base_sample_size_) *
                              static_cast<std::vector<float>::size_type>(dim_));
    const auto codes = select_precise_codes();
    const bool fused_half_samples = (hgraph_->data_type_ == DataTypes::DATA_TYPE_FP16 or
                                     hgraph_->data_type_ == DataTypes::DATA_TYPE_BF16) and
                                    hgraph_->rabitq_fused_datacell_ != nullptr and
                                    hgraph_->rabitq_split_codes_ != nullptr and
                                    codes.get() == hgraph_->basic_flatten_codes_.get();
    Vector<uint16_t> native_sample(fused_half_samples ? dim_ : 0, allocator_);
    for (uint64_t i = 0; i < this->base_sample_size_; ++i) {
        const InnerIdType sample_id = base_sample_ids_[i];
        auto* sample = base_sample_datas_.data() + i * dim_;
        if (not fused_half_samples) {
            hgraph_->GetVectorByInnerId(sample_id, sample);
            continue;
        }
        auto buffer = codes->AcquireCodesById(sample_id);
        if (buffer) {
            codes->Decode(buffer.Data(), sample);
            continue;
        }
        // The fused fallback returns FP32, unlike the native quantizer adapter.
        if (not hgraph_->rabitq_split_codes_->DecodeFusedById(sample_id, sample)) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                fmt::format("failed to decode analysis sample {}", sample_id));
        }
        for (uint64_t d = 0; d < dim_; ++d) {
            native_sample[d] = hgraph_->data_type_ == DataTypes::DATA_TYPE_FP16
                                   ? generic::FloatToFP16(sample[d])
                                   : generic::FloatToBF16(sample[d]);
        }
        std::memcpy(sample, native_sample.data(), dim_ * sizeof(uint16_t));
    }
    calculate_groundtruth(base_sample_datas_,
                          base_sample_ids_,
                          base_ground_truth_,
                          this->base_sample_size_,
                          hgraph_->create_search_filter(nullptr, false),
                          nullptr);
}

float
HGraphAnalyzer::GetBaseAvgDistance() {
    calculate_base_groundtruth();
    return get_avg_distance(base_sample_ids_, base_ground_truth_).value_or(0.0F);
}

float
HGraphAnalyzer::GetNeighborRecall() {
    calculate_base_groundtruth();
    float neighbor_recall = 0.0F;
    for (const auto& id : base_sample_ids_) {
        // get neighbors from graph
        Vector<InnerIdType> neighbors(allocator_);
        hgraph_->bottom_graph_->GetNeighbors(id, neighbors);

        DistHeapPtr groundtruth = base_ground_truth_[id];
        std::unordered_set<InnerIdType> gt_set;
        const auto* gt_data = groundtruth->GetData();
        auto neighbor_count = std::min<uint64_t>(neighbors.size(), groundtruth->Size());
        for (uint32_t i = 0; i < neighbor_count; ++i) {
            gt_set.insert(gt_data[i].second);
        }

        uint32_t hit_count = 0;
        for (const auto& nb : neighbors) {
            if (gt_set.find(nb) != gt_set.end()) {
                hit_count++;
            }
        }
        neighbor_recall += static_cast<float>(hit_count) / static_cast<float>(neighbor_count);
    }
    return neighbor_recall / static_cast<float>(this->base_sample_size_);
}

float
HGraphAnalyzer::GetDuplicateRatio() {
    if (hgraph_->support_duplicate_) {
        is_duplicate_ids_.assign(this->total_count_, false);
        Vector<bool> visited(this->total_count_, false, allocator_);
        mark_duplicate_ids(hgraph_->bottom_graph_, this->total_count_, visited, &is_duplicate_ids_);

        int duplicate_count = 0;
        for (bool is_duplicate : is_duplicate_ids_) {
            if (is_duplicate) {
                duplicate_count++;
            }
        }
        return static_cast<float>(duplicate_count) / static_cast<float>(this->total_count_);
    }

    // Sieve method: progressively filter candidate duplicate groups
    calculate_base_groundtruth();
    auto codes = select_precise_codes();
    constexpr float epsilon = 2e-6F;

    // Initialize with all vectors as a single group
    Vector<Vector<InnerIdType>> groups(allocator_);
    groups.emplace_back(total_count_, allocator_);
    std::iota(groups[0].begin(), groups[0].end(), 0);

    // Process each query to sieve groups
    for (uint64_t q = 0; q < base_sample_size_ && !groups.empty(); ++q) {
        Vector<Vector<InnerIdType>> new_groups(allocator_);
        auto comp = codes->FactoryComputer(base_sample_datas_.data() + q * dim_);

        for (auto& group : groups) {
            Vector<float> dists(group.size(), allocator_);
            codes->Query(dists.data(), comp, group.data(), group.size());

            Vector<std::pair<float, InnerIdType>> sorted(group.size(), allocator_);
            for (size_t i = 0; i < group.size(); ++i) {
                sorted[i] = {dists[i], group[i]};
            }
            std::sort(sorted.begin(), sorted.end());

            Vector<InnerIdType> sub(allocator_);
            sub.push_back(sorted[0].second);
            float first_dist = sorted[0].first;
            for (size_t i = 1; i < sorted.size(); ++i) {
                if (sorted[i].first - first_dist <= epsilon) {
                    sub.push_back(sorted[i].second);
                } else {
                    if (sub.size() > 1) {
                        new_groups.push_back(std::move(sub));
                    }
                    sub.clear();
                    sub.push_back(sorted[i].second);
                    first_dist = sorted[i].first;
                }
            }
            if (sub.size() > 1) {
                new_groups.push_back(std::move(sub));
            }
        }
        groups = std::move(new_groups);
    }

    // Count duplicates
    uint64_t duplicate_count = 0;
    for (const auto& group : groups) {
        duplicate_count += group.size() - 1;
        for (size_t i = 1; i < group.size(); ++i) {
            is_duplicate_ids_[group[i]] = true;
        }
    }
    return static_cast<float>(duplicate_count) / static_cast<float>(total_count_);
}

float
HGraphAnalyzer::GetBaseSearchRecall(const std::string& search_param) {
    calculate_base_groundtruth();
    calculate_base_search_result(search_param);
    return get_search_recall(
               this->base_sample_size_, base_sample_ids_, base_ground_truth_, base_search_result_)
        .value_or(0.0F);
}

void
HGraphAnalyzer::calculate_base_search_result(const std::string& search_param) {
    if (base_search_result_.empty()) {
        base_search_time_ms_ = calculate_search_result(base_sample_datas_,
                                                       base_sample_ids_,
                                                       base_search_result_,
                                                       search_param,
                                                       this->base_sample_size_,
                                                       nullptr);
    }
}

float
HGraphAnalyzer::GetQuantizationError(const std::string& search_param) {
    calculate_base_search_result(search_param);
    if (not hgraph_->use_reorder_) {
        return 0.0F;
    }
    return std::get<0>(calculate_quantization_result(
        base_sample_datas_, base_sample_ids_, base_search_result_, this->base_sample_size_));
}

std::tuple<float, float>
HGraphAnalyzer::calculate_quantization_result(
    const Vector<float>& sample_datas,
    const Vector<InnerIdType>& sample_ids,
    const UnorderedMap<InnerIdType, Vector<LabelType>>& search_result,
    uint32_t sample_size) {
    float total_quantization_error = 0.0F;
    float total_quantization_inversion_count_rate = 0.0F;
    uint32_t valid_sample_count = 0;
    uint32_t valid_inversion_sample_count = 0;
    const InnerIndexInterface& index = *hgraph_;
    for (int i = 0; i < sample_size; ++i) {
        auto id = sample_ids[i];
        const auto& result = search_result.at(id);
        const auto actual_topk = std::min<uint32_t>(topk_, result.size());
        if (actual_topk == 0) {
            continue;
        }
        const auto query =
            make_query_dataset(sample_datas.data() + static_cast<uint64_t>(i) * dim_);
        float sample_error = 0.0F;
        auto base_result = index.CalcDistancesById(query, result.data(), actual_topk, false);
        auto precise_result = index.CalcDistancesById(query, result.data(), actual_topk, true);
        if (base_result == nullptr or precise_result == nullptr) {
            continue;
        }
        const auto* base_distance = base_result->GetDistances();
        const auto* precise_distance = precise_result->GetDistances();
        if (base_distance == nullptr or precise_distance == nullptr) {
            continue;
        }
        const auto* base_valids = base_result->GetValids();
        const auto* precise_valids = precise_result->GetValids();
        if (base_valids == nullptr or precise_valids == nullptr) {
            continue;
        }
        // Skip labels that were removed concurrently; their distances are NaN.
        std::vector<uint32_t> kept;
        kept.reserve(actual_topk);
        for (uint32_t j = 0; j < actual_topk; ++j) {
            if (base_valids[j] and precise_valids[j]) {
                kept.push_back(j);
            }
        }
        if (kept.empty()) {
            continue;
        }
        const auto kept_count = static_cast<uint32_t>(kept.size());
        uint32_t inversion_count = 0;
        for (uint32_t j = 0; j < kept_count; ++j) {
            sample_error += std::abs(base_distance[kept[j]] - precise_distance[kept[j]]);
            for (uint32_t k = j + 1; k < kept_count; ++k) {
                if ((base_distance[kept[j]] - base_distance[kept[k]]) *
                        (precise_distance[kept[j]] - precise_distance[kept[k]]) <
                    0) {
                    inversion_count++;
                }
            }
        }
        total_quantization_error += sample_error / static_cast<float>(kept_count);
        if (kept_count > 1) {
            total_quantization_inversion_count_rate +=
                static_cast<float>(inversion_count) /
                (static_cast<float>(kept_count) * static_cast<float>(kept_count - 1) / 2.0F);
            valid_inversion_sample_count++;
        }
        valid_sample_count++;
    }
    if (valid_sample_count == 0) {
        return {0.0F, 0.0F};
    }
    const float avg_inversion_count_rate =
        valid_inversion_sample_count == 0 ? 0.0F
                                          : total_quantization_inversion_count_rate /
                                                static_cast<float>(valid_inversion_sample_count);
    return {total_quantization_error / static_cast<float>(valid_sample_count),
            avg_inversion_count_rate};
}

float
HGraphAnalyzer::GetQuantizationInversionRatio(const std::string& search_param) {
    calculate_base_search_result(search_param);
    if (not hgraph_->use_reorder_) {
        return 0.0F;
    }
    return std::get<1>(calculate_quantization_result(
        base_sample_datas_, base_sample_ids_, base_search_result_, this->base_sample_size_));
}

bool
HGraphAnalyzer::SetQuery(const DatasetPtr& query) {
    if (query == nullptr or query->GetNumElements() <= 0 or query->GetDim() != dim_) {
        return false;
    }
    const auto* query_vectors = hgraph_->get_data(query);
    if (query_vectors == nullptr) {
        logger::error("Query vectors must match the index dtype");
        return false;
    }
    // Each native row goes to the start of a float-sized scratch row; binary rows are
    // ceil(dim / 8) packed bytes.
    uint64_t row_bytes = static_cast<uint64_t>(dim_) * sizeof(float);
    if (hgraph_->data_type_ == DataTypes::DATA_TYPE_FP16 or
        hgraph_->data_type_ == DataTypes::DATA_TYPE_BF16) {
        row_bytes = static_cast<uint64_t>(dim_) * sizeof(uint16_t);
    } else if (hgraph_->data_type_ == DataTypes::DATA_TYPE_INT8) {
        row_bytes = static_cast<uint64_t>(dim_) * sizeof(int8_t);
    } else if (hgraph_->data_type_ == DataTypes::DATA_TYPE_BINARY) {
        row_bytes = BinaryVectorBytes(static_cast<uint64_t>(dim_));
    } else if (hgraph_->data_type_ != DataTypes::DATA_TYPE_FLOAT) {
        return false;
    }
    if (query_sample_size_ != 0) {
        query_sample_ids_.clear();
        query_sample_datas_.clear();
        query_ground_truth_.clear();
        query_search_result_.clear();
    }
    groundtruth_exclusions_.clear();
    query_sample_size_ = query->GetNumElements();
    query_sample_ids_.resize(query_sample_size_);
    query_sample_datas_.resize(static_cast<std::vector<float>::size_type>(query_sample_size_) *
                               static_cast<std::vector<float>::size_type>(dim_));
    for (uint64_t i = 0; i < query_sample_size_; ++i) {
        std::memcpy(query_sample_datas_.data() + i * dim_,
                    hgraph_->get_data(query, static_cast<int64_t>(i)),
                    row_bytes);
    }
    std::iota(query_sample_ids_.begin(), query_sample_ids_.end(), 0);
    return true;
}

void
HGraphAnalyzer::calculate_groundtruth(const Vector<float>& sample_datas,
                                      const Vector<InnerIdType>& sample_ids,
                                      UnorderedMap<InnerIdType, DistHeapPtr>& ground_truth,
                                      uint32_t sample_size,
                                      const FilterPtr& filter,
                                      const DatasetPtr& exact_base) {
    if (not ground_truth.empty()) {
        return;
    }
    const auto candidate_count = exact_base == nullptr
                                     ? this->total_count_
                                     : static_cast<uint64_t>(exact_base->GetNumElements());
    if (candidate_count == 0) {
        for (uint64_t i = 0; i < sample_size; ++i) {
            ground_truth.insert(
                {sample_ids[i], std::make_shared<StandardHeap<true, false>>(allocator_, -1)});
        }
        return;
    }
    const auto effective_topk = std::min<uint64_t>(static_cast<uint64_t>(topk_), candidate_count);

    // Cosine distance compares unit-length vectors, so the exact reference vectors have to be
    // normalized. Supplied base rows are normalized once up front and each query once per sample,
    // leaving a single inner product in the inner loop. Normalize maps a zero row to zeros.
    const bool cosine_metric = hgraph_->metric_ != MetricType::METRIC_TYPE_L2SQR and
                               hgraph_->metric_ != MetricType::METRIC_TYPE_IP;
    std::vector<float> query_buffer(dim_);
    std::vector<float> normalized_query(dim_);
    const auto* base_vectors = exact_base == nullptr ? nullptr : exact_base->GetFloat32Vectors();
    std::vector<float> normalized_bases;
    if (exact_base != nullptr and cosine_metric) {
        const auto dim = static_cast<uint64_t>(dim_);
        normalized_bases.resize(candidate_count * dim);
        for (uint64_t j = 0; j < candidate_count; ++j) {
            generic::Normalize(base_vectors + j * dim, normalized_bases.data() + j * dim, dim);
        }
        base_vectors = normalized_bases.data();
    }
    Vector<float> distances_array(exact_base == nullptr ? this->total_count_ : 0, allocator_);
    Vector<InnerIdType> ids_array(exact_base == nullptr ? this->total_count_ : 0, allocator_);
    std::iota(ids_array.begin(), ids_array.end(), 0);
    FlattenInterfacePtr codes = exact_base == nullptr ? select_precise_codes() : nullptr;
    for (uint64_t i = 0; i < sample_size; ++i) {
        if (i % 10 == 0) {
            logger::info("calculate groundtruth for sample {} of {}", i, i + 10);
        }
        const auto* sample = sample_datas.data() + i * dim_;
        const float* query_for_exact = nullptr;
        if (exact_base != nullptr) {
            sample_to_float(sample, query_buffer.data());
            query_for_exact = query_buffer.data();
            if (cosine_metric) {
                generic::Normalize(query_buffer.data(), normalized_query.data(), dim_);
                query_for_exact = normalized_query.data();
            }
        } else {
            auto comp = codes->FactoryComputer(sample);
            codes->Query(distances_array.data(), comp, ids_array.data(), candidate_count);
        }
        DistHeapPtr groundtruth = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
        for (uint64_t j = 0; j < candidate_count; ++j) {
            // `filter` is the inner-id filter the search builds, so deleted vectors and
            // extra-info filters reject the same candidates on both sides.
            if (filter != nullptr and not filter->CheckValid(static_cast<int64_t>(j))) {
                continue;
            }
            const float dist = exact_base == nullptr
                                   ? distances_array[j]
                                   : exact_distance(query_for_exact,
                                                    base_vectors + j * static_cast<uint64_t>(dim_));
            if (groundtruth->Size() < effective_topk) {
                groundtruth->Push({dist, j});
            } else if (dist < groundtruth->Top().first) {
                groundtruth->Push({dist, j});
                groundtruth->Pop();
            }
        }
        ground_truth.insert({sample_ids[i], groundtruth});
    }
}

void
HGraphAnalyzer::sample_to_float(const float* native_sample, float* out) const {
    if (hgraph_->data_type_ == DataTypes::DATA_TYPE_FLOAT) {
        std::memcpy(out, native_sample, static_cast<uint64_t>(dim_) * sizeof(float));
        return;
    }
    if (hgraph_->data_type_ == DataTypes::DATA_TYPE_FP16) {
        const auto* native = reinterpret_cast<const uint16_t*>(native_sample);
        for (uint64_t d = 0; d < dim_; ++d) {
            out[d] = half_input::FP16ToFloat(native[d]);
        }
        return;
    }
    if (hgraph_->data_type_ == DataTypes::DATA_TYPE_BF16) {
        const auto* native = reinterpret_cast<const uint16_t*>(native_sample);
        for (uint64_t d = 0; d < dim_; ++d) {
            out[d] = generic::BF16ToFloat(native[d]);
        }
        return;
    }
    const auto* native = reinterpret_cast<const int8_t*>(native_sample);
    for (uint64_t d = 0; d < dim_; ++d) {
        out[d] = static_cast<float>(native[d]);
    }
}

float
HGraphAnalyzer::exact_distance(const float* query, const float* base) const {
    const uint64_t dim = dim_;
    if (hgraph_->metric_ == MetricType::METRIC_TYPE_L2SQR) {
        return generic::L2Sqr(query, base, &dim);
    }
    // IP, and cosine on vectors the caller has already normalized.
    return generic::InnerProductDistance(query, base, &dim);
}

void
HGraphAnalyzer::load_analyze_inputs() {
    // A binary index takes its exact Hamming reference from its own codes, which keep the input
    // bits; a base file holds dense float32 rows and cannot stand in for them, so base_path is
    // reported as skipped instead.
    if (not analyze_options_.base_path.empty() and
        hgraph_->data_type_ != DataTypes::DATA_TYPE_BINARY) {
        auto loaded = LoadDenseFloat32Dataset(analyze_options_.base_path);
        if (not loaded.has_value()) {
            throw VsagException(loaded.error().type, loaded.error().message);
        }
        supplied_base_ = loaded.value();
        CHECK_ARGUMENT(supplied_base_->GetNumElements() == static_cast<int64_t>(total_count_),
                       fmt::format("hgraph analyze base row count({}) must match the index element "
                                   "count({})",
                                   supplied_base_->GetNumElements(),
                                   total_count_));
        CHECK_ARGUMENT(supplied_base_->GetDim() == static_cast<int64_t>(dim_),
                       fmt::format("hgraph analyze base dim({}) must match the index dim({})",
                                   supplied_base_->GetDim(),
                                   dim_));
        CHECK_ARGUMENT(supplied_base_->GetFloat32Vectors() != nullptr,
                       "hgraph analyze base dataset must be float32");
    }
    if (not analyze_options_.groundtruth_path.empty()) {
        auto loaded = LoadGroundTruth(analyze_options_.groundtruth_path);
        if (not loaded.has_value()) {
            throw VsagException(loaded.error().type, loaded.error().message);
        }
        supplied_groundtruth_ = loaded.value();
        // A reference narrower than topk cannot score a top-k search result consistently.
        CHECK_ARGUMENT(supplied_groundtruth_->GetDim() >= topk_,
                       fmt::format("hgraph analyze ground truth dim({}) must be at least topk({}) "
                                   "in file: {}",
                                   supplied_groundtruth_->GetDim(),
                                   topk_,
                                   analyze_options_.groundtruth_path));
    }
}

void
HGraphAnalyzer::save_query_groundtruth() {
    // Rows are padded with id -1 to at least topk so the saved file can always be loaded back
    // as `groundtruth_path` for the same topk, even when a filter leaves rows short or empty.
    auto groundtruth_dim = static_cast<uint64_t>(topk_);
    for (const auto& [id, heap] : query_ground_truth_) {
        groundtruth_dim = std::max<uint64_t>(groundtruth_dim, heap->Size());
    }
    const bool needs_padding = std::any_of(
        query_ground_truth_.begin(),
        query_ground_truth_.end(),
        [groundtruth_dim](const auto& item) { return item.second->Size() < groundtruth_dim; });
    // The padding id would be read back as that live vector, so the file is not written.
    if (needs_padding and hgraph_->label_table_->TryGetIdByLabel(-1).first) {
        logger::warn(
            "hgraph analyze does not save the ground truth to {}: rows need padding with id -1, "
            "which is a live label in this index",
            analyze_options_.save_groundtruth_path);
        return;
    }
    const auto total = static_cast<uint64_t>(query_sample_size_) * groundtruth_dim;
    // The buffers stay under RAII until the dataset owns them, so a failed allocation below does
    // not leak them.
    std::unique_ptr<int64_t[]> ids(new int64_t[total]);
    std::unique_ptr<float[]> distances(new float[total]);
    std::fill(ids.get(), ids.get() + total, -1);
    std::fill(distances.get(), distances.get() + total, std::numeric_limits<float>::max());
    for (uint64_t i = 0; i < query_sample_size_; ++i) {
        const auto& heap = query_ground_truth_.at(query_sample_ids_[i]);
        // The heap stores results farthest-first; a ground truth file is nearest-first.
        std::vector<std::pair<float, InnerIdType>> ordered(heap->GetData(),
                                                           heap->GetData() + heap->Size());
        std::sort(ordered.begin(), ordered.end(), [](const auto& lhs, const auto& rhs) {
            if (lhs.first != rhs.first) {
                return lhs.first < rhs.first;
            }
            return lhs.second < rhs.second;
        });
        for (uint64_t rank = 0; rank < ordered.size(); ++rank) {
            const auto offset = i * groundtruth_dim + rank;
            ids[offset] = hgraph_->label_table_->GetLabelById(ordered[rank].second);
            distances[offset] = ordered[rank].first;
        }
    }
    auto groundtruth = Dataset::Make();
    // A new dataset owns its buffers by default; keep ownership off until every setter succeeds.
    groundtruth->Owner(false);
    groundtruth->NumElements(query_sample_size_)
        ->Dim(static_cast<int64_t>(groundtruth_dim))
        ->Ids(ids.get())
        ->Distances(distances.get());
    // Owner() only sets a flag, so the hand-over below cannot fail half-way.
    groundtruth->Owner(true);
    ids.release();
    distances.release();
    auto saved = SaveGroundTruth(analyze_options_.save_groundtruth_path, groundtruth);
    if (not saved.has_value()) {
        logger::warn("{}", saved.error().message);
    }
}

void
HGraphAnalyzer::calculate_query_groundtruth() {
    if (not query_ground_truth_.empty()) {
        return;
    }
    if (supplied_groundtruth_ != nullptr) {
        import_supplied_groundtruth();
        reference_ = analysis_reference::kExact;
    } else {
        calculate_groundtruth(query_sample_datas_,
                              query_sample_ids_,
                              query_ground_truth_,
                              this->query_sample_size_,
                              reference_filter_,
                              supplied_base_);
        // Original vectors (supplied base or lossless codes) give an exact reference; quantized
        // codes only approximate the true nearest neighbors.
        const bool lossless =
            supplied_base_ != nullptr or
            CodesAreLossless(select_precise_codes(), hgraph_->data_type_, hgraph_->metric_);
        reference_ = lossless ? analysis_reference::kExact : analysis_reference::kApproximate;
    }
    // No recall can be computed from empty rows, so the reference is reported as `none`.
    const bool all_empty = std::all_of(query_ground_truth_.begin(),
                                       query_ground_truth_.end(),
                                       [](const auto& item) { return item.second->Size() == 0; });
    if (all_empty) {
        reference_ = analysis_reference::kNone;
    }
}

void
HGraphAnalyzer::import_supplied_groundtruth() {
    const auto& groundtruth = supplied_groundtruth_;
    CHECK_ARGUMENT(groundtruth->GetNumElements() == static_cast<int64_t>(query_sample_size_),
                   fmt::format("hgraph analyze ground truth row count({}) must match the query "
                               "count({})",
                               groundtruth->GetNumElements(),
                               query_sample_size_));
    const auto groundtruth_dim = static_cast<uint64_t>(groundtruth->GetDim());
    const auto* ids = groundtruth->GetIds();
    const auto* distances = groundtruth->GetDistances();
    CHECK_ARGUMENT(ids != nullptr, "hgraph analyze ground truth must carry ids");
    CHECK_ARGUMENT(distances != nullptr, "hgraph analyze ground truth must carry distances");
    // Rows are sorted nearest-first, so keep only the first topk entries that survive the filter
    // and exist in the index; a wider file then scores exactly like an exact-width one. Entries
    // scanned before the cut are counted so missed-recall attribution can report them as
    // excluded instead of missed.
    const auto max_entries = static_cast<uint64_t>(topk_);
    groundtruth_exclusions_.clear();
    groundtruth_exclusions_.reserve(static_cast<uint64_t>(query_sample_size_));
    for (uint64_t i = 0; i < query_sample_size_; ++i) {
        DistHeapPtr heap = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
        uint64_t kept = 0;
        SuppliedGroundtruthExclusions exclusions;
        for (uint64_t j = 0; j < groundtruth_dim and kept < max_entries; ++j) {
            const auto offset = i * groundtruth_dim + j;
            const auto label = ids[offset];
            const auto lookup = hgraph_->label_table_->TryGetIdByLabel(label);
            if (not lookup.first) {
                // Padding ids (-1, see save_query_groundtruth) are placeholders, not removed
                // labels; a live label -1 is found above and scored normally.
                if (label != -1) {
                    exclusions.removed++;
                }
                continue;
            }
            if (reference_filter_ != nullptr and not reference_filter_->CheckValid(lookup.second)) {
                if (hgraph_->label_table_->IsRemoved(lookup.second)) {
                    exclusions.removed++;
                } else {
                    exclusions.filtered_out++;
                }
                continue;
            }
            heap->Push({distances[offset], static_cast<InnerIdType>(lookup.second)});
            kept++;
        }
        groundtruth_exclusions_.push_back(exclusions);
        query_ground_truth_.insert({query_sample_ids_[i], heap});
    }
}

void
HGraphAnalyzer::calculate_query_search_result(const std::string& search_param) {
    if (query_search_result_.empty()) {
        query_search_time_ms_ = calculate_search_result(query_sample_datas_,
                                                        query_sample_ids_,
                                                        query_search_result_,
                                                        search_param,
                                                        this->query_sample_size_,
                                                        filter_);
    }
}

float
HGraphAnalyzer::calculate_search_result(const Vector<float>& sample_datas,
                                        const Vector<InnerIdType>& sample_ids,
                                        UnorderedMap<InnerIdType, Vector<LabelType>>& search_result,
                                        const std::string& search_param,
                                        uint32_t sample_size,
                                        const FilterPtr& filter) {
    auto time_cost = 0.0F;
    for (int i = 0; i < sample_size; ++i) {
        auto query = make_query_dataset(sample_datas.data() + static_cast<uint64_t>(i) * dim_);
        double single_query_time;
        DatasetPtr result = nullptr;
        {
            Timer t(single_query_time);
            result = hgraph_->KnnSearch(query, topk_, search_param, filter);
        }
        auto result_size = result->GetDim();
        Vector<LabelType> result_labels(allocator_);
        result_labels.resize(result_size);
        if (result_size > 0) {
            const auto* ids = result->GetIds();
            std::memcpy(result_labels.data(), ids, result_size * sizeof(LabelType));
        }
        search_result.insert({sample_ids[i], result_labels});
        time_cost += static_cast<float>(single_query_time);
    }
    return time_cost / static_cast<float>(sample_size);
}

float
HGraphAnalyzer::GetQueryQuantizationError(const std::string& search_param) {
    calculate_query_search_result(search_param);
    if (not hgraph_->use_reorder_) {
        return 0.0F;
    }
    return std::get<0>(calculate_quantization_result(
        query_sample_datas_, query_sample_ids_, query_search_result_, this->query_sample_size_));
}

float
HGraphAnalyzer::GetQueryQuantizationInversionRatio(const std::string& search_param) {
    calculate_query_search_result(search_param);
    if (not hgraph_->use_reorder_) {
        return 0.0F;
    }
    return std::get<1>(calculate_quantization_result(
        query_sample_datas_, query_sample_ids_, query_search_result_, this->query_sample_size_));
}

std::optional<float>
HGraphAnalyzer::GetQueryAvgDistance() {
    calculate_query_groundtruth();
    return get_avg_distance(query_sample_ids_, query_ground_truth_);
}

std::optional<float>
HGraphAnalyzer::GetQuerySearchRecall(const std::string& search_param) {
    calculate_query_groundtruth();
    calculate_query_search_result(search_param);
    return get_search_recall(
        this->query_sample_size_, query_sample_ids_, query_ground_truth_, query_search_result_);
}

std::optional<float>
HGraphAnalyzer::get_search_recall(
    uint32_t sample_size,
    const Vector<InnerIdType>& sample_ids,
    const UnorderedMap<InnerIdType, DistHeapPtr>& ground_truth,
    const UnorderedMap<InnerIdType, Vector<LabelType>>& search_result) {
    float total_recall = 0.0F;
    uint64_t valid_rows = 0;
    for (int i = 0; i < sample_size; ++i) {
        const auto& real_result = ground_truth.at(sample_ids[i]);
        // A filter may reject every reference neighbor of a query; such rows carry no recall.
        if (real_result->Size() == 0) {
            continue;
        }
        std::unordered_set<InnerIdType> gt_set;
        const auto* gt_data = real_result->GetData();
        for (uint32_t j = 0; j < real_result->Size(); ++j) {
            gt_set.insert(hgraph_->label_table_->GetLabelById(gt_data[j].second));
        }
        uint32_t hit_count = 0;
        const auto& result = search_result.at(sample_ids[i]);
        for (long r_id : result) {
            if (gt_set.find(r_id) != gt_set.end()) {
                hit_count++;
            }
        }
        total_recall += static_cast<float>(hit_count) / static_cast<float>(real_result->Size());
        valid_rows++;
    }
    if (valid_rows == 0) {
        return std::nullopt;
    }
    return total_recall / static_cast<float>(valid_rows);
}

float
HGraphAnalyzer::GetQuerySearchTimeCost(const std::string& search_param) {
    calculate_query_search_result(search_param);
    return query_search_time_ms_;
}

float
HGraphAnalyzer::GetBaseSearchTimeCost(const std::string& search_param) {
    calculate_base_search_result(search_param);
    return base_search_time_ms_;
}

std::vector<std::pair<LabelType, float>>
HGraphAnalyzer::collect_reference_labels(InnerIdType sample_id) const {
    std::vector<std::pair<LabelType, float>> labels;
    const auto& heap = query_ground_truth_.at(sample_id);
    if (heap == nullptr or heap->Size() == 0) {
        return labels;
    }
    std::vector<std::pair<float, InnerIdType>> ordered(heap->GetData(),
                                                       heap->GetData() + heap->Size());
    std::sort(ordered.begin(), ordered.end());
    labels.reserve(ordered.size());
    for (const auto& entry : ordered) {
        const auto inner_id = entry.second;
        if (hgraph_->label_table_->IsRemoved(inner_id)) {
            continue;
        }
        if (reference_filter_ != nullptr and not reference_filter_->CheckValid(inner_id)) {
            continue;
        }
        labels.emplace_back(hgraph_->label_table_->GetLabelById(inner_id), entry.first);
    }
    return labels;
}

std::vector<float>
HGraphAnalyzer::distances_by_label(const DatasetPtr& query,
                                   const std::vector<LabelType>& labels,
                                   bool precise) const {
    std::vector<float> distances(labels.size(), std::numeric_limits<float>::quiet_NaN());
    if (labels.empty()) {
        return distances;
    }
    const auto& index = static_cast<const InnerIndexInterface&>(*hgraph_);
    const auto result = index.CalcDistancesById(
        query, labels.data(), static_cast<int64_t>(labels.size()), precise, -1);
    if (result == nullptr) {
        return distances;
    }
    const auto* values = result->GetDistances();
    if (values == nullptr) {
        return distances;
    }
    const auto* valids = result->GetValids();
    for (uint64_t i = 0; i < labels.size(); ++i) {
        if (valids != nullptr and not valids[i]) {
            continue;
        }
        distances[i] = values[i];
    }
    return distances;
}

JsonType
HGraphAnalyzer::AnalyzeMissedRecall(const SearchRequest& request) {
    calculate_query_groundtruth();
    const auto& limits = analyze_options_.missed_recall;
    const uint64_t analyzed = std::min<uint64_t>(limits.max_queries, query_sample_size_);
    const uint64_t max_details = limits.max_details;

    const char* source = supplied_groundtruth_ != nullptr ? "groundtruth"
                         : supplied_base_ != nullptr      ? "base"
                                                          : "index";

    // Quantization can only be blamed when the reference is exact and the index keeps a lossless
    // precise copy (reorder codes or a stored raw vector) separate from the quantized codes its
    // search ranks with.
    const auto precise_codes = hgraph_->get_precise_codes();
    const bool lossless_precise_copy =
        precise_codes != nullptr and precise_codes != hgraph_->basic_flatten_codes_ and
        CodesAreLossless(precise_codes, hgraph_->data_type_, hgraph_->metric_);
    const bool lossy_search_codes =
        hgraph_->basic_flatten_codes_ != nullptr and
        not CodesAreLossless(hgraph_->basic_flatten_codes_, hgraph_->data_type_, hgraph_->metric_);
    std::string quantization_reason;
    bool evaluate_quantization = false;
    if (reference_ != analysis_reference::kExact) {
        quantization_reason = "the recall reference is not exact";
    } else if (not lossless_precise_copy) {
        quantization_reason =
            "hgraph keeps no lossless precise copy separate from its search codes";
    } else if (not lossy_search_codes) {
        quantization_reason = "the search codes are lossless";
    } else {
        evaluate_quantization = true;
    }

    // Causes are read from the candidate pool the bottom-graph search hands to reorder, not from
    // the recorded eviction flags: the searcher never admits a neighbor whose distance does not
    // beat a full pool (it records the visit but no eviction), and the reorder stage drops the
    // candidates it cannot push into its bounded heap without recording that either.
    //
    // The pool is reproduced with one more single-query search of the same width and with reorder
    // disabled, so that search returns the pre-reorder pool itself instead of the reranked result.
    // Routes that keep their own pool, or trim it after the traversal, cannot be reproduced this
    // way and stay `unknown`:
    //   * duplicate-capable indexes truncate the entry point duplicates without recording it,
    //   * the conjugate enhancement rebuilds the result heap from labels,
    //   * the fused RaBitQ searcher and the parallel searcher keep their own pools,
    //   * a distance threshold drops results after the traversal without recording them,
    //   * the distance early stop makes the traversal depend on k, which the probe raises to the
    //     pool width; the same applies to the minimum result count that drives the rescue of
    //     filter-rejected bridges, which can only diverge while the pool is under-filled, i.e. when
    //     it never filled up and therefore never rejected or evicted a candidate.
    // Every other route (MCI, hybrid, brute force) is rejected per query from the search
    // statistics. A query whose returned labels are not all inside the probed pool is `unknown`.
    const auto search_params = HGraphSearchParameters::FromJson(request.params_str_);
    const auto threshold = ParseSearchThreshold(request.params_str_);
    // The parallel searcher scores candidates without recording visits, and a duplicate-capable
    // index pushes duplicate labels into the result heap without visiting them, so an unvisited
    // flag from either is no evidence that a target was never reached.
    const bool visits_recorded =
        search_params.parallel_search_thread_count <= 1 and not hgraph_->support_duplicate_;
    // The bottom-graph searcher clamps k to the element count and keeps `max(ef_search, k)`
    // candidates. It shrinks that pool only when `topk_factor > 1`, which the reproducibility gate
    // below excludes, so this is the pool handed to reorder (hgraph_search.cpp:
    // base_search_param.ef / base_search_param.topk).
    const auto k = std::min<int64_t>(std::max<int64_t>(topk_, 1), hgraph_->GetNumElements());
    const uint64_t pool_size = std::max<uint64_t>(static_cast<uint64_t>(search_params.ef_search),
                                                  static_cast<uint64_t>(k));
    const bool pool_reproducible =
        not hgraph_->support_duplicate_ and not hgraph_->use_conjugate_graph_ and
        hgraph_->rabitq_fused_datacell_ == nullptr and
        search_params.parallel_search_thread_count <= 1 and not request.threshold_.has_value() and
        not threshold.has_value() and search_params.topk_factor <= 1.0F and
        search_params.DistanceEarlyStopAlpha(pool_size, k) <= 0.0F and
        // Random skipping and a timeout make each traversal differ, so a probe cannot replay one.
        search_params.skip_strategy_type != FilterSearchSkipStrategyType::RANDOM and
        not search_params.enable_time_record and
        // The search ignores hops_limit unless it exceeds ef_search; raising ef_search for the
        // probe must not switch the limit off.
        (search_params.hops_limit > static_cast<uint64_t>(search_params.ef_search)) ==
            (search_params.hops_limit > pool_size);
    // Reorder reranks the pool and trims it to k, either with the precise codes or, for the
    // one-bit RaBitQ search, with the base codes.
    const bool reorder_ran = search_params.enable_reorder and
                             (hgraph_->use_reorder_ or search_params.rabitq_one_bit_search);
    std::string pool_probe_params;
    if (pool_reproducible) {
        // Pinning ef_search to the pool width keeps the traversal width of the probe equal to the
        // reasoning search's, so the probe differs only in the top-k cut and in reorder.
        auto probe_json = JsonType::Parse(request.params_str_);
        probe_json[INDEX_TYPE_HGRAPH][HGRAPH_PARAMETER_EF_RUNTIME].SetInt(
            static_cast<int64_t>(pool_size));
        probe_json[INDEX_TYPE_HGRAPH][SEARCH_PARAM_ENABLE_REORDER].SetBool(false);
        pool_probe_params = probe_json.Dump();
    }

    uint64_t excluded_removed = 0;
    uint64_t excluded_filtered_out = 0;
    for (uint64_t row = 0; row < analyzed and row < groundtruth_exclusions_.size(); ++row) {
        excluded_removed += groundtruth_exclusions_[row].removed;
        excluded_filtered_out += groundtruth_exclusions_[row].filtered_out;
    }

    struct ProbedLabel {
        LabelType label{0};
        bool eligible{false};
        bool returned{false};
    };

    uint64_t expected_total = 0;
    uint64_t missed_total = 0;
    uint64_t quantization_contributors = 0;
    std::array<uint64_t, 5> cause_counts{};
    JsonType samples = JsonType::Parse("[]");
    uint64_t sample_count = 0;

    uint64_t attributed = 0;
    for (uint64_t row = 0; row < analyzed; ++row) {
        const auto references = collect_reference_labels(query_sample_ids_[row]);
        std::vector<LabelType> eligible;
        eligible.reserve(references.size());
        for (const auto& reference : references) {
            eligible.push_back(reference.first);
        }
        expected_total += eligible.size();
        if (eligible.empty()) {
            // Without reference neighbors nothing can be missed and the reasoning search is moot.
            continue;
        }
        attributed++;
        auto query = make_query_dataset(query_sample_datas_.data() + row * dim_);

        SearchRequest reasoning_request;
        reasoning_request.query_ = query;
        reasoning_request.topk_ = topk_;
        reasoning_request.params_str_ = request.params_str_;
        reasoning_request.filter_ = filter_;
        reasoning_request.threshold_ = threshold;
        reasoning_request.expected_labels_.assign(eligible.begin(), eligible.end());
        const DatasetPtr result = hgraph_->SearchWithRequest(reasoning_request);
        CHECK_ARGUMENT(result != nullptr,
                       "hgraph missed-recall analysis search returned no dataset");

        // Hits and misses come from the measured search behind recall_query. The replay only
        // supplies evidence, and only when it returned the same labels: random skipping or a
        // timeout can make it diverge, and its trace then describes a different search.
        const auto* result_ids = result->GetIds();
        const auto result_dim = result_ids == nullptr ? 0 : result->GetDim();
        std::unordered_set<LabelType> replayed(result_ids, result_ids + result_dim);
        std::vector<LabelType> measured;
        const auto measured_found = query_search_result_.find(query_sample_ids_[row]);
        if (measured_found != query_search_result_.end()) {
            measured.assign(measured_found->second.begin(), measured_found->second.end());
        } else {
            measured.assign(result_ids, result_ids + result_dim);
        }
        const std::unordered_set<LabelType> returned(measured.begin(), measured.end());
        const bool replay_matches = replayed == returned;

        std::vector<ProbedLabel> probed;
        probed.reserve(eligible.size() + measured.size());
        std::unordered_map<LabelType, uint64_t> probed_index;
        for (const auto label : eligible) {
            probed_index.emplace(label, probed.size());
            probed.push_back({label, true, returned.count(label) != 0});
        }
        for (const auto label : measured) {
            if (probed_index.find(label) != probed_index.end()) {
                continue;
            }
            probed_index.emplace(label, probed.size());
            probed.push_back({label, false, true});
        }

        // The pool probe reproduces the pre-reorder candidate pool of the reasoning search: same
        // query, filter, threshold and traversal width, but the result size is raised to the pool
        // width and reorder is off, so the pool is returned as-is instead of being reranked.
        bool pool_valid = false;
        std::unordered_set<LabelType> pool;
        bool has_miss = false;
        for (uint64_t i = 0; i < probed.size() and not has_miss; ++i) {
            has_miss = probed[i].eligible and not probed[i].returned;
        }
        if (has_miss and pool_reproducible and replay_matches) {
            SearchRequest probe_request;
            probe_request.query_ = query;
            probe_request.topk_ = static_cast<int64_t>(pool_size);
            probe_request.params_str_ = pool_probe_params;
            probe_request.filter_ = filter_;
            probe_request.threshold_ = threshold;
            const DatasetPtr pool_result = hgraph_->SearchWithRequest(probe_request);
            CHECK_ARGUMENT(pool_result != nullptr,
                           "hgraph missed-recall pool probe returned no dataset");
            const auto* pool_ids = pool_result->GetIds();
            const auto pool_dim = pool_result->GetDim();
            if (pool_ids != nullptr and pool_dim > 0) {
                pool.reserve(static_cast<uint64_t>(pool_dim));
                for (int64_t i = 0; i < pool_dim; ++i) {
                    if (pool_ids[i] >= 0) {
                        pool.insert(pool_ids[i]);
                    }
                }
            }
            // Reorder only reranks the pool, so every label the reasoning search returned must be
            // in it. Otherwise the probe did not reproduce this query's pool and its misses cannot
            // be classified from it.
            pool_valid = true;
            for (const auto label : returned) {
                if (pool.find(label) == pool.end()) {
                    pool_valid = false;
                    break;
                }
            }
        }

        std::vector<LabelType> labels;
        labels.reserve(probed.size());
        for (const auto& item : probed) {
            labels.push_back(item.label);
        }
        const auto quantized_distances = distances_by_label(query, labels, false);
        // Precise codes are only exact when quantization is evaluated; the reported true distance
        // of a miss comes from the reference itself.
        const auto exact_distances = evaluate_quantization
                                         ? distances_by_label(query, labels, true)
                                         : std::vector<float>(labels.size(), 0.0F);

        // The returned results define the cut the missed targets lost against.
        float max_returned_quantized = -std::numeric_limits<float>::infinity();
        float max_returned_exact = -std::numeric_limits<float>::infinity();
        for (uint64_t i = 0; i < probed.size(); ++i) {
            if (not probed[i].returned) {
                continue;
            }
            max_returned_quantized = std::max(max_returned_quantized, quantized_distances[i]);
            max_returned_exact = std::max(max_returned_exact, exact_distances[i]);
        }

        const auto evidence =
            read_reasoning_evidence(result->GetReasoning(), result->GetStatistics());

        for (uint64_t i = 0; i < probed.size(); ++i) {
            if (not probed[i].eligible or probed[i].returned) {
                continue;
            }
            missed_total++;
            const MissedTraceFlags* trace = nullptr;
            if (evidence.trusted and visits_recorded and replay_matches) {
                const auto found = evidence.traces.find(probed[i].label);
                if (found != evidence.traces.end()) {
                    trace = &found->second;
                }
            }
            MissedRecallCause cause = MissedRecallCause::UNKNOWN;
            bool visited = false;
            int32_t visited_at_hop = -1;
            if (trace != nullptr) {
                visited = trace->visited;
                visited_at_hop = trace->visited_at_hop;
                if (not trace->visited) {
                    cause = MissedRecallCause::NEVER_REACHED;
                } else if (trace->filter_rejected) {
                    cause = MissedRecallCause::UNKNOWN;
                } else if (pool_valid) {
                    // Only the pool membership decides which stage dropped the neighbor: the
                    // eviction flags miss the neighbors a full pool never admits and the
                    // candidates the reorder stage does not push into its own heap.
                    if (pool.find(probed[i].label) == pool.end()) {
                        cause = MissedRecallCause::EVICTED_FROM_CANDIDATES;
                    } else if (reorder_ran) {
                        cause = MissedRecallCause::LOST_IN_REORDER;
                    } else {
                        cause = MissedRecallCause::TOPK_CUT;
                    }
                }
            }
            cause_counts[static_cast<uint64_t>(cause)]++;

            const float quantized_distance = quantized_distances[i];
            bool contributor = false;
            if (evaluate_quantization) {
                contributor = quantized_distance > max_returned_quantized and
                              exact_distances[i] <= max_returned_exact;
                if (contributor) {
                    quantization_contributors++;
                }
            }

            if (sample_count < max_details) {
                JsonType sample;
                sample["query_index"].SetUint64(row);
                sample["label"].SetInt64(probed[i].label);
                sample["cause"].SetString(missed_recall_cause_name(cause));
                // An approximate reference only knows the quantized distance, so the exact one
                // is reported as unavailable by omitting it.
                if (reference_ == analysis_reference::kExact) {
                    sample["true_distance"].SetFloat(references[i].second);
                }
                sample["quantized_distance"].SetFloat(quantized_distance);
                sample["visited"].SetBool(visited);
                sample["visited_at_hop"].SetInt(visited_at_hop);
                if (evaluate_quantization) {
                    sample["quantization_contributor"].SetBool(contributor);
                }
                samples.AppendJson(sample);
                sample_count++;
            }
        }
    }

    JsonType missed_recall;
    missed_recall["reference"]["type"].SetString(reference_);
    missed_recall["reference"]["source"].SetString(source);
    missed_recall["queries_analyzed"].SetUint64(attributed);
    missed_recall["expected_total"].SetUint64(expected_total);
    missed_recall["missed_total"].SetUint64(missed_total);
    missed_recall["excluded"]["removed"].SetUint64(excluded_removed);
    missed_recall["excluded"]["filtered_out"].SetUint64(excluded_filtered_out);
    constexpr std::array<MissedRecallCause, 5> cause_order{
        MissedRecallCause::NEVER_REACHED,
        MissedRecallCause::EVICTED_FROM_CANDIDATES,
        MissedRecallCause::LOST_IN_REORDER,
        MissedRecallCause::TOPK_CUT,
        MissedRecallCause::UNKNOWN,
    };
    for (const auto cause : cause_order) {
        const auto count = cause_counts[static_cast<uint64_t>(cause)];
        const auto ratio =
            missed_total == 0 ? 0.0F : static_cast<float>(count) / static_cast<float>(missed_total);
        missed_recall["summary"][missed_recall_cause_name(cause)]["count"].SetUint64(count);
        missed_recall["summary"][missed_recall_cause_name(cause)]["ratio"].SetFloat(ratio);
    }
    missed_recall["quantization"]["evaluated"].SetBool(evaluate_quantization);
    missed_recall["quantization"]["contributor_count"].SetUint64(quantization_contributors);
    if (not evaluate_quantization) {
        missed_recall["quantization"]["reason"].SetString(quantization_reason);
    }
    missed_recall["samples"].SetJson(samples);
    return missed_recall;
}

JsonType
HGraphAnalyzer::GetStats() {
    JsonType stats;
    if (total_count_ == 0) {
        stats["total_count"].SetInt(0);
        stats["deleted_count"].SetInt(hgraph_->delete_count_);
        stats["connect_components"].SetInt(0);
        stats["maximal_component_size"].SetInt(0);
        const std::vector<uint32_t> empty;
        stats["in_degree_distribution"].SetVector<uint32_t>(empty);
        stats["out_degree_distribution"].SetVector<uint32_t>(empty);
        for (const auto* key : {"avg_distance_base",
                                "average_degree",
                                "duplicate_ratio",
                                "proximity_recall_neighbor",
                                "quantization_bias_ratio",
                                "quantization_inversion_count_rate",
                                "recall_base",
                                "time_cost_query"}) {
            stats[key].SetFloat(0.0F);
        }
        SetAnalysisReference(stats, analysis_reference::kNone);
        return stats;
    }
    stats["avg_distance_base"].SetFloat(GetBaseAvgDistance());
    auto components = GetComponentCount();
    stats["connect_components"].SetUint64(components.size());
    stats["maximal_component_size"].SetInt(
        components.empty() ? 0 : *std::max_element(components.begin(), components.end()));
    stats["deleted_count"].SetInt(hgraph_->delete_count_);
    const auto& [count_in_degree, count_out_degree, avg_degree] = GetDegreeDistribution();
    stats["in_degree_distribution"].SetVector<uint32_t>(count_in_degree);
    stats["out_degree_distribution"].SetVector<uint32_t>(count_out_degree);
    stats["average_degree"].SetFloat(avg_degree);
    stats["duplicate_ratio"].SetFloat(GetDuplicateRatio());
    stats["proximity_recall_neighbor"].SetFloat(GetNeighborRecall());
    stats["quantization_bias_ratio"].SetFloat(GetQuantizationError(search_params_));
    stats["quantization_inversion_count_rate"].SetFloat(
        GetQuantizationInversionRatio(search_params_));
    stats["recall_base"].SetFloat(GetBaseSearchRecall(search_params_));
    stats["time_cost_query"].SetFloat(GetBaseSearchTimeCost(search_params_));
    stats["total_count"].SetInt(total_count_);
    const bool base_reference_empty =
        std::all_of(base_ground_truth_.begin(), base_ground_truth_.end(), [](const auto& item) {
            return item.second->Size() == 0;
        });
    if (base_reference_empty) {
        SetAnalysisReference(stats, analysis_reference::kNone);
    } else {
        SetAnalysisReference(
            stats,
            CodesAreLossless(select_precise_codes(), hgraph_->data_type_, hgraph_->metric_)
                ? analysis_reference::kExact
                : analysis_reference::kApproximate);
    }
    return stats;
}
JsonType
HGraphAnalyzer::AnalyzeIndexBySearch(const SearchRequest& request) {
    CHECK_ARGUMENT(SetQuery(request.query_),
                   "analysis query must contain native vectors matching the index dtype and dim");
    filter_ = request.filter_;
    reference_filter_ =
        hgraph_->create_search_filter(request.filter_, uses_extra_info_filter(request.params_str_));
    supplied_base_ = nullptr;
    supplied_groundtruth_ = nullptr;
    reference_ = analysis_reference::kNone;
    analyze_options_ = AnalyzeOptions::Parse(request.params_str_);
    load_analyze_inputs();
    JsonType stats;
    if (const auto avg_distance = GetQueryAvgDistance(); avg_distance.has_value()) {
        stats["avg_distance_query"].SetFloat(*avg_distance);
    } else {
        stats["avg_distance_query"]["skipped_reason"].SetString(NO_GROUNDTRUTH_REASON);
    }
    if (const auto recall = GetQuerySearchRecall(request.params_str_); recall.has_value()) {
        stats["recall_query"].SetFloat(*recall);
    } else {
        stats["recall_query"]["skipped_reason"].SetString(NO_GROUNDTRUTH_REASON);
    }
    stats["time_cost_query"].SetFloat(GetQuerySearchTimeCost(request.params_str_));
    stats["quantization_bias_ratio_query"].SetFloat(GetQueryQuantizationError(request.params_str_));
    stats["quantization_inversion_count_rate_query"].SetFloat(
        GetQueryQuantizationInversionRatio(request.params_str_));
    if (not analyze_options_.save_groundtruth_path.empty() and supplied_groundtruth_ == nullptr) {
        save_query_groundtruth();
    }
    if (analyze_options_.HasMissedRecall()) {
        stats["missed_recall"].SetJson(AnalyzeMissedRecall(request));
    }
    if (hgraph_->data_type_ == DataTypes::DATA_TYPE_BINARY) {
        AnalyzeOptionSupport analyze_support;
        analyze_support.base_path = false;
        analyze_support.base_path_reason =
            "binary hgraph analysis takes its exact Hamming reference from the index codes; "
            "base_path holds float32 rows";
        // Only base_path is unsupported: missed-recall attribution, which every analyzer has
        // to declare, works on binary codes like on any other.
        analyze_support.missed_recall = true;
        ReportUnsupportedAnalyzeOptions(stats, analyze_options_, analyze_support);
    }
    SetAnalysisReference(stats, reference_);
    return stats;
}

std::tuple<std::vector<uint32_t>, std::vector<uint32_t>, float>
HGraphAnalyzer::GetDegreeDistribution() {
    Vector<uint32_t> in_degree(this->total_count_, allocator_);
    Vector<uint32_t> out_degree(this->total_count_, allocator_);
    for (InnerIdType i = 0; i < this->total_count_; ++i) {
        Vector<InnerIdType> neighbors(allocator_);
        hgraph_->bottom_graph_->GetNeighbors(i, neighbors);
        out_degree[i] = neighbors.size();
        for (const auto& nb : neighbors) {
            in_degree[nb]++;
        }
    }
    auto max_degree = hgraph_->bottom_graph_->maximum_degree_;
    std::vector<uint32_t> count_in_degree(max_degree + 1);
    std::vector<uint32_t> count_out_degree(max_degree + 1);
    uint64_t total_degree = 0;
    uint64_t valid_id_count = 0;
    for (InnerIdType i = 0; i < this->total_count_; ++i) {
        if (not is_duplicate_ids_[i]) {
            count_in_degree[std::min(in_degree[i], max_degree)]++;
            count_out_degree[std::min(out_degree[i], max_degree)]++;
            total_degree += in_degree[i];
            valid_id_count++;
        }
    }
    auto avg_degree = static_cast<float>(total_degree) / static_cast<float>(valid_id_count);
    return {count_in_degree, count_out_degree, avg_degree};
}

}  // namespace vsag
