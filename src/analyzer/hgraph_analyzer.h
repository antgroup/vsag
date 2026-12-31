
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

#pragma once

#include <optional>

#include "algorithm/hgraph/hgraph.h"
#include "analyze_io.h"
#include "analyze_options.h"
#include "analyzer.h"
#include "vsag/filter.h"

namespace vsag {

class HGraphAnalyzer : public AnalyzerBase {
public:
    HGraphAnalyzer(const HGraph* hgraph, const AnalyzerParam& param)
        : hgraph_(hgraph),
          base_ground_truth_(hgraph->allocator_),
          base_sample_ids_(hgraph->allocator_),
          base_sample_datas_(hgraph->allocator_),
          base_search_result_(hgraph->allocator_),
          base_q0_distances_(hgraph->allocator_),
          is_duplicate_ids_(hgraph->allocator_),
          component_sizes_(hgraph->allocator_),
          query_ground_truth_(hgraph->allocator_),
          query_sample_ids_(hgraph->allocator_),
          query_sample_datas_(hgraph->allocator_),
          query_search_result_(hgraph->allocator_),
          AnalyzerBase(hgraph->allocator_, hgraph->total_count_) {
        this->dim_ = hgraph_->dim_;
        this->topk_ = param.topk;
        this->base_sample_size_ = param.base_sample_size;
        this->search_params_ = param.search_params;
    }

    JsonType
    AnalyzeIndexBySearch(const vsag::SearchRequest& request) override;

    /// Attributes, per analyzed query, why each reference neighbor was not returned. Reuses the
    /// search-reasoning traces recorded by the ordinary search (expected_labels_); returns the
    /// `missed_recall` object documented in the analysis contract.
    JsonType
    AnalyzeMissedRecall(const vsag::SearchRequest& request);

    Vector<int64_t>
    GetComponentCount();

    float
    GetBaseAvgDistance();

    float
    GetNeighborRecall();

    std::tuple<std::vector<uint32_t>, std::vector<uint32_t>, float>
    GetDegreeDistribution();

    float
    GetBaseSearchRecall(const std::string& search_param);

    float
    GetDuplicateRatio();

    float
    GetQuantizationError(const std::string& search_param);

    float
    GetQuantizationInversionRatio(const std::string& search_param);

    bool
    SetQuery(const DatasetPtr& query);

    float
    GetQueryQuantizationError(const std::string& search_param);

    float
    GetQueryQuantizationInversionRatio(const std::string& search_param);

    /// Returns std::nullopt when no sampled query has a usable reference row.
    std::optional<float>
    GetQueryAvgDistance();

    /// Returns std::nullopt when no sampled query has a usable reference row.
    std::optional<float>
    GetQuerySearchRecall(const std::string& search_param);

    float
    GetQuerySearchTimeCost(const std::string& search_param);

    float
    GetBaseSearchTimeCost(const std::string& search_param);

    //        float GetQueryGroundTruthInDegree();

    JsonType
    GetStats() override;

private:
    /// Reference rows dropped while importing a supplied ground truth, for one query row.
    struct SuppliedGroundtruthExclusions {
        uint64_t removed{0};
        uint64_t filtered_out{0};
    };

    DatasetPtr
    make_query_dataset(const float* native_query) const;

    /// Loads the datasets requested through the `analyze` params; throws on unreadable input.
    void
    load_analyze_inputs();

    void
    calculate_base_groundtruth();

    void
    calculate_query_groundtruth();

    /// Converts the supplied ground truth file into the internal per-query heaps.
    void
    import_supplied_groundtruth();

    void
    calculate_base_search_result(const std::string& search_param);

    void
    calculate_query_search_result(const std::string& search_param);

    /// Copies one sample row (native dtype stored in float-sized scratch) into float32.
    void
    sample_to_float(const float* native_sample, float* out) const;

    /// Exact distance between a query and a base vector under the index metric. For cosine both
    /// vectors must already be normalized.
    float
    exact_distance(const float* query, const float* base) const;

    /// Persists the auto-computed query ground truth, if one was computed and requested.
    void
    save_query_groundtruth();

    FlattenInterfacePtr
    select_precise_codes() const;

    std::tuple<float, float>
    calculate_quantization_result(const Vector<float>& sample_datas,
                                  const Vector<InnerIdType>& sample_ids,
                                  const UnorderedMap<InnerIdType, Vector<LabelType>>& search_result,
                                  uint32_t sample_size);

    uint64_t
    get_parallel_worker_count(uint64_t work_items, uint64_t min_items_per_worker) const;

    void
    ensure_graph_structure();

    std::tuple<float, float>
    get_base_quantization_result(const std::string& search_param);

    std::tuple<float, float>
    get_query_quantization_result(const std::string& search_param);

    void
    calculate_groundtruth(const Vector<float>& sample_datas,
                          const Vector<InnerIdType>& sample_ids,
                          UnorderedMap<InnerIdType, DistHeapPtr>& ground_truth,
                          uint32_t sample_size,
                          const FilterPtr& filter,
                          const DatasetPtr& exact_base,
                          const Vector<uint8_t>* removed_mask = nullptr,
                          Vector<float>* capture_q0_distances = nullptr);

    float
    calculate_search_result(const Vector<float>& sample_datas,
                            const Vector<InnerIdType>& sample_ids,
                            UnorderedMap<InnerIdType, Vector<LabelType>>& search_result,
                            const std::string& search_param,
                            uint32_t sample_size,
                            const FilterPtr& filter);

    /// Averages the distances of every reference row; std::nullopt when all rows are empty.
    static std::optional<float>
    get_avg_distance(const Vector<InnerIdType>& sample_ids,
                     const UnorderedMap<InnerIdType, DistHeapPtr>& ground_truth) {
        float dist_sum = 0.0F;
        uint64_t dist_count = 0;
        for (const auto& id : sample_ids) {
            const auto& result = ground_truth.at(id);
            const auto* data = result->GetData();
            for (uint32_t i = 0; i < result->Size(); ++i) {
                dist_sum += data[i].first;
                dist_count++;
            }
        }
        if (dist_count == 0) {
            return std::nullopt;
        }
        return dist_sum / static_cast<float>(dist_count);
    }

    /// Averages the recall of every row that has a non-empty reference; std::nullopt when no row
    /// has one (for example when a filter rejects every reference neighbor).
    std::optional<float>
    get_search_recall(uint32_t sample_size,
                      const Vector<InnerIdType>& sample_ids,
                      const UnorderedMap<InnerIdType, DistHeapPtr>& ground_truth,
                      const UnorderedMap<InnerIdType, Vector<LabelType>>& search_result);

    /// Labels and reference distances of the neighbors of one query row that can still be
    /// returned: present in the index and accepted by the request filter, ordered nearest-first.
    std::vector<std::pair<LabelType, float>>
    collect_reference_labels(InnerIdType sample_id) const;

    /// Distances of `labels` under the search codes (`precise` false) or the exact codes.
    std::vector<float>
    distances_by_label(const DatasetPtr& query,
                       const std::vector<LabelType>& labels,
                       bool precise) const;

private:
    const HGraph* hgraph_;

    uint32_t base_sample_size_{10};
    Vector<InnerIdType> base_sample_ids_;
    Vector<float> base_sample_datas_;
    UnorderedMap<InnerIdType, DistHeapPtr> base_ground_truth_;
    UnorderedMap<InnerIdType, Vector<LabelType>> base_search_result_;
    Vector<float> base_q0_distances_;
    Vector<bool> is_duplicate_ids_;
    bool sieve_duplicates_computed_{false};
    float base_search_time_ms_{0.0F};

    bool base_quantization_cached_{false};
    std::string base_quantization_param_;
    std::tuple<float, float> base_quantization_result_{0.0F, 0.0F};

    bool graph_structure_cached_{false};
    Vector<int64_t> component_sizes_;
    std::vector<uint32_t> cached_in_degree_distribution_;
    std::vector<uint32_t> cached_out_degree_distribution_;
    float cached_average_degree_{0.0F};

    uint32_t query_sample_size_{0};
    Vector<InnerIdType> query_sample_ids_;
    Vector<float> query_sample_datas_;
    UnorderedMap<InnerIdType, DistHeapPtr> query_ground_truth_;
    UnorderedMap<InnerIdType, Vector<LabelType>> query_search_result_;
    float query_search_time_ms_{0.0F};

    bool query_quantization_cached_{false};
    std::string query_quantization_param_;
    std::tuple<float, float> query_quantization_result_{0.0F, 0.0F};

    uint32_t topk_{100};
    std::string search_params_;

    /// Analyze inputs of the current query analysis.
    AnalyzeOptions analyze_options_;
    DatasetPtr supplied_base_{nullptr};
    DatasetPtr supplied_groundtruth_{nullptr};
    FilterPtr filter_{nullptr};
    /// Inner-id filter the search builds from `filter_`: it also rejects deleted vectors.
    FilterPtr reference_filter_{nullptr};
    /// Reference rows dropped while importing a supplied ground truth, indexed by query row.
    std::vector<SuppliedGroundtruthExclusions> groundtruth_exclusions_;
    /// How the recall reference was obtained: analysis_reference::kExact / kApproximate / kNone.
    std::string reference_{analysis_reference::kNone};
};

}  // namespace vsag
