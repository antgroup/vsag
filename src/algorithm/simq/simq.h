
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

#pragma once

#include <atomic>
#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "algorithm/hgraph/hgraph_parameter.h"
#include "algorithm/inner_index_interface.h"
#include "datacell/flatten_interface.h"
#include "datacell/token_code_interface.h"
#include "index_common_param.h"
#include "simq_parameter.h"
#include "typing.h"
#include "utils/pointer_define.h"

namespace vsag {

// Pre-allocated split task for parallel execution
struct SplitTask {
    InnerIdType cluster_idx;                   // Cluster to split
    InnerIdType new_cluster_idx;               // Pre-assigned new cluster index
    std::vector<InnerIdType> tokens;           // All tokens in the cluster (sorted by distance)
    uint64_t half;                             // Median split position
    std::unordered_set<InnerIdType> old_docs;  // Docs staying in old cluster
    std::unordered_set<InnerIdType> new_docs;  // Docs moving to new cluster
};

/** Single Index for Multi-vector Query (SIMQ) implementation. */
class SIMQ : public InnerIndexInterface {
public:
    static ParamPtr
    CheckAndMappingExternalParam(const JsonType& external_param,
                                 const IndexCommonParam& common_param);

public:
    explicit SIMQ(const SIMQParameterPtr& param, const IndexCommonParam& common_param);

    explicit SIMQ(const ParamPtr& param, const IndexCommonParam& common_param)
        : SIMQ(std::dynamic_pointer_cast<SIMQParameter>(param), common_param) {};

    ~SIMQ() override;

    std::vector<int64_t>
    Build(const DatasetPtr& data) override;

    std::vector<int64_t>
    Add(const DatasetPtr& data) override;

    DatasetPtr
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter) const override;

    DatasetPtr
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                const FilterPtr& filter,
                int64_t limited_size = -1) const override;

    float
    CalcDistanceById(const DatasetPtr& query,
                     int64_t id,
                     bool calculate_precise_distance = true) const override;

    void
    Serialize(StreamWriter& writer) const override;

    void
    Deserialize(StreamReader& reader) override;

    IndexType
    GetIndexType() const override {
        return IndexType::SIMQ;
    }

    std::string
    GetName() const override {
        return INDEX_SIMQ;
    }

    int64_t
    GetNumElements() const override {
        return static_cast<int64_t>(total_count_);
    }

    [[nodiscard]] std::string
    GetStats() const override;

    AnalyzerBasePtr
    CreateAnalyzer(const AnalyzerParam& param) const override;

    void
    SetImmutable() override;
    void
    InitFeatures() override;

private:
    DatasetPtr
    KnnSearchImpl(const DatasetPtr& query,
                  int64_t k,
                  const std::string& parameters,
                  const FilterPtr& filter) const;

    DatasetPtr
    RangeSearchImpl(const DatasetPtr& query,
                    float radius,
                    const std::string& parameters,
                    const FilterPtr& filter,
                    int64_t limited_size) const;
    void
    run_clustering(const uint8_t* token_codes,
                   const Vector<InnerIdType>& vec_to_doc,
                   int64_t num_vecs,
                   int64_t dim);

    void
    build_rep_hgraph(const uint8_t* token_codes, int64_t dim);

    void
    build_fixed_representatives(const uint8_t* codes,
                                int64_t dim,
                                const std::vector<std::vector<InnerIdType>>& members);

    void
    build_online_representatives(const uint8_t* codes,
                                 int64_t dim,
                                 const std::vector<std::vector<InnerIdType>>& members);

    std::vector<std::pair<InnerIdType, float>>
    coarse_search(const float* query_tokens,
                  uint32_t query_token_count,
                  int64_t coarse_k,
                  uint64_t* coarse_dist_cmp = nullptr,
                  uint64_t* coarse_probe_count = nullptr,
                  bool adaptive = false) const;

    void
    serialize_rep_hgraph(StreamWriter& writer) const;

    void
    deserialize_rep_hgraph(StreamReader& reader);

    // Requires global_mutex_ exclusively; also used during deserialization.
    void
    set_immutable_locked(bool restored_compact_stats = false);

    void
    flush_pending_splits();

    void
    execute_split_parallel(const SplitTask& task);

    void
    prepare_and_execute_splits(std::vector<SplitTask>& tasks);

private:
    Vector<uint8_t> representative_codes_;
    std::shared_ptr<TokenCodeInterface> token_codes_;
    std::string quantization_type_{"fp32"};
    std::string representative_quantization_type_{"fp32"};
    IndexCommonParam common_param_;
    int64_t num_clusters_{0};

    // Progress tracking for Add() operation
    std::atomic<uint64_t> add_completed_docs_{0};
    std::atomic<uint64_t> add_completed_tokens_{0};
    uint64_t add_total_docs_{0};
    uint64_t add_total_tokens_{0};
    std::atomic<int> last_reported_pct_{-1};

    // Per-cluster doc-ID lists; mutable for incremental Add.
    Vector<Vector<InnerIdType>> cluster_lists_;

    std::shared_ptr<HGraph> rep_hgraph_{nullptr};

    FlattenInterfacePtr mv_codes_{nullptr};

    Vector<InnerIdType> vec_to_cluster_;

    // Token-level metadata for precise split: maps global token_id → doc inner_id / offset / dist
    Vector<InnerIdType> token_to_doc_;
    Vector<uint32_t> token_to_offset_;
    Vector<float> token_to_dist_;

    // Per-cluster token count for O(1) split threshold check during Add
    Vector<uint64_t> cluster_token_counts_;

    // Preserve public statistics after discarding build-only cluster counts.
    uint64_t immutable_empty_cluster_count_{0};
    uint64_t immutable_assigned_token_count_{0};

    // Clusters that exceeded max_cluster_size_ but haven't been split yet.
    // Accumulated during Add() and processed in batch by flush_pending_splits().
    std::unordered_set<InnerIdType> pending_splits_;

    // For each cluster in pending_splits_, the time point at which it first
    // exceeded the threshold (used together with split_delay_seconds_).
    std::unordered_map<InnerIdType, std::chrono::steady_clock::time_point>
        pending_split_first_overflow_;

    double split_delay_seconds_{0.0};

    bool enable_build_centroid_updates_{false};
    bool support_duplicate_{false};
    bool deduplicate_storage_{false};

    float init_cluster_ratio_{0.2f};
    int64_t max_cluster_size_{64};
    int64_t split_start_idx_{32};
    int64_t random_seed_{42};
    int64_t default_coarse_k_{8};
    int64_t default_rerank_k_{100};
    uint64_t final_graph_build_count_{0};
    uint64_t center_update_count_{0};

    uint64_t resize_increase_count_bit_{10};

    mutable std::shared_mutex global_mutex_;
    mutable std::mutex rep_hgraph_mutex_;  // Protects rep_hgraph_ mutations in parallel splits
};

}  // namespace vsag
