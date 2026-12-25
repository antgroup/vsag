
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

#include <algorithm>
#include <limits>

#include "../index_search_parameter.h"
#include "../inner_index_parameter.h"
#include "data_type.h"
#include "impl/adaptive_pruning.h"
#include "impl/pipnn/pipnn_graph_builder.h"
#include "utils/filter_search_skip_strategy.h"
#include "utils/pointer_define.h"
#include "vsag/constants.h"

namespace vsag {

inline constexpr char HGRAPH_RABITQ_FUSED_TRAIN_TYPE_KEY[] = "rabitq_fused_train_type";
DEFINE_POINTER2(ExtraInfoDataCellParam, ExtraInfoDataCellParameter);
DEFINE_POINTER2(FlattenInterfaceParam, FlattenInterfaceParameter);
DEFINE_POINTER2(GraphInterfaceParam, GraphInterfaceParameter);
DEFINE_POINTER2(SparseGraphDatacellParam, SparseGraphDatacellParameter);
DEFINE_POINTER(ODescentParameter);

DEFINE_POINTER(HGraphParameter);

inline constexpr char HGRAPH_RABITQ_FUSED_PCA_DIM_KEY[] = "rabitq_fused_pca_dim";
inline constexpr char HGRAPH_RABITQ_FUSED_PCA_TYPE_KEY[] = "rabitq_fused_pca_type";
inline constexpr char HGRAPH_RABITQ_FUSED_GRAPH_STORAGE_KEY[] = "rabitq_fused_graph_storage";
inline constexpr char HGRAPH_RABITQ_FUSED_GRAPH_REORDER_KEY[] = "rabitq_fused_graph_reorder";
inline constexpr char HGRAPH_RABITQ_FUSED_CSR_BUFFER_SIZE_KEY[] = "rabitq_fused_csr_buffer_size";
inline constexpr uint64_t HGRAPH_DEFAULT_FUSED_CSR_BUFFER_SIZE = 4096;

struct HGraphMCIParameters {
    bool enabled{false};
    uint64_t mcs{200};
    bool clique_activation_order{false};
    // Minimum size of a maximal clique the full build must keep; the clique itself is stored in
    // full, so this is a lower bound and not a cap.
    uint64_t clique_max{50};
    float alpha{1.2F};
    std::string knng_source{HGRAPH_MCI_KNNG_SOURCE_HGRAPH};
    std::string knng_path{};
    float incremental_join_ratio_threshold{0.6F};
    uint64_t clique_retirement_interval{0};  // Zero disables whole-clique retirement.
    uint64_t incremental_degree_min{50};
    uint64_t incremental_degree_n_divisor{10000};
    uint64_t incremental_degree_mcs_divisor{2};
    uint64_t incremental_clique_max{50};
    uint64_t delete_clique_size_threshold{30};
    uint64_t delete_node_mct_threshold{3};

    [[nodiscard]] uint64_t
    IncrementalDegreeTarget(uint64_t live_total) const {
        if (live_total <= 1) {
            return 0;
        }
        return std::min(live_total - 1,
                        std::max<uint64_t>(incremental_degree_min,
                                           std::min(live_total / incremental_degree_n_divisor,
                                                    mcs / incremental_degree_mcs_divisor)));
    }
};
class HGraphParameter : public InnerIndexParameter {
public:
    explicit HGraphParameter(const JsonType& json);

    HGraphParameter();

    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    bool
    CheckCompatibility(const ParamPtr& other) const override;

    [[nodiscard]] bool
    UsesFusedPca() const {
        // Zero selects automatic dimensionality for Ginger and disables SQ8 Local PCA.
        return fused_pca_ginger or rabitq_fused_pca_dim != 0;
    }

public:
    std::string merge_strategy{"odescent"};
    uint64_t fgim_refinement_iterations{4};

    FlattenInterfaceParamPtr base_codes_param{nullptr};
    GraphInterfaceParamPtr bottom_graph_param{nullptr};
    SparseGraphDatacellParamPtr hierarchical_graph_param{nullptr};

    ODescentParameterPtr odescent_param{nullptr};
    bool use_d2graph{false};
    int d2_dim{0};
    PiPNNGraphBuilderParameter pipnn_param{};

    std::string graph_type{GRAPH_TYPE_VALUE_NSW};

    bool use_elp_optimizer{false};
    bool ignore_reorder{false};
    bool build_by_base{false};
    bool rabitq_fused_datacell{false};
    bool fused_use_e_means{false};
    bool external_fused_supplement{false};
    bool fused_ginger_csr{false};
    bool fused_graph_reorder{false};
    // Number of distinct pending adjacency rows that triggers a merge after an update batch.
    uint64_t fused_csr_buffer_size{HGRAPH_DEFAULT_FUSED_CSR_BUFFER_SIZE};
    // A separate navigation code. The fused split codec always retains the input dimension.
    bool fused_pca_ginger{false};
    uint64_t rabitq_fused_pca_dim{0};

    uint64_t ef_construction{400};
    uint64_t resize_increase_count_bit{DEFAULT_RESIZE_INCREASE_COUNT_BIT};
    float alpha{1.0F};
    AdaptivePruningParameter adaptive_pruning;

    bool support_duplicate{false};
    bool deduplicate_storage{false};
    float duplicate_distance_threshold{0.0F};
    bool support_force_remove{false};

    bool persist_source_id{false};
    bool use_conjugate_graph{false};

    HGraphMCIParameters mci_parameters{};

    DataTypes data_type{DataTypes::DATA_TYPE_FLOAT};

    std::string name;
};

class HGraphSearchParameters : public IndexSearchParameter {
public:
    static HGraphSearchParameters
    FromJson(const std::string& json_string);

    // Reuse an already parsed document without changing string-call overload resolution.
    static HGraphSearchParameters
    FromParsedJson(const JsonType& params);

public:
    // Alpha of the distance early stop for a bottom-graph search of width ef: the explicit alpha,
    // or DefaultDistanceEarlyStopAlpha(k) when it is omitted; 0 when early_stop is off or ef is at
    // most DISTANCE_EARLY_STOP_MIN_EF_TO_K * k.
    [[nodiscard]] float
    DistanceEarlyStopAlpha(uint64_t ef, int64_t k) const;

    // 1.85 at k = 1, 1.5 at k = 10 and 1.15 for k >= 100, linear in log10(k) in between. A larger
    // k puts the k-th distance farther out, so the same ratio stops later.
    static float
    DefaultDistanceEarlyStopAlpha(int64_t k);

    // With ef this close to k the rule seldom ends a search early, while its own top-k state still
    // costs time, so such searches run without it.
    static constexpr double DISTANCE_EARLY_STOP_MIN_EF_TO_K = 1.25;

    int d2_rerank{0};
    int64_t ef_search{30};
    uint32_t hops_limit{std::numeric_limits<uint32_t>::max()};
    bool early_stop{false};
    bool has_early_stop{false};    // Distinguish an explicit false from the index default.
    float early_stop_alpha{0.0F};  // 0 when early_stop omits alpha
    bool use_reorder{false};
    bool use_extra_info_filter{false};
    bool rabitq_one_bit_search{false};
    bool has_rabitq_one_bit_search{false};
    uint32_t rabitq_rerank_candidates{0};
    bool use_mci{true};
    bool use_pathseer{false};
    // Dynamic neighbor traversal: expand the sparse Hgraph neighbors and the MCI
    // clique members inside one traversal, with the MCI part bounded by the
    // virtual-overhead boundary hybrid_vob.
    bool use_hybrid_traversal{false};
    double hybrid_vob{0.0};
    // O_filter / O_dist of the virtual-overhead model, i.e. the relative cost of one
    // predicate filtering against one distance computation. hybrid_vob is therefore
    // expressed in units of O_dist.
    double hybrid_filter_cost_ratio{1.0};
    bool use_conjugate_graph_search{true};
    // Static-query optimizations. A positive activation cap changes the search graph.
    bool search_no_lock{false};
    bool mci_packed_filter{true};
    bool mci_batch_distance{true};
    uint32_t mci_activation_cap{0};
    uint32_t mci_hops_limit{std::numeric_limits<uint32_t>::max()};
    uint64_t mci_expansion_idle_window{0};
    float mci_seed_ratio{0.1F};
    // Seed budget is `max(ceil(sqrt(N) * mci_seed_ratio), ceil(mci_seed_coverage * valid))`
    // whenever the coverage part fits into `mci_seed_max_count` (0 = unlimited) and does not
    // exceed N; otherwise the coverage part is dropped entirely rather than truncated. Seeding
    // every valid point makes the seed phase exact, which is cheaper than the expansion tail
    // whenever the valid set is small.
    float mci_seed_coverage{1.0F};
    // Cap for the coverage term above. Enumerating the valid set only pays off while the
    // enumeration itself is cheap, so it is capped at a size that still stays in cache
    // (32768 inner ids are 128 KiB) instead of growing a wide predicate into a scan. 0
    // means unlimited.
    int64_t mci_seed_max_count{32768};
    float mci_hgraph_valid_ratio_threshold{0.05F};
    // If > 0 and the active filter's ValidRatio() <= brute_force_threshold,
    // the search bypasses the graph traversal and runs an exact scan over the
    // valid inner ids using the best available flatten codes. Default 0
    // preserves existing behaviour.
    float brute_force_threshold{0.0F};
    bool has_brute_force_threshold{false};
    float rabitq_error_rate{std::numeric_limits<float>::quiet_NaN()};
    float skip_ratio{0.2F};
    FilterSearchSkipStrategyType skip_strategy_type{
        FilterSearchSkipStrategyType::DETERMINISTIC_ACCUMULATIVE};

private:
    HGraphSearchParameters() = default;
};

}  // namespace vsag
