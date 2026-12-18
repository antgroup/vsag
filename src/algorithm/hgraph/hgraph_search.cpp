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

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "attr/argparse.h"
#include "d2_graph.h"
#include "datacell/hgraph_rabitq_fused_datacell.h"
#include "datacell/rabitq_split_datacell.h"
#include "dataset_impl.h"
#include "hgraph.h"  // IWYU pragma: keep
#include "impl/bitset/fast_bitset.h"
#include "impl/bitset/sparse_bitset.h"
#include "impl/filter/black_list_filter.h"
#include "impl/filter/combined_filter.h"
#include "impl/filter/inner_id_wrapper_filter.h"
#include "impl/filter/iterator_filter.h"
#include "impl/heap/standard_heap.h"
#include "impl/query_computer_pool.h"
#include "impl/reasoning/reasoning_context.h"
#include "impl/searcher/hgraph_rabitq_searcher.h"
#include "quantization/gdaq/gdaq_parameter.h"
#include "utils/search_lock.h"
#include "utils/search_threshold.h"
#include "utils/util_functions.h"

namespace vsag {
namespace {
constexpr uint64_t ORDINARY_SCAN_ID_LIMIT = 1024;

// Only bypass heap replay when every returned rank is unambiguous. Include the
// first discarded candidate so a tie across the top-k boundary also falls back.
bool
try_select_unique_topk(const DistanceHeap& heap, uint64_t k, DistanceRecordVector& records) {
    const auto size = heap.Size();
    if (size < 64 or k > size / 2 or heap.StoresAuxiliary()) {
        return false;
    }
    const auto* data = heap.GetData();
    if (std::any_of(data, data + size, [](const auto& item) { return std::isnan(item.first); })) {
        return false;
    }
    records.resize(k + 1);
    std::partial_sort_copy(
        data, data + size, records.begin(), records.end(), DistanceHeap::CompareMax{});
    for (uint64_t i = 0; i < k; ++i) {
        if (records[i].first == records[i + 1].first) {
            records.clear();
            return false;
        }
    }
    records.pop_back();
    return true;
}

class FusedLabelFilter final : public Filter {
public:
    FusedLabelFilter(FilterPtr filter,
                     FilterPtr deleted,
                     const LabelTable& labels,
                     uint64_t identity_limit)
        : filter_(std::move(filter)),
          deleted_(std::move(deleted)),
          labels_(labels),
          identity_limit_(identity_limit) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return id >= 0 and (deleted_ == nullptr or deleted_->CheckValid(id)) and
               filter_->CheckValid(static_cast<uint64_t>(id) < identity_limit_
                                       ? id
                                       : labels_.GetLabelById(static_cast<InnerIdType>(id)));
    }

    [[nodiscard]] float
    ValidRatio() const override {
        return filter_->ValidRatio();
    }

    [[nodiscard]] Distribution
    FilterDistribution() const override {
        return filter_->FilterDistribution();
    }

    void
    GetValidIds(const int64_t** ids, int64_t& count) const override {
        filter_->GetValidIds(ids, count);
    }

    const uint8_t*
    GetValidBitmap(uint64_t* size) const override {
        if (identity_limit_ > 0 and deleted_ == nullptr) {
            uint64_t source_size = 0;
            const auto* bitmap = filter_->GetValidBitmap(&source_size);
            if (size != nullptr) {
                *size = std::min(source_size, identity_limit_);
            }
            return bitmap;
        }
        if (size != nullptr) {
            *size = 0;
        }
        return nullptr;
    }

private:
    FilterPtr filter_;
    FilterPtr deleted_;
    const LabelTable& labels_;
    uint64_t identity_limit_;
};

// A sample selects whether to enumerate the predicate. Scan routing uses the exact enumeration.
class PreparedSearchFilter final : public Filter {
public:
    PreparedSearchFilter(FilterPtr source,
                         InnerIdType count,
                         float scan_threshold,
                         Allocator* allocator,
                         uint64_t max_materialized_ids,
                         Vector<InnerIdType>* attribute_ids = nullptr,
                         const FilterPtr& remaining_filter = nullptr,
                         Timer* time_cost = nullptr,
                         const Vector<InnerIdType>* unfinished_ids = nullptr)
        : source_(std::move(source)), ids_(allocator) {
        const auto ready = [unfinished_ids](InnerIdType id) {
            return unfinished_ids == nullptr or
                   not std::binary_search(unfinished_ids->begin(), unfinished_ids->end(), id);
        };
        const auto expired = [time_cost]() {
            return time_cost != nullptr and time_cost->CheckOvertime();
        };
        if (expired()) {
            return;
        }
        if (attribute_ids != nullptr) {
            ids_ = std::move(*attribute_ids);
            uint64_t kept = 0;
            for (uint64_t i = 0; i < ids_.size(); ++i) {
                if (i % 64 == 0 and expired()) {
                    ids_.clear();
                    return;
                }
                const auto id = ids_[i];
                if (id < count and ready(id) and
                    (remaining_filter == nullptr or remaining_filter->CheckValid(id))) {
                    ids_[kept++] = id;
                }
            }
            ids_.resize(kept);
            complete_ = true;
            ratio_ =
                count == 0 ? 0.0F : static_cast<float>(ids_.size()) / static_cast<float>(count);
            return;
        }
        // Read the caller's hint once, including for small sets that are fully enumerated.
        const float hinted_ratio = source_->ValidRatio();
        constexpr uint64_t sample_limit = 256;
        const auto samples = std::min<uint64_t>(count, sample_limit);
        uint64_t accepted = 0;
        uint64_t random = 73;
        for (uint64_t i = 0; i < samples; ++i) {
            if (i % 64 == 0 and expired()) {
                return;
            }
            const uint64_t begin = i * count / samples;
            const uint64_t end = (i + 1) * count / samples;
            random = random * 6364136223846793005ULL + 1442695040888963407ULL;
            const auto id = static_cast<InnerIdType>(begin + random % (end - begin));
            accepted += static_cast<uint64_t>(ready(id) and source_->CheckValid(id));
        }
        ratio_ = samples == 0 ? 0.0F : static_cast<float>(accepted) / static_cast<float>(samples);
        const bool enumerate =
            count <= sample_limit or
            (scan_threshold > 0.0F and
             (hinted_ratio <= scan_threshold or ratio_ <= std::min(1.0F, 2.0F * scan_threshold)));
        if (enumerate) {
            accepted = 0;
            for (InnerIdType id = 0; id < count; ++id) {
                if (id % 64 == 0 and expired()) {
                    ids_.clear();
                    return;
                }
                if (ready(id) and source_->CheckValid(id)) {
                    ++accepted;
                    if (materialized_) {
                        if (ids_.size() == max_materialized_ids) {
                            Vector<InnerIdType> empty(allocator);
                            ids_.swap(empty);
                            materialized_ = false;
                        } else {
                            ids_.push_back(id);
                        }
                    }
                    // Stop as soon as the matching set is too dense for a scan. No N-byte
                    // bitmap or second copy of a dense attribute result is needed.
                    if (scan_threshold > 0.0F and
                        static_cast<float>(accepted) / static_cast<float>(count) > scan_threshold) {
                        Vector<InnerIdType> empty(allocator);
                        ids_.swap(empty);
                        return;
                    }
                }
            }
            complete_ = true;
            ratio_ = count == 0 ? 0.0F : static_cast<float>(accepted) / static_cast<float>(count);
        }
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        if (complete_ and materialized_) {
            return id >= 0 and
                   static_cast<uint64_t>(id) <= std::numeric_limits<InnerIdType>::max() and
                   std::binary_search(ids_.begin(), ids_.end(), static_cast<InnerIdType>(id));
        }
        return source_->CheckValid(id);
    }

    [[nodiscard]] float
    ValidRatio() const override {
        return ratio_;
    }

    [[nodiscard]] Distribution
    FilterDistribution() const override {
        return source_->FilterDistribution();
    }

    void
    GetValidIds(const int64_t** ids, int64_t& count) const override {
        source_->GetValidIds(ids, count);
    }

    const uint8_t*
    GetValidBitmap(uint64_t* size) const override {
        if (complete_ and materialized_) {
            if (size != nullptr) {
                *size = 0;
            }
            return nullptr;
        }
        return source_->GetValidBitmap(size);
    }

    [[nodiscard]] bool
    ShouldScan(float threshold) const {
        return complete_ and threshold > 0.0F and ratio_ <= threshold;
    }

    [[nodiscard]] const Vector<InnerIdType>*
    ValidIds() const {
        return materialized_ ? &ids_ : nullptr;
    }

private:
    FilterPtr source_;
    Vector<InnerIdType> ids_;
    float ratio_{1.0F};
    bool complete_{false};
    bool materialized_{true};
};

// Pin one deletion generation while filtering; release it before any label lookup.
void
filter_deleted_candidates(const DistHeapPtr& result,
                          const LabelTablePtr& labels,
                          Allocator* allocator) {
    const auto deleted_view = labels->GetDeletedIdsReadView();
    if (deleted_view == nullptr) {
        return;
    }
    DistanceRecordVector live_records(allocator);
    live_records.reserve(result->Size());
    while (not result->Empty()) {
        const auto record = result->Top();
        result->Pop();
        if (deleted_view->CheckValid(record.second)) {
            live_records.push_back(record);
        }
    }
    for (const auto& record : live_records) {
        result->Push(record);
    }
}

struct HGraphVisitedListGuard {
    std::shared_ptr<VisitedListPool> pool;
    VisitedListPtr visited_list;
    ~HGraphVisitedListGuard() {
        if (visited_list != nullptr) {
            pool->ReturnOne(visited_list);
        }
    }
};

void
apply_gdaq_pruning_default(HGraphSearchParameters& params,
                           bool reorder_by_base,
                           const FlattenInterfacePtr& base) {
    if (reorder_by_base and params.enable_reorder and not params.has_rabitq_one_bit_search and
        base->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_GDAQ) {
        params.rabitq_one_bit_search = true;
    }
}

// These paths finalize scores without the ordinary FlattenReorder pass. Only GDAQ
// uses the distance phase to select its shared prefix + supplement representation.
DistanceEvaluationPhase
final_score_phase(const FlattenInterfacePtr& codes, const QueryContext& ctx) {
    if (ctx.enable_rabitq_reorder and codes != nullptr and
        codes->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_GDAQ) {
        return DistanceEvaluationPhase::RERANK;
    }
    return ctx.distance_phase;
}

// Reorder decision extracted as a pure function to eliminate 3 copy-paste sites.
// Returns which flatten to use for reorder. NONE means skip reorder.
enum class ReorderTarget : uint8_t { NONE = 0, REORDER_FLATTEN = 1, BASIC_FLATTEN = 2 };

[[nodiscard]] constexpr ReorderTarget
choose_reorder_target(bool use_reorder, bool enable_reorder, bool rabitq_one_bit_search) {
    if (use_reorder and enable_reorder) {
        return ReorderTarget::REORDER_FLATTEN;
    }
    if (enable_reorder and rabitq_one_bit_search) {
        return ReorderTarget::BASIC_FLATTEN;
    }
    return ReorderTarget::NONE;
}

// ChooseReorderTarget truth table pinned by compile-time checks.
// The first three static_asserts guard enum integrity; the remaining
// checks lock every input combination of the constexpr helper, so
// changing the decision logic, reordering enum values, or adding a
// branch will fire a static_assert at build time.
static_assert(static_cast<uint8_t>(ReorderTarget::NONE) == 0U,
              "ReorderTarget::NONE must be 0 (no-op)");
static_assert(static_cast<uint8_t>(ReorderTarget::BASIC_FLATTEN) >
                  static_cast<uint8_t>(ReorderTarget::NONE),
              "BASIC_FLATTEN must be reachable only as a non-null destination");
static_assert(static_cast<uint8_t>(ReorderTarget::REORDER_FLATTEN) >
                  static_cast<uint8_t>(ReorderTarget::NONE),
              "REORDER_FLATTEN must be reachable only as a non-null destination");
static_assert(choose_reorder_target(false, false, false) == ReorderTarget::NONE, "(F,F,F) -> NONE");
static_assert(choose_reorder_target(false, false, true) == ReorderTarget::NONE, "(F,F,T) -> NONE");
static_assert(choose_reorder_target(false, true, false) == ReorderTarget::NONE, "(F,T,F) -> NONE");
static_assert(choose_reorder_target(false, true, true) == ReorderTarget::BASIC_FLATTEN,
              "(F,T,T) -> BASIC_FLATTEN");
static_assert(choose_reorder_target(true, false, false) == ReorderTarget::NONE, "(T,F,F) -> NONE");
static_assert(choose_reorder_target(true, false, true) == ReorderTarget::NONE, "(T,F,T) -> NONE");
static_assert(choose_reorder_target(true, true, false) == ReorderTarget::REORDER_FLATTEN,
              "(T,T,F) -> REORDER_FLATTEN");
static_assert(choose_reorder_target(true, true, true) == ReorderTarget::REORDER_FLATTEN,
              "(T,T,T) -> REORDER_FLATTEN");

}  // namespace

static DatasetPtr
make_empty_dataset_with_stats() {
    SearchStatistics stats;
    auto dataset_result = DatasetImpl::MakeEmptyDataset();
    dataset_result->Statistics(stats.Dump());
    return dataset_result;
}

static DatasetPtr
make_empty_dataset_with_stats(const SearchStatistics& stats) {
    auto dataset_result = DatasetImpl::MakeEmptyDataset();
    dataset_result->Statistics(stats.Dump());
    return dataset_result;
}

static void
apply_hops_limit(InnerSearchParam& search_param, const HGraphSearchParameters& params) {
    if (static_cast<uint64_t>(params.hops_limit) <= static_cast<uint64_t>(params.ef_search)) {
        search_param.hops_limit = std::numeric_limits<uint32_t>::max();
        if (params.hops_limit != std::numeric_limits<uint32_t>::max()) {
            logger::warn(
                fmt::format("hops_limit({}) is not greater than ef_search({}), ignoring hops_limit",
                            params.hops_limit,
                            params.ef_search));
        }
        return;
    }
    search_param.hops_limit = params.hops_limit;
}

DatasetPtr
HGraph::KnnSearch(const DatasetPtr& query,
                  int64_t k,
                  const std::string& parameters,
                  const FilterPtr& filter) const {
    return KnnSearch(query, k, parameters, filter, nullptr);
}

DatasetPtr
HGraph::KnnSearch(const DatasetPtr& query,
                  int64_t k,
                  const std::string& parameters,
                  const FilterPtr& filter,
                  Allocator* allocator) const {
    SearchRequest req;
    req.query_ = query;
    req.topk_ = k;
    req.filter_ = filter;
    req.params_str_ = parameters;
    req.threshold_ = ParseSearchThreshold(parameters);
    req.search_allocator_ = allocator;
    return this->SearchWithRequest(req);
}

DatasetPtr
HGraph::KnnSearch(const DatasetPtr& query,
                  int64_t k,
                  const std::string& parameters,
                  const FilterPtr& filter,
                  Allocator* allocator,
                  IteratorContext*& iter_ctx,
                  bool is_last_filter) const {
    SearchStatistics stats;
    QueryContext ctx{.alloc = allocator_, .stats = &stats};
    if (allocator != nullptr) {
        ctx.alloc = allocator;
    }

    if (GetNumElements() == 0) {
        return DatasetImpl::MakeEmptyDataset();
    }
    this->validate_knn_args(query, k);

    auto params = HGraphSearchParameters::FromJson(parameters);
    const bool external =
        rabitq_fused_datacell_ != nullptr and rabitq_fused_datacell_->HasExternalSupplement();
    CHECK_ARGUMENT(not external, "external_supplement does not support iterator search");
    CHECK_ARGUMENT(not params.early_stop, "distance early stop does not support iterator search");
    const SearchLockScope search_lock_scope(params.search_no_lock);
    const auto threshold = ParseSearchThreshold(parameters);
    ctx.rabitq_error_rate = params.rabitq_error_rate;
    ctx.enable_rabitq_reorder = params.enable_reorder;
    CHECK_ARGUMENT(  // NOLINT
        params.ef_search >= 1,
        fmt::format("ef_search({}) must be at least 1", params.ef_search));

    std::shared_lock<std::shared_mutex> force_remove_rlock;
    std::shared_lock<std::shared_mutex> shared_lock;
    if (!this->immutable_.load(std::memory_order_acquire)) {
        if (this->support_force_remove()) {
            force_remove_rlock = make_search_read_lock(this->force_remove_mutex_);
        }
        shared_lock = this->acquire_global_read_lock();
    }
    apply_gdaq_pruning_default(params, reorder_by_base_, basic_flatten_codes_);
    const bool joint_pages =
        reorder_by_base_ and use_reorder_ and params.enable_reorder and
        basic_flatten_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_GDAQ;
    k = std::min(k, GetNumElements());

    // Iterator state is maintained per query, so this overload remains single-query only.
    CHECK_ARGUMENT(query->GetNumElements() == 1,
                   "iterator-based KnnSearch only supports single query (NumElements=1)");

    FilterPtr ft = this->create_search_filter(filter, params.use_extra_info_filter);

    if (iter_ctx == nullptr) {
        // Gate on the visibility mark, not the reservation mark: ids below total_count_ may
        // still be under construction.
        auto cur_count = this->PublishedCount();

        if (cur_count == 0) {
            return make_empty_dataset_with_stats();
        }
        auto* new_ctx = new IteratorFilterContext();
        if (auto ret = new_ctx->init(cur_count, params.ef_search, ctx.alloc); not ret.has_value()) {
            delete new_ctx;
            throw vsag::VsagException(ErrorType::INTERNAL_ERROR,
                                      "failed to init IteratorFilterContext");
        }
        iter_ctx = new_ctx;
    }

    auto* iter_filter_ctx = static_cast<IteratorFilterContext*>(iter_ctx);
    const auto* query_data = get_data(query);
    QueryComputerPool query_computer_pool(query_data, &stats);
    ctx.computer_pool = &query_computer_pool;
    // Note: brute_force_threshold is intentionally not applied here. The
    // iterator KnnSearch API pages results across multiple calls via
    // iter_filter_ctx; a single brute-force sweep would either need to drive
    // that pagination state itself or be wasted on subsequent calls. The
    // non-iterator KnnSearch overload (which delegates to SearchWithRequest)
    // still benefits from the brute-force fallback.
    while (true) {
        auto search_result = DistanceHeap::MakeInstanceBySize<true, false>(ctx.alloc, k);
        if (is_last_filter) {
            while (!iter_filter_ctx->Empty()) {
                uint32_t cur_inner_id = iter_filter_ctx->GetTopID();
                float cur_dist = iter_filter_ctx->GetTopDist();
                if (not joint_pages or iter_filter_ctx->CheckPoint(cur_inner_id)) {
                    search_result->Push(cur_dist, cur_inner_id);
                }
                iter_filter_ctx->PopDiscard();
            }
            if (joint_pages and not search_result->Empty()) {
                // Traversal evictions may still carry prefix scores. Materialize every
                // joint distance before applying the threshold and splitting the drain.
                this->reorder(query_data,
                              basic_flatten_codes_,
                              search_result,
                              static_cast<int64_t>(search_result->Size()),
                              iter_filter_ctx,
                              ctx,
                              nullptr,
                              threshold);
            }
        } else {
            InnerSearchParam search_param;
            search_param.ep = this->entry_point_id_;
            search_param.topk = 1;
            search_param.ef = 1;
            search_param.is_inner_id_allowed = nullptr;
            search_param.enable_rabitq_one_bit_search = params.rabitq_one_bit_search;
            if (search_param.ep == INVALID_ENTRY_POINT) {
                return make_empty_dataset_with_stats();
            }
            if (iter_filter_ctx->IsFirstUsed()) {
                ScopedDistancePhase routing_phase(ctx, DistanceEvaluationPhase::ROUTING);
                for (auto i = static_cast<int64_t>(this->route_graphs_.size() - 1); i >= 0; --i) {
                    auto result = this->search_one_graph(query_data,
                                                         this->route_graphs_[i],
                                                         this->basic_flatten_codes_,
                                                         search_param,
                                                         (VisitedListPtr) nullptr,
                                                         &ctx);
                    // An unrankable route seed can still bridge to finite bottom-layer results.
                    if (not result->Empty()) {
                        search_param.ep = result->Top().second;
                    }
                }
            }

            search_param.ef = std::max(params.ef_search, k);
            search_param.is_inner_id_allowed = ft;
            search_param.distance_threshold = threshold;
            search_param.topk = static_cast<int64_t>(search_param.ef);
            search_param.rerank_topk = k;
            search_param.min_results = k;
            search_param.parallel_search_thread_count = params.parallel_search_thread_count;
            search_param.enable_reorder = params.enable_reorder;
            search_param.enable_rabitq_one_bit_search = params.rabitq_one_bit_search;
            search_param.consider_duplicate = this->support_duplicate_;
            search_param.skip_ratio = params.skip_ratio;
            search_param.skip_strategy_type = params.skip_strategy_type;

            RaBitQSearchCandidateBuffers rabitq_candidates(ctx.alloc);
            auto* rabitq_candidates_ptr = search_param.enable_rabitq_one_bit_search and
                                                  use_reorder_ and search_param.enable_reorder and
                                                  reorder_by_base_
                                              ? &rabitq_candidates
                                              : nullptr;

            search_result = this->search_one_graph(query_data,
                                                   this->bottom_graph_,
                                                   this->basic_flatten_codes_,
                                                   search_param,
                                                   iter_filter_ctx,
                                                   &ctx,
                                                   rabitq_candidates_ptr);

            auto reorder_target_itr = choose_reorder_target(
                use_reorder_, search_param.enable_reorder, params.rabitq_one_bit_search);
            if (reorder_target_itr != ReorderTarget::NONE) {
                // An iterator must retain candidates even when they cannot beat this
                // page's kth hit. The common page trim below saves all eligible extras.
                int64_t page_candidates = k;
                if (joint_pages) {
                    page_candidates = static_cast<int64_t>(search_result->Size()) +
                                      static_cast<int64_t>(rabitq_candidates.generic.size());
                }
                this->reorder(query_data,
                              reorder_target_itr == ReorderTarget::REORDER_FLATTEN
                                  ? this->get_reorder_codes()
                                  : this->basic_flatten_codes_,
                              search_result,
                              page_candidates,
                              iter_filter_ctx,
                              ctx,
                              reorder_target_itr == ReorderTarget::REORDER_FLATTEN
                                  ? rabitq_candidates_ptr
                                  : nullptr,
                              threshold);
            }
        }

        if (joint_pages) {
            // An eviction may also have been reranked. Joint scores always win
            // over traversal scores; within each source keep the smaller distance
            // independent of heap order. Each ID consumes at most one slot.
            struct Candidate {
                float distance;
                bool joint;
            };
            UnorderedMap<InnerIdType, Candidate> best(ctx.alloc);
            const auto retain = [&](InnerIdType id, float distance, bool joint) {
                auto [it, inserted] = best.emplace(id, Candidate{distance, joint});
                if (!inserted && it->second.joint == joint) {
                    it.value().distance = std::fmin(it->second.distance, distance);
                }
            };
            while (!search_result->Empty()) {
                const auto record = search_result->Top();
                retain(record.second, record.first, true);
                search_result->Pop();
            }
            while (!iter_filter_ctx->Empty()) {
                const auto id = iter_filter_ctx->GetTopID();
                if (iter_filter_ctx->CheckPoint(id)) {
                    retain(id, iter_filter_ctx->GetTopDist(), false);
                }
                iter_filter_ctx->PopDiscard();
            }
            for (const auto& [id, candidate] : best) {
                if (candidate.joint) {
                    search_result->Push(candidate.distance, id);
                } else {
                    iter_filter_ctx->AddDiscardNode(candidate.distance, id);
                }
            }
        }
        if (threshold.has_value()) {
            DistanceRecordVector valid_records(ctx.alloc);
            valid_records.reserve(search_result->Size());
            while (not search_result->Empty()) {
                const auto record = search_result->Top();
                search_result->Pop();
                if (std::isfinite(record.first) and record.first <= threshold.value()) {
                    valid_records.push_back(record);
                } else {
                    iter_filter_ctx->SetPoint(record.second);
                }
            }
            for (const auto& record : valid_records) {
                search_result->Push(record);
            }
        }
        while (search_result->Size() > k) {
            auto curr = search_result->Top();
            iter_filter_ctx->AddDiscardNode(curr.first, curr.second);
            search_result->Pop();
        }

        // An empty page is terminal to iterator callers, so consume retained traversal state
        // internally until an eligible result is found or the discard heap is exhausted.
        if (search_result->Empty()) {
            iter_filter_ctx->SetOFFFirstUsed();
            if (not iter_filter_ctx->Empty()) {
                continue;
            }
            return make_empty_dataset_with_stats(stats);
        }
        auto count = static_cast<const int64_t>(search_result->Size());
        auto [dataset_results, dists, ids] = create_fast_dataset(count, ctx.alloc);
        char* extra_infos = nullptr;
        if (extra_info_size_ > 0) {
            extra_infos =
                static_cast<char*>(ctx.alloc->Allocate(extra_info_size_ * search_result->Size()));
            dataset_results->ExtraInfos(extra_infos)
                ->ExtraInfoSize(static_cast<int64_t>(extra_info_size_));
        }
        for (int64_t j = count - 1; j >= 0; --j) {
            dists[j] = search_result->Top().first;
            ids[j] = this->label_table_->GetLabelById(search_result->Top().second);
            iter_filter_ctx->SetPoint(search_result->Top().second);
            if (extra_infos != nullptr) {
                this->extra_infos_->GetExtraInfoById(search_result->Top().second,
                                                     extra_infos + extra_info_size_ * j);
            }
            search_result->Pop();
        }
        iter_filter_ctx->SetOFFFirstUsed();

        dataset_results->Statistics(stats.Dump());
        return std::move(dataset_results);
    }
}

// Overload for standard (non-iterator) search: supports RaBitQ fused fast path,
// parallel multi-thread search, and fused_search_finalized tracking.
// The fused fast path is taken only when find_duplicate is false and
// (parallel_search_thread_count <= 1 OR support_duplicate_
//  OR rabitq_fused_datacell_->HasExternalSupplement()).
// When HasExternalSupplement() is true the fused path also runs with
// parallel_search_thread_count > 1 and support_duplicate_ == false.
template <InnerSearchMode mode>
DistHeapPtr
HGraph::search_one_graph(const void* query,
                         const GraphInterfacePtr& graph,
                         const FlattenInterfacePtr& flatten,
                         InnerSearchParam& inner_search_param,
                         const VisitedListPtr& vt,
                         QueryContext* ctx,
                         RaBitQSearchCandidateBuffers* rabitq_candidates,
                         bool* fused_search_finalized) const {
    if (fused_search_finalized != nullptr) {
        *fused_search_finalized = false;
    }
    bool new_visited_list = vt == nullptr;
    VisitedListPtr visited_list;
    if (new_visited_list) {
        visited_list = this->pool_->TakeOne();
    } else {
        visited_list = vt;
        visited_list->Reset();
    }
    DistHeapPtr result = nullptr;
    if (rabitq_candidates != nullptr) {
        rabitq_candidates->Reset();
    }
    if (rabitq_fused_datacell_ != nullptr and graph.get() == rabitq_fused_datacell_.get() and
        flatten.get() == basic_flatten_codes_.get() and
        (inner_search_param.parallel_search_thread_count <= 1 or this->support_duplicate_ or
         rabitq_fused_datacell_->HasExternalSupplement()) and
        not inner_search_param.find_duplicate) {
        result = rabitq_fused_searcher_->Search(
            rabitq_fused_datacell_,
            flatten,
            visited_list,
            query,
            inner_search_param,
            ctx,
            rabitq_candidates == nullptr ? nullptr : &rabitq_candidates->fused,
            fused_search_finalized);
        if (result != nullptr and rabitq_candidates != nullptr) {
            rabitq_candidates->fused_search_used = true;
        }
        if (result != nullptr and rabitq_fused_datacell_->HasExternalSupplement() and
            inner_search_param.parallel_search_thread_count > 1 and ctx != nullptr and
            ctx->stats != nullptr) {
            ctx->stats->parallel_search_fallback_count.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const bool parallel_search_requested = inner_search_param.parallel_search_thread_count > 1;
    const bool has_parallel_search_executor =
        this->thread_pool_ != nullptr and static_cast<bool>(this->parallel_searcher_);
    const bool run_inline_on_current_pool =
        has_parallel_search_executor and this->thread_pool_->IsCurrentThread();
    if (result == nullptr and parallel_search_requested and has_parallel_search_executor and
        not run_inline_on_current_pool) {
        result = this->parallel_searcher_->Search(
            graph,
            flatten,
            visited_list,
            query,
            inner_search_param,
            this->label_table_,
            ctx,
            rabitq_candidates == nullptr ? nullptr : &rabitq_candidates->generic);
    } else if (result == nullptr) {
        if (parallel_search_requested and not run_inline_on_current_pool and ctx != nullptr and
            ctx->stats != nullptr) {
            ctx->stats->parallel_search_fallback_count.fetch_add(1, std::memory_order_relaxed);
        }
        result = this->searcher_->Search(
            graph,
            flatten,
            visited_list,
            query,
            inner_search_param,
            this->label_table_,
            ctx,
            rabitq_candidates == nullptr ? nullptr : &rabitq_candidates->generic);
    }
    if (new_visited_list) {
        this->pool_->ReturnOne(visited_list);
    }
    return result;
}

// Overload for iterator-based search (paged KnnSearch): supports RaBitQ fused
// fast path on first use only (via IsFirstUsed). Does NOT support parallel search
// because iterator state (discard heap, pagination) must remain serial.
template <InnerSearchMode mode>
DistHeapPtr
HGraph::search_one_graph(const void* query,
                         const GraphInterfacePtr& graph,
                         const FlattenInterfacePtr& flatten,
                         InnerSearchParam& inner_search_param,
                         IteratorFilterContext* iter_ctx,
                         QueryContext* ctx,
                         RaBitQSearchCandidateBuffers* rabitq_candidates) const {
    auto visited_list = this->pool_->TakeOne();
    if (rabitq_candidates != nullptr) {
        rabitq_candidates->Reset();
    }
    DistHeapPtr result = nullptr;
    if (iter_ctx->IsFirstUsed() and rabitq_fused_datacell_ != nullptr and
        graph.get() == rabitq_fused_datacell_.get() and
        flatten.get() == basic_flatten_codes_.get() and not inner_search_param.find_duplicate) {
        const auto requested_count = inner_search_param.rerank_topk;
        auto fused_search_param = inner_search_param;
        fused_search_param.rerank_topk = fused_search_param.topk;
        fused_search_param.enable_reorder = false;
        result = rabitq_fused_searcher_->Search(
            rabitq_fused_datacell_,
            flatten,
            visited_list,
            query,
            fused_search_param,
            ctx,
            rabitq_candidates == nullptr ? nullptr : &rabitq_candidates->fused);
        if (result != nullptr and rabitq_candidates != nullptr) {
            rabitq_candidates->fused_search_used = true;
        }
        while (result != nullptr and result->Size() > requested_count) {
            const auto discarded = result->Top();
            result->Pop();
            iter_ctx->AddDiscardNode(discarded.first, discarded.second);
        }
    }
    if (result == nullptr) {
        if (inner_search_param.parallel_search_thread_count > 1 and ctx != nullptr and
            ctx->stats != nullptr) {
            ctx->stats->parallel_search_fallback_count.fetch_add(1, std::memory_order_relaxed);
        }
        result = this->searcher_->Search(
            graph,
            flatten,
            visited_list,
            query,
            inner_search_param,
            iter_ctx,
            ctx,
            rabitq_candidates == nullptr ? nullptr : &rabitq_candidates->generic);
    }
    this->pool_->ReturnOne(visited_list);
    return result;
}

template <InnerSearchMode mode>
DistHeapPtr
HGraph::brute_force_search(const void* query,
                           const FilterPtr& filter,
                           int64_t topk,
                           float radius,
                           QueryContext* ctx,
                           const std::optional<float>& threshold,
                           const Vector<InnerIdType>* valid_ids,
                           Timer* time_cost) const {
    auto codes_lock = make_search_read_lock(this->persistent_codes_mutex_);
    Allocator* alloc = (ctx != nullptr && ctx->alloc != nullptr) ? ctx->alloc : this->allocator_;

    auto flatten = this->basic_flatten_codes_;
    if (this->has_precise_reorder()) {
        flatten = this->high_precise_codes_;
    }
    if (this->create_new_raw_vector_ && this->raw_vector_ != nullptr) {
        flatten = this->raw_vector_;
    }

    DistHeapPtr result;
    if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
        result = DistanceHeap::MakeInstanceBySize<true, false>(alloc, -1);
    } else {
        result = DistanceHeap::MakeInstanceBySize<true, true>(alloc, topk);
    }
    if (flatten == nullptr) {
        return result;
    }

    // Add reserves logical ids before their code slots are published.
    auto total =
        this->using_dedup_storage() ? this->GetCodeStorageCounts().first : flatten->TotalCount();
    total = std::min(total, this->PublishedCount());
    if (total == 0) {
        return result;
    }

    auto computer_lease = AcquireQueryComputer(flatten, query, ctx);
    const auto& computer = computer_lease.computer;

    std::optional<ScopedDistancePhase> phase;
    if (ctx != nullptr) {
        phase.emplace(*ctx, final_score_phase(flatten, *ctx));
    }
    constexpr InnerIdType brute_force_batch_size = 64;
    Vector<InnerIdType> batch_ids(brute_force_batch_size, alloc);
    Vector<float> batch_dists(brute_force_batch_size, alloc);

    uint64_t cursor = 0;
    const uint64_t scan_count = valid_ids == nullptr ? total : valid_ids->size();
    // The publication watermark can cover holes left by slower Add workers. The codes lock
    // pins this readiness map until all distance batches finish; never score an unfinished slot.
    const bool has_pending_writes = not this->pending_code_writes_.empty();
    while (cursor < scan_count) {
        if (time_cost != nullptr and time_cost->CheckOvertime()) {
            if (ctx != nullptr and ctx->stats != nullptr) {
                ctx->stats->is_timeout.store(true, std::memory_order_relaxed);
            }
            break;
        }
        InnerIdType batch_count = 0;
        while (cursor < scan_count && batch_count < brute_force_batch_size) {
            const auto id =
                valid_ids == nullptr ? static_cast<InnerIdType>(cursor) : (*valid_ids)[cursor];
            if (id < total and
                (not has_pending_writes or
                 this->pending_code_writes_.find(id) == this->pending_code_writes_.end()) and
                (valid_ids != nullptr or filter == nullptr or filter->CheckValid(id))) {
                batch_ids[batch_count++] = id;
            }
            ++cursor;
            if (valid_ids == nullptr and (cursor % brute_force_batch_size) == 0 and
                time_cost != nullptr and time_cost->CheckOvertime()) {
                if (ctx != nullptr and ctx->stats != nullptr) {
                    ctx->stats->is_timeout.store(true, std::memory_order_relaxed);
                }
                return result;
            }
        }
        if (batch_count == 0) {
            continue;
        }
        flatten->Query(batch_dists.data(), computer, batch_ids.data(), batch_count, ctx);
        for (InnerIdType i = 0; i < batch_count; ++i) {
            float dist = batch_dists[i];
            InnerIdType inner_id = batch_ids[i];
            if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
                if (dist <= radius) {
                    result->Push(dist, inner_id);
                }
            } else if (not threshold.has_value() or
                       (std::isfinite(dist) and dist <= threshold.value())) {
                result->Push(dist, inner_id);
            }
        }
    }
    return result;
}

template DistHeapPtr
HGraph::brute_force_search<InnerSearchMode::KNN_SEARCH>(const void*,
                                                        const FilterPtr&,
                                                        int64_t,
                                                        float,
                                                        QueryContext*,
                                                        const std::optional<float>&,
                                                        const Vector<InnerIdType>*,
                                                        Timer*) const;

template DistHeapPtr
HGraph::brute_force_search<InnerSearchMode::RANGE_SEARCH>(const void*,
                                                          const FilterPtr&,
                                                          int64_t,
                                                          float,
                                                          QueryContext*,
                                                          const std::optional<float>&,
                                                          const Vector<InnerIdType>*,
                                                          Timer*) const;

DatasetPtr
HGraph::RangeSearch(const DatasetPtr& query,
                    float radius,
                    const std::string& parameters,
                    const FilterPtr& filter,
                    int64_t limited_size) const {
    SearchRequest req;
    req.mode_ = SearchMode::RANGE_SEARCH;
    req.query_ = query;
    req.radius_ = radius;
    req.limited_size_ = limited_size;
    req.params_str_ = parameters;
    if (filter != nullptr) {
        req.filter_ = filter;
    }
    return this->SearchWithRequest(req);
}

DatasetPtr
HGraph::search_range_with_request(const SearchRequest& request,
                                  const HGraphSearchParameters& params,
                                  const FilterPtr& filter,
                                  QueryContext& ctx) const {
    InnerSearchParam search_param;
    search_param.ep = this->entry_point_id_;
    search_param.topk = 1;
    search_param.ef = 1;
    search_param.is_inner_id_allowed = nullptr;
    search_param.enable_rabitq_one_bit_search = params.rabitq_one_bit_search;
    if (params.enable_time_record) {
        search_param.time_cost = std::make_shared<Timer>();
        search_param.time_cost->SetThreshold(params.timeout_ms);
        ctx.stats->is_timeout.store(false, std::memory_order_relaxed);
    }

    HGraphVisitedListGuard vt_guard{this->pool_, this->pool_->TakeOne()};
    auto& vt = vt_guard.visited_list;
    const auto* raw_query = get_data(request.query_);
    QueryComputerPool query_computer_pool(raw_query, ctx.stats);
    ctx.computer_pool = &query_computer_pool;
    ctx.distance_phase = DistanceEvaluationPhase::ROUTING;
    for (auto i = static_cast<int64_t>(this->route_graphs_.size() - 1); i >= 0; --i) {
        auto result = this->search_one_graph(
            raw_query, this->route_graphs_[i], this->basic_flatten_codes_, search_param, vt, &ctx);
        if (!result->Empty()) {
            search_param.ep = result->Top().second;
        }
    }
    ctx.distance_phase = DistanceEvaluationPhase::APPROXIMATE;

    if (request.enable_attribute_filter_ and this->attr_filter_index_ != nullptr) {
        ExprPtr expression = request.expression_;
        if (expression == nullptr) {
            auto& schema = this->attr_filter_index_->field_type_map_;
            expression = AstParse(request.attribute_filter_str_, &schema);
        }
        auto executor =
            Executor::MakeInstance(this->allocator_, expression, this->attr_filter_index_);
        executor->Init();
        search_param.executors.emplace_back(executor);
    }

    search_param.ef = std::max(params.ef_search, request.limited_size_);
    search_param.is_inner_id_allowed = filter;
    search_param.radius = request.radius_;
    search_param.search_mode = RANGE_SEARCH;
    search_param.consider_duplicate = this->support_duplicate_;
    search_param.range_search_limit_size = static_cast<int>(request.limited_size_);
    search_param.parallel_search_thread_count = params.parallel_search_thread_count;
    // SearchWithRequest rejects custom distance callbacks for range search.
    search_param.enable_reorder = params.enable_reorder;
    search_param.skip_ratio = params.skip_ratio;
    search_param.skip_strategy_type = params.skip_strategy_type;

    apply_hops_limit(search_param, params);
    RaBitQSearchCandidateBuffers rabitq_candidates(ctx.alloc);
    auto* rabitq_candidates_ptr = search_param.enable_rabitq_one_bit_search and use_reorder_ and
                                          search_param.enable_reorder and reorder_by_base_
                                      ? &rabitq_candidates
                                      : nullptr;

    DistHeapPtr search_result;
    bool brute_force_used = false;
    MCIHybridSearchResult mci_result(params, filter);
    if (params.brute_force_threshold > 0.0F &&
        mci_result.valid_ratio <= params.brute_force_threshold) {
        search_result =
            this->brute_force_search<InnerSearchMode::RANGE_SEARCH>(raw_query,
                                                                    filter,
                                                                    request.limited_size_,
                                                                    request.radius_,
                                                                    &ctx,
                                                                    request.threshold_,
                                                                    nullptr,
                                                                    search_param.time_cost.get());
        brute_force_used = true;
        mci_result.route = "brute_force";
    } else {
        mci_result = this->try_mci_search(request, params, filter, raw_query, search_param, &ctx);
        if (mci_result.route == "mci") {
            search_result = std::move(mci_result.result);
        }
    }
    if (search_result == nullptr) {
        search_result = this->search_one_graph(raw_query,
                                               this->bottom_graph_,
                                               this->basic_flatten_codes_,
                                               search_param,
                                               vt,
                                               &ctx,
                                               rabitq_candidates_ptr);
    }

    if (mci_result.route != "mci" && not brute_force_used) {
        auto reorder_target_range = choose_reorder_target(
            use_reorder_, search_param.enable_reorder, params.rabitq_one_bit_search);
        if (reorder_target_range != ReorderTarget::NONE) {
            this->reorder(
                raw_query,
                reorder_target_range == ReorderTarget::REORDER_FLATTEN ? this->get_reorder_codes()
                                                                       : this->basic_flatten_codes_,
                search_result,
                request.limited_size_,
                nullptr,
                ctx,
                reorder_target_range == ReorderTarget::REORDER_FLATTEN ? rabitq_candidates_ptr
                                                                       : nullptr);
        }
    }

    if (mci_result.route != "mci") {
        filter_deleted_candidates(search_result, this->label_table_, ctx.alloc);
    }
    while (not search_result->Empty() and
           search_result->Top().first > request.radius_ + THRESHOLD_ERROR) {
        search_result->Pop();
    }
    if (request.limited_size_ > 0) {
        while (search_result->Size() > static_cast<uint64_t>(request.limited_size_)) {
            search_result->Pop();
        }
    }

    auto result = this->pack_knn_result_with_extra_info(search_result, ctx.alloc);
    result->Statistics(mci_result.MakeStatistics(*ctx.stats).Dump());
    return result;
}

[[nodiscard]] DatasetPtr
HGraph::search_iterator_with_request(const SearchRequest& request) const {
    CHECK_ARGUMENT(request.query_ != nullptr, "iterator search requires a query");
    CHECK_ARGUMENT(request.query_->GetNumElements() == 1,
                   "iterator-based search only supports single query (NumElements=1)");
    CHECK_ARGUMENT(request.p_iter_ctx_ != nullptr,
                   "p_iter_ctx_ must be non-null when enable_iterator_search_ is true");
    CHECK_ARGUMENT(request.mode_ != SearchMode::RANGE_SEARCH,
                   "iterator search only supports KNN, not range search");
    CHECK_ARGUMENT(request.distance_batch_func_ == nullptr,
                   "iterator search does not support custom query scoring");
    CHECK_ARGUMENT(not request.enable_attribute_filter_,
                   "iterator search does not support attribute filters");
    CHECK_ARGUMENT(request.expected_labels_.empty(),
                   "iterator search does not support reasoning (expected_labels_)");

    // Match the non-iterator path: request.threshold_ is the sole source of
    // distance bounding.  Erase any "threshold" key from the params JSON so
    // that the delegated overload sees only the value we explicitly forward.
    JsonType iterator_params =
        JsonType::Parse(request.params_str_.empty() ? "{}" : request.params_str_, true);
    iterator_params.Erase("threshold");
    if (request.threshold_.has_value()) {
        iterator_params["threshold"].SetDouble(static_cast<double>(request.threshold_.value()));
    }

    return this->KnnSearch(request.query_,
                           request.topk_,
                           iterator_params.Dump(),
                           request.filter_,
                           request.search_allocator_,
                           *request.p_iter_ctx_,
                           request.is_last_search_);
}

DatasetPtr
HGraph::search_d2(const D2Graph& d2,
                  const float* raw,
                  const HGraphSearchParameters& params,
                  int64_t k,
                  QueryContext& ctx) const {
    const auto& stats = *ctx.stats;
    auto candidates = d2.Candidates(raw,
                                    static_cast<int>(params.ef_search),
                                    params.d2_rerank,
                                    static_cast<int>(k),
                                    *bottom_graph_,
                                    ctx.alloc);
    Vector<float> scores(candidates.size(), 0.0F, ctx.alloc);
    if (rabitq_fused_datacell_ && get_reorder_codes() == basic_flatten_codes_) {
        auto* split = rabitq_split_codes_.get();
        CHECK_ARGUMENT(split != nullptr, "D2 requires split codes for fused scoring");
        constexpr uint64_t stride = 8;
        for (uint64_t j = 0; j < stride && j < candidates.size(); ++j) {
            rabitq_fused_datacell_->PrefetchFusedCodes(candidates[j], true);
        }
        auto computer = split->FactoryFusedComputer(raw);
        // Navigation scores are PCA dot products, not valid RaBitQ filter-IP hints.
        rabitq_fused_datacell_->VisitScoringViews(
            candidates.data(),
            candidates.size(),
            true,
            ctx.alloc,
            [&](uint64_t i, const auto& code) {
                if (i + stride < candidates.size()) {
                    rabitq_fused_datacell_->PrefetchFusedCodes(candidates[i + stride], true);
                }
                if (!split->ComputeFusedFull(computer,
                                             code.cluster_id,
                                             code.one_bit_code,
                                             code.supplement_code,
                                             &scores[i],
                                             nullptr,
                                             rabitq_fused_datacell_->UsesLanePacking())) {
                    throw VsagException(ErrorType::INTERNAL_ERROR, "D2 fused scoring failed");
                }
            });
    } else {
        const auto& codes = use_reorder_ ? get_reorder_codes() : basic_flatten_codes_;
        auto computer = codes->FactoryComputer(raw);
        ScopedDistancePhase phase(ctx, final_score_phase(codes, ctx));
        codes->Query(scores.data(), computer, candidates.data(), candidates.size(), &ctx);
    }
    Vector<std::pair<float, InnerIdType>> hits(ctx.alloc);
    hits.reserve(candidates.size());
    for (uint64_t i = 0; i < candidates.size(); ++i) {
        hits.emplace_back(scores[i], candidates[i]);
    }
    std::partial_sort(hits.begin(), hits.begin() + k, hits.end());
    hits.resize(k);
    auto [result, distances, ids] = create_fast_dataset(k, ctx.alloc);
    char* extra = nullptr;
    if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
        extra = static_cast<char*>(ctx.alloc->Allocate(extra_info_size_ * hits.size()));
        result->ExtraInfos(extra)->ExtraInfoSize(static_cast<int64_t>(extra_info_size_));
    }
    for (uint64_t i = 0; i < hits.size(); ++i) {
        if (extra != nullptr) {
            extra_infos_->GetExtraInfoById(hits[i].second, extra + i * extra_info_size_);
        }
        distances[i] = hits[i].first;
        ids[i] = label_table_->GetLabelById(hits[i].second);
    }
    result->NumElements(1);
    result->Dim(k);
    const auto empty_stats = [&]() {
        if (!stats.complete || stats.early_stop_armed || stats.is_timeout || stats.dist_cmp ||
            stats.hops || stats.io_cnt || stats.io_time_ms || stats.reorder_distance_count ||
            stats.reorder_candidate_count || stats.reorder_lower_bound_probe_count ||
            stats.rabitq_filter_count || stats.rabitq_full_count ||
            stats.rabitq_filter_fallback_full_count || stats.rabitq_reorder_hint_full_count ||
            stats.rabitq_reorder_fallback_full_count || stats.query_computer_count ||
            stats.parallel_search_fallback_count || stats.distance_evaluations) {
            return false;
        }
        const auto zero = [](const auto& n) { return n == 0; };
        return std::ranges::all_of(stats.distance_evaluations_by_phase, zero) &&
               std::ranges::all_of(stats.distance_evaluations_by_backend, zero);
    };
    if (empty_stats()) {
        static const auto empty = SearchStatistics{}.Dump();
        result->Statistics(empty);
    } else {
        result->Statistics(stats.Dump());
    }
    return result;
}

void
HGraph::validate_search_request(const SearchRequest& request) const {
    const auto& query = request.query_;
    bool is_range = (request.mode_ == SearchMode::RANGE_SEARCH);
    auto k = request.topk_;
    const bool use_custom_distance = request.distance_batch_func_ != nullptr;

    if (use_custom_distance) {
        CHECK_ARGUMENT(request.distance_batch_size_ > 0,
                       "distance_batch_size must be greater than 0");
        CHECK_ARGUMENT(not is_range, "HGraph custom query distance only supports KNN search");
    }

    if (is_range) {
        // Range search remains single-query only (validate_range_args enforces NumElements==1).
        if (not use_custom_distance) {
            this->validate_range_args(query, request.radius_, request.limited_size_);
        } else {
            CHECK_ARGUMENT(query != nullptr, "query dataset cannot be null");
            CHECK_ARGUMENT(query->GetNumElements() == 1,
                           "HGraph range search only supports a single query");
        }
    } else {
        // KNN search supports multi-query batch: validate_knn_args enforces NumElements==1,
        // so use inline checks that allow NumElements >= 1.
        if (not use_custom_distance) {
            CHECK_ARGUMENT(query != nullptr, "query dataset cannot be null");
            if (data_type_ != DataTypes::DATA_TYPE_SPARSE) {
                CHECK_ARGUMENT(
                    query->GetDim() == dim_,
                    fmt::format(
                        "query.dim({}) must be equal to index.dim({})", query->GetDim(), dim_));
            }
            CHECK_ARGUMENT(get_data(query) != nullptr,
                           "query vector storage must match index data type");
        }
        CHECK_ARGUMENT(k > 0, fmt::format("k({}) must be greater than 0", k));
    }
}

#ifdef VSAG_HGRAPH_TEST_TOPK
thread_local uint64_t hgraph_topk_selections = 0;
#endif

bool
HGraph::finalize_knn_candidates(DistHeapPtr& heap,
                                int64_t k,
                                const std::optional<float>& threshold,
                                Allocator* allocator,
                                DistanceRecordVector& records) {
    if (not threshold.has_value() and try_select_unique_topk(*heap, k, records)) {
#ifdef VSAG_HGRAPH_TEST_TOPK
        ++hgraph_topk_selections;
#endif
        return true;
    }
    records.reserve(heap->Size());
    while (not heap->Empty()) {
        const auto record = heap->Top();
        heap->Pop();
        if (not std::isnan(record.first) and
            (not threshold.has_value() or std::isfinite(record.first))) {
            records.push_back(record);
        }
    }
    for (const auto& record : records) {
        heap->Push(record);
    }
    filter_search_result_by_threshold(heap, threshold, allocator);
    while (heap->Size() > k) {
        heap->Pop();
    }
    return false;
}

[[nodiscard]] DatasetPtr
HGraph::SearchWithRequest(const SearchRequest& request) const {
    ValidateSearchThreshold(request.threshold_);

    if (request.enable_iterator_search_) {
        return this->search_iterator_with_request(request);
    }

    SearchStatistics stats;
    QueryContext ctx{.alloc = this->allocator_, .stats = &stats};
    if (request.search_allocator_ != nullptr) {
        ctx.alloc = request.search_allocator_;
    }

    const auto& query = request.query_;
    bool is_range = (request.mode_ == SearchMode::RANGE_SEARCH);
    auto k = request.topk_;
    const bool use_custom_distance = request.distance_batch_func_ != nullptr;

    validate_search_request(request);
    auto params = HGraphSearchParameters::FromJson(request.params_str_);
    if (request.enable_attribute_filter_) {
        CHECK_ARGUMENT(this->attr_filter_index_ != nullptr,
                       "attribute filtering requires use_attribute_filter at build time");
    }
    const bool external =
        rabitq_fused_datacell_ != nullptr and rabitq_fused_datacell_->HasExternalSupplement();
    const bool conjugate_enhancement = use_conjugate_graph_ and params.use_conjugate_graph_search;
    if (params.d2_rerank != 0) {
        CHECK_ARGUMENT(!external, "d2_rerank does not support external_supplement");
        CHECK_ARGUMENT(!conjugate_enhancement,
                       "d2_rerank requires use_conjugate_graph_search=false when a conjugate graph "
                       "is enabled");
    }
    if (external) {
        const bool vector_knn = not is_range and not use_custom_distance;
        const bool protected_read =
            not params.search_no_lock or this->immutable_.load(std::memory_order_acquire);
        const bool two_stage = params.enable_reorder and (not params.has_rabitq_one_bit_search or
                                                          params.rabitq_one_bit_search);
        const bool valid_budget =
            params.rabitq_rerank_candidates == 0 or params.rabitq_rerank_candidates >= k;
        CHECK_ARGUMENT(vector_knn, "external_supplement requires vector KNN search");
        CHECK_ARGUMENT(protected_read,
                       "mutable external_supplement searches require the index read lock");
        CHECK_ARGUMENT(two_stage, "external_supplement requires filter scanning and reranking");
        CHECK_ARGUMENT(not conjugate_enhancement,
                       "external_supplement requires use_conjugate_graph_search=false when a "
                       "conjugate graph is enabled");
        CHECK_ARGUMENT(valid_budget, "rabitq_rerank_candidates must be at least k");
        params.rabitq_one_bit_search = true;
    }
    const SearchLockScope search_lock_scope(params.search_no_lock);
    ctx.rabitq_error_rate = params.rabitq_error_rate;
    ctx.enable_rabitq_reorder = params.enable_reorder;

    if (params.early_stop) {
        const bool supported_mode = not is_range and not use_custom_distance;
        CHECK_ARGUMENT(supported_mode, "distance early stop requires built-in KNN distance");
        // The rule compares distances by ratio, which needs non-negative distances; inner-product
        // distances of unnormalized vectors can be negative.
        const bool supported_metric =
            metric_ == MetricType::METRIC_TYPE_L2SQR or metric_ == MetricType::METRIC_TYPE_COSINE;
        CHECK_ARGUMENT(supported_metric, "distance early stop requires l2 or cosine");
        CHECK_ARGUMENT(rabitq_fused_datacell_ == nullptr,
                       "distance early stop does not support fused RaBitQ split storage");
    }

    if (use_custom_distance) {
        CHECK_ARGUMENT(params.parallel_search_thread_count == 1,
                       "HGraph custom query distance does not support parallel search");
        CHECK_ARGUMENT(params.brute_force_threshold <= 0.0F,
                       "HGraph custom query distance does not support brute_force_threshold");
    }

    CHECK_ARGUMENT(  // NOLINT
        params.ef_search >= 1,
        fmt::format("ef_search({}) must be at least 1", params.ef_search));

    std::shared_lock<std::shared_mutex> force_remove_rlock;
    std::shared_lock<std::shared_mutex> shared_lock;
    if (!this->immutable_.load(std::memory_order_acquire)) {
        if (this->support_force_remove()) {
            force_remove_rlock = make_search_read_lock(this->force_remove_mutex_);
        }
        shared_lock = this->acquire_global_read_lock();
    }
    apply_gdaq_pruning_default(params, reorder_by_base_, basic_flatten_codes_);
    const auto element_count = GetNumElements();
    if (use_custom_distance && query != nullptr) {
        CHECK_ARGUMENT(query->GetNumElements() == 1,
                       "HGraph custom query distance only supports a single query");
    }
    int64_t query_count = use_custom_distance ? 1 : query->GetNumElements();
    CHECK_ARGUMENT(query_count >= 1,
                   fmt::format("query count({}) must be at least 1", query_count));
    if (is_range) {
        CHECK_ARGUMENT(query_count == 1, "range search only supports single query (NumElements=1)");
    }
    if (query_count > 1) {
        CHECK_ARGUMENT(request.expected_labels_.empty(),
                       "reasoning (expected_labels_) is only supported for single-query search");
        CHECK_ARGUMENT(!this->label_table_->HasActivePaddingLabel(),
                       "batch KNN does not support an index containing external label -1");
    }
    if (element_count == 0) {
        if (!is_range && query_count > 1) {
            CHECK_ARGUMENT(query_count <= std::numeric_limits<int64_t>::max() / k,
                           fmt::format("query_count({}) * k({}) would overflow", query_count, k));
            const auto total_slots = query_count * k;
            auto [result, distances, ids] = create_fast_dataset(total_slots, ctx.alloc);
            std::fill_n(distances, total_slots, std::numeric_limits<float>::infinity());
            std::fill_n(ids, total_slots, -1);
            result->NumElements(query_count);
            result->Dim(k);
            result->Statistics(stats.Dump());
            return result;
        }
        return make_empty_dataset_with_stats();
    }
    k = std::min(k, element_count);

    if (params.d2_rerank != 0) {
        const auto d2 = d2_snapshot();
        const bool supported_request =
            !use_custom_distance && query && query->GetFloat32Vectors() != nullptr && k > 0 && d2 &&
            d2->count == element_count && !is_range && query_count == 1 && !request.filter_ &&
            !request.enable_attribute_filter_ && !request.enable_bitset_filter_ &&
            !request.threshold_ && request.expected_labels_.empty() && params.d2_rerank >= k &&
            params.ef_search > 0 && params.ef_search <= 10000000;
        CHECK_ARGUMENT(supported_request, "unsupported D2 request");
        return search_d2(*d2, query->GetFloat32Vectors(), params, k, ctx);
    }
    if (!is_range && query_count > 1 && k == 0) {
        auto result = create_fast_dataset(0, ctx.alloc);
        std::get<0>(result)->NumElements(query_count);
        std::get<0>(result)->Dim(0);
        std::get<0>(result)->Statistics(stats.Dump());
        return std::get<0>(result);
    }

    // Reuse the single-query computer for expected-label diagnostics and search.
    // Batch requests instead own one pool per row below.
    QueryComputerPool single_query_computer_pool(use_custom_distance ? nullptr : get_data(query),
                                                 &stats);
    if (not use_custom_distance and query_count == 1) {
        ctx.computer_pool = &single_query_computer_pool;
    }

    // Setup reasoning context (KNN only)
    std::shared_ptr<ReasoningContext> reasoning_ctx;
    if (not is_range and not request.expected_labels_.empty()) {
        reasoning_ctx = std::make_shared<ReasoningContext>(this->allocator_);
        reasoning_ctx->SetSearchParams(
            k, "HGraph", use_custom_distance ? false : use_reorder_, request.filter_ != nullptr);

        UnorderedMap<int64_t, InnerIdType> label_to_inner_id(this->allocator_);
        for (const auto& label : request.expected_labels_) {
            auto [success, inner_id] = label_table_->TryGetIdByLabel(label, true);
            if (success) {
                label_to_inner_id[label] = inner_id;
            }
        }

        Vector<int64_t> expected_labels_vec(
            request.expected_labels_.begin(), request.expected_labels_.end(), this->allocator_);
        reasoning_ctx->InitializeExpectedTargets(expected_labels_vec,
                                                 label_to_inner_id);  // [reasoning]

        FlattenInterfacePtr precise_flatten = nullptr;
        ComputerLease computer_lease;
        ComputerInterfacePtr computer = nullptr;
        if (not use_custom_distance) {
            precise_flatten = this->get_precise_codes();
            computer_lease = AcquireQueryComputer(precise_flatten, get_data(query), &ctx);
            computer = computer_lease.computer;
        }
        ScopedDistancePhase phase(ctx, final_score_phase(precise_flatten, ctx));
        for (const auto& pair : label_to_inner_id) {
            float dist = 0.0F;
            const auto inner_id = pair.second;
            if (use_custom_distance) {
                const auto label = this->label_table_->GetLabelById(inner_id);
                request.distance_batch_func_(&label, 1, &dist);
                CHECK_ARGUMENT(std::isfinite(dist), "distance callback must return finite scores");
                stats.AddDistance(SearchStatistics::DistancePhase::APPROXIMATE,
                                  DistanceEvaluationBackend::UNKNOWN);
            } else {
                precise_flatten->Query(&dist, computer, &inner_id, 1, &ctx);
            }
            reasoning_ctx->SetTrueDistance(inner_id, dist);  // [reasoning]
        }
    }

    if (this->entry_point_id_ == INVALID_ENTRY_POINT) {
        if (query_count > 1) {
            // Return batch-shaped empty result preserving documented layout.
            CHECK_ARGUMENT(
                query_count <= std::numeric_limits<int64_t>::max() / std::max(k, (int64_t)1),
                fmt::format("query_count({}) * k({}) would overflow", query_count, k));
            int64_t batch_count = query_count * k;
            auto [empty_ds, empty_dists, empty_ids] = create_fast_dataset(batch_count, ctx.alloc);
            std::fill_n(empty_dists, batch_count, std::numeric_limits<float>::infinity());
            std::fill_n(empty_ids, batch_count, -1);
            empty_ds->NumElements(query_count);
            empty_ds->Dim(k);
            empty_ds->Statistics(stats.Dump());
            return empty_ds;
        }
        return make_empty_dataset_with_stats();
    }

    FilterPtr ft = this->create_search_filter(request.filter_, params.use_extra_info_filter);
    if (rabitq_fused_datacell_ != nullptr and not support_duplicate_ and
        request.filter_ != nullptr and not params.use_extra_info_filter) {
        // Add can publish new labels under the same global read lock as this query.
        // Snapshot before checking identity. Other IDs use synchronized label-table reads:
        // the published watermark can cover holes whose fused records are not initialized yet.
        const auto identity_count = this->PublishedCount();
        bool has_unfinished_codes = false;
        {
            auto codes_lock = make_search_read_lock(this->persistent_codes_mutex_);
            has_unfinished_codes = not this->pending_code_writes_.empty();
        }
        ft = std::make_shared<FusedLabelFilter>(
            request.filter_,
            this->label_table_->GetDeletedIdsFilter(),
            *this->label_table_,
            not has_unfinished_codes and this->label_table_->IsIdentityMapping() ? identity_count
                                                                                 : 0);
    }
    const bool has_bitset_filter =
        request.enable_bitset_filter_ and request.bitset_filter_ != nullptr;
    if (has_bitset_filter) {
        auto combined = std::make_shared<CombinedFilter>();
        combined->AppendFilter(ft);
        combined->AppendFilter(std::make_shared<InnerIdWrapperFilter>(
            std::make_shared<BlackListFilter>(request.bitset_filter_), *this->label_table_));
        ft = combined;
    }

    if (is_range) {
        return this->search_range_with_request(request, params, ft, ctx);
    }

    // ---- KNN search: multi-query batch path (PR #1685) ----

    // Build a shared base search_param; per-query fields (ep) are set inside the loop.
    InnerSearchParam base_search_param;
    base_search_param.is_inner_id_allowed = ft;
    base_search_param.distance_threshold = request.threshold_;
    base_search_param.ef = std::max(params.ef_search, k);
    if (conjugate_enhancement) {
        base_search_param.ef = std::max(base_search_param.ef, static_cast<uint64_t>(LOOK_AT_K));
    }
    base_search_param.topk = static_cast<int64_t>(base_search_param.ef);
    base_search_param.rerank_topk = k;
    base_search_param.rabitq_rerank_candidates = params.rabitq_rerank_candidates;
    base_search_param.min_results = k;
    const float early_stop_alpha = params.DistanceEarlyStopAlpha(base_search_param.ef, k);
    if (params.topk_factor > 1.0F) {
        base_search_param.topk =
            std::min(base_search_param.topk,
                     static_cast<int64_t>(static_cast<float>(k) * params.topk_factor));
    }
    if (conjugate_enhancement) {
        base_search_param.topk = std::max(base_search_param.topk, LOOK_AT_K);
    }
    base_search_param.consider_duplicate = this->support_duplicate_;
    base_search_param.enable_reorder = use_custom_distance ? false : params.enable_reorder;
    base_search_param.enable_rabitq_one_bit_search =
        use_custom_distance ? false : params.rabitq_one_bit_search;
    base_search_param.skip_ratio = params.skip_ratio;
    base_search_param.skip_strategy_type = params.skip_strategy_type;
    base_search_param.distance_batch_func = request.distance_batch_func_;
    base_search_param.distance_batch_size = request.distance_batch_size_;
    if (params.enable_time_record) {
        base_search_param.time_cost = std::make_shared<Timer>();
        base_search_param.time_cost->SetThreshold(params.timeout_ms);
        stats.is_timeout.store(false, std::memory_order_relaxed);
    }
    base_search_param.parallel_search_thread_count = params.parallel_search_thread_count;

    // hops_limit only takes effect when it's greater than ef_search
    apply_hops_limit(base_search_param, params);

    // Preserve MCI's selectivity routing when a usable companion and seed source exist.
    // Explicit scan thresholds still win; unsupported predicates keep fused's scan fallback.
    const bool fused_mci_routing = rabitq_fused_datacell_ != nullptr and ft != nullptr and
                                   not use_custom_distance and not params.use_hybrid_traversal and
                                   this->can_use_mci(request, params, base_search_param) and
                                   ft->ValidRatio() < params.mci_hgraph_valid_ratio_threshold;
    const float scan_threshold = external                           ? 0.0F
                                 : params.has_brute_force_threshold ? params.brute_force_threshold
                                 : rabitq_fused_datacell_ != nullptr and not fused_mci_routing
                                     ? 0.02F
                                     : 0.0F;
    // A full explicit scan needs no preparation. Other ordinary scans retain exact
    // selectivity routing while bounding their ID scratch independently of index size.
    const bool stream_explicit_scan = rabitq_fused_datacell_ == nullptr and scan_threshold == 1.0F;
    const uint64_t max_prepared_ids = rabitq_fused_datacell_ == nullptr
                                          ? ORDINARY_SCAN_ID_LIMIT
                                          : std::numeric_limits<uint64_t>::max();
    Vector<InnerIdType> attribute_ids(ctx.alloc);
    FilterPtr remaining_filter = ft;
    bool have_attribute_ids = false;
    if (request.enable_attribute_filter_ and this->attr_filter_index_ != nullptr) {
        ExprPtr expression = request.expression_;
        if (expression == nullptr) {
            auto& schema = this->attr_filter_index_->field_type_map_;
            expression = AstParse(request.attribute_filter_str_, &schema);
        }
        auto executor =
            Executor::MakeInstance(this->allocator_, expression, this->attr_filter_index_);
        executor->Init();
        if (rabitq_fused_datacell_ != nullptr or params.brute_force_threshold > 0.0F) {
            executor->Clear();
            FilterPtr attribute_filter(executor, executor->Run());
            if (not stream_explicit_scan and executor->only_bitset_ and scan_threshold > 0.0F and
                not use_custom_distance) {
                const auto count = this->PublishedCount();
                const auto max_ids = std::min(
                    static_cast<uint64_t>(std::ceil(static_cast<double>(count) * scan_threshold)),
                    max_prepared_ids);
                if (const auto* bits = dynamic_cast<const FastBitset*>(executor->bitset_)) {
                    have_attribute_ids = bits->TryGetSetBits(count, max_ids, attribute_ids);
                } else if (const auto* sparse =
                               dynamic_cast<const SparseBitset*>(executor->bitset_)) {
                    have_attribute_ids = sparse->TryGetSetBits(count, max_ids, attribute_ids);
                }
            }
            auto combined = std::make_shared<CombinedFilter>();
            combined->AppendFilter(attribute_filter);
            combined->AppendFilter(ft);
            ft = combined;
            base_search_param.is_inner_id_allowed = ft;
        } else {
            base_search_param.executors.emplace_back(executor);
        }
    }

    std::shared_ptr<PreparedSearchFilter> prepared_filter;
    if (not stream_explicit_scan and ft != nullptr and not use_custom_distance and
        (rabitq_fused_datacell_ != nullptr or scan_threshold > 0.0F) and
        (not fused_mci_routing or scan_threshold > 0.0F)) {
        // PublishedCount is a high watermark: lower reserved slots can still lack labels.
        // Snapshot holes under the code lock, then release it before invoking user predicates.
        const auto prepared_count = this->PublishedCount();
        Vector<InnerIdType> unfinished_ids(ctx.alloc);
        {
            auto codes_lock = make_search_read_lock(this->persistent_codes_mutex_);
            unfinished_ids.reserve(this->pending_code_writes_.size());
            for (const auto& entry : this->pending_code_writes_) {
                unfinished_ids.push_back(entry.first);
            }
        }
        std::sort(unfinished_ids.begin(), unfinished_ids.end());
        prepared_filter =
            std::make_shared<PreparedSearchFilter>(ft,
                                                   prepared_count,
                                                   scan_threshold,
                                                   ctx.alloc,
                                                   max_prepared_ids,
                                                   have_attribute_ids ? &attribute_ids : nullptr,
                                                   remaining_filter,
                                                   base_search_param.time_cost.get(),
                                                   &unfinished_ids);
        ft = prepared_filter;
        base_search_param.is_inner_id_allowed = ft;
    }
    const bool prepared_scan =
        prepared_filter != nullptr and prepared_filter->ShouldScan(scan_threshold);

    // This strategy changes only ordinary bottom-layer KNN expansion.
    // Explicit scans, MCI and the fused/parallel searchers keep their own routing.
    // Duplicate groups need the ordinary traversal to check all labels of each representative.
    if (params.use_pathseer and not support_duplicate_ and not use_custom_distance and
        not params.use_hybrid_traversal and rabitq_fused_datacell_ == nullptr and
        params.parallel_search_thread_count == 1 and
        (request.filter_ != nullptr or has_bitset_filter or request.enable_attribute_filter_)) {
        base_search_param.use_pathseer = true;
        // ValidRatio() can be a hint. Only a supplied ID list gives a safe cardinality
        // bound, and composed predicates can invalidate the source count.
        if (ft != nullptr and base_search_param.executors.empty()) {
            const int64_t* ids = nullptr;
            int64_t count = -1;
            ft->GetValidIds(&ids, count);
            // The default GetValidIds leaves -1 untouched. An explicitly empty
            // list can have a null data pointer.
            if (count == 0 or (ids != nullptr and count > 0)) {
                base_search_param.pathseer_valid_count = static_cast<uint64_t>(count);
            }
        }
    }

    // Single-query preserves the original "dim = actual result count" contract; multi-query
    // uses a fixed query_count x k rectangular layout. Guard the multiplication against overflow.
    int64_t total_result_count = 0;
    if (query_count > 1) {
        CHECK_ARGUMENT(
            query_count <= std::numeric_limits<int64_t>::max() / k,
            fmt::format("query_count({}) * k({}) would overflow int64_t", query_count, k));
        total_result_count = query_count * k;
    }
    // Validate that byte-level allocations do not overflow size_t.
    if (total_result_count > 0) {
        constexpr auto k_id_size = sizeof(int64_t);
        constexpr auto k_dist_size = sizeof(float);
        CHECK_ARGUMENT(total_result_count <= std::numeric_limits<size_t>::max() / k_id_size,
                       fmt::format("total_result_count({}) * sizeof(int64_t) would overflow size_t",
                                   total_result_count));
        CHECK_ARGUMENT(total_result_count <= std::numeric_limits<size_t>::max() / k_dist_size,
                       fmt::format("total_result_count({}) * sizeof(float) would overflow size_t",
                                   total_result_count));
        if (extra_info_size_ > 0) {
            constexpr auto k_extra_size = sizeof(char);
            CHECK_ARGUMENT(
                total_result_count <= std::numeric_limits<size_t>::max() /
                                          (static_cast<int64_t>(extra_info_size_) * k_extra_size),
                fmt::format("total_result_count({}) * extra_info_size({}) would overflow size_t",
                            total_result_count,
                            extra_info_size_));
        }
    }
    auto [dataset_results, dists, ids] = create_fast_dataset(total_result_count, ctx.alloc);
    char* extra_infos = nullptr;
    if (query_count > 1 && extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
        extra_infos = static_cast<char*>(ctx.alloc->Allocate(
            static_cast<size_t>(extra_info_size_) * static_cast<size_t>(total_result_count)));
        std::memset(extra_infos,
                    0,
                    static_cast<size_t>(static_cast<size_t>(extra_info_size_) *
                                        static_cast<size_t>(total_result_count)));
        dataset_results->ExtraInfos(extra_infos);
        dataset_results->ExtraInfoSize(static_cast<int64_t>(extra_info_size_));
    }

    // Pre-fill sentinels: ids = -1 (authoritative signal for "no result") and
    // dists = +infinity (unambiguous for inner-product / cosine metrics that may produce
    // negative distances). Callers MUST detect padding via ids[i] == -1 rather than by
    // distance comparison.
    std::fill_n(dists, total_result_count, std::numeric_limits<float>::infinity());
    std::fill_n(ids, total_result_count, -1);

    // Empty vector construction does not allocate; resize only for reasoning
    // (single-query requests). Batch queries retain zero capacity.
    Vector<InnerIdType> reasoning_result_inner_ids(this->allocator_);

    HGraphVisitedListGuard vt_guard{this->pool_, nullptr};
    auto& vt = vt_guard.visited_list;

    // Hoist per-query search_param and rabitq candidate buffer out of the loop:
    // the searcher only mutates `duplicate_id` (declared `mutable` on the const
    // InnerSearchParam&) and callers only tweak `ep` per query, so a single instance
    // reused across queries avoids copying the base_search_param (including its
    // `executors` vector) on every iteration.
    InnerSearchParam search_param = base_search_param;
    RaBitQSearchCandidateBuffers rabitq_candidates(ctx.alloc);
    auto* rabitq_candidates_ptr = search_param.enable_rabitq_one_bit_search and use_reorder_ and
                                          search_param.enable_reorder and reorder_by_base_
                                      ? &rabitq_candidates
                                      : nullptr;

    InnerSearchParam ep_search_param;
    ep_search_param.ep = this->entry_point_id_;
    ep_search_param.topk = 1;
    ep_search_param.ef = 1;
    ep_search_param.is_inner_id_allowed = nullptr;
    ep_search_param.enable_rabitq_one_bit_search =
        use_custom_distance ? false : params.rabitq_one_bit_search;
    ep_search_param.distance_batch_func = request.distance_batch_func_;
    ep_search_param.distance_batch_size = request.distance_batch_size_;

    uint64_t batch_hgraph_queries = 0;
    uint64_t batch_pathseer_queries = 0;
    uint64_t batch_timeout_queries = 0;
    uint64_t batch_mci_queries = 0;
    uint64_t batch_brute_force_queries = 0;
    uint64_t batch_hybrid_queries = 0;
    uint64_t batch_seed_count = 0;
    bool batch_precise_float_csr = false;
    MCIHybridSearchResult batch_mci_result(params, ft);
    // The dynamic neighbor traversal is seeded from the predicate's own valid set: a
    // single coarse-search entry cannot reach a highly selective valid region because
    // the predicate removes almost its entire neighbourhood. collect_hybrid_seeds applies
    // the same budget formula and samplers as the two-route MCI seeding, so a comparison
    // between the two routes is not confounded by the seed strategy. Setting both
    // mci_seed_ratio and mci_seed_coverage to 0 disables seeding, leaving the
    // coarse-search entry point. The whole batch shares one filter, so this runs once.
    Vector<InnerIdType> hybrid_seed_ids(this->allocator_);
    bool hybrid_has_seed_list = false;
    bool hybrid_seeds_exhaustive = false;
    uint64_t hybrid_seed_budget = 0;
    // One snapshot of the index size for the whole batch. The seed budget, the non-empty
    // guard and the companion availability check all read it, so a concurrent Add cannot
    // leave them disagreeing about which count the companion was published for. A stale
    // snapshot is still safe -- the searcher re-checks the companion against the flatten
    // count -- it just cannot make the three reads diverge.
    const uint64_t hybrid_total_count = params.use_hybrid_traversal ? this->total_count_.load() : 0;
    if (hybrid_total_count > 0) {
        hybrid_seed_ids = this->collect_hybrid_seeds(request,
                                                     ft,
                                                     params,
                                                     hybrid_total_count,
                                                     &hybrid_seed_budget,
                                                     &hybrid_seeds_exhaustive,
                                                     this->allocator_);
        hybrid_has_seed_list = not hybrid_seed_ids.empty();
        // batch_seed_count is accumulated from the per-query counters below, so it
        // reports the seeds the traversal used rather than the collected list size.
    }
    for (int64_t q_idx = 0; q_idx < query_count; ++q_idx) {
        const auto* raw_query = use_custom_distance ? nullptr : get_data(query, q_idx);
        QueryComputerPool query_computer_pool(raw_query, &stats);
        ctx.computer_pool = use_custom_distance ? nullptr
                            : query_count == 1  ? &single_query_computer_pool
                                                : &query_computer_pool;

        // Reset per-query mutable state before each query.
        search_param.duplicate_id = -1;
        search_param.ep = this->entry_point_id_;
        search_param.rabitq_fused_computer = nullptr;
        ctx.distance_phase = DistanceEvaluationPhase::APPROXIMATE;
        if (search_param.time_cost != nullptr) {
            // Shared preparation is charged to the first query. Subsequent batch rows each
            // start a new budget; routing must not erase time already spent preparing filters.
            if (q_idx > 0 or prepared_filter == nullptr) {
                search_param.time_cost->Reset();
            }
            if (prepared_filter != nullptr and search_param.time_cost->CheckOvertime()) {
                stats.is_timeout.store(true, std::memory_order_relaxed);
                if (query_count == 1) {
                    auto timed_stats = batch_mci_result.MakeStatistics(stats);
                    timed_stats["mci_hybrid_route"].SetString("timeout");
                    auto empty = DatasetImpl::MakeEmptyDataset();
                    empty->Statistics(timed_stats.Dump());
                    if (reasoning_ctx) {
                        reasoning_ctx->SetTermination(ReasoningTermination::kTimeout);
                        reasoning_ctx->DiagnoseExpectedTargets();
                        empty->Reasoning(reasoning_ctx->GenerateReport());
                    }
                    return empty;
                }
                ++batch_timeout_queries;
                continue;
            }
        }
        // MCI collects its own filter-derived seeds and never reads the HGraph entry point.
        // Try it first with either lock policy; an unavailable route still uses HGraph navigation.
        MCIHybridSearchResult mci_result(params, ft);
        bool mci_tried = false;
        const bool hint_scan = not external and prepared_filter == nullptr and
                               params.brute_force_threshold > 0.0F and
                               mci_result.valid_ratio <= params.brute_force_threshold;
        if (not params.use_hybrid_traversal and not use_custom_distance and not prepared_scan and
            not hint_scan) {
            mci_tried = true;
            mci_result = this->try_mci_search(request, params, ft, raw_query, search_param, &ctx);
        }
        // Per-query entry point search through hierarchical graphs.
        if (mci_result.route != "mci" and not prepared_scan) {
            if (vt == nullptr) {
                vt = this->pool_->TakeOne();
            }
            ctx.distance_phase = DistanceEvaluationPhase::ROUTING;
            ep_search_param.ep = this->entry_point_id_;
            rabitq_candidates.Reset();

            auto* split_codes = rabitq_split_codes_.get();
            if (not use_custom_distance and rabitq_fused_datacell_ != nullptr and
                split_codes != nullptr) {
                search_param.rabitq_fused_computer = split_codes->FactoryFusedComputer(raw_query);
                for (auto i = static_cast<int64_t>(this->route_graphs_.size() - 1); i >= 0; --i) {
                    ep_search_param.ep =
                        rabitq_fused_searcher_->Route(this->route_graphs_[i],
                                                      rabitq_fused_datacell_,
                                                      basic_flatten_codes_,
                                                      search_param.rabitq_fused_computer,
                                                      ep_search_param.ep,
                                                      ep_search_param.enable_rabitq_one_bit_search);
                }
            } else {
                for (auto i = static_cast<int64_t>(this->route_graphs_.size() - 1); i >= 0; --i) {
                    auto result = this->search_one_graph(raw_query,
                                                         this->route_graphs_[i],
                                                         this->basic_flatten_codes_,
                                                         ep_search_param,
                                                         vt,
                                                         &ctx);
                    if (not result->Empty()) {
                        ep_search_param.ep = result->Top().second;
                    }
                }
            }
            search_param.ep = ep_search_param.ep;
            ctx.distance_phase = DistanceEvaluationPhase::APPROXIMATE;
            if (search_param.time_cost != nullptr and prepared_filter == nullptr) {
                search_param.time_cost->Reset();
            }
        }

        // The reasoning trace explains the bottom-graph search only. The route graphs above it
        // descend greedily with ef = 1, so recording there would mark expected labels as visited
        // or evicted although the bottom graph never treats them as candidates.
        if (reasoning_ctx != nullptr) {
            ctx.reasoning_ctx = reasoning_ctx.get();  // [reasoning]
        }

        bool fused_search_finalized = false;
        DistHeapPtr search_result;
        bool brute_force_used = false;
        // Dynamic neighbor traversal: a single traversal that walks the sparse
        // Hgraph neighbours and the MCI clique members together. It reuses the
        // entry point the route graphs produced for the bottom graph, and needs an
        // MCI companion that is published for the current total count.
        // The entry-point validity is guarded by the hybrid_available runtime
        // check below. We do not assert(ep != INVALID_ENTRY_POINT) here because
        // force_remove() (which takes an exclusive lock in hgraph_modify.cpp)
        // can concurrently reset
        // entry_point_id_, and the non-hybrid bottom-graph search path must not
        // abort in debug/CI builds when that race fires.
        const bool hybrid_available =
            params.use_hybrid_traversal and not use_custom_distance and
            search_param.executors.empty() and search_param.ep != INVALID_ENTRY_POINT and
            this->mci_parameters_.enabled and this->mci_cliques_ != nullptr and
            this->mci_cliques_->HasCliqueIndex(hybrid_total_count);
        if (not use_custom_distance) {
            if (not external and
                (prepared_scan or
                 (prepared_filter == nullptr and params.brute_force_threshold > 0.0F and
                  mci_result.valid_ratio <= params.brute_force_threshold))) {
                search_result = this->brute_force_search<InnerSearchMode::KNN_SEARCH>(
                    raw_query,
                    ft,
                    k,
                    0.0F,
                    &ctx,
                    request.threshold_,
                    prepared_scan ? prepared_filter->ValidIds() : nullptr,
                    search_param.time_cost.get());
                brute_force_used = true;
                mci_result.route = "brute_force";
            } else if (hybrid_available) {
                HybridTraversalParam hybrid_param;
                hybrid_param.ef = search_param.ef;
                // The result heap keeps ef candidates, not k: the reorder stage can only
                // rescore the candidates it is handed, so a k-deep heap lets coarse
                // quantization errors through unrecoverably. The outer layer trims to k
                // after reorder, exactly like the plain bottom-graph search does.
                hybrid_param.topk = static_cast<int64_t>(search_param.ef);
                hybrid_param.entry_id = search_param.ep;
                // Seeded from the predicate's valid set when the filter can enumerate it;
                // otherwise the traversal falls back to the coarse-search entry point.
                hybrid_param.seed_inner_ids = hybrid_has_seed_list ? &hybrid_seed_ids : nullptr;
                // collect_hybrid_seeds already applied the whole budget, so the traversal
                // must use the list as-is; a non-zero seed_count here would sample it a
                // second time and silently shrink the budget.
                hybrid_param.seed_count = 0;
                // The seed list already covers every valid point, so every valid distance is
                // known and the expansion cannot add anything: answer from the seeds directly.
                hybrid_param.seeds_are_exhaustive = hybrid_seeds_exhaustive;
                hybrid_param.hops_limit = params.hops_limit;
                hybrid_param.vob = params.hybrid_vob;
                hybrid_param.filter_cost_ratio = params.hybrid_filter_cost_ratio;
                mci_result.result = this->hybrid_mci_searcher_->Search(this->bottom_graph_,
                                                                       this->mci_cliques_,
                                                                       this->basic_flatten_codes_,
                                                                       raw_query,
                                                                       ft,
                                                                       hybrid_param,
                                                                       &ctx,
                                                                       &mci_result.hybrid_stats);
                mci_result.route = "hybrid";
                mci_result.hybrid_seed_budget = hybrid_seed_budget;
                search_result = std::move(mci_result.result);
            } else {
                if (not mci_tried) {
                    mci_result =
                        this->try_mci_search(request, params, ft, raw_query, search_param, &ctx);
                }
                if (mci_result.route == "mci") {
                    search_result = std::move(mci_result.result);
                } else {
                    if (params.early_stop and early_stop_alpha == 0.0F) {
                        std::call_once(this->early_stop_skip_warned_, [&]() {
                            logger::warn(fmt::format(
                                "hgraph: early_stop is skipped while the search width (ef_search, "
                                "at least k) is at most {} * k (first seen: ef_search {}, k {}); "
                                "logged once per index",
                                HGraphSearchParameters::DISTANCE_EARLY_STOP_MIN_EF_TO_K,
                                params.ef_search,
                                k));
                        });
                    }
                    if (search_param.use_pathseer) {
                        mci_result.route = "pathseer";
                    }
                    // Only the bottom-graph traversal runs the distance early stop.
                    ctx.distance_early_stop_alpha = early_stop_alpha;
                    search_result = this->search_one_graph(raw_query,
                                                           this->bottom_graph_,
                                                           this->basic_flatten_codes_,
                                                           search_param,
                                                           vt,
                                                           &ctx,
                                                           rabitq_candidates_ptr,
                                                           &fused_search_finalized);
                    ctx.distance_early_stop_alpha = 0.0F;
                }
            }
        } else {
            search_result = this->search_one_graph(raw_query,
                                                   this->bottom_graph_,
                                                   this->basic_flatten_codes_,
                                                   search_param,
                                                   vt,
                                                   &ctx,
                                                   rabitq_candidates_ptr,
                                                   &fused_search_finalized);
        }

        const bool fused_search_already_reranked =
            fused_search_finalized and
            (not use_reorder_ or not search_param.enable_reorder or reorder_by_base_);

        if (not fused_search_already_reranked && mci_result.route != "mci" && !brute_force_used) {
            auto reorder_target_swr = choose_reorder_target(
                use_reorder_, search_param.enable_reorder, params.rabitq_one_bit_search);
            if (reorder_target_swr != ReorderTarget::NONE) {
                auto reorder_limit = k;
                if (conjugate_enhancement) {
                    reorder_limit = std::max(reorder_limit, LOOK_AT_K);
                }
                this->reorder(raw_query,
                              reorder_target_swr == ReorderTarget::REORDER_FLATTEN
                                  ? this->get_reorder_codes()
                                  : this->basic_flatten_codes_,
                              search_result,
                              reorder_limit,
                              nullptr,
                              ctx,
                              reorder_target_swr == ReorderTarget::REORDER_FLATTEN
                                  ? rabitq_candidates_ptr
                                  : nullptr,
                              request.threshold_);
            }
        }

        if (conjugate_enhancement and not search_result->Empty()) {
            std::priority_queue<std::pair<float, LabelType>> label_results;
            auto label_lock = make_search_read_lock(this->label_lookup_mutex_);
            while (not search_result->Empty()) {
                const auto record = search_result->Top();
                search_result->Pop();
                label_results.emplace(record.first,
                                      this->label_table_->GetLabelById(record.second));
            }

            const auto flatten = use_custom_distance ? nullptr : this->get_precise_codes();
            ComputerLease computer_lease;
            ComputerInterfacePtr computer = nullptr;
            if (not use_custom_distance) {
                computer_lease = AcquireQueryComputer(flatten, raw_query, &ctx);
                computer = computer_lease.computer;
            }
            Filter* attribute_filter = nullptr;
            if (not search_param.executors.empty() and search_param.executors[0] != nullptr) {
                search_param.executors[0]->Clear();
                attribute_filter = search_param.executors[0]->Run();
            }
            const auto is_allowed = [&](InnerIdType inner_id) {
                return (ft == nullptr or ft->CheckValid(inner_id)) and
                       (attribute_filter == nullptr or attribute_filter->CheckValid(inner_id));
            };
            ScopedDistancePhase phase(ctx, final_score_phase(flatten, ctx));
            const auto distance_of_label = [&](int64_t label) {
                const auto [found, inner_id] = this->label_table_->TryGetIdByLabel(label, true);
                if (not found or not is_allowed(inner_id)) {
                    return std::numeric_limits<float>::max();
                }
                float distance = std::numeric_limits<float>::max();
                if (use_custom_distance) {
                    request.distance_batch_func_(&label, 1, &distance);
                } else {
                    flatten->Query(&distance, computer, &inner_id, 1, &ctx);
                }
                if (request.threshold_.has_value() and distance > request.threshold_.value()) {
                    return std::numeric_limits<float>::max();
                }
                return distance;
            };
            {
                auto graph_lock = make_search_read_lock(this->conjugate_graph_mutex_);
                (void)this->conjugate_graph_->EnhanceResult(label_results, distance_of_label);
            }
            while (not label_results.empty()) {
                const auto record = label_results.top();
                label_results.pop();
                const auto [found, inner_id] =
                    this->label_table_->TryGetIdByLabel(record.second, true);
                if (found and is_allowed(inner_id)) {
                    search_result->Push(record.first, inner_id);
                }
            }
        }

        // A fallback may accept a slot before MARK_REMOVE and another incarnation after Add.
        // MCI pins its deletion state during traversal; fallback results need this recheck.
        if (mci_result.route != "mci") {
            filter_deleted_candidates(search_result, this->label_table_, ctx.alloc);
        }
        DistanceRecordVector finite_records(ctx.alloc);
        const bool selected = finalize_knn_candidates(
            search_result, k, request.threshold_, ctx.alloc, finite_records);

        // Single-query preserves the original contract: an empty result returns an empty dataset.
        if (query_count == 1 && search_result->Empty()) {
            auto dataset_result = DatasetImpl::MakeEmptyDataset();
            dataset_result->Statistics(mci_result.MakeStatistics(stats).Dump());
            if (reasoning_ctx) {
                reasoning_ctx->DiagnoseExpectedTargets();
                dataset_result->Reasoning(reasoning_ctx->GenerateReport());
            }
            return dataset_result;
        }

        if (query_count > 1) {
            // Each route contributes exactly its own seed counter: the MCI route fills
            // mci_result.seed_count, the traversal fills hybrid_stats.seeded_entries.
            if (mci_result.route == "mci") {
                ++batch_mci_queries;
                batch_seed_count += mci_result.seed_count;
            } else if (mci_result.route == "hybrid") {
                ++batch_hybrid_queries;
                batch_seed_count += mci_result.hybrid_stats.seeded_entries;
            } else if (mci_result.route == "brute_force") {
                ++batch_brute_force_queries;
            } else if (mci_result.route == "pathseer") {
                ++batch_pathseer_queries;
            } else {
                ++batch_hgraph_queries;
            }
            batch_precise_float_csr = batch_precise_float_csr or mci_result.used_precise_float_csr;
        }

        // UpdateId may publish a new label after the initial padding check.
        // Revalidate while excluding label writers, and retain that lock until
        // this row's IDs have been copied. Already packed rows are value copies.
        // Do not hold this lock during search/filter callbacks: those paths may
        // acquire label_lookup_mutex_ themselves.
        std::shared_lock<std::shared_mutex> result_label_lock;
        if (query_count > 1) {
            result_label_lock = make_search_read_lock(this->label_lookup_mutex_);
            CHECK_ARGUMENT(not this->label_table_->HasActivePaddingLabel(),
                           "batch KNN does not support an index containing external label -1");
        }
        const auto count = selected ? k : static_cast<int64_t>(search_result->Size());
        if (reasoning_ctx) {
            reasoning_result_inner_ids.resize(static_cast<size_t>(count));
        }

        if (query_count == 1) {
            // Single-query path may shrink the dataset to the actual neighbor count.
            if (dataset_results->GetDim() != count) {
                auto [single_results, single_dists, single_ids] =
                    create_fast_dataset(count, ctx.alloc);
                dataset_results = single_results;
                dists = single_dists;
                ids = single_ids;
            }
            if (extra_info_size_ > 0 && this->extra_infos_ != nullptr && count > 0) {
                extra_infos = static_cast<char*>(ctx.alloc->Allocate(
                    static_cast<size_t>(extra_info_size_) * static_cast<size_t>(count)));
                dataset_results->ExtraInfos(extra_infos);
                dataset_results->ExtraInfoSize(static_cast<int64_t>(extra_info_size_));
            }
        }
        int64_t offset = q_idx * k;
        for (int64_t j = count - 1; j >= 0; --j) {
            const auto& top = selected ? finite_records[j] : search_result->Top();
            dists[offset + j] = top.first;
            ids[offset + j] = this->label_table_->GetLabelById(top.second);
            if (reasoning_ctx) {
                reasoning_result_inner_ids[static_cast<size_t>(j)] = top.second;
            }
            if (extra_infos != nullptr) {
                this->extra_infos_->GetExtraInfoById(top.second,
                                                     extra_infos + extra_info_size_ * (offset + j));
            }
            if (not selected) {
                search_result->Pop();
            }
        }
        if (query_count == 1) {
            dataset_results->Statistics(mci_result.MakeStatistics(stats).Dump());
        }
    }

    dataset_results->NumElements(query_count);
    if (query_count > 1) {
        dataset_results->Dim(k);
    }
    if (query_count > 1) {
        auto batch_stats = batch_mci_result.MakeStatistics(stats);
        batch_stats["mci_hybrid_route"].SetString(
            batch_timeout_queries == static_cast<uint64_t>(query_count)       ? "timeout"
            : batch_mci_queries == static_cast<uint64_t>(query_count)         ? "mci"
            : batch_brute_force_queries == static_cast<uint64_t>(query_count) ? "brute_force"
            : batch_hybrid_queries == static_cast<uint64_t>(query_count)      ? "hybrid"
            : batch_pathseer_queries == static_cast<uint64_t>(query_count)    ? "pathseer"
            : batch_hgraph_queries == static_cast<uint64_t>(query_count)      ? "hgraph"
                                                                              : "mixed");
        batch_stats["mci_seed_count"].SetUint64(batch_seed_count);
        batch_stats["mci_raw_float_csr"].SetBool(batch_precise_float_csr);
        batch_stats["batch_routes"]["hgraph"].SetUint64(batch_hgraph_queries);
        if (batch_pathseer_queries > 0) {
            batch_stats["batch_routes"]["pathseer"].SetUint64(batch_pathseer_queries);
        }
        batch_stats["batch_routes"]["mci"].SetUint64(batch_mci_queries);
        batch_stats["batch_routes"]["brute_force"].SetUint64(batch_brute_force_queries);
        batch_stats["batch_routes"]["hybrid"].SetUint64(batch_hybrid_queries);
        if (batch_timeout_queries > 0) {
            batch_stats["batch_routes"]["timeout"].SetUint64(batch_timeout_queries);
        }
        dataset_results->Statistics(batch_stats.Dump());
    }

    // Generate reasoning report if reasoning context was created.
    if (reasoning_ctx) {
        reasoning_ctx->MarkResult(reasoning_result_inner_ids);
        reasoning_ctx->DiagnoseExpectedTargets();
        dataset_results->Reasoning(reasoning_ctx->GenerateReport());
    }

    return std::move(dataset_results);
}

}  // namespace vsag
