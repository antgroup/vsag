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
#include <cstring>

#include "attr/argparse.h"
#include "dataset_impl.h"
#include "hgraph.h"
#include "hgraph_storage_state.h"  // IWYU pragma: keep
#include "impl/bitset/sparse_bitset.h"
#include "impl/filter/filter_headers.h"
#include "impl/filter/iterator_filter.h"
#include "impl/heap/standard_heap.h"
#include "impl/reasoning/search_reasoning.h"
#include "impl/searcher/searcher_utils.h"
#include "utils/search_lock.h"
#include "utils/util_functions.h"

namespace vsag {
namespace {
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

}  // namespace

static DatasetPtr
make_empty_dataset_with_stats() {
    SearchStatistics stats;
    auto dataset_result = DatasetImpl::MakeEmptyDataset();
    dataset_result->Statistics(stats.Dump());
    return dataset_result;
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
    req.enable_filter_ = filter != nullptr;
    req.filter_ = filter;
    req.params_str_ = parameters;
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
    const SearchLockScope search_lock_scope(params.search_no_lock);
    ctx.rabitq_error_rate = params.rabitq_error_rate;
    CHECK_ARGUMENT(  // NOLINT
        params.ef_search >= 1,
        fmt::format("ef_search({}) must be at least 1", params.ef_search));

    if (this->storage_state_->IsInitialAddHidden()) {
        return make_empty_dataset_with_stats();
    }
    std::shared_lock<std::shared_mutex> force_remove_rlock;
    std::shared_lock<std::shared_mutex> shared_lock;
    if (!this->immutable_.load(std::memory_order_acquire)) {
        if (this->support_force_remove()) {
            force_remove_rlock = make_search_read_lock(this->force_remove_mutex_);
        }
        if (not SearchLockScope::IsNoLock()) {
            shared_lock = this->storage_state_->AcquireReadLock(this->global_mutex_);
        }
    }
    // Pair with the initial-build writer barrier: a query that missed the early check
    // must not read an entry point or route vector while they are being constructed.
    if (this->storage_state_->IsInitialAddHidden()) {
        return make_empty_dataset_with_stats();
    }
    k = std::min(k, GetNumElements());

    FilterPtr ft = this->create_search_filter(filter, params.use_extra_info_filter);

    if (iter_ctx == nullptr) {
        auto cur_count = this->total_count_.load();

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
    auto search_result = DistanceHeap::MakeInstanceBySize<true, false>(ctx.alloc, k);
    const auto* query_data = get_data(query);
    // Note: brute_force_threshold is intentionally not applied here. The
    // iterator KnnSearch API pages results across multiple calls via
    // iter_filter_ctx; a single brute-force sweep would either need to drive
    // that pagination state itself or be wasted on subsequent calls. The
    // non-iterator KnnSearch overload (which delegates to SearchWithRequest)
    // still benefits from the brute-force fallback.
    const bool use_split_filter =
        use_resident_split_filter(this->basic_flatten_codes_, params.rabitq_one_bit_search);
    if (is_last_filter) {
        if (const auto* pending_duplicates = iter_filter_ctx->GetPendingDuplicates();
            pending_duplicates != nullptr) {
            for (const auto& [pending_id, pending_dist] : *pending_duplicates) {
                if (iter_filter_ctx->CheckPoint(pending_id)) {
                    search_result->Push(pending_dist, pending_id);
                }
            }
        }
        while (!iter_filter_ctx->Empty()) {
            uint32_t cur_inner_id = iter_filter_ctx->GetTopID();
            float cur_dist = iter_filter_ctx->GetTopDist();
            if (not iter_filter_ctx->IsPendingDuplicate(cur_inner_id)) {
                search_result->Push(cur_dist, cur_inner_id);
            }
            iter_filter_ctx->PopDiscard();
        }
        if (use_split_filter and params.enable_reorder and not search_result->Empty()) {
            // Discards can carry first-stage distances. Retain every refined candidate so the
            // common page-trimming loop can return the rest to the iterator.
            this->reorder(query_data, this->basic_flatten_codes_, search_result, -1, nullptr, ctx);
        }
    } else {
        InnerSearchParam search_param;
        search_param.ep = this->entry_point_id_;
        search_param.topk = 1;
        search_param.ef = 1;
        search_param.is_inner_id_allowed = nullptr;
        if (search_param.ep == INVALID_ENTRY_POINT) {
            return make_empty_dataset_with_stats();
        }
        if (iter_filter_ctx->IsFirstUsed()) {
            search_param.enable_rabitq_one_bit_search = use_split_filter;
            for (auto i = static_cast<int64_t>(this->route_graphs_.size() - 1); i >= 0; --i) {
                auto result = this->search_one_graph(query_data,
                                                     this->route_graphs_[i],
                                                     this->basic_flatten_codes_,
                                                     search_param,
                                                     (VisitedListPtr) nullptr,
                                                     &ctx);
                search_param.ep = result->Top().second;
            }
        }

        search_param.ef = std::max(params.ef_search, k);
        search_param.is_inner_id_allowed = ft;
        search_param.topk = static_cast<int64_t>(search_param.ef);
        search_param.min_results = k;
        search_param.parallel_search_thread_count = params.parallel_search_thread_count;
        search_param.enable_reorder = params.enable_reorder;
        search_param.consider_duplicate = this->support_duplicate_;
        search_param.max_duplicates_per_group = params.max_duplicates_per_group;
        search_param.enable_rabitq_one_bit_search = params.rabitq_one_bit_search;
        search_param.skip_ratio = params.skip_ratio;
        search_param.skip_strategy_type = params.skip_strategy_type;

        DistanceRecordVector rabitq_lower_bound_candidates(ctx.alloc);
        auto* rabitq_lower_bound_candidates_ptr =
            search_param.enable_rabitq_one_bit_search and use_reorder_ and
                    search_param.enable_reorder and reorder_by_base_
                ? &rabitq_lower_bound_candidates
                : nullptr;

        search_result = this->search_one_graph(query_data,
                                               this->bottom_graph_,
                                               this->basic_flatten_codes_,
                                               search_param,
                                               iter_filter_ctx,
                                               &ctx,
                                               rabitq_lower_bound_candidates_ptr);

        if (use_reorder_ and search_param.enable_reorder) {
            this->reorder(query_data,
                          this->get_reorder_codes(),
                          search_result,
                          k,
                          iter_filter_ctx,
                          ctx,
                          rabitq_lower_bound_candidates_ptr);
        } else if (search_param.enable_reorder and params.rabitq_one_bit_search) {
            this->reorder(
                query_data, this->basic_flatten_codes_, search_result, k, iter_filter_ctx, ctx);
        }
    }

    while (search_result->Size() > k) {
        auto curr = search_result->Top();
        iter_filter_ctx->AddDiscardNode(curr.first, curr.second);
        search_result->Pop();
    }

    // return an empty dataset directly if searcher returns nothing
    if (search_result->Empty()) {
        return DatasetImpl::MakeEmptyDataset();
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

template <InnerSearchMode mode>
DistHeapPtr
HGraph::search_one_graph(const void* query,
                         const GraphInterfacePtr& graph,
                         const FlattenInterfacePtr& flatten,
                         InnerSearchParam& inner_search_param,
                         const VisitedListPtr& vt,
                         QueryContext* ctx,
                         DistanceRecordVector* rabitq_lower_bound_candidates) const {
    bool new_visited_list = vt == nullptr;
    VisitedListPtr visited_list;
    if (new_visited_list) {
        visited_list = this->pool_->TakeOne();
    } else {
        visited_list = vt;
        visited_list->Reset();
    }
    DistHeapPtr result = nullptr;
    if (inner_search_param.parallel_search_thread_count > 1) {
        result = this->parallel_searcher_->Search(graph,
                                                  flatten,
                                                  visited_list,
                                                  query,
                                                  inner_search_param,
                                                  this->label_table_,
                                                  ctx,
                                                  rabitq_lower_bound_candidates);
    } else {
        result = this->searcher_->Search(graph,
                                         flatten,
                                         visited_list,
                                         query,
                                         inner_search_param,
                                         this->label_table_,
                                         ctx,
                                         rabitq_lower_bound_candidates);
    }
    if (new_visited_list) {
        this->pool_->ReturnOne(visited_list);
    }
    return result;
}

template <InnerSearchMode mode>
DistHeapPtr
HGraph::search_one_graph(const void* query,
                         const GraphInterfacePtr& graph,
                         const FlattenInterfacePtr& flatten,
                         InnerSearchParam& inner_search_param,
                         IteratorFilterContext* iter_ctx,
                         QueryContext* ctx,
                         DistanceRecordVector* rabitq_lower_bound_candidates) const {
    auto visited_list = this->pool_->TakeOne();
    auto result = this->searcher_->Search(graph,
                                          flatten,
                                          visited_list,
                                          query,
                                          inner_search_param,
                                          iter_ctx,
                                          ctx,
                                          rabitq_lower_bound_candidates);
    this->pool_->ReturnOne(visited_list);
    return result;
}

template <InnerSearchMode mode>
DistHeapPtr
HGraph::brute_force_search(const void* query,
                           const InnerSearchParam& search_param,
                           int64_t topk,
                           float radius,
                           QueryContext* ctx,
                           const Bitset* recovery_mask,
                           bool precise_mci) const {
    Allocator* alloc = (ctx != nullptr && ctx->alloc != nullptr) ? ctx->alloc : this->allocator_;

    // A retry must score in the original route's distance space. Ordinary MCI
    // and a direct scan prefer raw codes. The other routes honor reorder settings.
    const bool precise = recovery_mask == nullptr or precise_mci;
    auto flatten = this->get_precise_codes();
    if (not precise) {
        flatten = use_reorder_ and search_param.enable_reorder ? this->get_reorder_codes()
                                                               : this->basic_flatten_codes_;
    }
    const bool one_bit = not precise and not search_param.enable_reorder and
                         search_param.enable_rabitq_one_bit_search;

    DistHeapPtr result;
    if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
        result = DistanceHeap::MakeInstanceBySize<true, false>(alloc, -1);
    } else {
        result = DistanceHeap::MakeInstanceBySize<true, true>(alloc, topk);
    }
    if (flatten == nullptr) {
        return result;
    }

    auto total = static_cast<InnerIdType>(this->total_count_.load());
    if (total == 0) {
        return result;
    }

    // Snapshot total before checking active writers. A later Add can only append
    // beyond this bound. Never read a reserved row from a batch still in progress.
    Vector<StorageState::pending_range> pending(alloc);
    if (this->storage_state_->active_adds_.load() != 0) {
        if (recovery_mask != nullptr) {
            return nullptr;
        }
        // A direct scan still owes the caller all published matches. Snapshot
        // reservations once, releasing the lock before any filter callbacks.
        this->storage_state_->GetPendingRows(pending);
    }
    auto computer = flatten->FactoryComputer(query);

    // A blacklist is indexed by external labels. Only an identity mapping permits
    // using its complement as inner IDs. Keep checking the full predicate below.
    Vector<InnerIdType> candidates(alloc);
    bool enumerated = false;
    if (const auto* mask = dynamic_cast<const SparseBitset*>(recovery_mask)) {
        auto label_lock = make_search_read_lock(this->label_lookup_mutex_);
        enumerated = this->label_table_->IsIdentityMapping() and
                     mask->TryGetUnsetBits(total, search_param.ef, candidates);
    }
    const auto end = enumerated ? static_cast<InnerIdType>(candidates.size()) : total;

    const auto& filter = search_param.is_inner_id_allowed;
    Filter* attr_filter = nullptr;
    if (not search_param.executors.empty()) {
        const auto& executor = search_param.executors.front();
        executor->Clear();
        attr_filter = executor->Run();
    }

    constexpr InnerIdType brute_force_batch_size = 64;
    Vector<InnerIdType> batch_ids(brute_force_batch_size, alloc);
    Vector<float> batch_dists(brute_force_batch_size, alloc);

    const auto* slot_map = this->storage_state_->deduplicate_storage_
                               ? this->storage_state_->code_slot_map_.get()
                               : nullptr;
    InnerIdType cursor = 0;
    auto gap = pending.begin();
    uint32_t dist_cmp = 0;
    while (cursor < end) {
        InnerIdType batch_count = 0;
        while (cursor < end && batch_count < brute_force_batch_size) {
            if (recovery_mask != nullptr and search_param.time_cost != nullptr and
                cursor % brute_force_batch_size == 0 and search_param.time_cost->CheckOvertime()) {
                // The caller keeps the initial results on timeout.
                cursor = end;
                batch_count = 0;
                break;
            }
            // Only direct scans can have gaps. They visit IDs in ascending order.
            if (gap != pending.end() and cursor == gap->first) {
                cursor = static_cast<InnerIdType>(std::min<uint64_t>(gap->end, end));
                ++gap;
                continue;
            }
            const auto id = enumerated ? candidates[cursor] : cursor;
            // total_count_ includes reservations made before a parallel Add publishes codes.
            if ((slot_map == nullptr or slot_map->IsPublished(id)) and
                (filter == nullptr or filter->CheckValid(id)) and
                (attr_filter == nullptr or attr_filter->CheckValid(id))) {
                batch_ids[batch_count++] = id;
            }
            ++cursor;
        }
        if (batch_count == 0) {
            continue;
        }
        {
            // MCI releases its read lock before a retry. Protect each scan batch from
            // UpdateVector without holding the codes lock across filter callbacks.
            auto codes_lock = make_search_read_lock(this->persistent_codes_mutex_);
            query_traversal_distances(
                flatten, one_bit, batch_dists.data(), computer, batch_ids.data(), batch_count, ctx);
        }
        // Every scored ID counts, including candidates later dropped by radius or top-k.
        dist_cmp += batch_count;
        for (InnerIdType i = 0; i < batch_count; ++i) {
            float dist = batch_dists[i];
            InnerIdType inner_id = batch_ids[i];
            if (recovery_mask != nullptr and not is_result_distance_eligible(dist)) {
                continue;
            }
            if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
                if (dist <= radius) {
                    result->Push(dist, inner_id);
                }
            } else {
                result->Push(dist, inner_id);
            }
        }
    }
    if (ctx != nullptr and ctx->stats != nullptr) {
        ctx->stats->dist_cmp.fetch_add(dist_cmp, std::memory_order_relaxed);
    }
    return result;
}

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
    req.enable_filter_ = filter != nullptr;
    req.filter_ = filter;
    return this->SearchWithRequest(req);
}

[[nodiscard]] DatasetPtr
HGraph::SearchWithRequest(const SearchRequest& request) const {
    SearchStatistics stats;
    QueryContext ctx{.alloc = this->allocator_, .stats = &stats};
    if (request.search_allocator_ != nullptr) {
        ctx.alloc = request.search_allocator_;
    }

    const auto& query = request.query_;
    bool is_range = (request.mode_ == SearchMode::RANGE_SEARCH);
    auto k = request.topk_;

    if (is_range) {
        this->validate_range_args(query, request.radius_, request.limited_size_);
    } else {
        this->validate_knn_args(query, k);
    }

    auto params = HGraphSearchParameters::FromJson(request.params_str_);
    const SearchLockScope search_lock_scope(params.search_no_lock);
    ctx.rabitq_error_rate = params.rabitq_error_rate;

    CHECK_ARGUMENT(  // NOLINT
        params.ef_search >= 1,
        fmt::format("ef_search({}) must be at least 1", params.ef_search));

    if (this->storage_state_->IsInitialAddHidden()) {
        return make_empty_dataset_with_stats();
    }
    std::shared_lock<std::shared_mutex> force_remove_rlock;
    std::shared_lock<std::shared_mutex> shared_lock;
    if (!this->immutable_.load(std::memory_order_acquire)) {
        if (this->support_force_remove()) {
            force_remove_rlock = make_search_read_lock(this->force_remove_mutex_);
        }
        if (not SearchLockScope::IsNoLock()) {
            shared_lock = this->storage_state_->AcquireReadLock(this->global_mutex_);
        }
    }
    // Pair with the initial-build writer barrier: a query that missed the early check
    // must not read an entry point or route vector while they are being constructed.
    if (this->storage_state_->IsInitialAddHidden()) {
        return make_empty_dataset_with_stats();
    }
    k = std::min(k, GetNumElements());

    const bool has_callback = request.enable_filter_ and request.filter_ != nullptr;
    const bool has_bitset = request.enable_bitset_filter_ and request.bitset_filter_ != nullptr;

    // KnnSearch wraps the bitset in a BlackListFilter. SearchWithRequest can
    // also pass it directly alongside a callback on labels or extra information.
    const auto* blacklist =
        has_callback ? dynamic_cast<const BlackListFilter*>(request.filter_.get()) : nullptr;
    const auto* wrapped_mask = blacklist == nullptr ? nullptr : blacklist->GetBitset();
    const auto* bitset = has_bitset ? request.bitset_filter_.get() : wrapped_mask;
    const auto label_version = bitset == nullptr ? 0 : label_table_->GetLabelsVersion();
    if (wrapped_mask != nullptr) {
        params.use_extra_info_filter = false;
    }

    // Setup reasoning context (KNN only)
    std::shared_ptr<ReasoningContext> reasoning_ctx;
    if (not is_range and not request.expected_labels_.empty()) {
        reasoning_ctx = std::make_shared<ReasoningContext>(this->allocator_);
        reasoning_ctx->SetSearchParams(k, "HGraph", use_reorder_, has_callback or has_bitset);

        UnorderedMap<int64_t, InnerIdType> label_to_inner_id(this->allocator_);
        for (const auto& label : request.expected_labels_) {
            auto [success, inner_id] = label_table_->TryGetIdByLabel(label, true);
            if (success) {
                label_to_inner_id[label] = inner_id;
            }
        }

        Vector<int64_t> expected_labels_vec(
            request.expected_labels_.begin(), request.expected_labels_.end(), this->allocator_);
        reasoning_ctx->InitializeExpectedTargets(expected_labels_vec, label_to_inner_id);

        const auto* const query_vector = get_data(query);
        const auto precise_flatten = this->get_precise_codes();
        auto computer = precise_flatten->FactoryComputer(query_vector);
        auto codes_lock = make_search_read_lock(this->persistent_codes_mutex_);
        for (const auto& pair : label_to_inner_id) {
            float dist = 0.0F;
            const auto inner_id = pair.second;
            precise_flatten->Query(&dist, computer, &inner_id, 1);
            reasoning_ctx->SetTrueDistance(inner_id, dist);
        }
        ctx.reasoning_ctx = reasoning_ctx.get();
    }

    InnerSearchParam search_param;
    search_param.ep = this->entry_point_id_;
    search_param.topk = 1;
    search_param.ef = 1;
    search_param.is_inner_id_allowed = nullptr;

    if (search_param.ep == INVALID_ENTRY_POINT) {
        return make_empty_dataset_with_stats();
    }

    std::shared_ptr<VisitedList> vt;
    const auto* raw_query = get_data(query);

    // Only pass a complete predicate to seed and bitmap fast paths. Bitsets always
    // address external labels, even when a callback operates on extra info.
    FilterPtr seed_filter = has_callback ? request.filter_ : nullptr;
    FilterPtr ft;
    if (has_bitset) {
        auto mask = std::make_shared<BlackListFilter>(request.bitset_filter_,
                                                      this->label_table_->GetTotalCount());
        if (has_callback) {
            auto both = std::make_shared<CombinedFilter>();
            both->AppendFilter(
                this->create_search_filter(seed_filter, params.use_extra_info_filter));
            both->AppendFilter(std::make_shared<InnerIdWrapperFilter>(mask, *this->label_table_));
            ft = both;
            seed_filter = nullptr;
        } else {
            seed_filter = mask;
            params.use_extra_info_filter = false;
        }
    }
    if (ft == nullptr) {
        ft = this->create_search_filter(seed_filter, params.use_extra_info_filter);
    }

    if (request.enable_attribute_filter_ and this->attr_filter_index_ != nullptr) {
        auto& schema = this->attr_filter_index_->field_type_map_;
        auto expr = AstParse(request.attribute_filter_str_, &schema);
        auto executor = Executor::MakeInstance(this->allocator_, expr, this->attr_filter_index_);
        executor->Init();
        search_param.executors.emplace_back(executor);
    }

    if (is_range) {
        search_param.ef = std::max(params.ef_search, request.limited_size_);
        search_param.is_inner_id_allowed = ft;
        search_param.radius = request.radius_;
        search_param.search_mode = RANGE_SEARCH;
        search_param.consider_duplicate = true;
        search_param.range_search_limit_size = static_cast<int>(request.limited_size_);
        search_param.parallel_search_thread_count = params.parallel_search_thread_count;
        search_param.enable_reorder = params.enable_reorder;
        search_param.enable_rabitq_one_bit_search = params.rabitq_one_bit_search;
    } else {
        search_param.ef = std::max(params.ef_search, k);
        search_param.is_inner_id_allowed = ft;
        search_param.topk = static_cast<int64_t>(search_param.ef);
        search_param.min_results = k;
        if (params.topk_factor > 1.0F) {
            search_param.topk =
                std::min(search_param.topk,
                         static_cast<int64_t>(static_cast<float>(k) * params.topk_factor));
        }
        search_param.enable_reorder = params.enable_reorder;
        search_param.consider_duplicate = true;
        search_param.max_duplicates_per_group = params.max_duplicates_per_group;
        search_param.enable_rabitq_one_bit_search = params.rabitq_one_bit_search;
        if (params.enable_time_record) {
            search_param.time_cost = std::make_shared<Timer>();
            search_param.time_cost->SetThreshold(params.timeout_ms);
            stats.is_timeout.store(false, std::memory_order_relaxed);
        }
        search_param.parallel_search_thread_count = params.parallel_search_thread_count;

        if (static_cast<uint64_t>(params.hops_limit) <= static_cast<uint64_t>(params.ef_search)) {
            search_param.hops_limit = std::numeric_limits<uint32_t>::max();
            if (params.hops_limit != std::numeric_limits<uint32_t>::max()) {
                logger::warn(fmt::format(
                    "hops_limit({}) is not greater than ef_search({}), ignoring hops_limit",
                    params.hops_limit,
                    params.ef_search));
            }
        } else {
            search_param.hops_limit = params.hops_limit;
        }
    }

    search_param.skip_ratio = params.skip_ratio;
    search_param.skip_strategy_type = params.skip_strategy_type;

    DistanceRecordVector rabitq_lower_bound_candidates(ctx.alloc);
    auto* rabitq_lower_bound_candidates_ptr =
        search_param.enable_rabitq_one_bit_search and use_reorder_ and
                search_param.enable_reorder and reorder_by_base_
            ? &rabitq_lower_bound_candidates
            : nullptr;

    Vector<InnerIdType> hybrid_seed_ids(this->allocator_);
    bool hybrid_has_seed_list = false;
    bool hybrid_seeds_exhaustive = false;
    uint64_t hybrid_seed_budget = 0;
    // One snapshot of the index size for this query. The seed budget, the non-empty
    // guard and the companion availability check all read it, so a concurrent Add cannot
    // leave them disagreeing about which count the companion was published for. A stale
    // snapshot is still safe -- the searcher re-checks the companion against the flatten
    // count -- it just cannot make the three reads diverge.
    const uint64_t hybrid_total_count =
        params.use_hybrid_traversal and not is_range ? this->total_count_.load() : 0;
    if (hybrid_total_count > 0) {
        hybrid_seed_ids = this->collect_hybrid_seeds(seed_filter,
                                                     ft,
                                                     params,
                                                     hybrid_total_count,
                                                     &hybrid_seed_budget,
                                                     &hybrid_seeds_exhaustive,
                                                     this->allocator_);
        hybrid_has_seed_list = not hybrid_seed_ids.empty();
    }

    DistHeapPtr search_result;
    bool brute_force_used = false;
    MCIHybridSearchResult mci_result(params, ft);
    // MCI collects its own filter-derived seeds and never reads the HGraph entry point.
    // Try it before the route-graph navigation; an unavailable route still navigates.
    const bool brute_force_route = params.brute_force_threshold > 0.0F and
                                   mci_result.valid_ratio <= params.brute_force_threshold;
    bool mci_tried = false;
    if (not params.use_hybrid_traversal and not brute_force_route) {
        mci_tried = true;
        mci_result = this->try_mci_search(seed_filter, params, ft, raw_query, search_param, &ctx);
    }
    // Per-query entry point search through hierarchical graphs. Routing keeps its own greedy
    // parameters (single nearest neighbor, no filter) so the final search configuration never
    // changes the upper-layer walk; only the resulting entry point is propagated.
    // Neither a scan nor a routed MCI query consumes that entry point.
    const bool use_split_filter =
        use_resident_split_filter(this->basic_flatten_codes_, params.rabitq_one_bit_search);
    if (not brute_force_route and mci_result.route != "mci") {
        // Route navigation keeps the pre-MCI greedy policy: a single nearest neighbor per
        // layer, KNN mode, no filter, one routing thread. The remaining fields keep the
        // InnerSearchParam defaults, exactly as before the MCI early route.
        InnerSearchParam ep_search_param;
        ep_search_param.ep = search_param.ep;
        ep_search_param.topk = 1;
        ep_search_param.ef = 1;
        ep_search_param.is_inner_id_allowed = nullptr;
        ep_search_param.search_mode = KNN_SEARCH;
        ep_search_param.parallel_search_thread_count = 1;
        ep_search_param.enable_reorder = true;
        ep_search_param.enable_rabitq_one_bit_search = use_split_filter;
        vt = this->pool_->TakeOne();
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
        search_param.ep = ep_search_param.ep;
    }
    const bool hybrid_available =
        params.use_hybrid_traversal and not is_range and search_param.executors.empty() and
        search_param.ep != INVALID_ENTRY_POINT and this->mci_parameters_.enabled and
        this->mci_cliques_ != nullptr and this->mci_cliques_->HasCliqueIndex(hybrid_total_count);
    if (brute_force_route) {
        if (is_range) {
            search_result = this->brute_force_search<InnerSearchMode::RANGE_SEARCH>(
                raw_query, search_param, request.limited_size_, request.radius_, &ctx);
        } else {
            search_result = this->brute_force_search<InnerSearchMode::KNN_SEARCH>(
                raw_query, search_param, k, 0.0F, &ctx);
        }
        brute_force_used = true;
        mci_result.route = "brute_force";
    } else if (hybrid_available) {
        HybridTraversalParam hybrid_param;
        hybrid_param.ef = search_param.ef;
        hybrid_param.use_split_filter = use_split_filter;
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
                this->try_mci_search(seed_filter, params, ft, raw_query, search_param, &ctx);
        }
        if (mci_result.route == "mci") {
            search_result = std::move(mci_result.result);
        } else {
            // Only change ordinary bottom-layer KNN after scan, hybrid and MCI routing.
            // A deletion-only filter or an attribute flag without an executor is insufficient.
            if (params.use_pathseer and not is_range and not support_duplicate_ and
                not params.use_hybrid_traversal and params.parallel_search_thread_count == 1 and
                (has_callback or has_bitset or not search_param.executors.empty())) {
                search_param.use_pathseer = true;
                mci_result.route = "pathseer";
                if (ft != nullptr and search_param.executors.empty()) {
                    // Only an enumerated list can cap convergence. ValidRatio() may be an estimate.
                    const int64_t* ids = nullptr;
                    int64_t count = -1;
                    ft->GetValidIds(&ids, count);
                    if (count == 0 or (ids != nullptr and count > 0)) {
                        search_param.pathseer_valid_count = static_cast<uint64_t>(count);
                    }
                }
                if (ft != nullptr) {
                    // The wrapper checks label identity under the label lock. A concurrent Add
                    // may publish more IDs after this snapshot, so bound the bitmap to live IDs.
                    auto label_lock = make_search_read_lock(this->label_lookup_mutex_);
                    uint64_t bitmap_size = 0;
                    search_param.pathseer_bitmap = ft->GetValidBitmap(&bitmap_size);
                    search_param.pathseer_bitmap_size = std::min(
                        bitmap_size, static_cast<uint64_t>(this->label_table_->GetTotalCount()));
                }
            }
            // A large duplicate group can fill the coarse heap before another group
            // reaches precise scoring. Keep up to the requested count of eligible
            // siblings in the traversal heap even when the representative is masked.
            // Rerank remaining siblings separately within one extra candidate budget.
            const auto limit = is_range ? request.limited_size_ : k;
            if (support_duplicate_ and has_precise_reorder() and search_param.enable_reorder and
                not build_by_base_ and duplicate_distance_threshold_ == 0.0F and limit > 0) {
                if (is_range) {
                    // Apply the requested count after precise scoring, as for KNN.
                    search_param.range_search_limit_size = static_cast<int>(
                        std::min<uint64_t>(search_param.ef, std::numeric_limits<int>::max()));
                }
                if (search_param.max_duplicates_per_group < 0 or
                    search_param.max_duplicates_per_group > limit) {
                    search_param.duplicate_reorder_limit = limit;
                    const auto capacity =
                        is_range ? search_param.range_search_limit_size : search_param.topk;
                    search_param.duplicate_reorder_candidates =
                        DistanceHeap::MakeInstanceBySize<true, true>(ctx.alloc, capacity);
                }
            }
            search_result = this->search_one_graph(raw_query,
                                                   this->bottom_graph_,
                                                   this->basic_flatten_codes_,
                                                   search_param,
                                                   vt,
                                                   &ctx,
                                                   rabitq_lower_bound_candidates_ptr);
            if (search_param.duplicate_reorder_candidates != nullptr) {
                search_result->Merge(*search_param.duplicate_reorder_candidates);
            }
        }
    }

    if (vt != nullptr) {
        this->pool_->ReturnOne(vt);
    }

    // Reorder
    if (mci_result.route != "mci" and not brute_force_used and use_reorder_ and
        search_param.enable_reorder) {
        auto limit = is_range ? request.limited_size_ : k;
        this->reorder(raw_query,
                      this->get_reorder_codes(),
                      search_result,
                      limit,
                      nullptr,
                      ctx,
                      rabitq_lower_bound_candidates_ptr);
    } else if (mci_result.route != "mci" and not brute_force_used and
               search_param.enable_reorder and params.rabitq_one_bit_search) {
        auto limit = is_range ? request.limited_size_ : k;
        this->reorder(raw_query, this->basic_flatten_codes_, search_result, limit, nullptr, ctx);
    }

    if (mci_result.route != "mci") {
        filter_deleted_candidates(search_result, this->label_table_, ctx.alloc);
    }

    // Trim and pack results
    if (is_range) {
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
        result->Statistics(mci_result.MakeStatistics(stats).Dump());
        return result;
    }

    // A sampled MCI seed or an exhausted graph frontier cannot certify that
    // there are fewer than k matches. Only retry short, unrestricted Bitset KNN.
    if (bitset != nullptr and not brute_force_used and
        search_result->Size() < static_cast<uint64_t>(k) and
        not stats.is_timeout.load(std::memory_order_relaxed) and
        search_param.hops_limit == std::numeric_limits<uint32_t>::max() and
        (not support_duplicate_ or params.max_duplicates_per_group < 0)) {
        if (mci_result.route == "hybrid") {
            search_param.enable_rabitq_one_bit_search = use_split_filter;
        }
        const bool precise_mci =
            mci_result.route == "mci" and not params.mci_use_memory_quantization;
        auto recovered = this->brute_force_search<InnerSearchMode::KNN_SEARCH>(
            raw_query, search_param, k, 0.0F, &ctx, bitset, precise_mci);
        if (recovered != nullptr) {
            mci_result.bitset_knn_fallback = true;
            if (search_param.time_cost != nullptr and search_param.time_cost->CheckOvertime()) {
                stats.is_timeout.store(true, std::memory_order_relaxed);
            } else {
                filter_deleted_candidates(recovered, this->label_table_, ctx.alloc);
                search_result = std::move(recovered);
            }
        }
    }

    // KNN mode: trim by k
    while (search_result->Size() > static_cast<uint64_t>(k)) {
        search_result->Pop();
    }

    // return an empty dataset directly if searcher returns nothing
    if (search_result->Empty()) {
        auto dataset_result = DatasetImpl::MakeEmptyDataset();
        dataset_result->Statistics(mci_result.MakeStatistics(stats).Dump());
        if (reasoning_ctx) {
            reasoning_ctx->DiagnoseExpectedTargets();
            dataset_result->Reasoning(reasoning_ctx->GenerateReport());
        }
        return dataset_result;
    }
    auto count = static_cast<const int64_t>(search_result->Size());

    Vector<InnerIdType> result_inner_ids(static_cast<size_t>(count), this->allocator_);

    auto [dataset_results, dists, ids] = create_fast_dataset(count, ctx.alloc);
    char* extra_infos = nullptr;
    if (extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
        extra_infos =
            static_cast<char*>(ctx.alloc->Allocate(extra_info_size_ * search_result->Size()));
        dataset_results->ExtraInfos(extra_infos)
            ->ExtraInfoSize(static_cast<int64_t>(extra_info_size_));
    }
    for (int64_t j = count - 1; j >= 0; --j) {
        const auto& top = search_result->Top();
        dists[j] = top.first;
        result_inner_ids[j] = top.second;
        if (extra_infos != nullptr) {
            this->extra_infos_->GetExtraInfoById(top.second, extra_infos + extra_info_size_ * j);
        }
        search_result->Pop();
    }
    // Copy one label generation, then release the lock before calling user code.
    // A rename between an eligibility check and scoring must not leak a masked ID.
    bool recheck_labels = false;
    {
        auto lock = make_search_read_lock(label_lookup_mutex_);
        for (int64_t j = 0; j < count; ++j) {
            ids[j] = label_table_->GetLabelById(result_inner_ids[j]);
        }
        recheck_labels = bitset != nullptr and label_version != label_table_->GetLabelsVersion();
    }
    if (recheck_labels) {
        const BlackListFilter mask(bitset);
        int64_t kept = 0;
        for (int64_t j = 0; j < count; ++j) {
            if (not mask.CheckValid(ids[j]) or
                (has_bitset and has_callback and
                 not(params.use_extra_info_filter and extra_infos_ != nullptr) and
                 not request.filter_->CheckValid(ids[j]))) {
                continue;
            }
            if (kept != j) {
                ids[kept] = ids[j];
                dists[kept] = dists[j];
                result_inner_ids[kept] = result_inner_ids[j];
                if (extra_infos != nullptr) {
                    std::memcpy(extra_infos + extra_info_size_ * kept,
                                extra_infos + extra_info_size_ * j,
                                extra_info_size_);
                }
            }
            ++kept;
        }
        result_inner_ids.resize(kept);
        dataset_results->Dim(kept);
    }
    dataset_results->Statistics(mci_result.MakeStatistics(stats).Dump());

    // Generate reasoning report if reasoning context was created
    if (reasoning_ctx) {
        reasoning_ctx->MarkResult(result_inner_ids);
        reasoning_ctx->DiagnoseExpectedTargets();
        dataset_results->Reasoning(reasoning_ctx->GenerateReport());
    }

    return std::move(dataset_results);
}

}  // namespace vsag
