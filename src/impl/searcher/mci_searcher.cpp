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

#include "mci_searcher.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "container_types.h"
#include "datacell/rabitq_split_datacell.h"
#include "impl/heap/standard_heap.h"
#include "impl/query_computer_pool.h"
#include "impl/searcher/searcher_utils.h"
#include "index_common_param.h"
#include "mci_packed_filter.h"
#include "mci_search_candidate_queue.h"
#include "simd/fp32_simd.h"
#include "vsag/filter.h"

namespace vsag {
namespace {

// NOLINTNEXTLINE(readability-identifier-naming)
struct MCIEpochMarks {
    std::vector<uint16_t> marks;
    uint16_t tag{1};
    uint64_t domain{0};

    void
    Reset(uint64_t size) {
        domain = size;
        if (marks.size() < size) {
            marks.assign(size, 0);
            tag = 1;
            return;
        }
        ++tag;
        if (tag == 0) {
            std::memset(marks.data(), 0, marks.size() * sizeof(uint16_t));
            tag = 1;
        }
    }

    [[nodiscard]] bool
    Get(InnerIdType id) const {
        return id < domain and marks[id] == tag;
    }

    void
    Set(InnerIdType id) {
        // Callers validate the domain too; keep writes safe in every build configuration.
        if (id < domain) {
            marks[id] = tag;
        }
    }
};

// Keep one scratch per active call, not just per worker: user filters can issue a
// nested search while the outer call still owns epoch marks and packed member views.
class MCISearchScratchLease {
public:
    MCISearchScratchLease() {
        if (depth == cache.size()) {
            cache.emplace_back(std::make_unique<Scratch>());
        }
        scratch_ = cache[depth++].get();
    }

    ~MCISearchScratchLease() {
        --depth;
        // Reuse the ordinary and one nested slot, but do not pin an arbitrarily deep
        // callback's full-size marks forever. Reclaim only after all views are gone.
        if (depth == 0 and cache.size() > 2) {
            cache.resize(2);
        }
    }

    MCISearchScratchLease(const MCISearchScratchLease&) = delete;
    MCISearchScratchLease&
    operator=(const MCISearchScratchLease&) = delete;

    struct Scratch {
        MCIEpochMarks visited_nodes;
        MCIEpochMarks visited_cliques;
        MCIPackedFilter packed;
    };

    [[nodiscard]] Scratch&
    Get() const {
        return *scratch_;
    }

private:
    Scratch* scratch_;
    inline static thread_local uint64_t depth{0};
    inline static thread_local std::vector<std::unique_ptr<Scratch>> cache;
};

bool
mci_check_overtime(const InnerSearchParam& inner_search_param, QueryContext* ctx) {
    if (inner_search_param.time_cost == nullptr or
        not inner_search_param.time_cost->CheckOvertime()) {
        return false;
    }
    if (ctx != nullptr and ctx->stats != nullptr) {
        ctx->stats->is_timeout.store(true, std::memory_order_relaxed);
    }
    return true;
}

float
calc_mci_cosine_query_inv_norm(const float* query, uint64_t dim) {
    const auto norm = FP32ComputeIP(query, query, dim);
    if (norm <= 0.0F) {
        return 0.0F;
    }
    return 1.0F / std::sqrt(norm);
}

float
mci_precise_float_distance(const float* query,
                           const float* vector,
                           uint64_t dim,
                           MetricType metric,
                           float cosine_query_inv_norm,
                           bool cosine_hold_mold) {
    if (metric == MetricType::METRIC_TYPE_L2SQR) {
        return FP32ComputeL2Sqr(query, vector, dim);
    }

    auto similarity = FP32ComputeIP(query, vector, dim);
    if (metric == MetricType::METRIC_TYPE_COSINE) {
        similarity *= cosine_query_inv_norm;
        if (cosine_hold_mold) {
            if (vector[dim] <= 0.0F) {
                return 1.0F;
            }
            similarity /= vector[dim];
        }
    }
    return 1.0F - similarity;
}

void
score_complete_fused_mci(const RaBitQSplitDataCellInterface& refinement,
                         const ComputerInterfacePtr& computer,
                         const InnerIdType* candidate_ids,
                         uint64_t count,
                         int64_t result_limit,
                         const InnerSearchParam& inner_search_param,
                         const DistHeapPtr& result_heap,
                         QueryContext* ctx,
                         Allocator* allocator) {
    Vector<float> coarse(count, 0, allocator);
    Vector<float> bounds(count, 0, allocator);
    Vector<float> ips(count, 0, allocator);
    refinement.QueryFusedMCICoarse(
        coarse.data(), bounds.data(), ips.data(), computer, candidate_ids, count, ctx);
    Vector<uint64_t> order(allocator);
    order.resize(count);
    for (uint64_t i = 0; i < count; ++i) {
        order[i] = i;
        // Canonicalize once instead of testing both operands at every comparison.
        // The coarse scores are used only for seed selection; bounds and hints retain
        // their original values, including the non-finite refinement fallback.
        if (not std::isfinite(coarse[i])) {
            coarse[i] = std::numeric_limits<float>::infinity();
        }
    }
    // Seed the exact top-k boundary without sorting every candidate. Once the seed
    // batch is refined, the remaining candidates only need a lower-bound check.
    const auto seed_count = static_cast<uint64_t>(result_limit);
    std::nth_element(
        order.begin(), order.begin() + result_limit, order.end(), [&](uint64_t a, uint64_t b) {
            const auto da = coarse[a];
            const auto db = coarse[b];
            return da != db ? da < db : a < b;
        });
    std::array<InnerIdType, 4> ids;
    std::array<float, 4> hints;
    std::array<float, 4> distances;
    uint32_t pending = 0;
    uint64_t refined_count = 0;
    const auto heap_cutoff = [&]() {
        return result_heap->Size() >= static_cast<uint64_t>(result_limit)
                   ? result_heap->Top().first
                   : std::numeric_limits<float>::infinity();
    };
    float cutoff = heap_cutoff();
    const auto flush = [&]() {
        refinement.QueryFusedMCIRefine(
            distances.data(), hints.data(), computer, ids.data(), pending, ctx);
        for (uint32_t i = 0; i < pending; ++i) {
            if (is_result_distance_eligible<KNN_SEARCH>(distances[i], inner_search_param)) {
                result_heap->Push(distances[i], ids[i]);
            }
        }
        refined_count += pending;
        pending = 0;
        // This is the only place that changes the heap. Its boundary stays valid
        // throughout the following bound checks, including a partial seed Batch4.
        cutoff = heap_cutoff();
    };
    for (uint64_t position = 0; position < count; ++position) {
        if (position == seed_count and pending != 0) {
            // Publish a partial Batch4 before testing the remaining lower bounds.
            flush();
        }
        const auto i = order[position];
        // Strict comparison retains ties; invalid bounds force refinement.
        if (bounds[i] > cutoff) {
            continue;
        }
        ids[pending] = candidate_ids[i];
        hints[pending++] = ips[i];
        if (pending == 4) {
            flush();
        }
    }
    if (pending != 0) {
        flush();
    }
    if (ctx != nullptr and ctx->stats != nullptr) {
        ctx->stats->dist_cmp.fetch_add(refined_count, std::memory_order_relaxed);
    }
}

template <bool use_raw_float>
DistHeapPtr
search_clique_view(const CliqueDataCellSearchView& view,
                   const FlattenInterfacePtr& flatten,
                   const float* precise_vectors,
                   const float* query,
                   uint64_t dim,
                   uint64_t precise_vector_stride,
                   MetricType metric,
                   InnerIdType total,
                   const InnerSearchParam& inner_search_param,
                   const MCISearcherParam& mci_param,
                   QueryContext* ctx,
                   Allocator* allocator) {
    const auto candidate_limit =
        std::max<int64_t>(inner_search_param.topk, static_cast<int64_t>(inner_search_param.ef));
    const auto* refinement = use_raw_float ? nullptr : mci_param.fused_refinement;
    if (refinement != nullptr and (inner_search_param.topk <= 0 or not mci_param.batch_distance or
                                   not refinement->SupportsFusedMCIRefinement())) {
        refinement = nullptr;
    }
    const auto refinement_topk =
        mci_param.fused_refinement_topk > 0
            ? std::min(mci_param.fused_refinement_topk, inner_search_param.topk)
            : inner_search_param.topk;
    const auto* valid_bitmap =
        mci_param.valid_bitmap_size >= total ? mci_param.valid_bitmap : nullptr;
    if (mci_param.used_bitmap_fast_path != nullptr) {
        *mci_param.used_bitmap_fast_path = valid_bitmap != nullptr;
    }
    const auto valid_id = [&](InnerIdType id, bool known_valid) {
        return id < total and (known_valid or valid_bitmap == nullptr or valid_bitmap[id] != 0);
    };
    const auto passes_predicate = [&](InnerIdType id, bool known_valid) {
        if ((mci_param.revalidate_predicate or (not known_valid and valid_bitmap == nullptr)) and
            inner_search_param.is_inner_id_allowed != nullptr and
            not inner_search_param.is_inner_id_allowed->CheckValid(id)) {
            return false;
        }
        return mci_param.deleted_ids_filter == nullptr or
               mci_param.deleted_ids_filter->CheckValid(id);
    };
    const auto* supplied_seeds = mci_param.seed_inner_ids;
    bool scan_seeds = view.static_csr and inner_search_param.time_cost == nullptr and
                      supplied_seeds != nullptr and mci_param.enumerated_valid_count != 0 and
                      supplied_seeds->size() == mci_param.enumerated_valid_count and
                      mci_param.seed_count >= supplied_seeds->size();
    uint64_t validated_seed_prefix = 0;
    bool rejected_seed_predicate = false;
    if (scan_seeds) {
        // Validate before scoring or shrinking the result heap. A stale, mutable predicate
        // must fall back to normal traversal, without discarding its original candidate budget.
        for (uint64_t i = 0; i < supplied_seeds->size(); ++i) {
            const auto id = (*supplied_seeds)[i];
            if ((i != 0 and (*supplied_seeds)[i - 1] >= id) or not valid_id(id, false)) {
                scan_seeds = false;
                break;
            }
            if (not passes_predicate(id, false)) {
                rejected_seed_predicate = true;
                scan_seeds = false;
                break;
            }
            ++validated_seed_prefix;
        }
    }
    const auto result_limit =
        refinement != nullptr ? refinement_topk
        : scan_seeds and not inner_search_param.consider_duplicate and
                inner_search_param.rerank_topk > 0
            ? std::min<int64_t>(candidate_limit, inner_search_param.rerank_topk)
            : candidate_limit;
    auto result_heap = DistanceHeap::MakeInstanceBySize<true, true>(allocator, result_limit);
    MCISearchCandidateQueue candidates(allocator);
    ComputerLease computer_lease;
    if constexpr (not use_raw_float) {
        computer_lease = AcquireQueryComputer(flatten, query, ctx);
    }
    const auto& computer = computer_lease.computer;
    const auto cosine_query_inv_norm = use_raw_float and metric == MetricType::METRIC_TYPE_COSINE
                                           ? calc_mci_cosine_query_inv_norm(query, dim)
                                           : 1.0F;
    const auto cosine_hold_mold =
        metric == MetricType::METRIC_TYPE_COSINE and precise_vector_stride > dim;
    std::array<InnerIdType, 64> batch_ids{};
    std::array<float, 64> batch_distances{};
    std::array<float, 64> batch_bounds{};
    std::array<float, 64> batch_ips{};
    uint64_t batch_count = 0;
    uint64_t accepted = 0;
    uint32_t batch_depth = 1;
    uint32_t dist_cmp = 0;
    const auto score_batch = [&](const InnerIdType* ids,
                                 uint64_t count,
                                 uint32_t depth,
                                 bool update_frontier) {
        if constexpr (use_raw_float) {
            for (uint64_t i = 0; i < count; ++i) {
                const auto* vector =
                    precise_vectors + static_cast<uint64_t>(ids[i]) * precise_vector_stride;
                batch_distances[i] = mci_precise_float_distance(
                    query, vector, dim, metric, cosine_query_inv_norm, cosine_hold_mold);
            }
        } else {
            const bool coarse = refinement != nullptr and update_frontier and
                                count > static_cast<uint64_t>(result_limit);
            if (coarse) {
                refinement->QueryFusedMCICoarse(batch_distances.data(),
                                                batch_bounds.data(),
                                                batch_ips.data(),
                                                computer,
                                                ids,
                                                count,
                                                ctx);
                std::array<InnerIdType, 4> refine_ids;
                std::array<float, 4> hints;
                std::array<float, 4> distances;
                std::array<uint64_t, 4> offsets;
                uint32_t pending = 0;
                const auto refine = [&]() {
                    refinement->QueryFusedMCIRefine(
                        distances.data(), hints.data(), computer, refine_ids.data(), pending, ctx);
                    for (uint32_t j = 0; j < pending; ++j) {
                        batch_distances[offsets[j]] = distances[j];
                    }
                    pending = 0;
                };
                for (uint64_t i = 0; i < count; ++i) {
                    // Keep full-score navigation and rejected-bridge recovery intact.
                    if (candidates.Size() >= static_cast<uint64_t>(candidate_limit) and
                        result_heap->Size() >= static_cast<uint64_t>(result_limit) and
                        batch_bounds[i] > candidates.Data()[candidates.Size() - 1].distance and
                        batch_bounds[i] > result_heap->Top().first) {
                        batch_distances[i] = std::numeric_limits<float>::infinity();
                        continue;
                    }
                    refine_ids[pending] = ids[i];
                    hints[pending] = batch_ips[i];
                    offsets[pending++] = i;
                    if (pending == 4) {
                        refine();
                    }
                }
                if (pending != 0) {
                    refine();
                }
            } else {
                flatten->Query(batch_distances.data(), computer, ids, count, ctx);
            }
        }
        for (uint64_t i = 0; i < count; ++i) {
            const auto distance = batch_distances[i];
            if (refinement != nullptr and not std::isfinite(distance)) {
                continue;
            }
            ++dist_cmp;
            if (update_frontier and candidates.CanUpdate(distance)) {
                candidates.Insert(distance, ids[i], depth);
                ++accepted;
            }
            if (is_result_distance_eligible<KNN_SEARCH>(distance, inner_search_param)) {
                result_heap->Push(distance, ids[i]);
            }
        }
    };
    const auto finish = [&](uint32_t hops) {
        if (ctx != nullptr and ctx->stats != nullptr) {
            ctx->stats->dist_cmp.fetch_add(dist_cmp, std::memory_order_relaxed);
            ctx->stats->hops.fetch_add(hops, std::memory_order_relaxed);
            if constexpr (use_raw_float) {
                ctx->stats->AddDistance(SearchStatistics::DistancePhase::APPROXIMATE,
                                        DistanceEvaluationBackend::FP32,
                                        dist_cmp);
            }
        }
        return result_heap;
    };
    if (scan_seeds) {
        if (refinement != nullptr and
            supplied_seeds->size() > static_cast<uint64_t>(result_limit)) {
            score_complete_fused_mci(*refinement,
                                     computer,
                                     supplied_seeds->data(),
                                     supplied_seeds->size(),
                                     result_limit,
                                     inner_search_param,
                                     result_heap,
                                     ctx,
                                     allocator);
            return finish(0);
        }
        const uint64_t batch_size = mci_param.batch_distance ? batch_ids.size() : 1;
        for (uint64_t i = 0; i < supplied_seeds->size(); i += batch_size) {
            score_batch(supplied_seeds->data() + i,
                        std::min<uint64_t>(batch_size, supplied_seeds->size() - i),
                        1,
                        false);
        }
        return finish(0);
    }
    const MCISearchScratchLease scratch;
    auto& visited_nodes = scratch.Get().visited_nodes;
    visited_nodes.Reset(total);
    candidates.Reset(static_cast<uint64_t>(candidate_limit));
    const auto flush = [&]() {
        if (batch_count != 0) {
            score_batch(batch_ids.data(), batch_count, batch_depth, true);
            batch_count = 0;
        }
    };
    auto try_visit =
        [&](InnerIdType id, uint32_t depth, bool known_valid = false, int predicate_status = 0) {
            // Reject sparse byte predicates before touching the larger epoch array. A compact
            // CSR without tombstones proves liveness, so its hot path needs no second bitmap.
            if (not valid_id(id, known_valid) or visited_nodes.Get(id) or
                (not view.static_csr and not view.IsLiveNode(id))) {
                return false;
            }
            // Remember rejected fallback IDs too: overlapping cliques must not repeat user
            // callbacks or deletion lookups. Byte/packed rejection above remains a cheap probe.
            visited_nodes.Set(id);
            // Reuse validation of the complete-seed prefix when its scan fast path declined.
            // Overlapping cliques and fallback seeds must not repeat mutable callbacks.
            if (predicate_status < 0 or
                (predicate_status == 0 and not passes_predicate(id, known_valid))) {
                return false;
            }
            batch_depth = depth;
            batch_ids[batch_count++] = id;
            if (not mci_param.batch_distance or batch_count == batch_ids.size()) {
                flush();
            }
            return true;
        };
    const auto seed_target = std::min<uint64_t>(mci_param.seed_count, total);
    const bool check_overtime = inner_search_param.time_cost != nullptr;
    uint64_t seeds = 0;
    bool timed_out = false;
    if (mci_param.seed_inner_ids != nullptr) {
        const auto count = mci_param.seed_inner_ids->size();
        const auto sampled = std::min<uint64_t>(seed_target, count);
        for (uint64_t i = 0; i < sampled; ++i) {
            if (check_overtime and mci_check_overtime(inner_search_param, ctx)) {
                timed_out = true;
                break;
            }
            const auto offset = sampled == count ? i : i * count / sampled;
            const int predicate_status =
                offset < validated_seed_prefix                                ? 1
                : offset == validated_seed_prefix and rejected_seed_predicate ? -1
                                                                              : 0;
            seeds +=
                try_visit((*mci_param.seed_inner_ids)[offset], 1, false, predicate_status) ? 1 : 0;
        }
    } else {
        for (InnerIdType id = 0; id < total and seeds < seed_target; ++id) {
            if (check_overtime and mci_check_overtime(inner_search_param, ctx)) {
                timed_out = true;
                break;
            }
            seeds += try_visit(id, 1) ? 1 : 0;
        }
    }
    flush();
    const bool exhaustive =
        mci_param.enumerated_valid_count != 0 and seeds >= mci_param.enumerated_valid_count;
    if (timed_out or exhaustive or mci_param.depth_limit <= 1 or mci_param.hops_limit == 0) {
        return finish(0);
    }
    auto& visited_cliques = scratch.Get().visited_cliques;
    auto& packed = scratch.Get().packed;
    visited_cliques.Reset(view.total_clique_count);
    const bool use_packed = mci_param.packed_filter and
                            (mci_param.valid_inner_ids != nullptr or valid_bitmap != nullptr);
    if (use_packed) {
        packed.Build(total, valid_bitmap, mci_param.valid_inner_ids, mci_param.valid_inner_count);
    }
    uint32_t hops = 0;
    uint64_t idle = 0;
    while (not timed_out and not exhaustive and hops < mci_param.hops_limit) {
        if (check_overtime and mci_check_overtime(inner_search_param, ctx)) {
            break;
        }
        // Seed scoring and every preceding parent have already flushed their batches.
        auto* candidate = candidates.GetClosestUnexpanded();
        if (candidate == nullptr) {
            break;
        }
        // Copy before inserts can relocate/replace candidate storage.
        const auto id = candidate->inner_id;
        const auto depth = candidate->depth;
        if (depth >= mci_param.depth_limit) {
            continue;
        }
        const auto accepted_before = accepted;
        uint64_t considered = 0;
        view.ForEachNodeClique(id, [&](InnerIdType cid) {
            if (mci_param.activation_cap != 0 and considered++ >= mci_param.activation_cap) {
                return false;
            }
            if (cid >= view.total_clique_count or visited_cliques.Get(cid)) {
                return true;
            }
            visited_cliques.Set(cid);
            ++hops;
            if (use_packed) {
                auto visit_span = [&](const InnerIdType* members, uint64_t count) {
                    for (auto member : packed.Filter(members, count, total)) {
                        // try_visit checks liveness on mutable rows before invoking any predicate.
                        try_visit(member, depth + 1, true);
                    }
                };
                if (view.static_csr) {
                    const auto begin = view.p_maxc[cid];
                    const auto count = view.p_maxc[cid + 1] - begin;
                    visit_span(view.maxcs + begin, count);
                } else {
                    view.ForEachMemberSpan(cid, visit_span);
                }
            } else {
                view.ForEachMember(cid, [&](InnerIdType member) { try_visit(member, depth + 1); });
            }
            return hops < mci_param.hops_limit;
        });
        // All distances of this parent must be visible before choosing the next parent.
        flush();
        idle = accepted == accepted_before ? idle + 1 : 0;
        if (mci_param.expansion_idle_window != 0 and idle >= mci_param.expansion_idle_window) {
            break;
        }
    }

    return finish(hops);
}

}  // namespace

MCISearcher::MCISearcher(const IndexCommonParam& common_param)
    : allocator_(common_param.allocator_.get()) {
}

DistHeapPtr
MCISearcher::Search(const CliqueDataCellPtr& cliques,
                    const FlattenInterfacePtr& flatten,
                    const void* query,
                    const InnerSearchParam& inner_search_param,
                    const MCISearcherParam& mci_param,
                    QueryContext* ctx) const {
    auto* alloc = select_query_allocator(ctx, allocator_);
    const auto candidate_limit =
        std::max<int64_t>(inner_search_param.topk, static_cast<int64_t>(inner_search_param.ef));
    const auto total = flatten != nullptr ? static_cast<InnerIdType>(flatten->TotalCount()) : 0;
    CliqueDataCellSearchView view;
    if (cliques == nullptr or query == nullptr or total == 0 or
        not cliques->TryGetSearchView(total, view)) {
        return DistanceHeap::MakeInstanceBySize<true, true>(alloc, candidate_limit);
    }
    const bool use_raw_float = mci_param.precise_vectors != nullptr and mci_param.dim > 0 and
                               mci_param.precise_vector_stride >= mci_param.dim;
    if (mci_param.used_precise_float_csr != nullptr) {
        *mci_param.used_precise_float_csr = use_raw_float;
    }
    if (use_raw_float) {
        return search_clique_view<true>(view,
                                        flatten,
                                        mci_param.precise_vectors,
                                        static_cast<const float*>(query),
                                        mci_param.dim,
                                        mci_param.precise_vector_stride,
                                        mci_param.metric,
                                        total,
                                        inner_search_param,
                                        mci_param,
                                        ctx,
                                        alloc);
    }
    return search_clique_view<false>(view,
                                     flatten,
                                     nullptr,
                                     static_cast<const float*>(query),
                                     mci_param.dim,
                                     mci_param.precise_vector_stride,
                                     mci_param.metric,
                                     total,
                                     inner_search_param,
                                     mci_param,
                                     ctx,
                                     alloc);
}

}  // namespace vsag
