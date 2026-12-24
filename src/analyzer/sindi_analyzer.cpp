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

#include "sindi_analyzer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <queue>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "analyze_io.h"
#include "analyze_options.h"
#include "simd/fp16_simd.h"
#include "utils/search_threshold.h"
#include "utils/sparse_vector_transform.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

constexpr int64_t K_ANALYZE_DEFAULT_TOPK = 10;
constexpr uint64_t K_ANALYZE_BASE_SAMPLE_LIMIT = 10;
constexpr uint64_t K_ANALYZE_DOC_SAMPLE_LIMIT = 100000;
constexpr float K_ANALYZE_EPSILON = 1e-6F;

bool
is_sq8_value_quantization(SparseValueQuantizationType type) {
    return type == SparseValueQuantizationType::SQ8;
}

JsonType
make_skip_json(const std::string& reason) {
    JsonType json;
    json["skipped_reason"].SetString(reason);
    return json;
}

float
calculate_percentile(const std::vector<float>& sorted_values, float percentile) {
    if (sorted_values.empty()) {
        return 0.0F;
    }
    float index = percentile * static_cast<float>(sorted_values.size() - 1);
    auto lower = static_cast<size_t>(std::floor(index));
    auto upper = static_cast<size_t>(std::ceil(index));
    if (lower == upper) {
        return sorted_values[lower];
    }
    float weight = index - static_cast<float>(lower);
    return sorted_values[lower] * (1.0F - weight) + sorted_values[upper] * weight;
}

JsonType
make_distribution_stats_from_sorted(const std::vector<float>& sorted_values) {
    JsonType json;
    if (sorted_values.empty()) {
        json["mean"].SetFloat(0.0F);
        json["max"].SetFloat(0.0F);
        json["p95"].SetFloat(0.0F);
        json["p99"].SetFloat(0.0F);
        return json;
    }

    float sum = std::accumulate(sorted_values.begin(), sorted_values.end(), 0.0F);
    json["mean"].SetFloat(sum / static_cast<float>(sorted_values.size()));
    json["max"].SetFloat(sorted_values.back());
    json["p95"].SetFloat(calculate_percentile(sorted_values, 0.95F));
    json["p99"].SetFloat(calculate_percentile(sorted_values, 0.99F));
    return json;
}

JsonType
make_distribution_stats(const std::vector<float>& values) {
    auto sorted_values = values;
    std::sort(sorted_values.begin(), sorted_values.end());
    return make_distribution_stats_from_sorted(sorted_values);
}

void
release_sparse_vector(Allocator* allocator, SparseVector* vector) {
    if (vector == nullptr || allocator == nullptr) {
        return;
    }
    if (vector->ids_ != nullptr) {
        allocator->Deallocate(vector->ids_);
        vector->ids_ = nullptr;
    }
    if (vector->vals_ != nullptr) {
        allocator->Deallocate(vector->vals_);
        vector->vals_ = nullptr;
    }
    vector->len_ = 0;
}

void
copy_sparse_vector(const SparseVector& source, SparseVector* target, Allocator* allocator) {
    target->len_ = source.len_;
    target->ids_ = nullptr;
    target->vals_ = nullptr;
    if (source.len_ == 0 || allocator == nullptr) {
        return;
    }
    auto bytes = sizeof(uint32_t) * static_cast<size_t>(source.len_);
    target->ids_ = static_cast<uint32_t*>(allocator->Allocate(bytes));
    std::copy(source.ids_, source.ids_ + source.len_, target->ids_);
    target->vals_ =
        static_cast<float*>(allocator->Allocate(sizeof(float) * static_cast<size_t>(source.len_)));
    std::copy(source.vals_, source.vals_ + source.len_, target->vals_);
}

float
get_sparse_distance(const SparseVector& query, const SparseVector& base) {
    if ((query.len_ == 0U) || (base.len_ == 0U)) {
        return 1.F;
    }
    float dot = 0.0F;
    // Build pruning emits terms in descending weight order, whereas CSR usually uses ID order.
    if (!std::is_sorted(query.ids_, query.ids_ + query.len_) ||
        !std::is_sorted(base.ids_, base.ids_ + base.len_)) {
        std::unordered_map<uint32_t, float> weights;
        for (uint32_t i = 0; i < query.len_; ++i) {
            weights[query.ids_[i]] = query.vals_[i];
        }
        for (uint32_t i = 0; i < base.len_; ++i) {
            auto it = weights.find(base.ids_[i]);
            if (it != weights.end()) {
                dot += it->second * base.vals_[i];
            }
        }
        return 1.F - dot;
    }
    uint32_t query_idx = 0;
    uint32_t base_idx = 0;
    while (query_idx < query.len_ && base_idx < base.len_) {
        if (query.ids_[query_idx] < base.ids_[base_idx]) {
            ++query_idx;
        } else if (query.ids_[query_idx] > base.ids_[base_idx]) {
            ++base_idx;
        } else {
            dot += query.vals_[query_idx] * base.vals_[base_idx];
            ++query_idx;
            ++base_idx;
        }
    }
    return 1.0F - dot;
}

DatasetPtr
make_single_query_dataset(const SparseVector* query) {
    auto dataset = Dataset::Make();
    dataset->NumElements(1)->SparseVectors(query)->Owner(false);
    return dataset;
}

void
set_skip_metrics(JsonType& stats, const std::string& reason) {
    stats["recall_base"].SetJson(make_skip_json(reason));
    stats["doc_prune_bias_mean"].SetJson(make_skip_json(reason));
    stats["doc_prune_inversion_count_rate"].SetJson(make_skip_json(reason));
    stats["doc_prune_recall"].SetJson(make_skip_json(reason));
    stats["quantization_bias_ratio"].SetJson(make_skip_json(reason));
    stats["quantization_inversion_count_rate"].SetJson(make_skip_json(reason));
    stats["quantization_recall"].SetJson(make_skip_json(reason));
}

int64_t
resolve_candidate_count(const SINDIV2SearchParameter& search_param, int64_t topk) {
    if (!search_param.legacy_search && (search_param.n_candidate == 0U)) {
        return SPARSE_AMPLIFICATION_FACTOR * topk;
    }
    return std::max<int64_t>(search_param.n_candidate, topk);
}

}  // namespace

std::vector<std::pair<float, int64_t>>
SINDIAnalyzer::collect_coarse_candidates(const SparseVector& query,
                                         const SINDIV2SearchParameter& search_param,
                                         int64_t candidate_count) const {
    std::shared_lock rlock(sindi_->global_mutex_);
    std::vector<std::pair<float, int64_t>> coarse_candidates;
    if (candidate_count <= 0 || query.len_ == 0) {
        return coarse_candidates;
    }

    SparseVector effective_query = query;
    Vector<uint32_t> tmp_ids(sindi_->allocator_);
    Vector<float> tmp_vals(sindi_->allocator_);
    if (sindi_->remap_term_ids_) {
        effective_query = sindi_->remap_sparse_vector_for_query(query, tmp_ids, tmp_vals);
        if (effective_query.len_ == 0) {
            return coarse_candidates;
        }
    }

    InnerSearchParam inner_param;
    inner_param.ef = candidate_count;
    inner_param.topk = candidate_count;
    inner_param.is_inner_id_allowed = sindi_->label_table_->GetDeletedIdsFilter();
    MaxHeap heap(sindi_->allocator_);
    auto computer = std::make_shared<SparseTermComputer>(effective_query,
                                                         search_param,
                                                         sindi_->allocator_,
                                                         sindi_->term_datacell_->GetWindowCount());
    const bool use_term_lists_heap_insert = sindi_->UseTermListsHeapInsert(search_param);

    Vector<float> dists(sindi_->window_size_, 0.0F, sindi_->allocator_);
    SindiQueryContext query_context(sindi_->allocator_);
    Vector<uint32_t> query_terms(sindi_->allocator_);
    while (computer->HasNextTerm()) {
        query_terms.push_back(computer->GetTerm(computer->NextTermIter()));
    }
    computer->ResetTerm();
    query_context.query_term_buffers =
        sindi_->term_datacell_->LoadQueryTermBuffers(query_terms, sindi_->allocator_);
    for (int64_t cur = 0; cur < static_cast<int64_t>(sindi_->term_datacell_->GetWindowCount());
         ++cur) {
        auto window_start_id = static_cast<uint32_t>(cur * sindi_->window_size_);
        std::fill(dists.begin(), dists.end(), 0.0F);
        sindi_->term_datacell_->QueryWindow(dists.data(),
                                            static_cast<uint32_t>(cur),
                                            computer,
                                            use_term_lists_heap_insert,
                                            query_context);
        if (use_term_lists_heap_insert) {
            sindi_->term_datacell_->InsertHeapByWindow(dists.data(),
                                                       static_cast<uint32_t>(cur),
                                                       computer,
                                                       heap,
                                                       inner_param,
                                                       window_start_id,
                                                       KNN_SEARCH,
                                                       inner_param.is_inner_id_allowed != nullptr,
                                                       query_context);
        } else {
            const auto remaining = static_cast<uint64_t>(sindi_->cur_element_count_) -
                                   static_cast<uint64_t>(window_start_id);
            const auto window_document_count =
                static_cast<uint32_t>(std::min<uint64_t>(sindi_->window_size_, remaining));
            sindi_->term_datacell_->InsertHeapByDists(dists.data(),
                                                      window_document_count,
                                                      heap,
                                                      inner_param,
                                                      window_start_id,
                                                      KNN_SEARCH,
                                                      inner_param.is_inner_id_allowed != nullptr);
        }
    }

    coarse_candidates.resize(heap.size());
    for (int64_t idx = static_cast<int64_t>(heap.size()) - 1; idx >= 0; --idx) {
        coarse_candidates[idx] = {1.0F + heap.top().first,
                                  sindi_->label_table_->GetLabelById(heap.top().second)};
        heap.pop();
    }
    return coarse_candidates;
}

std::vector<std::pair<float, int64_t>>
SINDIAnalyzer::rerank_candidates(const SparseVector& query,
                                 const std::vector<std::pair<float, int64_t>>& coarse_candidates,
                                 int64_t topk) const {
    std::vector<std::pair<float, int64_t>> reranked;
    if (not sindi_->use_reorder_ || coarse_candidates.empty() || topk <= 0) {
        return reranked;
    }
    reranked.reserve(coarse_candidates.size());
    for (const auto& coarse : coarse_candidates) {
        auto exact_dist = calculate_exact_distance_by_label(query, coarse.second);
        reranked.emplace_back(exact_dist, coarse.second);
    }
    std::sort(reranked.begin(), reranked.end());
    if (static_cast<int64_t>(reranked.size()) > topk) {
        reranked.resize(static_cast<size_t>(topk));
    }
    return reranked;
}

bool
SINDIAnalyzer::get_original_sparse_vector_by_inner_id(InnerIdType inner_id,
                                                      SparseVector* data,
                                                      Allocator* specified_allocator,
                                                      const DatasetPtr& base_dataset) const {
    Allocator* allocator =
        specified_allocator != nullptr ? specified_allocator : sindi_->allocator_;
    if (allocator == nullptr) {
        return false;
    }
    if (sindi_->use_reorder_ && !base_dataset) {
        sindi_->GetSparseVectorByInnerId(inner_id, data, allocator);
        return true;
    }
    if (base_dataset == nullptr || base_dataset->GetSparseVectors() == nullptr ||
        inner_id >= base_dataset->GetNumElements()) {
        return false;
    }
    copy_sparse_vector(base_dataset->GetSparseVectors()[inner_id], data, allocator);
    return true;
}

float
SINDIAnalyzer::calculate_exact_distance_by_label(const SparseVector& query,
                                                 int64_t label,
                                                 const DatasetPtr& base_dataset,
                                                 float* pruned_distance) const {
    auto inner_id = sindi_->label_table_->GetIdByLabel(label);
    SparseVector original{};
    if (not get_original_sparse_vector_by_inner_id(
            inner_id, &original, sindi_->allocator_, base_dataset)) {
        return std::numeric_limits<float>::max();
    }
    auto distance = get_sparse_distance(query, original);
    if (pruned_distance != nullptr) {
        Vector<std::pair<uint32_t, float>> terms(sindi_->allocator_);
        Vector<uint32_t> ids(sindi_->allocator_);
        Vector<float> values(sindi_->allocator_);
        *pruned_distance = get_sparse_distance(
            query, sindi_->sort_and_prune_sparse_vector_for_build(original, terms, ids, values));
    }
    release_sparse_vector(sindi_->allocator_, &original);
    return distance;
}

std::string
SINDIAnalyzer::generated_reference(const DatasetPtr& base_dataset) const {
    if (base_dataset != nullptr and base_dataset->GetSparseVectors() != nullptr) {
        return analysis_reference::kExact;
    }
    // Without a supplied base the reference is decoded from the rerank storage, which is only
    // lossless for fp32; fp16 and dmq8 rerank codes give an approximate reference.
    return sindi_->rerank_type_ == SPARSE_RERANK_TYPE_FP32 ? analysis_reference::kExact
                                                           : analysis_reference::kApproximate;
}

DatasetPtr
SINDIAnalyzer::calculate_ground_truth(const DatasetPtr& query_dataset,
                                      int64_t topk,
                                      const DatasetPtr& base_dataset,
                                      float& doc_recall) const {
    if (query_dataset == nullptr || query_dataset->GetSparseVectors() == nullptr || topk <= 0) {
        return nullptr;
    }
    if (not sindi_->use_reorder_ &&
        (base_dataset == nullptr || base_dataset->GetSparseVectors() == nullptr)) {
        return nullptr;
    }

    auto query_count = query_dataset->GetNumElements();
    auto base_count = base_dataset == nullptr ? sindi_->cur_element_count_.load()
                                              : base_dataset->GetNumElements();
    auto effective_topk = std::min<int64_t>(topk, sindi_->GetNumElements());
    if (effective_topk <= 0) {
        return nullptr;
    }

    CHECK_ARGUMENT(static_cast<uint64_t>(query_count) <=
                       std::numeric_limits<size_t>::max() / sizeof(int64_t) / effective_topk,
                   "ground truth is too large");
    auto* ids = static_cast<int64_t*>(sindi_->allocator_->Allocate(
        sizeof(int64_t) * static_cast<size_t>(query_count) * effective_topk));
    auto ground_truth = Dataset::Make();
    ground_truth->NumElements(query_count)
        ->Dim(effective_topk)
        ->Ids(ids)
        ->Owner(true, sindi_->allocator_);
    auto* distances = static_cast<float*>(sindi_->allocator_->Allocate(
        sizeof(float) * static_cast<size_t>(query_count) * effective_topk));
    ground_truth->Distances(distances);
    // Compare top-k before and after document pruning, without quantization or query pruning.
    Vector<std::pair<uint32_t, float>> terms(sindi_->allocator_);
    Vector<uint32_t> pruned_ids(sindi_->allocator_);
    Vector<float> values(sindi_->allocator_);
    uint64_t matches = 0;
    for (int64_t query_idx = 0; query_idx < query_count; ++query_idx) {
        std::priority_queue<std::pair<float, int64_t>> heap;
        std::priority_queue<std::pair<float, int64_t>> pruned_heap;
        const auto& query = query_dataset->GetSparseVectors()[query_idx];
        for (int64_t base_idx = 0; base_idx < base_count; ++base_idx) {
            if ((sindi_->GetNumberRemoved() != 0) && sindi_->label_table_->IsRemoved(base_idx)) {
                continue;
            }
            SparseVector original{};
            const SparseVector* base_vector = nullptr;
            if (base_dataset != nullptr && base_dataset->GetSparseVectors() != nullptr) {
                base_vector = base_dataset->GetSparseVectors() + base_idx;
            } else {
                sindi_->GetSparseVectorByInnerId(base_idx, &original, sindi_->allocator_);
                base_vector = &original;
            }

            auto label = sindi_->label_table_->GetLabelById(base_idx);
            const auto exact = get_sparse_distance(query, *base_vector);
            heap.emplace(exact, label);
            if (sindi_->doc_prune_ratio_ > 0) {
                auto pruned = sindi_->sort_and_prune_sparse_vector_for_build(
                    *base_vector, terms, pruned_ids, values);
                pruned_heap.emplace(get_sparse_distance(query, pruned), label);
                if (static_cast<int64_t>(pruned_heap.size()) > effective_topk) {
                    pruned_heap.pop();
                }
            }
            if (static_cast<int64_t>(heap.size()) > effective_topk) {
                heap.pop();
            }
            release_sparse_vector(sindi_->allocator_, &original);
        }

        std::unordered_set<int64_t> retained;
        while (!pruned_heap.empty()) {
            retained.insert(pruned_heap.top().second);
            pruned_heap.pop();
        }
        for (int64_t rank = effective_topk - 1; rank >= 0; --rank) {
            auto offset = static_cast<size_t>(query_idx) * effective_topk + rank;
            ids[offset] = heap.top().second;
            matches += static_cast<uint64_t>(sindi_->doc_prune_ratio_ == 0 ||
                                             retained.contains(ids[offset]));
            distances[offset] = heap.top().first;
            heap.pop();
        }
    }

    doc_recall =
        static_cast<float>(static_cast<double>(matches) / (static_cast<double>(query_count) *
                                                           static_cast<double>(effective_topk)));
    return ground_truth;
}

namespace {

JsonType
parse_sindi_search_json(const std::string& params_str) {
    JsonType json;
    if (params_str.empty() || params_str == "default") {
        json[INDEX_SINDI].SetJson(JsonType());
        return json;
    }
    json = JsonType::Parse(params_str);
    if (not json.Contains(INDEX_SINDI)) {
        json[INDEX_SINDI].SetJson(JsonType());
    }
    return json;
}

void
check_base_dataset_for_analyze(const DatasetPtr& base_dataset, int64_t expected_count) {
    CHECK_ARGUMENT(base_dataset != nullptr, "SINDI analyze requires valid sparse base dataset");
    CHECK_ARGUMENT(base_dataset->GetSparseVectors() != nullptr,
                   "SINDI analyze requires valid sparse base dataset");
    CHECK_ARGUMENT(base_dataset->GetNumElements() == expected_count,
                   "SINDI analyze base dataset count mismatch with index element count");
}

float
calculate_recall(const int64_t* result_ids,
                 int64_t result_dim,
                 const int64_t* gt_ids,
                 int64_t topk) {
    if (topk == 0) {
        return 0.0F;
    }
    std::unordered_set<int64_t> gt_set;
    gt_set.reserve(static_cast<size_t>(topk));
    for (int64_t i = 0; i < topk; ++i) {
        gt_set.insert(gt_ids[i]);
    }
    int64_t hit_count = 0;
    for (int64_t i = 0; i < result_dim; ++i) {
        if (gt_set.count(result_ids[i]) != 0) {
            ++hit_count;
        }
    }
    return static_cast<float>(hit_count) / static_cast<float>(topk);
}

float
calculate_candidate_recall(const std::vector<std::pair<float, int64_t>>& candidates,
                           const int64_t* gt_ids,
                           int64_t topk,
                           int64_t candidate_limit) {
    auto count = static_cast<int64_t>(candidates.size());
    if (candidate_limit >= 0) {
        count = std::min(count, candidate_limit);
    }
    std::vector<int64_t> candidate_ids;
    candidate_ids.reserve(static_cast<size_t>(count));
    for (int64_t idx = 0; idx < count; ++idx) {
        candidate_ids.push_back(candidates[idx].second);
    }
    return calculate_recall(candidate_ids.data(), count, gt_ids, topk);
}

}  // namespace

// Walk each posting once. In particular, never reconstruct one full disk
// vocabulary per sampled document just to count its retained terms.
void
SINDIAnalyzer::collect_structure(JsonType& stats, const DatasetPtr& base_dataset) const {
    std::shared_lock rlock(sindi_->global_mutex_);
    const auto& cell = sindi_->term_datacell_;
    const auto windows = cell->GetWindowCount();
    std::vector<float> counts(windows, 0);
    std::vector<float> ratios(windows, 0);
    std::vector<float> lengths;
    std::vector<uint32_t> retained;
    if (sindi_->use_reorder_ || base_dataset) {
        retained.resize(sindi_->cur_element_count_.load());
    }
    auto visit = [&](uint32_t window, const uint16_t* ids, uint32_t count) {
        if (count == 0) {
            return;
        }
        ++counts[window];
        lengths.push_back(static_cast<float>(count));
        if (!retained.empty()) {
            const auto offset = static_cast<uint64_t>(window) * sindi_->window_size_;
            for (uint32_t i = 0; i < count; ++i) {
                CHECK_ARGUMENT(offset + ids[i] < retained.size(), "invalid SINDI posting");
                ++retained[offset + ids[i]];
            }
        }
    };
    if (auto compact = std::dynamic_pointer_cast<ImmutableSindiTermDataCell>(cell)) {
        for (uint32_t w = 0; w < windows; ++w) {
            const auto& window = compact->GetWindows()[w];
            for (uint64_t t = 1; t < window.offsets.size(); ++t) {
                const auto begin = window.offsets[t - 1];
                const auto count = window.offsets[t] - begin;
                if (count != 0U) {
                    visit(w, window.id_payloads.data() + begin, count);
                }
            }
            ratios[w] =
                counts[w] / static_cast<float>(std::max<uint64_t>(1, window.offsets.size() - 1));
        }
    } else if (auto memory = std::dynamic_pointer_cast<MutableSindiTermDataCell>(cell)) {
        for (uint32_t w = 0; w < windows; ++w) {
            const auto& window = memory->GetWindow(w);
            for (uint64_t t = 0; t < window.term_sizes_.size(); ++t) {
                if (window.term_sizes_[t] != 0U) {
                    visit(w, window.term_ids_[t]->data(), window.term_sizes_[t]);
                }
            }
            ratios[w] = counts[w] / static_cast<float>(std::max(1U, window.term_capacity_));
        }
    } else {
        const auto dictionary = cell->GetTermDictCount();
        Vector<uint32_t> terms(sindi_->allocator_);
        for (uint32_t t = 0; t < dictionary; ++t) {
            terms.push_back(t);
            if (terms.size() < 32 && t + 1 < dictionary) {
                continue;
            }
            auto buffers = cell->LoadQueryTermBuffers(terms, sindi_->allocator_);
            for (const auto& entry : buffers) {
                const auto& buffer = entry.second;
                for (uint32_t w = 0; w < windows; ++w) {
                    const auto range = buffer.GetPostingRange(w);
                    if (range.second != 0U) {
                        visit(w, buffer.IdsData() + range.first, range.second);
                    }
                }
            }
            terms.clear();
        }
        for (uint32_t w = 0; w < windows; ++w) {
            ratios[w] = counts[w] / static_cast<float>(std::max(1U, dictionary));
        }
    }

    stats["window_count"].SetUint64(windows);
    auto active = stats["active_term_count"];
    const auto denominator = static_cast<float>(std::max(1U, windows));
    active["mean"].SetFloat(std::accumulate(ratios.begin(), ratios.end(), 0.F) / denominator);
    active["avg_count"].SetFloat(std::accumulate(counts.begin(), counts.end(), 0.F) / denominator);
    active["min"].SetFloat((windows != 0U) ? *std::min_element(ratios.begin(), ratios.end()) : 0.F);
    active["max"].SetFloat((windows != 0U) ? *std::max_element(ratios.begin(), ratios.end()) : 0.F);
    rlock.unlock();
    stats["mean_doc_retained"].SetJson(get_mean_doc_retained(base_dataset, retained));
    if (lengths.empty()) {
        stats["posting_length_distribution"].SetJson(make_skip_json("no non-empty posting lists"));
        return;
    }
    std::sort(lengths.begin(), lengths.end());
    auto distribution = make_distribution_stats_from_sorted(lengths);
    const auto threshold = calculate_percentile(lengths, 0.99F);
    const auto tail = lengths.end() - std::upper_bound(lengths.begin(), lengths.end(), threshold);
    distribution["long_tail_threshold"].SetFloat(threshold);
    distribution["long_tail_mean"].SetFloat(static_cast<float>(tail) /
                                            static_cast<float>(lengths.size()));
    stats["posting_length_distribution"].SetJson(distribution);
}

JsonType
SINDIAnalyzer::calculate_recall_stats(const DatasetPtr& query_dataset,
                                      const DatasetPtr& ground_truth,
                                      const SINDIV2SearchParameter& search_param,
                                      int64_t requested_topk,
                                      const std::string& parameters,
                                      bool need_candidate_recall) const {
    JsonType stats;
    const auto topk = std::min<int64_t>(requested_topk, sindi_->GetNumElements());
    if (query_dataset == nullptr || query_dataset->GetSparseVectors() == nullptr ||
        ground_truth == nullptr || ground_truth->GetIds() == nullptr || topk <= 0) {
        auto skip = make_skip_json("ground truth unavailable");
        stats["recall_query"].SetJson(skip);
        stats["mean_latency_ms"].SetJson(skip);
        stats["doc_prune_recall"].SetJson(skip);
        stats["quantization_recall"].SetJson(skip);
        return stats;
    }

    auto query_count = query_dataset->GetNumElements();
    float recall_sum = 0.0F;
    float candidate_recall_sum = 0.0F;
    int64_t result_count = 0;
    double total_latency_ms = 0.0;
    const bool sq8 = is_sq8_value_quantization(sindi_->sparse_value_quant_type_);
    SINDIV2SearchParameter no_query_prune_param = search_param;
    no_query_prune_param.query_prune_ratio = 0.0F;

    for (int64_t query_idx = 0; query_idx < query_count; ++query_idx) {
        auto single_query =
            make_single_query_dataset(query_dataset->GetSparseVectors() + query_idx);
        auto start = std::chrono::high_resolution_clock::now();
        auto search_result = sindi_->KnnSearch(single_query, requested_topk, parameters, nullptr);
        auto end = std::chrono::high_resolution_clock::now();
        total_latency_ms += std::chrono::duration<double, std::milli>(end - start).count();
        result_count += search_result->GetDim();
        recall_sum += calculate_recall(search_result->GetIds(),
                                       search_result->GetDim(),
                                       ground_truth->GetIds() + query_idx * ground_truth->GetDim(),
                                       topk);

        if (!sq8 && !need_candidate_recall) {
            continue;
        }
        const auto& query = query_dataset->GetSparseVectors()[query_idx];
        auto candidate_count = resolve_candidate_count(no_query_prune_param, requested_topk);
        auto candidates = collect_coarse_candidates(query, no_query_prune_param, candidate_count);
        candidate_recall_sum += calculate_candidate_recall(
            candidates, ground_truth->GetIds() + query_idx * ground_truth->GetDim(), topk, -1);
    }

    auto denominator = static_cast<float>(std::max<int64_t>(1, query_count));
    stats["result_count"].SetInt64(result_count);
    stats["recall_query"].SetFloat(recall_sum / denominator);
    if (need_candidate_recall) {
        stats["doc_prune_recall"].SetFloat(candidate_recall_sum / denominator);
    }
    if (sq8) {
        stats["quantization_recall"].SetFloat(candidate_recall_sum / denominator);
    } else {
        stats["quantization_recall"].SetJson(make_skip_json("quantization disabled"));
    }
    stats["mean_latency_ms"].SetFloat(static_cast<float>(total_latency_ms) / denominator);
    return stats;
}

JsonType
SINDIAnalyzer::calculate_postings_scanned_stats(const DatasetPtr& query_dataset,
                                                const SINDIV2SearchParameter& search_param) const {
    if (query_dataset == nullptr || query_dataset->GetSparseVectors() == nullptr) {
        return make_skip_json("query dataset unavailable");
    }

    std::shared_lock rlock(sindi_->global_mutex_);
    const auto& cell = sindi_->term_datacell_;
    auto memory = std::dynamic_pointer_cast<MutableSindiTermDataCell>(cell);
    auto compact = std::dynamic_pointer_cast<ImmutableSindiTermDataCell>(cell);
    float pruned_term_sum = 0.0F;
    float term_hit_sum = 0.0F;
    float posting_hit_mean_sum = 0.0F;
    uint64_t postings = 0;
    for (int64_t query_idx = 0; query_idx < query_dataset->GetNumElements(); ++query_idx) {
        auto query = query_dataset->GetSparseVectors()[query_idx];
        Vector<uint32_t> ids(sindi_->allocator_);
        Vector<float> values(sindi_->allocator_);
        if (sindi_->remap_term_ids_) {
            query = sindi_->remap_sparse_vector_for_query(query, ids, values);
        }
        if (query.len_ == 0U) {
            continue;
        }
        SparseTermComputer computer(
            query, search_param, sindi_->allocator_, cell->GetWindowCount());
        Vector<uint32_t> terms(sindi_->allocator_);
        while (computer.HasNextTerm()) {
            terms.push_back(computer.GetTerm(computer.NextTermIter()));
        }
        auto buffers = cell->LoadQueryTermBuffers(terms, sindi_->allocator_);
        uint32_t hits = 0;
        for (auto term : terms) {
            uint64_t scanned = 0;
            auto it = buffers.find(term);
            for (uint32_t w = 0; w < cell->GetWindowCount(); ++w) {
                uint32_t count = 0;
                if (memory) {
                    count = memory->GetTermPostingView(term, w).count;
                } else if (compact) {
                    count = compact->GetTermPostingView(term, w).count;
                } else if (it != buffers.end()) {
                    count = it->second.GetPostingRange(w).second;
                }
                scanned += computer.GetTermScanCount(count);
            }
            hits += static_cast<uint32_t>(scanned != 0);
            postings += scanned;
        }
        pruned_term_sum += static_cast<float>(terms.size());
        term_hit_sum += static_cast<float>(hits);
        if (!terms.empty()) {
            posting_hit_mean_sum += static_cast<float>(hits) / static_cast<float>(terms.size());
        }
    }

    JsonType stats;
    auto denominator = static_cast<float>(std::max<int64_t>(1, query_dataset->GetNumElements()));
    stats["query_term_count_after_prune_mean"].SetFloat(pruned_term_sum / denominator);
    stats["query_term_with_posting_mean"].SetFloat(term_hit_sum / denominator);
    stats["posting_count_mean"].SetFloat(static_cast<float>(postings) / denominator);
    stats["posting_hit_mean"].SetFloat(posting_hit_mean_sum / denominator);
    return stats;
}

JsonType
SINDIAnalyzer::get_base_search_stats(const std::string& search_param,
                                     const DatasetPtr& base_dataset) const {
    JsonType stats;
    if (not sindi_->use_reorder_ &&
        (base_dataset == nullptr || base_dataset->GetSparseVectors() == nullptr)) {
        set_skip_metrics(
            stats,
            "requires original base vectors; provide --base_path or rebuild with use_reorder=true");
        return stats;
    }

    std::vector<InnerIdType> sample_ids(static_cast<size_t>(sindi_->cur_element_count_));
    std::iota(sample_ids.begin(), sample_ids.end(), 0);
    if (sindi_->GetNumberRemoved() != 0) {
        std::erase_if(sample_ids, [this](auto id) { return sindi_->label_table_->IsRemoved(id); });
    }
    std::mt19937 rng(47);
    std::shuffle(sample_ids.begin(), sample_ids.end(), rng);

    auto sample_count = std::min<uint64_t>(sample_ids.size(), K_ANALYZE_BASE_SAMPLE_LIMIT);
    if (sample_count == 0) {
        set_skip_metrics(stats, "empty index");
        return stats;
    }

    auto* queries = static_cast<SparseVector*>(
        sindi_->allocator_->Allocate(sizeof(SparseVector) * sample_count));
    for (uint64_t idx = 0; idx < sample_count; ++idx) {
        new (queries + idx) SparseVector{};
        get_original_sparse_vector_by_inner_id(
            sample_ids[idx], queries + idx, sindi_->allocator_, base_dataset);
    }
    auto query_dataset = Dataset::Make();
    query_dataset->SparseVectors(queries)
        ->NumElements(static_cast<int64_t>(sample_count))
        ->Owner(true, sindi_->allocator_)
        ->Dim(sindi_->dim_);

    auto search_json = parse_sindi_search_json(search_param);
    SINDIV2SearchParameter parsed_search_param;
    parsed_search_param.FromJson(search_json);
    const auto sample_topk = std::min<int64_t>(K_ANALYZE_DEFAULT_TOPK, sindi_->GetNumElements());
    float doc_recall = 0;
    auto ground_truth =
        calculate_ground_truth(query_dataset, sample_topk, base_dataset, doc_recall);
    auto recall_stats = calculate_recall_stats(
        query_dataset, ground_truth, parsed_search_param, sample_topk, search_json.Dump(), false);
    if (recall_stats.Contains("recall_query")) {
        stats["recall_base"].SetJson(recall_stats["recall_query"]);
    }
    stats["doc_prune_recall"].SetFloat(doc_recall);
    if (recall_stats.Contains("quantization_recall")) {
        stats["quantization_recall"].SetJson(recall_stats["quantization_recall"]);
    }

    auto quality_stats = calculate_distance_quality_stats(
        query_dataset, parsed_search_param, base_dataset, sample_topk);
    for (const auto& key : {"doc_prune_bias_mean",
                            "doc_prune_inversion_count_rate",
                            "quantization_bias_ratio",
                            "quantization_inversion_count_rate"}) {
        if (quality_stats.Contains(key)) {
            stats[key].SetJson(quality_stats[key]);
        }
    }
    return stats;
}

JsonType
SINDIAnalyzer::get_quantization_range_stats() const {
    if (not is_sq8_value_quantization(sindi_->sparse_value_quant_type_)) {
        return make_skip_json("quantization disabled");
    }
    JsonType stats;
    stats["min_val"].SetFloat(sindi_->quantization_params_->min_val);
    stats["max_val"].SetFloat(sindi_->quantization_params_->max_val);
    stats["diff"].SetFloat(sindi_->quantization_params_->diff);
    return stats;
}

JsonType
SINDIAnalyzer::get_mean_doc_retained(const DatasetPtr& base_dataset,
                                     const std::vector<uint32_t>& lengths) const {
    if (not sindi_->use_reorder_ &&
        (base_dataset == nullptr || base_dataset->GetSparseVectors() == nullptr)) {
        return make_skip_json(
            "requires original base vectors; provide --base_path or rebuild with use_reorder=true");
    }

    std::vector<int64_t> sample_ids(static_cast<size_t>(sindi_->cur_element_count_));
    std::iota(sample_ids.begin(), sample_ids.end(), 0);
    if (sindi_->GetNumberRemoved() != 0) {
        std::erase_if(sample_ids, [this](auto id) { return sindi_->label_table_->IsRemoved(id); });
    }
    std::mt19937 rng(47);
    std::shuffle(sample_ids.begin(), sample_ids.end(), rng);

    auto retained_sample_count = std::min<uint64_t>(sample_ids.size(), K_ANALYZE_DOC_SAMPLE_LIMIT);
    float retained_ratio_sum = 0.0F;
    uint64_t valid_count = 0;
    for (uint64_t idx = 0; idx < retained_sample_count; ++idx) {
        SparseVector original{};
        if (not get_original_sparse_vector_by_inner_id(
                sample_ids[idx], &original, sindi_->allocator_, base_dataset)) {
            continue;
        }
        if (original.len_ > 0) {
            retained_ratio_sum +=
                static_cast<float>(lengths[sample_ids[idx]]) / static_cast<float>(original.len_);
            ++valid_count;
        }
        release_sparse_vector(sindi_->allocator_, &original);
    }

    JsonType stats;
    stats["mean"].SetFloat(valid_count == 0 ? 0.0F
                                            : retained_ratio_sum / static_cast<float>(valid_count));
    return stats;
}

JsonType
SINDIAnalyzer::calculate_distance_quality_stats(const DatasetPtr& query_dataset,
                                                const SINDIV2SearchParameter& search_param,
                                                const DatasetPtr& base_dataset,
                                                int64_t topk) const {
    JsonType stats;
    if (query_dataset == nullptr || query_dataset->GetSparseVectors() == nullptr || topk <= 0) {
        auto skip = make_skip_json("query dataset unavailable");
        stats["doc_prune_bias_mean"].SetJson(skip);
        stats["doc_prune_inversion_count_rate"].SetJson(skip);
        if (is_sq8_value_quantization(sindi_->sparse_value_quant_type_)) {
            stats["quantization_bias_ratio"].SetJson(skip);
            stats["quantization_inversion_count_rate"].SetJson(skip);
        }
        return stats;
    }
    if (not sindi_->use_reorder_ &&
        (base_dataset == nullptr || base_dataset->GetSparseVectors() == nullptr)) {
        auto skip = make_skip_json(
            "requires original base vectors; provide --base_path or rebuild with use_reorder=true");
        stats["doc_prune_bias_mean"].SetJson(skip);
        stats["doc_prune_inversion_count_rate"].SetJson(skip);
        if (is_sq8_value_quantization(sindi_->sparse_value_quant_type_)) {
            stats["quantization_bias_ratio"].SetJson(skip);
            stats["quantization_inversion_count_rate"].SetJson(skip);
        }
        return stats;
    }

    float doc_bias_sum = 0.0F;
    float doc_inversion_rate_sum = 0.0F;
    float quant_bias_sum = 0.0F;
    float quant_inversion_rate_sum = 0.0F;
    auto query_count = query_dataset->GetNumElements();
    auto sampled_query_count = std::min<int64_t>(
        query_count, std::max<int64_t>(1, static_cast<int64_t>(base_sample_size_)));
    SINDIV2SearchParameter no_query_prune_param = search_param;
    no_query_prune_param.query_prune_ratio = 0.0F;
    // Pairwise inversion metrics are quadratic. Bound the diagnostic sample independently of ef.
    constexpr int64_t max_pairs_sample = 500;
    auto candidate_count =
        std::min(max_pairs_sample, resolve_candidate_count(no_query_prune_param, topk));
    int64_t valid_doc_query_count = 0;
    int64_t valid_quant_query_count = 0;

    for (int64_t query_idx = 0; query_idx < sampled_query_count; ++query_idx) {
        const auto& query = query_dataset->GetSparseVectors()[query_idx];
        auto doc_candidates =
            collect_coarse_candidates(query, no_query_prune_param, candidate_count);
        auto doc_count = static_cast<int64_t>(doc_candidates.size());
        std::vector<int64_t> labels;
        labels.reserve(doc_candidates.size());
        for (const auto& candidate : doc_candidates) {
            labels.push_back(candidate.second);
        }
        if (doc_count == 0) {
            continue;
        }
        std::vector<float> pruned_distances(static_cast<size_t>(doc_count));
        {
            ++valid_doc_query_count;
            std::vector<float> exact_distances(static_cast<size_t>(doc_count));

            float query_doc_bias = 0.0F;
            for (int64_t rank = 0; rank < doc_count; ++rank) {
                exact_distances[rank] = calculate_exact_distance_by_label(
                    query, doc_candidates[rank].second, base_dataset, &pruned_distances[rank]);
                query_doc_bias += std::abs(pruned_distances[rank] - exact_distances[rank]) /
                                  std::max(std::abs(exact_distances[rank]), K_ANALYZE_EPSILON);
            }
            doc_bias_sum += query_doc_bias / static_cast<float>(doc_count);

            int64_t doc_pair_count = 0;
            int64_t doc_inversion_count = 0;
            for (int64_t left = 0; left < doc_count; ++left) {
                for (int64_t right = left + 1; right < doc_count; ++right) {
                    auto exact_diff = exact_distances[left] - exact_distances[right];
                    auto pruned_diff = pruned_distances[left] - pruned_distances[right];
                    if (std::abs(exact_diff) > K_ANALYZE_EPSILON &&
                        std::abs(pruned_diff) > K_ANALYZE_EPSILON) {
                        ++doc_pair_count;
                        if ((exact_diff < 0.0F) != (pruned_diff < 0.0F)) {
                            ++doc_inversion_count;
                        }
                    }
                }
            }
            doc_inversion_rate_sum +=
                doc_pair_count == 0
                    ? 0.0F
                    : static_cast<float>(doc_inversion_count) / static_cast<float>(doc_pair_count);
        }

        if (not is_sq8_value_quantization(sindi_->sparse_value_quant_type_)) {
            continue;
        }
        auto decoded = sindi_->CalcDistancesById(
            make_single_query_dataset(&query), labels.data(), doc_count, false);
        const auto* quantized_distances = decoded->GetDistances();
        const auto quant_count = doc_count;
        ++valid_quant_query_count;
        float query_quant_bias = 0.0F;
        for (int64_t rank = 0; rank < quant_count; ++rank) {
            query_quant_bias += std::abs(quantized_distances[rank] - pruned_distances[rank]) /
                                std::max(std::abs(pruned_distances[rank]), K_ANALYZE_EPSILON);
        }
        quant_bias_sum += query_quant_bias / static_cast<float>(quant_count);

        int64_t quant_pair_count = 0;
        int64_t quant_inversion_count = 0;
        for (int64_t left = 0; left < quant_count; ++left) {
            for (int64_t right = left + 1; right < quant_count; ++right) {
                auto pruned_diff = pruned_distances[left] - pruned_distances[right];
                auto quant_diff = quantized_distances[left] - quantized_distances[right];
                if (std::abs(pruned_diff) > K_ANALYZE_EPSILON &&
                    std::abs(quant_diff) > K_ANALYZE_EPSILON) {
                    ++quant_pair_count;
                    if ((pruned_diff < 0.0F) != (quant_diff < 0.0F)) {
                        ++quant_inversion_count;
                    }
                }
            }
        }
        quant_inversion_rate_sum +=
            quant_pair_count == 0
                ? 0.0F
                : static_cast<float>(quant_inversion_count) / static_cast<float>(quant_pair_count);
    }

    auto doc_denominator = static_cast<float>(std::max<int64_t>(1, valid_doc_query_count));
    stats["doc_prune_bias_mean"].SetFloat(doc_bias_sum / doc_denominator);
    stats["doc_prune_inversion_count_rate"].SetFloat(doc_inversion_rate_sum / doc_denominator);
    if (is_sq8_value_quantization(sindi_->sparse_value_quant_type_)) {
        auto quant_denominator = static_cast<float>(std::max<int64_t>(1, valid_quant_query_count));
        stats["quantization_bias_ratio"].SetFloat(quant_bias_sum / quant_denominator);
        stats["quantization_inversion_count_rate"].SetFloat(quant_inversion_rate_sum /
                                                            quant_denominator);
    }
    return stats;
}

JsonType
SINDIAnalyzer::GetStats() {
    std::unique_lock guard(sindi_->mutation_mutex_);
    // Parse once so malformed search params still fail fast, as before.
    parse_sindi_search_json(search_params_);
    auto analyze_options = AnalyzeOptions::Parse(search_params_);
    DatasetPtr base_dataset = nullptr;
    if (not analyze_options.base_path.empty()) {
        auto loaded = LoadSparseCsrDataset(analyze_options.base_path);
        if (not loaded.has_value()) {
            throw VsagException(loaded.error());
        }
        base_dataset = loaded.value();
        check_base_dataset_for_analyze(base_dataset, sindi_->cur_element_count_);
    }

    JsonType stats;
    stats["total_count"].SetUint64(static_cast<uint64_t>(sindi_->cur_element_count_));
    stats["live_count"].SetInt64(sindi_->GetNumElements());
    stats["deleted_count"].SetInt64(sindi_->GetNumberRemoved());
    collect_structure(stats, base_dataset);
    if (is_sq8_value_quantization(sindi_->sparse_value_quant_type_)) {
        stats["quantization_range"].SetJson(get_quantization_range_stats());
    }

    auto default_search_json = parse_sindi_search_json("default");
    default_search_json[INDEX_SINDI][SPARSE_QUERY_PRUNE_RATIO].SetFloat(0.0F);
    default_search_json[INDEX_SINDI][SPARSE_TERM_PRUNE_RATIO].SetFloat(0.0F);
    default_search_json[INDEX_SINDI][SPARSE_N_CANDIDATE].SetInt(500);
    auto default_search_param = default_search_json.Dump();

    auto base_search_stats = get_base_search_stats(default_search_param, base_dataset);
    for (const auto& key : {"recall_base",
                            "doc_prune_recall",
                            "quantization_recall",
                            "doc_prune_bias_mean",
                            "doc_prune_inversion_count_rate",
                            "quantization_bias_ratio",
                            "quantization_inversion_count_rate"}) {
        if (base_search_stats.Contains(key)) {
            stats[key].SetJson(base_search_stats[key]);
        }
    }
    if (stats.Contains("recall_base") and stats["recall_base"].GetInnerJson()->is_number()) {
        SetAnalysisReference(stats, generated_reference(base_dataset));
    }

    return stats;
}

JsonType
SINDIAnalyzer::AnalyzeIndexBySearch(const SearchRequest& request) {
    JsonType stats;
    std::unique_lock guard(sindi_->mutation_mutex_);
    auto search_json = parse_sindi_search_json(request.params_str_);
    auto analyze_options = AnalyzeOptions::Parse(request.params_str_);
    // SINDI consumes every analyze input file but cannot attribute missed recall.
    ReportUnsupportedAnalyzeOptions(
        stats, analyze_options, AnalyzeOptionSupport{true, true, true, ""});
    SINDIV2SearchParameter search_param;
    search_param.FromJson(search_json);

    auto query_dataset = request.query_;
    CHECK_ARGUMENT(query_dataset != nullptr, "query dataset is null");
    CHECK_ARGUMENT(query_dataset->GetSparseVectors() != nullptr,
                   "SINDI analyze requires sparse query dataset");

    CHECK_ARGUMENT(query_dataset->GetNumElements() > 0, "analysis requires at least one query");
    {
        const auto* hosts = query_dataset->GetStringMetadata(SINDI_HOST_METADATA_NAME);
        const auto* host_ids = query_dataset->GetUInt32Metadata(SINDI_LEGACY_HOST_METADATA_NAME);
        const auto* time = query_dataset->GetInt64Metadata(SINDI_PUBLISH_TIME_METADATA_NAME);
        const auto* begin = query_dataset->GetInt64Metadata(SINDI_PUBLISH_TIME_BEGIN_METADATA_NAME);
        const auto* end = query_dataset->GetInt64Metadata(SINDI_PUBLISH_TIME_END_METADATA_NAME);
        // A global top-k reference is not valid for a restricted search or custom scorer.
        if (request.mode_ == SearchMode::RANGE_SEARCH || request.enable_filter_ ||
            request.threshold_.has_value() || search_json.Contains(SEARCH_THRESHOLD) ||
            request.distance_batch_func_ || (hosts != nullptr) || (host_ids != nullptr) ||
            (time != nullptr) || (begin != nullptr) || (end != nullptr)) {
            const std::string reason = "unfiltered KNN reference does not apply to this request";
            ReportUnsupportedAnalyzeOptions(
                stats, analyze_options, AnalyzeOptionSupport{false, false, false, reason});
            stats["recall_query"].SetJson(make_skip_json(reason));
            SetAnalysisReference(stats, analysis_reference::kNone);
            measure_search(stats, request, search_json.Dump());
            return stats;
        }
    }
    auto effective_topk = std::min<int64_t>(request.topk_, sindi_->GetNumElements());
    if (effective_topk <= 0) {
        return stats;
    }

    DatasetPtr base_dataset = nullptr;
    if (not analyze_options.base_path.empty()) {
        auto loaded = LoadSparseCsrDataset(analyze_options.base_path);
        if (not loaded.has_value()) {
            throw VsagException(loaded.error());
        }
        base_dataset = loaded.value();
        check_base_dataset_for_analyze(base_dataset, sindi_->cur_element_count_);
    }

    float doc_recall = 0;
    DatasetPtr ground_truth = nullptr;
    bool has_explicit_groundtruth = not analyze_options.groundtruth_path.empty();
    std::string ground_truth_skip_reason =
        "ground truth unavailable; provide --groundtruth_path or --base_path";
    if (has_explicit_groundtruth) {
        auto loaded = LoadGroundTruth(analyze_options.groundtruth_path);
        if (loaded.has_value()) {
            ground_truth = loaded.value();
        } else {
            logger::warn("{}", loaded.error().message);
        }
    }
    if (ground_truth == nullptr && not has_explicit_groundtruth) {
        ground_truth =
            calculate_ground_truth(query_dataset, effective_topk, base_dataset, doc_recall);
        if (ground_truth == nullptr && not sindi_->use_reorder_ &&
            (base_dataset == nullptr || base_dataset->GetSparseVectors() == nullptr)) {
            ground_truth_skip_reason =
                "ground truth auto-generation skipped because original base vectors are "
                "unavailable; provide --base_path or --groundtruth_path or rebuild with "
                "use_reorder=true";
        }
        if (ground_truth != nullptr and not analyze_options.save_groundtruth_path.empty()) {
            auto saved = SaveGroundTruth(analyze_options.save_groundtruth_path, ground_truth);
            if (not saved.has_value()) {
                logger::warn("{}", saved.error().message);
            }
        }
    }

    bool has_ground_truth = ground_truth != nullptr &&
                            ground_truth->GetNumElements() == query_dataset->GetNumElements() &&
                            ground_truth->GetDim() >= effective_topk;
    if (not has_ground_truth) {
        if (ground_truth) {
            ground_truth_skip_reason = "ground truth row count or top-k does not match the query";
        }
        ground_truth = nullptr;
    }

    float coarse_recall_sum = 0.0F;
    float rerank_recall_sum = 0.0F;
    std::vector<float> last_topk_ranks;

    if (has_ground_truth) {
        auto recall_stats = calculate_recall_stats(query_dataset,
                                                   ground_truth,
                                                   search_param,
                                                   request.topk_,
                                                   search_json.Dump(),
                                                   has_explicit_groundtruth);
        for (const auto& key : {"recall_query",
                                "result_count",
                                "doc_prune_recall",
                                "quantization_recall",
                                "mean_latency_ms"}) {
            if (recall_stats.Contains(key)) {
                stats[key].SetJson(recall_stats[key]);
            }
        }
        if (!has_explicit_groundtruth) {
            stats["doc_prune_recall"].SetFloat(doc_recall);
        } else {
            stats["doc_prune_recall_reference"].SetString("coarse_candidates");
        }
        stats["time_cost_query"].SetJson(recall_stats["mean_latency_ms"]);

        auto quality_stats = calculate_distance_quality_stats(
            query_dataset, search_param, base_dataset, effective_topk);
        for (const auto& key : {"doc_prune_bias_mean",
                                "doc_prune_inversion_count_rate",
                                "quantization_bias_ratio",
                                "quantization_inversion_count_rate"}) {
            if (quality_stats.Contains(key)) {
                stats[key].SetJson(quality_stats[key]);
            }
        }

        for (int64_t query_idx = 0;
             sindi_->use_reorder_ && query_idx < query_dataset->GetNumElements();
             ++query_idx) {
            const auto& query = query_dataset->GetSparseVectors()[query_idx];
            auto candidate_count = resolve_candidate_count(search_param, request.topk_);
            auto coarse_candidates =
                collect_coarse_candidates(query, search_param, candidate_count);
            if (not coarse_candidates.empty()) {
                coarse_recall_sum += calculate_candidate_recall(
                    coarse_candidates,
                    ground_truth->GetIds() + query_idx * ground_truth->GetDim(),
                    effective_topk,
                    effective_topk);
                auto reranked = rerank_candidates(query, coarse_candidates, effective_topk);
                std::vector<int64_t> reranked_ids;
                reranked_ids.reserve(reranked.size());
                std::unordered_map<int64_t, int64_t> coarse_rank;
                for (size_t rank = 0; rank < coarse_candidates.size(); ++rank) {
                    coarse_rank[coarse_candidates[rank].second] = static_cast<int64_t>(rank) + 1;
                }
                int64_t last_rank = 0;
                for (const auto& item : reranked) {
                    reranked_ids.push_back(item.second);
                    last_rank = std::max(last_rank, coarse_rank[item.second]);
                }
                rerank_recall_sum +=
                    calculate_recall(reranked_ids.data(),
                                     static_cast<int64_t>(reranked_ids.size()),
                                     ground_truth->GetIds() + query_idx * ground_truth->GetDim(),
                                     effective_topk);
                last_topk_ranks.push_back(static_cast<float>(last_rank));
            }
        }
    } else {
        auto skip = make_skip_json(ground_truth_skip_reason);
        stats["recall_query"].SetJson(skip);
        stats["mean_latency_ms"].SetJson(skip);
        stats["time_cost_query"].SetJson(skip);
        stats["doc_prune_recall"].SetJson(skip);
        stats["quantization_recall"].SetJson(skip);
        stats["doc_prune_bias_mean"].SetJson(skip);
        stats["doc_prune_inversion_count_rate"].SetJson(skip);
        if (is_sq8_value_quantization(sindi_->sparse_value_quant_type_)) {
            stats["quantization_bias_ratio"].SetJson(skip);
            stats["quantization_inversion_count_rate"].SetJson(skip);
        }
    }

    stats["postings_scanned"].SetJson(
        calculate_postings_scanned_stats(query_dataset, search_param));

    if (sindi_->use_reorder_ && has_ground_truth && not last_topk_ranks.empty()) {
        JsonType reorder_recall;
        reorder_recall["before_reorder_recall_k_at_k"].SetFloat(
            coarse_recall_sum / static_cast<float>(query_dataset->GetNumElements()));
        reorder_recall["after_reorder_recall_k_at_k"].SetFloat(
            rerank_recall_sum / static_cast<float>(query_dataset->GetNumElements()));
        stats["reorder_recall"].SetJson(reorder_recall);
        stats["last_topk_rank_in_heap"].SetJson(make_distribution_stats(last_topk_ranks));
    } else if (sindi_->use_reorder_) {
        stats["reorder_recall"].SetJson(
            make_skip_json("ground truth unavailable for reorder analysis"));
        stats["last_topk_rank_in_heap"].SetJson(
            make_skip_json("ground truth unavailable for reorder analysis"));
    }

    // Preserve V2 latency/count diagnostics even without an exact reference.
    if (!has_ground_truth) {
        measure_search(stats, request, search_json.Dump());
    }
    // A supplied ground-truth file is exact; a generated one depends on the vectors it used.
    std::string reference = analysis_reference::kNone;
    if (has_ground_truth) {
        reference = has_explicit_groundtruth ? analysis_reference::kExact
                                             : generated_reference(base_dataset);
    }
    SetAnalysisReference(stats, reference);
    return stats;
}

void
SINDIAnalyzer::measure_search(JsonType& stats,
                              const SearchRequest& request,
                              const std::string& parameters) const {
    auto single = request;
    single.params_str_ = parameters;
    if (single.mode_ == SearchMode::KNN_SEARCH && !single.threshold_) {
        single.threshold_ = ParseSearchThreshold(parameters);
    }
    const auto& queries = request.query_;
    const auto count = queries->GetNumElements();
    int64_t hits = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < count; ++i) {
        if (count > 1) {
            single.query_ = make_single_query_dataset(queries->GetSparseVectors() + i);
            if (const auto* hosts = queries->GetStringMetadata(SINDI_HOST_METADATA_NAME)) {
                single.query_->StringMetadata(SINDI_HOST_METADATA_NAME, hosts + i);
            }
            if (const auto* ids = queries->GetUInt32Metadata(SINDI_LEGACY_HOST_METADATA_NAME)) {
                single.query_->UInt32Metadata(SINDI_LEGACY_HOST_METADATA_NAME, ids + i);
            }
            for (const auto* key : {SINDI_PUBLISH_TIME_METADATA_NAME,
                                    SINDI_PUBLISH_TIME_BEGIN_METADATA_NAME,
                                    SINDI_PUBLISH_TIME_END_METADATA_NAME}) {
                if (const auto* values = queries->GetInt64Metadata(key)) {
                    single.query_->Int64Metadata(key, values + i);
                }
            }
        }
        hits += sindi_->SearchWithRequest(single)->GetDim();
    }
    const auto elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const auto mean_ms = static_cast<float>(elapsed / static_cast<double>(count));
    stats["time_cost_query"].SetFloat(mean_ms);
    stats["mean_latency_ms"].SetFloat(mean_ms);
    stats["result_count"].SetInt64(hits);
}

}  // namespace vsag
