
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

#include "sindi_v2_boolean.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>

#include "datacell/sindi_datacell_utils.h"
#include "quantization/sparse_quantization/sparse_term_computer.h"
#include "query_context.h"
#include "utils/search_threshold.h"
#include "utils/util_functions.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

using Json = nlohmann::json;

void
check_fields(const Json& object, std::initializer_list<std::string_view> allowed) {
    CHECK_ARGUMENT(object.is_object(), "structured query expects an object");
    for (const auto& item : object.items()) {
        CHECK_ARGUMENT(std::find(allowed.begin(), allowed.end(), item.key()) != allowed.end(),
                       "unknown query field: " + item.key());
    }
}

uint32_t
term_id(const Json& value) {
    const bool valid =
        value.is_number_unsigned() && value.get<uint64_t>() <= std::numeric_limits<uint32_t>::max();
    CHECK_ARGUMENT(valid, "term IDs must be uint32");
    return value.get<uint32_t>();
}

double
parameter(const Json& object, const char* key, double fallback) {
    if (!object.contains(key)) {
        return fallback;
    }
    const auto& value = object.at(key);
    const bool valid =
        value.is_number() && std::isfinite(value.get<double>()) && value.get<double>() >= 0;
    CHECK_ARGUMENT(valid, fmt::format("{} must be finite and non-negative", key));
    return value.get<double>();
}

bool
nonempty_array(const Json& object, const char* key) {
    return object.contains(key) && object.at(key).is_array() && !object.at(key).empty();
}

struct Slot {
    uint64_t begin;
    uint64_t end;
    double weight{1};
    double cap{0};
    double penalty{0};
};

struct Branch {
    uint64_t aux;
    std::vector<Slot> slots;
};

struct Plan {
    // One shared accumulator row per document, with independent AUX columns per branch.
    uint64_t columns{0};
    std::map<uint32_t, std::vector<std::pair<uint64_t, double>>> contributions;
    std::vector<std::vector<uint32_t>> required;
    std::vector<Branch> branches;
    bool wide{false};
    bool keep_inner_product{false};
    double epsilon{0.01};
    bool trace{false};

    void
    AddVector(const Json& terms, uint64_t column, bool auxiliary = false) {
        const bool valid = terms.is_array() && !terms.empty();
        CHECK_ARGUMENT(valid, "expected a nonempty sparse vector");
        for (const auto& pair : terms) {
            const bool valid_pair = pair.is_array() && pair.size() == 2 && pair[1].is_number();
            CHECK_ARGUMENT(valid_pair, "expected [term_id, weight]");
            const auto weight = pair[1].get<double>();
            const bool valid_weight = std::isfinite(weight) && (auxiliary || weight >= 0);
            CHECK_ARGUMENT(valid_weight, "only AUX supports negative weights");
            auto& entries = contributions[term_id(pair[0])];
            const bool unique = entries.empty() || entries.back().first != column;
            CHECK_ARGUMENT(unique, "duplicate term in a query vector");
            entries.emplace_back(column, weight);
        }
    }

    Branch&
    AddBranch(const Json& node) {
        CHECK_ARGUMENT(nonempty_array(node, "slots"), "a branch requires main slots");
        auto& branch = branches.emplace_back(Branch{columns++, {}});
        if (node.contains("aux")) {
            AddVector(node.at("aux"), branch.aux, true);
        }
        return branch;
    }

    Slot
    AddEntities(const Json& node) {
        CHECK_ARGUMENT(nonempty_array(node, "entities"), "each slot requires entities");
        const auto begin = columns;
        for (const auto& entity : node.at("entities")) {
            AddVector(entity, columns++);
        }
        wide |= columns - begin >= 3;
        return Slot{begin, columns};
    }

    void
    ParseAndOr(const Json& expression) {
        const double mu = parameter(expression, "mu", 15);
        const double cap = parameter(expression, "c", 3);
        CHECK_ARGUMENT(cap > 0, "andor_query c must be positive");
        const auto add = [&](const Json& node) {
            auto& branch = AddBranch(node);
            for (const auto& item : node.at("slots")) {
                check_fields(item, {"entities", "weight"});
                auto slot = AddEntities(item);
                slot.cap = cap;
                slot.penalty = mu * parameter(item, "weight", 1);
                branch.slots.push_back(slot);
            }
        };
        if (expression.contains("branches")) {
            check_fields(expression, {"branches", "c", "epsilon", "mu", "trace"});
            CHECK_ARGUMENT(nonempty_array(expression, "branches"), "andor_query requires branches");
            for (const auto& node : expression.at("branches")) {
                check_fields(node, {"slots", "aux"});
                add(node);
            }
        } else {
            check_fields(expression, {"slots", "aux", "c", "epsilon", "mu", "trace"});
            add(expression);
        }
    }

    void
    AddRank(const Json& rank, Branch& branch) {
        check_fields(rank, {"entities", "weight"});
        auto slot = AddEntities(rank);
        slot.weight = parameter(rank, "weight", 1);
        branch.slots.push_back(slot);
    }

    void
    AddGroup(const Json& terms) {
        auto& group = required.emplace_back();
        if (terms.is_array()) {
            CHECK_ARGUMENT(!terms.empty(), "required OR group cannot be empty");
            for (const auto& term : terms) {
                group.push_back(term_id(term));
            }
        } else {
            group.push_back(term_id(terms));
        }
    }

    void
    ParseHardAnd(const Json& expression) {
        // A RANK B keeps the retrieval score of A. B contributes only after truncation.
        if (expression.contains("must_terms")) {
            check_fields(expression, {"must_terms", "rank"});
            CHECK_ARGUMENT(nonempty_array(expression, "must_terms"),
                           "must_terms requires a nonempty array");
            for (const auto& term : expression.at("must_terms")) {
                AddGroup(term);
            }
            keep_inner_product = true;
            if (expression.contains("rank")) {
                auto& branch = branches.emplace_back(Branch{columns++, {}});
                AddRank(expression.at("rank"), branch);
            }
            return;
        }
        // The expanded spelling supplies the entities for rescoring A as well.
        check_fields(expression, {"slots", "aux", "rank", "epsilon", "mu", "trace"});
        const auto mu = parameter(expression, "mu", 1);
        auto& branch = AddBranch(expression);
        for (const auto& node : expression.at("slots")) {
            check_fields(node, {"entities", "match_terms", "soft"});
            auto slot = AddEntities(node);
            if (node.contains("match_terms")) {
                const bool hard = !node.contains("soft") && nonempty_array(node, "match_terms");
                CHECK_ARGUMENT(hard, "hard slots require match_terms and cannot be soft");
                AddGroup(node.at("match_terms"));
            } else if (node.contains("soft")) {
                const auto& soft = node.at("soft");
                check_fields(soft, {"c", "weight"});
                slot.cap = parameter(soft, "c", 3);
                CHECK_ARGUMENT(slot.cap > 0, "soft slot c must be positive");
                slot.penalty = mu * parameter(soft, "weight", 1);
            }
            branch.slots.push_back(slot);
        }
        CHECK_ARGUMENT(!required.empty(), "boolean_query requires a hard slot with match_terms");
        if (expression.contains("rank")) {
            AddRank(expression.at("rank"), branch);
        }
    }

    explicit Plan(const SINDIV2SearchParameter& param) {
        CHECK_ARGUMENT(param.expression.has_value(), "missing structured query");
        const auto& expression = *param.expression->GetInnerJson();
        CHECK_ARGUMENT(expression.is_object(), "expected a query object");
        if (expression.contains("trace")) {
            CHECK_ARGUMENT(expression.at("trace").is_boolean(), "trace must be boolean");
            trace = expression.at("trace").get<bool>();
        }
        epsilon = parameter(expression, "epsilon", 0.01);
        CHECK_ARGUMENT(epsilon > 0, "epsilon must be positive");
        if (param.mode == SINDIV2SearchParameter::Mode::SOFT_AND) {
            ParseAndOr(expression);
        } else {
            ParseHardAnd(expression);
        }
    }

    double
    Score(const double* row, double inner_product) const {
        double best = -std::numeric_limits<double>::infinity();
        for (const auto& branch : branches) {
            double score = keep_inner_product ? inner_product : row[branch.aux];
            for (const auto& slot : branch.slots) {
                const double value = *std::max_element(row + slot.begin, row + slot.end);
                score += slot.weight * value;
                if (slot.penalty > 0) {
                    // Keep signed evidence in the linear score. A negative match earns
                    // no more logarithmic credit than an absent term.
                    score +=
                        slot.penalty * std::log(epsilon + std::clamp(value / slot.cap, 0.0, 1.0));
                }
            }
            const bool valid =
                std::isfinite(score) && std::abs(score) <= std::numeric_limits<float>::max();
            CHECK_ARGUMENT(valid, "invalid structured query score");
            best = std::max(best, score);
        }
        return best;
    }
};

struct Candidate {
    InnerIdType id;
    int64_t label;
    double score;
};

bool
better(const Candidate& a, const Candidate& b) {
    return a.score == b.score ? a.label < b.label : a.score > b.score;
}

void
offer(Vector<Candidate>& heap,
      uint64_t limit,
      const LabelTable& labels,
      InnerIdType id,
      double score) {
    if (heap.size() == limit && score < heap.front().score) {
        return;
    }
    Candidate item{id, labels.GetLabelById(id), score};
    if (heap.size() == limit) {
        if (!better(item, heap.front())) {
            return;
        }
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.pop_back();
    }
    heap.push_back(item);
    std::push_heap(heap.begin(), heap.end(), better);
}

class Postings {
public:
    explicit Postings(const SindiV2BooleanIndex& index)
        : index_(index),
          terms_(index.allocator),
          buffers_(index.allocator),
          stride_(sindi_datacell_utils::GetValueCodeSize(index.encoding)) {
    }

    std::optional<uint32_t>
    Map(uint32_t term) {
        const auto id =
            index_.mapper != nullptr ? index_.mapper->TryMap(term) : std::optional(term);
        if (id) {
            terms_.push_back(*id);
        }
        return id;
    }

    void
    Load() {
        buffers_ = index_.cell.LoadQueryTermBuffers(terms_, index_.allocator);
    }

    [[nodiscard]] SindiTermPostingView
    Get(uint32_t term, uint32_t window) const {
        return index_.cell.GetQueryPosting(term, window, buffers_);
    }

    [[nodiscard]] double
    Value(const SindiTermPostingView& list, uint32_t i) const {
        if (index_.encoding == SparseValueQuantizationType::FP32) {
            float value;
            std::memcpy(&value, list.values + i * sizeof(float), sizeof(value));
            return value;
        }
        return sindi_datacell_utils::DecodeValue(
            list.values + i * stride_, index_.encoding, index_.quantization);
    }

private:
    const SindiV2BooleanIndex& index_;
    Vector<uint32_t> terms_;
    QueryTermBuffers buffers_;
    uint64_t stride_;
};

Vector<Candidate>
select_hard_candidates(const SindiV2BooleanIndex& index,
                       const std::vector<std::vector<uint32_t>>& required,
                       const SparseVector& query,
                       uint64_t limit,
                       const FilterPtr& filter,
                       uint64_t& eligible_count) {
    Postings postings(index);
    Vector<Candidate> heap(index.allocator);
    std::vector<std::vector<uint32_t>> groups;
    for (const auto& terms : required) {
        auto& group = groups.emplace_back();
        for (const auto term : terms) {
            if (auto id = postings.Map(term)) {
                group.push_back(*id);
            }
        }
        if (group.empty()) {
            return heap;
        }
    }
    Vector<std::pair<uint32_t, double>> scoring(index.allocator);
    for (uint32_t i = 0; i < query.len_; ++i) {
        CHECK_ARGUMENT(std::isfinite(query.vals_[i]), "invalid first-stage weight");
        if (query.vals_[i] != 0) {
            if (auto id = postings.Map(query.ids_[i])) {
                scoring.emplace_back(*id, query.vals_[i]);
            }
        }
    }
    postings.Load();
    // Window-local bitmaps keep both the union and the intersection in cache.
    const auto words = (index.window_size + 63) / 64;
    Vector<uint64_t> matched(words, 0, index.allocator);
    Vector<uint64_t> scratch(words, 0, index.allocator);
    Vector<double> scores(index.window_size, 0, index.allocator);
    for (uint32_t window = 0; window < index.cell.GetWindowCount(); ++window) {
        bool any = false;
        for (uint32_t g = 0; g < groups.size(); ++g) {
            auto& bits = g == 0 ? matched : scratch;
            std::fill(bits.begin(), bits.end(), 0);
            any = false;
            for (auto term : groups[g]) {
                const auto list = postings.Get(term, window);
                any |= list.count != 0;
                for (uint32_t i = 0; i < list.count; ++i) {
                    const auto id = list.ids[i];
                    bits[id / 64] |= uint64_t{1} << (id % 64);
                }
            }
            if (g != 0 && any) {
                uint64_t overlap = 0;
                for (uint32_t i = 0; i < words; ++i) {
                    matched[i] &= scratch[i];
                    overlap |= matched[i];
                }
                any = overlap != 0;
            }
            if (!any) {
                break;
            }
        }
        if (!any) {
            continue;
        }
        for (const auto& [term, weight] : scoring) {
            const auto list = postings.Get(term, window);
            for (uint32_t i = 0; i < list.count; ++i) {
                const auto id = list.ids[i];
                if ((matched[id / 64] & (uint64_t{1} << (id % 64))) == 0) {
                    continue;
                }
                scores[id] += weight * postings.Value(list, i);
            }
        }
        for (uint32_t i = 0; i < words; ++i) {
            for (auto bits = matched[i]; bits != 0; bits &= bits - 1) {
                const auto local = i * 64 + __builtin_ctzll(bits);
                const auto id = window * index.window_size + local;
                const auto score = std::exchange(scores[local], 0);
                if (filter && !filter->CheckValid(id)) {
                    continue;
                }
                ++eligible_count;
                offer(heap, limit, index.labels, id, score);
            }
        }
    }
    return heap;
}

// Stage 2 reads each candidate once. Only the forward store is needed here.
void
rerank_vectors(const FlattenInterface& forward,
               const Plan& plan,
               Vector<Candidate>& items,
               Allocator* allocator) {
    Vector<double> row(plan.columns, 0, allocator);
    // Most document terms have no contribution. A small direct lookup skips
    // tree walks on misses. Colliding query terms still use their full IDs.
    std::array<const decltype(plan.contributions)::value_type*, 1024> lookup{};
    for (const auto& entry : plan.contributions) {
        lookup[entry.first % lookup.size()] = &entry;
    }
    for (auto& item : items) {
        std::fill(row.begin(), row.end(), 0);
        SparseVector doc;
        forward.GetSparseVectorByInnerId(item.id, &doc, allocator);
        for (uint32_t i = 0; i < doc.len_; ++i) {
            const auto term = doc.ids_[i];
            const auto* entry = lookup[term % lookup.size()];
            if (entry == nullptr) {
                continue;
            }
            if (entry->first != term) {
                const auto it = plan.contributions.find(term);
                if (it == plan.contributions.end()) {
                    continue;
                }
                entry = &*it;
            }
            for (const auto& [column, weight] : entry->second) {
                row[column] += weight * doc.vals_[i];
            }
        }
        allocator->Deallocate(doc.ids_);
        allocator->Deallocate(doc.vals_);
        item.score = plan.Score(row.data(), item.score);
    }
}

DatasetPtr
finish(Vector<Candidate>& items,
       int64_t k,
       Allocator* allocator,
       const std::optional<float>& threshold,
       const JsonType& report) {
    const auto count = std::min(k, static_cast<int64_t>(items.size()));
    std::partial_sort(items.begin(), items.begin() + count, items.end(), better);
    auto [result, distances, ids] = create_fast_dataset(count, allocator);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = items[i].label;
        distances[i] = 1.0F - static_cast<float>(items[i].score);
    }
    result->Statistics(report.Dump());
    return FilterDatasetByThreshold(result, threshold, allocator, k);
}

DatasetPtr
rerank(Vector<Candidate>& items,
       uint64_t eligible_count,
       const Plan& plan,
       const FlattenInterface& forward,
       int64_t k,
       Allocator* allocator,
       const std::optional<float>& threshold) {
    SearchStatistics stats;
    // "complete" describes distance-counter coverage, not whether the scan ended.
    // Posting accumulation and custom forward scoring bypass those counters.
    stats.complete.store(false, std::memory_order_relaxed);
    auto report = stats.ToJson();
    report["boolean_eligible"].SetUint64(eligible_count);
    report["boolean_candidates"].SetUint64(items.size());
    if (plan.trace) {
        std::sort(items.begin(), items.end(), better);
        auto& trace = (*report.GetInnerJson())["boolean_stage1"];
        trace = Json::array();
        for (const auto& item : items) {
            trace.push_back({item.label, item.score});
        }
    }
    if (!items.empty()) {
        rerank_vectors(forward, plan, items, allocator);
    }
    return finish(items, k, allocator, threshold, report);
}

}  // namespace

std::string
SindiV2BooleanIndex::EmptyStatistics(const SINDIV2SearchParameter& param) {
    const Plan plan(param);
    auto report = SearchStatistics{}.ToJson();
    if (plan.branches.empty()) {
        report["hard_and_eligible"].SetUint64(0);
    } else {
        report["boolean_eligible"].SetUint64(0);
        report["boolean_candidates"].SetUint64(0);
        if (plan.trace) {
            (*report.GetInnerJson())["boolean_stage1"] = Json::array();
        }
    }
    return report.Dump();
}

DatasetPtr
SindiV2BooleanIndex::HardAnd(const SINDIV2SearchParameter& param,
                             const FlattenInterface* forward,
                             const SparseVector& query,
                             int64_t k,
                             const FilterPtr& filter,
                             const std::optional<float>& threshold) const {
    const Plan plan(param);
    const bool rerank_candidates = !plan.branches.empty();
    int64_t limit = k;
    if (rerank_candidates) {
        CHECK_ARGUMENT(forward != nullptr,
                       "ranking requires a forward store built with use_reorder=true");
        limit = param.n_candidate == 0 ? std::max<int64_t>(k, 200) : param.n_candidate;
    }
    uint64_t eligible = 0;
    auto items = select_hard_candidates(*this, plan.required, query, limit, filter, eligible);
    if (rerank_candidates) {
        return rerank(items, eligible, plan, *forward, k, allocator, threshold);
    }
    SearchStatistics stats;
    // Posting intersections are not instrumented as individual distance calls.
    stats.complete.store(false, std::memory_order_relaxed);
    auto report = stats.ToJson();
    report["hard_and_eligible"].SetUint64(eligible);
    return finish(items, k, allocator, threshold, report);
}

DatasetPtr
SindiV2BooleanIndex::SoftAnd(const SINDIV2SearchParameter& param,
                             const SparseVector& query,
                             const FlattenInterface& forward,
                             uint64_t count,
                             int64_t k,
                             const FilterPtr& filter,
                             const std::optional<float>& threshold) const {
    const Plan plan(param);
    const uint64_t limit =
        param.n_candidate == 0
            ? std::clamp<int64_t>(plan.wide ? 1000 : 200, k, SPARSE_AMPLIFICATION_FACTOR * k)
            : param.n_candidate;
    for (uint32_t i = 0; i < query.len_; ++i) {
        CHECK_ARGUMENT(std::isfinite(query.vals_[i]), "invalid first-stage weight");
    }
    // Use the ordinary signed sparse accumulator exactly once per window. No slot
    // intersection or entity scoring occurs until after the global candidate cut.
    auto computer =
        std::make_shared<SparseTermComputer>(query, param, allocator, cell.GetWindowCount());
    SindiQueryContext context(allocator);
    Vector<uint32_t> ids(allocator);
    for (const auto& term : computer->sorted_query_) {
        ids.push_back(term.first);
    }
    context.query_term_buffers = cell.LoadQueryTermBuffers(ids, allocator);
    Vector<float> dists(window_size, 0.0F, allocator);
    Vector<Candidate> heap(allocator);
    uint64_t eligible = 0;
    for (uint32_t window = 0; window < cell.GetWindowCount(); ++window) {
        const uint64_t start = uint64_t{window} * window_size;
        if (start >= count) {
            break;
        }
        const auto size = std::min<uint64_t>(window_size, count - start);
        std::fill_n(dists.begin(), size, 0.0F);
        cell.QueryWindow(dists.data(), window, computer, false, context);
        // Zero overlap is a real score and can outrank a negative match.
        uint32_t local = 0;
        if (!filter) {
            // Check blocks against a snapshot of the heap cutoff. Ties still
            // need the external label, and the cutoff can only improve.
            constexpr uint32_t block = 16;
            for (; local + block <= size; local += block) {
                if (heap.size() == limit) {
                    const auto cutoff = static_cast<float>(-heap.front().score);
                    uint32_t possible = 0;
                    for (uint32_t i = 0; i < block; ++i) {
                        possible |= static_cast<uint32_t>(dists[local + i] <= cutoff);
                    }
                    if (possible == 0) {
                        continue;
                    }
                }
                for (uint32_t i = 0; i < block; ++i) {
                    offer(heap, limit, labels, start + local + i, -dists[local + i]);
                }
            }
            eligible += local;
        }
        for (; local < size; ++local) {
            const auto id = static_cast<InnerIdType>(start + local);
            if (filter && !filter->CheckValid(id)) {
                continue;
            }
            ++eligible;
            offer(heap, limit, labels, id, -dists[local]);
        }
    }
    return rerank(heap, eligible, plan, forward, k, allocator, threshold);
}
}  // namespace vsag
