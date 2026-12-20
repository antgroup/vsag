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

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

#include "json_types.h"
#include "vsag/vsag.h"

using namespace vsag;

namespace {
void
check_statistics(const DatasetPtr& result, bool split_mode) {
    const auto stats = JsonType::Parse(result->GetStatistics());
    const auto routing = stats["simq_coarse_dist_cmp"].GetUint64();
    const auto rerank = stats["dist_cmp"].GetUint64();
    REQUIRE(stats["distance_evaluations_by_phase"]["routing"].GetUint64() == routing);
    REQUIRE(stats["distance_evaluations_by_phase"]["rerank"].GetUint64() == rerank);
    REQUIRE(stats["distance_evaluations"].GetUint64() == routing + rerank);
    const auto backend = stats["distance_evaluations_by_backend"];
    REQUIRE(backend["fp32"].GetUint64() == (split_mode ? routing : routing + rerank));
    if (split_mode) {
        REQUIRE(backend["rabitq"].GetUint64() == rerank);
    }
}
}  // namespace

TEST_CASE("SIMQ split RabitQ public lifecycle", "[simq][split35]") {
    constexpr int64_t dim = 128;
    constexpr int64_t docs = 128;
    constexpr uint32_t tokens = 5;
    constexpr int64_t k = 10;
    std::mt19937 rng(424242);
    std::normal_distribution<float> normal;
    std::vector<float> values((docs + 1) * tokens * dim);
    for (int64_t i = 0; i < (docs + 1) * tokens; ++i) {
        float norm = 0;
        for (int64_t d = 0; d < dim; ++d) {
            auto& v = values[i * dim + d];
            v = normal(rng);
            norm += v * v;
        }
        for (int64_t d = 0; d < dim; ++d) {
            values[i * dim + d] /= std::sqrt(norm);
        }
    }
    std::vector<MultiVector> mvs(docs + 1);
    std::vector<int64_t> labels(docs + 1);
    for (int64_t i = 0; i <= docs; ++i) {
        mvs[i] = MultiVector{tokens, values.data() + i * tokens * dim};
        labels[i] = 1000 + i;
    }
    auto data = [&](int64_t start, int64_t count) {
        return Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->MultiVectorDim(dim)
            ->MultiVectors(mvs.data() + start)
            ->Ids(labels.data() + start)
            ->Owner(false);
    };
    auto parameters = [](const char* coarse, const char* rerank) {
        return fmt::format(
            R"({{"dtype":"float32","metric_type":"ip","dim":128,"index_param":{{)"
            R"("base_io_type":"memory_io","quantization_type":"{}","rerank_quantization_type":"{}",)"
            R"("init_cluster_ratio":0.05,"max_cluster_size":64,"split_start_idx":32,"build_thread_count":2}}}})",
            coarse,
            rerank);
    };
    const auto filter_bits = GENERATE(1, 2, 3, 4);
    CAPTURE(filter_bits);
    auto split_parameters = [&](int bits) {
        auto result = parameters("fp32", "rabitq_split");
        result.insert(
            result.size() - 2,
            fmt::format(
                R"(,"rabitq_bits_per_dim_base":{},"rabitq_bits_per_dim_precise":{},"rabitq_bits_per_dim_query":32)",
                bits,
                8 - bits));
        return result;
    };
    const auto split = split_parameters(filter_bits);
    const auto plain = parameters("fp32", "fp32");
    REQUIRE_FALSE(
        Factory::CreateIndex("simq", parameters("sq8_uniform", "rabitq_split_3_5")).has_value());
    REQUIRE_FALSE(Factory::CreateIndex("simq", parameters("fp32", "not_a_quantizer")).has_value());
    auto half = split;
    half.replace(half.find("float32"), 7, "float16");
    auto incompatible_dtype = Factory::CreateIndex("simq", half);
    REQUIRE_FALSE(incompatible_dtype.has_value());
    REQUIRE(incompatible_dtype.error().type == ErrorType::INVALID_ARGUMENT);
    auto unsupported_io = split;
    unsupported_io.replace(unsupported_io.find("memory_io"), 9, "mmap_io");
    auto incompatible_io = Factory::CreateIndex("simq", unsupported_io);
    REQUIRE_FALSE(incompatible_io.has_value());
    REQUIRE(incompatible_io.error().type == ErrorType::INVALID_ARGUMENT);
    auto created = Factory::CreateIndex("simq", split);
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE_FALSE(index->CheckFeature(IndexFeature::SUPPORT_ADD_AFTER_BUILD));
    REQUIRE_FALSE(index->CheckFeature(IndexFeature::SUPPORT_BATCH_ADD_WITH_MULTI_THREAD));
    auto before_build = index->Add(data(docs, 1));
    REQUIRE_FALSE(before_build.has_value());
    REQUIRE(before_build.error().type == ErrorType::UNSUPPORTED_INDEX_OPERATION);
    REQUIRE(index->Build(data(0, docs)).has_value());
    REQUIRE(index->GetNumElements() == docs);
    REQUIRE_FALSE(index->CheckFeature(IndexFeature::SUPPORT_ADD_AFTER_BUILD));
    auto after_build = index->Add(data(docs, 1));
    REQUIRE_FALSE(after_build.has_value());
    REQUIRE(after_build.error().type == ErrorType::UNSUPPORTED_INDEX_OPERATION);
    REQUIRE(index->GetNumElements() == docs);
    const char* full = R"({"simq":{"coarse_k":10000,"rerank_k":10000,"rabitq_pruning":false}})";
    const char* prune = R"({"simq":{"coarse_k":10000,"rerank_k":10000,"rabitq_pruning":true}})";
    const char* deadline_prune =
        R"({"simq":{"coarse_k":10000,"rerank_k":10000,"rabitq_pruning":true,"timeout_ms":60000}})";
    const char* expired_prune =
        R"({"simq":{"coarse_k":10000,"rerank_k":10000,"rabitq_pruning":true,"timeout_ms":0}})";
    auto expired = index->KnnSearch(data(0, 1), k, expired_prune);
    REQUIRE(expired.has_value());
    REQUIRE(expired.value()->GetDim() == 0);
    REQUIRE(expired.value()->GetStatistics({"is_timeout"}).at(0) == "true");
    REQUIRE(expired.value()->GetStatistics({"dist_cmp"}).at(0) == "0");
    auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto fresh = Factory::CreateIndex("simq", split);
    REQUIRE(fresh.has_value());
    auto restored = fresh.value();
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    REQUIRE(restored->GetNumElements() == docs);
    auto after_load = restored->Add(data(docs, 1));
    REQUIRE_FALSE(after_load.has_value());
    REQUIRE(after_load.error().type == ErrorType::UNSUPPORTED_INDEX_OPERATION);
    auto wrong_bits = Factory::CreateIndex("simq", split_parameters(filter_bits == 3 ? 2 : 3));
    REQUIRE(wrong_bits.has_value());
    auto wrong_bit_layout = wrong_bits.value()->Deserialize(serialized.value());
    REQUIRE_FALSE(wrong_bit_layout.has_value());
    REQUIRE(wrong_bit_layout.error().type == ErrorType::INVALID_ARGUMENT);
    if (filter_bits == 3) {
        auto legacy = Factory::CreateIndex("simq", parameters("fp32", "rabitq_split_3_5"));
        REQUIRE(legacy.has_value());
        REQUIRE(legacy.value()->Deserialize(serialized.value()).has_value());
        auto legacy_serialized = legacy.value()->Serialize();
        REQUIRE(legacy_serialized.has_value());
        auto modern = Factory::CreateIndex("simq", split);
        REQUIRE(modern.has_value());
        REQUIRE(modern.value()->Deserialize(legacy_serialized.value()).has_value());
    }
    auto wrong = Factory::CreateIndex("simq", plain);
    REQUIRE(wrong.has_value());
    auto wrong_layout = wrong.value()->Deserialize(serialized.value());
    REQUIRE_FALSE(wrong_layout.has_value());
    REQUIRE(wrong_layout.error().type == ErrorType::INVALID_ARGUMENT);
    auto regular = Factory::CreateIndex("simq", plain);
    REQUIRE(regular.has_value());
    REQUIRE(regular.value()->Build(data(0, docs)).has_value());
    const char* adaptive = R"({"simq":{"coarse_k":10000,"rerank_k":1,"adaptive_rerank":true}})";
    const auto query = data(0, 1);
    auto compare = [](const auto& actual, const auto& expected) {
        REQUIRE(actual.has_value());
        REQUIRE(expected.has_value());
        REQUIRE(actual.value()->GetDim() == expected.value()->GetDim());
        for (int64_t i = 0; i < actual.value()->GetDim(); ++i) {
            REQUIRE(actual.value()->GetIds()[i] == expected.value()->GetIds()[i]);
            REQUIRE(actual.value()->GetDistances()[i] == expected.value()->GetDistances()[i]);
        }
    };
    auto fixed = index->KnnSearch(query, k, R"({"simq":{"coarse_k":10000,"rerank_k":1}})");
    compare(fixed,
            index->KnnSearch(
                query, k, R"({"simq":{"coarse_k":10000,"rerank_k":1,"adaptive_rerank":false}})"));
    REQUIRE(fixed.value()->GetDim() == 1);
    auto expanded = index->KnnSearch(query, k, adaptive);
    compare(expanded, index->KnnSearch(query, k, prune));
    REQUIRE(expanded.value()->GetDim() == k);
    const auto stats = JsonType::Parse(expanded.value()->GetStatistics());
    REQUIRE(stats["simq_rerank_candidate_count"].GetUint64() ==
            stats["simq_coarse_candidate_count"].GetUint64());
    // Probe only part of the graph. Repeating a token must not duplicate postings.
    std::vector<float> repeated_values(values.begin(), values.begin() + dim);
    repeated_values.insert(repeated_values.end(), values.begin(), values.begin() + dim);
    MultiVector repeated{2, repeated_values.data()};
    auto repeated_query = Dataset::Make()
                              ->NumElements(1)
                              ->Dim(dim)
                              ->MultiVectorDim(dim)
                              ->MultiVectors(&repeated)
                              ->Owner(false);
    for (const auto& input : {query, repeated_query}) {
        auto all = index->KnnSearch(
            input, k, R"({"simq":{"coarse_k":3,"rerank_k":10000,"rabitq_pruning":true}})");
        auto direct = index->KnnSearch(
            input, k, R"({"simq":{"coarse_k":3,"rerank_k":1,"adaptive_rerank":true}})");
        compare(direct, all);
        REQUIRE(direct.value()->GetDim() > 0);
        for (const auto* key : {"simq_coarse_candidate_count",
                                "simq_rerank_candidate_count",
                                "simq_coarse_probe_count",
                                "simq_coarse_dist_cmp",
                                "dist_cmp"}) {
            CAPTURE(key);
            REQUIRE(direct.value()->GetStatistics({key}) == all.value()->GetStatistics({key}));
        }
    }
    auto exclude_even = [](int64_t id) { return id % 2 == 0; };
    auto filtered = index->KnnSearch(query, k, adaptive, exclude_even);
    compare(filtered, index->KnnSearch(query, k, prune, exclude_even));
    REQUIRE(filtered.value()->GetDim() == k);
    for (int64_t i = 0; i < k; ++i) {
        REQUIRE_FALSE(exclude_even(filtered.value()->GetIds()[i]));
    }
    auto exclude_all_but_two = [&](int64_t id) { return id != labels[0] && id != labels[1]; };
    auto few = index->KnnSearch(query, k, adaptive, exclude_all_but_two);
    compare(few, index->KnnSearch(query, k, prune, exclude_all_but_two));
    REQUIRE(few.value()->GetDim() == 2);
    REQUIRE_FALSE(exclude_all_but_two(few.value()->GetIds()[0]));
    REQUIRE_FALSE(exclude_all_but_two(few.value()->GetIds()[1]));
    REQUIRE(few.value()->GetIds()[0] != few.value()->GetIds()[1]);
    auto timed = index->KnnSearch(query, k, R"({"simq":{"adaptive_rerank":true,"timeout_ms":0}})");
    REQUIRE(timed.has_value());
    REQUIRE(timed.value()->GetDim() == 0);
    REQUIRE(timed.value()->GetStatistics({"is_timeout"}).at(0) == "true");
    auto invalid = [](const auto& result) {
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == ErrorType::INVALID_ARGUMENT);
    };
    invalid(regular.value()->KnnSearch(query, k, adaptive));
    invalid(index->RangeSearch(query, 100.0F, adaptive, FilterPtr{}, k));
    invalid(
        index->KnnSearch(query, k, R"({"simq":{"adaptive_rerank":true,"rabitq_pruning":false}})"));
    invalid(index->KnnSearch(query, k, R"({"simq":{"adaptive_rerank":1}})"));

    auto regular_serialized = regular.value()->Serialize();
    REQUIRE(regular_serialized.has_value());
    auto wrong_split = Factory::CreateIndex("simq", split);
    REQUIRE(wrong_split.has_value());
    auto reverse_mismatch = wrong_split.value()->Deserialize(regular_serialized.value());
    REQUIRE_FALSE(reverse_mismatch.has_value());
    REQUIRE(reverse_mismatch.error().type == ErrorType::INVALID_ARGUMENT);

    // Preserve the existing split layout, then exercise the compact immutable layout.
    const auto stats_before = JsonType::Parse(restored->GetStats());
    REQUIRE(restored->SetImmutable().has_value());
    auto compact_stats = JsonType::Parse(restored->GetStats());
    for (const auto* key : {"empty_cluster_count", "assigned_token_count"}) {
        REQUIRE(compact_stats[key].GetUint64() == stats_before[key].GetUint64());
    }
    auto compact_archive = restored->Serialize();
    REQUIRE(compact_archive.has_value());
    auto compact = Factory::CreateIndex("simq", split).value();
    REQUIRE(compact->Deserialize(compact_archive.value()).has_value());
    REQUIRE(compact->GetNumElements() == docs);
    auto loaded_stats = JsonType::Parse(compact->GetStats());
    for (const auto* key : {"empty_cluster_count", "assigned_token_count"}) {
        REQUIRE(loaded_stats[key].GetUint64() == stats_before[key].GetUint64());
    }
    auto compact_wrong = Factory::CreateIndex("simq", plain).value();
    REQUIRE_FALSE(compact_wrong->Deserialize(compact_archive.value()).has_value());
    auto compact_wrong_bits =
        Factory::CreateIndex("simq", split_parameters(filter_bits == 3 ? 2 : 3)).value();
    REQUIRE_FALSE(compact_wrong_bits->Deserialize(compact_archive.value()).has_value());
    auto compact_again = compact->Serialize();
    REQUIRE(compact_again.has_value());
    auto compact_reloaded = Factory::CreateIndex("simq", split).value();
    REQUIRE(compact_reloaded->Deserialize(compact_again.value()).has_value());

    for (const auto& current : {index, restored, compact, compact_reloaded, regular.value()}) {
        for (const auto* sp : {full, prune}) {
            auto zero = current->KnnSearch(data(0, 1), 0, sp);
            REQUIRE(zero.has_value());
            REQUIRE(zero.value()->GetDim() == 0);
            check_statistics(zero.value(), current != regular.value());
            REQUIRE(std::stoull(zero.value()->GetStatistics({"dist_cmp"}).at(0)) == 0);
            auto negative = current->KnnSearch(data(0, 1), -1, sp);
            REQUIRE_FALSE(negative.has_value());
            REQUIRE(negative.error().type == ErrorType::INVALID_ARGUMENT);
            auto knn = current->KnnSearch(data(0, 1), k, sp);
            REQUIRE(knn.has_value());
            check_statistics(knn.value(), current != regular.value());
            auto range = current->RangeSearch(data(0, 1), 100.0F, sp, FilterPtr{}, k);
            REQUIRE(range.has_value());
            check_statistics(range.value(), current != regular.value());
        }
    }

    int64_t changed_queries = 0;
    int64_t overlap = 0;
    uint64_t full_reranks = 0;
    uint64_t pruned_reranks = 0;
    for (int64_t q = 0; q < 12; ++q) {
        CAPTURE(q);
        auto query = data(q, 1);
        auto check = [&](const IndexPtr& current, const DatasetPtr& result) {
            REQUIRE(result->GetDim() == k);
            std::unordered_set<int64_t> seen;
            for (int64_t i = 0; i < k; ++i) {
                auto id = result->GetIds()[i];
                auto distance = result->GetDistances()[i];
                REQUIRE(id >= labels.front());
                REQUIRE(id < labels.back());
                REQUIRE(seen.insert(id).second);
                REQUIRE(std::isfinite(distance));
                if (i > 0) {
                    REQUIRE(result->GetDistances()[i - 1] <= distance);
                }
                auto by_id = current->CalcDistanceById(query, id);
                REQUIRE(by_id.has_value());
                REQUIRE(std::abs(by_id.value() - distance) < 1e-5F);
            }
            return seen;
        };
        auto all = index->KnnSearch(query, k, full);
        auto pruned = index->KnnSearch(query, k, prune);
        REQUIRE(all.has_value());
        REQUIRE(pruned.has_value());
        const auto full_count = std::stoull(all.value()->GetStatistics({"dist_cmp"}).at(0));
        const auto pruned_count = std::stoull(pruned.value()->GetStatistics({"dist_cmp"}).at(0));
        REQUIRE(full_count >= pruned_count);
        REQUIRE(pruned_count >= k);
        full_reranks += full_count;
        pruned_reranks += pruned_count;
        auto all_ids = check(index, all.value());
        auto pruned_ids = check(index, pruned.value());
        auto complete = index->KnnSearch(query, k, deadline_prune);
        REQUIRE(complete.has_value());
        REQUIRE(complete.value()->GetStatistics({"is_timeout"}).at(0) == "false");
        REQUIRE(complete.value()->GetDim() == pruned.value()->GetDim());
        for (int64_t i = 0; i < k; ++i) {
            REQUIRE(complete.value()->GetIds()[i] == pruned.value()->GetIds()[i]);
            REQUIRE(complete.value()->GetDistances()[i] == pruned.value()->GetDistances()[i]);
        }
        if (all_ids != pruned_ids) {
            ++changed_queries;
        }
        for (auto id : pruned_ids) {
            overlap += static_cast<int64_t>(all_ids.count(id));
        }
        for (const auto* sp : {full, prune}) {
            for (const auto& current : {restored, compact, compact_reloaded}) {
                auto result = current->KnnSearch(query, k, sp);
                REQUIRE(result.has_value());
                check(current, result.value());
                const auto& original = sp == full ? all.value() : pruned.value();
                for (int64_t i = 0; i < k; ++i) {
                    REQUIRE(result.value()->GetIds()[i] == original->GetIds()[i]);
                    REQUIRE(result.value()->GetDistances()[i] == original->GetDistances()[i]);
                }
            }
        }
        const float radius = all.value()->GetDistances()[k - 1];
        for (const auto* sp : {full, prune}) {
            auto range = restored->RangeSearch(query, radius, sp, FilterPtr{}, k);
            REQUIRE(range.has_value());
            check(restored, range.value());
            for (int64_t i = 0; i < k; ++i) {
                REQUIRE(range.value()->GetDistances()[i] <= radius + 1e-5F);
                REQUIRE(range.value()->GetIds()[i] == all.value()->GetIds()[i]);
            }
        }
    }
    // Ensure the opt-in flag actually avoids refinement on this seeded workload.
    if (filter_bits >= 3) {
        REQUIRE(pruned_reranks < full_reranks);
    }
    // RaBitQ bounds are probabilistic: do not require identical top-k sets.
    std::cout << "\n[SIMQ split] altered queries=" << changed_queries
              << "/12, top-k overlap=" << overlap << "/" << 12 * k
              << ", exact-code document evaluations=" << full_reranks << " -> " << pruned_reranks
              << '\n';
}

TEST_CASE("SIMQ split reranks tokens at the RaBitQ centroid", "[simq][split35]") {
    constexpr int64_t dim = 128;
    constexpr int64_t docs = 24;
    std::vector<float> values(docs * dim, 0.0F);
    std::vector<MultiVector> tokens(docs);
    std::vector<int64_t> ids(docs);
    // Equal-size groups make the training centroid exactly 0.5 * e_0.
    for (int64_t i = 0; i < docs; ++i) {
        values[i * dim] = 0.25F + 0.25F * static_cast<float>(i % 3);
        tokens[i] = MultiVector{1, values.data() + i * dim};
        ids[i] = i;
    }
    auto data = Dataset::Make()
                    ->NumElements(docs)
                    ->Dim(dim)
                    ->MultiVectorDim(dim)
                    ->MultiVectors(tokens.data())
                    ->Ids(ids.data())
                    ->Owner(false);
    auto created = Factory::CreateIndex(
        "simq",
        R"({"dtype":"float32","metric_type":"ip","dim":128,"index_param":{)"
        R"("base_io_type":"memory_io","quantization_type":"fp32","rerank_quantization_type":"rabitq_split_3_5",)"
        R"("init_cluster_ratio":0.05,"max_cluster_size":64,"split_start_idx":32,"build_thread_count":2}})");
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(data).has_value());

    for (float q : {0.5F, 0.75F}) {
        std::vector<float> query_values(dim, 0.0F);
        query_values[0] = q;
        MultiVector query_token{1, query_values.data()};
        auto query = Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->MultiVectorDim(dim)
                         ->MultiVectors(&query_token)
                         ->Owner(false);
        const float radius = 1.0F - q * 0.375F;
        auto exact = [&](int64_t id) { return 1.0F - q * values[id * dim]; };
        for (int64_t id : ids) {
            CAPTURE(q, id);
            auto by_id = index->CalcDistanceById(query, id);
            REQUIRE(by_id.has_value());
            REQUIRE(std::abs(by_id.value() - exact(id)) < 1e-4F);
        }
        for (bool pruning : {false, true}) {
            CAPTURE(q, pruning);
            const auto params = fmt::format(
                R"({{"simq":{{"coarse_k":10000,"rerank_k":10000,"rabitq_pruning":{}}}}})", pruning);
            auto knn = index->KnnSearch(query, 16, params);
            REQUIRE(knn.has_value());
            auto range = index->RangeSearch(query, radius, params, FilterPtr{}, docs);
            REQUIRE(range.has_value());
            for (const auto& result : {knn.value(), range.value()}) {
                REQUIRE(result->GetDim() == 16);
                std::unordered_set<int64_t> seen;
                for (int64_t i = 0; i < result->GetDim(); ++i) {
                    auto id = result->GetIds()[i];
                    REQUIRE(id >= 0);
                    REQUIRE(id < docs);
                    REQUIRE(id % 3 != 0);
                    REQUIRE(seen.insert(id).second);
                    REQUIRE(std::abs(result->GetDistances()[i] - exact(id)) < 1e-4F);
                }
            }
        }
    }
}

TEST_CASE("SIMQ split bit parameter validation", "[simq][split35]") {
    const auto config = [](const std::string& fields) {
        return fmt::format(
            R"({{"dtype":"float32","metric_type":"ip","dim":128,"index_param":{{"base_io_type":"memory_io",{}}}}})",
            fields);
    };
    for (
        const auto* fields :
        {R"("rerank_quantization_type":"rabitq_split")",
         R"("rerank_quantization_type":"rabitq_split","rabitq_bits_per_dim_base":3)",
         R"("rerank_quantization_type":"rabitq_split","rabitq_bits_per_dim_precise":5)",
         R"("rerank_quantization_type":"rabitq_split","rabitq_bits_per_dim_base":0,"rabitq_bits_per_dim_precise":8)",
         R"("rerank_quantization_type":"rabitq_split","rabitq_bits_per_dim_base":4,"rabitq_bits_per_dim_precise":5)",
         R"("rerank_quantization_type":"rabitq_split","rabitq_bits_per_dim_base":3.5,"rabitq_bits_per_dim_precise":4)",
         R"("rerank_quantization_type":"rabitq_split","rabitq_bits_per_dim_base":3,"rabitq_bits_per_dim_precise":5,"rabitq_bits_per_dim_query":8)",
         R"("rerank_quantization_type":"rabitq_split_3_5","rabitq_bits_per_dim_base":2,"rabitq_bits_per_dim_precise":6)",
         R"("rerank_quantization_type":"fp32","rabitq_bits_per_dim_base":3,"rabitq_bits_per_dim_precise":5)",
         R"("rerank_quantization_type":"rabitq_split","rabitq_bits_per_dim_base":3,"rabitq_bits_per_dim_precise":5,"quantization_type":"fp16")"}) {
        CAPTURE(fields);
        auto result = Factory::CreateIndex("simq", config(fields));
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == ErrorType::INVALID_ARGUMENT);
    }
    REQUIRE(
        Factory::CreateIndex(
            "simq",
            config(
                R"("rerank_quantization_type":"rabitq_split","rabitq_bits_per_dim_base":2,"rabitq_bits_per_dim_precise":4)"))
            .has_value());
}
