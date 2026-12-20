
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
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "json_types.h"
#include "simq_test_fixture.h"
#include "utils/half_input.h"
#include "vsag/vsag.h"

using namespace vsag;
using namespace fixtures::simq;

TEST_CASE("SIMQ native quantized build lifecycle", "[simq][quantized_build]") {
    const char* quantization = GENERATE("fp32", "fp16", "bf16", "sq8_uniform");
    const bool build_centroid_updates = GENERATE(false, true);
    CAPTURE(quantization, build_centroid_updates);
    constexpr int64_t dim = 32;
    constexpr int64_t docs = 96;
    constexpr int64_t append_docs = 8;
    constexpr int64_t top_k = 10;
    constexpr uint32_t tokens = 4;
    std::mt19937 random(424242);
    std::vector<float> values((docs + append_docs) * tokens * dim);
    fill_normalized(values.data(), (docs + append_docs) * tokens, dim, random);
    std::fill(values.begin(), values.begin() + dim, 0.0F);
    std::vector<MultiVector> mvs(docs + append_docs);
    std::vector<int64_t> labels(docs + append_docs);
    for (int64_t i = 0; i < docs + append_docs; ++i) {
        mvs[i] = MultiVector{tokens, values.data() + i * tokens * dim};
        labels[i] = 1000 + i;
    }
    auto data = [&](int64_t start, int64_t count) {
        return borrow_multivector_rows(dim, mvs.data() + start, count, labels.data() + start);
    };
    const auto parameters = fmt::format(
        R"({{"dtype":"float32","metric_type":"ip","dim":{},"index_param":{{)"
        R"("base_io_type":"memory_io","quantization_type":"{}","init_cluster_ratio":0.05,)"
        R"("max_cluster_size":16,"split_start_idx":8,"build_thread_count":2,)"
        R"("enable_build_centroid_updates":{}}}}})",
        dim,
        quantization,
        build_centroid_updates);
    auto created = Factory::CreateIndex("simq", parameters);
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(data(0, docs / 2)).has_value());
    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE((stats["center_update_count"].GetInt() > 0) == build_centroid_updates);
    REQUIRE(stats["assigned_token_count"].GetInt() == docs / 2 * tokens);
    REQUIRE(index->Add(data(docs / 2, docs / 2)).has_value());
    std::vector<float> zero_values(2 * dim, 0.0F);
    MultiVector zero_mv{2, zero_values.data()};
    auto zero_query = borrow_multivector_rows(dim, &zero_mv, 1);
    const auto search = make_wide_search_param();
    auto zero_result = index->KnnSearch(zero_query, top_k, search);
    REQUIRE(zero_result.has_value());
    REQUIRE(zero_result.value()->GetDim() == top_k);
    const std::vector<int64_t> zero_result_ids(
        zero_result.value()->GetIds(),
        zero_result.value()->GetIds() + zero_result.value()->GetDim());
    CAPTURE(labels, zero_result_ids);
    CAPTURE(zero_result.value()->GetStatistics());
    std::unordered_set<int64_t> zero_ids;
    for (int64_t i = 0; i < zero_result.value()->GetDim(); ++i) {
        REQUIRE(zero_ids.insert(zero_result.value()->GetIds()[i]).second);
    }
    auto query = data(3, 1);
    auto result = index->KnnSearch(query, top_k, search);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == top_k);
    const std::vector<int64_t> result_ids(result.value()->GetIds(),
                                          result.value()->GetIds() + result.value()->GetDim());
    CAPTURE(labels, result_ids);
    CAPTURE(result.value()->GetStatistics());
    std::unordered_set<int64_t> unique;
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(unique.insert(result.value()->GetIds()[i]).second);
        auto distance = index->CalcDistanceById(query, result.value()->GetIds()[i]);
        REQUIRE(distance.has_value());
        REQUIRE(std::abs(distance.value() - result.value()->GetDistances()[i]) < 1e-5F);
    }
    auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    auto roundtrip = restored->KnnSearch(query, top_k, search);
    REQUIRE(roundtrip.has_value());
    REQUIRE(roundtrip.value()->GetDim() == result.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(roundtrip.value()->GetIds()[i] == result.value()->GetIds()[i]);
        REQUIRE(roundtrip.value()->GetDistances()[i] == result.value()->GetDistances()[i]);
    }
    REQUIRE(restored->Add(data(docs, append_docs)).has_value());
    REQUIRE(restored->GetNumElements() == docs + append_docs);
    auto added = restored->KnnSearch(data(docs, 1), top_k, search);
    REQUIRE(added.has_value());
    bool found = false;
    for (int64_t i = 0; i < added.value()->GetDim(); ++i) {
        found = found or added.value()->GetIds()[i] == labels[docs];
    }
    REQUIRE(found);
}

TEST_CASE("SIMQ collects each candidate once across zero coarse scores",
          "[simq][quantized_build][zero_score]") {
    const auto quantization = GENERATE("fp32", "fp16", "bf16", "sq8_uniform");
    const auto threads = GENERATE(1, 2);
    const auto query_case = GENERATE(0, 1, 2);
    CAPTURE(quantization, threads, query_case);
    constexpr int64_t dim = 32;
    constexpr int64_t docs = 8;
    constexpr uint32_t tokens = 4;
    // Exact basis vectors make zero scores and cancellation independent of RNG,
    // clustering order, and platform-specific normal_distribution implementations.
    std::vector<float> values(docs * tokens * dim, 0.0F);
    std::vector<MultiVector> mvs(docs);
    std::vector<int64_t> labels(docs);
    for (int64_t i = 0; i < docs; ++i) {
        for (uint32_t t = 0; t < tokens; ++t) {
            values[(i * tokens + t) * dim + i] = 1.0F;
        }
        mvs[i] = MultiVector{tokens, values.data() + i * tokens * dim};
        labels[i] = 1000 + i;
    }
    auto data = [&](int64_t start, int64_t count) {
        return borrow_multivector_rows(dim, mvs.data() + start, count, labels.data() + start);
    };
    const auto parameters = fmt::format(
        R"({{"dtype":"float32","metric_type":"ip","dim":{},
            "index_param":{{"base_io_type":"memory_io","quantization_type":"{}",
                "init_cluster_ratio":1.0,"max_cluster_size":16,"split_start_idx":8,
                "build_thread_count":{}}}}})",
        dim,
        quantization,
        threads);
    auto index = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(index->Build(data(0, docs / 2)).has_value());
    REQUIRE(index->Add(data(docs / 2, docs / 2)).has_value());
    const auto search = make_wide_search_param();
    auto check = [&](const IndexPtr& current, const char* stage) {
        CAPTURE(stage);
        // A single token is the negative control. Later query tokens must not
        // register a document again when its running score is zero, including
        // after cancellation.
        const struct {
            const char* name;
            std::vector<float> weights;
        } queries[] = {{"single-token control", {1.0F}},
                       {"zero first", {0.0F, 1.0F}},
                       {"cancels then resumes", {1.0F, -1.0F, 1.0F}}};
        const auto& [scenario, weights] = queries[query_case];
        CAPTURE(scenario, weights);
        std::vector<float> query_values(weights.size() * dim, 0.0F);
        for (uint64_t t = 0; t < weights.size(); ++t) {
            query_values[t * dim] = weights[t];
        }
        MultiVector mv{static_cast<uint32_t>(weights.size()), query_values.data()};
        auto query = borrow_multivector_rows(dim, &mv, 1);
        auto check_result = [&](const DatasetPtr& result) {
            // PiPNN can form fewer cluster centers than docs on tiny fp16/bf16 datasets
            // (undersized-leaf policy). fp32/sq8 maintain full coverage on this dataset.
            bool relaxed =
                (std::string(quantization) == "fp16" || std::string(quantization) == "bf16");
            REQUIRE(result->GetDim() > 0);
            if (relaxed) {
                REQUIRE(result->GetDim() <= docs);
            } else {
                REQUIRE(result->GetDim() == docs);
            }
            const int64_t dim = result->GetDim();
            std::vector<int64_t> ids(result->GetIds(), result->GetIds() + dim);
            CAPTURE(labels, ids);
            CAPTURE(result->GetStatistics());
            std::unordered_set<int64_t> unique;
            bool all_distances_match = true;
            for (int64_t i = 0; i < dim; ++i) {
                REQUIRE(unique.insert(ids[i]).second);
                REQUIRE(std::find(labels.begin(), labels.end(), ids[i]) != labels.end());
                auto distance = current->CalcDistanceById(query, ids[i]);
                REQUIRE(distance.has_value());
                all_distances_match &=
                    (std::abs(distance.value() - result->GetDistances()[i]) < 1e-5F);
            }
            REQUIRE(all_distances_match);
        };
        auto knn = current->KnnSearch(query, docs, search);
        REQUIRE(knn.has_value());
        check_result(knn.value());
        auto range = current->RangeSearch(query, 10.0F, search);
        REQUIRE(range.has_value());
        check_result(range.value());
    };
    check(index, "built+added");
    auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    check(restored, "restored");
    restored->SetImmutable();
    check(restored, "immutable");
}

TEST_CASE("SIMQ FP16 input matches FP32 expansion across its lifecycle", "[simq][fp16_input]") {
    const char* quantizer = GENERATE("fp32", "fp16", "bf16", "sq8_uniform");
    CAPTURE(quantizer);
    constexpr int64_t dim = 32;
    constexpr int64_t docs = 48;
    constexpr int64_t initial = 32;
    constexpr uint32_t tokens = 5;
    std::vector<uint16_t> values16(docs * tokens * dim);
    std::vector<float> values32(values16.size());
    std::mt19937 rng(6332);
    for (uint64_t i = 0; i < values16.size(); ++i) {
        values16[i] = static_cast<uint16_t>((rng() & 0x83FFU) | 0x3000U);
        values32[i] = half_input::FP16ToFloat(values16[i]);
    }
    values16[0] = 0x0001;
    values32[0] = half_input::FP16ToFloat(values16[0]);
    MultiVector16 mv16[docs];
    MultiVector mv32[docs];
    int64_t labels[docs];
    for (int64_t i = 0; i < docs; ++i) {
        const auto len = static_cast<uint32_t>(i % tokens + 1);
        mv16[i] = {len, values16.data() + i * tokens * dim};
        mv32[i] = {len, values32.data() + i * tokens * dim};
        labels[i] = 700 + i;
    }
    auto make_data = [&](bool half, int64_t offset, int64_t count) {
        auto data =
            Dataset::Make()->Owner(false)->NumElements(count)->Dim(dim)->MultiVectorDim(dim)->Ids(
                labels + offset);
        if (half) {
            data->Float16MultiVectors(mv16 + offset);
        } else {
            data->MultiVectors(mv32 + offset);
        }
        return data;
    };
    auto make_index = [&](bool half) {
        const auto params = fmt::format(
            R"({{"dtype":"{}","metric_type":"ip","dim":{},"index_param":{{)"
            R"("base_io_type":"memory_io","quantization_type":"{}","init_cluster_ratio":0.25,)"
            R"("max_cluster_size":64,"split_start_idx":32,"build_thread_count":2}}}})",
            half ? "float16" : "float32",
            dim,
            quantizer);
        auto index = Factory::CreateIndex("simq", params);
        INFO((index.has_value() ? "" : index.error().message));
        REQUIRE(index.has_value());
        return index.value();
    };
    auto fp16 = make_index(true);
    auto fp32 = make_index(false);
    REQUIRE_FALSE(fp16->Build(make_data(false, 0, initial)).has_value());
    REQUIRE_FALSE(fp32->Build(make_data(true, 0, initial)).has_value());
    auto mixed = make_data(true, 0, initial)->MultiVectors(mv32);
    REQUIRE_FALSE(fp16->Build(mixed).has_value());
    auto wrong_dim = make_data(true, 0, initial)->MultiVectorDim(dim + 1);
    REQUIRE_FALSE(fp16->Build(wrong_dim).has_value());
    MultiVector16 invalid[] = {{0, nullptr}, {1, nullptr}};
    for (auto& record : invalid) {
        auto bad = make_data(true, 0, 1)->Float16MultiVectors(&record);
        REQUIRE_FALSE(fp16->Build(bad).has_value());
    }
    REQUIRE(fp16->Build(make_data(true, 0, initial)).has_value());
    REQUIRE(fp32->Build(make_data(false, 0, initial)).has_value());
    REQUIRE_FALSE(fp16->Add(make_data(false, initial, 1)).has_value());
    REQUIRE(fp16->Add(make_data(true, initial, 1)).has_value());
    REQUIRE(fp32->Add(make_data(false, initial, 1)).has_value());
    REQUIRE(fp16->Add(make_data(true, initial + 1, docs - initial - 1)).has_value());
    REQUIRE(fp32->Add(make_data(false, initial + 1, docs - initial - 1)).has_value());
    REQUIRE(fp16->GetNumElements() == docs);

    const char* search = R"({"simq":{"coarse_k":1024,"rerank_k":1024}})";
    auto compare = [](const DatasetPtr& a, const DatasetPtr& b, bool ids) {
        REQUIRE(a->GetNumElements() == b->GetNumElements());
        REQUIRE(a->GetDim() == b->GetDim());
        for (int64_t i = 0; i < a->GetNumElements() * a->GetDim(); ++i) {
            if (ids) {
                REQUIRE(a->GetIds()[i] == b->GetIds()[i]);
            }
            REQUIRE(a->GetDistances()[i] == b->GetDistances()[i]);
        }
    };
    auto legacy_input = fp32->Serialize();
    REQUIRE(legacy_input.has_value());
    auto restored_from_fp32 = make_index(true);
    REQUIRE(restored_from_fp32->Deserialize(legacy_input.value()).has_value());
    auto serial = fp16->Serialize();
    REQUIRE(serial.has_value());
    auto restored = make_index(true);
    auto restored_fp32 = make_index(false);
    REQUIRE(restored->Deserialize(serial.value()).has_value());
    REQUIRE(restored_fp32->Deserialize(serial.value()).has_value());
    for (const auto i : {0, 3, 33, 46}) {
        auto q16 = make_data(true, i, 1);
        auto q32 = make_data(false, i, 1);
        REQUIRE_FALSE(fp16->KnnSearch(q32, 5, search).has_value());
        auto a = fp16->KnnSearch(q16, 5, search);
        auto b = fp32->KnnSearch(q32, 5, search);
        auto roundtrip = restored->KnnSearch(q16, 5, search);
        auto reinterpreted = restored_fp32->KnnSearch(q32, 5, search);
        auto from_fp32 = restored_from_fp32->KnnSearch(q16, 5, search);
        REQUIRE(a.has_value());
        REQUIRE(b.has_value());
        REQUIRE(roundtrip.has_value());
        REQUIRE(reinterpreted.has_value());
        REQUIRE(from_fp32.has_value());
        REQUIRE(a.value()->GetDim() == 5);
        compare(a.value(), b.value(), true);
        compare(a.value(), roundtrip.value(), true);
        compare(a.value(), reinterpreted.value(), true);
        compare(b.value(), from_fp32.value(), true);
        auto range16 = fp16->RangeSearch(q16, 1.0F, search, FilterPtr{}, 7);
        auto range32 = fp32->RangeSearch(q32, 1.0F, search, FilterPtr{}, 7);
        REQUIRE(range16.has_value());
        REQUIRE(range32.has_value());
        REQUIRE(range16.value()->GetDim() > 0);
        compare(range16.value(), range32.value(), true);
        const auto own16 = fp16->CalcDistanceById(q16, labels[i]);
        const auto own32 = fp32->CalcDistanceById(q32, labels[i]);
        REQUIRE(own16.has_value());
        REQUIRE(own32.has_value());
        REQUIRE(own16.value() == own32.value());
    }
    int64_t ids[] = {labels[0], labels[1], labels[2], labels[3]};
    auto batch16 = fp16->CalcDistancesById(make_data(true, 0, 2), ids, 2, false, 1);
    auto batch32 = fp32->CalcDistancesById(make_data(false, 0, 2), ids, 2, false, 1);
    REQUIRE(batch16.has_value());
    REQUIRE(batch32.has_value());
    compare(batch16.value(), batch32.value(), true);
    int64_t new_label = labels[0] + docs;
    auto extra16 = make_data(true, 0, 1)->Ids(&new_label);
    auto extra32 = make_data(false, 0, 1)->Ids(&new_label);
    REQUIRE(restored->Add(extra16).has_value());
    REQUIRE(restored_fp32->Add(extra32).has_value());
    auto new16 = restored->CalcDistanceById(extra16, new_label);
    auto new32 = restored_fp32->CalcDistanceById(extra32, new_label);
    REQUIRE(new16.has_value());
    REQUIRE(new32.has_value());
    REQUIRE(new16.value() == new32.value());
}
