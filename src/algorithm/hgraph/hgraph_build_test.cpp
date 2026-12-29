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

#include <algorithm>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "unittest.h"
#include "vsag/attribute.h"
#include "vsag/dataset.h"
#include "vsag/factory.h"
#include "vsag/filter.h"
#include "vsag/search_request.h"

namespace {

vsag::DatasetPtr
MakeBuildDataset(std::vector<int64_t>& ids,
                 std::vector<float>& vectors,
                 int64_t count,
                 int64_t dim) {
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    return dataset;
}

}  // namespace

TEST_CASE("HGraph preserves separate SQ8 reranking across reload after build and Tune",
          "[ut][hgraph][sq8_reorder]") {
    const bool tune = GENERATE(false, true);
    constexpr int64_t count = 80;
    constexpr int64_t dim = 64;
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 100);
    std::mt19937 engine(735);
    std::uniform_real_distribution<float> sample(-1.0F, 1.0F);
    std::vector<float> rows(count * dim);
    std::generate(rows.begin(), rows.end(), [&]() { return sample(engine); });
    auto data = MakeBuildDataset(ids, rows, count, dim);
    const std::string start = R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{)";
    const std::string graph = R"("graph_type":"nsw","max_degree":12,)";
    const std::string codes =
        R"("base_quantization_type":"rabitq","use_reorder":true,"rabitq_bits_per_dim_base":3,)"
        R"("precise_quantization_type":"sq8")";
    const std::string quantized = start + graph + codes + "}}";
    const auto original = tune ? start + graph + R"("base_quantization_type":"fp32"}})" : quantized;
    auto index = vsag::Factory::CreateIndex("hgraph", original).value();
    REQUIRE(index->Build(data).has_value());
    if (tune) {
        auto result = index->Tune(quantized, true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
    }
    const auto query = MakeBuildDataset(ids, rows, 1, dim);
    const std::string search = R"({"hgraph":{"ef_search":80}})";
    const auto before = index->KnnSearch(query, 10, search).value();
    REQUIRE(before->GetDim() == 10);
    REQUIRE(before->GetIds()[0] == ids.front());
    std::stringstream storage;
    REQUIRE(index->Serialize(storage).has_value());
    auto restored = vsag::Factory::CreateIndex("hgraph", quantized).value();
    REQUIRE(restored->Deserialize(storage).has_value());
    const auto after = restored->KnnSearch(query, 10, search).value();
    REQUIRE(after->GetDim() == before->GetDim());
    REQUIRE(std::equal(before->GetIds(), before->GetIds() + 10, after->GetIds()));
    REQUIRE(std::equal(before->GetDistances(), before->GetDistances() + 10, after->GetDistances()));
}

TEST_CASE("HGraph checks all Split models before merging any records",
          "[ut][hgraph][rabitq_split][split_merge]") {
    constexpr int64_t count = 32;
    constexpr int64_t dim = 64;
    const bool store_raw = GENERATE(false, true);
    const std::string prefix = R"({
        "dtype":"float32","metric_type":"l2","dim":64,
        "index_param":{"graph_type":"nsw","max_degree":8,"ef_construction":64,
            "base_quantization_type":"rabitq","precise_quantization_type":"rabitq",
            "rabitq_bits_per_dim_base":3,"rabitq_bits_per_dim_precise":5,
            "build_thread_count":1,"use_reorder":true,"store_raw_vector":)";
    const int centers = GENERATE(1, 16);
    const auto params = prefix + (store_raw ? "true" : "false") +
                        R"(,"rabitq_split_cluster_count":)" + std::to_string(centers) + "}}";
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 100);
    std::vector<float> rows(count * dim, 0.0F);
    for (int64_t i = 0; i < count; ++i) {
        rows[i * dim + i] = 1.0F;
    }
    auto source = vsag::Factory::CreateIndex("hgraph", params).value();
    REQUIRE(source->Build(MakeBuildDataset(ids, rows, count, dim)).has_value());
    auto identity = [](int64_t id) { return std::make_tuple(true, id); };
    const vsag::MergeUnit first{source, identity};
    auto untrained = vsag::Factory::CreateIndex("hgraph", params).value();
    REQUIRE_FALSE(untrained->Merge({first}).has_value());
    REQUIRE(untrained->GetNumElements() == 0);

    auto destination = source->ExportModel().value();
    if (store_raw) {
        // Even matching trained models cannot merge a separate FP32 store by copying Split codes.
        auto rejected = destination->Merge({first});
        REQUIRE_FALSE(rejected.has_value());
        REQUIRE(rejected.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(destination->GetNumElements() == 0);
        REQUIRE_FALSE(destination->CheckIdExist(ids.front()));
        return;
    }

    auto missing_map = destination->Merge({{source, nullptr}});
    REQUIRE_FALSE(missing_map.has_value());
    REQUIRE(missing_map.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(destination->GetNumElements() == 0);

    // An invalid mapping must not publish a partial first shard.
    auto drop_last = [&](int64_t id) { return std::make_tuple(id != ids.back(), id); };
    REQUIRE_FALSE(destination->Merge({{source, drop_last}}).has_value());
    REQUIRE_FALSE(destination->Merge({first, first}).has_value());
    REQUIRE(destination->GetNumElements() == 0);
    REQUIRE_FALSE(destination->CheckIdExist(ids.front()));

    auto shifted = rows;
    for (int64_t i = 0; i < count; ++i) {
        shifted[i * dim + count] = 10.0F;
    }
    std::vector<int64_t> other_ids(count);
    std::iota(other_ids.begin(), other_ids.end(), 200);
    auto other = vsag::Factory::CreateIndex("hgraph", params).value();
    REQUIRE(other->Build(MakeBuildDataset(other_ids, shifted, count, dim)).has_value());
    auto rejected = destination->Merge({first, {other, identity}});
    REQUIRE_FALSE(rejected.has_value());
    REQUIRE(rejected.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(destination->GetNumElements() == 0);
    REQUIRE_FALSE(destination->CheckIdExist(ids.front()));
    REQUIRE_FALSE(destination->CheckIdExist(other_ids.front()));

    // A tombstone changes the live count without shrinking the physical code and label arrays.
    auto removed = source->ExportModel().value();
    REQUIRE(removed->Build(MakeBuildDataset(other_ids, shifted, count, dim)).has_value());
    REQUIRE(removed->Remove(other_ids.front(), vsag::RemoveMode::MARK_REMOVE).value() == 1);
    auto bad_source = destination->Merge({first, {removed, identity}});
    REQUIRE_FALSE(bad_source.has_value());
    REQUIRE(bad_source.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(destination->GetNumElements() == 0);
    REQUIRE_FALSE(destination->CheckIdExist(ids.front()));
    REQUIRE_FALSE(destination->CheckIdExist(other_ids.front()));
    REQUIRE_FALSE(destination->CheckIdExist(other_ids.back()));

    auto bad_destination = removed->Merge({first});
    REQUIRE_FALSE(bad_destination.has_value());
    REQUIRE(bad_destination.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(removed->GetNumElements() == count - 1);
    REQUIRE_FALSE(removed->CheckIdExist(other_ids.front()));
    REQUIRE(removed->CheckIdExist(other_ids.back()));
    REQUIRE_FALSE(removed->CheckIdExist(ids.front()));

    int64_t calls = 0;
    auto map_once = [&](int64_t id) {
        ++calls;
        return std::make_tuple(true, id);
    };
    REQUIRE(destination->Merge({{source, map_once}}).has_value());
    REQUIRE(calls == count);
    REQUIRE_FALSE(destination->Merge({first}).has_value());
    REQUIRE(destination->GetNumElements() == count);
    auto query = MakeBuildDataset(ids, rows, 1, dim);
    auto hit = destination->KnnSearch(query, 1, R"({"hgraph":{"ef_search":64,"skip_ratio":0}})");
    REQUIRE(hit.has_value());
    REQUIRE(hit.value()->GetDim() == 1);
    REQUIRE(hit.value()->GetIds()[0] == ids.front());
}

TEST_CASE("HGraph batch build stays searchable without an upper level",
          "[ut][hgraph][build][odescent]") {
    // Upper levels drive the entry point of a batch-built HGraph. The level sampler draws from a
    // fixed-seed engine, but mapping those draws to uniforms is implementation defined: on libc++
    // six points can all fall on level zero. The entry point then stayed INVALID_ENTRY_POINT, so
    // Build succeeded while every search returned an empty result set.
    constexpr int64_t dim = 2;
    constexpr int64_t total = 6;
    constexpr const char* params = R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 2,
            "index_param": {
                "base_quantization_type": "fp32",
                "graph_type": "odescent",
                "max_degree": 6,
                "alpha": 1.2,
                "graph_iter_turn": 6,
                "neighbor_sample_rate": 0.3
            }
        })";
    std::vector<int64_t> ids{10, 20, 30, 40, 50, 60};
    std::vector<float> vectors{0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6};

    auto index = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(index.has_value());
    auto built = index.value()->Build(MakeBuildDataset(ids, vectors, total, dim));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    REQUIRE(index.value()->GetNumElements() == total);

    // 1.0 can skip neighbors probabilistically; this regression needs all six results.
    auto result =
        index.value()->KnnSearch(MakeBuildDataset(ids, vectors, 1, dim),
                                 total,
                                 R"({"hgraph":{"ef_search":100,"skip_ratio":0,"use_mci":false}})",
                                 vsag::FilterPtr{});
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == total);
    for (int64_t i = 0; i < total; ++i) {
        REQUIRE(result.value()->GetIds()[i] == ids[i]);
    }
}

TEST_CASE("HGraph ODescent indexes attributes for accepted input rows",
          "[ut][hgraph][build][odescent][filter]") {
    const bool duplicate_label = GENERATE(false, true);
    CAPTURE(duplicate_label);
    constexpr int64_t count = 64;
    constexpr int64_t dim = 4;
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 100);
    if (duplicate_label) {
        // Skipping row 2 shifts the inner IDs of subsequent rows relative to their attributes.
        ids[2] = ids[1];
    }
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<vsag::AttributeValue<int32_t>> attributes(count);
    std::vector<vsag::AttributeSet> sets(count);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
        attributes[i].name_ = "parity";
        attributes[i].GetValue().push_back(static_cast<int32_t>(i % 2));
        sets[i].attrs_.push_back(&attributes[i]);
    }
    auto data = MakeBuildDataset(ids, vectors, count, dim);
    data->AttributeSets(sets.data());
    constexpr const char* params = R"({
        "dtype":"float32","metric_type":"l2","dim":4,
        "index_param":{"base_quantization_type":"fp32","use_attribute_filter":true,
                       "graph_type":"odescent","max_degree":16,"build_thread_count":1}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    auto built = index->Build(data);
    REQUIRE(built.has_value());
    REQUIRE(built.value().size() == (duplicate_label ? 1U : 0U));

    vsag::SearchRequest request;
    request.query_ = MakeBuildDataset(ids, vectors, 1, dim);
    request.topk_ = 4;
    request.params_str_ = R"({"hgraph":{"ef_search":64}})";
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(parity, "1", "|"))";
    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == request.topk_);
    for (int64_t i = 0; i < request.topk_; ++i) {
        REQUIRE(result.value()->GetIds()[i] == ids[2 * i + 1]);
    }
}
