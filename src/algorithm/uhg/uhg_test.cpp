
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

#include "uhg.h"

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <cmath>
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <sstream>

#include "framework/test_reader.h"
#include "uhg_dense_scoring.h"
#include "uhg_exact_rng.h"
#include "uhg_grid_scan.h"
#include "uhg_legal_alpha.h"
#include "unittest.h"
#include "vsag/factory.h"

namespace vsag {
namespace {
struct HybridData {
    static constexpr uint64_t count = 40;
    static constexpr uint64_t dim = 8;
    std::vector<int64_t> ids;
    std::vector<float> dense;
    std::vector<uint32_t> terms;
    std::vector<float> values;
    std::vector<SparseVector> sparse;
    HybridData()
        : ids(count), dense(count * dim), terms(count * 3), values(count * 3), sparse(count) {
        std::mt19937 random(42);
        std::uniform_real_distribution<float> distribution(0.01F, 1.0F);
        for (uint64_t i = 0; i < count; ++i) {
            ids[i] = 100 + 7 * i;
            float norm = 0;
            for (uint64_t d = 0; d < dim; ++d) {
                dense[i * dim + d] = distribution(random);
                norm += dense[i * dim + d] * dense[i * dim + d];
            }
            for (uint64_t d = 0; d < dim; ++d) {
                dense[i * dim + d] /= std::sqrt(norm);
            }
            for (uint64_t t = 0; t < 3; ++t) {
                terms[i * 3 + t] = t * 10 + i % 5;
                values[i * 3 + t] = distribution(random);
            }
            sparse[i] = {3, terms.data() + i * 3, values.data() + i * 3};
        }
    }
    DatasetPtr
    Base() {
        return Dataset::Make()
            ->Owner(false)
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Float32Vectors(dense.data())
            ->SparseVectors(sparse.data());
    }
    DatasetPtr
    Query(uint64_t i = 3) {
        return Dataset::Make()
            ->Owner(false)
            ->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(dense.data() + i * dim)
            ->SparseVectors(sparse.data() + i);
    }
    std::vector<std::pair<double, int64_t>>
    Truth(const DatasetPtr& query, double alpha) {
        std::vector<std::pair<double, int64_t>> result;
        for (uint64_t i = 0; i < count; ++i) {
            double dd = 1, ds = 1;
            for (uint64_t d = 0; d < dim; ++d) {
                dd -= query->GetFloat32Vectors()[d] * dense[i * dim + d];
            }
            const auto& q = *query->GetSparseVectors();
            for (uint32_t a = 0; a < q.len_; ++a) {
                for (uint32_t b = 0; b < sparse[i].len_; ++b) {
                    if (q.ids_[a] == sparse[i].ids_[b]) {
                        ds -= q.vals_[a] * sparse[i].vals_[b];
                    }
                }
            }
            result.emplace_back(alpha * dd + (1 - alpha) * ds, ids[i]);
        }
        std::sort(result.begin(), result.end());
        return result;
    }
};

std::string
build_parameters(const std::string& index_param =
                     R"({"max_degree":40,"neighbors_per_alpha":40,"construction_candidates":40,
        "sindi":{"term_id_limit":100}})") {
    return R"({"dtype":"float32","metric_type":"ip","dim":8,"index_param":)" + index_param + "}";
}

IndexPtr
make_index(const std::string& parameters = build_parameters()) {
    auto result = Factory::CreateIndex("uhg", parameters);
    REQUIRE(result.has_value());
    return result.value();
}

std::string
search_parameters(float alpha, uint64_t ef = 40, bool pruning = true) {
    JsonType json;
    json["uhg"]["alpha"].SetFloat(alpha);
    json["uhg"]["ef_search"].SetUint64(ef);
    json["uhg"]["entry_points"].SetInt(1);
    json["uhg"]["use_pruning"].SetBool(pruning);
    return json.Dump();
}
}  // namespace

TEST_CASE("UHG dynamic weights match exact hybrid ground truth", "[uhg]") {
    HybridData data;
    auto index = make_index();
    REQUIRE(index->GetIndexType() == IndexType::UHG);
    REQUIRE(index->Build(data.Base()).value().empty());
    REQUIRE(index->GetNumElements() == HybridData::count);
    REQUIRE(index->GetMemoryUsage() > 0);
    REQUIRE(index->CheckIdExist(data.ids[0]));
    REQUIRE_FALSE(index->CheckIdExist(99999));
    REQUIRE(index->ExportIDs().value()->GetNumElements() == HybridData::count);
    for (float alpha : {0.0F, 0.17F, 0.5F, 0.73F, 1.0F}) {
        for (bool pruning : {false, true}) {
            auto result =
                index->KnnSearch(data.Query(), 5, search_parameters(alpha, 40, pruning)).value();
            auto truth = data.Truth(data.Query(), alpha);
            REQUIRE(result->GetDim() == 5);
            for (uint64_t j = 0; j < 5; ++j) {
                REQUIRE(result->GetIds()[j] == truth[j].second);
                REQUIRE(result->GetDistances()[j] == Catch::Approx(truth[j].first).margin(1e-5));
            }
        }
    }
    // Full seeds fill a smaller beam and exercise safe pruning/beam termination.
    auto params = R"({"uhg":{"alpha":0.7,"ef_search":8,"entry_points":8}})";
    auto conservative = index->KnnSearch(data.Query(), 5, params).value();
    auto unpruned =
        index
            ->KnnSearch(
                data.Query(),
                5,
                R"({"uhg":{"alpha":0.7,"ef_search":8,"entry_points":8,"use_pruning":false}})")
            .value();
    for (uint64_t j = 0; j < 5; ++j) {
        REQUIRE(conservative->GetIds()[j] == unpruned->GetIds()[j]);
    }
    auto future = std::async(std::launch::async, [&]() {
        return index->KnnSearch(data.Query(), 5, search_parameters(0.3F));
    });
    REQUIRE(index->KnnSearch(data.Query(), 5, search_parameters(0.8F)).has_value());
    REQUIRE(future.get().has_value());
}

TEST_CASE("UHG recovers a hybrid winner outside both guide top ones", "[uhg]") {
    int64_t ids[]{10, 20, 30};
    float dense[]{1, 0, 0.1F, 0, 0.7F, 0};
    uint32_t term = 3;
    float values[]{0.1F, 1, 0.7F};
    SparseVector sparse[]{{1, &term, values}, {1, &term, values + 1}, {1, &term, values + 2}};
    float qdense[]{1, 0};
    float qvalue = 1;
    SparseVector qsparse{1, &term, &qvalue};
    auto base = Dataset::Make()
                    ->Owner(false)
                    ->NumElements(3)
                    ->Dim(2)
                    ->Ids(ids)
                    ->Float32Vectors(dense)
                    ->SparseVectors(sparse);
    auto query = Dataset::Make()
                     ->Owner(false)
                     ->NumElements(1)
                     ->Dim(2)
                     ->Float32Vectors(qdense)
                     ->SparseVectors(&qsparse);
    auto index = make_index(R"({"dtype":"float32","dim":2,"metric_type":"ip",
        "index_param":{"neighbors_per_alpha":3,"construction_candidates":3}})");
    REQUIRE(index->Build(base).has_value());
    REQUIRE(index->KnnSearch(query, 1, search_parameters(0)).value()->GetIds()[0] == 20);
    REQUIRE(index->KnnSearch(query, 1, search_parameters(1)).value()->GetIds()[0] == 10);
    auto hybrid = index->KnnSearch(query, 1, search_parameters(0.5F)).value();
    REQUIRE(hybrid->GetIds()[0] == 30);
    REQUIRE(hybrid->GetDistances()[0] == Catch::Approx(0.3F));
}

TEST_CASE("UHG serialization restores dynamic queries", "[uhg]") {
    HybridData data;
    auto original = make_index();
    REQUIRE(original->Build(data.Base()).has_value());
    SECTION("binary set") {
        auto binary = original->Serialize().value();
        auto loaded = make_index();
        REQUIRE(loaded->Deserialize(binary).has_value());
        for (float alpha : {0.0F, 0.3F, 0.7F, 1.0F}) {
            auto before = original->KnnSearch(data.Query(), 5, search_parameters(alpha)).value();
            auto after = loaded->KnnSearch(data.Query(), 5, search_parameters(alpha)).value();
            for (uint64_t j = 0; j < 5; ++j) {
                REQUIRE(before->GetIds()[j] == after->GetIds()[j]);
                REQUIRE(before->GetDistances()[j] == after->GetDistances()[j]);
            }
        }
        REQUIRE_FALSE(loaded->Deserialize(binary).has_value());
    }
    SECTION("stream") {
        std::stringstream stream;
        REQUIRE(original->Serialize(stream).has_value());
        auto loaded = make_index();
        REQUIRE(loaded->Deserialize(stream).has_value());
        REQUIRE(loaded->GetNumElements() == HybridData::count);
    }
    SECTION("reader set") {
        auto binary = original->Serialize().value();
        ReaderSet readers;
        for (const auto& key : binary.GetKeys()) {
            readers.Set(key, std::make_shared<fixtures::TestReader>(binary.Get(key)));
        }
        auto loaded = make_index();
        REQUIRE(loaded->Deserialize(readers).has_value());
        auto result = loaded->KnnSearch(data.Query(), 5, search_parameters(0.5F)).value();
        auto truth = data.Truth(data.Query(), 0.5);
        for (uint64_t j = 0; j < 5; ++j) {
            REQUIRE(result->GetIds()[j] == truth[j].second);
        }
    }
    SECTION("write callback") {
        std::vector<char> bytes;
        auto written = original->Serialize([&](uint64_t offset, uint64_t length, const void* data) {
            bytes.resize(offset + length);
            std::memcpy(bytes.data() + offset, data, length);
        });
        REQUIRE(written.has_value());
        auto loaded = make_index();
        std::stringstream stream(std::string(bytes.begin(), bytes.end()));
        REQUIRE(loaded->Deserialize(stream).has_value());
        REQUIRE(loaded->GetNumElements() == HybridData::count);
    }
    SECTION("incompatible parameters") {
        auto binary = original->Serialize().value();
        auto loaded = make_index(build_parameters(R"({"max_degree":8})"));
        REQUIRE_FALSE(loaded->Deserialize(binary).has_value());
        REQUIRE(loaded->GetNumElements() == 0);
    }
}

TEST_CASE("UHG validates data and parameters", "[uhg]") {
    HybridData data;
    auto index = make_index();
    SECTION("duplicate IDs do not partially build") {
        data.ids[1] = data.ids[0];
        REQUIRE_FALSE(index->Build(data.Base()).has_value());
        REQUIRE(index->GetNumElements() == 0);
        data.ids[1] = 12345;
        REQUIRE(index->Build(data.Base()).has_value());
    }
    SECTION("missing dense or sparse") {
        auto base = data.Base();
        base->SparseVectors(nullptr);
        REQUIRE_FALSE(index->Build(base).has_value());
        base->SparseVectors(data.sparse.data())->Float32Vectors(nullptr);
        REQUIRE_FALSE(index->Build(base).has_value());
    }
    SECTION("invalid sparse vector") {
        data.terms[1] = data.terms[0];
        REQUIRE_FALSE(index->Build(data.Base()).has_value());
    }
    SECTION("invalid values") {
        data.values[0] = -1;
        REQUIRE_FALSE(index->Build(data.Base()).has_value());
        data.values[0] = 1;
        data.dense[0] = std::numeric_limits<float>::quiet_NaN();
        REQUIRE_FALSE(index->Build(data.Base()).has_value());
    }
    SECTION("empty base sparse vector") {
        data.sparse[0].len_ = 0;
        REQUIRE_FALSE(index->Build(data.Base()).has_value());
    }
    SECTION("invalid query parameters and unsupported operations") {
        REQUIRE(index->Build(data.Base()).has_value());
        for (const auto* p : {R"({"alpha":-0.1})",
                              R"({"alpha":1.1})",
                              R"({"ef_search":1})",
                              R"({"entry_points":0})",
                              R"({"pruning_scale":2})",
                              R"({"ef_search":1.5})",
                              R"({"use_pruning":1})",
                              "[]"}) {
            REQUIRE_FALSE(index->KnnSearch(data.Query(), 5, p).has_value());
        }
        REQUIRE_FALSE(index->Build(data.Base()).has_value());
        REQUIRE_FALSE(index->Add(data.Base()).has_value());
        REQUIRE_FALSE(index->RangeSearch(data.Query(), 1, "{}").has_value());
        REQUIRE_FALSE(index->Remove(data.ids[0]).has_value());
        REQUIRE_FALSE(index->CheckFeature(SUPPORT_ADD_AFTER_BUILD));
        REQUIRE_FALSE(index->CheckFeature(SUPPORT_DELETE_BY_ID));
        auto thresholded =
            index
                ->KnnSearch(
                    data.Query(), 5, R"({"uhg":{"alpha":0.5,"ef_search":40},"threshold":-100})")
                .value();
        REQUIRE(thresholded->GetDim() == 0);
    }
    SECTION("empty query sparse vector and no overlapping terms") {
        REQUIRE(index->Build(data.Base()).has_value());
        SparseVector empty;
        auto query = data.Query()->SparseVectors(&empty);
        auto result = index->KnnSearch(query, 5, search_parameters(0.5F)).value();
        auto truth = data.Truth(query, 0.5);
        for (uint64_t j = 0; j < 5; ++j) {
            REQUIRE(result->GetIds()[j] == truth[j].second);
        }
        uint32_t term = 90;
        float value = 1;
        SparseVector unrelated{1, &term, &value};
        query->SparseVectors(&unrelated);
        REQUIRE(index->KnnSearch(query, 5, search_parameters(0.2F)).has_value());
    }
}

TEST_CASE("UHG validates creation parameters", "[uhg]") {
    REQUIRE(Factory::CreateIndex("uhg", R"({"dim":8,"dtype":"float32","metric_type":"ip"})")
                .has_value());
    for (const auto* p : {R"({"alpha_intervals":0})",
                          R"({"alpha_intervals":1001})",
                          R"({"alpha_sampling":"adaptive"})",
                          R"({"alpha_sampling":1})",
                          R"({"alpha_sampling":null})",
                          R"({"candidate_search":"pareto"})",
                          R"({"candidate_search":"reverse"})",
                          R"({"grid_rng_candidates_per_alpha":10})",
                          R"({"alpha_sampling":"grid_rng","grid_rng_candidates_per_alpha":-1})",
                          R"({"alpha_sampling":"grid_rng","grid_rng_candidates_per_alpha":1.5})",
                          R"({"candidate_search":"reverse","alpha_sampling":"exact_rng"})",
                          R"({"alpha_sampling":"legal_weighted","candidate_search":true})",
                          R"({"alpha_sampling":"legal_weighted","candidate_search":"unknown"})",
                          R"({"max_degree":-1})",
                          R"({"max_degree":1.5})",
                          R"({"neighbors_per_alpha":100,"construction_candidates":10})",
                          R"({"hgraph":{"base_quantization_type":"sq8"}})",
                          R"({"sindi":{"use_quantization":true}})",
                          R"({"sindi":{"doc_prune_ratio":0.1}})",
                          R"({"sindi":[]})"}) {
        REQUIRE_FALSE(Factory::CreateIndex("uhg", build_parameters(p)).has_value());
    }
    REQUIRE_FALSE(Factory::CreateIndex("uhg", R"({"dim":8,"dtype":"float32","metric_type":"l2"})")
                      .has_value());
}

TEST_CASE("UHG ID filters keep bridge nodes traversable", "[uhg]") {
    HybridData data;
    auto index = make_index();
    REQUIRE(index->Build(data.Base()).has_value());
    auto params = search_parameters(0.5F);
    // The function overload returns true to exclude an ID.
    auto filtered =
        index
            ->KnnSearch(data.Query(), 5, params, std::function<bool(int64_t)>([&](int64_t id) {
                            return id == data.ids[3];
                        }))
            .value();
    auto truth = data.Truth(data.Query(), 0.5);
    truth.erase(
        std::remove_if(
            truth.begin(), truth.end(), [&](const auto& p) { return p.second == data.ids[3]; }),
        truth.end());
    for (uint64_t j = 0; j < 5; ++j) {
        REQUIRE(filtered->GetIds()[j] == truth[j].second);
    }
    auto none =
        index
            ->KnnSearch(
                data.Query(), 5, params, std::function<bool(int64_t)>([](int64_t) { return true; }))
            .value();
    REQUIRE(none->GetDim() == 0);
}

TEST_CASE("UHG alpha-cover selects frequent neighbors within degree budget", "[uhg]") {
    HybridData data;
    auto index = make_index(build_parameters(R"({"max_degree":4,"neighbors_per_alpha":3,
        "construction_candidates":40,"alpha_intervals":2,"sindi":{"term_id_limit":100}})"));
    REQUIRE(index->Build(data.Base()).has_value());
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    IOStreamReader reader(stream);
    uint32_t magic;
    StreamReader::ReadObj(reader, magic);
    REQUIRE(magic == 0x55484702);
    auto parameters = StreamReader::ReadString(reader);
    int64_t dim;
    StreamReader::ReadObj(reader, dim);
    std::vector<int64_t> ids;
    std::vector<double> norms;
    StreamReader::ReadVector(reader, ids);
    StreamReader::ReadVector(reader, norms);
    for (uint64_t i = 0; i < HybridData::count; ++i) {
        std::unordered_map<int64_t, uint64_t> frequency;
        for (double alpha : {0.0, 0.5, 1.0}) {
            auto candidates = data.Truth(data.Query(i), alpha);
            candidates.erase(std::remove_if(candidates.begin(),
                                            candidates.end(),
                                            [&](auto& pair) { return pair.second == data.ids[i]; }),
                             candidates.end());
            for (uint64_t j = 0; j < 3; ++j) {
                ++frequency[candidates[j].second];
            }
        }
        std::vector<std::pair<uint64_t, int64_t>> expected;
        for (auto [id, count] : frequency) {
            expected.emplace_back(count, id);
        }
        std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
            return a.first == b.first ? a.second < b.second : a.first > b.first;
        });
        std::vector<uint32_t> edges;
        StreamReader::ReadVector(reader, edges);
        REQUIRE(edges.size() == std::min(uint64_t{4}, uint64_t(expected.size())));
        for (uint64_t j = 0; j < edges.size(); ++j) {
            REQUIRE(ids[edges[j]] == expected[j].second);
        }
    }
}

TEST_CASE("UHG legal alpha sampling changes the built graph and survives serialization", "[uhg]") {
    // Each of the six coordinates belongs to one document pair. Every pairwise IP
    // is exactly representable. From x, y wins only between 21/64 and 23/64.
    int64_t ids[]{9001, 72, 4004, 51};  // x, z, w, y
    float dense[][8]{{85.0F / 256, 169.0F / 256, 0.5F},
                     {1, 0, 0, 0.25F, 0.75F},
                     {0, 1, 0, 1, 0, 0.75F},
                     {0, 0, 1, 0, 1, 1}};
    uint32_t terms[]{0, 1, 2, 3, 4, 5};
    float weights[][6]{{149.0F / 256, 105.0F / 256, 0.5F},
                       {1, 0, 0, 0.25F, 0.75F},
                       {0, 1, 0, 1, 0, 0.75F},
                       {0, 0, 1, 0, 1, 1}};
    SparseVector sparse[]{{6, terms, weights[0]},
                          {6, terms, weights[1]},
                          {6, terms, weights[2]},
                          {6, terms, weights[3]}};
    auto base = Dataset::Make()
                    ->Owner(false)
                    ->NumElements(4)
                    ->Dim(8)
                    ->Ids(ids)
                    ->Float32Vectors(dense[0])
                    ->SparseVectors(sparse);
    auto query = Dataset::Make()
                     ->Owner(false)
                     ->NumElements(1)
                     ->Dim(8)
                     ->Float32Vectors(dense[0])
                     ->SparseVectors(sparse);
    auto config = [](const char* mode, const char* search = nullptr) {
        auto params = JsonType::Parse(R"({"max_degree":3,"neighbors_per_alpha":1,
            "construction_candidates":4,"alpha_intervals":10,"sindi":{"term_id_limit":100}})");
        if (mode != nullptr) {
            params["alpha_sampling"].SetString(mode);
        }
        if (search != nullptr) {
            params["candidate_search"].SetString(search);
        }
        return build_parameters(params.Dump());
    };
    auto source_neighbors = [&](const IndexPtr& index, const char* expected_mode) {
        std::stringstream stream;
        REQUIRE(index->Serialize(stream).has_value());
        IOStreamReader reader(stream);
        uint32_t magic;
        StreamReader::ReadObj(reader, magic);
        REQUIRE(magic == 0x55484702);
        auto header = JsonType::Parse(StreamReader::ReadString(reader));
        REQUIRE(header.Contains("alpha_sampling") == (expected_mode != nullptr));
        if (expected_mode != nullptr) {
            REQUIRE(header["alpha_sampling"].GetString() == expected_mode);
        }
        int64_t dim;
        StreamReader::ReadObj(reader, dim);
        std::vector<int64_t> labels;
        std::vector<double> norms;
        StreamReader::ReadVector(reader, labels);
        StreamReader::ReadVector(reader, norms);
        REQUIRE(labels.size() == 4);
        std::vector<int64_t> neighbors;
        for (auto label : labels) {
            std::vector<uint32_t> edges;
            StreamReader::ReadVector(reader, edges);
            if (label == ids[0]) {
                for (auto e : edges) {
                    REQUIRE(e < labels.size());
                    neighbors.push_back(labels[e]);
                }
            }
        }
        std::sort(neighbors.begin(), neighbors.end());
        return neighbors;
    };

    auto original = make_index(config(nullptr));
    REQUIRE(original->Build(base).has_value());
    const std::vector<int64_t> grid_neighbors{72, 4004};
    REQUIRE(source_neighbors(original, nullptr) == grid_neighbors);
    const auto uniform_archive = original->Serialize().value();
    original.reset();
    {
        auto explicit_uniform = make_index(config("uniform"));
        REQUIRE(explicit_uniform->Deserialize(uniform_archive).has_value());
        REQUIRE(source_neighbors(explicit_uniform, nullptr) == grid_neighbors);
    }

    {
        auto positions = make_index(config("legal_positions"));
        REQUIRE(positions->Build(base).has_value());
        const auto neighbors = source_neighbors(positions, "legal_positions");
        const auto archive = positions->Serialize().value();
        positions.reset();
        auto loaded_positions = make_index(config("legal_positions"));
        REQUIRE_FALSE(loaded_positions->Deserialize(uniform_archive).has_value());
        REQUIRE(loaded_positions->Deserialize(archive).has_value());
        REQUIRE(source_neighbors(loaded_positions, "legal_positions") == neighbors);
        loaded_positions.reset();
        auto wrong_mode = make_index(config("legal_interval"));
        REQUIRE_FALSE(wrong_mode->Deserialize(archive).has_value());
    }
    {
        auto weighted = make_index(config("legal_weighted"));
        REQUIRE(weighted->Build(base).has_value());
        const auto neighbors = source_neighbors(weighted, "legal_weighted");
        REQUIRE_FALSE(neighbors.empty());
        const auto archive = weighted->Serialize().value();
        weighted.reset();
        auto loaded_weighted = make_index(config("legal_weighted"));
        REQUIRE_FALSE(loaded_weighted->Deserialize(uniform_archive).has_value());
        REQUIRE(loaded_weighted->Deserialize(archive).has_value());
        REQUIRE(source_neighbors(loaded_weighted, "legal_weighted") == neighbors);
        REQUIRE(
            loaded_weighted->KnnSearch(query, 4, search_parameters(0.5F, 4, false)).has_value());
        loaded_weighted.reset();
        auto dual = make_index(config("legal_weighted", "dual_guide"));
        REQUIRE(dual->Deserialize(archive).has_value());
        dual.reset();
        auto gps = make_index(config("legal_weighted", "pareto"));
        REQUIRE_FALSE(gps->Deserialize(archive).has_value());
        REQUIRE(gps->Build(base).has_value());
        auto gps_archive = gps->Serialize().value();
        auto gps_neighbors = source_neighbors(gps, "legal_weighted");
        gps.reset();
        auto original_config = make_index(config("legal_weighted"));
        REQUIRE_FALSE(original_config->Deserialize(gps_archive).has_value());
        original_config.reset();
        auto restored = make_index(config("legal_weighted", "pareto"));
        REQUIRE(restored->Deserialize(gps_archive).has_value());
        REQUIRE(source_neighbors(restored, "legal_weighted") == gps_neighbors);
        REQUIRE(restored->KnnSearch(query, 4, search_parameters(0.5F, 4, false)).has_value());
    }
    auto legal = make_index(config("legal_interval"));
    REQUIRE(legal->Build(base).has_value());
    const std::vector<int64_t> legal_neighbors{51, 72, 4004};
    REQUIRE(source_neighbors(legal, "legal_interval") == legal_neighbors);
    const auto legal_archive = legal->Serialize().value();
    {
        auto wrong_mode = make_index(config(nullptr));
        REQUIRE_FALSE(wrong_mode->Deserialize(legal_archive).has_value());
        REQUIRE(wrong_mode->GetNumElements() == 0);
    }
    auto loaded = make_index(config("legal_interval"));
    REQUIRE_FALSE(loaded->Deserialize(uniform_archive).has_value());
    REQUIRE(loaded->GetNumElements() == 0);
    REQUIRE(loaded->Deserialize(legal_archive).has_value());
    REQUIRE(source_neighbors(loaded, "legal_interval") == legal_neighbors);
    for (auto alpha : {0.0F, 11.0F / 32, 1.0F}) {
        auto params = search_parameters(alpha, 4, false);
        auto before = legal->KnnSearch(query, 4, params).value();
        auto after = loaded->KnnSearch(query, 4, params).value();
        REQUIRE(before->GetDim() == 4);
        REQUIRE(after->GetDim() == 4);
        int64_t best_other = -1;
        for (int i = 0; i < 4; ++i) {
            REQUIRE(after->GetIds()[i] == before->GetIds()[i]);
            REQUIRE(after->GetDistances()[i] == before->GetDistances()[i]);
            if (best_other == -1 && after->GetIds()[i] != ids[0]) {
                best_other = after->GetIds()[i];
            }
        }
        const auto expected = alpha == 0 ? ids[1] : (alpha == 1 ? ids[2] : ids[3]);
        REQUIRE(best_other == expected);
    }
}

TEST_CASE("UHG legal positions vote over the full candidate pool", "[uhg]") {
    using namespace uhg_detail;
    SECTION("a nonuniform sample changes the votes and zero votes never fill unused slots") {
        // Pair distances keep every candidate legal over [0, 1]. Uniform misses the
        // interval (15/128, 17/128) where node 17 ranks first. Gap bisection samples 1/8.
        const std::vector<BuildCandidate> candidates{{9, 8, 1.0 + 49.0 / 128, 49.0 / 128},
                                                     {7, 5, -47.0 / 128, 81.0 / 128},
                                                     {17, 3, 0.5, 0.5},
                                                     {4, 1, 3.0, 3.0}};
        auto pair = [](uint32_t, uint32_t) { return std::make_pair(10.0, 10.0); };
        const std::vector<uint32_t> uniform{7, 9};
        const std::vector<uint32_t> positions{7, 9, 17};
        REQUIRE(SelectBuildNeighbors(candidates, AlphaSampling::UNIFORM, 10, 1, 4, pair) ==
                uniform);
        REQUIRE(SelectBuildNeighbors(candidates, AlphaSampling::LEGAL_POSITIONS, 10, 1, 4, pair) ==
                positions);
        // Node 4 is a witness when all four places are available, even though it never wins.
        REQUIRE(SelectBuildNeighbors(candidates, AlphaSampling::LEGAL_INTERVAL, 10, 1, 4, pair)
                    .size() == 4);
    }
    SECTION("a fully occluded candidate can still receive a vote") {
        const std::vector<BuildCandidate> candidates{{8, 57, 0, 0}, {9, 75, 1, 1}, {10, 90, 2, 2}};
        auto pair = [](uint32_t, uint32_t) { return std::make_pair(0.0, 0.0); };
        const auto graph = BuildWitnessGraph(candidates, 3, pair);
        REQUIRE(graph.legal[1].empty());
        const std::vector<uint32_t> expected{8, 9};
        REQUIRE(SelectBuildNeighbors(candidates, AlphaSampling::LEGAL_POSITIONS, 10, 2, 3, pair) ==
                expected);
    }
}

TEST_CASE("UHG witness occlusion preserves exact ties and isolated legal points", "[uhg]") {
    using namespace uhg_detail;
    std::vector<BuildCandidate> c{{83, 201, 0.5, 0.5},
                                  {714, 601, 171.0 / 256, 107.0 / 256},
                                  {19, 44, 87.0 / 256, 151.0 / 256}};
    double hi = 23.0 / 64;
    SECTION("a positive-width interval between adjacent uniform samples") {
    }
    SECTION("a singleton where two strict inequalities become equalities") {
        c[2].sparse = 149.0 / 256;
        c[2].dense = 85.0 / 256;
        hi = 21.0 / 64;
    }
    auto pair = [&](uint32_t a, uint32_t b) {
        REQUIRE(a != b);
        REQUIRE((a == 83 || a == 714 || a == 19));
        REQUIRE((b == 83 || b == 714 || b == 19));
        double d = a == 83 || b == 83 ? 0.25 : 0.75;
        return std::make_pair(d, d);
    };
    auto graph = BuildWitnessGraph(c, 2, pair);
    REQUIRE(graph.witnesses.size() == 2);
    REQUIRE(graph.legal.size() == c.size());
    REQUIRE(graph.legal[0].size() == 1);
    const auto& range = graph.legal[0].front();
    REQUIRE(range.lo == 21.0 / 64);
    REQUIRE(range.hi == hi);
    REQUIRE(range.include_lo);
    REQUIRE(range.include_hi);
    auto samples = ChooseAlphas(graph, 10);
    REQUIRE(samples.size() == 11);
    if (range.lo < range.hi) {
        REQUIRE(std::any_of(samples.begin(), samples.end(), [&](const AlphaSample& s) {
            return s.alpha > range.lo && s.alpha < range.hi &&
                   std::find(s.targets.begin(), s.targets.end(), 0U) != s.targets.end();
        }));
    } else {
        const std::vector<AlphaSample> at_tie{{range.lo, {}}};
        const auto selected = SelectLegalNeighbors(c, graph, at_tie, 3, 3);
        REQUIRE(std::find(selected.begin(), selected.end(), c[0].node) != selected.end());
    }
}

TEST_CASE("UHG legal weighted selects only positive legal mass and breaks ties by label", "[uhg]") {
    using namespace uhg_detail;
    const AlphaInterval all{0, 1, true, true};
    const std::vector<BuildCandidate> candidates{
        {17, 11, 0.2, 0.2}, {3, 5, 0.2, 0.2}, {99, 1, 0, 0}, {88, 0, 0, 0}, {52, 2, 0.9, 0.9}};
    WitnessGraph graph;
    graph.legal = {{all}, {all}, {{0.45, 0.55, true, true}}, {{0, 0, true, true}}, {all}};
    graph.witnesses = {4};
    const std::vector<AlphaSample> samples{{0, {}}, {0.5, {2}}, {1, {}}};
    auto select = [&](uint64_t top_k, uint64_t degree) {
        return SelectLegalNeighbors(
            candidates, graph, samples, top_k, degree, AlphaSampling::LEGAL_WEIGHTED);
    };
    // Edge 3 wins throughout. Edge 17 wins at 1 (mass 0.25); edge 99 earns only 0.10.
    const std::vector<uint32_t> positive{3, 17, 99};
    REQUIRE(select(2, 5) == positive);
    REQUIRE(select(2, 2) == std::vector<uint32_t>{3, 17});
    REQUIRE(select(2, 0).empty());
    graph.legal[2].clear();
    graph.legal[3].clear();
    // Both broad edges now have mass 1; smaller external label wins the final slot.
    REQUIRE(select(2, 1) == std::vector<uint32_t>{3});
}

TEST_CASE("UHG legal sampling protects a narrow Top-32 candidate outside the first four", "[uhg]") {
    using namespace uhg_detail;
    std::vector<BuildCandidate> candidates;
    WitnessGraph graph;
    for (uint32_t i = 0; i < 34; ++i) {
        candidates.push_back({1003U + 37U * i, 5000 - 17 * int64_t(i), i / 32.0, i / 32.0});
        graph.legal.push_back({{0, 1, true, true}});
    }
    graph.witnesses = {0};
    // On this interval both targets are legal. Only candidate 9 (rank 10)
    // belongs to the true Top-32. Candidate 33 has rank 34.
    graph.legal[9] = graph.legal[33] = {{21.0 / 64, 23.0 / 64, true, true}};
    auto samples = ChooseAlphas(graph, 10);
    REQUIRE(samples.size() == 11);
    auto chosen = SelectLegalNeighbors(candidates, graph, samples, 32, 2);
    std::sort(chosen.begin(), chosen.end());
    const std::vector<uint32_t> expected{candidates[0].node, candidates[9].node};
    REQUIRE(chosen == expected);
    auto top_eight = SelectLegalNeighbors(candidates, graph, samples, 8, 2);
    REQUIRE(std::find(top_eight.begin(), top_eight.end(), candidates[9].node) == top_eight.end());
    REQUIRE(std::find(top_eight.begin(), top_eight.end(), candidates[33].node) == top_eight.end());
    auto endpoints = ChooseAlphas(graph, 1);
    REQUIRE(endpoints.size() == 2);
    REQUIRE(endpoints.front().alpha == 0);
    REQUIRE(endpoints.back().alpha == 1);
}

TEST_CASE("UHG consults a witness only on its own legal interval", "[uhg]") {
    using namespace uhg_detail;
    // The sparse winner w blocks z only below 1/2. z would block y on the
    // entire domain if z's own legality were ignored.
    const uint32_t w = 804, z = 38, y = 72;
    const std::vector<BuildCandidate> c{
        {w, 900, 0.75, 0.25}, {z, 500, 0.5, 0.5}, {y, 300, 0.625, 0.625}};
    auto graph = BuildWitnessGraph(c, 2, [&](uint32_t a, uint32_t b) {
        double distance = (a == w && b == y) || (a == y && b == w) ? 1.0 : 0.25;
        return std::make_pair(distance, distance);
    });
    REQUIRE(graph.legal[1].size() == 1);
    REQUIRE(graph.legal[1][0].lo == 0.5);
    REQUIRE(graph.legal[1][0].include_lo);
    REQUIRE(graph.legal[1][0].hi == 1);
    REQUIRE(graph.legal[2].size() == 1);
    REQUIRE(graph.legal[2][0].lo == 0);
    REQUIRE(graph.legal[2][0].include_lo);
    REQUIRE(graph.legal[2][0].hi == 0.5);
    REQUIRE_FALSE(graph.legal[2][0].include_hi);
}

TEST_CASE("UHG legal construction scores the original paired vector rows", "[uhg]") {
    float a[]{2, 3}, b[]{1, 4};
    uint32_t at[]{1, 3, 9}, bt[]{2, 3};
    float av[]{1, 4, 8}, bv[]{5, 0.5};
    SparseVector sa{3, at, av}, sb{2, bt, bv};
    auto score = uhg_detail::RawBuildDistance(a, b, 2, sa, sb);
    REQUIRE(score.first == -13);
    REQUIRE(score.second == -1);
    // The two finite FP32 inputs still have an ordered distance when the FP32 IP overflows.
    a[0] = std::numeric_limits<float>::max();
    b[0] = 4;
    auto large = uhg_detail::RawBuildDistance(a, b, 2, sa, sb);
    REQUIRE(large.first == 1.0 - (static_cast<double>(a[0]) * 4 + 12));
}

TEST_CASE("UHG equal endpoint scores keep ties legal without fetching pair distances", "[uhg]") {
    using namespace uhg_detail;
    const std::vector<BuildCandidate> c{
        {901, 55, 0.5, 0.5}, {17, 12, 0.5, 0.5}, {261, 31, 0.5, 0.5}};
    size_t calls = 0;
    auto graph = BuildWitnessGraph(c, 1, [&](uint32_t, uint32_t) {
        ++calls;
        return std::make_pair(0.0, 0.0);
    });
    REQUIRE(calls == 0);
    REQUIRE(graph.witnesses == std::vector<uint32_t>{1});
    for (const auto& r : graph.legal) {
        REQUIRE(r.size() == 1);
        REQUIRE(r[0].lo == 0);
        REQUIRE(r[0].hi == 1);
        REQUIRE(r[0].include_lo);
        REQUIRE(r[0].include_hi);
    }
    auto selected = SelectLegalNeighbors(c, graph, ChooseAlphas(graph, 1), 1, 1);
    REQUIRE(selected == std::vector<uint32_t>{17});
}

TEST_CASE("UHG rejects damaged payloads without publishing partial state", "[uhg]") {
    HybridData data;
    auto original = make_index();
    REQUIRE(original->Build(data.Base()).has_value());
    std::stringstream stream;
    REQUIRE(original->Serialize(stream).has_value());
    auto bytes = stream.str();
    SECTION("invalid version") {
        bytes[0] = 0;
    }
    SECTION("truncated payload") {
        bytes.resize(bytes.size() / 2);
    }
    SECTION("oversized header length") {
        uint64_t length = UINT64_MAX;
        std::memcpy(bytes.data() + sizeof(uint32_t), &length, sizeof(length));
    }
    auto loaded = make_index();
    std::stringstream damaged(bytes);
    REQUIRE_FALSE(loaded->Deserialize(damaged).has_value());
    REQUIRE(loaded->GetNumElements() == 0);
    REQUIRE(loaded->Build(data.Base()).has_value());
}

TEST_CASE("UHG handles a singleton and requests larger than the dataset", "[uhg]") {
    HybridData data;
    auto index = make_index();
    auto base = data.Base()->NumElements(1);
    REQUIRE(index->Build(base).has_value());
    for (float alpha : {0.0F, 0.5F, 1.0F}) {
        auto result = index->KnnSearch(data.Query(), 5, search_parameters(alpha)).value();
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == data.ids[0]);
    }
    REQUIRE_FALSE(index->UpdateId(data.ids[0], 12345).has_value());
    REQUIRE(index->CheckIdExist(data.ids[0]));
    REQUIRE_FALSE(index->CheckIdExist(12345));
    auto empty = make_index();
    auto binary = empty->Serialize().value();
    auto loaded = make_index();
    REQUIRE(loaded->Deserialize(binary).has_value());
    REQUIRE(loaded->GetNumElements() == 0);
    REQUIRE(loaded->Build(base).has_value());
}
TEST_CASE("UHG keeps legacy graph archives readable and validates forward counts", "[uhg]") {
    HybridData data;
    auto original = make_index();
    REQUIRE(original->Build(data.Base()).has_value());
    std::stringstream stream;
    REQUIRE(original->Serialize(stream).has_value());
    auto bytes = stream.str();
    IOStreamReader reader(stream);
    uint32_t magic;
    StreamReader::ReadObj(reader, magic);
    auto parameters = StreamReader::ReadString(reader);
    int64_t dim;
    StreamReader::ReadObj(reader, dim);
    std::vector<int64_t> ids;
    std::vector<double> norms;
    StreamReader::ReadVector(reader, ids);
    StreamReader::ReadVector(reader, norms);
    for (uint64_t i = 0; i < ids.size(); ++i) {
        std::vector<uint32_t> edges;
        StreamReader::ReadVector(reader, edges);
    }
    for (int i = 0; i < 2; ++i) {
        uint64_t size;
        StreamReader::ReadObj(reader, size);
        reader.Seek(reader.GetCursor() + size);
    }
    auto forward_offset = reader.GetCursor();
    SECTION("legacy archive") {
        bytes.resize(forward_offset);
        magic = 0x55484701;
        std::memcpy(bytes.data(), &magic, sizeof(magic));
        auto legacy = make_index();
        std::stringstream input(bytes);
        REQUIRE(legacy->Deserialize(input).has_value());
        for (float alpha : {0.0F, 0.3F, 0.7F, 1.0F}) {
            auto result = legacy->KnnSearch(data.Query(), 5, search_parameters(alpha)).value();
            auto truth = data.Truth(data.Query(), alpha);
            for (uint64_t j = 0; j < 5; ++j) {
                REQUIRE(result->GetIds()[j] == truth[j].second);
            }
        }
        std::stringstream upgraded;
        REQUIRE(legacy->Serialize(upgraded).has_value());
        auto again = make_index();
        REQUIRE(again->Deserialize(upgraded).has_value());
    }
    SECTION("forward vector count mismatch") {
        uint32_t wrong_count = HybridData::count - 1;
        std::memcpy(
            bytes.data() + forward_offset + sizeof(bool), &wrong_count, sizeof(wrong_count));
        auto loaded = make_index();
        std::stringstream input(bytes);
        REQUIRE_FALSE(loaded->Deserialize(input).has_value());
        REQUIRE(loaded->GetNumElements() == 0);
        REQUIRE(loaded->Build(data.Base()).has_value());
    }
}
TEST_CASE("UHG dense guide hits preserve FP32 reduction and reusable scratch", "[uhg]") {
    constexpr size_t dim = 97;
    std::mt19937 random(71);
    std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
    std::vector<float> matrix(32 * dim), query(dim);
    for (float& x : matrix) x = sample(random);
    for (float& x : query) x = sample(random);

    const std::vector<uint32_t> guide_ids{1, 2, 3, 4, 9};
    std::vector<float> guide_scores(guide_ids.size(), 0);
    uhg_detail::score_dense_rows(
        matrix.data(), dim, query.data(), dim, guide_ids, guide_scores.data());
    GuideDistanceCache cache(8);
    cache.Record(guide_ids.data(), guide_ids.size(), guide_scores.data());
    float value = 0;
    REQUIRE(cache.Lookup(1, true, value));
    REQUIRE_FALSE(cache.Lookup(1, false, value));
    REQUIRE(cache.Lookup(9, false, value));
    REQUIRE_FALSE(cache.Lookup(9, true, value));
    uhg_detail::DenseMisses scratch;
    // Exercise repeated scratch sizes, reordered lanes, padded misses, a scalar tail, and full misses.
    const std::vector<std::vector<uint32_t>> batches{{1, 7, 3, 12, 9},
                                                     {3, 14, 8, 4, 1},
                                                     {11, 12, 13, 14, 15, 16, 17},
                                                     {9},
                                                     {3, 1, 4, 2},
                                                     {1, 14, 15, 16, 8, 2, 3, 9, 4, 5}};
    for (const auto& batch : batches) {
        std::vector<float> expected(batch.size(), 0), actual(batch.size(), 0);
        uhg_detail::score_dense_rows(matrix.data(), dim, query.data(), dim, batch, expected.data());
        uhg_detail::score_with_guide_cache(
            cache, scratch, matrix.data(), dim, query.data(), dim, batch, actual.data());
        REQUIRE(std::memcmp(actual.data(), expected.data(), batch.size() * sizeof(float)) == 0);
    }
    const uint32_t collider = 9 + 1024;
    const float replacement = 42.0f;
    cache.Record(&collider, 1, &replacement);
    REQUIRE_FALSE(cache.Lookup(9, false, value));
    REQUIRE(cache.Lookup(collider, false, value));
    REQUIRE(value == replacement);
}

TEST_CASE("UHG dense guide recording is query scoped", "[uhg]") {
    GuideDistanceCache first(8), nested(8);
    int q1 = 0, q2 = 0;
    using Capture = GuideDistanceCache::Capture;
    REQUIRE(Capture::For(nullptr, &q1) == nullptr);
    {
        Capture outer(&first, nullptr, &q1);
        REQUIRE(Capture::For(nullptr, &q1) == &first);
        REQUIRE(Capture::For(nullptr, &q2) == nullptr);
        REQUIRE(std::async(std::launch::async, [&] { return Capture::For(nullptr, &q1); }).get() ==
                nullptr);
        {
            Capture inner(&nested, nullptr, &q2);
            REQUIRE(Capture::For(nullptr, &q2) == &nested);
            REQUIRE(Capture::For(nullptr, &q1) == nullptr);
        }
        REQUIRE(Capture::For(nullptr, &q1) == &first);
    }
    REQUIRE(Capture::For(nullptr, &q1) == nullptr);
}

TEST_CASE("UHG Pareto search discovers a compromise through a deeper frontier", "[uhg]") {
    const std::vector<std::vector<uint32_t>> graph{
        {0, 5, 2, 1, 2}, {1, 0, 3, 3}, {3, 0}, {0, 4, 1, 3}, {2, 4, 3}, {6}, {}};
    const std::vector<int64_t> labels{30, 100, 12, 701, -40, 3, 54};
    const std::vector<std::pair<double, double>> scores{
        {0, 0}, {0, 5}, {5, 0}, {9, 9}, {1, 1}, {10, 10}, {0, 0}};
    std::vector<int> calls(graph.size());
    auto distance = [&](uint32_t u, uint32_t v) {
        REQUIRE(u == 0);
        ++calls.at(v);
        return scores.at(v);
    };
    auto result = uhg_detail::SearchParetoCandidates(0, graph, labels, 8, distance);
    std::vector<uint32_t> nodes;
    for (const auto& c : result) {
        nodes.push_back(c.node);
        REQUIRE(c.label == labels[c.node]);
        REQUIRE(c.dense == scores[c.node].first);
        REQUIRE(c.sparse == scores[c.node].second);
    }
    // Node 3 is dominated by both guide extrema; only its expansion can discover node 4.
    REQUIRE(nodes == std::vector<uint32_t>{1, 4, 2, 3});
    REQUIRE(calls == std::vector<int>{0, 1, 1, 1, 1, 1, 0});
}

TEST_CASE("UHG Pareto search bounds whole fronts and keeps trade-off extremes", "[uhg]") {
    std::vector<std::vector<uint32_t>> graph{{2, 1}, {6, 4, 3, 5}, {6, 5, 4, 3}, {}, {}, {}, {}};
    const std::vector<int64_t> labels{17, 41, 9, 13, -3, 2, 6};
    std::vector<std::pair<double, double>> scores{
        {0, 0}, {0, 5}, {5, 0}, {1, 4}, {2, 3}, {3, 2}, {4, 1}};
    auto search = [&](uint32_t center, uint64_t budget) {
        const auto result = uhg_detail::SearchParetoCandidates(
            center, graph, labels, budget, [&](uint32_t, uint32_t node) { return scores[node]; });
        std::vector<uint32_t> nodes;
        for (const auto& c : result) {
            nodes.push_back(c.node);
        }
        return nodes;
    };
    REQUIRE(search(0, 3) == std::vector<uint32_t>{1, 4, 2});
    REQUIRE(search(0, 6) == std::vector<uint32_t>{1, 3, 4, 5, 6, 2});
    for (auto& row : graph) {
        std::reverse(row.begin(), row.end());
    }
    REQUIRE(search(0, 3) == std::vector<uint32_t>{1, 4, 2});
    REQUIRE(search(0, 0).empty());
    REQUIRE(search(3, 8).empty());
    {
        const std::vector<std::vector<uint32_t>> disconnected_extremes{{1, 2}, {}, {}};
        const std::vector<int64_t> endpoint_labels{17, 41, 9};
        auto result = uhg_detail::SearchParetoCandidates(
            0, disconnected_extremes, endpoint_labels, 2, [&](uint32_t, uint32_t node) {
                return scores[node];
            });
        REQUIRE(result.size() == 2);
        REQUIRE(result[0].node == 1);
        REQUIRE(result[1].node == 2);
    }

    // The endpoints fit, but the complete second layer of four candidates does not.
    scores = {{0, 0}, {0, 4}, {4, 0}, {1, 6}, {2, 5}, {5, 2}, {6, 1}};
    REQUIRE(search(0, 4) == std::vector<uint32_t>{1, 2});
    // An equal-distance seed is chosen by its external label, and can still discover a
    // dominating neighbor when there is only one slot.
    scores[1] = scores[2] = {1, 1};
    scores[3] = {0, 0};
    graph[1].clear();
    graph[2] = {3};
    REQUIRE(search(0, 1) == std::vector<uint32_t>{3});
}

namespace {
// Small integer fixtures keep the rational arithmetic independent of the production cut solver.
struct Fraction {
    int64_t n, d;
    Fraction(int64_t num, int64_t den = 1) {
        const auto divisor = std::gcd(num, den) * (den < 0 ? -1 : 1);
        n = num / divisor;
        d = den / divisor;
    }
    bool
    operator<(const Fraction& other) const {
        return static_cast<__int128>(n) * other.d < static_cast<__int128>(other.n) * d;
    }
    bool
    operator==(const Fraction& other) const {
        return n == other.n && d == other.d;
    }
};

struct OracleLine {
    int64_t dense, sparse;
    __int128
    score(Fraction alpha) const {
        return static_cast<__int128>(dense) * alpha.n +
               static_cast<__int128>(sparse) * (alpha.d - alpha.n);
    }
};

using OracleMatrix = std::vector<std::vector<OracleLine>>;
using OracleNodes = std::set<uint32_t>;
struct OraclePool {
    std::vector<OracleLine> center;
    OracleMatrix pair;
    explicit OraclePool(std::vector<OracleLine> scores, OracleLine other = {9, 9})
        : center(std::move(scores)),
          pair(center.size(), std::vector<OracleLine>(center.size(), other)) {
    }
    void
    connect(size_t i, size_t j, OracleLine value) {
        pair[i][j] = pair[j][i] = value;
    }

    std::vector<uhg_detail::BuildCandidate>
    candidates(bool reverse = false) const {
        std::vector<uhg_detail::BuildCandidate> result;
        for (uint32_t i = 0; i < center.size(); ++i) {
            result.push_back(
                {i, 1000 - 7 * int64_t(i), double(center[i].dense), double(center[i].sparse)});
        }
        if (reverse)
            std::reverse(result.begin(), result.end());
        return result;
    }

    uhg_detail::RngRow
    build(bool reverse = false) const {
        return uhg_detail::BuildExactRngRow(candidates(reverse), [&](uint32_t w, uint32_t v) {
            return std::make_pair(double(pair.at(w).at(v).dense), double(pair.at(w).at(v).sparse));
        });
    }

    OracleNodes
    greedy(Fraction a) const {
        std::vector<uint32_t> order(center.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) {
            const auto dx = center[x].score(a), dy = center[y].score(a);
            return dx == dy ? x > y : dx < dy;  // labels decrease with node index
        });
        OracleNodes kept;
        for (auto v : order) {
            const auto dv = center[v].score(a);
            bool blocked = false;
            for (auto w : kept) {
                if (center[w].score(a) < dv && pair[w][v].score(a) < dv) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked)
                kept.insert(v);
        }
        return kept;
    }

    // Include all roots of the uncombined comparisons, even ones that never block an edge.
    std::set<Fraction>
    cuts() const {
        std::set<Fraction> out{0, 1};
        auto crossing = [&](OracleLine x, OracleLine y) {
            const auto ds = x.sparse - y.sparse, dd = x.dense - y.dense;
            if (ds == dd)
                return;
            Fraction root(ds, ds - dd);
            if (!(root < 0) && !(Fraction(1) < root))
                out.insert(root);
        };
        for (size_t i = 0; i < center.size(); ++i) {
            for (size_t j = 0; j < i; ++j) {
                crossing(center[i], center[j]);
                crossing(center[i], pair[i][j]);
                crossing(center[j], pair[i][j]);
            }
        }
        return out;
    }
};

Fraction
decode_cut(const uhg_detail::RngCut& cut) {
    // All distances in these fixtures are bounded signed integers or small multiples of 1/8.
    double left = cut.left_hi - cut.left_lo, right = cut.right_hi - cut.right_lo;
    REQUIRE(std::isfinite(left));
    REQUIRE(std::isfinite(right));
    while (std::trunc(left) != left || std::trunc(right) != right) {
        left *= 2;
        right *= 2;
    }
    REQUIRE(left >= 0);
    REQUIRE(right >= 0);
    REQUIRE(left + right > 0);
    REQUIRE(left + right < 1000000000);
    return {int64_t(left), int64_t(left + right)};
}

uint32_t
oracle_cell(const std::vector<Fraction>& boundaries, Fraction a) {
    auto it = std::lower_bound(boundaries.begin(), boundaries.end(), a);
    const auto offset = static_cast<uint32_t>(it - boundaries.begin());
    return *it == a ? 2 * offset : 2 * offset - 1;
}

struct OracleCounts {
    size_t pools = 0, endpoints = 0, intervals = 0, candidate_checks = 0;
};

void
verify_rng_row(const OraclePool& pool, const uhg_detail::RngRow& row, OracleCounts& counts) {
    auto atoms = pool.cuts();
    std::vector<Fraction> boundaries;
    for (auto& cut : row.cuts) {
        auto value = decode_cut(cut);
        REQUIRE((boundaries.empty() || boundaries.back() < value));
        CAPTURE(value.n, value.d);
        REQUIRE(uhg_detail::LocateRngCell(row.cuts, cut) == 2 * boundaries.size());
        boundaries.push_back(value);
        atoms.insert(value);  // also detect any spurious split introduced by the implementation
    }
    REQUIRE(boundaries.front() == Fraction(0));
    REQUIRE(boundaries.back() == Fraction(1));
    OracleNodes physical;
    for (const auto& edge : row.edges) {
        REQUIRE(edge.node < pool.center.size());
        REQUIRE(physical.insert(edge.node).second);
        REQUIRE_FALSE(edge.spans.empty());
        for (size_t i = 0; i < edge.spans.size(); ++i) {
            const auto span = edge.spans[i];
            REQUIRE(span.first <= span.last);
            REQUIRE(span.last <= 2 * (boundaries.size() - 1));
            if (i)
                REQUIRE(edge.spans[i - 1].last + 1 < span.first);
        }
    }
    OracleNodes union_of_greedy;
    auto check = [&](Fraction a) {
        CAPTURE(a.n, a.d);
        const auto cell = oracle_cell(boundaries, a);
        const auto expected = pool.greedy(a);
        OracleNodes actual;
        for (const auto& edge : row.edges) {
            if (uhg_detail::RngEdgeActive(edge.spans, cell))
                actual.insert(edge.node);
        }
        REQUIRE(actual == expected);
        union_of_greedy.insert(expected.begin(), expected.end());
        // Every dyadic test point here has at most 53 significant bits.
        if ((a.d & (a.d - 1)) == 0) {
            REQUIRE(uhg_detail::LocateRngCell(row.cuts, double(a.n) / double(a.d)) == cell);
        }
        counts.candidate_checks += pool.center.size();
    };
    auto prev = atoms.begin();
    for (auto it = atoms.begin(); it != atoms.end(); ++it) {
        if (it != atoms.begin()) {
            // The mediant lies strictly between two different positive-denominator fractions.
            check({prev->n + it->n, prev->d + it->d});
            ++counts.intervals;
        }
        check(*it);
        ++counts.endpoints;
        prev = it;
    }
    REQUIRE(union_of_greedy == physical);
    ++counts.pools;
}

}  // namespace

TEST_CASE("UHG exact RNG agrees with scalar greedy at every alpha in small pools",
          "[uhg][uhg_rng]") {
    OracleCounts counts;
    auto verify = [&](const OraclePool& pool) { verify_rng_row(pool, pool.build(), counts); };
    verify(OraclePool({}));
    verify(OraclePool({{1, 2}}));
    // Candidate 0 survives only at the non-binary rational 1/3.
    OraclePool singleton({{2, 2}, {4, 1}, {0, 3}});
    singleton.connect(0, 1, {1, 1});
    singleton.connect(0, 2, {1, 1});
    REQUIRE(singleton.greedy({1, 3}).count(0) == 1);
    REQUIRE(singleton.greedy({1, 4}).count(0) == 0);
    REQUIRE(singleton.greedy({1, 2}).count(0) == 0);
    verify(singleton);
    // Changing one intercept produces a narrow positive-width island around 1/3.
    OraclePool narrow({{2000000, 2000000}, {4000000, 1000000}, {0, 3000001}}, {9000000, 9000000});
    narrow.connect(0, 1, {1, 1});
    narrow.connect(0, 2, {1, 1});
    verify(narrow);
    OraclePool endpoints({{2, 2}, {1, 2}, {2, 1}});
    endpoints.connect(0, 1, {0, 0});
    verify(endpoints);
    endpoints.connect(0, 1, {9, 9});
    endpoints.connect(0, 2, {0, 0});
    verify(endpoints);

    // At alpha > 2/3, node 2 eliminates witness 1, making node 0 eligible again.
    OraclePool cascade({{3, 3}, {2, 2}, {1, 4}});
    cascade.connect(1, 0, {1, 1});
    cascade.connect(2, 1, {0, 0});
    REQUIRE(cascade.greedy({1, 2}) == OracleNodes{1});
    REQUIRE(cascade.greedy({3, 4}) == OracleNodes{0, 2});
    verify(cascade);
    // Equal center distances grant no witness. The row contains 70 different IDs at all alphas.
    OraclePool ties(std::vector<OracleLine>(70, {3, -2}), {-10, -10});
    auto unlimited = ties.build();
    REQUIRE(unlimited.edges.size() == 70);
    verify_rng_row(ties, unlimited, counts);

    std::mt19937 random(761231);
    for (int trial = 0; trial < 96; ++trial) {
        CAPTURE(trial);
        const auto n = 2U + random() % 8;
        auto line = [&]() {
            return OracleLine{int64_t(random() % 19) - 7, int64_t(random() % 19) - 7};
        };
        std::vector<OracleLine> scores(n);
        std::generate(scores.begin(), scores.end(), line);
        OraclePool pool(std::move(scores));
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < i; ++j) pool.connect(i, j, line());
        }
        verify_rng_row(pool, pool.build(trial % 2 == 0), counts);
    }
    std::cout << "RNG_ORACLE pools=" << counts.pools << " exact_points=" << counts.endpoints
              << " open_intervals=" << counts.intervals
              << " candidate_checks=" << counts.candidate_checks << '\n';
}

namespace {
struct RngRoutingTriplet {
    int64_t ids[3]{10, 20, 30};
    float dense[3][8]{{1, 1, 0}, {0.75F, 0, 1}, {0, 0.5F, 0.375F}};
    uint32_t terms[3]{0, 1, 2};
    float weights[3][3]{{1, 1, 0}, {0.25F, 0, 1}, {0, 0.5F, 0.875F}};
    SparseVector sparse[3]{{3, terms, weights[0]}, {3, terms, weights[1]}, {3, terms, weights[2]}};
    DatasetPtr
    Base() {
        return Dataset::Make()
            ->Owner(false)
            ->NumElements(3)
            ->Dim(8)
            ->Ids(ids)
            ->Float32Vectors(dense[0])
            ->SparseVectors(sparse);
    }
    DatasetPtr
    Query() {
        return Dataset::Make()
            ->Owner(false)
            ->NumElements(1)
            ->Dim(8)
            ->Float32Vectors(dense[0])
            ->SparseVectors(sparse);
    }
};
}  // namespace

TEST_CASE("UHG exact RNG persists active ranges and filters traversal before visited",
          "[uhg][uhg_rng]") {
    // Each pair has a private coordinate, so the off-diagonal IPs are exact in either modality.
    // Starting at 0, edge 0->2 must be kept at [0,1/2] and [3/4,1].
    RngRoutingTriplet data;
    auto base = data.Base();
    auto query = data.Query();
    auto params =
        build_parameters(R"({"alpha_sampling":"exact_rng","max_degree":1,"neighbors_per_alpha":1,
                                        "construction_candidates":3,"sindi":{"term_id_limit":100}})");
    auto original = make_index(params);
    REQUIRE(original->Build(base).value().empty());
    std::stringstream wire;
    REQUIRE(original->Serialize(wire).has_value());
    IOStreamReader reader(wire);
    uint32_t magic;
    StreamReader::ReadObj(reader, magic);
    REQUIRE(magic == 0x55484703);
    StreamReader::ReadString(reader);
    int64_t dim;
    StreamReader::ReadObj(reader, dim);
    std::vector<int64_t> labels;
    std::vector<double> norms;
    StreamReader::ReadVector(reader, labels);
    StreamReader::ReadVector(reader, norms);
    const size_t rows_start = static_cast<size_t>(wire.tellg());
    std::vector<uhg_detail::RngRow> rows(3);
    for (auto& row : rows) {
        StreamReader::ReadVector(reader, row.cuts);
        uint64_t n;
        StreamReader::ReadObj(reader, n);
        REQUIRE(n <= 2);
        row.edges.resize(n);
        for (auto& edge : row.edges) {
            StreamReader::ReadObj(reader, edge.node);
            StreamReader::ReadVector(reader, edge.spans);
        }
    }
    const size_t rows_end = static_cast<size_t>(wire.tellg());
    // Scale all exact distances by eight to compare using the independent integer oracle.
    OracleMatrix distances{
        {{0, 0}, {2, 6}, {4, 4}}, {{2, 6}, {0, 0}, {5, 1}}, {{4, 4}, {5, 1}, {0, 0}}};
    OracleCounts counts;
    for (uint32_t center = 0; center < 3; ++center) {
        std::vector<uint32_t> nodes;
        for (uint32_t node = 0; node < 3; ++node)
            if (node != center)
                nodes.push_back(node);
        OraclePool pool({distances[center][nodes[0]], distances[center][nodes[1]]});
        pool.connect(0, 1, distances[nodes[0]][nodes[1]]);
        auto row = rows[center];
        for (auto& edge : row.edges) {
            auto it = std::find(nodes.begin(), nodes.end(), edge.node);
            REQUIRE(it != nodes.end());
            edge.node = static_cast<uint32_t>(it - nodes.begin());
        }
        verify_rng_row(pool, row, counts);
    }
    REQUIRE(rows[0].edges.size() == 2);  // exceeds configured max_degree=1
    const auto target = std::find_if(rows[0].edges.begin(),
                                     rows[0].edges.end(),
                                     [](const auto& edge) { return edge.node == 2; });
    REQUIRE(target != rows[0].edges.end());
    REQUIRE(target->spans.size() == 2);  // one stored ID, two disjoint ranges

    auto binary = original->Serialize().value();
    auto restored = make_index(params);
    REQUIRE(restored->Deserialize(binary).has_value());
    for (float alpha : {0.0F, 0.5F, 0.625F, 0.75F, 1.0F}) {
        auto before = original->KnnSearch(query, 3, search_parameters(alpha, 3, false)).value();
        auto after = restored->KnnSearch(query, 3, search_parameters(alpha, 3, false)).value();
        REQUIRE(before->GetDim() == after->GetDim());
        for (int64_t i = 0; i < before->GetDim(); ++i) {
            REQUIRE(before->GetIds()[i] == after->GetIds()[i]);
            REQUIRE(before->GetDistances()[i] == after->GetDistances()[i]);
        }
    }

    // Keep the real header, vectors and guide seeds. Isolate distinct routing behavior by
    // replacing only the return paths, preventing an alternative path from hiding a filter bug.
    auto replace_rows = [&](const std::vector<uhg_detail::RngRow>& replacement) {
        std::ostringstream graph;
        IOStreamWriter writer(graph);
        for (auto& row : replacement) {
            StreamWriter::WriteVector(writer, row.cuts);
            StreamWriter::WriteObj(writer, uint64_t(row.edges.size()));
            for (auto& edge : row.edges) {
                StreamWriter::WriteObj(writer, edge.node);
                StreamWriter::WriteVector(writer, edge.spans);
            }
        }
        auto bytes = wire.str();
        bytes.replace(rows_start, rows_end - rows_start, graph.str());
        return bytes;
    };
    for (auto i : {1, 2}) {
        rows[i].cuts = {rows[i].cuts.front(), rows[i].cuts.back()};
        rows[i].edges.clear();
    }
    for (bool alternative : {false, true}) {
        if (alternative)
            rows[1].edges.push_back({2, {{0, 2}}});
        auto loaded = make_index(params);
        std::istringstream input(replace_rows(rows));
        REQUIRE(loaded->Deserialize(input).has_value());
        for (double alpha :
             {0.5, std::nextafter(0.5, 1.0), 0.625, std::nextafter(0.75, 0.0), 0.75}) {
            CAPTURE(alternative, alpha);
            auto search = JsonType::Parse(search_parameters(0.5F, 3, false));
            search["uhg"]["alpha"].SetDouble(alpha);
            auto output = loaded->KnnSearch(query, 3, search.Dump()).value();
            std::set<int64_t> found(output->GetIds(), output->GetIds() + output->GetDim());
            REQUIRE(found.count(10) == 1);
            REQUIRE(found.count(20) == 1);
            REQUIRE(found.count(30) == size_t(alternative || alpha <= 0.5 || alpha >= 0.75));
        }
    }
    auto bad_rows = rows;
    bad_rows[0].edges.back().node = bad_rows[0].edges.front().node;
    std::istringstream duplicate_id(replace_rows(bad_rows));
    auto damaged = make_index(params);
    REQUIRE_FALSE(damaged->Deserialize(duplicate_id).has_value());
    REQUIRE(damaged->GetNumElements() == 0);
    bad_rows = rows;
    bad_rows[0].edges.front().spans.front().last = UINT32_MAX;
    std::istringstream invalid_span(replace_rows(bad_rows));
    REQUIRE_FALSE(damaged->Deserialize(invalid_span).has_value());
    REQUIRE(damaged->GetNumElements() == 0);
    std::istringstream good(wire.str());
    REQUIRE(damaged->Deserialize(good).has_value());
    REQUIRE(damaged->GetNumElements() == 3);
}

TEST_CASE("UHG reverse proposals prefer low indegree and still undergo RNG pruning",
          "[uhg][uhg_grid_rng]") {
    std::vector<std::vector<uint32_t>> rows{{1, 1}, {0}, {0}, {0}, {2}};
    // 1 is reciprocal. 3 has no incoming nominations and takes the last slot before 2.
    uhg_detail::ExpandGridCandidates(rows, 1);
    REQUIRE(rows[0] == std::vector<uint32_t>{1, 3});
    REQUIRE(rows[1] == std::vector<uint32_t>{0});
    REQUIRE(rows[2] == std::vector<uint32_t>{0, 4});
    REQUIRE(rows[3] == std::vector<uint32_t>{0});
    REQUIRE(rows[4] == std::vector<uint32_t>{2});
    // At node 0, 1 is strictly closer. The new proposal 3 loses to witness 1
    // in sparse-heavy slots, but survives at equality and above.
    std::vector<uhg_detail::BuildCandidate> candidates;
    for (auto node : rows[0]) {
        const double cost = node == 1 ? 1 : 2;
        candidates.push_back({node, node, cost, cost});
    }
    auto edges = uhg_detail::BuildGridRngRow(
        candidates, [](uint32_t, uint32_t) { return std::make_pair(3., 1.); });
    REQUIRE(edges.size() == 2);
    REQUIRE(edges[0].node == 1);
    REQUIRE(edges[0].mask == uhg_detail::kGridRngAll);
    REQUIRE(edges[1].node == 3);
    REQUIRE(edges[1].mask == (uhg_detail::kGridRngAll & ~((1U << 10) - 1)));
    // The cutoff is by hybrid rank per slot. Co-nearest ties survive together.
    auto nearest = uhg_detail::BuildGridRngRow(
        {{0, 0, 1, 3}, {1, 1, 3, 1}, {2, 2, 2, 2}},
        [](uint32_t, uint32_t) { return std::make_pair(0., 0.); },
        1);
    REQUIRE(nearest.size() == 3);
    REQUIRE(nearest[0].mask == (uhg_detail::kGridRngAll & ~((1U << 10) - 1)));
    REQUIRE(nearest[1].mask == (1U << 11) - 1);
    REQUIRE(nearest[2].mask == (1U << 10));
    rows[0].push_back(0);
    REQUIRE_THROWS_AS(uhg_detail::ExpandGridCandidates(rows, 1), std::invalid_argument);
    rows[0] = {5};
    REQUIRE_THROWS_AS(uhg_detail::ExpandGridCandidates(rows, 1), std::invalid_argument);
}

TEST_CASE("UHG reverse grid round trips and prefetch preserves scores", "[uhg][uhg_grid_rng]") {
    UHGParameter parsed;
    parsed.FromJson(JsonType::Parse("{}"));
    REQUIRE(parsed.ToJson()["sindi"]["window_size"].GetInt() == 50000);
    parsed.FromJson(JsonType::Parse(R"({"sindi":{"window_size":10000}})"));
    REQUIRE(parsed.ToJson()["sindi"]["window_size"].GetInt() == 10000);
    RngRoutingTriplet data;
    auto params = build_parameters(
        R"({"alpha_sampling":"grid_rng","candidate_search":"reverse","construction_candidates":1,
            "grid_rng_candidates_per_alpha":2,
            "sindi":{"term_id_limit":100}})");
    auto index = make_index(params);
    REQUIRE(index->Build(data.Base()).value().empty());
    auto bytes = index->Serialize().value();
    auto loaded = make_index(params);
    REQUIRE(loaded->Deserialize(bytes).has_value());
    auto plain = make_index(build_parameters(
        R"({"alpha_sampling":"grid_rng","construction_candidates":1,"sindi":{"term_id_limit":100}})"));
    REQUIRE_FALSE(plain->Deserialize(bytes).has_value());
    auto unbounded = make_index(build_parameters(
        R"({"alpha_sampling":"grid_rng","candidate_search":"reverse",
            "construction_candidates":1,"sindi":{"term_id_limit":100}})"));
    REQUIRE_FALSE(unbounded->Deserialize(bytes).has_value());
    for (float alpha : {0.F, 0.3F, 0.5F, 0.7F, 1.F}) {
        auto search = JsonType::Parse(search_parameters(alpha, 3, false));
        auto a = index->KnnSearch(data.Query(), 3, search.Dump()).value();
        search["uhg"]["sparse_prefetch"].SetBool(false);
        auto b = loaded->KnnSearch(data.Query(), 3, search.Dump()).value();
        REQUIRE(a->GetDim() == b->GetDim());
        REQUIRE(a->GetDim() == 3);
        for (int64_t j = 0; j < a->GetDim(); ++j) {
            REQUIRE(a->GetIds()[j] == b->GetIds()[j]);
            REQUIRE(a->GetDistances()[j] == b->GetDistances()[j]);
        }
    }
    REQUIRE_FALSE(index->KnnSearch(data.Query(), 1, R"({"sparse_prefetch":1})").has_value());
}

TEST_CASE("UHG grid RNG matches independent scalar greedy at the 21 sampled weights",
          "[uhg][uhg_grid_rng]") {
    constexpr uint32_t all = (uint32_t{1} << 21) - 1;
    uint64_t pools = 0, membership_checks = 0;
    auto verify = [&](const OraclePool& pool) {
        auto actual = uhg_detail::BuildGridRngRow(
            pool.candidates(pools % 2 == 0), [&](uint32_t u, uint32_t v) {
                const auto line = pool.pair.at(u).at(v);
                return std::make_pair(double(line.dense), double(line.sparse));
            });
        std::vector<uint32_t> expected(pool.center.size());
        for (uint32_t k = 0; k <= 20; ++k) {
            for (auto v : pool.greedy(Fraction(k, 20))) expected[v] |= uint32_t{1} << k;
        }
        size_t j = 0;
        for (size_t v = 0; v < expected.size(); ++v) {
            if (!expected[v])
                continue;
            REQUIRE(j < actual.size());
            REQUIRE(actual[j].node == v);
            REQUIRE(actual[j].mask == expected[v]);
            ++j;
        }
        REQUIRE(j == actual.size());
        ++pools;
        membership_checks += pool.center.size() * 21;
        return expected;
    };
    verify(OraclePool({}));
    REQUIRE(verify(OraclePool({{7, -2}})).front() == all);
    OraclePool singleton({{2, 2}, {4, 1}, {0, 3}});
    singleton.connect(0, 1, {1, 1});
    singleton.connect(0, 2, {1, 1});
    REQUIRE(singleton.greedy({1, 3}).count(0) == 1);
    REQUIRE(verify(singleton)[0] == 0);  // the singleton 1/3 is off grid
    OraclePool grid_singleton({{3, 3}, {10, 0}, {-4, 6}});
    grid_singleton.connect(0, 1, {0, 0});
    grid_singleton.connect(0, 2, {0, 0});
    REQUIRE(verify(grid_singleton)[0] == (uint32_t{1} << 6));  // exact 3/10
    OraclePool cascade({{3, 3}, {2, 2}, {1, 4}});
    cascade.connect(1, 0, {1, 1});
    cascade.connect(2, 1, {0, 0});
    auto duplicate = cascade.candidates();
    duplicate.push_back(duplicate.front());
    std::set<std::pair<uint32_t, uint32_t>> sampled_pairs;
    const auto compact = uhg_detail::BuildGridRngRow(duplicate, [&](uint32_t u, uint32_t v) {
        REQUIRE(sampled_pairs.insert(std::minmax(u, v)).second);
        return std::make_pair(double(cascade.pair[u][v].dense), double(cascade.pair[u][v].sparse));
    });
    auto masks = verify(cascade);
    for (const auto& edge : compact) REQUIRE(edge.mask == masks.at(edge.node));
    REQUIRE(compact.size() == 3);
    REQUIRE((masks[0] & (uint32_t{1} << 10)) == 0);
    REQUIRE((masks[0] & (uint32_t{1} << 15)) != 0);
    const auto ties = verify(OraclePool(std::vector<OracleLine>(70, {5, 5}), {-2, -2}));
    REQUIRE(std::count(ties.begin(), ties.end(), all) == 70);
    std::mt19937 random(761232);
    for (int trial = 0; trial < 96; ++trial) {
        CAPTURE(trial);
        auto line = [&]() {
            return OracleLine{int64_t(random() % 19) - 7, int64_t(random() % 19) - 7};
        };
        std::vector<OracleLine> center(2 + random() % 8);
        std::generate(center.begin(), center.end(), line);
        OraclePool pool(std::move(center));
        for (size_t i = 0; i < pool.center.size(); ++i)
            for (size_t j = 0; j < i; ++j) pool.connect(i, j, line());
        verify(pool);
    }
    for (uint32_t k = 0; k <= 20; ++k) REQUIRE(uhg_detail::GridRngSlot(k / 20.0) == k);
    REQUIRE(uhg_detail::GridRngSlot(std::nextafter(0.125, 0.)) == 2);
    REQUIRE(uhg_detail::GridRngSlot(0.125) == 3);
    REQUIRE(uhg_detail::GridRngSlot(std::nextafter(0.125, 1.)) == 3);
    std::cout << "GRID_RNG_ORACLE pools=" << pools << " grid_sets=" << pools * 21
              << " candidate_checks=" << membership_checks << '\n';
}

namespace {
// One fresh greedy run for a single (alpha, r). Scale integer distances and
// quarter-unit tau by 4 * steps so both k/7 and k/20 ties are exact.
OracleNodes
scalar_cng(
    const OraclePool& pool, uint32_t k, uint32_t steps, uint32_t r, double tau, uint32_t limit) {
    const auto score = [k, steps](OracleLine line) {
        return 4 * (line.dense * k + line.sparse * (steps - k));
    };
    std::vector<std::pair<int64_t, uint32_t>> order;
    for (uint32_t i = 0; i < pool.center.size(); ++i) order.emplace_back(score(pool.center[i]), i);
    std::sort(order.begin(), order.end());
    OracleNodes kept;
    for (const auto& entry : order) {
        const auto x = entry.first;
        const auto v = entry.second;
        if (limit && limit < order.size() && x > order[limit - 1].first)
            break;
        const auto occluded = [&](uint32_t w) {
            const auto y = score(pool.pair[w][v]);
            const int64_t multiplier = y < 0 ? 2000000 - r : r;
            return score(pool.center[w]) < x &&
                   x * 1000000 > multiplier * y + (1000000 + r) * int64_t(4 * steps * tau);
        };
        if (std::none_of(kept.begin(), kept.end(), occluded))
            kept.insert(v);
    }
    return kept;
}
}  // namespace

TEST_CASE("UHG two-dimensional CNG matches independent greedy runs", "[uhg][uhg_grid_cng]") {
    using namespace uhg_detail;
    auto verify = [](const OraclePool& pool, const GridCngOptions& opt, uint32_t limit) {
        std::set<std::pair<uint32_t, uint32_t>> pairs;
        auto distance = [&](uint32_t w, uint32_t v) {
            REQUIRE(pairs.insert(std::minmax(w, v)).second);
            const auto line = pool.pair.at(w).at(v);
            return std::make_pair(double(line.dense), double(line.sparse));
        };
        GridCngChoices chosen{};
        const auto row = BuildGridRngRow(pool.candidates(true), distance, limit, &opt, &chosen);
        std::vector<uint32_t> masks(pool.center.size());
        for (const auto& edge : row) {
            REQUIRE(masks.at(edge.node) == 0);
            REQUIRE(edge.mask != 0);
            masks[edge.node] = edge.mask;
        }
        std::vector<uint32_t> expected(pool.center.size());
        for (uint32_t k = 0; k < opt.alpha_slots; ++k) {
            CAPTURE(k, opt.alpha_slots, limit, opt.target_degree, opt.tau);
            OracleNodes best;
            uint32_t selected = opt.alpha_r_ppm.front();
            for (auto r : opt.alpha_r_ppm) {
                auto current = scalar_cng(pool, k, opt.alpha_slots - 1, r, opt.tau, limit);
                if (!opt.by_slot_ppm.empty() && r != opt.by_slot_ppm[k])
                    continue;
                if (current.size() > best.size()) {
                    best = std::move(current);
                    selected = r;
                }
                if (best.size() >= opt.target_degree)
                    break;
            }
            REQUIRE(chosen[k] == selected);
            for (auto v : best) expected[v] |= uint32_t{1} << k;
        }
        REQUIRE(masks == expected);
        if (opt.alpha_slots == 21 && opt.alpha_r_ppm.size() == 1 && opt.alpha_r_ppm[0] == 1000000 &&
            opt.tau == 0) {
            pairs.clear();
            std::vector<uint32_t> original(pool.center.size());
            for (auto edge : BuildGridRngRow(pool.candidates(), distance, limit))
                original.at(edge.node) = edge.mask;
            REQUIRE(masks == original);
        }
        return masks;
    };

    GridCngOptions opt;
    opt.alpha_r_ppm = {1000000, 1100000, 1300000};
    opt.target_degree = 4;
    // At slot 6, allowing B can hide C and D. The degrees are 3, 2, 4.
    OraclePool cascade({{92, 92}, {94, 94}, {96, 96}, {98, 98}}, {99, 99});
    cascade.connect(0, 1, {100, 80});
    cascade.connect(1, 2, {96, 80});
    cascade.connect(1, 3, {91, 81});
    REQUIRE(verify(cascade, opt, 0)[2] == kGridRngAll);
    opt.by_slot_ppm.assign(21, 1100000);
    REQUIRE(verify(cascade, opt, 0)[2] == (kGridRngAll & ~(15U << 6)));
    opt.by_slot_ppm.clear();
    opt.alpha_r_ppm.pop_back();
    REQUIRE((verify(cascade, opt, 0)[1] & (1U << 6)) == 0);  // best fallback is first
    opt.target_degree = 1;
    verify(OraclePool(std::vector<OracleLine>(8, {2, 2}), {-1, -1}), opt, 1);

    // A negative pair distance must relax in the same direction as a positive one.
    opt.alpha_r_ppm = {1100000};
    REQUIRE(verify(OraclePool({{-25, -25}, {-18, -18}}, {-20, -20}), opt, 0)[1] == kGridRngAll);
    REQUIRE(verify(OraclePool({{2, 2}, {11, 11}}, {10, 10}), opt, 0)[1] == kGridRngAll);
    opt.alpha_r_ppm = {1400000};
    opt.tau = 0.25;
    REQUIRE(verify(OraclePool({{1, 1}, {2, 2}}, {1, 1}), opt, 0)[1] == kGridRngAll);

    std::mt19937 rng(128742);
    for (uint32_t trial = 0; trial < 48; ++trial) {
        CAPTURE(trial);
        auto line = [&]() { return OracleLine{int64_t(rng() % 19) - 7, int64_t(rng() % 19) - 7}; };
        std::vector<OracleLine> scores(3 + rng() % 11);
        std::generate(scores.begin(), scores.end(), line);
        OraclePool pool(std::move(scores));
        for (size_t i = 0; i < pool.center.size(); ++i)
            for (size_t j = 0; j < i; ++j) pool.connect(i, j, line());
        const uint32_t limit = trial % 7;
        for (uint32_t slots : {8U, 21U}) {
            opt = GridCngOptions{};
            opt.alpha_slots = slots;
            opt.alpha_r_ppm = {1000000};
            verify(pool, opt, limit);
            for (uint32_t j = 1; j < 32; ++j) opt.alpha_r_ppm.push_back(1000000 + j * 31001);
            opt.target_degree = 1 + trial % 10;
            opt.tau = trial % 2 ? 0.25 : 0;
            verify(pool, opt, limit);
            for (uint32_t k = 0; k < slots; ++k)
                opt.by_slot_ppm.push_back(opt.alpha_r_ppm[(31 + k + trial) % 32]);
            verify(pool, opt, limit);
        }
    }
}

TEST_CASE("UHG grid CNG resolves strict boundaries without rounding", "[uhg][uhg_grid_cng]") {
    using namespace uhg_detail;
    GridCngOptions opt;
    opt.alpha_r_ppm = {1250000};
    opt.tau = 0.125;
    const double huge = std::numeric_limits<double>::max();
    auto mask = [&](double x, double dense, double sparse) -> uint32_t {
        auto row = BuildGridRngRow(
            {{0, 0, -huge, -huge}, {1, 1, x, x}},
            [&](uint32_t, uint32_t) { return std::make_pair(dense, sparse); },
            0,
            &opt);
        return row.size() > 1 ? row[1].mask : 0;
    };
    for (double y : {-0.5, 0., 0.5}) {
        const double x = (y < 0 ? 0.75 : 1.25) * y + 0.28125;
        REQUIRE(mask(std::nextafter(x, -huge), y, y) == kGridRngAll);
        REQUIRE(mask(x, y, y) == kGridRngAll);
        REQUIRE(mask(std::nextafter(x, huge), y, y) == 0);
    }
    // At k=10 the two maximal products cancel. Only the tau term remains.
    REQUIRE(mask(0.28125, huge, -huge) == (kGridRngAll & ~((1U << 10) - 1)));
    REQUIRE(mask(std::nextafter(0.28125, huge), huge, -huge) == (kGridRngAll & ~((1U << 11) - 1)));
    REQUIRE(mask(huge, huge, huge) == kGridRngAll);
    REQUIRE(mask(-huge / 2, -huge, -huge) == 0);
    opt.tau = 0;
    REQUIRE(mask(std::numeric_limits<double>::denorm_min(), 0, 0) == 0);

    // On the eight-slot grid y = 7 + k. At k=3, r*y is exactly 11.
    opt.alpha_slots = 8;
    opt.alpha_r_ppm = {1100000};
    REQUIRE(mask(11., 14., 7.) == 0xf8);
    REQUIRE(mask(std::nextafter(11., huge), 14., 7.) == 0xf0);
}

TEST_CASE("UHG grid CNG validates its policy and preserves grid masks", "[uhg][uhg_grid_cng]") {
    using namespace uhg_detail;
    GridCngOptions policy;
    REQUIRE(policy.alpha_slots == 21);
    policy.alpha_slots = 9;
    REQUIRE_FALSE(policy.IsValid());
    policy.alpha_slots = 8;
    REQUIRE_FALSE(policy == GridCngOptions{});
    policy.by_slot_ppm.assign(21, kCngScale);
    REQUIRE_FALSE(policy.IsValid());
    policy.by_slot_ppm.resize(8);
    REQUIRE(policy.IsValid());
    policy = GridCngOptions{};
    policy.alpha_r_ppm.resize(33, kCngScale);
    REQUIRE_FALSE(policy.IsValid());
    policy = GridCngOptions{};
    policy.tau = std::numeric_limits<double>::infinity();
    REQUIRE_FALSE(policy.IsValid());
    policy.tau = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_FALSE(policy.IsValid());
    policy = GridCngOptions{};
    policy.by_slot_ppm.assign(21, 1150000);
    REQUIRE_FALSE(policy.IsValid());
    policy.by_slot_ppm.assign(21, 1050000);
    GridCngChoices choices{};
    auto empty = BuildGridRngRow({}, {}, 0, &policy, &choices);
    REQUIRE(empty.empty());
    for (auto r : choices) REQUIRE(r == 1050000);
    for (const char* bad : {R"("cng_alpha_slots":0)",
                            R"("cng_alpha_slots":9)",
                            R"("cng_alpha_slots":8.5)",
                            R"("cng_alpha_slots":4294967304)",
                            R"("cng_alpha_slots":8,"cng_alpha_r_by_slot":[1,1,1,1,1,1,1])",
                            R"("cng_alpha_r":[])",
                            R"("cng_alpha_r":[1,1])",
                            R"("cng_alpha_r":[1.1,1])",
                            R"("cng_alpha_r":[0.99])",
                            R"("cng_alpha_r":[2])",
                            R"("cng_alpha_r":[1.0000001])",
                            R"("cng_tau":-0.1)",
                            R"("cng_target_degree":0)",
                            R"("cng_target_degree":1.5)",
                            R"("cng_alpha_r_by_slot":[1])"}) {
        CAPTURE(bad);
        auto json = std::string(R"({"alpha_sampling":"grid_cng",)") + bad + "}";
        REQUIRE_FALSE(Factory::CreateIndex("uhg", build_parameters(json)).has_value());
    }
    REQUIRE_FALSE(Factory::CreateIndex(
                      "uhg", build_parameters(R"({"alpha_sampling":"grid_rng","cng_alpha_r":[1]})"))
                      .has_value());
    REQUIRE_FALSE(
        Factory::CreateIndex(
            "uhg", build_parameters(R"({"alpha_sampling":"grid_rng","cng_alpha_slots":8})"))
            .has_value());
    RngRoutingTriplet data;
    auto config = JsonType::Parse(R"({"alpha_sampling":"grid_cng","candidate_search":"reverse",
        "construction_candidates":3,"grid_rng_candidates_per_alpha":2,"sindi":{"term_id_limit":100},
        "cng_alpha_r":[1,1.1],"cng_tau":0,"cng_target_degree":2,
        "cng_alpha_r_by_slot":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1.1,1,1,1,1,1,1]})");
    const auto params = build_parameters(config.Dump());
    auto index = make_index(params);
    REQUIRE(index->Build(data.Base()).value().empty());
    std::stringstream wire;
    REQUIRE(index->Serialize(wire).has_value());
    IOStreamReader reader(wire);
    uint32_t magic;
    StreamReader::ReadObj(reader, magic);
    REQUIRE(magic == uhg_detail::kGridRngMagic);
    auto header = JsonType::Parse(StreamReader::ReadString(reader));
    REQUIRE(header["alpha_sampling"].GetString() == "grid_cng");
    int64_t dim;
    std::vector<int64_t> ids;
    std::vector<double> norms;
    StreamReader::ReadObj(reader, dim);
    StreamReader::ReadVector(reader, ids);
    StreamReader::ReadVector(reader, norms);
    const auto row = uhg_detail::ReadGridRngRow(reader, 0, 3, 2);
    REQUIRE(row.size() == 2);
    REQUIRE(row[1].node == 2);
    // At k=14, r=1.1 keeps edge 0->2; at k=11..13 r=1 drops it.
    REQUIRE(row[1].mask == (uhg_detail::kGridRngAll & ~(7U << 11)));
    auto archive = index->Serialize().value();
    auto loaded = make_index(params);
    REQUIRE(loaded->Deserialize(archive).has_value());
    auto search = search_parameters(0.7F, 3, false);
    REQUIRE(loaded->KnnSearch(data.Query(), 3, search).value()->GetDim() == 3);
    config["cng_tau"].SetDouble(0.125);
    auto different = make_index(build_parameters(config.Dump()));
    REQUIRE_FALSE(different->Deserialize(archive).has_value());
}

TEST_CASE("UHG compact CNG mask scans preserve scalar order and handle partial blocks",
          "[uhg][uhg_grid_cng]") {
    using namespace uhg_detail;
    std::vector<GridCng8Scan> scans{ScanGridCng8Scalar, SelectGridCng8Scan()};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2")) {
        scans.push_back(ScanGridCng8Avx2);
    }
#endif
    std::mt19937 random(815);
    for (uint32_t n = 0; n <= 139; ++n) {
        std::vector<uint32_t> ids(n);
        std::vector<uint8_t> masks(n + 1);
        for (uint32_t j = 0; j < n; ++j) {
            ids[j] = 3 * j + 1;
            masks[j + 1] = static_cast<uint8_t>(random());
        }
        // Offset the start by a byte. No readable padding is required after the last mask.
        const auto* start = masks.data() + 1;
        for (uint32_t k = 0; k < kGridCng8Slots; ++k) {
            CAPTURE(n, k);
            const auto bit = static_cast<uint8_t>(1U << k);
            std::vector<uint32_t> expected;
            for (uint32_t j = 0; j < n; ++j) {
                if (start[j] & bit) {
                    expected.push_back(ids[j]);
                }
            }
            for (const auto scan : scans) {
                std::vector<uint32_t> actual;
                VisitGridCng8(ids.data(), start, n, bit, scan, [&](uint32_t node) {
                    actual.push_back(node);
                });
                REQUIRE(actual == expected);
            }
        }
    }
}

TEST_CASE("UHG compact CNG uses nearest sevenths and validates packed rows",
          "[uhg][uhg_grid_cng]") {
    using namespace uhg_detail;
    REQUIRE_THROWS_AS(GridRngSlot(0.5, 9), std::invalid_argument);
    for (uint32_t k = 0; k < 8; ++k) REQUIRE(GridRngSlot(k / 7., 8) == k);
    constexpr std::array<double, 7> midpoints{
        1. / 14, 3. / 14, 5. / 14, 0.5, 9. / 14, 11. / 14, 13. / 14};
    for (uint32_t k = 0; k < midpoints.size(); ++k) {
        const auto mid = midpoints[k];
        CAPTURE(k, mid);
        REQUIRE(GridRngSlot(std::nextafter(mid, 0.), 8) == k);
        REQUIRE(GridRngSlot(mid, 8) == k + 1);
        REQUIRE(GridRngSlot(std::nextafter(mid, 1.), 8) == k + 1);
    }

    REQUIRE_THROWS(PackGridCng8Row({{1, 0}}));
    REQUIRE_THROWS(PackGridCng8Row({{1, 0x101}}));
    const auto compact = PackGridCng8Row({{1, 0x80}, {2, 0x01}, {3, 0xff}});
    std::ostringstream wire;
    IOStreamWriter writer(wire);
    REQUIRE_THROWS(WriteGridCng8Row(writer, {{1}, {}}));
    WriteGridCng8Row(writer, compact);
    auto bytes = wire.str();
    REQUIRE(bytes.size() == sizeof(uint64_t) + 3 * 5);
    REQUIRE(std::memcmp(bytes.data() + sizeof(uint64_t), compact.nodes.data(), 12) == 0);
    REQUIRE(std::memcmp(bytes.data() + sizeof(uint64_t) + 12, compact.masks.data(), 3) == 0);
    auto load = [](const std::string& payload, uint64_t limit = 3) {
        std::istringstream input(payload);
        IOStreamReader reader(input);
        return ReadGridCng8Row(reader, 0, 4, limit);
    };
    auto row = load(bytes);
    REQUIRE(row.nodes == std::vector<uint32_t>{1, 2, 3});
    REQUIRE(row.masks == std::vector<uint8_t>{0x80, 0x01, 0xff});
    REQUIRE_THROWS(load(bytes, 2));
    REQUIRE_THROWS(load(bytes.substr(0, bytes.size() - 1)));
    for (uint32_t bad : {0U, 2U, 3U, 4U}) {
        auto corrupt = bytes;
        std::memcpy(corrupt.data() + sizeof(uint64_t), &bad, sizeof(bad));
        REQUIRE_THROWS(load(corrupt));
    }
    bytes.back() = 0;
    REQUIRE_THROWS(load(bytes));
}

TEST_CASE("UHG eight-slot CNG round trips and filters edges before scoring",
          "[uhg][uhg_grid_cng]") {
    using namespace uhg_detail;
    RngRoutingTriplet data;
    auto config = JsonType::Parse(R"({"alpha_sampling":"grid_cng","construction_candidates":3,
        "cng_alpha_r":[1],"sindi":{"term_id_limit":100}})");
    auto reverse = make_index(build_parameters(
        R"({"alpha_sampling":"grid_cng","construction_candidates":3,"candidate_search":"reverse",
            "cng_alpha_slots":8,"cng_alpha_r":[1,1.1],"cng_alpha_r_by_slot":[1,1,1,1,1,1.1,1,1],
            "sindi":{"term_id_limit":100}})"));
    REQUIRE(reverse->Build(data.Base()).value().empty());
    std::stringstream reverse_wire;
    REQUIRE(reverse->Serialize(reverse_wire).has_value());
    IOStreamReader reverse_reader(reverse_wire);
    uint32_t reverse_magic;
    StreamReader::ReadObj(reverse_reader, reverse_magic);
    REQUIRE(reverse_magic == kGridCng8Magic);
    UHGParameter restored;
    restored.FromJson(JsonType::Parse(StreamReader::ReadString(reverse_reader)));
    REQUIRE(restored.UsesGridCng8());
    REQUIRE(restored.grid_cng->by_slot_ppm.size() == 8);
    REQUIRE(restored.grid_cng->by_slot_ppm[5] == 1100000);
    const auto legacy = build_parameters(config.Dump());
    config["cng_alpha_slots"].SetInt(8);
    const auto params = build_parameters(config.Dump());
    auto index = make_index(params);
    REQUIRE(index->Build(data.Base()).value().empty());
    std::stringstream wire;
    REQUIRE(index->Serialize(wire).has_value());
    IOStreamReader reader(wire);
    uint32_t magic;
    StreamReader::ReadObj(reader, magic);
    REQUIRE(magic == kGridCng8Magic);
    auto header = JsonType::Parse(StreamReader::ReadString(reader));
    REQUIRE(header["cng_alpha_slots"].GetInt() == 8);
    int64_t dim;
    StreamReader::ReadObj(reader, dim);
    std::vector<int64_t> labels;
    std::vector<double> norms;
    StreamReader::ReadVector(reader, labels);
    StreamReader::ReadVector(reader, norms);
    const auto start = static_cast<size_t>(wire.tellg());
    const auto row = ReadGridCng8Row(reader, 0, 3, 2);
    REQUIRE(row.nodes == std::vector<uint32_t>{1, 2});
    // The two edges are active on [1/2,1] and [0,1/2] U [3/4,1], respectively.
    REQUIRE(row.masks == std::vector<uint8_t>{0xf0, 0xcf});
    for (uint32_t i : {1U, 2U}) ReadGridCng8Row(reader, i, 3, 2);
    const auto end = static_cast<size_t>(wire.tellg());

    auto old = make_index(legacy);
    auto archive = index->Serialize().value();
    REQUIRE_FALSE(old->Deserialize(archive).has_value());
    REQUIRE(old->Build(data.Base()).value().empty());
    auto original = old->Serialize().value();
    auto loaded = make_index(params);
    REQUIRE_FALSE(loaded->Deserialize(original).has_value());
    config["cng_alpha_slots"].SetInt(21);
    REQUIRE(make_index(build_parameters(config.Dump()))->Deserialize(original).has_value());
    auto damaged = wire.str();
    std::memcpy(damaged.data(), &kGridRngMagic, sizeof(magic));
    std::istringstream wrong_version(damaged);
    REQUIRE_FALSE(loaded->Deserialize(wrong_version).has_value());
    REQUIRE(loaded->GetNumElements() == 0);
    REQUIRE(loaded->Deserialize(archive).has_value());

    // Eliminate indirect paths so an inactive edge cannot be hidden by a second hop.
    std::ostringstream rows;
    IOStreamWriter writer(rows);
    WriteGridCng8Row(writer, row);
    WriteGridCng8Row(writer, {});
    WriteGridCng8Row(writer, {});
    auto bytes = wire.str();
    bytes.replace(start, end - start, rows.str());
    std::istringstream input(bytes);
    auto one_hop = make_index(params);
    REQUIRE(one_hop->Deserialize(input).has_value());
    for (double alpha : {0., 0.1, 0.3, 0.49, 0.5, 0.7, 0.8, 0.9, 1.}) {
        CAPTURE(alpha);
        auto search = JsonType::Parse(search_parameters(0.5F, 3, false));
        search["uhg"]["alpha"].SetDouble(alpha);
        auto a = index->KnnSearch(data.Query(), 3, search.Dump()).value();
        auto result = one_hop->KnnSearch(data.Query(), 3, search.Dump()).value();
        std::set<int64_t> found(result->GetIds(), result->GetIds() + result->GetDim());
        REQUIRE(found.count(10) == 1);
        REQUIRE(found.count(20) == size_t(alpha >= 0.5));
        REQUIRE(found.count(30) == size_t(alpha < 0.5 || alpha >= 11. / 14));
        search["uhg"]["sparse_prefetch"].SetBool(false);
        auto b = loaded->KnnSearch(data.Query(), 3, search.Dump()).value();
        REQUIRE(a->GetDim() == b->GetDim());
        for (int64_t j = 0; j < a->GetDim(); ++j) {
            REQUIRE(a->GetIds()[j] == b->GetIds()[j]);
            REQUIRE(a->GetDistances()[j] == b->GetDistances()[j]);
            if (a->GetIds()[j] == 20)
                REQUIRE(a->GetDistances()[j] == Catch::Approx(0.75 - 0.5 * alpha).margin(1e-6));
        }
    }
}

TEST_CASE("UHG explicit guide quotas preserve unique seeds and grid masks",
          "[uhg][uhg_grid_rng][uhg_mixed_entry]") {
    RngRoutingTriplet data;
    auto params = build_parameters(
        R"({"alpha_sampling":"grid_rng","construction_candidates":3,"neighbors_per_alpha":1,
            "sindi":{"term_id_limit":100}})");
    auto original = make_index(params);
    REQUIRE(original->Build(data.Base()).value().empty());
    std::stringstream wire;
    REQUIRE(original->Serialize(wire).has_value());

    // Hide every graph edge at alpha = 0.5. The final IDs must then be the actual guide seeds.
    IOStreamReader reader(wire);
    uint32_t magic;
    StreamReader::ReadObj(reader, magic);
    REQUIRE(magic == uhg_detail::kGridRngMagic);
    StreamReader::ReadString(reader);
    int64_t dim;
    StreamReader::ReadObj(reader, dim);
    std::vector<int64_t> labels;
    std::vector<double> norms;
    StreamReader::ReadVector(reader, labels);
    StreamReader::ReadVector(reader, norms);
    REQUIRE(labels.size() == 3);
    const auto begin = static_cast<size_t>(wire.tellg());
    std::ostringstream replacement;
    IOStreamWriter writer(replacement);
    for (uint32_t i = 0; i < 3; ++i) {
        auto row = uhg_detail::ReadGridRngRow(reader, i, 3, 3);
        for (auto& edge : row) edge.mask = 1U;
        uhg_detail::WriteGridRngRow(writer, row);
    }
    auto bytes = wire.str();
    bytes.replace(begin, static_cast<size_t>(wire.tellg()) - begin, replacement.str());
    std::istringstream input(bytes);
    auto index = make_index(params);
    REQUIRE(index->Deserialize(input).has_value());

    auto run = [&](const DatasetPtr& query, int total, int sparse, int beam, int k) {
        auto search = JsonType::Parse(search_parameters(0.5F, beam, false));
        search["uhg"]["entry_points"].SetInt(total);
        if (sparse >= 0) {
            search["uhg"]["sparse_entry_points"].SetInt(sparse);
        }
        auto result = index->KnnSearch(query, k, search.Dump()).value();
        return std::vector<int64_t>(result->GetIds(), result->GetIds() + result->GetDim());
    };
    // Guide orders are (20,30,10) and (10,30,20). Hybrid order is (20,30,10).
    float dense[8]{0, 0, 8};
    auto query = data.Query()->Float32Vectors(dense);
    REQUIRE(run(query, 2, 0, 2, 2) == std::vector<int64_t>{20, 30});
    REQUIRE(run(query, 2, 1, 2, 2) == std::vector<int64_t>{20, 10});
    REQUIRE(run(query, 2, 2, 2, 2) == std::vector<int64_t>{30, 10});
    REQUIRE(run(query, 2, -1, 2, 2) == run(query, 2, 2, 2, 2));
    // With explicit quotas, even the second sparse seed competes for a one-slot graph beam.
    REQUIRE(run(query, 2, 2, 1, 1) == std::vector<int64_t>{30});
    REQUIRE(run(query, 2, -1, 1, 1) == std::vector<int64_t>{10});

    // Both guides rank 10 first for this query. Duplicate IDs must not consume a quota.
    for (int sparse : {1, 2}) {
        auto ids = run(data.Query(), 3, sparse, 3, 3);
        std::sort(ids.begin(), ids.end());
        REQUIRE(ids == std::vector<int64_t>{10, 20, 30});
    }
    SparseVector empty{};
    auto without_sparse = data.Query()->Float32Vectors(dense)->SparseVectors(&empty);
    REQUIRE(run(without_sparse, 2, 2, 2, 2) == std::vector<int64_t>{20, 30});
    auto all = run(query, 9, 6, 3, 3);
    REQUIRE(all == std::vector<int64_t>{20, 30, 10});

    // Truncating HGraph to one result leaves only 10, already selected by SINDI.
    // The next dense ID is 20. Borrowing another sparse ID would yield 30 instead.
    float overlap_dense[8]{2, 0, 0.25F};
    auto overlap = data.Query()->Float32Vectors(overlap_dense);
    auto narrow = JsonType::Parse(search_parameters(0.5F, 2, false));
    narrow["uhg"]["entry_points"].SetInt(2);
    narrow["uhg"]["sparse_entry_points"].SetInt(1);
    narrow["uhg"]["dense_guide_ef_search"].SetInt(1);
    auto refill = index->KnnSearch(overlap, 2, narrow.Dump()).value();
    REQUIRE(refill->GetDim() == 2);
    REQUIRE(refill->GetIds()[0] == 10);
    REQUIRE(refill->GetIds()[1] == 20);
    narrow["uhg"]["sparse_entry_points"].SetInt(0);
    auto only_dense = index->KnnSearch(query, 2, narrow.Dump()).value();
    REQUIRE(only_dense->GetDim() == 2);
    REQUIRE(only_dense->GetIds()[1] == 30);
    narrow["uhg"]["sparse_entry_points"].SetInt(2);
    auto empty_sparse = index->KnnSearch(without_sparse, 2, narrow.Dump()).value();
    REQUIRE(empty_sparse->GetDim() == 2);
    REQUIRE(empty_sparse->GetIds()[1] == 30);

    // The strongest term alone favors 20. All three terms favor 30.
    float weights[3]{0.125F, 0.875F, 1.0F};
    SparseVector weighted{3, data.terms, weights};
    auto weighted_query = data.Query()->Float32Vectors(dense)->SparseVectors(&weighted);
    auto guide = JsonType::Parse(search_parameters(0.5F, 1, false));
    REQUIRE(index->KnnSearch(weighted_query, 1, guide.Dump()).value()->GetIds()[0] == 30);
    guide["uhg"]["sindi_query_prune_ratio"].SetFloat(0.0F);
    REQUIRE(index->KnnSearch(weighted_query, 1, guide.Dump()).value()->GetIds()[0] == 30);
    auto limited = guide;
    limited["uhg"]["sindi_term_retain_threshold"].SetUint64(0);
    REQUIRE(index->KnnSearch(weighted_query, 1, limited.Dump()).value()->GetIds()[0] == 30);
    limited["uhg"]["sindi_term_retain_threshold"].SetUint64(1);
    auto capped = index->KnnSearch(weighted_query, 1, limited.Dump()).value();
    REQUIRE(capped->GetDim() == 1);
    REQUIRE(capped->GetIds()[0] == 20);
    REQUIRE(capped->GetDistances()[0] == Catch::Approx(1.0 - 0.5 * (8.0 + 1.03125)));

    guide["uhg"]["sindi_query_prune_ratio"].SetFloat(0.5F);
    auto pruned = index->KnnSearch(weighted_query, 1, guide.Dump()).value();
    REQUIRE(pruned->GetDim() == 1);
    REQUIRE(pruned->GetIds()[0] == 20);
    // The final distance still includes term 0, even with graph pruning disabled.
    REQUIRE(pruned->GetDistances()[0] == Catch::Approx(1.0 - 0.5 * (8.0 + 1.03125)));

    // The only retained term has no posting. Retry with all terms to fill both slots.
    uint32_t rare_ids[3]{0, 1, 9};
    float rare_weights[3]{0.25F, 1.0F, 2.0F};
    SparseVector rare{3, rare_ids, rare_weights};
    auto rare_query = data.Query()->Float32Vectors(dense)->SparseVectors(&rare);
    narrow["uhg"]["sindi_query_prune_ratio"].SetFloat(0.5F);
    auto recovered = index->KnnSearch(rare_query, 2, narrow.Dump()).value();
    REQUIRE(recovered->GetDim() == 2);
    REQUIRE(recovered->GetIds()[0] == 30);
    REQUIRE(recovered->GetIds()[1] == 10);

    // With no active edges the result contains only the selected seeds.
    auto ranked = JsonType::Parse(search_parameters(0.5F, 3, false));
    ranked["uhg"]["entry_points"].SetInt(2);
    ranked["uhg"]["sparse_entry_points"].SetInt(1);
    ranked["uhg"]["rerank_entries"].SetBool(false);
    auto seeds = [&](const IndexPtr& graph, const DatasetPtr& q) {
        auto r = graph->KnnSearch(q, 3, ranked.Dump()).value();
        return std::vector<int64_t>(r->GetIds(), r->GetIds() + r->GetDim());
    };
    REQUIRE(seeds(index, query) == std::vector<int64_t>{20, 10});
    ranked["uhg"]["rerank_entries"].SetBool(true);
    // Reranking the SINDI list changes its contribution from 10 to 30.
    REQUIRE(seeds(index, query) == std::vector<int64_t>{20, 30});
    auto scored = index->KnnSearch(query, 2, ranked.Dump()).value();
    REQUIRE(scored->GetDistances()[0] == Catch::Approx(1.0 - 0.5 * (8.0 + 0.25)));
    REQUIRE(scored->GetDistances()[1] == Catch::Approx(1.0 - 0.5 * (3.0 + 0.5)));
    // This time HGraph returns (20,30), but the hybrid ranking prefers 30.
    float weak_dense[8]{0, 0, 0.125F};
    auto weak = data.Query()->Float32Vectors(weak_dense);
    REQUIRE(seeds(index, weak) == std::vector<int64_t>{10, 30});

    // Per-guide quotas are binding. 20 beats 30 globally, but is absent from
    // HGraph's top two, and SINDI has already contributed 10.
    float split_dense[8]{0, 3, 2};
    float split_weights[3]{1, 0, 0.5F};
    SparseVector split_sparse{3, data.terms, split_weights};
    auto split = data.Query()->Float32Vectors(split_dense)->SparseVectors(&split_sparse);
    REQUIRE(seeds(index, split) == std::vector<int64_t>{10, 30});

    // Both lists rank 10 first. The expanded HGraph list must supply 20.
    ranked["uhg"]["dense_guide_ef_search"].SetInt(1);
    REQUIRE(seeds(index, overlap) == std::vector<int64_t>{10, 20});
    ranked["uhg"]["sindi_query_prune_ratio"].SetFloat(0.5F);
    // SINDI has to retry. Rerank the replacement list (10,30) before taking one ID.
    REQUIRE(seeds(index, rare_query) == std::vector<int64_t>{20, 30});
    ranked["uhg"]["sindi_query_prune_ratio"].SetFloat(0.0F);
    ranked["uhg"]["dense_guide_ef_search"].SetInt(2);
    // Scoring 30 in the sparse list must not mark it visited. It is reachable
    // from 10 at alpha=0.5 only in the original graph.
    REQUIRE(seeds(index, data.Query()) == std::vector<int64_t>{10, 20});
    REQUIRE(seeds(original, data.Query()) == std::vector<int64_t>{10, 20, 30});

    for (const auto* bad : {R"({"entry_points":2,"sparse_entry_points":-1})",
                            R"({"entry_points":2,"sparse_entry_points":3})",
                            R"({"entry_points":2,"sparse_entry_points":0.5})",
                            R"({"entry_points":2,"sparse_entry_points":true})"}) {
        REQUIRE_FALSE(index->KnnSearch(query, 1, bad).has_value());
    }
}

TEST_CASE("UHG validates query guide budgets and pruning", "[uhg][uhg_mixed_entry]") {
    RngRoutingTriplet data;
    auto index = make_index();
    REQUIRE(index->Build(data.Base()).value().empty());
    for (const auto* bad : {R"({"dense_guide_ef_search":0})",
                            R"({"dense_guide_ef_search":-1})",
                            R"({"dense_guide_ef_search":1.5})",
                            R"({"dense_guide_ef_search":1000001})",
                            R"({"dense_guide_ef_search":true})",
                            R"({"max_graph_expansions":-1})",
                            R"({"max_graph_expansions":true})",
                            R"({"max_graph_expansions":0.25})",
                            R"({"sindi_term_retain_threshold":-1})",
                            R"({"sindi_term_retain_threshold":0.5})",
                            R"({"sindi_term_retain_threshold":true})",
                            R"({"sindi_term_retain_threshold":"30"})",
                            R"({"sindi_query_prune_ratio":-0.1})",
                            R"({"sindi_query_prune_ratio":1})",
                            R"({"sindi_query_prune_ratio":1.1})",
                            R"({"sindi_query_prune_ratio":"0.5"})",
                            R"({"sindi_query_prune_ratio":true})",
                            R"({"rerank_entries":1})",
                            R"({"rerank_entries":"false"})"}) {
        CAPTURE(bad);
        REQUIRE_FALSE(index->KnnSearch(data.Query(), 1, bad).has_value());
    }
}

TEST_CASE("UHG grid RNG serializes a single ID per mask and routes off grid",
          "[uhg][uhg_grid_rng]") {
    RngRoutingTriplet data;
    auto params =
        build_parameters(R"({"alpha_sampling":"grid_rng","max_degree":1,"neighbors_per_alpha":1,
                              "construction_candidates":3,"sindi":{"term_id_limit":100}})");
    auto index = make_index(params);
    REQUIRE(index->Build(data.Base()).value().empty());
    std::stringstream wire;
    REQUIRE(index->Serialize(wire).has_value());
    IOStreamReader reader(wire);
    uint32_t magic;
    StreamReader::ReadObj(reader, magic);
    REQUIRE(magic == 0x55484704);
    StreamReader::ReadString(reader);
    int64_t dim;
    StreamReader::ReadObj(reader, dim);
    std::vector<int64_t> labels;
    std::vector<double> norms;
    StreamReader::ReadVector(reader, labels);
    StreamReader::ReadVector(reader, norms);
    const auto rows_start = static_cast<size_t>(wire.tellg());
    using Record = std::pair<uint32_t, uint32_t>;
    std::vector<std::vector<Record>> rows(3);
    for (auto& row : rows) {
        uint64_t count;
        StreamReader::ReadObj(reader, count);
        REQUIRE(count <= 2);
        row.resize(count);
        for (auto& edge : row) {
            StreamReader::ReadObj(reader, edge.first);
            StreamReader::ReadObj(reader, edge.second);
        }
    }
    const auto rows_end = static_cast<size_t>(wire.tellg());
    constexpr uint32_t all = (uint32_t{1} << 21) - 1;
    REQUIRE(rows[0].size() == 2);
    REQUIRE(rows[0][1].first == 2);
    REQUIRE(rows[0][1].second == (((1U << 11) - 1) | (all & ~((1U << 15) - 1))));
    size_t edges = 0;
    for (const auto& row : rows) edges += row.size();
    REQUIRE(rows_end - rows_start == 3 * sizeof(uint64_t) + 8 * edges);

    auto binary = index->Serialize().value();
    auto loaded = make_index(params);
    REQUIRE(loaded->Deserialize(binary).has_value());
    auto run = [&](const IndexPtr& graph, double alpha) {
        auto search = JsonType::Parse(search_parameters(0.5F, 3, false));
        search["uhg"]["alpha"].SetDouble(alpha);
        return graph->KnnSearch(data.Query(), 3, search.Dump()).value();
    };
    for (double alpha : {0., 0.3, 0.51, 0.73, 1.}) {
        const auto a = run(index, alpha), b = run(loaded, alpha);
        REQUIRE(a->GetDim() == b->GetDim());
        for (int64_t j = 0; j < a->GetDim(); ++j) {
            REQUIRE(a->GetIds()[j] == b->GetIds()[j]);
            REQUIRE(a->GetDistances()[j] == b->GetDistances()[j]);
        }
    }
    auto encode = [&](const std::vector<std::vector<Record>>& adjacency) {
        std::ostringstream graph;
        IOStreamWriter writer(graph);
        for (const auto& row : adjacency) {
            StreamWriter::WriteObj(writer, uint64_t(row.size()));
            for (const auto& edge : row) {
                StreamWriter::WriteObj(writer, edge.first);
                StreamWriter::WriteObj(writer, edge.second);
            }
        }
        std::string bytes = wire.str();
        bytes.replace(rows_start, rows_end - rows_start, graph.str());
        return bytes;
    };
    rows[1].clear();
    rows[2].clear();
    for (bool alternative : {false, true}) {
        if (alternative)
            rows[1].emplace_back(2, all);
        std::istringstream input(encode(rows));
        auto graph = make_index(params);
        REQUIRE(graph->Deserialize(input).has_value());
        auto budget = JsonType::Parse(search_parameters(0.5F, 3, false));
        budget["uhg"]["entry_points"].SetInt(1);
        budget["uhg"]["max_graph_expansions"].SetInt(0);
        float dense_query[8]{0, 0, 8};
        auto weighted = data.Query()->Float32Vectors(dense_query);
        auto seeds = graph->KnnSearch(weighted, 1, budget.Dump()).value();
        REQUIRE(seeds->GetIds()[0] == 10);
        REQUIRE(graph->KnnSearch(weighted, 3, budget.Dump()).value()->GetDim() == 3);
        budget["uhg"]["max_graph_expansions"].SetInt(1);
        REQUIRE(graph->KnnSearch(weighted, 1, budget.Dump()).value()->GetIds()[0] == 20);
        for (const auto& scenario : std::vector<std::pair<double, bool>>{
                 {0.51, true}, {0.54, false}, {0.71, false}, {0.74, true}}) {
            const auto alpha = scenario.first;
            auto result = run(graph, alpha);
            std::set<int64_t> found(result->GetIds(), result->GetIds() + result->GetDim());
            REQUIRE(found.count(20) == 1);
            REQUIRE(found.count(30) == size_t(alternative || scenario.second));
            for (int64_t i = 0; i < result->GetDim(); ++i) {
                if (result->GetIds()[i] == 20)
                    REQUIRE(result->GetDistances()[i] ==
                            Catch::Approx(0.75 - 0.5 * alpha).margin(1e-6));
            }
        }
    }
    auto bad = make_index(params);
    for (uint32_t invalid_mask : {uint32_t{0}, uint32_t{1} << 21}) {
        auto corrupt = rows;
        corrupt[0][0].second = invalid_mask;
        std::istringstream input(encode(corrupt));
        REQUIRE_FALSE(bad->Deserialize(input).has_value());
        REQUIRE(bad->GetNumElements() == 0);
    }
    auto duplicate = rows;
    duplicate[0][1].first = duplicate[0][0].first;
    std::istringstream repeated(encode(duplicate));
    REQUIRE_FALSE(bad->Deserialize(repeated).has_value());
    std::istringstream good(wire.str());
    REQUIRE(bad->Deserialize(good).has_value());
}
}  // namespace vsag
