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
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>

#include "fixtures/core/random.h"
#include "functest.h"
#include "test_index.h"
#include "vsag/errors.h"
#include "vsag/vsag.h"

const std::string tmp_dir = "/tmp/";
namespace fixtures {
class DiskANNTestIndex : public fixtures::TestIndex {
public:
    static TestDatasetPool pool;
    static std::string
    GenerateDiskANNBuildParametersString(const std::string& metric_type,
                                         int64_t dim,
                                         bool use_bsa = false,
                                         bool support_calc_distance_by_id = false);
    static constexpr auto search_param_template = R"(
        {{
            "diskann": {{
                "ef_search": 200,
                "io_limit": 200,
                "beam_search": {},
                "use_async_io": {},
                "use_reorder": true
            }}
        }}
    )";

    constexpr static uint64_t base_count = 1000;
};
TestDatasetPool DiskANNTestIndex::pool{};

std::string
DiskANNTestIndex::GenerateDiskANNBuildParametersString(const std::string& metric_type,
                                                       int64_t dim,
                                                       bool use_bsa,
                                                       bool support_calc_distance_by_id) {
    constexpr auto build_parameter_json = R"(
        {{
            "dtype": "float32",
            "metric_type": "{}",
            "dim": {},
            "diskann": {{
                "max_degree": 16,
                "ef_construction": 200,
                "pq_dims": 64,
                "pq_sample_rate": 0.5,
                "use_pq_search": true,
                "use_bsa": {},
                "support_calc_distance_by_id": {}
            }}
        }}
    )";
    auto build_parameters_str =
        fmt::format(build_parameter_json, metric_type, dim, use_bsa, support_calc_distance_by_id);
    return build_parameters_str;
}
}  // namespace fixtures
TEST_CASE_METHOD(fixtures::DiskANNTestIndex, "diskann build test", "[ft][build][diskann]") {
    auto dims = fixtures::get_common_used_dims(3);
    auto metric_type = GENERATE("l2", "ip");
    const std::string name = "diskann";
    for (auto dim : dims) {
        auto param = GenerateDiskANNBuildParametersString(metric_type, dim);
        auto index = TestFactory(name, param, true);
        auto dataset = pool.GetDatasetAndCreate(dim, base_count, metric_type);
        TestBuildIndex(index, dataset, true);
        REQUIRE(index->GetIndexType() == vsag::IndexType::DISKANN);
    }
}

TEST_CASE_METHOD(fixtures::DiskANNTestIndex,
                 "diskann cal distance by id",
                 "[ft][distance][diskann]") {
    auto dims = fixtures::get_common_used_dims(3);
    auto metric_type = GENERATE("l2", "ip", "cosine");
    const std::string name = "diskann";
    constexpr auto search_param_template = R"(
        {{
            "diskann": {{
                "ef_search": {},
                "io_limit": 400,
                "beam_search": 4,
                "use_reorder": {}
            }}
        }}
    )";
    for (auto dim : dims) {
        auto param = GenerateDiskANNBuildParametersString(metric_type, dim, false, true);
        auto index = TestFactory(name, param, true);
        auto dataset = pool.GetDatasetAndCreate(dim, base_count, metric_type);
        TestBuildIndex(index, dataset, true);
        TestCalcDistanceById(index, dataset, 1e-5);
        auto search_param = fmt::format(search_param_template, dim / 4, false);
        auto queries = dataset->query_;
        auto query_count = queries->GetNumElements();
        auto topk = dataset->top_k;
        for (auto i = 0; i < query_count; ++i) {
            auto query = vsag::Dataset::Make();
            query->NumElements(1)
                ->Dim(queries->GetDim())
                ->Float32Vectors(queries->GetFloat32Vectors() + i * queries->GetDim())
                ->SparseVectors(queries->GetSparseVectors() + i)
                ->Owner(false);
            if (queries->GetPaths() != nullptr) {
                query->Paths(queries->GetPaths() + i);
            }
            auto res = index->KnnSearch(query, topk, search_param).value();
            auto ids = res->GetIds();
            auto distances = res->GetDistances();
            auto cal_res =
                index
                    ->CalDistanceById(queries->GetFloat32Vectors() + i * queries->GetDim(),
                                      ids,
                                      res->GetDim(),
                                      false)
                    .value();
            auto cal_distance = cal_res->GetDistances();
            for (auto j = 0; j < topk; ++j) {
                fixtures::dist_t d = distances[j];
                REQUIRE(d == cal_distance[j]);
            }
        }
        REQUIRE(index->GetIndexType() == vsag::IndexType::DISKANN);
    }
}

TEST_CASE_METHOD(fixtures::DiskANNTestIndex,
                 "diskann cal distance by id with missing ids",
                 "[ft][diskann][pr]") {
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 200;
    const std::string name = "diskann";
    const std::string metric_type = "l2";
    auto param = GenerateDiskANNBuildParametersString(metric_type, dim, false, true);
    auto dataset = pool.GetDatasetAndCreate(dim, count, metric_type);

    SECTION("not-built index reports every id as missing") {
        auto index = TestFactory(name, param, true);
        REQUIRE(index->CheckFeature(vsag::SUPPORT_CAL_DISTANCE_BY_ID));
        auto* query = dataset->query_->GetFloat32Vectors();
        auto single = index->CalcDistanceById(query, 16, true);
        REQUIRE_FALSE(single.has_value());
        REQUIRE(single.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        int64_t ids[2] = {16, 17};
        auto batch = index->CalDistanceById(query, ids, 2, true);
        REQUIRE(batch.has_value());
        const auto* valids = batch.value()->GetValids();
        REQUIRE(valids != nullptr);
        for (int64_t i = 0; i < 2; ++i) {
            REQUIRE(std::isnan(batch.value()->GetDistances()[i]));
            REQUIRE_FALSE(valids[i]);
        }
    }

    SECTION("built index follows the missing-id contract") {
        auto index = TestFactory(name, param, true);
        TestBuildIndex(index, dataset, true);
        REQUIRE(index->CheckFeature(vsag::SUPPORT_CAL_DISTANCE_BY_ID));
        auto* query = dataset->query_->GetFloat32Vectors();
        const auto* gt_ids = dataset->ground_truth_->GetIds();
        int64_t valid_a = gt_ids[0];
        int64_t valid_b = gt_ids[1];
        int64_t missing = fixtures::get_missing_id(dataset->base_);
        std::vector<int64_t> ids = {valid_a, missing, valid_b};
        for (bool precise : {true, false}) {
            auto single_missing = index->CalcDistanceById(query, missing, precise);
            REQUIRE_FALSE(single_missing.has_value());
            REQUIRE(single_missing.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            auto single_a = index->CalcDistanceById(query, valid_a, precise);
            auto single_b = index->CalcDistanceById(query, valid_b, precise);
            REQUIRE(single_a.has_value());
            REQUIRE(single_b.has_value());

            auto batch = index->CalDistanceById(query, ids.data(), 3, precise);
            REQUIRE(batch.has_value());
            REQUIRE(batch.value()->GetNumElements() == 3);
            REQUIRE(batch.value()->GetDim() == 1);
            const auto* dists = batch.value()->GetDistances();
            const auto* valids = batch.value()->GetValids();
            REQUIRE(valids != nullptr);
            REQUIRE(valids[0]);
            REQUIRE(std::isfinite(dists[0]));
            REQUIRE_FALSE(valids[1]);
            REQUIRE(std::isnan(dists[1]));
            REQUIRE(valids[2]);
            REQUIRE(std::isfinite(dists[2]));
            REQUIRE(dists[0] == single_a.value());
            REQUIRE(dists[2] == single_b.value());
        }
        auto empty = index->CalDistanceById(query, nullptr, 0, true);
        REQUIRE(empty.has_value());
        REQUIRE(empty.value()->GetNumElements() == 0);
        REQUIRE(empty.value()->GetValids() == nullptr);
    }
}

TEST_CASE_METHOD(fixtures::DiskANNTestIndex,
                 "diskann cal distance by id without feature",
                 "[ft][diskann][pr]") {
    constexpr int64_t dim = 128;
    const std::string name = "diskann";
    const std::string metric_type = "l2";
    auto param = GenerateDiskANNBuildParametersString(metric_type, dim, false, false);
    auto index = TestFactory(name, param, true);
    REQUIRE_FALSE(index->CheckFeature(vsag::SUPPORT_CAL_DISTANCE_BY_ID));
    std::vector<float> query(dim, 0.1F);
    auto single = index->CalcDistanceById(query.data(), 16);
    REQUIRE_FALSE(single.has_value());
    REQUIRE(single.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    int64_t ids[2] = {16, 17};
    auto batch = index->CalDistanceById(query.data(), ids, 2);
    REQUIRE_FALSE(batch.has_value());
    REQUIRE(batch.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
}

TEST_CASE_METHOD(fixtures::DiskANNTestIndex, "(PR) diskann pq_dim test", "[ft][diskann][pr]") {
    const std::vector<int> dims = {736, 1536, 2048, 2560, 3072};
    const std::vector<std::string> all_metric_types = {"l2", "ip", "cosine"};
    auto metric_type = fixtures::RandomSelect(all_metric_types)[0];
    INFO("Randomly selected metric_type for PR CI: " << metric_type);
    const std::string name = "diskann";
    constexpr auto build_parameter_json = R"(
        {{
            "dtype": "float32",
            "metric_type": "{}",
            "dim": {},
            "diskann": {{
                "max_degree": 16,
                "ef_construction": 200,
                "pq_dims": {},
                "pq_sample_rate": 0.5,
                "use_pq_search": true
            }}
        }}
    )";
    constexpr auto search_param_template = R"(
        {{
            "diskann": {{
                "ef_search": {},
                "io_limit": 400,
                "beam_search": 4,
                "use_reorder": true
            }}
        }}
    )";
    for (auto dim : dims) {
        auto build_parameters_str = fmt::format(build_parameter_json, metric_type, dim, dim / 4);
        auto search_param = fmt::format(search_param_template, dim / 4);
        auto param = GenerateDiskANNBuildParametersString(metric_type, dim);
        auto index = TestFactory(name, param, true);
        auto dataset = pool.GetDatasetAndCreate(dim, base_count, metric_type);
        TestBuildIndex(index, dataset, true);
        TestKnnSearch(index, dataset, search_param, 0.95, true);
        TestRangeSearch(index, dataset, search_param, 0.95, 10, true);
        TestRangeSearch(index, dataset, search_param, 0.45, 5, true);
        TestFilterSearch(index, dataset, search_param, 0.95, true);
        REQUIRE(index->GetIndexType() == vsag::IndexType::DISKANN);
    }
}

TEST_CASE_METHOD(fixtures::DiskANNTestIndex,
                 "(Daily) diskann pq_dim test",
                 "[ft][diskann][daily]") {
    const std::vector<int> dims = {736, 1536, 2048, 2560, 3072};
    auto metric_type = GENERATE("l2", "ip", "cosine");
    const std::string name = "diskann";
    constexpr auto build_parameter_json = R"(
        {{
            "dtype": "float32",
            "metric_type": "{}",
            "dim": {},
            "diskann": {{
                "max_degree": 16,
                "ef_construction": 200,
                "pq_dims": {},
                "pq_sample_rate": 0.5,
                "use_pq_search": true
            }}
        }}
    )";
    constexpr auto search_param_template = R"(
        {{
            "diskann": {{
                "ef_search": {},
                "io_limit": 400,
                "beam_search": 4,
                "use_reorder": true
            }}
        }}
    )";
    for (auto dim : dims) {
        auto build_parameters_str = fmt::format(build_parameter_json, metric_type, dim, dim / 4);
        auto search_param = fmt::format(search_param_template, dim / 4);
        auto param = GenerateDiskANNBuildParametersString(metric_type, dim);
        auto index = TestFactory(name, param, true);
        auto dataset = pool.GetDatasetAndCreate(dim, base_count, metric_type);
        TestBuildIndex(index, dataset, true);
        TestKnnSearch(index, dataset, search_param, 0.95, true);
        TestRangeSearch(index, dataset, search_param, 0.95, 10, true);
        TestRangeSearch(index, dataset, search_param, 0.45, 5, true);
        TestFilterSearch(index, dataset, search_param, 0.95, true);
        REQUIRE(index->GetIndexType() == vsag::IndexType::DISKANN);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::DiskANNTestIndex,
                             "diskann build and search",
                             "[ft][build][search][diskann]") {
    vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);
    auto dims = fixtures::get_common_used_dims(1);
    auto metric_type = GENERATE("l2", "ip", "cosine");
    auto graph_type = GENERATE("vamana", "odescent");
    const std::string name = "diskann";

    constexpr auto build_parameter_json = R"(
        {{
            "dtype": "float32",
            "metric_type": "{}",
            "dim": {},
            "diskann": {{
                "max_degree": 16,
                "ef_construction": 200,
                "graph_type": "{}",
                "graph_iter_turn": 30,
                "neighbor_sample_rate": 0.3,
                "alpha": 1.2,
                "pq_dims": 32,
                "pq_sample_rate": 1
            }}
        }}
    )";
    auto search_param = fmt::format(search_param_template, 4, true);
    for (auto dim : dims) {
        auto param = fmt::format(build_parameter_json, metric_type, dim, graph_type);
        auto index = TestFactory(name, param, true);
        auto dataset = pool.GetDatasetAndCreate(dim, base_count, metric_type);
        TestBuildIndex(index, dataset, true);
        TestKnnSearch(index, dataset, search_param, 0.99, true);
        TestRangeSearch(index, dataset, search_param, 0.99, 10, true);
        TestRangeSearch(index, dataset, search_param, 0.49, 5, true);
        TestFilterSearch(index, dataset, search_param, 0.99, true);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::DiskANNTestIndex,
                             "diskann async_io test",
                             "[ft][io][diskann]") {
    vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);
    auto dims = fixtures::get_common_used_dims(1);
    auto metric_type = GENERATE("l2");
    auto use_async_io = GENERATE(true, false);
    auto use_bsa = GENERATE(true, false);
    const std::string name = "diskann";
    auto search_param = fmt::format(search_param_template, 4, use_async_io);
    for (auto dim : dims) {
        auto param = GenerateDiskANNBuildParametersString(metric_type, dim, use_bsa);
        auto index = TestFactory(name, param, true);
        auto dataset = pool.GetDatasetAndCreate(dim, base_count, metric_type);
        TestBuildIndex(index, dataset, true);
        TestKnnSearch(index, dataset, search_param, 0.99, true);
        TestRangeSearch(index, dataset, search_param, 0.99, 10, true);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::DiskANNTestIndex,
                             "diskann beam_with test",
                             "[ft][diskann]") {
    vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);
    auto dims = fixtures::get_common_used_dims(1);
    auto metric_type = GENERATE("l2");
    auto use_async_io = GENERATE(true, false);
    auto beam_with = GENERATE(4, 16, 32, 64);
    const std::string name = "diskann";
    auto search_param = fmt::format(search_param_template, beam_with, use_async_io);
    for (auto dim : dims) {
        auto param = GenerateDiskANNBuildParametersString(metric_type, dim, true);
        auto index = TestFactory(name, param, true);
        auto dataset = pool.GetDatasetAndCreate(dim, base_count, metric_type);
        TestBuildIndex(index, dataset, true);
        TestKnnSearch(index, dataset, search_param, 0.99, true);
        TestRangeSearch(index, dataset, search_param, 0.99, 10, true);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::DiskANNTestIndex,
                             "DiskANN Serialize File",
                             "[ft][serialize][diskann]") {
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto metric_type = GENERATE("l2", "ip", "cosine");
    const std::string name = "diskann";
    auto dim = 128;
    vsag::Options::Instance().set_block_size_limit(size);
    auto param = GenerateDiskANNBuildParametersString(metric_type, dim);
    auto search_param = fmt::format(search_param_template, 4, true);
    auto index = TestFactory(name, param, true);

    auto dataset = pool.GetDatasetAndCreate(dim, base_count, metric_type);
    TestBuildIndex(index, dataset, true);
    {
        auto index2 = TestFactory(name, param, true);
        TestSerializeBinarySet(index, index2, dataset, search_param, true);
    }
    {
        auto index2 = TestFactory(name, param, true);
        TestSerializeReaderSet(index, index2, dataset, search_param, name, true);
    }
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::DiskANNTestIndex,
                             "DiskANN Search with Dirty Vector",
                             "[ft][search][diskann]") {
    // bug issue #360
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto metric_type = GENERATE("l2", "ip", "cosine");
    auto dataset = pool.GetNanDataset(metric_type);
    auto dim = dataset->dim_;
    const std::string name = "diskann";
    auto search_param = fmt::format(search_param_template, 4, true);

    vsag::Options::Instance().set_block_size_limit(size);
    auto param = GenerateDiskANNBuildParametersString(metric_type, dim);
    auto index = TestFactory(name, param, true);
    TestBuildIndex(index, dataset, true);
    TestSearchWithDirtyVector(index, dataset, search_param, true);
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

/* FIXME: segmentation fault on some platform
TEST_CASE("DiskAnn OPQ", "[ft][search][diskann]") {
    int dim = 128;            // Dimension of the elements
    int max_elements = 1000;  // Maximum number of elements, should be known beforehand
    int max_degree = 16;      // Tightly connected with internal dimensionality of the data
    // strongly affects the memory consumption
    int ef_construction = 200;  // Controls index search speed/build speed tradeoff
    int ef_search = 200;
    float pq_sample_rate =
        0.5;  // pq_sample_rate represents how much original data is selected during the training of pq compressed vectors.
    int pq_dims = 8;  // pq_dims represents the dimensionality of the compressed vector.
    std::string disk_layout_file = "index.out";
    // Initing index
    nlohmann::json diskann_parameters{{"max_degree", max_degree},
                                      {"ef_construction", ef_construction},
                                      {"pq_sample_rate", pq_sample_rate},
                                      {"pq_dims", pq_dims},
                                      {"use_opq", true}};
    nlohmann::json index_parameters{
        {"dtype", "float32"},
        {"metric_type", "l2"},
        {"dim", dim},
        {"diskann", diskann_parameters},
    };

    std::shared_ptr<vsag::Index> diskann;
    auto index = vsag::Factory::CreateIndex("diskann", index_parameters.dump());
    REQUIRE(index.has_value());
    diskann = index.value();

    int64_t* ids = new int64_t[max_elements];
    float* data = new float[dim * max_elements];

    // Generate random data
    std::mt19937 rng;
    rng.seed(47);
    std::uniform_real_distribution<> distrib_real;
    for (int i = 0; i < max_elements; i++) ids[i] = i;
    for (int i = 0; i < dim * max_elements; i++) data[i] = distrib_real(rng);

    // Build index
    auto dataset = vsag::Dataset::Make();
    dataset->Dim(dim)->NumElements(max_elements)->Ids(ids)->Float32Vectors(data);
    diskann->Build(dataset);

    float correct = 0;
    for (int i = 0; i < max_elements; i++) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)->Dim(dim)->Float32Vectors(data + i * dim)->Owner(false);
        nlohmann::json parameters{
            {"diskann", {{"ef_search", ef_search}, {"beam_search", 4}, {"io_limit", 200}}}};
        int64_t k = 2;
        if (auto result = diskann->KnnSearch(query, k, parameters.dump()); result.has_value()) {
            if (result.value()->GetNumElements() == 1) {
                REQUIRE(!std::isinf(result.value()->GetDistances()[0]));
                if (result.value()->GetIds()[0] == i) {
                    correct++;
                }
            }
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to search on index: internal error" << std::endl;
            exit(-1);
        }
    }
    float recall = correct / max_elements;
    std::cout << "Stard Recall: " << recall << std::endl;

    REQUIRE(recall > 0.99);
}
*/

TEST_CASE("DiskAnn Filter Test", "[ft][filter_search][diskann]") {
    int dim = 65;             // Dimension of the elements
    int max_elements = 1000;  // Maximum number of elements, should be known beforehand
    int label_num = 100;      // Total number of labels
    int max_degree = 16;      // Tightly connected with internal dimensionality of the data
    // strongly affects the memory consumption
    int ef_construction = 200;  // Controls index search speed/build speed tradeoff
    int ef_search = 200;
    float pq_sample_rate =
        0.5;  // pq_sample_rate represents how much original data is selected during the training of pq compressed vectors.
    int pq_dims = 9;  // pq_dims represents the dimensionality of the compressed vector.
    float threshold = 8.0;
    int64_t k = 10;
    // Initing index
    nlohmann::json diskann_parameters{{"max_degree", max_degree},
                                      {"ef_construction", ef_construction},
                                      {"pq_sample_rate", pq_sample_rate},
                                      {"pq_dims", pq_dims},
                                      {"use_pq_search", true}};
    nlohmann::json index_parameters{
        {"dtype", "float32"},
        {"metric_type", "l2"},
        {"dim", dim},
        {"diskann", diskann_parameters},
    };

    std::shared_ptr<vsag::Index> diskann;
    auto index = vsag::Factory::CreateIndex("diskann", index_parameters.dump());
    REQUIRE(index.has_value());
    diskann = index.value();

    int64_t* ids = new int64_t[max_elements];
    float* data = new float[dim * max_elements];

    // Generate random data
    std::mt19937 rng;
    rng.seed(47);
    std::uniform_real_distribution<float> distrib_real;
    std::uniform_int_distribution<> ids_random(0, max_elements - 1);

    for (int64_t i = 0; i < max_elements; i++) {
        int64_t array_id = i / label_num;
        int64_t label = i % label_num;
        ids[i] = label | (array_id << 32);
    }
    for (int i = 0; i < dim * max_elements; i++) data[i] = distrib_real(rng);

    // Build index
    auto dataset = vsag::Dataset::Make();
    dataset->Dim(dim)->NumElements(max_elements)->Ids(ids)->Float32Vectors(data);
    diskann->Build(dataset);

    REQUIRE(max_elements == diskann->GetNumElements());

    float correct_knn = 0.0f;
    float recall_knn = 0.0f;
    float correct_range = 0.0f;
    float recall_range = 0.0f;
    for (int i = 0; i < max_elements; i++) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)->Dim(dim)->Float32Vectors(data + i * dim)->Owner(false);

        vsag::BitsetPtr invalid = vsag::Bitset::Random(label_num);
        int64_t num_deleted = invalid->Count();
        nlohmann::json parameters{
            {"diskann", {{"ef_search", ef_search}, {"beam_search", 4}, {"io_limit", 200}}}};
        if (auto result = diskann->KnnSearch(query, k, parameters.dump(), invalid);
            result.has_value()) {
            if (result.value()->GetNumElements() == 1) {
                if (result.value()->GetDim() != 0 && result.value()->GetNumElements() == 1) {
                    REQUIRE(invalid->Test(ids[i] & 0xFFFFFFFFLL) ^
                            (ids[i] == result.value()->GetIds()[0]));
                }
            }
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to knn search on index: internalError" << std::endl;
            exit(-1);
        }

        if (auto result = diskann->RangeSearch(query, threshold, parameters.dump(), invalid);
            result.has_value()) {
            if (result.value()->GetDim() != 0 && result.value()->GetNumElements() == 1) {
                REQUIRE(invalid->Test(ids[i] & 0xFFFFFFFFLL) ^
                        (ids[i] == result.value()->GetIds()[0]));
            }
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to range search on index: internalError" << std::endl;
            exit(-1);
        }
        vsag::BitsetPtr ones = vsag::Bitset::Make();
        for (int64_t i = 0; i < label_num; ++i) {
            ones->Set(i, true);
        }
        if (auto result = diskann->RangeSearch(query, threshold, parameters.dump(), ones);
            result.has_value()) {
            REQUIRE(result.value()->GetDim() == 0);
            REQUIRE(result.value()->GetDistances() == nullptr);
            REQUIRE(result.value()->GetIds() == nullptr);
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to range search on index: internalError" << std::endl;
            exit(-1);
        }

        if (auto result = diskann->KnnSearch(query, k, parameters.dump(), ones);
            result.has_value()) {
            REQUIRE(result.value()->GetDim() == 0);
            REQUIRE(result.value()->GetDistances() == nullptr);
            REQUIRE(result.value()->GetIds() == nullptr);
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to range search on index: internalError" << std::endl;
            exit(-1);
        }

        vsag::BitsetPtr zeros = vsag::Bitset::Make();

        if (auto result = diskann->KnnSearch(query, k, parameters.dump(), zeros);
            result.has_value()) {
            if (result.value()->GetNumElements() == 1) {
                REQUIRE(!std::isinf(result.value()->GetDistances()[0]));
                if (result.value()->GetDim() != 0 && result.value()->GetIds()[0] == ids[i]) {
                    correct_knn++;
                }
            }
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to knn search on index: internalError" << std::endl;
            exit(-1);
        }

        if (auto result = diskann->RangeSearch(query, threshold, parameters.dump(), zeros);
            result.has_value()) {
            if (result.value()->GetNumElements() == 1) {
                if (result.value()->GetDim() != 0 && result.value()->GetIds()[0] == ids[i]) {
                    correct_range++;
                }
            }
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to range search on index: internalError" << std::endl;
            exit(-1);
        }
    }

    recall_knn = correct_knn / max_elements;
    recall_range = correct_range / max_elements;

    REQUIRE(recall_range == 1);
    REQUIRE(recall_knn == 1);
}

TEST_CASE("DiskAnn Random Id", "[ft][diskann]") {
    int dim = 65;             // Dimension of the elements
    int max_elements = 1000;  // Maximum number of elements, should be known beforehand
    int max_degree = 16;      // Tightly connected with internal dimensionality of the data
    // strongly affects the memory consumption
    int ef_construction = 200;  // Controls index search speed/build speed tradeoff
    int ef_search = 200;
    float pq_sample_rate =
        0.5;  // pq_sample_rate represents how much original data is selected during the training of pq compressed vectors.
    int pq_dims = 9;  // pq_dims represents the dimensionality of the compressed vector.
    float threshold = 8.0;
    // Initing index
    nlohmann::json diskann_parameters{{"max_degree", max_degree},
                                      {"ef_construction", ef_construction},
                                      {"pq_sample_rate", pq_sample_rate},
                                      {"pq_dims", pq_dims},
                                      {"use_pq_search", true}};
    nlohmann::json index_parameters{
        {"dtype", "float32"},
        {"metric_type", "l2"},
        {"dim", dim},
        {"diskann", diskann_parameters},
    };

    std::shared_ptr<vsag::Index> diskann;
    auto index = vsag::Factory::CreateIndex("diskann", index_parameters.dump());
    REQUIRE(index.has_value());
    diskann = index.value();

    int64_t* ids = new int64_t[max_elements];
    float* data = new float[dim * max_elements];

    // Generate random data
    std::mt19937 rng;
    std::uniform_real_distribution<float> distrib_real;
    std::uniform_int_distribution<> ids_rand(0, max_elements - 1);
    for (int i = 0; i < max_elements; i++) {
        ids[i] = ids_rand(rng);
        if (i == 1 || i == 2) {
            ids[i] = std::numeric_limits<int64_t>::max();
        } else if (i == 3 || i == 4) {
            ids[i] = std::numeric_limits<int64_t>::min();
        } else if (i == 5 || i == 6) {
            ids[i] = 1;
        } else if (i == 7 || i == 8) {
            ids[i] = -1;
        } else if (i == 9 || i == 10) {
            ids[i] = 0;
        }
    }
    for (int i = 0; i < dim * max_elements; i++) {
        data[i] = distrib_real(rng);
    }
    // Build index
    auto dataset = vsag::Dataset::Make();
    dataset->Dim(dim)->NumElements(max_elements)->Ids(ids)->Float32Vectors(data);
    auto failed_ids = diskann->Build(dataset);

    float rate = diskann->GetNumElements() / (float)max_elements;
    std::cout << rate << std::endl;
    // 1 - 1 / e
    REQUIRE((rate > 0.60 && rate < 0.65));
    REQUIRE(failed_ids->size() + diskann->GetNumElements() == max_elements);

    float correct = 0;
    std::set<int64_t> unique_ids;
    for (int i = 0; i < max_elements; i++) {
        if (unique_ids.find(ids[i]) != unique_ids.end()) {
            continue;
        }
        unique_ids.insert(ids[i]);
        auto query = vsag::Dataset::Make();
        query->NumElements(1)->Dim(dim)->Float32Vectors(data + i * dim)->Owner(false);
        nlohmann::json parameters{
            {"diskann", {{"ef_search", ef_search}, {"beam_search", 4}, {"io_limit", 200}}}};
        int64_t k = 2;
        if (auto result = diskann->KnnSearch(query, k, parameters.dump()); result.has_value()) {
            if (result.value()->GetNumElements() == 1) {
                REQUIRE(!std::isinf(result.value()->GetDistances()[0]));
                if (result.value()->GetDim() != 0 && result.value()->GetIds()[0] == ids[i]) {
                    correct++;
                }
            }
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to search on index: internalError" << std::endl;
            exit(-1);
        }
    }
    float recall = correct / diskann->GetNumElements();
    REQUIRE(recall >= 0.99);
}

TEST_CASE("DiskANN small dimension", "[ft][build][diskann]") {
    int dim = 3;
    int max_elements = 1000;
    int max_degree = 16;
    int ef_construction = 100;
    int ef_search = 100;
    float pq_sample_rate = 0.5;
    int pq_dims = 8;
    // Initing index
    nlohmann::json diskann_parameters{
        {"max_degree", max_degree},
        {"ef_construction", ef_construction},
        {"pq_sample_rate", pq_sample_rate},
        {"pq_dims", pq_dims},
    };
    nlohmann::json index_parameters{
        {"dtype", "float32"},
        {"metric_type", "l2"},
        {"dim", dim},
        {"diskann", diskann_parameters},
    };
    std::shared_ptr<vsag::Index> diskann;
    auto index = vsag::Factory::CreateIndex("diskann", index_parameters.dump());
    REQUIRE(index.has_value());
    diskann = index.value();

    // Generate random data
    std::mt19937 rng;
    rng.seed(47);
    std::uniform_real_distribution<float> distrib_real;
    int64_t* ids = new int64_t[max_elements];
    float* data = new float[dim * max_elements];
    for (int i = 0; i < max_elements; i++) {
        ids[i] = i;
    }
    for (int i = 0; i < dim * max_elements; i++) {
        data[i] = distrib_real(rng);
    }

    // Build index
    auto dataset = vsag::Dataset::Make();
    dataset->Dim(dim)->NumElements(max_elements)->Ids(ids)->Float32Vectors(data);
    diskann->Build(dataset);

    float correct = 0;
    for (int i = 0; i < max_elements; i++) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)->Dim(dim)->Float32Vectors(data + i * dim)->Owner(false);
        nlohmann::json parameters{
            {"diskann", {{"ef_search", ef_search}, {"beam_search", 4}, {"io_limit", 200}}}};
        int64_t k = 2;
        if (auto result = diskann->KnnSearch(query, k, parameters.dump()); result.has_value()) {
            if (result.value()->GetNumElements() == 1) {
                REQUIRE(!std::isinf(result.value()->GetDistances()[0]));
                if (result.value()->GetIds()[0] == i) {
                    correct++;
                }
            }
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to search on index: internalError" << std::endl;
            exit(-1);
        }
    }
    float recall = correct / max_elements;
    std::cout << "Stard Recall: " << recall << std::endl;

    REQUIRE(recall > 0.85);
}

TEST_CASE("split building process", "[ft][build][diskann]") {
    int64_t dim = 128;
    int64_t ef_construction = 100;
    int64_t max_degree = 12;
    float pq_sample_rate = 1.0f;
    uint64_t pq_dims = 16;

    int64_t max_elements = 1000;
    // Initing index
    nlohmann::json diskann_parameters{
        {"max_degree", max_degree},
        {"ef_construction", ef_construction},
        {"pq_sample_rate", pq_sample_rate},
        {"pq_dims", pq_dims},
    };
    nlohmann::json index_parameters{
        {"dtype", "float32"},
        {"metric_type", "l2"},
        {"dim", dim},
        {"diskann", diskann_parameters},
    };

    // Generate random data
    std::mt19937 rng;
    rng.seed(47);
    std::uniform_real_distribution<float> distrib_real;
    int64_t* ids = new int64_t[max_elements];
    float* data = new float[dim * max_elements];
    for (int i = 0; i < max_elements; i++) {
        ids[i] = i;
    }
    for (int i = 0; i < dim * max_elements; i++) {
        data[i] = distrib_real(rng);
    }

    auto dataset = vsag::Dataset::Make();
    dataset->Dim(dim)->NumElements(max_elements)->Ids(ids)->Float32Vectors(data);

    std::shared_ptr<vsag::Index> partial_index;
    auto result_index = vsag::Factory::CreateIndex("diskann", index_parameters.dump());
    REQUIRE(result_index.has_value());
    partial_index = result_index.value();

    // Build DiskANN index using a single object continuously.
    vsag::Index::Checkpoint checkpoint1;
    while (not checkpoint1.finish) {
        checkpoint1 = partial_index->ContinueBuild(dataset, checkpoint1.data).value();
    }

    // Build the DiskANN index in multi-object.
    vsag::Index::Checkpoint checkpoint2;
    while (not checkpoint2.finish) {
        auto result_index = vsag::Factory::CreateIndex("diskann", index_parameters.dump());
        REQUIRE(result_index.has_value());
        partial_index = result_index.value();
        checkpoint2 = partial_index->ContinueBuild(dataset, checkpoint2.data).value();
    }

    // Verify the consistency of recall rates between segmented index building and complete index building.
    nlohmann::json parameters{
        {"diskann", {{"ef_search", 10}, {"beam_search", 4}, {"io_limit", 20}}}};
    float correct = 0;
    for (int i = 0; i < max_elements; i++) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)->Dim(dim)->Float32Vectors(data + i * dim)->Owner(false);
        int64_t k = 2;
        if (auto result = partial_index->KnnSearch(query, k, parameters.dump());
            result.has_value()) {
            if (result.value()->GetNumElements() == 1) {
                REQUIRE(!std::isinf(result.value()->GetDistances()[0]));
                if (result.value()->GetIds()[0] == i) {
                    correct++;
                }
            }
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to search on index: internalError" << std::endl;
            exit(-1);
        }
    }
    float recall_partial = correct / max_elements;

    std::shared_ptr<vsag::Index> full_index;
    {
        auto result_index = vsag::Factory::CreateIndex("diskann", index_parameters.dump());
        REQUIRE(result_index.has_value());
        full_index = result_index.value();
        full_index->Build(dataset);
    }
    correct = 0;
    for (int i = 0; i < max_elements; i++) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)->Dim(dim)->Float32Vectors(data + i * dim)->Owner(false);
        int64_t k = 2;
        if (auto result = partial_index->KnnSearch(query, k, parameters.dump());
            result.has_value()) {
            if (result.value()->GetNumElements() == 1) {
                REQUIRE(!std::isinf(result.value()->GetDistances()[0]));
                if (result.value()->GetIds()[0] == i) {
                    correct++;
                }
            }
        } else if (result.error().type == vsag::ErrorType::INTERNAL_ERROR) {
            std::cerr << "failed to search on index: internalError" << std::endl;
            exit(-1);
        }
    }
    float recall_full = correct / max_elements;
    std::cout << "Recall: " << recall_full << std::endl;
    REQUIRE(recall_full == recall_partial);
}

TEST_CASE("index with bsa", "[ft][diskann]") {
    vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);
    int64_t num_vectors = 1000;
    int64_t dim = 128;
    auto index_name = GENERATE("diskann");
    auto metric_type = "l2";

    constexpr auto build_parameter_json = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "hnsw": {{
            "max_degree": 16,
            "ef_construction": 100
        }},
        "diskann": {{
            "max_degree": 16,
            "ef_construction": 100,
            "pq_dims": 32,
            "pq_sample_rate": 0.5,
            "use_pq_search": true
        }}
    }}
    )";
    auto build_parameters = fmt::format(build_parameter_json, metric_type, dim);
    auto index_opt = vsag::Factory::CreateIndex(index_name, build_parameters);
    REQUIRE(index_opt.has_value());
    auto index = index_opt.value();

    auto [ids, vectors] = fixtures::generate_ids_and_vectors(num_vectors, dim);
    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    auto search_parameters = R"(
    {
        "hnsw": {
            "ef_search": 100
        },
        "diskann": {
            "ef_search": 100,
            "beam_search": 4,
            "io_limit": 100,
            "use_reorder": true,
            "use_bsa": true
        }
    }
    )";
    float recall =
        fixtures::test_knn_recall(index, search_parameters, num_vectors, dim, ids, vectors);
    REQUIRE(recall > 0.99);
}

TEST_CASE("using indexes that do not support conjugate graph", "[ft][diskann]") {
    vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);
    int64_t num_vectors = 1000;
    int64_t dim = 64;
    auto index_name = GENERATE("diskann");
    auto metric_type = GENERATE("l2");

    auto [ids, vectors] = fixtures::generate_ids_and_vectors(num_vectors, dim);
    auto index = fixtures::generate_index(index_name, metric_type, num_vectors, dim, ids, vectors);

    auto search_parameters = R"(
    {
        "diskann": {
            "ef_search": 100,
            "beam_search": 4,
            "io_limit": 100,
            "use_reorder": false
        }
    }
    )";
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    int64_t k = 10;
    std::vector<int64_t> base_tag_ids;

    REQUIRE_FALSE(index->Feedback(query, k, search_parameters, -1).has_value());
    REQUIRE_FALSE(index->Feedback(query, k, search_parameters).has_value());

    REQUIRE_FALSE(index->Pretrain(base_tag_ids, k, search_parameters).has_value());
}

TEST_CASE("DiskANN Vamana Parallel Build Entry Point Regression", "[ft][diskann][pr]") {
    struct BuildThreadGuard {
        uint64_t original;
        BuildThreadGuard() : original(vsag::Options::Instance().num_threads_building()) {
        }
        ~BuildThreadGuard() {
            vsag::Options::Instance().set_num_threads_building(original);
        }
    };

    BuildThreadGuard guard;
    vsag::Options::Instance().set_num_threads_building(4);

    constexpr int64_t dim = 32;
    const std::string index_param = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "diskann": {
            "graph_type": "vamana",
            "max_degree": 16,
            "ef_construction": 64,
            "pq_sample_rate": 0.5,
            "pq_dims": 4
        }
    })";
    const std::string search_param = R"({
        "diskann": {
            "ef_search": 64,
            "beam_search": 4,
            "io_limit": 200
        }
    })";

    const std::vector<std::pair<int64_t, int>> cases = {
        {2049, 5},
        {4097, 2},
        {6145, 2},
    };

    for (const auto& [num_elements, rounds] : cases) {
        std::vector<int64_t> ids(static_cast<uint64_t>(num_elements));
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<float> vectors(static_cast<uint64_t>(num_elements * dim));
        std::mt19937 rng(47);
        std::uniform_real_distribution<float> dist(0.0F, 1.0F);
        for (auto& v : vectors) {
            v = dist(rng);
        }

        auto base = vsag::Dataset::Make();
        base->NumElements(num_elements)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->Owner(false);

        for (int round = 0; round < rounds; ++round) {
            auto idx_res = vsag::Factory::CreateIndex("diskann", index_param);
            REQUIRE(idx_res.has_value());
            auto index = idx_res.value();

            auto build_res = index->Build(base);
            REQUIRE(build_res.has_value());
            REQUIRE(build_res.value().empty());
            REQUIRE(index->GetNumElements() == num_elements);

            for (int64_t qid : {int64_t{0}, num_elements / 2, num_elements - 1}) {
                auto query = vsag::Dataset::Make();
                query->NumElements(1)
                    ->Dim(dim)
                    ->Float32Vectors(vectors.data() + qid * dim)
                    ->Owner(false);
                auto search_res = index->KnnSearch(query, 1, search_param);
                REQUIRE(search_res.has_value());
                REQUIRE(search_res.value()->GetNumElements() == 1);
                REQUIRE(search_res.value()->GetDim() == 1);
                REQUIRE(search_res.value()->GetIds()[0] == qid);
            }
        }
    }
}
