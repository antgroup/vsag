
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

#include <cmath>

#include "index/ivf/ivf_test_fixture.h"

static void
TestGNOIMIBuild(const fixtures::IVFResourcePtr& resource, bool use_residual) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (use_residual && train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    if (base_quantization_str == "fp16") {
                        recall *= (1 - dim / 8192.0F);
                    }
                    if (use_residual && base_quantization_str == "sq8_uniform,fp32") {
                        continue;  // sq8_uniform reduce recall when using residual in
                                   // GNO-IMI
                    }
                    constexpr int partition_count = 20;
                    const IVFDenseBuildInput input{metric_type,
                                                   dim,
                                                   train_type,
                                                   base_quantization_str,
                                                   resource->base_count,
                                                   partition_count * partition_count};
                    auto search_param = fmt::format(fixtures::ivf_search_param_tmp,
                                                    input.ScanBuckets(use_residual ? 400 : 350));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    auto param =
                        IVFTestIndex::GenerateGNOIMIBuildParametersString(metric_type,
                                                                          dim,
                                                                          base_quantization_str,
                                                                          partition_count,
                                                                          partition_count,
                                                                          train_type,
                                                                          use_residual,
                                                                          1);
                    auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                }
            }
        }
    }
}

static void
TestIVFGNOIMIBuild(const fixtures::IVFResourcePtr& resource) {
    TestGNOIMIBuild(resource, false);
}

static void
TestIVFGNOIMIBuildWithResidual(const fixtures::IVFResourcePtr& resource) {
    TestGNOIMIBuild(resource, true);
}

IVF_PR_DAILY_CASE("IVF GNO-IMI Build", "[ft][build][ivf]", TestIVFGNOIMIBuild)

IVF_PR_DAILY_CASE("IVF GNO-IMI Build with Residual",
                  "[ft][build][ivf]",
                  TestIVFGNOIMIBuildWithResidual)

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Build With E-Means Training",
                             "[ft][ivf][pr]") {
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 2048;
    constexpr int bucket_count = 32;
    std::string param = fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "fp32",
            "partition_strategy_type": "ivf",
            "ivf_train_type": "e_means",
            "e_means_epochs": 3,
            "train_sample_count": {}
        }}
    }}
    )",
                                    dim,
                                    bucket_count,
                                    base_count);

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    fixtures::TestIndex::TestBuildIndex(index, dataset, true);

    auto serialize_result = index->Serialize();
    REQUIRE(serialize_result.has_value());
    auto restored = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(restored->Deserialize(serialize_result.value()).has_value());

    auto search_param = fmt::format(fixtures::ivf_search_param_tmp, bucket_count);
    fixtures::IVFTestIndex::TestGeneral(restored, dataset, search_param, 0.90F);
}

TEST_CASE("IVF kmedoids rejects unsupported index configurations", "[ft][ivf][kmedoids][pr]") {
    const bool gno_imi = GENERATE(false, true);
    auto build = nlohmann::json::parse(
        fixtures::IVFTestIndex::GenerateIVFBuildParametersString("l2", 4, "fp32", 4, "kmedoids"));
    if (gno_imi) {
        build["index_param"]["partition_strategy_type"] = "gno_imi";
    } else {
        build["dtype"] = "float16";
    }
    const auto index = vsag::Factory::CreateIndex("ivf", build.dump());
    REQUIRE_FALSE(index.has_value());
    REQUIRE(index.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(index.error().message.find(
                gno_imi ? "kmedoids is only supported with partition_strategy_type ivf"
                        : "kmedoids requires float32 data") != std::string::npos);
}

TEST_CASE("IVF medoid callback routes on real document IDs", "[ft][search][ivf][kmedoids][pr]") {
    const bool kmedoids = GENERATE(false, true);
    const bool route_graph = GENERATE(false, true);
    CAPTURE(kmedoids, route_graph);
    // Four duplicated, well-separated vectors. Sampling 512 of 516 rows must retain all groups.
    constexpr int64_t dim = 4;
    constexpr int64_t count = 516;
    constexpr int64_t per_bucket = count / 4;
    constexpr uint64_t candidate_batches = (per_bucket + 2) / 3;
    std::array<float, count * dim> vectors{};
    std::array<int64_t, count> labels{};
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i / per_bucket * 100);
        labels[i] = 1103 + i * 17;
    }
    auto group = [&](int64_t label) { return (label - labels.front()) / (17 * per_bucket); };
    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(dim)
        ->Float32Vectors(vectors.data())
        ->Ids(labels.data())
        ->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto build = nlohmann::json::parse(fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", 4, kmedoids ? "kmedoids" : "kmeans", false, 1, false, 1, 512));
    build["index_param"]["use_route_graph"] = route_graph;
    auto create = [&] { return fixtures::TestIndex::TestFactory("ivf", build.dump(), true); };
    auto index = create();
    REQUIRE(index->Build(base).has_value());

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 4;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":1}})";
    request.distance_batch_size_ = 3;
    auto vector_result = index->SearchWithRequest(request);
    REQUIRE(vector_result.has_value());
    REQUIRE(vector_result.value()->GetDim() == 4);
    REQUIRE(group(vector_result.value()->GetIds()[0]) == 0);
    std::vector<std::vector<int64_t>> batches;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
        batches.emplace_back(ids, ids + n);
        for (uint64_t i = 0; i < n; ++i) {
            scores[i] = -static_cast<float>(ids[i]);
        }
    };
    auto check = [&](const vsag::IndexPtr& candidate) {
        batches.clear();
        const auto result = candidate->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 4);
        REQUIRE(group(result.value()->GetIds()[0]) == (kmedoids ? 3 : 0));
        REQUIRE(result.value()->GetDistances()[0] ==
                -static_cast<float>(result.value()->GetIds()[0]));
        REQUIRE(batches.size() == candidate_batches + (kmedoids ? 2 : 0));
        for (const auto& batch : batches) {
            REQUIRE(batch.size() <= 3);
            for (auto id : batch) {
                REQUIRE(std::find(labels.begin(), labels.end(), id) != labels.end());
            }
        }
    };
    check(index);
    if (kmedoids) {
        REQUIRE(batches[0].size() == 3);
        REQUIRE(batches[1].size() == 1);
        auto medoids = batches[0];
        medoids.push_back(batches[1][0]);
        std::array<int, 4> num_per_group{};
        for (auto id : medoids) {
            ++num_per_group.at(group(id));
        }
        REQUIRE(
            std::all_of(num_per_group.begin(), num_per_group.end(), [](int n) { return n == 1; }));
        const auto binary = index->Serialize();
        REQUIRE(binary.has_value());
        auto loaded = create();
        REQUIRE(loaded->Deserialize(binary.value()).has_value());
        check(loaded);
        REQUIRE(batches[0] == std::vector<int64_t>(medoids.begin(), medoids.begin() + 3));
        REQUIRE(batches[1][0] == medoids.back());

        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(index->SerializeStreaming(stream).has_value());
        stream.seekg(0);
        auto streamed = create();
        REQUIRE(streamed->DeserializeStreaming(stream).has_value());
        check(streamed);

        const auto anchor = medoids.front();
        REQUIRE_FALSE(loaded->UpdateId(anchor, -42).has_value());
        REQUIRE_FALSE(loaded->Remove(anchor).has_value());
        REQUIRE(loaded->GetNumElements() == count);

        batches.clear();
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            batches.emplace_back(ids, ids + n);
            std::fill_n(scores, n, 0.0F);
        };
        auto tied = loaded->SearchWithRequest(request);
        REQUIRE(tied.has_value());
        REQUIRE(tied.value()->GetDim() == 4);
        REQUIRE(group(tied.value()->GetIds()[0]) == group(anchor));
        request.distance_batch_func_ = [](const int64_t*, uint64_t n, float* scores) {
            std::fill_n(scores, n, std::numeric_limits<float>::infinity());
        };
        REQUIRE_FALSE(loaded->SearchWithRequest(request).has_value());

        batches.clear();
        request.params_str_ = R"({"ivf":{"scan_buckets_count":1,"timeout_ms":30}})";
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            batches.emplace_back(ids, ids + n);
            std::fill_n(scores, n, 0.0F);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        };
        const auto timed_out = loaded->SearchWithRequest(request);
        REQUIRE(timed_out.has_value());
        REQUIRE(timed_out.value()->GetDim() == 0);
        // Either the first callback consumed the budget or it elapsed before routing started.
        REQUIRE(batches.size() <= 1);
        request.params_str_ = R"({"ivf":{"scan_buckets_count":1}})";

        const auto non_medoid = std::find_if(labels.begin(), labels.end(), [&](int64_t id) {
            return std::find(medoids.begin(), medoids.end(), id) == medoids.end();
        });
        REQUIRE(non_medoid != labels.end());
        constexpr int64_t renamed_id = -42;
        const auto renamed = loaded->UpdateId(*non_medoid, renamed_id);
        REQUIRE(renamed.has_value());
        REQUIRE(renamed.value());
        REQUIRE_FALSE(loaded->CheckIdExist(*non_medoid));
        REQUIRE(loaded->CheckIdExist(renamed_id));
        const auto removed = loaded->Remove(renamed_id);
        REQUIRE(removed.has_value());
        REQUIRE(removed.value() == 1);
        REQUIRE_FALSE(loaded->CheckIdExist(renamed_id));
        REQUIRE(loaded->GetNumElements() == count - 1);
    }

    batches.clear();
    request.bucket_ids_ = {{0}};
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
        batches.emplace_back(ids, ids + n);
        std::fill_n(scores, n, 0.0F);
    };
    auto explicit_result = index->SearchWithRequest(request);
    REQUIRE(explicit_result.has_value());
    REQUIRE(explicit_result.value()->GetDim() == 4);
    REQUIRE(batches.size() == candidate_batches);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF balanced_kmeans builds balanced buckets",
                             "[ft][ivf][pr]") {
    constexpr int64_t dim = 32;
    constexpr int buckets_count = 37;
    constexpr int64_t base_count = 1000;  // 37 * 27 + 1
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const std::string quantizer = GENERATE("fp32", "sq8");
    // Trained on a sample or on the whole base; either way the Build assigns every
    // vector to the trained centroids under exact sizes.
    const int64_t sample_count = GENERATE(512, 1000);
    CAPTURE(metric, quantizer, sample_count);

    auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        metric, dim, quantizer, buckets_count, "balanced_kmeans", false, 1, false, 1, sample_count);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    fixtures::TestIndex::TestBuildIndex(index, dataset, true);

    // Every bucket holds floor(n / k) or ceil(n / k) vectors.
    auto stats = nlohmann::json::parse(index->GetStats());
    REQUIRE(stats["bucket_count"].get<int64_t>() == buckets_count);
    REQUIRE(stats["bucket_num"]["min"].get<float>() == base_count / buckets_count);
    REQUIRE(stats["bucket_num"]["max"].get<float>() == base_count / buckets_count + 1);

    // Every vector is reachable: scanning all buckets matches a brute-force search.
    const auto search_param = fmt::format(fixtures::ivf_search_param_tmp, buckets_count);
    fixtures::IVFTestIndex::TestGeneral(
        index, dataset, search_param, quantizer == "fp32" ? 0.99F : 0.9F);

    // The trainer is recorded with the index and kept by a round trip.
    auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    auto restored_stats = nlohmann::json::parse(restored->GetStats());
    REQUIRE(restored_stats["bucket_num"] == stats["bucket_num"]);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF balanced_kmeans builds fewer vectors than buckets on a model",
                             "[ft][ivf][pr]") {
    constexpr int64_t dim = 16;
    constexpr int buckets_count = 64;
    constexpr int64_t batch_count = 32;
    const auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", buckets_count, "balanced_kmeans", false, 1, false, 1, 1024);
    auto train = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, 1024, "l2");
    auto batch = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, batch_count, "l2");
    // Fewer vectors than buckets: every vector gets a bucket of its own.
    auto require_own_buckets = [&](const vsag::IndexPtr& index) {
        REQUIRE(index->GetNumElements() == batch_count);
        auto stats = nlohmann::json::parse(index->GetStats());
        REQUIRE(stats["bucket_num"]["min"].get<float>() == 0);
        REQUIRE(stats["bucket_num"]["max"].get<float>() == 1);
    };

    // Trained on many vectors, then built from a small batch.
    auto trained = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(trained->Train(train->base_).has_value());
    REQUIRE(trained->Build(batch->base_).has_value());
    require_own_buckets(trained);

    // A small shard built from an exported model.
    auto source = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(source->Build(train->base_).has_value());
    auto model = source->ExportModel();
    REQUIRE(model.has_value());
    REQUIRE(model.value()->Build(batch->base_).has_value());
    require_own_buckets(model.value());
}

TEST_CASE("IVF balanced_kmeans trains residual codes on the buckets it builds", "[ft][ivf][pr]") {
    // 300 zero vectors and 100 at 100 in every dimension, in two buckets of 200: one
    // holds 200 zeros, the other the remaining 100 zeros and the far vectors, so those
    // zeros sit 50 below their centroid in every dimension. Residual codes trained on
    // nearest-bucket residuals cover only [0, 50] and turned those zeros into 50s.
    constexpr int64_t dim = 8;
    constexpr int64_t zeros = 300;
    constexpr int64_t far = 100;
    std::vector<float> vectors((zeros + far) * dim, 0.0F);
    std::fill(vectors.begin() + zeros * dim, vectors.end(), 100.0F);
    std::vector<int64_t> ids(zeros + far);
    for (int64_t i = 0; i < zeros + far; ++i) {
        ids[i] = i;
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(zeros + far)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    const auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "sq8", 2, "balanced_kmeans", true);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());
    auto stats = nlohmann::json::parse(index->GetStats());
    REQUIRE(stats["bucket_num"]["min"].get<float>() == 200);

    std::vector<float> origin(dim, 0.0F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(origin.data())->Owner(false);
    auto result = index->KnnSearch(query, zeros, fmt::format(fixtures::ivf_search_param_tmp, 2));
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == zeros);
    for (int64_t i = 0; i < zeros; ++i) {
        REQUIRE(result.value()->GetIds()[i] < zeros);
        REQUIRE(result.value()->GetDistances()[i] < 1.0F);
    }
}

TEST_CASE("IVF balanced_kmeans residual codes cover a later Add", "[ft][ivf][pr]") {
    // 200 zero vectors, 100 at x = 10 and 100 at x = 10, y = 200, in two buckets of 200:
    // the zeros in one, centroid 0, the others in the other, centroid (10, 100). Every
    // balanced residual has x = 0, but Add routes a copy of (10, 0) to the zeros' bucket,
    // where its residual has x = 10; codes trained on balanced residuals alone cannot
    // hold that and decoded it as 0.
    constexpr int64_t dim = 8;
    constexpr int64_t zeros = 200;
    constexpr int64_t each = 100;
    constexpr int64_t count = zeros + 2 * each;
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<int64_t> ids(count);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i;
        vectors[i * dim] = i < zeros ? 0.0F : 10.0F;
        vectors[i * dim + 1] = i < zeros + each ? 0.0F : 200.0F;
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    const auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "sq8", 2, "balanced_kmeans", true);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());

    // The partition this test is about: one bucket holds exactly the zeros.
    std::vector<float> origin(dim, 0.0F);
    auto zero_query = vsag::Dataset::Make();
    zero_query->NumElements(1)->Dim(dim)->Float32Vectors(origin.data())->Owner(false);
    auto zero_result =
        index->KnnSearch(zero_query, zeros, fmt::format(fixtures::ivf_search_param_tmp, 1));
    REQUIRE(zero_result.has_value());
    REQUIRE(zero_result.value()->GetDim() == zeros);
    for (int64_t i = 0; i < zeros; ++i) {
        REQUIRE(zero_result.value()->GetIds()[i] < zeros);
    }

    int64_t later_id = count;
    std::vector<float> later(vectors.begin() + zeros * dim, vectors.begin() + (zeros + 1) * dim);
    auto added = vsag::Dataset::Make();
    added->NumElements(1)->Dim(dim)->Ids(&later_id)->Float32Vectors(later.data())->Owner(false);
    REQUIRE(index->Add(added).has_value());

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(later.data())->Owner(false);
    auto result =
        index->KnnSearch(query, count + 1, fmt::format(fixtures::ivf_search_param_tmp, 2));
    REQUIRE(result.has_value());
    bool found = false;
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        if (result.value()->GetIds()[i] == later_id) {
            found = true;
            REQUIRE(std::abs(result.value()->GetDistances()[i]) < 1.0F);
        }
    }
    REQUIRE(found);
}

TEST_CASE("IVF rejects unknown trainers", "[ft][ivf][pr]") {
    auto params = nlohmann::json::parse(fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 16, "fp32", 8, "balanced_kmeans", false, 1, false, 1, 512));
    params["index_param"]["ivf_train_type"] = "balanced";
    auto result = vsag::Factory::CreateIndex(fixtures::IVFTestIndex::name, params.dump());
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(result.error().message.find("balanced_kmeans") != std::string::npos);
}
