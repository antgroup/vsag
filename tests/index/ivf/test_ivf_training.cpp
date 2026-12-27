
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

TEST_CASE("Balanced IVF repairs actual postings once", "[ft][ivf][BalancedKMeans][pr]") {
    constexpr int64_t n = 1027, dim = 8;
    std::vector<float> vectors(n * dim, 1.0F);
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    auto base = vsag::Dataset::Make();
    base->NumElements(n)->Dim(dim)->Float32Vectors(vectors.data())->Ids(ids.data())->Owner(false);
    for (const auto* metric : {"l2", "ip", "cosine"}) {
        for (bool separate : {true, false}) {
            CAPTURE(metric, separate);
            auto param =
                fmt::format(R"({{"dtype":"float32","metric_type":"{}","dim":8,"index_param":{{
 "buckets_count":8,"base_quantization_type":"fp32","partition_strategy_type":"ivf",
 "ivf_train_type":"balanced_kmeans","train_sample_count":512,"use_route_graph":{}
 }}}})",
                            metric,
                            separate);
            auto make_index = [&] {
                return fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
            };
            auto index = make_index();
            if (separate) {
                auto training = vsag::Dataset::Make();
                training->NumElements(512)
                    ->Dim(dim)
                    ->Float32Vectors(vectors.data())
                    ->Ids(ids.data())
                    ->Owner(false);
                REQUIRE(index->Train(training).has_value());
                REQUIRE(index->Add(base).has_value());
            } else {
                REQUIRE(index->Build(base).has_value());
            }
            auto check = [&](const auto& current) {
                auto stats = nlohmann::json::parse(current->GetStats()).at("bucket_num");
                CHECK(stats.at("min") == 128);
                CHECK(stats.at("max") == 129);
            };
            check(index);
            auto serialized = index->Serialize();
            REQUIRE(serialized.has_value());
            auto restored = make_index();
            REQUIRE(restored->Deserialize(serialized.value()).has_value());
            check(restored);
            std::vector<int64_t> more_ids(16);
            std::iota(more_ids.begin(), more_ids.end(), n);
            auto more = vsag::Dataset::Make();
            more->NumElements(16)
                ->Dim(dim)
                ->Float32Vectors(vectors.data())
                ->Ids(more_ids.data())
                ->Owner(false);
            REQUIRE(restored->Add(more).has_value());
            CHECK(nlohmann::json::parse(restored->GetStats())
                      .at("bucket_num")
                      .at("max")
                      .get<float>() >= 144);
        }
    }
}

TEST_CASE("Balanced IVF trains and fills buckets from half-precision rows",
          "[ft][ivf][BalancedKMeans][pr]") {
    constexpr int64_t n = 1027, dim = 8;
    // The bit patterns encode 1.0 in each format.
    const auto [dtype, one] = GENERATE(table<std::string, uint16_t>({
        {"float16", 0x3C00},
        {"bfloat16", 0x3F80},
    }));
    const std::string metric = GENERATE("l2", "ip", "cosine");
    CAPTURE(dtype, metric);
    std::vector<uint16_t> vectors(n * dim, one);
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    auto base = vsag::Dataset::Make();
    base->NumElements(n)->Dim(dim)->Float16Vectors(vectors.data())->Ids(ids.data())->Owner(false);
    auto build = nlohmann::json::parse(fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        metric, dim, "fp32", 8, "balanced_kmeans", false, 1, false, 1, 512));
    build["dtype"] = dtype;
    auto index = fixtures::TestIndex::TestFactory("ivf", build.dump(), true);
    REQUIRE(index->Build(base).has_value());
    const auto stats = nlohmann::json::parse(index->GetStats()).at("bucket_num");
    CHECK(stats.at("min") == 128);
    CHECK(stats.at("max") == 129);
}

TEST_CASE("Balanced IVF rejects unsupported index configurations",
          "[ft][ivf][BalancedKMeans][pr]") {
    const auto [key, value, message] = GENERATE(table<std::string, nlohmann::json, std::string>({
        {"buckets_per_data", 2, "balanced_kmeans requires buckets_per_data=1"},
        {"enable_gpu_build", true, "balanced_kmeans supports CPU training only"},
        {"partition_strategy_type",
         "gno_imi",
         "balanced_kmeans requires partition_strategy_type ivf"},
    }));
    CAPTURE(key);
    auto build = nlohmann::json::parse(fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 4, "fp32", 4, "balanced_kmeans"));
    build["index_param"][key] = value;
    const auto index = vsag::Factory::CreateIndex("ivf", build.dump());
    REQUIRE_FALSE(index.has_value());
    REQUIRE(index.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(index.error().message.find(message) != std::string::npos);
}

TEST_CASE("Balanced IVF trains residual quantizers on balanced buckets",
          "[ft][ivf][BalancedKMeans][pr]") {
    // Nearly all rows share one location, so the repair must move rows to distant centroids.
    constexpr int64_t n = 1024, dim = 4, per_group = 8;
    constexpr int64_t outliers = 3 * per_group;
    const std::string dtype = GENERATE("float32", "float16");
    CAPTURE(dtype);
    // 0.0, 1.0, 2.0 and 4.0
    constexpr std::array<uint16_t, 4> half_values{0x0000, 0x3C00, 0x4000, 0x4400};
    constexpr std::array<float, 4> values{0.0F, 1.0F, 2.0F, 4.0F};
    std::vector<float> vectors(n * dim);
    std::vector<uint16_t> half_vectors(n * dim);
    for (int64_t i = 0; i < n; ++i) {
        const auto group = i < outliers ? i / per_group + 1 : 0;
        std::fill_n(vectors.begin() + i * dim, dim, values[group]);
        std::fill_n(half_vectors.begin() + i * dim, dim, half_values[group]);
    }
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    auto base = vsag::Dataset::Make();
    base->NumElements(n)->Dim(dim)->Ids(ids.data())->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Owner(false);
    if (dtype == "float32") {
        base->Float32Vectors(vectors.data());
        query->Float32Vectors(vectors.data() + outliers * dim);
    } else {
        base->Float16Vectors(half_vectors.data());
        query->Float16Vectors(half_vectors.data() + outliers * dim);
    }
    auto build = nlohmann::json::parse(fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "sq8", 4, "balanced_kmeans", true, 1, false, 1, n));
    build["dtype"] = dtype;
    auto index = fixtures::TestIndex::TestFactory("ivf", build.dump(), true);
    REQUIRE(index->Build(base).has_value());

    // Every row at the query location must decode close to it, wherever the repair put it.
    const auto result = index->KnnSearch(query, n, R"({"ivf":{"scan_buckets_count":4}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == n);
    float worst = 0.0F;
    for (int64_t i = 0; i < n; ++i) {
        if (result.value()->GetIds()[i] >= outliers) {
            worst = std::max(worst, result.value()->GetDistances()[i]);
        }
    }
    CHECK(worst < 0.05F);
}
