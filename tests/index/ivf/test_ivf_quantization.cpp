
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

#include <array>
#include <cmath>
#include <nlohmann/json.hpp>

#include "borrow_dense_base_rows.h"
#include "index/ivf/ivf_test_fixture.h"

using fixtures::IVFTestIndex;

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RabitQ base quantization",
                             "[ft][ivf][rabitq]") {
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 512;
    constexpr int bucket_count = 32;
    constexpr const char* params_template = R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "rabitq",
            "rabitq_bits_per_dim_base": 8,
            "fast_encode_rabitq": {},
            "fast_encode_rabitq_rounds": 6,
            "use_reorder": {},
            "precise_quantization_type": "fp32",
            "partition_strategy_type": "ivf",
            "ivf_train_type": "random",
            "train_sample_count": {}
        }}
    }}
    )";

    auto fast_encode = GENERATE(false, true);
    auto use_reorder = GENERATE(false, true);
    auto params =
        fmt::format(params_template, dim, bucket_count, fast_encode, use_reorder, base_count);
    CAPTURE(fast_encode, use_reorder);

    SECTION(use_reorder ? "with fp32 reorder" : "without reorder") {
        auto index = vsag::Factory::CreateIndex("ivf", params);
        REQUIRE(index.has_value());
        REQUIRE(index.value()->GetIndexType() == vsag::IndexType::IVF);

        auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
        auto build_result = index.value()->Build(dataset->base_);
        REQUIRE(build_result.has_value());

        constexpr int64_t topk = 10;
        auto query = fixtures::get_one_query(dataset->query_, 0);
        auto search_result = index.value()->KnnSearch(
            query, topk, fmt::format(fixtures::ivf_search_param_tmp, bucket_count));
        REQUIRE(search_result.has_value());
        REQUIRE(search_result.value()->GetDim() == topk);
        REQUIRE(search_result.value()->GetNumElements() == query->GetNumElements());
    }
}

namespace {

std::string
QuantizedScanAllBuckets(int bucket_count, int rerank_factor = 0, int parallelism = 0) {
    nlohmann::json settings{{"scan_buckets_count", bucket_count}};
    if (rerank_factor != 0) {
        settings["factor"] = rerank_factor;
    }
    if (parallelism != 0) {
        settings["parallelism"] = parallelism;
    }
    return nlohmann::json{{"ivf", settings}}.dump();
}

// Memory-backed split encoding configuration; scenarios choose the bit profile and
// whether residual/optimized encoding is exercised.
nlohmann::json
MemorySplitBuildConfig(const std::string& metric,
                       int64_t dim,
                       int bucket_count,
                       int64_t base_count,
                       int filter_bits,
                       int supplement_bits,
                       bool use_residual) {
    return {{"dtype", "float32"},
            {"metric_type", metric},
            {"dim", dim},
            {"index_param",
             {{"base_quantization_type", "rabitq"},
              {"precise_quantization_type", "rabitq"},
              {"base_io_type", "memory_io"},
              {"rabitq_bits_per_dim_query", 32},
              {"rabitq_bits_per_dim_base", filter_bits},
              {"rabitq_bits_per_dim_precise", supplement_bits},
              {"use_reorder", true},
              {"use_residual", use_residual},
              {"ivf_train_type", "random"},
              {"buckets_count", bucket_count},
              {"train_sample_count", base_count}}}};
}

}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RaBitQ split storage build search and serialization",
                             "[ft][ivf][rabitq_split]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 512;
    constexpr int bucket_count = 16;
    constexpr int rerank_factor = 2;
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const int64_t filter_bits = GENERATE(1, 2, 3);
    const int64_t supplement_bits = 8 - filter_bits;
    auto params = fmt::format(R"({{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "base_io_type": "block_memory_io",
            "base_supplement_io_type": "async_io",
            "base_file_path": "{}",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_precise": {},
            "use_reorder": true,
            "use_residual": true,
            "ivf_train_type": "random",
            "train_sample_count": {},
            "thread_count": 4
        }}
    }})",
                              metric,
                              dim,
                              bucket_count,
                              fixtures::IVFTestIndex::dir.GenerateRandomFile(),
                              filter_bits,
                              supplement_bits,
                              base_count);
    CAPTURE(metric, filter_bits, supplement_bits);

    auto index = vsag::Factory::CreateIndex("ivf", params);
    REQUIRE(index.has_value());
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    REQUIRE(index.value()->Build(dataset->base_).has_value());
    REQUIRE(index.value()->GetMemoryUsage() > 0);

    auto query = fixtures::get_one_query(dataset->query_, 0);
    const auto existing_id = dataset->base_->GetIds()[0];
    auto approximate_distance =
        index.value()->CalcDistanceById(query->GetFloat32Vectors(), existing_id, false);
    auto precise_distance =
        index.value()->CalcDistanceById(query->GetFloat32Vectors(), existing_id, true);
    REQUIRE(approximate_distance.has_value());
    REQUIRE(precise_distance.has_value());
    REQUIRE(std::isfinite(approximate_distance.value()));
    REQUIRE(std::isfinite(precise_distance.value()));
    if (metric == "l2") {
        const float exact_distance = vsag::FP32ComputeL2Sqr(
            query->GetFloat32Vectors(), dataset->base_->GetFloat32Vectors(), dim);
        REQUIRE(std::abs(precise_distance.value() - exact_distance) <
                std::max(1.0F, exact_distance) * 0.2F);
    }
    std::array<int64_t, 2> distance_ids{existing_id, -1};
    auto batch_distances = index.value()->CalcDistancesById(
        query->GetFloat32Vectors(), distance_ids.data(), distance_ids.size(), true);
    REQUIRE(batch_distances.has_value());
    REQUIRE(std::abs(batch_distances.value()->GetDistances()[0] - precise_distance.value()) <
            1e-6F);
    REQUIRE(std::isnan(batch_distances.value()->GetDistances()[1]));
    REQUIRE(batch_distances.value()->GetValids() != nullptr);
    REQUIRE(batch_distances.value()->GetValids()[0]);
    REQUIRE_FALSE(batch_distances.value()->GetValids()[1]);

    constexpr int64_t topk = 10;
    const auto search_param = QuantizedScanAllBuckets(bucket_count, rerank_factor, 2);
    auto result = index.value()->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetNumElements() == 1);
    REQUIRE(result.value()->GetDim() == topk);
    for (int64_t i = 0; i < topk; ++i) {
        REQUIRE(std::isfinite(result.value()->GetDistances()[i]));
    }
    if (metric == "l2") {
        const float recall =
            fixtures::TestIndex::TestKnnSearch(index.value(), dataset, search_param, 0.15F, true);
        REQUIRE(recall > 0.15F);
    }

    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    const auto filter_count = statistics["rabitq_filter_count"].GetUint64();
    const auto full_count = statistics["rabitq_full_count"].GetUint64();
    const auto reorder_count = statistics["reorder_distance_count"].GetUint64();
    const auto inner_product_count = statistics["rabitq_reorder_hint_full_count"].GetUint64();
    REQUIRE(filter_count > 0);
    REQUIRE(full_count >= reorder_count);
    REQUIRE(reorder_count == rerank_factor * topk);
    REQUIRE(statistics["reorder_candidate_count"].GetUint64() == reorder_count);
    REQUIRE(inner_product_count == reorder_count);
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() == filter_count);
    REQUIRE(statistics["distance_evaluations_by_phase"]["rerank"].GetUint64() == reorder_count);
    REQUIRE(statistics["distance_evaluations_by_backend"]["rabitq"].GetUint64() > 0);

    auto serialized = index.value()->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = vsag::Factory::CreateIndex("ivf", params);
    REQUIRE(restored.has_value());
    REQUIRE(restored.value()->Deserialize(serialized.value()).has_value());
    auto restored_result = restored.value()->KnnSearch(query, topk, search_param);
    REQUIRE(restored_result.has_value());
    REQUIRE(restored_result.value()->GetDim() == topk);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RaBitQ split storage concurrent add",
                             "[ft][ivf][rabitq_split][concurrent]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 512;
    constexpr int bucket_count = 16;
    constexpr int64_t topk = 10;
    constexpr auto metric = "l2";
    auto build_config = MemorySplitBuildConfig(metric, dim, bucket_count, base_count, 1, 5, false);
    const auto params = build_config.dump();

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    fixtures::TestIndex::TestConcurrentAdd(index, dataset, true);
    REQUIRE(index->GetNumElements() == base_count);

    const auto search_param = QuantizedScanAllBuckets(bucket_count, 2);
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RaBitQ optimized Build supports following Add",
                             "[ft][ivf][rabitq_split][optimized_build]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 512;
    constexpr int bucket_count = 16;
    constexpr int64_t topk = 10;
    constexpr auto metric = "l2";
    constexpr int64_t initial_count = base_count / 2;
    auto build_config = MemorySplitBuildConfig(metric, dim, bucket_count, base_count, 2, 6, true);
    build_config["index_param"]["fast_encode_rabitq"] = true;
    build_config["index_param"]["fast_encode_rabitq_rounds"] = 12;
    build_config["index_param"]["thread_count"] = 4;
    const auto params = build_config.dump();

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto initial = fixtures::BorrowDenseBaseRows(dataset->base_, 0, initial_count);
    auto added =
        fixtures::BorrowDenseBaseRows(dataset->base_, initial_count, base_count - initial_count);

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    REQUIRE(index->Build(initial).has_value());
    REQUIRE(index->Add(added).has_value());
    REQUIRE(index->GetNumElements() == base_count);

    const auto search_param = QuantizedScanAllBuckets(bucket_count, 2, 2);
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);

    auto restored = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    fixtures::TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param, true);
}

TEST_CASE("IVF SAQ build add and serialization preserve search results", "[ft][ivf][SAQ]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 640;
    constexpr int64_t initial_count = 512;
    constexpr int bucket_count = 4;
    constexpr int64_t k = 8;
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const bool use_residual = GENERATE(false, true);
    INFO("metric=" << metric << ", use_residual=" << use_residual);
    auto params = nlohmann::json::parse(R"({
        "dtype": "float32",
        "index_param": {
            "base_quantization_type": "saq",
            "saq_avg_bits": 4,
            "saq_random_rotation": true,
            "ivf_train_type": "random",
            "use_reorder": false,
            "thread_count": 1
        }
    })");
    params["metric_type"] = metric;
    params["dim"] = dim;
    params["index_param"]["buckets_count"] = bucket_count;
    params["index_param"]["train_sample_count"] = initial_count;
    params["index_param"]["use_residual"] = use_residual;
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto initial = fixtures::BorrowDenseBaseRows(dataset->base_, 0, initial_count);
    auto added =
        fixtures::BorrowDenseBaseRows(dataset->base_, initial_count, base_count - initial_count);
    auto created = vsag::Factory::CreateIndex("ivf", params.dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    auto built = index->Build(initial);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    auto inserted = index->Add(added);
    REQUIRE(inserted.has_value());
    REQUIRE(inserted.value().empty());
    REQUIRE(index->GetNumElements() == base_count);

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored_result = vsag::Factory::CreateIndex("ivf", params.dump());
    REQUIRE(restored_result.has_value());
    auto restored = restored_result.value();
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(restored->GetNumElements() == base_count);

    const auto search_param = QuantizedScanAllBuckets(bucket_count);
    for (int64_t query_id = 0; query_id < 3; ++query_id) {
        auto query = fixtures::get_one_query(dataset->query_, query_id);
        auto before = index->KnnSearch(query, k, search_param);
        auto after = restored->KnnSearch(query, k, search_param);
        REQUIRE(before.has_value());
        REQUIRE(after.has_value());
        REQUIRE(before.value()->GetDim() == k);
        REQUIRE(after.value()->GetDim() == k);
        for (int64_t i = 0; i < k; ++i) {
            REQUIRE(after.value()->GetIds()[i] == before.value()->GetIds()[i]);
            REQUIRE(std::isfinite(before.value()->GetDistances()[i]));
            REQUIRE(std::isfinite(after.value()->GetDistances()[i]));
            REQUIRE(std::abs(after.value()->GetDistances()[i] -
                             before.value()->GetDistances()[i]) <= 1e-6F);
        }
    }
}
