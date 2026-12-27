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
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "allocator/memory_record_allocator.h"
#include "build_and_search.h"
#include "framework/test_budget_context.h"
#include "functest.h"
#include "index/ivf/ivf_test_fixture.h"
#include "simd/fp32_simd.h"
#include "storage/serialization_tags.h"
#include "storage/serialization_template_test.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/engine.h"

TEST_CASE("IVF dense native distance contract", "[distance_contract]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 64;
    constexpr int64_t query_count = 2;
    constexpr int64_t candidates_per_query = 3;
    constexpr int64_t topk = 2;
    constexpr int64_t missing_label = -999;
    for (const auto* quantizer : {"fp32", "sq8", "pqfs"}) {
        auto param =
            IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, quantizer, 8, "random");
        auto created = vsag::Factory::CreateIndex("ivf", param);
        REQUIRE(created.has_value());
        auto index = created.value();
        REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID));
        REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID));
        std::vector<float> values(base_count * dim);
        std::vector<int64_t> labels(base_count);
        std::vector<std::string> paths(base_count, "a/b");
        for (int64_t i = 0; i < base_count; ++i) {
            labels[i] = 100 + i;
            for (int64_t j = 0; j < dim; ++j) {
                values[i * dim + j] = static_cast<float>((i + j) % 23) / 23.0F;
            }
        }
        auto base = vsag::Dataset::Make()
                        ->NumElements(base_count)
                        ->Dim(dim)
                        ->Ids(labels.data())
                        ->Float32Vectors(values.data())
                        ->Paths(paths.data())
                        ->Owner(false);
        REQUIRE(index->Build(base).has_value());
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(values.data())
                         ->Owner(false);
        auto batch_query = vsag::Dataset::Make()
                               ->NumElements(query_count)
                               ->Dim(dim)
                               ->Float32Vectors(values.data())
                               ->Owner(false);
        // Each query row includes one missing label, in a different column.
        int64_t candidates[] = {
            labels[1],
            missing_label,
            labels[0],
            labels[1],
            labels[0],
            missing_label,
        };
        static_assert(std::size(candidates) == query_count * candidates_per_query);
        for (bool precise : {false, true}) {
            auto raw = index->CalcDistanceById(values.data(), labels[1], precise);
            auto native = index->CalcDistanceById(query, labels[1], precise);
            REQUIRE(raw.has_value());
            REQUIRE(native.has_value());
            REQUIRE(std::abs(raw.value() - native.value()) < 1e-5F);
            auto batch =
                index->CalcDistancesById(batch_query, candidates, candidates_per_query, precise);
            REQUIRE(batch.has_value());
            REQUIRE(batch.value()->GetNumElements() == query_count);
            REQUIRE(batch.value()->GetDim() == candidates_per_query);
            REQUIRE(std::abs(batch.value()->GetDistances()[0] - raw.value()) < 1e-5F);
            REQUIRE(std::isnan(batch.value()->GetDistances()[1]));
            REQUIRE(batch.value()->GetValids() != nullptr);
            REQUIRE_FALSE(batch.value()->GetValids()[1]);
            auto top = index->CalcDistancesById(
                batch_query, candidates, candidates_per_query, precise, topk);
            REQUIRE(top.has_value());
            REQUIRE(top.value()->GetDim() == topk);
            for (int64_t i = 0; i < query_count * topk; ++i) {
                REQUIRE(top.value()->GetIds()[i] != missing_label);
            }
        }
    }
}

TEST_CASE("IVF CalcDistancesById rejects overflowing distance buffer",
          "[ft][ivf][distance_contract]") {
    auto param =
        fixtures::IVFTestIndex::GenerateIVFBuildParametersString("l2", 16, "fp32", 8, "random");
    auto created = vsag::Factory::CreateIndex("ivf", param);
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> values(64 * 16);
    std::vector<int64_t> labels(64);
    for (int64_t i = 0; i < 64; ++i) {
        labels[i] = 100 + i;
        for (int64_t j = 0; j < 16; ++j) {
            values[i * 16 + j] = static_cast<float>((i + j) % 23) / 23.0F;
        }
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(64)
                    ->Dim(16)
                    ->Ids(labels.data())
                    ->Float32Vectors(values.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    const int64_t candidate = labels[1];
    const int64_t overflowing_count = (int64_t{1} << 62) + 1;
    auto public_result =
        index->CalcDistancesById(values.data(), &candidate, overflowing_count, true, -1);
    REQUIRE_FALSE(public_result.has_value());
    REQUIRE(public_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("IVF rejects unpackaged PQFS flat reorder", "[distance_contract]") {
    auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 16, "fp32,pqfs", 8, "random");
    auto created = vsag::Factory::CreateIndex("ivf", param);
    REQUIRE_FALSE(created.has_value());
    REQUIRE(created.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("IVF builds with the documented GPU configuration", "[ft][ivf][pr]") {
    // The JSON the IVF page tells users to write, through the public API. Every
    // other test of this feature reaches the partition or the clustering
    // directly; this one checks that the four keys survive the whole path from
    // an index_param string to a built, searchable index whose answers do not
    // depend on the flag.
    //
    // What this catches is the plumbing: a key that fails to reach the partition
    // fails the build or the search here, which is what it is for. Deleting the
    // mapping for enable_gpu_build in ivf.cpp makes it fail.
    //
    // The id comparison is a weaker guard than it looks. scan_buckets_count
    // equals buckets_count, so every bucket is scanned and the neighbours do not
    // depend on where training put the centroids; that is what makes the
    // comparison deterministic across two independently trained indexes, and it
    // is also why a change in the clustering alone will not show up here. The
    // clustering itself is compared against the host path in
    // ivf_nearest_partition_test.cpp.
    //
    // gpu_min_work_threshold is left at its default, so the problem stays below
    // the offload floor and the run is the host's whether or not a device is
    // present. What is under test is the plumbing, not the kernels.
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 1000;
    constexpr int64_t buckets = 32;
    auto build_param = [dim, buckets](bool gpu) {
        return fmt::format(R"({{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "buckets_count": {},
                "base_quantization_type": "fp32",
                "partition_strategy_type": "ivf",
                "ivf_train_type": "kmeans",
                "enable_gpu_build": {},
                "gpu_device_id": 0
            }}
        }})",
                           dim,
                           buckets,
                           gpu ? "true" : "false");
    };

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    constexpr int64_t topk = 10;
    auto query = fixtures::get_one_query(dataset->query_, 0);

    const std::string search_param =
        fmt::format(R"({{"ivf":{{"scan_buckets_count":{}}}}})", buckets);
    auto ids_of = [](const vsag::DatasetPtr& result, int64_t count) {
        return std::vector<int64_t>(result->GetIds(), result->GetIds() + count);
    };

    std::vector<int64_t> without_backend;
    for (const bool gpu : {false, true}) {
        CAPTURE(gpu);
        auto index = vsag::Factory::CreateIndex("ivf", build_param(gpu));
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(dataset->base_).has_value());

        auto search_result = index.value()->KnnSearch(query, topk, search_param);
        REQUIRE(search_result.has_value());
        REQUIRE(search_result.value()->GetDim() == topk);
        const auto ids = ids_of(search_result.value(), topk);

        if (not gpu) {
            without_backend = ids;
        } else {
            REQUIRE(ids == without_backend);
        }

        // Serializing and loading it back must work with no GPU setting in the
        // reader's parameters at all, and answer the same way.
        std::stringstream stream;
        REQUIRE(index.value()->Serialize(stream).has_value());
        auto reloaded = vsag::Factory::CreateIndex("ivf", build_param(false));
        REQUIRE(reloaded.has_value());
        REQUIRE(reloaded.value()->Deserialize(stream).has_value());
        auto reloaded_result = reloaded.value()->KnnSearch(query, topk, search_param);
        REQUIRE(reloaded_result.has_value());
        REQUIRE(ids_of(reloaded_result.value(), topk) == ids);
    }
}
