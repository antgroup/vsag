// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <future>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

#include "vsag/vsag.h"

namespace {
std::string
GDAQParameters(const std::string& extra = "", int dim = 64, const std::string& metric = "l2") {
    return R"({"dtype":"float32","metric_type":")" + metric + R"(","dim":)" + std::to_string(dim) +
           R"(,"index_param":{"max_degree":16,"ef_construction":64,"build_thread_count":1,)"
           R"("base_quantization_type":"gdaq_j")" +
           extra + "}}";
}
}  // namespace

TEST_CASE("HGraph GDAQ-J rejects incompatible configurations", "[ft][hgraph][gdaq]") {
    for (const auto& config : {GDAQParameters(R"(,"use_reorder":false)"),
                               GDAQParameters(R"(,"precise_quantization_type":"fp32")"),
                               GDAQParameters("", 17),
                               GDAQParameters("", 64, "ip")}) {
        INFO(config);
        const auto result = vsag::Factory::CreateIndex("hgraph", config);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("HGraph GDAQ-J supplementary distances survive reload", "[ft][hgraph][gdaq]") {
    constexpr int64_t dim = 64;
    constexpr int64_t count = 1024;
    constexpr int64_t k = 10;
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 rng(41);
    std::normal_distribution<float> normal;
    for (auto& value : vectors) {
        value = normal(rng);
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    const auto create = []() {
        auto index = vsag::Factory::CreateIndex("hgraph", GDAQParameters());
        REQUIRE(index.has_value());
        return index.value();
    };
    auto index = create();
    const auto built = index->Build(base);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    auto restored = create();
    std::stringstream stream;
    SECTION("stream") {
        REQUIRE(index->Serialize(stream).has_value());
        REQUIRE(restored->Deserialize(stream).has_value());
    }
    SECTION("binary set") {
        auto bytes = index->Serialize();
        REQUIRE(bytes.has_value());
        REQUIRE(restored->Deserialize(bytes.value()).has_value());
    }
    for (int64_t i = 0; i < 16; ++i) {
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(vectors.data() + dim * i)
                         ->Owner(false);
        float coarse = 0;
        for (const auto* params : {R"({"hgraph":{"ef_search":100,"enable_reorder":false}})",
                                   R"({"hgraph":{"ef_search":100}})"}) {
            auto before = index->KnnSearch(query, k, params);
            auto after = restored->KnnSearch(query, k, params);
            REQUIRE(before.has_value());
            REQUIRE(after.has_value());
            REQUIRE(before.value()->GetDim() == k);
            REQUIRE(after.value()->GetDim() == k);
            const auto* labels = before.value()->GetIds();
            const auto* distances = before.value()->GetDistances();
            REQUIRE(labels[0] == i);
            REQUIRE(std::memcmp(labels, after.value()->GetIds(), k * sizeof(int64_t)) == 0);
            REQUIRE(std::memcmp(distances, after.value()->GetDistances(), k * sizeof(float)) == 0);
            if (coarse == 0) {
                REQUIRE(distances[0] > 0);
                coarse = distances[0];
            } else {
                REQUIRE(distances[0] < coarse);
            }
        }
    }
    // Each worker owns its query and scratch buffers, sharing only the index.
    const auto search = [&](int64_t i) {
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(vectors.data() + dim * i)
                         ->Owner(false);
        auto result = restored->KnnSearch(query, k, R"({"hgraph":{"ef_search":100}})");
        std::vector<std::pair<int64_t, float>> hits;
        if (result.has_value() && result.value()->GetDim() == k) {
            for (int64_t j = 0; j < k; ++j) {
                hits.emplace_back(result.value()->GetIds()[j], result.value()->GetDistances()[j]);
            }
        }
        return hits;
    };
    std::vector<decltype(search(0))> reference;
    for (int64_t i = 0; i < 16; ++i) {
        reference.push_back(search(i));
        REQUIRE(reference.back().size() == k);
    }
    std::vector<std::future<bool>> workers;
    for (int worker = 0; worker < 4; ++worker) {
        workers.emplace_back(std::async(std::launch::async, [&, worker]() {
            for (int step = 0; step < 32; ++step) {
                const auto i = (step + worker) % 16;
                if (search(i) != reference[i]) {
                    return false;
                }
            }
            return true;
        }));
    }
    for (auto& worker : workers) {
        REQUIRE(worker.get());
    }
}
