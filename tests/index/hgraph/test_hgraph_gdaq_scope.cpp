// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "datacell/flatten_datacell_parameter.h"
#include "datacell/flatten_interface.h"
#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "quantization/gdaq/projection.h"
#include "quantization/gdaq/query_projection.h"
#include "vsag/load_parameters.h"
#include "vsag/vsag.h"

TEST_CASE("GDAQ rejects non-HGraph and secondary code stores", "[ft][hgraph][gdaq]") {
    SECTION("brute force must reject GDAQ before training on unchecked input") {
        auto result = vsag::Factory::CreateIndex("brute_force", R"({
            "dtype":"float32", "metric_type":"l2", "dim":64,
            "index_param":{"base_quantization_type":"gdaq"}})");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
    SECTION("GDAQ cannot be a precise store for a force-removable HGraph") {
        auto result = vsag::Factory::CreateIndex("hgraph", R"({
            "dtype":"float32", "metric_type":"l2", "dim":64,
            "index_param":{"max_degree":16,"ef_construction":64,"use_reorder":true,
                           "base_quantization_type":"fp32","precise_quantization_type":"gdaq",
                           "support_force_remove":true}})");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("Tune cannot add GDAQ to a force-removable graph", "[ft][hgraph][gdaq]") {
    auto result = vsag::Factory::CreateIndex("hgraph", R"({
        "dtype":"float32", "metric_type":"l2", "dim":64,
        "index_param":{"max_degree":16,"ef_construction":64,"base_quantization_type":"fp32",
                       "support_force_remove":true,"build_thread_count":1}})");
    REQUIRE(result.has_value());
    auto index = result.value();
    std::vector<int64_t> ids(32);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> data(ids.size() * 64, 0.0F);
    for (uint64_t i = 0; i < ids.size(); ++i) {
        data[i * 64 + i] = 1.0F;
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(ids.size())
                    ->Dim(64)
                    ->Ids(ids.data())
                    ->Float32Vectors(data.data())
                    ->Owner(false);
    auto built = index->Build(base);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    // The target omits support_force_remove, but the live index still supports it.
    auto tuned = index->Tune(R"({"index_param":{"max_degree":16,"ef_construction":64,
                                               "base_quantization_type":"gdaq"}})");
    REQUIRE_FALSE(tuned.has_value());
    REQUIRE(tuned.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    auto removed = index->Remove(ids.front(), vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(removed.has_value());
    REQUIRE(removed.value() == 1);
    REQUIRE(index->GetNumElements() == 31);
}

#if HAVE_LIBAIO
TEST_CASE("GDAQ releases only its own async supplement reservation", "[ft][hgraph][gdaq]") {
    namespace fs = std::filesystem;
    const auto path =
        (fs::temp_directory_path() /
         ("gdaq-owned-" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    auto create = [&](const std::string& destination) {
        return vsag::Factory::CreateIndex(
            "hgraph",
            R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{)"
            R"("max_degree":16,"ef_construction":64,"base_quantization_type":"gdaq",)"
            R"("base_supplement_io_type":"async_io","base_supplement_file_path":")" +
                destination + "\"}}");
    };
    SECTION("replacing a live path does not transfer ownership") {
        {
            auto src = create(path);
            REQUIRE(src.has_value());
            REQUIRE(fs::remove(path));
            std::ofstream replacement(path);
            REQUIRE(replacement.good());
            replacement << "sentinel";
        }
        REQUIRE(fs::file_size(path) == 8);
        REQUIRE_FALSE(create(path).has_value());
        REQUIRE(fs::file_size(path) == 8);
        REQUIRE(fs::remove(path));
    }
    SECTION("failed streaming loads can retry with the same destination") {
        auto src = create(path);
        REQUIRE(src.has_value());
        std::vector<float> data(64 * 32, 0.0F);
        std::vector<int64_t> ids(32);
        std::iota(ids.begin(), ids.end(), 0);
        for (uint64_t i = 0; i < ids.size(); ++i) data[65 * i] = 1;
        auto base = vsag::Dataset::Make()
                        ->NumElements(ids.size())
                        ->Dim(64)
                        ->Ids(ids.data())
                        ->Float32Vectors(data.data())
                        ->Owner(false);
        REQUIRE(src.value()->Build(base).has_value());
        std::stringstream snapshot;
        REQUIRE(src.value()->SerializeStreaming(snapshot).has_value());
        const auto bytes = snapshot.str();
        REQUIRE(bytes.size() > 1);
        vsag::LoadParameters params;
        const auto destination = path + "-copy";
        params.Set("base_supplement_file_path", destination);
        std::istringstream truncated(bytes.substr(0, bytes.size() / 2));
        REQUIRE_FALSE(vsag::Index::Load(truncated, params).has_value());
        REQUIRE_FALSE(fs::exists(destination));
        {
            std::istringstream complete(bytes);
            auto copy = vsag::Index::Load(complete, params);
            REQUIRE(copy.has_value());
            REQUIRE(fs::exists(destination));
        }
        REQUIRE_FALSE(fs::exists(destination));
    }
}
#endif

TEST_CASE("HGraph GDAQ validates batch build inputs before publishing codes",
          "[ft][hgraph][gdaq]") {
    constexpr int64_t dim = 64;
    constexpr int64_t count = 256;
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::vector<float> vectors(count * dim);
    for (auto& x : vectors) {
        x = normal(rng);
    }
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 1000);
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    SECTION("an imported valid cache cannot bypass GDAQ training") {
        std::vector<std::string> sources;
        for (auto id : ids) {
            sources.emplace_back("sid_" + std::to_string(id));
        }
        base->SourceID(sources.data());
        auto source = vsag::Factory::CreateIndex("hgraph", R"({
            "dtype":"float32","metric_type":"l2","dim":64,"index_param":{
            "max_degree":16,"ef_construction":64,"build_thread_count":1,
            "base_quantization_type":"fp32"}})");
        REQUIRE(source.has_value());
        const auto built = source.value()->Build(base);
        REQUIRE(built.has_value());
        REQUIRE(built.value().empty());
        std::stringstream cache;
        REQUIRE(source.value()->ExportCache(cache).has_value());
        REQUIRE(cache.tellp() > 0);
        auto target = vsag::Factory::CreateIndex("hgraph", R"({
            "dtype":"float32","metric_type":"l2","dim":64,"index_param":{
            "max_degree":16,"ef_construction":64,"build_thread_count":1,
            "base_quantization_type":"gdaq"}})");
        REQUIRE(target.has_value());
        REQUIRE(target.value()->ImportCache(cache).has_value());
        const auto rejected = target.value()->Build(base);
        REQUIRE_FALSE(rejected.has_value());
        REQUIRE(rejected.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(target.value()->GetNumElements() == 0);
    }
    SECTION("ODescent retains the first row and correctly maps rows after a duplicate ID") {
        ids[5] = ids[2];
        auto target = vsag::Factory::CreateIndex("hgraph", R"({
            "dtype":"float32","metric_type":"l2","dim":64,"index_param":{
            "max_degree":16,"ef_construction":64,"build_thread_count":1,
            "base_quantization_type":"gdaq","graph_type":"odescent","store_raw_vector":false}})");
        REQUIRE(target.has_value());
        const auto built = target.value()->Build(base);
        REQUIRE(built.has_value());
        REQUIRE(built.value().size() == 1);
        REQUIRE(built.value().front() == ids[2]);
        REQUIRE(target.value()->GetNumElements() == count - 1);
        for (int row : {2, 6, 255}) {
            CAPTURE(row);
            auto query = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(dim)
                             ->Float32Vectors(vectors.data() + row * dim)
                             ->Owner(false);
            auto hit = target.value()->KnnSearch(query, 1, R"({"hgraph":{"ef_search":256}})");
            REQUIRE(hit.has_value());
            REQUIRE(hit.value()->GetDim() == 1);
            REQUIRE(hit.value()->GetIds()[0] == ids[row]);
            REQUIRE(hit.value()->GetDistances()[0] < 1.0F);
        }
    }
}

TEST_CASE("GDAQ D2 final scores include the supplement", "[ft][hgraph][gdaq]") {
    constexpr int64_t dim = 128;
    constexpr int64_t count = 256;
    constexpr int64_t k = 16;
    std::mt19937 rng(41);
    std::normal_distribution<float> normal;
    std::vector<float> vectors(count * dim);
    for (auto& x : vectors) {
        x = normal(rng);
    }
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 1000);
    auto data = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    auto created = vsag::Factory::CreateIndex("hgraph", R"({
        "dtype":"float32","metric_type":"l2","dim":128,"index_param":{
        "graph_type":"pipnn","graph_storage_type":"flat","use_d2graph":true,
        "max_degree":16,"ef_construction":128,"build_thread_count":1,
        "base_quantization_type":"gdaq","store_raw_vector":false}})");
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(data).has_value());
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto result = index->KnnSearch(query, k, R"({"hgraph":{"ef_search":128,"d2_rerank":64}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == k);
    for (int64_t i = 0; i < k; ++i) {
        auto precise = index->CalcDistanceById(query, result.value()->GetIds()[i], true);
        REQUIRE(precise.has_value());
        REQUIRE(result.value()->GetDistances()[i] == precise.value());
    }
}

TEST_CASE("GDAQ distance by ID honors precise and prefix requests", "[ft][hgraph][gdaq]") {
    constexpr int64_t dim = 64;
    constexpr int64_t count = 256;
    constexpr int64_t k = 16;
    std::mt19937 rng(41);
    std::normal_distribution<float> normal;
    std::vector<float> vectors(count * dim);
    for (auto& x : vectors) {
        x = normal(rng);
    }
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 1000);
    auto data = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    auto created = vsag::Factory::CreateIndex("hgraph", R"({
        "dtype":"float32","metric_type":"l2","dim":64,"index_param":{
        "max_degree":16,"ef_construction":64,"build_thread_count":1,
        "base_quantization_type":"gdaq","store_raw_vector":false}})");
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(data).has_value());
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto full =
        index->KnnSearch(query, k, R"({"hgraph":{"ef_search":128,"rabitq_one_bit_search":false}})");
    auto coarse =
        index->KnnSearch(query, k, R"({"hgraph":{"ef_search":128,"enable_reorder":false}})");
    REQUIRE(full.has_value());
    REQUIRE(coarse.has_value());
    REQUIRE(full.value()->GetDim() == k);
    REQUIRE(coarse.value()->GetDim() == k);
    REQUIRE(full.value()->GetIds()[0] == ids.front());
    REQUIRE(coarse.value()->GetIds()[0] == ids.front());
    REQUIRE(full.value()->GetDistances()[0] < coarse.value()->GetDistances()[0]);
    const auto precise = index->CalcDistanceById(query, ids.front());
    const auto prefix = index->CalcDistanceById(query, ids.front(), false);
    REQUIRE(precise.has_value());
    REQUIRE(prefix.has_value());
    REQUIRE(precise.value() == full.value()->GetDistances()[0]);
    REQUIRE(prefix.value() == coarse.value()->GetDistances()[0]);
    const auto batch = index->CalcDistancesById(vectors.data(), full.value()->GetIds(), k);
    const auto coarse_batch =
        index->CalcDistancesById(vectors.data(), coarse.value()->GetIds(), k, false);
    REQUIRE(batch.has_value());
    REQUIRE(coarse_batch.has_value());
    std::vector<int64_t> reversed(full.value()->GetIds(), full.value()->GetIds() + k);
    std::reverse(reversed.begin(), reversed.end());
    const auto sorted = index->CalcDistancesById(query, reversed.data(), k, true, 5);
    REQUIRE(sorted.has_value());
    REQUIRE(sorted.value()->GetDim() == 5);
    for (int64_t i = 0; i < k; ++i) {
        REQUIRE(batch.value()->GetDistances()[i] == full.value()->GetDistances()[i]);
        REQUIRE(coarse_batch.value()->GetDistances()[i] == coarse.value()->GetDistances()[i]);
        if (i < 5) {
            REQUIRE(sorted.value()->GetIds()[i] == full.value()->GetIds()[i]);
            REQUIRE(sorted.value()->GetDistances()[i] == full.value()->GetDistances()[i]);
        }
    }
}

TEST_CASE("GDAQ concurrent implicit appends publish distinct complete batches",
          "[ft][hgraph][gdaq]") {
    constexpr uint32_t dim = 64;
    constexpr uint32_t workers = 4;
    constexpr uint32_t batch = 128;
    constexpr uint32_t count = batch * workers;
    vsag::IndexCommonParam common;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = dim;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto param = vsag::FlattenDataCellParameter::CreateDefault("gdaq", "block_memory_io");
    auto cell = vsag::FlattenInterface::MakeHGraphBase(param, common);
    std::vector<float> data(count * dim);
    std::mt19937 rng(41);
    std::normal_distribution<float> normal;
    for (auto& value : data) {
        value = normal(rng);
    }
    cell->Train(data.data(), count);
    cell->Resize(count);
    std::promise<void> start;
    auto ready = start.get_future().share();
    std::vector<std::future<void>> writers;
    for (uint32_t i = 0; i < workers; ++i) {
        writers.emplace_back(std::async(std::launch::async, [&, ready, i]() {
            ready.wait();
            cell->BatchInsertVector(data.data() + i * batch * dim, batch);
        }));
    }
    start.set_value();
    for (auto& writer : writers) {
        writer.get();
    }
    REQUIRE(cell->TotalCount() == count);
    // Thread order is arbitrary; match each first row and verify the last row
    // of its batch in the same slot using both code streams.
    std::vector<vsag::InnerIdType> slots(workers);
    std::vector<float> distances(workers);
    std::vector<bool> occupied(workers, false);
    for (uint32_t i = 0; i < workers; ++i) {
        for (uint32_t j = 0; j < workers; ++j) {
            slots[j] = j * batch;
        }
        const auto* first = data.data() + i * batch * dim;
        cell->QueryWithDistanceHint(distances.data(),
                                    nullptr,
                                    cell->FactoryComputer(first),
                                    slots.data(),
                                    workers,
                                    nullptr);
        const auto best = std::min_element(distances.begin(), distances.end());
        REQUIRE(*best < 1.0F);
        const auto position = std::distance(distances.begin(), best);
        REQUIRE_FALSE(occupied[position]);
        occupied[position] = true;
        const vsag::InnerIdType last = slots[position] + batch - 1;
        cell->QueryWithDistanceHint(distances.data(),
                                    nullptr,
                                    cell->FactoryComputer(first + (batch - 1) * dim),
                                    &last,
                                    1,
                                    nullptr);
        REQUIRE(distances.front() < 1.0F);
    }
}

TEST_CASE("GDAQ packed query projection stays close to the FP32 basis", "[ft][hgraph][gdaq]") {
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    vsag::gdaq::QueryProjection projection;
    for (uint32_t dim : {64U, 256U, 32U}) {
        CAPTURE(dim);
        vsag::gdaq::Projection reference;
        reference.rotation.resize(dim * dim);
        reference.mean.resize(dim);
        // An orthonormal DCT basis includes non-exact half-precision coefficients.
        for (uint32_t i = 0; i < dim; ++i) {
            reference.mean[i] = normal(rng);
            for (uint32_t j = 0; j < dim; ++j) {
                reference.rotation[i * dim + j] =
                    static_cast<float>(std::sqrt((i == 0 ? 1.0 : 2.0) / dim) *
                                       std::cos(std::acos(-1.0) * (j + 0.5) * i / dim));
            }
        }
        projection.Prepare(reference.rotation.data(), dim);
        std::vector<float> query(dim), exact(dim), packed(dim);
        for (int trial = 0; trial < 8; ++trial) {
            for (auto& value : query) {
                value = normal(rng);
            }
            reference.Project(query.data(), 1, exact.data(), false);
            const bool accelerated =
                projection.Project(query.data(), reference.mean, packed.data());
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
            const bool expected =
                __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
            REQUIRE(accelerated == expected);
#else
            REQUIRE_FALSE(accelerated);
#endif
            if (!accelerated) {
                break;
            }
            double error = 0.0;
            double energy = 0.0;
            for (uint32_t j = 0; j < dim; ++j) {
                const double delta = packed[j] - exact[j];
                error += delta * delta;
                energy += exact[j] * exact[j];
            }
            REQUIRE(std::sqrt(error / energy) < 0.001);
        }
    }
}
