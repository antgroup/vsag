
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

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cstdint>
#include <future>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "algorithm/bruteforce/bruteforce.h"
#include "algorithm/inner_index_interface.h"
#include "data_type.h"
#include "datacell/flatten_datacell_parameter.h"
#include "framework/test_budget_context.h"
#include "framework/test_dataset.h"
#include "framework/test_dataset_pool.h"
#include "framework/test_logger.h"
#include "impl/allocator/default_allocator.h"
#include "index_common_param.h"
#include "test_index.h"
#include "typing.h"
#include "utils/half_input.h"
#include "vsag/constants.h"
#include "vsag/dataset.h"
#include "vsag/errors.h"
#include "vsag/index.h"
#include "vsag/vsag.h"

using namespace vsag;

struct WarpParam {
    std::string base_quantization_type = "fp32";
    std::string base_io_type = "memory_io";
};

namespace fixtures {
class WarpTestIndex : public fixtures::TestIndex {
public:
    static std::string
    GenerateWarpBuildParametersString(const std::string& metric_type,
                                      int64_t dim,
                                      const WarpParam& param);

    static std::string
    GenerateWarpSearchParametersString();

    static TestDatasetPool pool;

    static std::vector<int>
    GetDims();

    constexpr static uint64_t base_count = 1000;

    constexpr static const char* search_param_tmp = R"(
        {{
            "warp": {{
            }}
        }})";
};

TestDatasetPool WarpTestIndex::pool{};
std::vector<int>
WarpTestIndex::GetDims() {
    const auto identity = budget::CurrentCaseIdentity(__FILE__);
    auto policy = budget::CurrentPolicy();
    const auto seed = budget::CaseSeed(identity.name, policy.seed);
    const auto desired = fixtures::get_common_used_dims(1, static_cast<int>(seed % 1000)).front();
    std::vector<std::vector<budget::RunSpec>> candidates;
    for (const uint64_t limit : {8, 32, 64, 128, 256, 512, 1536}) {
        budget::Workload work;
        work.dim = std::min<uint64_t>(desired, limit);
        work.num = base_count;
        work.min_num = base_count;
        work.query_num = 100;
        work.metric = "ip";
        work.build_runs = 1;
        work.search_runs = identity.name.find("Mark Remove") != std::string::npos ? 5 : 6;
        work.search_candidates = base_count;
        work.oracle_runs = 1;
        work.serialize_runs = identity.name.find("Serialize") != std::string::npos ? 3 : 0;
        work.update_num = base_count;
        // The fixture creates up to five vectors per document and query: MaxSim can
        // require 25 dense distance evaluations. Keep this conservative multiplier.
        work.repetitions = 25;
        candidates.push_back({{"multi/ip/fp32", work}});
    }
    const auto plan = budget::PlanCase(identity, policy, candidates);
    plan.Log(std::cout);
    return {static_cast<int>(plan.Runs().front().workload.dim)};
}

std::string
WarpTestIndex::GenerateWarpBuildParametersString(const std::string& metric_type,
                                                 int64_t dim,
                                                 const WarpParam& param) {
    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "{}",
            "base_io_type": "{}"
        }}
    }}
    )";
    auto build_parameters_str = fmt::format(
        parameter_temp, metric_type, dim, param.base_quantization_type, param.base_io_type);
    return build_parameters_str;
}

std::string
WarpTestIndex::GenerateWarpSearchParametersString() {
    return fmt::format(search_param_tmp);
}

}  // namespace fixtures

TEST_CASE("WARP analysis preserves its public index type", "[ft][warp][analysis]") {
    WarpParam warp_param;
    auto index = Factory::CreateIndex(
        INDEX_WARP,
        fixtures::WarpTestIndex::GenerateWarpBuildParametersString("ip", 8, warp_param));
    REQUIRE(index.has_value());
    const auto stats = JsonType::Parse(index.value()->GetStats());
    REQUIRE(stats["_analysis"]["index_type"].GetString() == INDEX_WARP);
    REQUIRE(stats["_analysis"]["analysis_type"].GetString() == "stats");
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::WarpTestIndex, "Warp Add Test", "[ft][warp]") {
    const std::string metric_type = "ip";
    const std::string base_quantization_str = "fp32";
    WarpParam warp_param;
    warp_param.base_quantization_type = base_quantization_str;
    const std::string name = "warp";
    auto search_param = GenerateWarpSearchParametersString();
    for (auto dim : GetDims()) {
        INFO(fmt::format("metric_type={}, dim={}", metric_type, dim));
        auto param = GenerateWarpBuildParametersString(metric_type, dim, warp_param);
        auto index = TestFactory(name, param, true);
        REQUIRE(index->GetIndexType() == vsag::IndexType::WARP);
        auto dataset =
            pool.GetDatasetAndCreate(dim, base_count, metric_type, false, 0.8, 0, 16, "multi");
        TestAddIndex(index, dataset, true);
        TestKnnSearch(index, dataset, search_param, 0.99, true);
        TestRangeSearch(index, dataset, search_param, 0.99, 10, true);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::WarpTestIndex,
                             "Warp Serialize File",
                             "[ft][warp][serialization]") {
    auto origin_size = vsag::Options::Instance().block_size_limit();
    constexpr auto size = 1024 * 1024 * 2;
    const std::string metric_type = "ip";
    const std::string base_quantization_str = "fp32";
    WarpParam warp_param;
    warp_param.base_quantization_type = base_quantization_str;
    const std::string name = "warp";
    auto search_param = GenerateWarpSearchParametersString();
    for (auto dim : GetDims()) {
        INFO(fmt::format("metric_type={}, dim={}", metric_type, dim));
        vsag::Options::Instance().set_block_size_limit(size);
        auto param = GenerateWarpBuildParametersString(metric_type, dim, warp_param);
        auto index = TestFactory(name, param, true);
        {
            INFO("serialize empty index");
            auto index2 = TestFactory(name, param, true);
            auto serialize_binary = index->Serialize();
            REQUIRE(serialize_binary.has_value());
            auto deserialize_index = index2->Deserialize(serialize_binary.value());
            REQUIRE(deserialize_index.has_value());
        }
        auto dataset =
            pool.GetDatasetAndCreate(dim, base_count, metric_type, false, 0.8, 0, 16, "multi");
        TestBuildIndex(index, dataset, true);
        {
            INFO("serialize/deserialize by binary");
            auto index2 = TestFactory(name, param, true);
            TestSerializeBinarySet(index, index2, dataset, search_param, true);
        }
        {
            INFO("serialize/deserialize by readerset");
            auto index2 = TestFactory(name, param, true);
            TestSerializeReaderSet(index, index2, dataset, search_param, name, true);
        }
        {
            INFO("serialize/deserialize by file");
            auto index2 = TestFactory(name, param, true);
            TestSerializeFile(index, index2, dataset, search_param, true);
        }
    }
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::WarpTestIndex, "Warp IP Multiple Dims", "[ft][warp]") {
    WarpParam warp_param;
    warp_param.base_quantization_type = "fp32";
    const std::string name = "warp";
    auto search_param = GenerateWarpSearchParametersString();
    for (auto dim : {16, 128, 256}) {
        auto param = GenerateWarpBuildParametersString("ip", dim, warp_param);
        auto index = TestFactory(name, param, true);
        auto dataset = pool.GetDatasetAndCreate(dim, base_count, "ip", false, 0.8, 0, 16, "multi");
        TestBuildIndex(index, dataset, true);
        TestKnnSearch(index, dataset, search_param, 0.99, true);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::WarpTestIndex, "Warp Mark Remove", "[ft][remove][warp]") {
    const std::string metric_type = "ip";
    const std::string base_quantization_str = "fp32";
    WarpParam warp_param;
    warp_param.base_quantization_type = base_quantization_str;
    const std::string name = "warp";
    auto search_param = GenerateWarpSearchParametersString();
    for (auto dim : GetDims()) {
        INFO(fmt::format("metric_type={}, dim={}", metric_type, dim));
        auto param = GenerateWarpBuildParametersString(metric_type, dim, warp_param);
        auto index = TestFactory(name, param, true);
        auto dataset =
            pool.GetDatasetAndCreate(dim, base_count, metric_type, false, 0.8, 0, 16, "multi");
        TestBuildIndex(index, dataset, true);

        auto base_num = dataset->base_->GetNumElements();
        const auto* ids = dataset->base_->GetIds();
        REQUIRE(index->GetNumElements() == base_num);
        REQUIRE(index->GetNumberRemoved() == 0);

        // FORCE_REMOVE is not supported by WARP
        auto force_result = index->Remove(ids[0], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE_FALSE(force_result.has_value());

        // mark remove half of the base data
        int64_t remove_count = base_num / 2;
        std::vector<int64_t> remove_ids(ids, ids + remove_count);
        auto remove_result = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() == remove_count);
        REQUIRE(index->GetNumElements() == base_num - remove_count);
        REQUIRE(index->GetNumberRemoved() == remove_count);

        // removing the same ids again should remove nothing
        auto duplicate_remove = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
        REQUIRE(duplicate_remove.has_value());
        REQUIRE(duplicate_remove.value() == 0);

        // removing an id that is not present is a no-op
        std::vector<int64_t> absent_ids = {base_num + 10000};
        auto absent_remove = index->Remove(absent_ids, vsag::RemoveMode::MARK_REMOVE);
        REQUIRE(absent_remove.has_value());
        REQUIRE(absent_remove.value() == 0);
        REQUIRE(index->GetNumElements() == base_num - remove_count);
        REQUIRE(index->GetNumberRemoved() == remove_count);

        // removed ids must not appear in search results
        for (int64_t i = 0; i < remove_count; ++i) {
            auto query = fixtures::get_one_query(dataset->base_, static_cast<int>(i));
            auto search_result = index->KnnSearch(query, 10, search_param);
            REQUIRE(search_result.has_value());
            for (int64_t j = 0; j < search_result.value()->GetDim(); ++j) {
                REQUIRE(search_result.value()->GetIds()[j] != ids[i]);
            }
        }
    }
}

TEST_CASE("WARP native distance contract", "[warp][distance_contract]") {
    float values[] = {2.0F, 0.0F, 0.0F, 1.0F};
    MultiVector mv{2, values};
    int64_t label = 42;
    auto data = Dataset::Make()
                    ->NumElements(1)
                    ->Dim(2)
                    ->Ids(&label)
                    ->MultiVectors(&mv)
                    ->MultiVectorDim(2)
                    ->Owner(false);
    auto created = Factory::CreateIndex(
        "warp", fixtures::WarpTestIndex::GenerateWarpBuildParametersString("ip", 2, WarpParam{}));
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(data).has_value());
    REQUIRE(index->CheckFeature(IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID));
    REQUIRE(index->CheckFeature(IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID));
    auto searched = index->KnnSearch(data, 1, "{}", FilterPtr{});
    REQUIRE(searched.has_value());
    auto distance = index->CalcDistanceById(data, label);
    REQUIRE(distance.has_value());
    REQUIRE(distance.value() == searched.value()->GetDistances()[0]);
    MultiVector rows[] = {mv, mv};
    data->NumElements(2)->MultiVectors(rows);
    int64_t candidates[] = {-99, label, label, -99};
    auto result = index->CalcDistancesById(data, candidates, 2, true, 1);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetNumElements() == 2);
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == label);
    REQUIRE(result.value()->GetIds()[1] == label);
    REQUIRE(result.value()->GetDistances()[0] == distance.value());
    REQUIRE(result.value()->GetDistances()[1] == distance.value());
    REQUIRE_FALSE(index->CalcDistanceById(values, label).has_value());
}

TEST_CASE("WARP FP16 input matches the corresponding expanded FP32 input", "[ft][warp][fp16]") {
    const auto storage = GENERATE("fp32", "fp16", "bf16", "sq8_uniform", "int8");
    const auto metric = GENERATE("ip", "l2");
    CAPTURE(storage, metric);
    constexpr uint64_t dim = 37;
    constexpr uint64_t count = 21;
    constexpr uint64_t train_count = count - 1;
    const auto make_index = [&](const char* dtype) {
        auto param = fixtures::WarpTestIndex::GenerateWarpBuildParametersString(
            metric, dim, WarpParam{storage});
        param.replace(param.find("float32"), 7, dtype);
        auto index = Factory::CreateIndex(INDEX_WARP, param);
        REQUIRE(index.has_value());
        return index.value();
    };
    std::vector<int64_t> labels(count);
    std::vector<std::vector<uint16_t>> half(count);
    std::vector<std::vector<float>> expanded(count);
    std::vector<MultiVector16> half_rows(count);
    std::vector<MultiVector> float_rows(count);
    for (uint64_t i = 0; i < count; ++i) {
        labels[i] = 101 + i;
        const uint32_t tokens = 1 + i % 4;
        half[i].resize(tokens * dim);
        expanded[i].resize(tokens * dim);
        for (uint64_t j = 0; j < half[i].size(); ++j) {
            const auto bits = static_cast<uint16_t>(0x2400 + (173 * i + 521 * j + i * j) % 0x1200);
            half[i][j] = bits | ((i + j) % 2 ? 0x8000U : 0);
            expanded[i][j] = half_input::FP16ToFloat(half[i][j]);
        }
        half_rows[i] = {tokens, half[i].data()};
        float_rows[i] = {tokens, expanded[i].data()};
    }
    auto rows = [&](bool use_half, uint64_t first, uint64_t len, uint64_t dimension = 37) {
        auto data = Dataset::Make()
                        ->NumElements(len)
                        ->Ids(labels.data() + first)
                        ->MultiVectorDim(dimension)
                        ->Owner(false);
        return use_half ? data->Float16MultiVectors(half_rows.data() + first)
                        : data->MultiVectors(float_rows.data() + first);
    };
    auto fp32 = make_index("float32");
    auto fp16 = make_index("float16");
    const auto builds = GENERATE(true, false);
    if (builds) {
        REQUIRE(fp32->Build(rows(false, 0, train_count)).value().empty());
        REQUIRE(fp16->Build(rows(true, 0, train_count)).value().empty());
    } else {
        REQUIRE(fp32->Add(rows(false, 0, train_count)).value().empty());
        REQUIRE(fp16->Add(rows(true, 0, train_count)).value().empty());
    }
    auto old_binary = fp32->Serialize();
    REQUIRE(old_binary.has_value());
    auto restored = make_index("float16");
    REQUIRE(restored->Deserialize(old_binary.value()).has_value());
    REQUIRE(fp32->Add(rows(false, train_count, 1)).value().empty());
    REQUIRE(fp16->Add(rows(true, train_count, 1)).value().empty());
    REQUIRE(restored->Add(rows(true, train_count, 1)).value().empty());
    REQUIRE(fp16->Add(rows(true, train_count, 1)).value() == std::vector<int64_t>{labels.back()});
    auto new_binary = fp16->Serialize();
    REQUIRE(new_binary.has_value());
    auto roundtrip = make_index("float16");
    REQUIRE(roundtrip->Deserialize(new_binary.value()).has_value());

    const auto search = fixtures::WarpTestIndex::GenerateWarpSearchParametersString();
    const auto compare = [](const DatasetPtr& left, const DatasetPtr& right) {
        REQUIRE(left->GetDim() == right->GetDim());
        for (int64_t i = 0; i < left->GetDim(); ++i) {
            REQUIRE(left->GetIds()[i] == right->GetIds()[i]);
            REQUIRE(left->GetDistances()[i] == right->GetDistances()[i]);
        }
    };
    for (const auto& candidate : {fp16, restored, roundtrip}) {
        auto ref = rows(false, 3, 1);
        auto query = rows(true, 3, 1);
        compare(fp32->KnnSearch(ref, 6, search).value(),
                candidate->KnnSearch(query, 6, search).value());
        compare(fp32->RangeSearch(ref, 4.0F, search, FilterPtr{}, 8).value(),
                candidate->RangeSearch(query, 4.0F, search, FilterPtr{}, 8).value());
        REQUIRE(fp32->CalcDistanceById(ref, labels.back()).value() ==
                candidate->CalcDistanceById(query, labels.back()).value());
        auto ref_batch = fp32->CalcDistancesById(rows(false, 0, 2), labels.data(), 3, false);
        auto batch = candidate->CalcDistancesById(rows(true, 0, 2), labels.data(), 3, false);
        REQUIRE(ref_batch.has_value());
        REQUIRE(batch.has_value());
        for (uint64_t i = 0; i < 6; ++i) {
            REQUIRE(batch.value()->GetDistances()[i] == ref_batch.value()->GetDistances()[i]);
        }
    }
    REQUIRE_FALSE(fp16->KnnSearch(rows(false, 3, 1), 3, search).has_value());
    REQUIRE_FALSE(fp16->KnnSearch(rows(true, 3, 1, dim + 1), 3, search).has_value());
    REQUIRE_FALSE(fp16->KnnSearch(rows(true, 3, 2), 3, search).has_value());
    REQUIRE_FALSE(fp16->Add(rows(false, 0, 1)).has_value());
    MultiVector16 bad{0, half[0].data()};
    int64_t unused_label = 999;
    auto bad_input = Dataset::Make()
                         ->NumElements(1)
                         ->Ids(&unused_label)
                         ->MultiVectorDim(dim)
                         ->Owner(false)
                         ->Float16MultiVectors(&bad);
    REQUIRE_FALSE(fp16->Add(bad_input).has_value());
    REQUIRE(fp16->GetNumElements() == count);
}

namespace {

class WarpFailureTestPool final : public ThreadPool {
public:
    explicit WarpFailureTestPool(bool reject_submission) : reject_submission_(reject_submission) {
    }

    std::future<void>
    Enqueue(std::function<void()> task) override {
        if (submissions_++ == 0) {
            first_ = std::move(task);
            return {};
        }
        if (reject_submission_) {
            worker_ = std::async(std::launch::async, [first = std::move(first_)] {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                first();
            });
            throw std::runtime_error("injected WARP enqueue failure");
        }
        first_();
        worker_ = std::async(std::launch::async, [task = std::move(task)] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            task();
        });
        return {};
    }

    void
    WaitUntilEmpty() override {
        if (worker_.valid()) {
            worker_.wait();
        }
    }

    void
    SetQueueSizeLimit(uint64_t) override {
    }

    void
    SetPoolSize(uint64_t) override {
    }

private:
    bool reject_submission_;
    uint64_t submissions_{0};
    std::function<void()> first_;
    std::future<void> worker_;
};

}  // namespace

TEST_CASE("WARP Add drains accepted tasks on failure", "[ft][warp][fp16]") {
    const bool reject_submission = GENERATE(true, false);
    auto pool = std::make_shared<WarpFailureTestPool>(reject_submission);
    Resource resource(Engine::CreateDefaultAllocator(), pool);
    Engine engine(&resource);
    auto params = fixtures::WarpTestIndex::GenerateWarpBuildParametersString("l2", 2, WarpParam{});
    if (reject_submission) {
        params.replace(params.find("float32"), 7, "float16");
    }
    auto created = engine.CreateIndex(INDEX_WARP, params);
    REQUIRE(created.has_value());
    const auto& index = created.value();
    int64_t labels[] = {11, 12};
    auto data = Dataset::Make()->NumElements(2)->Ids(labels)->MultiVectorDim(2)->Owner(false);
    float values[] = {0.5F, 1.0F};
    uint16_t half[] = {0x3800, 0x3c00};
    MultiVector fp32_rows[] = {{0, nullptr}, {1, values}};
    MultiVector16 fp16_rows[] = {{1, half}, {1, half}};
    if (reject_submission) {
        data->Float16MultiVectors(fp16_rows);
    } else {
        data->MultiVectors(fp32_rows);
    }
    const auto added = index->Add(data);
    const auto valid_row = reject_submission ? 0 : 1;
    auto query = Dataset::Make()->NumElements(1)->MultiVectorDim(2)->Owner(false);
    if (reject_submission) {
        query->Float16MultiVectors(fp16_rows + valid_row);
    } else {
        query->MultiVectors(fp32_rows + valid_row);
    }
    const auto distance = index->CalcDistanceById(query, labels[valid_row]);
    pool->WaitUntilEmpty();
    REQUIRE_FALSE(added.has_value());
    REQUIRE(distance.has_value());
    REQUIRE(distance.value() == 0.0F);
}

TEST_CASE("WARP FP32 Add skips existing labels with empty documents", "[ft][warp]") {
    auto params = fixtures::WarpTestIndex::GenerateWarpBuildParametersString("l2", 2, WarpParam{});
    auto created = Factory::CreateIndex(INDEX_WARP, params);
    REQUIRE(created.has_value());
    int64_t label = 11;
    float values[] = {0.5F, 1.0F};
    MultiVector row{1, values};
    auto data =
        Dataset::Make()->NumElements(1)->Ids(&label)->MultiVectorDim(2)->Owner(false)->MultiVectors(
            &row);
    REQUIRE(created.value()->Build(data).has_value());
    row = {0, nullptr};
    const auto added = created.value()->Add(data);
    REQUIRE(added.has_value());
    REQUIRE(added.value() == std::vector<int64_t>{label});
}
