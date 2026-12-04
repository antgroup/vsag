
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
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "build_and_search.h"
#include "framework/test_budget_context.h"
#include "functest.h"
#include "storage/serialization_tags.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "utils/search_threshold.h"
#include "vsag/constants.h"
#include "vsag/options.h"
#include "vsag/search_request.h"

namespace {

class TrackingAllocator : public vsag::Allocator {
public:
    std::string
    Name() override {
        return "TrackingAllocator";
    }

    void*
    Allocate(uint64_t size) override {
        std::scoped_lock lock(mutex_);
        if (size > allocation_limit_ - allocated_bytes_) {
            return nullptr;
        }
        auto* ptr = std::malloc(size);
        if (ptr != nullptr) {
            allocations_[ptr] = size;
            allocated_bytes_ += size;
            allocation_count_ += 1;
        }
        return ptr;
    }

    void
    Deallocate(void* ptr) override {
        if (ptr == nullptr) {
            return;
        }
        {
            std::scoped_lock lock(mutex_);
            auto it = allocations_.find(ptr);
            if (it == allocations_.end()) {
                std::abort();
            }
            allocated_bytes_ -= it->second;
            allocations_.erase(it);
        }
        std::free(ptr);
    }

    void*
    Reallocate(void* ptr, uint64_t size) override {
        if (ptr == nullptr) {
            return Allocate(size);
        }

        std::scoped_lock lock(mutex_);
        auto it = allocations_.find(ptr);
        if (it == allocations_.end()) {
            std::abort();
        }
        if (size > it->second && size - it->second > allocation_limit_ - allocated_bytes_) {
            return nullptr;
        }
        auto* new_ptr = std::realloc(ptr, size);
        if (new_ptr == nullptr) {
            return nullptr;
        }
        allocated_bytes_ -= it->second;
        allocations_.erase(it);
        allocations_[new_ptr] = size;
        allocated_bytes_ += size;
        return new_ptr;
    }

    uint64_t
    AllocatedBytes() const {
        std::scoped_lock lock(mutex_);
        return allocated_bytes_;
    }

    uint64_t
    AllocationCount() const {
        std::scoped_lock lock(mutex_);
        return allocation_count_;
    }

    void
    SetAllocationLimit(uint64_t limit) {
        std::scoped_lock lock(mutex_);
        allocation_limit_ = limit;
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<void*, uint64_t> allocations_;
    uint64_t allocated_bytes_{0};
    uint64_t allocation_count_{0};
    uint64_t allocation_limit_{std::numeric_limits<uint64_t>::max()};
};

class BlockSizeLimitGuard {
public:
    explicit BlockSizeLimitGuard(uint64_t block_size)
        : original_block_size_(vsag::Options::Instance().block_size_limit()) {
        vsag::Options::Instance().set_block_size_limit(block_size);
    }

    ~BlockSizeLimitGuard() {
        vsag::Options::Instance().set_block_size_limit(original_block_size_);
    }

private:
    uint64_t original_block_size_;
};

}  // namespace

namespace fixtures {

class RejectAllFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t id) const override {
        return false;
    }
};

class EvenIdFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t id) const override {
        return id % 2 == 0;
    }
};

static void
CheckSameRangeSearchResults(const vsag::DatasetPtr& lhs, const vsag::DatasetPtr& rhs) {
    REQUIRE(lhs->GetDim() == rhs->GetDim());
    for (int64_t i = 0; i < lhs->GetDim(); ++i) {
        REQUIRE(lhs->GetIds()[i] == rhs->GetIds()[i]);
        REQUIRE(lhs->GetDistances()[i] == rhs->GetDistances()[i]);
    }
}

class BruteForceTestResource {
public:
    std::vector<int> dims;
    std::vector<std::pair<std::string, float>> test_cases;
    std::vector<std::string> metric_types;
    std::vector<std::string> train_types;
    uint64_t base_count;
};
using BruteForceResourcePtr = std::shared_ptr<BruteForceTestResource>;

class BruteForceTestIndex : public fixtures::TestIndex {
public:
    static std::string
    GenerateBruteForceBuildParametersString(const std::string& metric_type,
                                            int64_t dim,
                                            const std::string& quantization_str = "sq8",
                                            bool use_attr_filter = false);

    static BruteForceResourcePtr
    GetResource(bool sample = true);

    static void
    TestGeneral(const IndexPtr& index,
                const TestDatasetPtr& dataset,
                const std::string& search_param,
                float recall);

    static TestDatasetPool pool;

    static fixtures::TempDir dir;

    static const std::string name;

    constexpr static uint64_t base_count = 1000;

    static const std::vector<std::pair<std::string, float>> all_test_cases;
};

TestDatasetPool BruteForceTestIndex::pool{};
fixtures::TempDir BruteForceTestIndex::dir{"BruteForce_test"};
const std::string BruteForceTestIndex::name = "brute_force";
const std::vector<std::pair<std::string, float>> BruteForceTestIndex::all_test_cases = {
    {"sq8", 0.90},
    {"fp32", 0.99},
    {"sq8_uniform", 0.90},
    {"bf16", 0.92},
    {"fp16", 0.92},
};

constexpr static const char* search_param_tmp = "";

TEST_CASE("BruteForce empty search exposes zero statistics", "[ut][bruteforce][statistics]") {
    constexpr const char* params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 4,
        "index_param": {"base_quantization_type": "fp32"}
    })";
    auto index = fixtures::TestIndex::TestFactory("brute_force", params, true);
    auto query = vsag::Dataset::Make();
    const float vector[] = {0.0F, 0.0F, 0.0F, 0.0F};
    query->NumElements(1)->Dim(4)->Float32Vectors(vector)->Owner(false);
    auto result = index->KnnSearch(query, 1, "");
    REQUIRE(result.has_value());
    auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(stats["distance_evaluations"].GetUint64() == 0);
    REQUIRE(stats["complete"].GetBool());

    const float vectors[] = {
        0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 2.0F, 0.0F, 0.0F, 0.0F};
    const int64_t ids[] = {10, 11, 12};
    auto base = vsag::Dataset::Make();
    base->NumElements(3)->Dim(4)->Float32Vectors(vectors)->Ids(ids)->Owner(false);
    REQUIRE(index->Build(base).has_value());

    result = index->KnnSearch(query, 1, R"({"parallelism": 2})");
    REQUIRE(result.has_value());
    stats = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(stats["distance_evaluations"].GetUint64() == 3);
    REQUIRE(stats["distance_evaluations_by_phase"]["approximate"].GetUint64() == 3);
    REQUIRE(stats["distance_evaluations_by_backend"]["fp32"].GetUint64() == 3);
}

BruteForceResourcePtr
BruteForceTestIndex::GetResource(bool sample) {
    const auto identity = budget::CurrentCaseIdentity(__FILE__);
    auto policy = budget::CurrentPolicy(!sample);
    const auto seed = budget::CaseSeed(identity.name, policy.seed);
    auto resource = std::make_shared<BruteForceTestResource>();
    const auto selected = budget::ShuffledIndices(all_test_cases.size(), seed);
    for (uint64_t i = 0; i < (sample ? 3 : all_test_cases.size()); ++i) {
        resource->test_cases.push_back(all_test_cases[selected[i]]);
    }
    const std::vector<std::string> metrics{"ip", "l2", "cosine"};
    const auto selected_metrics = budget::ShuffledIndices(metrics.size(), seed + 1);
    for (uint64_t i = 0; i < (sample ? 1 : 2); ++i) {
        resource->metric_types.push_back(metrics[selected_metrics[i]]);
    }
    // Every helper below passes the class's fixed 1000-row dataset size, including Daily.
    resource->base_count = base_count;
    auto quantizers = resource->test_cases;
    auto actual_metrics = resource->metric_types;
    const auto& name = identity.name;
    if (name.find("GetDistance By ID") != std::string::npos ||
        name.find("Remove By ID") != std::string::npos) {
        quantizers = {{"fp32", 0.99F}};
    }
    if (name.find("Remove By ID") != std::string::npos) {
        actual_metrics = {"l2"};
    }
    const bool estimate_memory = name.find("Estimate Memory") != std::string::npos;
    const bool allocator_case = name.find("Random Allocator") != std::string::npos;
    const auto desired_dims = estimate_memory ? std::vector<int>{1536}
                              : sample
                                  ? fixtures::get_common_used_dims(1, static_cast<int>(seed % 1000))
                                  : fixtures::get_index_test_dims(3, static_cast<int>(seed % 1000));
    std::vector<std::vector<budget::RunSpec>> candidates;
    for (const uint64_t dimension_limit : {8, 32, 64, 128, 256, 1536}) {
        std::vector<budget::RunSpec> runs;
        for (const auto& metric : actual_metrics) {
            for (uint64_t d = 0; d < desired_dims.size(); ++d) {
                for (const auto& [quantizer, recall] : quantizers) {
                    budget::Workload work;
                    work.dim = estimate_memory
                                   ? 1536
                                   : std::min<uint64_t>(desired_dims[d], dimension_limit);
                    work.num = base_count;
                    work.min_num = base_count;
                    work.query_num = 100;
                    work.metric = metric;
                    work.quantizer = quantizer;
                    work.oracle_runs = 1;
                    if (allocator_case) {
                        work.train_num = base_count;
                        work.train_runs = 1;
                        work.build_runs = 2;  // Failure probe plus successful build.
                        work.update_num = base_count;
                    } else if (!estimate_memory) {
                        // Complete-helper upper bounds include both Build search-parallelism
                        // variants, TestGeneral, copied indexes and attribute-filter searches.
                        work.train_num = base_count;
                        work.train_runs = 2;
                        work.build_runs = 2;
                        work.search_runs = 48;
                        work.search_candidates = base_count;
                        work.serialize_runs = 6;
                        work.update_num = base_count;
                    }
                    runs.push_back({metric + "/" + std::to_string(d) + "/" + quantizer, work});
                }
            }
        }
        candidates.push_back(std::move(runs));
    }
    policy.cap_points = sample ? 2000000000ULL : 400000000000ULL;
    const auto plan = budget::PlanCase(identity, policy, candidates);
    plan.Log(std::cout);
    for (uint64_t d = 0; d < desired_dims.size(); ++d) {
        resource->dims.push_back(static_cast<int>(plan.Runs()[d * quantizers.size()].workload.dim));
    }
    return resource;
}

std::string
BruteForceTestIndex::GenerateBruteForceBuildParametersString(const std::string& metric_type,
                                                             int64_t dim,
                                                             const std::string& quantization_str,
                                                             bool use_attr_filter) {
    std::string build_parameters_str;

    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "{}",
            "store_raw_vector": true,
            "use_attribute_filter": {}
        }}
    }}
    )";

    build_parameters_str =
        fmt::format(parameter_temp, metric_type, dim, quantization_str, use_attr_filter);

    return build_parameters_str;
}

void
BruteForceTestIndex::TestGeneral(const IndexPtr& index,
                                 const TestDatasetPtr& dataset,
                                 const std::string& search_param,
                                 float recall) {
    REQUIRE(index->GetIndexType() == vsag::IndexType::BRUTEFORCE);
    TestKnnSearch(index, dataset, search_param, recall, true);
    TestConcurrentKnnSearch(index, dataset, search_param, recall, true);
    TestRangeSearch(index, dataset, search_param, recall, 10, true);
    TestRangeSearch(index, dataset, search_param, recall / 2.0, 5, true);
    TestFilterSearch(index, dataset, search_param, recall, true);
    TestGetRawVectorByIds(index, dataset, true);
    TestCheckIdExist(index, dataset);
}
}  // namespace fixtures

namespace {

using vsag::test::InsertUnknownStreamingBlock;
using vsag::test::SetStreamingBlockVersion;

void
RequireStreamTail(std::stringstream& stream, const std::string& expected_tail) {
    std::string tail(expected_tail.size(), '\0');
    stream.read(tail.data(), static_cast<std::streamsize>(tail.size()));
    REQUIRE(tail == expected_tail);
}

}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::BruteForceTestIndex,
                             "BruteForce Factory Test With Exceptions",
                             "[ft][factory][bruteforce]") {
    auto name = "brute_force";
    SECTION("Empty parameters") {
        auto param = "{}";
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("No dim param") {
        auto param = R"(
        {{
            "dtype": "float32",
            "metric_type": "l2",
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid metric param") {
        auto metric = GENERATE("", "l4", "inner_product", "cosin", "hamming");
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "float32",
            "metric_type": "{}",
            "dim": 23,
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, metric);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid datatype param") {
        auto datatype = GENERATE("fp32", "uint8_t", "binary", "", "float", "int8");
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "{}",
            "metric_type": "l2",
            "dim": 23,
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, datatype);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid dim param") {
        int dim = GENERATE(-12, -1, 0);
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, dim);
        REQUIRE_THROWS(TestFactory(name, param, false));
        auto float_param = R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 3.51,
            "index_param": {
                "base_quantization_type": "sq8"
            }
        })";
        REQUIRE_THROWS(TestFactory(name, float_param, false));
    }
}

namespace {

constexpr uint64_t build_matrix_block_size = 2 * 1024 * 1024;

struct BruteForceBuildConfig {
    const std::string& metric;
    int dim;
    const std::string& quantizer;
    float recall;

    vsag::IndexPtr
    CreateIndex(bool with_attributes = false) const {
        using namespace fixtures;
        auto params = BruteForceTestIndex::GenerateBruteForceBuildParametersString(
            metric, dim, quantizer, with_attributes);
        return TestIndex::TestFactory(BruteForceTestIndex::name, params, true);
    }

    fixtures::TestDatasetPtr
    MakeDataset() const {
        using namespace fixtures;
        return BruteForceTestIndex::pool.GetDatasetAndCreate(
            dim, BruteForceTestIndex::base_count, metric);
    }
};

template <typename Run>
void
ForEachBruteForceBuildConfig(const fixtures::BruteForceResourcePtr& resource, Run&& run) {
    for (const auto& metric : resource->metric_types) {
        for (const auto dim : resource->dims) {
            for (const auto& [quantizer, recall] : resource->test_cases) {
                run(BruteForceBuildConfig{metric, dim, quantizer, recall});
            }
        }
    }
}

}  // namespace

static void
TestBruteForceBuildAndContinueAdd(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    const BlockSizeLimitGuard block_size(build_matrix_block_size);
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestContinueAdd(index, dataset, true);
        BruteForceTestIndex::TestGeneral(index, dataset, search_param_tmp, config.recall);
    });
}

TEST_CASE("(PR) BruteForce Build & ContinueAdd Test", "[ft][build][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceBuildAndContinueAdd(resource);
}

TEST_CASE("(Daily) BruteForce Build & ContinueAdd Test", "[ft][build][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceBuildAndContinueAdd(resource);
}

static void
TestBruteForceBuild(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestBuildIndex(index, dataset, true);
        for (const auto search_threads : {1, 3}) {
            const auto search_params = fmt::format(R"({{"parallelism": {}}})", search_threads);
            BruteForceTestIndex::TestGeneral(index, dataset, search_params, config.recall);
        }
    });
}

TEST_CASE("(PR) BruteForce Build Test", "[ft][build][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceBuild(resource);
}

TEST_CASE("BruteForce builds and searches dense configurations",
          "[ft][bruteforce][pr][build_search]") {
    using namespace fixtures;
    const auto metric = GENERATE(std::string("l2"), std::string("ip"));
    constexpr uint64_t dim = 24;
    TestBuildAndSearch(
        {BruteForceTestIndex::name,
         BruteForceTestIndex::GenerateBruteForceBuildParametersString(metric, dim, "fp32"),
         "{}",
         dim,
         240,
         metric,
         0.99F});
}

TEST_CASE("(PR) BruteForce Parallel RangeSearch Test", "[ft][range_search][bruteforce][pr]") {
    constexpr int64_t dim = 2;
    constexpr int64_t base_count = 8;
    std::vector<int64_t> ids{0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> vectors{0.0F,
                               0.0F,
                               1.0F,
                               0.0F,
                               2.0F,
                               0.0F,
                               3.0F,
                               0.0F,
                               4.0F,
                               0.0F,
                               5.0F,
                               0.0F,
                               6.0F,
                               0.0F,
                               7.0F,
                               0.0F};
    std::vector<float> query_vector{0.0F, 0.0F};

    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);

    auto param =
        fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString("l2", dim, "fp32");
    auto index = fixtures::TestIndex::TestFactory(fixtures::BruteForceTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());

    constexpr float radius = 16.0F;
    constexpr int64_t limit = 4;
    constexpr auto parallel = R"({"parallelism": 4})";
    constexpr auto excessive_parallel = R"({"parallelism": 32})";
    const auto serial_result = index->RangeSearch(query, radius, "{}", limit).value();
    const auto parallel_result = index->RangeSearch(query, radius, parallel, limit).value();
    fixtures::CheckSameRangeSearchResults(serial_result, parallel_result);

    REQUIRE_FALSE(index->RangeSearch(query, radius, parallel, 0).has_value());

    const auto excessive_result =
        index->RangeSearch(query, radius, excessive_parallel, limit).value();
    fixtures::CheckSameRangeSearchResults(serial_result, excessive_result);

    constexpr float filtered_radius = 64.0F;
    constexpr int64_t filtered_limit = 3;
    const auto filter = std::make_shared<fixtures::EvenIdFilter>();
    const auto filtered_serial =
        index->RangeSearch(query, filtered_radius, "{}", filter, filtered_limit).value();
    const auto filtered_parallel =
        index->RangeSearch(query, filtered_radius, parallel, filter, filtered_limit).value();
    fixtures::CheckSameRangeSearchResults(filtered_serial, filtered_parallel);
}

TEST_CASE("(Daily) BruteForce Build Test", "[ft][build][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceBuild(resource);
}

static void
TestBruteForceAdd(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestAddIndex(index, dataset, true);
        if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
            BruteForceTestIndex::TestGeneral(index, dataset, search_param_tmp, config.recall);
        }
    });
}

TEST_CASE("(PR) BruteForce Add Test", "[ft][build][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceAdd(resource);
}

TEST_CASE("(Daily) BruteForce Add Test", "[ft][build][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceAdd(resource);
}

static void
TestBruteForceConcurrentAdd(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestConcurrentAdd(index, dataset, true);
        if (index->CheckFeature(vsag::SUPPORT_ADD_CONCURRENT)) {
            BruteForceTestIndex::TestGeneral(index, dataset, search_param_tmp, config.recall);
        }
    });
}

TEST_CASE("(PR) BruteForce Concurrent Add Test", "[ft][build][bruteforce][concurrent][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceConcurrentAdd(resource);
}

TEST_CASE("(Daily) BruteForce Concurrent Add Test", "[ft][build][bruteforce][concurrent][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceConcurrentAdd(resource);
}

static void
TestBruteForceSerializeFile(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestBuildIndex(index, dataset, true);
        auto restored = config.CreateIndex();
        TestIndex::TestSerializeFile(index, restored, dataset, search_param_tmp, true);
        restored = config.CreateIndex();
        TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param_tmp, true);
        restored = config.CreateIndex();
        TestIndex::TestSerializeReaderSet(
            index, restored, dataset, search_param_tmp, BruteForceTestIndex::name, true);
    });
}

namespace {

struct BruteForceStreamingInput {
    static constexpr int64_t dim = 16;
    static constexpr int64_t base_count = 100;
    static constexpr auto metric = "l2";

    explicit BruteForceStreamingInput(bool with_attributes)
        : build_params(fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString(
              metric, dim, "fp32", with_attributes)) {
    }

    vsag::IndexPtr
    Create() const {
        return fixtures::TestIndex::TestFactory(
            fixtures::BruteForceTestIndex::name, build_params, true);
    }

    fixtures::TestDatasetPtr
    MakeDataset() const {
        return fixtures::BruteForceTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    }

    const std::string build_params;
};

}  // namespace

static void
TestBruteForceGetStreamingMetadataOnEmptyIndex() {
    using namespace fixtures;
    const BruteForceStreamingInput input(/*with_attributes=*/false);
    auto index = input.Create();

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());

    auto metadata_result = vsag::Index::GetStreamingMetadata(stream);
    REQUIRE(metadata_result.has_value());
    REQUIRE(metadata_result.value().metadata_json.find("\"_empty\":true") != std::string::npos);
    REQUIRE(metadata_result.value().blocks.empty());
}

static void
TestBruteForceSerializeStreaming() {
    using namespace fixtures;
    const BruteForceStreamingInput input(/*with_attributes=*/false);
    auto index = input.Create();
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    auto buffer_param = vsag::JsonType::Parse(input.build_params);
    buffer_param["index_param"]["base_io_type"].SetString("buffer_io");
    buffer_param["index_param"]["base_file_path"].SetString(
        BruteForceTestIndex::dir.GenerateRandomFile(false));
    auto buffer_index =
        TestIndex::TestFactory(BruteForceTestIndex::name, buffer_param.Dump(), true);
    TestIndex::TestBuildIndex(buffer_index, dataset, true);

    std::stringstream stream;
    auto serialize_result = index->SerializeStreaming(stream);
    REQUIRE(serialize_result.has_value());
    auto bytes = stream.str();
    REQUIRE(bytes.substr(0, 8) == vsag::SERIAL_STREAM_MAGIC);

    auto index2 = input.Create();
    std::stringstream deserialize_stream(bytes);
    auto deserialize_result = index2->DeserializeStreaming(deserialize_stream);
    REQUIRE(deserialize_result.has_value());
    REQUIRE(index2->GetNumElements() == index->GetNumElements());

    std::stringstream load_stream(bytes);
    auto load_result = vsag::Index::Load(load_stream, R"({"base_io_type": "memory_io"})");
    REQUIRE(load_result.has_value());
    auto index3 = load_result.value();
    REQUIRE(index3->GetNumElements() == index->GetNumElements());

    std::stringstream buffer_load_stream(bytes);
    auto buffer_load_result =
        vsag::Index::Load(buffer_load_stream, R"({"base_io_type": "buffer_io"})");
    REQUIRE(buffer_load_result.has_value());
    REQUIRE(buffer_load_result.value()->GetNumElements() == index->GetNumElements());

    std::stringstream reader_load_stream(bytes);
    auto reader_load_result =
        vsag::Index::Load(reader_load_stream, R"({"base_io_type": "reader_io"})");
    REQUIRE_FALSE(reader_load_result.has_value());

    constexpr int64_t topk = 10;
    auto query = get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, topk, search_param_tmp);
    auto result2 = index2->KnnSearch(query, topk, search_param_tmp);
    auto result3 = index3->KnnSearch(query, topk, search_param_tmp);
    auto buffer_result = buffer_index->KnnSearch(query, topk, R"({"parallelism": 2})");
    REQUIRE(result.has_value());
    REQUIRE(result2.has_value());
    REQUIRE(result3.has_value());
    REQUIRE(buffer_result.has_value());
    auto buffer_statistics = vsag::JsonType::Parse(buffer_result.value()->GetStatistics());
    REQUIRE(buffer_statistics["io_cnt"].GetInt() == dataset->base_->GetNumElements());
    REQUIRE(buffer_statistics["distance_evaluations"].GetUint64() ==
            static_cast<uint64_t>(dataset->base_->GetNumElements()));
    REQUIRE(buffer_statistics["complete"].GetBool());
    REQUIRE(result.value()->GetDim() == result2.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == result2.value()->GetIds()[i]);
        REQUIRE(result.value()->GetDistances()[i] == result2.value()->GetDistances()[i]);
        REQUIRE(result.value()->GetIds()[i] == result3.value()->GetIds()[i]);
        REQUIRE(result.value()->GetDistances()[i] == result3.value()->GetDistances()[i]);
    }
}

TEST_CASE("BruteForce streaming compatibility",
          "[ft][serialize][streaming][bruteforce][compatibility]") {
    using namespace fixtures;
    const BruteForceStreamingInput input(/*with_attributes=*/false);
    auto index = input.Create();
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();

    SECTION("skips unknown non-critical block") {
        auto mutated = InsertUnknownStreamingBlock(bytes, false);
        auto restored = input.Create();
        std::stringstream deserialize_stream(mutated);
        REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
        REQUIRE(restored->GetNumElements() == index->GetNumElements());
    }

    SECTION("skips unknown non-critical block with unsupported version") {
        auto mutated = InsertUnknownStreamingBlock(bytes, false, 99);
        auto restored = input.Create();
        std::stringstream deserialize_stream(mutated);
        REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
        REQUIRE(restored->GetNumElements() == index->GetNumElements());
    }

    SECTION("rejects unknown critical block") {
        auto mutated = InsertUnknownStreamingBlock(bytes, true);
        auto restored = input.Create();
        std::stringstream deserialize_stream(mutated);
        REQUIRE_FALSE(restored->DeserializeStreaming(deserialize_stream).has_value());
    }

    SECTION("rejects unsupported critical block version") {
        auto mutated =
            SetStreamingBlockVersion(bytes, vsag::StreamSerializationTag::BASE_CODES, 99);
        auto restored = input.Create();
        std::stringstream deserialize_stream(mutated);
        REQUIRE_FALSE(restored->DeserializeStreaming(deserialize_stream).has_value());
    }

    SECTION("supports nested load memory policy") {
        std::stringstream load_stream(bytes);
        auto loaded = vsag::Index::Load(load_stream, R"({"load":{"base_codes":"memory"}})");
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == index->GetNumElements());
    }

    SECTION("rejects nested load reader policy for required base codes") {
        std::stringstream load_stream(bytes);
        REQUIRE_FALSE(
            vsag::Index::Load(load_stream, R"({"load":{"base_codes":"reader"}})").has_value());
    }

    SECTION("rejects invalid streaming load JSON as invalid argument") {
        std::stringstream load_stream(bytes);
        auto loaded = vsag::Index::Load(load_stream, "{");
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("rejects wrong streaming load policy type as invalid argument") {
        std::stringstream load_stream(bytes);
        auto loaded = vsag::Index::Load(load_stream, R"({"load":{"base_codes":false}})");
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("BruteForce streaming Load skips attribute filter state",
          "[ft][serialize][streaming][bruteforce][compatibility]") {
    using namespace fixtures;
    const BruteForceStreamingInput input(/*with_attributes=*/true);
    auto index = input.Create();
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    std::stringstream load_stream(stream.str());
    auto loaded = vsag::Index::Load(load_stream, R"({"load":{"use_attribute_filter":"skip"}})");
    REQUIRE(loaded.has_value());
    REQUIRE(loaded.value()->GetNumElements() == index->GetNumElements());

    constexpr int64_t topk = 10;
    auto query = get_one_query(dataset->query_, 0);
    auto search_result = loaded.value()->KnnSearch(query, topk, search_param_tmp);
    REQUIRE(search_result.has_value());

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = topk;
    request.params_str_ = search_param_tmp;
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(term_0, "0", "|"))";
    auto attr_search_result = loaded.value()->SearchWithRequest(request);
    REQUIRE_FALSE(attr_search_result.has_value());
    REQUIRE(attr_search_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto remove_result = loaded.value()->Remove(dataset->base_->GetIds()[0]);
    REQUIRE(remove_result.has_value());
}

TEST_CASE("BruteForce pre-parsed attribute expression precedence",
          "[ft][bruteforce][attribute_expression]") {
    using namespace fixtures;
    const BruteForceStreamingInput input(/*with_attributes=*/true);
    auto index = input.Create();
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);
    REQUIRE(index->GetAttrTypeSchema() != nullptr);

    constexpr int64_t topk = 10;
    vsag::SearchRequest request;
    request.query_ = get_one_query(dataset->query_, 0);
    request.topk_ = topk;
    request.params_str_ = search_param_tmp;
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(term_0, "0", "|"))";
    auto expected = index->SearchWithRequest(request);
    REQUIRE(expected.has_value());
    request.expression_ = vsag::AstParse(request.attribute_filter_str_, index->GetAttrTypeSchema());
    request.attribute_filter_str_ = "not a valid predicate (((";
    auto actual = index->SearchWithRequest(request);
    REQUIRE(actual.has_value());
    REQUIRE(actual.value()->GetDim() == expected.value()->GetDim());
    for (int64_t i = 0; i < actual.value()->GetDim(); ++i) {
        REQUIRE(actual.value()->GetIds()[i] == expected.value()->GetIds()[i]);
        REQUIRE(actual.value()->GetDistances()[i] == expected.value()->GetDistances()[i]);
    }
    request.expression_.reset();
    REQUIRE_FALSE(index->SearchWithRequest(request).has_value());
    request.enable_attribute_filter_ = false;
    REQUIRE(index->SearchWithRequest(request).has_value());

    auto plain = BruteForceStreamingInput(/*with_attributes=*/false).Create();
    REQUIRE(plain->GetAttrTypeSchema() == nullptr);
}

TEST_CASE("BruteForce empty streaming index consumes section end",
          "[ft][serialize][streaming][bruteforce][compatibility]") {
    using namespace fixtures;
    const BruteForceStreamingInput input(/*with_attributes=*/false);
    auto index = input.Create();
    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    stream << "tail";
    auto bytes = stream.str();

    auto restored = input.Create();
    std::stringstream deserialize_stream(bytes);
    REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
    RequireStreamTail(deserialize_stream, "tail");

    std::stringstream load_stream(bytes);
    auto loaded = vsag::Index::Load(load_stream, "{}");
    REQUIRE(loaded.has_value());
    RequireStreamTail(load_stream, "tail");
}

TEST_CASE("(PR) BruteForce Serialize File Test", "[ft][serialize][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceSerializeFile(resource);
}

TEST_CASE("(PR) BruteForce Streaming Metadata Empty Index Test",
          "[ft][serialize][streaming][bruteforce][pr]") {
    TestBruteForceGetStreamingMetadataOnEmptyIndex();
}

TEST_CASE("(PR) BruteForce Streaming Serialize Test",
          "[ft][serialize][streaming][bruteforce][pr]") {
    TestBruteForceSerializeStreaming();
}

TEST_CASE("(Daily) BruteForce Serialize File Test", "[ft][serialize][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceSerializeFile(resource);
}

static void
TestBruteForceClone(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestBuildIndex(index, dataset, true);
        TestIndex::TestClone(index, dataset, search_param_tmp);
    });
}

TEST_CASE("(PR) BruteForce Clone Test", "[ft][clone][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceClone(resource);
}

TEST_CASE("(Daily) BruteForce Clone Test", "[ft][clone][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceClone(resource);
}

static void
TestBruteForceRandomAllocator(const fixtures::BruteForceResourcePtr& resource) {
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        CAPTURE(config.metric, config.dim, config.quantizer);
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        const auto params = fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString(
            config.metric, config.dim, config.quantizer);
        const auto dataset = config.MakeDataset();
        const auto& base = dataset->base_;
        const auto first_count = base->GetNumElements() / 2;
        const auto second_count = base->GetNumElements() - first_count;
        const auto rows = [&](int64_t first, int64_t count) {
            return vsag::Dataset::Make()
                ->Dim(config.dim)
                ->NumElements(count)
                ->Ids(base->GetIds() + first)
                ->Float32Vectors(base->GetFloat32Vectors() + first * config.dim)
                ->Owner(false);
        };

        // Fail growth deterministically instead of depending on random allocation order.
        TrackingAllocator limited;
        auto probe = vsag::Factory::CreateIndex("brute_force", params, &limited);
        REQUIRE(probe.has_value());
        limited.SetAllocationLimit(limited.AllocatedBytes());
        const auto rejected = probe.value()->Build(rows(0, first_count));
        REQUIRE_FALSE(rejected.has_value());
        REQUIRE(rejected.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);

        TrackingAllocator allocator;
        {
            auto index = vsag::Factory::CreateIndex("brute_force", params, &allocator);
            REQUIRE(index.has_value());
            REQUIRE(index.value()->Build(rows(0, first_count)).has_value());
            REQUIRE(index.value()->GetNumElements() == first_count);
            const auto added = index.value()->Add(rows(first_count, second_count));
            REQUIRE(added.has_value());
            REQUIRE(added.value().empty());
            REQUIRE(index.value()->GetNumElements() == base->GetNumElements());
            REQUIRE(index.value()->CheckIdExist(base->GetIds()[first_count]));
            REQUIRE(allocator.AllocationCount() > 0);
        }
        REQUIRE(allocator.AllocatedBytes() == 0);
    });
}

TEST_CASE("(PR) BruteForce Build & ContinueAdd Test With Random Allocator",
          "[ft][build][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceRandomAllocator(resource);
}

TEST_CASE("(Daily) BruteForce Build & ContinueAdd Test With Random Allocator",
          "[ft][build][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceRandomAllocator(resource);
}

static void
TestBruteForceCalcDistanceById(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    const std::string quantizer = "fp32";
    for (const auto& metric : resource->metric_types) {
        for (const auto dim : resource->dims) {
            const BlockSizeLimitGuard block_size(build_matrix_block_size);
            const BruteForceBuildConfig config{metric, dim, quantizer, 0.0F};
            auto dataset = config.MakeDataset();
            auto index = config.CreateIndex();
            TestIndex::TestBuildIndex(index, dataset, true);
            TestIndex::TestCalcDistanceById(index, dataset);
            TestIndex::TestMultiQueryBatchCalcDistanceById(index, dataset, 1e-5, true);
            TestIndex::TestCalcDistanceByIdAfterRemove(index, dataset);
        }
    }
}

TEST_CASE("(PR) BruteForce GetDistance By ID Test", "[ft][distance][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceCalcDistanceById(resource);
}

TEST_CASE("(Daily) BruteForce GetDistance By ID Test", "[ft][distance][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceCalcDistanceById(resource);
}

static void
TestBruteForceDuplicateBuild(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestDuplicateAdd(index, dataset);
        BruteForceTestIndex::TestGeneral(index, dataset, search_param_tmp, config.recall);
    });
}

TEST_CASE("(PR) BruteForce Duplicate Build Test", "[ft][build][duplicate][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceDuplicateBuild(resource);
}

TEST_CASE("(Daily) BruteForce Duplicate Build Test", "[ft][build][duplicate][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceDuplicateBuild(resource);
}

static void
TestBruteForceWithAttrFilter(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex(/*with_attributes=*/true);
        auto dataset = config.MakeDataset();
        TestIndex::TestBuildIndex(index, dataset, true);
        TestIndex::TestWithAttr(index, dataset, search_param_tmp, false);
        auto restored = config.CreateIndex(/*with_attributes=*/true);
        REQUIRE_NOTHROW(test_serializion_file(*index, *restored, "serialize_bruteforce"));
        TestIndex::TestWithAttr(restored, dataset, search_param_tmp, true);
    });
}

TEST_CASE("(PR) BruteForce With Attribute Filter Test", "[ft][filter_search][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceWithAttrFilter(resource);
}

TEST_CASE("(Daily) BruteForce With Attribute Filter Test",
          "[ft][filter_search][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceWithAttrFilter(resource);
}

static void
TestBruteForceMarkRemove(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestMarkRemoveIndex(index, dataset, search_param_tmp, true);
        BruteForceTestIndex::TestGeneral(index, dataset, search_param_tmp, config.recall);
    });
}

TEST_CASE("(PR) BruteForce Mark Remove", "[ft][remove][bruteforce][pr]") {
    auto test_index = std::make_shared<fixtures::BruteForceTestIndex>();
    auto resource = test_index->GetResource(true);
    TestBruteForceMarkRemove(resource);
}

TEST_CASE("(Daily) BruteForce Mark Remove", "[ft][remove][bruteforce][daily]") {
    auto test_index = std::make_shared<fixtures::BruteForceTestIndex>();
    auto resource = test_index->GetResource(false);
    TestBruteForceMarkRemove(resource);
}

TEST_CASE("(PR) BruteForce RangeSearch After MarkRemove",
          "[ft][remove][range_search][bruteforce][pr]") {
    // Regression: RangeSearch must exclude documents removed via MARK_REMOVE,
    // mirroring KnnSearch behavior (see create_search_filter usage).
    using namespace fixtures;
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();

        // Build and add
        auto train_result = index->Train(dataset->base_);
        REQUIRE(train_result.has_value());
        auto add_results = index->Add(dataset->base_);
        REQUIRE(add_results.has_value());

        auto base_num = dataset->base_->GetNumElements();
        auto base_dim = dataset->base_->GetDim();
        auto ids = dataset->base_->GetIds();

        // Mark-remove half of the base data
        int64_t remove_count = base_num / 2;
        std::vector<int64_t> remove_ids(ids, ids + remove_count);
        auto remove_result = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(index->GetNumberRemoved() == remove_count);

        // RangeSearch from each query; verify no removed id appears.
        // Build a hash set of removed ids for O(1) lookup.
        std::unordered_set<int64_t> removed_set(remove_ids.begin(), remove_ids.end());
        auto queries = dataset->range_query_;
        auto query_count = queries->GetNumElements();
        auto radius = dataset->range_radius_;
        for (int64_t q = 0; q < query_count; ++q) {
            auto query = vsag::Dataset::Make();
            query->NumElements(1)
                ->Dim(base_dim)
                ->Float32Vectors(queries->GetFloat32Vectors() + q * base_dim)
                ->Owner(false);
            auto res = index->RangeSearch(query, radius[q], search_param_tmp);
            REQUIRE(res.has_value());
            auto result_ids = res.value()->GetIds();
            auto result_dim = res.value()->GetDim();
            for (int64_t j = 0; j < result_dim; ++j) {
                REQUIRE(removed_set.count(result_ids[j]) == 0);
            }
        }
    });
}

TEST_CASE("(PR) BruteForce Force Remove Reclaims Storage",
          "[ft][remove][memory][bruteforce][concurrent][pr]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 32 * 1024;
    BlockSizeLimitGuard block_size_guard(256 * 1024);
    std::vector<int64_t> ids(count);
    std::vector<float> vectors(count * dim);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i;
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = static_cast<float>(i * dim + j);
        }
    }

    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    auto param =
        fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString("l2", dim, "fp32");
    auto allocator = std::make_shared<TrackingAllocator>();
    auto index_result =
        vsag::Factory::CreateIndex(fixtures::BruteForceTestIndex::name, param, allocator.get());
    REQUIRE(index_result.has_value());
    auto index = index_result.value();
    REQUIRE(index->Build(base).has_value());
    auto allocated_bytes_before_remove = allocator->AllocatedBytes();
    auto memory_before_remove = index->GetMemoryUsage();

    allocator->SetAllocationLimit(allocator->AllocatedBytes());
    auto oom_remove = index->Remove(ids.front(), vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(not oom_remove.has_value());
    REQUIRE(index->GetNumElements() == count);
    REQUIRE(index->CheckIdExist(ids.front()));
    allocator->SetAllocationLimit(std::numeric_limits<uint64_t>::max());

    std::vector<int64_t> initial_removed(ids.begin(), ids.begin() + count / 2);
    auto remove_result = index->Remove(initial_removed, vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == initial_removed.size());
    REQUIRE(index->GetNumElements() == count / 2);
    REQUIRE(index->GetNumberRemoved() == 0);
    REQUIRE(index->GetMemoryUsage() < memory_before_remove);
    REQUIRE(allocator->AllocatedBytes() < allocated_bytes_before_remove);

    std::vector<int64_t> add_ids{count};
    std::vector<float> add_vectors(dim, static_cast<float>(count));
    auto readd = vsag::Dataset::Make();
    readd->NumElements(1)
        ->Dim(dim)
        ->Ids(add_ids.data())
        ->Float32Vectors(add_vectors.data())
        ->Owner(false);
    auto added = index->Add(readd);
    REQUIRE(added.has_value());
    REQUIRE(added.value().empty());
    REQUIRE(index->GetNumElements() == count / 2 + 1);
    auto remove_readded = index->Remove(add_ids, vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(remove_readded.has_value());
    REQUIRE(remove_readded.value() == 1);

    const int64_t retained_id = ids.back();
    auto retained = index->GetDataByIds(&retained_id, 1);
    REQUIRE(retained.has_value());
    REQUIRE(retained.value()->GetNumElements() == 1);
    REQUIRE(retained.value()->GetIds()[0] == retained_id);
    REQUIRE(memcmp(retained.value()->GetFloat32Vectors(),
                   vectors.data() + (count - 1) * dim,
                   dim * sizeof(float)) == 0);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(vectors.data() + (count - 1) * dim)
        ->Owner(false);
    auto search_result = index->KnnSearch(query, 1, "");
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetIds()[0] == retained_id);

    std::atomic<bool> start{false};
    std::atomic<bool> search_failed{false};
    std::thread search_thread([&] {
        while (not start.load(std::memory_order_acquire)) {
        }
        for (int i = 0; i < 256; ++i) {
            auto result = index->KnnSearch(query, 1, "");
            if (not result.has_value() or result.value()->GetIds()[0] != retained_id) {
                search_failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    });

    start.store(true, std::memory_order_release);
    std::vector<int64_t> concurrent_removed(ids.begin() + count / 2, ids.end() - 1);
    auto concurrent_remove = index->Remove(concurrent_removed, vsag::RemoveMode::FORCE_REMOVE);
    search_thread.join();
    REQUIRE(concurrent_remove.has_value());
    REQUIRE(concurrent_remove.value() == concurrent_removed.size());
    REQUIRE(not search_failed.load(std::memory_order_relaxed));
    REQUIRE(index->GetNumElements() == 1);
    REQUIRE(index->GetNumberRemoved() == 0);
}

static void
TestBruteForceRemoveById(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    const std::string metric = "l2";
    const std::string quantizer = "fp32";
    constexpr float recall = 0.99F;
    for (const auto dim : resource->dims) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        const BruteForceBuildConfig config{metric, dim, quantizer, recall};
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestContinueAdd(index, dataset, true);
        BruteForceTestIndex::TestGeneral(index, dataset, search_param_tmp, recall);
        for (int i = 0; i < BruteForceTestIndex::base_count; ++i) {
            auto res = index->Remove(dataset->base_->GetIds()[i]);
            auto check_exist = index->CheckIdExist(dataset->base_->GetIds()[i]);
            REQUIRE(res.has_value());
            REQUIRE(res.value());
            REQUIRE(not check_exist);
            auto num = index->GetNumElements();
            REQUIRE(num == BruteForceTestIndex::base_count - i - 1);
        }
    }
}

TEST_CASE("(PR) BruteForce Remove By ID Test", "[ft][remove][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceRemoveById(resource);
}

TEST_CASE("(Daily) BruteForce Remove By ID Test", "[ft][remove][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceRemoveById(resource);
}

static void
TestBruteForceEstimateMemory(const fixtures::BruteForceResourcePtr& resource) {
    constexpr uint64_t estimate_count = 1000;
    constexpr int dim = 1536;
    for (const auto& metric : resource->metric_types) {
        for (const auto& [quantizer, recall] : resource->test_cases) {
            CAPTURE(metric, quantizer);
            const BlockSizeLimitGuard block_size(build_matrix_block_size);
            const BruteForceBuildConfig config{metric, dim, quantizer, recall};
            auto index = config.CreateIndex();
            // Nonempty estimates must be positive and increase for a larger index.
            const auto estimate = index->EstimateMemory(estimate_count);
            REQUIRE(estimate > 0);
            REQUIRE(index->EstimateMemory(estimate_count * 2) > estimate);
        }
    }
}

TEST_CASE("(PR) BruteForce BruteForce Estimate Memory Test", "[ft][memory][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true);
    TestBruteForceEstimateMemory(resource);
}

TEST_CASE("(Daily) BruteForce BruteForce Estimate Memory Test", "[ft][memory][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false);
    TestBruteForceEstimateMemory(resource);
}

namespace {

struct BruteForceReasoningInput {
    static constexpr int64_t dim = 16;
    static constexpr int64_t base_count = 256;
    static constexpr auto metric = "l2";

    BruteForceReasoningInput() {
        using namespace fixtures;
        const auto params =
            BruteForceTestIndex::GenerateBruteForceBuildParametersString(metric, dim, "fp32");
        index = TestIndex::TestFactory(BruteForceTestIndex::name, params, true);
        dataset = BruteForceTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
        TestIndex::TestBuildIndex(index, dataset, true);
        // The query borrows the first indexed vector from the owned dataset.
        query = vsag::Dataset::Make()
                    ->NumElements(1)
                    ->Dim(dataset->base_->GetDim())
                    ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                    ->Owner(false);
    }

    vsag::SearchRequest
    Request(int64_t topk) const {
        vsag::SearchRequest request;
        request.topk_ = topk;
        request.params_str_ = "";
        request.query_ = query;
        return request;
    }

    vsag::IndexPtr index;
    fixtures::TestDatasetPtr dataset;
    vsag::DatasetPtr query;
};

}  // namespace

TEST_CASE("(PR) BruteForce SearchWithRequest Reasoning", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;
    const auto& dataset = input.dataset;

    auto req = input.Request(5);
    req.expected_labels_ = {dataset->base_->GetIds()[0]};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") != std::string::npos);
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);

    // With RejectAll filter, expected label should be diagnosed as filter_rejected
    req.enable_filter_ = true;
    req.filter_ = std::make_shared<fixtures::RejectAllFilter>();

    auto empty_result = index->SearchWithRequest(req);
    REQUIRE(empty_result.has_value());
    REQUIRE(empty_result.value()->GetDim() == 0);
    REQUIRE_FALSE(empty_result.value()->GetReasoning().empty());
    REQUIRE(empty_result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    REQUIRE(empty_result.value()->GetReasoning().find("filter_rejected") != std::string::npos);
}

TEST_CASE("(PR) BruteForce KnnSearch threshold filtering", "[ft][bruteforce][threshold][pr]") {
    using namespace fixtures;

    // Every scenario uses scalar vectors; keep the storage alive for the borrowed datasets.
    constexpr int64_t dim = 1;
    int64_t ids[] = {10, 11, 12, 13};
    const auto create_empty = [&](const char* metric) {
        auto param =
            BruteForceTestIndex::GenerateBruteForceBuildParametersString(metric, dim, "fp32");
        return TestIndex::TestFactory(BruteForceTestIndex::name, param, true);
    };
    const auto query_at = [&](const float* value) {
        return vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(value)->Owner(false);
    };
    const auto base_for = [&](const auto& values) {
        return vsag::Dataset::Make()
            ->NumElements(std::size(values))
            ->Dim(dim)
            ->Ids(ids)
            ->Float32Vectors(values)
            ->Owner(false);
    };
    auto index = create_empty("l2");
    float vectors[] = {0.0F, 1.0F, 2.0F, 3.0F};
    auto base = base_for(vectors);
    REQUIRE(index->Build(base).has_value());
    const float origin = 0.0F;
    auto query = query_at(&origin);

    auto baseline = index->KnnSearch(query, 4, "{}").value();
    auto no_threshold = index->KnnSearch(query, 4, R"({"threshold": 100.0})").value();
    REQUIRE(no_threshold->GetDim() == baseline->GetDim());
    for (int64_t i = 0; i < baseline->GetDim(); ++i) {
        REQUIRE(no_threshold->GetIds()[i] == baseline->GetIds()[i]);
        REQUIRE(no_threshold->GetDistances()[i] == baseline->GetDistances()[i]);
    }

    auto filtered = index->KnnSearch(query, 3, R"({"threshold": 4.0})").value();
    REQUIRE(filtered->GetDim() == 3);
    REQUIRE(filtered->GetIds()[0] == 10);
    REQUIRE(filtered->GetIds()[1] == 11);
    REQUIRE(filtered->GetIds()[2] == 12);
    REQUIRE(filtered->GetDistances()[2] == 4.0F);

    auto empty = index->KnnSearch(query, 3, R"({"threshold": -0.1})").value();
    REQUIRE(empty->GetDim() == 0);

    auto overflow_index = create_empty("l2");
    float overflow_vector[] = {-std::numeric_limits<float>::max()};
    auto overflow_base = base_for(overflow_vector);
    REQUIRE(overflow_index->Build(overflow_base).has_value());
    float overflow_query_value = std::numeric_limits<float>::max();
    auto overflow_query = query_at(&overflow_query_value);
    auto overflow_result = overflow_index->KnnSearch(overflow_query, 1, "{}").value();
    REQUIRE(overflow_result->GetDim() == 1);
    REQUIRE(std::isinf(overflow_result->GetDistances()[0]));
    auto overflow_filtered =
        overflow_index->KnnSearch(overflow_query, 1, R"({"threshold": 0.0})").value();
    REQUIRE(overflow_filtered->GetDim() == 0);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 4;
    request.threshold_ = 1.0F;
    TrackingAllocator request_allocator;
    request.search_allocator_ = &request_allocator;
    auto request_result = index->SearchWithRequest(request).value();
    REQUIRE(request_result->GetDim() == 2);
    REQUIRE(request_result->GetDistances()[0] <= request_result->GetDistances()[1]);
    REQUIRE(request_result->GetDistances()[1] == 1.0F);
    REQUIRE(request_allocator.AllocationCount() > 0);
    REQUIRE(request_allocator.AllocatedBytes() == 0);

    for (const auto threshold : {std::numeric_limits<float>::quiet_NaN(),
                                 std::numeric_limits<float>::infinity(),
                                 -std::numeric_limits<float>::infinity()}) {
        request.threshold_ = threshold;
        REQUIRE_FALSE(index->SearchWithRequest(request).has_value());
    }
    REQUIRE_FALSE(index->KnnSearch(query, 1, R"({"threshold":"bad"})").has_value());

    auto nan_index = create_empty("l2");
    float nan_vectors[] = {std::numeric_limits<float>::quiet_NaN(), 0.0F};
    auto nan_base = base_for(nan_vectors);
    REQUIRE(nan_index->Build(nan_base).has_value());
    auto nan_filtered = nan_index->KnnSearch(query, 1, R"({"threshold": 0.0})").value();
    REQUIRE(nan_filtered->GetDim() == 1);
    REQUIRE(nan_filtered->GetIds()[0] == 11);
    REQUIRE(nan_filtered->GetDistances()[0] == 0.0F);

    auto ip_index = create_empty("ip");
    float ip_vectors[] = {1.0F, 0.5F, 0.0F};
    auto ip_base = base_for(ip_vectors);
    REQUIRE(ip_index->Build(ip_base).has_value());
    const float ip_query_value = 1.0F;
    auto ip_query = query_at(&ip_query_value);
    auto ip_filtered = ip_index->KnnSearch(ip_query, 3, R"({"threshold": 0.5})").value();
    REQUIRE(ip_filtered->GetDim() == 2);
    REQUIRE(ip_filtered->GetDistances()[0] == 0.0F);
    REQUIRE(ip_filtered->GetDistances()[1] == 0.5F);

    auto ip_overflow_index = create_empty("ip");
    float ip_overflow_vector[] = {std::numeric_limits<float>::max()};
    auto ip_overflow_base = base_for(ip_overflow_vector);
    REQUIRE(ip_overflow_index->Build(ip_overflow_base).has_value());
    auto ip_overflow_query = query_at(ip_overflow_vector);
    vsag::SearchRequest range_request;
    range_request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    range_request.query_ = ip_overflow_query;
    range_request.radius_ = 0.0F;
    range_request.threshold_ = 0.0F;
    auto range_result = ip_overflow_index->SearchWithRequest(range_request).value();
    REQUIRE(range_result->GetDim() == 1);
    REQUIRE(std::isinf(range_result->GetDistances()[0]));
    REQUIRE(range_result->GetDistances()[0] < 0.0F);

    auto empty_index = create_empty("l2");
    auto malformed_empty = empty_index->KnnSearch(query, 1, R"({"threshold":"bad"})");
    REQUIRE_FALSE(malformed_empty.has_value());
    auto nonfinite_empty = empty_index->KnnSearch(query, 1, R"({"threshold":1e100})");
    REQUIRE_FALSE(nonfinite_empty.has_value());
}

TEST_CASE("(PR) SearchRequest preserves legacy aggregate initialization",
          "[ut][search_request][compatibility][pr]") {
    vsag::SearchRequest request{nullptr,
                                vsag::SearchMode::RANGE_SEARCH,
                                7,
                                1.5F,
                                3,
                                "{}",
                                nullptr,
                                1,
                                true,
                                "attr",
                                true,
                                nullptr,
                                true,
                                nullptr,
                                nullptr,
                                true,
                                nullptr,
                                false,
                                {42}};

    REQUIRE(request.mode_ == vsag::SearchMode::RANGE_SEARCH);
    REQUIRE(request.topk_ == 7);
    REQUIRE(request.radius_ == 1.5F);
    REQUIRE(request.limited_size_ == 3);
    REQUIRE(request.params_str_ == "{}");
    REQUIRE_FALSE(request.distance_batch_func_);
    REQUIRE(request.distance_batch_size_ == 1);
    REQUIRE(request.enable_attribute_filter_);
    REQUIRE(request.attribute_filter_str_ == "attr");
    REQUIRE(request.enable_filter_);
    REQUIRE(request.enable_bitset_filter_);
    REQUIRE(request.enable_iterator_search_);
    REQUIRE_FALSE(request.is_last_search_);
    REQUIRE(request.expected_labels_ == std::vector<int64_t>{42});
    REQUIRE_FALSE(request.threshold_.has_value());
}

TEST_CASE("(PR) Threshold filtering preserves allocator ownership", "[ft][threshold][pr]") {
    int64_t ids[] = {1, 2, 3};
    float distances[] = {0.0F, 1.0F, 2.0F};
    const char extra_info[] = "aabbcc";
    auto input = vsag::Dataset::Make();
    input->NumElements(1)
        ->Dim(3)
        ->Ids(ids)
        ->Distances(distances)
        ->ExtraInfoSize(2)
        ->ExtraInfos(extra_info)
        ->Owner(false);

    TrackingAllocator allocator;
    {
        auto result = vsag::FilterDatasetByThreshold(input, 1.0F, &allocator);
        REQUIRE(result->GetDim() == 2);
        REQUIRE(result->GetIds()[0] == 1);
        REQUIRE(result->GetIds()[1] == 2);
        REQUIRE(std::memcmp(result->GetExtraInfos(), "aabb", 4) == 0);
        REQUIRE(allocator.AllocatedBytes() > 0);
    }
    REQUIRE(allocator.AllocatedBytes() == 0);

    auto empty = vsag::FilterDatasetByThreshold(input, -1.0F, &allocator);
    REQUIRE(empty->GetDim() == 0);
    REQUIRE(empty->GetExtraInfoSize() == 0);
    REQUIRE(empty->GetExtraInfos() == nullptr);

    int64_t non_finite_ids[] = {7, 8, 9};
    float non_finite_distances[] = {-std::numeric_limits<float>::infinity(), 0.0F, 1.0F};
    auto non_finite_input = vsag::Dataset::Make();
    non_finite_input->NumElements(1)
        ->Dim(3)
        ->Ids(non_finite_ids)
        ->Distances(non_finite_distances)
        ->Owner(false);
    auto finite_only = vsag::FilterDatasetByThreshold(non_finite_input, 1.0F, &allocator, 1);
    REQUIRE(finite_only->GetDim() == 1);
    REQUIRE(finite_only->GetIds()[0] == 8);
    REQUIRE(finite_only->GetDistances()[0] == 0.0F);
    finite_only.reset();
    REQUIRE(allocator.AllocatedBytes() == 0);

    allocator.SetAllocationLimit(sizeof(int64_t) * 2);
    REQUIRE_THROWS_AS(vsag::FilterDatasetByThreshold(input, 1.0F, &allocator), std::bad_alloc);
    REQUIRE(allocator.AllocatedBytes() == 0);
}

TEST_CASE("(PR) BruteForce Reasoning Found Verification", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;

    auto req = input.Request(10);

    auto baseline = index->SearchWithRequest(req);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() > 0);

    auto* ids = baseline.value()->GetIds();
    int64_t found_label = ids[0];

    req.expected_labels_ = {found_label};
    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("1/1") != std::string::npos);
    REQUIRE(reasoning.find("0 missed") != std::string::npos);
    SECTION("Range reasoning metadata matches request") {
        req.mode_ = vsag::SearchMode::RANGE_SEARCH;
        req.radius_ = 100.0F;
        req.limited_size_ = 10;
        auto range_result = index->SearchWithRequest(req);
        REQUIRE(range_result.has_value());
        REQUIRE(range_result.value()->GetDim() > 0);
        auto report = vsag::JsonType::Parse(range_result.value()->GetReasoning());
        REQUIRE(report["meta"]["search_mode"].GetString() == "range");
        REQUIRE(report["meta"]["topk"].GetInt() == -1);
    }
}

TEST_CASE("(PR) BruteForce Reasoning Multiple Labels Mixed", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;
    const auto& dataset = input.dataset;

    auto req = input.Request(10);

    auto baseline = index->SearchWithRequest(req);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() > 0);

    auto* ids = baseline.value()->GetIds();
    // Test with a label that is in the top-k result (should be found)
    // and a label from the dataset that is outside the top-k (should be
    // diagnosed as ef_too_small since BruteForce visits all vectors but
    // the top-k heap may evict it).
    int64_t found_label = ids[0];
    int64_t missed_label = dataset->base_->GetIds()[0];
    // Ensure missed_label is not in the top-10 result
    bool missed_in_result = false;
    for (int64_t i = 0; i < baseline.value()->GetDim(); ++i) {
        if (ids[i] == missed_label) {
            missed_in_result = true;
            break;
        }
    }
    if (missed_in_result) {
        // Pick a different label that is not in the result
        for (int64_t i = 0; i < dataset->base_->GetNumElements(); ++i) {
            missed_label = dataset->base_->GetIds()[i];
            missed_in_result = false;
            for (int64_t j = 0; j < baseline.value()->GetDim(); ++j) {
                if (ids[j] == missed_label) {
                    missed_in_result = true;
                    break;
                }
            }
            if (!missed_in_result) {
                break;
            }
        }
    }

    req.expected_labels_ = {found_label, missed_label};
    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("expected_analysis") != std::string::npos);
    // found_label should be found; missed_label may be found or missed
    // depending on the dataset. At minimum the report should be valid.
    if (!missed_in_result) {
        REQUIRE(reasoning.find("missed_targets") != std::string::npos);
    }
}

TEST_CASE("(PR) BruteForce Reasoning With Filter Rejection", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;
    const auto& dataset = input.dataset;

    // Use RejectAllFilter to guarantee that expected labels are rejected.
    // This makes the test deterministic: all expected labels will be
    // diagnosed as filter_rejected since RejectAllFilter rejects everything.
    int64_t target_label = dataset->base_->GetIds()[0];

    auto req = input.Request(5);
    req.enable_filter_ = true;
    req.filter_ = std::make_shared<fixtures::RejectAllFilter>();
    req.expected_labels_ = {target_label};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("expected_analysis") != std::string::npos);
    REQUIRE(reasoning.find("filter_rejected") != std::string::npos);
}

TEST_CASE("(PR) BruteForce Reasoning Does Not Affect Results", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;

    auto req_without = input.Request(10);

    auto result_without = index->SearchWithRequest(req_without);
    REQUIRE(result_without.has_value());
    REQUIRE(result_without.value()->GetDim() > 0);

    auto req_with = req_without;
    req_with.expected_labels_ = {result_without.value()->GetIds()[0]};

    auto result_with = index->SearchWithRequest(req_with);
    REQUIRE(result_with.has_value());
    REQUIRE(result_with.value()->GetDim() == result_without.value()->GetDim());

    auto dim_without = result_without.value()->GetDim();
    for (int64_t i = 0; i < dim_without; ++i) {
        REQUIRE(result_with.value()->GetIds()[i] == result_without.value()->GetIds()[i]);
        REQUIRE(result_with.value()->GetDistances()[i] ==
                result_without.value()->GetDistances()[i]);
    }
}

TEST_CASE("(PR) BruteForce Reasoning Empty Expected Labels", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;

    auto req = input.Request(5);
    req.expected_labels_ = {};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    // No reasoning analysis when expected_labels is empty
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);
}

TEST_CASE("(PR) BruteForce Reasoning No Output When Disabled", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;

    // When expected_labels is empty, reasoning is completely disabled:
    // no ReasoningContext is created, and the result should contain no
    // reasoning analysis. This is a deterministic check (no timing).
    auto req = input.Request(5);
    req.expected_labels_ = {};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);

    // Also verify that KnnSearch (which delegates to SearchWithRequest with
    // empty expected_labels) produces identical results with and without
    // the reasoning code path active.
    auto knn_result =
        index->KnnSearch(input.query, req.topk_, req.params_str_, vsag::BitsetPtr(nullptr));
    REQUIRE(knn_result.has_value());
    REQUIRE(knn_result.value()->GetDim() == result.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == knn_result.value()->GetIds()[i]);
    }
}

namespace {

struct BruteForceCustomDistanceInput {
    explicit BruteForceCustomDistanceInput(int64_t base_count) {
        using namespace fixtures;
        constexpr int64_t dim = 16;
        constexpr auto metric = "l2";
        const auto params =
            BruteForceTestIndex::GenerateBruteForceBuildParametersString(metric, dim, "fp32");
        index = TestIndex::TestFactory(BruteForceTestIndex::name, params, true);
        dataset = BruteForceTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
        TestIndex::TestBuildIndex(index, dataset, true);
    }

    vsag::IndexPtr index;
    fixtures::TestDatasetPtr dataset;
};

}  // namespace

TEST_CASE("(PR) BruteForce Custom Batch Distance", "[ft][bruteforce][custom_distance][pr]") {
    using namespace fixtures;

    const BruteForceCustomDistanceInput input(256);
    const auto& index = input.index;
    const auto& dataset = input.dataset;

    constexpr int64_t topk = 3;
    constexpr uint64_t callback_batch_size = 3;
    std::vector<int64_t> scored_ids;
    uint64_t max_batch_size = 0;
    vsag::SearchRequest request;
    request.topk_ = topk;
    request.distance_batch_size_ = callback_batch_size;
    request.enable_filter_ = true;
    request.filter_ = std::make_shared<EvenIdFilter>();
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t count, float* distances) {
        max_batch_size = std::max(max_batch_size, count);
        for (uint64_t i = 0; i < count; ++i) {
            scored_ids.push_back(ids[i]);
            distances[i] = static_cast<float>(ids[i]);
        }
    };

    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(max_batch_size == callback_batch_size);
    REQUIRE(result.value()->GetDim() == topk);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() == scored_ids.size());
    REQUIRE(statistics["distance_evaluations_by_backend"]["unknown"].GetUint64() ==
            scored_ids.size());
    REQUIRE_FALSE(statistics["complete"].GetBool());
    for (const auto id : scored_ids) {
        REQUIRE(id % 2 == 0);
    }

    std::vector<int64_t> expected_ids;
    for (int64_t i = 0; i < dataset->base_->GetNumElements(); ++i) {
        const auto id = dataset->base_->GetIds()[i];
        if (id % 2 == 0) {
            expected_ids.push_back(id);
        }
    }
    std::sort(expected_ids.begin(), expected_ids.end());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == expected_ids[i]);
        REQUIRE(result.value()->GetDistances()[i] == static_cast<float>(expected_ids[i]));
    }

    scored_ids.clear();
    request.filter_ = std::make_shared<RejectAllFilter>();
    auto rejected_result = index->SearchWithRequest(request);
    REQUIRE(rejected_result.has_value());
    REQUIRE(rejected_result.value()->GetDim() == 0);
    REQUIRE(scored_ids.empty());
    statistics = vsag::JsonType::Parse(rejected_result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() == 0);
    REQUIRE(statistics["distance_evaluations_by_backend"]["unknown"].GetUint64() == 0);
    REQUIRE(statistics["complete"].GetBool());
}

TEST_CASE("(PR) BruteForce Custom Batch Distance Validation",
          "[ft][bruteforce][custom_distance][pr]") {
    using namespace fixtures;

    const BruteForceCustomDistanceInput input(32);
    const auto& index = input.index;

    vsag::SearchRequest valid;
    valid.topk_ = 1;
    valid.distance_batch_size_ = 1;
    valid.distance_batch_func_ = [](const int64_t*, uint64_t count, float* distances) {
        std::fill(distances, distances + count, 0.0F);
    };

    auto request = valid;
    request.distance_batch_size_ = 0;
    auto invalid_batch_size = index->SearchWithRequest(request);
    REQUIRE_FALSE(invalid_batch_size.has_value());
    REQUIRE(invalid_batch_size.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request = valid;
    request.distance_batch_func_ = [](const int64_t*, uint64_t, float* distances) {
        distances[0] = std::numeric_limits<float>::quiet_NaN();
    };
    auto non_finite_score = index->SearchWithRequest(request);
    REQUIRE_FALSE(non_finite_score.has_value());
    REQUIRE(non_finite_score.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request = valid;
    request.topk_ = 0;
    auto invalid_topk = index->SearchWithRequest(request);
    REQUIRE_FALSE(invalid_topk.has_value());
    REQUIRE(invalid_topk.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request = valid;
    request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    request.radius_ = -1.0F;
    request.limited_size_ = -1;
    auto invalid_radius = index->SearchWithRequest(request);
    REQUIRE_FALSE(invalid_radius.has_value());
    REQUIRE(invalid_radius.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request.radius_ = 1.0F;
    request.limited_size_ = 0;
    auto invalid_limit = index->SearchWithRequest(request);
    REQUIRE_FALSE(invalid_limit.has_value());
    REQUIRE(invalid_limit.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("BruteForce dense native distance contract", "[distance_contract]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 64;
    constexpr int64_t query_count = 2;
    constexpr int64_t candidates_per_query = 3;
    constexpr int64_t topk = 2;
    constexpr int64_t missing_label = -999;
    for (const auto* quantizer : {"fp32", "sq8"}) {
        auto param =
            BruteForceTestIndex::GenerateBruteForceBuildParametersString("l2", dim, quantizer);
        auto created = vsag::Factory::CreateIndex("brute_force", param);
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
        int64_t candidates[] = {
            labels[1], missing_label, labels[0], labels[1], labels[0], missing_label};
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
            REQUIRE(batch.value()->GetValids()[0]);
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

TEST_CASE("BruteForce valid minus-one distance sorts before missing IDs", "[distance_contract]") {
    auto param =
        fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString("ip", 1, "fp32");
    auto created = vsag::Factory::CreateIndex("brute_force", param);
    REQUIRE(created.has_value());
    auto index = created.value();
    float vector = 2.0F;
    int64_t label = 42;
    auto data =
        vsag::Dataset::Make()->NumElements(1)->Dim(1)->Float32Vectors(&vector)->Ids(&label)->Owner(
            false);
    REQUIRE(index->Build(data).has_value());
    float query_value = 1.0F;
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(1)->Float32Vectors(&query_value)->Owner(false);
    auto single = index->CalcDistanceById(query, label);
    REQUIRE(single.has_value());
    REQUIRE(single.value() == -1.0F);
    int64_t candidates[] = {-999, label};
    auto top = index->CalcDistancesById(query, candidates, 2, true, 1);
    REQUIRE(top.has_value());
    REQUIRE(top.value()->GetIds()[0] == label);
    REQUIRE(top.value()->GetDistances()[0] == -1.0F);
    REQUIRE(top.value()->GetValids() != nullptr);
    REQUIRE(top.value()->GetValids()[0]);
}

TEST_CASE("BruteForce distance stays consistent during force removal",
          "[distance_contract][concurrent][brute_force]") {
    constexpr int64_t dim = 16;
    auto param =
        fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString("l2", dim, "fp32");
    auto made = vsag::Factory::CreateIndex("brute_force", param);
    REQUIRE(made.has_value());
    auto index = made.value();
    constexpr int64_t count = 512;
    std::vector<float> values(count * dim);
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i;
        for (int64_t j = 0; j < dim; ++j) values[i * dim + j] = static_cast<float>(i);
    }
    auto base = vsag::Dataset::Make()
                    ->Owner(false)
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(labels.data())
                    ->Float32Vectors(values.data());
    REQUIRE(index->Build(base).has_value());
    std::atomic<bool> start{false};
    std::atomic<bool> failed{false};
    std::thread reader([&] {
        while (!start.load()) std::this_thread::yield();
        for (int64_t pass = 0; pass < 8; ++pass) {
            for (int64_t i = 0; i < count; ++i) {
                auto distance = index->CalcDistanceById(values.data() + i * dim, labels[i]);
                // A label removed concurrently is reported as INVALID_ARGUMENT.
                if (!distance.has_value()) {
                    if (distance.error().type != vsag::ErrorType::INVALID_ARGUMENT) {
                        failed.store(true);
                    }
                } else if (distance.value() != 0.0F) {
                    failed.store(true);
                }
            }
        }
    });
    start.store(true);
    bool removed = true;
    for (int64_t i = 0; i < count; ++i) {
        auto result = index->Remove(labels[i], vsag::RemoveMode::FORCE_REMOVE);
        if (!result.has_value())
            removed = false;
    }
    reader.join();
    REQUIRE(removed);
    REQUIRE_FALSE(failed.load());
    REQUIRE(index->GetNumElements() == 0);
}
