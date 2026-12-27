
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

#pragma once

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
#include "block_size_limit_guard.h"
#include "build_and_search.h"
#include "framework/test_budget_context.h"
#include "functest.h"
#include "simd/fp32_simd.h"
#include "storage/serialization_tags.h"
#include "storage/serialization_template_test.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/engine.h"

namespace fixtures {

inline constexpr const char* ivf_search_param_tmp = R"(
        {{
            "ivf": {{
                "scan_buckets_count": {},
                "factor": 4.0,
                "first_order_scan_ratio": 1.0
            }}
        }})";

class IVFTestResource {
public:
    std::vector<int> dims;
    std::vector<std::pair<std::string, float>> test_cases;
    std::vector<std::string> metric_types;
    std::vector<std::string> train_types;
    uint64_t base_count;
};
using IVFResourcePtr = std::shared_ptr<IVFTestResource>;

uint64_t
IVFBudgetTrainingIterations(const std::string& name,
                            const std::string& train_type,
                            const std::string& quantizer);

class IVFTestIndex : public fixtures::TestIndex {
public:
    static std::string
    GenerateIVFBuildParametersString(const std::string& metric_type,
                                     int64_t dim,
                                     const std::string& quantization_str = "sq8",
                                     int buckets_count = 210,
                                     const std::string& train_type = "kmeans",
                                     bool use_residual = false,
                                     int buckets_per_data = 1,
                                     bool use_attr_filter = false,
                                     int thread_count = 1,
                                     int64_t sample_count = 10000L);

    static IVFResourcePtr
    GetResource(bool sample, const std::string& source_file);

    static std::string
    GenerateGNOIMIBuildParametersString(const std::string& metric_type,
                                        int64_t dim,
                                        const std::string& quantization_str = "sq8",
                                        int first_order_buckets_count = 15,
                                        int second_order_buckets_count = 15,
                                        const std::string& train_type = "kmeans",
                                        bool use_residual = false,
                                        int buckets_per_data = 1,
                                        int thread_count = 1);
    static void
    TestGeneral(const IndexPtr& index,
                const TestDatasetPtr& dataset,
                const std::string& search_param,
                float recall);

    static TestDatasetPool pool;

    static fixtures::TempDir dir;

    static const std::string name;

    constexpr static uint64_t base_count = 800;

    static const std::vector<std::pair<std::string, float>> all_test_cases;
};

struct IVFDenseBuildInput {
    static constexpr int32_t default_bucket_count = 300;
    const std::string& metric;
    int64_t dim;
    const std::string& training;
    const std::string& quantizer;
    uint64_t base_count;
    int32_t bucket_count = default_bucket_count;

    vsag::IndexPtr
    Create(bool residual = false, int build_threads = 1, int buckets_per_data = 1) const {
        return fixtures::IVFTestIndex::TestFactory(
            fixtures::IVFTestIndex::name,
            BuildParameters(residual, build_threads, buckets_per_data),
            true);
    }

    std::string
    BuildParameters(bool residual = false, int build_threads = 1, int buckets_per_data = 1) const {
        using namespace fixtures;
        return IVFTestIndex::GenerateIVFBuildParametersString(metric,
                                                              dim,
                                                              quantizer,
                                                              bucket_count,
                                                              training,
                                                              residual,
                                                              buckets_per_data,
                                                              false,
                                                              build_threads);
    }

    fixtures::TestDatasetPtr
    MakeDataset() const {
        return fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    }

    int32_t
    ScanBuckets(int32_t minimum) const {
        return std::max(minimum, std::min(bucket_count, static_cast<int32_t>(dim / 4)));
    }
};

using IVFTestIndexPtr = std::shared_ptr<IVFTestIndex>;

}  // namespace fixtures

#define IVF_PR_DAILY_CASE(title, tags, helper)                                \
    TEST_CASE("(PR) " title, tags "[pr]") {                                   \
        auto resource = fixtures::IVFTestIndex::GetResource(true, __FILE__);  \
        helper(resource);                                                     \
    }                                                                         \
    TEST_CASE("(Daily) " title, tags "[daily]") {                             \
        auto resource = fixtures::IVFTestIndex::GetResource(false, __FILE__); \
        helper(resource);                                                     \
    }
