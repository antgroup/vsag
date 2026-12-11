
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

#include <optional>

#include "block_size_limit_guard.h"
#include "hgraph_test_matrix.h"

namespace fixtures::hgraph_scenario {

// Keep the HGraph build scenarios' existing 2 MiB default.
class HGraphBuildBlockLimit {
private:
    BlockSizeLimitGuard guard_{2ULL * 1024 * 1024};
};

struct HGraphBuildInput {
    fixtures::HGraphTestIndex::HGraphBuildParam build;
    uint64_t base_count;

    vsag::IndexPtr
    Create(const std::string& name) const {
        return fixtures::TestIndex::TestFactory(
            name, fixtures::HGraphTestIndex::GenerateHGraphBuildParametersString(build), true);
    }

    fixtures::TestDatasetPtr
    MakeDataset() const {
        return fixtures::HGraphTestIndex::pool.GetDatasetAndCreate(build.dim,
                                                                   base_count,
                                                                   build.metric_type,
                                                                   /*with_path=*/false,
                                                                   /*valid_ratio=*/0.8,
                                                                   build.extra_info_size);
    }
};

struct HGraphCaseBuildConfig {
    std::optional<std::string> graph_type;
    std::optional<std::string> graph_storage;
    bool support_remove{false};
    bool use_attr_filter{false};
    bool store_raw_vector{false};
    std::optional<int> thread_count;

    void
    Apply(HGraphTestIndex::HGraphBuildParam& build) const {
        if (graph_type) {
            build.graph_type = *graph_type;
        }
        if (graph_storage) {
            build.graph_storage = *graph_storage;
        }
        if (support_remove) {
            build.support_remove = true;
        }
        if (use_attr_filter) {
            build.use_attr_filter = true;
        }
        if (store_raw_vector) {
            build.store_raw_vector = true;
        }
        if (thread_count) {
            build.thread_count = *thread_count;
        }
    }
};

template <typename Cases, typename Fn>
void
ForEachHGraphCase(const fixtures::HGraphResourcePtr& resource,
                  const Cases& test_cases,
                  const HGraphCaseBuildConfig& config,
                  Fn&& fn) {
    for (const auto& metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (const auto& [base_quantization_str, recall] : test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (fixtures::HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                config.Apply(input.build);
                fn(input, recall);
            }
        }
    }
}

inline void
TestHGraphBuildAndGeneral(const HGraphTestIndexPtr& test_index,
                          const HGraphResourcePtr& resource,
                          const HGraphCaseBuildConfig& config,
                          bool export_ids = false) {
    const auto search_param = fmt::format(search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource, resource->test_cases, config, [&](const HGraphBuildInput& input, float recall) {
            const HGraphBuildBlockLimit block_size;
            auto index = input.Create(test_index->name);
            auto dataset = input.MakeDataset();
            TestIndex::TestBuildIndex(index, dataset, true);
            if (export_ids) {
                TestIndex::TestExportIDs(index, dataset);
            }
            HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
        });
}

}  // namespace fixtures::hgraph_scenario

#define HGRAPH_DAILY_CASE(title, tags, helper)                                               \
    TEST_CASE("(Daily) " title, tags "[daily]") {                                            \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>();                     \
        auto resource =                                                                      \
            test_index->GetResource(false, fixtures::budget::CurrentCaseIdentity(__FILE__)); \
        helper(test_index, resource);                                                        \
    }

#define HGRAPH_PIPNN_PR_CASE(title, tags, helper)                                          \
    TEST_CASE("(PR) " title " PiPNN", tags "[pipnn][pr]") {                                \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>();                   \
        auto resource =                                                                    \
            test_index->GetPiPNNResource(fixtures::budget::CurrentCaseIdentity(__FILE__)); \
        helper(test_index, resource);                                                      \
    }

#define HGRAPH_PR_DAILY_CASE(title, tags, helper)                                           \
    TEST_CASE("(PR) " title, tags "[pr]") {                                                 \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>();                    \
        auto resource =                                                                     \
            test_index->GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__)); \
        helper(test_index, resource);                                                       \
    }                                                                                       \
    HGRAPH_DAILY_CASE(title, tags, helper)

#define HGRAPH_PR_DAILY_CASE_WITH_PIPNN(title, tags, helper) \
    HGRAPH_PR_DAILY_CASE(title, tags, helper)                \
    HGRAPH_PIPNN_PR_CASE(title, tags, helper)

#define HGRAPH_TIERED_PR_DAILY_CASE_WITH_PIPNN(title, tags, helper)                             \
    TEST_CASE("(PR) " title, tags "[pr][test_tier]") {                                          \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>();                        \
        auto resource = fixtures::hgraph_test_matrix::GetHGraphPrQuantizerTier(                 \
            fixtures::budget::CurrentCaseIdentity(__FILE__), false);                            \
        helper(test_index, resource);                                                           \
    }                                                                                           \
    TEST_CASE(title " PR quantizer extension", tags "[test_tier][nightly_matrix]") {            \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>();                        \
        auto identity = fixtures::budget::CurrentCaseIdentity(__FILE__);                        \
        identity.name = "(PR) " title;                                                          \
        auto resource = fixtures::hgraph_test_matrix::GetHGraphPrQuantizerTier(identity, true); \
        helper(test_index, resource);                                                           \
    }                                                                                           \
    HGRAPH_DAILY_CASE(title, tags, helper)                                                      \
    HGRAPH_PIPNN_PR_CASE(title, tags, helper)
