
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

#include <optional>

#include "ivf_case_matrix.h"

namespace fixtures {

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex, "IVF GetStatus", "[ft][ivf]") {
    auto test_index = std::make_shared<fixtures::IVFTestIndex>();
    auto resource = test_index->GetResource(true, __FILE__);
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                    metric_type, dim, base_quantization_str, 300);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset =
                    IVFTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                INFO(index->GetStats());
                vsag::SearchRequest request;
                request.topk_ = 100;
                request.params_str_ = fmt::format(fixtures::ivf_search_param_tmp, 200);
                constexpr int64_t sample_count = 10;
                REQUIRE(dataset->query_->GetNumElements() >= sample_count);
                // Borrow the first rows without mutating the pooled query descriptor.
                request.query_ = vsag::Dataset::Make()
                                     ->NumElements(sample_count)
                                     ->Dim(dataset->query_->GetDim())
                                     ->Float32Vectors(dataset->query_->GetFloat32Vectors())
                                     ->Owner(false);
                INFO(index->AnalyzeIndexBySearch(request));
                request.params_str_ = "default";
                const auto default_analysis =
                    vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
                REQUIRE(default_analysis["_analysis"]["analysis_type"].GetString() == "search");
                REQUIRE(default_analysis["_analysis"]["sample_count"].GetInt() == sample_count);
            }
        }
    }
}

}  // namespace fixtures
