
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

#include "framework/daily_test_plan.h"
#include "sindi_test_fixture.h"

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex, "SINDI Analyze", "[ft][analyze][sindi]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
    param.use_reorder = DAILY_GENERATE(true, false);
    param.sparse_value_quant_type = DAILY_GENERATE("fp32", "sq8", "fp16");
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory(param.Name(), build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == param.Type());
    TestBuildIndex(index, dataset, true);

    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats.Contains("total_count"));
    REQUIRE(stats.Contains("window_count"));
    REQUIRE(stats.Contains("active_term_count"));
    REQUIRE(stats.Contains("posting_length_distribution"));
    REQUIRE(stats.Contains("mean_doc_retained"));
    REQUIRE(stats.Contains("recall_base"));

    constexpr int64_t analysis_query_count = 5;
    constexpr int64_t analysis_topk = 10;
    constexpr float query_prune_ratio = 0.2F;
    REQUIRE(dataset->query_->GetNumElements() >= analysis_query_count);
    auto queries = vsag::Dataset::Make();
    queries->NumElements(analysis_query_count)
        ->Dim(dataset->query_->GetDim())
        ->SparseVectors(dataset->query_->GetSparseVectors())
        ->Owner(false);
    vsag::SearchRequest request;
    request.topk_ = analysis_topk;
    request.params_str_ = GenerateSearchParameter(query_prune_ratio);
    request.query_ = queries;
    auto analyze = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));

    REQUIRE(analyze.Contains("recall_query"));
    REQUIRE(analyze.Contains("time_cost_query"));
    REQUIRE(analyze.Contains("postings_scanned"));
    REQUIRE(analyze.Contains("doc_prune_recall"));
    if (param.sparse_value_quant_type == "sq8") {
        REQUIRE(analyze.Contains("quantization_recall"));
    }
}
