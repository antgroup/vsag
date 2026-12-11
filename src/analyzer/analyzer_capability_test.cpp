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

#include <memory>
#include <string>
#include <vector>

#include "algorithm/bruteforce/bruteforce.h"
#include "algorithm/hgraph/hgraph.h"
#include "algorithm/ivf/ivf.h"
#include "algorithm/pyramid/pyramid.h"
#include "algorithm/simq/simq.h"
#include "algorithm/sindi/sindi.h"
#include "algorithm/sindi_v2/sindi_v2.h"
#include "analyzer/analyzer.h"
#include "analyzer/hgraph_analyzer.h"
#include "analyzer/pyramid_analyzer.h"
#include "analyzer/simq_analyzer.h"
#include "analyzer/sindi_analyzer.h"
#include "index/index_impl.h"
#include "unittest.h"

namespace {

/// Checks the analysis contract of one index type:
/// - `SUPPORT_GET_STATS` / `SUPPORT_ANALYZE_INDEX_BY_SEARCH` are always advertised;
/// - `CreateAnalyzer` yields the expected analyzer (a dedicated one or `BasicIndexAnalyzer`);
/// - both entry points succeed and return the common `_analysis` metadata envelope.
template <typename T, typename AnalyzerType>
void
check_capability(const std::string& params, const vsag::IndexCommonParam& common) {
    vsag::IndexImpl<T> wrapper(vsag::JsonType::Parse(params), common);
    auto index = wrapper.GetInnerIndex();
    INFO("index type: " << index->GetName());

    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_STATS));
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_ANALYZE_INDEX_BY_SEARCH));

    vsag::AnalyzerParam analyzer_param(common.allocator_.get());
    analyzer_param.topk = 2;
    // `InnerIndexInterface::CreateAnalyzer` is the dispatch used by GetStats/AnalyzeIndexBySearch.
    REQUIRE(std::dynamic_pointer_cast<AnalyzerType>(index->CreateAnalyzer(analyzer_param)) !=
            nullptr);

    const auto stats = vsag::JsonType::Parse(wrapper.GetStats());
    INFO("stats: " << stats.Dump(2));
    REQUIRE(stats["_analysis"]["schema_version"].GetInt() == 1);
    REQUIRE(stats["_analysis"]["index_type"].GetString() == index->GetName());
    REQUIRE(stats["_analysis"]["analysis_type"].GetString() == "stats");
    REQUIRE(stats["_analysis"]["reference"].GetString() == "none");

    // An empty index is enough to exercise the entry point; it reports `not_applicable`.
    std::vector<float> query_data(static_cast<uint64_t>(common.dim_), 0.0F);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(common.dim_)
                     ->Float32Vectors(query_data.data())
                     ->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 2;
    request.params_str_ = "{}";
    const auto analysis = vsag::JsonType::Parse(wrapper.AnalyzeIndexBySearch(request));
    INFO("analysis: " << analysis.Dump(2));
    REQUIRE(analysis["_analysis"]["schema_version"].GetInt() == 1);
    REQUIRE(analysis["_analysis"]["index_type"].GetString() == index->GetName());
    REQUIRE(analysis["_analysis"]["analysis_type"].GetString() == "search");
    REQUIRE(analysis["_analysis"]["reference"].GetString() == "none");
}

vsag::IndexCommonParam
make_dense_common(const std::shared_ptr<vsag::Allocator>& allocator,
                  int64_t dim,
                  vsag::MetricType metric) {
    vsag::IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = dim;
    common.metric_ = metric;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    return common;
}

}  // namespace

TEST_CASE("Analysis capability flags and analyzers per index type", "[ut][analyzer][capability]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    SECTION("Dense index types with a dedicated analyzer") {
        auto common = make_dense_common(allocator, 8, vsag::MetricType::METRIC_TYPE_L2SQR);

        check_capability<vsag::HGraph, vsag::HGraphAnalyzer>(
            R"({"max_degree":16,"ef_construction":32,"base_quantization_type":"fp32",)"
            R"("build_thread_count":1})",
            common);
        check_capability<vsag::Pyramid, vsag::PyramidAnalyzer>(
            R"({"base_quantization_type":"fp32","max_degree":8,"ef_construction":16,)"
            R"("no_build_levels":[],"index_min_size":4})",
            common);
    }

    SECTION("Dense index types with the generic analyzer") {
        auto common = make_dense_common(allocator, 8, vsag::MetricType::METRIC_TYPE_L2SQR);

        check_capability<vsag::IVF, vsag::BasicIndexAnalyzer>(
            R"({"buckets_count":4,"base_quantization_type":"fp32"})", common);
        check_capability<vsag::BruteForce, vsag::BasicIndexAnalyzer>(
            R"({"base_quantization_type":"fp32"})", common);
    }

    SECTION("Sparse index types") {
        auto common = make_dense_common(allocator, 256, vsag::MetricType::METRIC_TYPE_IP);
        common.data_type_ = vsag::DataTypes::DATA_TYPE_SPARSE;

        check_capability<vsag::SINDI, vsag::SINDIAnalyzer>(
            R"({"term_id_limit":64,"window_size":10000,"doc_prune_ratio":0.0,)"
            R"("use_quantization":false,"use_reorder":false})",
            common);
        check_capability<vsag::SINDIV2, vsag::BasicIndexAnalyzer>(
            R"({"term_id_limit":64,"window_size":10000,"doc_prune_ratio":0.0,)"
            R"("use_quantization":false,"use_reorder":false,)"
            R"("term_io":{"type":"memory_io"},"rerank_io":{"type":"block_memory_io"}})",
            common);
    }

    SECTION("SIMQ") {
        auto common = make_dense_common(allocator, 8, vsag::MetricType::METRIC_TYPE_IP);
        check_capability<vsag::SIMQ, vsag::SIMQAnalyzer>(
            R"({"base_io_type":"memory_io","init_cluster_ratio":0.5,"max_cluster_size":8,)"
            R"("split_start_idx":4,"coarse_k":2,"rerank_k":4,"build_thread_count":1})",
            common);
    }
}
