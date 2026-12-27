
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
#include <catch2/catch_test_macros.hpp>
#include <set>
#include <string>
#include <vector>

#include "block_size_limit_guard.h"
#include "index/pyramid/pyramid_test_fixture.h"
#include "vsag/vsag.h"

namespace pyramid_test {

inline auto
MakeDenseDataset(const std::vector<std::array<float, 4>>& vectors,
                 const std::vector<int64_t>& ids,
                 const std::vector<std::string>& paths) -> vsag::DatasetPtr {
    REQUIRE(vectors.size() == ids.size());
    REQUIRE(vectors.size() == paths.size());

    auto dataset = vsag::Dataset::Make();
    auto* raw_vectors = new float[vectors.size() * 4];
    auto* raw_ids = new int64_t[ids.size()];
    auto* raw_paths = new std::string[paths.size()];

    for (size_t i = 0; i < vectors.size(); ++i) {
        std::copy(vectors[i].begin(), vectors[i].end(), raw_vectors + i * 4);
        raw_ids[i] = ids[i];
        raw_paths[i] = paths[i];
    }

    dataset->NumElements(static_cast<int64_t>(vectors.size()))
        ->Dim(4)
        ->Float32Vectors(raw_vectors)
        ->Ids(raw_ids)
        ->Paths(raw_paths)
        ->Owner(true);
    return dataset;
}

inline auto
MakeSingleQuery(const std::array<float, 4>& vector, const std::string& path) -> vsag::DatasetPtr {
    auto dataset = vsag::Dataset::Make();
    auto* raw_vector = new float[4];
    auto* raw_path = new std::string[1];

    std::copy(vector.begin(), vector.end(), raw_vector);
    raw_path[0] = path;

    dataset->NumElements(1)->Dim(4)->Float32Vectors(raw_vector)->Paths(raw_path)->Owner(true);
    return dataset;
}

inline auto
CollectIds(const vsag::DatasetPtr& result) -> std::set<int64_t> {
    std::set<int64_t> ids;
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        ids.insert(result->GetIds()[i]);
    }
    return ids;
}

using fixtures::BlockSizeLimitGuard;

// The reordered build scenarios share the same quantizer configuration.
inline void
ConfigureReorderedBuild(PyramidParam& build, bool use_reorder) {
    build.use_reorder = use_reorder;
    if (use_reorder) {
        build.base_quantization_type = "rabitq";
        build.precise_quantization_type = "fp32";
    }
}

inline void
CheckKnnFilterAndRange(const vsag::IndexPtr& index,
                       const fixtures::TestDatasetPtr& dataset,
                       const std::string& search_params,
                       float recall) {
    fixtures::TestIndex::TestKnnSearch(index, dataset, search_params, recall, true);
    fixtures::TestIndex::TestFilterSearch(index, dataset, search_params, recall, true);
    fixtures::TestIndex::TestRangeSearch(index, dataset, search_params, recall, 10, true);
}

inline void
CheckKnnFilterAndTwoRanges(const vsag::IndexPtr& index,
                           const fixtures::TestDatasetPtr& dataset,
                           const std::string& search_params,
                           float recall,
                           float smaller_range_recall) {
    CheckKnnFilterAndRange(index, dataset, search_params, recall);
    fixtures::TestIndex::TestRangeSearch(
        index, dataset, search_params, smaller_range_recall, 5, true);
}

inline void
CheckSingleAndMultiQueryDistances(const vsag::IndexPtr& index,
                                  const fixtures::TestDatasetPtr& dataset,
                                  float tolerance) {
    fixtures::TestIndex::TestCalcDistanceById(index, dataset, tolerance, true);
    fixtures::TestIndex::TestMultiQueryBatchCalcDistanceById(index, dataset, tolerance, true);
}

struct PyramidPathBuildInput {
    static constexpr auto name = "pyramid";

    PyramidPathBuildInput(const std::string& metric,
                          int64_t dim,
                          uint64_t count,
                          const PyramidParam& build)
        : build_params(
              fixtures::PyramidTestIndex::GeneratePyramidBuildParametersString(metric, dim, build)),
          metric(metric),
          dim(dim),
          count(count) {
    }

    vsag::IndexPtr
    Create() const {
        return fixtures::TestIndex::TestFactory(name, build_params, true);
    }

    fixtures::TestDatasetPtr
    MakeDataset() const {
        return fixtures::PyramidTestIndex::pool.GetDatasetAndCreate(
            dim, count, metric, /*with_path=*/true);
    }

    std::string build_params;
    std::string metric;
    int64_t dim;
    uint64_t count;
};

}  // namespace pyramid_test
