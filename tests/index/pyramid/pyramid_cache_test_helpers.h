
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
#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <string>
#include <vector>

#include "vsag/vsag.h"

namespace pyramid_test {

inline auto
MakePyramidCacheDataset(int64_t count,
                        int64_t dim,
                        const std::vector<float>& vectors,
                        const std::vector<int64_t>& ids,
                        const std::vector<std::string>& paths,
                        const std::vector<std::string>& source_ids) -> vsag::DatasetPtr {
    REQUIRE(vectors.size() == static_cast<size_t>(count * dim));
    REQUIRE(ids.size() == static_cast<size_t>(count));
    REQUIRE(paths.size() == static_cast<size_t>(count));
    REQUIRE(source_ids.size() == static_cast<size_t>(count));

    auto dataset = vsag::Dataset::Make();
    auto raw_vectors = std::make_unique<float[]>(count * dim);
    auto raw_ids = std::make_unique<int64_t[]>(count);
    auto raw_paths = std::make_unique<std::string[]>(count);
    auto raw_source_ids = std::make_unique<std::string[]>(count);

    std::copy(vectors.begin(), vectors.end(), raw_vectors.get());
    std::copy(ids.begin(), ids.end(), raw_ids.get());
    std::copy(paths.begin(), paths.end(), raw_paths.get());
    std::copy(source_ids.begin(), source_ids.end(), raw_source_ids.get());

    dataset->NumElements(count)
        ->Dim(dim)
        ->Float32Vectors(raw_vectors.get())
        ->Ids(raw_ids.get())
        ->Paths(raw_paths.get())
        ->SourceID(raw_source_ids.get())
        ->Owner(true);
    raw_vectors.release();
    raw_ids.release();
    raw_paths.release();
    raw_source_ids.release();
    return dataset;
}

inline auto
MakePyramidCacheQuery(int64_t dim, const std::vector<float>& query, const std::string& path)
    -> vsag::DatasetPtr {
    REQUIRE(query.size() == static_cast<size_t>(dim));
    auto dataset = vsag::Dataset::Make();
    auto raw_query_vec = std::make_unique<float[]>(dim);
    std::copy(query.begin(), query.end(), raw_query_vec.get());
    auto raw_paths = std::make_unique<std::string[]>(1);
    raw_paths[0] = path;
    dataset->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(raw_query_vec.get())
        ->Paths(path.empty() ? nullptr : raw_paths.get())
        ->Owner(true);
    raw_query_vec.release();
    if (!path.empty()) {
        raw_paths.release();
    }
    return dataset;
}

}  // namespace pyramid_test
