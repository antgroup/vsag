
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
#include <set>
#include <string>
#include <vector>

#include "vsag/vsag.h"

namespace pyramid_test {

struct MultiHierarchyFixture {
    static constexpr int64_t NUM = 4;
    static constexpr int64_t DIM = 4;

    std::vector<float> vectors = {
        1.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        1.0f,
    };
    std::vector<int64_t> ids = {100, 101, 102, 103};
    std::vector<std::string> site_paths = {"www/news", "www/sports", "www/news", "www/sports"};
    std::vector<std::string> cat_paths = {"tech/ai", "tech/web", "science/bio", "science/phys"};

    vsag::DatasetPtr
    make_base(int64_t first_row = 0, int64_t row_count = NUM) const {
        auto* rv = new float[row_count * DIM];
        auto* ri = new int64_t[row_count];
        auto* rs = new std::string[row_count];
        auto* rc = new std::string[row_count];
        std::copy_n(vectors.data() + first_row * DIM, row_count * DIM, rv);
        std::copy_n(ids.data() + first_row, row_count, ri);
        std::copy_n(site_paths.data() + first_row, row_count, rs);
        std::copy_n(cat_paths.data() + first_row, row_count, rc);
        auto ds = vsag::Dataset::Make();
        ds->NumElements(row_count)
            ->Dim(DIM)
            ->Float32Vectors(rv)
            ->Ids(ri)
            ->Paths("site", rs)
            ->Paths("cat", rc)
            ->Owner(true);
        return ds;
    }

    vsag::DatasetPtr
    make_query(const std::string& hierarchy, const std::string& path) {
        auto* qv = new float[DIM]{1.0f, 0.0f, 0.0f, 0.0f};
        auto* qp = new std::string[1]{path};
        auto ds = vsag::Dataset::Make();
        ds->NumElements(1)->Dim(DIM)->Float32Vectors(qv)->Paths(hierarchy, qp)->Owner(true);
        return ds;
    }

    static std::string
    search_param(const std::string& hierarchy) {
        return R"({"pyramid": {"ef_search": 100, "hierarchies": [")" + hierarchy + R"("]}})";
    }

    auto
    search(const std::shared_ptr<vsag::Index>& index,
           const std::string& hierarchy,
           const std::string& path,
           int64_t k = NUM) {
        auto query = make_query(hierarchy, path);
        return index->KnnSearch(query, k, search_param(hierarchy));
    }

    std::set<int64_t>
    search_ids(const std::shared_ptr<vsag::Index>& index,
               const std::string& hierarchy,
               const std::string& path,
               int64_t k = NUM) {
        auto result = search(index, hierarchy, path, k);
        REQUIRE(result.has_value());
        auto* rids = result.value()->GetIds();
        auto cnt = result.value()->GetDim();
        return std::set<int64_t>(rids, rids + cnt);
    }

    static std::string
    build_param(const std::string& graph_type = "nsw", bool use_reorder = false) {
        std::string reorder_str = use_reorder ? "true" : "false";
        std::string precise = use_reorder ? R"(, "precise_quantization_type": "fp32")" : "";
        std::string base_q = use_reorder ? "rabitq" : "fp32";
        return R"({
            "dtype": "float32", "metric_type": "l2", "dim": 4,
            "index_param": {
                "max_degree": 32, "alpha": 1.2,
                "graph_type": ")" +
               graph_type + R"(",
                "graph_iter_turn": 15, "neighbor_sample_rate": 0.2,
                "base_quantization_type": ")" +
               base_q + R"(",
                "use_reorder": )" +
               reorder_str + precise + R"(,
                "index_min_size": 0, "support_duplicate": false,
                "hierarchies": [
                    {"name": "site", "no_build_levels": [0]},
                    {"name": "cat", "no_build_levels": [0, 1]}
                ]
            }
        })";
    }

    static std::string
    build_reorder_stats_param(const std::string& precise_file_path, const std::string& graph_type) {
        return R"({
            "dtype": "float32", "metric_type": "l2", "dim": 4,
            "index_param": {
                "max_degree": 32, "alpha": 1.2,
                "graph_type": ")" +
               graph_type + R"(",
                "graph_iter_turn": 15, "neighbor_sample_rate": 0.2,
                "base_quantization_type": "rabitq",
                "base_io_type": "memory_io",
                "use_reorder": true,
                "precise_quantization_type": "fp32",
                "precise_io_type": "buffer_io",
                "precise_file_path": ")" +
               precise_file_path + R"(",
                "index_min_size": 0, "support_duplicate": false,
                "hierarchies": [
                    {"name": "site", "no_build_levels": [0]},
                    {"name": "cat", "no_build_levels": [0, 1]}
                ]
            }
        })";
    }
};

}  // namespace pyramid_test
