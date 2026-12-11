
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

#include "pyramid_test_fixture.h"

#include <fmt/format.h>
#include <fmt/ranges.h>

namespace fixtures {
TestDatasetPool PyramidTestIndex::pool{};
std::vector<int> PyramidTestIndex::dims = fixtures::get_common_used_dims(1);
std::vector<std::vector<int>> PyramidTestIndex::levels{{0, 1}, {0, 2}, {0, 1, 2}};
std::string
PyramidTestIndex::GeneratePyramidBuildParametersString(const std::string& metric_type,
                                                       int64_t dim,
                                                       const PyramidParam& param) {
    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "max_degree": 32,
            "alpha": 1.2,
            "graph_iter_turn": 15,
            "neighbor_sample_rate": 0.2,
            "no_build_levels": [{}],
            "graph_type": "{}",
            "base_quantization_type": "{}",
            "rabitq_bits_per_dim_base": {},
            "fast_encode_rabitq": {},
            "fast_encode_rabitq_rounds": 6,
            "precise_quantization_type": "{}",
            "use_reorder": {},
            "index_min_size": 28{},
            "support_duplicate": {}
        }}
    }}
    )";
    const auto root_graph_parameter =
        param.root_graph_type.has_value()
            ? fmt::format(",\n            \"root_graph_type\": \"{}\"", *param.root_graph_type)
            : "";
    const auto graph_storage_parameter =
        param.graph_storage_type.has_value()
            ? fmt::format(",\n            \"graph_storage_type\": \"{}\"",
                          *param.graph_storage_type)
            : "";
    auto build_parameters_str = fmt::format(parameter_temp,
                                            metric_type,
                                            dim,
                                            fmt::join(param.no_build_levels, ","),
                                            param.graph_type,
                                            param.base_quantization_type,
                                            param.rabitq_bits_per_dim_base,
                                            param.fast_encode_rabitq,
                                            param.precise_quantization_type,
                                            param.use_reorder,
                                            root_graph_parameter + graph_storage_parameter,
                                            param.support_duplicate);
    return build_parameters_str;
}

std::string
PyramidTestIndex::GeneratePyramidSearchParametersString(int64_t ef_search, double timeout_ms) {
    return fmt::format(search_param_tmp, ef_search, timeout_ms);
}

}  // namespace fixtures
