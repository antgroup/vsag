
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

#include "hgraph_test_fixture.h"

namespace fixtures {

TestDatasetPool HGraphTestIndex::pool{};
fixtures::TempDir HGraphTestIndex::dir{"hgraph_test"};
uint64_t HGraphTestIndex::base_count = 600;
const std::string HGraphTestIndex::name = "hgraph";

std::string
HGraphTestIndex::GenerateHGraphBuildParametersString(const HGraphBuildParam& param) {
    std::string build_parameters_str;

    constexpr auto parameter_temp_reorder = R"(
    {{
        "dtype": "{}",
        "metric_type": "{}",
        "dim": {},
        "extra_info_size": {},
        "index_param": {{
            "use_reorder": {},
            "base_quantization_type": "{}",
            "max_degree": 96,
            "ef_construction": 500,
            "build_thread_count": {},
            "base_pq_dim": {},
            "precise_quantization_type": "{}",
            "precise_io_type": "{}",
            "precise_file_path": "{}",
            "graph_type": "{}",
            "graph_storage_type": "{}",
            "graph_iter_turn": 10,
            "neighbor_sample_rate": 0.3,
            "alpha": 1.2,
            "support_remove": {},
            "use_attribute_filter": {},
            "store_raw_vector": {},
            "support_duplicate": {},
            "graph_io_type": "{}",
            "graph_file_path": "{}",
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_query": {}
        }}
    }}
    )";

    constexpr auto parameter_temp_origin = R"(
    {{
        "dtype": "{}",
        "metric_type": "{}",
        "dim": {},
        "extra_info_size": {},
        "index_param": {{
            "base_quantization_type": "{}",
            "max_degree": 96,
            "base_pq_dim": {},
            "ef_construction": 500,
            "build_thread_count": {},
            "graph_type": "{}",
            "graph_storage_type": "{}",
            "graph_iter_turn": 10,
            "neighbor_sample_rate": 0.3,
            "alpha": 1.2,
            "support_remove": {},
            "use_attribute_filter": {},
            "store_raw_vector": {},
            "support_duplicate": {},
            "graph_io_type": "{}",
            "graph_file_path": "{}",
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_query": {}
        }}
    }}
    )";

    int pq_dim = param.dim;
    if (pq_dim % 2 == 0) {
        pq_dim /= 2;
    }

    auto strs = fixtures::SplitString(param.quantization_str, ',');
    std::string high_quantizer_str, precise_io_type = "block_memory_io";
    auto& base_quantizer_str = strs[0];
    uint32_t rabitq_num_bit_query = 32, rabitq_num_bit_base = 1;
    if (strs.size() > 1) {
        high_quantizer_str = strs[1];
        if (strs.size() > 2) {
            precise_io_type = strs[2];
        }
        if (strs.size() > 4 and base_quantizer_str == vsag::QUANTIZATION_TYPE_VALUE_RABITQ) {
            rabitq_num_bit_query = std::stoi(strs[3]);
            rabitq_num_bit_base = std::stoi(strs[4]);
        }
        build_parameters_str = fmt::format(parameter_temp_reorder,
                                           param.data_type,
                                           param.metric_type,
                                           param.dim,
                                           param.extra_info_size,
                                           true, /* reorder */
                                           base_quantizer_str,
                                           param.thread_count,
                                           pq_dim,
                                           high_quantizer_str,
                                           precise_io_type,
                                           dir.GenerateRandomFile(),
                                           param.graph_type,
                                           param.graph_storage,
                                           param.support_remove,
                                           param.use_attr_filter,
                                           param.store_raw_vector,
                                           param.support_duplicate,
                                           param.graph_io_type,
                                           param.graph_file_path,
                                           rabitq_num_bit_base,
                                           rabitq_num_bit_query);
    } else {
        build_parameters_str = fmt::format(parameter_temp_origin,
                                           param.data_type,
                                           param.metric_type,
                                           param.dim,
                                           param.extra_info_size,
                                           base_quantizer_str,
                                           pq_dim,
                                           param.thread_count,
                                           param.graph_type,
                                           param.graph_storage,
                                           param.support_remove,
                                           param.use_attr_filter,
                                           param.store_raw_vector,
                                           param.support_duplicate,
                                           param.graph_io_type,
                                           param.graph_file_path,
                                           param.rabitq_num_bit_base,
                                           param.rabitq_num_bit_query);
    }
    return build_parameters_str;
}

}  // namespace fixtures
