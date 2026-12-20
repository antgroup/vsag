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

#include "rabitq_test_fixture.h"

#include <fmt/format.h>

namespace fixtures {

const std::string HGraphRaBitQSplitTestIndex::name = "hgraph";
fixtures::TempDir HGraphRaBitQSplitTestIndex::dir{"hgraph_rabitq_split"};
TestDatasetPool HGraphRaBitQSplitTestIndex::pool{};

std::string
HGraphRaBitQSplitTestIndex::GenerateBuildParam(const std::string& metric_type,
                                               int64_t dim,
                                               const std::string& base_io_type,
                                               const std::string& supplement_io_type,
                                               uint32_t rabitq_filter_bits,
                                               uint32_t rabitq_supplement_bits,
                                               bool fast_encode_rabitq) {
    constexpr auto temp_with_supplement = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "base_io_type": "{}",
            "base_supplement_io_type": "{}",
            "base_file_path": "{}",
            "use_reorder": true,
            "build_by_base": true,
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_precise": {},
            "rabitq_error_rate": 1.9,
            "fast_encode_rabitq": {},
            "max_degree": 32,
            "ef_construction": 200,
            "graph_storage_type": "compressed"
        }}
    }})";
    constexpr auto temp_without_supplement = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "base_io_type": "{}",
            "base_file_path": "{}",
            "use_reorder": true,
            "build_by_base": true,
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_precise": {},
            "rabitq_error_rate": 1.9,
            "fast_encode_rabitq": {},
            "max_degree": 32,
            "ef_construction": 200,
            "graph_storage_type": "compressed"
        }}
    }})";
    if (supplement_io_type.empty()) {
        return fmt::format(temp_without_supplement,
                           metric_type,
                           dim,
                           base_io_type,
                           dir.GenerateRandomFile(),
                           rabitq_filter_bits,
                           rabitq_supplement_bits,
                           fast_encode_rabitq);
    }
    return fmt::format(temp_with_supplement,
                       metric_type,
                       dim,
                       base_io_type,
                       supplement_io_type,
                       dir.GenerateRandomFile(),
                       rabitq_filter_bits,
                       rabitq_supplement_bits,
                       fast_encode_rabitq);
}

vsag::JsonType
FusedSplitBuildConfig(const std::string& metric,
                      int64_t dim,
                      uint32_t filter_bits,
                      uint32_t supplement_bits,
                      int64_t build_threads,
                      const std::string& graph_type) {
    auto param_json =
        vsag::JsonType::Parse(fixtures::HGraphRaBitQSplitTestIndex::GenerateBuildParam(
            metric, dim, "memory_io", "", filter_bits, supplement_bits));
    param_json["index_param"]["graph_io_type"].SetString("memory_io");
    param_json["index_param"]["graph_storage_type"].SetString("flat");
    if (!graph_type.empty()) {
        param_json["index_param"]["graph_type"].SetString(graph_type);
    }
    param_json["index_param"]["reorder_source"].SetString("base");
    param_json["index_param"]["rabitq_fused_datacell"].SetBool(true);
    param_json["index_param"]["rabitq_use_fht"].SetBool(true);
    param_json["index_param"]["store_raw_vector"].SetBool(false);
    param_json["index_param"]["use_mci"].SetBool(false);
    param_json["index_param"]["build_thread_count"].SetInt(build_threads);
    return param_json;
}

}  // namespace fixtures
