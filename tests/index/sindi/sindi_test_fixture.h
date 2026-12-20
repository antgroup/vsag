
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

#include "test_index.h"

namespace fixtures {

struct SINDIParam {
    bool use_reorder = true;
    float doc_prune_ratio = 0.0;
    int window_size = 10000;
    bool deserialize_without_footer = false;
    bool deserialize_without_buffer = false;
    int term_id_limit = 2000;
    std::string sparse_value_quant_type = "fp32";
    bool remap_term_ids = false;
};

class SINDITestIndex : public fixtures::TestIndex {
public:
    static TestDatasetPool pool;
    constexpr static uint64_t base_count = 1000;
    constexpr static const char* search_param = R"(
        {
            "sindi":
            {
                "n_candidate": 20,
                "query_prune_ratio": 0.0,
                "term_prune_ratio": 0.0
            }
        })";

    static std::string
    GenerateBuildParameter(const SINDIParam& param) {
        constexpr static const char* build_param_template = R"(
        {{
            "dim": 16,
            "dtype": "sparse",
            "metric_type": "ip",
            "index_param": {{
                "use_reorder": {},
                "doc_prune_ratio": {},
                "window_size": {},
                "term_id_limit": {},
                "deserialize_without_footer": {},
                "deserialize_without_buffer": {},
                "use_quantization": {},
                "remap_term_ids": {}
            }}
        }})";
        return fmt::format(build_param_template,
                           param.use_reorder,
                           param.doc_prune_ratio,
                           param.window_size,
                           param.term_id_limit,
                           param.deserialize_without_footer,
                           param.deserialize_without_buffer,
                           param.sparse_value_quant_type == "fp16"
                               ? R"("fp16")"
                               : (param.sparse_value_quant_type == "sq8" ? "true" : "false"),
                           param.remap_term_ids);
    }

    static std::string
    GenerateSearchParameter(float query_prune_ratio) {
        constexpr static const char* search_param_template = R"(
        {{
            "sindi":
            {{
                "n_candidate": 20,
                "query_prune_ratio": {},
                "term_prune_ratio": 0.0
            }}
        }})";
        return fmt::format(search_param_template, query_prune_ratio);
    }
};

vsag::DatasetPtr
BorrowFirstSparseQuery(const vsag::DatasetPtr& base);

}  // namespace fixtures
