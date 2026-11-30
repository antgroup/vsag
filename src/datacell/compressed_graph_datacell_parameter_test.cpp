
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

#include "compressed_graph_datacell_parameter.h"

#include "graph_datacell_parameter.h"
#include "inner_string_params.h"
#include "parameter_test.h"
#include "sparse_graph_datacell_parameter.h"
#include "unittest.h"

namespace vsag {

TEST_CASE("CompressedGraphDatacellParameter ToJson Test",
          "[ut][CompressedGraphDatacellParameter]") {
    std::string param_str = R"(
        {
            "max_degree": 100,
            "graph_storage_type": "compressed"
        }
        )";
    auto param = std::make_shared<CompressedGraphDatacellParameter>();
    auto json = JsonType::Parse(param_str);
    param->FromJson(json);
    ParameterTest::TestToJson(param);
}

TEST_CASE("Graph codecs preserve nondefault shared options on round trip",
          "[ut][DataCellParameter]") {
    for (const auto kind : {GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT,
                            GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_COMPRESSED,
                            GraphStorageTypes::GRAPH_STORAGE_TYPE_SPARSE}) {
        CAPTURE(static_cast<int>(kind));
        JsonType input;
        input[GRAPH_PARAM_MAX_DEGREE_KEY].SetUint64(40);
        input[SUPPORT_DUPLICATE].SetBool(true);
        input[HGRAPH_USE_REVERSE_EDGES_KEY].SetBool(true);
        if (kind == GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT) {
            input[IO_PARAMS_KEY][TYPE_KEY].SetString(IO_TYPE_VALUE_MEMORY_IO);
            input[GRAPH_PARAM_INIT_MAX_CAPACITY_KEY].SetUint64(123);
        }
        const bool removable = kind != GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_COMPRESSED;
        if (removable) {
            input[HGRAPH_SUPPORT_REMOVE].SetBool(true);
            input[HGRAPH_REMOVE_FLAG_BIT].SetInt(5);
        }
        const auto original = GraphInterfaceParameter::GetGraphParameterByJson(kind, input);
        const auto output = original->ToJson();
        const auto restored = GraphInterfaceParameter::GetGraphParameterByJson(kind, output);
        REQUIRE(restored->graph_storage_type_ == kind);
        REQUIRE(restored->max_degree_ == 40);
        REQUIRE(restored->support_duplicate_);
        REQUIRE(restored->use_reverse_edges_);
        REQUIRE(original->CheckCompatibility(restored));
        if (removable) {
            const auto options = std::dynamic_pointer_cast<RemovableGraphParameter>(restored);
            REQUIRE(options != nullptr);
            REQUIRE(options->support_remove_);
            REQUIRE(options->remove_flag_bit_ == 5);
            options->remove_flag_bit_ = 6;
            REQUIRE_FALSE(original->CheckCompatibility(restored));
        } else {
            REQUIRE_FALSE(output.Contains(HGRAPH_SUPPORT_REMOVE));
            REQUIRE_FALSE(output.Contains(HGRAPH_REMOVE_FLAG_BIT));
            restored->use_reverse_edges_ = false;
            REQUIRE_FALSE(original->CheckCompatibility(restored));
        }
        if (kind == GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT) {
            REQUIRE(output[GRAPH_PARAM_INIT_MAX_CAPACITY_KEY].GetUint64() == 123);
        }
    }
}

}  // namespace vsag
