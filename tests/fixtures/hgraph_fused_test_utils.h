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

#include <memory>

#include "algorithm/hgraph/hgraph.h"
#include "index/index_impl.h"

namespace vsag::test {

// Legacy snapshot variants must exercise the stored-parameter parser without
// registering their layout fields as public HGraph build options.
inline HGraphParameterPtr
parse_stored_fused_param(JsonType config, const IndexCommonParam& common) {
    JsonType layout;
    for (const auto* key : {HGRAPH_RABITQ_FUSED_PCA_TYPE_KEY,
                            HGRAPH_RABITQ_FUSED_PCA_DIM_KEY,
                            HGRAPH_RABITQ_FUSED_GRAPH_STORAGE_KEY,
                            HGRAPH_RABITQ_FUSED_GRAPH_REORDER_KEY,
                            HGRAPH_RABITQ_FUSED_CSR_BUFFER_SIZE_KEY}) {
        if (config.Contains(key)) {
            layout[key].SetJson(config[key]);
            config.Erase(key);
        }
    }
    auto stored = HGraph::map_hgraph_param(config);
    if (layout.IsObject()) {
        stored.UpdateJson(layout);
    }
    auto param = std::make_shared<HGraphParameter>();
    param->data_type = common.data_type_;
    param->FromJson(stored);
    return param;
}

inline std::shared_ptr<IndexImpl<HGraph>>
make_stored_fused_index(const JsonType& config, const IndexCommonParam& common) {
    auto graph = std::make_shared<HGraph>(parse_stored_fused_param(config, common), common);
    return std::make_shared<IndexImpl<HGraph>>(graph, common);
}

}  // namespace vsag::test
