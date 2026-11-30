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

#include "lazy_hgraph_parameter.h"

#include <fmt/format.h>

#include "impl/logger/logger.h"
#include "inner_string_params.h"
#include "vsag/constants.h"

namespace vsag {

namespace {
const char* const LAZY_HGRAPH_TRANSITION_THRESHOLD = "transition_threshold";
}  // namespace

const char* const LazyHGraphParameter::kGraphKey = "hgraph";
const char* const LazyHGraphParameter::kFlatKey = "flat";

uint64_t
LazyHGraphParameter::ReadTransitionThreshold(const JsonType& json) {
    if (not json.Contains(LAZY_HGRAPH_TRANSITION_THRESHOLD)) {
        return kDefaultTransitionThreshold;
    }
    const auto threshold_json = json[LAZY_HGRAPH_TRANSITION_THRESHOLD];
    CHECK_ARGUMENT(threshold_json.IsNumberInteger(),
                   "lazy_hgraph transition_threshold must be an integer");
    if (threshold_json.IsNumberUnsigned()) {
        const auto threshold_value = threshold_json.GetUint64();
        CHECK_ARGUMENT(threshold_value > 0, "lazy_hgraph transition_threshold must be positive");
        return threshold_value;
    }
    const auto threshold_value = threshold_json.GetInt();
    CHECK_ARGUMENT(threshold_value > 0, "lazy_hgraph transition_threshold must be positive");
    return static_cast<uint64_t>(threshold_value);
}

void
LazyHGraphParameter::FromJson(const JsonType& json) {
    InnerIndexParameter::FromJson(json);
    CHECK_ARGUMENT(
        json.Contains(LAZY_HGRAPH_TRANSITION_THRESHOLD),
        fmt::format("lazy_hgraph parameters must contain {}", LAZY_HGRAPH_TRANSITION_THRESHOLD));
    CHECK_ARGUMENT(json.Contains(kGraphKey),
                   fmt::format("lazy_hgraph parameters must contain {}", kGraphKey));
    CHECK_ARGUMENT(json.Contains(kFlatKey),
                   fmt::format("lazy_hgraph parameters must contain {}", kFlatKey));

    this->transition_threshold = ReadTransitionThreshold(json);
    this->graph_param = std::make_shared<HGraphParameter>();
    this->graph_param->FromJson(json[kGraphKey]);
    this->flat_param = std::make_shared<BruteForceParameter>();
    this->flat_param->FromJson(json[kFlatKey]);
}

JsonType
LazyHGraphParameter::ToJson() const {
    return BuildConfig(
        transition_threshold, flat_param, graph_param, InnerIndexParameter::ToJson());
}

JsonType
LazyHGraphParameter::BuildConfig(uint64_t threshold,
                                 const ParamPtr& flat,
                                 const ParamPtr& graph,
                                 JsonType json) {
    json[TYPE_KEY].SetString(INDEX_LAZY_HGRAPH);
    json[LAZY_HGRAPH_TRANSITION_THRESHOLD].SetUint64(threshold);
    json[kGraphKey].SetJson(graph->ToJson());
    json[kFlatKey].SetJson(flat->ToJson());
    return json;
}

bool
LazyHGraphParameter::CheckCompatibility(const ParamPtr& other) const {
    if (not InnerIndexParameter::CheckCompatibility(other)) {
        return false;
    }
    auto lazy_param = std::dynamic_pointer_cast<LazyHGraphParameter>(other);
    if (not lazy_param) {
        logger::error(
            "LazyHGraphParameter::CheckCompatibility: "
            "other parameter is not a LazyHGraphParameter");
        return false;
    }
    return this->transition_threshold == lazy_param->transition_threshold and
           this->flat_param->CheckCompatibility(lazy_param->flat_param) and
           this->graph_param->CheckCompatibility(lazy_param->graph_param);
}

}  // namespace vsag
