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

#include "algorithm/hgraph/hgraph_parameter.h"
#include "algorithm/lazy_index/lazy_parameter.h"
#include "index_common_param.h"

namespace vsag {

DEFINE_POINTER(LazyHGraphParameter);

class LazyHGraphParameter : public LazyParameter {
public:
    LazyHGraphParameter() = default;

    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    bool
    CheckCompatibility(const ParamPtr& other) const override;

public:
    HGraphParameterPtr graph_param{nullptr};
};

// Map the fixed exact flat storage and target HGraph parameters without a wrapper JSON roundtrip.
// Preserve legacy canonicalization for configurations whose parameter JSON may be lossy.
LazyHGraphParameterPtr
MapLazyHGraphBackends(const JsonType& hgraph_json,
                      uint64_t threshold,
                      const IndexCommonParam& common_param,
                      bool preserve_legacy_roundtrip);

}  // namespace vsag
