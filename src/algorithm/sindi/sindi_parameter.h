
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

#include <cstdint>
#include <string>

#include "algorithm/index_search_parameter.h"
#include "algorithm/inner_index_parameter.h"
#include "index_common_param.h"
#include "sindi_shared_parameter.h"
#include "utils/pointer_define.h"

namespace vsag {

DEFINE_POINTER(SINDIParameter);

std::string
SparseValueQuantizationTypeToString(SparseValueQuantizationType type);

class SINDIParameter : public InnerIndexParameter, public SparseIndexBuildParameters {
public:
    static bool
    IsExternalBuildKey(std::string_view key);

    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    bool
    CheckCompatibility(const vsag::ParamPtr& other) const override;

    SINDIParameter() = default;

public:
    // index

    bool use_reorder{false};

    // temporal parameter
    bool deserialize_without_footer{false};
    bool deserialize_without_buffer{false};
};

class SINDISearchParameter : public Parameter,
                             public IndexSearchParameter,
                             public SparseSearchParameters {
public:
    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    SINDISearchParameter() = default;

public:
    // search
    uint32_t window_parallelism{1};
    static constexpr double DEFAULT_PARALLEL_N_CANDIDATE_RATIO = 2.0;
    double parallel_n_candidate_ratio{DEFAULT_PARALLEL_N_CANDIDATE_RATIO};
    bool profile_cpu{false};

    // data cell
};

}  // namespace vsag