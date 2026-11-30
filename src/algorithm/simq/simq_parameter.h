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

#include "algorithm/index_search_parameter.h"
#include "algorithm/inner_index_parameter.h"
#include "datacell/flatten_interface_parameter.h"
#include "typing.h"
#include "utils/pointer_define.h"

namespace vsag {

// Index defaults and query overrides use the same keys and value types.
struct SIMQSearchBudget {
    int64_t coarse_k;
    int64_t rerank_k;

protected:
    void
    ReadSearchBudget(const JsonType& json);

    void
    WriteSearchBudget(JsonType& json) const;
};

class SIMQParameter : public InnerIndexParameter, public SIMQSearchBudget {
public:
    SIMQParameter() : SIMQSearchBudget{8, 100} {
    }

    static bool
    IsFlatBuildOption(std::string_view key);

    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    bool
    CheckCompatibility(const vsag::ParamPtr& other) const override;

public:
    // Clustering construction parameters
    float init_cluster_ratio{0.2f};  // fraction of vectors used as initial seeds
    int64_t max_cluster_size{64};    // split threshold
    int64_t split_start_idx{32};     // index within sorted cluster where new cluster begins
    int64_t random_seed{42};
    bool enable_build_centroid_updates{false};

    // Token-vector quantization: "fp32" (default), "fp16", "bf16",
    // "sq8_uniform", or "int8".  Controls the storage format of multi-vector
    // token data in MultiVectorDataCell; smaller formats reduce memory at the
    // cost of some MaxSim precision.
    std::string quantization_type{"fp32"};

    // Split delay: wait this many seconds after first overflow before
    // actually splitting.  0 = immediate split (original behaviour).
    double split_delay_seconds{0.0};

    // When true, bitwise-identical representative vectors share one graph node
    // instead of occupying individual slots (default false for compatibility).
    bool support_duplicate{false};

    // When true, duplicate vector codes share the existing storage slot.
    // Requires support_duplicate.  Default false.
    bool deduplicate_storage{false};

    // Storage for doc token vectors (used during MaxSim rerank)
    FlattenInterfaceParamPtr base_codes_param{nullptr};
};

DEFINE_POINTER(SIMQParameter);

class SIMQSearchParameters : public IndexSearchParameter, public SIMQSearchBudget {
public:
    SIMQSearchParameters() : SIMQSearchBudget{-1, -1} {
    }

    static SIMQSearchParameters
    FromJson(const std::string& json_string);

    static SIMQSearchParameters
    FromParsedJson(const JsonType& params);
};

}  // namespace vsag