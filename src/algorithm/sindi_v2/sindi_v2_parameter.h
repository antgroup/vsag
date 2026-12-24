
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

#include <string>

#include "algorithm/index_search_parameter.h"
#include "algorithm/inner_index_parameter.h"
#include "algorithm/sindi/sindi_parameter.h"
#include "index_common_param.h"
#include "io/common/io_parameter.h"
#include "utils/pointer_define.h"

namespace vsag {

DEFINE_POINTER(SINDIV2Parameter);

class SINDIV2Parameter : public InnerIndexParameter, public SindiStorageOptions {
public:
    using SindiStorageOptions::use_reorder;
    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    bool
    CheckCompatibility(const vsag::ParamPtr& other) const override;

    SINDIV2Parameter() = default;

public:
    bool use_quantization{false};
    uint32_t rerank_layout{0};

    uint64_t posting_cache_capacity_bytes{0};

    IOParamPtr term_io_parameter{nullptr};
    IOParamPtr rerank_io_parameter{nullptr};
};

class SINDIV2SearchParameter : public Parameter, public IndexSearchParameter {
public:
    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    SINDIV2SearchParameter() = default;

public:
    // search
    bool legacy_search{false};
    bool use_maxscore{false};
    uint32_t n_candidate{0};
    uint64_t filter_callback_limit{0};
    uint32_t window_parallelism{1};
    double parallel_n_candidate_ratio{2};
    // Experiment controls: omitted fields preserve the delivered partition path.
    bool parallel_rerank_reads{false};
    bool profile_search{false};
    bool diagnose_search{false};
    bool profile_cpu{false};

    // data cell
    float query_prune_ratio{0};
    float term_prune_ratio{0};
    uint64_t term_retain_threshold{0};
};

}  // namespace vsag
