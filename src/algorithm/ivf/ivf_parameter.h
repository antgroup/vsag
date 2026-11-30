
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
#include <fmt/format.h>

#include "algorithm/index_search_parameter.h"
#include "algorithm/inner_index_parameter.h"
#include "datacell/bucket_datacell_parameter.h"
#include "datacell/flatten_datacell_parameter.h"
#include "datacell/graph_interface_parameter.h"
#include "inner_string_params.h"
#include "ivf_nearest_partition.h"
#include "ivf_partition_strategy_parameter.h"
#include "typing.h"
#include "utils/pointer_define.h"

namespace vsag {

DEFINE_POINTER(IVFParameter);
class IVFParameter : public InnerIndexParameter {
public:
    explicit IVFParameter() = default;

    void
    WriteBuildOptions(JsonType& json) const;

    static bool
    MapBuildOption(std::string_view key, const JsonType& value, JsonType& json);

    static void
    ValidateRaBitQSplitLayout(const JsonType& json);

    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    bool
    CheckCompatibility(const vsag::ParamPtr& other) const override;

public:
    BucketDataCellParamPtr bucket_param{nullptr};
    IVFPartitionStrategyParametersPtr ivf_partition_strategy_parameter{nullptr};
    std::string precise_codes_layout{PRECISE_CODES_LAYOUT_VALUE_FLAT};
    BucketIdType buckets_per_data{1};
    GraphInterfaceParamPtr graph_param{nullptr};
    int64_t graph_build_threshold{0};
};

class IVFSearchParameters : public GraphBudgetSearchParameter {
public:
    static IVFSearchParameters
    FromJson(const std::string& json_string);

    static IVFSearchParameters
    FromParsedJson(const JsonType& params);

public:
    static constexpr int64_t DEFAULT_SCAN_BUCKETS_COUNT = 30;

    int64_t scan_buckets_count{DEFAULT_SCAN_BUCKETS_COUNT};
    bool disable_bucket_scan{false};
    float first_order_scan_ratio{1.0F};

private:
    IVFSearchParameters() {
        topk_factor = 2.0F;  // IVF default factor is 2.0
    }
};

}  // namespace vsag
