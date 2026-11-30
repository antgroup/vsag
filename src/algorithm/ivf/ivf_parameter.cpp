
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

#include "ivf_parameter.h"

#include <fmt/format.h>

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>

#include "inner_string_params.h"
#include "ivf_search_parameter_probe.h"
#include "utils/param_compat_macros.h"
#include "vsag/constants.h"
namespace vsag {

namespace {
struct BuildOptionRoute {
    const char* outer;
    const char* inner;
};
const BuildOptionRoute kPreciseLayout{IVF_PRECISE_CODES_LAYOUT, PRECISE_CODES_LAYOUT_KEY};
const BuildOptionRoute kBucketsPerData{BUCKET_PER_DATA_KEY, BUCKET_PER_DATA_KEY};
const BuildOptionRoute kGraphThreshold{GRAPH_BUILD_THRESHOLD_KEY, GRAPH_BUILD_THRESHOLD_KEY};
}  // namespace

bool
IVFParameter::MapBuildOption(std::string_view key, const JsonType& value, JsonType& json) {
    for (const auto& route : {kPreciseLayout, kBucketsPerData, kGraphThreshold}) {
        if (key == route.outer) {
            json[route.inner].SetJson(value);
            return true;
        }
    }
    return false;
}

void
IVFParameter::ValidateRaBitQSplitLayout(const JsonType& json) {
    // Check the mapped JSON before narrowing buckets_per_data into BucketIdType.
    CHECK_ARGUMENT(json[kBucketsPerData.inner].GetInt() == 1,
                   "IVF RaBitQ split storage requires buckets_per_data=1");
    CHECK_ARGUMENT(json[kGraphThreshold.inner].GetInt() == 0,
                   "IVF RaBitQ split storage does not support bucket graphs");
}

void
IVFParameter::FromJson(const JsonType& json) {
    InnerIndexParameter::FromJson(json);

    this->precise_codes_layout = PRECISE_CODES_LAYOUT_VALUE_FLAT;
    if (json.Contains(kPreciseLayout.inner)) {
        this->precise_codes_layout = json[kPreciseLayout.inner].GetString();
    }
    CHECK_ARGUMENT(
        this->precise_codes_layout == PRECISE_CODES_LAYOUT_VALUE_FLAT ||
            this->precise_codes_layout == PRECISE_CODES_LAYOUT_VALUE_BUCKET,
        fmt::format("invalid precise_codes_layout: {}, supported values are \"{}\" and \"{}\"",
                    this->precise_codes_layout,
                    PRECISE_CODES_LAYOUT_VALUE_FLAT,
                    PRECISE_CODES_LAYOUT_VALUE_BUCKET));

    if (json.Contains(kBucketsPerData.inner)) {
        this->buckets_per_data = static_cast<BucketIdType>(json[kBucketsPerData.inner].GetInt());
    }

    if (this->use_reorder && this->precise_codes_layout == PRECISE_CODES_LAYOUT_VALUE_FLAT &&
        this->precise_codes_param != nullptr &&
        this->precise_codes_param->quantizer_parameter != nullptr) {
        CHECK_ARGUMENT(this->precise_codes_param->quantizer_parameter->GetTypeName() !=
                           QUANTIZATION_TYPE_VALUE_PQFS,
                       "flat precise_codes does not support pqfs; use pqfs base codes with a "
                       "supported precise quantizer instead");
    }

    if (this->precise_codes_layout == PRECISE_CODES_LAYOUT_VALUE_BUCKET) {
        CHECK_ARGUMENT(this->use_reorder, "precise_codes_layout=bucket requires use_reorder=true");
        CHECK_ARGUMENT(this->buckets_per_data == 1,
                       "precise_codes_layout=bucket requires buckets_per_data=1");
        CHECK_ARGUMENT(this->reorder_source == HGRAPH_REORDER_SOURCE_PRECISE,
                       "precise_codes_layout=bucket requires reorder_source=precise");
        CHECK_ARGUMENT(this->precise_codes_param != nullptr &&
                           this->precise_codes_param->name == FLATTEN_DATA_CELL,
                       "precise_codes_layout=bucket requires ordinary flatten precise_codes");
        CHECK_ARGUMENT(this->precise_codes_param->quantizer_parameter->GetTypeName() !=
                           QUANTIZATION_TYPE_VALUE_PQFS,
                       "precise_codes_layout=bucket does not support pqfs precise quantization");
        CHECK_ARGUMENT(
            this->precise_codes_param->io_parameter == nullptr ||
                this->precise_codes_param->io_parameter->GetTypeName() != IO_TYPE_VALUE_MMAP_IO,
            "precise_codes_layout=bucket does not support mmap_io");
    }

    this->bucket_param = std::make_shared<BucketDataCellParameter>();

    CHECK_ARGUMENT(json.Contains(BUCKET_PARAMS_KEY),
                   fmt::format("ivf parameters must contains {}", BUCKET_PARAMS_KEY));

    this->bucket_param->FromJson(json[BUCKET_PARAMS_KEY]);
    CHECK_ARGUMENT(this->bucket_param->io_parameter == nullptr ||
                       this->bucket_param->io_parameter->GetTypeName() != IO_TYPE_VALUE_READER_IO,
                   "IVF base codes do not support reader_io");

    this->ivf_partition_strategy_parameter = std::make_shared<IVFPartitionStrategyParameters>();
    if (json.Contains(IVF_PARTITION_STRATEGY_PARAMS_KEY)) {
        this->ivf_partition_strategy_parameter->FromJson(json[IVF_PARTITION_STRATEGY_PARAMS_KEY]);
    }

    if (this->ivf_partition_strategy_parameter->partition_strategy_type ==
        IVFPartitionStrategyType::GNO_IMI) {
        this->bucket_param->buckets_count = static_cast<BucketIdType>(
            this->ivf_partition_strategy_parameter->gnoimi_param->first_order_buckets_count *
            this->ivf_partition_strategy_parameter->gnoimi_param->second_order_buckets_count);
    }

    // Automatically scale train_sample_count based on buckets_count if not explicitly set
    if (not json.Contains(TRAIN_SAMPLE_COUNT_KEY)) {
        constexpr int64_t samples_per_bucket = 64;
        const auto max_train_sample_count = std::numeric_limits<int64_t>::max();
        const auto bucket_sample_count =
            this->bucket_param->buckets_count > max_train_sample_count / samples_per_bucket
                ? max_train_sample_count
                : this->bucket_param->buckets_count * samples_per_bucket;
        this->train_sample_count =
            std::max(static_cast<int64_t>(MAX_TRAIN_COUNT), bucket_sample_count);
    }

    if (json.Contains(kGraphThreshold.inner)) {
        this->graph_build_threshold = json[kGraphThreshold.inner].GetInt();
        if (this->graph_build_threshold < 0) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("graph_build_threshold must be non-negative, got {}",
                                            this->graph_build_threshold));
        }
        if (this->graph_build_threshold > 0) {
            auto graph_json = JsonType::Parse(R"({
                "io_params": {"type": "memory_io"},
                "graph_storage_type": "flat",
                "max_degree": 64,
                "init_capacity": 100,
                "support_remove": false
            })");
            this->graph_param = GraphInterfaceParameter::GetGraphParameterByJson(
                GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT, graph_json);
        }
    }
}

void
IVFParameter::WriteBuildOptions(JsonType& json) const {
    json[kPreciseLayout.inner].SetString(this->precise_codes_layout);
    json[kBucketsPerData.inner].SetInt(this->buckets_per_data);
    json[kGraphThreshold.inner].SetInt(this->graph_build_threshold);
}

JsonType
IVFParameter::ToJson() const {
    JsonType json = InnerIndexParameter::ToJson();
    json[TYPE_KEY].SetString(INDEX_IVF);
    json[BUCKET_PARAMS_KEY].SetJson(this->bucket_param->ToJson());
    json[IVF_PARTITION_STRATEGY_PARAMS_KEY].SetJson(
        this->ivf_partition_strategy_parameter->ToJson());
    WriteBuildOptions(json);
    return json;
}
bool
IVFParameter::CheckCompatibility(const ParamPtr& other) const {
    if (not InnerIndexParameter::CheckCompatibility(other)) {
        return false;
    }
    PARAM_CAST_OR_RETURN(IVFParameter, p, other);
    CHECK_FIELD_EQ(*this, *p, precise_codes_layout);
    CHECK_FIELD_EQ(*this, *p, buckets_per_data);
    CHECK_FIELD_EQ(*this, *p, graph_build_threshold);
    CHECK_SUB_PARAM(*this, *p, bucket_param);
    CHECK_SUB_PARAM(*this, *p, ivf_partition_strategy_parameter);
    if (this->graph_build_threshold > 0) {
        CHECK_SUB_PARAM(*this, *p, graph_param);
    }
    return true;
}

namespace {

struct SearchOption {
    const char* key;
    bool required;
    void (*read)(IVFSearchParameters&, const JsonType&);
};

const SearchOption kDisableBucketScan{
    IVF_SEARCH_PARAM_DISABLE_BUCKET_SCAN,
    false,
    [](IVFSearchParameters& param, const JsonType& value) {
        param.disable_bucket_scan = value.GetBool();
    },
};

const SearchOption kSearchOptions[] = {
    {IVF_SEARCH_PARAM_SCAN_BUCKETS_COUNT,
     true,
     [](IVFSearchParameters& param, const JsonType& value) {
         param.scan_buckets_count = value.GetInt();
     }},
    kDisableBucketScan,
    {GNO_IMI_SEARCH_PARAM_FIRST_ORDER_SCAN_RATIO,
     false,
     [](IVFSearchParameters& param, const JsonType& value) {
         param.first_order_scan_ratio = value.GetFloat();
     }},
};

}  // namespace

bool
IsIVFBucketScanDisabled(const nlohmann::json& params) {
    const auto ivf = params.find(INDEX_TYPE_IVF);
    if (ivf == params.end()) {
        return false;
    }
    const auto disable_scan = ivf->find(kDisableBucketScan.key);
    return disable_scan != ivf->end() && disable_scan->is_boolean() && disable_scan->get<bool>();
}

IVFSearchParameters
IVFSearchParameters::FromJson(const std::string& json_string) {
    return FromParsedJson(JsonType::Parse(json_string));
}

IVFSearchParameters
IVFSearchParameters::FromParsedJson(const JsonType& params) {
    IVFSearchParameters obj;

    CHECK_ARGUMENT(params.Contains(INDEX_TYPE_IVF),
                   fmt::format("parameters must contains {}", INDEX_TYPE_IVF));

    const auto ivf = params[INDEX_TYPE_IVF];
    RejectUnknownParameterKeys(
        ivf,
        [](std::string_view key) {
            if (IsGraphBudgetSearchKey(key)) {
                return true;
            }
            for (const auto& option : kSearchOptions) {
                if (key == option.key) {
                    return true;
                }
            }
            return false;
        },
        INDEX_TYPE_IVF);
    obj.IndexSearchParameter::FromJson(ivf);

    for (const auto& option : kSearchOptions) {
        if (ivf.Contains(option.key)) {
            option.read(obj, ivf[option.key]);
        } else if (option.required) {
            CHECK_ARGUMENT(
                false, fmt::format("parameters[{}] must contains {}", INDEX_TYPE_IVF, option.key));
        }
    }

    obj.ReadEfSearch(ivf, INDEX_TYPE_IVF, EfSearchPolicy::OptionalPositiveLegacy);

    return obj;
}
}  // namespace vsag
