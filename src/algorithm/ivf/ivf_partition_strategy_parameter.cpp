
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

#include "ivf_partition_strategy_parameter.h"

#include <fmt/format.h>

#include <cstddef>
#include <iostream>
#include <limits>

#include "inner_string_params.h"
#include "utils/param_compat_macros.h"
#include "vsag/constants.h"

namespace vsag {

namespace {

struct PartitionKey {
    const char* external;
    const char* internal;
};

const PartitionKey kTrainTypeKey{IVF_TRAIN_TYPE, IVF_TRAIN_TYPE_KEY};
const PartitionKey kStrategyTypeKey{IVF_PARTITION_STRATEGY_TYPE_KEY,
                                    IVF_PARTITION_STRATEGY_TYPE_KEY};

template <typename T>
struct PartitionEnumValue {
    const char* name;
    T value;
};

const PartitionEnumValue<IVFNearestPartitionTrainerType> kTrainerTypes[] = {
    {IVF_TRAIN_TYPE_KMEANS, IVFNearestPartitionTrainerType::KMeansTrainer},
    {IVF_TRAIN_TYPE_RANDOM, IVFNearestPartitionTrainerType::RandomTrainer},
    {IVF_TRAIN_TYPE_E_MEANS, IVFNearestPartitionTrainerType::EMeansTrainer},
};
const PartitionEnumValue<IVFPartitionStrategyType> kStrategyTypes[] = {
    {IVF_PARTITION_STRATEGY_TYPE_NEAREST, IVFPartitionStrategyType::IVF},
    {IVF_PARTITION_STRATEGY_TYPE_GNO_IMI, IVFPartitionStrategyType::GNO_IMI},
};

template <typename T, std::size_t N>
void
ReadPartitionEnum(const JsonType& json,
                  const PartitionKey& key,
                  const PartitionEnumValue<T> (&values)[N],
                  T& target) {
    const auto name = json[key.internal].GetString();
    for (const auto& entry : values) {
        if (name == entry.name) {
            target = entry.value;
            return;
        }
    }
}

template <typename T, std::size_t N>
void
WritePartitionEnum(JsonType& json,
                   const PartitionKey& key,
                   const PartitionEnumValue<T> (&values)[N],
                   T value) {
    for (const auto& entry : values) {
        if (value == entry.value) {
            json[key.internal].SetString(entry.name);
            return;
        }
    }
}

const PartitionKey kUseRouteGraphKey{IVF_USE_ROUTE_GRAPH, IVF_USE_ROUTE_GRAPH_KEY};
const PartitionKey kEnableGpuBuildKey{IVF_ENABLE_GPU_BUILD, IVF_ENABLE_GPU_BUILD_KEY};
const PartitionKey kGpuDeviceIdKey{IVF_GPU_DEVICE_ID, IVF_GPU_DEVICE_ID_KEY};
const PartitionKey kGpuMemoryBudgetKey{IVF_GPU_MEMORY_BUDGET, IVF_GPU_MEMORY_BUDGET_KEY};
const PartitionKey kGpuMinWorkThresholdKey{IVF_GPU_MIN_WORK_THRESHOLD,
                                           IVF_GPU_MIN_WORK_THRESHOLD_KEY};
const PartitionKey kKMeansIterCountKey{IVF_KMEANS_ITER_COUNT, IVF_KMEANS_ITER_COUNT_KEY};
const PartitionKey kEMeansEpochsKey{IVF_E_MEANS_EPOCHS, IVF_E_MEANS_EPOCHS_KEY};
const PartitionKey kRouteMaxDegreeKey{nullptr, IVF_ROUTE_MAX_DEGREE_KEY};
const PartitionKey kRouteEfConstructionKey{nullptr, IVF_ROUTE_EF_CONSTRUCTION_KEY};
const PartitionKey kGnoIMIConfigKey{nullptr, IVF_PARTITION_STRATEGY_TYPE_GNO_IMI};

const PartitionKey kPartitionKeys[] = {
    kTrainTypeKey,
    kStrategyTypeKey,
    kUseRouteGraphKey,
    kEnableGpuBuildKey,
    kGpuDeviceIdKey,
    kGpuMemoryBudgetKey,
    kGpuMinWorkThresholdKey,
    kKMeansIterCountKey,
    kEMeansEpochsKey,
    kRouteMaxDegreeKey,
    kRouteEfConstructionKey,
    kGnoIMIConfigKey,
};

/// The unsigned GPU knobs, read without letting a value past INT64_MAX through.
///
/// The cap is uniform because it belongs to the reading rather than to any one
/// knob: GetInt is what every value comes through, and a value past INT64_MAX
/// reaches it as a negative. gpu_device_id then narrows again to INT32_MAX at its
/// own call, so the shared ceiling never decides anything for it.
///
/// A whole number written as a float, `1e9`, is taken: it is not
/// `IsNumberUnsigned`, so it goes through GetInt, which converts. That is this
/// parser's doing rather than a guarantee of the JSON number model, which is why
/// ivf_parameter_test.cpp pins it instead of leaving it to be assumed.
///
/// GetInt wraps such a value to a negative, which the old `>= 0` check refused
/// with a message about the wrong bound, so the node is asked what it holds
/// before it is read. The ceiling itself is deliberate and not an accident of
/// GetInt: WorthOffloading turns the threshold into `min_work / dim` and adds
/// `k - 1` to it, and that sum has room only because the threshold cannot reach
/// the top of the range. A threshold of UINT64_MAX would wrap it and offload
/// every shape, which is the opposite of what such a threshold asks for.
uint64_t
gpu_unsigned_or_throw(const JsonType& json, const std::string& key) {
    const JsonType node = json[key];
    if (node.IsNumberUnsigned()) {
        const uint64_t value = node.GetUint64();
        CHECK_ARGUMENT(
            value <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
            fmt::format("{} must not exceed {}", key, std::numeric_limits<int64_t>::max()));
        return value;
    }
    const int64_t value = node.GetInt();
    CHECK_ARGUMENT(value >= 0, fmt::format("{} must not be negative", key));
    return static_cast<uint64_t>(value);
}

}  // namespace

IVFPartitionStrategyParameters::IVFPartitionStrategyParameters() = default;

void
IVFPartitionStrategyParameters::WriteExternalIndexDefaults(JsonType& index_json) {
    const IVFPartitionStrategyParameters defaults;
    // Preserve the legacy root trainer entry and the smaller construction envelope.
    WritePartitionEnum(index_json, kTrainTypeKey, kTrainerTypes, defaults.partition_train_type);
    JsonType partition;
    WritePartitionEnum(
        partition, kStrategyTypeKey, kStrategyTypes, defaults.partition_strategy_type);
    WritePartitionEnum(partition, kTrainTypeKey, kTrainerTypes, defaults.partition_train_type);
    partition[kUseRouteGraphKey.internal].SetBool(defaults.use_route_graph);
    GNOIMIParameter gno_defaults;
    gno_defaults.first_order_buckets_count = 10;
    gno_defaults.second_order_buckets_count = 10;
    partition[kGnoIMIConfigKey.internal].SetJson(gno_defaults.ToJson());
    index_json[IVF_PARTITION_STRATEGY_PARAMS_KEY].SetJson(partition);
}

bool
IVFPartitionStrategyParameters::MapExternalParameter(const std::string& key,
                                                     const JsonType& value,
                                                     JsonType& index_json) {
    for (const auto& field : kPartitionKeys) {
        if (field.external != nullptr && key == field.external) {
            index_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][field.internal].SetJson(value);
            return true;
        }
    }
    if (const auto* bucket_key = GNOIMIParameter::FindBucketCountKey(key); bucket_key != nullptr) {
        index_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][kGnoIMIConfigKey.internal][bucket_key]
            .SetJson(value);
        return true;
    }
    return false;
}

void
IVFPartitionStrategyParameters::FromJson(const JsonType& json) {
    RejectUnknownParameterKeys(
        json,
        [](std::string_view key) {
            for (const auto& field : kPartitionKeys) {
                if (key == field.internal) {
                    return true;
                }
            }
            return false;
        },
        "IVF partition strategy");
    ReadPartitionEnum(json, kTrainTypeKey, kTrainerTypes, this->partition_train_type);
    ReadPartitionEnum(json, kStrategyTypeKey, kStrategyTypes, this->partition_strategy_type);
    if (json.Contains(kRouteMaxDegreeKey.internal)) {
        this->route_max_degree = static_cast<int32_t>(json[kRouteMaxDegreeKey.internal].GetInt());
        CHECK_ARGUMENT(this->route_max_degree > 0, "route_max_degree must be positive");
    }
    if (json.Contains(kRouteEfConstructionKey.internal)) {
        this->route_ef_construction =
            static_cast<int32_t>(json[kRouteEfConstructionKey.internal].GetInt());
        CHECK_ARGUMENT(this->route_ef_construction > 0, "route_ef_construction must be positive");
    }
    CHECK_ARGUMENT(this->route_max_degree >= 4, "route_max_degree must be at least 4");
    CHECK_ARGUMENT(this->route_ef_construction >= this->route_max_degree,
                   "route_ef_construction must be no less than route_max_degree");

    if (json.Contains(kUseRouteGraphKey.internal)) {
        this->use_route_graph = json[kUseRouteGraphKey.internal].GetBool();
    }

    if (json.Contains(kEnableGpuBuildKey.internal)) {
        this->enable_gpu_build = json[kEnableGpuBuildKey.internal].GetBool();
    }
    // Each is checked against what it has to fit, so an out-of-range value is
    // refused with a message naming the bound it broke rather than taken.
    if (json.Contains(kGpuDeviceIdKey.internal)) {
        const uint64_t device_id = gpu_unsigned_or_throw(json, kGpuDeviceIdKey.internal);
        CHECK_ARGUMENT(device_id <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                       fmt::format("{} must fit in 32 bits", kGpuDeviceIdKey.internal));
        this->gpu_device_id = static_cast<int32_t>(device_id);
    }
    if (json.Contains(kGpuMemoryBudgetKey.internal)) {
        this->gpu_memory_budget = gpu_unsigned_or_throw(json, kGpuMemoryBudgetKey.internal);
    }
    if (json.Contains(kGpuMinWorkThresholdKey.internal)) {
        this->gpu_min_work_threshold =
            gpu_unsigned_or_throw(json, kGpuMinWorkThresholdKey.internal);
    }

    if (json.Contains(kKMeansIterCountKey.internal)) {
        this->kmeans_iter_count = static_cast<int32_t>(json[kKMeansIterCountKey.internal].GetInt());
        CHECK_ARGUMENT(this->kmeans_iter_count > 0, "kmeans_iter_count must be positive");
    }

    if (json.Contains(kEMeansEpochsKey.internal)) {
        const auto epochs = json[kEMeansEpochsKey.internal].GetInt();
        const bool valid_epochs = epochs > 0 && epochs <= std::numeric_limits<int32_t>::max();
        CHECK_ARGUMENT(valid_epochs, "e_means_epochs must be in [1, INT32_MAX]");
        this->e_means_epochs = static_cast<int32_t>(epochs);
    }
    const bool e_means_with_gno_imi =
        this->partition_train_type == IVFNearestPartitionTrainerType::EMeansTrainer &&
        this->partition_strategy_type == IVFPartitionStrategyType::GNO_IMI;
    CHECK_ARGUMENT(not e_means_with_gno_imi,
                   "ivf_train_type e_means is only supported with partition_strategy_type ivf");

    this->gnoimi_param = std::make_shared<GNOIMIParameter>();
    if (this->partition_strategy_type == IVFPartitionStrategyType::GNO_IMI) {
        CHECK_ARGUMENT(
            json.Contains(kGnoIMIConfigKey.internal),
            fmt::format("partition strategy parameters must contains {} when strategy type is {}",
                        kGnoIMIConfigKey.internal,
                        IVF_PARTITION_STRATEGY_TYPE_GNO_IMI));
        this->gnoimi_param->FromJson(json[kGnoIMIConfigKey.internal]);
    }
}

JsonType
IVFPartitionStrategyParameters::ToJson() const {
    JsonType json;
    WritePartitionEnum(json, kTrainTypeKey, kTrainerTypes, this->partition_train_type);
    WritePartitionEnum(json, kStrategyTypeKey, kStrategyTypes, this->partition_strategy_type);
    json[kRouteMaxDegreeKey.internal].SetInt(this->route_max_degree);
    json[kRouteEfConstructionKey.internal].SetInt(this->route_ef_construction);
    json[kUseRouteGraphKey.internal].SetBool(this->use_route_graph);
    json[kEnableGpuBuildKey.internal].SetBool(this->enable_gpu_build);
    json[kGpuDeviceIdKey.internal].SetInt(this->gpu_device_id);
    json[kGpuMemoryBudgetKey.internal].SetUint64(this->gpu_memory_budget);
    json[kGpuMinWorkThresholdKey.internal].SetUint64(this->gpu_min_work_threshold);
    json[kKMeansIterCountKey.internal].SetInt(this->GetKMeansIterCount());
    json[kEMeansEpochsKey.internal].SetInt(this->e_means_epochs);
    if (this->partition_strategy_type == IVFPartitionStrategyType::GNO_IMI) {
        json[kGnoIMIConfigKey.internal].SetJson(this->gnoimi_param->ToJson());
    }
    return json;
}

int32_t
IVFPartitionStrategyParameters::GetKMeansIterCount() const {
    if (this->kmeans_iter_count > 0) {
        return this->kmeans_iter_count;
    }
    // Historical defaults: the single-level IVF trainer used 25 iterations while the
    // GNO-IMI two-level trainer used 30. Keeping them per-strategy preserves the exact
    // build behaviour of existing users while making both configurable.
    return this->partition_strategy_type == IVFPartitionStrategyType::GNO_IMI
               ? DEFAULT_GNO_IMI_KMEANS_ITER_COUNT
               : DEFAULT_IVF_KMEANS_ITER_COUNT;
}

bool
IVFPartitionStrategyParameters::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(IVFPartitionStrategyParameters, p, other);
    CHECK_FIELD_EQ(*this, *p, partition_strategy_type);
    CHECK_FIELD_EQ(*this, *p, route_max_degree);
    CHECK_FIELD_EQ(*this, *p, route_ef_construction);
    // Compare the resolved iteration count, not the raw field: ToJson() persists the resolved
    // value, so a reader created without the key (raw -1) must still match an index that was
    // trained and stored with the strategy default.
    if (this->GetKMeansIterCount() != p->GetKMeansIterCount()) {
        logger::error("kmeans_iter_count mismatch");
        return false;
    }
    CHECK_FIELD_EQ(*this, *p, e_means_epochs);
    // use_route_graph selects the layout only when a new index is trained. Serialized partitions
    // are self-describing and must remain loadable by readers created with either setting.
    CHECK_SUB_PARAM(*this, *p, gnoimi_param);
    return true;
}

}  // namespace vsag
