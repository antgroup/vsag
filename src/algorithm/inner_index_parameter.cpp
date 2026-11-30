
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

#include "inner_index_parameter.h"

#include "common.h"
#include "datacell/attribute_inverted_interface_parameter.h"
#include "datacell/extra_info_datacell_parameter.h"
#include "datacell/flatten_datacell_parameter.h"
#include "impl/logger/logger.h"
#include "inner_string_params.h"
#include "quantization/quantizer_parameter.h"
#include "quantization/rabitq_quantization/rabitq_quantizer_parameter.h"
#include "quantization/transform_quantization/transform_quantizer_parameter.h"
#include "utils/param_compat_macros.h"
#include "vsag/constants.h"

namespace vsag {

namespace {

auto
parse_label_remap_type(const std::string& remap_type) -> LabelRemapType {
    if (remap_type == LABEL_REMAP_TYPE_VALUE_PG) {
        return LabelRemapType::PG;
    }
    if (remap_type == LABEL_REMAP_TYPE_VALUE_ROBIN) {
        return LabelRemapType::ROBIN;
    }
    throw VsagException(ErrorType::INVALID_ARGUMENT,
                        fmt::format("invalid label_remap_type: {}", remap_type));
}

auto
dump_label_remap_type(LabelRemapType remap_type) -> const char* {
    return remap_type == LabelRemapType::ROBIN ? LABEL_REMAP_TYPE_VALUE_ROBIN
                                               : LABEL_REMAP_TYPE_VALUE_PG;
}

// Named fields keep the existing parse and validation sequence while sharing wire keys.
template <typename T, typename ReadValue, typename WriteValue>
struct BuildField {
    const char* key;
    T InnerIndexParameter::* member;
    ReadValue read;
    WriteValue write;

    void
    Read(const JsonType& json, InnerIndexParameter& parameter) const {
        if (json.Contains(key)) {
            ReadPresent(json, parameter);
        }
    }

    void
    ReadPresent(const JsonType& json, InnerIndexParameter& parameter) const {
        parameter.*member = read(json[key]);
    }

    void
    Write(JsonType& json, const InnerIndexParameter& parameter) const {
        auto value = json[key];
        write(value, parameter.*member);
    }
};

template <typename T, typename ReadValue, typename WriteValue>
BuildField(const char*, T InnerIndexParameter::*, ReadValue, WriteValue)
    -> BuildField<T, ReadValue, WriteValue>;

const auto kUseReorder =
    BuildField{USE_REORDER_KEY,
               &InnerIndexParameter::use_reorder,
               [](const JsonType& value) { return value.GetBool(); },
               [](JsonType& value, const auto& field) { value.SetBool(field); }};
const auto kReorderSource =
    BuildField{REORDER_SOURCE_KEY,
               &InnerIndexParameter::reorder_source,
               [](const JsonType& value) { return value.GetString(); },
               [](JsonType& value, const auto& field) { value.SetString(field); }};
const auto kAttributeFilter =
    BuildField{USE_ATTRIBUTE_FILTER_KEY,
               &InnerIndexParameter::use_attribute_filter,
               [](const JsonType& value) { return value.GetBool(); },
               [](JsonType& value, const auto& field) { value.SetBool(field); }};
const auto kBuildThreads =
    BuildField{BUILD_THREAD_COUNT_KEY,
               &InnerIndexParameter::build_thread_count,
               [](const JsonType& value) { return value.GetUint64(); },
               [](JsonType& value, const auto& field) { value.SetUint64(field); }};
const auto kStoreRawVector =
    BuildField{STORE_RAW_VECTOR_KEY,
               &InnerIndexParameter::store_raw_vector,
               [](const JsonType& value) { return value.GetBool(); },
               [](JsonType& value, const auto& field) { value.SetBool(field); }};
const auto kLabelRemap = BuildField{
    LABEL_REMAP_TYPE_KEY,
    &InnerIndexParameter::label_remap_type,
    [](const JsonType& value) { return parse_label_remap_type(value.GetString()); },
    [](JsonType& value, LabelRemapType field) { value.SetString(dump_label_remap_type(field)); }};
const auto kTrainSampleCount =
    BuildField{TRAIN_SAMPLE_COUNT_KEY,
               &InnerIndexParameter::train_sample_count,
               [](const JsonType& value) { return value.GetInt(); },
               [](JsonType& value, const auto& field) { value.SetInt(field); }};

}  // namespace

void
RaBitQSplitConfig::RequireBaseBits(const JsonType& external_json) {
    CHECK_ARGUMENT(
        external_json.Contains(RABITQ_BITS_PER_DIM_BASE),
        fmt::format("{} requires {}", RABITQ_BITS_PER_DIM_PRECISE, RABITQ_BITS_PER_DIM_BASE));
}

void
RaBitQSplitConfig::RequireReorder(const JsonType& external_json) {
    CHECK_ARGUMENT(
        external_json.Contains(kUseReorder.key) and external_json[kUseReorder.key].IsBool() and
            external_json[kUseReorder.key].GetBool(),
        fmt::format("{} requires {}=true", RABITQ_BITS_PER_DIM_PRECISE, kUseReorder.key));
}

RaBitQSplitConfig
ParseRaBitQSplitConfig(const JsonType& external_json) {
    RaBitQSplitConfig config;
    if (not external_json.Contains(RABITQ_BITS_PER_DIM_PRECISE)) {
        return config;
    }

    RaBitQSplitConfig::RequireBaseBits(external_json);
    CHECK_ARGUMENT(
        external_json.Contains(HGRAPH_BASE_QUANTIZATION_TYPE),
        fmt::format("{} requires {}", RABITQ_BITS_PER_DIM_PRECISE, HGRAPH_BASE_QUANTIZATION_TYPE));
    CHECK_ARGUMENT(
        external_json.Contains(HGRAPH_PRECISE_QUANTIZATION_TYPE),
        fmt::format(
            "{} requires {}", RABITQ_BITS_PER_DIM_PRECISE, HGRAPH_PRECISE_QUANTIZATION_TYPE));
    RaBitQSplitConfig::RequireReorder(external_json);
    CHECK_ARGUMENT(external_json[HGRAPH_BASE_QUANTIZATION_TYPE].IsString(),
                   fmt::format("{} must be a string", HGRAPH_BASE_QUANTIZATION_TYPE));
    CHECK_ARGUMENT(external_json[HGRAPH_PRECISE_QUANTIZATION_TYPE].IsString(),
                   fmt::format("{} must be a string", HGRAPH_PRECISE_QUANTIZATION_TYPE));

    const auto base_type = external_json[HGRAPH_BASE_QUANTIZATION_TYPE].GetString();
    const auto precise_type = external_json[HGRAPH_PRECISE_QUANTIZATION_TYPE].GetString();
    const bool is_direct = base_type == QUANTIZATION_TYPE_VALUE_RABITQ;
    const bool is_mrle = base_type == QUANTIZATION_TYPE_VALUE_TQ;
    CHECK_ARGUMENT(is_direct or is_mrle,
                   fmt::format("{} requires {}={} or {}",
                               RABITQ_BITS_PER_DIM_PRECISE,
                               HGRAPH_BASE_QUANTIZATION_TYPE,
                               QUANTIZATION_TYPE_VALUE_RABITQ,
                               QUANTIZATION_TYPE_VALUE_TQ));
    CHECK_ARGUMENT(precise_type == QUANTIZATION_TYPE_VALUE_RABITQ,
                   fmt::format("{} requires {}={}",
                               RABITQ_BITS_PER_DIM_PRECISE,
                               HGRAPH_PRECISE_QUANTIZATION_TYPE,
                               QUANTIZATION_TYPE_VALUE_RABITQ));
    if (is_mrle) {
        CHECK_ARGUMENT(external_json.Contains(INDEX_TQ_CHAIN),
                       fmt::format("{}={} requires {}",
                                   HGRAPH_BASE_QUANTIZATION_TYPE,
                                   QUANTIZATION_TYPE_VALUE_TQ,
                                   INDEX_TQ_CHAIN));
        const auto chain =
            TransformQuantizerParameter::SplitString(external_json[INDEX_TQ_CHAIN].GetString());
        const std::vector<std::string> expected_chain{TRANSFORMER_TYPE_VALUE_MRLE,
                                                      QUANTIZATION_TYPE_VALUE_RABITQ};
        CHECK_ARGUMENT(chain == expected_chain,
                       "rabitq split transform quantizer requires tq_chain=\"mrle,rabitq\"");
    }

    return RaBitQSplitConfig::ReadBitLayout(external_json,
                                            RaBitQSplitDiagnostics::IncludeQueryValue);
}

namespace {
constexpr int64_t kSplitQueryBits = 32;
}  // namespace

RaBitQSplitConfig
RaBitQSplitConfig::ReadBitLayout(const JsonType& external_json,
                                 RaBitQSplitDiagnostics diagnostics) {
    RaBitQSplitConfig config;
    config.enabled = true;
    config.filter_bits = external_json[RABITQ_BITS_PER_DIM_BASE].GetInt();
    config.supplement_bits = external_json[RABITQ_BITS_PER_DIM_PRECISE].GetInt();
    const bool valid_filter_bits = config.filter_bits >= 1 and config.filter_bits <= 8;
    CHECK_ARGUMENT(
        valid_filter_bits,
        fmt::format("{} must be in [1, 8], got {}", RABITQ_BITS_PER_DIM_BASE, config.filter_bits));
    const bool valid_supplement_bits = config.supplement_bits >= 1 and config.supplement_bits <= 8;
    CHECK_ARGUMENT(
        valid_supplement_bits,
        fmt::format(
            "{} must be in [1, 8], got {}", RABITQ_BITS_PER_DIM_PRECISE, config.supplement_bits));
    CHECK_ARGUMENT(config.TotalBits() <= 8,
                   fmt::format("{} + {} must be no greater than 8, got {}",
                               RABITQ_BITS_PER_DIM_BASE,
                               RABITQ_BITS_PER_DIM_PRECISE,
                               config.TotalBits()));
    if (external_json.Contains(RABITQ_BITS_PER_DIM_QUERY)) {
        const int64_t query_bits = external_json[RABITQ_BITS_PER_DIM_QUERY].GetInt();
        if (diagnostics == RaBitQSplitDiagnostics::IncludeQueryValue) {
            CHECK_ARGUMENT(query_bits == kSplitQueryBits,
                           fmt::format("split storage requires {} to be 32, got {}",
                                       RABITQ_BITS_PER_DIM_QUERY,
                                       query_bits));
        } else {
            CHECK_ARGUMENT(
                query_bits == kSplitQueryBits,
                fmt::format("split storage requires {} to be 32", RABITQ_BITS_PER_DIM_QUERY));
        }
    }

    return config;
}

void
ApplyRaBitQSplitConfig(const RaBitQSplitConfig& config, JsonType& inner_json) {
    if (not config.enabled) {
        return;
    }

    inner_json[kReorderSource.key].SetString(HGRAPH_REORDER_SOURCE_BASE);
    inner_json[BASE_CODES_KEY][CODES_TYPE_KEY].SetString(RABITQ_SPLIT_CODES);
    auto quantizer_json = inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY];
    config.WriteQuantizerConfig(quantizer_json);
}

void
RaBitQSplitConfig::WriteQuantizerConfig(JsonType& quantizer_json) const {
    quantizer_json[RABITQ_VERSION].SetString(RaBitQuantizerParameter::RABITQ_VERSION_SPLIT);
    quantizer_json[RABITQ_BITS_PER_DIM_QUERY].SetInt(kSplitQueryBits);
    quantizer_json[RABITQ_BITS_PER_DIM_FILTER].SetInt(filter_bits);
    quantizer_json[RABITQ_BITS_PER_DIM_BASE].SetInt(TotalBits());
}

JsonType
ApplyHoldMoldsToQuantizer(const JsonType& source_json, bool hold_molds) {
    auto quantizer_json = source_json;  // NOLINT(performance-unnecessary-copy-initialization)
    auto quantizer_type = Parameter::TryToParseType(quantizer_json);
    if (quantizer_type == QUANTIZATION_TYPE_VALUE_TQ) {
        CHECK_ARGUMENT(quantizer_json.Contains(TQ_CHAIN_KEY),
                       "transform quantizer parameters must contain tq_chain");
        const auto chain =
            TransformQuantizerParameter::SplitString(quantizer_json[TQ_CHAIN_KEY].GetString());
        CHECK_ARGUMENT(not chain.empty(), "tq_chain must contain a bottom quantizer");
        quantizer_type = chain.back();
    }
    if (quantizer_type == QUANTIZATION_TYPE_VALUE_FP32 ||
        quantizer_type == QUANTIZATION_TYPE_VALUE_INT8) {
        MoldQuantizerParameter::WriteHoldMolds(quantizer_json, hold_molds);
    }
    return quantizer_json;
}

JsonType
BuildDefaultGraphFlattenConfig(const std::string& quantization_type,
                               const std::string& io_type,
                               const std::string& tq_chain,
                               bool hold_molds) {
    auto parameter = FlattenDataCellParameter::CreateDefault(
        quantization_type == QUANTIZATION_TYPE_VALUE_TQ ? QUANTIZATION_TYPE_VALUE_FP32
                                                        : quantization_type,
        io_type,
        hold_molds);
    if (quantization_type == QUANTIZATION_TYPE_VALUE_TQ) {
        parameter->quantizer_parameter = TransformQuantizerParameter::CreateDefault(tq_chain);
    }
    auto json = parameter->ToJson();
    json[QUANTIZATION_PARAMS_KEY].SetJson(
        ApplyHoldMoldsToQuantizer(json[QUANTIZATION_PARAMS_KEY], hold_molds));
    return json;
}

void
ApplyHoldMoldsToIndexCodes(JsonType& parameters, bool hold_molds) {
    for (const auto* section : {BASE_CODES_KEY, PRECISE_CODES_KEY}) {
        auto config = parameters[section][QUANTIZATION_PARAMS_KEY];
        config.SetJson(ApplyHoldMoldsToQuantizer(config, hold_molds));
    }
}

void
ValidateMRLEDim(const JsonType& external_json, uint64_t dim) {
    if (not external_json.Contains(INDEX_MRLE_DIM)) {
        return;
    }
    CHECK_ARGUMENT(
        external_json[INDEX_MRLE_DIM].IsNumberInteger(),
        fmt::format("mrle_dim must be an integer, got {}", external_json[INDEX_MRLE_DIM].Dump()));
    const int64_t mrle_dim = external_json[INDEX_MRLE_DIM].GetInt();
    const bool valid_mrle_dim = mrle_dim >= 0 and mrle_dim <= static_cast<int64_t>(dim);
    CHECK_ARGUMENT(valid_mrle_dim,
                   fmt::format("mrle_dim({}) must be in range [0, {}]", mrle_dim, dim));
}

bool
RequiresRawVectorForTransformQuantizer(const JsonType& inner_json) {
    const auto& base_type = inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TYPE_KEY];
    const bool is_transform_quantizer =
        base_type.IsString() and base_type.GetString() == QUANTIZATION_TYPE_VALUE_TQ;
    if (not is_transform_quantizer) {
        return false;
    }

    const auto& use_reorder = inner_json[kUseReorder.key];
    // An omitted reorder_source uses InnerIndexParameter's default precise source.
    const bool reorders_from_base =
        inner_json.Contains(kReorderSource.key) and inner_json[kReorderSource.key].IsString() and
        inner_json[kReorderSource.key].GetString() == HGRAPH_REORDER_SOURCE_BASE;
    const bool has_precise_decode_source =
        use_reorder.IsBool() and use_reorder.GetBool() and not reorders_from_base;
    return not has_precise_decode_source;
}

bool
RequiresRawVectorForMRLERaBitQSplit(const JsonType& inner_json) {
    const auto& codes_type = inner_json[BASE_CODES_KEY][CODES_TYPE_KEY];
    return codes_type.IsString() and codes_type.GetString() == RABITQ_SPLIT_CODES and
           RequiresRawVectorForTransformQuantizer(inner_json);
}

bool
InnerIndexParameter::MapExternalGraphBuildOption(std::string_view key,
                                                 const JsonType& value,
                                                 JsonType& json) {
    if (key == HGRAPH_BUILD_THREAD_COUNT) {
        json[kBuildThreads.key].SetJson(value);
    } else if (key == HGRAPH_USE_REORDER) {
        json[kUseReorder.key].SetJson(value);
    } else if (key == STORE_RAW_VECTOR) {
        ApplyHoldMoldsToIndexCodes(json, value.GetBool());
        json[kStoreRawVector.key].SetJson(value);
    } else {
        return false;
    }
    return true;
}

bool
InnerIndexParameter::MapExternalBuildOption(BuildOptionProfile profile,
                                            std::string_view key,
                                            const JsonType& value,
                                            JsonType& json) {
    const char* destination = nullptr;
    if (key == USE_ATTRIBUTE_FILTER) {
        destination = kAttributeFilter.key;
    } else if ((profile == BuildOptionProfile::IVF && key == IVF_THREAD_COUNT) ||
               (profile == BuildOptionProfile::BruteForce && key == BRUTE_FORCE_THREAD_COUNT)) {
        destination = kBuildThreads.key;
    } else if ((profile == BuildOptionProfile::IVF && key == IVF_USE_REORDER) ||
               (profile == BuildOptionProfile::BruteForce && key == BRUTE_FORCE_USE_RESIDUAL)) {
        destination = kUseReorder.key;
    } else if ((profile == BuildOptionProfile::IVF && key == TRAIN_SAMPLE_COUNT_KEY) ||
               (profile == BuildOptionProfile::HGraph && key == HGRAPH_TRAIN_SAMPLE_COUNT)) {
        destination = kTrainSampleCount.key;
    } else if (profile == BuildOptionProfile::HGraph && key == HGRAPH_LABEL_REMAP_TYPE) {
        destination = kLabelRemap.key;
    } else if (profile == BuildOptionProfile::HGraph && key == HGRAPH_REORDER_SOURCE) {
        destination = kReorderSource.key;
    }
    if (destination == nullptr) {
        return false;
    }
    json[destination].SetJson(value);
    return true;
}

void
InnerIndexParameter::WriteLabelRemapType(JsonType& json) const {
    kLabelRemap.Write(json, *this);
}

void
InnerIndexParameter::ReadUseReorder(const JsonType& json, bool required) {
    if (required) {
        kUseReorder.ReadPresent(json, *this);
    } else {
        kUseReorder.Read(json, *this);
    }
}

void
InnerIndexParameter::WriteDefaultBuildThreads(JsonType& json) {
    WriteDefaultBuildThreads(json, static_cast<int64_t>(InnerIndexParameter{}.build_thread_count));
}

void
InnerIndexParameter::WriteDefaultBuildThreads(JsonType& json, int64_t count) {
    // The external default configuration historically stores a signed number.
    json[kBuildThreads.key].SetInt64(count);
}

void
InnerIndexParameter::WriteDefaultReorderOption(JsonType& json) {
    InnerIndexParameter{}.WriteUseReorder(json);
}

void
InnerIndexParameter::WriteDefaultAttributeFilterOption(JsonType& json) {
    kAttributeFilter.Write(json, InnerIndexParameter{});
}

void
InnerIndexParameter::WriteDefaultRawVectorOption(JsonType& json) {
    kStoreRawVector.Write(json, InnerIndexParameter{});
}

void
InnerIndexParameter::WriteUseReorder(JsonType& json) const {
    kUseReorder.Write(json, *this);
}

void
InnerIndexParameter::FromJson(const JsonType& json) {
    ReadUseReorder(json);

    kReorderSource.Read(json, *this);
    CHECK_ARGUMENT(this->reorder_source == HGRAPH_REORDER_SOURCE_PRECISE ||
                       this->reorder_source == HGRAPH_REORDER_SOURCE_BASE,
                   fmt::format("invalid reorder_source: {}, supported values are \"{}\" and \"{}\"",
                               this->reorder_source,
                               HGRAPH_REORDER_SOURCE_PRECISE,
                               HGRAPH_REORDER_SOURCE_BASE));

    kAttributeFilter.Read(json, *this);

    if (this->use_attribute_filter) {
        this->attr_inverted_interface_param =
            std::make_shared<AttributeInvertedInterfaceParameter>();
        if (json.Contains(ATTR_PARAMS_KEY)) {
            this->attr_inverted_interface_param->FromJson(json[ATTR_PARAMS_KEY]);
        }
    }

    kBuildThreads.Read(json, *this);

    kLabelRemap.Read(json, *this);

    if (this->use_reorder && this->reorder_source != HGRAPH_REORDER_SOURCE_BASE) {
        CHECK_ARGUMENT(
            json.Contains(PRECISE_CODES_KEY),
            fmt::format("ivf parameters must contains {} when enable reorder", PRECISE_CODES_KEY));
        this->precise_codes_param = CreateFlattenParam(json[PRECISE_CODES_KEY]);
    }

    kStoreRawVector.Read(json, *this);

    if (this->store_raw_vector) {
        this->raw_vector_param = CreateFlattenParam(json[RAW_VECTOR_KEY]);
    }

    if (json.Contains(EXTRA_INFO_KEY)) {
        this->extra_info_param = std::make_shared<ExtraInfoDataCellParameter>();
        this->extra_info_param->FromJson(json[EXTRA_INFO_KEY]);
    }

    if (json.Contains(kTrainSampleCount.key)) {
        kTrainSampleCount.ReadPresent(json, *this);
        CHECK_ARGUMENT(
            this->train_sample_count >= 512,
            fmt::format("train_sample_count must be greater than or equal to 512, got: {}",
                        this->train_sample_count));
    }
}

JsonType
InnerIndexParameter::ToJson() const {
    JsonType json;
    WriteUseReorder(json);
    kReorderSource.Write(json, *this);
    kBuildThreads.Write(json, *this);
    kLabelRemap.Write(json, *this);
    kAttributeFilter.Write(json, *this);
    if (use_reorder && this->reorder_source != HGRAPH_REORDER_SOURCE_BASE) {
        json[PRECISE_CODES_KEY].SetJson(this->precise_codes_param->ToJson());
    }
    kStoreRawVector.Write(json, *this);
    if (this->store_raw_vector) {
        json[RAW_VECTOR_KEY].SetJson(this->raw_vector_param->ToJson());
    }
    if (this->extra_info_param) {
        json[EXTRA_INFO_KEY].SetJson(this->extra_info_param->ToJson());
    }
    if (this->use_attribute_filter) {
        json[ATTR_PARAMS_KEY].SetJson(this->attr_inverted_interface_param->ToJson());
    }

    kTrainSampleCount.Write(json, *this);

    return json;
}
bool
InnerIndexParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(InnerIndexParameter, p, other);
    CHECK_FIELD_EQ(*this, *p, use_reorder);
    CHECK_FIELD_EQ(*this, *p, reorder_source);
    if (this->use_reorder && this->reorder_source != HGRAPH_REORDER_SOURCE_BASE) {
        CHECK_SUB_PARAM(*this, *p, precise_codes_param);
    }
    CHECK_FIELD_EQ(*this, *p, use_attribute_filter);
    CHECK_FIELD_EQ(*this, *p, label_remap_type);
    return true;
}
}  // namespace vsag
