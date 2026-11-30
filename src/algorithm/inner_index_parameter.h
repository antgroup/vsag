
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

#include <string_view>

#include "parameter.h"
#include "typing.h"
#include "utils/pointer_define.h"
#include "vsag/constants.h"

namespace vsag {
DEFINE_POINTER(InnerIndexParameter);
DEFINE_POINTER2(ExtraInfoDataCellParam, ExtraInfoDataCellParameter);
DEFINE_POINTER2(FlattenInterfaceParam, FlattenInterfaceParameter);
DEFINE_POINTER2(AttributeInvertedInterfaceParam, AttributeInvertedInterfaceParameter);

enum class RaBitQSplitDiagnostics { IncludeQueryValue, OmitQueryValue };

struct RaBitQSplitConfig {
    static void
    RequireBaseBits(const JsonType& external_json);

    static void
    RequireReorder(const JsonType& external_json);

    static RaBitQSplitConfig
    ReadBitLayout(const JsonType& external_json, RaBitQSplitDiagnostics diagnostics);

    void
    WriteQuantizerConfig(JsonType& quantizer_json) const;

    bool enabled{false};
    int64_t filter_bits{0};
    int64_t supplement_bits{0};

    int64_t
    TotalBits() const {
        return filter_bits + supplement_bits;
    }
};

RaBitQSplitConfig
ParseRaBitQSplitConfig(const JsonType& external_json);

void
ApplyRaBitQSplitConfig(const RaBitQSplitConfig& config, JsonType& inner_json);

JsonType
ApplyHoldMoldsToQuantizer(const JsonType& source_json, bool hold_molds);

JsonType
BuildDefaultGraphFlattenConfig(const std::string& quantization_type,
                               const std::string& io_type,
                               const std::string& tq_chain = "",
                               bool hold_molds = false);

void
ApplyHoldMoldsToIndexCodes(JsonType& parameters, bool hold_molds);

void
ValidateMRLEDim(const JsonType& external_json, uint64_t dim);

bool
RequiresRawVectorForTransformQuantizer(const JsonType& inner_json);

bool
RequiresRawVectorForMRLERaBitQSplit(const JsonType& inner_json);

class InnerIndexParameter : public Parameter {
public:
    static bool
    MapExternalGraphBuildOption(std::string_view key, const JsonType& value, JsonType& json);

    enum class BuildOptionProfile { HGraph, IVF, BruteForce };

    static bool
    MapExternalBuildOption(BuildOptionProfile profile,
                           std::string_view key,
                           const JsonType& value,
                           JsonType& json);

    explicit InnerIndexParameter() = default;

    ~InnerIndexParameter() override = default;

    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    bool
    CheckCompatibility(const vsag::ParamPtr& other) const override;

public:
    bool use_reorder{false};
    std::string reorder_source{HGRAPH_REORDER_SOURCE_PRECISE};
    FlattenInterfaceParamPtr precise_codes_param{nullptr};

    bool use_attribute_filter{false};

    uint64_t build_thread_count{1};

    void
    WriteLabelRemapType(JsonType& json) const;

    static void
    WriteDefaultReorderOption(JsonType& json);

    static void
    WriteDefaultBuildThreads(JsonType& json);

    static void
    WriteDefaultBuildThreads(JsonType& json, int64_t count);

    static void
    WriteDefaultAttributeFilterOption(JsonType& json);

    static void
    WriteDefaultRawVectorOption(JsonType& json);

    LabelRemapType label_remap_type{LabelRemapType::PG};

    int64_t train_sample_count{MAX_TRAIN_COUNT};

    bool store_raw_vector{false};
    FlattenInterfaceParamPtr raw_vector_param{nullptr};

    ExtraInfoDataCellParamPtr extra_info_param{nullptr};

    AttributeInvertedInterfaceParamPtr attr_inverted_interface_param{nullptr};

protected:
    void
    ReadUseReorder(const JsonType& json, bool required = false);

    void
    WriteUseReorder(JsonType& json) const;
};
}  // namespace vsag
