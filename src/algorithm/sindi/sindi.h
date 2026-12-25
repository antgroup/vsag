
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

#include "algorithm/sindi_v2/sindi_v2.h"

namespace vsag {

// Compatibility entry point for the historical factory name and window-first writer.
// Build, mutation, query, analysis and all reads use the V2 implementation.
class SINDI final : public SINDIV2 {
public:
    static ParamPtr
    CheckAndMappingExternalParam(const JsonType& external_param,
                                 const IndexCommonParam& common_param);

    explicit SINDI(const SINDIParameterPtr& param, const IndexCommonParam& common_param);
    SINDI(const ParamPtr& param, const IndexCommonParam& common_param)
        : SINDI(std::dynamic_pointer_cast<SINDIParameter>(param), common_param) {
    }

    std::string
    GetName() const override {
        return INDEX_SINDI;
    }
    IndexType
    GetIndexType() const override {
        return IndexType::SINDI;
    }
    InnerIndexPtr
    Clone(const IndexCommonParam& common) override;

    using SINDIV2::Serialize;
    void
    Serialize(StreamWriter& writer) const override;

private:
    MetadataPtr
    collect_streaming_header() const override;
    void
    serialize_streaming_body(StreamWriter& writer) const override;
    void
    serialize_windows(StreamWriter& writer) const;
};
}  // namespace vsag
