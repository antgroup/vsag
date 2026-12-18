// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "inner_string_params.h"
#include "quantization/quantizer_parameter.h"

namespace vsag {

inline constexpr char QUANTIZATION_TYPE_VALUE_GDAQ_J[] = "gdaq_j";

class GDAQParameter final : public QuantizerParameter {
public:
    GDAQParameter() : QuantizerParameter(QUANTIZATION_TYPE_VALUE_GDAQ_J) {
    }

    void
    FromJson(const JsonType& json) override {
        CHECK_ARGUMENT(Parameter::TryToParseType(json) == QUANTIZATION_TYPE_VALUE_GDAQ_J,
                       "expected gdaq_j quantizer");
    }

    JsonType
    ToJson() const override {
        JsonType json;
        json[TYPE_KEY].SetString(QUANTIZATION_TYPE_VALUE_GDAQ_J);
        return json;
    }
};

}  // namespace vsag
