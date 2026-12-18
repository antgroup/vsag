// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "inner_string_params.h"
#include "quantization/quantizer_parameter.h"

namespace vsag {

inline constexpr char QUANTIZATION_TYPE_VALUE_GDAQ[] = "gdaq";

// Separate implicit ingestion from public Train and imported models without
// exposing the concrete IO template arguments to HGraph.
class GDAQTraining {
public:
    virtual ~GDAQTraining() = default;
    virtual void
    TrainForIngestion(const void* data, uint64_t count, bool fresh_build) = 0;
};

class GDAQParameter final : public QuantizerParameter {
public:
    GDAQParameter() : QuantizerParameter(QUANTIZATION_TYPE_VALUE_GDAQ) {
    }

    void
    FromJson(const JsonType& json) override {
        CHECK_ARGUMENT(Parameter::TryToParseType(json) == QUANTIZATION_TYPE_VALUE_GDAQ,
                       "expected gdaq quantizer");
    }

    JsonType
    ToJson() const override {
        JsonType json;
        json[TYPE_KEY].SetString(QUANTIZATION_TYPE_VALUE_GDAQ);
        return json;
    }
};

}  // namespace vsag
