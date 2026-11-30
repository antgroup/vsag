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
#include <string_view>

#include "inner_string_params.h"
#include "json_types.h"
#include "quantization/saq_quantization/saq_quantizer_parameter.h"
#include "vsag/constants.h"

namespace vsag {

inline bool
MapProductQuantizerDimension(std::string_view key,
                             const JsonType& value,
                             JsonType& parameters,
                             const char* base_section) {
    if (key != HGRAPH_BASE_PQ_DIM) {
        return false;
    }
    parameters[base_section][QUANTIZATION_PARAMS_KEY][PRODUCT_QUANTIZATION_DIM_KEY].SetJson(value);
    return true;
}

// Base codes live under different objects for graph and bucket indexes.
inline bool
MapRaBitQQuantizerOption(std::string_view key,
                         const JsonType& value,
                         JsonType& parameters,
                         const char* base_section) {
    struct Route {
        const char* key;
        const char* field;
        bool base;
        bool precise;
    };
    static const Route routes[] = {
        {RABITQ_PCA_DIM, PCA_DIM_KEY, true, false},
        {RABITQ_USE_FHT, USE_FHT_KEY, true, false},
        {RABITQ_BITS_PER_DIM_BASE, RABITQ_BITS_PER_DIM_BASE, true, false},
        {RABITQ_BITS_PER_DIM_QUERY, RABITQ_BITS_PER_DIM_QUERY, true, false},
        {RABITQ_BITS_PER_DIM_PRECISE, RABITQ_BITS_PER_DIM_BASE, false, true},
        {FAST_ENCODE_RABITQ, FAST_ENCODE_RABITQ, true, true},
        {FAST_ENCODE_RABITQ_ROUNDS, FAST_ENCODE_RABITQ_ROUNDS, true, true},
    };
    for (const auto& route : routes) {
        if (key != route.key) {
            continue;
        }
        if (route.base) {
            parameters[base_section][QUANTIZATION_PARAMS_KEY][route.field].SetJson(value);
        }
        if (route.precise) {
            parameters[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][route.field].SetJson(value);
        }
        return true;
    }
    return false;
}

enum class RaBitQIndexConfig { HGraph, Pyramid, IVF };

// These options have historically had different destinations or availability by index.
inline bool
MapRaBitQIndexOption(std::string_view key,
                     const JsonType& value,
                     JsonType& parameters,
                     RaBitQIndexConfig index) {
    const bool is_ivf = index == RaBitQIndexConfig::IVF;
    if (key != RABITQ_ERROR_RATE && !(is_ivf && key == RABITQ_VERSION)) {
        return false;
    }
    const auto* field = key == RABITQ_ERROR_RATE ? RABITQ_ERROR_RATE : RABITQ_VERSION;
    parameters[is_ivf ? BUCKET_PARAMS_KEY : BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][field].SetJson(
        value);
    if (index == RaBitQIndexConfig::Pyramid) {
        parameters[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][field].SetJson(value);
    }
    return true;
}

inline bool
MapSAQQuantizerOption(const std::string& key,
                      const JsonType& value,
                      JsonType& parameters,
                      const char* base_section) {
    if (!SAQQuantizerParameter::IsOptionKey(key)) {
        return false;
    }
    parameters[base_section][QUANTIZATION_PARAMS_KEY][key].SetJson(value);
    return true;
}

}  // namespace vsag
