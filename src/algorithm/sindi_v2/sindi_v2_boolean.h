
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

#include "algorithm/sindi/term_id_mapper.h"
#include "algorithm/sindi_v2/sindi_v2_parameter.h"
#include "datacell/flatten_interface.h"
#include "datacell/sindi_search_term_datacell.h"
#include "impl/label_table/label_table.h"

namespace vsag {

// Borrowed under the SINDI_V2 index's shared lock.
struct SindiV2BooleanIndex {
    const SindiSearchTermDataCell& cell;
    const LabelTable& labels;
    const TermIdMapper* mapper;
    uint32_t window_size;
    SparseValueQuantizationType encoding;
    const QuantizationParams* quantization;
    Allocator* allocator;

    [[nodiscard]] static std::string
    EmptyStatistics(const SINDIV2SearchParameter& param);

    static void
    Validate(const SINDIV2SearchParameter& param, bool pruned, int64_t k) {
        const bool valid_depth = param.n_candidate == 0 || param.n_candidate >= k;
        CHECK_ARGUMENT(valid_depth, "structured search requires n_candidate >= k");
        const bool complete = !pruned && param.query_prune_ratio == 0 &&
                              param.term_prune_ratio == 0 && param.term_retain_threshold == 0;
        CHECK_ARGUMENT(complete, "structured search requires unpruned postings and query");
        const bool serial = param.window_parallelism == 1 && param.filter_callback_limit == 0 &&
                            !param.enable_time_record;
        CHECK_ARGUMENT(serial,
                       "structured search requires serial KNN without callback or time limits");
    }

    [[nodiscard]] DatasetPtr
    HardAnd(const SINDIV2SearchParameter& param,
            const FlattenInterface* forward,
            const SparseVector& query,
            int64_t k,
            const FilterPtr& filter,
            const std::optional<float>& threshold) const;

    [[nodiscard]] DatasetPtr
    SoftAnd(const SINDIV2SearchParameter& param,
            const SparseVector& query,
            const FlattenInterface& forward,
            uint64_t count,
            int64_t k,
            const FilterPtr& filter,
            const std::optional<float>& threshold) const;
};

}  // namespace vsag
