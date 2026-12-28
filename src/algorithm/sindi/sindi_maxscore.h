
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

#include "datacell/immutable_sindi_term_datacell.h"

namespace vsag {

// Query-local MaxScore over SINDI's value-ordered lists. The same scratch is
// reused across windows. No posting, bound or cursor is owned by the index.
class SindiMaxScore {
public:
    SindiMaxScore(uint32_t window_size, SparseValueQuantizationType type, Allocator* allocator);

    // Returns true when the filter callback budget ends the entire search.
    [[nodiscard]] bool
    SearchWindow(uint32_t window,
                 const MutableSindiTermDataCell* mutable_data,
                 const ImmutableSindiTermDataCell* immutable_data,
                 const SparseVector& query,
                 const InnerSearchParam& param,
                 MaxHeap& heap,
                 const uint64_t* filter_callback_remaining);

private:
    struct Term {
        SindiTermPostingView posting;
        double weight;
        double bound;
        double remaining;
    };

    void
    Accumulate(double cutoff);

    [[nodiscard]] float
    Value(const SindiTermPostingView& posting, uint32_t i) const;

    SparseValueQuantizationType type_;
    uint32_t code_size_;
    Vector<Term> terms_;
    Vector<double> scores_;
    Vector<uint16_t> candidates_;
};

}  // namespace vsag
