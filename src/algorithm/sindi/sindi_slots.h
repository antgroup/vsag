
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

#include "algorithm/sindi/sindi_parameter.h"
#include "quantization/sparse_quantization/sparse_quantizer.h"

namespace vsag {

// An occupied slot owns either an unpruned rerank code or a delta-coded list
// of original terms. Empty records are free. All access is under SINDI's lock.
class SindiSlots {
public:
    static constexpr uint64_t MAGIC = 0xD3494E4449534C01ULL;

    // A callback runs while the search holds a shared lock. Reject attempts
    // to upgrade it to a write lock, including through a nested search.
    class SearchScope {
    public:
        explicit SearchScope(const SindiSlots* slots) : slots_(slots), previous_(current_) {
            current_ = this;
        }

        ~SearchScope() {
            current_ = previous_;
        }

        static void
        CheckWrite(const SindiSlots* slots);

    private:
        static inline thread_local const SearchScope* current_{nullptr};
        const SindiSlots* slots_;
        const SearchScope* previous_;
    };

    SindiSlots(const SINDIParameter& param, const IndexCommonParam& common);

    Vector<uint8_t>
    Encode(const SparseVector& source, const SparseVector& pruned) const;

    void
    Terms(InnerIdType id, Vector<uint32_t>& terms) const;

    uint64_t
    MemoryUsage() const;

    IndexCommonParam common_param;
    Allocator* allocator;
    std::shared_ptr<SparseQuantizer<>> quantizer;
    Vector<Vector<uint8_t>> records;
    Vector<InnerIdType> free_ids;
    Vector<uint64_t> term_refs;
    Vector<uint32_t> counts;
    Vector<uint32_t> pending;
    Vector<uint32_t> window_usage;
};

}  // namespace vsag
