// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>

#include "basic_types.h"
#include "quantization/rabitq_quantization/rabitq_build_row.h"

namespace vsag {

class ByteBuffer;
class StreamReader;
class StreamWriter;

// The split datacell owns the fixed-size supplement layout and its selected IO backend.
class FusedSupplementStorage {
public:
    virtual ~FusedSupplementStorage() = default;
    virtual void
    ResizeSupplement(InnerIdType capacity) = 0;
    virtual void
    WriteSupplement(InnerIdType id, const uint8_t* code) = 0;
    virtual void
    ReadSupplements(const InnerIdType* ids, uint64_t count, uint8_t* codes) const = 0;
    virtual void
    SerializeSupplement(StreamWriter& writer) = 0;
    virtual void
    DeserializeSupplement(StreamReader& reader, uint64_t expected_size) = 0;
    virtual bool
    SupplementInMemory() const = 0;
    /// Synchronous commit boundary for replacement-style supplement updates
    /// (SetNodeCodes with replacing=true): flush pending buffered writes of
    /// the supplement store now and latch hard failures, BEFORE the caller
    /// discards its recovery copy. Defaulted to a no-op: in-memory stores have
    /// no deferred state, and overriding is only required for disk-backed
    /// stores whose writes defer their flush.
    virtual void
    FlushSupplement() {
    }
};

struct RaBitQFusedCodeView {
    const uint8_t* one_bit_code{nullptr};
    const uint8_t* supplement_code{nullptr};
    uint32_t cluster_id{0};
    std::shared_ptr<ByteBuffer> owned_supplement{};
    std::shared_ptr<ByteBuffer> owned_filter{};

    [[nodiscard]] bool
    HasSupplement() const {
        return supplement_code != nullptr;
    }
};

/**
 * Internal non-owning bridge between the RaBitQ model/query processor and a fused node slab.
 *
 * Fused codes use cluster-residual semantics. The legacy split 1+7 format stores HNSW-compatible
 * BinData/ExData records; the x=1..4 native formats retain the ordinary split bit-plane encoding.
 * Callers must retain the cluster id and use the fused distance methods selected by the codec.
 */
class RabitQFusedInterface {
public:
    virtual ~RabitQFusedInterface() = default;

    virtual bool
    HasExternalSupplement() const {
        return false;
    }

    [[nodiscard]] virtual bool
    GetFusedCodeView(InnerIdType id, RaBitQFusedCodeView& view) const = 0;

    virtual void
    SetFusedCodes(InnerIdType id,
                  uint32_t cluster_id,
                  const uint8_t* one_bit_code,
                  const uint8_t* supplement_code) = 0;

    virtual void
    PrefetchFusedCodes(InnerIdType id, bool include_supplement) const = 0;

    // Used for external storage only. Includes any retained records from failed updates.
    virtual void
    ReadSupplements(const InnerIdType* ids, uint64_t count, uint8_t* codes) const = 0;

    [[nodiscard]] uint64_t
    SupplementBatchSize(uint64_t count) const {
        constexpr uint64_t max_batch_bytes = 256 * 1024;
        return std::min(count, std::max<uint64_t>(1, max_batch_bytes / FusedSupplementCodeSize()));
    }

    [[nodiscard]] virtual uint64_t
    FusedOneBitCodeSize() const = 0;

    [[nodiscard]] virtual uint64_t
    FusedSupplementCodeSize() const = 0;

    // A filter view always exposes the hot code and cluster. With an external supplement
    // it can omit the cold code. Full-distance evaluation requires a complete view.
    [[nodiscard]] virtual bool
    GetFusedFilterView(InnerIdType id, RaBitQFusedCodeView& view) const {
        return GetFusedCodeView(id, view);
    }

    // Only distance evaluation may consume physical filters. Codec callers use planes.
    virtual bool
    UsesLanePacking() const {
        return false;
    }
    virtual bool
    GetScoringFilterView(InnerIdType id, RaBitQFusedCodeView& view) const {
        return GetFusedFilterView(id, view);
    }

    // The caller retains the storage read lock for the lifetime of these views.
    [[nodiscard]] virtual bool
    GetFusedCodeViews(const InnerIdType* ids,
                      uint64_t count,
                      RaBitQFusedCodeView* views,
                      bool /*prefetch*/) const {
        for (uint64_t i = 0; i < count; ++i) {
            if (not GetFusedCodeView(ids[i], views[i])) {
                return false;
            }
        }
        return true;
    }
};

}  // namespace vsag
