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

#include <memory>

#include "ginger_pca_codec.h"
#include "storage/stream_reader.h"

namespace vsag {

// Projection axes use the unrotated TQ4 layout. Database navigation codes
// have a separate rotation in the lower-dimensional coordinate system.
class GingerPcaProjection {
public:
    GingerPcaProjection(Allocator* allocator, uint64_t input_dim)
        : allocator_(allocator), input_dim_(input_dim), axes_(allocator) {
    }

    void
    Train(const float* data, uint64_t count, uint64_t requested_dim);

    void
    Project(const float* input, float* projected) const;

    void
    Load(StreamReader& reader, uint64_t output_dim);

    uint64_t
    Dim() const {
        return axes_.size() / GingerPcaCodec::CodeSize(input_dim_);
    }

    const Vector<uint8_t>&
    Axes() const {
        return axes_;
    }

    const GingerPcaCodec*
    Codec() const {
        return navigation_.get();
    }

    uint64_t
    GetMemoryUsage() const;

    static uint64_t
    TileBytes(uint64_t input_dim, uint64_t output_dim);

private:
    void
    PackTiles();

    void
    Init(uint64_t output_dim);

    Allocator* allocator_;
    uint64_t input_dim_;
    Vector<uint8_t> axes_;
    // Derived D2 tiles are never serialized. The original TQ4 axes stay authoritative.
    Vector<uint8_t> tiles_{allocator_};
    Vector<float> steps_{allocator_};
    std::unique_ptr<GingerPcaCodec> projection_;
    std::unique_ptr<GingerPcaCodec> navigation_;
};

}  // namespace vsag
