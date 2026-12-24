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

#include "ginger_pca_projection.h"

#include <cmath>
#include <cstring>
#include <limits>

#include "common.h"
#include "impl/transform/pca_transformer.h"

namespace vsag {
namespace {

bool
valid_shape(uint64_t input_dim, uint64_t output_dim) {
    return output_dim < input_dim and input_dim <= std::numeric_limits<int32_t>::max();
}

}  // namespace

void
GingerPcaProjection::Init(uint64_t output_dim) {
    CHECK_ARGUMENT(valid_shape(input_dim_, output_dim), "invalid Ginger PCA projection shape");
    axes_.resize(output_dim * GingerPcaCodec::CodeSize(input_dim_));
    if (output_dim == 0) {
        projection_.reset();
        navigation_.reset();
        return;
    }
    projection_ = std::make_unique<GingerPcaCodec>(allocator_, input_dim_);
    navigation_ = std::make_unique<GingerPcaCodec>(allocator_, output_dim);
}

void
GingerPcaProjection::Train(const float* data, uint64_t count, uint64_t requested_dim) {
    CHECK_ARGUMENT(valid_shape(input_dim_, requested_dim), "invalid Ginger PCA projection shape");
    PCATransformer pca(
        allocator_, static_cast<int64_t>(input_dim_), static_cast<int64_t>(requested_dim));
    const auto dim = pca.TrainGinger(data, count, requested_dim == 0);
    Init(dim);
    for (uint64_t i = 0; i < dim; ++i) {
        GingerPcaCodec::EncodeAxis(pca.GetPCAMatrix() + i * input_dim_,
                                   input_dim_,
                                   axes_.data() + i * GingerPcaCodec::CodeSize(input_dim_));
    }
}

void
GingerPcaProjection::Load(StreamReader& reader, uint64_t output_dim) {
    const auto stride = GingerPcaCodec::CodeSize(input_dim_);
    const bool has_axes = reader.GetCursor() <= reader.Length() and
                          output_dim <= (reader.Length() - reader.GetCursor()) / stride;
    CHECK_ARGUMENT(has_axes, "truncated Ginger PCA axes");
    Init(output_dim);
    if (output_dim == 0) {
        return;
    }
    reader.Read(reinterpret_cast<char*>(axes_.data()), axes_.size());
    for (uint64_t i = 0; i < output_dim; ++i) {
        float meta[2];
        std::memcpy(meta, axes_.data() + i * stride, sizeof(meta));
        const bool valid_scale = std::isfinite(meta[0]) and std::isfinite(meta[1]) and meta[1] > 0;
        CHECK_ARGUMENT(valid_scale, "invalid Ginger PCA axis scale");
    }
}

void
GingerPcaProjection::Project(const float* input, float* projected) const {
    Vector<uint8_t> query(GingerPcaCodec::QuerySize(input_dim_), allocator_);
    GingerPcaCodec::EncodeProjectionQuery(input, input_dim_, query.data());
    const auto stride = GingerPcaCodec::CodeSize(input_dim_);
    const auto dim = Dim();
    uint64_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const uint8_t* axis = axes_.data() + i * stride;
        const uint8_t* rows[4] = {axis, axis + stride, axis + 2 * stride, axis + 3 * stride};
        projection_->DotBatch4(query.data(), rows, projected + i);
    }
    for (; i < dim; ++i) {
        projected[i] = projection_->Dot(query.data(), axes_.data() + i * stride);
    }
}

uint64_t
GingerPcaProjection::GetMemoryUsage() const {
    return sizeof(*this) + axes_.capacity() +
           (projection_ ? 2 * sizeof(GingerPcaCodec) + projection_->GetMemoryUsage() +
                              navigation_->GetMemoryUsage()
                        : 0);
}

}  // namespace vsag
