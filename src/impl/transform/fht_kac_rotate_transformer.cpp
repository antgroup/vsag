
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

#include "fht_kac_rotate_transformer.h"

#include <cmath>
#include <cstring>
#include <random>

#include "common.h"
#include "simd/rabitq_simd.h"

namespace vsag {

inline uint64_t
floor_log2(uint64_t x) {  //smaller or equal
    uint64_t ret = 0;
    while (x > 1) {
        ret++;
        x >>= 1;
    }
    return ret;
}

void
FhtKacRotator::CopyFlip(uint8_t* out_flip) const {
    std::copy(flip_.data(), flip_.data() + flip_.size(), out_flip);
}

FhtKacRotator::FhtKacRotator(Allocator* allocator, int64_t dim)
    : VectorTransformer(allocator, dim) {
    this->type_ = VectorTransformerType::FHT;
    flip_offset_ = (this->input_dim_ + 7) / BYTE_LEN;
    flip_.resize(ROUND * flip_offset_);
    uint64_t bottom_log_dim = floor_log2(dim);
    trunc_dim_ = 1 << bottom_log_dim;
    // trunc_dim_ is a power of two. Avoid approximate reciprocal square roots in fast builds.
    fac_ = std::ldexp((bottom_log_dim & 1U) != 0 ? 0x1.6a09e6p-1F : 1.0F,
                      -static_cast<int>(bottom_log_dim / 2));
}

void
FhtKacRotator::Train() {
    // Fixed seed: the flip signs are an arbitrary choice among equally valid rotations, so
    // a constant seed costs nothing in quality but makes construction reproducible. Seeding
    // from std::random_device made every process use a different rotation, which in turn
    // made the quantized codes, the graph, and therefore search results differ run to run.
    // Seed is overridable only so that the quality spread across seeds can be measured
    // during validation; production uses the fixed default.
    // Read the override once: Train() can run again when an index is deserialized or re-trained,
    // and the rotation must not change underneath already encoded vectors.
    static const uint32_t overridden_flip_seed = []() {
        const char* env = std::getenv("VSAG_FHT_SEED");
        return env == nullptr ? 0x46485431U  // "FHT1"
                              : static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
    }();
    const uint32_t flip_seed = overridden_flip_seed;
    std::mt19937 gen(flip_seed);  // Mersenne Twister RNG
    std::uniform_int_distribution<int> dist(0, 255);
    for (auto& i : flip_) {
        i = static_cast<uint8_t>(dist(gen));
    }
}

void
FhtKacRotator::Train(const float* data, uint64_t count) {
    this->Train();
}

void
FhtKacRotator::Transform(const float* data, float* rotated_vec, uint8_t* /*meta*/) const {
    TransformWith(data, rotated_vec, FHTRotate);
}

void
FhtKacRotator::TransformWith(const float* data, float* rotated_vec, Butterfly butterfly) const {
    auto dim = static_cast<uint64_t>(this->input_dim_);
    std::memcpy(rotated_vec, data, sizeof(float) * dim);
    if (trunc_dim_ == dim) {
        for (int flip_time = 0; flip_time < ROUND; flip_time++) {
            FlipSign(flip_.data() + flip_time * flip_offset_, rotated_vec, dim);
            butterfly(rotated_vec, trunc_dim_);
            VecRescale(rotated_vec, trunc_dim_, fac_);
        }
        return;
    }

    uint64_t start = dim - trunc_dim_;

    for (int flip_time = 0; flip_time < ROUND; flip_time += 2) {
        FlipSign(flip_.data() + flip_time * flip_offset_, rotated_vec, dim);
        butterfly(rotated_vec, trunc_dim_);
        VecRescale(rotated_vec, trunc_dim_, fac_);
        KacsWalk(rotated_vec, dim);

        FlipSign(flip_.data() + (flip_time + 1) * flip_offset_, rotated_vec, dim);
        butterfly(rotated_vec + start, trunc_dim_);
        VecRescale(rotated_vec + start, trunc_dim_, fac_);
        KacsWalk(rotated_vec, dim);
    }
    VecRescale(rotated_vec, dim, 0.25F);
    //origin vec(x,y), after kacs_walk_generic() -> (x+y, x-y),should be resize by sqrt(0.5) for each KacsWalk() to make the len of vector consistent
}
void
FhtKacRotator::InverseTransform(float const* data, float* rotated_vec) const {
    InverseTransformWith(data, rotated_vec, FHTRotate);
}

void
FhtKacRotator::InverseTransformWith(const float* data,
                                    float* rotated_vec,
                                    Butterfly butterfly) const {
    auto dim = static_cast<uint64_t>(this->input_dim_);

    std::memcpy(rotated_vec, data, sizeof(float) * dim);
    if (trunc_dim_ == dim) {
        for (int flip_time = ROUND - 1; flip_time >= 0; flip_time--) {
            butterfly(rotated_vec, trunc_dim_);
            VecRescale(rotated_vec, trunc_dim_, fac_);
            FlipSign(flip_.data() + flip_time * flip_offset_, rotated_vec, dim);
        }
        return;
    }

    uint64_t start = dim - trunc_dim_;

    VecRescale(rotated_vec, dim, 0.25F);
    for (int flip_time = ROUND - 1; flip_time > 0; flip_time -= 2) {
        KacsWalk(rotated_vec, dim);
        butterfly(rotated_vec + start, trunc_dim_);
        VecRescale(rotated_vec + start, trunc_dim_, fac_);
        FlipSign(flip_.data() + flip_time * flip_offset_, rotated_vec, dim);

        KacsWalk(rotated_vec, dim);
        butterfly(rotated_vec, trunc_dim_);
        VecRescale(rotated_vec, trunc_dim_, fac_);
        FlipSign(flip_.data() + (flip_time - 1) * flip_offset_, rotated_vec, dim);
    }
}

void
FhtKacRotator::Serialize(StreamWriter& writer) const {
    StreamWriter::WriteVector(writer, this->flip_);
}

void
FhtKacRotator::Deserialize(StreamReader& reader) {
    uint64_t flip_size;
    StreamReader::ReadObj(reader, flip_size);
    CHECK_ARGUMENT(flip_size == ROUND * flip_offset_, "serialized FHT model dimension mismatch");
    reader.Read(reinterpret_cast<char*>(this->flip_.data()), flip_size);
}

}  // namespace vsag
