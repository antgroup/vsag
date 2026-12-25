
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

#include <cstdint>
#include <cstring>

#include "vector_transformer.h"

namespace vsag {

struct FHTMeta : public TransformerMeta {};

class FhtKacRotator : public VectorTransformer {
public:
    explicit FhtKacRotator(Allocator* allocator, int64_t dim);

    ~FhtKacRotator() override = default;

    void
    Transform(const float* data, float* rotated_vec, uint8_t* meta = nullptr) const override;

    void
    InverseTransform(const float* data, float* rotated_vec) const override;

    // Snapshot readers may require a specific butterfly evaluation order.
    using Butterfly = void (*)(float*, uint64_t);
    void
    TransformWith(const float* data, float* rotated_vec, Butterfly butterfly) const;

    void
    InverseTransformWith(const float* data, float* rotated_vec, Butterfly butterfly) const;

    void
    Serialize(StreamWriter& writer) const override;

    void
    Deserialize(StreamReader& reader) override;

    void
    Train(const float* data, uint64_t count) override;

    bool
    IsTrainingDataIndependent() const override {
        return true;
    }

    void
    Train();

    void
    CopyFlip(uint8_t* out_flip) const;

    [[nodiscard]] bool
    SameRotation(const FhtKacRotator& other) const {
        return input_dim_ == other.input_dim_ and flip_ == other.flip_;
    }

    static constexpr uint64_t BYTE_LEN = 8;
    static constexpr int ROUND = 4;

private:
    uint64_t flip_offset_{0};

    std::vector<uint8_t> flip_;

    uint64_t trunc_dim_{0};

    float fac_{0};
};
}  //namespace vsag
