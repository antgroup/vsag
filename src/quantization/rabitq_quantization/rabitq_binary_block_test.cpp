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

#include <cmath>
#include <sstream>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "segment_quantizer.h"
#include "simd/rabitq_simd.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "unittest.h"

namespace vsag {
namespace {

TEST_CASE("Separate RaBitQ centers may share only identical FHT signs",
          "[ut][RaBitQuantizer][batch32]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int dim = 64;
    RaBitQuantizer<> a(dim, dim, 32, 1, true, false, allocator.get());
    RaBitQuantizer<> b(dim, dim, 32, 1, true, false, allocator.get());
    std::vector<float> data(static_cast<uint64_t>(dim) * 2, 1.0F);
    data[0] = -5.0F;
    REQUIRE(a.Train(data.data(), 1));
    REQUIRE(b.Train(data.data() + dim, 1));
    CHECK(a.HasSameFhtRotation(b));
    std::stringstream serialized;
    IOStreamWriter writer(serialized);
    b.Serialize(writer);
    b.ShareFusedModelFrom(a);
    CHECK(a.HasSameFhtRotation(b));
    std::stringstream shared;
    IOStreamWriter shared_writer(shared);
    b.Serialize(shared_writer);
    REQUIRE(serialized.str() == shared.str());

    // With no PCA the serialized model ends in the FHT signs. A different
    // container can supply a different seed even for the same dimension.
    auto bytes = serialized.str();
    bytes.back() ^= 1;
    std::istringstream input(bytes);
    IOStreamReader reader(input);
    RaBitQuantizer<> other(dim, dim, 32, 1, true, false, allocator.get());
    other.DeserializeChecked(reader);
    CHECK(not a.HasSameFhtRotation(other));
}

TEST_CASE("Packed binary distance recovery agrees with per-record L2",
          "[ut][RaBitQuantizer][batch32]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const int dim = GENERATE(8, 24, 31, 64, 960);
    constexpr uint64_t count = 67;
    constexpr auto batch = RaBitQuantizer<>::FASTSCAN_BATCH_SIZE;
    SegmentQuantizer model(dim, allocator.get());
    std::vector<float> data(count * dim);
    for (uint64_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.13F);
    }
    // Include a zero residual, and enough points for two blocks and a tail.
    REQUIRE(model.Train(data.data(), 1));
    auto stride = model.GetCodeSize();
    std::vector<uint8_t> codes(count * stride);
    for (uint64_t i = 0; i < count; ++i) {
        REQUIRE(model.EncodeOne(data.data() + i * dim, codes.data() + i * stride));
    }
    CHECK(model.PackBinaryBlocks(codes.data(), batch - 1).empty());
    const auto packed = model.PackBinaryBlocks(codes.data(), count);
    if (dim % 8 != 0) {
        CHECK(packed.empty());
        return;
    }
    REQUIRE(packed.size() == 2 * batch * stride);
    Computer<RaBitQuantizer<>> computer(&model, allocator.get());
    for (uint64_t q : {0, 32, 66}) {
        computer.SetQuery(data.data() + q * dim);
        std::vector<float> rotated(dim);
        std::vector<float> normalized(dim);
        model.RotateQuery(data.data() + q * dim, rotated.data());
        const auto norm = model.NormalizeQuery(rotated.data(), normalized.data());
        for (uint64_t i = 0; i < 2 * batch; i += batch) {
            float actual[batch];
            model.ComputePackedBinaryBlock(
                normalized.data(), norm, packed.data() + i * stride, actual);
            for (uint64_t j = 0; j < batch; ++j) {
                float expected;
                computer.ComputeDist(codes.data() + (i + j) * stride, &expected);
                CAPTURE(dim, q, i, j, expected, actual[j]);
                CHECK(std::abs(expected - actual[j]) < 2e-5F * dim);
            }
        }
    }
}

}  // namespace
}  // namespace vsag
