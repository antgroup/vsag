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

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

#include "storage/serialization.h"
#include "unittest.h"
#include "vsag/segment_router.h"

namespace vsag {
namespace {

constexpr uint64_t DIM = 960;
constexpr uint64_t CODE_BYTES = DIM / 8;

DatasetPtr
rows(const std::vector<float>& values) {
    return Dataset::Make()
        ->Dim(DIM)
        ->NumElements(static_cast<int64_t>(values.size() / DIM))
        ->Float32Vectors(values.data())
        ->Owner(false);
}

// Pin the v1 sign bytes and one representative independently of the host RNG,
// quantizer training and compiler. The summary ball contains the query.
Binary
v1_summary(uint32_t center_crc) {
    std::vector<float> base(2 * DIM, 1.0F);
    std::fill_n(base.begin(), DIM, -1.0F);
    SegmentOptions options;
    options.graph_nodes = 1;
    auto binary = SegmentSummary::Build(rows(base), options).value()->Serialize().value();
    auto* bytes = reinterpret_cast<uint8_t*>(binary.data.get());
    constexpr auto header = 5 * sizeof(uint32_t) + sizeof(double) + DIM * sizeof(float);
    constexpr auto node = 2 * sizeof(double) + 4 * sizeof(uint8_t);
    constexpr auto record = CODE_BYTES + 2 * sizeof(float);
    REQUIRE(binary.size >= header + sizeof(uint32_t) + DIM * sizeof(float) + sizeof(uint64_t) +
                               4 * CODE_BYTES + record + node + sizeof(uint32_t));
    auto* end = bytes + binary.size - sizeof(uint32_t);
    auto* code = end - node - record;
    auto* signs = code - 4 * CODE_BYTES;
    auto* centroid = signs - sizeof(uint64_t) - DIM * sizeof(float);
    std::memset(centroid, 0, DIM * sizeof(float));
    std::iota(signs, code, uint8_t{0});
    std::iota(code, code + CODE_BYTES, uint8_t{0});
    constexpr float one = 1.0F;
    std::memcpy(code + CODE_BYTES, &one, sizeof(one));
    std::memcpy(code + CODE_BYTES + sizeof(one), &one, sizeof(one));
    std::memcpy(bytes + header, &center_crc, sizeof(center_crc));
    const auto crc = StreamHeader::CalculateChecksum(
        std::string_view(reinterpret_cast<const char*>(bytes), binary.size - sizeof(uint32_t)));
    std::memcpy(end, &crc, sizeof(crc));
    return binary;
}

TEST_CASE("Segment snapshots reproduce ordered and legacy v1 centers on any host",
          "[ut][segment_router][segment_pruning]") {
    // CRC of the same representative with ordered and reassociated 256-wide FHT blocks.
    const auto crc = GENERATE(0x97759D50U, 0x129A7ED0U, 0xDEADBEEFU);
    CAPTURE(crc);
    const auto binary = v1_summary(crc);
    const auto restored = SegmentSummary::Deserialize(binary).value();
    const std::vector<float> zero(DIM, 0);
    SearchRequest request;
    request.query_ = rows(zero);
    request.topk_ = 1;
    request.threshold_ = 0;
    const auto probe = restored->Probe(request).value();
    CHECK(probe.visited_nodes == (crc == 0xDEADBEEFU ? 0 : 1));

    // An unknown inverse order disables geometric graph checks only. The original
    // checksummed codes are sufficient for calibration and rank pruning.
    SegmentRouter router;
    REQUIRE(router.AddSegment(11, 1, binary));
    REQUIRE(router.AddSegment(22, 1, v1_summary(0x97759D50U)));
    const auto profile = router.Calibrate(request.query_, 1, {{11}}).value();
    REQUIRE(profile.rank_counts == std::vector<uint64_t>{1, 0});
    REQUIRE(router.SetCalibration(profile));
    auto snapshot = router.Serialize().value();
    const auto loaded = SegmentRouter::Deserialize(snapshot).value();
    const auto copy = loaded->Serialize().value();
    REQUIRE(snapshot.size == copy.size);
    CHECK(std::memcmp(snapshot.data.get(), copy.data.get(), copy.size) == 0);
    request.threshold_.reset();
    CHECK(loaded->Select(request, {0.5}).value() == std::vector<uint64_t>{11});
    snapshot.data.get()[snapshot.size / 2] ^= 1;
    const auto corrupted = SegmentRouter::Deserialize(snapshot);
    REQUIRE(not corrupted.has_value());
    CHECK(corrupted.error().type == ErrorType::INVALID_BINARY);
}

}  // namespace
}  // namespace vsag
