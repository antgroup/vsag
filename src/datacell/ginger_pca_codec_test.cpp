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

#include "ginger_pca_codec.h"

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstring>
#include <future>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

#include "ginger_pca_projection.h"
#include "impl/allocator/safe_allocator.h"
#include "simd/d2_simd.h"
#include "unittest.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

float
ReadFloat(const uint8_t* data) {
    float value;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

float
ReferenceDot(const uint8_t* query, const uint8_t* base, uint64_t dim) {
    constexpr int CENTROIDS[] = {
        6, 18, 31, 44, 58, 75, 96, 127, -6, -18, -31, -44, -58, -75, -96, -127};
    int64_t dot = 0;
    for (uint64_t i = 0; i < dim; ++i) {
        const auto index = (base[8 + i / 2] >> (4 * (i % 2))) & 15;
        const auto q = query[8 + i / 2 + (i % 2) * ((dim + 1) / 2)];
        dot += CENTROIDS[index] * (q < 128 ? int(q) : int(q) - 256);
    }
    return static_cast<float>(dot) * ReadFloat(base + 4) * ReadFloat(query + 4);
}

}  // namespace

TEST_CASE("Ginger navigation uses the rotated 4-bit codebook and asymmetric int8 queries",
          "[ut][datacell][ginger_pca_codec]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    REQUIRE_THROWS_AS(GingerPcaCodec(allocator.get(), 0), VsagException);
    CHECK(GingerPcaCodec::CodeSize(240) == 128);
    CHECK(GingerPcaCodec::CodeSize(368) == 192);

    // Seed 0 flips coordinates 0 and 3. The unnormalized Hadamard transform is
    // [26, 2, -2, -10, -26, 6, 6, -10], then divided by sqrt(204).
    const float input[] = {1, 2, 3, 4, 5, 6, 7, 8};
    GingerPcaCodec codec(allocator.get(), 8);
    uint8_t base[GingerPcaCodec::CodeSize(8)];
    uint8_t query[GingerPcaCodec::QuerySize(8)];
    codec.Encode(input, base);
    codec.EncodeQuery(input, query);
    const uint8_t packed[] = {0x05, 0xa8, 0x1d, 0xa1};
    const int8_t deinterleaved[] = {127, -10, -127, 29, 10, -49, 29, -49};
    CHECK(std::memcmp(base + 8, packed, sizeof(packed)) == 0);
    CHECK(std::memcmp(query + 8, deinterleaved, sizeof(deinterleaved)) == 0);
    CHECK(ReadFloat(base) == 204);
    CHECK(ReadFloat(query) == 204);
    CHECK(ReadFloat(base + 4) == Catch::Approx(1.0047848 * std::sqrt(204.0 / 13892)));
    CHECK(ReadFloat(query + 4) == Catch::Approx(std::sqrt(204.0 / 38942)));

    // Prefixes for [1, ..., dim] computed independently by Gaussian QR followed
    // by the column-major X * Q mix, before packing adjacent nibbles.
    const auto check_rotation = [&](uint64_t dim, const std::vector<uint8_t>& prefix) {
        CAPTURE(dim);
        GingerPcaCodec mixed(allocator.get(), dim);
        std::vector<float> v(dim);
        std::iota(v.begin(), v.end(), 1.0F);
        std::vector<uint8_t> code(mixed.CodeSize(dim));
        mixed.Encode(v.data(), code.data());
        CHECK(std::equal(prefix.begin(), prefix.end(), code.begin() + 8));
    };
    check_rotation(3, {0x09, 0x05});
    check_rotation(240, {0xba, 0x59, 0xb2, 0x25, 0x55, 0x3a, 0xb1, 0x21});
    check_rotation(368, {0xab, 0x2d, 0x03, 0x32, 0x31, 0xac, 0x59, 0x98});
}

TEST_CASE("Ginger calibration expands rotated codes with query-side normalization",
          "[ut][datacell][ginger_pca_codec]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const int8_t levels[] = {
        6, 18, 31, 44, 58, 75, 96, 127, -6, -18, -31, -44, -58, -75, -96, -127};
    for (uint64_t dim : {1, 8, 239, 240, 241, 368}) {
        CAPTURE(dim);
        GingerPcaCodec codec(allocator.get(), dim);
        std::vector<float> input(dim);
        std::iota(input.begin(), input.end(), 1.0F);
        std::vector<uint8_t> row(codec.CodeSize(dim) + 1);
        std::vector<uint8_t> output(codec.QuerySize(dim) + 2, 0xa5);
        auto* base = row.data() + 1;
        auto* query = output.data() + 1;
        codec.Encode(input.data(), base);
        if (dim % 2) {
            row.back() |= 0xf0;  // The unused nibble must not contribute to the norm.
        }
        float regularizer = 0;
        REQUIRE(codec.EncodePseudoQuery(base, query, regularizer));
        CHECK(regularizer ==
              Catch::Approx(ReadFloat(base) * std::sqrt(2.0F * (1.0F - 1.0F / 1.0047848F))));
        CHECK(output.front() == 0xa5);
        CHECK(output.back() == 0xa5);
        CHECK(ReadFloat(query) == ReadFloat(base));
        std::vector<uint8_t> expected(codec.QuerySize(dim) - 8, 0);
        double norm = 0;
        for (uint64_t i = 0; i < dim; ++i) {
            const auto c = levels[(base[8 + i / 2] >> (4 * (i % 2))) & 15];
            expected[i / 2 + (i % 2) * ((dim + 1) / 2)] = static_cast<uint8_t>(c);
            norm += c * c;
        }
        CHECK(std::equal(expected.begin(), expected.end(), query + 8));
        CHECK(ReadFloat(query + 4) == Catch::Approx(std::sqrt(ReadFloat(base) / norm)));
        CHECK(codec.Dot(query, base) == Catch::Approx(1.0047848 * ReadFloat(base)));
        for (float value : {0.0F,
                            -1.0F,
                            std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()}) {
            for (int field : {0, 1}) {
                float header[] = {1.0F, 1.0F};
                header[field] = value;
                std::memcpy(base, header, sizeof(header));
                CHECK_FALSE(codec.EncodePseudoQuery(base, query, regularizer));
            }
        }
    }
}

TEST_CASE("Ginger packed dot preserves signs and exact tails across SIMD widths",
          "[ut][datacell][ginger_pca_codec]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr float header[] = {64.0F, 1.0F};
    constexpr int signs[] = {-127, 127, 0, -1, 1, -127, -127, 127, 127};
    for (uint64_t dim : {126, 127, 128, 129, 239, 240, 241, 255, 256, 257, 367, 368, 369, 1024}) {
        CAPTURE(dim);
        GingerPcaCodec codec(allocator.get(), dim);
        // Offset all streams by one byte and end exactly at the allocation boundary.
        std::vector<uint8_t> q(codec.QuerySize(dim) + 1);
        auto* query = q.data() + 1;
        std::memcpy(query, header, sizeof(header));
        const auto pairs = (dim + 1) / 2;
        for (uint64_t i = 0; i < dim; ++i) {
            query[sizeof(header) + i / 2 + (i % 2) * pairs] =
                static_cast<uint8_t>(signs[i % std::size(signs)]);
        }
        std::array<std::vector<uint8_t>, 4> rows;
        const uint8_t* bases[4];
        for (uint64_t b = 0; b < 4; ++b) {
            rows[b].resize(codec.CodeSize(dim) + 1);
            auto* code = rows[b].data() + 1;
            bases[b] = code;
            std::memcpy(code, header, sizeof(header));
            for (uint64_t i = 0; i < pairs; ++i) {
                const auto lo = (i + 7 * b) % 16;
                const auto hi = (3 * i + b) % 16;
                code[sizeof(header) + i] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
        float dots[4], distances[4];
        codec.DotBatch4(query, bases, dots);
        codec.DistanceBatch4(query, bases, distances);
        for (uint64_t b = 0; b < 4; ++b) {
            CAPTURE(b);
            const float dot = ReferenceDot(query, bases[b], dim);
            const float distance = 128.0F - 2 * dot;
            CHECK(dots[b] == dot);
            CHECK(distances[b] == distance);
            CHECK(codec.Dot(query, bases[b]) == dot);
            CHECK(codec.Distance(query, bases[b]) == distance);
        }
    }
}

TEST_CASE("Ginger navigation dot and L2 agree with unpacked coordinates for unaligned rows",
          "[ut][datacell][ginger_pca_codec]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::mt19937 rng(123);
    for (uint64_t dim : {1, 12, 62, 63, 64, 65, 128, 192, 240, 320, 368, 512, 769, 1024}) {
        CAPTURE(dim);
        GingerPcaCodec codec(allocator.get(), dim);
        std::vector<float> v(dim);
        const auto generate = [&]() {
            for (auto& value : v) {
                value = static_cast<float>(rng() % 201) - 100;
            }
        };
        generate();
        std::vector<uint8_t> q(codec.QuerySize(dim) + 2, 0xa5);
        auto* query = q.data() + 1;
        codec.EncodeQuery(v.data(), query);
        CHECK(q.front() == 0xa5);
        CHECK(q.back() == 0xa5);
        std::array<std::vector<uint8_t>, 4> rows;
        const uint8_t* bases[4];
        for (uint64_t i = 0; i < 4; ++i) {
            if (i != 0) {
                generate();
            }
            if (i == 3) {
                std::fill(v.begin(), v.end(), 0.0F);
            }
            rows[i].resize(codec.CodeSize(dim) + 2, 0x5a);
            bases[i] = rows[i].data() + 1;
            codec.Encode(v.data(), rows[i].data() + 1);
            CHECK(rows[i].front() == 0x5a);
            CHECK(rows[i].back() == 0x5a);
        }
        float dots[4], distances[4];
        codec.DotBatch4(query, bases, dots);
        codec.DistanceBatch4(query, bases, distances);
        for (uint64_t i = 0; i < 4; ++i) {
            CAPTURE(i);
            const float dot = ReferenceDot(query, bases[i], dim);
            const float distance = ReadFloat(bases[i]) - 2 * dot + ReadFloat(query);
            // The norm terms can almost cancel for a self-comparison. Allow
            // a few ulps of the operands for fused and reordered arithmetic.
            const auto tolerance = 4 * std::numeric_limits<float>::epsilon() *
                                   (ReadFloat(bases[i]) + ReadFloat(query));
            CHECK(dots[i] == Catch::Approx(dot));
            CHECK(distances[i] == Catch::Approx(distance).margin(tolerance));
            CHECK(codec.Dot(query, bases[i]) == Catch::Approx(dots[i]));
            CHECK(codec.Distance(query, bases[i]) == Catch::Approx(distances[i]).margin(tolerance));
        }
        CHECK(distances[3] == ReadFloat(query));
        codec.EncodeQuery(v.data(), query);  // zero query
        CHECK(codec.Distance(query, bases[0]) == ReadFloat(bases[0]));
        CHECK(codec.Distance(query, bases[3]) == 0.0F);
    }
}

TEST_CASE("Ginger projection uses unrotated axes and full signed dot products",
          "[ut][datacell][ginger_pca_codec]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int MAX_INT32_DIM = std::numeric_limits<int32_t>::max() / (127 * 127);
    for (const uint64_t dim : {5, 63, 65, 240, 368, 960, 1024, MAX_INT32_DIM, MAX_INT32_DIM + 1}) {
        CAPTURE(dim);
        GingerPcaCodec codec(allocator.get(), dim);
        std::vector<float> input(dim, 127);
        std::vector<uint8_t> query(codec.QuerySize(dim));
        codec.EncodeProjectionQuery(input.data(), dim, query.data());
        std::array<std::vector<uint8_t>, 4> rows;
        const uint8_t* bases[4];
        const float levels[] = {6, -18, 31, -44, 58, -75, 96, -127};
        for (uint64_t b = 0; b < 4; ++b) {
            for (uint64_t i = 0; i < dim; ++i) {
                input[i] = b == 0 ? 127 : b == 1 ? -127 : b == 2 ? 0 : levels[i % 8];
            }
            input.back() = b == 3 ? -127 : input.back();
            rows[b].resize(codec.CodeSize(dim));
            codec.EncodeAxis(input.data(), dim, rows[b].data());
            bases[b] = rows[b].data();
        }
        float dots[4];
        codec.DotBatch4(query.data(), bases, dots);
        const float upper = static_cast<float>(dim * 127 * 127);
        CHECK(dots[0] == upper);
        CHECK(dots[1] == -upper);
        CHECK(dots[2] == 0);
        const double sum = std::accumulate(input.begin(), input.end(), 0.0);
        CHECK(dots[3] == static_cast<float>(sum * 127));

        // Flip both nibble signs at maximum magnitude, including the last safe
        // int32 dot product and the first dimension requiring a wider sum.
        std::fill(input.begin(), input.end(), -127.0F);
        codec.EncodeProjectionQuery(input.data(), dim, query.data());
        codec.DotBatch4(query.data(), bases, dots);
        CHECK(dots[0] == -upper);
        CHECK(dots[1] == upper);
        CHECK(codec.Dot(query.data(), bases[0]) == -upper);
        CHECK(codec.Dot(query.data(), bases[1]) == upper);

        std::fill(input.begin(), input.end(), 0);
        codec.EncodeProjectionQuery(input.data(), dim, query.data());
        CHECK(codec.Dot(query.data(), bases[0]) == 0);
    }

    const float axis[] = {0, 12, -12, 127, -127};
    const float input[] = {127, -1, 3, 2, -2};
    uint8_t packed[GingerPcaCodec::CodeSize(5)], query[GingerPcaCodec::QuerySize(5)];
    GingerPcaCodec::EncodeAxis(axis, 5, packed);
    GingerPcaCodec::EncodeProjectionQuery(input, 5, query);
    // Ties prefer the first centroid, including positive six at zero.
    CHECK(GingerPcaCodec(allocator.get(), 5).Dot(query, packed) == 1246);
    const float invalid[] = {1.0F, std::numeric_limits<float>::quiet_NaN()};
    REQUIRE_THROWS_AS(GingerPcaCodec::EncodeProjectionQuery(invalid, 2, query), VsagException);
}

TEST_CASE("Projection quantization preserves rounding and rejects nonfinite coordinates",
          "[ut][datacell][ginger_pca_codec]") {
    for (uint64_t dim : {63, 64, 80, 240, 1024, 1025}) {
        CAPTURE(dim);
        std::vector<float> x(dim + 1);
        auto* input = x.data() + 1;
        std::vector<uint8_t> q(GingerPcaCodec::QuerySize(dim) + 2, 0xBA);
        for (uint64_t i = 0; i < dim; ++i) {
            input[i] = static_cast<float>(i % 252) - 125.5F;
        }
        input[dim - 1] = -127;
        GingerPcaCodec::EncodeProjectionQuery(input, dim, q.data() + 1);
        CHECK(q.front() == 0xBA);
        CHECK(q.back() == 0xBA);
        for (uint64_t i = 0; i < dim; ++i) {
            CHECK(static_cast<int8_t>(q[9 + i]) == std::nearbyint(input[i]));
        }
        for (auto bad : {std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity()}) {
            input[dim / 2] = bad;
            REQUIRE_THROWS_AS(GingerPcaCodec::EncodeProjectionQuery(input, dim, q.data() + 1),
                              VsagException);
        }
    }
}

TEST_CASE("Ginger projection tiles preserve packed axes, signed dots and output width",
          "[ut][datacell][ginger_pca_codec]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t DIM = 1024;
    constexpr auto STRIDE = GingerPcaCodec::CodeSize(DIM);
    GingerPcaCodec codec(allocator.get(), DIM);
    GingerPcaProjection model(allocator.get(), DIM);
    std::mt19937 rng(42);
    std::vector<float> input(DIM);
    std::vector<uint8_t> query(codec.QuerySize(DIM));
    for (uint64_t width : {64, 240, 128, 63}) {
        const bool fractional = width == 128;
        CAPTURE(width);
        std::vector<uint8_t> axes(width * STRIDE);
        for (uint64_t i = 0; i < width; ++i) {
            for (auto& v : input) {
                v = static_cast<int>(rng() % 255) - 127;
            }
            input[i] = fractional ? 128.1F + i * 0.7F : 127.0F;
            codec.EncodeAxis(input.data(), DIM, axes.data() + i * STRIDE);
        }
        std::stringstream stream;
        stream.write(reinterpret_cast<const char*>(axes.data()), axes.size());
        IOStreamReader reader(stream);
        model.Load(reader, width);
        REQUIRE(model.Axes().size() == axes.size());
        CHECK(std::equal(axes.begin(), axes.end(), model.Axes().begin()));
        for (float scale : {0.0F, 0.5F, -1.0F}) {
            for (auto& v : input) {
                v = scale * (static_cast<int>(rng() % 255) - 127);
            }
            input[DIM - 1] = scale * (fractional ? 131.3F : 127.0F);
            codec.EncodeProjectionQuery(input.data(), DIM, query.data());
            std::vector<float> projected(width + 1, -1);
            model.Project(input.data(), projected.data());
            CHECK(projected.back() == -1);
            for (uint64_t i = 0; i < width; ++i) {
                const float expected = codec.Dot(query.data(), axes.data() + i * STRIDE);
                if (fractional) {
                    // D2 combines the scales before multiplying the integer dot.
                    REQUIRE_THAT(projected[i], Catch::Matchers::WithinULP(expected, 2));
                } else {
                    REQUIRE(projected[i] == expected);
                }
            }
        }
    }
    CHECK(GingerPcaProjection::TileBytes(1023, 240) == 0);
    CHECK(GingerPcaProjection::TileBytes(DIM, 63) == 0);
    const bool accelerated = d2::GetKernels().project != d2::ScalarKernels().project;
    CHECK(GingerPcaProjection::TileBytes(DIM, 240) ==
          (accelerated ? 256 * (DIM + sizeof(float)) : 0));
}

TEST_CASE("Ginger PCA navigation encodes deterministically across simultaneous readers",
          "[ut][datacell][ginger_pca_codec]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t DIM = 240;
    GingerPcaCodec codec(allocator.get(), DIM);
    std::vector<float> input(DIM);
    std::iota(input.begin(), input.end(), -100.0F);
    const auto encode = [&]() {
        std::vector<uint8_t> bytes(codec.CodeSize(DIM) + codec.QuerySize(DIM));
        codec.Encode(input.data(), bytes.data());
        codec.EncodeQuery(input.data(), bytes.data() + codec.CodeSize(DIM));
        return bytes;
    };
    auto first = std::async(std::launch::async, encode);
    auto second = std::async(std::launch::async, encode);
    const auto expected = encode();
    CHECK(first.get() == expected);
    CHECK(second.get() == expected);
}

}  // namespace vsag
