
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

#include "rabitq_quantizer.h"

#include <algorithm>
#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_approx.hpp>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "impl/logger/logger.h"
#include "quantization/quantizer_test.h"
#include "quantization/scalar_quantization/sq4_uniform_quantizer.h"
#include "unittest.h"
#include "utils/util_functions.h"
using namespace vsag;

const auto dims = fixtures::get_common_used_dims(6, 129);
const auto counts = {100};

TEST_CASE("RaBitQ Split per-center query and bounds", "[ut][RaBitQuantizer][multicenter]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    const auto bits = GENERATE(1, 2, 3, 4);
    const auto fht = GENERATE(true, false);
    const auto fast = GENERATE(true, false);
    RaBitQuantizer<> multi(dim,
                           dim,
                           32,
                           8,
                           fht,
                           false,
                           allocator.get(),
                           "split",
                           1.9F,
                           bits,
                           fast,
                           DEFAULT_CAQ_ROUNDS,
                           16);
    RaBitQuantizer<> single(dim, dim, 32, 8, fht, false, allocator.get(), "split", 1.9F, bits);
    REQUIRE(multi.GetSupplementCodeSize() == single.GetSupplementCodeSize());
    REQUIRE(multi.GetOneBitCodeSize() == single.GetOneBitCodeSize() + 4);
    REQUIRE(multi.GetQueryCodeSize() == 16 * (dim + 2) * sizeof(float));

    // Four distinct training points exercise k < 16 and repeated centers.
    std::vector<float> centers(4 * dim, 0.0F);
    for (int i = 0; i < 4; ++i) {
        centers[i * dim + i] = 2.0F;
    }
    REQUIRE(multi.Train(centers.data(), 4));
    REQUIRE(single.Train(centers.data(), 4));
    REQUIRE_FALSE(multi.CanMergeSplitCodes(single));
    auto computer = multi.FactoryComputer();
    computer->SetQuery(centers.data());
    std::vector<uint8_t> code(multi.GetCodeSize()), merged(code.size());
    std::vector<uint8_t> supplement(multi.GetSupplementCodeSize());
    std::vector<std::vector<uint8_t>> filters(4, std::vector<uint8_t>(multi.GetOneBitCodeSize()));
    std::vector<uint8_t> origin(code.size());
    REQUIRE(multi.EncodeOne(centers.data(), origin.data()));
    std::vector<float> decoded(dim);
    float distances[4], bounds[4];
    for (int i = 0; i < 4; ++i) {
        auto* filter = filters[i].data();
        REQUIRE(multi.EncodeOne(centers.data() + i * dim, code.data()));
        REQUIRE(std::abs(multi.ComputeDist(*computer, code.data()) - (i == 0 ? 0 : 8)) < 1e-4F);

        auto point = centers;
        point[i * dim + 8] = 0.25F;
        // Poison all destinations to verify the three reserved bytes after the center ID
        // are cleared even when the caller reuses a dirty buffer.
        std::fill(code.begin(), code.end(), 0xa5);
        std::fill(filters[i].begin(), filters[i].end(), 0x5a);
        std::fill(merged.begin(), merged.end(), 0xff);
        REQUIRE(multi.EncodeOne(point.data() + i * dim, code.data()));
        multi.SplitCode(code.data(), filter, supplement.data());
        multi.MergeSplitCode(filter, supplement.data(), merged.data());
        for (uint64_t pad = 1; pad < sizeof(uint32_t); ++pad) {
            REQUIRE(code[code.size() - pad] == 0);
            REQUIRE(filters[i][filters[i].size() - pad] == 0);
            REQUIRE(merged[merged.size() - pad] == 0);
        }
        REQUIRE(merged == code);
        REQUIRE(multi.DecodeOne(merged.data(), decoded.data()));
        REQUIRE(std::abs(decoded[i] - 2.0F) < 0.01F);
        REQUIRE(std::abs(decoded[8] - 0.25F) < 0.01F);
        REQUIRE(std::abs(multi.Compute(origin.data(), merged.data()) -
                         (i == 0 ? 0.0625F : 8.0625F)) < 0.03F);
        REQUIRE(
            multi.ComputeDistWithOneBitLowerBound(*computer, filter, &distances[i], &bounds[i]));
        REQUIRE(bounds[i] <= distances[i]);
        float full = 0;
        REQUIRE(multi.ComputeDistWithSplitCode(*computer, filter, supplement.data(), &full));
        REQUIRE(std::abs(full - multi.ComputeDist(*computer, code.data())) < 1e-4F);
        REQUIRE(std::abs(full - (i == 0 ? 0.0625F : 8.0625F)) < 0.03F);
        if (bits == 2 or bits == 3) {
            // A query exactly on its center cannot recover the IP from a zero norm.
            float hinted = 0;
            const bool used = multi.ComputeDistWithSplitCodeAndFilterDist(
                *computer, filter, supplement.data(), distances[i], &hinted);
            REQUIRE(used == (i != 0));
            if (used) {
                REQUIRE(std::abs(full - hinted) < 1e-4F);
            }
        }
    }
    for (bool mixed : {true, false}) {
        float dist[4], lower[4];
        bool ok[4];
        multi.ComputeDistsWithOneBitLowerBoundBatch4(*computer,
                                                     filters[mixed ? 0 : 3].data(),
                                                     filters[mixed ? 1 : 3].data(),
                                                     filters[mixed ? 2 : 3].data(),
                                                     filters[3].data(),
                                                     dist[0],
                                                     dist[1],
                                                     dist[2],
                                                     dist[3],
                                                     &lower[0],
                                                     &lower[1],
                                                     &lower[2],
                                                     &lower[3],
                                                     ok[0],
                                                     ok[1],
                                                     ok[2],
                                                     ok[3]);
        for (int i = 0; i < 4; ++i) {
            REQUIRE(ok[i]);
            REQUIRE(std::abs(dist[i] - distances[mixed ? i : 3]) < 1e-4F);
            REQUIRE(std::abs(lower[i] - bounds[mixed ? i : 3]) < 1e-4F);
        }
    }
    code[code.size() - 4] = 16;
    REQUIRE_THROWS(multi.ComputeDist(*computer, code.data()));
    REQUIRE_THROWS(multi.DecodeOne(code.data(), decoded.data()));
    REQUIRE_THROWS(multi.Compute(origin.data(), code.data()));
    filters[0][filters[0].size() - 4] = 16;
    REQUIRE_THROWS(
        multi.ComputeDistWithOneBitLowerBound(*computer, filters[0].data(), distances, bounds));
    std::stringstream stream;
    IOStreamWriter writer(stream);
    multi.Serialize(writer);
    IOStreamReader reader(stream);
    REQUIRE_THROWS(single.Deserialize(reader));
}

TEST_CASE("RaBitQ multi-center scalar build cache compares absolute vectors",
          "[ut][RaBitQuantizer][rabitq_pair][multicenter]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 65;
    RaBitQuantizer<> quantizer(dim,
                               dim,
                               32,
                               8,
                               true,
                               false,
                               allocator.get(),
                               "split",
                               1.9F,
                               4,
                               true,
                               DEFAULT_CAQ_ROUNDS,
                               16);
    std::vector<float> data(2 * dim, 0.0F);
    data[0] = 2.0F;
    data[dim] = -3.0F;
    REQUIRE(quantizer.Train(data.data(), 2));
    data[4] = 0.125F;
    data[dim + 3] = -0.25F;
    std::vector<uint8_t> a(quantizer.GetCodeSize()), b(a.size());
    REQUIRE(quantizer.EncodeOne(data.data(), a.data()));
    REQUIRE(quantizer.EncodeOne(data.data() + dim, b.data()));
    std::vector<float> x(dim), y(dim);
    REQUIRE(quantizer.DecodeOne(a.data(), x.data()));
    REQUIRE(quantizer.DecodeOne(b.data(), y.data()));
    double decoded = 0.0;
    for (uint64_t i = 0; i < dim; ++i) {
        const double delta = x[i] - y[i];
        decoded += delta * delta;
    }
    std::vector<uint8_t> left(quantizer.GetScalarCodeSize()), right(left.size());
    const auto sum1 = quantizer.UnpackScalarCode(a.data(), left.data());
    const auto sum2 = quantizer.UnpackScalarCode(b.data(), right.data());
    const float cached =
        quantizer.ComputeScalarCodesDistance(left.data(), sum1, right.data(), sum2);
    REQUIRE(cached == Catch::Approx(decoded).epsilon(1e-5));
    REQUIRE(cached == quantizer.Compute(a.data(), b.data()));
    REQUIRE(quantizer.Compute(b.data(), a.data()) == Catch::Approx(cached).epsilon(1e-5));
    REQUIRE(quantizer.Compute(a.data(), a.data()) == Catch::Approx(0.0F).margin(1e-6));
}

TEST_CASE("RaBitQ Basic Test", "[ut][RaBitQuantizer]") {
    bool use_fht = GENERATE(true, false);
    auto num_bits_per_dim_query = GENERATE(4, 32);
    auto num_bits_per_dim_base = GENERATE(1, 2, 4, 8);
    for (auto dim : dims) {
        uint64_t pca_dim = dim;
        if (dim >= 1500) {
            pca_dim = dim / 2;
        }
        if (num_bits_per_dim_query == 4 and num_bits_per_dim_base != 1) {
            WARN("num_bits_per_dim_query=4 only supports num_bits_per_dim_base=1");
            continue;
        }
        for (auto count : counts) {
            auto allocator = SafeAllocator::FactoryDefaultAllocator();
            auto vecs = fixtures::generate_vectors(count, dim);
            RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim,
                                                                    pca_dim,
                                                                    num_bits_per_dim_query,
                                                                    num_bits_per_dim_base,
                                                                    use_fht,
                                                                    false,
                                                                    allocator.get());

            // name
            REQUIRE(quantizer.NameImpl() == QUANTIZATION_TYPE_VALUE_RABITQ);

            // train
            REQUIRE(quantizer.TrainImpl(vecs.data(), 0) == false);
            REQUIRE(quantizer.TrainImpl(vecs.data(), count) == true);
            REQUIRE(quantizer.TrainImpl(vecs.data(), count) == true);
        }
    }
}

TEST_CASE("Extend RaBitQ Basic Test", "[ut][RaBitQuantizer]") {
    auto count = 1000;
    auto dim = 32;
    auto num_bits_per_dim_query = 32;
    auto num_bits_per_dim_base = GENERATE(2, 4, 8);
    auto use_fht = false;
    auto pca_dim = dim;

    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto vecs = fixtures::generate_vectors(count, dim);
    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim,
                                                            pca_dim,
                                                            num_bits_per_dim_query,
                                                            num_bits_per_dim_base,
                                                            use_fht,
                                                            false,
                                                            allocator.get());
    quantizer.TrainImpl(vecs.data(), count);

    for (auto i = 0; i < count; i++) {
        auto base = vecs.data() + i * dim;

        auto computer = quantizer.FactoryComputer();
        computer->SetQuery(base);

        std::vector<uint8_t> base_code(quantizer.GetCodeSize());
        quantizer.EncodeOne(base, base_code.data());

        auto dist = quantizer.ComputeDist(*computer, base_code.data());
        REQUIRE(std::abs(dist) <= 1e-3);
    }
}

TEST_CASE("RaBitQ split pair distances use every plane and ignore padding",
          "[ut][RaBitQuantizer][rabitq_pair]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const uint64_t dim = GENERATE(7, 64, 65, 960);
    for (uint32_t bits = 1; bits <= 8; ++bits) {
        for (uint32_t filter = 1; filter <= bits; ++filter) {
            CAPTURE(dim, bits, filter);
            RaBitQuantizer<> quantizer(dim,
                                       dim,
                                       32,
                                       bits,
                                       true,
                                       false,
                                       allocator.get(),
                                       RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                       RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                       filter);
            // Compute the reference directly on the scalar coordinates before packing.
            const auto mask = (1U << bits) - 1U;
            std::vector<uint8_t> a(dim), b(dim);
            double dot = 0.0;
            double aa = 0.0;
            double bb = 0.0;
            for (uint64_t d = 0; d < dim; ++d) {
                a[d] = (37 * d + 21) & mask;
                b[d] = (13 * d * d + d / 3) & mask;
                const double x = a[d] - 0.5 * mask;
                const double y = b[d] - 0.5 * mask;
                dot += x * y;
                aa += x * x;
                bb += y * y;
            }
            auto pack = [&](const auto& scalar, float norm_code, float norm) {
                std::vector<uint8_t> code(quantizer.GetCodeSize());
                quantizer.PackIntoPlanes(scalar.data(), code.data());
                auto* meta = code.data() + quantizer.CodeMetaOffset();
                if (bits != 1) {
                    std::memcpy(meta, &norm_code, sizeof(float));
                    meta += sizeof(float);
                }
                std::memcpy(meta, &norm, sizeof(float));
                return code;
            };
            auto left = pack(a, std::sqrt(aa), 2.0F);
            auto right = pack(b, std::sqrt(bb), 3.0F);
            const double expected = 13.0 - 12.0 * dot / std::sqrt(aa * bb);
            const float distance = quantizer.Compute(left.data(), right.data());
            REQUIRE(std::abs(distance - expected) < 1e-5);
            REQUIRE(quantizer.Compute(right.data(), left.data()) == distance);
            REQUIRE(std::abs(quantizer.Compute(left.data(), left.data())) < 1e-5F);
            if (dim % 8 != 0) {
                left[dim / 8] |= static_cast<uint8_t>(0xffU << (dim % 8));
                REQUIRE(quantizer.Compute(left.data(), right.data()) == distance);
            }
        }
    }
}

TEST_CASE("RaBitQ split distances match decoded coordinates and include MRQ residuals",
          "[ut][RaBitQuantizer][rabitq_pair]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    const auto version = RaBitQuantizerParameter::RABITQ_VERSION_SPLIT;
    RaBitQuantizer<> split(dim, dim, 32, 8, true, false, allocator.get(), version, 1.9F, 3);
    auto data = fixtures::generate_vectors(16, dim);
    REQUIRE(split.Train(data.data(), 16));
    std::vector<uint8_t> a(split.GetCodeSize()), b(a.size());
    REQUIRE(split.EncodeOne(data.data(), a.data()));
    REQUIRE(split.EncodeOne(data.data() + dim, b.data()));
    std::vector<float> x(dim), y(dim);
    REQUIRE(split.DecodeOne(a.data(), x.data()));
    REQUIRE(split.DecodeOne(b.data(), y.data()));
    double decoded = 0;
    for (uint64_t i = 0; i < dim; ++i) {
        const double delta = x[i] - y[i];
        decoded += delta * delta;
    }
    REQUIRE(split.Compute(a.data(), b.data()) == Catch::Approx(decoded).epsilon(1e-5));

    RaBitQuantizer<> mrq(dim, dim / 2, 32, 8, true, true, allocator.get(), version, 1.9F, 3);
    // For zero projected norms, only the two stored squared residuals contribute.
    std::vector<uint8_t> left(mrq.GetCodeSize()), right(left.size());
    const float lhs = 2.0F;
    const float rhs = 3.0F;
    // MRQ follows the scalar norm, residual norm and error, before the split error fields.
    const auto offset = mrq.CodeMetaOffset() + 3 * sizeof(float);
    std::memcpy(left.data() + offset, &lhs, sizeof(float));
    std::memcpy(right.data() + offset, &rhs, sizeof(float));
    REQUIRE(mrq.Compute(left.data(), right.data()) == lhs + rhs);
}

TEST_CASE("RaBitQ split pair distances convert norms for IP and cosine",
          "[ut][RaBitQuantizer][rabitq_pair]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    std::vector<float> vectors(4 * dim, 0.0F);
    vectors[0] = 2.0F;
    vectors[dim] = -3.0F;
    vectors[2 * dim] = 1.0F;
    // With a zero centroid the reconstructed norms remain 2 and 3. Compute the
    // reference from the quantized directions, including rounding after rotation.
    auto check = [&](auto& quantizer, double divisor) {
        REQUIRE(quantizer.Train(vectors.data(), 4));
        std::vector<uint8_t> a(quantizer.GetCodeSize()), b(a.size()), zero(a.size());
        REQUIRE(quantizer.EncodeOne(vectors.data(), a.data()));
        REQUIRE(quantizer.EncodeOne(vectors.data() + dim, b.data()));
        REQUIRE(quantizer.EncodeOne(vectors.data() + 3 * dim, zero.data()));
        std::vector<float> x(dim), y(dim);
        REQUIRE(quantizer.DecodeOne(a.data(), x.data()));
        REQUIRE(quantizer.DecodeOne(b.data(), y.data()));
        double dot = 0;
        for (uint64_t i = 0; i < dim; ++i) {
            dot += static_cast<double>(x[i]) * y[i];
        }
        const double expected = 1.0 - dot / divisor;
        REQUIRE(quantizer.Compute(a.data(), b.data()) == Catch::Approx(expected).margin(1e-5));
        REQUIRE(quantizer.Compute(b.data(), a.data()) == quantizer.Compute(a.data(), b.data()));
        REQUIRE(quantizer.Compute(zero.data(), b.data()) == 1.0F);
        REQUIRE(quantizer.Compute(a.data(), zero.data()) == 1.0F);
    };
    const auto version = RaBitQuantizerParameter::RABITQ_VERSION_SPLIT;
    RaBitQuantizer<MetricType::METRIC_TYPE_IP> ip(
        dim, dim, 32, 8, true, false, allocator.get(), version, 1.9F, 3);
    RaBitQuantizer<MetricType::METRIC_TYPE_COSINE> cosine(
        dim, dim, 32, 8, true, false, allocator.get(), version, 1.9F, 3);
    check(ip, 1.0);
    check(cosine, 2.0 * 3.0);

    RaBitQuantizer<> standard(dim, dim, 32, 3, true, false, allocator.get());
    std::vector<uint8_t> code(standard.GetCodeSize());
    REQUIRE_THROWS_AS(standard.Compute(code.data(), code.data()), VsagException);
}

TEST_CASE("Fast RaBitQ coordinate adjustment", "[ut][RaBitQuantizer]") {
    constexpr uint64_t dim = 64;
    const uint64_t base_bits = GENERATE(2, 3, 4, 8);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<float> data(dim);
    for (uint64_t d = 0; d < dim; ++d) {
        data[d] = std::sin(static_cast<float>(d) * 0.37F) +
                  0.2F * std::cos(static_cast<float>(d) * 0.11F);
    }

    auto make_quantizer = [&](uint64_t rounds) {
        return RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>(
            dim,
            dim,
            32,
            base_bits,
            false,
            false,
            allocator.get(),
            RaBitQuantizerParameter::DEFAULT_RABITQ_VERSION,
            RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
            RaBitQuantizerParameter::DEFAULT_RABITQ_BITS_PER_DIM_FILTER,
            true,
            rounds);
    };
    auto quantizer = make_quantizer(6);
    auto one_round_quantizer = make_quantizer(1);

    std::vector<uint8_t> lvq_code(dim);
    std::vector<uint8_t> one_round_code(dim);
    std::vector<uint8_t> fast_code(dim);
    float one_round_norm = 0.0F;
    float fast_norm = 0.0F;

    const uint32_t code_max = (1U << base_bits) - 1U;
    const double center = 0.5 * static_cast<double>(code_max);
    double max_abs = 0.0;
    for (float value : data) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(value)));
    }
    const double delta = 2.0 * max_abs / static_cast<double>(code_max + 1U);
    for (uint64_t d = 0; d < dim; ++d) {
        const double scaled = (static_cast<double>(data[d]) + max_abs) / delta;
        auto code = static_cast<int64_t>(std::floor(scaled));
        code = std::clamp<int64_t>(code, 0, code_max);
        lvq_code[d] = static_cast<uint8_t>(code);
    }

    auto alignment_score = [&](const std::vector<uint8_t>& code) {
        double ip = 0.0;
        double norm_sqr = 0.0;
        for (uint64_t d = 0; d < dim; ++d) {
            const double centered = static_cast<double>(code[d]) - center;
            ip += static_cast<double>(data[d]) * centered;
            norm_sqr += centered * centered;
        }
        return ip * ip / norm_sqr;
    };

    one_round_quantizer.FastEncodeRaBitQ(data.data(), one_round_code.data(), one_round_norm);
    quantizer.FastEncodeRaBitQ(data.data(), fast_code.data(), fast_norm);

    REQUIRE(alignment_score(one_round_code) + 1e-7 >= alignment_score(lvq_code));
    REQUIRE(alignment_score(fast_code) + 1e-7 >= alignment_score(one_round_code));
    REQUIRE(std::isfinite(fast_norm));
    REQUIRE(fast_norm > 0.0F);
    for (uint8_t code : fast_code) {
        REQUIRE(code <= code_max);
    }

    double expected_norm_sqr = 0.0;
    for (uint8_t code : fast_code) {
        const double centered = static_cast<double>(code) - center;
        expected_norm_sqr += centered * centered;
    }
    REQUIRE(fast_norm == Catch::Approx(std::sqrt(expected_norm_sqr)).epsilon(1e-6));
}

TEST_CASE("Fast RaBitQ approaches the exhaustive optimum on three coordinates",
          "[ut][RaBitQuantizer]") {
    constexpr uint64_t dim = 3;
    const uint64_t base_bits = GENERATE(2, 4);
    const std::vector<float> data = {0.73F, -0.41F, 0.19F};
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim, dim, 32, base_bits, false, false, allocator.get());

    std::vector<uint8_t> fast_code(dim);
    float fast_norm = 0.0F;
    quantizer.FastEncodeRaBitQ(data.data(), fast_code.data(), fast_norm);

    const uint32_t levels = 1U << base_bits;
    const double center = 0.5 * static_cast<double>(levels - 1U);
    auto alignment_score = [&](const std::vector<uint8_t>& code) {
        double ip = 0.0;
        double norm_sqr = 0.0;
        for (uint64_t d = 0; d < dim; ++d) {
            const double centered = static_cast<double>(code[d]) - center;
            ip += static_cast<double>(data[d]) * centered;
            norm_sqr += centered * centered;
        }
        return ip * ip / norm_sqr;
    };

    double best_score = 0.0;
    std::vector<uint8_t> candidate(dim);
    for (uint32_t first = 0; first < levels; ++first) {
        candidate[0] = static_cast<uint8_t>(first);
        for (uint32_t second = 0; second < levels; ++second) {
            candidate[1] = static_cast<uint8_t>(second);
            for (uint32_t third = 0; third < levels; ++third) {
                candidate[2] = static_cast<uint8_t>(third);
                best_score = std::max(best_score, alignment_score(candidate));
            }
        }
    }

    REQUIRE(alignment_score(fast_code) >= best_score * 0.99);
    REQUIRE(alignment_score(fast_code) <= best_score + 1e-10);
    REQUIRE(std::isfinite(fast_norm));
}

TEST_CASE("Fast RaBitQ handles zero vectors and invalid rounds", "[ut][RaBitQuantizer]") {
    constexpr uint64_t dim = 16;
    constexpr uint64_t base_bits = 8;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim, dim, 32, base_bits, false, false, allocator.get());

    std::vector<float> data(dim, 0.0F);
    std::vector<uint8_t> code(dim);
    float norm = 0.0F;
    quantizer.FastEncodeRaBitQ(data.data(), code.data(), norm);
    REQUIRE(norm == 1.0F);
    for (uint8_t value : code) {
        REQUIRE(value == 127);
    }

    const auto invalid_rounds = GENERATE(0, 33);
    REQUIRE_THROWS_AS(RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>(
                          dim,
                          dim,
                          32,
                          base_bits,
                          false,
                          false,
                          allocator.get(),
                          RaBitQuantizerParameter::DEFAULT_RABITQ_VERSION,
                          RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                          RaBitQuantizerParameter::DEFAULT_RABITQ_BITS_PER_DIM_FILTER,
                          true,
                          invalid_rounds),
                      VsagException);
}

TEST_CASE("Fast RaBitQ defaults and fallback share the same snapshot layout",
          "[ut][RaBitQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 8;
    const uint64_t base_bits = GENERATE(1, 4, 8);
    const bool split = GENERATE(false, true);
    const auto version = split ? RaBitQuantizerParameter::RABITQ_VERSION_SPLIT
                               : RaBitQuantizerParameter::DEFAULT_RABITQ_VERSION;
    const uint64_t filter_bits = split and base_bits > 1 ? 3 : 1;
    CAPTURE(base_bits, split);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim);
    constexpr float error_rate = RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE;
    RaBitQuantizer<> fast(
        dim, dim, 32, base_bits, true, false, allocator.get(), version, error_rate, filter_bits);
    RaBitQuantizer<> exact(dim,
                           dim,
                           32,
                           base_bits,
                           true,
                           false,
                           allocator.get(),
                           version,
                           error_rate,
                           filter_bits,
                           false);

    // Load the same rotation and centroid without replacing the destination's encoding policy.
    REQUIRE(exact.Train(data.data(), count));
    test_serializion(exact, fast);
    REQUIRE(fast.GetCodeSize() == exact.GetCodeSize());
    const auto stride = fast.GetCodeSize();
    std::vector<uint8_t> fast_batch(stride * count), exact_batch(stride * count);
    REQUIRE(fast.EncodeBatch(data.data(), fast_batch.data(), count));
    REQUIRE(exact.EncodeBatch(data.data(), exact_batch.data(), count));

    auto computer = fast.FactoryComputer();
    for (uint64_t i = 0; i < count; ++i) {
        const auto* vector = data.data() + i * dim;
        computer->SetQuery(vector);
        auto check = [&](auto& quantizer, const auto& batch, bool use_fast) {
            std::vector<uint8_t> single(stride);
            REQUIRE(quantizer.EncodeOne(vector, single.data()));
            REQUIRE(std::memcmp(single.data(), batch.data() + i * stride, stride) == 0);
            if (base_bits == 1) {
                return;
            }
            // FP32 queries expose the same normalized coordinates as the base encoder.
            std::vector<float> normalized(dim);
            std::memcpy(normalized.data(), computer->buf_, dim * sizeof(float));
            std::vector<uint8_t> scalar(dim), planes(quantizer.CodePlanesSize());
            float norm = 0.0F;
            if (use_fast) {
                quantizer.FastEncodeRaBitQ(normalized.data(), scalar.data(), norm);
            } else {
                quantizer.EncodeExtendRaBitQ(normalized.data(), scalar.data(), norm);
            }
            quantizer.PackIntoPlanes(scalar.data(), planes.data());
            REQUIRE(std::memcmp(single.data(), planes.data(), planes.size()) == 0);
            float stored_norm = 0.0F;
            std::memcpy(&stored_norm, single.data() + quantizer.CodeMetaOffset(), sizeof(float));
            REQUIRE(stored_norm == Catch::Approx(norm));
        };
        check(fast, fast_batch, true);
        check(exact, exact_batch, false);
    }
    if (base_bits == 1) {
        REQUIRE(fast_batch == exact_batch);
    }
}

TEST_CASE("Fast RaBitQ code selection benchmark", "[!benchmark][RaBitQuantizer]") {
    const uint64_t dim = GENERATE(128, 768, 960, 1536);
    const uint64_t base_bits = GENERATE(2, 4, 8);
    CAPTURE(dim, base_bits);

    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim, dim, 32, base_bits, false, false, allocator.get());
    std::vector<float> data(dim);
    std::vector<uint8_t> code(dim);
    for (uint64_t d = 0; d < dim; ++d) {
        data[d] = std::sin(static_cast<float>(d) * 0.37F) +
                  0.2F * std::cos(static_cast<float>(d) * 0.11F);
    }

    const auto case_name = " D=" + std::to_string(dim) + " B=" + std::to_string(base_bits);
    BENCHMARK("Exact EncodeExtendRaBitQ" + case_name) {
        float norm = 0.0F;
        quantizer.EncodeExtendRaBitQ(data.data(), code.data(), norm);
        return norm;
    };

    BENCHMARK("FastEncodeRaBitQ rounds=6" + case_name) {
        float norm = 0.0F;
        quantizer.FastEncodeRaBitQ(data.data(), code.data(), norm);
        return norm;
    };
}

TEST_CASE("RaBitQ Split Code Storage", "[ut][RaBitQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr auto dim = 64;
    constexpr auto count = 32;
    auto vecs = fixtures::generate_vectors(count, dim);

    std::vector<std::pair<uint64_t, uint64_t>> split_cases;
    for (uint64_t base_bits = 1; base_bits <= 8; ++base_bits) {
        split_cases.emplace_back(base_bits, 1);
    }
    split_cases.emplace_back(8, 2);
    split_cases.emplace_back(8, 3);
    split_cases.emplace_back(8, 8);

    for (const auto& [base_bits, filter_bits] : split_cases) {
        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
            dim,
            dim,
            32,
            base_bits,
            false,
            false,
            allocator.get(),
            RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
            RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
            filter_bits);
        REQUIRE(quantizer.SupportSplitCodeStorage());
        REQUIRE(quantizer.FilterBits() == filter_bits);
        REQUIRE(quantizer.ReorderBits() == base_bits - filter_bits);
        REQUIRE(quantizer.FilterPlanesSize() == quantizer.PlaneBytes() * filter_bits);
        REQUIRE(quantizer.SupplementPlanesSize() ==
                quantizer.PlaneBytes() * (base_bits - filter_bits));
        REQUIRE(quantizer.GetOneBitCodeSize() >= quantizer.FilterPlanesSize());
        REQUIRE(quantizer.GetSupplementCodeSize() >= quantizer.SupplementPlanesSize());
        REQUIRE(quantizer.GetSupplementCodeSize() < quantizer.GetCodeSize());
        quantizer.TrainImpl(vecs.data(), count);

        std::vector<uint8_t> full_code(quantizer.GetCodeSize());
        std::vector<uint8_t> merged_code(quantizer.GetCodeSize());
        std::vector<uint8_t> one_bit_code(quantizer.GetOneBitCodeSize());
        std::vector<uint8_t> supplement_code(quantizer.GetSupplementCodeSize());

        const auto* base = vecs.data();
        REQUIRE(quantizer.EncodeOne(base, full_code.data()));
        quantizer.SplitCode(full_code.data(), one_bit_code.data(), supplement_code.data());
        quantizer.MergeSplitCode(one_bit_code.data(), supplement_code.data(), merged_code.data());
        REQUIRE(std::memcmp(full_code.data(), merged_code.data(), full_code.size()) == 0);

        auto computer = quantizer.FactoryComputer();
        computer->SetQuery(base);
        auto full_dist = quantizer.ComputeDist(*computer, full_code.data());
        float split_dist = 0.0F;
        REQUIRE(quantizer.ComputeDistWithSplitCode(
            *computer, one_bit_code.data(), supplement_code.data(), &split_dist));
        REQUIRE(std::abs(full_dist - split_dist) <= 1e-6F);

        float one_bit_dist = 0.0F;
        float lower_bound = std::numeric_limits<float>::max();
        REQUIRE(quantizer.ComputeDistWithOneBitLowerBound(
            *computer, one_bit_code.data(), &one_bit_dist, &lower_bound));
        REQUIRE(std::isfinite(one_bit_dist));
        REQUIRE(std::isfinite(lower_bound));
        REQUIRE(lower_bound <= one_bit_dist + 1e-5F);

        if (filter_bits > 1) {
            float stored_filter_norm_code = 0.0F;
            std::memcpy(&stored_filter_norm_code,
                        one_bit_code.data() + quantizer.OneBitRecordNormCodeOffset(),
                        sizeof(stored_filter_norm_code));
            const float filter_center = 0.5F * static_cast<float>((1U << filter_bits) - 1U);
            double filter_norm_sqr = 0.0;
            for (uint64_t d = 0; d < dim; ++d) {
                const uint64_t byte_idx = d >> 3;
                const auto bit_mask = static_cast<uint8_t>(1U << (d & 7));
                uint32_t filter_code = 0;
                for (uint32_t bit = 0; bit < filter_bits; ++bit) {
                    const auto* plane = one_bit_code.data() + bit * quantizer.PlaneBytes();
                    if ((plane[byte_idx] & bit_mask) != 0U) {
                        filter_code += 1U << (filter_bits - bit - 1);
                    }
                }
                const float centered = static_cast<float>(filter_code) - filter_center;
                filter_norm_sqr += static_cast<double>(centered) * centered;
            }
            const auto expected_filter_norm_code = static_cast<float>(std::sqrt(filter_norm_sqr));
            REQUIRE(std::abs(stored_filter_norm_code - expected_filter_norm_code) <= 1e-5F);

            if (filter_bits == 2 or filter_bits == 3) {
                float hinted_split_dist = 0.0F;
                REQUIRE(quantizer.ComputeDistWithSplitCodeAndFilterDist(*computer,
                                                                        one_bit_code.data(),
                                                                        supplement_code.data(),
                                                                        one_bit_dist,
                                                                        &hinted_split_dist));
                REQUIRE(std::abs(split_dist - hinted_split_dist) <= 1e-5F);
            }
        }

        if (filter_bits == 2) {
            std::vector<std::vector<uint8_t>> batch_one_bit_codes(4);
            std::vector<uint8_t> batch_supplement_code(quantizer.GetSupplementCodeSize());
            std::vector<float> single_dists(4, 0.0F);
            std::vector<float> single_lower_bounds(4, std::numeric_limits<float>::max());
            for (uint32_t i = 0; i < 4; ++i) {
                batch_one_bit_codes[i].resize(quantizer.GetOneBitCodeSize());
                quantizer.EncodeOne(vecs.data() + i * dim, full_code.data());
                quantizer.SplitCode(
                    full_code.data(), batch_one_bit_codes[i].data(), batch_supplement_code.data());
                REQUIRE(quantizer.ComputeDistWithOneBitLowerBound(*computer,
                                                                  batch_one_bit_codes[i].data(),
                                                                  &single_dists[i],
                                                                  &single_lower_bounds[i]));
            }

            float batch_dist1 = 0.0F;
            float batch_dist2 = 0.0F;
            float batch_dist3 = 0.0F;
            float batch_dist4 = 0.0F;
            float batch_lower_bound1 = std::numeric_limits<float>::max();
            float batch_lower_bound2 = std::numeric_limits<float>::max();
            float batch_lower_bound3 = std::numeric_limits<float>::max();
            float batch_lower_bound4 = std::numeric_limits<float>::max();
            bool computed1 = false;
            bool computed2 = false;
            bool computed3 = false;
            bool computed4 = false;
            quantizer.ComputeDistsWithOneBitLowerBoundBatch4(*computer,
                                                             batch_one_bit_codes[0].data(),
                                                             batch_one_bit_codes[1].data(),
                                                             batch_one_bit_codes[2].data(),
                                                             batch_one_bit_codes[3].data(),
                                                             batch_dist1,
                                                             batch_dist2,
                                                             batch_dist3,
                                                             batch_dist4,
                                                             &batch_lower_bound1,
                                                             &batch_lower_bound2,
                                                             &batch_lower_bound3,
                                                             &batch_lower_bound4,
                                                             computed1,
                                                             computed2,
                                                             computed3,
                                                             computed4);

            REQUIRE(computed1);
            REQUIRE(computed2);
            REQUIRE(computed3);
            REQUIRE(computed4);
            const float batch_dists[4] = {batch_dist1, batch_dist2, batch_dist3, batch_dist4};
            const float batch_lower_bounds[4] = {
                batch_lower_bound1, batch_lower_bound2, batch_lower_bound3, batch_lower_bound4};
            for (uint32_t i = 0; i < 4; ++i) {
                REQUIRE(std::abs(batch_dists[i] - single_dists[i]) <= 1e-5F);
                REQUIRE(std::abs(batch_lower_bounds[i] - single_lower_bounds[i]) <= 1e-5F);
            }
        }
    }
}

TEST_CASE("RaBitQ Encode and Decode", "[ut][RaBitQuantizer]") {
    bool use_fht = GENERATE(true, false);
    auto num_bits_per_dim_query = GENERATE(4, 32);
    auto num_bits_per_dim_base = GENERATE(1, 2, 4, 8);
    for (auto dim : dims) {
        auto pca_dim = dim;
        bool use_mrq = false;
        for (auto count : counts) {
            if (num_bits_per_dim_query == 4 and num_bits_per_dim_base != 1) {
                continue;
            }
            if (dim < 900) {
                WARN(
                    "RaBitQ encode/decode tests only run on high-dimensional data (dim >= 900), "
                    "skipping dim="
                    << dim);
                continue;
            }
            auto allocator = SafeAllocator::FactoryDefaultAllocator();
            RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim,
                                                                    pca_dim,
                                                                    num_bits_per_dim_query,
                                                                    num_bits_per_dim_base,
                                                                    use_fht,
                                                                    use_mrq,
                                                                    allocator.get());

            TestEncodeDecodeRaBitQ<RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>>(
                quantizer, dim, count);

            RaBitQuantizer<MetricType::METRIC_TYPE_IP> quantizer_ip(dim,
                                                                    dim,
                                                                    num_bits_per_dim_query,
                                                                    num_bits_per_dim_base,
                                                                    use_fht,
                                                                    use_mrq,
                                                                    allocator.get());

            TestEncodeDecodeRaBitQ<RaBitQuantizer<MetricType::METRIC_TYPE_IP>>(
                quantizer_ip, dim, count);

            RaBitQuantizer<MetricType::METRIC_TYPE_COSINE> quantizer_cos(dim,
                                                                         dim,
                                                                         num_bits_per_dim_query,
                                                                         num_bits_per_dim_base,
                                                                         use_fht,
                                                                         use_mrq,
                                                                         allocator.get());

            TestEncodeDecodeRaBitQ<RaBitQuantizer<MetricType::METRIC_TYPE_COSINE>>(
                quantizer_cos, dim, count);
        }
    }
}

TEST_CASE("RaBitQ Compute", "[ut][RaBitQuantizer]") {
    auto use_fht = GENERATE(true, false);
    auto num_bits_per_dim_query = GENERATE(4, 32);
    auto num_bits_per_dim_base = GENERATE(2, 4);
    for (auto dim : dims) {
        float numeric_error = 1 / std::sqrt(dim) * dim;
        float related_error = 0.05F;
        float unbounded_numeric_error_rate = 0.05F;
        float unbounded_related_error_rate = 0.1F;
        if (num_bits_per_dim_query == 4) {
            unbounded_related_error_rate = 0.12F;
            if (num_bits_per_dim_base != 1) {
                WARN("num_bits_per_dim_query=4 only supports num_bits_per_dim_base=1");
                continue;
            }
        }
        if (use_fht) {
            unbounded_related_error_rate += 0.05F;
        }
        if (dim < 900) {
            continue;
        }
        bool use_mrq = false;
        for (auto count : counts) {
            auto allocator = SafeAllocator::FactoryDefaultAllocator();
            RaBitQuantizer<MetricType::METRIC_TYPE_COSINE> quantizer(dim,
                                                                     dim,
                                                                     num_bits_per_dim_query,
                                                                     num_bits_per_dim_base,
                                                                     use_fht,
                                                                     use_mrq,
                                                                     allocator.get());

            TestComputer<RaBitQuantizer<MetricType::METRIC_TYPE_COSINE>,
                         MetricType::METRIC_TYPE_COSINE>(quantizer,
                                                         dim,
                                                         count,
                                                         numeric_error,
                                                         related_error,
                                                         true,
                                                         unbounded_numeric_error_rate,
                                                         unbounded_related_error_rate);
            REQUIRE_THROWS(TestComputeCodes<RaBitQuantizer<MetricType::METRIC_TYPE_COSINE>,
                                            MetricType::METRIC_TYPE_COSINE>(
                quantizer, dim, count, numeric_error, false));

            RaBitQuantizer<MetricType::METRIC_TYPE_IP> quantizer_ip(dim,
                                                                    dim,
                                                                    num_bits_per_dim_query,
                                                                    num_bits_per_dim_base,
                                                                    use_fht,
                                                                    use_mrq,
                                                                    allocator.get());

            TestComputer<RaBitQuantizer<MetricType::METRIC_TYPE_IP>, MetricType::METRIC_TYPE_IP>(
                quantizer_ip,
                dim,
                count,
                numeric_error,
                related_error,
                true,
                unbounded_numeric_error_rate,
                unbounded_related_error_rate);
            REQUIRE_THROWS(TestComputeCodes<RaBitQuantizer<MetricType::METRIC_TYPE_IP>,
                                            MetricType::METRIC_TYPE_IP>(
                quantizer_ip, dim, count, numeric_error, false));

            RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer_l2(dim,
                                                                       dim,
                                                                       num_bits_per_dim_query,
                                                                       num_bits_per_dim_base,
                                                                       use_fht,
                                                                       use_mrq,
                                                                       allocator.get());

            TestComputer<RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>,
                         MetricType::METRIC_TYPE_L2SQR>(quantizer_l2,
                                                        dim,
                                                        count,
                                                        numeric_error,
                                                        related_error,
                                                        true,
                                                        unbounded_numeric_error_rate,
                                                        unbounded_related_error_rate);
            REQUIRE_THROWS(TestComputeCodes<RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>,
                                            MetricType::METRIC_TYPE_L2SQR>(
                quantizer_l2, dim, count, numeric_error, false));
        }
    }
}

TEST_CASE("RaBitQ Serialize and Deserialize", "[ut][RaBitQuantizer]") {
    bool use_fht = GENERATE(true, false);
    auto num_bits_per_dim_query = GENERATE(4, 32);
    auto num_bits_per_dim_base = GENERATE(1, 4);
    auto dim = 1024;
    float numeric_error = 1 / std::sqrt(dim) * dim;
    float related_error = 0.05F;
    float unbounded_numeric_error_rate = 0.05F;
    float unbounded_related_error_rate = 0.1F;

    bool use_mrq = false;
    for (auto count : counts) {
        if (num_bits_per_dim_query == 4) {
            if (num_bits_per_dim_base != 1) {
                WARN("num_bits_per_dim_query=4 only supports num_bits_per_dim_base=1");
                continue;
            }
            unbounded_related_error_rate = 0.15F;
        }
        auto allocator = SafeAllocator::FactoryDefaultAllocator();
        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer1(dim,
                                                                 dim,
                                                                 num_bits_per_dim_query,
                                                                 num_bits_per_dim_base,
                                                                 use_fht,
                                                                 use_mrq,
                                                                 allocator.get());
        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer2(dim,
                                                                 dim,
                                                                 num_bits_per_dim_query,
                                                                 num_bits_per_dim_base,
                                                                 use_fht,
                                                                 use_mrq,
                                                                 allocator.get());

        TestSerializeAndDeserialize<RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>,
                                    MetricType::METRIC_TYPE_L2SQR>(quantizer1,
                                                                   quantizer2,
                                                                   dim,
                                                                   count,
                                                                   numeric_error,
                                                                   related_error,
                                                                   unbounded_numeric_error_rate,
                                                                   unbounded_related_error_rate,
                                                                   true);
        RaBitQuantizer<MetricType::METRIC_TYPE_IP> quantizer_ip1(dim,
                                                                 dim,
                                                                 num_bits_per_dim_query,
                                                                 num_bits_per_dim_base,
                                                                 use_fht,
                                                                 use_mrq,
                                                                 allocator.get());
        RaBitQuantizer<MetricType::METRIC_TYPE_IP> quantizer_ip2(dim,
                                                                 dim,
                                                                 num_bits_per_dim_query,
                                                                 num_bits_per_dim_base,
                                                                 use_fht,
                                                                 use_mrq,
                                                                 allocator.get());

        TestSerializeAndDeserialize<RaBitQuantizer<MetricType::METRIC_TYPE_IP>,
                                    MetricType::METRIC_TYPE_IP>(quantizer_ip1,
                                                                quantizer_ip2,
                                                                dim,
                                                                count,
                                                                numeric_error,
                                                                related_error,
                                                                unbounded_numeric_error_rate,
                                                                unbounded_related_error_rate,
                                                                true);
        RaBitQuantizer<MetricType::METRIC_TYPE_COSINE> quantizer_cos1(dim,
                                                                      dim,
                                                                      num_bits_per_dim_query,
                                                                      num_bits_per_dim_base,
                                                                      use_fht,
                                                                      use_mrq,
                                                                      allocator.get());
        RaBitQuantizer<MetricType::METRIC_TYPE_COSINE> quantizer_cos2(dim,
                                                                      dim,
                                                                      num_bits_per_dim_query,
                                                                      num_bits_per_dim_base,
                                                                      use_fht,
                                                                      use_mrq,
                                                                      allocator.get());

        TestSerializeAndDeserialize<RaBitQuantizer<MetricType::METRIC_TYPE_COSINE>,
                                    MetricType::METRIC_TYPE_COSINE>(quantizer_cos1,
                                                                    quantizer_cos2,
                                                                    dim,
                                                                    count,
                                                                    numeric_error,
                                                                    related_error,
                                                                    unbounded_numeric_error_rate,
                                                                    unbounded_related_error_rate,
                                                                    true);
    }
}

TEST_CASE("RaBitQ Query SQ4 Transform", "[ut][RaBitQuantizer]") {
    bool use_fht = GENERATE(true, false);
    int dim = 6;
    uint64_t num_bits_per_dim_query = 4;
    uint64_t num_bits_per_dim_base = 1;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();

    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim, dim, num_bits_per_dim_query, num_bits_per_dim_base, use_fht, false, allocator.get());

    std::vector<float> original_data = {1, 2, 4, 8, 15, 0};
    // input  [0010 0001, 1000 0100, 0000 1111]
    std::vector<uint8_t> input = {0x21, 0x84, 0x0f};
    std::vector<uint8_t> sq_data(4 + 4 + 4, 0);

    // test sq
    SQ4UniformQuantizer<MetricType::METRIC_TYPE_IP> sq4_quantizer(dim, allocator.get(), 0.0F);
    sq4_quantizer.Train(original_data.data(), 1);
    sq4_quantizer.EncodeOneImpl(original_data.data(), sq_data.data());
    auto is_consistent = std::memcmp(sq_data.data(), input.data(), input.size());
    REQUIRE(is_consistent == 0);
    REQUIRE(std::abs(*(float*)(&sq_data[4]) - 30) < 1e-5);
    REQUIRE(std::abs(*(float*)(&sq_data[8]) - 30) < 1e-5);

    // test reorder
    // output  [0001 0001, 0001 0010, 0001 0100, 0001 1000]
    std::vector<uint8_t> expected_output;
    expected_output.reserve(64 * 4);
    for (auto i = 0; i < 64 * 4; i++) {
        if (i == 0) {
            expected_output.push_back(0x11);
        } else if (i == 64) {
            expected_output.push_back(0x12);
        } else if (i == 128) {
            expected_output.push_back(0x14);
        } else if (i == 192) {
            expected_output.push_back(0x18);
        } else {
            expected_output.push_back(0);
        }
    }
    std::vector<uint8_t> output(64 * 4, 0);
    std::vector<uint8_t> recovered_input(3, 0);

    // reorder the input
    quantizer.ReOrderSQ4(input.data(), output.data());
    is_consistent = std::memcmp(expected_output.data(), output.data(), output.size());
    REQUIRE(is_consistent == 0);

    // recover the original order
    quantizer.RecoverOrderSQ4(output.data(), recovered_input.data());
    is_consistent = std::memcmp(recovered_input.data(), input.data(), input.size());
    REQUIRE(is_consistent == 0);
}

TEST_CASE("RaBitQ Query SQ4 Transform dim=15", "[ut][RaBitQuantizer]") {
    bool use_fht = GENERATE(true, false);
    int dim = 15;
    int aligned_dim = ((dim + 511) / 512) * 512;
    uint64_t num_bits_per_dim_query = 4;
    uint64_t num_bits_per_dim_base = 1;
    int sq_code_size = aligned_dim / 8 * num_bits_per_dim_query;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();

    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim, dim, num_bits_per_dim_query, num_bits_per_dim_base, use_fht, false, allocator.get());

    std::vector<float> original_data = {1, 2, 4, 8, 0, 3, 11, 15, 9, 13, 10, 6, 7, 12, 14};
    // input  [0010 0001, 1000 0100, 0011 0000, 1111 1011, 1101 1001, 0110 1010, 1100 0111, 0000 1110]
    std::vector<uint8_t> input = {0x21, 0x84, 0x30, 0xfb, 0xd9, 0x6a, 0xc7, 0x0e};
    std::vector<uint8_t> sq_data(dim + 4 + 4, 0);

    // test sq
    SQ4UniformQuantizer<MetricType::METRIC_TYPE_IP> sq4_quantizer(dim, allocator.get(), 0.0F);
    sq4_quantizer.Train(original_data.data(), 1);
    sq4_quantizer.EncodeOneImpl(original_data.data(), sq_data.data());

    auto is_consistent = std::memcmp(sq_data.data(), input.data(), input.size());
    REQUIRE(is_consistent == 0);

    // test reorder
    // output:
    //     1110 0001 0001 0011 000000000...
    //     1110 0010 0101 1100 000000000...
    //     1000 0100 0111 1010 000000000...
    //     1100 1000 0110 0111 000000000...
    std::vector<uint8_t> expected_output(sq_code_size, 0);
    expected_output[0] = 0xe1;
    expected_output[1] = 0x13;

    expected_output[aligned_dim / 8] = 0xe2;
    expected_output[aligned_dim / 8 * 1 + 1] = 0x5c;

    expected_output[aligned_dim / 8 * 2] = 0x84;
    expected_output[aligned_dim / 8 * 2 + 1] = 0x7a;

    expected_output[aligned_dim / 8 * 3] = 0xc8;
    expected_output[aligned_dim / 8 * 3 + 1] = 0x67;

    std::vector<uint8_t> output(sq_code_size, 0);
    std::vector<uint8_t> recovered_input(dim, 0);

    // reorder the input
    quantizer.ReOrderSQ4(input.data(), output.data());
    is_consistent = std::memcmp(expected_output.data(), output.data(), output.size());
    REQUIRE(is_consistent == 0);

    // recover the original order
    quantizer.RecoverOrderSQ4(output.data(), recovered_input.data());
    is_consistent = std::memcmp(recovered_input.data(), input.data(), input.size());
    REQUIRE(is_consistent == 0);
}

TEST_CASE("RaBitQ Query SQ Encode Decode", "[ut][RaBitQuantizer]") {
    bool use_fht = GENERATE(true, false);
    int dim = 6;
    uint64_t num_bits_per_dim_query = 4;
    uint64_t num_bits_per_dim_base = 1;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();

    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim, dim, num_bits_per_dim_query, num_bits_per_dim_base, use_fht, false, allocator.get());

    std::vector<float> original_data = {1, 2, 4, 8, 15, 0};
    std::vector<uint8_t> sq_data(dim, 0);
    std::vector<uint8_t> expected_data = {1, 2, 4, 8, 15, 0};

    float upper_bound = std::numeric_limits<float>::max();
    float lower_bound = std::numeric_limits<float>::max();
    float delta = 0.0F;
    sum_type query_sum = 0;
    // test sq encode
    quantizer.EncodeSQ(
        original_data.data(), sq_data.data(), upper_bound, lower_bound, delta, query_sum);
    auto is_consistent = std::memcmp(sq_data.data(), expected_data.data(), expected_data.size());
    REQUIRE(is_consistent == 0);

    // test sq decode
    std::vector<float> decode_data(dim, 0);
    quantizer.DecodeSQ(sq_data.data(), decode_data.data(), upper_bound, lower_bound);
    for (int i = 0; i < dim; ++i) {
        REQUIRE(is_approx_zero(original_data[i] - decode_data[i]));
    }

    // test reorder
    // output  [0001 0001, 0001 0010, 0001 0100, 0001 1000]
    std::vector<uint8_t> expected_output;
    expected_output.reserve(64 * 4);
    for (auto i = 0; i < 64 * 4; i++) {
        if (i == 0) {
            expected_output.push_back(0x11);
        } else if (i == 64) {
            expected_output.push_back(0x12);
        } else if (i == 128) {
            expected_output.push_back(0x14);
        } else if (i == 192) {
            expected_output.push_back(0x18);
        } else {
            expected_output.push_back(0);
        }
    }

    std::vector<uint8_t> output(64 * 4, 0);
    std::vector<uint8_t> recovered_input(dim, 0);
    // reorder the input
    quantizer.ReOrderSQ(sq_data.data(), output.data());
    is_consistent = std::memcmp(expected_output.data(), output.data(), output.size());
    REQUIRE(is_consistent == 0);

    // recover the original order
    quantizer.RecoverOrderSQ(output.data(), recovered_input.data());
    is_consistent = std::memcmp(recovered_input.data(), sq_data.data(), sq_data.size());
    REQUIRE(is_consistent == 0);
}

TEST_CASE("RaBitQ Query SQ Transform dim=15", "[ut][RaBitQuantizer]") {
    bool use_fht = GENERATE(true, false);
    int dim = 15;
    int aligned_dim = ((dim + 511) / 512) * 512;
    uint64_t num_bits_per_dim_query = 4;
    uint64_t num_bits_per_dim_base = 1;
    int sq_code_size = aligned_dim / 8 * num_bits_per_dim_query;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();

    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim, dim, num_bits_per_dim_query, num_bits_per_dim_base, use_fht, false, allocator.get());

    std::vector<float> original_data = {1, 2, 4, 8, 0, 3, 11, 15, 9, 13, 10, 6, 7, 12, 14};
    std::vector<uint8_t> expected_data = {1, 2, 4, 8, 0, 3, 11, 15, 9, 13, 10, 6, 7, 12, 14};
    std::vector<uint8_t> sq_data(dim, 0);

    // test sq
    float upper_bound = std::numeric_limits<float>::max();
    float lower_bound = std::numeric_limits<float>::max();
    float delta = 0.0F;
    sum_type query_sum = 0;
    // test sq encode
    quantizer.EncodeSQ(
        original_data.data(), sq_data.data(), upper_bound, lower_bound, delta, query_sum);
    auto is_consistent = std::memcmp(sq_data.data(), expected_data.data(), expected_data.size());
    REQUIRE(is_consistent == 0);

    // test sq decode
    std::vector<float> decode_data(dim, 0);
    quantizer.DecodeSQ(sq_data.data(), decode_data.data(), upper_bound, lower_bound);
    for (int i = 0; i < dim; ++i) {
        REQUIRE(is_approx_zero(original_data[i] - decode_data[i]));
    }

    // test reorder
    // output:
    //     1110 0001 0001 0011 000000000...
    //     1110 0010 0101 1100 000000000...
    //     1000 0100 0111 1010 000000000...
    //     1100 1000 0110 0111 000000000...
    std::vector<uint8_t> expected_output(sq_code_size, 0);
    expected_output[0] = 0xe1;
    expected_output[1] = 0x13;

    expected_output[aligned_dim / 8] = 0xe2;
    expected_output[aligned_dim / 8 * 1 + 1] = 0x5c;

    expected_output[aligned_dim / 8 * 2] = 0x84;
    expected_output[aligned_dim / 8 * 2 + 1] = 0x7a;

    expected_output[aligned_dim / 8 * 3] = 0xc8;
    expected_output[aligned_dim / 8 * 3 + 1] = 0x67;

    std::vector<uint8_t> output(sq_code_size, 0);
    std::vector<uint8_t> recovered_input(dim, 0);

    // reorder the input
    quantizer.ReOrderSQ(sq_data.data(), output.data());
    is_consistent = std::memcmp(expected_output.data(), output.data(), output.size());
    REQUIRE(is_consistent == 0);

    // recover the original order
    quantizer.RecoverOrderSQ(output.data(), recovered_input.data());
    is_consistent = std::memcmp(recovered_input.data(), sq_data.data(), sq_data.size());
    REQUIRE(is_consistent == 0);
}

TEST_CASE("RaBitQ Query SQ Transform With All Same Element", "[ut][RaBitQuantizer]") {
    bool use_fht = GENERATE(true, false);
    int dim = 15;
    int aligned_dim = ((dim + 511) / 512) * 512;
    uint64_t num_bits_per_dim_query = 4;
    uint64_t num_bits_per_dim_base = 1;
    int sq_code_size = aligned_dim / 8 * num_bits_per_dim_query;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();

    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim, dim, num_bits_per_dim_query, num_bits_per_dim_base, use_fht, false, allocator.get());

    std::vector<float> original_data = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    std::vector<uint8_t> sq_data(dim, 0);

    // test sq
    float upper_bound = std::numeric_limits<float>::max();
    float lower_bound = std::numeric_limits<float>::max();
    float delta = 0.0F;
    sum_type query_sum = 0;
    quantizer.EncodeSQ(
        original_data.data(), sq_data.data(), upper_bound, lower_bound, delta, query_sum);
    std::vector<float> decode_data(dim, 0);
    quantizer.DecodeSQ(sq_data.data(), decode_data.data(), upper_bound, lower_bound);
    for (int i = 0; i < dim; ++i) {
        REQUIRE(is_approx_zero(original_data[i] - decode_data[i]));
    }
}
