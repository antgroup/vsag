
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
#include <array>
#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_approx.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <sstream>
#include <utility>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "impl/logger/logger.h"
#include "quantization/quantizer_test.h"
#include "quantization/scalar_quantization/sq4_uniform_quantizer.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "unittest.h"
#include "utils/training_rows.h"
#include "utils/util_functions.h"
using namespace vsag;

const auto dims = fixtures::get_common_used_dims(6, 129);
const auto counts = {100};

namespace {

bool
IsNaNBitPattern(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7FFFFFFFU) > 0x7F800000U;
}

}  // namespace

TEST_CASE("RaBitQ finite guard survives fast math", "[ut][RaBitQuantizer][rabitq_split]") {
    REQUIRE(IsFiniteRaBitQValue(0.0F));
    REQUIRE(IsFiniteRaBitQValue(std::numeric_limits<float>::max()));
    REQUIRE_FALSE(IsFiniteRaBitQValue(std::numeric_limits<float>::quiet_NaN()));
    REQUIRE_FALSE(IsFiniteRaBitQValue(std::numeric_limits<float>::infinity()));
    REQUIRE_FALSE(IsFiniteRaBitQValue(-std::numeric_limits<float>::infinity()));
}

template <MetricType metric>
void
TestRaBitQSplitLayoutCacheRoundTrip(uint64_t pca_dim, bool use_mrq) {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 32;
    constexpr uint64_t base_bits = 8;
    constexpr uint64_t filter_bits = 3;
    auto vecs = fixtures::generate_vectors(count, dim);

    auto make_quantizer = [&]() {
        return RaBitQuantizer<metric>(dim,
                                      pca_dim,
                                      32,
                                      base_bits,
                                      false,
                                      use_mrq,
                                      allocator.get(),
                                      RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                      RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                      filter_bits);
    };
    auto source = make_quantizer();
    auto restored = make_quantizer();
    REQUIRE(source.TrainImpl(vecs.data(), count));

    auto require_same_layout = [](const auto& expected, const auto& actual) {
        REQUIRE(actual.SupportSplitCodeStorage() == expected.SupportSplitCodeStorage());
        REQUIRE(actual.FilterBits() == expected.FilterBits());
        REQUIRE(actual.ReorderBits() == expected.ReorderBits());
        REQUIRE(actual.HasMultiBitFilter() == expected.HasMultiBitFilter());
        REQUIRE(actual.PlaneBytes() == expected.PlaneBytes());
        REQUIRE(actual.CodePlanesSize() == expected.CodePlanesSize());
        REQUIRE(actual.CodeMetaOffset() == expected.CodeMetaOffset());
        REQUIRE(actual.FilterPlanesSize() == expected.FilterPlanesSize());
        REQUIRE(actual.SupplementPlanesSize() == expected.SupplementPlanesSize());
        REQUIRE(actual.SupplementMetaOffset() == expected.SupplementMetaOffset());
        REQUIRE(actual.OneBitRecordNormOffset() == expected.OneBitRecordNormOffset());
        REQUIRE(actual.OneBitRecordNormCodeOffset() == expected.OneBitRecordNormCodeOffset());
        REQUIRE(actual.OneBitRecordMrqNormOffset() == expected.OneBitRecordMrqNormOffset());
        REQUIRE(actual.OneBitRecordRawNormOffset() == expected.OneBitRecordRawNormOffset());
        REQUIRE(actual.OneBitRecordLowBoundErrorOffset() ==
                expected.OneBitRecordLowBoundErrorOffset());
        REQUIRE(actual.OneBitRecordOneBitErrorOffset() == expected.OneBitRecordOneBitErrorOffset());
        REQUIRE(actual.OneBitRecordSize() == expected.OneBitRecordSize());
        REQUIRE(actual.GetOneBitCodeSize() == expected.GetOneBitCodeSize());
        REQUIRE(actual.GetSupplementCodeSize() == expected.GetSupplementCodeSize());

        std::vector<uint8_t> planes(expected.CodePlanesSize());
        for (uint32_t logical_bit = 0; logical_bit < base_bits; ++logical_bit) {
            REQUIRE(actual.StoredPlaneIndex(logical_bit) == expected.StoredPlaneIndex(logical_bit));
            const auto actual_offset = static_cast<uint64_t>(
                actual.GetStoredPlane(planes.data(), logical_bit, actual.PlaneBytes()) -
                planes.data());
            REQUIRE(actual_offset == actual.StoredPlaneIndex(logical_bit) * actual.PlaneBytes());
        }
    };

    std::stringstream serialized;
    IOStreamWriter writer(serialized);
    source.Serialize(writer);
    const auto serialized_bytes = serialized.str();
    IOStreamReader reader(serialized);
    restored.Deserialize(reader);
    require_same_layout(source, restored);

    std::stringstream reserialized;
    IOStreamWriter restored_writer(reserialized);
    restored.Serialize(restored_writer);
    REQUIRE(reserialized.str() == serialized_bytes);

    std::vector<uint8_t> source_full(source.GetCodeSize());
    std::vector<uint8_t> source_filter(source.GetOneBitCodeSize());
    std::vector<uint8_t> source_supplement(source.GetSupplementCodeSize());
    std::vector<uint8_t> restored_full(restored.GetCodeSize());
    std::vector<uint8_t> restored_filter(restored.GetOneBitCodeSize());
    std::vector<uint8_t> restored_supplement(restored.GetSupplementCodeSize());
    REQUIRE(source.EncodeOne(vecs.data(), source_full.data()));
    REQUIRE(restored.EncodeOne(vecs.data(), restored_full.data()));
    source.SplitCode(source_full.data(), source_filter.data(), source_supplement.data());
    restored.SplitCode(restored_full.data(), restored_filter.data(), restored_supplement.data());
    REQUIRE(restored_full == source_full);
    REQUIRE(restored_filter == source_filter);
    REQUIRE(restored_supplement == source_supplement);

    struct DistanceSnapshot {
        float full{0.0F};
        float filter{0.0F};
        float lower_bound{0.0F};
        float split{0.0F};
        float hinted{0.0F};
    };
    auto evaluate = [&](auto& quantizer,
                        const auto& full_code,
                        const auto& filter_code,
                        const auto& supplement_code) {
        DistanceSnapshot snapshot;
        auto computer = quantizer.FactoryComputer();
        computer->SetQuery(vecs.data() + 8 * dim);
        snapshot.full = quantizer.ComputeDist(*computer, full_code.data());
        REQUIRE(quantizer.ComputeDistWithOneBitLowerBound(
            *computer, filter_code.data(), &snapshot.filter, &snapshot.lower_bound));
        REQUIRE(quantizer.ComputeDistWithSplitCode(
            *computer, filter_code.data(), supplement_code.data(), &snapshot.split));
        REQUIRE(quantizer.ComputeDistWithSplitCodeAndFilterDist(*computer,
                                                                filter_code.data(),
                                                                supplement_code.data(),
                                                                snapshot.filter,
                                                                &snapshot.hinted));
        return snapshot;
    };
    const auto source_distances = evaluate(source, source_full, source_filter, source_supplement);
    const auto restored_distances =
        evaluate(restored, restored_full, restored_filter, restored_supplement);
    REQUIRE(std::abs(source_distances.full - restored_distances.full) <= 1e-6F);
    REQUIRE(std::abs(source_distances.filter - restored_distances.filter) <= 1e-6F);
    REQUIRE(std::abs(source_distances.lower_bound - restored_distances.lower_bound) <= 1e-6F);
    REQUIRE(std::abs(source_distances.split - restored_distances.split) <= 1e-6F);
    REQUIRE(std::abs(source_distances.hinted - restored_distances.hinted) <= 1e-6F);
    REQUIRE(std::abs(restored_distances.full - restored_distances.split) <= 1e-6F);
    REQUIRE(std::abs(restored_distances.split - restored_distances.hinted) <= 1e-5F);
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

TEMPLATE_TEST_CASE_SIG("RaBitQ encoding rejects missing buffers",
                       "[ut][RaBitQuantizer][rabitq_encode_buffers]",
                       ((MetricType metric), metric),
                       MetricType::METRIC_TYPE_L2SQR,
                       MetricType::METRIC_TYPE_IP,
                       MetricType::METRIC_TYPE_COSINE) {
    constexpr uint64_t dim = 16;
    constexpr uint64_t count = 8;
    const uint64_t base_bits = GENERATE(1, 2, 4, 8);
    CAPTURE(metric, base_bits);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto vectors = fixtures::generate_vectors(count, dim);
    RaBitQuantizer<metric> quantizer(dim,
                                     dim,
                                     32,
                                     base_bits,
                                     false,
                                     false,
                                     allocator.get(),
                                     RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                     RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                     1,
                                     true);
    REQUIRE(quantizer.TrainImpl(vectors.data(), count));
    std::vector<uint8_t> code(quantizer.GetCodeSize(), 0xA5);
    const auto original_code = code;
    REQUIRE_FALSE(quantizer.EncodeOne(vectors.data(), nullptr));
    REQUIRE_FALSE(quantizer.EncodeOne(nullptr, code.data()));
    REQUIRE_FALSE(quantizer.EncodeOne(nullptr, nullptr));
    REQUIRE_FALSE(quantizer.EncodeBatch(vectors.data(), nullptr, count));
    REQUIRE_FALSE(quantizer.EncodeBatch(nullptr, code.data(), count));
    REQUIRE_FALSE(quantizer.EncodeBatch(nullptr, nullptr, count));
    REQUIRE(quantizer.EncodeBatch(nullptr, nullptr, 0));
    REQUIRE(code == original_code);

    uint64_t code_sum = 123;
    REQUIRE_FALSE(quantizer.EncodeOneToScalarCode(vectors.data(), nullptr, code_sum));
    REQUIRE(code_sum == 123);

    std::vector<uint8_t> batch(count * quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeBatch(vectors.data(), batch.data(), count));
    for (uint64_t i = 0; i < count; ++i) {
        REQUIRE(quantizer.EncodeOne(vectors.data() + i * dim, code.data()));
        REQUIRE(std::equal(code.begin(), code.end(), batch.data() + i * code.size()));
    }

    if (quantizer.SupportScalarCodeBuild()) {
        std::vector<uint8_t> scalar_code(quantizer.GetScalarCodeSize(), 0xA5);
        const auto original_scalar_code = scalar_code;
        REQUIRE_FALSE(quantizer.EncodeOneToScalarCode(nullptr, scalar_code.data(), code_sum));
        REQUIRE(scalar_code == original_scalar_code);
        REQUIRE(code_sum == 123);
        REQUIRE(quantizer.EncodeOneToScalarCode(vectors.data(), scalar_code.data(), code_sum));
        quantizer.PackScalarCode(scalar_code.data(), code.data());
        REQUIRE(std::equal(code.begin(), code.end(), batch.begin()));
        REQUIRE(code_sum ==
                std::accumulate(scalar_code.begin(), scalar_code.begin() + dim, uint64_t{0}));
    } else {
        REQUIRE_FALSE(quantizer.EncodeOneToScalarCode(vectors.data(), code.data(), code_sum));
        REQUIRE(code_sum == 123);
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

TEST_CASE("RaBitQ transformed residual query matches direct query", "[ut][RaBitQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t pca_dim = 32;
    constexpr uint64_t count = 100;
    const bool use_mrq = GENERATE(false, true);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto vecs = fixtures::generate_vectors(count, dim);
    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim, pca_dim, 32, 8, false, use_mrq, allocator.get());
    REQUIRE(quantizer.TrainImpl(vecs.data(), count));

    std::vector<float> residual(dim);
    for (uint64_t d = 0; d < dim; ++d) {
        residual[d] = vecs[d] - vecs[dim + d];
    }
    auto direct_computer = quantizer.FactoryComputer();
    direct_computer->SetQuery(residual.data());

    const uint64_t transform_size = quantizer.GetResidualQueryTransformSize();
    std::vector<float> query_transform(transform_size);
    std::vector<float> centroid_transform(transform_size);
    std::vector<float> zero_transform(transform_size);
    std::vector<float> residual_transform(transform_size);
    std::vector<float> zero(dim, 0.0F);
    quantizer.TransformResidualQuery(vecs.data(), query_transform.data());
    quantizer.TransformResidualQuery(vecs.data() + dim, centroid_transform.data());
    quantizer.TransformResidualQuery(zero.data(), zero_transform.data());
    for (uint64_t d = 0; d < transform_size; ++d) {
        residual_transform[d] = query_transform[d] - centroid_transform[d] + zero_transform[d];
    }
    auto transformed_computer = quantizer.FactoryComputer();
    quantizer.ProcessTransformedResidualQuery(residual_transform.data(), *transformed_computer);

    std::vector<uint8_t> base_code(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(vecs.data() + 2 * dim, base_code.data()));
    const float direct_distance = quantizer.ComputeDist(*direct_computer, base_code.data());
    const float transformed_distance =
        quantizer.ComputeDist(*transformed_computer, base_code.data());
    REQUIRE(std::abs(transformed_distance - direct_distance) <= 1e-4F);
}

TEST_CASE("Fast RaBitQ coordinate adjustment", "[ut][RaBitQuantizer]") {
    constexpr uint64_t dim = 64;
    const uint64_t base_bits = GENERATE(2, 4, 8);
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
    REQUIRE(std::abs(fast_norm - std::sqrt(expected_norm_sqr)) <= 1e-5F);
}

TEST_CASE("Fast RaBitQ does not exceed the exhaustive optimum", "[ut][RaBitQuantizer]") {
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

    REQUIRE_THROWS(RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>(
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
        0));
}

template <MetricType metric>
void
TestEncodeBatchAcrossRotationBlocks(uint64_t base_bits, bool use_fht, bool fast_encode) {
    // More vectors than one rotation block, and a dimension that is not a multiple of the SIMD
    // width, so both the block loop and the vector tails run.
    constexpr uint64_t dim = 37;
    constexpr uint64_t count = 600;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 23);
    RaBitQuantizer<metric> quantizer(dim,
                                     dim,
                                     32,
                                     base_bits,
                                     use_fht,
                                     false,
                                     allocator.get(),
                                     RaBitQuantizerParameter::DEFAULT_RABITQ_VERSION,
                                     RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                     RaBitQuantizerParameter::DEFAULT_RABITQ_BITS_PER_DIM_FILTER,
                                     fast_encode,
                                     RaBitQuantizerParameter::DEFAULT_FAST_ENCODE_RABITQ_ROUNDS);
    REQUIRE(quantizer.TrainImpl(data.data(), count));
    const auto code_size = quantizer.GetCodeSize();
    std::vector<uint8_t> batch(code_size * count, 0xFF);
    REQUIRE(quantizer.EncodeBatch(data.data(), batch.data(), count));
    std::vector<uint8_t> single(code_size);
    for (uint64_t i = 0; i < count; ++i) {
        REQUIRE(quantizer.EncodeOne(data.data() + i * dim, single.data()));
        REQUIRE(std::memcmp(single.data(), batch.data() + i * code_size, code_size) == 0);
    }
}

TEST_CASE("RaBitQ EncodeBatch matches EncodeOne across rotation blocks", "[ut][RaBitQuantizer]") {
    const uint64_t base_bits = GENERATE(1, 4);
    const bool use_fht = GENERATE(false, true);
    const bool fast_encode = GENERATE(false, true);
    CAPTURE(base_bits, use_fht, fast_encode);
    TestEncodeBatchAcrossRotationBlocks<MetricType::METRIC_TYPE_L2SQR>(
        base_bits, use_fht, fast_encode);
    TestEncodeBatchAcrossRotationBlocks<MetricType::METRIC_TYPE_IP>(
        base_bits, use_fht, fast_encode);
    TestEncodeBatchAcrossRotationBlocks<MetricType::METRIC_TYPE_COSINE>(
        base_bits, use_fht, fast_encode);
}

TEST_CASE("Fast RaBitQ switch preserves batch behavior", "[ut][RaBitQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 3;
    const uint64_t base_bits = GENERATE(1, 4);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim);

    auto make_quantizer = [&](bool fast_encode) {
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
            fast_encode,
            RaBitQuantizerParameter::DEFAULT_FAST_ENCODE_RABITQ_ROUNDS);
    };

    auto fast_quantizer = make_quantizer(true);
    auto exact_quantizer = make_quantizer(false);
    REQUIRE(fast_quantizer.TrainImpl(data.data(), count));
    test_serializion(fast_quantizer, exact_quantizer);

    std::vector<uint8_t> fast_batch(fast_quantizer.GetCodeSize() * count);
    std::vector<uint8_t> exact_batch(exact_quantizer.GetCodeSize() * count);
    REQUIRE(fast_quantizer.EncodeBatch(data.data(), fast_batch.data(), count));
    REQUIRE(exact_quantizer.EncodeBatch(data.data(), exact_batch.data(), count));

    for (uint64_t i = 0; i < count; ++i) {
        std::vector<uint8_t> fast_one(fast_quantizer.GetCodeSize());
        std::vector<uint8_t> exact_one(exact_quantizer.GetCodeSize());
        REQUIRE(fast_quantizer.EncodeOne(data.data() + i * dim, fast_one.data()));
        REQUIRE(exact_quantizer.EncodeOne(data.data() + i * dim, exact_one.data()));
        REQUIRE(std::memcmp(fast_one.data(),
                            fast_batch.data() + i * fast_quantizer.GetCodeSize(),
                            fast_one.size()) == 0);
        REQUIRE(std::memcmp(exact_one.data(),
                            exact_batch.data() + i * exact_quantizer.GetCodeSize(),
                            exact_one.size()) == 0);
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

TEST_CASE("RaBitQ scalar build distance uses quantized geometry", "[ut][RaBitQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 8;
    const std::vector<std::pair<uint64_t, uint64_t>> bit_configs{
        {8, 3}, {8, 2}, {8, 4}, {6, 2}, {7, 2}, {5, 4}};
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto vectors = fixtures::generate_vectors(count, dim);
    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> eight_bit_model(
        dim,
        dim,
        32,
        8,
        false,
        false,
        allocator.get(),
        RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
        RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
        3,
        true);
    REQUIRE(eight_bit_model.TrainImpl(vectors.data(), count));
    float eight_bit_distance = std::numeric_limits<float>::quiet_NaN();

    for (const auto& [base_bits, filter_bits] : bit_configs) {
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
            filter_bits,
            true);
        if (base_bits == 8) {
            test_serializion(eight_bit_model, quantizer);
        } else {
            REQUIRE(quantizer.TrainImpl(vectors.data(), count));
        }
        REQUIRE(quantizer.SupportScalarCodeBuild());
        REQUIRE(quantizer.ScalarCodeMetaOffset() == quantizer.AlignCodeField(dim));
        REQUIRE(quantizer.GetScalarCodeSize() == quantizer.ScalarCodeMetaOffset() +
                                                     quantizer.GetCodeSize() -
                                                     quantizer.CodeMetaOffset());

        std::vector<uint8_t> scalar_code1(quantizer.GetScalarCodeSize());
        std::vector<uint8_t> scalar_code2(quantizer.GetScalarCodeSize());
        std::vector<uint8_t> packed_code1(quantizer.GetCodeSize());
        std::vector<uint8_t> packed_code2(quantizer.GetCodeSize());
        std::vector<uint8_t> direct_code1(quantizer.GetCodeSize());
        std::vector<uint8_t> direct_code2(quantizer.GetCodeSize());
        uint64_t code_sum1 = 0;
        uint64_t code_sum2 = 0;
        REQUIRE(quantizer.EncodeOneToScalarCode(vectors.data(), scalar_code1.data(), code_sum1));
        REQUIRE(
            quantizer.EncodeOneToScalarCode(vectors.data() + dim, scalar_code2.data(), code_sum2));
        quantizer.PackScalarCode(scalar_code1.data(), packed_code1.data());
        quantizer.PackScalarCode(scalar_code2.data(), packed_code2.data());
        REQUIRE(quantizer.EncodeOne(vectors.data(), direct_code1.data()));
        REQUIRE(quantizer.EncodeOne(vectors.data() + dim, direct_code2.data()));
        REQUIRE(packed_code1 == direct_code1);
        REQUIRE(packed_code2 == direct_code2);
        std::vector<uint8_t> split_one_bit1(quantizer.GetOneBitCodeSize());
        std::vector<uint8_t> split_supplement1(quantizer.GetSupplementCodeSize());
        std::vector<uint8_t> fused_one_bit1(quantizer.GetOneBitCodeSize());
        std::vector<uint8_t> fused_supplement1(quantizer.GetSupplementCodeSize());
        quantizer.SplitCode(packed_code1.data(), split_one_bit1.data(), split_supplement1.data());
        quantizer.PackScalarCodeToSplitCode(
            scalar_code1.data(), fused_one_bit1.data(), fused_supplement1.data());
        REQUIRE(fused_one_bit1 == split_one_bit1);
        REQUIRE(fused_supplement1 == split_supplement1);

        std::vector<uint8_t> split_one_bit2(quantizer.GetOneBitCodeSize());
        std::vector<uint8_t> split_supplement2(quantizer.GetSupplementCodeSize());
        std::vector<uint8_t> fused_one_bit2(quantizer.GetOneBitCodeSize());
        std::vector<uint8_t> fused_supplement2(quantizer.GetSupplementCodeSize());
        quantizer.SplitCode(packed_code2.data(), split_one_bit2.data(), split_supplement2.data());
        quantizer.PackScalarCodeToSplitCode(
            scalar_code2.data(), fused_one_bit2.data(), fused_supplement2.data());
        REQUIRE(fused_one_bit2 == split_one_bit2);
        REQUIRE(fused_supplement2 == split_supplement2);

        REQUIRE(std::accumulate(scalar_code1.begin(), scalar_code1.begin() + dim, uint64_t{0}) ==
                code_sum1);
        REQUIRE(std::accumulate(scalar_code2.begin(), scalar_code2.begin() + dim, uint64_t{0}) ==
                code_sum2);

        const double center = 0.5 * static_cast<double>((1U << base_bits) - 1U);
        double dot = 0.0;
        for (uint64_t d = 0; d < dim; ++d) {
            dot += (static_cast<double>(scalar_code1[d]) - center) *
                   (static_cast<double>(scalar_code2[d]) - center);
        }

        auto read_float = [](const std::vector<uint8_t>& code, uint64_t offset) {
            float value = 0.0F;
            std::memcpy(&value, code.data() + offset, sizeof(value));
            return value;
        };
        const uint64_t norm_code_offset = quantizer.CodeMetaOffset();
        const uint64_t norm_offset = norm_code_offset + quantizer.AlignCodeField(sizeof(float));
        const uint64_t error_offset = norm_offset + quantizer.AlignCodeField(sizeof(float));
        const float norm_code1 = read_float(packed_code1, norm_code_offset);
        const float norm_code2 = read_float(packed_code2, norm_code_offset);
        const float norm1 = read_float(packed_code1, norm_offset);
        const float norm2 = read_float(packed_code2, norm_offset);
        const float code_ip = std::clamp(
            static_cast<float>(dot / (static_cast<double>(norm_code1) * norm_code2)), -1.0F, 1.0F);
        const float expected_distance =
            norm1 * norm1 + norm2 * norm2 - 2.0F * norm1 * norm2 * code_ip;
        const float distance = quantizer.ComputeScalarCodesDistance(
            scalar_code1.data(), code_sum1, scalar_code2.data(), code_sum2);
        REQUIRE(std::abs(distance - expected_distance) <= 1e-5F);
        if (base_bits == 8) {
            if (std::isnan(eight_bit_distance)) {
                eight_bit_distance = distance;
            } else {
                REQUIRE(std::abs(distance - eight_bit_distance) <= 1e-6F);
            }
        }

        const uint64_t scalar_error_offset =
            quantizer.ScalarCodeMetaOffset() + error_offset - quantizer.CodeMetaOffset();
        constexpr float changed_error1 = 0.125F;
        constexpr float changed_error2 = 0.25F;
        std::memcpy(
            scalar_code1.data() + scalar_error_offset, &changed_error1, sizeof(changed_error1));
        std::memcpy(
            scalar_code2.data() + scalar_error_offset, &changed_error2, sizeof(changed_error2));
        const float distance_after_error_change = quantizer.ComputeScalarCodesDistance(
            scalar_code1.data(), code_sum1, scalar_code2.data(), code_sum2);
        REQUIRE(std::abs(distance_after_error_change - distance) <= 1e-6F);
    }
}

TEST_CASE("RaBitQ one-bit split code-code distance", "[ut][RaBitQuantizer]") {
    const uint64_t dim = GENERATE(7, 64, 65);
    constexpr uint64_t count = 4;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto vectors = fixtures::generate_vectors(count, dim);
    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim,
        dim,
        32,
        1,
        false,
        false,
        allocator.get(),
        RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
        RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
        1);
    REQUIRE(quantizer.TrainImpl(vectors.data(), count));

    std::vector<uint8_t> code1(quantizer.GetCodeSize());
    std::vector<uint8_t> code2(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(vectors.data(), code1.data()));
    REQUIRE(quantizer.EncodeOne(vectors.data() + dim, code2.data()));

    double centered_dot = 0.0;
    for (uint64_t d = 0; d < dim; ++d) {
        const double scalar1 = static_cast<double>((code1[d / 8] >> (d % 8)) & 1U);
        const double scalar2 = static_cast<double>((code2[d / 8] >> (d % 8)) & 1U);
        centered_dot += (scalar1 - 0.5) * (scalar2 - 0.5);
    }

    auto read_float = [](const std::vector<uint8_t>& code, uint64_t offset) {
        float value = 0.0F;
        std::memcpy(&value, code.data() + offset, sizeof(value));
        return value;
    };
    const float norm1 = read_float(code1, quantizer.CodeMetaOffset());
    const float norm2 = read_float(code2, quantizer.CodeMetaOffset());
    const float code_ip = std::clamp(
        static_cast<float>(centered_dot / (0.25 * static_cast<double>(dim))), -1.0F, 1.0F);
    const float expected = norm1 * norm1 + norm2 * norm2 - 2.0F * norm1 * norm2 * code_ip;
    const float distance = quantizer.Compute(code1.data(), code2.data());
    REQUIRE(std::abs(distance - expected) <= 1e-5F);

    const uint64_t error_offset =
        quantizer.CodeMetaOffset() + quantizer.AlignCodeField(sizeof(float));
    constexpr float changed_error = 0.375F;
    std::memcpy(code1.data() + error_offset, &changed_error, sizeof(changed_error));
    REQUIRE(std::abs(quantizer.Compute(code1.data(), code2.data()) - distance) <= 1e-6F);
}

TEMPLATE_TEST_CASE_SIG("RaBitQ Split preserves residual lengths and retained PCA coordinates",
                       "[ut][RaBitQuantizer][rabitq_split][split_norms]",
                       ((MetricType metric), metric),
                       MetricType::METRIC_TYPE_L2SQR,
                       MetricType::METRIC_TYPE_IP,
                       MetricType::METRIC_TYPE_COSINE) {
    constexpr uint64_t dim = 64;
    constexpr bool is_l2 = metric == MetricType::METRIC_TYPE_L2SQR;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<metric> quantizer(dim,
                                     is_l2 ? dim : dim / 2,
                                     32,
                                     8,
                                     false,
                                     false,
                                     allocator.get(),
                                     RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                     RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                     3);
    auto check_distance = [&](const float* base, const float* query, float expected, float margin) {
        std::vector<uint8_t> code(quantizer.GetCodeSize());
        std::vector<uint8_t> filter(quantizer.GetOneBitCodeSize());
        std::vector<uint8_t> supplement(quantizer.GetSupplementCodeSize());
        REQUIRE(quantizer.EncodeOne(base, code.data()));
        quantizer.SplitCode(code.data(), filter.data(), supplement.data());
        auto computer = quantizer.FactoryComputer();
        computer->SetQuery(query);
        float distance = 0.0F;
        REQUIRE(quantizer.ComputeDistWithSplitCode(
            *computer, filter.data(), supplement.data(), &distance));
        REQUIRE(std::abs(distance - expected) < margin);
    };

    if constexpr (is_l2) {
        // An untrained index learns its centroid from the first single-row Add.
        std::vector<float> center(dim, 0.0F);
        center[0] = 1.0F;
        REQUIRE(quantizer.TrainImpl(center.data(), 1));
        auto nearby = center;
        nearby[1] = 0.001F;
        check_distance(center.data(), center.data(), 0.0F, 1e-8F);
        check_distance(center.data(), nearby.data(), 1e-6F, 1e-8F);
        check_distance(nearby.data(), center.data(), 1e-6F, 1e-8F);
        check_distance(nearby.data(), nearby.data(), 0.0F, 1e-8F);
    } else {
        // PCA preserves this axis, but the first dim / 2 input coordinates are all zero.
        std::vector<float> training(2 * dim, 0.0F);
        training[dim - 1] = 1.0F;
        training[2 * dim - 1] = -1.0F;
        REQUIRE(quantizer.TrainImpl(training.data(), 2));
        check_distance(training.data(), training.data(), 0.0F, 1e-4F);
        check_distance(training.data(), training.data() + dim, 2.0F, 1e-4F);
    }
}

TEMPLATE_TEST_CASE_SIG("RaBitQ Split excludes discarded PCA energy without MRQ",
                       "[ut][RaBitQuantizer][rabitq_split][split_norms][pca_energy]",
                       ((MetricType metric), metric),
                       MetricType::METRIC_TYPE_IP,
                       MetricType::METRIC_TYPE_COSINE) {
    constexpr uint64_t dim = 64;
    IndexCommonParam common;
    common.dim_ = dim;
    common.metric_ = metric;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto param = std::make_shared<RaBitQuantizerParameter>();
    param->pca_dim_ = dim / 2;
    param->num_bits_per_dim_base_ = 8;
    param->num_bits_per_dim_filter_ = 3;
    param->rabitq_version_ = RaBitQuantizerParameter::RABITQ_VERSION_SPLIT;

    // Only the first 32 axes vary. Shifting the mean changes the centered
    // residuals, but must not change the inner product of the projections.
    const float shift = GENERATE(0.0F, 2.0F);
    const bool reload = GENERATE(false, true);
    CAPTURE(shift, reload);
    std::vector<float> training(dim * dim, 0.0F);
    for (uint64_t i = 0; i < dim; ++i) {
        training[i * dim] = shift;
        training[i * dim + i / 2] += i % 2 == 0 ? 1.0F : -1.0F;
    }
    RaBitQuantizer<metric> trained(param, common);
    REQUIRE(trained.Train(training.data(), dim));
    RaBitQuantizer<metric> restored(param, common);
    if (reload) {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        trained.Serialize(writer);
        IOStreamReader reader(stream);
        restored.DeserializeChecked(reader);
    }
    auto& quantizer = reload ? restored : trained;
    auto check = [&](const float* base, const float* query, float expected) {
        std::vector<uint8_t> code(quantizer.GetCodeSize());
        std::vector<uint8_t> filter(quantizer.GetOneBitCodeSize());
        std::vector<uint8_t> supplement(quantizer.GetSupplementCodeSize());
        REQUIRE(quantizer.EncodeOne(base, code.data()));
        quantizer.SplitCode(code.data(), filter.data(), supplement.data());
        auto computer = quantizer.FactoryComputer();
        computer->SetQuery(query);
        float distance = 0.0F;
        REQUIRE(quantizer.ComputeDistWithSplitCode(
            *computer, filter.data(), supplement.data(), &distance));
        REQUIRE(std::abs(distance - expected) < 1e-4F);
        REQUIRE(std::abs(quantizer.ComputeDist(*computer, code.data()) - expected) < 1e-4F);
        std::vector<uint8_t> scalar(quantizer.GetScalarCodeSize());
        uint64_t sum = 0;
        REQUIRE(quantizer.EncodeOneToScalarCode(base, scalar.data(), sum));
        quantizer.ComputeDistWithScalarCode(*computer, scalar.data(), &distance);
        REQUIRE(std::abs(distance - expected) < 1e-4F);
        std::vector<uint8_t> query_code(quantizer.GetCodeSize());
        REQUIRE(quantizer.EncodeOne(query, query_code.data()));
        REQUIRE(std::abs(quantizer.Compute(code.data(), query_code.data()) - expected) < 1e-4F);
        if constexpr (metric == MetricType::METRIC_TYPE_IP) {
            float filter_ip = 0.0F;
            REQUIRE(quantizer.ComputeDistWithOneBitLowerBoundAndFilterIP(
                *computer, filter.data(), &distance, nullptr, &filter_ip));
            REQUIRE(std::abs(distance - expected) < 1e-4F);
            REQUIRE(quantizer.ComputeDistWithSplitCodeAndFilterIP(
                *computer, filter.data(), supplement.data(), filter_ip, &distance));
            REQUIRE(std::abs(distance - expected) < 1e-4F);
        }
        REQUIRE(quantizer.ComputeDistWithOneBitLowerBound(
            *computer, filter.data(), &distance, nullptr));
        REQUIRE(std::abs(distance - expected) < 1e-4F);
    };

    std::vector<float> a(dim, 0.0F);
    std::vector<float> b(dim, 0.0F);
    a[0] = 1.0F;
    b[0] = 1.0F;
    b.back() = 10.0F;
    check(b.data(), a.data(), 0.0F);
    check(a.data(), b.data(), 0.0F);
    b[0] = -1.0F;
    b[dim - 1] = 4.0F;
    check(b.data(), a.data(), 2.0F);
    check(a.data(), b.data(), 2.0F);
    check(a.data(), a.data(), 0.0F);
}

TEMPLATE_TEST_CASE_SIG("RaBitQ keeps legacy PCA prefix norms on load and append",
                       "[ut][RaBitQuantizer][split_norms][pca_legacy]",
                       ((MetricType metric), metric),
                       MetricType::METRIC_TYPE_IP,
                       MetricType::METRIC_TYPE_COSINE) {
    constexpr uint64_t dim = 64;
    constexpr uint64_t kept = 32;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<metric> quantizer(dim,
                                     kept,
                                     32,
                                     8,
                                     false,
                                     false,
                                     allocator.get(),
                                     RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                     RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                     3);

    // The unversioned model has an identity rotation and keeps the last 32 axes.
    std::vector<float> rotation(kept * kept, 0.0F);
    std::vector<float> projection(kept * dim, 0.0F);
    for (uint64_t i = 0; i < kept; ++i) {
        rotation[i * kept + i] = 1.0F;
        projection[i * dim + kept + i] = 1.0F;
    }
    std::stringstream legacy;
    IOStreamWriter writer(legacy);
    StreamWriter::WriteObj(writer, kept);
    StreamWriter::WriteObj(writer, MetricType::METRIC_TYPE_L2SQR);
    StreamWriter::WriteObj(writer, uint64_t{56});
    StreamWriter::WriteObj(writer, true);
    StreamWriter::WriteVector(writer, std::vector<float>(kept, 0.0F));
    StreamWriter::WriteVector(writer, rotation);
    StreamWriter::WriteVector(writer, projection);
    StreamWriter::WriteVector(writer, std::vector<float>(dim, 0.0F));
    IOStreamReader reader(legacy);
    quantizer.DeserializeChecked(reader);
    std::vector<float> x(dim, 0.0F);
    x[0] = 4.0F;
    x.back() = 1.0F;

    // Frozen 3+5 code for 4e0 + e63. The raw norm is 4 (input
    // prefix), whereas a newly trained model would store 1 (projection).
    std::vector<uint8_t> frozen(56, 0);
    std::memset(frozen.data(), 0xff, 4);
    const float error = 1.0F / std::sqrt(32.0F);
    const float metadata[] = {std::sqrt(8.0F), 1.0F, error, 4.0F, error, error};
    std::memcpy(frozen.data() + 32, metadata, sizeof(metadata));
    constexpr float expected = metric == MetricType::METRIC_TYPE_IP ? -15.0F : 0.0F;
    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(x.data());
    REQUIRE(std::abs(quantizer.ComputeDist(*computer, frozen.data()) - expected) < 1e-4F);
    std::vector<uint8_t> appended(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(x.data(), appended.data()));
    REQUIRE(std::abs(quantizer.ComputeDist(*computer, appended.data()) - expected) < 1e-4F);

    if constexpr (metric == MetricType::METRIC_TYPE_IP) {
        // Unversioned Split IP already stored zero for a zero residual.
        x.back() = 0.0F;
        computer->SetQuery(x.data());
        REQUIRE(quantizer.EncodeOne(x.data(), appended.data()));
        REQUIRE(std::abs(quantizer.ComputeDist(*computer, appended.data()) - expected) < 1e-4F);
        x.back() = 1.0F;
    }

    std::stringstream saved;
    IOStreamWriter output(saved);
    quantizer.Serialize(output);
    REQUIRE(saved.str() == legacy.str());

    // Retraining opts into the versioned convention. The same retained vector
    // must now match even when the discarded prefix changes.
    std::vector<float> training(dim * dim, 0.0F);
    for (uint64_t i = 0; i < dim; ++i) {
        training[i * dim + kept + i / 2] = i % 2 == 0 ? 1.0F : -1.0F;
    }
    REQUIRE(quantizer.ReTrain(training.data(), dim));
    REQUIRE(quantizer.EncodeOne(x.data(), appended.data()));
    x[0] = 0.0F;
    computer->SetQuery(x.data());
    REQUIRE(std::abs(quantizer.ComputeDist(*computer, appended.data())) < 1e-4F);
}

TEST_CASE("RaBitQ rejects unknown PCA norm versions and invalid centroid lengths",
          "[ut][RaBitQuantizer][split_norms][pca_legacy]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<MetricType::METRIC_TYPE_IP> quantizer(
        64, 32, 32, 8, false, false, allocator.get());
    std::stringstream stream;
    IOStreamWriter writer(stream);
    if (GENERATE(false, true)) {
        StreamWriter::WriteObj(writer, std::numeric_limits<uint64_t>::max());
        StreamWriter::WriteObj(writer, uint64_t{99});
    } else {
        StreamWriter::WriteObj(writer, uint64_t{31});
    }
    IOStreamReader reader(stream);
    REQUIRE_THROWS_AS(quantizer.DeserializeImpl(reader), VsagException);
}

TEST_CASE("RaBitQ Split keeps legacy small residuals until retraining",
          "[ut][RaBitQuantizer][split_norms][split_legacy]") {
    constexpr uint64_t dim = 32;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> q(
        dim,
        dim,
        32,
        8,
        false,
        false,
        allocator.get(),
        RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
        RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
        3);
    std::vector<float> center(dim, 0.0F);
    std::vector<float> identity(dim * dim, 0.0F);
    for (uint64_t i = 0; i < dim; ++i) {
        identity[i * dim + i] = 1.0F;
    }

    // No PCA, zero centroid, identity rotation. For 0.001 e0 the
    // legacy 3+5 code stores a unit divisor and the unnormalized corrections.
    std::stringstream legacy;
    IOStreamWriter writer(legacy);
    StreamWriter::WriteObj(writer, dim);
    StreamWriter::WriteObj(writer, MetricType::METRIC_TYPE_L2SQR);
    StreamWriter::WriteObj(writer, uint64_t{52});
    StreamWriter::WriteObj(writer, true);
    StreamWriter::WriteVector(writer, center);
    StreamWriter::WriteVector(writer, identity);
    IOStreamReader reader(legacy);
    q.Deserialize(reader);
    std::vector<uint8_t> frozen(52, 0);
    std::memset(frozen.data(), 0xff, 4);
    const float metadata[] = {
        2.828427076F, 1.0F, 0.000176774425199F, 0.179605305195F, 0.000176776724402F};
    std::memcpy(frozen.data() + 32, metadata, sizeof(metadata));
    auto x = center;
    x[0] = 0.001F;
    auto computer = q.FactoryComputer();
    computer->SetQuery(x.data());
    auto check_self = [&](const uint8_t* code) {
        std::vector<uint8_t> filter(q.GetOneBitCodeSize());
        std::vector<uint8_t> supplement(q.GetSupplementCodeSize());
        q.SplitCode(code, filter.data(), supplement.data());
        float distance = 0.0F;
        REQUIRE(q.ComputeDistWithSplitCode(*computer, filter.data(), supplement.data(), &distance));
        REQUIRE(std::abs(distance) < 1e-3F);
        REQUIRE(std::abs(q.ComputeDist(*computer, code)) < 1e-3F);
        REQUIRE(q.ComputeDistWithOneBitLowerBound(*computer, filter.data(), &distance, nullptr));
        REQUIRE(std::abs(distance) < 1e-3F);
    };
    check_self(frozen.data());
    std::vector<uint8_t> appended(q.GetCodeSize());
    REQUIRE(q.EncodeOne(x.data(), appended.data()));
    check_self(appended.data());
    std::stringstream copy;
    IOStreamWriter output(copy);
    q.Serialize(output);
    REQUIRE(copy.str() == legacy.str());

    // Retraining without PCA must switch to true residual lengths. The new
    // convention must survive a model round trip as well.
    REQUIRE(q.ReTrain(center.data(), 1));
    std::stringstream versioned;
    IOStreamWriter new_writer(versioned);
    q.Serialize(new_writer);
    REQUIRE(versioned.str().size() == legacy.str().size() + 2 * sizeof(uint64_t));
    IOStreamReader new_reader(versioned);
    q.Deserialize(new_reader);
    REQUIRE(q.EncodeOne(center.data(), appended.data()));
    computer->SetQuery(x.data());
    REQUIRE(std::abs(q.ComputeDist(*computer, appended.data()) - 1e-6F) < 3e-8F);
}

TEMPLATE_TEST_CASE_SIG("Standard RaBitQ PCA uses true residual lengths with projected norms",
                       "[ut][RaBitQuantizer][split_norms][standard_pca]",
                       ((MetricType metric), metric),
                       MetricType::METRIC_TYPE_IP,
                       MetricType::METRIC_TYPE_COSINE) {
    // The middle row is the centroid. Its projection before centering is
    // nonzero, so substituting a unit residual can invert the cosine ranking.
    constexpr float eps = 1.0F / 1024.0F;
    const float training[] = {1.0F, -1.0F, 1.0F, eps, 1.0F, 1.0F + 2.0F * eps};
    const float nearby[] = {1.0F, 2.0F * eps};
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<metric> q(2, 1, 32, 1, false, false, allocator.get());
    REQUIRE(q.Train(training, 3));
    const bool reload = GENERATE(false, true);
    CAPTURE(reload);
    if (reload) {
        std::stringstream model;
        IOStreamWriter writer(model);
        q.Serialize(writer);
        IOStreamReader reader(model);
        q.Deserialize(reader);
    }
    auto distance = [&](const float* query, const float* base) {
        std::vector<uint8_t> code(q.GetCodeSize());
        REQUIRE(q.EncodeOne(base, code.data()));
        auto computer = q.FactoryComputer();
        computer->SetQuery(query);
        return q.ComputeDist(*computer, code.data());
    };
    constexpr bool cosine = metric == MetricType::METRIC_TYPE_COSINE;
    for (const float* x : {training + 2, nearby}) {
        const float self = distance(x, x);
        const float opposite = distance(x, training);
        CAPTURE(x[1], self, opposite);
        REQUIRE(self < opposite);
        REQUIRE(std::abs(self - (cosine ? 0.0F : 1.0F - x[1] * x[1])) < 1e-6F);
        REQUIRE(std::abs(opposite - (cosine ? 2.0F : 1.0F + x[1])) < 1e-5F);
        REQUIRE(std::abs(distance(training, x) - opposite) < 1e-5F);
    }

    // Load an unversioned model with the same projection. Its prefix norm
    // and residual divisor are both 1, so the old self distance must stay 1.
    std::stringstream legacy;
    IOStreamWriter writer(legacy);
    StreamWriter::WriteObj(writer, uint64_t{1});
    StreamWriter::WriteObj(writer, MetricType::METRIC_TYPE_L2SQR);
    StreamWriter::WriteObj(writer, q.GetCodeSize());
    StreamWriter::WriteObj(writer, true);
    StreamWriter::WriteVector(writer, std::vector<float>{0.0F});
    StreamWriter::WriteVector(writer, std::vector<float>{1.0F});
    StreamWriter::WriteVector(writer, std::vector<float>{0.0F, 1.0F});
    StreamWriter::WriteVector(writer, std::vector<float>{1.0F, eps});
    IOStreamReader reader(legacy);
    q.Deserialize(reader);
    REQUIRE(std::abs(distance(training + 2, training + 2) - 1.0F) < 1e-6F);
}

TEMPLATE_TEST_CASE_SIG("RaBitQ PCA preserves small distances far from the training mean",
                       "[ut][RaBitQuantizer][split_norms][pca_shift]",
                       ((MetricType metric), metric),
                       MetricType::METRIC_TYPE_IP,
                       MetricType::METRIC_TYPE_COSINE) {
    const bool split = GENERATE(false, true);
    const bool use_mrq = GENERATE(false, true);
    // MRQ uses the full input norm. Drop the constant offset in that variant
    // so both modes have the same reference distances.
    const float offset = use_mrq ? 0.0F : 1.0F;
    CAPTURE(split, use_mrq);
    const auto version = split ? RaBitQuantizerParameter::RABITQ_VERSION_SPLIT
                               : RaBitQuantizerParameter::DEFAULT_RABITQ_VERSION;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const bool multi_bit = split and metric == MetricType::METRIC_TYPE_IP and GENERATE(false, true);
    RaBitQuantizer<metric> q(2,
                             1,
                             32,
                             multi_bit ? 8 : 1,
                             false,
                             use_mrq,
                             allocator.get(),
                             version,
                             RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                             multi_bit ? 3 : 1);
    const float training[] = {offset, 0.0F, offset, 2048.0F};
    REQUIRE(q.Train(training, 2));

    // The one-dimensional residuals have identical direction and lengths near
    // 1024. Their squared distance is exactly (36/64)^2, not 0.25.
    const float a[] = {offset, 1.0F / 64.0F};
    const float b[] = {offset, -35.0F / 64.0F};
    auto check = [&](const float* query, const float* base, float expected) {
        std::vector<uint8_t> code(q.GetCodeSize());
        REQUIRE(q.EncodeOne(base, code.data()));
        auto computer = q.FactoryComputer();
        computer->SetQuery(query);
        const float full = q.ComputeDist(*computer, code.data());
        CAPTURE(query[1], base[1], expected, full);
        REQUIRE(std::abs(full - expected) < 1e-5F);
        if (split) {
            std::vector<uint8_t> filter(q.GetOneBitCodeSize());
            std::vector<uint8_t> supplement(q.GetSupplementCodeSize());
            q.SplitCode(code.data(), filter.data(), supplement.data());
            float d = 0.0F;
            float bound = 0.0F;
            REQUIRE(q.ComputeDistWithOneBitLowerBound(*computer, filter.data(), &d, &bound));
            REQUIRE(std::abs(d - expected) < 1e-5F);
            REQUIRE(bound <= d);
            if (multi_bit) {
                REQUIRE(q.ComputeDistWithSplitCodeAndFilterDist(
                    *computer, filter.data(), supplement.data(), d, &d));
                REQUIRE(std::abs(d - expected) < 1e-5F);
            }
            REQUIRE(q.ComputeDistWithSplitCode(*computer, filter.data(), supplement.data(), &d));
            REQUIRE(std::abs(d - expected) < 1e-5F);
        }
    };
    constexpr bool cosine = metric == MetricType::METRIC_TYPE_COSINE;
    constexpr float opposite = cosine ? 2.0F : 1.0F + 35.0F / 4096.0F;
    check(a, a, cosine ? 0.0F : 1.0F - 1.0F / 4096.0F);
    check(a, b, opposite);
    check(b, a, opposite);
    check(a, training, 1.0F);  // Zero projected norm.
    check(training, a, 1.0F);
    if (multi_bit) {
        const float far[] = {offset, -58.0F / 64.0F};
        check(a, far, 1.0F + 58.0F / 4096.0F);
    }
}

TEST_CASE("RaBitQ Split PCA preserves identical code directions far from the mean",
          "[ut][RaBitQuantizer][split_norms][pca_shift]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<MetricType::METRIC_TYPE_COSINE> q(
        7, 6, 32, 1, false, false, allocator.get(), RaBitQuantizerParameter::RABITQ_VERSION_SPLIT);
    float training[14]{};
    training[7] = 2048.0F;
    REQUIRE(q.Train(training, 2));
    const float point[7] = {1.0F / 64.0F};
    std::vector<uint8_t> code(q.GetCodeSize());
    REQUIRE(q.EncodeOne(point, code.data()));
    REQUIRE(std::abs(q.Compute(code.data(), code.data())) < 1e-5F);

    // The same code size and retained dimension do not imply the same input dimension.
    std::stringstream model;
    IOStreamWriter writer(model);
    q.Serialize(writer);
    IOStreamReader reader(model);
    RaBitQuantizer<MetricType::METRIC_TYPE_COSINE> wrong_dim(
        8, 6, 32, 1, false, false, allocator.get(), RaBitQuantizerParameter::RABITQ_VERSION_SPLIT);
    REQUIRE_THROWS_AS(wrong_dim.DeserializeChecked(reader), VsagException);
}

TEST_CASE("Standard RaBitQ L2 keeps its unit divisor at the centroid",
          "[ut][RaBitQuantizer][split_norms]") {
    constexpr uint64_t dim = 64;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim, dim, 32, 8, false, false, allocator.get());
    std::vector<float> center(dim, 0.0F);
    REQUIRE(quantizer.TrainImpl(center.data(), 1));
    std::vector<uint8_t> code(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(center.data(), code.data()));
    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(center.data());
    // Both zero residuals keep the legacy divisor in the standard format.
    REQUIRE(std::abs(quantizer.ComputeDist(*computer, code.data()) - 2.0F) <= 1e-5F);
}

TEST_CASE("RaBitQ Split Code Storage", "[ut][RaBitQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const uint64_t dim = GENERATE(64, 960);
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
        float filter_inner_product = 0.0F;
        REQUIRE(quantizer.ComputeDistWithOneBitLowerBoundAndFilterIP(
            *computer, one_bit_code.data(), &one_bit_dist, &lower_bound, &filter_inner_product));
        REQUIRE(std::isfinite(one_bit_dist));
        REQUIRE(std::isfinite(lower_bound));
        REQUIRE(lower_bound <= one_bit_dist + 1e-5F);
        if (filter_bits == 1) {
            REQUIRE(IsNaNBitPattern(filter_inner_product));
        } else {
            REQUIRE(std::isfinite(filter_inner_product));
        }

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
        }

        if (quantizer.ReorderBits() > 0 and
            (filter_bits == 1 or filter_bits == 2 or filter_bits == 3)) {
            float hinted_split_dist = 0.0F;
            float direct_ip_split_dist = 0.0F;
            if (filter_bits == 1) {
                REQUIRE_FALSE(
                    quantizer.ComputeDistWithSplitCodeAndFilterDist(*computer,
                                                                    one_bit_code.data(),
                                                                    supplement_code.data(),
                                                                    one_bit_dist,
                                                                    &hinted_split_dist));
                REQUIRE_FALSE(quantizer.ComputeDistWithSplitCodeAndFilterIP(*computer,
                                                                            one_bit_code.data(),
                                                                            supplement_code.data(),
                                                                            0.0F,
                                                                            &direct_ip_split_dist));
            } else {
                REQUIRE(quantizer.ComputeDistWithSplitCodeAndFilterDist(*computer,
                                                                        one_bit_code.data(),
                                                                        supplement_code.data(),
                                                                        one_bit_dist,
                                                                        &hinted_split_dist));
                REQUIRE(quantizer.ComputeDistWithSplitCodeAndFilterIP(*computer,
                                                                      one_bit_code.data(),
                                                                      supplement_code.data(),
                                                                      filter_inner_product,
                                                                      &direct_ip_split_dist));
                REQUIRE(std::abs(hinted_split_dist - direct_ip_split_dist) <= 1e-5F);
                REQUIRE(std::abs(split_dist - direct_ip_split_dist) <= 1e-5F);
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

template <MetricType metric>
void
TestScalarUnpackRoundTrip() {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    for (const uint64_t dim : {1, 7, 8, 9, 63, 64, 65, 768, 1024}) {
        for (uint32_t bits = 1; bits <= 8; ++bits) {
            for (uint32_t filter = 1; filter <= bits; ++filter) {
                CAPTURE(dim, bits, filter);
                RaBitQuantizer<metric> quantizer(dim,
                                                 0,
                                                 32,
                                                 bits,
                                                 false,
                                                 false,
                                                 allocator.get(),
                                                 RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                                 RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                                 filter);
                std::vector<uint8_t> expected(quantizer.GetScalarCodeSize(), 0);
                uint64_t expected_sum = 0;
                for (uint64_t d = 0; d < dim; ++d) {
                    expected[d] = static_cast<uint8_t>((37 * d + 19 * filter) & ((1U << bits) - 1));
                    expected_sum += expected[d];
                }
                for (uint64_t i = quantizer.ScalarCodeMetaOffset(); i < expected.size(); ++i) {
                    expected[i] = static_cast<uint8_t>(29 * i + 11 * filter);
                }
                std::vector<uint8_t> packed(quantizer.GetCodeSize());
                std::vector<uint8_t> actual(expected.size() + 2, 0xA5);
                quantizer.PackScalarCode(expected.data(), packed.data());
                REQUIRE(quantizer.UnpackScalarCode(packed.data(), actual.data() + 1) ==
                        expected_sum);
                REQUIRE(std::equal(expected.begin(), expected.end(), actual.begin() + 1));
                REQUIRE(actual.front() == 0xA5);
                REQUIRE(actual.back() == 0xA5);
            }
        }
    }
}

TEST_CASE("RaBitQ scalar unpack preserves tails and metadata",
          "[ut][RaBitQuantizer][scalar_unpack]") {
    TestScalarUnpackRoundTrip<MetricType::METRIC_TYPE_L2SQR>();
    TestScalarUnpackRoundTrip<MetricType::METRIC_TYPE_IP>();
    TestScalarUnpackRoundTrip<MetricType::METRIC_TYPE_COSINE>();
}

TEST_CASE("RaBitQ scalar unpack handles every plane byte", "[ut][RaBitQuantizer][scalar_unpack]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<MetricType::METRIC_TYPE_IP> quantizer(
        8,
        0,
        32,
        8,
        false,
        false,
        allocator.get(),
        RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
        RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
        3);
    for (uint32_t bit = 0; bit < 8; ++bit) {
        for (uint32_t pattern = 0; pattern < 256; ++pattern) {
            CAPTURE(bit, pattern);
            std::vector<uint8_t> expected(quantizer.GetScalarCodeSize(), 0);
            uint64_t expected_sum = 0;
            for (uint64_t lane = 0; lane < 8; ++lane) {
                expected[lane] = static_cast<uint8_t>(((pattern >> lane) & 1U) << bit);
                expected_sum += expected[lane];
            }
            std::vector<uint8_t> packed(quantizer.GetCodeSize());
            std::vector<uint8_t> actual(expected.size(), 0xFF);
            quantizer.PackScalarCode(expected.data(), packed.data());
            REQUIRE(quantizer.UnpackScalarCode(packed.data(), actual.data()) == expected_sum);
            REQUIRE(actual == expected);
        }
    }
}

TEST_CASE("RaBitQ compact split code round trip", "[ut][RaBitQuantizer]") {
    const std::vector<uint64_t> dims = {1, 7, 8, 63, 64, 65, 960};
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    for (const uint64_t dim : dims) {
        for (const uint32_t filter_bits : {1U, 2U, 3U}) {
            RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
                dim,
                dim,
                32,
                8,
                false,
                false,
                allocator.get(),
                RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                filter_bits);
            REQUIRE(quantizer.ReorderBits() == 8U - filter_bits);

            std::vector<uint8_t> scalar_code(quantizer.GetScalarCodeSize(), 0);
            for (uint64_t d = 0; d < dim; ++d) {
                scalar_code[d] = static_cast<uint8_t>(37U * d + 19U * filter_bits);
            }
            for (uint64_t offset = quantizer.ScalarCodeMetaOffset(); offset < scalar_code.size();
                 ++offset) {
                scalar_code[offset] = static_cast<uint8_t>(29U * offset + 11U * filter_bits);
            }

            std::vector<uint8_t> full_code(quantizer.GetCodeSize());
            std::vector<uint8_t> merged_code(quantizer.GetCodeSize());
            std::vector<uint8_t> split_filter(quantizer.GetOneBitCodeSize());
            std::vector<uint8_t> split_supplement(quantizer.GetSupplementCodeSize());
            std::vector<uint8_t> fused_filter(quantizer.GetOneBitCodeSize());
            std::vector<uint8_t> fused_supplement(quantizer.GetSupplementCodeSize());

            quantizer.PackScalarCode(scalar_code.data(), full_code.data());
            quantizer.SplitCode(full_code.data(), split_filter.data(), split_supplement.data());
            quantizer.PackScalarCodeToSplitCode(
                scalar_code.data(), fused_filter.data(), fused_supplement.data());
            REQUIRE(fused_filter == split_filter);
            REQUIRE(fused_supplement == split_supplement);

            quantizer.MergeSplitCode(
                split_filter.data(), split_supplement.data(), merged_code.data());
            REQUIRE(merged_code == full_code);

            const uint64_t metadata_size = quantizer.GetCodeSize() - quantizer.CodeMetaOffset();
            REQUIRE(std::memcmp(split_supplement.data() + quantizer.SupplementMetaOffset(),
                                scalar_code.data() + quantizer.ScalarCodeMetaOffset(),
                                metadata_size) == 0);
        }
    }
}

TEST_CASE("RaBitQ FastScan32 Layout and Tail", "[ut][RaBitQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 70;
    constexpr uint64_t count = 39;
    constexpr uint64_t base_bits = 8;
    auto vecs = fixtures::generate_vectors(count, dim);

    for (const uint32_t filter_bits : {1U, 2U, 3U}) {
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
        REQUIRE(quantizer.SupportFastScan32());
        quantizer.TrainImpl(vecs.data(), count);

        const uint64_t one_bit_size = quantizer.GetOneBitCodeSize();
        std::vector<uint8_t> one_bit_codes(one_bit_size * 32);
        std::vector<uint8_t> full_code(quantizer.GetCodeSize());
        std::vector<uint8_t> supplement_code(quantizer.GetSupplementCodeSize());
        std::vector<uint8_t> block(quantizer.GetFastScan32BlockSize());

        for (uint64_t begin = 0; begin < count; begin += 32) {
            const uint64_t valid_size = std::min<uint64_t>(32, count - begin);
            std::fill(one_bit_codes.begin(), one_bit_codes.end(), 0);
            for (uint64_t i = 0; i < valid_size; ++i) {
                quantizer.EncodeOne(vecs.data() + (begin + i) * dim, full_code.data());
                quantizer.SplitCode(full_code.data(),
                                    one_bit_codes.data() + i * one_bit_size,
                                    supplement_code.data());
            }

            quantizer.PackageFastScan32(one_bit_codes.data(), valid_size, block.data());
            std::vector<uint8_t> incrementally_packed(block.size(), 0);
            std::vector<uint8_t> unpacked(one_bit_size);
            for (uint64_t i = 0; i < valid_size; ++i) {
                quantizer.SetFastScan32Code(
                    one_bit_codes.data() + i * one_bit_size, i, incrementally_packed.data());
                quantizer.UnpackFastScan32Code(block.data(), i, unpacked.data());
                REQUIRE(std::equal(
                    unpacked.begin(), unpacked.end(), one_bit_codes.begin() + i * one_bit_size));
            }
            REQUIRE(incrementally_packed == block);
        }
    }
}

TEST_CASE("RaBitQ FastScan32 HighAcc Query LUT Stochastic Rounding", "[ut][RaBitQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 4;
    constexpr uint64_t count = 8;
    constexpr uint64_t repetitions = 65536;
    auto vecs = fixtures::generate_vectors(count, dim);
    RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
        dim,
        dim,
        32,
        8,
        false,
        false,
        allocator.get(),
        RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
        RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
        1);
    REQUIRE(quantizer.TrainImpl(vecs.data(), count));

    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(vecs.data() + (count - 1) * dim);
    const auto* query = reinterpret_cast<const float*>(computer->buf_);
    std::array<double, 16> quantized_sums{};
    const uint64_t low_lookup_size = quantizer.GetFastScan32LookupSize();
    REQUIRE(quantizer.GetFastScan32HighAccLookupSize() == low_lookup_size * 2);
    std::vector<uint8_t> lookup(quantizer.GetFastScan32HighAccLookupSize());
    std::array<float, 3> deltas{};
    std::array<float, 3> sum_vls{};
    float query_sum = 0.0F;
    std::vector<uint8_t> first_lookup;
    bool observed_different_lookup = false;
    for (uint64_t repetition = 0; repetition < repetitions; ++repetition) {
        quantizer.PrepareFastScan32HighAccQuery(
            *computer, lookup.data(), deltas.data(), sum_vls.data(), query_sum);
        if (repetition == 0) {
            first_lookup = lookup;
        } else {
            observed_different_lookup |= lookup != first_lookup;
        }
        for (uint64_t mask = 0; mask < quantized_sums.size(); ++mask) {
            const uint16_t quantized = static_cast<uint16_t>(lookup[mask]) |
                                       static_cast<uint16_t>(lookup[low_lookup_size + mask]) << 8U;
            quantized_sums[mask] += quantized;
        }
    }

    REQUIRE(observed_different_lookup);
    REQUIRE(deltas[0] > 0.0F);
    const uint64_t group_count = low_lookup_size / 16;
    const float lower = sum_vls[0] / static_cast<float>(group_count);
    uint64_t fractional_values = 0;
    for (uint64_t mask = 0; mask < quantized_sums.size(); ++mask) {
        float subset_sum = 0.0F;
        for (uint64_t bit = 0; bit < dim; ++bit) {
            if ((mask & (1ULL << bit)) != 0) {
                subset_sum += query[bit];
            }
        }
        const float expected = (subset_sum - lower) / deltas[0];
        const double mean = quantized_sums[mask] / static_cast<double>(repetitions);
        REQUIRE(std::abs(mean - static_cast<double>(expected)) < 0.02);
        const float fraction = expected - std::floor(expected);
        fractional_values += fraction > 0.05F and fraction < 0.95F;
    }
    REQUIRE(fractional_values > 0);
}

TEST_CASE("RaBitQ FastScan32 HighAcc Residual Precision", "[ut][RaBitQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 70;
    constexpr uint64_t count = 40;
    constexpr uint64_t valid_size = 32;
    constexpr uint64_t repetitions = 32;
    auto vecs = fixtures::generate_vectors(count, dim);

    for (const uint32_t filter_bits : {1U, 2U, 3U}) {
        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
            dim,
            dim,
            32,
            8,
            false,
            false,
            allocator.get(),
            RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
            RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
            filter_bits);
        REQUIRE(quantizer.TrainImpl(vecs.data(), count));

        auto computer = quantizer.FactoryComputer();
        const float* query = vecs.data() + (count - 1) * dim;
        computer->SetQuery(query);
        std::vector<float> transformed_query(dim);
        quantizer.TransformResidualQuery(query, transformed_query.data());
        const float query_bucket_norm_sqr =
            quantizer.ComputeTransformedResidualQueryNormSqr(transformed_query.data());

        const uint64_t one_bit_size = quantizer.GetOneBitCodeSize();
        std::vector<uint8_t> one_bit_codes(one_bit_size * valid_size);
        std::vector<uint8_t> full_code(quantizer.GetCodeSize());
        std::vector<uint8_t> supplement_code(quantizer.GetSupplementCodeSize());
        std::array<float, valid_size> reference_dists{};
        for (uint64_t i = 0; i < valid_size; ++i) {
            REQUIRE(quantizer.EncodeOne(vecs.data() + i * dim, full_code.data()));
            quantizer.SplitCode(
                full_code.data(), one_bit_codes.data() + i * one_bit_size, supplement_code.data());
            REQUIRE(
                quantizer.ComputeDistWithOneBitLowerBound(*computer,
                                                          one_bit_codes.data() + i * one_bit_size,
                                                          reference_dists.data() + i,
                                                          nullptr));
        }

        std::vector<float> zero_centroid(dim, 0.0F);
        std::vector<uint8_t> block(quantizer.GetFastScan32BlockSize());
        quantizer.PackageFastScan32Residual(
            one_bit_codes.data(), zero_centroid.data(), valid_size, block.data());
        std::vector<uint8_t> plain_block(quantizer.GetFastScan32BlockSize());
        quantizer.PackageFastScan32(one_bit_codes.data(), valid_size, plain_block.data());

        std::vector<uint8_t> highacc_lookup(quantizer.GetFastScan32HighAccLookupSize());
        std::array<float, 3> highacc_deltas{};
        std::array<float, 3> highacc_sum_vls{};
        std::array<float, valid_size> highacc_dists{};
        std::array<float, valid_size> plain_highacc_dists{};
        std::array<uint32_t, 1> highacc_masks{};
        std::array<uint32_t, 1> plain_highacc_masks{};
        double highacc_error = 0.0;
        double plain_highacc_error = 0.0;
        for (uint64_t repetition = 0; repetition < repetitions; ++repetition) {
            float highacc_query_sum = 0.0F;
            quantizer.PrepareFastScan32HighAccQuery(*computer,
                                                    highacc_lookup.data(),
                                                    highacc_deltas.data(),
                                                    highacc_sum_vls.data(),
                                                    highacc_query_sum);
            quantizer.ComputeDistsWithFastScan32SharedResidualHighAccBatch(*computer,
                                                                           block.data(),
                                                                           valid_size,
                                                                           highacc_lookup.data(),
                                                                           highacc_deltas.data(),
                                                                           highacc_sum_vls.data(),
                                                                           highacc_query_sum,
                                                                           query_bucket_norm_sqr,
                                                                           highacc_dists.data(),
                                                                           highacc_masks.data());
            quantizer.ComputeDistsWithFastScan32HighAccBatch(*computer,
                                                             plain_block.data(),
                                                             valid_size,
                                                             highacc_lookup.data(),
                                                             highacc_deltas.data(),
                                                             highacc_sum_vls.data(),
                                                             highacc_query_sum,
                                                             plain_highacc_dists.data(),
                                                             plain_highacc_masks.data());
            REQUIRE(highacc_masks[0] == std::numeric_limits<uint32_t>::max());
            REQUIRE(plain_highacc_masks[0] == std::numeric_limits<uint32_t>::max());
            for (uint64_t i = 0; i < valid_size; ++i) {
                highacc_error += std::abs(highacc_dists[i] - reference_dists[i]);
                plain_highacc_error += std::abs(plain_highacc_dists[i] - reference_dists[i]);
                REQUIRE(std::abs(plain_highacc_dists[i] - highacc_dists[i]) <= 1e-4F);
            }
        }
        INFO("filter_bits=" << filter_bits << ", highacc_error=" << highacc_error
                            << ", plain_highacc_error=" << plain_highacc_error);
        REQUIRE(std::isfinite(highacc_error));
        REQUIRE(std::isfinite(plain_highacc_error));
    }
}

TEST_CASE("RaBitQ residual original-query full factors match q-c",
          "[ut][RaBitQuantizer][rabitq_split][residual]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 70;
    constexpr uint64_t count = 40;
    auto vecs = fixtures::generate_vectors(count, dim);

    for (const uint32_t filter_bits : {1U, 2U, 3U}) {
        INFO("filter_bits=" << filter_bits);
        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
            dim,
            dim,
            32,
            8,
            false,
            false,
            allocator.get(),
            RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
            RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
            filter_bits);
        REQUIRE(quantizer.TrainImpl(vecs.data(), count));

        const float* query = vecs.data() + (count - 1) * dim;
        const float* centroid = vecs.data() + (count - 2) * dim;
        const float* base = vecs.data() + (count - 3) * dim;
        std::vector<float> residual_base(dim);
        for (uint64_t d = 0; d < dim; ++d) {
            residual_base[d] = base[d] - centroid[d];
        }

        auto original_computer = quantizer.FactoryComputer();
        original_computer->SetQuery(query);
        const uint64_t transform_size = quantizer.GetResidualQueryTransformSize();
        std::vector<float> query_transform(transform_size);
        std::vector<float> centroid_transform(transform_size);
        std::vector<float> zero_transform(transform_size);
        std::vector<float> transformed_centroid(transform_size);
        std::vector<float> residual_query(transform_size);
        std::vector<float> zero(dim, 0.0F);
        quantizer.TransformResidualQuery(query, query_transform.data());
        quantizer.TransformResidualQuery(centroid, centroid_transform.data());
        quantizer.TransformResidualQuery(zero.data(), zero_transform.data());
        for (uint64_t d = 0; d < transform_size; ++d) {
            transformed_centroid[d] = centroid_transform[d] - zero_transform[d];
            residual_query[d] = query_transform[d] - transformed_centroid[d];
        }
        auto residual_computer = quantizer.FactoryComputer();
        quantizer.ProcessTransformedResidualQuery(residual_query.data(), *residual_computer);
        const float query_bucket_norm_sqr =
            quantizer.ComputeTransformedResidualQueryNormSqr(residual_query.data());

        std::vector<uint8_t> full_code(quantizer.GetCodeSize());
        std::vector<uint8_t> filter_code(quantizer.GetOneBitCodeSize());
        std::vector<uint8_t> supplement_code(quantizer.GetSupplementCodeSize());
        REQUIRE(quantizer.EncodeOne(residual_base.data(), full_code.data()));
        quantizer.SplitCode(full_code.data(), filter_code.data(), supplement_code.data());

        float original_filter_inner_product = 0.0F;
        float filter_dist = 0.0F;
        REQUIRE(quantizer.ComputeDistWithOneBitLowerBound(*original_computer,
                                                          filter_code.data(),
                                                          &filter_dist,
                                                          nullptr,
                                                          std::numeric_limits<float>::quiet_NaN(),
                                                          &original_filter_inner_product));

        auto require_equivalent = [&](const std::vector<uint8_t>& supplement) {
            float full_add = 0.0F;
            REQUIRE(quantizer.ComputeResidualFullFactor(
                filter_code.data(), supplement.data(), transformed_centroid.data(), &full_add));
            float actual = 0.0F;
            REQUIRE(quantizer.ComputeDistWithSplitCodeAndOriginalQueryFilterInnerProduct(
                *original_computer,
                supplement.data(),
                original_filter_inner_product,
                full_add,
                query_bucket_norm_sqr,
                &actual));
            float expected = 0.0F;
            REQUIRE(quantizer.ComputeDistWithSplitCode(
                *residual_computer, filter_code.data(), supplement.data(), &expected));
            REQUIRE(std::abs(actual - expected) <=
                    1e-3F * std::max({1.0F, std::abs(actual), std::abs(expected)}));
        };
        require_equivalent(supplement_code);

        for (const float tiny_error : {1e-6F, -1e-6F, 0.0F, -0.0F}) {
            auto tiny_supplement = supplement_code;
            std::memcpy(tiny_supplement.data() + quantizer.SupplementErrorOffset(),
                        &tiny_error,
                        sizeof(tiny_error));
            require_equivalent(tiny_supplement);
        }

        std::vector<uint8_t> filter_codes(quantizer.GetOneBitCodeSize() * 32, 0);
        std::memcpy(filter_codes.data(), filter_code.data(), filter_code.size());
        std::vector<uint8_t> block(quantizer.GetFastScan32BlockSize());
        quantizer.PackageFastScan32Residual(
            filter_codes.data(), transformed_centroid.data(), 1, block.data());
        std::vector<uint8_t> lookup(quantizer.GetFastScan32HighAccLookupSize());
        std::array<float, 3> deltas{};
        std::array<float, 3> sum_vls{};
        float query_sum = 0.0F;
        quantizer.PrepareFastScan32HighAccQuery(
            *original_computer, lookup.data(), deltas.data(), sum_vls.data(), query_sum);
        std::array<float, 32> scan_dists{};
        std::array<float, 32> shared_filter_inner_products{};
        uint32_t computed_mask = 0;
        quantizer.ComputeDistsWithFastScan32SharedResidualHighAccBatch(
            *original_computer,
            block.data(),
            1,
            lookup.data(),
            deltas.data(),
            sum_vls.data(),
            query_sum,
            query_bucket_norm_sqr,
            scan_dists.data(),
            &computed_mask,
            shared_filter_inner_products.data());
        REQUIRE(computed_mask == 1U);
        float recovered_filter_inner_product = 0.0F;
        REQUIRE(quantizer.RecoverFastScan32OriginalQueryFilterInnerProduct(
            *original_computer,
            block.data(),
            0,
            shared_filter_inner_products[0],
            &recovered_filter_inner_product));
        REQUIRE(std::abs(recovered_filter_inner_product - original_filter_inner_product) < 0.02F);

        if (filter_bits == 1) {
            for (uint64_t lane = 0; lane < 32; ++lane) {
                std::memcpy(filter_codes.data() + lane * filter_code.size(),
                            filter_code.data(),
                            filter_code.size());
            }
            const uint64_t block_size = quantizer.GetFastScan32BlockSize();
            std::vector<uint8_t> residual_blocks(block_size * 2);
            std::vector<uint8_t> plain_blocks(block_size * 2);
            quantizer.PackageFastScan32Residual(
                filter_codes.data(), zero.data(), 32, residual_blocks.data());
            quantizer.PackageFastScan32Residual(
                filter_codes.data(), zero.data(), 1, residual_blocks.data() + block_size);
            quantizer.PackageFastScan32(filter_codes.data(), 32, plain_blocks.data());
            quantizer.PackageFastScan32(filter_codes.data(), 1, plain_blocks.data() + block_size);
            constexpr uint64_t total_size = 33;
            std::array<float, total_size> fused_dists{};
            std::array<float, total_size> composed_dists{};
            std::array<float, total_size> fused_inner_products{};
            std::array<uint32_t, 2> fused_masks{};
            std::array<uint32_t, 2> composed_masks{};
            const float original_query_norm_sqr =
                quantizer.ComputeTransformedResidualQueryNormSqr(query_transform.data());
            quantizer.ComputeDistsWithFastScan32SharedResidualHighAccBatch(
                *original_computer,
                residual_blocks.data(),
                total_size,
                lookup.data(),
                deltas.data(),
                sum_vls.data(),
                query_sum,
                original_query_norm_sqr,
                fused_dists.data(),
                fused_masks.data(),
                fused_inner_products.data());
            quantizer.ComputeDistsWithFastScan32HighAccBatch(*original_computer,
                                                             plain_blocks.data(),
                                                             total_size,
                                                             lookup.data(),
                                                             deltas.data(),
                                                             sum_vls.data(),
                                                             query_sum,
                                                             composed_dists.data(),
                                                             composed_masks.data());
            REQUIRE(fused_masks == composed_masks);
            REQUIRE(fused_masks[0] == std::numeric_limits<uint32_t>::max());
            REQUIRE(fused_masks[1] == 1U);
            for (uint64_t lane = 0; lane < total_size; ++lane) {
                REQUIRE(std::abs(fused_dists[lane] - composed_dists[lane]) <= 1e-4F);
            }
        }
    }
}

TEST_CASE("RaBitQ Split Layout Cache Round Trip", "[ut][RaBitQuantizer][split_layout]") {
    SECTION("L2") {
        TestRaBitQSplitLayoutCacheRoundTrip<MetricType::METRIC_TYPE_L2SQR>(64, false);
    }
    SECTION("IP") {
        TestRaBitQSplitLayoutCacheRoundTrip<MetricType::METRIC_TYPE_IP>(64, false);
    }
    SECTION("L2 with MRQ") {
        TestRaBitQSplitLayoutCacheRoundTrip<MetricType::METRIC_TYPE_L2SQR>(32, true);
    }
}

TEST_CASE("RaBitQ Split IP Batch4 and Reorder Hint", "[ut][RaBitQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const uint64_t dim = GENERATE(64, 960);
    constexpr uint64_t count = 32;
    constexpr uint64_t base_bits = 8;
    const uint64_t filter_bits = GENERATE(1, 3);
    auto vecs = fixtures::generate_vectors(count, dim);

    RaBitQuantizer<MetricType::METRIC_TYPE_IP> quantizer(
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
    quantizer.TrainImpl(vecs.data(), count);

    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(vecs.data() + 8 * dim);

    std::vector<uint8_t> full_code(quantizer.GetCodeSize());
    std::vector<uint8_t> supplement_code(quantizer.GetSupplementCodeSize());
    std::vector<std::vector<uint8_t>> one_bit_codes(
        4, std::vector<uint8_t>(quantizer.GetOneBitCodeSize()));
    float single_dists[4] = {};
    float single_lower_bounds[4] = {};
    float filter_inner_products[4] = {};

    for (uint64_t i = 0; i < 4; ++i) {
        REQUIRE(quantizer.EncodeOne(vecs.data() + i * dim, full_code.data()));
        quantizer.SplitCode(full_code.data(), one_bit_codes[i].data(), supplement_code.data());

        REQUIRE(quantizer.ComputeDistWithOneBitLowerBound(*computer,
                                                          one_bit_codes[i].data(),
                                                          single_dists + i,
                                                          single_lower_bounds + i,
                                                          std::numeric_limits<float>::quiet_NaN(),
                                                          filter_inner_products + i));
        float filter_inner_product = 0.0F;
        REQUIRE(quantizer.ComputeDistWithOneBitLowerBoundAndFilterIP(*computer,
                                                                     one_bit_codes[i].data(),
                                                                     single_dists + i,
                                                                     single_lower_bounds + i,
                                                                     &filter_inner_product));
        float split_dist = 0.0F;
        REQUIRE(quantizer.ComputeDistWithSplitCode(
            *computer, one_bit_codes[i].data(), supplement_code.data(), &split_dist));
        float hinted_split_dist = 0.0F;
        float inner_product_split_dist = 0.0F;
        REQUIRE(quantizer.ComputeDistWithSplitCodeAndFilterInnerProduct(*computer,
                                                                        supplement_code.data(),
                                                                        filter_inner_products[i],
                                                                        &inner_product_split_dist));
        REQUIRE(std::abs(split_dist - inner_product_split_dist) <= 1e-5F);

        float direct_ip_split_dist = 0.0F;
        if (filter_bits == 1) {
            REQUIRE(IsNaNBitPattern(filter_inner_product));
            REQUIRE_FALSE(quantizer.ComputeDistWithSplitCodeAndFilterDist(*computer,
                                                                          one_bit_codes[i].data(),
                                                                          supplement_code.data(),
                                                                          single_dists[i],
                                                                          &hinted_split_dist));
            REQUIRE_FALSE(quantizer.ComputeDistWithSplitCodeAndFilterIP(*computer,
                                                                        one_bit_codes[i].data(),
                                                                        supplement_code.data(),
                                                                        0.0F,
                                                                        &direct_ip_split_dist));
        } else {
            REQUIRE(std::isfinite(filter_inner_product));
            REQUIRE(quantizer.ComputeDistWithSplitCodeAndFilterDist(*computer,
                                                                    one_bit_codes[i].data(),
                                                                    supplement_code.data(),
                                                                    single_dists[i],
                                                                    &hinted_split_dist));
            REQUIRE(quantizer.ComputeDistWithSplitCodeAndFilterIP(*computer,
                                                                  one_bit_codes[i].data(),
                                                                  supplement_code.data(),
                                                                  filter_inner_product,
                                                                  &direct_ip_split_dist));
            REQUIRE(std::abs(hinted_split_dist - direct_ip_split_dist) <= 1e-5F);
            REQUIRE(std::abs(split_dist - direct_ip_split_dist) <= 1e-5F);
        }
    }

    float batch_dists[4] = {};
    float batch_lower_bounds[4] = {};
    bool computed[4] = {};
    quantizer.ComputeDistsWithOneBitLowerBoundBatch4(*computer,
                                                     one_bit_codes[0].data(),
                                                     one_bit_codes[1].data(),
                                                     one_bit_codes[2].data(),
                                                     one_bit_codes[3].data(),
                                                     batch_dists[0],
                                                     batch_dists[1],
                                                     batch_dists[2],
                                                     batch_dists[3],
                                                     batch_lower_bounds,
                                                     batch_lower_bounds + 1,
                                                     batch_lower_bounds + 2,
                                                     batch_lower_bounds + 3,
                                                     computed[0],
                                                     computed[1],
                                                     computed[2],
                                                     computed[3]);
    for (uint64_t i = 0; i < 4; ++i) {
        REQUIRE(computed[i]);
        REQUIRE(std::abs(single_dists[i] - batch_dists[i]) <= 1e-5F);
        REQUIRE(std::abs(single_lower_bounds[i] - batch_lower_bounds[i]) <= 1e-5F);
    }
}

TEST_CASE("RaBitQ supplement-only scalar path preserves fallback semantics",
          "[ut][RaBitQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 65;
    constexpr uint64_t count = 16;
    constexpr uint32_t max_lane_count = 8;
    constexpr float untouched = -9876.0F;
    auto vecs = fixtures::generate_vectors(count, dim);

    for (const uint64_t filter_bits : {1U, 2U, 3U}) {
        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
            dim,
            dim,
            32,
            8,
            false,
            false,
            allocator.get(),
            RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
            RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
            filter_bits);
        REQUIRE(quantizer.SupportSplitCodeStorage());
        quantizer.TrainImpl(vecs.data(), count);

        auto computer = quantizer.FactoryComputer();
        computer->SetQuery(vecs.data() + 15 * dim);
        std::vector<uint8_t> full_code(quantizer.GetCodeSize());
        std::vector<uint8_t> filter_code(quantizer.GetOneBitCodeSize());
        std::array<std::vector<uint8_t>, max_lane_count> supplement_storage;
        std::array<const uint8_t*, max_lane_count> supplement_codes{};
        std::array<float, max_lane_count> filter_inner_products{};
        for (uint32_t lane = 0; lane < max_lane_count; ++lane) {
            supplement_storage[lane].resize(quantizer.GetSupplementCodeSize());
            REQUIRE(quantizer.EncodeOne(vecs.data() + lane * dim, full_code.data()));
            quantizer.SplitCode(
                full_code.data(), filter_code.data(), supplement_storage[lane].data());
            supplement_codes[lane] = supplement_storage[lane].data();
            float filter_dist = 0.0F;
            float lower_bound = 0.0F;
            REQUIRE(
                quantizer.ComputeDistWithOneBitLowerBound(*computer,
                                                          filter_code.data(),
                                                          &filter_dist,
                                                          &lower_bound,
                                                          std::numeric_limits<float>::quiet_NaN(),
                                                          &filter_inner_products[lane]));
        }

        filter_inner_products[1] = std::numeric_limits<float>::quiet_NaN();
        filter_inner_products[3] = std::numeric_limits<float>::infinity();
        filter_inner_products[5] = -std::numeric_limits<float>::infinity();
        supplement_codes[1] = nullptr;
        supplement_codes[3] = nullptr;
        supplement_codes[5] = nullptr;
        const float zero = 0.0F;
        std::memcpy(
            supplement_storage[6].data() + quantizer.SupplementMetaOffset(), &zero, sizeof(zero));
        const float infinity = std::numeric_limits<float>::infinity();
        std::memcpy(supplement_storage[7].data() + quantizer.SupplementMetaOffset() + sizeof(float),
                    &infinity,
                    sizeof(infinity));

        std::array<float, max_lane_count> expected_dists;
        std::array<uint8_t, max_lane_count> expected_computed{};
        expected_dists.fill(untouched);
        for (uint32_t lane = 0; lane < max_lane_count; ++lane) {
            expected_computed[lane] = quantizer.ComputeDistWithSplitCodeAndFilterInnerProduct(
                *computer,
                supplement_codes[lane],
                filter_inner_products[lane],
                expected_dists.data() + lane);
        }

        REQUIRE_FALSE(expected_computed[1]);
        REQUIRE_FALSE(expected_computed[3]);
        REQUIRE_FALSE(expected_computed[5]);
        REQUIRE_FALSE(expected_computed[6]);
        REQUIRE_FALSE(expected_computed[7]);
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
                    "RaBitQ encode/decode tests only run on high-dimensional data "
                    "(dim >= 900), "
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

template <MetricType metric>
void
CheckRaBitQBatch4(uint64_t base_bits) {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 100;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto vectors = fixtures::generate_vectors(count, dim);
    RaBitQuantizer<metric> quantizer(dim, dim, 32, base_bits, true, false, allocator.get());
    REQUIRE(quantizer.TrainImpl(vectors.data(), count));

    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(vectors.data() + 4 * dim);
    const uint64_t code_size = quantizer.GetCodeSize();
    std::vector<uint8_t> codes(4 * code_size);
    for (uint64_t i = 0; i < 4; ++i) {
        REQUIRE(quantizer.EncodeOne(vectors.data() + i * dim, codes.data() + i * code_size));
    }

    float actual[4]{};
    computer->ComputeDistsBatch4(codes.data(),
                                 codes.data() + code_size,
                                 codes.data() + 2 * code_size,
                                 codes.data() + 3 * code_size,
                                 actual[0],
                                 actual[1],
                                 actual[2],
                                 actual[3]);
    for (uint64_t i = 0; i < 4; ++i) {
        const float expected = quantizer.ComputeDist(*computer, codes.data() + i * code_size);
        REQUIRE(fixtures::dist_t(actual[i]) == fixtures::dist_t(expected));
    }
}

TEST_CASE("RaBitQ standard IP preserves approximate-zero norm guard", "[ut][RaBitQuantizer]") {
    constexpr uint64_t dim = 64;
    const auto bits = GENERATE(1, 8);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    RaBitQuantizer<MetricType::METRIC_TYPE_IP> quantizer(
        dim, dim, 32, bits, false, false, allocator.get());
    REQUIRE_FALSE(quantizer.SupportSplitCodeStorage());
    std::vector<float> training(2 * dim, 0.0F);
    REQUIRE(quantizer.TrainImpl(training.data(), 2));
    std::vector<float> small(dim, 1e-7F);
    std::vector<float> large(dim, 1e5F);
    // The small vector has a positive norm below the legacy 1e-5 cutoff,
    // while the exact IP is large enough that removing the guard is observable.
    REQUIRE(FP32ComputeIP(small.data(), large.data(), dim) > 0.1F);
    std::vector<uint8_t> small_code(quantizer.GetCodeSize());
    std::vector<uint8_t> large_code(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOneImpl(small.data(), small_code.data()));
    REQUIRE(quantizer.EncodeOneImpl(large.data(), large_code.data()));
    auto computer = quantizer.FactoryComputer();
    for (const bool small_query : {false, true}) {
        computer->SetQuery(small_query ? small.data() : large.data());
        const auto* code = small_query ? large_code.data() : small_code.data();
        float dist = 0.0F;
        quantizer.ComputeDistImpl(*computer, code, &dist);
        REQUIRE(dist == 1.0F);
        float batch[4] = {};
        quantizer.ComputeDistsBatch4Impl(
            *computer, code, code, code, code, batch[0], batch[1], batch[2], batch[3]);
        for (const auto value : batch) {
            REQUIRE(value == 1.0F);
        }
    }
}

TEST_CASE("RaBitQ Batch4 matches single distances", "[ut][RaBitQuantizer][batch4]") {
    CheckRaBitQBatch4<MetricType::METRIC_TYPE_L2SQR>(1);
    CheckRaBitQBatch4<MetricType::METRIC_TYPE_COSINE>(1);
    CheckRaBitQBatch4<MetricType::METRIC_TYPE_IP>(1);
    CheckRaBitQBatch4<MetricType::METRIC_TYPE_L2SQR>(2);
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
    // input  [0010 0001, 1000 0100, 0011 0000, 1111 1011, 1101 1001, 0110 1010,
    // 1100 0111, 0000 1110]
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

TEST_CASE("Fused query transform preserves in-place and PCA inputs",
          "[ut][RaBitQuantizer][fused_query_transform]") {
    constexpr uint64_t original_dim = 64;
    const uint64_t pca_dim = GENERATE(32, 64);
    const auto check = [&]<MetricType metric>() {
        auto allocator = SafeAllocator::FactoryDefaultAllocator();
        auto vectors = fixtures::generate_vectors(128, original_dim, false, 73);
        RaBitQuantizer<metric> quantizer(original_dim,
                                         pca_dim,
                                         32,
                                         8,
                                         true,
                                         pca_dim != original_dim,
                                         allocator.get(),
                                         RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                         RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                         3);
        REQUIRE(quantizer.TrainImpl(vectors.data(), 128));
        Vector<float> expected(pca_dim, 0.0F, allocator.get());
        Vector<float> aliased(original_dim, 0.0F, allocator.get());
        std::copy_n(vectors.data(), original_dim, aliased.data());
        float expected_norm = 0.0F;
        float actual_norm = 0.0F;
        typename RaBitQuantizer<metric>::norm_type expected_mrq = 0.0F;
        typename RaBitQuantizer<metric>::norm_type actual_mrq = 0.0F;
        quantizer.TransformFusedQuery(vectors.data(), expected, expected_norm, expected_mrq);
        quantizer.TransformFusedQuery(aliased.data(), aliased, actual_norm, actual_mrq);
        CHECK(expected_norm == actual_norm);
        CHECK(expected_mrq == actual_mrq);
        for (uint64_t d = 0; d < pca_dim; ++d) {
            CHECK(aliased[d] == expected[d]);
        }
    };
    check.template operator()<MetricType::METRIC_TYPE_L2SQR>();
    check.template operator()<MetricType::METRIC_TYPE_IP>();
    check.template operator()<MetricType::METRIC_TYPE_COSINE>();
}

TEST_CASE("RaBitQ TrainHalf, ReTrainHalf, TrainRowsImpl, ValidateShape, and constructor guards",
          "[ut][RaBitQuantizer][coverage]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int dim = 16;
    constexpr uint64_t count = 12;
    auto fp32_vecs = fixtures::generate_vectors(count, dim, false, 7);

    SECTION("Constructor validation errors and ShareFusedModelFrom mismatch") {
        REQUIRE_THROWS_AS(RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>(
                              dim, dim, 4, 2, false, false, allocator.get()),
                          VsagException);
        REQUIRE_THROWS_AS(RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>(
                              dim,
                              dim,
                              32,
                              4,
                              false,
                              false,
                              allocator.get(),
                              RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                              RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                              5),
                          VsagException);
        REQUIRE_THROWS_AS(RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>(
                              dim,
                              dim,
                              32,
                              4,
                              false,
                              false,
                              allocator.get(),
                              RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                              RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                              1,
                              true,
                              0),
                          VsagException);

        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> q_a(
            dim, dim, 32, 1, false, false, allocator.get());
        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> q_b(
            dim, dim, 32, 1, true, false, allocator.get());
        REQUIRE(q_a.TrainImpl(fp32_vecs.data(), count));
        REQUIRE_THROWS_AS(q_b.ShareFusedModelFrom(q_a), VsagException);

        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> q_c(
            dim, dim, 32, 1, false, false, allocator.get());
        REQUIRE_NOTHROW(q_c.ShareFusedModelFrom(q_a));
        REQUIRE_THROWS_AS(q_c.SetCentroid(nullptr), VsagException);
    }

    SECTION("TrainHalf and ReTrainHalf for FP16/BF16 with and without PCA") {
        std::vector<uint16_t> fp16_vecs(count * dim);
        std::vector<uint16_t> bf16_vecs(count * dim);
        for (uint64_t i = 0; i < count * dim; ++i) {
            fp16_vecs[i] = generic::FloatToFP16(fp32_vecs[i]);
            bf16_vecs[i] = generic::FloatToBF16(fp32_vecs[i]);
        }

        for (const uint64_t pca_dim : {uint64_t{dim}, uint64_t{8}}) {
            for (const auto dtype : {DataTypes::DATA_TYPE_FP16, DataTypes::DATA_TYPE_BF16}) {
                const void* raw = dtype == DataTypes::DATA_TYPE_FP16
                                      ? static_cast<const void*>(fp16_vecs.data())
                                      : static_cast<const void*>(bf16_vecs.data());
                RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> q(
                    dim, pca_dim, 32, 4, false, false, allocator.get());
                REQUIRE(q.UsesPcaForTraining() == (pca_dim != dim));
                REQUIRE_FALSE(q.TrainHalf(raw, 0, dtype));
                REQUIRE_FALSE(q.TrainHalf(nullptr, count, dtype));
                REQUIRE_THROWS_AS(q.TrainHalf(raw, count, DataTypes::DATA_TYPE_FLOAT),
                                  VsagException);
                REQUIRE(q.TrainHalf(raw, count, dtype));
                // Already trained returns true without error
                REQUIRE(q.TrainHalf(nullptr, 0, DataTypes::DATA_TYPE_FLOAT));
                // ReTrainHalf resets and retrains
                REQUIRE(q.ReTrainHalf(raw, count, dtype));
            }
        }
    }

    SECTION("TrainRowsImpl and ValidateTrainingRowsShapeImpl with and without PCA") {
        const uint64_t stride = dim * sizeof(float);
        TrainingRows valid_rows(
            fp32_vecs.data(), count, dim, DataTypes::DATA_TYPE_FLOAT, stride, count * stride);
        TrainingRows single_row(
            fp32_vecs.data(), 1, dim, DataTypes::DATA_TYPE_FLOAT, stride, stride);
        TrainingRows wrong_dim_rows(fp32_vecs.data(),
                                    count,
                                    dim - 2,
                                    DataTypes::DATA_TYPE_FLOAT,
                                    (dim - 2) * sizeof(float),
                                    count * (dim - 2) * sizeof(float));

        for (const uint64_t pca_dim : {uint64_t{dim}, uint64_t{8}}) {
            RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> q(
                dim, pca_dim, 32, 4, false, false, allocator.get());
            REQUIRE(q.CanTrainRowsImpl());
            REQUIRE_NOTHROW(q.ValidateTrainingRowsShapeImpl(valid_rows));
            REQUIRE_THROWS_AS(q.ValidateTrainingRowsShapeImpl(wrong_dim_rows),
                              std::invalid_argument);
            if (pca_dim != dim) {
                REQUIRE_THROWS_AS(q.ValidateTrainingRowsShapeImpl(single_row),
                                  std::invalid_argument);
            }
            REQUIRE(q.TrainRowsImpl(valid_rows));
            q.SetCentroid(fp32_vecs.data());
        }
    }
}

TEMPLATE_TEST_CASE_SIG("RaBitQ filter_bits 4/5, MRQ, SQ4 query, scalar code, and zero vectors",
                       "[ut][RaBitQuantizer][coverage]",
                       ((MetricType metric), metric),
                       MetricType::METRIC_TYPE_L2SQR,
                       MetricType::METRIC_TYPE_IP,
                       MetricType::METRIC_TYPE_COSINE) {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int dim = 24;
    constexpr uint64_t pca_dim = 16;
    constexpr uint64_t count = 16;
    auto vecs = fixtures::generate_vectors(count, dim, false, 11);
    std::vector<float> zero_vec(dim, 0.0F);

    SECTION("filter_bits=4 and 5 with MRQ across split, lower bound, batch4, scalar, and planes") {
        for (const uint64_t filter_bits : {uint64_t{4}, uint64_t{5}}) {
            const uint64_t base_bits = filter_bits + 2;
            RaBitQuantizer<metric> q(dim,
                                     pca_dim,
                                     32,
                                     base_bits,
                                     false,
                                     true,
                                     allocator.get(),
                                     RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                     RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                     filter_bits,
                                     true);
            REQUIRE(q.TrainImpl(vecs.data(), count));
            REQUIRE(q.SupportSplitCodeStorage());
            REQUIRE(q.SupportScalarCodeBuild());

            std::vector<uint8_t> full_codes(count * q.GetCodeSize());
            REQUIRE(q.EncodeBatchImpl(vecs.data(), full_codes.data(), count));
            std::vector<uint8_t> zero_full(q.GetCodeSize());
            REQUIRE(q.EncodeOneImpl(zero_vec.data(), zero_full.data()));

            std::vector<uint8_t> f0(q.GetOneBitCodeSize()), s0(q.GetSupplementCodeSize());
            std::vector<uint8_t> f1(q.GetOneBitCodeSize()), s1(q.GetSupplementCodeSize());
            std::vector<uint8_t> f2(q.GetOneBitCodeSize()), s2(q.GetSupplementCodeSize());
            std::vector<uint8_t> fz(q.GetOneBitCodeSize()), sz(q.GetSupplementCodeSize());
            q.SplitCode(full_codes.data(), f0.data(), s0.data());
            q.SplitCode(full_codes.data() + q.GetCodeSize(), f1.data(), s1.data());
            q.SplitCode(full_codes.data() + 2 * q.GetCodeSize(), f2.data(), s2.data());
            q.SplitCode(zero_full.data(), fz.data(), sz.data());

            std::vector<uint8_t> merged(q.GetCodeSize());
            q.MergeSplitCode(f0.data(), s0.data(), merged.data());
            REQUIRE(std::memcmp(merged.data(), full_codes.data(), q.GetCodeSize()) == 0);

            auto comp = q.FactoryComputer();
            comp->SetQuery(vecs.data() + 3 * dim);
            auto zero_comp = q.FactoryComputer();
            zero_comp->SetQuery(zero_vec.data());

            // ScanBatchDistImpl & RaBitQFloatSQIPByPlanes
            std::vector<float> scan_dists(4, 0.0F);
            q.ScanBatchDistImpl(*comp, 4, full_codes.data(), scan_dists.data());
            for (float d : scan_dists) {
                REQUIRE(std::isfinite(d));
            }
            float plane_ip = q.RaBitQFloatSQIPByPlanes(
                reinterpret_cast<const float*>(comp->buf_), full_codes.data(), 1.0F);
            REQUIRE(std::isfinite(plane_ip));

            // OneBitLowerBound & AndFilterIP & Batch4 (normal + zero vector)
            float dist = 0.0F;
            float lb = 0.0F;
            float fip = 0.0F;
            REQUIRE(q.ComputeDistWithOneBitLowerBound(*comp, f0.data(), &dist, &lb, 1.5F, &fip));
            REQUIRE(std::isfinite(dist));
            REQUIRE(q.ComputeDistWithOneBitLowerBoundAndFilterIP(
                *comp, f0.data(), &dist, &lb, &fip, 1.5F));
            REQUIRE(std::isfinite(dist));
            REQUIRE(q.ComputeDistWithOneBitLowerBound(*zero_comp, fz.data(), &dist, &lb));

            float d1 = 0, d2 = 0, d3 = 0, d4 = 0;
            float lb1 = 0, lb2 = 0, lb3 = 0, lb4 = 0;
            bool c1 = false, c2 = false, c3 = false, c4 = false;
            q.ComputeDistsWithOneBitLowerBoundBatch4(*comp,
                                                     f0.data(),
                                                     f1.data(),
                                                     f2.data(),
                                                     fz.data(),
                                                     d1,
                                                     d2,
                                                     d3,
                                                     d4,
                                                     &lb1,
                                                     &lb2,
                                                     &lb3,
                                                     &lb4,
                                                     c1,
                                                     c2,
                                                     c3,
                                                     c4,
                                                     1.5F);
            REQUIRE(c1);
            REQUIRE(c2);

            // SplitCode, AndFilterInnerProduct, AndFilterDist, AndFilterIP
            float sdist = 0.0F;
            REQUIRE(q.ComputeDistWithSplitCode(*comp, f0.data(), s0.data(), &sdist));
            REQUIRE(std::isfinite(sdist));
            REQUIRE(q.ComputeDistWithSplitCode(*zero_comp, fz.data(), sz.data(), &sdist));

            float fip_raw = 0.0F;
            REQUIRE(
                q.ComputeDistWithOneBitLowerBound(*comp, f0.data(), &dist, &lb, 1.0F, &fip_raw));
            if (filter_bits <= 3) {
                REQUIRE(q.ComputeDistWithSplitCodeAndFilterInnerProduct(
                    *comp, s0.data(), fip_raw, &sdist));
            }
            REQUIRE_FALSE(q.ComputeDistWithSplitCodeAndFilterInnerProduct(
                *comp, s0.data(), std::numeric_limits<float>::quiet_NaN(), &sdist));

            float hinted_dist = 0.0F;
            const bool ok_fdist = q.ComputeDistWithSplitCodeAndFilterDist(
                *comp, f0.data(), s0.data(), dist, &hinted_dist);
            if constexpr (metric == MetricType::METRIC_TYPE_COSINE) {
                REQUIRE_FALSE(ok_fdist);
            } else {
                REQUIRE(ok_fdist);
                REQUIRE(std::isfinite(hinted_dist));
            }

            // Scalar code encode/pack/dist/code-code dist (incl. zero vector)
            std::vector<uint8_t> sc0(q.GetScalarCodeSize()), scz(q.GetScalarCodeSize());
            uint64_t sum0 = 0, sumz = 0;
            REQUIRE(q.EncodeOneToScalarCode(vecs.data(), sc0.data(), sum0));
            REQUIRE(q.EncodeOneToScalarCode(zero_vec.data(), scz.data(), sumz));
            std::vector<uint8_t> packed_from_sc(q.GetCodeSize());
            q.PackScalarCode(sc0.data(), packed_from_sc.data());
            std::vector<uint8_t> sp_f(q.GetOneBitCodeSize()), sp_s(q.GetSupplementCodeSize());
            q.PackScalarCodeToSplitCode(sc0.data(), sp_f.data(), sp_s.data());

            float sc_dist = 0.0F;
            q.ComputeDistWithScalarCode(*comp, sc0.data(), &sc_dist);
            REQUIRE(std::isfinite(sc_dist));
            q.ComputeDistWithScalarCode(*zero_comp, scz.data(), &sc_dist);
            if constexpr (metric != MetricType::METRIC_TYPE_L2SQR) {
                REQUIRE(sc_dist == Catch::Approx(1.0F));
            }
            float cc_dist = q.ComputeScalarCodesDistance(sc0.data(), sum0, scz.data(), sumz);
            REQUIRE(std::isfinite(cc_dist));
            float impl_dist = q.ComputeImpl(full_codes.data(), full_codes.data() + q.GetCodeSize());
            REQUIRE(std::isfinite(impl_dist));

            // DecodeOneImpl / DecodeBatchImpl return false with PCA
            std::vector<float> dec(dim, 0.0F);
            REQUIRE_FALSE(q.DecodeOneImpl(full_codes.data(), dec.data()));
            REQUIRE_FALSE(q.DecodeBatchImpl(full_codes.data(), dec.data(), 1));
        }
    }

    SECTION("SQ4 query (num_bits_per_dim_query=4) and non-split ComputeImpl error") {
        RaBitQuantizer<metric> q4(dim, pca_dim, 4, 1, false, true, allocator.get());
        REQUIRE(q4.TrainImpl(vecs.data(), count));
        std::vector<uint8_t> c0(q4.GetCodeSize()), c1(q4.GetCodeSize());
        REQUIRE(q4.EncodeOneImpl(vecs.data(), c0.data()));
        REQUIRE(q4.EncodeOneImpl(zero_vec.data(), c1.data()));
        REQUIRE_THROWS_AS(q4.ComputeImpl(c0.data(), c1.data()), VsagException);

        auto comp = q4.FactoryComputer();
        comp->SetQuery(vecs.data() + dim);
        float d1 = 0, d2 = 0, d3 = 0, d4 = 0;
        q4.ComputeDistsBatch4Impl(
            *comp, c0.data(), c1.data(), c0.data(), c1.data(), d1, d2, d3, d4);
        REQUIRE(std::isfinite(d1));
        REQUIRE(std::isfinite(d2));

        // Non-split returns false on split APIs
        float out = 0.0F;
        REQUIRE_FALSE(q4.ComputeDistWithOneBitLowerBound(*comp, c0.data(), &out, nullptr));
        REQUIRE_FALSE(q4.ComputeDistWithOneBitLowerBoundAndFilterIP(
            *comp, c0.data(), &out, nullptr, nullptr));
        REQUIRE_FALSE(q4.ComputeDistWithSplitCode(*comp, c0.data(), c1.data(), &out));
        bool b1 = true, b2 = true, b3 = true, b4 = true;
        q4.ComputeDistsWithOneBitLowerBoundBatch4(*comp,
                                                  c0.data(),
                                                  c1.data(),
                                                  c0.data(),
                                                  c1.data(),
                                                  d1,
                                                  d2,
                                                  d3,
                                                  d4,
                                                  nullptr,
                                                  nullptr,
                                                  nullptr,
                                                  nullptr,
                                                  b1,
                                                  b2,
                                                  b3,
                                                  b4);
        REQUIRE_FALSE(b1);
    }
}

TEST_CASE("RaBitQ FastScan32 helpers across filter_bits, MRQ, zero query, and metrics",
          "[ut][RaBitQuantizer][fastscan][coverage]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int dim = 24;
    constexpr uint64_t pca_dim = 16;
    constexpr uint64_t count = 36;
    auto vecs = fixtures::generate_vectors(count, dim, false, 23);

    SECTION("L2SQR FastScan32 residual, shared residual (>32), recovery, and error paths") {
        for (const uint64_t filter_bits : {uint64_t{1}, uint64_t{2}, uint64_t{3}}) {
            const uint64_t base_bits = filter_bits == 1 ? 1 : filter_bits + 1;
            RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> q(
                dim,
                pca_dim,
                32,
                base_bits,
                false,
                true,
                allocator.get(),
                RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                filter_bits);
            REQUIRE(q.TrainImpl(vecs.data(), count));
            REQUIRE(q.SupportFastScan32());

            std::vector<uint8_t> one_bits(count * q.GetOneBitCodeSize());
            std::vector<uint8_t> sups(count * q.GetSupplementCodeSize());
            std::vector<uint8_t> full(q.GetCodeSize());
            for (uint64_t i = 0; i < count; ++i) {
                REQUIRE(q.EncodeOneImpl(vecs.data() + i * dim, full.data()));
                q.SplitCode(full.data(),
                            one_bits.data() + i * q.GetOneBitCodeSize(),
                            sups.data() + i * q.GetSupplementCodeSize());
            }

            // Transform centroid & query
            std::vector<float> transformed_centroid(dim, 0.0F);
            q.TransformResidualQuery(vecs.data(), transformed_centroid.data());
            std::vector<float> transformed_query(dim, 0.0F);
            q.TransformResidualQuery(vecs.data() + dim, transformed_query.data());
            const float q_norm_sqr =
                q.ComputeTransformedResidualQueryNormSqr(transformed_query.data());
            REQUIRE(std::isfinite(q_norm_sqr));

            // Null centroid rejected
            const uint64_t block_size = q.GetFastScan32BlockSize();
            std::vector<uint8_t> blocks(2 * block_size, 0);
            REQUIRE_THROWS_AS(
                q.PackageFastScan32Residual(one_bits.data(), nullptr, 4, blocks.data()),
                VsagException);
            REQUIRE_THROWS_AS(
                q.SetFastScan32ResidualCode(one_bits.data(), nullptr, 0, blocks.data()),
                VsagException);

            q.PackageFastScan32Residual(
                one_bits.data(), transformed_centroid.data(), 32, blocks.data());
            q.PackageFastScan32Residual(one_bits.data() + 32 * q.GetOneBitCodeSize(),
                                        transformed_centroid.data(),
                                        count - 32,
                                        blocks.data() + block_size);
            q.SetFastScan32ResidualCode(
                one_bits.data(), transformed_centroid.data(), 0, blocks.data());

            auto comp = q.FactoryComputer();
            q.ProcessTransformedResidualQuery(transformed_query.data(), *comp);

            std::vector<uint8_t> lut(q.GetFastScan32HighAccLookupSize(), 0);
            float deltas[RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>::FASTSCAN_MAX_FILTER_BITS] =
                {};
            float sum_vls[RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>::FASTSCAN_MAX_FILTER_BITS] =
                {};
            float query_sum = 0.0F;
            uint64_t rng_state = 12345;
            q.PrepareFastScan32HighAccQuery(
                *comp, lut.data(), deltas, sum_vls, query_sum, &rng_state);

            // total_size == 0 early return
            std::vector<float> dists(count, 0.0F);
            std::vector<float> fips(count, 0.0F);
            uint32_t masks[2] = {0, 0};
            q.ComputeDistsWithFastScan32HighAccBatch(*comp,
                                                     blocks.data(),
                                                     0,
                                                     lut.data(),
                                                     deltas,
                                                     sum_vls,
                                                     query_sum,
                                                     dists.data(),
                                                     masks,
                                                     fips.data());
            q.ComputeDistsWithFastScan32SharedResidualHighAccBatch(*comp,
                                                                   blocks.data(),
                                                                   0,
                                                                   lut.data(),
                                                                   deltas,
                                                                   sum_vls,
                                                                   query_sum,
                                                                   q_norm_sqr,
                                                                   dists.data(),
                                                                   masks,
                                                                   fips.data());

            // Non-zero HighAccBatch & SharedResidualHighAccBatch
            q.ComputeDistsWithFastScan32HighAccBatch(*comp,
                                                     blocks.data(),
                                                     count,
                                                     lut.data(),
                                                     deltas,
                                                     sum_vls,
                                                     query_sum,
                                                     dists.data(),
                                                     masks,
                                                     fips.data());
            REQUIRE(masks[0] != 0U);

            q.ComputeDistsWithFastScan32SharedResidualHighAccBatch(*comp,
                                                                   blocks.data(),
                                                                   count,
                                                                   lut.data(),
                                                                   deltas,
                                                                   sum_vls,
                                                                   query_sum,
                                                                   q_norm_sqr,
                                                                   dists.data(),
                                                                   masks,
                                                                   fips.data());
            REQUIRE(masks[0] != 0U);

            // RecoverFastScan32OriginalQueryFilterInnerProduct valid & error checks
            float orig_fip = 0.0F;
            REQUIRE_FALSE(q.RecoverFastScan32OriginalQueryFilterInnerProduct(
                *comp, nullptr, 0, fips[0], &orig_fip));
            REQUIRE_FALSE(q.RecoverFastScan32OriginalQueryFilterInnerProduct(
                *comp, blocks.data(), 32, fips[0], &orig_fip));
            REQUIRE_FALSE(q.RecoverFastScan32OriginalQueryFilterInnerProduct(
                *comp, blocks.data(), 0, std::numeric_limits<float>::quiet_NaN(), &orig_fip));
            REQUIRE_FALSE(q.RecoverFastScan32OriginalQueryFilterInnerProduct(
                *comp, blocks.data(), 0, fips[0], nullptr));
            if (base_bits > 1) {
                REQUIRE(q.RecoverFastScan32OriginalQueryFilterInnerProduct(
                    *comp, blocks.data(), 0, fips[0], &orig_fip));
                float full_add = 0.0F;
                REQUIRE(q.ComputeResidualFullFactor(
                    one_bits.data(), sups.data(), transformed_centroid.data(), &full_add));
                float full_dist = 0.0F;
                REQUIRE(q.ComputeDistWithSplitCodeAndOriginalQueryFilterInnerProduct(
                    *comp, sups.data(), orig_fip, full_add, q_norm_sqr, &full_dist));
                REQUIRE(std::isfinite(full_dist));
            }
            // Error checks on ComputeResidualFullFactor & SplitCodeAndOriginalQueryFilterIP
            float dummy = 0.0F;
            REQUIRE_FALSE(q.ComputeResidualFullFactor(
                nullptr, sups.data(), transformed_centroid.data(), &dummy));
            REQUIRE_FALSE(q.ComputeDistWithSplitCodeAndOriginalQueryFilterInnerProduct(
                *comp, nullptr, 0.0F, 0.0F, 0.0F, &dummy));

            // Zero query triggers PrepareFastScan32HighAccQuery constant-range fallback
            auto zero_comp = q.FactoryComputer();
            std::vector<float> zero_q(dim, 0.0F);
            zero_comp->SetQuery(zero_q.data());
            std::memset(zero_comp->buf_, 0, pca_dim * sizeof(float));
            q.PrepareFastScan32HighAccQuery(
                *zero_comp, lut.data(), deltas, sum_vls, query_sum, nullptr);
            REQUIRE(deltas[0] == 0.0F);

            if (base_bits > 1) {
                float plane_ip = q.RaBitQFloatSQIPByPlanes(
                    reinterpret_cast<const float*>(comp->buf_), full.data(), 1.0F);
                REQUIRE(std::isfinite(plane_ip));
            }
        }
    }

    SECTION("IP and COSINE FastScan32 HighAccBatch and SharedResidual rejection") {
        auto run_non_l2 = [&]<MetricType M>() {
            RaBitQuantizer<M> q(dim,
                                pca_dim,
                                32,
                                4,
                                false,
                                true,
                                allocator.get(),
                                RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                2);
            REQUIRE(q.TrainImpl(vecs.data(), 12));
            std::vector<uint8_t> one_bits(4 * q.GetOneBitCodeSize());
            std::vector<uint8_t> full(q.GetCodeSize());
            std::vector<uint8_t> sup(q.GetSupplementCodeSize());
            for (uint64_t i = 0; i < 4; ++i) {
                std::vector<float> v(vecs.data() + i * dim, vecs.data() + (i + 1) * dim);
                if (i == 3) {
                    std::fill(v.begin(), v.end(), 0.0F);
                }
                REQUIRE(q.EncodeOneImpl(v.data(), full.data()));
                q.SplitCode(full.data(), one_bits.data() + i * q.GetOneBitCodeSize(), sup.data());
            }
            std::vector<uint8_t> block(q.GetFastScan32BlockSize(), 0);
            q.PackageFastScan32(one_bits.data(), 4, block.data());

            auto comp = q.FactoryComputer();
            comp->SetQuery(vecs.data() + 5 * dim);
            std::vector<uint8_t> lut(q.GetFastScan32HighAccLookupSize(), 0);
            float deltas[3] = {}, sum_vls[3] = {}, qsum = 0.0F;
            q.PrepareFastScan32HighAccQuery(*comp, lut.data(), deltas, sum_vls, qsum);
            float dists[4] = {}, fips[4] = {};
            uint32_t mask = 0;
            q.ComputeDistsWithFastScan32HighAccBatch(
                *comp, block.data(), 4, lut.data(), deltas, sum_vls, qsum, dists, &mask, fips);
            REQUIRE(mask != 0U);

            REQUIRE_THROWS_AS(q.ComputeDistsWithFastScan32SharedResidualHighAccBatch(*comp,
                                                                                     block.data(),
                                                                                     4,
                                                                                     lut.data(),
                                                                                     deltas,
                                                                                     sum_vls,
                                                                                     qsum,
                                                                                     1.0F,
                                                                                     dists,
                                                                                     &mask,
                                                                                     fips),
                              VsagException);
            float out = 0.0F;
            REQUIRE_FALSE(q.RecoverFastScan32OriginalQueryFilterInnerProduct(
                *comp, block.data(), 0, 0.0F, &out));
            REQUIRE_THROWS_AS(q.ComputeTransformedResidualQueryNormSqr(vecs.data()), VsagException);
            REQUIRE_THROWS_AS(q.ProcessTransformedResidualQuery(vecs.data(), *comp), VsagException);
        };
        run_non_l2.template operator()<MetricType::METRIC_TYPE_IP>();
        run_non_l2.template operator()<MetricType::METRIC_TYPE_COSINE>();
    }
}

TEST_CASE("PiPNN rejects fused cosine before writing RaBitQ build codes",
          "[ut][RaBitQuantizer][pipnn_rabitq]") {
    constexpr uint64_t dim = 64;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const uint64_t filter_bits = GENERATE(1U, 3U);
    RaBitQuantizer<MetricType::METRIC_TYPE_COSINE> quantizer(
        dim,
        dim,
        32,
        8,
        true,
        false,
        allocator.get(),
        RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
        RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
        filter_bits,
        true);
    auto vectors = fixtures::generate_vectors(32, dim, true, 41);
    REQUIRE(quantizer.TrainImpl(vectors.data(), 32));
    std::vector<uint8_t> scalar(quantizer.GetScalarCodeSize(), 0x5a);
    uint64_t sum = 17;
    RaBitQFusedBuildMeta meta{};
    REQUIRE_FALSE(quantizer.EncodeFusedBuildRow(vectors.data(), scalar.data(), sum, meta));
    REQUIRE(sum == 17);
    REQUIRE(std::all_of(scalar.begin(), scalar.end(), [](uint8_t byte) { return byte == 0x5a; }));
}

TEST_CASE("Fused affine encoding preserves split records across reused workspaces",
          "[ut][RaBitQuantizer][fused]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64, count = 128;
    auto vectors = fixtures::generate_vectors(count, dim, false, 41);
    std::fill_n(vectors.data(), dim, 0.0F);
    RaBitQEncodeWorkspace workspace(allocator.get());
    const bool reduce = GENERATE(false, true);
    const uint64_t filter_bits = GENERATE(1U, 2U, 3U, 4U);
    const auto check = [&]<MetricType M>() {
        RaBitQuantizer<M> q(dim,
                            reduce ? dim / 2 : dim,
                            32,
                            8,
                            true,
                            reduce,
                            allocator.get(),
                            RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                            RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                            filter_bits,
                            true);
        REQUIRE(q.TrainImpl(vectors.data(), count));
        std::vector<uint8_t> full(q.GetCodeSize());
        std::vector<uint8_t> filter(q.GetOneBitCodeSize()), supplement(q.GetSupplementCodeSize());
        std::vector<uint8_t> actual_filter(filter.size()), actual_supplement(supplement.size());
        for (uint64_t i = 0; i < 8; ++i) {
            const auto* row = vectors.data() + i * dim;
            REQUIRE(q.EncodeOneImpl(row, full.data()));
            q.SplitCode(full.data(), filter.data(), supplement.data());
            REQUIRE(q.EncodeFusedAffineMetadata(row, filter.data(), supplement.data()));
            REQUIRE(q.EncodeFusedAffineSplit(
                row, actual_filter.data(), actual_supplement.data(), workspace));
            REQUIRE(actual_filter == filter);
            REQUIRE(actual_supplement == supplement);
        }
    };
    check.template operator()<MetricType::METRIC_TYPE_L2SQR>();
    check.template operator()<MetricType::METRIC_TYPE_IP>();
}

TEST_CASE("RaBitQ fused affine, pair distance, and legacy HNSW paths for dim=64 and dim=70",
          "[ut][RaBitQuantizer][fused][coverage]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();

    SECTION("HNSW legacy 1+7 codec and fused pair distance on dim=64 and dim=70") {
        auto run_hnsw_and_pair = [&]<MetricType M>(int dim) {
            constexpr uint64_t count = 8;
            auto vecs = fixtures::generate_vectors(count, dim, false, 31);
            RaBitQuantizer<M> q(dim,
                                dim,
                                32,
                                8,
                                false,
                                false,
                                allocator.get(),
                                RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                1);
            REQUIRE(q.TrainImpl(vecs.data(), count));

            std::vector<uint8_t> full0(q.GetCodeSize()), full1(q.GetCodeSize());
            std::vector<uint8_t> ob0(q.GetOneBitCodeSize()), sup0(q.GetSupplementCodeSize());
            std::vector<uint8_t> ob1(q.GetOneBitCodeSize()), sup1(q.GetSupplementCodeSize());
            REQUIRE(q.EncodeOneImpl(vecs.data(), full0.data()));
            REQUIRE(q.EncodeOneImpl(vecs.data() + dim, full1.data()));
            q.SplitCode(full0.data(), ob0.data(), sup0.data());
            q.SplitCode(full1.data(), ob1.data(), sup1.data());

            // Legacy HNSW encode + query + decode
            q.EncodeHnswOneBitMetadata(vecs.data(), ob0.data());
            REQUIRE(q.EncodeHnswSupplement(vecs.data(), sup0.data()));
            q.EncodeHnswOneBitMetadata(vecs.data() + dim, ob1.data());
            REQUIRE(q.EncodeHnswSupplement(vecs.data() + dim, sup1.data()));

            // Error cases on EncodeHnswSupplement
            REQUIRE_FALSE(q.EncodeHnswSupplement(nullptr, sup0.data()));
            std::vector<float> nan_vec(dim, std::numeric_limits<float>::quiet_NaN());
            REQUIRE_FALSE(q.EncodeHnswSupplement(nan_vec.data(), sup0.data()));

            Vector<float> tq(dim, 0.0F, allocator.get());
            float raw_norm = 0.0F, mrq_norm = 0.0F;
            q.TransformFusedQuery(vecs.data() + 2 * dim, tq, raw_norm, mrq_norm);
            Vector<uint8_t> qplanes(allocator.get());
            float qdelta = 0.0F, qvl = 0.0F, qsum = 0.0F;
            q.PrepareHnswFourBitQuery(tq.data(), qplanes, qdelta, qvl, qsum);
            float g_add = 0.0F, g_err = 0.0F;
            q.ComputeHnswCentroidTerms(tq.data(), g_add, g_err);

            float h_dist = 0.0F, h_lb = 0.0F, h_fip = 0.0F;
            REQUIRE(q.ComputeHnswOneBit(qplanes.data(),
                                        qdelta,
                                        qvl,
                                        qsum,
                                        g_add,
                                        g_err,
                                        ob0.data(),
                                        sup0.data(),
                                        &h_dist,
                                        &h_lb,
                                        &h_fip,
                                        1.5F));
            float h_full = 0.0F, h_full_lb = 0.0F;
            REQUIRE(q.ComputeHnswFull(tq.data(),
                                      qsum,
                                      g_add,
                                      g_err,
                                      ob0.data(),
                                      sup0.data(),
                                      h_fip,
                                      &h_full,
                                      &h_full_lb));
            REQUIRE_FALSE(q.ComputeHnswFull(tq.data(),
                                            qsum,
                                            g_add,
                                            g_err,
                                            ob0.data(),
                                            sup0.data(),
                                            std::numeric_limits<float>::quiet_NaN(),
                                            &h_full,
                                            &h_full_lb));

            // DecodeFusedSplitCode (legacy_hnsw_codec = true, both inverse rotation true/false)
            std::vector<float> decoded(dim, 0.0F);
            REQUIRE(q.DecodeFusedSplitCode(ob0.data(), sup0.data(), true, decoded.data(), true));
            REQUIRE(q.DecodeFusedSplitCode(ob0.data(), sup0.data(), true, decoded.data(), false));
            REQUIRE_FALSE(q.DecodeFusedSplitCode(nullptr, sup0.data(), true, decoded.data(), true));

            // Fused pair distance (dim=64 succeeds on matching metric, dim=70 returns false)
            std::vector<float> c1(dim, 0.1F), c2(dim, 0.2F), cdiff(dim, -0.1F);
            float pdist = 0.0F;
            if constexpr (M == MetricType::METRIC_TYPE_IP) {
                const bool ok = q.ComputeFusedPairIP(ob0.data(),
                                                     sup0.data(),
                                                     c1.data(),
                                                     1.0F,
                                                     ob1.data(),
                                                     sup1.data(),
                                                     c2.data(),
                                                     2.0F,
                                                     0.5F,
                                                     &pdist);
                REQUIRE(ok == (dim == 64));
                REQUIRE_FALSE(q.ComputeFusedPairL2Difference(
                    ob0.data(), sup0.data(), ob1.data(), sup1.data(), 0.0F, 0.0F, nullptr, &pdist));
            } else {
                const bool ok_same = q.ComputeFusedPairL2Difference(
                    ob0.data(), sup0.data(), ob1.data(), sup1.data(), 0.0F, 0.0F, nullptr, &pdist);
                const bool ok_diff = q.ComputeFusedPairL2Difference(ob0.data(),
                                                                    sup0.data(),
                                                                    ob1.data(),
                                                                    sup1.data(),
                                                                    0.64F,
                                                                    -6.4F,
                                                                    cdiff.data(),
                                                                    &pdist);
                REQUIRE(ok_same == (dim == 64));
                REQUIRE(ok_diff == (dim == 64));
                REQUIRE_FALSE(q.ComputeFusedPairIP(ob0.data(),
                                                   sup0.data(),
                                                   c1.data(),
                                                   1.0F,
                                                   ob1.data(),
                                                   sup1.data(),
                                                   c2.data(),
                                                   2.0F,
                                                   0.5F,
                                                   &pdist));
            }
        };
        run_hnsw_and_pair.template operator()<MetricType::METRIC_TYPE_L2SQR>(64);
        run_hnsw_and_pair.template operator()<MetricType::METRIC_TYPE_IP>(64);
        run_hnsw_and_pair.template operator()<MetricType::METRIC_TYPE_L2SQR>(70);
        run_hnsw_and_pair.template operator()<MetricType::METRIC_TYPE_IP>(70);
    }

    SECTION("EncodeFusedAffineMetadata, ComputeFusedAffine*, and DecodeFusedSplitCode non-legacy") {
        auto run_affine = [&]<MetricType M>(uint64_t filter_bits) {
            constexpr int dim = 24;
            constexpr uint64_t count = 8;
            auto vecs = fixtures::generate_vectors(count, dim, false, 41);
            RaBitQuantizer<M> q(dim,
                                dim,
                                32,
                                filter_bits + 2,
                                false,
                                false,
                                allocator.get(),
                                RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
                                RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
                                filter_bits);
            REQUIRE(q.TrainImpl(vecs.data(), count));

            std::vector<uint8_t> full(q.GetCodeSize());
            std::vector<uint8_t> ob(q.GetOneBitCodeSize()), sup(q.GetSupplementCodeSize());
            REQUIRE(q.EncodeOneImpl(vecs.data(), full.data()));
            q.SplitCode(full.data(), ob.data(), sup.data());
            REQUIRE(q.EncodeFusedAffineMetadata(vecs.data(), ob.data(), sup.data()));
            REQUIRE_FALSE(q.EncodeFusedAffineMetadata(nullptr, ob.data(), sup.data()));

            Vector<float> tq(dim, 0.0F, allocator.get());
            float raw_norm = 0.0F, mrq_norm = 0.0F;
            q.TransformFusedQuery(vecs.data() + dim, tq, raw_norm, mrq_norm);
            Vector<uint8_t> qplanes(allocator.get());
            float qdelta = 0.0F, qvl = 0.0F, qsum = 0.0F;
            q.PrepareHnswFourBitQuery(tq.data(), qplanes, qdelta, qvl, qsum);
            float g_add = 0.0F, g_err = 0.0F;
            q.ComputeHnswCentroidTerms(tq.data(), g_add, g_err);

            float fdist = 0.0F, flb = 0.0F, cip = 0.0F;
            RaBitQFusedIPPrecision prec = RaBitQFusedIPPrecision::INVALID;
            REQUIRE(q.ComputeFusedAffineFilter(tq.data(),
                                               filter_bits == 1 ? qplanes.data() : nullptr,
                                               qdelta,
                                               qvl,
                                               qsum,
                                               g_add,
                                               g_err,
                                               ob.data(),
                                               1.2F,
                                               &fdist,
                                               &flb,
                                               &cip,
                                               &prec));
            REQUIRE(std::isfinite(fdist));
            if (filter_bits == 1) {
                REQUIRE(prec == RaBitQFusedIPPrecision::APPROXIMATE);
                // Exact filter_bits=1 path when query_planes == nullptr
                REQUIRE(q.ComputeFusedAffineFilter(tq.data(),
                                                   nullptr,
                                                   qdelta,
                                                   qvl,
                                                   qsum,
                                                   g_add,
                                                   g_err,
                                                   ob.data(),
                                                   1.2F,
                                                   &fdist,
                                                   &flb,
                                                   &cip,
                                                   &prec));
                REQUIRE(prec == RaBitQFusedIPPrecision::EXACT);
            }

            float full_dist = 0.0F;
            REQUIRE(q.ComputeFusedAffineFullDirect(
                tq.data(), qsum, g_add, ob.data(), sup.data(), &full_dist));
            REQUIRE(std::isfinite(full_dist));
            REQUIRE(q.ComputeFusedAffineFullWithFilterIP(
                tq.data(), qsum, g_add, ob.data(), sup.data(), cip, &full_dist));
            REQUIRE(std::isfinite(full_dist));

            // Null/NaN error paths
            REQUIRE_FALSE(q.ComputeFusedAffineFilter(nullptr,
                                                     nullptr,
                                                     0,
                                                     0,
                                                     qsum,
                                                     g_add,
                                                     g_err,
                                                     ob.data(),
                                                     1.0F,
                                                     &fdist,
                                                     &flb,
                                                     &cip,
                                                     &prec));
            REQUIRE_FALSE(
                q.ComputeFusedAffineFullWithFilterIP(tq.data(),
                                                     qsum,
                                                     g_add,
                                                     ob.data(),
                                                     sup.data(),
                                                     std::numeric_limits<float>::quiet_NaN(),
                                                     &full_dist));

            std::vector<float> decoded(dim, 0.0F);
            REQUIRE(q.DecodeFusedSplitCode(ob.data(), sup.data(), false, decoded.data(), true));

            // Degenerate zero-residual vector (vector equals centroid -> residual_norm_sqr ~ 0)
            q.SetCentroid(vecs.data());
            std::vector<uint8_t> ob_deg(q.GetOneBitCodeSize()), sup_deg(q.GetSupplementCodeSize());
            REQUIRE(q.EncodeOneImpl(vecs.data(), full.data()));
            q.SplitCode(full.data(), ob_deg.data(), sup_deg.data());
            REQUIRE(q.EncodeFusedAffineMetadata(vecs.data(), ob_deg.data(), sup_deg.data()));
        };
        for (const uint64_t fb : {uint64_t{1}, uint64_t{2}, uint64_t{3}, uint64_t{4}}) {
            run_affine.template operator()<MetricType::METRIC_TYPE_L2SQR>(fb);
            run_affine.template operator()<MetricType::METRIC_TYPE_IP>(fb);
        }

        // COSINE rejects fused affine/decode APIs cleanly
        RaBitQuantizer<MetricType::METRIC_TYPE_COSINE> q_cos(
            16,
            16,
            32,
            4,
            false,
            false,
            allocator.get(),
            RaBitQuantizerParameter::RABITQ_VERSION_SPLIT,
            RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
            2);
        std::vector<uint8_t> ob(q_cos.GetOneBitCodeSize(), 0);
        std::vector<uint8_t> sup(q_cos.GetSupplementCodeSize(), 0);
        std::vector<float> dummy_v(16, 1.0F);
        float out = 0.0F, lb = 0.0F, cip = 0.0F;
        RaBitQFusedIPPrecision prec = RaBitQFusedIPPrecision::INVALID;
        REQUIRE_FALSE(q_cos.EncodeFusedAffineMetadata(dummy_v.data(), ob.data(), sup.data()));
        REQUIRE_FALSE(q_cos.DecodeFusedSplitCode(ob.data(), sup.data(), false, dummy_v.data()));
        REQUIRE_FALSE(q_cos.ComputeFusedAffineFilter(
            dummy_v.data(), nullptr, 0, 0, 0, 0, 0, ob.data(), 1.0F, &out, &lb, &cip, &prec));
        REQUIRE_FALSE(q_cos.ComputeFusedAffineFullWithFilterIP(
            dummy_v.data(), 0, 0, ob.data(), sup.data(), 0.0F, &out));
    }

    SECTION("EncodeExtendRaBitQ all-zero vector and DecodeOneImpl/DecodeBatchImpl paths") {
        constexpr int dim = 16;
        auto vecs = fixtures::generate_vectors(8, dim, false, 53);
        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> q1(
            dim, dim, 32, 1, false, false, allocator.get());
        REQUIRE(q1.TrainImpl(vecs.data(), 8));
        std::vector<uint8_t> codes(2 * q1.GetCodeSize());
        REQUIRE(q1.EncodeBatchImpl(vecs.data(), codes.data(), 2));
        std::vector<float> decoded(2 * dim, 0.0F);
        REQUIRE(q1.DecodeOneImpl(codes.data(), decoded.data()));
        REQUIRE(q1.DecodeBatchImpl(codes.data(), decoded.data(), 2));

        // Multi-bit DecodeOneImpl returns false; EncodeExtendRaBitQ handles all-zero input
        RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR> q4(
            dim,
            dim,
            32,
            4,
            false,
            false,
            allocator.get(),
            RaBitQuantizerParameter::DEFAULT_RABITQ_VERSION,
            RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE,
            1,
            false);
        REQUIRE(q4.TrainImpl(vecs.data(), 8));
        std::vector<float> zeros(dim, 0.0F);
        std::vector<uint8_t> sc(dim, 0);
        float y_norm = 0.0F;
        q4.EncodeExtendRaBitQ(zeros.data(), sc.data(), y_norm);
        REQUIRE(y_norm == Catch::Approx(1.0F));
        std::vector<uint8_t> c4(q4.GetCodeSize());
        REQUIRE(q4.EncodeOneImpl(vecs.data(), c4.data()));
        REQUIRE_FALSE(q4.DecodeOneImpl(c4.data(), decoded.data()));
    }
}
