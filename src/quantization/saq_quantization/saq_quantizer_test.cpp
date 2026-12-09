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

#include "saq_quantizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "quantization/quantizer_test.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "unittest.h"
#include "vsag_exception.h"

using namespace vsag;

namespace {

std::vector<float>
GenerateAnisotropicData(uint64_t count, uint64_t dim) {
    auto data = fixtures::generate_vectors(count, dim, false, 2026);
    for (uint64_t i = 0; i < count; ++i) {
        for (uint64_t d = 0; d < dim; ++d) {
            const float scale = d < 64 ? 100.0F : (d < 128 ? 1.0F : 0.01F);
            data[i * dim + d] *= scale;
        }
    }
    return data;
}

float
Cosine(const float* left, const float* right, uint64_t dim) {
    float inner = 0.0F;
    float left_norm = 0.0F;
    float right_norm = 0.0F;
    for (uint64_t d = 0; d < dim; ++d) {
        inner += left[d] * right[d];
        left_norm += left[d] * left[d];
        right_norm += right[d] * right[d];
    }
    return inner / std::sqrt(left_norm * right_norm);
}

template <MetricType metric>
void
TestMetricSerialization(const std::vector<float>& data,
                        uint64_t count,
                        uint64_t dim,
                        Allocator* allocator) {
    SAQQuantizer<metric> original(dim, 6.0F, 0, false, allocator);
    SAQQuantizer<metric> restored(dim / 2, 4.0F, 1, true, allocator);
    REQUIRE(original.Train(data.data(), count));

    std::stringstream stream;
    IOStreamWriter writer(stream);
    original.Serialize(writer);
    stream.seekg(0, std::ios::beg);
    IOStreamReader reader(stream);
    restored.Deserialize(reader);

    std::vector<uint8_t> original_code(original.GetCodeSize());
    std::vector<uint8_t> restored_code(restored.GetCodeSize());
    REQUIRE(original.EncodeOne(data.data(), original_code.data()));
    REQUIRE(restored.EncodeOne(data.data(), restored_code.data()));
    REQUIRE(original_code == restored_code);

    auto original_computer = original.FactoryComputer();
    auto restored_computer = restored.FactoryComputer();
    original_computer->SetQuery(data.data() + dim);
    restored_computer->SetQuery(data.data() + dim);
    const float original_distance = original.ComputeDist(*original_computer, original_code.data());
    const float restored_distance = restored.ComputeDist(*restored_computer, restored_code.data());
    REQUIRE(std::isfinite(original_distance));
    REQUIRE(original_distance == restored_distance);
}

template <MetricType metric>
void
TestPairDistanceMatchesDecodedVectors(const std::vector<float>& data,
                                      uint64_t count,
                                      uint64_t dim,
                                      Allocator* allocator) {
    SAQQuantizer<metric> quantizer(dim, 6.0F, 0, true, allocator);
    REQUIRE(quantizer.Train(data.data(), count));

    std::vector<uint8_t> code1(quantizer.GetCodeSize());
    std::vector<uint8_t> code2(quantizer.GetCodeSize());
    std::vector<float> decoded1(dim);
    std::vector<float> decoded2(dim);
    REQUIRE(quantizer.EncodeOne(data.data(), code1.data()));
    REQUIRE(quantizer.EncodeOne(data.data() + dim, code2.data()));
    REQUIRE(quantizer.DecodeOne(code1.data(), decoded1.data()));
    REQUIRE(quantizer.DecodeOne(code2.data(), decoded2.data()));

    float expected = 0.0F;
    if constexpr (metric == MetricType::METRIC_TYPE_L2SQR) {
        for (uint64_t d = 0; d < dim; ++d) {
            const float difference = decoded1[d] - decoded2[d];
            expected += difference * difference;
        }
    } else if constexpr (metric == MetricType::METRIC_TYPE_COSINE) {
        expected = 1.0F - Cosine(decoded1.data(), decoded2.data(), dim);
    } else {
        expected = 1.0F;
        for (uint64_t d = 0; d < dim; ++d) {
            expected -= decoded1[d] * decoded2[d];
        }
    }

    const float actual = quantizer.Compute(code1.data(), code2.data());
    const float tolerance = 1e-3F * std::max(1.0F, std::abs(expected));
    REQUIRE(std::abs(actual - expected) <= tolerance);
}

template <MetricType metric>
void
TestBatchFourDistances(const std::vector<float>& data,
                       uint64_t count,
                       uint64_t dim,
                       uint64_t segment_count,
                       Allocator* allocator) {
    SAQQuantizer<metric> quantizer(dim, 4.0F, segment_count, false, allocator);
    REQUIRE(quantizer.Train(data.data(), count));

    std::vector<uint8_t> codes(4 * quantizer.GetCodeSize());
    for (uint64_t i = 0; i < 4; ++i) {
        REQUIRE(
            quantizer.EncodeOne(data.data() + i * dim, codes.data() + i * quantizer.GetCodeSize()));
    }
    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(data.data() + 4 * dim);
    std::vector<float> scalar(4);
    for (uint64_t i = 0; i < 4; ++i) {
        scalar[i] = quantizer.ComputeDist(*computer, codes.data() + i * quantizer.GetCodeSize());
    }
    std::vector<float> batch(4, std::numeric_limits<float>::quiet_NaN());
    quantizer.ComputeDistsBatch4(*computer,
                                 codes.data(),
                                 codes.data() + quantizer.GetCodeSize(),
                                 codes.data() + 2 * quantizer.GetCodeSize(),
                                 codes.data() + 3 * quantizer.GetCodeSize(),
                                 batch[0],
                                 batch[1],
                                 batch[2],
                                 batch[3]);
    for (uint64_t i = 0; i < 4; ++i) {
        CAPTURE(static_cast<int>(metric), i, dim, segment_count, batch[i], scalar[i]);
        REQUIRE(std::isfinite(batch[i]));
        REQUIRE(std::isfinite(scalar[i]));
        const float tolerance = 1e-5F * std::max(1.0F, std::abs(scalar[i]));
        REQUIRE(std::abs(batch[i] - scalar[i]) <= tolerance);
    }
}

}  // namespace

TEST_CASE("SAQ dynamic segmentation and code budget", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 192;
    constexpr uint64_t count = 256;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = GenerateAnisotropicData(count, dim);
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim, 4.0F, 0, false, allocator.get());

    REQUIRE_THROWS_AS(quantizer.TrainImpl(nullptr, count), VsagException);
    REQUIRE_THROWS_AS(quantizer.TrainImpl(data.data(), 0), VsagException);
    REQUIRE_THROWS_AS(quantizer.TrainImpl(data.data(), 1), VsagException);
    REQUIRE(quantizer.TrainImpl(data.data(), count));
    REQUIRE(quantizer.GetSegments().size() >= 2);
    REQUIRE(quantizer.GetCodeSize() == (dim * 4 + 3 * sizeof(float) * 8) / 8);

    uint64_t covered = 0;
    for (const auto& segment : quantizer.GetSegments()) {
        REQUIRE(segment.begin == covered);
        REQUIRE(segment.bits >= 1);
        REQUIRE(segment.bits <= 13);
        covered += segment.length;
    }
    REQUIRE(covered == dim);
}

TEST_CASE("SAQ operation failures follow their API return contracts", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 32;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 37);
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim, 4.0F, 1, false, allocator.get());
    std::vector<uint8_t> code(quantizer.GetCodeSize());
    std::vector<float> decoded(dim);

    auto require_compute_failure = [&quantizer](const uint8_t* left, const uint8_t* right) {
        try {
            (void)quantizer.Compute(left, right);
            FAIL("invalid SAQ codes were accepted by Compute");
        } catch (const VsagException& error) {
            REQUIRE(error.error_.type == ErrorType::INTERNAL_ERROR);
            REQUIRE(std::string(error.what()) ==
                    "cannot compute distance from untrained or null SAQ codes");
        }
    };

    REQUIRE_FALSE(quantizer.EncodeOne(data.data(), code.data()));
    REQUIRE_FALSE(quantizer.DecodeOne(code.data(), decoded.data()));
    require_compute_failure(code.data(), code.data());

    REQUIRE(quantizer.Train(data.data(), count));
    REQUIRE_FALSE(quantizer.EncodeOne(nullptr, code.data()));
    REQUIRE_FALSE(quantizer.EncodeOne(data.data(), nullptr));
    REQUIRE_FALSE(quantizer.DecodeOne(nullptr, decoded.data()));
    REQUIRE_FALSE(quantizer.DecodeOne(code.data(), nullptr));
    require_compute_failure(nullptr, code.data());
    require_compute_failure(code.data(), nullptr);
}

TEST_CASE("SAQ fixed segmentation preserves self distance", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 128;
    constexpr uint64_t count = 128;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 47);
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim, 4.0F, 2, false, allocator.get());
    REQUIRE(quantizer.Train(data.data(), count));
    REQUIRE(quantizer.GetSegments().size() == 2);
    std::vector<uint8_t> code(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(data.data(), code.data()));
    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(data.data());
    REQUIRE(std::abs(quantizer.ComputeDist(*computer, code.data())) < 1e-3F);
}

TEST_CASE("SAQ preserves small nonzero inner products", "[ut][SAQQuantizer]") {
    const float scale = GENERATE(1e-10F, 1e-6F, 1.0F);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    SAQQuantizer<MetricType::METRIC_TYPE_IP> quantizer(1, 4.0F, 1, false, allocator.get());
    const std::vector<float> data{scale, -scale};
    REQUIRE(quantizer.Train(data.data(), data.size()));
    const float query = 1.0F / scale;
    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(&query);
    std::vector<uint8_t> code(quantizer.GetCodeSize());
    for (const float value : {scale, -scale, 0.0F}) {
        CAPTURE(scale, value);
        float decoded = 0.0F;
        REQUIRE(quantizer.EncodeOne(&value, code.data()));
        REQUIRE(quantizer.DecodeOne(code.data(), &decoded));
        REQUIRE(std::abs(decoded - value) <= scale * 1e-5F);
        REQUIRE(std::abs(quantizer.ComputeDist(*computer, code.data()) - (1.0F - value * query)) <=
                1e-5F);
    }
}

TEMPLATE_TEST_CASE_SIG("SAQ allocation retains uncentered mean energy",
                       "[ut][SAQQuantizer]",
                       ((MetricType metric), metric),
                       MetricType::METRIC_TYPE_IP,
                       MetricType::METRIC_TYPE_COSINE) {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 16;
    const uint64_t segment_count = GENERATE(0, 1);
    const float perturbation = GENERATE(0.0F, 1e-5F);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<float> data(count * dim, 0.0F);
    for (uint64_t i = 0; i < count; ++i) {
        data[i * dim] = 1.0F;
        data[i * dim + 1] = i % 2 == 0 ? perturbation : -perturbation;
    }
    SAQQuantizer<metric> quantizer(dim, 8.0F, segment_count, false, allocator.get());
    REQUIRE(quantizer.Train(data.data(), count));
    REQUIRE(quantizer.GetSegments().size() == 1);
    REQUIRE(quantizer.GetSegments()[0].bits == 8);

    std::vector<uint8_t> code(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(data.data(), code.data()));
    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(data.data());
    REQUIRE(std::abs(quantizer.ComputeDist(*computer, code.data())) < 1e-3F);
}

TEST_CASE("SAQ supports metrics and serialization", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 96;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 11);

    TestMetricSerialization<MetricType::METRIC_TYPE_L2SQR>(data, count, dim, allocator.get());
    TestMetricSerialization<MetricType::METRIC_TYPE_IP>(data, count, dim, allocator.get());
    TestMetricSerialization<MetricType::METRIC_TYPE_COSINE>(data, count, dim, allocator.get());
}

TEST_CASE("SAQ random rotations are reproducible", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 127;
    constexpr uint64_t count = 96;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 19);
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> first(dim, 4.0F, 0, true, allocator.get());
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> second(dim, 4.0F, 0, true, allocator.get());

    REQUIRE(first.Train(data.data(), count));
    REQUIRE(second.Train(data.data(), count));
    REQUIRE(first.GetSegments().size() == second.GetSegments().size());
    std::vector<uint8_t> first_code(first.GetCodeSize());
    std::vector<uint8_t> second_code(second.GetCodeSize());
    REQUIRE(first.EncodeOne(data.data(), first_code.data()));
    REQUIRE(second.EncodeOne(data.data(), second_code.data()));
    REQUIRE(first_code == second_code);
}

TEST_CASE("SAQ computes code-pair distance in the orthogonal projection space",
          "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 127;
    constexpr uint64_t count = 96;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 29);

    TestPairDistanceMatchesDecodedVectors<MetricType::METRIC_TYPE_L2SQR>(
        data, count, dim, allocator.get());
    TestPairDistanceMatchesDecodedVectors<MetricType::METRIC_TYPE_IP>(
        data, count, dim, allocator.get());
    TestPairDistanceMatchesDecodedVectors<MetricType::METRIC_TYPE_COSINE>(
        data, count, dim, allocator.get());
}

TEST_CASE("SAQ cosine uses finite zero-norm and consistent code/query semantics",
          "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 96;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 211);
    std::fill(data.begin(), data.begin() + dim, 0.0F);
    SAQQuantizer<MetricType::METRIC_TYPE_COSINE> quantizer(dim, 1.0F, 1, true, allocator.get());
    REQUIRE(quantizer.Train(data.data(), count));

    std::vector<uint8_t> zero_code(quantizer.GetCodeSize());
    std::vector<uint8_t> first_code(quantizer.GetCodeSize());
    std::vector<uint8_t> second_code(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(data.data(), zero_code.data()));
    REQUIRE(quantizer.EncodeOne(data.data() + dim, first_code.data()));
    REQUIRE(quantizer.EncodeOne(data.data() + 2 * dim, second_code.data()));

    for (const float distance : {quantizer.Compute(zero_code.data(), zero_code.data()),
                                 quantizer.Compute(zero_code.data(), first_code.data()),
                                 quantizer.Compute(first_code.data(), zero_code.data())}) {
        REQUIRE(std::isfinite(distance));
        REQUIRE(std::abs(distance - 1.0F) <= 1e-6F);
    }

    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(data.data());
    const float zero_query_distance = quantizer.ComputeDist(*computer, first_code.data());
    REQUIRE(std::isfinite(zero_query_distance));
    REQUIRE(std::abs(zero_query_distance - 1.0F) <= 1e-6F);

    std::vector<float> decoded_first(dim);
    REQUIRE(quantizer.DecodeOne(first_code.data(), decoded_first.data()));
    computer->SetQuery(decoded_first.data());
    const float query_to_code_distance = quantizer.ComputeDist(*computer, second_code.data());
    const float code_to_code_distance = quantizer.Compute(first_code.data(), second_code.data());
    REQUIRE(std::isfinite(query_to_code_distance));
    REQUIRE(std::abs(query_to_code_distance - code_to_code_distance) <= 1e-4F);

    computer->SetQuery(data.data());
    float batch_distances[4]{};
    quantizer.ComputeDistsBatch4(*computer,
                                 zero_code.data(),
                                 first_code.data(),
                                 second_code.data(),
                                 zero_code.data(),
                                 batch_distances[0],
                                 batch_distances[1],
                                 batch_distances[2],
                                 batch_distances[3]);
    for (const float distance : batch_distances) {
        REQUIRE(std::isfinite(distance));
        REQUIRE(std::abs(distance - 1.0F) <= 1e-6F);
    }

    std::vector<std::vector<float>> non_finite_vectors(3, std::vector<float>(dim, 1.0F));
    non_finite_vectors[0][0] = std::numeric_limits<float>::quiet_NaN();
    non_finite_vectors[1][0] = std::numeric_limits<float>::infinity();
    non_finite_vectors[2][0] = -std::numeric_limits<float>::infinity();
    for (uint64_t i = 0; i < non_finite_vectors.size(); ++i) {
        CAPTURE(i);
        std::vector<uint8_t> code(quantizer.GetCodeSize());
        REQUIRE(quantizer.EncodeOne(non_finite_vectors[i].data(), code.data()));
        REQUIRE(code == zero_code);
        REQUIRE(std::isfinite(quantizer.Compute(code.data(), first_code.data())));

        computer->SetQuery(non_finite_vectors[i].data());
        const float query_distance = quantizer.ComputeDist(*computer, first_code.data());
        REQUIRE(std::isfinite(query_distance));
        REQUIRE(std::abs(query_distance - zero_query_distance) <= 1e-6F);
    }
}

TEST_CASE("SAQ cosine preserves finite vector directions", "[ut][SAQQuantizer][saq_cosine_scale]") {
    const uint64_t dim = GENERATE(1, 3, 64);
    const uint64_t count = 2 * dim;
    const bool random_rotation = GENERATE(false, true);
    const bool dense = GENERATE(false, true);
    const float scale = GENERATE(std::ldexp(1.0F, -20),
                                 std::ldexp(1.0F, -40),
                                 1e-30F,
                                 1e20F,
                                 std::numeric_limits<float>::min(),
                                 std::numeric_limits<float>::denorm_min(),
                                 std::numeric_limits<float>::max());
    CAPTURE(dim, random_rotation, dense, scale);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<float> data(count * dim, 0.0F);
    for (uint64_t i = 0; i < count; ++i) {
        if (dense) {
            std::fill_n(data.data() + i * dim, dim, i < dim ? -1.0F : 1.0F);
        }
        data[i * dim + i % dim] = i < dim ? 1.0F : -1.0F;
    }
    auto scaled = data;
    for (auto& value : scaled) {
        value *= scale;
    }
    SAQQuantizer<MetricType::METRIC_TYPE_COSINE> quantizer(
        dim, 4.0F, 1, random_rotation, allocator.get());
    REQUIRE(quantizer.Train(data.data(), count));
    std::vector<uint8_t> code(quantizer.GetCodeSize());
    std::vector<uint8_t> scaled_code(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(data.data(), code.data()));
    REQUIRE(quantizer.EncodeOne(scaled.data(), scaled_code.data()));
    CHECK(std::equal(scaled_code.begin(), scaled_code.end(), code.begin()));
    CHECK(std::abs(quantizer.Compute(code.data(), scaled_code.data())) < 1e-5F);

    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(data.data());
    const float reference = quantizer.ComputeDist(*computer, code.data());
    computer->SetQuery(scaled.data());
    CHECK(std::abs(quantizer.ComputeDist(*computer, code.data()) - reference) < 1e-5F);
    float distances[4]{};
    quantizer.ComputeDistsBatch4(*computer,
                                 code.data(),
                                 code.data(),
                                 code.data(),
                                 code.data(),
                                 distances[0],
                                 distances[1],
                                 distances[2],
                                 distances[3]);
    for (const float distance : distances) {
        CHECK(std::abs(distance - reference) < 1e-5F);
    }

    SAQQuantizer<MetricType::METRIC_TYPE_COSINE> scaled_training(
        dim, 4.0F, 1, random_rotation, allocator.get());
    REQUIRE(scaled_training.Train(scaled.data(), count));
    REQUIRE(scaled_training.EncodeOne(data.data(), scaled_code.data()));
    CHECK(std::equal(scaled_code.begin(), scaled_code.end(), code.begin()));
}

TEMPLATE_TEST_CASE_SIG("SAQ untrained state round trips and remains trainable",
                       "[ut][SAQQuantizer][saq_empty_state]",
                       ((MetricType metric), metric),
                       MetricType::METRIC_TYPE_L2SQR,
                       MetricType::METRIC_TYPE_IP,
                       MetricType::METRIC_TYPE_COSINE) {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 32;
    const bool random_rotation = GENERATE(false, true);
    const uint64_t segment_count = GENERATE(0, 1);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 251);
    SAQQuantizer<metric> original(dim, 4.0F, segment_count, random_rotation, allocator.get());
    SAQQuantizer<metric> restored(dim / 2, 6.0F, 1, not random_rotation, allocator.get());
    REQUIRE(restored.Train(data.data(), count));
    REQUIRE_FALSE(restored.GetSegments().empty());

    std::stringstream stream;
    IOStreamWriter writer(stream);
    original.Serialize(writer);
    IOStreamReader reader(stream);
    REQUIRE_NOTHROW(restored.Deserialize(reader));
    CHECK(restored.GetDim() == dim);
    CHECK(restored.GetCodeSize() == original.GetCodeSize());
    CHECK(restored.GetQueryCodeSize() == original.GetQueryCodeSize());
    CHECK(restored.GetSegments().empty());
    std::stringstream round_trip;
    IOStreamWriter round_trip_writer(round_trip);
    restored.Serialize(round_trip_writer);
    CHECK(round_trip.str() == stream.str());

    std::vector<uint8_t> code(restored.GetCodeSize());
    std::vector<float> decoded(dim);
    CHECK_FALSE(restored.EncodeOne(data.data(), code.data()));
    CHECK_FALSE(restored.DecodeOne(code.data(), decoded.data()));
    auto computer = restored.FactoryComputer();
    REQUIRE_THROWS_AS(computer->SetQuery(data.data()), VsagException);

    REQUIRE(original.Train(data.data(), count));
    REQUIRE(restored.Train(data.data(), count));
    std::vector<uint8_t> expected(original.GetCodeSize());
    REQUIRE(original.EncodeOne(data.data(), expected.data()));
    REQUIRE(restored.EncodeOne(data.data(), code.data()));
    CHECK(code == expected);
    auto original_computer = original.FactoryComputer();
    original_computer->SetQuery(data.data() + dim);
    computer->SetQuery(data.data() + dim);
    CHECK(restored.ComputeDist(*computer, code.data()) ==
          original.ComputeDist(*original_computer, expected.data()));
}

TEST_CASE("SAQ rejects inconsistent untrained serialized state",
          "[ut][SAQQuantizer][saq_empty_state]") {
    constexpr uint64_t dim = 64;
    const auto corrupt_field = GENERATE("projection", "mean", "segments", "trained", "budget");
    CAPTURE(corrupt_field);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> restored(dim, 4.0F, 1, false, allocator.get());
    const std::string field(corrupt_field);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    StreamWriter::WriteObj(writer, dim);
    StreamWriter::WriteObj(writer, MetricType::METRIC_TYPE_L2SQR);
    StreamWriter::WriteObj(writer, restored.GetCodeSize());
    StreamWriter::WriteObj(writer, field == "trained");
    StreamWriter::WriteObj(writer, uint32_t{1});
    StreamWriter::WriteObj(writer, 4.0F);
    StreamWriter::WriteObj(writer, uint64_t{1});
    StreamWriter::WriteObj(writer, false);
    StreamWriter::WriteObj(writer, restored.GetCodeSize() * 8 + (field == "budget" ? 8 : 0));
    std::vector<float> projection(field == "projection" ? dim * dim : 0, 0.0F);
    std::vector<float> mean(field == "mean" ? dim : 0, 0.0F);
    StreamWriter::WriteVector(writer, projection);
    StreamWriter::WriteVector(writer, mean);
    StreamWriter::WriteObj(writer, uint64_t{field == "segments" ? 1U : 0U});
    if (field == "segments") {
        StreamWriter::WriteObj(writer, uint64_t{0});
        StreamWriter::WriteObj(writer, dim);
        StreamWriter::WriteObj(writer, uint64_t{4});
    }
    IOStreamReader reader(stream);
    REQUIRE_THROWS_AS(restored.Deserialize(reader), VsagException);
}

TEST_CASE("SAQ cosine code-pair distance uses stored reconstructed norms", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 96;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 229);
    SAQQuantizer<MetricType::METRIC_TYPE_COSINE> quantizer(dim, 4.0F, 1, false, allocator.get());
    REQUIRE(quantizer.Train(data.data(), count));
    REQUIRE(quantizer.GetSegments().size() == 1);

    std::vector<uint8_t> first_code(quantizer.GetCodeSize());
    std::vector<uint8_t> second_code(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(data.data(), first_code.data()));
    REQUIRE(quantizer.EncodeOne(data.data() + dim, second_code.data()));

    const float baseline = quantizer.Compute(first_code.data(), second_code.data());
    const uint64_t norm_offset = quantizer.GetSegments()[0].metadata_offset + sizeof(float);
    float stored_norm = 0.0F;
    std::memcpy(&stored_norm, first_code.data() + norm_offset, sizeof(float));
    REQUIRE(stored_norm > 0.0F);
    stored_norm *= 4.0F;
    std::memcpy(first_code.data() + norm_offset, &stored_norm, sizeof(float));

    const float scaled = quantizer.Compute(first_code.data(), second_code.data());
    const float expected = 1.0F - (1.0F - baseline) / 2.0F;
    REQUIRE(std::abs(scaled - expected) <= 1e-6F);
}

TEST_CASE("SAQ rejects a serialized rotation with the wrong dimensions", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 32;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 223);
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> original(dim, 4.0F, 1, true, allocator.get());
    REQUIRE(original.Train(data.data(), count));

    std::stringstream stream;
    IOStreamWriter writer(stream);
    original.Serialize(writer);
    std::string serialized = stream.str();
    const uint64_t matrix_elements = dim * dim;
    const uint64_t matrix_bytes = matrix_elements * sizeof(float);
    REQUIRE(serialized.size() >= matrix_bytes + sizeof(uint64_t));
    const uint64_t matrix_size_offset = serialized.size() - matrix_bytes - sizeof(uint64_t);
    const uint64_t malformed_elements = matrix_elements - 1;
    std::memcpy(
        serialized.data() + matrix_size_offset, &malformed_elements, sizeof(malformed_elements));

    std::stringstream malformed_stream(serialized);
    IOStreamReader reader(malformed_stream);
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> restored(dim, 4.0F, 1, true, allocator.get());
    REQUIRE_THROWS_AS(restored.Deserialize(reader), VsagException);
}

TEST_CASE("SAQ rejects an unsupported serialization version", "[ut][SAQQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(64, 4.0F, 1, false, allocator.get());
    std::stringstream stream;
    IOStreamWriter writer(stream);
    const uint32_t unsupported_version = 0;
    StreamWriter::WriteObj(writer, unsupported_version);
    stream.seekg(0, std::ios::beg);
    IOStreamReader reader(stream);
    try {
        quantizer.DeserializeImpl(reader);
        FAIL("unsupported SAQ version was accepted");
    } catch (const VsagException& error) {
        REQUIRE(error.error_.type == ErrorType::INVALID_ARGUMENT);
        REQUIRE(std::string(error.what()) == "unsupported SAQ serialization version");
    }
}

TEST_CASE("SAQ rejects non-finite serialized PCA coefficients", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 32;
    const bool corrupt_mean = GENERATE(false, true);
    const float invalid_value = GENERATE(std::numeric_limits<float>::quiet_NaN(),
                                         std::numeric_limits<float>::infinity(),
                                         -std::numeric_limits<float>::infinity());
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 223);
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> original(dim, 4.0F, 1, false, allocator.get());
    REQUIRE(original.Train(data.data(), count));
    std::stringstream stream;
    IOStreamWriter writer(stream);
    original.Serialize(writer);

    // Read the serialized header to locate either PCA vector without relying on byte offsets.
    IOStreamReader header(stream);
    uint64_t stored_dim = 0;
    MetricType stored_metric;
    uint64_t code_size = 0;
    bool trained = false;
    uint32_t version = 0;
    float avg_bits = 0.0F;
    uint64_t segment_count = 0;
    bool random_rotation = false;
    uint64_t budget_bits = 0;
    StreamReader::ReadObj(header, stored_dim);
    StreamReader::ReadObj(header, stored_metric);
    StreamReader::ReadObj(header, code_size);
    StreamReader::ReadObj(header, trained);
    StreamReader::ReadObj(header, version);
    StreamReader::ReadObj(header, avg_bits);
    StreamReader::ReadObj(header, segment_count);
    StreamReader::ReadObj(header, random_rotation);
    StreamReader::ReadObj(header, budget_bits);
    if (corrupt_mean) {
        std::vector<float> matrix;
        StreamReader::ReadVector(header, matrix);
        REQUIRE(matrix.size() == dim * dim);
    }
    uint64_t vector_size = 0;
    StreamReader::ReadObj(header, vector_size);
    REQUIRE(vector_size == (corrupt_mean ? dim : dim * dim));
    std::string serialized = stream.str();
    std::memcpy(serialized.data() + header.GetCursor(), &invalid_value, sizeof(invalid_value));

    std::stringstream malformed_stream(serialized);
    IOStreamReader reader(malformed_stream);
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> restored(dim, 4.0F, 1, false, allocator.get());
    try {
        restored.Deserialize(reader);
        FAIL("non-finite SAQ PCA state was accepted");
    } catch (const VsagException& error) {
        REQUIRE(error.error_.type == ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("SAQ L2 projection restores the training mean", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 128;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 113);
    for (uint64_t i = 0; i < data.size(); ++i) {
        data[i] = data[i] * static_cast<float>(i % dim + 1) + 1'000.0F;
    }

    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim, 8.0F, 1, false, allocator.get());
    REQUIRE(quantizer.Train(data.data(), count));

    std::vector<uint8_t> code(quantizer.GetCodeSize());
    std::vector<float> decoded(dim);
    REQUIRE(quantizer.EncodeOne(data.data(), code.data()));
    REQUIRE(quantizer.DecodeOne(code.data(), decoded.data()));
    double mean_absolute_error = 0.0;
    for (uint64_t d = 0; d < dim; ++d) {
        mean_absolute_error += std::abs(decoded[d] - data[d]);
    }
    mean_absolute_error /= static_cast<double>(dim);
    REQUIRE(mean_absolute_error < 1.0);
}

TEST_CASE("SAQ progressive L2 distance stops above threshold", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 192;
    constexpr uint64_t count = 128;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = GenerateAnisotropicData(count, dim);
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim, 4.0F, 0, false, allocator.get());
    REQUIRE(quantizer.Train(data.data(), count));

    std::vector<uint8_t> code(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(data.data(), code.data()));
    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(data.data() + dim);
    float distance = 0.0F;
    REQUIRE(quantizer.ComputeDistWithThreshold(*computer, code.data(), 0.0F, &distance));
    REQUIRE(distance > 0.0F);
}

TEST_CASE("SAQ byte-aligns non-integral record budgets", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 127;
    constexpr uint64_t count = 32;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 83);
    SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim, 3.5F, 0, false, allocator.get());

    REQUIRE(quantizer.GetCodeSize() == 68);
    REQUIRE(quantizer.Train(data.data(), count));
    std::vector<uint8_t> code(quantizer.GetCodeSize());
    REQUIRE(quantizer.EncodeOne(data.data(), code.data()));
}

TEST_CASE("SAQ packs every supported scalar bit width", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 32;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 97);

    for (uint64_t bits = 1; bits <= 8; ++bits) {
        SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(
            dim, static_cast<float>(bits), 1, false, allocator.get());
        REQUIRE(quantizer.Train(data.data(), count));
        REQUIRE(quantizer.GetSegments().size() == 1);
        REQUIRE(quantizer.GetSegments()[0].bits == bits);

        std::vector<uint8_t> code(quantizer.GetCodeSize());
        std::vector<float> decoded(dim);
        REQUIRE(quantizer.EncodeOne(data.data(), code.data()));
        REQUIRE(quantizer.DecodeOne(code.data(), decoded.data()));
        REQUIRE(std::all_of(
            decoded.begin(), decoded.end(), [](float value) { return std::isfinite(value); }));

        auto computer = quantizer.FactoryComputer();
        computer->SetQuery(data.data());
        REQUIRE(std::abs(quantizer.ComputeDist(*computer, code.data())) < 1e-3F);
    }
}

TEST_CASE("SAQ packs trained segment widths from 9 through 13 bits", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 128;
    constexpr uint64_t count = 256;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr double pi = 3.14159265358979323846;

    for (uint64_t target_bits = 9; target_bits <= 13; ++target_bits) {
        const uint64_t other_bits = 15 - target_bits;
        const float scale = std::pow(2.0F, static_cast<float>(target_bits - other_bits) / 2.0F);
        std::vector<float> data(count * dim);
        for (uint64_t i = 0; i < count; ++i) {
            // Orthogonal columns keep the two variance groups independent after PCA.
            for (uint64_t d = 0; d < dim; ++d) {
                const double value = std::cos(pi * (i + 0.5) * (d + 1) / count);
                data[i * dim + d] = static_cast<float>(value) * (d < dim / 2 ? scale : 1.0F);
            }
        }

        SAQQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim, 8.0F, 2, false, allocator.get());
        REQUIRE(quantizer.Train(data.data(), count));
        REQUIRE(quantizer.GetSegments().size() == 2);
        REQUIRE(quantizer.GetSegments()[0].bits == target_bits);
        REQUIRE(quantizer.GetSegments()[1].bits == other_bits);

        std::vector<uint8_t> code1(quantizer.GetCodeSize());
        std::vector<uint8_t> code2(quantizer.GetCodeSize());
        std::vector<float> decoded1(dim);
        std::vector<float> decoded2(dim);
        REQUIRE(quantizer.EncodeOne(data.data(), code1.data()));
        REQUIRE(quantizer.EncodeOne(data.data() + dim, code2.data()));
        REQUIRE(quantizer.DecodeOne(code1.data(), decoded1.data()));
        REQUIRE(quantizer.DecodeOne(code2.data(), decoded2.data()));
        REQUIRE(std::all_of(
            decoded1.begin(), decoded1.end(), [](float value) { return std::isfinite(value); }));
        float decoded_distance = 0.0F;
        for (uint64_t d = 0; d < dim; ++d) {
            const float difference = decoded1[d] - decoded2[d];
            decoded_distance += difference * difference;
        }
        const float actual_distance = quantizer.Compute(code1.data(), code2.data());
        const float tolerance = 1e-3F * std::max(1.0F, decoded_distance);
        REQUIRE(std::abs(actual_distance - decoded_distance) <= tolerance);
    }
}

TEST_CASE("SAQ batch-four distances match scalar distances", "[ut][SAQQuantizer]") {
    constexpr uint64_t dim = 128;
    constexpr uint64_t count = 64;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto data = fixtures::generate_vectors(count, dim, false, 131);
    TestBatchFourDistances<MetricType::METRIC_TYPE_L2SQR>(data, count, dim, 1, allocator.get());
    TestBatchFourDistances<MetricType::METRIC_TYPE_IP>(data, count, dim, 1, allocator.get());
    TestBatchFourDistances<MetricType::METRIC_TYPE_COSINE>(data, count, dim, 1, allocator.get());

    constexpr uint64_t tail_dim = 103;
    auto tail_data = fixtures::generate_vectors(count, tail_dim, false, 131);
    TestBatchFourDistances<MetricType::METRIC_TYPE_L2SQR>(
        tail_data, count, tail_dim, 2, allocator.get());
    TestBatchFourDistances<MetricType::METRIC_TYPE_IP>(
        tail_data, count, tail_dim, 2, allocator.get());
    TestBatchFourDistances<MetricType::METRIC_TYPE_COSINE>(
        tail_data, count, tail_dim, 2, allocator.get());
}
