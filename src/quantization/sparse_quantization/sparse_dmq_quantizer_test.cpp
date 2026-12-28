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

#include "sparse_dmq_quantizer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "storage/serialization_template_test.h"
#include "unittest.h"

namespace vsag {

TEST_CASE("SparseDmqQuantizer basic operations", "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<uint32_t> ids_0{1, 4, 9};
    std::vector<float> values_0{0.0F, 0.5F, 1.0F};
    std::vector<uint32_t> ids_1{1, 4, 9};
    std::vector<float> values_1{1.0F, 0.5F, 0.0F};
    std::vector<SparseVector> vectors{
        {3, ids_0.data(), values_0.data()},
        {3, ids_1.data(), values_1.data()},
    };
    SparseDmqQuantizer quantizer(16, allocator.get());
    REQUIRE(quantizer.TrainImpl(reinterpret_cast<const float*>(vectors.data()), vectors.size()));
    REQUIRE(quantizer.Name() == "dmq8");
    REQUIRE(quantizer.Metric() == MetricType::METRIC_TYPE_IP);

    std::vector<uint8_t> codes(quantizer.GetEncodedSize(vectors[0]));
    REQUIRE(quantizer.EncodeOne(reinterpret_cast<const float*>(&vectors[0]), codes.data()));
    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(reinterpret_cast<const float*>(&vectors[0]));
    float distance = 0.0F;
    computer->ComputeDist(codes.data(), &distance);

    SparseVector decoded;
    REQUIRE(quantizer.DecodeOne(codes.data(), reinterpret_cast<float*>(&decoded)));
    float expected_distance = 1.0F;
    for (uint32_t index = 0; index < decoded.len_; ++index) {
        expected_distance -= decoded.vals_[index] * values_0[index];
    }
    REQUIRE(std::abs(distance - expected_distance) <= 1e-6F);

    std::vector<uint8_t> codes_1(quantizer.GetEncodedSize(vectors[1]));
    REQUIRE(quantizer.EncodeOne(reinterpret_cast<const float*>(&vectors[1]), codes_1.data()));
    SparseVector decoded_1;
    REQUIRE(quantizer.DecodeOne(codes_1.data(), reinterpret_cast<float*>(&decoded_1)));
    float expected_pair_distance = 1.0F;
    for (uint32_t index = 0; index < decoded.len_; ++index) {
        expected_pair_distance -= decoded.vals_[index] * decoded_1.vals_[index];
    }
    REQUIRE(std::abs(quantizer.Compute(codes.data(), codes_1.data()) - expected_pair_distance) <=
            1e-6F);

    std::vector<uint32_t> query_ids{1, 4, 9, std::numeric_limits<uint32_t>::max()};
    std::vector<float> query_values{0.0F, 0.5F, 1.0F, 100.0F};
    SparseVector query{
        static_cast<uint32_t>(query_ids.size()), query_ids.data(), query_values.data()};
    auto unknown_term_computer = quantizer.FactoryComputer();
    unknown_term_computer->SetQuery(reinterpret_cast<const float*>(&query));
    float distance_with_unknown_term = 0.0F;
    unknown_term_computer->ComputeDist(codes.data(), &distance_with_unknown_term);
    REQUIRE(distance_with_unknown_term == distance);

    allocator->Deallocate(decoded.ids_);
    allocator->Deallocate(decoded.vals_);
    allocator->Deallocate(decoded_1.ids_);
    allocator->Deallocate(decoded_1.vals_);

    SparseDmqQuantizer restored(16, allocator.get());
    test_serializion(quantizer, restored);
    auto restored_computer = restored.FactoryComputer();
    restored_computer->SetQuery(reinterpret_cast<const float*>(&vectors[0]));
    float restored_distance = 0.0F;
    restored_computer->ComputeDist(codes.data(), &restored_distance);
    REQUIRE(restored_distance == distance);
}

TEST_CASE("SparseDmqQuantizer encodes inclusive term id limit", "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<uint32_t> ids{16};
    std::vector<float> values{1.0F};
    SparseVector vector{1, ids.data(), values.data()};
    SparseDmqQuantizer quantizer(16, allocator.get());

    REQUIRE(quantizer.TrainImpl(reinterpret_cast<const float*>(&vector), 1));
    std::vector<uint8_t> codes(quantizer.GetEncodedSize(vector));
    REQUIRE(quantizer.EncodeOne(reinterpret_cast<const float*>(&vector), codes.data()));

    SparseVector decoded;
    REQUIRE(quantizer.DecodeOne(codes.data(), reinterpret_cast<float*>(&decoded)));
    REQUIRE(decoded.len_ == 1);
    REQUIRE(decoded.ids_[0] == 16);
    allocator->Deallocate(decoded.ids_);
    allocator->Deallocate(decoded.vals_);

    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(reinterpret_cast<const float*>(&vector));
    float distance = 1.0F;
    computer->ComputeDist(codes.data(), &distance);
    REQUIRE(std::abs(distance) <= 1e-6F);
}

TEST_CASE("SparseDmqQuantizer packs compact term ids by distinct term count",
          "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const std::vector<std::pair<uint32_t, uint32_t>> cases{
        {1, 1}, {2, 1}, {8, 3}, {9, 4}, {16, 4}, {17, 5}};

    for (const auto& [term_count, expected_bits] : cases) {
        std::vector<uint32_t> ids(term_count);
        std::vector<float> values(term_count);
        for (uint32_t index = 0; index < term_count; ++index) {
            ids[index] = std::numeric_limits<uint32_t>::max() - index * 100;
            values[index] = static_cast<float>(index + 1) / term_count;
        }
        SparseVector vector{term_count, ids.data(), values.data()};
        SparseDmqQuantizer quantizer(std::numeric_limits<uint32_t>::max(), allocator.get());

        REQUIRE(quantizer.TrainImpl(reinterpret_cast<const float*>(&vector), 1));
        REQUIRE(quantizer.GetIdBits() == expected_bits);
        REQUIRE(quantizer.GetEncodedSize(vector) ==
                sizeof(SparseDmqQuantizer::EncodedHeader) +
                    (static_cast<uint64_t>(term_count) * expected_bits + 7) / 8 + term_count);

        std::vector<uint8_t> codes(quantizer.GetEncodedSize(vector));
        REQUIRE(quantizer.EncodeOne(reinterpret_cast<const float*>(&vector), codes.data()));
        SparseVector decoded;
        REQUIRE(quantizer.DecodeOne(codes.data(), reinterpret_cast<float*>(&decoded)));
        auto sorted_ids = ids;
        std::sort(sorted_ids.begin(), sorted_ids.end());
        REQUIRE(std::equal(sorted_ids.begin(), sorted_ids.end(), decoded.ids_));
        allocator->Deallocate(decoded.ids_);
        allocator->Deallocate(decoded.vals_);
    }
}

TEST_CASE("SparseDmqQuantizer shares low frequency codebooks", "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<uint32_t> ids_0{1, 2, 3, 5};
    std::vector<float> values_0{0.1F, 0.2F, 0.3F, 0.4F};
    std::vector<uint32_t> ids_1{1, 2, 3, 5};
    std::vector<float> values_1{0.5F, 0.6F, 0.7F, 0.8F};
    std::vector<uint32_t> ids_2{1, 4, 5};
    std::vector<float> values_2{0.9F, 1.0F, 1.1F};
    std::vector<SparseVector> vectors{
        {4, ids_0.data(), values_0.data()},
        {4, ids_1.data(), values_1.data()},
        {3, ids_2.data(), values_2.data()},
    };

    SparseDmqQuantizer shared(10, allocator.get(), 2);
    REQUIRE(shared.TrainImpl(reinterpret_cast<const float*>(vectors.data()), vectors.size()));
    REQUIRE(shared.GetIdBits() == 3);
    REQUIRE(shared.GetCodebookCount() == 3);

    SparseDmqQuantizer disabled(10, allocator.get(), 0);
    REQUIRE(disabled.TrainImpl(reinterpret_cast<const float*>(vectors.data()), vectors.size()));
    REQUIRE(disabled.GetIdBits() == 3);
    REQUIRE(disabled.GetCodebookCount() == 5);

    SparseDmqQuantizer defaults(10, allocator.get());
    REQUIRE(defaults.TrainImpl(reinterpret_cast<const float*>(vectors.data()), vectors.size()));
    REQUIRE(defaults.GetCodebookCount() == 1);

    SparseDmqQuantizer exported(10, allocator.get(), 0);
    exported.ExportModel(shared);
    REQUIRE(exported.GetCodebookCount() == 3);
    REQUIRE(exported.GetSharedCodebookThreshold() == 2);

    SparseDmqQuantizer restored(10, allocator.get(), 0);
    test_serializion(shared, restored);
    REQUIRE(restored.GetCodebookCount() == 3);
    REQUIRE(restored.GetSharedCodebookThreshold() == 2);
    std::vector<uint8_t> codes(shared.GetEncodedSize(vectors[0]));
    REQUIRE(shared.EncodeOne(reinterpret_cast<const float*>(&vectors[0]), codes.data()));
    auto expected_computer = shared.FactoryComputer();
    expected_computer->SetQuery(reinterpret_cast<const float*>(&vectors[2]));
    auto restored_computer = restored.FactoryComputer();
    restored_computer->SetQuery(reinterpret_cast<const float*>(&vectors[2]));
    float expected_distance = 0.0F;
    float restored_distance = 0.0F;
    expected_computer->ComputeDist(codes.data(), &expected_distance);
    restored_computer->ComputeDist(codes.data(), &restored_distance);
    REQUIRE(restored_distance == expected_distance);
}

TEST_CASE("SparseDmqQuantizer matches decoded scores across the byte lookup boundary",
          "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<uint32_t> ids(258);
    std::iota(ids.begin(), ids.end(), 0U);
    std::vector<float> weights(258, 0.25F);
    weights[255] = 0.5F;
    weights[256] = 0.75F;
    uint32_t doc_ids[] = {0, 255, 256, 257};
    float doc_weights[] = {0.25F, 0.5F, 0.875F, 0.125F};
    SparseVector docs[] = {{3, doc_ids, doc_weights}, {4, doc_ids, doc_weights}};
    SparseVector training[] = {{258, ids.data(), weights.data()}, docs[0], docs[1]};

    for (uint32_t threshold : {1U, 3U}) {
        SparseDmqQuantizer model(258, allocator.get(), threshold);
        REQUIRE(model.TrainImpl(reinterpret_cast<const float*>(training), 3));
        REQUIRE(model.GetCodebookCount() == (threshold == 1 ? 5U : 1U));
        for (const auto& doc : docs) {
            std::vector<uint8_t> codes(model.GetEncodedSize(doc));
            REQUIRE(model.EncodeOne(reinterpret_cast<const float*>(&doc), codes.data()));
            SparseVector decoded{};
            REQUIRE(model.DecodeOne(codes.data(), reinterpret_cast<float*>(&decoded)));
            // Queries span [1, length]. ID 0 is a lookup miss and ID 257 is out of range.
            // ID 256 has query position 255, which must not collide with the byte sentinel.
            for (uint32_t length : {0U, 1U, 255U, 256U}) {
                CAPTURE(threshold, doc.len_, length);
                SparseVector query{length, ids.data() + 1, weights.data() + 1};
                auto computer = model.FactoryComputer();
                computer->SetQuery(reinterpret_cast<const float*>(&query));
                float distance = 0.0F;
                computer->ComputeDist(codes.data(), &distance);
                float expected = 1.0F;
                for (uint32_t i = 0; i < decoded.len_; ++i) {
                    const auto id = decoded.ids_[i];
                    if (id > 0 && id <= length) {
                        expected -= weights[id] * decoded.vals_[i];
                    }
                }
                REQUIRE(std::abs(distance - expected) <= 1e-6F);
            }
            allocator->Deallocate(decoded.ids_);
            allocator->Deallocate(decoded.vals_);
        }
    }
}

TEST_CASE("SparseDmqQuantizer resolves collisions in short queries", "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint32_t count = 3 * 4096 + 1;
    std::vector<uint32_t> ids(count);
    for (uint32_t i = 0; i < count; ++i) ids[i] = i * 2;
    ids.back() = std::numeric_limits<uint32_t>::max();
    std::vector<float> weights(count, 0.25F);
    // These four compact IDs share one bucket. The third is absent from the query.
    uint32_t terms[] = {ids[0], ids[4096], ids[8192], ids.back()};
    float values[] = {0.125F, 0.25F, 0.5F, 0.875F};
    SparseVector doc{4, terms, values};
    SparseVector training[] = {{count, ids.data(), weights.data()}, doc};
    for (uint32_t threshold : {1U, 2U}) {
        SparseDmqQuantizer model(ids.back(), allocator.get(), threshold);
        REQUIRE(model.TrainImpl(reinterpret_cast<const float*>(training), 2));
        std::vector<uint8_t> codes(model.GetEncodedSize(doc));
        REQUIRE(model.EncodeOne(reinterpret_cast<const float*>(&doc), codes.data()));
        SparseDmqQuantizer restored(1, allocator.get());
        test_serializion(model, restored);
        SparseVector decoded{};
        REQUIRE(restored.DecodeOne(codes.data(), reinterpret_cast<float*>(&decoded)));
        REQUIRE(decoded.len_ == 4);
        const float expected =
            1.0F - (decoded.vals_[0] + 2 * decoded.vals_[1] + 3 * decoded.vals_[3]);
        // Include misses in the dense and sparse maps. The small-query cutoff
        // counts only matched terms, so the final case switches back to dense lookup.
        for (uint32_t length : {3U, 64U, 65U}) {
            CAPTURE(threshold, length);
            std::vector<uint32_t> query_ids{1, terms[3], 1'000'001, terms[1], terms[0]};
            std::vector<float> query_weights{10, 3, 10, 2, 1};
            for (uint32_t i = 3; i < length; ++i) {
                query_ids.push_back(ids[i]);
                query_weights.push_back(0.125F);
            }
            SparseVector query{length + 2, query_ids.data(), query_weights.data()};
            auto computer = restored.FactoryComputer();
            computer->SetQuery(reinterpret_cast<const float*>(&query));
            float distance = 0.0F;
            computer->ComputeDist(codes.data(), &distance);
            REQUIRE(std::abs(distance - expected) <= 1e-6F);
        }
        allocator->Deallocate(decoded.ids_);
        allocator->Deallocate(decoded.vals_);
    }
}

TEST_CASE("SparseDmqQuantizer serializes empty model metadata", "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    SparseDmqQuantizer empty(1024, allocator.get(), 7);
    SparseDmqQuantizer restored(1, allocator.get(), 0);

    REQUIRE_NOTHROW(test_serializion(empty, restored));
    REQUIRE(restored.GetIdBits() == empty.GetIdBits());
    REQUIRE(restored.GetCodebookCount() == 0);
    REQUIRE(restored.GetSharedCodebookThreshold() == 7);
}

namespace {
std::stringstream
calibration_stream(const char* header) {
    std::stringstream in;
    in << header << ' ';
    for (int i = 0; i < 255; i++) in << i / 320.0 << ' ';
    in << "1 ";
    for (int i = 0; i < 1920; i++) in << "1 ";
    return in;
}
}  // namespace

TEST_CASE("SparseDmqQuantizer retrieval policies preserve an empty vocabulary",
          "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    SparseVector rows[] = {{0, nullptr, nullptr}, {0, nullptr, nullptr}};
    SparseDmqQuantizer model(32, allocator.get(), std::numeric_limits<uint32_t>::max());
    REQUIRE(model.TrainImpl(reinterpret_cast<const float*>(rows), 2));
    REQUIRE(model.GetCodebookCount() == 0);
    const auto size = model.GetEncodedSize(rows[0]);
    const uint64_t offsets[] = {0, size, size * 2};
    std::vector<uint8_t> bytes(offsets[2]);
    std::stringstream malformed;
    REQUIRE_THROWS(model.EncodeRetrievalBatch(rows, 2, offsets, bytes.data(), malformed, "dual"));
    for (const auto* mode : {"uniform", "strict", "dual"}) {
        std::fill(bytes.begin(), bytes.end(), 0xff);
        auto in = calibration_stream("1 0 0");
        model.EncodeRetrievalBatch(rows, 2, offsets, bytes.data(), in, mode);
        SparseDmqQuantizer restored(32, allocator.get());
        test_serializion(model, restored);
        REQUIRE(restored.GetCodebookCount() == 0);
        REQUIRE(SparseDmqQuantizer::GetEncodedLength(bytes.data()) == 0);
        REQUIRE(SparseDmqQuantizer::GetEncodedLength(bytes.data() + size) == 0);
        REQUIRE(restored.ComputeImpl(bytes.data(), bytes.data() + size) == 1.0F);
    }
}

TEST_CASE("SparseDmqQuantizer keeps extreme retrieval scales finite", "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    uint32_t ids[] = {2, 4, 7};
    constexpr float high = std::numeric_limits<float>::max() / 8;
    float weights[] = {0.0F, high, high};
    SparseVector row{3, ids, weights};
    SparseDmqQuantizer model(32, allocator.get(), std::numeric_limits<uint32_t>::max());
    REQUIRE(model.TrainImpl(reinterpret_cast<const float*>(&row), 1));
    const uint64_t offsets[] = {0, model.GetEncodedSize(row)};
    std::vector<uint8_t> bytes(offsets[1]);
    // Compress the first 240 intervals so that fitting both peaks to the
    // body would need a scale greater than FLT_MAX.
    std::stringstream in;
    in << "1 0 16 ";
    for (int i = 0; i <= 240; ++i) in << i / 5000.0F << ' ';
    constexpr float start = 240.0F / 5000.0F;
    for (int i = 1; i <= 15; ++i) in << start + (1 - start) * i / 15 << ' ';
    for (int i = 0; i < 1920; ++i) in << "1 ";
    const auto* policy = GENERATE("strict", "dual");
    model.EncodeRetrievalBatch(&row, 1, offsets, bytes.data(), in, policy);
    float unit = 1.0F;
    SparseVector query{1, ids + 1, &unit};
    auto computer = model.FactoryComputer();
    computer->SetQuery(reinterpret_cast<const float*>(&query));
    float distance = 0.0F;
    computer->ComputeDist(bytes.data(), &distance);
    REQUIRE(std::isfinite(distance));
    REQUIRE(distance == 1.0F - high);
}

TEST_CASE("SparseDmqQuantizer dual reuses a zero-weight slot for a second code",
          "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    uint32_t ids[] = {2, 4, 7, 8, 11, 13};
    // Only 0.875 lies between the last two centers. Two centers can sum to it exactly.
    float weights[] = {0.0F, 0.25F, 0.5F, 0.625F, 0.875F, 1.0F};
    float constant[] = {0.25F, 0.25F, 0.25F, 0.25F, 0.25F, 0.25F};
    SparseVector rows[] = {{6, ids, weights}, {6, ids, constant}};
    SparseDmqQuantizer model(32, allocator.get(), std::numeric_limits<uint32_t>::max());
    REQUIRE(model.TrainImpl(reinterpret_cast<const float*>(rows), 2));
    const auto size = model.GetEncodedSize(rows[0]);
    const uint64_t offsets[] = {0, size, size * 2};
    std::vector<uint8_t> bytes(offsets[2]);
    auto in = calibration_stream("1 0 0");
    model.EncodeRetrievalBatch(rows, 2, offsets, bytes.data(), in, "dual");
    SparseDmqQuantizer restored(32, allocator.get());
    test_serializion(model, restored);
    REQUIRE(SparseDmqQuantizer::GetEncodedLength(bytes.data()) == 6);
    SparseVector decoded{};
    REQUIRE(restored.DecodeOneImpl(bytes.data(), reinterpret_cast<float*>(&decoded)));
    REQUIRE(decoded.len_ == 5);
    float self = 1.0F, other = 1.0F;
    for (uint32_t i = 0; i < decoded.len_; ++i) {
        REQUIRE(decoded.ids_[i] == ids[i + 1]);
        REQUIRE(std::abs(decoded.vals_[i] - weights[i + 1]) < 1e-5F);
        self -= weights[i + 1] * weights[i + 1];
        other -= weights[i + 1] * constant[i + 1];
    }
    allocator->Deallocate(decoded.ids_);
    allocator->Deallocate(decoded.vals_);
    REQUIRE(std::abs(restored.ComputeImpl(bytes.data(), bytes.data()) - self) < 1e-5F);
    REQUIRE(std::abs(restored.ComputeImpl(bytes.data(), bytes.data() + size) - other) < 1e-5F);
    auto computer = restored.FactoryComputer();
    computer->SetQuery(reinterpret_cast<const float*>(rows));
    float distance = 0.0F;
    computer->ComputeDist(bytes.data(), &distance);
    REQUIRE(std::abs(distance - self) < 1e-5F);
}

TEST_CASE("SparseDmqQuantizer retrieval calibration roundtrip", "[ut][SparseDmqQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<uint32_t> ids{2, 7, 8, 13};
    std::vector<float> peak{0.01F, 0.03F, 0.05F, 1.0F}, constant(4, 0.25F);
    std::vector<SparseVector> rows{
        {4, ids.data(), peak.data()}, {4, ids.data(), constant.data()}, {0, nullptr, nullptr}};
    SparseDmqQuantizer model(32, allocator.get(), std::numeric_limits<uint32_t>::max());
    REQUIRE(model.TrainImpl(reinterpret_cast<const float*>(rows.data()), rows.size()));
    std::vector<uint64_t> offsets{0};
    for (const auto& d : rows) offsets.push_back(offsets.back() + model.GetEncodedSize(d));
    REQUIRE(offsets.back() == 46);
    std::vector<uint8_t> bytes(offsets.back());
    std::stringstream malformed("1 0 0");
    REQUIRE_THROWS(model.EncodeRetrievalBatch(
        rows.data(), rows.size(), offsets.data(), bytes.data(), malformed));
    auto in = calibration_stream("12 3 1");
    model.EncodeRetrievalBatch(rows.data(), rows.size(), offsets.data(), bytes.data(), in);
    SparseDmqQuantizer restored(32, allocator.get());
    test_serializion(model, restored);
    REQUIRE(restored.GetCodebookCount() == 1);
    auto computer = restored.FactoryComputer();
    computer->SetQuery(reinterpret_cast<const float*>(rows.data()));
    for (uint32_t i = 0; i < rows.size(); i++) {
        auto* p = bytes.data() + offsets[i];
        float dist = 0, exact = 1;
        computer->ComputeDist(p, &dist);
        for (uint32_t j = 0; j < rows[i].len_; ++j) exact -= peak[j] * rows[i].vals_[j];
        REQUIRE(std::abs(dist - exact) < 0.003F);
    }
    SparseVector decoded{};
    REQUIRE(restored.DecodeOneImpl(bytes.data(), reinterpret_cast<float*>(&decoded)));
    REQUIRE(decoded.len_ == ids.size());
    REQUIRE(std::equal(ids.begin(), ids.end(), decoded.ids_));
    allocator->Deallocate(decoded.ids_);
    allocator->Deallocate(decoded.vals_);
    ids[1] = ids[0];
    std::stringstream duplicate(in.str());
    REQUIRE_THROWS(model.EncodeRetrievalBatch(
        rows.data(), rows.size(), offsets.data(), bytes.data(), duplicate));
    ids[1] = 7;
    peak[0] = std::numeric_limits<float>::quiet_NaN();
    std::stringstream invalid(in.str());
    REQUIRE_THROWS(model.EncodeRetrievalBatch(
        rows.data(), rows.size(), offsets.data(), bytes.data(), invalid));
}

}  // namespace vsag
