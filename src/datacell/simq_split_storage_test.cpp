// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#include "datacell/simq_split_storage.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>

#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "io/buffer_io/buffer_io_parameter.h"
#include "io/memory_io/memory_io_parameter.h"
#include "quantization/rabitq_quantization/rabitq_quantizer.h"
#include "storage/serialization.h"
#include "unittest.h"

namespace vsag {
TEST_CASE("SIMQ split storage multi-token batch and roundtrip", "[ut][SIMQSplitStorage]") {
    constexpr uint64_t dim = 256;
    const auto filter_bits = GENERATE(1, 2, 3, 4);
    const RaBitQSplitConfig config{true, filter_bits, 8 - filter_bits};
    CAPTURE(filter_bits);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = dim;
    fixtures::TempDir temp_dir("simq_split_storage");
    IOParamPtr param;
    IOParamPtr restored_param;
    SECTION("memory supplements") {
        param = std::make_shared<MemoryIOParameter>();
        restored_param = std::make_shared<MemoryIOParameter>();
    }
    SECTION("buffered file supplements") {
        auto build_param = std::make_shared<BufferIOParameter>();
        build_param->path_ = temp_dir.GenerateRandomFile(false);
        param = build_param;
        auto load_param = std::make_shared<BufferIOParameter>();
        load_param->path_ = temp_dir.GenerateRandomFile(false);
        restored_param = load_param;
    }
    if (auto disk = std::dynamic_pointer_cast<BufferIOParameter>(param)) {
        // Simulate reusing a supplement file from a previous, larger index.
        std::ofstream old_file(disk->path_, std::ios::binary);
        const std::vector<char> stale_payload(1U << 20U, 'x');
        old_file.write(stale_payload.data(), static_cast<std::streamsize>(stale_payload.size()));
        REQUIRE(old_file.good());
    }
    auto storage = MakeSIMQSplitStorage(param, common, config);
    std::vector<float> base(12 * dim);
    std::vector<float> queries(9 * dim);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal(0, 0.0625F);
    for (auto& v : base) {
        v = normal(rng);
    }
    for (auto& v : queries) {
        v = normal(rng);
    }
    storage->Train(base.data(), 12);
    std::vector<MultiVector> docs(3);
    docs[0].len_ = 2;
    docs[0].vectors_ = base.data();
    docs[1].len_ = 7;
    docs[1].vectors_ = base.data() + 2 * dim;
    docs[2].len_ = 3;
    docs[2].vectors_ = base.data() + 9 * dim;
    storage->BatchInsertVector(docs.data(), 3, nullptr);
    REQUIRE(storage->TotalCount() == 3);
    MultiVector query;
    query.len_ = 9;
    query.vectors_ = queries.data();
    std::vector<InnerIdType> ids{2, 0, 1, 2};
    std::vector<float> distances(ids.size());
    std::vector<float> bounds(ids.size());
    std::vector<float> restored_distances(ids.size());
    auto computer = storage->FactoryComputer(&query);
    storage->Query(distances.data(), computer, ids.data(), ids.size());
    storage->QueryLowerBounds(bounds.data(), computer, ids.data(), ids.size());
    // Single-token queries never take the shared decode path.
    std::vector<float> expected(ids.size(), 0.0F);
    for (uint32_t i = 0; i < query.len_; ++i) {
        MultiVector row;
        row.len_ = 1;
        row.vectors_ = queries.data() + i * dim;
        std::vector<float> partial(ids.size());
        storage->Query(partial.data(), storage->FactoryComputer(&row), ids.data(), ids.size());
        for (uint64_t j = 0; j < ids.size(); ++j) {
            expected[j] += partial[j];
        }
    }
    // Fast-math may reassociate the batched and single-row reductions differently.
    for (uint64_t j = 0; j < ids.size(); ++j) {
        CAPTURE(j);
        REQUIRE(std::abs(expected[j] - distances[j]) < 1e-5F);
    }
    REQUIRE(distances[0] == distances[3]);
    REQUIRE(bounds[0] == bounds[3]);

    std::stringstream stream;
    IOStreamWriter writer(stream);
    storage->Serialize(writer);
    // Recover exactly the same trained model from the component prefix.
    stream.seekg(0);
    IOStreamReader reader(stream);
    InnerIdType count;
    InnerIdType capacity;
    uint32_t code_size;
    StreamReader::ReadObj(reader, count);
    StreamReader::ReadObj(reader, capacity);
    StreamReader::ReadObj(reader, code_size);
    REQUIRE(count == 3);
    REQUIRE(code_size == dim * sizeof(float));
    RaBitQuantizer<MetricType::METRIC_TYPE_IP> quant(
        dim, dim, 32, 8, true, false, allocator.get(), "split", 1.9F, filter_bits);
    quant.Deserialize(reader);
    REQUIRE(quant.FilterBits() == filter_bits);
    REQUIRE(quant.ReorderBits() == 8 - filter_bits);
    uint32_t violations = 0;
    std::vector<uint8_t> full(quant.GetCodeSize());
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto& doc = docs[ids[i]];
        float total = 0;
        for (uint32_t j = 0; j < query.len_; ++j) {
            auto q = quant.FactoryComputer();
            q->SetQuery(query.vectors_ + j * dim);
            float minimum = std::numeric_limits<float>::max();
            for (uint32_t k = 0; k < doc.len_; ++k) {
                REQUIRE(quant.EncodeOne(doc.vectors_ + k * dim, full.data()));
                float d;
                q->ComputeDist(full.data(), &d);
                minimum = std::min(minimum, d);
            }
            total += minimum;
        }
        REQUIRE(std::abs(total - distances[i]) < 1e-4F);
        if (bounds[i] > distances[i]) {
            ++violations;
        }
    }
    INFO("Probabilistic RaBitQ document-bound violations: " << violations << "/" << ids.size());
    // This bound is probabilistic, so report violations rather than claiming deterministic safety.
    REQUIRE(std::all_of(
        bounds.begin(), bounds.end(), [](float bound) { return IsFiniteRaBitQValue(bound); }));
    // Recreate the stream reader to reset both its cursor and underlying stream.
    stream.seekg(0);
    IOStreamReader restored_reader(stream);
    auto restored = MakeSIMQSplitStorage(restored_param, common, config);
    restored->Deserialize(restored_reader);
    restored->Query(
        restored_distances.data(), restored->FactoryComputer(&query), ids.data(), ids.size());
    REQUIRE(restored_distances == distances);
    REQUIRE_THROWS(restored->AcquireCodesById(0));
    INFO("Resident memory estimate: " << restored->GetMemoryUsage());

    // Native IP metric must score zero query as 1 per query token.
    std::fill(queries.begin(), queries.end(), 0.0F);
    restored->Query(
        restored_distances.data(), restored->FactoryComputer(&query), ids.data(), ids.size());
    for (float d : restored_distances) {
        REQUIRE(d == static_cast<float>(query.len_));
    }
    queries[0] = std::numeric_limits<float>::quiet_NaN();
    REQUIRE_THROWS(restored->FactoryComputer(&query));
    query.len_ = 0;
    REQUIRE_THROWS(restored->FactoryComputer(&query));
}
TEST_CASE("SIMQ split storage preserves small nonzero IP scores", "[ut][SIMQSplitStorage]") {
    constexpr uint64_t dim = 128;
    const auto filter_bits = GENERATE(1, 2, 3, 4);
    const auto magnitude = GENERATE(0.01F, 1e-4F, 5e-6F, 1e-6F, 0.0F);
    const auto direction = GENERATE(-1.0F, 1.0F);
    const bool small_query = GENERATE(false, true);
    CAPTURE(filter_bits, magnitude, direction, small_query);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = dim;
    const RaBitQSplitConfig config{true, filter_bits, 8 - filter_bits};
    auto storage = MakeSIMQSplitStorage(std::make_shared<MemoryIOParameter>(), common, config);
    // Symmetric training gives a zero centroid, isolating IP scaling from centering errors.
    std::vector<float> training(2 * dim, 0.0F);
    training[0] = 1.0F;
    training[dim] = -1.0F;
    storage->Train(training.data(), 2);
    std::vector<float> base(dim, 0.0F);
    std::vector<float> query_values(dim, 0.0F);
    base[0] = small_query ? 1.0F : magnitude;
    query_values[0] = direction * (small_query ? magnitude : 1.0F);
    MultiVector document{1, base.data()};
    MultiVector query{1, query_values.data()};
    storage->InsertVector(&document, 0);
    const auto computer = storage->FactoryComputer(&query);
    const InnerIdType id = 0;
    float distance;
    storage->Query(&distance, computer, &id, 1);
    if (magnitude == 0.0F) {
        REQUIRE(distance == 1.0F);
    } else {
        const float expected = 1.0F - direction * magnitude;
        REQUIRE(std::abs(distance - expected) <= 0.25F * magnitude + 2e-7F);
        REQUIRE(direction * (1.0F - distance) > 0.0F);
    }
}

TEST_CASE("SIMQ split storage scores mixed-scale finite IP", "[ut][SIMQSplitStorage]") {
    constexpr uint64_t dim = 128;
    const auto filter_bits = GENERATE(1, 2, 3, 4);
    const float centroid_offset = GENERATE(0.0F, 0.0001F);
    const float product = GENERATE(0.0F, 0.9F, 1.0F, 1.1F, -1.0F);
    const bool large_query = GENERATE(false, true);
    CAPTURE(filter_bits, centroid_offset, product, large_query);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = dim;
    const RaBitQSplitConfig config{true, filter_bits, 8 - filter_bits};
    auto storage = MakeSIMQSplitStorage(std::make_shared<MemoryIOParameter>(), common, config);
    std::vector<float> training(2 * dim, 0.0F);
    training[0] = 1.0F + centroid_offset;
    training[dim] = -1.0F + centroid_offset;
    storage->Train(training.data(), 2);
    std::vector<float> base(dim, 0.0F);
    std::vector<float> query_values(dim, 0.0F);
    base[0] = large_query ? product / 1000.0F : 1000.0F;
    query_values[0] = large_query ? 1000.0F : product / 1000.0F;
    MultiVector document{1, base.data()};
    MultiVector query{1, query_values.data()};
    storage->InsertVector(&document, 0);
    const auto computer = storage->FactoryComputer(&query);
    const InnerIdType id = 0;
    float distance;
    float bound;
    storage->Query(&distance, computer, &id, 1);
    storage->QueryLowerBounds(&bound, computer, &id, 1);
    REQUIRE(std::abs(distance - (1.0F - product)) < 0.05F);
    REQUIRE(bound <= distance);
    if (product == 0.0F) {
        REQUIRE(distance == 1.0F);
    }
}

TEST_CASE("SIMQ split storage bounds centroid-dominant finite IP", "[ut][SIMQSplitStorage]") {
    constexpr uint64_t dim = 128;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = dim;
    const RaBitQSplitConfig config{true, 3, 5};
    auto storage = MakeSIMQSplitStorage(std::make_shared<MemoryIOParameter>(), common, config);
    std::vector<float> training(dim, 0.0F);
    training[0] = 100.0F;
    storage->Train(training.data(), 1);
    std::vector<float> base(dim, 0.0F);
    std::vector<float> query_values(dim, 0.0F);
    base[0] = 1.0F;
    query_values[0] = 1.0F;
    MultiVector document{1, base.data()};
    MultiVector query{1, query_values.data()};
    storage->InsertVector(&document, 0);
    const auto computer = storage->FactoryComputer(&query);
    const InnerIdType id = 0;
    float distance;
    float bound;
    storage->Query(&distance, computer, &id, 1);
    storage->QueryLowerBounds(&bound, computer, &id, 1);
    // Coarse residual quantization need not resolve such a large centroid offset;
    // nevertheless the alternate score and its bound must remain physically valid.
    REQUIRE(distance >= 0.0F);
    REQUIRE(distance <= 2.0F);
    REQUIRE(bound <= 0.0F);
    REQUIRE(bound <= distance);
}

TEST_CASE("SIMQ split storage validates token norm limits", "[ut][SIMQSplitStorage]") {
    constexpr uint64_t dim = 128;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = dim;
    const RaBitQSplitConfig config{true, 3, 5};
    auto storage = MakeSIMQSplitStorage(std::make_shared<MemoryIOParameter>(), common, config);
    std::vector<float> values(dim, 0.0F);
    const float limit = std::sqrt(std::numeric_limits<float>::max() / (1U << 24U));
    values[0] = limit * 0.5F;
    storage->Train(values.data(), 1);
    MultiVector document{1, values.data()};
    storage->InsertVector(&document, 0);
    REQUIRE(storage->TotalCount() == 1);
    REQUIRE(storage->FactoryComputer(&document) != nullptr);

    values[0] = limit * 2.0F;
    REQUIRE_THROWS_AS(storage->Train(values.data(), 1), VsagException);
    REQUIRE_THROWS_AS(storage->InsertVector(&document, 1), VsagException);
    REQUIRE_THROWS_AS(storage->FactoryComputer(&document), VsagException);
    REQUIRE(storage->TotalCount() == 1);
}

TEST_CASE("SIMQ rejects incompatible RaBitQ models", "[ut][SIMQSplitStorage]") {
    constexpr int dim = 128;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    using Quant = RaBitQuantizer<MetricType::METRIC_TYPE_IP>;
    auto make_quant = [&](int model_dim, uint64_t base_bits) {
        return Quant(
            model_dim, model_dim, 32, base_bits, true, false, allocator.get(), "split", 1.9F, 3);
    };
    int model_dim = dim;
    uint64_t base_bits = 8;
    SECTION("different dimension") {
        model_dim = 256;
    }
    SECTION("different base code layout") {
        base_bits = 7;
    }
    auto source = make_quant(model_dim, base_bits);
    auto target = make_quant(dim, 8);
    std::vector<float> training(model_dim, 0.25F);
    REQUIRE(source.Train(training.data(), 1));
    std::stringstream stream;
    IOStreamWriter writer(stream);
    source.Serialize(writer);
    IOStreamReader reader(stream);
    REQUIRE_THROWS_AS(target.DeserializeChecked(reader), VsagException);
}
}  // namespace vsag
