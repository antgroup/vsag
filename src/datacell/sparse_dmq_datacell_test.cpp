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

#include "sparse_dmq_datacell.h"

#include <cmath>
#include <cstring>
#include <sstream>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "storage/serialization_template_test.h"
#include "unittest.h"

namespace vsag {
namespace {

float
sparse_distance(const SparseVector& left, const SparseVector& right) {
    float inner_product = 0.0F;
    for (uint32_t left_index = 0; left_index < left.len_; ++left_index) {
        for (uint32_t right_index = 0; right_index < right.len_; ++right_index) {
            if (left.ids_[left_index] == right.ids_[right_index]) {
                inner_product += left.vals_[left_index] * right.vals_[right_index];
            }
        }
    }
    return 1.0F - inner_product;
}

}  // namespace

TEST_CASE("SparseDmqDataCell implements FlattenInterface", "[ut][SparseDmqDataCell]") {
    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 1024;

    std::vector<uint32_t> ids_0{9, 2, 5};
    std::vector<float> vals_0{0.8F, 0.2F, 0.5F};
    std::vector<uint32_t> ids_1{7, 2, 9};
    std::vector<float> vals_1{0.3F, 0.6F, 0.4F};
    std::vector<uint32_t> ids_2{5, 7, 2};
    std::vector<float> vals_2{0.9F, 0.1F, 0.7F};
    std::vector<SparseVector> vectors{
        {static_cast<uint32_t>(ids_0.size()), ids_0.data(), vals_0.data()},
        {static_cast<uint32_t>(ids_1.size()), ids_1.data(), vals_1.data()},
        {static_cast<uint32_t>(ids_2.size()), ids_2.data(), vals_2.data()},
    };

    auto cell = std::make_shared<SparseDmqDataCell>(1024, common_param);
    cell->BatchInsertVector(vectors.data(), vectors.size());
    REQUIRE(cell->TotalCount() == vectors.size());
    REQUIRE_THROWS_AS(cell->BatchInsertVector(vectors.data(), vectors.size()), VsagException);
    REQUIRE(cell->TotalCount() == vectors.size());
    REQUIRE(cell->GetQuantizerName() == "dmq8");
    REQUIRE(cell->GetMetricType() == MetricType::METRIC_TYPE_IP);

    std::vector<uint32_t> query_ids{9, 7, 2};
    std::vector<float> query_vals{0.25F, 0.5F, 0.75F};
    SparseVector query{
        static_cast<uint32_t>(query_ids.size()), query_ids.data(), query_vals.data()};
    auto computer = cell->FactoryComputer(&query);

    std::vector<InnerIdType> inner_ids{0, 1, 2};
    std::vector<float> distances(inner_ids.size());
    cell->Query(distances.data(), computer, inner_ids.data(), inner_ids.size());

    for (uint64_t index = 0; index < vectors.size(); ++index) {
        SparseVector decoded;
        cell->GetSparseVectorByInnerId(index, &decoded, common_param.allocator_.get());
        REQUIRE(std::abs(distances[index] - sparse_distance(query, decoded)) <= 1e-6F);
        common_param.allocator_->Deallocate(decoded.ids_);
        common_param.allocator_->Deallocate(decoded.vals_);
    }

    SECTION("serialize and deserialize through the datacell interface") {
        auto restored = std::make_shared<SparseDmqDataCell>(1024, common_param);
        test_serializion(*cell, *restored);
        auto restored_computer = restored->FactoryComputer(&query);
        std::vector<float> restored_distances(inner_ids.size());
        restored->Query(
            restored_distances.data(), restored_computer, inner_ids.data(), inner_ids.size());
        REQUIRE(restored_distances == distances);
    }

    SECTION("reject incompatible serialized version") {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        cell->Serialize(writer);
        auto serialized = stream.str();
        constexpr uint32_t old_version = 5;
        constexpr uint64_t serialized_version_offset = sizeof(uint32_t);
        std::memcpy(
            serialized.data() + serialized_version_offset, &old_version, sizeof(old_version));

        std::stringstream old_stream(serialized);
        IOStreamReader reader(old_stream);
        auto restored = std::make_shared<SparseDmqDataCell>(1024, common_param);
        REQUIRE_THROWS_AS(restored->Deserialize(reader), VsagException);
    }
}

TEST_CASE("SparseDmqDataCell preallocates batches and bounds prefetches",
          "[ut][SparseDmqDataCell]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = 1024;
    constexpr uint32_t length = 128;
    constexpr uint32_t count = 65;
    std::vector<uint32_t> ids(length);
    for (uint32_t i = 0; i < length; ++i) ids[i] = i;
    std::vector<float> weights(length, 0.25F);
    SparseVector doc{length, ids.data(), weights.data()};
    std::vector<SparseVector> rows(count, doc);
    rows[0] = {0, nullptr, nullptr};
    SparseDmqDataCell cell(1024, common);
    cell.BatchInsertVector(rows.data(), count);
    SparseDmqDataCell restored(1024, common);
    test_serializion(cell, restored);
    // A fresh build should not retain a geometrically overallocated code buffer.
    REQUIRE(cell.GetMemoryUsage() <= restored.GetMemoryUsage() + 4096);
    SparseVector query{1, ids.data(), weights.data()};
    auto computer = cell.FactoryComputer(&query);
    std::vector<InnerIdType> order(count);
    for (uint32_t i = 0; i < count; ++i) order[i] = count - 1 - i;
    std::vector<float> distances(count);
    cell.Query(distances.data(), computer, order.data(), count);
    for (uint32_t i = 0; i < count; ++i) REQUIRE(distances[i] == (order[i] == 0 ? 1.0F : 0.9375F));
    order.back() = count;
    REQUIRE_THROWS_AS(cell.Query(distances.data(), computer, order.data(), count), VsagException);
}

TEST_CASE("SparseDmqDataCell serializes an empty model", "[ut][SparseDmqDataCell]") {
    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 1024;

    SparseDmqDataCell cell(1024, common_param, 7);
    SparseDmqDataCell restored(1, common_param, 0);
    REQUIRE_NOTHROW(test_serializion(cell, restored));
    REQUIRE(restored.TotalCount() == 0);
}

TEST_CASE("SparseDmqDataCell covers train, insert, codes, and model APIs",
          "[ut][SparseDmqDataCell]") {
    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 1024;

    std::vector<uint32_t> ids_0{9, 2, 5};
    std::vector<float> vals_0{0.8F, 0.2F, 0.5F};
    std::vector<uint32_t> ids_1{7, 2, 9};
    std::vector<float> vals_1{0.3F, 0.6F, 0.4F};
    std::vector<SparseVector> vectors{
        {static_cast<uint32_t>(ids_0.size()), ids_0.data(), vals_0.data()},
        {static_cast<uint32_t>(ids_1.size()), ids_1.data(), vals_1.data()},
    };

    SECTION("train, resize, insert, prefetch, pair distance, and codes") {
        auto cell = std::make_shared<SparseDmqDataCell>(1024, common_param);
        REQUIRE_THROWS_AS(cell->Train(nullptr, 1), VsagException);
        REQUIRE_THROWS_AS(cell->Train(vectors.data(), 0), VsagException);
        REQUIRE_NOTHROW(cell->Train(vectors.data(), vectors.size()));

        const uint64_t mem_before_resize = cell->GetMemoryUsage();
        cell->Resize(1024);
        REQUIRE(cell->GetMemoryUsage() >= mem_before_resize);

        std::vector<InnerIdType> bad_idx{0, 5};
        REQUIRE_THROWS_AS(cell->BatchInsertVector(vectors.data(), vectors.size(), bad_idx.data()),
                          VsagException);

        cell->BatchInsertVector(vectors.data(), vectors.size());
        REQUIRE(cell->TotalCount() == 2);

        const float pair_dist = cell->ComputePairVectors(0, 1);
        REQUIRE(std::isfinite(pair_dist));
        REQUIRE_THROWS_AS(cell->ComputePairVectors(0, 99), VsagException);

        cell->Prefetch(0);
        cell->Prefetch(99);

        bool need_release = true;
        const uint8_t* code_ptr = cell->GetCodesById(0, need_release);
        REQUIRE(code_ptr != nullptr);
        REQUIRE_FALSE(need_release);
        cell->Release(code_ptr);

        std::vector<uint8_t> code_copy(256, 0);
        REQUIRE(cell->GetCodesById(0, code_copy.data()));
        REQUIRE_THROWS_AS(cell->GetCodesById(0, static_cast<uint8_t*>(nullptr)), VsagException);
        REQUIRE_THROWS_AS(cell->GetCodesById(99, code_copy.data()), VsagException);

        std::vector<uint8_t> encoded(256, 0);
        REQUIRE(cell->Encode(reinterpret_cast<const float*>(&vectors[0]), encoded.data()));
        SparseVector decoded_via_decode;
        REQUIRE(cell->Decode(encoded.data(), reinterpret_cast<float*>(&decoded_via_decode)));
        REQUIRE(decoded_via_decode.len_ == vectors[0].len_);
        common_param.allocator_->Deallocate(decoded_via_decode.ids_);
        common_param.allocator_->Deallocate(decoded_via_decode.vals_);

        auto other_allocator = SafeAllocator::FactoryDefaultAllocator();
        SparseVector decoded_other;
        cell->GetSparseVectorByInnerId(0, &decoded_other, other_allocator.get());
        REQUIRE(decoded_other.len_ == vectors[0].len_);
        other_allocator->Deallocate(decoded_other.ids_);
        other_allocator->Deallocate(decoded_other.vals_);

        REQUIRE_THROWS_AS(cell->ExportModel(nullptr), VsagException);
        REQUIRE_NOTHROW(cell->ExportModel(cell));
        auto exported_cell = std::make_shared<SparseDmqDataCell>(1024, common_param);
        REQUIRE_NOTHROW(cell->ExportModel(exported_cell));
        REQUIRE(exported_cell->GetMemoryUsage() > 0);
    }

    SECTION("single InsertVector with default and explicit id") {
        auto default_id_cell = std::make_shared<SparseDmqDataCell>(1024, common_param);
        REQUIRE_THROWS_AS(default_id_cell->InsertVector(nullptr), VsagException);
        default_id_cell->InsertVector(&vectors[0]);
        REQUIRE(default_id_cell->TotalCount() == 1);

        auto explicit_id_cell = std::make_shared<SparseDmqDataCell>(1024, common_param);
        explicit_id_cell->InsertVector(&vectors[0], 0);
        REQUIRE(explicit_id_cell->TotalCount() == 1);
    }
}

}  // namespace vsag
