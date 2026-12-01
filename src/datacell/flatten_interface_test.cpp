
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

#include "flatten_interface_test.h"

#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "simd/simd.h"
#include "storage/serialization_template_test.h"
#include "unittest.h"

namespace vsag {
namespace {
class RecordingNodeMutex final : public EmptyMutex {
public:
    void
    SharedLock(uint32_t id) override {
        if (fail_on_second_lock and lock_count == 1) {
            throw std::runtime_error("injected node lock failure");
        }
        locked.at(lock_count++) = id;
    }

    void
    SharedUnlock(uint32_t id) override {
        unlocked.at(unlock_count++) = id;
    }

    bool fail_on_second_lock{false};
    uint64_t lock_count{0};
    uint64_t unlock_count{0};
    std::array<uint32_t, 3> locked{};
    std::array<uint32_t, 3> unlocked{};
};
}  // namespace

TEST_CASE("Batch node read guard preserves ordered locking and rolls back on failure",
          "[ut][datacell]") {
    RecordingNodeMutex mutexes;
    const std::array<InnerIdType, 3> ids{7, 3, 7};

    SECTION("Duplicate IDs are locked once and input order is preserved") {
        {
            BatchNodeReadGuard guard(mutexes, ids.data(), ids.size(), 8);
            REQUIRE(mutexes.lock_count == 2);
            REQUIRE(mutexes.locked[0] == 3);
            REQUIRE(mutexes.locked[1] == 7);
            REQUIRE(mutexes.unlock_count == 0);
        }
        REQUIRE(mutexes.unlock_count == 2);
        REQUIRE(mutexes.unlocked[0] == 7);
        REQUIRE(mutexes.unlocked[1] == 3);
        REQUIRE(ids[0] == 7);
        REQUIRE(ids[1] == 3);
        REQUIRE(ids[2] == 7);
    }

    SECTION("A failed acquisition releases previously acquired locks") {
        mutexes.fail_on_second_lock = true;
        REQUIRE_THROWS_AS(BatchNodeReadGuard(mutexes, ids.data(), ids.size(), 8),
                          std::runtime_error);
        REQUIRE(mutexes.lock_count == 1);
        REQUIRE(mutexes.unlock_count == 1);
        REQUIRE(mutexes.unlocked[0] == 3);
    }

    SECTION("Invalid IDs are rejected before acquiring locks") {
        REQUIRE_THROWS_AS(BatchNodeReadGuard(mutexes, ids.data(), ids.size(), 7), VsagException);
        REQUIRE(mutexes.lock_count == 0);
        REQUIRE(mutexes.unlock_count == 0);
    }

    SECTION("An empty batch needs no locks") {
        BatchNodeReadGuard guard(mutexes, nullptr, 0, 0);
        REQUIRE(mutexes.lock_count == 0);
        REQUIRE(mutexes.unlock_count == 0);
    }
}

void
FlattenInterfaceTest::BasicTest(int64_t dim, uint64_t base_count, float error) {
    int64_t query_count = 100;
    auto vectors = fixtures::generate_vectors(base_count, dim);
    auto queries = fixtures::generate_vectors(query_count, dim, random());

    auto old_count = flatten_->TotalCount();
    InnerIdType last_one = base_count + old_count - 1;
    flatten_->Train(vectors.data(), base_count);
    flatten_->BatchInsertVector(vectors.data(), base_count - 1);
    flatten_->BatchInsertVector(vectors.data() + (base_count - 1) * dim, 1, &last_one);
    REQUIRE(flatten_->TotalCount() == base_count + old_count);

    std::vector<InnerIdType> idx(base_count);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), std::mt19937(std::random_device()()));
    std::vector<float> dists(base_count);
    for (int64_t i = 0; i < query_count; ++i) {
        auto computer = flatten_->FactoryComputer(queries.data() + i * dim);
        flatten_->Query(dists.data(), computer, idx.data(), base_count);
        float gt;
        for (int64_t j = 0; j < base_count; ++j) {
            if (metric_ == vsag::MetricType::METRIC_TYPE_IP ||
                metric_ == vsag::MetricType::METRIC_TYPE_COSINE) {
                gt =
                    1 - InnerProduct(vectors.data() + idx[j] * dim, queries.data() + i * dim, &dim);
            } else if (metric_ == vsag::MetricType::METRIC_TYPE_L2SQR) {
                gt = L2Sqr(vectors.data() + idx[j] * dim, queries.data() + i * dim, &dim);
            }
            REQUIRE(std::abs(gt - dists[j]) < error);
        }
    }

    for (int64_t i = 0; i < query_count; ++i) {
        auto idx1 = random() % base_count;
        auto idx2 = random() % base_count;
        auto value = flatten_->ComputePairVectors(idx1, idx2);
        float gt = 1.0f;

        if (metric_ == vsag::MetricType::METRIC_TYPE_IP ||
            metric_ == vsag::MetricType::METRIC_TYPE_COSINE) {
            gt = 1 - InnerProduct(vectors.data() + idx1 * dim, vectors.data() + idx2 * dim, &dim);
        } else if (metric_ == vsag::MetricType::METRIC_TYPE_L2SQR) {
            gt = L2Sqr(vectors.data() + idx1 * dim, vectors.data() + idx2 * dim, &dim);
        }
        REQUIRE(std::abs(gt - value) < error);
    }
}
void
FlattenInterfaceTest::TestSerializeAndDeserialize(int64_t dim,
                                                  FlattenInterfacePtr other,
                                                  float error) {
    test_serializion(*this->flatten_, *other);

    int64_t query_count = 100;
    auto queries = fixtures::generate_vectors(query_count, dim, random());

    auto total_count = other->TotalCount();
    REQUIRE(total_count == this->flatten_->TotalCount());

    // Test Query
    {
        std::vector<float> dists1(total_count), dists2(total_count);
        std::vector<InnerIdType> idx(total_count);
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), std::mt19937(std::random_device()()));
        for (int64_t i = 0; i < query_count; ++i) {
            auto computer = flatten_->FactoryComputer(queries.data() + i * dim);
            flatten_->Query(dists1.data(), computer, idx.data(), total_count);
            other->Query(dists2.data(), computer, idx.data(), total_count);
            for (int64_t j = 0; j < total_count; ++j) {
                REQUIRE(dists1[j] == dists2[j]);
            }
        }
    }

    // Test Compute pair vector
    {
        for (int64_t i = 0; i < query_count; ++i) {
            auto idx1 = random() % total_count;
            auto idx2 = random() % total_count;
            auto value1 = flatten_->ComputePairVectors(idx1, idx2);
            auto value2 = other->ComputePairVectors(idx1, idx2);
            REQUIRE(value1 == value2);
        }
    }

    // Test Add more
    {
        auto base_count = 100;
        auto vectors = fixtures::generate_vectors(base_count, dim, random());
        other->BatchInsertVector(vectors.data(), base_count);
        std::vector<InnerIdType> idx(base_count);
        std::iota(idx.begin(), idx.end(), total_count);
        std::vector<float> dists(base_count);
        for (int64_t i = 0; i < query_count; ++i) {
            auto computer = other->FactoryComputer(queries.data() + i * dim);
            other->Query(dists.data(), computer, idx.data(), base_count);
            float gt;
            for (int64_t j = 0; j < base_count; ++j) {
                if (metric_ == vsag::MetricType::METRIC_TYPE_IP ||
                    metric_ == vsag::MetricType::METRIC_TYPE_COSINE) {
                    gt = 1 - InnerProduct(vectors.data() + (idx[j] - total_count) * dim,
                                          queries.data() + i * dim,
                                          &dim);
                } else if (metric_ == vsag::MetricType::METRIC_TYPE_L2SQR) {
                    gt = L2Sqr(vectors.data() + (idx[j] - total_count) * dim,
                               queries.data() + i * dim,
                               &dim);
                }
                REQUIRE(std::abs(gt - dists[j]) < error);
            }
        }
    }
}

namespace {

class StubFlattenInterface final : public FlattenInterface {
public:
    StubFlattenInterface() {
        this->code_size_ = 4;
        this->max_capacity_ = 16;
        this->total_count_.store(3, std::memory_order_release);
        codes_ = {
            {1, 2, 3, 4},
            {1, 2, 3, 4},
            {5, 6, 7, 8},
        };
    }

    void
    Query(float* result_dists,
          const ComputerInterfacePtr& /*computer*/,
          const InnerIdType* idx,
          InnerIdType id_count,
          QueryContext* /*ctx*/ = nullptr) override {
        ++query_calls_;
        for (InnerIdType i = 0; i < id_count; ++i) {
            result_dists[i] = static_cast<float>(idx[i]) + 0.5F;
        }
    }

    ComputerInterfacePtr
    FactoryComputer(const void* /*query*/) override {
        return nullptr;
    }

    void
    Train(const void* /*data*/, uint64_t /*count*/) override {
    }

    void
    InsertVector(const void* /*vector*/,
                 InnerIdType /*idx*/ = std::numeric_limits<InnerIdType>::max()) override {
    }

    void
    BatchInsertVector(const void* /*vectors*/,
                      InnerIdType /*count*/,
                      InnerIdType* /*idx_vec*/ = nullptr) override {
    }

    float
    ComputePairVectors(InnerIdType id1, InnerIdType id2) override {
        return static_cast<float>(id1 * 10 + id2);
    }

    void
    Prefetch(InnerIdType id) override {
        last_prefetched_id_ = id;
        ++prefetch_calls_;
    }

    [[nodiscard]] std::string
    GetQuantizerName() override {
        return "stub";
    }

    [[nodiscard]] MetricType
    GetMetricType() override {
        return MetricType::METRIC_TYPE_L2SQR;
    }

    void
    Resize(InnerIdType capacity) override {
        this->max_capacity_ = capacity;
    }

    void
    ExportModel(const FlattenInterfacePtr& /*other*/) const override {
    }

    bool
    Decode(const uint8_t* /*codes*/, float* /*vector*/) override {
        return false;
    }

    bool
    Encode(const float* vector, uint8_t* codes) override {
        if (fail_encode_ or vector == nullptr) {
            return false;
        }
        for (uint64_t i = 0; i < this->code_size_; ++i) {
            codes[i] = static_cast<uint8_t>(vector[i]);
        }
        return true;
    }

    [[nodiscard]] const uint8_t*
    GetCodesById(InnerIdType id, bool& need_release) const override {
        if (id >= codes_.size()) {
            need_release = false;
            return nullptr;
        }
        need_release = require_release_;
        return codes_[id].data();
    }

    void
    Release(const uint8_t* data) const override {
        released_ptrs_.push_back(data);
    }

    bool
    GetCodesById(InnerIdType id, uint8_t* codes) const override {
        if (id >= codes_.size()) {
            return false;
        }
        std::memcpy(codes, codes_[id].data(), this->code_size_);
        return true;
    }

    std::vector<std::array<uint8_t, 4>> codes_;
    mutable std::vector<const uint8_t*> released_ptrs_;
    bool fail_encode_{false};
    bool require_release_{false};
    uint64_t query_calls_{0};
    uint64_t prefetch_calls_{0};
    InnerIdType last_prefetched_id_{std::numeric_limits<InnerIdType>::max()};
};

}  // namespace

TEST_CASE("FlattenInterface default virtuals and helpers", "[ut][FlattenInterface]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    StubFlattenInterface stub;

    SECTION("query fallbacks delegate to Query and ComputePairVectors") {
        std::array<InnerIdType, 3> ids{0, 2, 1};
        std::array<float, 3> dists{};
        std::array<float, 3> lower_bounds{};
        std::array<float, 3> hints{1.0F, 2.0F, 3.0F};

        stub.QueryById(dists.data(), 4, ids.data(), static_cast<InnerIdType>(ids.size()));
        REQUIRE(dists == std::array<float, 3>{40.0F, 42.0F, 41.0F});

        stub.QueryWithDistanceFilter(
            dists.data(), nullptr, ids.data(), static_cast<InnerIdType>(ids.size()), 1.0F);
        REQUIRE(dists == std::array<float, 3>{0.5F, 2.5F, 1.5F});

        stub.QueryWithDistanceLowerBound(dists.data(),
                                         lower_bounds.data(),
                                         nullptr,
                                         ids.data(),
                                         static_cast<InnerIdType>(ids.size()));
        REQUIRE(dists == std::array<float, 3>{0.5F, 2.5F, 1.5F});
        for (const float lb : lower_bounds) {
            REQUIRE(lb == std::numeric_limits<float>::max());
        }

        stub.QueryWithDistanceLowerBound(
            dists.data(), nullptr, nullptr, ids.data(), static_cast<InnerIdType>(ids.size()));

        stub.QueryWithDistanceHint(
            dists.data(), hints.data(), nullptr, ids.data(), static_cast<InnerIdType>(ids.size()));
        REQUIRE(dists == std::array<float, 3>{0.5F, 2.5F, 1.5F});

        stub.QueryWithFilterInnerProduct(
            dists.data(), hints.data(), nullptr, ids.data(), static_cast<InnerIdType>(ids.size()));
        REQUIRE(dists == std::array<float, 3>{0.5F, 2.5F, 1.5F});
        REQUIRE(stub.query_calls_ == 5);
    }

    SECTION("residual transform and training rows defaults") {
        REQUIRE_FALSE(stub.SupportResidualQueryTransform());
        REQUIRE(stub.GetResidualQueryTransformSize() == 0);
        REQUIRE_THROWS_AS(stub.TransformResidualQuery(nullptr, nullptr), VsagException);
        REQUIRE_THROWS_AS(stub.FactoryComputerFromResidualQuery(nullptr), VsagException);
        ComputerInterfacePtr computer;
        REQUIRE_THROWS_AS(stub.ResetComputerFromResidualQuery(nullptr, computer), VsagException);
        REQUIRE_THROWS_AS(stub.ComputeTransformedResidualQueryNormSqr(nullptr), VsagException);

        REQUIRE_FALSE(stub.SupportsTrainingRows());
        std::array<float, 4> dummy_row{1.0F, 2.0F, 3.0F, 4.0F};
        TrainingRows rows(dummy_row.data(),
                          1,
                          4,
                          DataTypes::DATA_TYPE_FLOAT,
                          sizeof(dummy_row),
                          sizeof(dummy_row));
        REQUIRE_THROWS_AS(stub.TrainRows(rows), VsagException);
    }

    SECTION("CompareVectors and CompareRawVectorWithId cover all branches") {
        REQUIRE(stub.CompareVectors(0, 1));
        REQUIRE_FALSE(stub.CompareVectors(0, 2));
        REQUIRE_FALSE(stub.CompareVectors(0, 99));
        REQUIRE_FALSE(stub.CompareVectors(99, 0));

        std::array<float, 4> matching_vec{1.0F, 2.0F, 3.0F, 4.0F};
        std::array<float, 4> mismatched_vec{9.0F, 9.0F, 9.0F, 9.0F};
        REQUIRE_FALSE(stub.CompareRawVectorWithId(nullptr, 0));
        REQUIRE(stub.CompareRawVectorWithId(matching_vec.data(), 0));
        REQUIRE_FALSE(stub.CompareRawVectorWithId(mismatched_vec.data(), 0));
        REQUIRE_FALSE(stub.CompareRawVectorWithId(matching_vec.data(), 99));

        stub.fail_encode_ = true;
        REQUIRE_FALSE(stub.CompareRawVectorWithId(matching_vec.data(), 0));
        stub.fail_encode_ = false;
    }

    SECTION("split, FastScan32, and filter-code defaults") {
        REQUIRE(stub.GetQuantizerCodeSize() == 4);
        REQUIRE_FALSE(stub.SupportSplitCodeStorage());
        REQUIRE_FALSE(stub.SupportFastScan32());
        REQUIRE(stub.GetFastScan32BlockSize() == 0);
        REQUIRE(stub.FactoryFastScan32Computer(nullptr) == nullptr);
        REQUIRE_THROWS_AS(stub.PackageFastScan32(nullptr, 0, nullptr), VsagException);
        REQUIRE_THROWS_AS(stub.PackageFastScan32Residual(nullptr, 0, nullptr, nullptr),
                          VsagException);
        REQUIRE_THROWS_AS(stub.QueryFastScan32Batch(nullptr, nullptr, nullptr, nullptr, nullptr, 0),
                          VsagException);
        REQUIRE_THROWS_AS(stub.QueryFastScan32BatchSharedResidual(
                              nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0.0F),
                          VsagException);

        stub.EnableExternalFilterCodeStorage();
        REQUIRE(stub.GetFilterCodeSize() == 0);
        REQUIRE_THROWS_AS(stub.InsertVectorWithFilterCode(nullptr, 0, nullptr), VsagException);
        REQUIRE_THROWS_AS(stub.SetFastScan32Code(nullptr, 0, nullptr), VsagException);
        REQUIRE_THROWS_AS(stub.UnpackFastScan32Code(nullptr, 0, nullptr), VsagException);
        REQUIRE_THROWS_AS(stub.SetFastScan32ResidualCode(nullptr, nullptr, 0, nullptr),
                          VsagException);
        REQUIRE_THROWS_AS(
            stub.QueryWithFilterCodes(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0),
            VsagException);
        REQUIRE_THROWS_AS(
            stub.QueryWithFilterInnerProducts(nullptr, nullptr, nullptr, nullptr, nullptr, 0),
            VsagException);
        REQUIRE_FALSE(stub.GetCodesByIdWithFilterCode(0, nullptr, nullptr));
        REQUIRE_THROWS_AS(stub.ComputePairVectorsWithFilterCodes(0, nullptr, 1, nullptr),
                          VsagException);

        stub.PrefetchSupplement(2);
        REQUIRE(stub.prefetch_calls_ == 1);
        REQUIRE(stub.last_prefetched_id_ == 2);

        stub.DiscardFilterCodes();
        REQUIRE_FALSE(stub.HasFilterCodes());
        REQUIRE_THROWS_AS(stub.MergeSupplementCodes(nullptr, 0), VsagException);
    }

    SECTION("IO, serialization, runtime parameters, and lifecycle defaults") {
        REQUIRE_THROWS_AS(stub.UpdateVector(nullptr, 0), VsagException);
        REQUIRE_THROWS_AS(stub.InitIO(nullptr), VsagException);
        REQUIRE(stub.GetMemoryUsage() == 0);
        REQUIRE_THROWS_AS(stub.ExportCommonParam(), VsagException);
        REQUIRE_THROWS_AS(stub.GetSparseVectorByInnerId(0, nullptr, nullptr), VsagException);

        UnorderedMap<std::string, float> empty_params(allocator.get());
        REQUIRE_FALSE(stub.SetRuntimeParameters(empty_params));

        UnorderedMap<std::string, float> stride_params(allocator.get());
        stride_params[PREFETCH_STRIDE_CODE] = 4.0F;
        REQUIRE(stub.SetRuntimeParameters(stride_params));
        REQUIRE(stub.prefetch_stride_code_ == 4);

        UnorderedMap<std::string, float> depth_params(allocator.get());
        depth_params[PREFETCH_DEPTH_CODE] = 3.0F;
        REQUIRE(stub.SetRuntimeParameters(depth_params));
        REQUIRE(stub.prefetch_depth_code_ == 3);

        uint64_t row_stride = 99;
        REQUIRE(stub.TryGetContiguousRawFloatData(&row_stride) == nullptr);
        REQUIRE(row_stride == 0);
        REQUIRE(stub.TryGetContiguousRawFloatData(nullptr) == nullptr);

        REQUIRE(stub.TotalCount() == 3);
        REQUIRE(stub.GetIOSize() == 0);
        REQUIRE(stub.InMemory());
        REQUIRE_FALSE(stub.HoldMolds());
        stub.ShrinkToFit(8);

        std::stringstream ss;
        IOStreamWriter writer(ss);
        const uint64_t expected_size = stub.CalcSerializeSize();
        stub.Serialize(writer);
        REQUIRE(writer.GetCursor() == expected_size);

        ss.seekg(0, std::ios::beg);
        IOStreamReader reader(ss);
        StubFlattenInterface restored;
        restored.total_count_.store(0, std::memory_order_release);
        restored.max_capacity_ = 0;
        restored.code_size_ = 0;
        restored.Deserialize(reader);
        REQUIRE(restored.TotalCount() == 3);
        REQUIRE(restored.max_capacity_ == 16);
        REQUIRE(restored.code_size_ == 4);

        REQUIRE_THROWS_AS(stub.ReserveIO(reader), VsagException);
        REQUIRE_THROWS_AS(stub.WriteRaw(nullptr, 0, 0), VsagException);
        REQUIRE_THROWS_AS(stub.DeserializeTail(reader), VsagException);
        REQUIRE_THROWS_AS(stub.MergeOther(nullptr, 0), VsagException);
        REQUIRE_THROWS_AS(stub.Move(0, 1), VsagException);
        REQUIRE_THROWS_AS(stub.SetExternalReadMutexArray(nullptr), VsagException);
    }

    SECTION("FlattenCodesLease move construction, assignment, self-assign, and release") {
        FlattenCodesLease empty_lease;
        REQUIRE_FALSE(static_cast<bool>(empty_lease));
        REQUIRE(empty_lease.Data() == nullptr);

        stub.require_release_ = false;
        {
            auto no_release_lease = stub.AcquireCodesById(0);
            REQUIRE(static_cast<bool>(no_release_lease));
            REQUIRE(no_release_lease.Data() == stub.codes_[0].data());
        }
        REQUIRE(stub.released_ptrs_.empty());

        stub.require_release_ = true;
        {
            auto lease_a = stub.AcquireCodesById(0);
            const uint8_t* ptr_a = lease_a.Data();
            REQUIRE(ptr_a == stub.codes_[0].data());

            FlattenCodesLease moved_a(std::move(lease_a));
            REQUIRE_FALSE(static_cast<bool>(lease_a));
            REQUIRE(lease_a.Data() == nullptr);
            REQUIRE(static_cast<bool>(moved_a));
            REQUIRE(moved_a.Data() == ptr_a);
            REQUIRE(stub.released_ptrs_.empty());

            // Self move-assignment must be a no-op and keep ownership intact.
            FlattenCodesLease* self_ptr = &moved_a;
            moved_a = std::move(*self_ptr);
            REQUIRE(static_cast<bool>(moved_a));
            REQUIRE(moved_a.Data() == ptr_a);
            REQUIRE(stub.released_ptrs_.empty());

            // Move-assigning over an active lease releases the previous pointer immediately.
            auto lease_b = stub.AcquireCodesById(2);
            const uint8_t* ptr_b = lease_b.Data();
            moved_a = std::move(lease_b);
            REQUIRE(stub.released_ptrs_.size() == 1);
            REQUIRE(stub.released_ptrs_[0] == ptr_a);
            REQUIRE_FALSE(static_cast<bool>(lease_b));
            REQUIRE(moved_a.Data() == ptr_b);
        }
        REQUIRE(stub.released_ptrs_.size() == 2);
        REQUIRE(stub.released_ptrs_[1] == stub.codes_[2].data());
    }
}
}  // namespace vsag
