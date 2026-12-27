// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#include "route_sq8_prepare.h"

#include <array>
#include <cstring>

#include "impl/allocator/safe_allocator.h"
#include "impl/odescent/odescent_graph_builder.h"
#include "index_common_param.h"
#include "unittest.h"

TEST_CASE("Ordered SQ8 route capture preserves original sampled distances", "[ut][pyramid][sq8]") {
    using namespace vsag;
    const uint64_t count = GENERATE(57, 100003);
    constexpr int32_t dim = 5;
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    const auto baseline = ODescent::MakeSQ8BuildFlatten(common);
    const auto compact = ODescent::MakeSQ8BuildFlatten(common);
    std::vector<float> data(count * dim);
    for (uint64_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>((i * 239 + i / 29) % 16007) / 16.0F - 500.0F;
    }
    std::vector<int> levels(count, -1);
    const std::array<InnerIdType, 5> selected{0, 3, 13, 41, static_cast<InnerIdType>(count - 1)};
    for (const auto id : selected) {
        levels[id] = id % 3;
    }
    baseline->Train(data.data(), count);
    baseline->Resize(count);
    for (const auto id : selected) {
        baseline->InsertVector(data.data() + static_cast<uint64_t>(id) * dim, id);
    }
    SQ8RoutePreparation preparation(count, dim, levels, compact);
    REQUIRE_FALSE(preparation.Ready());
    for (uint64_t i = 0; i < count; ++i) {
        preparation.ObserveRow(i, data.data() + i * dim);
    }
    REQUIRE(preparation.Ready());
    REQUIRE(preparation.OriginalIds() ==
            std::vector<InnerIdType>(selected.begin(), selected.end()));
    REQUIRE(compact->TotalCount() == selected.size());
    for (uint64_t i = 0; i < selected.size(); ++i) {
        REQUIRE(preparation.CompactId(selected[i]) == i);
        for (uint64_t j = 0; j < selected.size(); ++j) {
            const float expected = baseline->ComputePairVectors(selected[i], selected[j]);
            const float actual = compact->ComputePairVectors(i, j);
            REQUIRE(std::memcmp(&expected, &actual, sizeof(float)) == 0);
        }
    }
    REQUIRE_THROWS(preparation.CompactId(1));
}

TEST_CASE("Ordered SQ8 route capture stays within eliminated scalar payload",
          "[ut][pyramid][sq8]") {
    using namespace vsag;
    REQUIRE_FALSE(SQ8RoutePreparation::FitsBuildBudget(100000, 64, 1563));
    REQUIRE_FALSE(SQ8RoutePreparation::FitsBuildBudget(100000, 960, 1563));
    REQUIRE(SQ8RoutePreparation::FitsBuildBudget(1000000, 960, 15625));
    REQUIRE_FALSE(SQ8RoutePreparation::FitsBuildBudget(1000000, 960, 500000));
    REQUIRE_FALSE(SQ8RoutePreparation::FitsBuildBudget(0, 64, 0));
    REQUIRE_FALSE(SQ8RoutePreparation::FitsBuildBudget(1000000, 0, 15625));
    REQUIRE(PiPNNGraphBuilder::ObservationWindowRows(100000, 64) * 64 * sizeof(float) <=
            100000 * 64 / 2);
    REQUIRE(PiPNNGraphBuilder::ObservationWindowRows(1000000, 960) * 960 * sizeof(float) <=
            32ULL * 1024 * 1024);
}

TEST_CASE("Scalar training sampling schedule preserves default and custom order",
          "[ut][pyramid][sq8]") {
    using vsag::ScalarQuantizationTrainer;
    const auto full = ScalarQuantizationTrainer::GetSampleSchedule(57);
    REQUIRE(full.count == 57);
    REQUIRE(full.step == 1);
    const auto sampled = ScalarQuantizationTrainer::GetSampleSchedule(100003);
    REQUIRE(sampled.count == 100000);
    REQUIRE(sampled.step == 2147483647UL % 100003);
    const auto custom = ScalarQuantizationTrainer::GetSampleSchedule(57, 5);
    REQUIRE(custom.count == 5);
    REQUIRE(custom.step == 2147483647UL % 57);
}
