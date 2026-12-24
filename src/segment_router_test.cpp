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

#include "vsag/segment_router.h"

#include <algorithm>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <vector>

#include "unittest.h"

namespace vsag {
namespace {

using Ids = std::vector<uint64_t>;

DatasetPtr
router_rows(const std::vector<float>& data, int64_t dim = 8) {
    return Dataset::Make()
        ->Dim(dim)
        ->NumElements(static_cast<int64_t>(data.size()) / dim)
        ->Float32Vectors(data.data())
        ->Owner(false);
}

SegmentSummaryPtr
cluster(float center, uint32_t nodes = 5) {
    // Five representatives exercise both four-way and trailing scalar distance computation.
    std::vector<float> data(5U * 8U, center);
    for (uint64_t i = 0; i < 5; ++i) {
        data[i * 8] += static_cast<float>(i) - 2.0F;
    }
    return SegmentSummary::Build(router_rows(data), {"l2", 8, nodes}).value();
}

TEST_CASE("Segment router loads serialized summaries and respects versioned updates",
          "[ut][segment_router]") {
    SegmentRouter router;
    const std::vector<float> query(8, 0);
    SearchRequest request;
    request.query_ = router_rows(query);
    CHECK(router.Select(request).value().empty());
    constexpr uint64_t high_id = (uint64_t{1} << 48) + 1;
    {
        auto blob = cluster(100)->Serialize().value();
        REQUIRE(router.AddSegment(high_id, 7, blob));
        blob.data.get()[0] ^= 1;
        CHECK_FALSE(router.AddSegment(high_id, 8, blob));
    }
    REQUIRE(router.AddSegment(7, 4, nullptr));
    REQUIRE(router.AddSegment(0, 1, cluster(0, 0)));
    CHECK(router.Select(request, {0.5}).value() == Ids({0, 7, high_id}));
    request.threshold_ = 0;
    CHECK(router.Select(request).value() == Ids({0, 7}));
    CHECK_FALSE(router.AddSegment(high_id, 6, cluster(0)));
    CHECK_FALSE(router.AddSegment(high_id, 7, cluster(0)));
    CHECK_FALSE(router.RemoveSegment(high_id, 8));
    CHECK(router.Select(request).value() == Ids({0, 7}));
    REQUIRE(router.AddSegment(high_id, 8, cluster(0)));
    CHECK(router.Select(request).value() == Ids({0, 7, high_id}));
    REQUIRE(router.RemoveSegment(high_id, 8));
    CHECK_FALSE(router.RemoveSegment(high_id, 8));
    CHECK(router.Select(request).value() == Ids({0, 7}));
}

TEST_CASE("Rank calibration uses each query's worst true rank and breaks ties by segment ID",
          "[ut][segment_router]") {
    SegmentRouter offline;
    SegmentRouter coordinator;
    auto same = cluster(2);
    auto bytes = same->Serialize().value();
    // Identical representatives make the calibrated rank independent of the random rotation.
    for (auto id : {80, 20, 50, 10}) {
        REQUIRE(offline.AddSegment(id, 3, same));
    }
    for (auto id : {10, 80, 20, 50}) {
        REQUIRE(coordinator.AddSegment(id, 3, bytes));
    }
    const std::vector<float> data(3U * 8U, 1);
    auto profile = offline.Calibrate(router_rows(data), 2, {{10}, {20, 10}, {10, 50}});
    REQUIRE(profile);
    CHECK(profile->topk == 2);
    CHECK(profile->rank_counts == Ids({1, 1, 1, 0}));
    REQUIRE(coordinator.SetCalibration(*profile));

    SearchRequest request;
    const std::vector<float> query(8, 1);
    request.query_ = router_rows(query);
    request.topk_ = 2;
    const Ids all{10, 20, 50, 80};
    CHECK(coordinator.Select(request, {0.25}).value() == Ids({10}));
    CHECK(coordinator.Select(request, {0.26}).value() == Ids({10, 20}));
    CHECK(coordinator.Select(request, {0.5}).value() == Ids({10, 20}));
    CHECK(coordinator.Select(request, {0.75}).value() == Ids({10, 20, 50}));
    // ceil((3 + 1) * 0.76) exceeds the number of calibration samples.
    CHECK(coordinator.Select(request, {0.76}).value() == all);
    CHECK(coordinator.Select(request).value() == all);
    request.enable_attribute_filter_ = true;
    CHECK(coordinator.Select(request, {0.25}).value() == all);
    request.enable_attribute_filter_ = false;
    request.topk_ = 3;
    CHECK(coordinator.Select(request, {0.25}).value() == all);
    request.topk_ = 2;

    CHECK_FALSE(coordinator.RemoveSegment(80, 2));
    CHECK(coordinator.Select(request, {0.25}).value() == Ids({10}));
    REQUIRE(coordinator.AddSegment(80, 4, same));
    CHECK_FALSE(coordinator.SetCalibration(*profile));
    CHECK(coordinator.Select(request, {0.25}).value() == all);
    auto updated = coordinator.Calibrate(router_rows(data), 2, {{10}, {20}, {50}});
    REQUIRE(updated);
    REQUIRE(coordinator.SetCalibration(*updated));
    REQUIRE(coordinator.RemoveSegment(80, 4));
    CHECK_FALSE(coordinator.SetCalibration(*updated));
    CHECK(coordinator.Select(request, {0.25}).value() == Ids({10, 20, 50}));
}

TEST_CASE("Router selects query-dependent IDs with thread-local query state",
          "[ut][segment_router]") {
    SegmentRouter router;
    REQUIRE(router.AddSegment(1, 1, cluster(512)));
    REQUIRE(router.AddSegment(2, 1, nullptr));
    REQUIRE(router.AddSegment(3, 1, cluster(128, 0)));
    REQUIRE(router.AddSegment(4, 1, cluster(-512)));
    std::vector<float> queries(16, 512);
    std::fill_n(queries.begin(), 8, -512);
    auto calibration = router.Calibrate(router_rows(queries), 1, {{4}, {1}});
    REQUIRE(calibration);
    CHECK(calibration->rank_counts == Ids({2, 0}));
    REQUIRE(router.SetCalibration(*calibration));
    std::vector<std::future<bool>> tasks;
    tasks.reserve(4);
    for (int worker = 0; worker < 4; ++worker) {
        tasks.push_back(std::async(std::launch::async, [&, worker]() {
            for (int i = 0; i < 32; ++i) {
                const bool left = (i + worker) % 2 == 0;
                const std::vector<float> query(8, left ? -512 : 512);
                SearchRequest request;
                request.query_ = router_rows(query);
                request.topk_ = 1;
                const auto result = router.Select(request, {0.5});
                // Missing and ball-only summaries consume no RaBitQ rank slots.
                if (not result or *result != (left ? Ids{2, 3, 4} : Ids{1, 2, 3})) {
                    return false;
                }
            }
            return true;
        }));
    }
    for (auto& task : tasks) {
        CHECK(task.get());
    }
}

TEST_CASE("Router rejects malformed queries, catalogs and calibration", "[ut][segment_router]") {
    SegmentRouter router;
    const auto summary = cluster(0);
    REQUIRE(router.AddSegment(1, 1, summary));
    REQUIRE(router.AddSegment(2, 1, summary));
    const std::vector<float> query(8, 1);
    auto rows = router_rows(query);
    auto wrong_dim = router_rows(query, 4);
    CHECK_FALSE(router.AddSegment(3, 1, SegmentSummary::Build(wrong_dim).value()));
    auto ip = SegmentSummary::Build(rows, {"ip"}).value();
    CHECK_FALSE(router.AddSegment(3, 1, ip));

    SearchRequest request;
    CHECK_FALSE(router.Select(request));
    request.query_ = wrong_dim;
    CHECK_FALSE(router.Select(request));
    request.query_ = rows;
    request.topk_ = 1;
    for (auto confidence : {-1.0, 0.0, 1.1}) {
        CHECK_FALSE(router.Select(request, {confidence}));
    }
    RoutingParameters invalid;
    const uint64_t nan = 0x7FF8000000000000ULL;
    std::memcpy(&invalid.confidence, &nan, sizeof(nan));
    CHECK_FALSE(router.Select(request, invalid));
    CHECK_FALSE(router.Calibrate(nullptr, 1, {{1}}));
    CHECK_FALSE(router.Calibrate(rows, 0, {{1}}));
    CHECK_FALSE(router.Calibrate(rows, 1, {{}}));
    CHECK_FALSE(router.Calibrate(rows, 1, {{9}}));
    CHECK_FALSE(router.Calibrate(rows, 1, {{1}, {2}}));
    CHECK_FALSE(router.Calibrate(wrong_dim, 1, {{1}, {2}}));
    auto profile = router.Calibrate(rows, 1, {{1}}).value();
    REQUIRE(router.SetCalibration(profile));
    profile.topk = 0;
    CHECK_FALSE(router.SetCalibration(profile));
    profile.topk = 1;
    for (const auto& counts : {Ids{}, Ids{0, 0}, Ids{std::numeric_limits<uint64_t>::max(), 1}}) {
        profile.rank_counts = counts;
        CHECK_FALSE(router.SetCalibration(profile));
    }
    CHECK(router.Select(request, {0.5}).value() == Ids({1}));
}

TEST_CASE("Unranked targets keep their own eligibility and leave the rank budget intact",
          "[ut][segment_router]") {
    SegmentRouter router;
    const std::vector<float> query(8, 1);
    SearchRequest request;
    request.query_ = router_rows(query);
    request.topk_ = 1;
    REQUIRE(router.AddSegment(11, 2, nullptr));
    REQUIRE(router.AddSegment(12, 3, cluster(128, 0)));
    REQUIRE(router.AddSegment(13, 1, cluster(256, 4)));
    REQUIRE(router.AddSegment(14, 1, cluster(1, 4)));
    auto profile = router.Calibrate(request.query_, 1, {{11}});
    REQUIRE(profile);
    CHECK(profile->rank_counts == Ids({1, 0}));
    REQUIRE(router.SetCalibration(*profile));
    CHECK(router.Select(request, {0.5}).value() == Ids({11, 12, 14}));
    request.threshold_ = 0;
    CHECK(router.Select(request, {0.5}).value() == Ids({11, 14}));
    CHECK(router.Select(request, {1.0}).value() == Ids({11, 14}));
}

TEST_CASE("Segment router ranks mixed node blocks, tails and updated centers",
          "[ut][segment_router]") {
    const int64_t dim = GENERATE(31, 64, 960);
    CAPTURE(dim);
    // One point per node in consecutive intervals. All residuals are collinear, so
    // even the queries at neighboring endpoints have unambiguous nearest segments.
    const auto interval = [dim](int first, uint32_t count) {
        std::vector<float> data(count * dim);
        for (uint32_t i = 0; i < count; ++i) {
            data[i * dim] = static_cast<float>(first) + static_cast<float>(i);
        }
        return SegmentSummary::Build(router_rows(data, dim), {"l2", 8, count}).value();
    };
    SegmentRouter router;
    REQUIRE(router.AddSegment(8, 1, interval(0, 7)));
    REQUIRE(router.AddSegment(2, 1, interval(7, 32)->Serialize().value()));
    REQUIRE(router.AddSegment(6, 1, interval(39, 37)));
    REQUIRE(router.AddSegment(4, 1, interval(76, 64)));
    const std::vector<float> endpoints{0, 6, 7, 38, 39, 75, 76, 139};
    const std::vector<Ids> targets{{8}, {8}, {2}, {2}, {6}, {6}, {4}, {4}};
    std::vector<float> queries(endpoints.size() * dim);
    for (uint64_t i = 0; i < endpoints.size(); ++i) {
        queries[i * dim] = endpoints[i];
    }
    auto profile = router.Calibrate(router_rows(queries, dim), 1, targets).value();
    REQUIRE(profile.rank_counts == Ids({8, 0, 0, 0}));
    REQUIRE(router.SetCalibration(profile));
    auto snapshot = SegmentRouter::Deserialize(router.Serialize().value()).value();
    SearchRequest request;
    request.topk_ = 1;
    std::vector<float> query(dim);
    request.query_ = router_rows(query, dim);
    for (uint64_t i = 0; i < endpoints.size(); ++i) {
        CAPTURE(i);
        query[0] = endpoints[i];
        CHECK(router.Select(request, {0.8}).value() == targets[i]);
        CHECK(snapshot->Select(request, {0.8}).value() == targets[i]);
    }
    // Move the last segment beyond the former endpoint, changing its node count too.
    REQUIRE(router.AddSegment(4, 2, interval(400, 32)));
    CHECK_FALSE(router.SetCalibration(profile));
    REQUIRE(router.SetCalibration(router.Calibrate(request.query_, 1, {{6}}).value()));
    CHECK(router.Select(request, {0.5}).value() == Ids({6}));
    CHECK(snapshot->Select(request, {0.5}).value() == Ids({4}));
}

TEST_CASE("Segment router snapshots own their summaries, versions and active calibration",
          "[ut][segment_router]") {
    const std::vector<float> query(8, 1);
    SearchRequest request;
    request.query_ = router_rows(query);
    request.topk_ = 1;
    const auto reload = [](const SegmentRouter& router) {
        return SegmentRouter::Deserialize(router.Serialize().value()).value();
    };
    constexpr uint64_t version = uint64_t{1} << 40;
    const Ids selected{5, 9, 12};
    std::shared_ptr<SegmentRouter> restored;
    {
        SegmentRouter router;
        CHECK(reload(router)->Select(request).value().empty());
        REQUIRE(router.AddSegment(5, version, nullptr));
        REQUIRE(router.AddSegment(9, 2, cluster(128, 0)));
        REQUIRE(router.AddSegment(10, 3, cluster(256)));
        REQUIRE(router.AddSegment(12, 4, cluster(1)));
        CHECK(reload(router)->Select(request, {0.5}).value() == Ids({5, 9, 10, 12}));
        auto profile = router.Calibrate(request.query_, 1, {{12}}).value();
        REQUIRE(router.SetCalibration(profile));
        CHECK(router.Select(request, {0.5}).value() == selected);
        auto bytes = router.Serialize().value();
        restored = SegmentRouter::Deserialize(bytes).value();
        CHECK_FALSE(SegmentRouter::Deserialize({nullptr, 0}));
        CHECK_FALSE(SegmentRouter::Deserialize({bytes.data, bytes.size - 1}));
        bytes.data.get()[bytes.size / 2] ^= 1;
        CHECK_FALSE(SegmentRouter::Deserialize(bytes));
    }
    CHECK_FALSE(restored->RemoveSegment(5, version - 1));
    CHECK(restored->Select(request, {0.5}).value() == selected);
    request.threshold_ = 0;
    CHECK(restored->Select(request, {0.5}).value() == Ids({5, 12}));
    request.threshold_.reset();
    REQUIRE(restored->RemoveSegment(5, version));
    CHECK(reload(*restored)->Select(request, {0.5}).value() == Ids({9, 10, 12}));
}

}  // namespace
}  // namespace vsag
