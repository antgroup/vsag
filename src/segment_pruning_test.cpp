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

#include "vsag/segment_pruning.h"

#include <fmt/format.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <optional>
#include <random>
#include <vector>

#include "unittest.h"
#include "vsag/factory.h"
#include "vsag/index.h"

namespace vsag {
namespace {

IndexPtr
build_exact_index(const DatasetPtr& rows, const std::string& metric) {
    const auto params = fmt::format(R"({{"dtype":"float32","dim":{},"metric_type":"{}",)"
                                    R"("index_param":{{"base_quantization_type":"fp32"}}}})",
                                    rows->GetDim(),
                                    metric);
    auto index = Factory::CreateIndex("brute_force", params);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(rows).has_value());
    return index.value();
}

void
check_segment_search(const std::vector<SegmentSummaryPtr>& summaries,
                     const std::vector<IndexPtr>& indexes,
                     const SearchRequest& request,
                     const DatasetPtr& truth) {
    auto ceiling = request.threshold_;
    std::vector<float> seen;
    std::vector<uint32_t> calls(indexes.size());
    const auto search = [&](uint64_t segment, const SearchRequest& local) {
        REQUIRE(segment < indexes.size());
        ++calls[segment];
        REQUIRE(calls[segment] == 1);
        CHECK(local.threshold_ == ceiling);
        CHECK(local.topk_ == request.topk_);
        auto hits = indexes[segment]->SearchWithRequest(local);
        REQUIRE(hits.has_value());
        for (int64_t i = 0; i < hits.value()->GetDim(); ++i) {
            seen.push_back(hits.value()->GetDistances()[i]);
        }
        if (static_cast<int64_t>(seen.size()) >= request.topk_) {
            std::sort(seen.begin(), seen.end());
            ceiling = seen[request.topk_ - 1];
        }
        return hits;
    };

    auto result = search_segments(summaries, request, search);
    REQUIRE(result.has_value());
    const auto& stats = result.value();
    CHECK(stats.searched == std::accumulate(calls.begin(), calls.end(), uint64_t{0}));
    CHECK(stats.searched + stats.skipped_by_ball + stats.skipped_by_rabitq == indexes.size());
    for (uint64_t i = 0; i < summaries.size(); ++i) {
        if (summaries[i] == nullptr) {
            CHECK(calls[i] == 1);
        }
    }
    int64_t expected = 0;
    while (expected < std::min(request.topk_, truth->GetDim()) and
           (not request.threshold_ or truth->GetDistances()[expected] <= *request.threshold_)) {
        ++expected;
    }
    REQUIRE(stats.neighbors != nullptr);
    REQUIRE(stats.neighbors->GetDim() == expected);
    for (int64_t i = 0; i < expected; ++i) {
        CHECK(stats.neighbors->GetIds()[i] == truth->GetIds()[i]);
        CHECK(stats.neighbors->GetDistances()[i] == truth->GetDistances()[i]);
    }
}

TEST_CASE("Segment bounds and merged KNN match a single FP32 scan", "[ut][segment_pruning]") {
    const auto dim = GENERATE(3, 8, 31, 64);
    SegmentOptions options;
    options.metric = GENERATE("l2", "ip", "cosine");
    options.graph_nodes = 7;
    CAPTURE(dim, options.metric);
    constexpr int64_t count = 67;
    constexpr uint32_t segments = 5;
    std::mt19937 rng(314159);
    std::uniform_real_distribution<float> random(-3.0F, 3.0F);
    std::vector<float> data(count * dim);
    std::generate(data.begin(), data.end(), [&]() { return random(rng); });
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 1000);
    auto base = Dataset::Make()
                    ->Dim(dim)
                    ->NumElements(count)
                    ->Ids(ids.data())
                    ->Float32Vectors(data.data())
                    ->Owner(false);
    auto full = build_exact_index(base, options.metric);
    auto groups = balanced_kmeans_partition(base, segments, options);
    REQUIRE(groups.has_value());
    REQUIRE(groups.value().size() == segments);
    std::vector<IndexPtr> indexes;
    std::vector<SegmentSummaryPtr> summaries;
    for (const auto& group : groups.value()) {
        REQUIRE(group.size() >= count / segments);
        REQUIRE(group.size() <= (count + segments - 1) / segments);
        std::vector<float> rows;
        std::vector<int64_t> labels;
        for (auto offset : group) {
            REQUIRE(offset >= 0);
            REQUIRE(offset < count);
            labels.push_back(ids[offset]);
            const auto* row = data.data() + offset * dim;
            rows.insert(rows.end(), row, row + dim);
        }
        auto part = Dataset::Make()
                        ->Dim(dim)
                        ->NumElements(static_cast<int64_t>(group.size()))
                        ->Ids(labels.data())
                        ->Float32Vectors(rows.data())
                        ->Owner(false);
        indexes.push_back(build_exact_index(part, options.metric));
        auto summary = SegmentSummary::Build(part, options);
        REQUIRE(summary.has_value());
        auto bytes = summary.value()->Serialize();
        REQUIRE(bytes.has_value());
        auto restored = SegmentSummary::Deserialize(bytes.value());
        REQUIRE(restored.has_value());
        summaries.push_back(restored.value());
    }

    std::vector<float> query(dim);
    for (uint32_t trial = 0; trial < 4; ++trial) {
        CAPTURE(trial);
        std::generate(query.begin(), query.end(), [&]() { return random(rng); });
        SearchRequest request;
        request.query_ =
            Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(query.data())->Owner(false);
        request.params_str_ = "{}";
        request.topk_ = count;
        auto scan = full->SearchWithRequest(request);
        REQUIRE(scan.has_value());
        REQUIRE(scan.value()->GetDim() == count);
        check_segment_search(summaries, indexes, request, scan.value());
        const auto* distances = scan.value()->GetDistances();
        for (uint32_t i = 0; i < segments; ++i) {
            CAPTURE(i);
            auto local = indexes[i]->SearchWithRequest(request);
            REQUIRE(local.has_value());
            REQUIRE(local.value()->GetDim() > 0);
            const float best = local.value()->GetDistances()[0];
            for (float threshold : {best, best - 0.5F, distances[0]}) {
                auto bounded = request;
                bounded.threshold_ = threshold;
                auto probe = summaries[i]->Probe(bounded);
                REQUIRE(probe.has_value());
                CHECK(probe->lower_bound <= best);
                CHECK(probe->upper_bound >= best);
                CHECK(probe->visited_nodes <= options.graph_nodes);
                if (best <= threshold) {
                    CHECK(probe->decision == SegmentDecision::SEARCH);
                }
            }
        }

        auto routing = summaries;
        if (trial == 2) {
            routing[0] = nullptr;
        } else if (trial == 3) {
            // Always reach the next callback, including after the kth hit tightens the bound.
            std::fill(routing.begin(), routing.end(), nullptr);
        }
        const std::optional<float> limits[] = {
            std::nullopt, distances[0] - 1.0F, distances[0], distances[3], distances[30]};
        for (int64_t k : {1, 5, 19}) {
            for (auto limit : limits) {
                CAPTURE(k, limit);
                request.topk_ = k;
                request.threshold_ = limit;
                check_segment_search(routing, indexes, request, scan.value());
            }
        }
    }
}

DatasetPtr
float_rows(const std::vector<float>& values, int64_t dim = 1) {
    return Dataset::Make()
        ->NumElements(static_cast<int64_t>(values.size()) / dim)
        ->Dim(dim)
        ->Float32Vectors(values.data())
        ->Owner(false);
}

TEST_CASE("Graph neighborhoods exclude a hole inside a segment ball", "[ut][segment_pruning]") {
    // Each group of five identical points has four nearest-neighbor edges within the group.
    // Checking only one connected component would be unsafe.
    const std::vector<float> data{-16, 16, -16, 16, -16, 16, -16, 16, -16, 16};
    SegmentOptions options;
    options.graph_nodes = 10;
    auto summary = SegmentSummary::Build(float_rows(data), options).value();
    auto binary = summary->Serialize().value();
    auto restored = SegmentSummary::Deserialize(binary).value();
    options.graph_nodes = 0;
    auto ball = SegmentSummary::Build(float_rows(data), options).value();
    auto compact = ball->Serialize().value();
    REQUIRE(compact.size < binary.size);
    ball = SegmentSummary::Deserialize(compact).value();
    const std::vector<float> origin{0};
    SearchRequest request;
    request.query_ = float_rows(origin);
    CHECK(restored->Probe(request)->visited_nodes == 0);
    request.threshold_ = 1;
    CHECK(ball->Probe(request)->decision == SegmentDecision::SEARCH);
    auto probe = restored->Probe(request).value();
    CHECK(probe.decision == SegmentDecision::SKIP_RABITQ);
    CHECK(probe.visited_nodes == 2);
    CHECK(probe.lower_bound > *request.threshold_);
    CHECK(probe.lower_bound <= 256);
    CHECK(probe.upper_bound >= 256);
    for (float value : {-16.0F, 16.0F}) {
        const std::vector<float> point{value};
        request.query_ = float_rows(point);
        request.threshold_ = 0;
        CHECK(restored->Probe(request)->decision == SegmentDecision::SEARCH);
    }
}

TEST_CASE("Segment search opens only surviving indexes", "[ut][segment_pruning]") {
    const std::vector<float> near{1};
    const std::vector<float> far{10};
    const std::vector<float> split{-16, 16};
    const std::vector<float> query{0};
    auto a = SegmentSummary::Build(float_rows(near)).value();
    auto b = SegmentSummary::Build(float_rows(far)).value();
    auto c = SegmentSummary::Build(float_rows(split)).value();
    std::vector<SegmentSummaryPtr> catalog(63, b);
    catalog[1] = c;
    catalog.push_back(a);
    SearchRequest request;
    request.query_ = float_rows(query);
    request.topk_ = 1;
    int64_t id = 42;
    float dist = 1;
    uint64_t calls = 0;
    auto search = [&](uint64_t offset, const SearchRequest& local) {
        ++calls;
        CHECK(offset == 63);
        CHECK(local.threshold_ == request.threshold_);
        return Dataset::Make()->NumElements(1)->Dim(1)->Ids(&id)->Distances(&dist)->Owner(false);
    };
    for (const auto ceiling : {std::optional<float>{}, std::optional<float>{1}}) {
        request.threshold_ = ceiling;
        auto result = search_segments(catalog, request, search).value();
        CHECK(result.searched == 1);
        CHECK(result.skipped_by_ball == 62);
        CHECK(result.skipped_by_rabitq == 1);
        CHECK(result.neighbors->GetDim() == 1);
        CHECK(result.neighbors->GetIds()[0] == id);
        CHECK(request.threshold_ == ceiling);
    }
    request.threshold_ = 0;
    auto empty = search_segments(catalog, request, search).value();
    CHECK(empty.neighbors->GetDim() == 0);
    CHECK(empty.searched == 0);
    CHECK(calls == 2);
    // A caller-supplied callback may not itself implement threshold filtering.
    auto unbounded = [&](uint64_t, const SearchRequest&) {
        return Dataset::Make()->NumElements(1)->Dim(1)->Ids(&id)->Distances(&dist)->Owner(false);
    };
    CHECK(search_segments({nullptr}, request, unbounded)->neighbors->GetDim() == 0);
    CHECK(search_segments({}, request, unbounded)->neighbors->GetDim() == 0);
}

TEST_CASE("Segment pruning validates inputs before opening indexes", "[ut][segment_pruning]") {
    const std::vector<float> data{1, 2};
    const std::vector<float> query{1};
    const auto base = float_rows(data);
    auto summary = SegmentSummary::Build(base).value();
    auto bytes = summary->Serialize().value();
    CHECK(SegmentSummary::Deserialize({nullptr, 0}).error().type == ErrorType::INVALID_BINARY);
    CHECK(SegmentSummary::Deserialize({bytes.data, bytes.size - 1}).error().type ==
          ErrorType::INVALID_BINARY);
    bytes.data.get()[bytes.size / 2] ^= 1;
    CHECK(SegmentSummary::Deserialize(bytes).error().type == ErrorType::INVALID_BINARY);
    CHECK(not SegmentSummary::Build(nullptr));
    CHECK(not balanced_kmeans_partition(base, 0));
    CHECK(not balanced_kmeans_partition(base, 3));
    CHECK(not SegmentSummary::Build(base, {"l2", 0, 2}));
    CHECK(not SegmentSummary::Build(base, {"l2", 1, 257}));
    CHECK(not SegmentSummary::Build(base, {"unknown"}));
    // Inject raw FP32 data so finite-math-only cannot fold away the invalid inputs.
    const uint32_t nan_bits = 0x7FC00000U;
    const uint32_t infinity_bits = 0x7F800000U;
    std::vector<float> invalid(1);
    std::memcpy(invalid.data(), &nan_bits, sizeof(float));
    CHECK(not SegmentSummary::Build(float_rows(invalid)));
    SearchRequest request;
    CHECK(not summary->Probe(request));
    request.query_ = base;
    CHECK(not summary->Probe(request));
    request.query_ = float_rows(data, 2);
    CHECK(not summary->Probe(request));
    request.query_ = float_rows(query);
    request.threshold_ = 0;
    std::memcpy(&*request.threshold_, &infinity_bits, sizeof(float));
    CHECK(not summary->Probe(request));
    request.threshold_.reset();
    request.mode_ = SearchMode::RANGE_SEARCH;
    CHECK(not summary->Probe(request));
    request.mode_ = SearchMode::KNN_SEARCH;
    request.distance_batch_func_ = [](const int64_t*, uint64_t, float*) {};
    CHECK(not summary->Probe(request));
    request.distance_batch_func_ = nullptr;
    CHECK(not search_segments({summary}, request, {}));
    auto other = SegmentSummary::Build(base, {"ip"}).value();
    uint64_t calls = 0;
    auto fail = [&](uint64_t, const SearchRequest&) -> tl::expected<DatasetPtr, Error> {
        ++calls;
        return tl::unexpected(Error(ErrorType::READ_ERROR, "segment unavailable"));
    };
    CHECK(not search_segments({summary, other}, request, fail));
    CHECK(calls == 0);
    CHECK(search_segments({summary}, request, fail).error().type == ErrorType::READ_ERROR);
    CHECK(calls == 1);
}

TEST_CASE("Segment L2 pruning allows FP32 underflow at the boundary", "[ut][segment_pruning]") {
    const std::vector<float> tiny(8, 1e-19F);
    const std::vector<float> zero(8, 0);
    auto summary = SegmentSummary::Build(float_rows(tiny, 8)).value();
    SearchRequest request;
    request.query_ = float_rows(zero, 8);
    request.threshold_ = 0;
    CHECK(summary->Probe(request)->decision == SegmentDecision::SEARCH);
}

}  // namespace
}  // namespace vsag
