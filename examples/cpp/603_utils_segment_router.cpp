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

#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr int64_t DIM = 8;

vsag::DatasetPtr
rows(const std::vector<float>& data) {
    return vsag::Dataset::Make()
        ->NumElements(static_cast<int64_t>(data.size()) / DIM)
        ->Dim(DIM)
        ->Float32Vectors(data.data())
        ->Owner(false);
}

// Each worker publishes only the summary of its immutable segment.
vsag::Binary
build_summary(float center) {
    std::vector<float> points(2 * DIM, 0);
    points[0] = center - 1;
    points[DIM] = center + 1;
    auto summary = vsag::SegmentSummary::Build(rows(points)).value();
    return summary->Serialize().value();
}

void
check(const tl::expected<void, vsag::Error>& result) {
    if (not result) {
        throw std::runtime_error(result.error().message);
    }
}

vsag::Binary
build_snapshot() {
    vsag::SegmentRouter offline;
    // External segment ID, snapshot version, serialized summary.
    check(offline.AddSegment(18, 2, build_summary(-100)));
    check(offline.AddSegment(97, 5, build_summary(100)));
    check(offline.AddSegment(45, 1, build_summary(0)));

    // Offline calibration. For these widely separated groups the exact nearest
    // neighbor always belongs to the segment around the query's center.
    std::vector<float> samples;
    std::vector<std::vector<uint64_t>> truth;
    auto add_samples = [&](float center, uint64_t id) {
        for (int i = 1; i <= 8; ++i) {
            samples.resize(samples.size() + DIM, 0);
            samples[samples.size() - DIM] = center + 0.1F * static_cast<float>(i);
            truth.push_back({id});
        }
    };
    add_samples(-100, 18);
    add_samples(100, 97);
    add_samples(0, 45);
    auto calibration = offline.Calibrate(rows(samples), 1, truth).value();
    check(offline.SetCalibration(calibration));
    return offline.Serialize().value();
}

}  // namespace

int
main() try {
    vsag::init();
    auto snapshot = build_snapshot();

    // Load the published snapshot once on the coordinator, then reuse it across queries.
    auto coordinator = vsag::SegmentRouter::Deserialize(snapshot).value();
    std::vector<float> query(DIM, 0);
    query[0] = 99.5F;
    vsag::SearchRequest request;
    request.query_ = rows(query);
    request.topk_ = 1;
    vsag::RoutingParameters params;
    params.confidence = 0.95;
    auto ids = coordinator->Select(request, params).value();
    for (auto id : ids) {
        // The database resolves this ID, sends the RPC and merges the hits.
        std::cout << "Search segment " << id << '\n';
    }
    return ids == std::vector<uint64_t>{97} ? 0 : 1;
} catch (const tl::bad_expected_access<vsag::Error>& error) {
    std::cerr << error.error().message << '\n';
    return 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
