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

#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "vsag/segment_pruning.h"

namespace vsag {

/// Parameters for a single coordinator-side routing decision.
struct RoutingParameters {
    /// Target probability of retaining every true top-k segment, in (0, 1].
    /// 1 disables probabilistic pruning. This is not a per-neighbor recall guarantee.
    double confidence{1.0};
};

/// Small offline calibration payload. Keep it with the segment manifest in the database.
/// No calibration queries, vector IDs or per-query scores are needed on the coordinator.
struct SegmentRoutingCalibration {
    int64_t topk{0};
    /// All (external segment ID, immutable version) pairs in increasing ID order.
    std::vector<std::pair<uint64_t, uint64_t>> segments;
    /// One bin per rankable segment. Bin i counts queries with worst target rank i + 1.
    /// Queries targeting only unranked segments contribute to the first bin.
    std::vector<uint64_t> rank_counts;
};

/// Routes one dense FP32 KNN query using resident summaries only. No index or RPC access.
/// Concurrent readers are supported. Each change invalidates the active calibration.
/// Keep the database's dispatch snapshot consistent with the registered segment versions.
class SegmentRouter {
public:
    SegmentRouter();
    ~SegmentRouter();
    SegmentRouter(const SegmentRouter&) = delete;
    SegmentRouter&
    operator=(const SegmentRouter&) = delete;

    /// Register an ID or replace its summary with a strictly newer version.
    /// An invalid binary leaves the previous catalog unchanged.
    tl::expected<void, Error>
    AddSegment(uint64_t id, uint64_t version, const Binary& binary);

    /// Register nullptr to keep an unindexed or stale segment unconditionally eligible.
    tl::expected<void, Error>
    AddSegment(uint64_t id, uint64_t version, SegmentSummaryPtr summary);

    /// Remove only the named version. Unknown IDs and mismatches are errors.
    tl::expected<void, Error>
    RemoveSegment(uint64_t id, uint64_t version);

    /// Offline L2 calibration using held-out queries and one list of true top-k segment
    /// IDs per row, including boundary ties. Does not change active routing policy.
    tl::expected<SegmentRoutingCalibration, Error>
    Calibrate(const DatasetPtr& queries,
              int64_t topk,
              const std::vector<std::vector<uint64_t>>& truth_segment_ids) const;

    /// Install a histogram for the current catalog and k. Reject incompatible metadata.
    tl::expected<void, Error>
    SetCalibration(const SegmentRoutingCalibration& calibration);

    /// Publish one snapshot of the versioned summaries and any installed calibration.
    /// The snapshot contains no indexes, raw base vectors or calibration queries.
    tl::expected<Binary, Error>
    Serialize() const;

    /// Restore the catalog and calibration from a complete, checksummed v1 snapshot.
    /// Identical snapshots and requests use the same ranking order on x86-64 and ARM64.
    /// Unverified legacy centers disable only that segment's graph bounds.
    static tl::expected<std::shared_ptr<SegmentRouter>, Error>
    Deserialize(const Binary& snapshot);

    /// Return unique external IDs in ascending order for the caller to dispatch.
    /// Missing calibration, different k, filters and insufficient samples disable rank
    /// pruning. A supplied inclusive request.threshold_ still enables conservative bounds.
    tl::expected<std::vector<uint64_t>, Error>
    Select(const SearchRequest& request, const RoutingParameters& params = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vsag
