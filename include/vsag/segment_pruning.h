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
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "vsag/binaryset.h"
#include "vsag/errors.h"
#include "vsag/expected.hpp"
#include "vsag/search_request.h"

namespace vsag {

/// Options for immutable dense FP32 segments.
struct SegmentOptions {
    /// Must match all segment indexes. Supported values are l2, ip and cosine.
    std::string metric{"l2"};
    /// Maximum Lloyd iterations per balanced split. Must be positive.
    uint32_t iterations{8};
    /// Maximum number of 1-bit RaBitQ representatives per segment, 0 to 256 (0 disables it).
    uint32_t graph_nodes{32};
};

/// Partition a nonempty dataset into segment_count groups of original row offsets.
/// Group sizes differ by at most one. graph_nodes only applies to SegmentSummary::Build.
tl::expected<std::vector<std::vector<int64_t>>, Error>
balanced_kmeans_partition(const DatasetPtr& base,
                          uint32_t segment_count,
                          const SegmentOptions& options = {});

enum class SegmentDecision { SEARCH, SKIP_BALL, SKIP_RABITQ };

/// Bounds on the minimum distance before ID or attribute filters, in VSAG score units.
struct SegmentProbe {
    SegmentDecision decision{SegmentDecision::SEARCH};
    double lower_bound{0};
    double upper_bound{0};
    uint32_t visited_nodes{0};
};

class SegmentSummary;
using SegmentSummaryPtr = std::shared_ptr<const SegmentSummary>;

/// Called only for surviving segments. Return a single query's IDs and final FP32 distances.
using SegmentSearchFn =
    std::function<tl::expected<DatasetPtr, Error>(uint64_t segment, const SearchRequest& request)>;

struct SegmentSearchResult {
    /// Sorted IDs and distances from the supplied segments only.
    DatasetPtr neighbors;
    uint64_t searched{0};
    uint64_t skipped_by_ball{0};
    uint64_t skipped_by_rabitq{0};
    uint64_t visited_nodes{0};
};

/// Without an initial threshold, try the smallest ball upper bound first. Remaining
/// segments follow increasing lower bounds. A null summary always triggers search.
/// request.threshold_ is the inclusive external kth distance, unset until k hits exist.
/// The callback must use the same metric, globally unique IDs and exact final scores.
/// Supports a single dense KNN query. The caller merges any external hits separately.
tl::expected<SegmentSearchResult, Error>
search_segments(const std::vector<SegmentSummaryPtr>& summaries,
                const SearchRequest& request,
                const SegmentSearchFn& search);

/// Immutable routing metadata. Keep it resident independently of the segment index.
/// Rebuild before publishing added or changed vectors, or use a null summary until rebuilt.
class SegmentSummary {
public:
    /// Build from every row in a nonempty segment. Does not retain the input.
    static tl::expected<SegmentSummaryPtr, Error>
    Build(const DatasetPtr& base, const SegmentOptions& options = {});

    /// Decide whether to open this segment using the request's inclusive distance ceiling.
    tl::expected<SegmentProbe, Error>
    Probe(const SearchRequest& request) const;

    /// Serialize the ball, graph and RaBitQ model independently of vector data.
    tl::expected<Binary, Error>
    Serialize() const;

    /// Restore routing metadata. Only verified centers can be used for graph bounds.
    /// An unrecognized legacy center checksum still permits ball checks and ranking.
    static tl::expected<SegmentSummaryPtr, Error>
    Deserialize(const Binary& binary);

private:
    friend class SegmentRouter;

    struct Impl;
    explicit SegmentSummary(std::shared_ptr<Impl> impl);
    std::shared_ptr<const Impl> impl_;

    friend tl::expected<SegmentSearchResult, Error>
    search_segments(const std::vector<SegmentSummaryPtr>& summaries,
                    const SearchRequest& request,
                    const SegmentSearchFn& search);
};

}  // namespace vsag
