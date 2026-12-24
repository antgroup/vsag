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
#include <string>
#include <vector>

int
main() try {
    vsag::init();

    // The four points at x = 8 form two groups on opposite sides of the query.
    // Their enclosing ball contains the origin, but both groups are far away.
    constexpr int64_t dim = 8;
    const std::vector<float> x{-50, -40, -1, 0, 8, 8, 8, 8, 100, 101, 102, 103, 200, 201, 202, 203};
    std::vector<float> vectors(x.size() * dim, 0);
    for (uint64_t i = 0; i < x.size(); ++i) {
        vectors[i * dim] = x[i];
        if (x[i] == 8) {
            vectors[i * dim + 1] = i % 2 == 0 ? -16 : 16;
        }
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(static_cast<int64_t>(x.size()))
                    ->Dim(dim)
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    vsag::SegmentOptions options;
    options.graph_nodes = 2;
    auto partitions = vsag::balanced_kmeans_partition(base, 4, options).value();

    // BinarySet stands in for remote storage. Keep the summaries in a separate catalog.
    const std::string params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 8,
        "index_param": {"base_quantization_type": "fp32"}
    })";
    std::vector<vsag::BinarySet> storage;
    std::vector<vsag::SegmentSummaryPtr> catalog;
    for (auto& rows : partitions) {
        std::vector<float> data;
        for (auto row : rows) {
            const auto* point = vectors.data() + row * dim;
            data.insert(data.end(), point, point + dim);
        }
        auto segment = vsag::Dataset::Make()
                           ->NumElements(static_cast<int64_t>(rows.size()))
                           ->Dim(dim)
                           ->Ids(rows.data())
                           ->Float32Vectors(data.data())
                           ->Owner(false);
        auto index = vsag::Factory::CreateIndex("brute_force", params).value();
        if (not index->Build(segment).value().empty()) {
            std::cerr << "Some vectors failed to build\n";
            return 1;
        }
        storage.push_back(index->Serialize().value());
        auto summary = vsag::SegmentSummary::Build(segment, options).value();
        auto binary = summary->Serialize().value();
        catalog.push_back(vsag::SegmentSummary::Deserialize(binary).value());
    }

    std::vector<float> origin(dim, 0);
    vsag::SearchRequest request;
    request.query_ = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(origin.data())
                         ->Owner(false);
    request.topk_ = 2;
    request.params_str_ = "{}";
    // A previous shard already returned two hits within squared L2 distance 4.
    // Leave this unset until at least k hits are available.
    request.threshold_ = 4.0F;
    // Keep each index alive while the coordinator consumes its allocator-backed results.
    std::vector<vsag::IndexPtr> opened;
    auto search =
        [&](uint64_t id,
            const vsag::SearchRequest& local) -> tl::expected<vsag::DatasetPtr, vsag::Error> {
        auto index = vsag::Factory::CreateIndex("brute_force", params);
        if (not index) {
            return tl::unexpected(index.error());
        }
        auto loaded = index.value()->Deserialize(storage[id]);
        if (not loaded) {
            return tl::unexpected(loaded.error());
        }
        opened.push_back(index.value());
        return opened.back()->SearchWithRequest(local);
    };

    auto result = vsag::search_segments(catalog, request, search).value();
    std::cout << "Opened " << result.searched << " of " << catalog.size() << " segments, skipped "
              << result.skipped_by_ball << " by ball and " << result.skipped_by_rabitq
              << " by RaBitQ\n";
    // Only the four local segments contribute hits. Merge external hits in the caller.
    const auto& hits = result.neighbors;
    if (hits->GetDim() != 2 or hits->GetIds()[0] != 3 or hits->GetIds()[1] != 2 or
        hits->GetDistances()[0] != 0 or hits->GetDistances()[1] != 1 or
        result.searched != opened.size() or result.searched >= catalog.size()) {
        std::cerr << "Unexpected neighbors or no segment skipped\n";
        return 1;
    }
    return 0;
} catch (const tl::bad_expected_access<vsag::Error>& error) {
    std::cerr << error.error().message << '\n';
    return 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
