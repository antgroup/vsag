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

// BruteForce with bit-packed binary vectors and the Hamming distance.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "binary_vectors.h"
#include "vsag/vsag.h"

using namespace fixtures::binary;

namespace {

// Fails every allocation, to exercise out-of-memory paths.
class FailingAllocator : public vsag::Allocator {
public:
    std::string
    Name() override {
        return "FailingAllocator";
    }

    void*
    Allocate(uint64_t size) override {
        (void)size;
        return nullptr;
    }

    void
    Deallocate(void* p) override {
        (void)p;
    }

    void*
    Reallocate(void* p, uint64_t size) override {
        (void)p;
        (void)size;
        return nullptr;
    }
};

}  // namespace

TEST_CASE("Binary BruteForce returns exact Hamming results", "[ft][binary][bruteforce]") {
    const int64_t dim = GENERATE(1, 7, 8, 9, 63, 64, 65, 127, 128, 256, 1000);
    const int64_t count = dim < 16 ? 300 : 1200;
    const int64_t k = 10;
    auto data = make_data(dim, count, static_cast<uint64_t>(dim));
    const auto parameters = create_parameters(dim);
    auto index = create_index("brute_force", parameters);
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_METRIC_TYPE_HAMMING));
    REQUIRE(index->Build(base_dataset(data)).has_value());
    REQUIRE(index->GetNumElements() == count);

    std::mt19937_64 rng(dim + 1);
    std::vector<uint8_t> query(row_bytes(dim));
    const std::set<int64_t> none;
    for (int q = 0; q < 8; ++q) {
        for (auto& value : query) {
            value = static_cast<uint8_t>(rng());
        }
        if (q % 2 == 1) {
            // Queries equal to stored vectors (with garbage in the padding bits).
            const auto* row = data.row(static_cast<int64_t>(rng() % count));
            std::copy(row, row + row_bytes(dim) - 1, query.begin());
            query.back() = static_cast<uint8_t>(row[row_bytes(dim) - 1] ^ (0xFFU >> (dim % 8)));
            if (dim % 8 == 0) {
                query.back() = row[row_bytes(dim) - 1];
            }
        }
        const auto exact = exact_distances(data, query.data(), none);
        auto knn = index->KnnSearch(query_dataset(query.data(), dim), k, "{}");
        REQUIRE(knn.has_value());
        check_exact_knn(knn.value(), exact, k);

        for (float radius : {0.0F, kth_distance(exact, k), kth_distance(exact, k) + 0.5F}) {
            auto range = index->RangeSearch(query_dataset(query.data(), dim), radius, "{}");
            REQUIRE(range.has_value());
            check_exact_range(range.value(), exact, radius);
        }

        // An ID filter keeps only even positions; the result is exact over the kept ids.
        std::set<int64_t> odd_ids;
        for (int64_t i = 1; i < count; i += 2) {
            odd_ids.insert(data.ids[i]);
        }
        // A std::function filter returns true for the ids to exclude.
        auto exclude_odd = [&odd_ids](int64_t id) { return odd_ids.count(id) != 0; };
        auto filtered = index->KnnSearch(query_dataset(query.data(), dim), k, "{}", exclude_odd);
        REQUIRE(filtered.has_value());
        check_exact_knn(filtered.value(), exact_distances(data, query.data(), odd_ids), k);

        std::vector<int64_t> ids = {data.ids[0], data.ids[count / 2], data.ids[count - 1], -7};
        auto distances = index->CalcDistancesById(
            query_dataset(query.data(), dim), ids.data(), static_cast<int64_t>(ids.size()));
        REQUIRE(distances.has_value());
        const auto* valids = distances.value()->GetValids();
        REQUIRE(valids != nullptr);
        for (int64_t i = 0; i < 3; ++i) {
            REQUIRE(valids[i]);
            REQUIRE(distances.value()->GetDistances()[i] == exact.at(ids[i]));
        }
        // An unknown id is reported as NaN with a false validity flag.
        REQUIRE_FALSE(valids[3]);
        REQUIRE(std::isnan(distances.value()->GetDistances()[3]));
        auto single = index->CalcDistanceById(query_dataset(query.data(), dim), data.ids[1]);
        REQUIRE(single.has_value());
        REQUIRE(single.value() == exact.at(data.ids[1]));
    }

    // Stored codes are the input bits with the padding cleared.
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS));
    std::vector<int64_t> wanted = {data.ids[3], data.ids[count - 2]};
    auto raw = index->GetRawVectorByIds(wanted.data(), 2);
    REQUIRE(raw.has_value());
    REQUIRE(raw.value()->GetDim() == dim);
    REQUIRE(raw.value()->GetBinaryVectors() != nullptr);
    REQUIRE(raw.value()->GetFloat32Vectors() == nullptr);
    REQUIRE(reference_hamming(raw.value()->GetBinaryVectors(), data.row(3), dim) == 0.0F);
    REQUIRE(reference_hamming(raw.value()->GetBinaryVectors() + row_bytes(dim),
                              data.row(count - 2),
                              dim) == 0.0F);
    FailingAllocator failing;
    auto no_memory = index->GetRawVectorByIds(wanted.data(), 2, &failing);
    REQUIRE_FALSE(no_memory.has_value());
    REQUIRE(no_memory.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
    check_float32_export(index, dim, wanted, {data.row(3), data.row(count - 2)}, true);
}

TEST_CASE("Binary BruteForce adds and scans with several threads",
          "[ft][binary][bruteforce][concurrent]") {
    const int64_t dim = 200;
    const int64_t count = 3000;
    const int64_t k = 20;
    auto data = make_data(dim, count, 31);
    // thread_count gives the index a thread pool, which Build and Add use for the inserts.
    auto index = create_index("brute_force", create_parameters(dim, {{"thread_count", 4}}));
    REQUIRE(index->Build(base_dataset(data, 0, 1000)).has_value());
    REQUIRE(index->Add(base_dataset(data, 1000, count)).has_value());
    REQUIRE(index->GetNumElements() == count);

    std::mt19937_64 rng(5);
    std::vector<uint8_t> query(row_bytes(dim));
    for (int q = 0; q < 5; ++q) {
        for (auto& value : query) {
            value = static_cast<uint8_t>(rng());
        }
        const auto exact = exact_distances(data, query.data(), {});
        // A parallel scan splits the ids into chunks with one heap each, then merges them.
        for (const auto* search : {"{}", R"({"brute_force": {"parallelism": 4}})"}) {
            INFO("search=" << search);
            auto knn = index->KnnSearch(query_dataset(query.data(), dim), k, search);
            REQUIRE(knn.has_value());
            check_exact_knn(knn.value(), exact, k);
        }
        const auto radius = kth_distance(exact, k);
        auto range =
            index->RangeSearch(query_dataset(query.data(), dim), radius, R"({"parallelism": 3})");
        REQUIRE(range.has_value());
        check_exact_range(range.value(), exact, radius);
    }
}

TEST_CASE("Binary BruteForce add, remove and serialization", "[ft][binary][bruteforce]") {
    const int64_t dim = GENERATE(65, 256);
    const int64_t count = 800;
    const int64_t k = 15;
    auto data = make_data(dim, count, 77 + static_cast<uint64_t>(dim));
    const auto parameters = create_parameters(dim);
    auto index = create_index("brute_force", parameters);
    REQUIRE(index->Build(base_dataset(data, 0, count / 2)).has_value());
    REQUIRE(index->Add(base_dataset(data, count / 2, count)).has_value());
    REQUIRE(index->GetNumElements() == count);

    // Force removal moves the last stored row into the freed slot, so it also checks that
    // packed rows are copied with the binary code size.
    std::set<int64_t> removed;
    for (int64_t i = 0; i < count; i += 9) {
        REQUIRE(index->Remove(data.ids[i], vsag::RemoveMode::FORCE_REMOVE).has_value());
        removed.insert(data.ids[i]);
    }
    REQUIRE(index->GetNumElements() == count - static_cast<int64_t>(removed.size()));
    auto restored = serialize_round_trip(index, "brute_force", parameters);
    REQUIRE(restored->GetNumElements() == index->GetNumElements());

    // Marked removals hide ids from both indexes without moving data.
    for (int64_t i = 4; i < count; i += 13) {
        if (removed.insert(data.ids[i]).second) {
            REQUIRE(index->Remove(data.ids[i]).has_value());
            REQUIRE(restored->Remove(data.ids[i]).has_value());
        }
    }
    REQUIRE(restored->GetNumElements() == count - static_cast<int64_t>(removed.size()));

    std::mt19937_64 rng(dim);
    std::vector<uint8_t> query(row_bytes(dim));
    for (int q = 0; q < 6; ++q) {
        for (auto& value : query) {
            value = static_cast<uint8_t>(rng());
        }
        const auto exact = exact_distances(data, query.data(), removed);
        for (const auto& candidate : {index, restored}) {
            auto knn = candidate->KnnSearch(query_dataset(query.data(), dim), k, "{}");
            REQUIRE(knn.has_value());
            check_exact_knn(knn.value(), exact, k);
            const auto radius = kth_distance(exact, k);
            auto range = candidate->RangeSearch(query_dataset(query.data(), dim), radius, "{}");
            REQUIRE(range.has_value());
            check_exact_range(range.value(), exact, radius);
        }
    }
    for (const auto& candidate : {index, restored}) {
        check_removed_distance(candidate, data, query.data(), removed);
    }
}

TEST_CASE("Binary BruteForce computes distances for several queries", "[ft][binary][bruteforce]") {
    // The query rows are ceil(dim / 8) bytes apart (dim is no multiple of eight), and the ids are
    // row-major: query q is compared with ids[q * candidates + j].
    const int64_t dim = 65;
    const int64_t queries = 3;
    const int64_t candidates = 4;
    auto data = make_data(dim, 200, 3757);
    auto index = create_index("brute_force", create_parameters(dim));
    REQUIRE(index->Build(base_dataset(data)).has_value());
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID));

    const int64_t first_query = 10;
    std::vector<int64_t> rows;
    std::vector<int64_t> ids;
    for (int64_t q = 0; q < queries; ++q) {
        for (int64_t j = 0; j < candidates; ++j) {
            rows.push_back((q * 31 + j * 17 + 5) % data.count());
            ids.push_back(data.ids[rows.back()]);
        }
    }
    auto query = vsag::Dataset::Make();
    query->NumElements(queries)->Dim(dim)->BinaryVectors(data.row(first_query))->Owner(false);
    auto result = index->CalcDistancesById(query, ids.data(), candidates);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetNumElements() == queries);
    REQUIRE(result.value()->GetDim() == candidates);
    for (int64_t q = 0; q < queries; ++q) {
        const auto* row = data.row(first_query + q);
        for (int64_t j = 0; j < candidates; ++j) {
            const auto i = q * candidates + j;
            const auto expected = reference_hamming(row, data.row(rows[i]), dim);
            REQUIRE(result.value()->GetDistances()[i] == expected);
            auto single = index->CalcDistanceById(query_dataset(row, dim), ids[i]);
            REQUIRE(single.has_value());
            REQUIRE(single.value() == expected);
        }
    }
}
