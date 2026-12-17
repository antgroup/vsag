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

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "vsag/vsag.h"

// Bit-packed binary vectors compared with the Hamming distance ("dtype": "binary",
// "metric_type": "hamming"), shared by the binary functional tests of every index: test data,
// parameters, and checks of results against an independent bit-by-bit scalar reference.
namespace fixtures::binary {

inline uint64_t
row_bytes(int64_t dim) {
    return (static_cast<uint64_t>(dim) + 7) / 8;
}

// Logical bit i is (bytes[i / 8] >> (7 - i % 8)) & 1 (MSB-first packing, numpy.packbits).
inline float
reference_hamming(const uint8_t* x, const uint8_t* y, int64_t dim) {
    uint64_t distance = 0;
    for (int64_t i = 0; i < dim; ++i) {
        const auto shift = 7 - (i % 8);
        distance += ((x[i / 8] >> shift) & 1U) != ((y[i / 8] >> shift) & 1U) ? 1 : 0;
    }
    return static_cast<float>(distance);
}

struct BinaryData {
    int64_t dim{0};
    std::vector<uint8_t> bytes;
    std::vector<int64_t> ids;

    [[nodiscard]] int64_t
    count() const {
        return static_cast<int64_t>(ids.size());
    }

    [[nodiscard]] const uint8_t*
    row(int64_t i) const {
        return bytes.data() + static_cast<uint64_t>(i) * row_bytes(dim);
    }
};

// Clustered data: every vector flips each bit of one of `clusters` random centers with
// probability `flip`, so nearest neighbors are meaningful. Padding bits are random too.
inline BinaryData
make_data(int64_t dim, int64_t count, uint64_t seed, int clusters = 16, double flip = 0.1) {
    std::mt19937_64 rng(seed);
    const auto bytes_per_row = row_bytes(dim);
    std::vector<std::vector<uint8_t>> centers(clusters, std::vector<uint8_t>(bytes_per_row));
    for (auto& center : centers) {
        for (auto& value : center) {
            value = static_cast<uint8_t>(rng());
        }
    }
    std::bernoulli_distribution flip_bit(flip);
    BinaryData data;
    data.dim = dim;
    data.bytes.resize(static_cast<uint64_t>(count) * bytes_per_row);
    for (int64_t i = 0; i < count; ++i) {
        const auto& center = centers[rng() % centers.size()];
        uint8_t* row = data.bytes.data() + static_cast<uint64_t>(i) * bytes_per_row;
        for (uint64_t b = 0; b < bytes_per_row; ++b) {
            uint8_t mask = 0;
            for (int bit = 0; bit < 8; ++bit) {
                mask = static_cast<uint8_t>(mask | (flip_bit(rng) ? (1U << bit) : 0U));
            }
            row[b] = static_cast<uint8_t>(center[b] ^ mask);
        }
        data.ids.push_back(1000 + 3 * i);
    }
    return data;
}

inline vsag::DatasetPtr
base_dataset(const BinaryData& data, int64_t begin = 0, int64_t end = -1) {
    end = end < 0 ? data.count() : end;
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(end - begin)
        ->Dim(data.dim)
        ->Ids(data.ids.data() + begin)
        ->BinaryVectors(data.row(begin))
        ->Owner(false);
    return dataset;
}

inline vsag::DatasetPtr
query_dataset(const uint8_t* query, int64_t dim) {
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(1)->Dim(dim)->BinaryVectors(query)->Owner(false);
    return dataset;
}

inline std::string
create_parameters(int64_t dim, const nlohmann::json& index_param = nlohmann::json::object()) {
    nlohmann::json json;
    json["dtype"] = "binary";
    json["metric_type"] = "hamming";
    json["dim"] = dim;
    json["index_param"] = index_param;
    return json.dump();
}

// Exact distances from `query` to every live vector, keyed by id.
inline std::map<int64_t, float>
exact_distances(const BinaryData& data, const uint8_t* query, const std::set<int64_t>& removed) {
    std::map<int64_t, float> result;
    for (int64_t i = 0; i < data.count(); ++i) {
        if (removed.count(data.ids[i]) == 0) {
            result[data.ids[i]] = reference_hamming(query, data.row(i), data.dim);
        }
    }
    return result;
}

inline float
kth_distance(const std::map<int64_t, float>& exact, int64_t k) {
    std::vector<float> values;
    values.reserve(exact.size());
    for (const auto& [id, distance] : exact) {
        values.push_back(distance);
    }
    std::sort(values.begin(), values.end());
    return values[std::min<uint64_t>(k, values.size()) - 1];
}

// The k-NN result of an exact index: every returned distance is the exact distance of its id,
// ids are distinct and live, and the sorted distances equal the k smallest exact distances.
inline void
check_exact_knn(const vsag::DatasetPtr& result, const std::map<int64_t, float>& exact, int64_t k) {
    const auto returned = result->GetDim();
    REQUIRE(returned == std::min<int64_t>(k, static_cast<int64_t>(exact.size())));
    std::vector<float> expected;
    for (const auto& [id, distance] : exact) {
        expected.push_back(distance);
    }
    std::sort(expected.begin(), expected.end());
    std::set<int64_t> seen;
    for (int64_t r = 0; r < returned; ++r) {
        const auto id = result->GetIds()[r];
        REQUIRE(exact.count(id) == 1);
        REQUIRE(seen.insert(id).second);
        REQUIRE(result->GetDistances()[r] == exact.at(id));
        REQUIRE(result->GetDistances()[r] == expected[r]);
    }
}

// The range result of an exact index: precisely the live ids with distance <= radius.
inline void
check_exact_range(const vsag::DatasetPtr& result,
                  const std::map<int64_t, float>& exact,
                  float radius) {
    std::set<int64_t> expected;
    for (const auto& [id, distance] : exact) {
        if (distance <= radius) {
            expected.insert(id);
        }
    }
    std::set<int64_t> returned;
    for (int64_t r = 0; r < result->GetDim(); ++r) {
        const auto id = result->GetIds()[r];
        REQUIRE(result->GetDistances()[r] == exact.at(id));
        REQUIRE(returned.insert(id).second);
    }
    REQUIRE(returned == expected);
}

inline vsag::IndexPtr
create_index(const std::string& name, const std::string& parameters) {
    auto index = vsag::Factory::CreateIndex(name, parameters);
    REQUIRE(index.has_value());
    return index.value();
}

inline vsag::IndexPtr
serialize_round_trip(const vsag::IndexPtr& index,
                     const std::string& name,
                     const std::string& parameters) {
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    auto restored = create_index(name, parameters);
    REQUIRE(restored->Deserialize(stream).has_value());
    return restored;
}

// GetDataByIds exports float32 vectors from an index that keeps raw vectors (BruteForce, or HGraph
// with store_raw_vector): a binary row becomes dim values of 0.0 or 1.0, so the padding bits are
// left out. HGraph without raw vectors exports none, as for the other dtypes.
inline void
check_float32_export(const vsag::IndexPtr& index,
                     int64_t dim,
                     const std::vector<int64_t>& ids,
                     const std::vector<const uint8_t*>& rows,
                     bool keeps_raw_vectors) {
    auto exported = index->GetDataByIds(ids.data(), static_cast<int64_t>(ids.size()));
    REQUIRE(exported.has_value());
    const auto* floats = exported.value()->GetFloat32Vectors();
    if (not keeps_raw_vectors) {
        REQUIRE(floats == nullptr);
        return;
    }
    REQUIRE(floats != nullptr);
    REQUIRE(exported.value()->GetDim() == dim);
    REQUIRE(rows.size() == ids.size());
    const auto bits = static_cast<uint64_t>(dim);
    for (uint64_t r = 0; r < rows.size(); ++r) {
        for (uint64_t b = 0; b < bits; ++b) {
            const auto bit = static_cast<float>((rows[r][b / 8] >> (7 - b % 8)) & 1U);
            REQUIRE(floats[r * bits + b] == bit);
        }
    }
}

// A removed id follows the CalcDistanceById contract: the single-ID form fails with
// INVALID_ARGUMENT, and the batch form reports NaN with a false validity flag next to a live id.
inline void
check_removed_distance(const vsag::IndexPtr& index,
                       const BinaryData& data,
                       const uint8_t* query,
                       const std::set<int64_t>& removed) {
    const int64_t dim = data.dim;
    const int64_t gone = *removed.begin();
    int64_t kept_row = -1;
    for (int64_t i = 0; i < data.count() and kept_row < 0; ++i) {
        if (removed.count(data.ids[i]) == 0) {
            kept_row = i;
        }
    }
    REQUIRE(kept_row >= 0);
    const int64_t kept = data.ids[kept_row];
    const float kept_distance = exact_distances(data, query, removed).at(kept);
    auto single = index->CalcDistanceById(query_dataset(query, dim), gone);
    REQUIRE_FALSE(single.has_value());
    REQUIRE(single.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    const std::vector<int64_t> probe = {kept, gone};
    auto batch = index->CalcDistancesById(query_dataset(query, dim), probe.data(), 2);
    REQUIRE(batch.has_value());
    const auto* valids = batch.value()->GetValids();
    REQUIRE(valids != nullptr);
    REQUIRE(valids[0]);
    REQUIRE(batch.value()->GetDistances()[0] == kept_distance);
    REQUIRE_FALSE(valids[1]);
    REQUIRE(std::isnan(batch.value()->GetDistances()[1]));

    // Two binary queries in one dataset read their ids row by row and get one validity flag per
    // output entry; with a top-k an invalid entry ranks last, so the live id is the one kept.
    const auto bytes = row_bytes(dim);
    std::vector<uint8_t> queries(2 * bytes);
    std::copy_n(query, bytes, queries.data());
    std::copy_n(data.row(kept_row), bytes, queries.data() + bytes);
    auto two = vsag::Dataset::Make();
    two->NumElements(2)->Dim(dim)->BinaryVectors(queries.data())->Owner(false);
    const std::vector<int64_t> rows = {kept, gone, gone, kept};
    auto all = index->CalcDistancesById(two, rows.data(), 2);
    REQUIRE(all.has_value());
    REQUIRE(all.value()->GetNumElements() == 2);
    REQUIRE(all.value()->GetDim() == 2);
    const auto* all_valids = all.value()->GetValids();
    const auto* all_dists = all.value()->GetDistances();
    REQUIRE(all_valids != nullptr);
    REQUIRE(all_valids[0]);
    REQUIRE(all_dists[0] == kept_distance);
    REQUIRE_FALSE(all_valids[1]);
    REQUIRE(std::isnan(all_dists[1]));
    REQUIRE_FALSE(all_valids[2]);
    REQUIRE(std::isnan(all_dists[2]));
    REQUIRE(all_valids[3]);
    REQUIRE(all_dists[3] == 0.0F);  // the second query is the stored row of `kept`
    auto top1 = index->CalcDistancesById(two, rows.data(), 2, true, 1);
    REQUIRE(top1.has_value());
    REQUIRE(top1.value()->GetDim() == 1);
    REQUIRE(top1.value()->GetValids() != nullptr);
    for (int64_t q = 0; q < 2; ++q) {
        REQUIRE(top1.value()->GetIds()[q] == kept);
        REQUIRE(top1.value()->GetValids()[q]);
    }
    REQUIRE(top1.value()->GetDistances()[0] == kept_distance);
    REQUIRE(top1.value()->GetDistances()[1] == 0.0F);
}

}  // namespace fixtures::binary
