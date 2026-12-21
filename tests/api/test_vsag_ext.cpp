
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

#include <fmt/format.h>

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <fstream>
#include <memory>

#include "functest.h"
#include "vsag/dataset.h"
#include "vsag/vsag_ext.h"

TEST_CASE("Test DatasetHandler", "[ft][ext]") {
    std::unique_ptr<vsag::ext::DatasetHandler> dh;
    SECTION("make") {
        dh.reset(vsag::ext::DatasetHandler::Make());
    }

    SECTION("make from dataset") {
        auto ds = vsag::Dataset::Make();
        dh.reset(vsag::ext::DatasetHandler::Make(ds));
    }

    REQUIRE(dh != nullptr);
    constexpr int64_t kRows = 100;
    constexpr int64_t kDim = 128;
    auto ids = std::make_unique<int64_t[]>(kRows);
    auto dists = std::make_unique<float[]>(kRows);
    auto f32vectors = std::make_unique<float[]>(kRows * kDim);
    auto i8vectors = std::make_unique<int8_t[]>(kRows * kDim);
    auto binary_vectors = std::make_unique<uint8_t[]>(kRows * kDim / 8);

    dh->Owner(true);
    dh->NumElements(kRows);
    CHECK(dh->GetNumElements() == kRows);
    dh->Dim(kDim);
    CHECK(dh->GetDim() == kDim);
    dh->Dim(kDim);
    CHECK(dh->GetDim() == kDim);
    const auto* expected_ids = ids.get();
    const auto* expected_dists = dists.get();
    const auto* expected_f32 = f32vectors.get();
    const auto* expected_i8 = i8vectors.get();
    const auto* expected_binary = binary_vectors.get();
    dh->Ids(ids.release());
    CHECK(dh->GetIds() == expected_ids);
    dh->Distances(dists.release());
    CHECK(dh->GetDistances() == expected_dists);
    dh->Float32Vectors(f32vectors.release());
    CHECK(dh->GetFloat32Vectors() == expected_f32);
    dh->Int8Vectors(i8vectors.release());
    CHECK(dh->GetInt8Vectors() == expected_i8);
    dh->BinaryVectors(binary_vectors.release());
    CHECK(dh->GetBinaryVectors() == expected_binary);
}

TEST_CASE("Test BitsetHandler", "[ft][ext]") {
    std::unique_ptr<vsag::ext::BitsetHandler> bh(vsag::ext::BitsetHandler::Make());
    REQUIRE(bh != nullptr);
    constexpr int64_t kBit = 12345678;

    CHECK_FALSE(bh->Test(kBit));

    bh->Set(kBit, true);
    CHECK(bh->Test(kBit));
    CHECK(bh->Count() == 1);

    bh->Set(kBit, false);
    CHECK_FALSE(bh->Test(kBit));
    CHECK(bh->Count() == 0);
}

TEST_CASE("Test IndexHandler With Exception", "[ft][ext]") {
    auto make_indexhandler = vsag::ext::IndexHandler::Make("hgraph", "{}");
    REQUIRE_FALSE(make_indexhandler.has_value());
}

TEST_CASE("Test IndexHandler", "[ft][ext]") {
    constexpr int64_t kRows = 100;
    constexpr int64_t kBuildRows = kRows / 2;
    constexpr int64_t kDim = 16;
    constexpr int64_t kTopK = 10;
    constexpr float kRadius = 0.5F;
    // Keep the extension lifecycle coverage on the maintained HGraph schema with FP32 storage.
    const auto parameters = fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "ip",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 100
        }}
    }}
    )",
                                        kDim);
    auto make_indexhandler = vsag::ext::IndexHandler::Make("hgraph", parameters);
    REQUIRE(make_indexhandler.has_value());
    std::unique_ptr<vsag::ext::IndexHandler> index_handler(make_indexhandler.value());

    auto [ids, vectors] = fixtures::generate_ids_and_vectors(kRows, kDim);
    const auto make_base_slice = [&](int64_t offset, int64_t count) {
        std::unique_ptr<vsag::ext::DatasetHandler> slice(vsag::ext::DatasetHandler::Make());
        slice->NumElements(count)
            ->Dim(kDim)
            ->Ids(ids.data() + offset)
            ->Float32Vectors(vectors.data() + offset * kDim)
            ->Owner(false);
        return slice;
    };
    auto build_rows = make_base_slice(0, kBuildRows);
    REQUIRE(index_handler->Build(build_rows.get()).has_value());
    REQUIRE(index_handler->GetNumElements() == kBuildRows);
    auto add_rows = make_base_slice(kBuildRows, kRows - kBuildRows);
    REQUIRE(index_handler->Add(add_rows.get()).has_value());

    auto query_vector = fixtures::generate_vectors(1, kDim);
    std::unique_ptr<vsag::ext::DatasetHandler> query_handler(vsag::ext::DatasetHandler::Make());
    query_handler->NumElements(1)->Dim(kDim)->Float32Vectors(query_vector.data())->Owner(false);
    auto search_parameters = R"(
    {
        "hgraph": {
            "ef_search": 100
        }
    }
    )";

    // search without filter
    {
        auto knn_search = index_handler->KnnSearch(query_handler.get(), kTopK, search_parameters);
        REQUIRE(knn_search.has_value());
        std::unique_ptr<vsag::ext::DatasetHandler> neighbors(knn_search.value());
        REQUIRE(neighbors->GetDim() == kTopK);
        auto range_search =
            index_handler->RangeSearch(query_handler.get(), kRadius, search_parameters);
        REQUIRE(range_search.has_value());
        std::unique_ptr<vsag::ext::DatasetHandler> within_radius(range_search.value());
    }

    // search with filter
    {
        std::unique_ptr<vsag::ext::BitsetHandler> bitset(vsag::ext::BitsetHandler::Make());
        auto knn_search =
            index_handler->KnnSearch(query_handler.get(), kTopK, search_parameters, bitset.get());
        REQUIRE(knn_search.has_value());
        std::unique_ptr<vsag::ext::DatasetHandler> neighbors(knn_search.value());
        REQUIRE(neighbors->GetDim() == kTopK);
        auto range_search = index_handler->RangeSearch(
            query_handler.get(), kRadius, search_parameters, bitset.get());
        REQUIRE(range_search.has_value());
        std::unique_ptr<vsag::ext::DatasetHandler> within_radius(range_search.value());
    }

    // BinarySet round trip.
    {
        auto serialize = index_handler->Serialize();
        REQUIRE(serialize.has_value());

        auto bs = serialize.value();

        auto new_make_indexhandler = vsag::ext::IndexHandler::Make("hgraph", parameters);
        REQUIRE(new_make_indexhandler.has_value());
        std::unique_ptr<vsag::ext::IndexHandler> new_index_handler(new_make_indexhandler.value());
        REQUIRE(new_index_handler->Deserialize(bs).has_value());
        CHECK(new_index_handler->GetNumElements() == kRows);
    }

    // ReaderSet round trip.
    {
        auto serialize = index_handler->Serialize();
        REQUIRE(serialize.has_value());

        auto bs = serialize.value();
        vsag::ReaderSet rs;
        for (const auto& key : bs.GetKeys()) {
            rs.Set(key, std::make_shared<fixtures::TestReader>(bs.Get(key)));
        }
        auto new_make_indexhandler = vsag::ext::IndexHandler::Make("hgraph", parameters);
        REQUIRE(new_make_indexhandler.has_value());
        std::unique_ptr<vsag::ext::IndexHandler> new_index_handler(new_make_indexhandler.value());
        REQUIRE(new_index_handler->Deserialize(rs).has_value());
        CHECK(new_index_handler->GetNumElements() == kRows);
    }

    {
        fixtures::TempDir dir("test_ext");
        const auto path = dir.path + "index.bin";
        std::fstream out_file(path, std::ios::out | std::ios::binary);
        REQUIRE(out_file.is_open());
        REQUIRE(index_handler->Serialize(out_file).has_value());
        out_file.close();

        std::fstream in_file(path, std::ios::in | std::ios::binary);
        REQUIRE(in_file.is_open());
        auto new_make_indexhandler = vsag::ext::IndexHandler::Make("hgraph", parameters);
        REQUIRE(new_make_indexhandler.has_value());
        std::unique_ptr<vsag::ext::IndexHandler> new_index_handler(new_make_indexhandler.value());
        auto deserialize = new_index_handler->Deserialize(in_file);
        REQUIRE(deserialize.has_value());

        CHECK(new_index_handler->GetNumElements() == kRows);
    }

    CHECK(index_handler->GetNumElements() == kRows);
    CHECK(index_handler->GetMemoryUsage() > 0);
}
