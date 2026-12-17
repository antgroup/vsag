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

// What every index that stores bit-packed binary vectors does: vector updates, and the
// configurations and inputs that binary vectors reject.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "binary_vectors.h"
#include "vsag/vsag.h"

using namespace fixtures::binary;

TEST_CASE("Binary indexes update vectors", "[ft][binary]") {
    // HGraph with store_raw_vector keeps a raw datacell next to the binary codes; updates must
    // reach it, because GetRawVectorByIds and the default precise distances read it.
    const auto config = GENERATE(std::make_pair(std::string("brute_force"), false),
                                 std::make_pair(std::string("hgraph"), false),
                                 std::make_pair(std::string("hgraph"), true));
    const std::string& name = config.first;
    const bool store_raw_vector = config.second;
    INFO("index=" << name << " store_raw_vector=" << store_raw_vector);
    const int64_t dim = 100;  // the last byte has four padding bits
    const int64_t count = 600;
    auto data = make_data(dim, count, 2026);
    nlohmann::json index_param = nlohmann::json::object();
    if (store_raw_vector) {
        index_param["store_raw_vector"] = true;
    }
    const auto parameters = create_parameters(dim, index_param);
    auto index = create_index(name, parameters);
    REQUIRE(index->Build(base_dataset(data)).has_value());
    const std::string search = name == "hgraph" ? R"({"hgraph": {"ef_search": 200}})" : "{}";

    const int64_t row = 17;
    const int64_t target = data.ids[row];
    // Writing a vector's own bits back is accepted without force and keeps the vector.
    auto same = index->UpdateVector(target, base_dataset(data, row, row + 1));
    REQUIRE(same.has_value());
    REQUIRE(same.value());

    // A one-bit change keeps the vector closer to its old position than to any neighbor, so the
    // update is accepted without force (HGraph checks this with native binary distances).
    std::vector<uint8_t> nudged(data.row(row), data.row(row) + row_bytes(dim));
    nudged[0] ^= 0x80;
    auto nudge = index->UpdateVector(target, query_dataset(nudged.data(), dim));
    REQUIRE(nudge.has_value());
    REQUIRE(nudge.value());
    REQUIRE(reference_hamming(index->GetRawVectorByIds(&target, 1).value()->GetBinaryVectors(),
                              nudged.data(),
                              dim) == 0.0F);

    // A new vector with garbage in the padding bits of its last byte.
    std::vector<uint8_t> replacement(row_bytes(dim));
    std::mt19937_64 rng(7);
    for (auto& value : replacement) {
        value = static_cast<uint8_t>(rng());
    }
    replacement.back() |= 0x0F;
    auto updated = index->UpdateVector(target, query_dataset(replacement.data(), dim), true);
    REQUIRE(updated.has_value());
    REQUIRE(updated.value());

    // The stored row holds the new bits with the padding cleared.
    auto raw = index->GetRawVectorByIds(&target, 1);
    REQUIRE(raw.has_value());
    const auto* stored = raw.value()->GetBinaryVectors();
    REQUIRE(reference_hamming(stored, replacement.data(), dim) == 0.0F);
    REQUIRE((stored[row_bytes(dim) - 1] & 0x0F) == 0);

    // Searches and distances see the new vector.
    auto knn = index->KnnSearch(query_dataset(replacement.data(), dim), 1, search);
    REQUIRE(knn.has_value());
    REQUIRE(knn.value()->GetIds()[0] == target);
    REQUIRE(knn.value()->GetDistances()[0] == 0.0F);
    auto distance = index->CalcDistanceById(query_dataset(data.row(row), dim), target);
    REQUIRE(distance.has_value());
    REQUIRE(distance.value() == reference_hamming(data.row(row), replacement.data(), dim));

    // The serialized index keeps the update, in every stored copy of the vector.
    auto restored = serialize_round_trip(index, name, parameters);
    auto restored_raw = restored->GetRawVectorByIds(&target, 1);
    REQUIRE(restored_raw.has_value());
    REQUIRE(reference_hamming(restored_raw.value()->GetBinaryVectors(), replacement.data(), dim) ==
            0.0F);
    auto restored_distance = restored->CalcDistanceById(query_dataset(data.row(row), dim), target);
    REQUIRE(restored_distance.has_value());
    REQUIRE(restored_distance.value() == reference_hamming(data.row(row), replacement.data(), dim));

    // GetDataByIds exports the new bits as float32 values where the index keeps raw vectors.
    const bool keeps_raw_vectors = name == "brute_force" or store_raw_vector;
    const std::vector<int64_t> exported_ids = {target, data.ids[0]};
    const std::vector<const uint8_t*> exported_rows = {replacement.data(), data.row(0)};
    check_float32_export(index, dim, exported_ids, exported_rows, keeps_raw_vectors);
    check_float32_export(restored, dim, exported_ids, exported_rows, keeps_raw_vectors);

    // Updates must carry binary vectors of the index dimension.
    std::vector<float> floats(static_cast<uint64_t>(dim), 0.0F);
    auto float_update = vsag::Dataset::Make();
    float_update->NumElements(1)->Dim(dim)->Float32Vectors(floats.data())->Owner(false);
    REQUIRE_FALSE(index->UpdateVector(target, float_update, true).has_value());
    REQUIRE_FALSE(
        index->UpdateVector(target, query_dataset(replacement.data(), dim + 1), true).has_value());
    REQUIRE(reference_hamming(index->GetRawVectorByIds(&target, 1).value()->GetBinaryVectors(),
                              replacement.data(),
                              dim) == 0.0F);
}

TEST_CASE("Binary vectors reject invalid configurations and inputs", "[ft][binary]") {
    const int64_t dim = 64;
    auto data = make_data(dim, 50, 9);

    SECTION("dtype and metric must match") {
        auto hamming_float = vsag::Factory::CreateIndex(
            "brute_force", R"({"dtype": "float32", "metric_type": "hamming", "dim": 64})");
        REQUIRE_FALSE(hamming_float.has_value());
        REQUIRE(hamming_float.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        auto binary_l2 = vsag::Factory::CreateIndex(
            "hgraph", R"({"dtype": "binary", "metric_type": "l2", "dim": 64})");
        REQUIRE_FALSE(binary_l2.has_value());
        REQUIRE(binary_l2.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("only brute_force and hgraph accept binary vectors") {
        for (const auto* name :
             {"ivf", "pyramid", "sindi", "sindi_v2", "warp", "simq", "lazy_hgraph"}) {
            auto index = vsag::Factory::CreateIndex(name, create_parameters(dim));
            REQUIRE_FALSE(index.has_value());
            REQUIRE(index.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE_THAT(index.error().message,
                         Catch::Matchers::ContainsSubstring("supported only by brute_force"));
        }
        // Lazy construction replays dense floating-point rows into its target, so an opt-in
        // lazy hgraph rejects binary vectors as well.
        auto lazy_params = nlohmann::json::parse(create_parameters(dim));
        lazy_params["lazy"] = {{"enabled", true}};
        auto lazy = vsag::Factory::CreateIndex("hgraph", lazy_params.dump());
        REQUIRE_FALSE(lazy.has_value());
        REQUIRE(lazy.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE_THAT(lazy.error().message,
                     Catch::Matchers::ContainsSubstring("dense floating point vectors"));
        lazy_params["lazy"]["enabled"] = false;
        REQUIRE(vsag::Factory::CreateIndex("hgraph", lazy_params.dump()).has_value());
    }

    SECTION("numeric quantizers are rejected") {
        auto hgraph = vsag::Factory::CreateIndex(
            "hgraph", create_parameters(dim, {{"base_quantization_type", "sq8"}}));
        REQUIRE_FALSE(hgraph.has_value());
        REQUIRE_THAT(hgraph.error().message,
                     Catch::Matchers::ContainsSubstring("must be binary when dtype is binary"));
        auto reorder = vsag::Factory::CreateIndex(
            "hgraph", create_parameters(dim, {{"precise_quantization_type", "fp32"}}));
        REQUIRE_FALSE(reorder.has_value());
        auto brute_force = vsag::Factory::CreateIndex(
            "brute_force", create_parameters(dim, {{"base_quantization_type", "fp32"}}));
        REQUIRE_FALSE(brute_force.has_value());
        auto explicit_binary = vsag::Factory::CreateIndex(
            "hgraph", create_parameters(dim, {{"base_quantization_type", "binary"}}));
        REQUIRE(explicit_binary.has_value());
    }

    SECTION("hgraph options that need numeric vectors are rejected at creation") {
        const auto require_rejected = [&](const nlohmann::json& index_param,
                                          const std::string& message) {
            CAPTURE(index_param.dump());
            auto index = vsag::Factory::CreateIndex("hgraph", create_parameters(dim, index_param));
            REQUIRE_FALSE(index.has_value());
            REQUIRE(index.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE_THAT(index.error().message, Catch::Matchers::ContainsSubstring(message));
        };
        // Transform quantization, RaBitQ with its fused layout, and the PiPNN builder.
        require_rejected({{"base_quantization_type", "tq"}, {"tq_chain", "mrle, rabitq"}},
                         "must be binary when dtype is binary");
        require_rejected({{"tq_chain", "mrle, rabitq"}}, "tq_chain requires");
        require_rejected({{"mrle_dim", 32}}, "mrle_dim requires");
        require_rejected({{"base_quantization_type", "rabitq"}},
                         "must be binary when dtype is binary");
        require_rejected({{"rabitq_fused_datacell", true}}, "rabitq_fused_datacell");
        require_rejected({{"graph_type", "pipnn"}}, "PiPNN only supports dense floating-point");
        // MCI: use_mci, and any mci_* parameter, which enables MCI without use_mci.
        require_rejected({{"use_mci", true}}, "parameters[use_mci] enables MCI");
        require_rejected({{"mci_mcs", 100}}, "parameters[mci_mcs] enables MCI");
        require_rejected({{"mci_knng_source", "odescent"}},
                         "parameters[mci_knng_source] enables MCI");
        auto without_mci = create_index("hgraph", create_parameters(dim, {{"use_mci", false}}));
        REQUIRE(without_mci->Build(base_dataset(data)).has_value());
        auto found = without_mci->KnnSearch(
            query_dataset(data.row(0), dim), 1, R"({"hgraph": {"ef_search": 50}})");
        REQUIRE(found.has_value());
        REQUIRE(found.value()->GetDistances()[0] == 0.0F);
    }

    SECTION("operations that need numeric vectors are rejected on a binary index") {
        std::vector<float> floats(static_cast<uint64_t>(dim), 0.0F);
        for (const auto* name : {"brute_force", "hgraph"}) {
            auto index = create_index(name, create_parameters(dim));
            REQUIRE(index->Build(base_dataset(data)).has_value());
            auto single = index->CalcDistanceById(floats.data(), data.ids[0]);
            REQUIRE_FALSE(single.has_value());
            REQUIRE(single.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            auto batch = index->CalcDistancesById(floats.data(), data.ids.data(), 2);
            REQUIRE_FALSE(batch.has_value());
            REQUIRE(batch.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }

        auto hgraph =
            create_index("hgraph", create_parameters(dim, {{"use_conjugate_graph", true}}));
        REQUIRE(hgraph->Build(base_dataset(data)).has_value());
        // Binary codes cannot be swapped for another quantizer.
        REQUIRE_FALSE(hgraph->CheckFeature(vsag::IndexFeature::SUPPORT_TUNE));
        auto tuned = hgraph->Tune(R"({"index_param": {"base_quantization_type": "sq8"}})");
        REQUIRE(tuned.has_value());
        REQUIRE_FALSE(tuned.value());
        // Pretrain interpolates float32 base vectors; Feedback takes binary queries.
        auto pretrain = hgraph->Pretrain({data.ids[0]}, 1, R"({"hgraph": {"ef_search": 20}})");
        REQUIRE_FALSE(pretrain.has_value());
        REQUIRE(pretrain.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        auto early_stop = hgraph->KnnSearch(
            query_dataset(data.row(0), dim),
            3,
            R"({"hgraph": {"ef_search": 20, "early_stop": {"type": "distance"}}})");
        REQUIRE_FALSE(early_stop.has_value());
        REQUIRE(early_stop.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE_THAT(early_stop.error().message,
                     Catch::Matchers::ContainsSubstring("early stop requires l2 or cosine"));
    }

    SECTION("user-defined IO without its storage is an error, not a null datacell") {
        auto hgraph = vsag::Factory::CreateIndex(
            "hgraph", create_parameters(dim, {{"base_io_type", "user_defined_io"}}));
        REQUIRE_FALSE(hgraph.has_value());
        REQUIRE(hgraph.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE_THAT(hgraph.error().message, Catch::Matchers::ContainsSubstring("user_defined_io"));
    }

    SECTION("datasets must carry binary vectors of the index dimension") {
        for (const auto* name : {"brute_force", "hgraph"}) {
            auto index = create_index(name, create_parameters(dim));
            std::vector<float> floats(static_cast<uint64_t>(dim) * 4, 0.0F);
            std::vector<int64_t> ids = {1, 2, 3, 4};
            auto float_base = vsag::Dataset::Make();
            float_base->NumElements(4)
                ->Dim(dim)
                ->Ids(ids.data())
                ->Float32Vectors(floats.data())
                ->Owner(false);
            REQUIRE_FALSE(index->Build(float_base).has_value());

            REQUIRE(index->Build(base_dataset(data)).has_value());
            std::vector<uint8_t> query(row_bytes(dim), 0);
            auto wrong_dim = vsag::Dataset::Make();
            wrong_dim->NumElements(1)->Dim(dim + 1)->BinaryVectors(query.data())->Owner(false);
            REQUIRE_FALSE(
                index->KnnSearch(wrong_dim, 3, R"({"hgraph": {"ef_search": 20}})").has_value());

            // A float query of the right dimension is an error, not a read of missing bits.
            auto float_query = vsag::Dataset::Make();
            float_query->NumElements(1)->Dim(dim)->Float32Vectors(floats.data())->Owner(false);
            const auto* search = R"({"hgraph": {"ef_search": 20}})";
            REQUIRE_FALSE(index->KnnSearch(float_query, 3, search).has_value());
            REQUIRE_FALSE(index->RangeSearch(float_query, 5.0F, search).has_value());
        }
    }
}
