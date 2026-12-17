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

#include "stored_param_index_creator.h"

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "data_type.h"
#include "inner_string_params.h"
#include "metric_type.h"
#include "storage/serialization.h"
#include "storage/stream_reader.h"
#include "unittest.h"
#include "vsag/constants.h"
#include "vsag/dataset.h"
#include "vsag/errors.h"
#include "vsag/factory.h"
#include "vsag/index.h"

namespace {

constexpr const char* HGRAPH_SQ8_BUILD_PARAM = R"({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 32,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 16,
        "ef_construction": 100
    }
})";

constexpr const char* HGRAPH_REORDER_BUILD_PARAM = R"({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 32,
    "index_param": {
        "base_quantization_type": "sq8",
        "precise_quantization_type": "fp32",
        "max_degree": 16,
        "ef_construction": 100,
        "use_reorder": true
    }
})";

constexpr const char* IVF_SQ8_BUILD_PARAM = R"({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 32,
    "index_param": {
        "base_quantization_type": "sq8",
        "buckets_count": 4
    }
})";

constexpr const char* PYRAMID_STATIC_BUILD_PARAM = R"({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 8,
    "index_param": {
        "base_quantization_type": "fp32",
        "graph_type": "nsw",
        "max_degree": 4,
        "ef_construction": 8,
        "alpha": 1.2,
        "graph_iter_turn": 1,
        "neighbor_sample_rate": 0.2,
        "no_build_levels": [],
        "index_min_size": 100,
        "use_reorder": false,
        "store_paths": true
    }
})";

constexpr const char* BRUTE_FORCE_BUILD_PARAM = R"({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 32,
    "index_param": {
        "base_quantization_type": "fp32"
    }
})";

constexpr const char* SINDI_BUILD_PARAM = R"({
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 256,
    "index_param": {
        "use_reorder": true,
        "doc_prune_ratio": 0.0,
        "window_size": 10000,
        "term_id_limit": 2000,
        "use_quantization": false,
        "remap_term_ids": false
    }
})";

constexpr const char* SINDI_V2_BUILD_PARAM = R"({
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 256,
    "index_param": {
        "use_reorder": true,
        "doc_prune_ratio": 0.0,
        "window_size": 10000,
        "term_id_limit": 2000,
        "use_quantization": false,
        "remap_term_ids": false
    }
})";

constexpr const char* HGRAPH_SEARCH_PARAM = R"({"hgraph": {"ef_search": 64}})";
constexpr const char* IVF_SEARCH_PARAM = R"({"ivf": {"scan_buckets_count": 4}})";
constexpr const char* PYRAMID_SEARCH_PARAM = R"({"pyramid": {"ef_search": 64}})";
constexpr const char* BRUTE_FORCE_SEARCH_PARAM = "";
constexpr const char* SINDI_SEARCH_PARAM =
    R"({"sindi": {"n_candidate": 20, "query_prune_ratio": 0.0, "term_prune_ratio": 0.0}})";
constexpr const char* SINDI_V2_SEARCH_PARAM =
    R"({"sindi_v2": {"n_candidate": 20, "query_prune_ratio": 0.0, "term_prune_ratio": 0.0}})";

vsag::DatasetPtr
make_dense_dataset(uint64_t count, uint64_t dim, uint64_t seed, bool with_paths = false) {
    std::mt19937 generator(static_cast<uint32_t>(seed));
    std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
    auto* vectors = new float[count * dim];
    auto* ids = new int64_t[count];
    for (uint64_t i = 0; i < count; ++i) {
        ids[i] = static_cast<int64_t>(i);
        for (uint64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = distribution(generator);
        }
    }
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(static_cast<int64_t>(count))
        ->Dim(static_cast<int64_t>(dim))
        ->Float32Vectors(vectors)
        ->Ids(ids)
        ->Owner(true);
    if (with_paths) {
        auto* paths = new std::string[count];
        for (uint64_t i = 0; i < count; ++i) {
            paths[i] = "root/" + std::to_string(i % 4);
        }
        dataset->Paths(paths);
    }
    return dataset;
}

vsag::DatasetPtr
make_sparse_dataset(uint64_t count, uint64_t dim, uint64_t nnz, uint64_t seed) {
    std::mt19937 generator(static_cast<uint32_t>(seed));
    std::uniform_real_distribution<float> distribution(0.1F, 1.0F);
    // The dataset takes the ownership of the sparse vectors and of each per-vector buffer, so
    // everything is allocated with new[] and released by ~DatasetImpl.
    auto* sparse_vectors = new vsag::SparseVector[count];
    auto* ids = new int64_t[count];
    for (uint64_t i = 0; i < count; ++i) {
        std::set<uint32_t> terms;
        while (terms.size() < nnz) {
            terms.insert(static_cast<uint32_t>(generator() % dim));
        }
        sparse_vectors[i].len_ = static_cast<uint32_t>(nnz);
        sparse_vectors[i].ids_ = new uint32_t[nnz];
        sparse_vectors[i].vals_ = new float[nnz];
        uint64_t offset = 0;
        for (const auto term : terms) {
            sparse_vectors[i].ids_[offset] = term;
            sparse_vectors[i].vals_[offset] = distribution(generator);
            ++offset;
        }
        ids[i] = static_cast<int64_t>(i);
    }
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(static_cast<int64_t>(count))
        ->Dim(static_cast<int64_t>(dim))
        ->SparseVectors(sparse_vectors)
        ->Ids(ids)
        ->Owner(true);
    return dataset;
}

std::string
serialize_index(const vsag::IndexPtr& index) {
    std::ostringstream out_stream;
    REQUIRE(index->Serialize(out_stream).has_value());
    return out_stream.str();
}

vsag::JsonType
read_basic_info(const std::string& serialized) {
    std::istringstream in_stream(serialized);
    vsag::IOStreamReader reader(in_stream);
    auto footer = vsag::Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    auto metadata = footer->GetMetadata();
    REQUIRE(metadata != nullptr);
    // Get() returns a non-owning view over the footer metadata; copy it before the footer dies.
    const auto basic_info_view = metadata->Get(vsag::BASIC_INFO);
    REQUIRE(basic_info_view.IsObject());
    return vsag::JsonType(basic_info_view);
}

std::vector<int64_t>
collect_knn_ids(const vsag::IndexPtr& index,
                const vsag::DatasetPtr& query,
                int64_t top_k,
                const std::string& search_param) {
    auto result = index->KnnSearch(query, top_k, search_param);
    REQUIRE(result.has_value());
    const auto& dataset = result.value();
    REQUIRE(dataset->GetDim() > 0);
    return {dataset->GetIds(), dataset->GetIds() + dataset->GetDim()};
}

void
require_stored_param_roundtrip(const std::string& index_name,
                               const std::string& build_param,
                               const std::string& search_param,
                               const vsag::DatasetPtr& base,
                               const vsag::DatasetPtr& query,
                               int64_t top_k) {
    auto created = vsag::Factory::CreateIndex(index_name, build_param);
    REQUIRE(created.has_value());
    const auto& original = created.value();
    REQUIRE(original->Build(base).has_value());
    const auto expected_ids = collect_knn_ids(original, query, top_k, search_param);
    const auto expected_count = original->GetNumElements();

    const auto serialized = serialize_index(original);
    const auto basic_info = read_basic_info(serialized);
    // The rebuild path relies on these persisted common fields.
    REQUIRE(basic_info.Contains("dim"));
    REQUIRE(basic_info.Contains("metric"));
    REQUIRE(basic_info.Contains("data_type"));

    auto reloaded = vsag::CreateIndexFromStoredParameters(index_name, basic_info);
    const std::string create_error = reloaded.has_value() ? "ok" : reloaded.error().message;
    INFO(create_error);
    REQUIRE(reloaded.has_value());
    {
        std::istringstream in_stream(serialized);
        REQUIRE(reloaded.value()->Deserialize(in_stream).has_value());
    }
    REQUIRE(reloaded.value()->GetNumElements() == expected_count);
    REQUIRE(collect_knn_ids(reloaded.value(), query, top_k, search_param) == expected_ids);
}

vsag::JsonType
make_minimal_basic_info(const std::string& index_param) {
    vsag::JsonType basic_info;
    basic_info["dim"].SetInt(8);
    basic_info["metric"].SetInt(static_cast<int64_t>(vsag::MetricType::METRIC_TYPE_L2SQR));
    basic_info["data_type"].SetInt(static_cast<int64_t>(vsag::DataTypes::DATA_TYPE_FLOAT));
    basic_info["index_param"].SetString(index_param);
    return basic_info;
}

}  // namespace

TEST_CASE("CreateIndexFromStoredParameters rebuilds hgraph from the footer",
          "[ut][factory][stored_param]") {
    SECTION("sq8 base codes") {
        require_stored_param_roundtrip("hgraph",
                                       HGRAPH_SQ8_BUILD_PARAM,
                                       HGRAPH_SEARCH_PARAM,
                                       make_dense_dataset(300, 32, 1),
                                       make_dense_dataset(1, 32, 2),
                                       5);
    }

    SECTION("sq8 base codes with fp32 reorder") {
        require_stored_param_roundtrip("hgraph",
                                       HGRAPH_REORDER_BUILD_PARAM,
                                       HGRAPH_SEARCH_PARAM,
                                       make_dense_dataset(300, 32, 3),
                                       make_dense_dataset(1, 32, 4),
                                       5);
    }
}

TEST_CASE("CreateIndexFromStoredParameters rebuilds ivf from the footer",
          "[ut][factory][stored_param]") {
    require_stored_param_roundtrip("ivf",
                                   IVF_SQ8_BUILD_PARAM,
                                   IVF_SEARCH_PARAM,
                                   make_dense_dataset(600, 32, 5),
                                   make_dense_dataset(1, 32, 6),
                                   5);
}

TEST_CASE("CreateIndexFromStoredParameters rebuilds pyramid from the footer",
          "[ut][factory][stored_param]") {
    require_stored_param_roundtrip("pyramid",
                                   PYRAMID_STATIC_BUILD_PARAM,
                                   PYRAMID_SEARCH_PARAM,
                                   make_dense_dataset(64, 8, 7, /*with_paths=*/true),
                                   make_dense_dataset(1, 8, 8),
                                   5);
}

TEST_CASE("CreateIndexFromStoredParameters rebuilds brute force from the footer",
          "[ut][factory][stored_param]") {
    require_stored_param_roundtrip("brute_force",
                                   BRUTE_FORCE_BUILD_PARAM,
                                   BRUTE_FORCE_SEARCH_PARAM,
                                   make_dense_dataset(100, 32, 9),
                                   make_dense_dataset(1, 32, 10),
                                   5);
}

TEST_CASE("CreateIndexFromStoredParameters rebuilds warp from the footer",
          "[ut][factory][stored_param]") {
    constexpr int64_t sub_dim = 8;
    constexpr int64_t doc_count = 40;
    constexpr int64_t vectors_per_doc = 2;
    std::mt19937 generator(15);
    std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
    std::vector<float> values(static_cast<uint64_t>((doc_count + 1) * vectors_per_doc * sub_dim));
    for (auto& value : values) {
        value = distribution(generator);
    }
    std::vector<vsag::MultiVector> docs(doc_count);
    std::vector<int64_t> ids(doc_count);
    for (int64_t i = 0; i < doc_count; ++i) {
        docs[i].len_ = vectors_per_doc;
        docs[i].vectors_ = values.data() + i * vectors_per_doc * sub_dim;
        ids[i] = i;
    }
    vsag::MultiVector query_doc{static_cast<uint32_t>(vectors_per_doc),
                                values.data() + doc_count * vectors_per_doc * sub_dim};
    auto base = vsag::Dataset::Make()
                    ->NumElements(doc_count)
                    ->MultiVectorDim(sub_dim)
                    ->Ids(ids.data())
                    ->MultiVectors(docs.data())
                    ->Owner(false);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->MultiVectorDim(sub_dim)
                     ->MultiVectors(&query_doc)
                     ->Owner(false);

    require_stored_param_roundtrip("warp",
                                   R"({"dtype":"float32","metric_type":"ip","dim":8,)"
                                   R"("index_param":{"base_quantization_type":"fp32"}})",
                                   "{}",
                                   base,
                                   query,
                                   5);
}

TEST_CASE("CreateIndexFromStoredParameters rebuilds sindi from the footer",
          "[ut][factory][stored_param]") {
    require_stored_param_roundtrip("sindi",
                                   SINDI_BUILD_PARAM,
                                   SINDI_SEARCH_PARAM,
                                   make_sparse_dataset(300, 256, 8, 11),
                                   make_sparse_dataset(1, 256, 8, 12),
                                   5);
}

TEST_CASE("CreateIndexFromStoredParameters rebuilds sindi_v2 from the footer",
          "[ut][factory][stored_param]") {
    require_stored_param_roundtrip("sindi_v2",
                                   SINDI_V2_BUILD_PARAM,
                                   SINDI_V2_SEARCH_PARAM,
                                   make_sparse_dataset(300, 256, 8, 13),
                                   make_sparse_dataset(1, 256, 8, 14),
                                   5);
}

TEST_CASE("CreateIndexFromStoredParameters rebuilds sindi_v2 with extra info from the footer",
          "[ut][factory][stored_param]") {
    constexpr int64_t extra_info_size = 4;
    constexpr uint64_t count = 300;
    auto base = make_sparse_dataset(count, 256, 8, 16);
    // The dataset owns the buffer and releases it with delete[].
    auto* extra_infos = new char[count * extra_info_size];
    for (uint64_t i = 0; i < count * extra_info_size; ++i) {
        extra_infos[i] = static_cast<char>('a' + (i % 26));
    }
    base->ExtraInfos(extra_infos)->ExtraInfoSize(extra_info_size);
    auto build_param = vsag::JsonType::Parse(SINDI_V2_BUILD_PARAM);
    build_param[vsag::EXTRA_INFO_SIZE].SetInt(extra_info_size);
    require_stored_param_roundtrip("sindi_v2",
                                   build_param.Dump(),
                                   SINDI_V2_SEARCH_PARAM,
                                   base,
                                   make_sparse_dataset(1, 256, 8, 17),
                                   5);
}

TEST_CASE("CreateIndexFromStoredParameters keeps the producer's backing files untouched",
          "[ut][factory][stored_param]") {
    const auto backing_path =
        (std::filesystem::temp_directory_path() / "vsag_stored_param_backing_codes").string();
    std::filesystem::remove(backing_path);
    auto build_param = vsag::JsonType::Parse(HGRAPH_SQ8_BUILD_PARAM);
    build_param[vsag::INDEX_PARAM][vsag::HGRAPH_BASE_IO_TYPE].SetString("buffer_io");
    build_param[vsag::INDEX_PARAM][vsag::HGRAPH_BASE_FILE_PATH].SetString(backing_path);

    auto created = vsag::Factory::CreateIndex("hgraph", build_param.Dump());
    REQUIRE(created.has_value());
    const auto& original = created.value();
    REQUIRE(original->Build(make_dense_dataset(300, 32, 18)).has_value());
    const auto query = make_dense_dataset(1, 32, 19);
    const auto expected_ids = collect_knn_ids(original, query, 5, HGRAPH_SEARCH_PARAM);
    const auto serialized = serialize_index(original);
    const auto basic_info = read_basic_info(serialized);
    // The stored parameters name the producer's backing file.
    REQUIRE(basic_info[vsag::INDEX_PARAM].GetString().find(backing_path) != std::string::npos);

    // The producer has moved on and rewritten its backing file since the snapshot was taken.
    const std::string producer_content = "live producer data";
    {
        std::ofstream out(backing_path, std::ios::binary | std::ios::trunc);
        out << producer_content;
    }

    auto reloaded = vsag::CreateIndexFromStoredParameters("hgraph", basic_info);
    REQUIRE(reloaded.has_value());
    {
        std::istringstream in_stream(serialized);
        REQUIRE(reloaded.value()->Deserialize(in_stream).has_value());
    }
    REQUIRE(collect_knn_ids(reloaded.value(), query, 5, HGRAPH_SEARCH_PARAM) == expected_ids);

    std::ifstream in(backing_path, std::ios::binary);
    const std::string backing_content{std::istreambuf_iterator<char>(in),
                                      std::istreambuf_iterator<char>()};
    REQUIRE(backing_content == producer_content);
    in.close();
    std::filesystem::remove(backing_path);
}

TEST_CASE("CreateIndexFromStoredParameters keeps sindi_v2 backing files untouched",
          "[ut][factory][stored_param]") {
    const auto term_path =
        (std::filesystem::temp_directory_path() / "vsag_stored_param_sindi_v2_term").string();
    const auto rerank_path = term_path + ".rerank";
    std::filesystem::remove(term_path);
    std::filesystem::remove(rerank_path);
    auto build_param = vsag::JsonType::Parse(SINDI_V2_BUILD_PARAM);
    build_param[vsag::INDEX_PARAM]["term_io"]["type"].SetString("buffer_io");
    build_param[vsag::INDEX_PARAM]["term_io"]["file_path"].SetString(term_path);
    build_param[vsag::INDEX_PARAM]["rerank_io"]["type"].SetString("buffer_io");

    auto created = vsag::Factory::CreateIndex("sindi_v2", build_param.Dump());
    REQUIRE(created.has_value());
    const auto& original = created.value();
    REQUIRE(original->Build(make_sparse_dataset(300, 256, 8, 20)).has_value());
    const auto query = make_sparse_dataset(1, 256, 8, 21);
    const auto expected_ids = collect_knn_ids(original, query, 5, SINDI_V2_SEARCH_PARAM);
    const auto serialized = serialize_index(original);
    const auto basic_info = read_basic_info(serialized);
    const auto stored_param = basic_info[vsag::INDEX_PARAM].GetString();
    REQUIRE(stored_param.find(term_path) != std::string::npos);
    REQUIRE(stored_param.find(rerank_path) != std::string::npos);

    // The producer has moved on and rewritten its backing files since the snapshot was taken.
    const std::string producer_content = "live producer data";
    for (const auto& path : {term_path, rerank_path}) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << producer_content;
    }

    auto reloaded = vsag::CreateIndexFromStoredParameters("sindi_v2", basic_info);
    REQUIRE(reloaded.has_value());
    {
        std::istringstream in_stream(serialized);
        REQUIRE(reloaded.value()->Deserialize(in_stream).has_value());
    }
    REQUIRE(collect_knn_ids(reloaded.value(), query, 5, SINDI_V2_SEARCH_PARAM) == expected_ids);

    for (const auto& path : {term_path, rerank_path}) {
        std::ifstream in(path, std::ios::binary);
        const std::string content{std::istreambuf_iterator<char>(in),
                                  std::istreambuf_iterator<char>()};
        REQUIRE(content == producer_content);
    }
    std::filesystem::remove(term_path);
    std::filesystem::remove(rerank_path);
}

TEST_CASE("CreateIndexFromStoredParameters rejects unusable footer metadata",
          "[ut][factory][stored_param]") {
    const std::string valid_index_param = R"({"base_codes": {"codes_type": "flatten_codes"}})";

    auto create =
        [](const std::string& index_name,
           const vsag::JsonType& basic_info) -> tl::expected<vsag::IndexPtr, vsag::Error> {
        tl::expected<vsag::IndexPtr, vsag::Error> result =
            tl::unexpected(vsag::Error(vsag::ErrorType::UNKNOWN_ERROR, "not called"));
        REQUIRE_NOTHROW(result = vsag::CreateIndexFromStoredParameters(index_name, basic_info));
        return result;
    };

    SECTION("unknown index name") {
        auto result = create("hnsw", make_minimal_basic_info(valid_index_param));
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX);
    }

    SECTION("missing index_param") {
        auto basic_info = make_minimal_basic_info(valid_index_param);
        basic_info.Erase("index_param");
        auto result = create("hgraph", basic_info);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
        REQUIRE(result.error().message.find("build_parameter") != std::string::npos);
    }

    SECTION("missing dim") {
        auto basic_info = make_minimal_basic_info(valid_index_param);
        basic_info.Erase("dim");
        auto result = create("hgraph", basic_info);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
        REQUIRE(result.error().message.find("build_parameter") != std::string::npos);
    }

    SECTION("missing metric") {
        auto basic_info = make_minimal_basic_info(valid_index_param);
        basic_info.Erase("metric");
        auto result = create("hgraph", basic_info);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
    }

    SECTION("missing data_type") {
        auto basic_info = make_minimal_basic_info(valid_index_param);
        basic_info.Erase("data_type");
        auto result = create("hgraph", basic_info);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
    }

    SECTION("index_param is not a string") {
        auto basic_info = make_minimal_basic_info(valid_index_param);
        basic_info["index_param"].SetInt(1);
        auto result = create("hgraph", basic_info);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("malformed index_param string") {
        auto result = create("hgraph", make_minimal_basic_info("{not a json object"));
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("ReopenBuildParameterInMemory keeps file-backed storage in memory",
          "[ut][factory][stored_param]") {
    const auto rewritten = nlohmann::json::parse(vsag::ReopenBuildParameterInMemory(
        "simq",
        R"({"type":"simq","dtype":"float32","metric_type":"l2","dim":16,)"
        R"("index_param":{"base_io_type":"async_io","base_file_path":"/tmp/codes",)"
        R"("precise_io_type":"memory_io"}})"));
    const auto& index_param = rewritten["index_param"];
    // An erased type would fall back to SIMQ's file-backed default.
    REQUIRE(index_param["base_io_type"] == vsag::IO_TYPE_VALUE_BLOCK_MEMORY_IO);
    REQUIRE_FALSE(index_param.contains("base_file_path"));
    REQUIRE(index_param["precise_io_type"] == vsag::IO_TYPE_VALUE_MEMORY_IO);

    // SIMQ's omitted base IO type defaults to file-backed storage, so it is made explicit.
    for (const auto* index_param_text : {R"({"base_file_path":"/tmp/codes"})", "{}"}) {
        const auto implicit = nlohmann::json::parse(vsag::ReopenBuildParameterInMemory(
            "simq",
            std::string(R"({"dtype":"float32","metric_type":"ip","dim":16,"index_param":)") +
                index_param_text + "}"));
        REQUIRE(implicit["index_param"]["base_io_type"] == vsag::IO_TYPE_VALUE_BLOCK_MEMORY_IO);
        REQUIRE_FALSE(implicit["index_param"].contains("base_file_path"));
    }
    // The name is matched case-insensitively and a missing index_param gets the default too.
    for (const auto* name : {"SIMQ", "Simq"}) {
        const auto upper = nlohmann::json::parse(vsag::ReopenBuildParameterInMemory(
            name,
            R"({"dtype":"float32","metric_type":"ip","dim":16,)"
            R"("index_param":{"base_file_path":"/tmp/codes"}})"));
        REQUIRE(upper["index_param"]["base_io_type"] == vsag::IO_TYPE_VALUE_BLOCK_MEMORY_IO);
        REQUIRE_FALSE(upper["index_param"].contains("base_file_path"));
    }
    const auto missing = nlohmann::json::parse(vsag::ReopenBuildParameterInMemory(
        "simq", R"({"dtype":"float32","metric_type":"ip","dim":16})"));
    REQUIRE(missing["index_param"]["base_io_type"] == vsag::IO_TYPE_VALUE_BLOCK_MEMORY_IO);
    // Every file-backed term storage, uring_io included, is restored in memory.
    const auto term = nlohmann::json::parse(vsag::ReopenBuildParameterInMemory(
        "sindi_v2", R"({"index_param":{"term_io":{"type":"uring_io","file_path":"/tmp/t"}}})"));
    REQUIRE(term["index_param"]["term_io"] ==
            nlohmann::json{{"type", vsag::IO_TYPE_VALUE_MEMORY_IO}});
    // Other indexes keep their own in-memory default.
    const auto hgraph = nlohmann::json::parse(vsag::ReopenBuildParameterInMemory(
        "hgraph", R"({"dim":16,"index_param":{"base_quantization_type":"sq8"}})"));
    REQUIRE_FALSE(hgraph["index_param"].contains("base_io_type"));
}

TEST_CASE("ReopenBuildParameterInMemory rejects raw vectors that would alias fp32 codes",
          "[ut][factory][stored_param]") {
    const auto reopen = [](const std::string& codes) {
        return vsag::ReopenBuildParameterInMemory(
            "hgraph",
            R"({"dtype":"float32","metric_type":"l2","dim":16,"index_param":{)" + codes +
                R"("store_raw_vector":true,"raw_vector_io_type":"buffer_io",)"
                R"("raw_vector_file_path":"/tmp/raw"}})");
    };
    // In memory, HGraph aliases raw vectors to FP32 base or precise codes instead of loading the
    // separate raw vector block the file holds.
    REQUIRE_THROWS_AS(reopen(R"("base_quantization_type":"fp32",)"), vsag::VsagException);
    REQUIRE_THROWS_AS(reopen(""), vsag::VsagException);
    REQUIRE_THROWS_AS(reopen(R"("base_quantization_type":"sq8","use_reorder":true,)"),
                      vsag::VsagException);
    // Without FP32 codes the raw vectors stay a separate block, so memory storage is safe.
    // Only the exact fp32 type aliases; a name that merely contains it does not.
    for (const auto* codes : {R"("base_quantization_type":"sq8",)",
                              R"("base_quantization_type":"sq8_fp32",)",
                              R"("base_quantization_type":"sq8","use_reorder":true,)"
                              R"("precise_quantization_type":"fp16",)"}) {
        const auto reopened = nlohmann::json::parse(reopen(codes));
        REQUIRE(reopened["index_param"]["raw_vector_io_type"] == "block_memory_io");
        REQUIRE_FALSE(reopened["index_param"].contains("raw_vector_file_path"));
    }
    const auto unused = nlohmann::json::parse(vsag::ReopenBuildParameterInMemory(
        "hgraph",
        R"({"dim":16,"index_param":{"store_raw_vector":false,"raw_vector_io_type":"buffer_io"}})"));
    REQUIRE(unused["index_param"]["raw_vector_io_type"] == "block_memory_io");
}

TEST_CASE("ReopenBuildParameterInMemory keeps binary raw vectors in their own block",
          "[ut][factory][stored_param]") {
    // A binary index codes every vector with the binary quantizer, whatever quantization type its
    // parameters name (usually none), so HGraph never aliases its raw vectors to the codes and
    // file-backed raw vectors reopen in memory.
    for (const auto* codes :
         {"", R"("base_quantization_type":"binary",)", R"("use_reorder":true,)"}) {
        INFO("codes: " << codes);
        const auto reopened = nlohmann::json::parse(vsag::ReopenBuildParameterInMemory(
            "hgraph",
            std::string(R"({"dtype":"binary","metric_type":"hamming","dim":64,"index_param":{)") +
                codes +
                R"("store_raw_vector":true,"raw_vector_io_type":"mmap_io",)"
                R"("raw_vector_file_path":"/tmp/raw"}})"));
        REQUIRE(reopened["index_param"]["raw_vector_io_type"] == "block_memory_io");
        REQUIRE_FALSE(reopened["index_param"].contains("raw_vector_file_path"));
    }
}
