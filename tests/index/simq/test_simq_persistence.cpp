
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

#include <algorithm>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "algorithm/simq/simq.h"
#include "io/common/io_parameter.h"
#include "simq_test_fixture.h"
#include "storage/footer.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "vsag/vsag.h"

using namespace vsag;
using namespace fixtures::simq;

TEST_CASE("SIMQ: serialize and deserialize preserves recall", "[simq][serialization]") {
    auto ds = generate_dataset();
    TempFile tmp_build, tmp_deser;

    auto build_param = make_build_param(tmp_build.path);
    auto search_param = make_search_param();

    auto r1 = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r1.has_value());
    auto index = r1.value();
    auto build_result = index->Build(ds.base_dataset);
    REQUIRE(build_result.has_value());

    // Serialize
    auto serial = index->Serialize();
    REQUIRE(serial.has_value());

    // Deserialize into fresh index (needs its own file path for mv_codes)
    auto r2 = vsag::Factory::CreateIndex("simq", make_build_param(tmp_deser.path));
    REQUIRE(r2.has_value());
    auto index2 = r2.value();
    auto deser = index2->Deserialize(serial.value());
    REQUIRE(deser.has_value());
    REQUIRE(index2->GetNumElements() == static_cast<int64_t>(BASE_DOCS));

    // Compare recall between original and deserialized index
    float recall_orig = 0.0f, recall_deser = 0.0f;
    for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
        auto one_query = ds.QueryRows(q);

        auto sr1 = index->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        auto sr2 = index2->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        REQUIRE(sr1.has_value());
        REQUIRE(sr2.has_value());
        REQUIRE(sr1.value()->GetDim() == TOP_K);
        REQUIRE(sr2.value()->GetDim() == TOP_K);

        recall_orig += recall_at_k(sr1.value()->GetIds(), TOP_K, ds.gt_ids[q].data(), TOP_K);
        recall_deser += recall_at_k(sr2.value()->GetIds(), TOP_K, ds.gt_ids[q].data(), TOP_K);
    }
    recall_orig /= static_cast<float>(QUERY_DOCS);
    recall_deser /= static_cast<float>(QUERY_DOCS);

    std::cout << "\n[SIMQ Serialize] Original recall@" << TOP_K << " = " << recall_orig
              << "  Deserialized recall@" << TOP_K << " = " << recall_deser << "\n";

    // Deserialized index should produce identical results
    REQUIRE(std::abs(recall_orig - recall_deser) < 0.01f);
    SUCCEED("Serialize/deserialize recall matches.");
}

TEST_CASE("SIMQ serialized version and representative bounds", "[simq][serialization]") {
    const std::string_view mode =
        GENERATE("future", "count", "empty_v1", "metadata_v2", "populated_v2", "legacy");
    CAPTURE(mode);
    constexpr int64_t dim = 4;
    constexpr uint32_t tokens = 2;
    const auto parameters = fmt::format(
        R"({{"dtype":"float32","metric_type":"ip","dim":{},"index_param":{{"base_io_type":"memory_io","build_thread_count":2,"init_cluster_ratio":1.0}}}})",
        dim);
    auto index = Factory::CreateIndex("simq", parameters).value();
    float values[] = {1, 0, 0, 0, 0, 1, 0, 0};
    MultiVector mv{tokens, values};
    int64_t id = 10;
    auto data = borrow_multivector_rows(dim, &mv, 1, &id);
    REQUIRE(index->Build(data).has_value());
    std::stringstream original;
    REQUIRE(index->Serialize(original).has_value());
    auto bytes = original.str();
    IOStreamReader reader(original);
    auto footer = Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    auto metadata = footer->GetMetadata();
    auto info = metadata->Get("basic_info");
    REQUIRE(info["simq_format_version"].GetInt() == 1);
    // With init ratio 1, each distinct token contributes a float32 representative.
    const uint64_t payload_end = bytes.size() - footer->Length();
    const uint64_t cache_bytes = tokens * dim * sizeof(float);
    REQUIRE(payload_end >= cache_bytes + sizeof(uint64_t));
    const uint64_t cache_offset = payload_end - cache_bytes - sizeof(uint64_t);
    uint64_t stored = 0;
    std::memcpy(&stored, bytes.data() + cache_offset, sizeof(stored));
    REQUIRE(stored == cache_bytes);
    const bool empty_codes = mode == "empty_v1" or mode == "metadata_v2";
    const bool legacy = mode == "legacy";
    if (mode == "future")
        info["simq_format_version"].SetInt(999);
    if (mode == "count") {
        stored = std::numeric_limits<uint64_t>::max();
        std::memcpy(bytes.data() + cache_offset, &stored, sizeof(stored));
    }
    if (empty_codes) {
        stored = 0;
        std::memcpy(bytes.data() + cache_offset, &stored, sizeof(stored));
        bytes.erase(cache_offset + sizeof(stored), cache_bytes);
    }
    if (mode == "populated_v2") {
        info["simq_format_version"].SetInt(2);
    }
    if (mode == "metadata_v2") {
        info["simq_format_version"].SetInt(2);
        info.Erase("representative_quantization_type");
    }
    if (legacy) {
        info["simq_format_version"].SetInt(0);
        bytes.resize(cache_offset);
    } else {
        bytes.resize(payload_end - (empty_codes ? cache_bytes : 0));
    }
    metadata->Set("basic_info", info);
    std::stringstream rebuilt;
    rebuilt.write(bytes.data(), bytes.size());
    IOStreamWriter writer(rebuilt);
    Footer new_footer(metadata);
    new_footer.Write(writer);
    rebuilt.seekg(0);
    auto restored = Factory::CreateIndex("simq", parameters).value();
    auto loaded = restored->Deserialize(rebuilt);
    if (not legacy) {
        REQUIRE_FALSE(loaded.has_value());
        if (mode == "empty_v1") {
            REQUIRE(loaded.error().message.find("SIMQ representative code count mismatch") !=
                    std::string::npos);
        }
        if (mode == "metadata_v2") {
            REQUIRE(loaded.error().message.find(
                        "SIMQ version 1/2/3/4 requires representative quantization metadata") !=
                    std::string::npos);
        }
        if (mode == "populated_v2") {
            REQUIRE(loaded.error().message.find(
                        "SIMQ immutable format requires absent representative codes") !=
                    std::string::npos);
        }
    } else {
        REQUIRE(loaded.has_value());
        auto result = restored->KnnSearch(data, 1, "{}");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        REQUIRE(result.value()->GetIds()[0] == id);
        id = 11;
        REQUIRE(restored->Add(data).has_value());
        REQUIRE(restored->GetNumElements() == 2);
    }
}

TEST_CASE("SIMQ multi-vector duplicate flags and aliases survive two serialization cycles",
          "[simq][parameter][serialization][duplicate_roundtrip]") {
    const bool duplicate_tokens = GENERATE(false, true);
    CAPTURE(duplicate_tokens);
    constexpr int64_t dim = 4;
    constexpr uint32_t tokens = 2;
    const auto parameters = fmt::format(
        R"({{"dtype":"float32","metric_type":"ip","dim":{},"repr":"multi_vector","index_param":{{"base_io_type":"memory_io","build_thread_count":1,"init_cluster_ratio":1.0,"support_duplicate":true,"deduplicate_storage":true}}}})",
        dim);
    // Restore into defaults to ensure the serialized flags, not constructor flags, win.
    const auto restore_parameters = fmt::format(
        R"({{"dtype":"float32","metric_type":"ip","dim":{},"repr":"multi_vector","index_param":{{"base_io_type":"memory_io","build_thread_count":1}}}})",
        dim);
    auto created = Factory::CreateIndex("simq", parameters);
    REQUIRE(created.has_value());
    auto index = created.value();
    float values[] = {1, 0, 0, 0, 0, 1, 0, 0};
    if (duplicate_tokens) {
        std::copy_n(values, dim, values + dim);
    }
    MultiVector mv{tokens, values};
    int64_t id = 10;
    auto data = borrow_multivector_rows(dim, &mv, 1, &id);
    REQUIRE(index->Build(data).has_value());
    const auto check_representative_group = [&](const IndexPtr& current) {
        auto stats = JsonType::Parse(current->GetStats());
        auto graph_stats = stats["rep_hgraph"];
        // With init_cluster_ratio=1, both token IDs remain representatives even when
        // their vectors are identical. With support_duplicate enabled, this ratio
        // counts actual HGraph tracker aliases, rather than comparing vector values.
        REQUIRE(graph_stats["total_count"].GetInt() == tokens);
        REQUIRE(graph_stats["duplicate_ratio"].GetFloat() == (duplicate_tokens ? 0.5F : 0.0F));
    };
    check_representative_group(index);
    for (int cycle = 0; cycle < 2; ++cycle) {
        CAPTURE(cycle);
        std::stringstream serialized;
        REQUIRE(index->Serialize(serialized).has_value());
        IOStreamReader reader(serialized);
        auto footer = Footer::Parse(reader);
        REQUIRE(footer != nullptr);
        auto info = footer->GetMetadata()->Get("basic_info");
        auto param = JsonType::Parse(info["index_param"].GetString());
        REQUIRE(param["support_duplicate"].GetBool());
        REQUIRE(param["deduplicate_storage"].GetBool());

        // Inspect the actual nested representative HGraph, not just SIMQ's parameters.
        reader.Seek(0);
        uint64_t count = 0;
        int64_t clusters = 0;
        uint64_t lists = 0;
        StreamReader::ReadObj(reader, count);
        StreamReader::ReadObj(reader, clusters);
        StreamReader::ReadObj(reader, lists);
        REQUIRE(count == 1);
        REQUIRE(clusters == tokens);
        REQUIRE(lists == tokens);
        std::vector<InnerIdType> ids;
        for (uint64_t i = 0; i < lists; ++i) {
            StreamReader::ReadVector(reader, ids);
        }
        StreamReader::ReadVector(reader, ids);  // vec_to_cluster
        StreamReader::ReadVector(reader, ids);  // token_to_doc
        std::vector<uint32_t> offsets;
        std::vector<float> distances;
        std::vector<uint64_t> token_counts;
        StreamReader::ReadVector(reader, offsets);
        StreamReader::ReadVector(reader, distances);
        StreamReader::ReadVector(reader, token_counts);
        uint64_t graph_size = 0;
        StreamReader::ReadObj(reader, graph_size);
        REQUIRE(graph_size > 0);
        REQUIRE(graph_size <= reader.Length() - reader.GetCursor());
        SliceStreamReader graph_reader(&reader, graph_size);
        auto graph_footer = Footer::Parse(graph_reader);
        REQUIRE(graph_footer != nullptr);
        auto graph_info = graph_footer->GetMetadata()->Get("basic_info");
        auto graph_param = JsonType::Parse(graph_info["index_param"].GetString());
        REQUIRE(graph_param["support_duplicate"].GetBool());
        REQUIRE(graph_param["deduplicate_storage"].GetBool());

        serialized.clear();
        serialized.seekg(0);
        auto restored = Factory::CreateIndex("simq", restore_parameters);
        REQUIRE(restored.has_value());
        REQUIRE(restored.value()->Deserialize(serialized).has_value());
        check_representative_group(restored.value());
        auto result = restored.value()->KnnSearch(data, 1, "{}");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        REQUIRE(result.value()->GetIds()[0] == id);
        REQUIRE(std::abs(result.value()->GetDistances()[0]) < 1e-6F);
        index = restored.value();
    }
}

TEST_CASE("SIMQ ReadCache with async_io survives serialize round-trip",
          "[simq][cacheio][serialization]") {
    auto ds = generate_dataset();
    TempFile tmp_build;
    TempFile tmp_deser;

    constexpr uint64_t cache_bytes = 1048576;
    const auto cached_io_params = [&](const TempFile& file) {
        return fmt::format(
            R"("base_io_type":"async_io","base_file_path":"{}","base_enable_read_cache":true,"base_cache_total_size":{})",
            file.path,
            cache_bytes);
    };
    const auto build_param = fmt::format(
        R"({{"dtype":"float32","metric_type":"ip","dim":{},"index_param":{{{},
            "init_cluster_ratio":0.01,"max_cluster_size":200,"split_start_idx":100,
            "coarse_k":20,"rerank_k":1000}}}})",
        SIMQ_DIM,
        cached_io_params(tmp_build));

    auto search_param = make_search_param();
    auto r1 = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r1.has_value());
    auto index = r1.value();
    auto build_result = index->Build(ds.base_dataset);
    REQUIRE(build_result.has_value());

    // Verify cache config was actually parsed (not silently ignored)
    IndexCommonParam common_param;
    common_param.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = SIMQ_DIM;
    auto index_param_only = JsonType::Parse(build_param);
    auto mapped = std::dynamic_pointer_cast<SIMQParameter>(
        SIMQ::CheckAndMappingExternalParam(index_param_only["index_param"], common_param));
    REQUIRE(mapped != nullptr);
    REQUIRE(mapped->base_codes_param != nullptr);
    REQUIRE(mapped->base_codes_param->io_parameter != nullptr);
    REQUIRE(mapped->base_codes_param->io_parameter->enable_read_cache_);
    REQUIRE(mapped->base_codes_param->io_parameter->read_cache_total_size_ == cache_bytes);

    const auto measure_recall = [&](const IndexPtr& current, const char* stage) {
        CAPTURE(stage);
        float recall = 0.0F;
        for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
            CAPTURE(q);
            auto sr = current->KnnSearch(ds.QueryRows(q), TOP_K, search_param, FilterPtr{});
            REQUIRE(sr.has_value());
            REQUIRE(sr.value()->GetDim() == TOP_K);
            recall += recall_at_k(sr.value()->GetIds(), TOP_K, ds.gt_ids[q].data(), TOP_K);
        }
        return recall / static_cast<float>(QUERY_DOCS);
    };
    const auto recall_orig = measure_recall(index, "original");
    REQUIRE(recall_orig >= 0.5f);

    // Serialize
    auto serial = index->Serialize();
    REQUIRE(serial.has_value());

    // Deserialize into fresh index with same cache config
    const auto load_param =
        fmt::format(R"({{"dtype":"float32","metric_type":"ip","dim":{},"index_param":{{{}}}}})",
                    SIMQ_DIM,
                    cached_io_params(tmp_deser));

    auto r2 = vsag::Factory::CreateIndex("simq", load_param);
    REQUIRE(r2.has_value());
    auto index2 = r2.value();
    auto deser = index2->Deserialize(serial.value());
    REQUIRE(deser.has_value());
    REQUIRE(index2->GetNumElements() == static_cast<int64_t>(BASE_DOCS));

    const auto recall_deser = measure_recall(index2, "restored");

    std::cout << "\n[SIMQ ReadCache] Original recall@" << TOP_K << " = " << recall_orig
              << "  Deserialized recall@" << TOP_K << " = " << recall_deser << "\n";

    REQUIRE(std::abs(recall_orig - recall_deser) < 0.01f);
    SUCCEED("SIMQ read cache io config survives serialize/deserialize round-trip.");
}

TEST_CASE("SIMQ rejects malformed v4 immutable archives", "[simq][serialization]") {
    const auto mode = GENERATE("version",
                               "quantization",
                               "representatives",
                               "missing_storage",
                               "wrong_storage_type",
                               "wrong_storage",
                               "empty_count",
                               "assigned_count",
                               "truncated");
    const std::string parameters =
        R"({"dtype":"float32","metric_type":"ip","dim":4,"index_param":{"base_io_type":"memory_io","build_thread_count":2,"init_cluster_ratio":1.0}})";
    auto index = Factory::CreateIndex("simq", parameters).value();
    float values[] = {1, 0, 0, 0, 0, 1, 0, 0};
    MultiVector mv{2, values};
    int64_t id = 10;
    auto data = Dataset::Make()
                    ->NumElements(1)
                    ->Dim(4)
                    ->MultiVectorDim(4)
                    ->MultiVectors(&mv)
                    ->Ids(&id)
                    ->Owner(false);
    REQUIRE(index->Build(data).has_value());
    REQUIRE(index->SetImmutable().has_value());
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    auto bytes = stream.str();
    IOStreamReader reader(stream);
    auto footer = Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    auto metadata = footer->GetMetadata();
    auto info = metadata->Get("basic_info");
    REQUIRE(info["simq_format_version"].GetInt() == 4);
    REQUIRE(info["split_storage"].IsBool());
    REQUIRE_FALSE(info["split_storage"].GetBool());
    stream.seekg(0);
    auto clean = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(clean->Deserialize(stream).has_value());
    const uint64_t payload_end = bytes.size() - footer->Length();
    if (std::string(mode) == "version") {
        info["simq_format_version"].SetInt(5);
    } else if (std::string(mode) == "quantization") {
        info.Erase("representative_quantization_type");
    } else if (std::string(mode) == "missing_storage") {
        info.Erase("split_storage");
    } else if (std::string(mode) == "wrong_storage_type") {
        info["split_storage"].SetString("false");
    } else if (std::string(mode) == "wrong_storage") {
        info["split_storage"].SetBool(true);
    } else if (std::string(mode) == "representatives") {
        // v4 ends with a zero-sized representative cache, even after metadata release.
        uint64_t nonzero = 1;
        std::memcpy(bytes.data() + payload_end - sizeof(nonzero), &nonzero, sizeof(nonzero));
    } else if (std::string(mode) == "truncated") {
        // Drop one byte of the serialized graph while retaining a valid footer.
        bytes.erase(payload_end - sizeof(uint64_t) - 1, 1);
    } else {
        // Decode the per-cluster lists and token-to-doc vector to locate stats.
        uint64_t offset = 2 * sizeof(uint64_t);
        uint64_t clusters = 0;
        std::memcpy(&clusters, bytes.data() + offset, sizeof(clusters));
        offset += sizeof(uint64_t);
        for (uint64_t c = 0; c < clusters; ++c) {
            uint64_t list_size = 0;
            std::memcpy(&list_size, bytes.data() + offset, sizeof(list_size));
            offset += sizeof(uint64_t) + list_size * sizeof(InnerIdType);
        }
        uint64_t doc_size = 0;
        std::memcpy(&doc_size, bytes.data() + offset, sizeof(doc_size));
        offset += sizeof(uint64_t) + doc_size * sizeof(InnerIdType);
        REQUIRE(offset + 2 * sizeof(uint64_t) <= payload_end);
        uint64_t invalid = 1000;
        if (std::string(mode) == "assigned_count")
            offset += sizeof(uint64_t);
        std::memcpy(bytes.data() + offset, &invalid, sizeof(invalid));
    }
    if (std::string(mode) != "truncated")
        bytes.resize(payload_end);
    metadata->Set("basic_info", info);
    std::stringstream corrupt;
    corrupt.write(bytes.data(), bytes.size());
    IOStreamWriter writer(corrupt);
    Footer(metadata).Write(writer);
    corrupt.seekg(0);
    auto restored = Factory::CreateIndex("simq", parameters).value();
    auto loaded = restored->Deserialize(corrupt);
    REQUIRE_FALSE(loaded.has_value());
    if (std::string(mode) == "missing_storage" or std::string(mode) == "wrong_storage_type") {
        REQUIRE(loaded.error().message.find(
                    "SIMQ compact format requires split storage metadata") != std::string::npos);
    } else if (std::string(mode) == "wrong_storage") {
        REQUIRE(loaded.error().message.find(
                    "SIMQ deserialize split storage must match serialized format") !=
                std::string::npos);
    }
}

TEST_CASE("SIMQ v2 immutable archive remains readable", "[simq][serialization]") {
    const std::string parameters =
        R"({"dtype":"float32","metric_type":"ip","dim":4,"index_param":{"base_io_type":"memory_io","build_thread_count":2,"init_cluster_ratio":1.0}})";
    auto index = Factory::CreateIndex("simq", parameters).value();
    float values[] = {1, 0, 0, 0, 0, 1, 0, 0};
    MultiVector mv{2, values};
    int64_t id = 10;
    auto data = Dataset::Make()
                    ->NumElements(1)
                    ->Dim(4)
                    ->MultiVectorDim(4)
                    ->MultiVectors(&mv)
                    ->Ids(&id)
                    ->Owner(false);
    REQUIRE(index->Build(data).has_value());
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    auto bytes = stream.str();
    IOStreamReader reader(stream);
    auto footer = Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    auto metadata = footer->GetMetadata();
    auto info = metadata->Get("basic_info");
    const uint64_t cache_bytes = 2 * 4 * sizeof(float);
    const uint64_t payload_end = bytes.size() - footer->Length();
    bytes.resize(payload_end - cache_bytes);
    uint64_t empty = 0;
    std::memcpy(bytes.data() + bytes.size() - sizeof(empty), &empty, sizeof(empty));
    info["simq_format_version"].SetInt(2);
    metadata->Set("basic_info", info);
    std::stringstream legacy;
    legacy.write(bytes.data(), bytes.size());
    IOStreamWriter writer(legacy);
    Footer(metadata).Write(writer);
    legacy.seekg(0);
    auto restored = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(restored->Deserialize(legacy).has_value());
    REQUIRE(restored->KnnSearch(data, 1, "{}").value()->GetIds()[0] == id);
    REQUIRE_FALSE(restored->Add(data).has_value());
    auto upgraded = restored->Serialize();
    REQUIRE(upgraded.has_value());
    auto loaded = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(loaded->Deserialize(upgraded.value()).has_value());
    REQUIRE(loaded->KnnSearch(data, 1, "{}").value()->GetIds()[0] == id);
    REQUIRE_FALSE(loaded->Add(data).has_value());
}
