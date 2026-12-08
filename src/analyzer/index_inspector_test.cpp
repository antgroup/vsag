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

#include "index_inspector.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "inner_string_params.h"
#include "storage/serialization.h"
#include "unittest.h"
#include "vsag/constants.h"
#include "vsag/dataset.h"
#include "vsag/factory.h"
#include "vsag/index.h"

namespace {

/// RAII helper owning one temporary file that is removed when the test scope ends.
class TempIndexFile {
public:
    explicit TempIndexFile(const std::string& tag) {
        static std::atomic<uint64_t> counter{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto path = std::filesystem::temp_directory_path() /
                          ("vsag_index_inspector_" + tag + "_" + std::to_string(stamp) + "_" +
                           std::to_string(counter.fetch_add(1)));
        path_ = path.string();
    }

    ~TempIndexFile() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    TempIndexFile(const TempIndexFile&) = delete;
    TempIndexFile&
    operator=(const TempIndexFile&) = delete;

    [[nodiscard]] const std::string&
    Path() const {
        return path_;
    }

private:
    std::string path_;
};

struct DenseData {
    DenseData(uint64_t count, int64_t dim, bool with_paths = false, int64_t extra_info_size = 0)
        : count_(count), dim_(dim) {
        const auto total = static_cast<uint64_t>(count * static_cast<uint64_t>(dim));
        vectors_.resize(total);
        for (uint64_t i = 0; i < total; ++i) {
            vectors_[i] = static_cast<float>((i * 37) % 101) / 101.0F;
        }
        labels_.resize(count);
        for (uint64_t i = 0; i < count; ++i) {
            labels_[i] = static_cast<int64_t>(i);
        }
        if (with_paths) {
            // Pyramid partitions its hierarchy by path; every leaf needs one.
            paths_.resize(count);
            for (uint64_t i = 0; i < count; ++i) {
                paths_[i] = "root/" + std::to_string(i % 4);
            }
        }
        if (extra_info_size > 0) {
            extra_info_size_ = extra_info_size;
            extra_infos_.resize(static_cast<uint64_t>(count) *
                                static_cast<uint64_t>(extra_info_size));
            for (uint64_t i = 0; i < count; ++i) {
                std::memset(extra_infos_.data() + i * static_cast<uint64_t>(extra_info_size),
                            static_cast<int>('A' + (i % 26)),
                            static_cast<size_t>(extra_info_size));
            }
        }
    }

    [[nodiscard]] vsag::DatasetPtr
    ToDataset() const {
        auto dataset = vsag::Dataset::Make()
                           ->NumElements(static_cast<int64_t>(count_))
                           ->Dim(dim_)
                           ->Float32Vectors(vectors_.data())
                           ->Ids(labels_.data())
                           ->Owner(false);
        if (not paths_.empty()) {
            dataset->Paths(paths_.data());
        }
        if (extra_info_size_ > 0) {
            dataset->ExtraInfoSize(extra_info_size_)->ExtraInfos(extra_infos_.data());
        }
        return dataset;
    }

    uint64_t count_;
    int64_t dim_;
    std::vector<float> vectors_;
    std::vector<int64_t> labels_;
    std::vector<std::string> paths_;
    int64_t extra_info_size_{0};
    std::vector<char> extra_infos_;
};

struct SparseData {
    SparseData(uint64_t count, uint64_t terms_per_vector, uint64_t vocab) {
        ids_.assign(count * terms_per_vector, 0);
        vals_.assign(count * terms_per_vector, 0.0F);
        vectors_.resize(count);
        labels_.resize(count);
        for (uint64_t i = 0; i < count; ++i) {
            for (uint64_t j = 0; j < terms_per_vector; ++j) {
                ids_[i * terms_per_vector + j] =
                    static_cast<uint32_t>((i + j) % vocab + static_cast<uint64_t>(1));
                vals_[i * terms_per_vector + j] = 1.0F / static_cast<float>(j + 1);
            }
            vectors_[i].len_ = static_cast<uint32_t>(terms_per_vector);
            vectors_[i].ids_ = ids_.data() + i * terms_per_vector;
            vectors_[i].vals_ = vals_.data() + i * terms_per_vector;
            labels_[i] = static_cast<int64_t>(i);
        }
    }

    [[nodiscard]] vsag::DatasetPtr
    ToDataset() const {
        return vsag::Dataset::Make()
            ->NumElements(static_cast<int64_t>(vectors_.size()))
            ->SparseVectors(vectors_.data())
            ->Ids(labels_.data())
            ->Owner(false);
    }

    std::vector<uint32_t> ids_;
    std::vector<float> vals_;
    std::vector<vsag::SparseVector> vectors_;
    std::vector<int64_t> labels_;
};

void
build_index_file(const std::string& index_name,
                 const std::string& build_params,
                 const vsag::DatasetPtr& base,
                 const std::string& path) {
    auto index = vsag::Factory::CreateIndex(index_name, build_params);
    REQUIRE(index.has_value());
    auto build_result = index.value()->Build(base);
    REQUIRE(build_result.has_value());

    std::ofstream out_stream(path, std::ios::binary | std::ios::out | std::ios::trunc);
    REQUIRE(out_stream.is_open());
    auto serialize_result = index.value()->Serialize(out_stream);
    out_stream.close();
    REQUIRE(serialize_result.has_value());
}

void
corrupt_footer_magic(const std::string& path) {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    REQUIRE(file.is_open());
    file.seekp(-8, std::ios::end);
    const char zeros[8] = {};
    file.write(zeros, static_cast<std::streamsize>(sizeof(zeros)));
    file.close();
}

/// Builds `index_name`, writes it to `path` and returns the live index for comparison.
vsag::IndexPtr
build_and_serialize(const std::string& index_name,
                    const std::string& build_params,
                    const vsag::DatasetPtr& base,
                    const std::string& path) {
    auto index = vsag::Factory::CreateIndex(index_name, build_params);
    REQUIRE(index.has_value());
    auto build_result = index.value()->Build(base);
    REQUIRE(build_result.has_value());

    std::ofstream out_stream(path, std::ios::binary | std::ios::out | std::ios::trunc);
    REQUIRE(out_stream.is_open());
    auto serialize_result = index.value()->Serialize(out_stream);
    out_stream.close();
    REQUIRE(serialize_result.has_value());
    return index.value();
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

std::string
make_override(const std::string& index_name, const std::string& metric, int64_t dim) {
    vsag::JsonType params;
    params["type"].SetString(index_name);
    params["dtype"].SetString("float32");
    params["metric_type"].SetString(metric);
    params["dim"].SetInt64(dim);
    params["index_param"]["max_degree"].SetInt64(16);
    return params.Dump();
}

/// Builds a footer byte-for-byte the way Footer::Write() lays it out, from a complete metadata
/// JSON string. Tests use it to simulate footers written by other tools or other VSAG versions.
std::string
make_footer_bytes(const std::string& metadata_json) {
    const uint64_t metadata_length = metadata_json.size();
    const uint64_t footer_length = /* magic */ 8 + /* length_of_metadata */ 8 + metadata_length +
                                   /* checksum */ 4 + /* length_of_footer */ 8 + /* cigam */ 8;
    std::string bytes;
    bytes.append(vsag::SERIAL_MAGIC_BEGIN, 8);
    bytes.append(reinterpret_cast<const char*>(&metadata_length), sizeof(metadata_length));
    bytes.append(metadata_json);
    const uint32_t checksum = vsag::StreamHeader::CalculateChecksum(metadata_json);
    bytes.append(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
    bytes.append(reinterpret_cast<const char*>(&footer_length), sizeof(footer_length));
    bytes.append(vsag::SERIAL_MAGIC_END, 8);
    return bytes;
}

/// Replaces the footer of the file at `path`, letting `mutate` edit its metadata JSON first. The
/// checksum is recomputed, so the file stays a valid serialized index with a different footer.
void
rewrite_footer(const std::string& path, const std::function<void(vsag::JsonType&)>& mutate) {
    std::ifstream in_stream(path, std::ios::binary | std::ios::in);
    REQUIRE(in_stream.is_open());
    std::string bytes((std::istreambuf_iterator<char>(in_stream)),
                      std::istreambuf_iterator<char>());
    in_stream.close();
    REQUIRE(bytes.size() >= 16);
    REQUIRE(std::string(bytes.end() - 8, bytes.end()) == vsag::SERIAL_MAGIC_END);

    uint64_t footer_length = 0;
    std::memcpy(&footer_length, bytes.data() + bytes.size() - 16, sizeof(footer_length));
    REQUIRE(footer_length <= bytes.size());
    const uint64_t footer_start = bytes.size() - footer_length;
    REQUIRE(std::string(bytes.data() + footer_start, 8) == vsag::SERIAL_MAGIC_BEGIN);

    uint64_t metadata_length = 0;
    std::memcpy(&metadata_length, bytes.data() + footer_start + 8, sizeof(metadata_length));
    REQUIRE(footer_start + 16 + metadata_length <= bytes.size());
    const std::string metadata(bytes.data() + footer_start + 16, metadata_length);

    auto metadata_json = vsag::JsonType::Parse(metadata, false);
    REQUIRE(metadata_json.IsObject());
    mutate(metadata_json);

    const std::string body = bytes.substr(0, footer_start);
    const std::string footer = make_footer_bytes(metadata_json.Dump());
    std::ofstream out_stream(path, std::ios::binary | std::ios::out | std::ios::trunc);
    REQUIRE(out_stream.is_open());
    out_stream.write(body.data(), static_cast<std::streamsize>(body.size()));
    out_stream.write(footer.data(), static_cast<std::streamsize>(footer.size()));
    out_stream.close();
}

/// Compares the extra info stored for `ids` in two indexes holding the same documents.
void
require_extra_info_equal(const vsag::IndexPtr& original,
                         const vsag::IndexPtr& loaded,
                         const std::vector<int64_t>& ids,
                         int64_t extra_info_size) {
    const auto count = static_cast<int64_t>(ids.size());
    std::vector<char> expected(
        static_cast<uint64_t>(count) * static_cast<uint64_t>(extra_info_size), 0);
    std::vector<char> actual(expected.size(), 0);
    auto expected_result = original->GetExtraInfoByIds(ids.data(), count, expected.data());
    REQUIRE(expected_result.has_value());
    auto actual_result = loaded->GetExtraInfoByIds(ids.data(), count, actual.data());
    REQUIRE(actual_result.has_value());
    REQUIRE(expected == actual);
}

/// Erases the common fields a legacy footer did not record, keeping everything else intact.
void
strip_common_footer_fields(vsag::JsonType& metadata) {
    auto basic_info = vsag::JsonType::Parse(metadata[vsag::BASIC_INFO].Dump());
    for (const char* key : {"dim", "metric", "data_type", "extra_info_size"}) {
        basic_info.Erase(key);
    }
    metadata[vsag::BASIC_INFO].SetJson(basic_info);
}

}  // namespace

TEST_CASE("IndexInspector reads dense index footers", "[IndexInspector]") {
    constexpr int64_t kDim = 16;
    DenseData data(20, kDim);

    const std::vector<std::pair<std::string, std::string>> cases{
        {"hgraph",
         R"({"dtype":"float32","metric_type":"l2","dim":16,)"
         R"("index_param":{"max_degree":16,"ef_construction":100}})"},
        {"ivf",
         R"({"dtype":"float32","metric_type":"l2","dim":16,)"
         R"("index_param":{"buckets_count":10,"base_quantization_type":"fp32",)"
         R"("ivf_train_type":"kmeans"}})"},
        {"brute_force", R"({"dtype":"float32","metric_type":"l2","dim":16})"},
        {"pyramid",
         R"({"dtype":"float32","metric_type":"l2","dim":16,)"
         R"("index_param":{"max_degree":16,"base_quantization_type":"fp32"}})"},
    };

    for (const auto& [index_name, build_params] : cases) {
        INFO("index: " << index_name);
        TempIndexFile file(index_name);
        build_index_file(index_name, build_params, data.ToDataset(), file.Path());

        auto result = vsag::IndexInspector::InspectFile(file.Path());
        REQUIRE(result.has_value());
        const auto& info = result.value();
        REQUIRE(info.index_name == index_name);
        REQUIRE(info.has_footer);
        REQUIRE_FALSE(info.from_override);
        REQUIRE_FALSE(info.build_params.empty());
        REQUIRE_FALSE(info.inner_params.empty());

        // Every dense index records dim, metric and data type next to index_param, so a file
        // written by this release is self-describing and reopens without a build parameter.
        REQUIRE(info.metadata_complete);
        REQUIRE(info.has_dim);
        REQUIRE(info.has_data_type);
        REQUIRE(info.has_metric_type);
        REQUIRE(info.dim == kDim);
        REQUIRE(info.data_type == vsag::DataTypes::DATA_TYPE_FLOAT);
        REQUIRE(info.metric_type == vsag::MetricType::METRIC_TYPE_L2SQR);
        // build_params embeds the index metadata form of index_param, which is what the analyzer
        // tool feeds to Factory::CreateIndex; assert the documented shape here.
        const auto synthesized = vsag::JsonType::Parse(info.build_params);
        REQUIRE(synthesized["dtype"].GetString() == "float32");
        REQUIRE(synthesized["metric_type"].GetString() == "l2");
        REQUIRE(synthesized["dim"].GetInt() == kDim);
        REQUIRE(synthesized.Contains("index_param"));
        const auto report = vsag::JsonType::Parse(info.ToJson());
        REQUIRE(report["data_type"].GetString() == "float32");
        REQUIRE(report["metric_type"].GetString() == "l2");
        REQUIRE(report["dim"].GetInt() == kDim);
        // Serialized indexes record the library version that wrote them.
        REQUIRE_FALSE(info.vsag_version.empty());
    }
}

TEST_CASE("IndexInspector reads sparse index footers", "[IndexInspector]") {
    SparseData data(20, 3, 8);

    const std::vector<std::pair<std::string, std::string>> cases{
        {"sindi",
         R"({"dtype":"sparse","metric_type":"ip","dim":16,)"
         R"("index_param":{"use_reorder":false,"use_quantization":false,)"
         R"("doc_prune_ratio":0.0,"window_size":10000,"term_id_limit":32}})"},
        {"sindi_v2",
         R"({"dtype":"sparse","metric_type":"ip","dim":16,)"
         R"("index_param":{"use_reorder":false,"use_quantization":false,)"
         R"("doc_prune_ratio":0.0,"window_size":10000,"term_id_limit":32,)"
         R"("term_io":{"type":"memory_io"}}})"},
    };

    for (const auto& [index_name, build_params] : cases) {
        INFO("index: " << index_name);
        TempIndexFile file(index_name);
        build_index_file(index_name, build_params, data.ToDataset(), file.Path());

        auto result = vsag::IndexInspector::InspectFile(file.Path());
        INFO("inspect error: " << (result.has_value() ? std::string{} : result.error().message));
        REQUIRE(result.has_value());
        const auto& info = result.value();
        REQUIRE(info.index_name == index_name);
        REQUIRE(info.has_footer);
        REQUIRE(info.data_type == vsag::DataTypes::DATA_TYPE_SPARSE);
        REQUIRE(info.metric_type == vsag::MetricType::METRIC_TYPE_IP);
        REQUIRE_FALSE(info.build_params.empty());
        // SINDI footers record the sparse dimension of this release; the data type and the inner
        // product metric are structural for these index types, so nothing is guessed.
        REQUIRE(info.metadata_complete);
        REQUIRE(info.has_dim);
        REQUIRE(info.dim == 16);
        REQUIRE(info.has_data_type);
        REQUIRE(info.has_metric_type);
        REQUIRE_FALSE(info.vsag_version.empty());

        const auto synthesized = vsag::JsonType::Parse(info.build_params);
        REQUIRE(synthesized["dtype"].GetString() == "sparse");
        REQUIRE(synthesized["metric_type"].GetString() == "ip");
        REQUIRE(synthesized.Contains("index_param"));
    }
}

TEST_CASE("IndexInspector prefers the build parameter override", "[IndexInspector]") {
    DenseData data(20, 16);
    TempIndexFile file("override");
    build_index_file(
        "hgraph",
        R"({"dtype":"float32","metric_type":"l2","dim":16,"index_param":{"max_degree":16}})",
        data.ToDataset(),
        file.Path());

    const auto override_params = make_override("hgraph", "cosine", 8);
    auto result = vsag::IndexInspector::InspectFile(file.Path(), override_params);
    REQUIRE(result.has_value());
    const auto& info = result.value();
    REQUIRE(info.from_override);
    REQUIRE(info.has_footer);
    REQUIRE(info.index_name == "hgraph");
    REQUIRE(info.dim == 8);
    REQUIRE(info.metric_type == vsag::MetricType::METRIC_TYPE_COSINE);
    REQUIRE(info.data_type == vsag::DataTypes::DATA_TYPE_FLOAT);
    REQUIRE(info.metadata_complete);
    REQUIRE(vsag::JsonType::Parse(info.build_params).Dump() ==
            vsag::JsonType::Parse(override_params).Dump());
}

TEST_CASE("IndexInspector resolves the index type of an override without one", "[IndexInspector]") {
    constexpr int64_t kDim = 16;
    DenseData data(20, kDim);
    // Exactly the parameter a caller hands to Factory::CreateIndex(): it names the index only
    // implicitly, through its inner parameter object.
    const std::string factory_params =
        R"({"dtype":"float32","metric_type":"l2","dim":16,)"
        R"("index_param":{"base_quantization_type":"fp32","max_degree":16,)"
        R"("ef_construction":100}})";

    SECTION("the footer supplies the type the override omits") {
        TempIndexFile file("override_footer_type");
        const auto original =
            build_and_serialize("hgraph", factory_params, data.ToDataset(), file.Path());

        auto result = vsag::IndexInspector::InspectFile(file.Path(), factory_params);
        REQUIRE(result.has_value());
        const auto& info = result.value();
        REQUIRE(info.index_name == "hgraph");
        REQUIRE(info.from_override);
        REQUIRE(info.has_footer);
        REQUIRE(info.metadata_complete);

        auto loaded = vsag::IndexInspector::LoadFile(file.Path(), factory_params);
        INFO("load error: " << (loaded.has_value() ? std::string{} : loaded.error().message));
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == original->GetNumElements());
    }

    SECTION("an explicit type in the override wins over the footer") {
        TempIndexFile file("override_explicit_type");
        build_and_serialize("hgraph", factory_params, data.ToDataset(), file.Path());

        // Top-level "type".
        auto with_type = vsag::IndexInspector::InspectFile(
            file.Path(),
            R"({"type":"brute_force","dtype":"float32","metric_type":"l2","dim":16,)"
            R"("index_param":{"base_quantization_type":"fp32"}})");
        REQUIRE(with_type.has_value());
        REQUIRE(with_type.value().index_name == "brute_force");

        // index_param.type.
        auto with_inner_type =
            vsag::IndexInspector::InspectFile(file.Path(),
                                              R"({"dtype":"float32","metric_type":"l2","dim":16,)"
                                              R"("index_param":{"type":"ivf","buckets_count":4,)"
                                              R"("base_quantization_type":"fp32"}})");
        REQUIRE(with_inner_type.has_value());
        REQUIRE(with_inner_type.value().index_name == "ivf");
    }

    SECTION("a file without a footer keeps the heuristic") {
        TempIndexFile file("override_no_footer");
        build_and_serialize("hgraph", factory_params, data.ToDataset(), file.Path());
        corrupt_footer_magic(file.Path());

        auto result = vsag::IndexInspector::InspectFile(file.Path(), factory_params);
        REQUIRE(result.has_value());
        const auto& info = result.value();
        REQUIRE_FALSE(info.has_footer);
        REQUIRE(info.from_override);
        REQUIRE(info.index_name ==
                vsag::IndexInspector::InferIndexName(vsag::JsonType::Parse(factory_params)));
        REQUIRE_FALSE(info.index_name.empty());
    }
}

TEST_CASE("IndexInspector handles files without a footer", "[IndexInspector]") {
    DenseData data(20, 16);
    TempIndexFile file("no_footer");
    build_index_file(
        "hgraph",
        R"({"dtype":"float32","metric_type":"l2","dim":16,"index_param":{"max_degree":16}})",
        data.ToDataset(),
        file.Path());
    corrupt_footer_magic(file.Path());

    const auto override_params = make_override("hgraph", "l2", 16);
    auto with_override = vsag::IndexInspector::InspectFile(file.Path(), override_params);
    REQUIRE(with_override.has_value());
    REQUIRE(with_override.value().from_override);
    REQUIRE_FALSE(with_override.value().has_footer);
    REQUIRE(with_override.value().vsag_version.empty());
    REQUIRE(with_override.value().index_name == "hgraph");
    REQUIRE(with_override.value().dim == 16);
    REQUIRE(with_override.value().metadata_complete);

    auto without_override = vsag::IndexInspector::InspectFile(file.Path());
    REQUIRE_FALSE(without_override.has_value());
    REQUIRE(without_override.error().type == vsag::ErrorType::INVALID_BINARY);
}

TEST_CASE("IndexInspector rejects invalid inputs", "[IndexInspector]") {
    DenseData data(20, 16);
    const std::string hgraph_params =
        R"({"dtype":"float32","metric_type":"l2","dim":16,"index_param":{"max_degree":16}})";

    SECTION("missing file") {
        TempIndexFile missing("missing");
        auto result = vsag::IndexInspector::InspectFile(missing.Path());
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::MISSING_FILE);
    }

    SECTION("empty file") {
        TempIndexFile empty_file("empty");
        std::ofstream(empty_file.Path(), std::ios::binary).close();
        auto result = vsag::IndexInspector::InspectFile(empty_file.Path());
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
    }

    SECTION("too short input") {
        TempIndexFile short_file("short");
        {
            std::ofstream out(short_file.Path(), std::ios::binary);
            out << "abc";
        }
        auto result = vsag::IndexInspector::InspectFile(short_file.Path());
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
    }

    SECTION("truncated footer") {
        TempIndexFile truncated("truncated");
        build_index_file("hgraph", hgraph_params, data.ToDataset(), truncated.Path());
        const auto size = std::filesystem::file_size(truncated.Path());
        std::error_code ec;
        std::filesystem::resize_file(truncated.Path(), size / 2, ec);
        REQUIRE_FALSE(ec);
        auto result = vsag::IndexInspector::InspectFile(truncated.Path());
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
    }

    SECTION("invalid json override") {
        TempIndexFile valid("invalid_json");
        build_index_file("hgraph", hgraph_params, data.ToDataset(), valid.Path());
        auto result = vsag::IndexInspector::InspectFile(valid.Path(), "{not json");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("override without index type takes it from the footer") {
        TempIndexFile valid2("no_type");
        build_index_file("hgraph", hgraph_params, data.ToDataset(), valid2.Path());
        auto result =
            vsag::IndexInspector::InspectFile(valid2.Path(), R"({"dtype":"float32","dim":16})");
        REQUIRE(result.has_value());
        REQUIRE(result.value().index_name == "hgraph");
        REQUIRE(result.value().from_override);
    }
}

TEST_CASE("IndexFileInfo renders stable json", "[IndexInspector]") {
    DenseData data(20, 16);
    TempIndexFile file("to_json");
    build_index_file(
        "hgraph",
        R"({"dtype":"float32","metric_type":"l2","dim":16,"index_param":{"max_degree":16}})",
        data.ToDataset(),
        file.Path());

    auto result = vsag::IndexInspector::InspectFile(file.Path());
    REQUIRE(result.has_value());
    const auto json = vsag::JsonType::Parse(result.value().ToJson());

    REQUIRE(json["index_name"].GetString() == "hgraph");
    REQUIRE(json["build_params"].IsString());
    REQUIRE(json["inner_params"].IsString());
    REQUIRE(json["dim"].GetInt() == 16);
    REQUIRE(json["extra_info_size"].GetInt() == 0);
    REQUIRE(json["data_type"].GetString() == "float32");
    REQUIRE(json["metric_type"].GetString() == "l2");
    REQUIRE(json["vsag_version"].IsString());
    REQUIRE_FALSE(json["vsag_version"].GetString().empty());
    REQUIRE(json["has_footer"].GetBool());
    REQUIRE_FALSE(json["from_override"].GetBool());
    REQUIRE(json["metadata_complete"].GetBool());
}

TEST_CASE("IndexInspector infers index names", "[IndexInspector]") {
    REQUIRE(vsag::IndexInspector::InferIndexName(vsag::JsonType::Parse(R"({"type":"hgraph"})")) ==
            "hgraph");
    REQUIRE(vsag::IndexInspector::InferIndexName(vsag::JsonType::Parse(
                R"({"dtype":"sparse","index_param":{"term_id_limit":32}})")) == "sindi");
    REQUIRE(vsag::IndexInspector::InferIndexName(vsag::JsonType::Parse(
                R"({"dtype":"sparse","index_param":{"term_io":{"type":"memory_io"}}})")) ==
            "sindi_v2");
    REQUIRE(vsag::IndexInspector::InferIndexName(vsag::JsonType::Parse(
                R"({"index_param":{"base_quantization_type":"fp32"}})")) == "pyramid");
    REQUIRE(vsag::IndexInspector::InferIndexName(
                vsag::JsonType::Parse(R"({"index_param":{"index_min_size":100}})")) == "pyramid");
    REQUIRE(vsag::IndexInspector::InferIndexName(
                vsag::JsonType::Parse(R"({"dtype":"float32","dim":16})")) == "");
    REQUIRE(vsag::IndexInspector::InferIndexName(vsag::JsonType::Parse("{}")) == "");
    // A malformed object reports "unknown" instead of throwing out of the public entry point.
    const auto broken = vsag::JsonType::Parse("{not json", false);
    REQUIRE(broken.IsDiscarded());
    REQUIRE_NOTHROW(vsag::IndexInspector::InferIndexName(broken));
    REQUIRE(vsag::IndexInspector::InferIndexName(broken) == "");
}

TEST_CASE("IndexInspector rejects mistyped build parameters", "[IndexInspector]") {
    DenseData data(20, 16);
    TempIndexFile file("mistyped_override");
    build_index_file(
        "hgraph",
        R"({"dtype":"float32","metric_type":"l2","dim":16,"index_param":{"max_degree":16}})",
        data.ToDataset(),
        file.Path());

    // A JsonWrapper getter throws on a type mismatch; Inspect() must convert that into an error
    // value so a mistyped override never aborts the caller.
    const auto inspect = [&file](const std::string& override_params) {
        std::optional<tl::expected<vsag::IndexFileInfo, vsag::Error>> result;
        REQUIRE_NOTHROW(
            result.emplace(vsag::IndexInspector::InspectFile(file.Path(), override_params)));
        return result.value();
    };

    SECTION("dim given as a string") {
        // The old tool forwarded this straight to Factory::CreateIndex and aborted.
        auto result = inspect(R"({"type":"hgraph","dim":"16","index_param":{"max_degree":16}})");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(result.error().message.find("dim") != std::string::npos);
    }

    SECTION("index type given as a number") {
        auto result = inspect(R"({"type":1,"dim":16})");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("dtype given as a number") {
        auto result = inspect(R"({"type":"hgraph","dtype":1,"dim":16})");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(result.error().message.find("dtype") != std::string::npos);
    }

    SECTION("metric given as a number") {
        auto result = inspect(R"({"type":"hgraph","dtype":"float32","metric_type":2,"dim":16})");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(result.error().message.find("metric_type") != std::string::npos);
    }

    SECTION("extra_info_size given as a string") {
        auto result = inspect(R"({"type":"hgraph","dtype":"float32","metric_type":"l2","dim":16,)"
                              R"("extra_info_size":"8"})");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(result.error().message.find("extra_info_size") != std::string::npos);
    }

    SECTION("unsupported dtype value") {
        auto result = inspect(R"({"type":"hgraph","dtype":"float64","dim":16})");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("IndexInspector reports WARP through the multi-vector footer flag", "[IndexInspector]") {
    constexpr int64_t kSubDim = 8;
    std::array<float, 2 * kSubDim> doc0{1.0F,
                                        0.0F,
                                        0.0F,
                                        0.0F,
                                        0.0F,
                                        1.0F,
                                        0.0F,
                                        0.0F,
                                        0.0F,
                                        0.0F,
                                        1.0F,
                                        0.0F,
                                        0.0F,
                                        0.0F,
                                        0.0F,
                                        1.0F};
    std::array<float, kSubDim> doc1{0.0F, 0.0F, 1.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F};
    std::vector<vsag::MultiVector> multi_vectors(2);
    multi_vectors[0].len_ = 2;
    multi_vectors[0].vectors_ = doc0.data();
    multi_vectors[1].len_ = 1;
    multi_vectors[1].vectors_ = doc1.data();
    std::vector<int64_t> ids{10, 20};
    auto base = vsag::Dataset::Make()
                    ->NumElements(2)
                    ->MultiVectorDim(kSubDim)
                    ->Ids(ids.data())
                    ->MultiVectors(multi_vectors.data())
                    ->Owner(false);

    TempIndexFile file("warp");
    // The create-time parameter: it names the index only through the file, exactly as a caller
    // passes it to Factory::CreateIndex().
    const std::string create_params = R"({"dtype":"float32","metric_type":"ip","dim":8,)"
                                      R"("index_param":{"base_quantization_type":"fp32"}})";
    build_index_file("warp", create_params, base, file.Path());

    SECTION("the inspection names warp from the footer") {
        auto result = vsag::IndexInspector::InspectFile(file.Path());
        REQUIRE(result.has_value());
        const auto& info = result.value();
        // WARP serializes through BruteForce, whose footer carries the multi-vector flag.
        REQUIRE(info.index_name == "warp");
        REQUIRE(info.has_footer);
        REQUIRE(info.dim == 8);
    }

    SECTION("the create-time parameter without a type still resolves to warp") {
        // The footer's inner parameters say "brute_force"; only the multi-vector flag tells the
        // file apart from a plain BruteForce index, so the override must not override it.
        auto result = vsag::IndexInspector::InspectFile(file.Path(), create_params);
        REQUIRE(result.has_value());
        const auto& info = result.value();
        REQUIRE(info.index_name == "warp");
        REQUIRE(info.from_override);
        REQUIRE(info.has_footer);

        auto loaded = vsag::IndexInspector::LoadFile(file.Path(), create_params);
        INFO("load error: " << (loaded.has_value() ? std::string{} : loaded.error().message));
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == 2);
    }
}

TEST_CASE("IndexInspector accepts a sparse override without a footer", "[IndexInspector]") {
    SparseData data(20, 3, 8);
    TempIndexFile file("sparse_no_footer");
    build_index_file("sindi",
                     R"({"dtype":"sparse","metric_type":"ip","dim":16,)"
                     R"("index_param":{"use_reorder":false,"use_quantization":false,)"
                     R"("doc_prune_ratio":0.0,"window_size":10000,"term_id_limit":32}})",
                     data.ToDataset(),
                     file.Path());
    corrupt_footer_magic(file.Path());

    const std::string override_params =
        R"({"type":"sindi","dtype":"sparse","sparse_dim":32,)"
        R"("index_param":{"use_reorder":false,"use_quantization":false,)"
        R"("doc_prune_ratio":0.0,"window_size":10000,"term_id_limit":32}})";
    auto result = vsag::IndexInspector::InspectFile(file.Path(), override_params);
    REQUIRE(result.has_value());
    const auto& info = result.value();
    REQUIRE(info.index_name == "sindi");
    REQUIRE_FALSE(info.has_footer);
    REQUIRE(info.from_override);
    REQUIRE(info.data_type == vsag::DataTypes::DATA_TYPE_SPARSE);
    REQUIRE(info.metric_type == vsag::MetricType::METRIC_TYPE_IP);
    REQUIRE(info.dim == 32);
    REQUIRE(info.inner_params.empty());
    REQUIRE(info.vsag_version.empty());
    REQUIRE(info.metadata_complete);
}

TEST_CASE("IndexInspector reports the vsag version recorded in the footer", "[IndexInspector]") {
    SECTION("a freshly serialized index records its version") {
        DenseData data(20, 16);
        TempIndexFile file("version");
        build_index_file(
            "hgraph",
            R"({"dtype":"float32","metric_type":"l2","dim":16,"index_param":{"max_degree":16}})",
            data.ToDataset(),
            file.Path());

        auto result = vsag::IndexInspector::InspectFile(file.Path());
        REQUIRE(result.has_value());
        REQUIRE_FALSE(result.value().vsag_version.empty());
        const auto json = vsag::JsonType::Parse(result.value().ToJson());
        REQUIRE(json["vsag_version"].IsString());
        REQUIRE_FALSE(json["vsag_version"].GetString().empty());
    }

    SECTION("a footer written without a version reports null") {
        const std::string metadata =
            R"({"basic_info":{"dim":16,"metric":0,"data_type":0,"extra_info_size":0,)"
            R"("index_param":"{\"type\":\"hgraph\",\"max_degree\":16}"}})";
        std::istringstream in(make_footer_bytes(metadata));

        auto result = vsag::IndexInspector::Inspect(in);
        INFO("error: " << (result.has_value() ? std::string{} : result.error().message));
        REQUIRE(result.has_value());
        REQUIRE(result.value().index_name == "hgraph");
        REQUIRE(result.value().has_footer);
        REQUIRE(result.value().vsag_version.empty());
        REQUIRE(result.value().metadata_complete);

        const auto json = vsag::JsonType::Parse(result.value().ToJson());
        REQUIRE_FALSE(json["vsag_version"].IsString());
        REQUIRE(json["vsag_version"].Dump() == "null");
    }
}

TEST_CASE("IndexInspector reads the dense fields a Pyramid footer may record", "[IndexInspector]") {
    // Newer Pyramid writers record dim, metric, data_type and extra_info_size in basic_info next
    // to the inner parameters, which makes such a file self-describing.
    const std::string metadata =
        R"({"_version":"v9.9.9","basic_info":{"max_capacity":100,"dim":16,"metric":0,)"
        R"("data_type":0,"extra_info_size":0,)"
        R"("index_param":"{\"max_degree\":16,\"base_quantization_type\":\"fp32\"}"}})";
    std::istringstream in(make_footer_bytes(metadata));

    std::optional<tl::expected<vsag::IndexFileInfo, vsag::Error>> result;
    REQUIRE_NOTHROW(result.emplace(vsag::IndexInspector::Inspect(in)));
    REQUIRE(result->has_value());

    const auto& info = result->value();
    REQUIRE(info.index_name == "pyramid");
    REQUIRE(info.has_footer);
    REQUIRE(info.metadata_complete);
    REQUIRE(info.has_dim);
    REQUIRE(info.dim == 16);
    REQUIRE(info.has_data_type);
    REQUIRE(info.data_type == vsag::DataTypes::DATA_TYPE_FLOAT);
    REQUIRE(info.has_metric_type);
    REQUIRE(info.metric_type == vsag::MetricType::METRIC_TYPE_L2SQR);
    REQUIRE(info.extra_info_size == 0);
    REQUIRE(info.vsag_version == "v9.9.9");

    const auto synthesized = vsag::JsonType::Parse(info.build_params);
    REQUIRE(synthesized["dim"].GetInt() == 16);
    REQUIRE(synthesized["dtype"].GetString() == "float32");
    REQUIRE(synthesized["metric_type"].GetString() == "l2");
    REQUIRE(synthesized.Contains("index_param"));
}

TEST_CASE("IndexInspector reports legacy footers without the common fields as incomplete",
          "[IndexInspector]") {
    // Footers written before the common fields were persisted only carry the inner parameters.
    // Such a file cannot be reopened without the original build parameters.
    const std::string metadata =
        R"({"_version":"v1.1.0","basic_info":{"max_capacity":100,)"
        R"("index_param":"{\"max_degree\":16,\"base_quantization_type\":\"fp32\"}"}})";
    std::istringstream in(make_footer_bytes(metadata));

    auto result = vsag::IndexInspector::Inspect(in);
    REQUIRE(result.has_value());
    const auto& info = result.value();
    REQUIRE(info.index_name == "pyramid");
    REQUIRE(info.has_footer);
    REQUIRE_FALSE(info.metadata_complete);
    REQUIRE_FALSE(info.has_dim);
    REQUIRE_FALSE(info.has_data_type);
    REQUIRE_FALSE(info.has_metric_type);
    // Nothing is invented: the synthesized build parameter omits the unknown fields.
    const auto synthesized = vsag::JsonType::Parse(info.build_params);
    REQUIRE_FALSE(synthesized.Contains("dim"));
    REQUIRE_FALSE(synthesized.Contains("dtype"));
    REQUIRE_FALSE(synthesized.Contains("metric_type"));
    REQUIRE(synthesized.Contains("index_param"));
}

TEST_CASE("IndexInspector loads index files without a build parameter", "[IndexInspector][load]") {
    constexpr int64_t kTopK = 5;

    struct LoadCase {
        std::string index_name;
        std::string build_params;
        std::string search_param;
        int64_t dim;
        uint64_t count;
        bool is_sparse;
        bool with_paths;
    };

    // One small index per type whose footer records everything needed to reopen it.
    const std::vector<LoadCase> cases{
        {"hgraph",
         R"({"dtype":"float32","metric_type":"l2","dim":16,)"
         R"("index_param":{"max_degree":16,"ef_construction":100}})",
         R"({"hgraph":{"ef_search":64}})",
         16,
         40,
         false,
         false},
        {"ivf",
         R"({"dtype":"float32","metric_type":"l2","dim":16,)"
         R"("index_param":{"buckets_count":10,"base_quantization_type":"fp32",)"
         R"("ivf_train_type":"kmeans"}})",
         R"({"ivf":{"scan_buckets_count":4}})",
         16,
         40,
         false,
         false},
        {"pyramid",
         R"({"dtype":"float32","metric_type":"l2","dim":8,)"
         R"("index_param":{"base_quantization_type":"fp32","graph_type":"nsw",)"
         R"("max_degree":4,"ef_construction":8,"alpha":1.2,"graph_iter_turn":1,)"
         R"("neighbor_sample_rate":0.2,"no_build_levels":[],"index_min_size":100,)"
         R"("use_reorder":false,"store_paths":true}})",
         R"({"pyramid":{"ef_search":64}})",
         8,
         64,
         false,
         true},
        {"brute_force",
         R"({"dtype":"float32","metric_type":"l2","dim":16})",
         "",
         16,
         40,
         false,
         false},
        {"sindi",
         R"({"dtype":"sparse","metric_type":"ip","dim":16,)"
         R"("index_param":{"use_reorder":false,"use_quantization":false,)"
         R"("doc_prune_ratio":0.0,"window_size":10000,"term_id_limit":32}})",
         R"({"sindi":{"n_candidate":20,"query_prune_ratio":0.0,"term_prune_ratio":0.0}})",
         16,
         40,
         true,
         false},
        {"sindi_v2",
         R"({"dtype":"sparse","metric_type":"ip","dim":16,)"
         R"("index_param":{"use_reorder":false,"use_quantization":false,)"
         R"("doc_prune_ratio":0.0,"window_size":10000,"term_id_limit":32,)"
         R"("term_io":{"type":"memory_io"}}})",
         R"({"sindi_v2":{"n_candidate":20,"query_prune_ratio":0.0,"term_prune_ratio":0.0}})",
         16,
         40,
         true,
         false},
    };

    for (const auto& load_case : cases) {
        INFO("index: " << load_case.index_name);
        TempIndexFile file(load_case.index_name + "_load");
        DenseData dense(load_case.count, load_case.dim, load_case.with_paths);
        DenseData dense_query(1, load_case.dim);
        SparseData sparse(load_case.count, 3, 8);
        SparseData sparse_query(1, 3, 8);
        const auto base = load_case.is_sparse ? sparse.ToDataset() : dense.ToDataset();
        const auto query = load_case.is_sparse ? sparse_query.ToDataset() : dense_query.ToDataset();
        const auto original =
            build_and_serialize(load_case.index_name, load_case.build_params, base, file.Path());
        const auto expected_ids = collect_knn_ids(original, query, kTopK, load_case.search_param);
        const auto expected_count = original->GetNumElements();

        std::optional<tl::expected<vsag::IndexPtr, vsag::Error>> loaded;
        REQUIRE_NOTHROW(loaded.emplace(vsag::IndexInspector::LoadFile(file.Path())));
        INFO("load error: " << (loaded->has_value() ? std::string{} : loaded->error().message));
        REQUIRE(loaded->has_value());
        REQUIRE(loaded->value()->GetNumElements() == expected_count);
        REQUIRE(collect_knn_ids(loaded->value(), query, kTopK, load_case.search_param) ==
                expected_ids);
    }
}

TEST_CASE("IndexInspector loads legacy sparse footers without a build parameter",
          "[IndexInspector][load]") {
    constexpr int64_t kTopK = 5;
    const std::vector<std::pair<std::string, std::string>> cases{
        {"sindi",
         R"({"dtype":"sparse","metric_type":"ip","dim":16,)"
         R"("index_param":{"use_reorder":false,"use_quantization":false,)"
         R"("doc_prune_ratio":0.0,"window_size":10000,"term_id_limit":32}})"},
        {"sindi_v2",
         R"({"dtype":"sparse","metric_type":"ip","dim":16,)"
         R"("index_param":{"use_reorder":false,"use_quantization":false,)"
         R"("doc_prune_ratio":0.0,"window_size":10000,"term_id_limit":32,)"
         R"("term_io":{"type":"memory_io"}}})"},
    };
    const std::string search_param =
        R"({"sindi":{"n_candidate":20,"query_prune_ratio":0.0,"term_prune_ratio":0.0}})";
    const std::string search_param_v2 =
        R"({"sindi_v2":{"n_candidate":20,"query_prune_ratio":0.0,"term_prune_ratio":0.0}})";

    SparseData data(40, 3, 8);
    SparseData query(1, 3, 8);

    for (const auto& [index_name, build_params] : cases) {
        INFO("index: " << index_name);
        const auto& params = index_name == "sindi_v2" ? search_param_v2 : search_param;
        TempIndexFile file(index_name + "_legacy");
        const auto original =
            build_and_serialize(index_name, build_params, data.ToDataset(), file.Path());
        const auto expected_ids = collect_knn_ids(original, query.ToDataset(), kTopK, params);
        const auto expected_count = original->GetNumElements();

        // Rewrite the footer the way a release before 69fe953d24 wrote it: only index_param.
        rewrite_footer(file.Path(), strip_common_footer_fields);

        auto info = vsag::IndexInspector::InspectFile(file.Path());
        REQUIRE(info.has_value());
        REQUIRE(info.value().index_name == index_name);
        // The sparse data type and the inner-product metric follow from the index type, so the
        // inspection still reports complete metadata even though the footer records no dimension.
        REQUIRE(info.value().metadata_complete);
        REQUIRE_FALSE(info.value().has_dim);

        std::optional<tl::expected<vsag::IndexPtr, vsag::Error>> loaded;
        REQUIRE_NOTHROW(loaded.emplace(vsag::IndexInspector::LoadFile(file.Path())));
        INFO("load error: " << (loaded->has_value() ? std::string{} : loaded->error().message));
        REQUIRE(loaded->has_value());
        REQUIRE(loaded->value()->GetNumElements() == expected_count);
        REQUIRE(collect_knn_ids(loaded->value(), query.ToDataset(), kTopK, params) == expected_ids);
    }
}

TEST_CASE("IndexInspector loads indexes with non-default common fields", "[IndexInspector][load]") {
    constexpr int64_t kTopK = 5;

    SECTION("hgraph with the cosine metric and extra info") {
        constexpr int64_t kExtraInfoSize = 8;
        DenseData data(40, 16, /*with_paths=*/false, kExtraInfoSize);
        DenseData query(1, 16);
        const std::string build_params =
            R"({"dtype":"float32","metric_type":"cosine","dim":16,"extra_info_size":8,)"
            R"("index_param":{"max_degree":16,"ef_construction":100}})";
        const std::string search_param = R"({"hgraph":{"ef_search":64}})";

        TempIndexFile file("load_cosine");
        const auto original =
            build_and_serialize("hgraph", build_params, data.ToDataset(), file.Path());
        const auto expected_ids = collect_knn_ids(original, query.ToDataset(), kTopK, search_param);

        auto loaded = vsag::IndexInspector::LoadFile(file.Path());
        INFO("load error: " << (loaded.has_value() ? std::string{} : loaded.error().message));
        REQUIRE(loaded.has_value());
        REQUIRE(collect_knn_ids(loaded.value(), query.ToDataset(), kTopK, search_param) ==
                expected_ids);
        require_extra_info_equal(original, loaded.value(), data.labels_, kExtraInfoSize);
    }

    SECTION("hgraph with int8 data") {
        constexpr int64_t kDim = 16;
        constexpr uint64_t kCount = 40;
        std::vector<int8_t> vectors(kCount * static_cast<uint64_t>(kDim));
        std::vector<int64_t> labels(kCount);
        for (uint64_t i = 0; i < vectors.size(); ++i) {
            vectors[i] = static_cast<int8_t>(static_cast<int64_t>(i * 7) % 61 - 30);
        }
        for (uint64_t i = 0; i < kCount; ++i) {
            labels[i] = static_cast<int64_t>(i);
        }
        auto base = vsag::Dataset::Make()
                        ->NumElements(static_cast<int64_t>(kCount))
                        ->Dim(kDim)
                        ->Int8Vectors(vectors.data())
                        ->Ids(labels.data())
                        ->Owner(false);
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(kDim)
                         ->Int8Vectors(vectors.data())
                         ->Owner(false);
        const std::string build_params =
            R"({"dtype":"int8","metric_type":"l2","dim":16,)"
            R"("index_param":{"base_quantization_type":"int8","max_degree":16,)"
            R"("ef_construction":100}})";
        const std::string search_param = R"({"hgraph":{"ef_search":64}})";

        TempIndexFile file("load_int8");
        const auto original = build_and_serialize("hgraph", build_params, base, file.Path());
        const auto expected_ids = collect_knn_ids(original, query, kTopK, search_param);

        auto loaded = vsag::IndexInspector::LoadFile(file.Path());
        INFO("load error: " << (loaded.has_value() ? std::string{} : loaded.error().message));
        REQUIRE(loaded.has_value());
        REQUIRE(collect_knn_ids(loaded.value(), query, kTopK, search_param) == expected_ids);
    }

    SECTION("brute force with extra info") {
        constexpr int64_t kExtraInfoSize = 16;
        DenseData data(40, 16, /*with_paths=*/false, kExtraInfoSize);
        DenseData query(1, 16);
        const std::string build_params =
            R"({"dtype":"float32","metric_type":"l2","dim":16,"extra_info_size":16})";

        TempIndexFile file("load_bf_extra");
        const auto original =
            build_and_serialize("brute_force", build_params, data.ToDataset(), file.Path());
        const auto expected_ids = collect_knn_ids(original, query.ToDataset(), kTopK, "");

        auto loaded = vsag::IndexInspector::LoadFile(file.Path());
        INFO("load error: " << (loaded.has_value() ? std::string{} : loaded.error().message));
        REQUIRE(loaded.has_value());
        REQUIRE(collect_knn_ids(loaded.value(), query.ToDataset(), kTopK, "") == expected_ids);
        require_extra_info_equal(original, loaded.value(), data.labels_, kExtraInfoSize);
    }
}

TEST_CASE("IndexInspector loads index files with a build parameter override",
          "[IndexInspector][load]") {
    constexpr int64_t kDim = 16;
    DenseData dense(40, kDim);
    DenseData dense_query(1, kDim);
    const std::string build_params = R"({"dtype":"float32","metric_type":"l2","dim":16,)"
                                     R"("index_param":{"max_degree":16,"ef_construction":100}})";
    const std::string search_param = R"({"hgraph":{"ef_search":64}})";
    // An override has to describe the index completely, including its type.
    const std::string override_params = R"({"type":"hgraph","dtype":"float32","metric_type":"l2",)"
                                        R"("dim":16,)"
                                        R"("index_param":{"max_degree":16,"ef_construction":100}})";

    SECTION("the override drives the creation path") {
        TempIndexFile file("load_override");
        const auto original =
            build_and_serialize("hgraph", build_params, dense.ToDataset(), file.Path());
        const auto expected_ids =
            collect_knn_ids(original, dense_query.ToDataset(), 5, search_param);

        auto loaded = vsag::IndexInspector::LoadFile(file.Path(), override_params);
        INFO("load error: " << (loaded.has_value() ? std::string{} : loaded.error().message));
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == original->GetNumElements());
        REQUIRE(collect_knn_ids(loaded.value(), dense_query.ToDataset(), 5, search_param) ==
                expected_ids);
    }

    SECTION("an override that describes another index type fails instead of throwing") {
        TempIndexFile file("load_wrong_override");
        build_and_serialize("hgraph", build_params, dense.ToDataset(), file.Path());

        const std::string wrong_override =
            R"({"type":"ivf","dtype":"float32","metric_type":"l2","dim":16,)"
            R"("index_param":{"buckets_count":10,"base_quantization_type":"fp32"}})";
        std::optional<tl::expected<vsag::IndexPtr, vsag::Error>> loaded;
        REQUIRE_NOTHROW(
            loaded.emplace(vsag::IndexInspector::LoadFile(file.Path(), wrong_override)));
        INFO("load error: " << (loaded->has_value() ? std::string{"no error"}
                                                    : loaded->error().message));
        REQUIRE_FALSE(loaded->has_value());
    }
}

TEST_CASE("IndexInspector refuses to load files it cannot describe", "[IndexInspector][load]") {
    constexpr int64_t kDim = 16;
    DenseData dense(20, kDim);
    const std::string build_params = R"({"dtype":"float32","metric_type":"l2","dim":16,)"
                                     R"("index_param":{"max_degree":16,"ef_construction":100}})";

    SECTION("a file without a footer asks for the build parameter") {
        TempIndexFile file("load_no_footer");
        build_and_serialize("hgraph", build_params, dense.ToDataset(), file.Path());
        corrupt_footer_magic(file.Path());

        std::optional<tl::expected<vsag::IndexPtr, vsag::Error>> loaded;
        REQUIRE_NOTHROW(loaded.emplace(vsag::IndexInspector::LoadFile(file.Path())));
        REQUIRE_FALSE(loaded->has_value());
        REQUIRE(loaded->error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(loaded->error().message.find("build_parameter") != std::string::npos);
    }

    SECTION("a truncated file reports an error instead of throwing") {
        TempIndexFile file("load_truncated");
        build_and_serialize("hgraph", build_params, dense.ToDataset(), file.Path());
        const auto size = std::filesystem::file_size(file.Path());
        std::error_code ec;
        std::filesystem::resize_file(file.Path(), size / 2, ec);
        REQUIRE_FALSE(ec);

        std::optional<tl::expected<vsag::IndexPtr, vsag::Error>> loaded;
        REQUIRE_NOTHROW(loaded.emplace(vsag::IndexInspector::LoadFile(file.Path())));
        REQUIRE_FALSE(loaded->has_value());
    }

    SECTION("an empty file reports an error instead of throwing") {
        TempIndexFile file("load_empty");
        std::ofstream(file.Path(), std::ios::binary).close();

        std::optional<tl::expected<vsag::IndexPtr, vsag::Error>> loaded;
        REQUIRE_NOTHROW(loaded.emplace(vsag::IndexInspector::LoadFile(file.Path())));
        REQUIRE_FALSE(loaded->has_value());
    }

    SECTION("a legacy footer of a dense index asks for the build parameter") {
        // An older Pyramid footer records only index_param: the dimension, the metric and the
        // data type cannot be derived, so the file must be reopened with explicit parameters.
        TempIndexFile file("load_legacy_dense");
        build_and_serialize("pyramid",
                            R"({"dtype":"float32","metric_type":"l2","dim":16,)"
                            R"("index_param":{"base_quantization_type":"fp32","max_degree":16}})",
                            dense.ToDataset(),
                            file.Path());
        rewrite_footer(file.Path(), strip_common_footer_fields);

        auto info = vsag::IndexInspector::InspectFile(file.Path());
        REQUIRE(info.has_value());
        REQUIRE_FALSE(info.value().metadata_complete);

        std::optional<tl::expected<vsag::IndexPtr, vsag::Error>> loaded;
        REQUIRE_NOTHROW(loaded.emplace(vsag::IndexInspector::LoadFile(file.Path())));
        REQUIRE_FALSE(loaded->has_value());
        REQUIRE(loaded->error().type == vsag::ErrorType::INVALID_BINARY);
        REQUIRE(loaded->error().message.find("build_parameter") != std::string::npos);
    }

    SECTION("a missing file reports MISSING_FILE") {
        TempIndexFile file("load_missing");
        auto loaded = vsag::IndexInspector::LoadFile(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::MISSING_FILE);
    }
}

TEST_CASE("IndexInspector reports damaged footer metadata as an error", "[IndexInspector]") {
    SECTION("dim recorded as a string") {
        const std::string metadata =
            R"({"basic_info":{"dim":"16","index_param":"{\"type\":\"hgraph\"}"}})";
        std::istringstream in(make_footer_bytes(metadata));

        std::optional<tl::expected<vsag::IndexFileInfo, vsag::Error>> result;
        REQUIRE_NOTHROW(result.emplace(vsag::IndexInspector::Inspect(in)));
        REQUIRE_FALSE(result->has_value());
        REQUIRE(result->error().type == vsag::ErrorType::INVALID_BINARY);
        REQUIRE(result->error().message.find("dim") != std::string::npos);
    }

    SECTION("metadata that is not json") {
        // A matching checksum lets the footer through, but the metadata itself cannot be parsed.
        // Footer::Parse throws in that case and Inspect() must report it instead of propagating.
        std::istringstream in(make_footer_bytes("not json"));

        std::optional<tl::expected<vsag::IndexFileInfo, vsag::Error>> result;
        REQUIRE_NOTHROW(result.emplace(vsag::IndexInspector::Inspect(in)));
        REQUIRE_FALSE(result->has_value());
        REQUIRE(result->error().type == vsag::ErrorType::INVALID_BINARY);
    }

    SECTION("index_param recorded as a number") {
        const std::string metadata = R"({"basic_info":{"dim":16,"index_param":7}})";
        std::istringstream in(make_footer_bytes(metadata));

        std::optional<tl::expected<vsag::IndexFileInfo, vsag::Error>> result;
        REQUIRE_NOTHROW(result.emplace(vsag::IndexInspector::Inspect(in)));
        REQUIRE_FALSE(result->has_value());
        REQUIRE(result->error().type == vsag::ErrorType::INVALID_BINARY);
        REQUIRE(result->error().message.find("index_param") != std::string::npos);
    }
}
