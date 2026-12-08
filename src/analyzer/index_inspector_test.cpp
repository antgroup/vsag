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
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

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
    DenseData(uint64_t count, int64_t dim) : count_(count), dim_(dim) {
        const auto total = static_cast<uint64_t>(count * static_cast<uint64_t>(dim));
        vectors_.resize(total);
        for (uint64_t i = 0; i < total; ++i) {
            vectors_[i] = static_cast<float>((i * 37) % 101) / 101.0F;
        }
        labels_.resize(count);
        for (uint64_t i = 0; i < count; ++i) {
            labels_[i] = static_cast<int64_t>(i);
        }
    }

    [[nodiscard]] vsag::DatasetPtr
    ToDataset() const {
        return vsag::Dataset::Make()
            ->NumElements(static_cast<int64_t>(count_))
            ->Dim(dim_)
            ->Float32Vectors(vectors_.data())
            ->Ids(labels_.data())
            ->Owner(false);
    }

    uint64_t count_;
    int64_t dim_;
    std::vector<float> vectors_;
    std::vector<int64_t> labels_;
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

        if (index_name == "pyramid" or index_name == "brute_force") {
            // The legacy Pyramid footer only stores max_capacity and index_param, and the
            // BruteForce footer only stores dim: neither records the metric or the data type, so
            // they are reported as unknown instead of silently defaulted.
            REQUIRE_FALSE(info.metadata_complete);
            REQUIRE_FALSE(info.has_data_type);
            REQUIRE_FALSE(info.has_metric_type);
            const auto synthesized = vsag::JsonType::Parse(info.build_params);
            REQUIRE(synthesized.Contains("index_param"));
            REQUIRE_FALSE(synthesized.Contains("dtype"));
            REQUIRE_FALSE(synthesized.Contains("metric_type"));
            const auto report = vsag::JsonType::Parse(info.ToJson());
            REQUIRE(report["data_type"].Dump() == "null");
            REQUIRE(report["metric_type"].Dump() == "null");
            if (index_name == "pyramid") {
                REQUIRE_FALSE(info.has_dim);
                REQUIRE_FALSE(synthesized.Contains("dim"));
                REQUIRE(report["dim"].Dump() == "null");
            } else {
                REQUIRE(info.has_dim);
                REQUIRE(info.dim == kDim);
                REQUIRE(synthesized["dim"].GetInt() == kDim);
                REQUIRE(report["dim"].GetInt() == kDim);
            }
        } else {
            REQUIRE(info.metadata_complete);
            REQUIRE(info.has_dim);
            REQUIRE(info.has_data_type);
            REQUIRE(info.has_metric_type);
            REQUIRE(info.dim == kDim);
            REQUIRE(info.data_type == vsag::DataTypes::DATA_TYPE_FLOAT);
            REQUIRE(info.metric_type == vsag::MetricType::METRIC_TYPE_L2SQR);
            // build_params embeds the index metadata form of index_param, which is what the
            // analyzer tool feeds to Factory::CreateIndex; assert the documented shape here.
            const auto synthesized = vsag::JsonType::Parse(info.build_params);
            REQUIRE(synthesized["dtype"].GetString() == "float32");
            REQUIRE(synthesized["metric_type"].GetString() == "l2");
            REQUIRE(synthesized.Contains("index_param"));
        }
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
        // SINDI footers only carry the inner parameters; the sparse data type and the inner
        // product metric are structural for these index types, so nothing is guessed.
        REQUIRE(info.metadata_complete);
        REQUIRE_FALSE(info.has_dim);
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

    SECTION("override without index type") {
        TempIndexFile valid2("no_type");
        build_index_file("hgraph", hgraph_params, data.ToDataset(), valid2.Path());
        auto result =
            vsag::IndexInspector::InspectFile(valid2.Path(), R"({"dtype":"float32","dim":16})");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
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

namespace {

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

}  // namespace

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
    build_index_file("warp",
                     R"({"dtype":"float32","metric_type":"ip","dim":8,)"
                     R"("index_param":{"base_quantization_type":"fp32"}})",
                     base,
                     file.Path());

    auto result = vsag::IndexInspector::InspectFile(file.Path());
    REQUIRE(result.has_value());
    const auto& info = result.value();
    // WARP serializes through BruteForce, whose footer carries the multi-vector flag.
    REQUIRE(info.index_name == "warp");
    REQUIRE(info.has_footer);
    REQUIRE(info.dim == 8);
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
