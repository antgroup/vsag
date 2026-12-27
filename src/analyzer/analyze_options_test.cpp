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

#include "analyzer/analyze_options.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "analyzer/analyze_io.h"
#include "typing.h"
#include "unittest.h"
#include "vsag/dataset.h"
#include "vsag/errors.h"
#include "vsag/factory.h"
#include "vsag/search_request.h"
#include "vsag/vsag.h"
#include "vsag_exception.h"

namespace {

std::string
make_temp_path(const std::string& name) {
    static uint64_t counter = 0;
    const auto dir = std::filesystem::temp_directory_path() / "vsag_analyze_options_test";
    std::filesystem::create_directories(dir);
    return (dir / (name + "_" + std::to_string(++counter))).string();
}

/// Temporary file that is removed when the test leaves scope.
class TempFile {
public:
    explicit TempFile(const std::string& name) : path_(make_temp_path(name)) {
    }

    ~TempFile() {
        std::error_code error_code;
        std::filesystem::remove(path_, error_code);
    }

    TempFile(const TempFile&) = delete;
    TempFile&
    operator=(const TempFile&) = delete;

    const std::string&
    Path() const {
        return path_;
    }

private:
    std::string path_;
};

void
write_sparse_csr_file(const std::string& path,
                      int64_t rows,
                      int64_t cols,
                      int64_t nnz,
                      const std::vector<int64_t>& indptr,
                      const std::vector<int32_t>& indices,
                      const std::vector<float>& values) {
    std::ofstream out(path, std::ios::binary | std::ios::out | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
    out.write(reinterpret_cast<const char*>(&nnz), sizeof(nnz));
    out.write(reinterpret_cast<const char*>(indptr.data()),
              static_cast<std::streamsize>(sizeof(int64_t) * indptr.size()));
    out.write(reinterpret_cast<const char*>(indices.data()),
              static_cast<std::streamsize>(sizeof(int32_t) * indices.size()));
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(sizeof(float) * values.size()));
}

void
write_dense_file(const std::string& path,
                 uint32_t rows,
                 uint32_t dim,
                 const std::vector<float>& values) {
    std::ofstream out(path, std::ios::binary | std::ios::out | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(sizeof(float) * values.size()));
}

void
append_bytes(const std::string& path, const std::string& trailing) {
    std::ofstream out(path, std::ios::binary | std::ios::out | std::ios::app);
    out.write(trailing.data(), static_cast<std::streamsize>(trailing.size()));
}

}  // namespace

TEST_CASE("AnalyzeOptions Parse", "[AnalyzeOptions]") {
    SECTION("Empty string") {
        vsag::AnalyzeOptions options;
        REQUIRE_NOTHROW(options = vsag::AnalyzeOptions::Parse(""));
        REQUIRE(options.base_path.empty());
        REQUIRE(options.groundtruth_path.empty());
        REQUIRE(options.save_groundtruth_path.empty());
        REQUIRE_FALSE(options.HasAnyPath());
    }

    SECTION("Empty object") {
        auto options = vsag::AnalyzeOptions::Parse("{}");
        REQUIRE_FALSE(options.HasAnyPath());
    }

    SECTION("Base path only") {
        auto options = vsag::AnalyzeOptions::Parse(R"({"analyze":{"base_path":"/a"}})");
        REQUIRE(options.base_path == "/a");
        REQUIRE(options.groundtruth_path.empty());
        REQUIRE(options.save_groundtruth_path.empty());
        REQUIRE(options.HasAnyPath());
    }

    SECTION("Extra parameters mixed in") {
        auto options = vsag::AnalyzeOptions::Parse(
            R"({"hgraph":{"ef_search":64},"analyze":{"groundtruth_path":"/gt",)"
            R"("save_groundtruth_path":"/out.gt"}})");
        REQUIRE(options.base_path.empty());
        REQUIRE(options.groundtruth_path == "/gt");
        REQUIRE(options.save_groundtruth_path == "/out.gt");
    }

    SECTION("Invalid json") {
        vsag::AnalyzeOptions options;
        REQUIRE_NOTHROW(options = vsag::AnalyzeOptions::Parse("{"));
        REQUIRE_FALSE(options.HasAnyPath());
    }

    SECTION("Non-object analyze value") {
        auto options = vsag::AnalyzeOptions::Parse(R"({"analyze":"/a"})");
        REQUIRE_FALSE(options.HasAnyPath());
    }

    SECTION("Non-string path value") {
        // A requested option with the wrong type is a caller error (HEAD threw through GetString).
        REQUIRE_THROWS_AS(vsag::AnalyzeOptions::Parse(R"({"analyze":{"base_path":42}})"),
                          vsag::VsagException);
        REQUIRE_THROWS_AS(vsag::AnalyzeOptions::Parse(R"({"analyze":{"groundtruth_path":["x"]}})"),
                          vsag::VsagException);
        REQUIRE_THROWS_AS(
            vsag::AnalyzeOptions::Parse(R"({"analyze":{"save_groundtruth_path":null}})"),
            vsag::VsagException);
        try {
            vsag::AnalyzeOptions::Parse(R"({"analyze":{"base_path":42}})");
            FAIL("expected VsagException");
        } catch (const vsag::VsagException& exception) {
            REQUIRE(exception.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE(std::string(exception.what()).find("analyze.base_path") != std::string::npos);
        }
    }
}

TEST_CASE("AnalyzeOptions Parse missed recall", "[AnalyzeOptions]") {
    SECTION("Absent by default") {
        const auto options = vsag::AnalyzeOptions::Parse(R"({"hgraph":{"ef_search":64}})");
        REQUIRE_FALSE(options.missed_recall.enable);
        REQUIRE(options.missed_recall.max_queries == 100);
        REQUIRE(options.missed_recall.max_details == 20);
        REQUIRE_FALSE(options.HasMissedRecall());
    }

    SECTION("Enable only keeps the defaults") {
        const auto options = vsag::AnalyzeOptions::Parse(R"({"analyze":{"missed_recall":{}}})");
        REQUIRE_FALSE(options.missed_recall.enable);
        const auto enabled =
            vsag::AnalyzeOptions::Parse(R"({"analyze":{"missed_recall":{"enable":true}}})");
        REQUIRE(enabled.missed_recall.enable);
        REQUIRE(enabled.missed_recall.max_queries == 100);
        REQUIRE(enabled.missed_recall.max_details == 20);
        REQUIRE(enabled.HasMissedRecall());
        REQUIRE_FALSE(enabled.HasAnyPath());
    }

    SECTION("Every field is parsed") {
        const auto options = vsag::AnalyzeOptions::Parse(
            R"({"analyze":{"missed_recall":{"enable":true,"max_queries":7,"max_details":0}}})");
        REQUIRE(options.missed_recall.enable);
        REQUIRE(options.missed_recall.max_queries == 7);
        REQUIRE(options.missed_recall.max_details == 0);
    }

    SECTION("Unknown fields are ignored") {
        const auto options = vsag::AnalyzeOptions::Parse(
            R"({"analyze":{"missed_recall":{"enable":true,"future":1}}})");
        REQUIRE(options.missed_recall.enable);
    }

    SECTION("Paths and missed recall coexist") {
        const auto options = vsag::AnalyzeOptions::Parse(
            R"({"analyze":{"groundtruth_path":"/gt","missed_recall":{"enable":true}}})");
        REQUIRE(options.groundtruth_path == "/gt");
        REQUIRE(options.HasMissedRecall());
    }

    SECTION("Non-object value is rejected") {
        const auto check = [](const std::string& params, const std::string& field) {
            try {
                vsag::AnalyzeOptions::Parse(params);
                FAIL("expected VsagException");
            } catch (const vsag::VsagException& exception) {
                REQUIRE(exception.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
                INFO("message: " << exception.what());
                REQUIRE(std::string(exception.what()).find(field) != std::string::npos);
            }
        };
        check(R"({"analyze":{"missed_recall":true}})", "analyze.missed_recall");
        check(R"({"analyze":{"missed_recall":"on"}})", "analyze.missed_recall");
        check(R"({"analyze":{"missed_recall":{"enable":1}}})", "analyze.missed_recall.enable");
        check(R"({"analyze":{"missed_recall":{"enable":"true"}}})", "analyze.missed_recall.enable");
        check(R"({"analyze":{"missed_recall":{"max_queries":0}}})",
              "analyze.missed_recall.max_queries");
        check(R"({"analyze":{"missed_recall":{"max_queries":-1}}})",
              "analyze.missed_recall.max_queries");
        check(R"({"analyze":{"missed_recall":{"max_queries":1.5}}})",
              "analyze.missed_recall.max_queries");
        check(R"({"analyze":{"missed_recall":{"max_queries":"3"}}})",
              "analyze.missed_recall.max_queries");
        check(R"({"analyze":{"missed_recall":{"max_details":-1}}})",
              "analyze.missed_recall.max_details");
        check(R"({"analyze":{"missed_recall":{"max_details":0.5}}})",
              "analyze.missed_recall.max_details");
        check(R"({"analyze":{"missed_recall":{"max_details":"2"}}})",
              "analyze.missed_recall.max_details");
    }
}

TEST_CASE("AnalyzeOptions HasAnyPath", "[AnalyzeOptions]") {
    SECTION("Empty options") {
        vsag::AnalyzeOptions options;
        REQUIRE_FALSE(options.HasAnyPath());
    }

    SECTION("Any single path is enough") {
        vsag::AnalyzeOptions options;
        options.groundtruth_path = "/only.gt";
        REQUIRE(options.HasAnyPath());
    }

    SECTION("Whitespace-only paths count as set") {
        vsag::AnalyzeOptions options;
        options.base_path = " ";
        REQUIRE(options.HasAnyPath());
    }
}

TEST_CASE("ReportUnsupportedAnalyzeOptions", "[AnalyzeOptions]") {
    SECTION("Requested and unsupported") {
        vsag::AnalyzeOptions options;
        options.base_path = "/a";
        vsag::JsonType stats;
        vsag::ReportUnsupportedAnalyzeOptions(
            stats, options, vsag::AnalyzeOptionSupport{false, true, true, "no base path support"});
        REQUIRE(stats["_analysis"]["skipped"]["base_path"].GetString() == "no base path support");
        REQUIRE_FALSE(stats["_analysis"]["skipped"].Contains("groundtruth_path"));
    }

    SECTION("Supported writes nothing") {
        vsag::AnalyzeOptions options;
        options.base_path = "/a";
        options.groundtruth_path = "/b.gt";
        vsag::JsonType stats;
        vsag::ReportUnsupportedAnalyzeOptions(
            stats, options, vsag::AnalyzeOptionSupport{true, true, true, "unused"});
        REQUIRE(stats.GetInnerJson()->empty());
    }

    SECTION("Nothing requested writes nothing") {
        vsag::AnalyzeOptions options;
        vsag::JsonType stats;
        vsag::ReportUnsupportedAnalyzeOptions(
            stats, options, vsag::AnalyzeOptionSupport{false, false, false, "unused"});
        REQUIRE(stats.GetInnerJson()->empty());
    }

    SECTION("Missed recall uses the contract reason") {
        vsag::AnalyzeOptions options;
        options.missed_recall.enable = true;
        vsag::JsonType stats;
        vsag::ReportUnsupportedAnalyzeOptions(
            stats, options, vsag::AnalyzeOptionSupport{true, true, true, ""});
        REQUIRE(stats["_analysis"]["skipped"]["missed_recall"].GetString() ==
                vsag::MISSED_RECALL_UNSUPPORTED_REASON);
        REQUIRE_FALSE(stats["_analysis"]["skipped"].Contains("base_path"));
    }

    SECTION("Missed recall support and disablement write nothing") {
        vsag::AnalyzeOptions options;
        options.missed_recall.enable = true;
        vsag::JsonType supported;
        auto support = vsag::AnalyzeOptionSupport{true, true, true, ""};
        support.missed_recall = true;
        vsag::ReportUnsupportedAnalyzeOptions(supported, options, support);
        REQUIRE(supported.GetInnerJson()->empty());

        options.missed_recall.enable = false;
        vsag::JsonType disabled;
        vsag::ReportUnsupportedAnalyzeOptions(
            disabled, options, vsag::AnalyzeOptionSupport{true, true, true, ""});
        REQUIRE(disabled.GetInnerJson()->empty());
    }

    SECTION("Missed recall reason can be overridden") {
        vsag::AnalyzeOptions options;
        options.missed_recall.enable = true;
        auto support = vsag::AnalyzeOptionSupport{true, true, true, "generic reason"};
        support.missed_recall_reason = "index specific reason";
        vsag::JsonType stats;
        vsag::ReportUnsupportedAnalyzeOptions(stats, options, support);
        REQUIRE(stats["_analysis"]["skipped"]["missed_recall"].GetString() ==
                "index specific reason");
    }

    SECTION("Mixed options with per-option reason override") {
        vsag::AnalyzeOptions options;
        options.base_path = "/a";
        options.save_groundtruth_path = "/c.gt";
        vsag::AnalyzeOptionSupport support{false, false, false, "generic reason"};
        support.base_path_reason = "base path specific";
        vsag::JsonType stats;
        vsag::ReportUnsupportedAnalyzeOptions(stats, options, support);
        REQUIRE(stats["_analysis"]["skipped"]["base_path"].GetString() == "base path specific");
        REQUIRE(stats["_analysis"]["skipped"]["save_groundtruth_path"].GetString() ==
                "generic reason");
        REQUIRE_FALSE(stats["_analysis"]["skipped"].Contains("groundtruth_path"));
    }
}

TEST_CASE("Analyze io ground truth round trip", "[AnalyzeOptions]") {
    TempFile file("groundtruth");

    SECTION("Save then load") {
        constexpr int64_t rows = 2;
        constexpr int64_t dim = 2;
        std::vector<int64_t> ids{1, 7, 3, 5};
        std::vector<float> distances{0.1F, 0.2F, 0.3F, 0.4F};
        auto groundtruth = vsag::Dataset::Make()
                               ->NumElements(rows)
                               ->Dim(dim)
                               ->Ids(ids.data())
                               ->Distances(distances.data())
                               ->Owner(false);
        auto saved = vsag::SaveGroundTruth(file.Path(), groundtruth);
        REQUIRE(saved.has_value());

        auto loaded = vsag::LoadGroundTruth(file.Path());
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == rows);
        REQUIRE(loaded.value()->GetDim() == dim);
        for (size_t i = 0; i < ids.size(); ++i) {
            REQUIRE(loaded.value()->GetIds()[i] == ids[i]);
            REQUIRE(loaded.value()->GetDistances()[i] == distances[i]);
        }
    }

    SECTION("Missing file") {
        auto loaded = vsag::LoadGroundTruth(file.Path() + "_missing");
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::MISSING_FILE);
    }

    SECTION("Truncated header") {
        {
            std::ofstream out(file.Path(), std::ios::binary | std::ios::out | std::ios::trunc);
        }
        auto loaded = vsag::LoadGroundTruth(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::READ_ERROR);
    }

    SECTION("Oversized header is rejected before allocating") {
        const uint32_t rows = 1000000;
        const uint32_t dim = 1000;
        {
            std::ofstream out(file.Path(), std::ios::binary | std::ios::out | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        }
        auto loaded = vsag::LoadGroundTruth(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);

        const uint32_t huge = std::numeric_limits<uint32_t>::max();
        {
            std::ofstream out(file.Path(), std::ios::binary | std::ios::out | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&huge), sizeof(huge));
            out.write(reinterpret_cast<const char*>(&huge), sizeof(huge));
        }
        loaded = vsag::LoadGroundTruth(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Trailing bytes after the payload are accepted") {
        std::vector<int64_t> ids{1, 7};
        std::vector<float> distances{0.1F, 0.2F};
        auto groundtruth = vsag::Dataset::Make()
                               ->NumElements(1)
                               ->Dim(2)
                               ->Ids(ids.data())
                               ->Distances(distances.data())
                               ->Owner(false);
        REQUIRE(vsag::SaveGroundTruth(file.Path(), groundtruth).has_value());
        append_bytes(file.Path(), std::string("\x00\x01\x02", 3));
        auto loaded = vsag::LoadGroundTruth(file.Path());
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == 1);
        REQUIRE(loaded.value()->GetDim() == 2);
        REQUIRE(loaded.value()->GetIds()[1] == 7);
    }

    SECTION("Null ids and distances") {
        auto groundtruth = vsag::Dataset::Make()->NumElements(2)->Dim(2)->Owner(false);
        auto saved = vsag::SaveGroundTruth(file.Path(), groundtruth);
        REQUIRE_FALSE(saved.has_value());
        REQUIRE(saved.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Ids outside int32 range") {
        std::vector<int64_t> ids{0, int64_t{1} << 40, 0, 0};
        std::vector<float> distances{0.1F, 0.2F, 0.3F, 0.4F};
        auto groundtruth = vsag::Dataset::Make()
                               ->NumElements(2)
                               ->Dim(2)
                               ->Ids(ids.data())
                               ->Distances(distances.data())
                               ->Owner(false);
        auto saved = vsag::SaveGroundTruth(file.Path(), groundtruth);
        REQUIRE_FALSE(saved.has_value());
        REQUIRE(saved.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(saved.error().message.find(file.Path()) != std::string::npos);
    }
}

TEST_CASE("LoadDenseFloat32Dataset", "[AnalyzeOptions]") {
    TempFile file("dense");

    SECTION("Hand written file") {
        const uint32_t rows = 2;
        const uint32_t dim = 3;
        const std::vector<float> values{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
        {
            std::ofstream out(file.Path(), std::ios::binary | std::ios::out | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
            out.write(reinterpret_cast<const char*>(values.data()),
                      static_cast<std::streamsize>(sizeof(float) * values.size()));
        }
        auto loaded = vsag::LoadDenseFloat32Dataset(file.Path());
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == rows);
        REQUIRE(loaded.value()->GetDim() == dim);
        for (size_t i = 0; i < values.size(); ++i) {
            REQUIRE(loaded.value()->GetFloat32Vectors()[i] == values[i]);
        }
    }

    SECTION("Truncated payload") {
        const uint32_t rows = 2;
        const uint32_t dim = 3;
        {
            std::ofstream out(file.Path(), std::ios::binary | std::ios::out | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        }
        auto loaded = vsag::LoadDenseFloat32Dataset(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Oversized header is rejected before allocating") {
        write_dense_file(file.Path(), 1000000, 1000, {});
        auto loaded = vsag::LoadDenseFloat32Dataset(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Header that overflows the byte-count arithmetic is rejected") {
        const uint32_t rows = std::numeric_limits<uint32_t>::max();
        const uint32_t dim = std::numeric_limits<uint32_t>::max();
        {
            std::ofstream out(file.Path(), std::ios::binary | std::ios::out | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        }
        auto loaded = vsag::LoadDenseFloat32Dataset(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Trailing bytes after the payload are accepted") {
        const std::vector<float> values{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
        write_dense_file(file.Path(), 2, 3, values);
        append_bytes(file.Path(), "\x01\x02\x03\x04");
        auto loaded = vsag::LoadDenseFloat32Dataset(file.Path());
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == 2);
        REQUIRE(loaded.value()->GetDim() == 3);
        REQUIRE(loaded.value()->GetFloat32Vectors()[5] == 6.0F);
    }
}

TEST_CASE("LoadSparseCsrDataset", "[AnalyzeOptions]") {
    TempFile file("sparse");

    SECTION("Hand written file") {
        const int64_t rows = 2;
        const int64_t cols = 8;
        const int64_t nnz = 3;
        const std::vector<int64_t> indptr{0, 2, 3};
        const std::vector<int32_t> indices{0, 3, 7};
        const std::vector<float> values{0.5F, 1.5F, 2.5F};
        write_sparse_csr_file(file.Path(), rows, cols, nnz, indptr, indices, values);

        auto loaded = vsag::LoadSparseCsrDataset(file.Path());
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == rows);
        REQUIRE(loaded.value()->GetDim() == cols);
        const auto* vectors = loaded.value()->GetSparseVectors();
        REQUIRE(vectors != nullptr);
        REQUIRE(vectors[0].len_ == 2);
        REQUIRE(vectors[0].ids_[0] == 0);
        REQUIRE(vectors[0].ids_[1] == 3);
        REQUIRE(vectors[0].vals_[0] == 0.5F);
        REQUIRE(vectors[0].vals_[1] == 1.5F);
        REQUIRE(vectors[1].len_ == 1);
        REQUIRE(vectors[1].ids_[0] == 7);
        REQUIRE(vectors[1].vals_[0] == 2.5F);
    }

    SECTION("Missing file") {
        auto loaded = vsag::LoadSparseCsrDataset(file.Path() + "_missing");
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::MISSING_FILE);
    }

    SECTION("Negative header") {
        write_sparse_csr_file(file.Path(), -1, 8, 0, {0}, {}, {});
        auto loaded = vsag::LoadSparseCsrDataset(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Truncated arrays") {
        {
            std::ofstream out(file.Path(), std::ios::binary | std::ios::out | std::ios::trunc);
            const int64_t header[3] = {2, 8, 3};
            out.write(reinterpret_cast<const char*>(header), sizeof(header));
        }
        auto loaded = vsag::LoadSparseCsrDataset(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Oversized header is rejected before allocating") {
        write_sparse_csr_file(file.Path(),
                              std::numeric_limits<int64_t>::max(),
                              8,
                              std::numeric_limits<int64_t>::max(),
                              {},
                              {},
                              {});
        auto loaded = vsag::LoadSparseCsrDataset(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Trailing bytes after the arrays are accepted") {
        write_sparse_csr_file(file.Path(), 2, 8, 3, {0, 2, 3}, {0, 3, 7}, {0.5F, 1.5F, 2.5F});
        append_bytes(file.Path(), "\xAA\xBB\xCC");
        auto loaded = vsag::LoadSparseCsrDataset(file.Path());
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == 2);
        const auto* vectors = loaded.value()->GetSparseVectors();
        REQUIRE(vectors != nullptr);
        REQUIRE(vectors[1].len_ == 1);
        REQUIRE(vectors[1].ids_[0] == 7);
    }

    SECTION("Invalid indptr bounds") {
        write_sparse_csr_file(file.Path(), 2, 8, 2, {1, 1, 2}, {0, 1}, {1.0F, 1.0F});
        auto loaded = vsag::LoadSparseCsrDataset(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Non-monotonic indptr") {
        write_sparse_csr_file(file.Path(), 2, 8, 2, {0, 3, 2}, {0, 1}, {1.0F, 1.0F});
        auto loaded = vsag::LoadSparseCsrDataset(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Out-of-range column index") {
        write_sparse_csr_file(file.Path(), 2, 8, 2, {0, 1, 2}, {0, 8}, {1.0F, 1.0F});
        auto loaded = vsag::LoadSparseCsrDataset(file.Path());
        REQUIRE_FALSE(loaded.has_value());
        REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("Pyramid analyzer reports unsupported analyze options", "[AnalyzeOptions]") {
    const std::string params = R"({
        "dtype":"float32","metric_type":"l2","dim":4,
        "index_param":{
            "max_degree":16,"alpha":1.2,"graph_iter_turn":15,"neighbor_sample_rate":0.2,
            "no_build_levels":[],"graph_type":"nsw","base_quantization_type":"fp32",
            "use_reorder":false,"index_min_size":1,"build_thread_count":1
        }
    })";
    auto created = vsag::Factory::CreateIndex("pyramid", params);
    REQUIRE(created.has_value());
    auto index = created.value();

    constexpr int64_t count = 8;
    constexpr int64_t dim = 4;
    std::vector<float> vectors(static_cast<size_t>(count * dim));
    std::vector<int64_t> ids(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        ids[static_cast<size_t>(i)] = i;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[static_cast<size_t>(i * dim + d)] = static_cast<float>((i + d) % 7) * 0.25F;
        }
    }
    std::vector<std::string> paths(static_cast<size_t>(count), "leaf");
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Paths(paths.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const std::string query_path = "leaf";
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Paths(&query_path)
                     ->Owner(false);

    SECTION("Requested option is reported as skipped") {
        vsag::SearchRequest request;
        request.query_ = query;
        request.topk_ = 2;
        request.params_str_ = R"({"pyramid":{"ef_search":16},)"
                              R"("analyze":{"save_groundtruth_path":"/tmp/never_written.gt"}})";
        auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
        REQUIRE(stats["_analysis"]["skipped"].Contains("save_groundtruth_path"));
        REQUIRE(stats["_analysis"]["skipped"]["save_groundtruth_path"].GetString() ==
                "pyramid analysis does not use save_groundtruth_path");
        REQUIRE(stats["_analysis"]["analysis_type"].GetString() == "search");
        REQUIRE(stats["_analysis"]["status"].GetString() == "partial");
        REQUIRE(stats["recall_query"].IsNumber());
    }

    SECTION("No analyze options keeps the analysis metadata clean") {
        vsag::SearchRequest request;
        request.query_ = query;
        request.topk_ = 2;
        request.params_str_ = R"({"pyramid":{"ef_search":16}})";
        auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
        REQUIRE(stats["_analysis"].Contains("analysis_type"));
        REQUIRE_FALSE(stats["_analysis"].Contains("skipped"));
    }
}
