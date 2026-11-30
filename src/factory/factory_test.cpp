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

#include "vsag/factory.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

#include "impl/logger/logger.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/stream_writer.h"
#include "storage/tlv_section.h"
#include "typing.h"
#include "unittest.h"
#include "vsag/constants.h"
#include "vsag/errors.h"
#include "vsag/index.h"
#include "vsag/load_parameters.h"

TEST_CASE("Factory reports removed indexes as unsupported", "[ut][factory]") {
    for (const auto* name : {"hnsw", "fresh_hnsw", "diskann"}) {
        auto index =
            vsag::Factory::CreateIndex(name, R"({"dtype":"float32","metric_type":"l2","dim":4})");
        INFO(name);
        REQUIRE_FALSE(index.has_value());
        REQUIRE(index.error().type == vsag::ErrorType::UNSUPPORTED_INDEX);
    }
}

TEST_CASE("Factory creates SINDI V2", "[ut][factory]") {
    auto parameters = vsag::JsonType::Parse(R"(
        {
            "dtype": "sparse",
            "metric_type": "ip",
            "dim": 256,
            "index_param": {
                "term_id_limit": 1000,
                "window_size": 10000,
                "doc_prune_ratio": 0.0,
                "use_quantization": false,
                "use_reorder": false,
                "term_io": {
                    "type": "memory_io"
                }
            }
        }
        )");

    auto index = vsag::Factory::CreateIndex("sindi_v2", parameters.Dump());
    REQUIRE(index.has_value());
    REQUIRE(index.value()->GetIndexType() == vsag::IndexType::SINDI_V2);
    REQUIRE(index.value()->CheckFeature(vsag::IndexFeature::SUPPORT_GET_STATS));
    REQUIRE(index.value()->CheckFeature(vsag::IndexFeature::SUPPORT_ANALYZE_INDEX_BY_SEARCH));
    const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
    REQUIRE(stats["_analysis"]["schema_version"].GetInt() == 1);
    REQUIRE(stats["_analysis"]["index_type"].GetString() == "sindi_v2");
    REQUIRE(stats["_analysis"]["analysis_type"].GetString() == "stats");
    REQUIRE(stats["_analysis"]["status"].GetString() == "partial");
    REQUIRE(stats["_analysis"]["skipped"]["structure"].GetString() == "index is empty");
    REQUIRE_FALSE(index.value()->GetStats().empty());
}

TEST_CASE("Factory indexes expose baseline analysis metadata", "[ut][factory]") {
    auto index = vsag::Factory::CreateIndex("brute_force",
                                            R"({"dtype":"float32","metric_type":"l2","dim":4})");
    REQUIRE(index.has_value());
    REQUIRE(index.value()->CheckFeature(vsag::IndexFeature::SUPPORT_GET_STATS));
    REQUIRE(index.value()->CheckFeature(vsag::IndexFeature::SUPPORT_ANALYZE_INDEX_BY_SEARCH));

    const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
    REQUIRE(stats["_analysis"]["index_type"].GetString() == "brute_force");
    REQUIRE(stats["_analysis"]["status"].GetString() == "complete");
    REQUIRE(stats["live_count"].GetInt() == 0);

    float query_data[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(4)->Float32Vectors(query_data)->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    query->NumElements(0);
    REQUIRE_THROWS(index.value()->AnalyzeIndexBySearch(request));
    query->NumElements(1);
    const auto analysis = vsag::JsonType::Parse(index.value()->AnalyzeIndexBySearch(request));
    REQUIRE(analysis["_analysis"]["analysis_type"].GetString() == "search");
    REQUIRE(analysis["_analysis"]["status"].GetString() == "not_applicable");
}

TEST_CASE("Create Local File Reader", "[ut][factory]") {
    vsag::logger::set_level(vsag::logger::level::debug);

    const std::string filename = "/tmp/test_local_file_reader.bin";
    {
        std::ofstream file(filename, std::ios::binary);
        const std::string content = "HelloWorldTestData";
        file.write(content.c_str(), content.size());
        file.close();
    }

    SECTION("Sync read without offset") {
        auto reader = vsag::Factory::CreateLocalFileReader(filename, 0, 18);
        char buffer[6] = {0};

        reader->Read(0, 5, buffer);
        REQUIRE(std::string(buffer) == "Hello");

        reader->Read(5, 5, buffer);
        REQUIRE(std::string(buffer) == "World");
    }

    SECTION("Sync read with base offset") {
        auto reader = vsag::Factory::CreateLocalFileReader(filename, 5, 5);
        char buffer[6] = {0};

        reader->Read(0, 5, buffer);
        REQUIRE(std::string(buffer) == "World");
    }

    SECTION("Async read without explicit pool") {
        auto reader = vsag::Factory::CreateLocalFileReader(filename, 10, 4);
        char buffer[5] = {0};
        std::promise<void> completion_promise;
        auto completion_future = completion_promise.get_future();
        bool callback_called = false;

        reader->AsyncRead(0, 4, buffer, [&](vsag::IOErrorCode code, const std::string& msg) {
            REQUIRE(code == vsag::IOErrorCode::IO_SUCCESS);
            REQUIRE(msg == "success");
            callback_called = true;
            completion_promise.set_value();
        });

        auto status = completion_future.wait_for(std::chrono::seconds(1));
        REQUIRE(status == std::future_status::ready);

        REQUIRE(callback_called);
        REQUIRE(std::string(buffer) == "Test");
    }

    SECTION("Check size calculation") {
        auto reader1 = vsag::Factory::CreateLocalFileReader(filename, 0, 18);
        REQUIRE(reader1->Size() == 18);

        auto reader2 = vsag::Factory::CreateLocalFileReader(filename, 5, 5);
        REQUIRE(reader2->Size() == 5);
    }
    std::remove(filename.c_str());
}

namespace {

class NonSeekableStreamBuf : public std::streambuf {
public:
    explicit NonSeekableStreamBuf(std::string data) : data_(std::move(data)) {
        char* begin = data_.data();
        this->setg(begin, begin, begin + static_cast<std::ptrdiff_t>(data_.size()));
    }

protected:
    pos_type
    seekoff(off_type /*off*/,
            std::ios_base::seekdir /*way*/,
            std::ios_base::openmode /*which*/) override {
        return pos_type(-1);
    }

    pos_type
    seekpos(pos_type /*sp*/, std::ios_base::openmode /*which*/) override {
        return pos_type(-1);
    }

private:
    std::string data_;
};

std::string
make_streaming_stream(const vsag::MetadataPtr& metadata,
                      const std::function<void(vsag::StreamWriter&)>& write_body) {
    std::ostringstream oss(std::ios::binary);
    vsag::IOStreamWriter writer(oss);
    vsag::StreamHeader::Write(writer, metadata);
    write_body(writer);
    return oss.str();
}

vsag::DatasetPtr
make_tiny_float_dataset(uint64_t count, uint64_t dim) {
    auto* ids = new int64_t[count];
    auto* vectors = new float[count * dim];
    for (uint64_t i = 0; i < count; ++i) {
        ids[i] = static_cast<int64_t>(i + 1);
        for (uint64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>(i + 1) * 0.25F + static_cast<float>(d) * 0.1F;
        }
    }
    auto ds = vsag::Dataset::Make();
    ds->NumElements(static_cast<int64_t>(count))
        ->Dim(static_cast<int64_t>(dim))
        ->Ids(ids)
        ->Float32Vectors(vectors)
        ->Owner(true);
    return ds;
}

}  // namespace

TEST_CASE("ReadFuncReader validates arguments and supports sync/async reads",
          "[ut][factory][reader]") {
    SECTION("Empty read_func throws") {
        REQUIRE_THROWS_AS(vsag::Factory::CreateReadFuncReader(vsag::ReadFunc{}, 16),
                          std::runtime_error);
        REQUIRE_THROWS_AS(vsag::Factory::CreateReadFuncReader(vsag::ReadFunc{}, 4, 16),
                          std::runtime_error);
    }

    const std::string backing = "0123456789abcdef";
    auto read_cb = [&](uint64_t offset, uint64_t len, void* dest) {
        std::memcpy(dest, backing.data() + offset, len);
    };

    SECTION("2-arg CreateReadFuncReader sync read and bounds/null checks") {
        auto reader = vsag::Factory::CreateReadFuncReader(read_cb, backing.size());
        REQUIRE(reader->Size() == backing.size());
        char buf[8] = {0};
        reader->Read(2, 4, buf);
        REQUIRE(std::string(buf, 4) == "2345");

        REQUIRE_THROWS_AS(reader->Read(backing.size() + 1, 1, buf), std::runtime_error);
        REQUIRE_THROWS_AS(reader->Read(backing.size() - 2, 4, buf), std::runtime_error);
        REQUIRE_THROWS_AS(reader->Read(0, 4, nullptr), std::invalid_argument);
    }

    SECTION("3-arg CreateReadFuncReader applies base offset and AsyncRead handles success/error") {
        auto reader = vsag::Factory::CreateReadFuncReader(read_cb, 4, 8);
        REQUIRE(reader->Size() == 8);

        char buf[8] = {0};
        vsag::IOErrorCode got_code = vsag::IOErrorCode::IO_ERROR;
        std::string got_msg;
        reader->AsyncRead(2, 4, buf, [&](vsag::IOErrorCode code, const std::string& msg) {
            got_code = code;
            got_msg = msg;
        });
        REQUIRE(got_code == vsag::IOErrorCode::IO_SUCCESS);
        REQUIRE(got_msg == "success");
        REQUIRE(std::string(buf, 4) == "6789");

        reader->AsyncRead(6, 4, buf, [&](vsag::IOErrorCode code, const std::string& msg) {
            got_code = code;
            got_msg = msg;
        });
        REQUIRE(got_code == vsag::IOErrorCode::IO_ERROR);
        REQUIRE_FALSE(got_msg.empty());

        auto throwing_reader = vsag::Factory::CreateReadFuncReader(
            [](uint64_t, uint64_t, void*) { throw std::runtime_error("boom"); }, 8);
        throwing_reader->AsyncRead(0, 4, buf, [&](vsag::IOErrorCode code, const std::string& msg) {
            got_code = code;
            got_msg = msg;
        });
        REQUIRE(got_code == vsag::IOErrorCode::IO_ERROR);
        REQUIRE(got_msg == "boom");
    }
}

TEST_CASE("CallbackStorage validates read/write/resize and handles non-std exceptions",
          "[ut][factory][user_defined_io]") {
    std::vector<uint8_t> storage(8, 0);
    auto read_fn = [&](uint64_t offset, uint64_t len, void* dest) {
        std::memcpy(dest, storage.data() + offset, len);
    };
    auto write_fn = [&](uint64_t offset, uint64_t len, const void* src) {
        if (offset + len > storage.size()) {
            storage.resize(offset + len);
        }
        std::memcpy(storage.data() + offset, src, len);
    };
    auto resize_fn = [&](uint64_t new_size) { storage.resize(new_size); };

    SECTION("Empty callbacks throw invalid_argument") {
        REQUIRE_THROWS_AS(vsag::Factory::CreateUserDefinedIO({}, write_fn, resize_fn, 0),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(vsag::Factory::CreateUserDefinedIO(read_fn, {}, resize_fn, 0),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(vsag::Factory::CreateUserDefinedIO(read_fn, write_fn, {}, 0),
                          std::invalid_argument);
    }

    SECTION("Write validation, overflow, and zero-length write semantics") {
        auto pair = vsag::Factory::CreateUserDefinedIO(read_fn, write_fn, resize_fn, 8);
        REQUIRE(pair.reader->Size() == 8);

        REQUIRE_THROWS_AS(pair.writer->Write(0, 4, nullptr), std::invalid_argument);
        REQUIRE_THROWS_AS(pair.writer->Write(std::numeric_limits<uint64_t>::max(), 1, "a"),
                          std::runtime_error);

        // Zero-length write within current extent does not shrink or change logical size.
        pair.writer->Write(2, 0, nullptr);
        REQUIRE(pair.reader->Size() == 8);

        // Zero-length write beyond current extent extends logical size via resize_func.
        pair.writer->Write(16, 0, nullptr);
        REQUIRE(pair.reader->Size() == 16);
        REQUIRE(storage.size() == 16);

        const char payload[4] = {'v', 's', 'a', 'g'};
        pair.writer->Write(4, 4, payload);
        char out[4] = {0};
        pair.reader->Read(4, 4, out);
        REQUIRE(std::string(out, 4) == "vsag");
        pair.reader->Read(0, 0, nullptr);

        REQUIRE_THROWS_AS(pair.reader->Read(20, 1, out), std::runtime_error);
        REQUIRE_THROWS_AS(pair.reader->Read(0, 4, nullptr), std::invalid_argument);

        pair.writer->Resize(4);
        REQUIRE(pair.reader->Size() == 4);
    }

    SECTION("AsyncRead catches std::exception and non-std::exception") {
        bool throw_int = false;
        auto flaky_read = [&](uint64_t, uint64_t, void*) {
            if (throw_int) {
                throw 42;
            }
            throw std::runtime_error("read_err");
        };
        auto pair = vsag::Factory::CreateUserDefinedIO(flaky_read, write_fn, resize_fn, 8);
        char buf[4] = {0};

        REQUIRE_THROWS_AS(pair.reader->AsyncRead(0, 4, buf, {}), std::invalid_argument);

        vsag::IOErrorCode got_code = vsag::IOErrorCode::IO_SUCCESS;
        std::string got_msg;
        pair.reader->AsyncRead(0, 4, buf, [&](vsag::IOErrorCode code, const std::string& msg) {
            got_code = code;
            got_msg = msg;
        });
        REQUIRE(got_code == vsag::IOErrorCode::IO_ERROR);
        REQUIRE(got_msg == "read_err");

        throw_int = true;
        pair.reader->AsyncRead(0, 4, buf, [&](vsag::IOErrorCode code, const std::string& msg) {
            got_code = code;
            got_msg = msg;
        });
        REQUIRE(got_code == vsag::IOErrorCode::IO_ERROR);
        REQUIRE(got_msg == "user defined IO read failed");
    }
}

TEST_CASE("LocalFileReader error paths for missing file, short read, and async failure",
          "[ut][factory][local_file_reader]") {
    fixtures::TempDir dir("factory_local_file_reader");

    SECTION("Missing file throws on sync Read and reports IO_ERROR on AsyncRead") {
        auto missing_reader =
            vsag::Factory::CreateLocalFileReader(dir.path + "/definitely_missing.bin", 0, 16);
        auto buf = std::make_shared<std::array<char, 8>>();
        buf->fill(0);
        REQUIRE_THROWS_AS(missing_reader->Read(0, 4, buf->data()), std::runtime_error);

        auto promise = std::make_shared<std::promise<std::pair<vsag::IOErrorCode, std::string>>>();
        auto future = promise->get_future();
        missing_reader->AsyncRead(
            0, 4, buf->data(), [promise, buf](vsag::IOErrorCode code, const std::string& msg) {
                promise->set_value({code, msg});
            });
        REQUIRE(future.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        auto [code, msg] = future.get();
        REQUIRE(code == vsag::IOErrorCode::IO_ERROR);
        REQUIRE_FALSE(msg.empty());
    }

    SECTION("Short/EOF read throws and triggers AsyncRead IO_ERROR") {
        const std::string filename = dir.GenerateRandomFile(false);
        {
            std::ofstream out(filename, std::ios::binary);
            out.write("abc", 3);
        }
        auto reader = vsag::Factory::CreateLocalFileReader(filename, 0, 16);
        auto buf = std::make_shared<std::array<char, 10>>();
        buf->fill(0);
        REQUIRE_THROWS_AS(reader->Read(0, 10, buf->data()), std::runtime_error);

        auto promise = std::make_shared<std::promise<vsag::IOErrorCode>>();
        auto future = promise->get_future();
        reader->AsyncRead(
            0, 10, buf->data(), [promise, buf](vsag::IOErrorCode code, const std::string&) {
                promise->set_value(code);
            });
        REQUIRE(future.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        REQUIRE(future.get() == vsag::IOErrorCode::IO_ERROR);
    }
}

TEST_CASE("Index::GetStreamingMetadata covers non-seekable streams and manifest validation",
          "[ut][factory][streaming_metadata]") {
    SECTION("Non-seekable stream succeeds for valid empty index") {
        auto meta = std::make_shared<vsag::Metadata>();
        meta->SetEmptyIndex(true);
        const auto bytes = make_streaming_stream(
            meta, [](vsag::StreamWriter& w) { vsag::StreamBlockHeader::WriteSectionEnd(w); });

        NonSeekableStreamBuf sbuf(bytes);
        std::istream non_seekable(&sbuf);
        REQUIRE(non_seekable.tellg() == std::istream::pos_type(-1));

        auto res = vsag::Index::GetStreamingMetadata(non_seekable);
        REQUIRE(res.has_value());
        REQUIRE(res.value().blocks.empty());
    }

    SECTION("Empty index with non-end block fails with INVALID_BINARY") {
        auto meta = std::make_shared<vsag::Metadata>();
        meta->SetEmptyIndex(true);
        const auto bytes = make_streaming_stream(meta, [](vsag::StreamWriter& w) {
            vsag::WriteStreamingBlock(
                w,
                static_cast<uint32_t>(vsag::StreamSerializationTag::LABEL_TABLE),
                true,
                [](vsag::StreamWriter& bw) { bw.Write("abcd", 4); });
            vsag::StreamBlockHeader::WriteSectionEnd(w);
        });

        std::istringstream iss(bytes, std::ios::binary);
        auto res = vsag::Index::GetStreamingMetadata(iss);
        REQUIRE_FALSE(res.has_value());
        REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
    }

    SECTION("Manifest validation errors: extra, fewer, mismatch, payload size mismatch") {
        const auto label_tag = static_cast<uint32_t>(vsag::StreamSerializationTag::LABEL_TABLE);
        const auto base_tag = static_cast<uint32_t>(vsag::StreamSerializationTag::BASE_CODES);
        const auto ver = vsag::StreamSerializationBlockCurrentVersion(label_tag);

        auto make_manifest_meta = [&](const vsag::JsonType& manifest) {
            auto meta = std::make_shared<vsag::Metadata>();
            meta->Set("block_manifest", manifest);
            return meta;
        };

        // Valid manifest with custom block name override
        {
            vsag::JsonType manifest;
            vsag::JsonType entry;
            entry["name"].SetString("custom_labels");
            entry["tag"].SetInt(static_cast<int64_t>(label_tag));
            entry["version"].SetInt(static_cast<int64_t>(ver));
            entry["critical"].SetBool(true);
            entry["payload_size"].SetUint64(4);
            manifest.AppendJson(entry);
            const auto bytes =
                make_streaming_stream(make_manifest_meta(manifest), [&](vsag::StreamWriter& w) {
                    vsag::WriteStreamingBlock(
                        w, label_tag, true, [](vsag::StreamWriter& bw) { bw.Write("1234", 4); });
                    vsag::StreamBlockHeader::WriteSectionEnd(w);
                });
            NonSeekableStreamBuf sbuf(bytes);
            std::istream non_seekable(&sbuf);
            auto res = vsag::Index::GetStreamingMetadata(non_seekable);
            REQUIRE(res.has_value());
            REQUIRE(res.value().blocks.size() == 1);
            REQUIRE(res.value().blocks[0].name == "custom_labels");
            REQUIRE(res.value().blocks[0].payload_size == 4);
        }

        // Extra block in body
        {
            vsag::JsonType manifest;
            vsag::AppendStreamingManifestBlock(manifest, label_tag, ver, true, 4);
            const auto bytes =
                make_streaming_stream(make_manifest_meta(manifest), [&](vsag::StreamWriter& w) {
                    vsag::WriteStreamingBlock(
                        w, label_tag, true, [](vsag::StreamWriter& bw) { bw.Write("1234", 4); });
                    vsag::WriteStreamingBlock(
                        w, base_tag, true, [](vsag::StreamWriter& bw) { bw.Write("5678", 4); });
                    vsag::StreamBlockHeader::WriteSectionEnd(w);
                });
            std::istringstream iss(bytes, std::ios::binary);
            auto res = vsag::Index::GetStreamingMetadata(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // Fewer blocks in body
        {
            vsag::JsonType manifest;
            vsag::AppendStreamingManifestBlock(manifest, label_tag, ver, true, 4);
            vsag::AppendStreamingManifestBlock(manifest, base_tag, ver, true, 4);
            const auto bytes =
                make_streaming_stream(make_manifest_meta(manifest), [&](vsag::StreamWriter& w) {
                    vsag::WriteStreamingBlock(
                        w, label_tag, true, [](vsag::StreamWriter& bw) { bw.Write("1234", 4); });
                    vsag::StreamBlockHeader::WriteSectionEnd(w);
                });
            std::istringstream iss(bytes, std::ios::binary);
            auto res = vsag::Index::GetStreamingMetadata(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // Tag / version / critical mismatch
        for (int mismatch = 0; mismatch < 3; ++mismatch) {
            vsag::JsonType manifest;
            vsag::AppendStreamingManifestBlock(manifest,
                                               mismatch == 0 ? base_tag : label_tag,
                                               mismatch == 1 ? ver + 1 : ver,
                                               mismatch == 2 ? false : true,
                                               4);
            const auto bytes =
                make_streaming_stream(make_manifest_meta(manifest), [&](vsag::StreamWriter& w) {
                    vsag::WriteStreamingBlock(
                        w, label_tag, true, [](vsag::StreamWriter& bw) { bw.Write("1234", 4); });
                    vsag::StreamBlockHeader::WriteSectionEnd(w);
                });
            std::istringstream iss(bytes, std::ios::binary);
            auto res = vsag::Index::GetStreamingMetadata(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // Payload size mismatch
        {
            vsag::JsonType manifest;
            vsag::AppendStreamingManifestBlock(manifest, label_tag, ver, true, 99);
            const auto bytes =
                make_streaming_stream(make_manifest_meta(manifest), [&](vsag::StreamWriter& w) {
                    vsag::WriteStreamingBlock(
                        w, label_tag, true, [](vsag::StreamWriter& bw) { bw.Write("1234", 4); });
                    vsag::StreamBlockHeader::WriteSectionEnd(w);
                });
            std::istringstream iss(bytes, std::ios::binary);
            auto res = vsag::Index::GetStreamingMetadata(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }
    }
}

TEST_CASE("Index::Load validates load parameters, metadata fields, and index-specific overrides",
          "[ut][factory][streaming_load]") {
    SECTION("Invalid or non-object LoadParameters are rejected") {
        std::istringstream empty_stream("", std::ios::binary);
        auto bad_json = vsag::Index::Load(empty_stream, vsag::LoadParameters("{invalid"));
        REQUIRE_FALSE(bad_json.has_value());
        REQUIRE(bad_json.error().type == vsag::ErrorType::INVALID_ARGUMENT);

        auto array_json = vsag::Index::Load(empty_stream, vsag::LoadParameters("[1,2,3]"));
        REQUIRE_FALSE(array_json.has_value());
        REQUIRE(array_json.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("Missing metadata fields and unsupported index_name fail cleanly") {
        auto write_end = [](vsag::StreamWriter& w) { vsag::StreamBlockHeader::WriteSectionEnd(w); };

        // Missing index_name
        {
            auto meta = std::make_shared<vsag::Metadata>();
            std::istringstream iss(make_streaming_stream(meta, write_end), std::ios::binary);
            auto res = vsag::Index::Load(iss, vsag::LoadParameters());
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // Missing basic_info
        {
            auto meta = std::make_shared<vsag::Metadata>();
            meta->Set("index_name", std::string(vsag::INDEX_BRUTE_FORCE));
            std::istringstream iss(make_streaming_stream(meta, write_end), std::ios::binary);
            auto res = vsag::Index::Load(iss, vsag::LoadParameters());
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // Missing index_param and build_param_snapshot
        {
            auto meta = std::make_shared<vsag::Metadata>();
            meta->Set("index_name", std::string(vsag::INDEX_BRUTE_FORCE));
            vsag::JsonType basic_info;
            basic_info["dim"].SetInt(4);
            meta->Set("basic_info", basic_info);
            std::istringstream iss(make_streaming_stream(meta, write_end), std::ios::binary);
            auto res = vsag::Index::Load(iss, vsag::LoadParameters());
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // Invalid build_param_snapshot JSON (array instead of object)
        {
            auto meta = std::make_shared<vsag::Metadata>();
            meta->Set("index_name", std::string(vsag::INDEX_BRUTE_FORCE));
            vsag::JsonType basic_info;
            basic_info["dim"].SetInt(4);
            meta->Set("basic_info", basic_info);
            meta->Set("build_param_snapshot", std::string("[1,2]"));
            std::istringstream iss(make_streaming_stream(meta, write_end), std::ios::binary);
            auto res = vsag::Index::Load(iss, vsag::LoadParameters());
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // Unsupported index_name via build_param_snapshot
        {
            auto meta = std::make_shared<vsag::Metadata>();
            meta->Set("index_name", std::string("not_a_real_index"));
            vsag::JsonType basic_info;
            basic_info["dim"].SetInt(4);
            basic_info["metric"].SetInt(0);
            basic_info["data_type"].SetInt(0);
            basic_info["extra_info_size"].SetInt(0);
            meta->Set("basic_info", basic_info);
            meta->Set("build_param_snapshot", std::string("{}"));
            std::istringstream iss(make_streaming_stream(meta, write_end), std::ios::binary);
            auto res = vsag::Index::Load(iss, vsag::LoadParameters());
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        }
    }

    SECTION("HGraph streaming load parameter overrides and type errors") {
        auto hgraph_res = vsag::Factory::CreateIndex("hgraph", R"({
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 4,
            "index_param": {
                "base_quantization_type": "sq8",
                "use_reorder": true,
                "precise_quantization_type": "fp32",
                "store_raw_vector": true,
                "max_degree": 8,
                "ef_construction": 16
            }
        })");
        REQUIRE(hgraph_res.has_value());
        auto ds = make_tiny_float_dataset(6, 4);
        REQUIRE(hgraph_res.value()->Build(ds).has_value());

        std::ostringstream oss(std::ios::binary);
        REQUIRE(hgraph_res.value()->SerializeStreaming(oss).has_value());
        const std::string bytes = oss.str();

        // Valid overrides
        {
            vsag::LoadParameters lp;
            lp.Set(vsag::HGRAPH_BASE_IO_TYPE, "memory_io")
                .Set(vsag::HGRAPH_BASE_FILE_PATH, "/tmp/unused_base")
                .Set(vsag::HGRAPH_PRECISE_IO_TYPE, "memory_io")
                .Set(vsag::HGRAPH_PRECISE_FILE_PATH, "/tmp/unused_precise")
                .Set(vsag::HGRAPH_BASE_DIRECT_READ, false)
                .Set(vsag::HGRAPH_PRECISE_DIRECT_READ, false)
                .Set(vsag::HGRAPH_PRECISE_ENABLE_PREFETCH_HINT, true)
                .Set(vsag::RAW_VECTOR_IO_TYPE, "memory_io")
                .Set(vsag::RAW_VECTOR_FILE_PATH, "/tmp/unused_raw");
            std::istringstream iss(bytes, std::ios::binary);
            auto loaded = vsag::Index::Load(iss, lp);
            REQUIRE(loaded.has_value());
            REQUIRE(loaded.value()->GetNumElements() == 6);
        }

        // Invalid io_type string
        {
            vsag::LoadParameters lp;
            lp.Set(vsag::HGRAPH_BASE_IO_TYPE, "bogus_io");
            std::istringstream iss(bytes, std::ios::binary);
            auto loaded = vsag::Index::Load(iss, lp);
            REQUIRE_FALSE(loaded.has_value());
            REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }

        // Type-error checks for string and bool overrides
        const std::vector<std::string> bad_params = {
            R"({"base_io_type": 123})",
            R"({"base_file_path": 123})",
            R"({"precise_io_type": 123})",
            R"({"precise_file_path": 123})",
            R"({"base_direct_read": "yes"})",
            R"({"precise_direct_read": "yes"})",
            R"({"precise_enable_prefetch_hint": 1})",
            R"({"raw_vector_io_type": false})",
            R"({"raw_vector_file_path": false})",
        };
        for (const auto& json_str : bad_params) {
            std::istringstream iss(bytes, std::ios::binary);
            auto loaded = vsag::Index::Load(iss, vsag::LoadParameters(json_str));
            INFO(json_str);
            REQUIRE_FALSE(loaded.has_value());
            REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }
    }

    SECTION("IVF streaming load parameter validation and cache option type errors") {
        auto ds = make_tiny_float_dataset(8, 4);
        auto dummy_reader =
            vsag::Factory::CreateReadFuncReader([](uint64_t, uint64_t, void*) {}, 64);

        // IVF without reorder
        {
            auto ivf_res = vsag::Factory::CreateIndex("ivf", R"({
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 4,
                "index_param": {
                    "buckets_count": 2,
                    "base_quantization_type": "sq8",
                    "use_reorder": false
                }
            })");
            REQUIRE(ivf_res.has_value());
            REQUIRE(ivf_res.value()->Build(ds).has_value());
            std::ostringstream oss(std::ios::binary);
            REQUIRE(ivf_res.value()->SerializeStreaming(oss).has_value());
            const std::string bytes = oss.str();

            vsag::LoadParameters lp;
            lp.Set(vsag::IVF_PRECISE_IO_TYPE, "reader_io")
                .SetReader("precise_reader", dummy_reader);
            std::istringstream iss(bytes, std::ios::binary);
            auto loaded = vsag::Index::Load(iss, lp);
            REQUIRE_FALSE(loaded.has_value());
            REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }

        // IVF with reorder
        {
            auto ivf_res = vsag::Factory::CreateIndex("ivf", R"({
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 4,
                "index_param": {
                    "buckets_count": 2,
                    "base_quantization_type": "sq8",
                    "use_reorder": true,
                    "precise_quantization_type": "fp32"
                }
            })");
            REQUIRE(ivf_res.has_value());
            REQUIRE(ivf_res.value()->Build(ds).has_value());
            std::ostringstream oss(std::ios::binary);
            REQUIRE(ivf_res.value()->SerializeStreaming(oss).has_value());
            const std::string bytes = oss.str();

            // precise_io_type != reader_io
            {
                vsag::LoadParameters lp;
                lp.Set(vsag::IVF_PRECISE_IO_TYPE, "memory_io");
                std::istringstream iss(bytes, std::ios::binary);
                auto loaded = vsag::Index::Load(iss, lp);
                REQUIRE_FALSE(loaded.has_value());
                REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            }
            // precise_io_type = reader_io without precise_reader
            {
                vsag::LoadParameters lp;
                lp.Set(vsag::IVF_PRECISE_IO_TYPE, "reader_io");
                std::istringstream iss(bytes, std::ios::binary);
                auto loaded = vsag::Index::Load(iss, lp);
                REQUIRE_FALSE(loaded.has_value());
                REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            }
            // precise_io_type = reader_io with null precise_reader
            {
                vsag::LoadParameters lp;
                lp.Set(vsag::IVF_PRECISE_IO_TYPE, "reader_io").SetReader("precise_reader", nullptr);
                std::istringstream iss(bytes, std::ios::binary);
                auto loaded = vsag::Index::Load(iss, lp);
                REQUIRE_FALSE(loaded.has_value());
                REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            }
            // precise_reader without precise_io_type = reader_io
            {
                vsag::LoadParameters lp;
                lp.SetReader("precise_reader", dummy_reader);
                std::istringstream iss(bytes, std::ios::binary);
                auto loaded = vsag::Index::Load(iss, lp);
                REQUIRE_FALSE(loaded.has_value());
                REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            }
            // Cache option type errors
            const std::vector<std::string> bad_cache_params = {
                R"({"precise_io_type": "reader_io", "precise_enable_read_cache": "yes"})",
                R"({"precise_io_type": "reader_io", "precise_enable_prefetch_hint": 1})",
                R"({"precise_io_type": "reader_io", "precise_cache_total_size": -5})",
            };
            for (const auto& json_str : bad_cache_params) {
                vsag::LoadParameters lp(json_str);
                lp.SetReader("precise_reader", dummy_reader);
                std::istringstream iss(bytes, std::ios::binary);
                auto loaded = vsag::Index::Load(iss, lp);
                INFO(json_str);
                REQUIRE_FALSE(loaded.has_value());
                REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            }
            // Valid cache options with reader_io (reader backed by actual streaming block slice)
            {
                std::istringstream meta_iss(bytes, std::ios::binary);
                auto smeta = vsag::Index::GetStreamingMetadata(meta_iss);
                REQUIRE(smeta.has_value());
                uint64_t precise_offset = 0;
                uint64_t precise_size = 0;
                for (const auto& blk : smeta.value().blocks) {
                    if (blk.tag ==
                        static_cast<uint32_t>(vsag::StreamSerializationTag::HIGH_PRECISION_CODES)) {
                        precise_offset = blk.payload_offset;
                        precise_size = blk.payload_size;
                    }
                }
                if (precise_size > 0) {
                    auto slice_reader = vsag::Factory::CreateReadFuncReader(
                        [&](uint64_t offset, uint64_t len, void* dest) {
                            std::memcpy(dest, bytes.data() + offset, len);
                        },
                        precise_offset,
                        precise_size);
                    vsag::LoadParameters lp;
                    lp.Set(vsag::IVF_PRECISE_IO_TYPE, "reader_io")
                        .Set(vsag::IVF_PRECISE_ENABLE_READ_CACHE, true)
                        .Set(vsag::IVF_PRECISE_ENABLE_PREFETCH_HINT, true)
                        .Set(vsag::IVF_PRECISE_CACHE_TOTAL_SIZE, uint64_t{4096})
                        .SetReader("precise_reader", slice_reader);
                    std::istringstream iss(bytes, std::ios::binary);
                    auto loaded = vsag::Index::Load(iss, lp);
                    REQUIRE(loaded.has_value());
                }
            }
        }
    }
}
