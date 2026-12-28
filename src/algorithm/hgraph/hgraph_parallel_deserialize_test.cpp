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

#include <unistd.h>

#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstring>
#include <iterator>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/temp_dir.h"
#include "hgraph.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/thread_pool/default_thread_pool.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "index/index_impl.h"
#include "index_common_param.h"
#include "storage/chunked_manifest.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "storage/streaming_serialization_test_utils.h"
#include "storage/tlv_section.h"
#include "unittest.h"
#include "vsag/attribute.h"
#include "vsag/deserialize_reader.h"
#include "vsag/factory.h"
#include "vsag/load_parameters.h"
#include "vsag/serialize_writer.h"

namespace {

// plain writer: verbatim passthrough, codec "none"
class BufferSerializeWriter : public vsag::SerializeWriter {
public:
    void
    Write(const char* data, uint64_t size) override {
        buffer_.append(data, size);
    }

    std::string buffer_;
};

// test codec: each frame is stored as [payload size (8B)][payload], which is
// enough to exercise the compressed-frame paths without a real compressor
class FrameSerializeWriter : public vsag::SerializeWriter {
public:
    void
    Write(const char* data, uint64_t size) override {
        if (in_frame_) {
            frame_.append(data, size);
        } else {
            buffer_.append(data, size);
        }
    }

    [[nodiscard]] std::string
    GetCompressorName() const override {
        return "test";
    }

    void
    BeginCompressedFrame() override {
        in_frame_ = true;
        frame_.clear();
    }

    uint64_t
    EndCompressedFrame() override {
        in_frame_ = false;
        uint64_t payload_size = frame_.size();
        buffer_.append(reinterpret_cast<const char*>(&payload_size), sizeof(payload_size));
        buffer_.append(frame_);
        return sizeof(payload_size) + payload_size;
    }

    std::string buffer_;

private:
    bool in_frame_{false};
    std::string frame_;
};

// positioned reads over an in-memory file; no frame support
class PlainMemoryReader : public vsag::DeserializeReader {
public:
    explicit PlainMemoryReader(std::string buffer) : buffer_(std::move(buffer)) {
    }

    [[nodiscard]] uint64_t
    Size() const override {
        return buffer_.size();
    }

    void
    Read(uint64_t offset, uint64_t len, void* dest) override {
        // called from worker threads: Catch2 assertions are not thread-safe;
        // bounds check written the way the base-class doc recommends, so the
        // wrap-around of offset + len cannot slip through
        if (len > buffer_.size() or offset > buffer_.size() - len) {
            throw std::out_of_range("read beyond the in-memory file");
        }
        if (len > 0) {
            std::memcpy(dest, buffer_.data() + offset, len);
        }
    }

protected:
    std::string buffer_;
};

// decodes the [payload size (8B)][payload] frames of FrameSerializeWriter
class FrameMemoryReader : public PlainMemoryReader {
public:
    using PlainMemoryReader::PlainMemoryReader;

    void
    ReadDecompressed(uint64_t offset,
                     uint64_t compressed_size,
                     const std::function<void(std::istream&)>& consume) override {
        uint64_t payload_size = 0;
        if (compressed_size < sizeof(payload_size)) {
            throw std::invalid_argument("frame shorter than its header");
        }
        Read(offset, sizeof(payload_size), &payload_size);
        if (compressed_size != sizeof(payload_size) + payload_size) {
            throw std::invalid_argument("frame size does not match its header");
        }
        std::istringstream is(buffer_.substr(offset + sizeof(payload_size), payload_size),
                              std::ios::in | std::ios::binary);
        consume(is);
    }
};

// corrupts one frame payload by truncating / appending bytes after decoding
class CorruptingFrameReader : public FrameMemoryReader {
public:
    CorruptingFrameReader(std::string buffer, uint64_t victim_offset, int64_t delta)
        : FrameMemoryReader(std::move(buffer)), victim_offset_(victim_offset), delta_(delta) {
    }

    void
    ReadDecompressed(uint64_t offset,
                     uint64_t compressed_size,
                     const std::function<void(std::istream&)>& consume) override {
        if (offset != victim_offset_) {
            FrameMemoryReader::ReadDecompressed(offset, compressed_size, consume);
            return;
        }
        uint64_t payload_size = 0;
        Read(offset, sizeof(payload_size), &payload_size);
        auto payload = buffer_.substr(offset + sizeof(payload_size), payload_size);
        if (delta_ < 0) {
            const auto shrink = static_cast<size_t>(-delta_);
            payload.erase(shrink <= payload.size() ? payload.size() - shrink : 0);
        } else {
            payload.append(static_cast<size_t>(delta_), '\0');
        }
        std::istringstream is(payload, std::ios::in | std::ios::binary);
        consume(is);
    }

private:
    uint64_t victim_offset_;
    int64_t delta_;
};

// rewrite the chunked layout recorded in a serialized index footer, so a
// tampered layout can be fed to ParallelDeserialize
std::string
RewriteChunkedManifest(const std::string& buffer,
                       const std::function<void(nlohmann::json&)>& mutate) {
    auto read_func = [&buffer](uint64_t offset, uint64_t len, void* dest) {
        if (len > 0) {
            std::memcpy(dest, buffer.data() + offset, len);
        }
    };
    vsag::ReadFuncStreamReader footer_reader(read_func, 0, buffer.size());
    auto footer = vsag::Footer::Parse(footer_reader);
    REQUIRE(footer != nullptr);

    auto metadata = footer->GetMetadata();
    auto layout_json = metadata->Get(vsag::CHUNKED_LAYOUT_KEY);
    mutate(*layout_json.GetInnerJson());
    metadata->Set(vsag::CHUNKED_LAYOUT_KEY, layout_json);

    std::ostringstream footer_out(std::ios::out | std::ios::binary);
    vsag::IOStreamWriter footer_writer(footer_out);
    footer->Write(footer_writer);

    return buffer.substr(0, buffer.size() - footer->Length()) + footer_out.str();
}

vsag::IndexCommonParam
MakeCommonParam(int64_t dim, std::shared_ptr<vsag::SafeThreadPool> thread_pool = nullptr) {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common_param.thread_pool_ = std::move(thread_pool);
    return common_param;
}

// a SafeThreadPool with a fixed worker count, for exercising the
// Resource-injected pool path of ParallelDeserialize
std::shared_ptr<vsag::SafeThreadPool>
MakeThreadPool(uint64_t threads) {
    return std::make_shared<vsag::SafeThreadPool>(new vsag::DefaultThreadPool(threads), true);
}

vsag::JsonType
MakeHGraphJson() {
    return vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "max_degree": 8,
        "ef_construction": 32,
        "build_thread_count": 1
    })");
}

vsag::JsonType
MakeSq8ReorderHGraphJson() {
    auto hgraph_json = MakeHGraphJson();
    hgraph_json["base_quantization_type"].SetString("sq8");
    hgraph_json["use_reorder"].SetBool(true);
    hgraph_json["precise_quantization_type"].SetString("fp32");
    return hgraph_json;
}

vsag::JsonType
MakeDedupHGraphJson() {
    auto hgraph_json = MakeHGraphJson();
    hgraph_json["support_duplicate"].SetBool(true);
    hgraph_json["deduplicate_storage"].SetBool(true);
    return hgraph_json;
}

// odescent graph + mci cliques so the serialized index carries the
// mci_cliques component
vsag::JsonType
MakeMciHGraphJson() {
    return vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "graph_type": "odescent",
        "max_degree": 8,
        "alpha": 1.2,
        "graph_iter_turn": 6,
        "neighbor_sample_rate": 0.3,
        "ef_construction": 32,
        "build_thread_count": 1,
        "mci_mcs": 8,
        "mci_clique_max": 4,
        "mci_incremental_clique_max": 4,
        "mci_alpha": 1.2
    })");
}

// sq8 + fp32 reorder over a specific io backend for all three chunked
// components; file-backed ios get distinct paths per tag so coexisting
// indexes never share the default file path
vsag::JsonType
MakeIoTypeHGraphJson(const std::string& io_type, const std::string& tag) {
    auto hgraph_json = MakeSq8ReorderHGraphJson();
    hgraph_json["base_io_type"].SetString(io_type);
    hgraph_json["graph_io_type"].SetString(io_type);
    hgraph_json["precise_io_type"].SetString(io_type);
    if (io_type != "block_memory_io" and io_type != "memory_io") {
        const std::string prefix =
            "/tmp/vsag_ut_iotype_" + std::to_string(::getpid()) + "_" + tag + "_" + io_type;
        hgraph_json["base_file_path"].SetString(prefix + "_base");
        hgraph_json["graph_file_path"].SetString(prefix + "_graph");
        hgraph_json["precise_file_path"].SetString(prefix + "_precise");
    }
    return hgraph_json;
}

vsag::JsonType
MakeExternalSupplementHGraphJson() {
    auto json = MakeHGraphJson();
    json["max_degree"].SetInt(64);
    json["ef_construction"].SetInt(80);
    json["use_reorder"].SetBool(true);
    json["base_quantization_type"].SetString("rabitq");
    json["precise_quantization_type"].SetString("rabitq");
    json["rabitq_bits_per_dim_base"].SetUint64(3);
    json["rabitq_bits_per_dim_precise"].SetUint64(5);
    json["rabitq_fused_datacell"].SetBool(true);
    json["rabitq_fused_layout"].SetString("external_supplement");
    json["base_io_type"].SetString("block_memory_io");
    return json;
}

// conjugate graph enabled so the serialized index carries the
// conjugate_graph component
vsag::JsonType
MakeConjugateHGraphJson() {
    auto hgraph_json = MakeHGraphJson();
    hgraph_json["use_conjugate_graph"].SetBool(true);
    return hgraph_json;
}

std::shared_ptr<vsag::IndexImpl<vsag::HGraph>>
MakeHGraphIndex(const vsag::IndexCommonParam& common_param,
                const vsag::JsonType& hgraph_json = MakeHGraphJson()) {
    return std::make_shared<vsag::IndexImpl<vsag::HGraph>>(hgraph_json, common_param);
}

struct TestData {
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    int64_t dim{0};
    int64_t count{0};
};

TestData
MakeTestData(int64_t dim, int64_t count, bool with_duplicates = false) {
    TestData data;
    data.dim = dim;
    data.count = count;
    data.vectors.resize(dim * count);
    std::mt19937 rng(47);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    for (auto& v : data.vectors) {
        v = dist(rng);
    }
    if (with_duplicates) {
        // every third vector duplicates its predecessor
        for (int64_t i = 2; i < count; i += 3) {
            std::copy(data.vectors.begin() + (i - 1) * dim,
                      data.vectors.begin() + i * dim,
                      data.vectors.begin() + i * dim);
        }
    }
    for (int64_t i = 0; i < count; ++i) {
        data.ids.push_back(i);
    }
    return data;
}

vsag::DatasetPtr
MakeDataset(TestData& data) {
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(data.count)
        ->Dim(data.dim)
        ->Ids(data.ids.data())
        ->Float32Vectors(data.vectors.data())
        ->Owner(false);
    return dataset;
}

// knn results of both indexes must match on every sampled base vector as query
void
RequireSameKnnResults(const std::shared_ptr<vsag::IndexImpl<vsag::HGraph>>& expected,
                      const std::shared_ptr<vsag::IndexImpl<vsag::HGraph>>& actual,
                      TestData& data) {
    const auto* params = R"({"hgraph": {"ef_search": 64}})";
    for (int64_t i = 0; i < data.count; i += 17) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)
            ->Dim(data.dim)
            ->Float32Vectors(data.vectors.data() + i * data.dim)
            ->Owner(false);
        auto expected_result = expected->KnnSearch(query, 5, params);
        auto actual_result = actual->KnnSearch(query, 5, params);
        REQUIRE(expected_result.has_value());
        REQUIRE(actual_result.has_value());
        REQUIRE(expected_result.value()->GetDim() == actual_result.value()->GetDim());
        for (int64_t k = 0; k < expected_result.value()->GetDim(); ++k) {
            REQUIRE(expected_result.value()->GetIds()[k] == actual_result.value()->GetIds()[k]);
        }
    }
}

}  // namespace

TEST_CASE("CorruptingFrameReader preserves the prefix when truncating",
          "[ut][hgraph][parallel_deserialize]") {
    FrameSerializeWriter writer;
    writer.BeginCompressedFrame();
    writer.Write("abcdef", 6);
    const auto frame_size = writer.EndCompressedFrame();
    const std::vector<std::pair<int64_t, std::string>> cases{
        {-2, "abcd"}, {-6, ""}, {-9, ""}, {2, std::string("abcdef\0\0", 8)}};
    for (const auto& [delta, expected] : cases) {
        CAPTURE(delta);
        CorruptingFrameReader reader(writer.buffer_, 0, delta);
        std::string decoded;
        reader.ReadDecompressed(0, frame_size, [&](std::istream& stream) {
            decoded.assign(std::istreambuf_iterator<char>(stream),
                           std::istreambuf_iterator<char>());
        });
        REQUIRE(decoded == expected);
    }
}

TEST_CASE("HGraph parallel restore preserves marked labels without MCI",
          "[ut][hgraph][serialize][parallel_deserialize][remove]") {
    const std::string mode = GENERATE("compressed", "chunked", "sequential", "probe");
    CAPTURE(mode);
    auto data = MakeTestData(8, 96);
    auto params = MakeHGraphJson();
    params["graph_type"].SetString("nsw");
    params["use_mci"].SetBool(false);
    auto index = MakeHGraphIndex(MakeCommonParam(data.dim), params);
    REQUIRE(index->Build(MakeDataset(data)).has_value());
    REQUIRE(index->Remove({0, 2, 4}, vsag::RemoveMode::MARK_REMOVE).value() == 3);
    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, MakeThreadPool(4)), params);
    if (mode == "compressed") {
        FrameSerializeWriter writer;
        REQUIRE(index->Serialize(writer, 512).has_value());
        FrameMemoryReader reader(writer.buffer_);
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    } else if (mode == "probe") {
        std::ostringstream writer;
        REQUIRE(index->Serialize(writer).has_value());
        PlainMemoryReader reader(writer.str());
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    } else {
        BufferSerializeWriter writer;
        REQUIRE(index->Serialize(writer, 512).has_value());
        if (mode == "sequential") {
            std::istringstream reader(writer.buffer_);
            REQUIRE(loaded->Deserialize(reader).has_value());
        } else {
            PlainMemoryReader reader(writer.buffer_);
            REQUIRE(loaded->ParallelDeserialize(reader).has_value());
        }
    }
    REQUIRE(loaded->GetNumElements() == data.count - 3);
    REQUIRE(loaded->GetNumberRemoved() == 3);
    REQUIRE(loaded->CheckIdExist(1));
    REQUIRE_FALSE(loaded->CheckIdExist(0));
    REQUIRE(loaded->Remove({0, 2, 4}, vsag::RemoveMode::MARK_REMOVE).value() == 0);
    RequireSameKnnResults(index, loaded, data);
}

TEST_CASE("HGraph ParallelDeserialize Compressed Chunked Round-Trip",
          "[ut][hgraph][parallel_deserialize]") {
    auto data = MakeTestData(32, 500);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
    FrameMemoryReader reader(writer.buffer_);

    uint64_t threads = 0;
    SECTION("single thread") {
        threads = 1;
    }
    SECTION("four threads") {
        threads = 4;
    }
    SECTION("sixteen threads") {
        threads = 16;
    }

    auto pool = MakeThreadPool(threads);
    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
    REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    REQUIRE(loaded->GetNumElements() == data.count);
    RequireSameKnnResults(index, loaded, data);
}

TEST_CASE("HGraph restores compressed incremental PiPNN after its code stores",
          "[ut][hgraph][pipnn][exact_row_storage][parallel_deserialize]") {
    const std::string mode = GENERATE("shared", "coded", "legacy-to-coded", "shared-to-coded");
    CAPTURE(mode);
    auto setting = MakeHGraphJson();
    setting["graph_type"].SetString("pipnn");
    setting["pipnn_incremental_add"].SetBool(true);
    setting["base_quantization_type"].SetString(mode == "legacy-to-coded" ? "sq8" : "fp32");
    setting["store_raw_vector"].SetBool(false);
    setting["pipnn_add_use_codes"].SetBool(mode == "coded");
    auto data = MakeTestData(32, 90);
    auto params = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(params, setting);
    REQUIRE(index->Build(MakeDataset(data)).has_value());
    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, 4096).has_value());
    FrameMemoryReader reader(writer.buffer_);
    setting["pipnn_add_use_codes"].SetBool(mode != "shared");
    auto restored = MakeHGraphIndex(params, setting);
    REQUIRE(restored->ParallelDeserialize(reader).has_value());
    RequireSameKnnResults(index, restored, data);
    auto extra = MakeTestData(32, 1);
    extra.ids[0] = data.count;
    REQUIRE(restored->Add(MakeDataset(extra)).has_value());
    REQUIRE(restored->GetNumElements() == data.count + 1);
}

TEST_CASE("HGraph ParallelDeserialize Compressed Source IDs",
          "[ut][hgraph][parallel_deserialize]") {
    auto data = MakeTestData(32, 300);
    std::vector<std::string> source_ids(data.count);
    for (int64_t i = 0; i < data.count; ++i) {
        source_ids[i] = "source-" + std::to_string(i);
    }
    auto dataset = MakeDataset(data);
    dataset->SourceID(source_ids.data());

    auto hgraph_json = MakeHGraphJson();
    hgraph_json["persist_source_id"].SetBool(true);
    auto index = MakeHGraphIndex(MakeCommonParam(data.dim), hgraph_json);
    REQUIRE(index->Build(dataset).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
    FrameMemoryReader reader(writer.buffer_);

    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, MakeThreadPool(4)), hgraph_json);
    REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    REQUIRE(loaded->GetNumElements() == data.count);
    RequireSameKnnResults(index, loaded, data);
}

TEST_CASE("HGraph ParallelDeserialize With Default Thread Pool",
          "[ut][hgraph][parallel_deserialize]") {
    auto data = MakeTestData(32, 300);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
    FrameMemoryReader reader(writer.buffer_);

    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim));
    REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    REQUIRE(loaded->GetNumElements() == data.count);
    RequireSameKnnResults(index, loaded, data);
}

TEST_CASE("HGraph ParallelDeserialize Plain Chunked Uses Positioned Reads Only",
          "[ut][hgraph][parallel_deserialize]") {
    auto data = MakeTestData(32, 300);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    BufferSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
    // the default ReadDecompressed throws, so this also proves the codec-none
    // path never touches compressed-frame reads
    PlainMemoryReader reader(writer.buffer_);

    auto pool = MakeThreadPool(4);
    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
    REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    REQUIRE(loaded->GetNumElements() == data.count);
    RequireSameKnnResults(index, loaded, data);
}

TEST_CASE("HGraph ParallelDeserialize Reorder Index Round-Trip",
          "[ut][hgraph][parallel_deserialize]") {
    auto data = MakeTestData(32, 500);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param, MakeSq8ReorderHGraphJson());
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
    FrameMemoryReader reader(writer.buffer_);

    auto pool = MakeThreadPool(4);
    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeSq8ReorderHGraphJson());
    REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    REQUIRE(loaded->GetNumElements() == data.count);
    RequireSameKnnResults(index, loaded, data);
}

TEST_CASE("HGraph ParallelDeserialize Dedup Index Falls Back to Whole Components",
          "[ut][hgraph][parallel_deserialize]") {
    auto data = MakeTestData(32, 300, /*with_duplicates=*/true);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param, MakeDedupHGraphJson());
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
    FrameMemoryReader reader(writer.buffer_);

    auto pool = MakeThreadPool(4);
    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeDedupHGraphJson());
    REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    REQUIRE(loaded->GetNumElements() == data.count);
    RequireSameKnnResults(index, loaded, data);
}

TEST_CASE("HGraph ParallelDeserialize File-Backed IO Round-Trip",
          "[ut][hgraph][parallel_deserialize]") {
    // file-backed ios (mmap/buffer) also serialize the three big components in
    // the chunked form and load them in parallel through ReserveIO/WriteRaw
    std::string io_type;
    SECTION("memory_io") {
        io_type = "memory_io";
    }
    SECTION("mmap_io") {
        io_type = "mmap_io";
    }
    SECTION("buffer_io") {
        io_type = "buffer_io";
    }

    auto data = MakeTestData(32, 500);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param, MakeIoTypeHGraphJson(io_type, "w"));
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
    FrameMemoryReader reader(writer.buffer_);

    auto pool = MakeThreadPool(4);
    auto loaded =
        MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeIoTypeHGraphJson(io_type, "r"));
    REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    REQUIRE(loaded->GetNumElements() == data.count);
    RequireSameKnnResults(index, loaded, data);
}

TEST_CASE("HGraph ParallelDeserialize Tiny Index All Whole Components",
          "[ut][hgraph][parallel_deserialize]") {
    auto data = MakeTestData(32, 1);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, vsag::DEFAULT_SERIALIZE_CHUNK_SIZE).has_value());
    FrameMemoryReader reader(writer.buffer_);

    auto pool = MakeThreadPool(4);
    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
    REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    REQUIRE(loaded->GetNumElements() == data.count);
    RequireSameKnnResults(index, loaded, data);
}

TEST_CASE("HGraph ParallelDeserialize Probes Sequential Files Without Layout",
          "[ut][hgraph][parallel_deserialize]") {
    auto data = MakeTestData(32, 300);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    // the all-in-one sequential format: body + footer, no chunked layout
    std::ostringstream out(std::ios::out | std::ios::binary);
    REQUIRE(index->Serialize(out).has_value());
    PlainMemoryReader reader(out.str());

    auto pool = MakeThreadPool(4);
    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
    REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    REQUIRE(loaded->GetNumElements() == data.count);
    RequireSameKnnResults(index, loaded, data);
}

// plaintext head of base_codes in the chunked form: three 4B
// FlattenInterface fields (total_count / max_capacity / code_size)
// followed by the 8B io size
constexpr uint64_t kBaseCodesHeadBytes = 3 * 4 + 8;

TEST_CASE("HGraph ParallelDeserialize Rejects Corrupted Inputs",
          "[ut][hgraph][parallel_deserialize]") {
    auto data = MakeTestData(32, 300);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());

    auto pool = MakeThreadPool(4);

    SECTION("not an index file at all") {
        PlainMemoryReader reader(std::string(1024, 'x'));
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
        REQUIRE_FALSE(loaded->ParallelDeserialize(reader).has_value());
    }

    // corrupt the first frame of the first chunked component (base_codes):
    // its payload no longer matches the chunk logical size, which must be
    // reported instead of silently accepted
    uint64_t victim_offset = 0;
    {
        FrameMemoryReader probe(writer.buffer_);
        // label_table is the first frame at offset 0; skip it to hit a chunk
        uint64_t payload_size = 0;
        probe.Read(0, sizeof(payload_size), &payload_size);
        victim_offset = sizeof(payload_size) + payload_size;
        // skip the plaintext head of base_codes
        victim_offset += kBaseCodesHeadBytes;
    }

    SECTION("decompressed chunk too short") {
        CorruptingFrameReader reader(writer.buffer_, victim_offset, -1);
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
        REQUIRE_FALSE(loaded->ParallelDeserialize(reader).has_value());
    }

    SECTION("decompressed chunk too long") {
        CorruptingFrameReader reader(writer.buffer_, victim_offset, 1);
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
        REQUIRE_FALSE(loaded->ParallelDeserialize(reader).has_value());
    }
}

TEST_CASE("HGraph ParallelDeserialize Rejects Tampered Component Granularity",
          "[ut][hgraph][parallel_deserialize]") {
    // label_table is always written as a single whole frame, so a chunked
    // granularity for it can only come from a tampered footer; the same holds
    // for a component name this reader does not know at all
    auto data = MakeTestData(32, 200);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());

    auto pool = MakeThreadPool(4);

    SECTION("whole-only component claims chunked granularity") {
        auto tampered = RewriteChunkedManifest(writer.buffer_, [](nlohmann::json& layout) {
            for (auto& comp : layout.at("components")) {
                if (comp.at("name").get<std::string>() != "label_table") {
                    continue;
                }
                const auto offset = comp.at("offset").get<uint64_t>();
                comp.erase("offset");
                comp.erase("csize");
                comp.erase("lsize");
                comp["type"] = "chunked";
                comp["head"] = {{"offset", offset}, {"size", 0}};
                comp["io_size"] = 0;
                comp["chunks"] = nlohmann::json::array();
                comp["tail"] = {{"offset", offset}, {"size", 0}};
                break;
            }
        });
        FrameMemoryReader reader(tampered);
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
        REQUIRE_FALSE(loaded->ParallelDeserialize(reader).has_value());
    }

    SECTION("unknown component name") {
        auto tampered = RewriteChunkedManifest(writer.buffer_, [](nlohmann::json& layout) {
            nlohmann::json bogus;
            bogus["name"] = "bogus_component";
            bogus["type"] = "whole";
            bogus["offset"] = 0;
            bogus["csize"] = 0;
            bogus["lsize"] = 0;
            layout.at("components").push_back(std::move(bogus));
        });
        FrameMemoryReader reader(tampered);
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
        REQUIRE_FALSE(loaded->ParallelDeserialize(reader).has_value());
    }
}

TEST_CASE("HGraph ParallelDeserialize Rejects Whole Component Byte Count Mismatch",
          "[ut][hgraph][parallel_deserialize]") {
    // a whole component must consume exactly its recorded logical size; a
    // tampered lsize or trailing frame garbage has to fail instead of
    // silently leaving the component half-read
    auto data = MakeTestData(32, 200);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());

    auto pool = MakeThreadPool(4);

    // label_table is the first whole frame in the body, at offset 0
    SECTION("whole frame payload too short") {
        CorruptingFrameReader reader(writer.buffer_, 0, -1);
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
        REQUIRE_FALSE(loaded->ParallelDeserialize(reader).has_value());
    }

    SECTION("whole frame payload too long") {
        CorruptingFrameReader reader(writer.buffer_, 0, 1);
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
        REQUIRE_FALSE(loaded->ParallelDeserialize(reader).has_value());
    }
}

TEST_CASE("HGraph ParallelDeserialize Default Pool Rejects Corrupted Inputs",
          "[ut][hgraph][parallel_deserialize]") {
    // the single-argument overload runs on the factory default pool, which
    // must not swallow task failures into a false success
    auto data = MakeTestData(32, 300);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());

    uint64_t victim_offset = 0;
    {
        FrameMemoryReader probe(writer.buffer_);
        // label_table is the first frame at offset 0; skip it to hit a chunk
        uint64_t payload_size = 0;
        probe.Read(0, sizeof(payload_size), &payload_size);
        victim_offset = sizeof(payload_size) + payload_size;
        // skip the plaintext head of base_codes
        victim_offset += kBaseCodesHeadBytes;
    }

    CorruptingFrameReader reader(writer.buffer_, victim_offset, -1);
    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim));
    REQUIRE_FALSE(loaded->ParallelDeserialize(reader).has_value());
}

TEST_CASE("HGraph ParallelDeserialize Empty Index", "[ut][hgraph][parallel_deserialize]") {
    // an index without any element serializes every component with
    // io_size == 0, so both paths must handle the all-whole form
    auto common_param = MakeCommonParam(32);
    auto index = MakeHGraphIndex(common_param);
    auto pool = MakeThreadPool(4);

    SECTION("chunked layout") {
        FrameSerializeWriter writer;
        REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
        FrameMemoryReader reader(writer.buffer_);
        auto loaded = MakeHGraphIndex(MakeCommonParam(32, pool));
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
        REQUIRE(loaded->GetNumElements() == 0);
    }
}

TEST_CASE("HGraph ParallelDeserialize Reports Configuration Mismatch",
          "[ut][hgraph][parallel_deserialize]") {
    // a reorder file loaded into a non-reorder index must fail with a
    // configuration error instead of an unknown-component one
    auto data = MakeTestData(32, 200);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param, MakeSq8ReorderHGraphJson());
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
    FrameMemoryReader reader(writer.buffer_);

    auto pool = MakeThreadPool(4);
    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
    auto result = loaded->ParallelDeserialize(reader);
    REQUIRE_FALSE(result.has_value());
    // either the serialized-parameter comparison or the component-level
    // guard must surface a configuration error, never an unknown component
    REQUIRE_THAT(result.error().message,
                 Catch::Matchers::ContainsSubstring("not match") or
                     Catch::Matchers::ContainsSubstring("does not enable it"));
}

TEST_CASE("HGraph ParallelDeserialize Mci Index Round-Trip", "[ut][hgraph][parallel_deserialize]") {
    // the mci_cliques component must survive both parallel paths: as a whole
    // frame in the chunked layout and inside the probed sequential body
    auto data = MakeTestData(32, 300);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param, MakeMciHGraphJson());
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    auto pool = MakeThreadPool(4);

    SECTION("chunked layout") {
        FrameSerializeWriter writer;
        REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
        FrameMemoryReader reader(writer.buffer_);
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeMciHGraphJson());
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
        REQUIRE(loaded->GetNumElements() == data.count);
        RequireSameKnnResults(index, loaded, data);
    }

    SECTION("probed body without layout") {
        std::ostringstream oss(std::ios::out | std::ios::binary);
        REQUIRE(index->Serialize(oss).has_value());
        PlainMemoryReader reader(oss.str());
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), MakeMciHGraphJson());
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
        REQUIRE(loaded->GetNumElements() == data.count);
        RequireSameKnnResults(index, loaded, data);
    }
}

TEST_CASE("HGraph parallel restore preserves MCI tombstones and later mutations",
          "[ut][hgraph][mci][parallel_deserialize]") {
    const auto mode = GENERATE(0, 1, 2, 3);
    auto data = MakeTestData(8, 96);
    auto params = MakeMciHGraphJson();
    params["graph_type"].SetString("nsw");
    params["base_io_type"].SetString("memory_io");
    params["support_force_remove"].SetBool(true);
    params["mci_delete_clique_size_threshold"].SetInt(3);
    auto index = MakeHGraphIndex(MakeCommonParam(data.dim), params);
    REQUIRE(index->Build(MakeDataset(data)).has_value());
    REQUIRE(index->Remove({0, 1, 2}, vsag::RemoveMode::MARK_REMOVE).value() == 3);
    auto first = vsag::Dataset::Make();
    first->NumElements(1)
        ->Dim(data.dim)
        ->Ids(data.ids.data())
        ->Float32Vectors(data.vectors.data())
        ->Owner(false);
    REQUIRE(index->Add(first).has_value());

    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, MakeThreadPool(4)), params);
    if (mode == 0) {
        FrameSerializeWriter writer;
        REQUIRE(index->Serialize(writer, 512).has_value());
        FrameMemoryReader reader(writer.buffer_);
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    } else if (mode == 1 or mode == 2) {
        BufferSerializeWriter writer;
        REQUIRE(index->Serialize(writer, 512).has_value());
        if (mode == 1) {
            PlainMemoryReader reader(writer.buffer_);
            REQUIRE(loaded->ParallelDeserialize(reader).has_value());
        } else {
            std::istringstream reader(writer.buffer_);
            REQUIRE(loaded->Deserialize(reader).has_value());
        }
    } else {
        std::ostringstream writer;
        REQUIRE(index->Serialize(writer).has_value());
        PlainMemoryReader reader(writer.str());
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    }
    REQUIRE(loaded->GetNumElements() == data.count - 2);
    RequireSameKnnResults(index, loaded, data);
    REQUIRE(loaded->Remove({1, 2}, vsag::RemoveMode::MARK_REMOVE).value() == 0);
    REQUIRE(loaded->Remove({0, 3}, vsag::RemoveMode::FORCE_REMOVE).value() == 2);
    REQUIRE(loaded->GetNumElements() == data.count - 4);
    REQUIRE(loaded->Add(first).has_value());
    REQUIRE(loaded->GetNumElements() == data.count - 3);
    auto result = loaded->KnnSearch(first, 10, R"({"hgraph":{"ef_search":96}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 10);
    REQUIRE(result.value()->GetIds()[0] == 0);
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        const auto id = result.value()->GetIds()[i];
        REQUIRE(id != 1);
        REQUIRE(id != 2);
        REQUIRE(id != 3);
    }
}

// records feedback edges so the conjugate graph is non-empty, and returns how
// many edges landed; a round trip must preserve the same enhanced results
uint32_t
FeedConjugateEdges(const std::shared_ptr<vsag::IndexImpl<vsag::HGraph>>& index, TestData& data) {
    const auto* params = R"({"hgraph": {"ef_search": 64}})";
    uint32_t inserted = 0;
    for (int64_t i = 0; i < data.count; i += 41) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)
            ->Dim(data.dim)
            ->Float32Vectors(data.vectors.data() + i * data.dim)
            ->Owner(false);
        auto result = index->Feedback(query, 3, params, data.ids[i]);
        REQUIRE(result.has_value());
        inserted += result.value();
    }
    return inserted;
}

TEST_CASE("HGraph external supplement rejects degrees outside the HGraph range",
          "[ut][hgraph][external_supplement]") {
    const auto degree = GENERATE(3, 129);
    CAPTURE(degree);
    auto json = MakeExternalSupplementHGraphJson();
    json["max_degree"].SetInt(degree);
    json["ef_construction"].SetInt(200);
    REQUIRE_THROWS_WITH(MakeHGraphIndex(MakeCommonParam(64), json),
                        Catch::Matchers::ContainsSubstring(
                            fmt::format("max_degree({}) must in range[4, 128]", degree)));
}

TEST_CASE("HGraph restores a framed external supplement without seeking",
          "[ut][hgraph][external_supplement][parallel_deserialize]") {
    auto data = MakeTestData(64, 96);
    auto json = MakeExternalSupplementHGraphJson();
    const auto degree = GENERATE(17, 64, 79);
    CAPTURE(degree);
    json["max_degree"].SetInt(degree);
    auto index = MakeHGraphIndex(MakeCommonParam(data.dim), json);
    REQUIRE(index->Build(MakeDataset(data)).has_value());
    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, 4096).has_value());

    const bool disk_destination = GENERATE(false, true);
    fixtures::TempDir dir("hgraph_framed_external");
    if (disk_destination) {
        json["base_supplement_io_type"].SetString("async_io");
        json["base_supplement_file_path"].SetString(dir.GenerateRandomFile(false));
    }
    FrameMemoryReader reader(writer.buffer_);
    auto restored = MakeHGraphIndex(MakeCommonParam(data.dim, MakeThreadPool(2)), json);
    const auto result = restored->ParallelDeserialize(reader);
    INFO((result.has_value() ? "" : result.error().message));
    REQUIRE(result.has_value());
    REQUIRE(restored->GetNumElements() == data.count);
    RequireSameKnnResults(index, restored, data);
    REQUIRE(restored->CalcDistanceById(data.vectors.data(), data.ids.back()).value() ==
            index->CalcDistanceById(data.vectors.data(), data.ids.back()).value());
}

TEST_CASE("HGraph external supplement budget excludes conjugate enhancement",
          "[ut][hgraph][external_supplement][conjugate_graph]") {
    auto data = MakeTestData(64, 96);
    auto json = MakeExternalSupplementHGraphJson();
    json["use_conjugate_graph"].SetBool(true);
    auto index = MakeHGraphIndex(MakeCommonParam(data.dim), json);
    REQUIRE(index->Build(MakeDataset(data)).has_value());
    auto query = MakeDataset(data);
    query->NumElements(1);
    const auto bounded = R"({"hgraph":{"ef_search":32,"rabitq_rerank_candidates":1,
                                      "use_conjugate_graph_search":false}})";
    auto feedback = index->Feedback(query, 1, bounded, data.ids.back());
    REQUIRE(feedback.has_value());
    REQUIRE(feedback.value() == 1);
    const auto enhanced =
        index->KnnSearch(query, 1, R"({"hgraph":{"ef_search":32,"rabitq_rerank_candidates":1}})");
    REQUIRE_FALSE(enhanced.has_value());
    REQUIRE(enhanced.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    const auto result = index->KnnSearch(query, 1, bounded);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    const auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(stats["rabitq_full_count"].GetUint64() == 1);
}

TEST_CASE("HGraph ParallelDeserialize Conjugate Graph Round-Trip",
          "[ut][hgraph][parallel_deserialize]") {
    // the conjugate graph has no io extent behind it, so it can only travel as
    // a whole frame; both parallel paths must still restore it
    auto data = MakeTestData(32, 300);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param, MakeConjugateHGraphJson());
    REQUIRE(index->Build(MakeDataset(data)).has_value());
    REQUIRE(FeedConjugateEdges(index, data) > 0);
    const auto expected_usage = index->GetMemoryUsageDetail().at("conjugate_graph");

    auto pool = MakeThreadPool(4);

    SECTION("chunked layout") {
        FrameSerializeWriter writer;
        REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
        FrameMemoryReader reader(writer.buffer_);
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeConjugateHGraphJson());
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
        REQUIRE(loaded->GetNumElements() == data.count);
        REQUIRE(loaded->GetMemoryUsageDetail().at("conjugate_graph") == expected_usage);
        RequireSameKnnResults(index, loaded, data);
    }

    SECTION("uncompressed chunked layout") {
        // the component stops FOOTER_SIZE bytes short of its frame, so this
        // path only works because the frame is consumed before the component
        // sees it
        BufferSerializeWriter writer;
        REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
        PlainMemoryReader reader(writer.buffer_);
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeConjugateHGraphJson());
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
        REQUIRE(loaded->GetNumElements() == data.count);
        REQUIRE(loaded->GetMemoryUsageDetail().at("conjugate_graph") == expected_usage);
        RequireSameKnnResults(index, loaded, data);
    }

    SECTION("probed body without layout") {
        std::ostringstream oss(std::ios::out | std::ios::binary);
        REQUIRE(index->Serialize(oss).has_value());
        PlainMemoryReader reader(oss.str());
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), MakeConjugateHGraphJson());
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
        REQUIRE(loaded->GetNumElements() == data.count);
        REQUIRE(loaded->GetMemoryUsageDetail().at("conjugate_graph") == expected_usage);
        RequireSameKnnResults(index, loaded, data);
    }

    SECTION("target without conjugate graph rejects the component") {
        FrameSerializeWriter writer;
        REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
        FrameMemoryReader reader(writer.buffer_);
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeHGraphJson());
        auto result = loaded->ParallelDeserialize(reader);
        REQUIRE_FALSE(result.has_value());
        REQUIRE_THAT(result.error().message,
                     Catch::Matchers::ContainsSubstring("not match") or
                         Catch::Matchers::ContainsSubstring("does not enable it"));
    }
}

// feeds each decompressed payload only a few bytes per underflow, the way a
// real streaming decompressor emits data in small increments
class DribbleFrameReader : public FrameMemoryReader {
public:
    using FrameMemoryReader::FrameMemoryReader;

    void
    ReadDecompressed(uint64_t offset,
                     uint64_t compressed_size,
                     const std::function<void(std::istream&)>& consume) override {
        uint64_t payload_size = 0;
        if (compressed_size < sizeof(payload_size)) {
            throw std::invalid_argument("frame shorter than its header");
        }
        Read(offset, sizeof(payload_size), &payload_size);
        if (compressed_size != sizeof(payload_size) + payload_size) {
            throw std::invalid_argument("frame size does not match its header");
        }
        class DribbleBuf : public std::streambuf {
        public:
            explicit DribbleBuf(std::string payload) : payload_(std::move(payload)) {
            }

        protected:
            int
            underflow() override {
                if (pos_ >= payload_.size()) {
                    return traits_type::eof();
                }
                const auto step = std::min<size_t>(7, payload_.size() - pos_);
                setg(payload_.data() + pos_, payload_.data() + pos_, payload_.data() + pos_ + step);
                pos_ += step;
                return traits_type::to_int_type(*gptr());
            }

        private:
            std::string payload_;
            size_t pos_{0};
        };
        DribbleBuf buf(buffer_.substr(offset + sizeof(payload_size), payload_size));
        std::istream is(&buf);
        consume(is);
    }
};

TEST_CASE("HGraph ParallelDeserialize Consumes Dribbling Decompressed Streams",
          "[ut][hgraph][parallel_deserialize]") {
    // chunk consumers must tolerate streams that surface data a few bytes at
    // a time and still enforce the exact per-chunk byte count
    auto data = MakeTestData(32, 300);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
    DribbleFrameReader reader(writer.buffer_);

    auto pool = MakeThreadPool(4);
    auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool));
    REQUIRE(loaded->ParallelDeserialize(reader).has_value());
    REQUIRE(loaded->GetNumElements() == data.count);
    RequireSameKnnResults(index, loaded, data);
}

TEST_CASE("HGraph ParallelDeserialize Rejects Non-Empty Index",
          "[ut][hgraph][parallel_deserialize]") {
    auto data = MakeTestData(32, 50);
    auto common_param = MakeCommonParam(data.dim);
    auto index = MakeHGraphIndex(common_param);
    REQUIRE(index->Build(MakeDataset(data)).has_value());

    FrameSerializeWriter writer;
    REQUIRE(index->Serialize(writer, /*chunk_size=*/4096).has_value());
    FrameMemoryReader reader(writer.buffer_);

    // the empty-index precondition must reject the load before any byte is
    // consumed, even though the reader itself is valid
    auto non_empty = MakeHGraphIndex(MakeCommonParam(data.dim));
    REQUIRE(non_empty->Build(MakeDataset(data)).has_value());
    auto result = non_empty->ParallelDeserialize(reader);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::INDEX_NOT_EMPTY);
    REQUIRE(non_empty->GetNumElements() == data.count);
}

namespace {

std::string
RewriteFooterMetadata(const std::string& buffer,
                      const std::function<void(vsag::MetadataPtr&)>& mutate) {
    auto read_func = [&buffer](uint64_t offset, uint64_t len, void* dest) {
        if (len > 0) {
            std::memcpy(dest, buffer.data() + offset, len);
        }
    };
    vsag::ReadFuncStreamReader footer_reader(read_func, 0, buffer.size());
    auto footer = vsag::Footer::Parse(footer_reader);
    REQUIRE(footer != nullptr);
    auto metadata = footer->GetMetadata();
    mutate(metadata);
    auto new_footer = std::make_shared<vsag::Footer>(metadata);
    std::ostringstream footer_out(std::ios::out | std::ios::binary);
    vsag::IOStreamWriter footer_writer(footer_out);
    new_footer->Write(footer_writer);
    return buffer.substr(0, buffer.size() - footer->Length()) + footer_out.str();
}

std::string
InsertZeroByteIntoChunkedBody(const std::string& buffer,
                              uint64_t insert_pos,
                              const std::string& comp_name,
                              const std::string& field_name) {
    auto read_func = [&buffer](uint64_t offset, uint64_t len, void* dest) {
        if (len > 0) {
            std::memcpy(dest, buffer.data() + offset, len);
        }
    };
    vsag::ReadFuncStreamReader footer_reader(read_func, 0, buffer.size());
    auto footer = vsag::Footer::Parse(footer_reader);
    REQUIRE(footer != nullptr);

    const uint64_t body_len = buffer.size() - footer->Length();
    std::string body = buffer.substr(0, body_len);
    body.insert(static_cast<std::string::size_type>(insert_pos), 1, '\0');

    auto metadata = footer->GetMetadata();
    auto layout_json = metadata->Get(vsag::CHUNKED_LAYOUT_KEY);
    auto& layout = *layout_json.GetInnerJson();
    for (auto& comp : layout.at("components")) {
        const auto name = comp.at("name").get<std::string>();
        const auto type = comp.at("type").get<std::string>();
        if (type == "whole") {
            auto off = comp.at("offset").get<uint64_t>();
            if (off >= insert_pos) {
                comp["offset"] = off + 1;
            }
        } else {
            auto head_off = comp.at("head").at("offset").get<uint64_t>();
            auto head_sz = comp.at("head").at("size").get<uint64_t>();
            if (name == comp_name && field_name == "head") {
                comp["head"]["size"] = head_sz + 1;
            } else if (head_off >= insert_pos) {
                comp["head"]["offset"] = head_off + 1;
            }
            for (auto& ch : comp.at("chunks")) {
                auto coff = ch.at("offset").get<uint64_t>();
                if (coff >= insert_pos) {
                    ch["offset"] = coff + 1;
                }
            }
            auto tail_off = comp.at("tail").at("offset").get<uint64_t>();
            auto tail_sz = comp.at("tail").at("size").get<uint64_t>();
            if (name == comp_name && field_name == "tail") {
                comp["tail"]["size"] = tail_sz + 1;
            } else if (tail_off >= insert_pos) {
                comp["tail"]["offset"] = tail_off + 1;
            }
        }
    }
    metadata->Set(vsag::CHUNKED_LAYOUT_KEY, layout_json);
    auto new_footer = std::make_shared<vsag::Footer>(metadata);
    std::ostringstream footer_out(std::ios::out | std::ios::binary);
    vsag::IOStreamWriter footer_writer(footer_out);
    new_footer->Write(footer_writer);
    return body + footer_out.str();
}

}  // namespace

TEST_CASE("HGraph parallel restore rejects marked snapshots without a valid count",
          "[ut][hgraph][serialize][parallel_deserialize][remove]") {
    auto data = MakeTestData(8, 96);
    auto params = MakeHGraphJson();
    params["graph_type"].SetString("nsw");
    params["use_mci"].SetBool(false);
    auto index = MakeHGraphIndex(MakeCommonParam(data.dim), params);
    REQUIRE(index->Build(MakeDataset(data)).has_value());
    REQUIRE(index->Remove({0}, vsag::RemoveMode::MARK_REMOVE).value() == 1);
    BufferSerializeWriter writer;
    REQUIRE(index->Serialize(writer, 512).has_value());

    for (bool missing : {true, false}) {
        CAPTURE(missing);
        auto bytes = RewriteFooterMetadata(writer.buffer_, [missing](vsag::MetadataPtr& meta) {
            auto info = meta->Get(vsag::BASIC_INFO);
            if (missing) {
                info.Erase("total_count");
            } else {
                info["total_count"].SetString("invalid");
            }
            meta->Set(vsag::BASIC_INFO, info);
        });
        PlainMemoryReader reader(std::move(bytes));
        auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, MakeThreadPool(4)), params);
        const auto result = loaded->ParallelDeserialize(reader);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
    }
}

TEST_CASE(
    "HGraph Serialize coverage: GetMemoryUsageDetail, v0.14 guardrails, and basic_info errors",
    "[ut][hgraph][serialize][coverage]") {
    auto data = MakeTestData(4, 8, /*with_duplicates=*/true);

    SECTION("GetMemoryUsageDetail reports all enabled components") {
        auto common = MakeCommonParam(data.dim);
        common.extra_info_size_ = 4;
        auto json = MakeSq8ReorderHGraphJson();
        json["store_raw_vector"].SetBool(true);
        json["use_conjugate_graph"].SetBool(true);
        json["support_duplicate"].SetBool(true);
        json["deduplicate_storage"].SetBool(true);
        auto index = MakeHGraphIndex(common, json);
        std::vector<char> extra(static_cast<uint64_t>(data.count) * 4, 'e');
        auto ds = MakeDataset(data);
        ds->ExtraInfoSize(4)->ExtraInfos(extra.data());
        REQUIRE(index->Build(ds).has_value());

        auto detail = index->GetMemoryUsageDetail();
        REQUIRE(detail.count("pipnn_build_cache") == 1);
        REQUIRE(detail.count("neighbors_mutex") == 1);
        REQUIRE(detail.count("pool") == 1);
        REQUIRE(detail.count("label_table") == 1);
        REQUIRE(detail.count("basic_flatten_codes") == 1);
        REQUIRE(detail.count("code_slot_map") == 1);
        REQUIRE(detail.count("bottom_graph") == 1);
        REQUIRE(detail.count("route_graph") == 1);
        REQUIRE(detail.count("high_precise_codes") == 1);
        REQUIRE(detail.count("extra_infos") == 1);
        REQUIRE(detail.count("conjugate_graph") == 1);

        // Separate raw_vector storage is created when use_reorder=false and store_raw_vector=true.
        auto rv_json = MakeHGraphJson();
        rv_json["base_quantization_type"].SetString("sq8");
        rv_json["store_raw_vector"].SetBool(true);
        auto rv_index = MakeHGraphIndex(MakeCommonParam(data.dim), rv_json);
        REQUIRE(rv_index->Build(MakeDataset(data)).has_value());
        auto rv_detail = rv_index->GetMemoryUsageDetail();
        REQUIRE(rv_detail.count("raw_vector") == 1);
    }

    SECTION("v0.14 legacy format guardrails and valid roundtrip") {
        // Reject conjugate graph in v0.14
        {
            auto common = MakeCommonParam(data.dim);
            common.use_old_serial_format_ = true;
            auto index = MakeHGraphIndex(common, MakeConjugateHGraphJson());
            REQUIRE(index->Build(MakeDataset(data)).has_value());
            std::ostringstream oss(std::ios::binary);
            auto res = index->Serialize(oss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        }

        // Reject dedup storage in v0.14
        {
            auto common = MakeCommonParam(data.dim);
            common.use_old_serial_format_ = true;
            auto index = MakeHGraphIndex(common, MakeDedupHGraphJson());
            REQUIRE(index->Build(MakeDataset(data)).has_value());
            std::ostringstream oss(std::ios::binary);
            auto res = index->Serialize(oss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }

        // Reject chunked serialize in v0.14
        {
            auto common = MakeCommonParam(data.dim);
            common.use_old_serial_format_ = true;
            auto index = MakeHGraphIndex(common, MakeHGraphJson());
            REQUIRE(index->Build(MakeDataset(data)).has_value());
            BufferSerializeWriter writer;
            auto res = index->Serialize(writer, 4096);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }

        // Valid v0.14 serialize + deserialize roundtrip with reorder + extra_info
        {
            auto common = MakeCommonParam(data.dim);
            common.use_old_serial_format_ = true;
            common.extra_info_size_ = 4;
            auto json = MakeSq8ReorderHGraphJson();
            auto index = MakeHGraphIndex(common, json);
            std::vector<char> extra(static_cast<uint64_t>(data.count) * 4, 'z');
            auto ds = MakeDataset(data);
            ds->ExtraInfoSize(4)->ExtraInfos(extra.data());
            REQUIRE(index->Build(ds).has_value());

            std::ostringstream oss(std::ios::binary);
            REQUIRE(index->Serialize(oss).has_value());
            const std::string bytes = oss.str();

            auto loaded = MakeHGraphIndex(common, json);
            std::istringstream iss(bytes, std::ios::binary);
            REQUIRE(loaded->Deserialize(iss).has_value());
            REQUIRE(loaded->GetNumElements() == data.count);

            // Dedup target rejects v0.14 blob
            auto dedup_target = MakeHGraphIndex(MakeCommonParam(data.dim), MakeDedupHGraphJson());
            std::istringstream iss_dedup(bytes, std::ios::binary);
            REQUIRE_FALSE(dedup_target->Deserialize(iss_dedup).has_value());
        }
    }

    SECTION("deserialize_basic_info bounds/param errors and non-chunked compressed rejection") {
        auto common = MakeCommonParam(data.dim);
        auto index = MakeHGraphIndex(common, MakeHGraphJson());
        REQUIRE(index->Build(MakeDataset(data)).has_value());

        // Compressed chunked layout rejected by non-chunked Deserialize(istream)
        {
            FrameSerializeWriter writer;
            REQUIRE(index->Serialize(writer, 4096).has_value());
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), MakeHGraphJson());
            std::istringstream iss(writer.buffer_, std::ios::binary);
            auto res = loaded->Deserialize(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        }

        std::ostringstream oss(std::ios::binary);
        REQUIRE(index->Serialize(oss).has_value());
        const std::string plain_bytes = oss.str();

        // max_capacity > InnerIdType::max()
        {
            auto bad = RewriteFooterMetadata(plain_bytes, [](vsag::MetadataPtr& meta) {
                auto bi = meta->Get(vsag::BASIC_INFO);
                bi["max_capacity"].SetUint64(
                    static_cast<uint64_t>(std::numeric_limits<vsag::InnerIdType>::max()) + 1ULL);
                meta->Set(vsag::BASIC_INFO, bi);
            });
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), MakeHGraphJson());
            std::istringstream iss(bad, std::ios::binary);
            auto res = loaded->Deserialize(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // total_count > max_capacity
        {
            auto bad = RewriteFooterMetadata(plain_bytes, [](vsag::MetadataPtr& meta) {
                auto bi = meta->Get(vsag::BASIC_INFO);
                auto cap = bi["max_capacity"].GetUint64();
                bi["total_count"].SetUint64(cap + 10);
                meta->Set(vsag::BASIC_INFO, bi);
            });
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), MakeHGraphJson());
            std::istringstream iss(bad, std::ios::binary);
            auto res = loaded->Deserialize(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // Incompatible INDEX_PARAM
        {
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), MakeSq8ReorderHGraphJson());
            std::istringstream iss(plain_bytes, std::ios::binary);
            auto res = loaded->Deserialize(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }
    }
}

TEST_CASE("HGraph streaming serialization error paths and PayloadChecksumStreamReader",
          "[ut][hgraph][streaming][coverage]") {
    auto data = MakeTestData(4, 8);

    SECTION(
        "Unknown blocks, unsupported versions, missing/unexpected blocks, and conjugate mismatch") {
        auto common = MakeCommonParam(data.dim);
        auto json = MakeSq8ReorderHGraphJson();
        json["store_raw_vector"].SetBool(true);
        auto index = MakeHGraphIndex(common, json);
        REQUIRE(index->Build(MakeDataset(data)).has_value());

        std::ostringstream oss(std::ios::binary);
        REQUIRE(index->SerializeStreaming(oss).has_value());
        const std::string bytes = oss.str();

        const auto end_blk =
            vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::SECTION_END);

        // Unknown non-critical block is skipped cleanly
        {
            std::ostringstream blk_oss(std::ios::binary);
            vsag::IOStreamWriter bw(blk_oss);
            vsag::WriteStreamingBlock(
                bw, 9998U, false, [](vsag::StreamWriter& w) { w.Write("1234", 4); });
            std::string mutated = bytes.substr(0, end_blk.header_offset) + blk_oss.str() +
                                  bytes.substr(end_blk.header_offset);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), json);
            std::istringstream iss(mutated, std::ios::binary);
            REQUIRE(loaded->DeserializeStreaming(iss).has_value());
            REQUIRE(loaded->GetNumElements() == data.count);
        }

        // Unknown critical block fails with UNSUPPORTED_INDEX_OPERATION
        {
            std::ostringstream blk_oss(std::ios::binary);
            vsag::IOStreamWriter bw(blk_oss);
            vsag::WriteStreamingBlock(
                bw, 9999U, true, [](vsag::StreamWriter& w) { w.Write("1234", 4); });
            std::string mutated = bytes.substr(0, end_blk.header_offset) + blk_oss.str() +
                                  bytes.substr(end_blk.header_offset);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), json);
            std::istringstream iss(mutated, std::ios::binary);
            auto res = loaded->DeserializeStreaming(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        }

        // Unsupported critical block version fails; unsupported non-critical version is skipped
        {
            auto bad_crit = vsag::test::SetStreamingBlockVersion(
                bytes, vsag::StreamSerializationTag::BASE_CODES, 99U);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), json);
            std::istringstream iss(bad_crit, std::ios::binary);
            auto res = loaded->DeserializeStreaming(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);

            // Append non-critical block with unsupported version 99 -> skipped
            std::ostringstream blk_oss(std::ios::binary);
            vsag::IOStreamWriter bw(blk_oss);
            vsag::StreamBlockHeader hdr;
            hdr.tag = static_cast<uint32_t>(vsag::StreamSerializationTag::EXTRA_INFO);
            hdr.block_version = 99U;
            hdr.flags = 0;
            hdr.value_len = 4;
            hdr.payload_checksum = vsag::StreamHeader::CalculateChecksum("abcd");
            vsag::StreamBlockHeader::Write(bw, hdr);
            bw.Write("abcd", 4);
            std::string with_nc_ver = bytes.substr(0, end_blk.header_offset) + blk_oss.str() +
                                      bytes.substr(end_blk.header_offset);
            auto loaded_ok = MakeHGraphIndex(MakeCommonParam(data.dim), json);
            std::istringstream iss_ok(with_nc_ver, std::ios::binary);
            REQUIRE(loaded_ok->DeserializeStreaming(iss_ok).has_value());
        }

        // Missing required/optional blocks
        for (const auto tag : {vsag::StreamSerializationTag::LABEL_TABLE,
                               vsag::StreamSerializationTag::HIGH_PRECISION_CODES}) {
            auto erased = vsag::test::EraseStreamingBlock(bytes, tag);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), json);
            std::istringstream iss(erased, std::ios::binary);
            auto res = loaded->DeserializeStreaming(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::READ_ERROR);
        }

        // Missing RAW_VECTOR block when store_raw_vector=true with use_reorder=false
        {
            auto rv_json = MakeHGraphJson();
            rv_json["base_quantization_type"].SetString("sq8");
            rv_json["store_raw_vector"].SetBool(true);
            auto rv_index = MakeHGraphIndex(MakeCommonParam(data.dim), rv_json);
            REQUIRE(rv_index->Build(MakeDataset(data)).has_value());
            std::ostringstream rv_oss(std::ios::binary);
            REQUIRE(rv_index->SerializeStreaming(rv_oss).has_value());
            auto erased_rv = vsag::test::EraseStreamingBlock(
                rv_oss.str(), vsag::StreamSerializationTag::RAW_VECTOR);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), rv_json);
            std::istringstream iss(erased_rv, std::ios::binary);
            auto res = loaded->DeserializeStreaming(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::READ_ERROR);
        }

        // Unexpected CODE_SLOT_MAP when dedup is off
        {
            std::ostringstream blk_oss(std::ios::binary);
            vsag::IOStreamWriter bw(blk_oss);
            vsag::WriteStreamingBlock(
                bw,
                static_cast<uint32_t>(vsag::StreamSerializationTag::CODE_SLOT_MAP),
                true,
                [](vsag::StreamWriter& w) { w.Write("1234", 4); });
            std::string with_csm = bytes.substr(0, end_blk.header_offset) + blk_oss.str() +
                                   bytes.substr(end_blk.header_offset);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), json);
            std::istringstream iss(with_csm, std::ios::binary);
            auto res = loaded->DeserializeStreaming(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // Unexpected CONJUGATE_GRAPH when conjugate graph is disabled
        {
            std::ostringstream blk_oss(std::ios::binary);
            vsag::IOStreamWriter bw(blk_oss);
            vsag::WriteStreamingBlock(
                bw,
                static_cast<uint32_t>(vsag::StreamSerializationTag::CONJUGATE_GRAPH),
                false,
                [](vsag::StreamWriter& w) { w.Write("1234", 4); });
            std::string with_cg = bytes.substr(0, end_blk.header_offset) + blk_oss.str() +
                                  bytes.substr(end_blk.header_offset);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim), json);
            std::istringstream iss(with_cg, std::ios::binary);
            auto res = loaded->DeserializeStreaming(iss);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }
    }

    SECTION(
        "PayloadChecksumStreamReader via streaming precise_reader: valid, null, size, bad CRC") {
        auto json = MakeSq8ReorderHGraphJson();
        auto index = MakeHGraphIndex(MakeCommonParam(data.dim), json);
        REQUIRE(index->Build(MakeDataset(data)).has_value());

        std::ostringstream oss(std::ios::binary);
        REQUIRE(index->SerializeStreaming(oss).has_value());
        const std::string bytes = oss.str();

        const auto hp_blk = vsag::test::FindStreamingBlock(
            bytes, vsag::StreamSerializationTag::HIGH_PRECISION_CODES);
        std::string hp_payload = bytes.substr(hp_blk.payload_offset, hp_blk.payload_size);

        // Valid streaming load with precise_reader + precise_io_type=reader_io
        // (exercises forward Seek + checksum_range + Validate)
        {
            auto reader = vsag::Factory::CreateReadFuncReader(
                [&](uint64_t offset, uint64_t len, void* dest) {
                    std::memcpy(dest, hp_payload.data() + offset, len);
                },
                hp_payload.size());
            vsag::LoadParameters lp;
            lp.Set(vsag::HGRAPH_PRECISE_IO_TYPE, "reader_io").SetReader("precise_reader", reader);
            std::istringstream iss(bytes, std::ios::binary);
            auto loaded = vsag::Index::Load(iss, lp);
            REQUIRE(loaded.has_value());
            REQUIRE(loaded.value()->GetNumElements() == data.count);
        }

        // Null precise_reader fails
        {
            vsag::LoadParameters lp;
            lp.Set(vsag::HGRAPH_PRECISE_IO_TYPE, "reader_io").SetReader("precise_reader", nullptr);
            std::istringstream iss(bytes, std::ios::binary);
            auto loaded = vsag::Index::Load(iss, lp);
            REQUIRE_FALSE(loaded.has_value());
            REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }

        // Size mismatch precise_reader fails
        {
            auto short_reader =
                vsag::Factory::CreateReadFuncReader([](uint64_t, uint64_t, void*) {}, 1);
            vsag::LoadParameters lp;
            lp.Set(vsag::HGRAPH_PRECISE_IO_TYPE, "reader_io")
                .SetReader("precise_reader", short_reader);
            std::istringstream iss(bytes, std::ios::binary);
            auto loaded = vsag::Index::Load(iss, lp);
            REQUIRE_FALSE(loaded.has_value());
            REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }

        // Bad CRC in precise_reader payload fails with INVALID_BINARY
        {
            std::string corrupt_hp = hp_payload;
            corrupt_hp.back() ^= static_cast<char>(0xFF);
            auto bad_reader = vsag::Factory::CreateReadFuncReader(
                [&](uint64_t offset, uint64_t len, void* dest) {
                    std::memcpy(dest, corrupt_hp.data() + offset, len);
                },
                corrupt_hp.size());
            vsag::LoadParameters lp;
            lp.Set(vsag::HGRAPH_PRECISE_IO_TYPE, "reader_io")
                .SetReader("precise_reader", bad_reader);
            std::istringstream iss(bytes, std::ios::binary);
            auto loaded = vsag::Index::Load(iss, lp);
            REQUIRE_FALSE(loaded.has_value());
            REQUIRE(loaded.error().type == vsag::ErrorType::INVALID_BINARY);
        }
    }
}

TEST_CASE("HGraph ParallelDeserialize coverage: manifest mismatches, reader_io, and probe paths",
          "[ut][hgraph][parallel_deserialize][coverage]") {
    auto data = MakeTestData(4, 8);
    auto pool = MakeThreadPool(2);

    SECTION("Manifest io_size, head size, and tail size mismatches are rejected") {
        auto index = MakeHGraphIndex(MakeCommonParam(data.dim), MakeHGraphJson());
        REQUIRE(index->Build(MakeDataset(data)).has_value());

        BufferSerializeWriter writer;
        REQUIRE(index->Serialize(writer, 64).has_value());
        const std::string plain = writer.buffer_;

        auto read_fn = [&plain](uint64_t off, uint64_t len, void* dest) {
            if (len > 0) {
                std::memcpy(dest, plain.data() + off, len);
            }
        };
        vsag::ReadFuncStreamReader fr(read_fn, 0, plain.size());
        auto footer = vsag::Footer::Parse(fr);
        REQUIRE(footer != nullptr);
        auto manifest =
            vsag::ChunkedManifest::FromJson(footer->GetMetadata()->Get(vsag::CHUNKED_LAYOUT_KEY));
        const vsag::ComponentManifestEntry* base_comp = nullptr;
        for (const auto& c : manifest.components_) {
            if (c.name == "base_codes" && c.granularity == vsag::ComponentGranularity::Byte) {
                base_comp = &c;
                break;
            }
        }
        REQUIRE(base_comp != nullptr);

        // io_size mismatch: corrupt the on-disk io_size field at the end of base_codes head
        {
            std::string bad = plain;
            const uint64_t io_size_off =
                base_comp->head_offset + base_comp->head_size - sizeof(uint64_t);
            uint64_t wrong_io_size = base_comp->io_size + 1;
            std::memcpy(bad.data() + io_size_off, &wrong_io_size, sizeof(wrong_io_size));
            PlainMemoryReader reader(bad);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeHGraphJson());
            auto res = loaded->ParallelDeserialize(reader);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // head size mismatch: insert 1 extra trailing byte into base_codes head
        {
            auto bad = InsertZeroByteIntoChunkedBody(
                plain, base_comp->head_offset + base_comp->head_size, "base_codes", "head");
            PlainMemoryReader reader(bad);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeHGraphJson());
            auto res = loaded->ParallelDeserialize(reader);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }

        // tail size mismatch: insert 1 extra trailing byte into base_codes tail
        {
            auto bad = InsertZeroByteIntoChunkedBody(
                plain, base_comp->tail_offset + base_comp->tail_size, "base_codes", "tail");
            PlainMemoryReader reader(bad);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeHGraphJson());
            auto res = loaded->ParallelDeserialize(reader);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_BINARY);
        }
    }

    SECTION("reader_io rejects compressed chunked layout and succeeds on uncompressed/probe") {
        auto json = MakeSq8ReorderHGraphJson();
        auto index = MakeHGraphIndex(MakeCommonParam(data.dim), json);
        REQUIRE(index->Build(MakeDataset(data)).has_value());

        auto reader_json = MakeSq8ReorderHGraphJson();
        reader_json["precise_io_type"].SetString("reader_io");

        // Compressed chunked layout + reader_io -> UNSUPPORTED_INDEX_OPERATION
        {
            FrameSerializeWriter writer;
            REQUIRE(index->Serialize(writer, 64).has_value());
            FrameMemoryReader reader(writer.buffer_);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), reader_json);
            auto res = loaded->ParallelDeserialize(reader);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        }

        // Uncompressed chunked layout + reader_io -> in-place fallback
        {
            BufferSerializeWriter writer;
            REQUIRE(index->Serialize(writer, 64).has_value());
            PlainMemoryReader reader(writer.buffer_);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), reader_json);
            REQUIRE(loaded->ParallelDeserialize(reader).has_value());
            REQUIRE(loaded->GetNumElements() == data.count);
        }

        // Probe path without layout + reader_io -> ReserveIO fallback
        {
            std::ostringstream oss(std::ios::binary);
            REQUIRE(index->Serialize(oss).has_value());
            PlainMemoryReader reader(oss.str());
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), reader_json);
            REQUIRE(loaded->ParallelDeserialize(reader).has_value());
            REQUIRE(loaded->GetNumElements() == data.count);
        }
    }

    SECTION("Seekable conjugate_graph frame early EOF and trailing bytes fail") {
        auto index = MakeHGraphIndex(MakeCommonParam(data.dim), MakeConjugateHGraphJson());
        REQUIRE(index->Build(MakeDataset(data)).has_value());
        auto q0 = vsag::Dataset::Make()
                      ->NumElements(1)
                      ->Dim(data.dim)
                      ->Float32Vectors(data.vectors.data())
                      ->Owner(false);
        auto fb = index->Feedback(q0, 1, R"({"hgraph":{"ef_search":16}})", data.ids.back());
        REQUIRE(fb.has_value());

        FrameSerializeWriter writer;
        REQUIRE(index->Serialize(writer, 64).has_value());

        auto read_fn = [&](uint64_t off, uint64_t len, void* dest) {
            if (len > 0) {
                std::memcpy(dest, writer.buffer_.data() + off, len);
            }
        };
        vsag::ReadFuncStreamReader fr(read_fn, 0, writer.buffer_.size());
        auto footer = vsag::Footer::Parse(fr);
        REQUIRE(footer != nullptr);
        auto manifest =
            vsag::ChunkedManifest::FromJson(footer->GetMetadata()->Get(vsag::CHUNKED_LAYOUT_KEY));
        uint64_t cg_offset = 0;
        bool found = false;
        for (const auto& c : manifest.components_) {
            if (c.name == "conjugate_graph") {
                cg_offset = c.offset;
                found = true;
                break;
            }
        }
        REQUIRE(found);

        CorruptingFrameReader short_reader(writer.buffer_, cg_offset, -1);
        auto loaded_short =
            MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeConjugateHGraphJson());
        REQUIRE_FALSE(loaded_short->ParallelDeserialize(short_reader).has_value());

        CorruptingFrameReader long_reader(writer.buffer_, cg_offset, 1);
        auto loaded_long =
            MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeConjugateHGraphJson());
        REQUIRE_FALSE(loaded_long->ParallelDeserialize(long_reader).has_value());
    }

    SECTION("deserialize_whole_component require_enabled failures") {
        auto index = MakeHGraphIndex(MakeCommonParam(data.dim), MakeHGraphJson());
        REQUIRE(index->Build(MakeDataset(data)).has_value());

        BufferSerializeWriter writer;
        REQUIRE(index->Serialize(writer, 4096).has_value());

        for (const std::string& comp_name :
             {"code_slot_map", "extra_infos", "attr_filter", "raw_vector", "mci_cliques"}) {
            auto tampered = RewriteFooterMetadata(writer.buffer_, [&](vsag::MetadataPtr& meta) {
                auto bi = meta->Get(vsag::BASIC_INFO);
                bi.Erase(vsag::INDEX_PARAM);
                meta->Set(vsag::BASIC_INFO, bi);
                auto layout = meta->Get(vsag::CHUNKED_LAYOUT_KEY);
                nlohmann::json extra_comp;
                extra_comp["name"] = comp_name;
                extra_comp["type"] = "whole";
                extra_comp["offset"] = 0;
                extra_comp["csize"] = 0;
                extra_comp["lsize"] = 0;
                layout.GetInnerJson()->at("components").push_back(std::move(extra_comp));
                meta->Set(vsag::CHUNKED_LAYOUT_KEY, layout);
            });
            PlainMemoryReader reader(tampered);
            auto loaded = MakeHGraphIndex(MakeCommonParam(data.dim, pool), MakeHGraphJson());
            auto res = loaded->ParallelDeserialize(reader);
            INFO(comp_name);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }
    }

    SECTION("parallel_deserialize_probe restores extra_info, attr_filter, and raw_vector") {
        auto common = MakeCommonParam(data.dim);
        common.extra_info_size_ = 4;
        auto json = MakeSq8ReorderHGraphJson();
        json["store_raw_vector"].SetBool(true);
        json["use_attribute_filter"].SetBool(true);
        auto index = MakeHGraphIndex(common, json);

        std::vector<char> extra(static_cast<uint64_t>(data.count) * 4, 'm');
        std::vector<vsag::AttributeSet> attrs(static_cast<uint64_t>(data.count));
        std::vector<std::unique_ptr<vsag::AttributeValue<int32_t>>> attr_vals;
        for (int64_t i = 0; i < data.count; ++i) {
            auto val = std::make_unique<vsag::AttributeValue<int32_t>>();
            val->name_ = "k";
            val->GetValue().push_back(static_cast<int32_t>(i % 2));
            attrs[static_cast<uint64_t>(i)].attrs_.push_back(val.get());
            attr_vals.push_back(std::move(val));
        }
        auto ds = MakeDataset(data);
        ds->ExtraInfoSize(4)->ExtraInfos(extra.data())->AttributeSets(attrs.data());
        REQUIRE(index->Build(ds).has_value());

        std::ostringstream oss(std::ios::binary);
        REQUIRE(index->Serialize(oss).has_value());
        PlainMemoryReader reader(oss.str());

        auto load_common = MakeCommonParam(data.dim, pool);
        load_common.extra_info_size_ = 4;
        auto loaded = MakeHGraphIndex(load_common, json);
        REQUIRE(loaded->ParallelDeserialize(reader).has_value());
        REQUIRE(loaded->GetNumElements() == data.count);
        RequireSameKnnResults(index, loaded, data);
    }
}
