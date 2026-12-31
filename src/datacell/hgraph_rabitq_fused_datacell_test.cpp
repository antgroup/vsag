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

#include "hgraph_rabitq_fused_datacell.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>

#include "impl/allocator/safe_allocator.h"
#include "io/memory_io/memory_io_parameter.h"
#include "query_context.h"
#include "simd/rabitq_lane.h"
#include "storage/serialization_template_test.h"
#include "unittest.h"
#include "utils/byte_buffer.h"

namespace vsag {

namespace {
class FaultingSupplement final : public FusedSupplementStorage {
public:
    static constexpr uint64_t STRIDE = 620;
    bool fail_write{false};
    mutable uint64_t reads{0};
    std::vector<uint8_t> bytes;

    void
    ResizeSupplement(InnerIdType capacity) override {
        bytes.resize(capacity * STRIDE);
    }
    void
    WriteSupplement(InnerIdType id, const uint8_t* code) override {
        auto* row = bytes.data() + id * STRIDE;
        if (fail_write) {
            std::memcpy(row, code, STRIDE / 2);
            throw std::runtime_error("injected partial write");
        }
        std::memcpy(row, code, STRIDE);
    }
    void
    ReadSupplements(const InnerIdType* ids, uint64_t count, uint8_t* codes) const override {
        ++reads;
        for (uint64_t i = 0; i < count; ++i) {
            std::memcpy(codes + i * STRIDE, bytes.data() + ids[i] * STRIDE, STRIDE);
        }
    }
    void
    SerializeSupplement(StreamWriter& writer) override {
        StreamWriter::WriteObj(writer, static_cast<uint64_t>(bytes.size()));
        writer.Write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    void
    DeserializeSupplement(StreamReader& reader, uint64_t expected) override {
        uint64_t actual = 0;
        StreamReader::ReadObj(reader, actual);
        REQUIRE(actual == expected);
        bytes.resize(expected);
        reader.Read(reinterpret_cast<char*>(bytes.data()), expected);
    }
    bool
    SupplementInMemory() const override {
        return false;
    }
};
}  // namespace

TEST_CASE("Ginger PCA preserves empty cells and rejects invalid axes and dimensions",
          "[ut][ginger_pca][HGraphRaBitQFusedDataCell]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = 512;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    auto param = std::make_shared<GraphDataCellParameter>();
    param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    param->max_degree_ = 32;
    param->init_max_capacity_ = 2;
    const uint64_t requested = GENERATE(0, 31);
    const auto make = [&] {
        return std::make_shared<HGraphRaBitQFusedDataCell>(param,
                                                           272,
                                                           FaultingSupplement::STRIDE,
                                                           common,
                                                           std::make_shared<FaultingSupplement>(),
                                                           false,
                                                           requested,
                                                           0,
                                                           true);
    };
    auto graph = make();
    auto serialize = [&] {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        graph->Serialize(writer);
        CHECK(graph->CalcSerializeSize() == stream.str().size());
        return stream.str();
    };
    auto load = [&](const std::string& wire) {
        auto copy = make();
        std::stringstream stream(wire);
        IOStreamReader reader(stream);
        copy->Deserialize(reader);
        return copy;
    };
    const auto empty = serialize();
    graph = load(empty);
    CHECK(graph->PcaCodec() == nullptr);
    CHECK(graph->PcaDim() == requested);
    const auto estimate = graph->EstimatedRecordSize();
    const auto model_estimate = graph->EstimatedPcaModelBytes();
    std::vector<float> rows(2 * common.dim_, 0.0F);
    rows[0] = 1;
    graph->TrainPca(rows.data(), 2);
    CHECK(graph->RecordSize() <= estimate);
    CHECK(graph->PcaModelBytes() <= model_estimate);
    const auto valid = serialize();
    const auto dim = requested == 0 ? 112 : requested;
    REQUIRE(load(valid)->PcaDim() == dim);
    // GraphInterface header, payload version, dimension, then packed axes.
    const auto offset = 3 * sizeof(uint32_t) + sizeof(uint32_t);
    uint64_t actual = 0;
    std::memcpy(&actual, valid.data() + offset, sizeof(actual));
    REQUIRE(actual == dim);
    auto invalid = valid;
    const uint64_t wrong = dim + 1;
    std::memcpy(invalid.data() + offset, &wrong, sizeof(wrong));
    CHECK_THROWS(load(invalid));
    invalid = valid;
    const float bad_scale = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(
        invalid.data() + offset + sizeof(actual) + sizeof(float), &bad_scale, sizeof(float));
    CHECK_THROWS(load(invalid));
    CHECK_THROWS(load(valid.substr(0, offset + sizeof(actual) + 4)));
}

TEST_CASE("Ginger PCA separates navigation blocks and preserves interleaved records",
          "[ut][ginger_pca][HGraphRaBitQFusedDataCell]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = 512;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    auto param = std::make_shared<GraphDataCellParameter>();
    param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    param->max_degree_ = 8;
    param->init_max_capacity_ = 3;
    const bool lane_packed = GENERATE(false, true);
    auto cold = std::make_shared<FaultingSupplement>();
    HGraphRaBitQFusedDataCell graph(
        param, 208, cold->STRIDE, common, cold, lane_packed, 31, 0, true);
    std::vector<float> rows(2 * common.dim_, 0.0F);
    rows[0] = 1;
    rows[common.dim_ + 1] = 2;
    graph.TrainPca(rows.data(), 2);
    const auto primary = graph.PrimaryRecordSize();
    const auto stride = graph.RecordSize();
    REQUIRE(stride == primary + 64);
    REQUIRE(graph.PcaCode(1) == graph.PcaCode(0) + 64);
    REQUIRE(graph.GetNodeRecord(1) == graph.GetNodeRecord(0) + primary);

    std::vector<uint8_t> filter(208, 0x5a);
    std::vector<uint8_t> extra(cold->STRIDE, 0xa5);
    for (InnerIdType i = 0; i < 2; ++i) {
        graph.SetNodeCodes(
            i, 100 + i, i, filter.data(), extra.data(), false, rows.data() + i * common.dim_);
        graph.InsertNeighborsById(i, Vector<InnerIdType>(common.allocator_.get()));
    }
    const auto save = [](auto& cell) {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        cell.Serialize(writer);
        CHECK(cell.CalcSerializeSize() == stream.str().size());
        return stream.str();
    };
    auto wire = save(graph);
    const auto first = wire.size() - cold->bytes.size() - sizeof(uint64_t) - 3 * stride;
    for (InnerIdType i = 0; i < 2; ++i) {
        const auto* record = wire.data() + first + i * stride;
        CHECK(std::memcmp(record + primary, graph.PcaCode(i), 64) == 0);
        CHECK(std::memcmp(record + graph.OneBitOffset(), filter.data(), filter.size()) == 0);
    }
    // Padding in the last unpublished row must survive deserialization, too.
    wire[first + 3 * stride - 1] = 0x31;
    std::stringstream input(wire);
    IOStreamReader reader(input);
    graph.Deserialize(reader);
    CHECK(save(graph) == wire);

    const auto* code = graph.PcaCode(0);
    const auto* record = graph.GetNodeRecord(0);
    constexpr InnerIdType last = 32768;
    graph.Resize(last + 1);
    REQUIRE(graph.PcaCode(0) == code);
    REQUIRE(graph.GetNodeRecord(0) == record);
    graph.SetNodeCodes(last, 200, 0, filter.data(), extra.data(), false, rows.data());
    CHECK(std::memcmp(graph.PcaCode(last), code, 64) == 0);
    cold->fail_write = true;
    REQUIRE_THROWS(graph.SetNodeCodes(
        0, 300, 1, filter.data(), extra.data(), true, rows.data() + common.dim_));
    CHECK(std::memcmp(graph.PcaCode(last), code, 64) == 0);
    CHECK(graph.GetLabel(record) == 100);
}

TEST_CASE("Fused supplement IO carries sub-millisecond reads across batches",
          "[ut][external_supplement][HGraphRaBitQFusedDataCell]") {
    SearchMetrics metrics;
    metrics.base.AddFusedSupplementRead(3, 700000);
    CHECK(metrics.base.io_time_ms.load() == 0);
    metrics.base.AddFusedSupplementRead(2, 600000);
    CHECK(metrics.base.io_time_ms.load() == 1);
    metrics.base.AddFusedSupplementRead(1, 2700000);
    auto snapshot = std::move(metrics).Snapshot();
    CHECK(snapshot.io_cnt == 6);
    CHECK(snapshot.io_time_ms == 4);
}

TEST_CASE("External fused records keep published bytes across a partial supplement write",
          "[ut][external_supplement][HGraphRaBitQFusedDataCell]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = 960;
    auto param = std::make_shared<GraphDataCellParameter>();
    param->max_degree_ = 64;
    param->init_max_capacity_ = 4;
    auto cold = std::make_shared<FaultingSupplement>();
    const bool packed = GENERATE(false, true);
    HGraphRaBitQFusedDataCell graph(param, 376, cold->STRIDE, common, cold, packed);
    REQUIRE(graph.UsesLanePacking() == (packed and CanUseRaBitQLane(common.dim_)));
    std::vector<uint8_t> filter(376, 5), old(cold->STRIDE, 1), next(cold->STRIDE, 2);
    graph.SetNodeCodes(1, 42, 3, filter.data(), old.data());
    REQUIRE(graph.RecordSize() == 704);
    REQUIRE(graph.GetCodeView(1).supplement_code == nullptr);
    REQUIRE(graph.GetNodeView(1).supplement_code == nullptr);
    graph.PrefetchFusedCodes(1, true);
    REQUIRE(cold->reads == 0);
    cold->fail_write = true;
    REQUIRE_THROWS(graph.SetNodeCodes(1, 43, 4, filter.data(), next.data(), true));
    REQUIRE(graph.GetLabel(graph.GetNodeRecord(1)) == 42);
    auto saved = graph.GetFullCodeView(1);
    REQUIRE(saved.cluster_id == 3);
    REQUIRE(std::memcmp(saved.one_bit_code, filter.data(), filter.size()) == 0);
    REQUIRE(std::memcmp(saved.supplement_code, old.data(), old.size()) == 0);

    // Row 1 is restored from the in-memory backup, only the surrounding rows use the backend.
    SearchStatistics stats;
    QueryContext ctx{.stats = &stats};
    const InnerIdType ids[] = {0, 1, 2};
    std::vector<uint8_t> rows(3 * cold->STRIDE);
    const auto before = cold->reads;
    graph.ReadSupplements(ids, 3, rows.data(), &ctx);
    CHECK(stats.io_cnt.load() == 2);
    CHECK(cold->reads == before + 2);
    CHECK(std::memcmp(rows.data() + cold->STRIDE, old.data(), old.size()) == 0);
    graph.ReadSupplements(ids + 1, 1, rows.data(), &ctx);
    CHECK(stats.io_cnt.load() == 2);
    CHECK(cold->reads == before + 2);

    auto other = std::make_shared<FaultingSupplement>();
    HGraphRaBitQFusedDataCell restored(param, 376, other->STRIDE, common, other);
    test_serializion(graph, restored);
    auto recovered = restored.GetFullCodeView(1);
    REQUIRE(std::memcmp(recovered.one_bit_code, filter.data(), filter.size()) == 0);
    REQUIRE(std::memcmp(recovered.supplement_code, old.data(), old.size()) == 0);
    cold->fail_write = false;
    graph.SetNodeCodes(1, 43, 4, filter.data(), next.data(), true);
    auto updated = graph.GetFullCodeView(1);
    REQUIRE(updated.cluster_id == 4);
    REQUIRE(std::memcmp(updated.supplement_code, next.data(), next.size()) == 0);
}

TEST_CASE("External fused adjacency uses every configured neighbor slot",
          "[ut][external_supplement][HGraphRaBitQFusedDataCell]") {
    constexpr uint32_t degree = 257;
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = 64;
    auto param = std::make_shared<GraphDataCellParameter>();
    param->max_degree_ = degree;
    param->init_max_capacity_ = degree + 1;
    auto cold = std::make_shared<FaultingSupplement>();
    std::vector<uint8_t> filter(32, 0x5A), supplement(cold->STRIDE, 0xA5);
    HGraphRaBitQFusedDataCell graph(param, filter.size(), cold->STRIDE, common, cold);
    graph.SetNodeCodes(degree, 12345, 7, filter.data(), supplement.data());
    Vector<InnerIdType> neighbors(degree, 0, common.allocator_.get());
    std::iota(neighbors.begin(), neighbors.end(), InnerIdType{0});
    graph.InsertNeighborsById(degree, neighbors);
    auto overflow = neighbors;
    overflow.push_back(degree);
    REQUIRE_THROWS(graph.InsertNeighborsById(degree, overflow));

    auto other = std::make_shared<FaultingSupplement>();
    HGraphRaBitQFusedDataCell restored(param, filter.size(), other->STRIDE, common, other);
    test_serializion(graph, restored);
    Vector<InnerIdType> actual(common.allocator_.get());
    restored.GetNeighbors(degree, actual);
    REQUIRE(actual == neighbors);
    REQUIRE(restored.GetLabel(restored.GetNodeRecord(degree)) == 12345);
    const auto view = restored.GetFullCodeView(degree);
    REQUIRE(view.cluster_id == 7);
    REQUIRE(std::memcmp(view.one_bit_code, filter.data(), filter.size()) == 0);
    REQUIRE(std::memcmp(view.supplement_code, supplement.data(), supplement.size()) == 0);

    REQUIRE(restored.GetNeighborView(degree, nullptr).second == degree);
    // Simulate a damaged inline count after loading a valid record.
    const uint32_t corrupt_count = degree + 1;
    auto* record = const_cast<uint8_t*>(restored.GetNodeRecord(degree));
    std::memcpy(record, &corrupt_count, sizeof(corrupt_count));
    CHECK_THROWS(restored.GetNeighborView(degree, nullptr));
    CHECK_THROWS(restored.GetNodeView(degree));
}

TEST_CASE("External fused code visits read only the requested supplement batches",
          "[ut][external_supplement][HGraphRaBitQFusedDataCell]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = 960;
    auto param = std::make_shared<GraphDataCellParameter>();
    param->max_degree_ = 64;
    param->init_max_capacity_ = 3;
    auto cold = std::make_shared<FaultingSupplement>();
    const bool packed = GENERATE(false, true);
    HGraphRaBitQFusedDataCell graph(param, 376, cold->STRIDE, common, cold, packed);
    REQUIRE(graph.UsesLanePacking() == (packed and CanUseRaBitQLane(common.dim_)));
    for (InnerIdType id = 0; id < 3; ++id) {
        std::vector<uint8_t> filter(376, id + 1), supplement(cold->STRIDE, id + 4);
        graph.SetNodeCodes(id, id, id, filter.data(), supplement.data());
    }
    const auto batch = graph.SupplementBatchSize(1000);
    REQUIRE(batch > 1);
    std::vector<InnerIdType> ids(batch + 1);
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = 2 - i % 3;
    }
    for (bool full : {false, true}) {
        uint64_t visited = 0;
        graph.VisitCodeViews(ids.data(),
                             ids.size(),
                             full,
                             common.allocator_.get(),
                             [&](uint64_t i, const auto& code) {
                                 REQUIRE(i == visited);
                                 ++visited;
                                 REQUIRE(code.cluster_id == ids[i]);
                                 REQUIRE(code.one_bit_code[0] == ids[i] + 1);
                                 if (full) {
                                     REQUIRE(code.supplement_code[cold->STRIDE - 1] == ids[i] + 4);
                                 } else {
                                     REQUIRE(code.supplement_code == nullptr);
                                 }
                             });
        REQUIRE(visited == ids.size());
        REQUIRE(cold->reads == (full ? 2 : 0));
    }
}

TEST_CASE("Fused batched views preserve inline and owned external codes",
          "[ut][HGraphRaBitQFusedDataCell]") {
    const bool external = GENERATE(false, true);
    const bool prefetch = GENERATE(false, true);
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = 960;
    auto param = std::make_shared<GraphDataCellParameter>();
    param->max_degree_ = 64;
    param->init_max_capacity_ = 70;
    auto cold = external ? std::make_shared<FaultingSupplement>() : nullptr;
    const bool packed = GENERATE(false, true);
    HGraphRaBitQFusedDataCell graph(param, 376, FaultingSupplement::STRIDE, common, cold, packed);
    for (InnerIdType id = 0; id < 70; ++id) {
        std::vector<uint8_t> filter(376, id + 1);
        std::vector<uint8_t> supplement(FaultingSupplement::STRIDE, id + 2);
        graph.SetNodeCodes(id, id, id % K_FUSED_CLUSTER_COUNT, filter.data(), supplement.data());
    }
    for (uint64_t count : {0U, 1U, 3U, 4U, 63U, 64U, 65U, 70U}) {
        CAPTURE(external, prefetch, count);
        std::vector<InnerIdType> ids(count);
        std::vector<RaBitQFusedCodeView> views(count);
        for (uint64_t i = 0; i < count; ++i) {
            ids[i] = (i * 37) % 69;  // Include unordered and repeated IDs.
            views[i].owned_supplement = std::make_shared<ByteBuffer>(1, common.allocator_.get());
        }
        REQUIRE(graph.GetFusedCodeViews(ids.data(), count, views.data(), prefetch));
        for (uint64_t i = 0; i < count; ++i) {
            REQUIRE(views[i].cluster_id == ids[i] % K_FUSED_CLUSTER_COUNT);
            REQUIRE(views[i].one_bit_code[0] == ids[i] + 1);
            REQUIRE(views[i].one_bit_code[375] == ids[i] + 1);
            REQUIRE(views[i].supplement_code[FaultingSupplement::STRIDE - 1] == ids[i] + 2);
            REQUIRE(static_cast<bool>(views[i].owned_supplement) == external);
        }
        if (graph.UsesLanePacking() and count > 1) {
            REQUIRE(views[0].owned_filter == views[1].owned_filter);
            auto retained = views[1];
            views.clear();
            REQUIRE(retained.one_bit_code[0] == ids[1] + 1);
            REQUIRE(retained.supplement_code[0] == ids[1] + 2);
        }
    }
    const InnerIdType invalid = graph.Capacity();
    RaBitQFusedCodeView view;
    REQUIRE_FALSE(graph.GetFusedCodeViews(&invalid, 1, &view, prefetch));
}

TEST_CASE("HGraph RaBitQ fused node layout and serialization", "[ut][HGraphRaBitQFusedDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = 960;

    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 32;
    graph_param->init_max_capacity_ = 8;

    constexpr uint64_t one_bit_size = 132;
    constexpr uint64_t supplement_size = 860;
    auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
        graph_param, one_bit_size, supplement_size, common_param);

    REQUIRE(reinterpret_cast<uintptr_t>(graph->GetNodeRecord(0)) % 64 == 0);
    REQUIRE(graph->NeighborsOffset() == 4);
    REQUIRE(graph->ClusterIdOffset() == 132);
    REQUIRE(graph->LabelOffset() == 136);
    REQUIRE(graph->OneBitOffset() == 144);
    REQUIRE(graph->SupplementOffset() == 276);
    REQUIRE(graph->RecordSize() == 1152);

    Vector<uint8_t> one_bit(one_bit_size, 0x5A, allocator.get());
    Vector<uint8_t> supplement(supplement_size, 0xA5, allocator.get());
    graph->SetNodeCodes(0, 42, 7, one_bit.data(), supplement.data());
    Vector<InnerIdType> neighbors({1, 2, 3}, allocator.get());
    Vector<InnerIdType> empty_neighbors(allocator.get());
    graph->InsertNeighborsById(0, neighbors);
    graph->InsertNeighborsById(1, empty_neighbors);
    graph->InsertNeighborsById(2, empty_neighbors);
    graph->InsertNeighborsById(3, empty_neighbors);
    const auto [row, count] = graph->GetNeighborView(0, nullptr);
    REQUIRE(count == neighbors.size());
    CHECK(row == graph->GetNeighborData(graph->GetNodeRecord(0)));
    CHECK(std::equal(neighbors.begin(), neighbors.end(), row));
    CHECK(graph->GetNeighborView(1, nullptr).second == 0);

    const auto* record = graph->GetNodeRecord(0);
    REQUIRE(graph->GetLabel(record) == 42);
    REQUIRE(graph->GetClusterId(record) == 7);
    REQUIRE(std::memcmp(graph->GetOneBitCode(record), one_bit.data(), one_bit_size) == 0);
    REQUIRE(std::memcmp(graph->GetSupplementCode(record), supplement.data(), supplement_size) == 0);

    auto restored = std::make_shared<HGraphRaBitQFusedDataCell>(
        graph_param, one_bit_size, supplement_size, common_param);
    test_serializion(*graph, *restored);
    REQUIRE(restored->CodecModel().empty());
    const auto* restored_record = restored->GetNodeRecord(0);
    REQUIRE(restored->GetLabel(restored_record) == 42);
    REQUIRE(restored->GetClusterId(restored_record) == 7);
    REQUIRE(std::memcmp(restored->GetOneBitCode(restored_record), one_bit.data(), one_bit_size) ==
            0);
    REQUIRE(std::memcmp(restored->GetSupplementCode(restored_record),
                        supplement.data(),
                        supplement_size) == 0);

    graph->Resize(16);
    REQUIRE(graph->MaxCapacity() == 16);
    REQUIRE(graph->GetLabel(graph->GetNodeRecord(0)) == 42);
    graph->Resize(2);
    REQUIRE(graph->MaxCapacity() == 16);
    graph->SetLabel(0, 84);
    REQUIRE(graph->GetLabel(graph->GetNodeRecord(0)) == 84);
    REQUIRE_NOTHROW(graph->Resize(32));
    REQUIRE_NOTHROW(graph->InsertNeighborsById(0, neighbors));
    REQUIRE_NOTHROW(graph->SetFusedCodes(0, 7, one_bit.data(), supplement.data()));
}

TEST_CASE("HGraph RaBitQ fused deserialize validates its wire layout",
          "[ut][HGraphRaBitQFusedDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = 8;

    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 32;
    graph_param->init_max_capacity_ = 8;

    constexpr uint64_t one_bit_size = 16;
    constexpr uint64_t supplement_size = 16;
    auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
        graph_param, one_bit_size, supplement_size, common_param);
    const uint64_t expected_codec_model_size =
        16 + 16 * static_cast<uint64_t>(common_param.dim_) * sizeof(float);
    graph->SetCodecModel(std::string(expected_codec_model_size, '\0'));
    Vector<InnerIdType> empty_neighbors(allocator.get());
    graph->InsertNeighborsById(0, empty_neighbors);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    graph->Serialize(writer);
    const auto payload = stream.str();

    uint64_t cursor = sizeof(std::atomic<InnerIdType>);
    const uint64_t capacity_offset = cursor;
    cursor += sizeof(InnerIdType);
    cursor += sizeof(uint32_t);  // maximum degree
    const uint64_t version_offset = cursor;
    cursor += sizeof(uint32_t);
    const uint64_t record_size_offset = cursor;
    cursor += sizeof(uint64_t);
    cursor += sizeof(uint64_t);  // neighbors offset
    cursor += sizeof(uint64_t);  // cluster id offset
    cursor += sizeof(uint64_t);  // label offset
    cursor += sizeof(uint64_t);  // one-bit offset
    const uint64_t supplement_offset_offset = cursor;
    cursor += sizeof(uint64_t);
    const uint64_t one_bit_size_offset = cursor;
    cursor += sizeof(uint64_t);
    cursor += sizeof(uint64_t);  // supplement code size
    const uint64_t codec_model_size_offset = cursor;

    uint64_t codec_model_size = 0;
    std::memcpy(
        &codec_model_size, payload.data() + codec_model_size_offset, sizeof(codec_model_size));
    const uint64_t payload_size_offset =
        codec_model_size_offset + sizeof(codec_model_size) + codec_model_size;

    auto overwrite = [](std::string value, uint64_t offset, const auto& replacement) {
        std::memcpy(value.data() + offset, &replacement, sizeof(replacement));
        return value;
    };
    auto require_rejected = [&](const std::string& value) {
        auto restored = std::make_shared<HGraphRaBitQFusedDataCell>(
            graph_param, one_bit_size, supplement_size, common_param);
        std::stringstream malformed_stream(value);
        IOStreamReader reader(malformed_stream);
        REQUIRE_THROWS(restored->Deserialize(reader));
    };

    SECTION("serialization version") {
        require_rejected(overwrite(payload, version_offset, uint32_t{1}));
    }

    SECTION("non-monotonic code offsets") {
        require_rejected(overwrite(payload, supplement_offset_offset, uint64_t{0}));
    }

    SECTION("cache-line record stride") {
        require_rejected(overwrite(payload, record_size_offset, graph->RecordSize() + 1));
    }

    SECTION("code size") {
        require_rejected(overwrite(payload, one_bit_size_offset, one_bit_size + 1));
    }

    SECTION("capacity times stride overflow") {
        constexpr uint64_t largest_aligned_stride = std::numeric_limits<uint64_t>::max() - 63;
        require_rejected(overwrite(payload, record_size_offset, largest_aligned_stride));
    }

    SECTION("payload byte count") {
        require_rejected(overwrite(payload, payload_size_offset, uint64_t{0}));
    }

    SECTION("codec model length is bounded before allocation") {
        require_rejected(
            overwrite(payload, codec_model_size_offset, std::numeric_limits<uint64_t>::max()));
    }

    SECTION("node payload is bounded before allocation") {
        constexpr InnerIdType large_capacity = std::numeric_limits<InnerIdType>::max();
        auto malformed = overwrite(payload, capacity_offset, large_capacity);
        const uint64_t declared_bytes = static_cast<uint64_t>(large_capacity) * graph->RecordSize();
        malformed = overwrite(malformed, payload_size_offset, declared_bytes);
        require_rejected(malformed);
    }

    SECTION("count exceeds capacity") {
        require_rejected(overwrite(payload, capacity_offset, InnerIdType{0}));
    }

    SECTION("constructor maximum degree") {
        graph_param->max_degree_ = 31;
        require_rejected(payload);
    }

    SECTION("constructor rejects zero degree") {
        graph_param->max_degree_ = 0;
        REQUIRE_THROWS(std::make_shared<HGraphRaBitQFusedDataCell>(
            graph_param, one_bit_size, supplement_size, common_param));
    }

    SECTION("constructor rejects removal") {
        graph_param->support_remove_ = true;
        REQUIRE_THROWS(std::make_shared<HGraphRaBitQFusedDataCell>(
            graph_param, one_bit_size, supplement_size, common_param));
    }

    SECTION("constructor rejects reverse edges") {
        graph_param->use_reverse_edges_ = true;
        REQUIRE_THROWS(std::make_shared<HGraphRaBitQFusedDataCell>(
            graph_param, one_bit_size, supplement_size, common_param));
    }
}

}  // namespace vsag

namespace vsag {
TEST_CASE("HGraph fused blocks preserve node views and packed serialization during growth",
          "[ut][HGraphRaBitQFusedDataCell][AlignedBlockLayout]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = 1536;
    auto param = std::make_shared<GraphDataCellParameter>();
    param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    param->max_degree_ = 48;
    param->init_max_capacity_ = 0;
    constexpr uint64_t one_size = 204;
    constexpr uint64_t supplement_size = 1360;
    HGraphRaBitQFusedDataCell graph(param, one_size, supplement_size, common);
    REQUIRE(graph.RecordSize() == 1792);
    Vector<uint8_t> one(one_size, 0x5A, allocator.get());
    Vector<uint8_t> supplement(supplement_size, 0xA5, allocator.get());
    Vector<InnerIdType> neighbors(1, 0, allocator.get());
    const uint8_t* first = nullptr;
    constexpr InnerIdType count = 2500;
    for (InnerIdType id = 0; id < count; ++id) {
        graph.Resize(id + 1);
        graph.SetNodeCodes(id, id + 100, id % 16, one.data(), supplement.data());
        graph.InsertNeighborsById(id, neighbors);
        if (id == 0) {
            first = graph.GetNodeRecord(0);
        }
        REQUIRE(graph.GetNodeRecord(0) == first);
    }
    REQUIRE(graph.GetMemoryUsage() < 8 * 1024 * 1024);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    graph.Serialize(writer);
    const auto wire = stream.str();
    const auto payload_offset = wire.size() - count * graph.RecordSize();
    HGraphRaBitQFusedDataCell restored(param, one_size, supplement_size, common);
    IOStreamReader reader(stream);
    restored.Deserialize(reader);
    REQUIRE(restored.Capacity() == count);
    for (InnerIdType id = 0; id < count; ++id) {
        const auto* record = graph.GetNodeRecord(id);
        REQUIRE(reinterpret_cast<uintptr_t>(record) % 64 == 0);
        REQUIRE(graph.GetLabel(record) == id + 100);
        REQUIRE(graph.GetNodeView(id).neighbor_count == 1);
        REQUIRE(graph.GetCodeView(id).cluster_id == id % 16);
        REQUIRE(std::memcmp(graph.GetOneBitCode(record), one.data(), one_size) == 0);
        REQUIRE(std::memcmp(graph.GetSupplementCode(record), supplement.data(), supplement_size) ==
                0);
        REQUIRE(std::memcmp(record,
                            wire.data() + payload_offset + id * graph.RecordSize(),
                            graph.RecordSize()) == 0);
        REQUIRE(std::memcmp(record, restored.GetNodeRecord(id), graph.RecordSize()) == 0);
    }
    const auto* old = restored.GetNodeRecord(count - 1);
    restored.Resize(2 * count);
    REQUIRE(restored.GetNodeRecord(count - 1) == old);
    REQUIRE(restored.GetLabel(old) == count + 99);
}
}  // namespace vsag

namespace vsag {
TEST_CASE("Lane packing preserves canonical fused snapshots and codec views",
          "[ut][HGraphRaBitQFusedDataCell][lane]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = 960;
    auto param = std::make_shared<GraphDataCellParameter>();
    param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    param->max_degree_ = 32;
    param->init_max_capacity_ = 0;
    constexpr uint64_t hot = 376, cold = 616;
    HGraphRaBitQFusedDataCell planes(param, hot, cold, common);
    HGraphRaBitQFusedDataCell lanes(param, hot, cold, common, nullptr, true);
    REQUIRE_FALSE(planes.UsesLanePacking());
    REQUIRE(lanes.UsesLanePacking() == CanUseRaBitQLane(common.dim_));
    REQUIRE(lanes.RecordSize() == planes.RecordSize());
    Vector<uint8_t> one(hot, 0, common.allocator_.get());
    Vector<uint8_t> supplement(cold, 0x75, common.allocator_.get());
    for (InnerIdType i = 0; i < 130; ++i) {
        for (uint64_t j = 0; j < hot; ++j) {
            one[j] = static_cast<uint8_t>(13 * i + 29 * j);
        }
        planes.SetNodeCodes(i, 100 + i, i % 16, one.data(), supplement.data());
    }
    auto snapshot = [](auto& graph) {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        graph.Serialize(writer);
        return stream.str();
    };
    auto load = [](auto& graph, const std::string& bytes) {
        std::stringstream stream(bytes);
        IOStreamReader reader(stream);
        graph.Deserialize(reader);
    };
    const auto original = snapshot(planes);
    load(lanes, original);
    REQUIRE(snapshot(lanes) == original);
    REQUIRE(lanes.GetMemoryUsage() == planes.GetMemoryUsage());
    const InnerIdType ids[] = {129, 0, 73};
    RaBitQFusedCodeView views[3];
    REQUIRE(lanes.GetFusedCodeViews(ids, 3, views, true));
    lanes.VisitCodeViews(ids, 3, true, common.allocator_.get(), [&](uint64_t i, const auto& view) {
        const auto expected = planes.GetCodeView(ids[i]);
        REQUIRE(std::memcmp(expected.one_bit_code, views[i].one_bit_code, hot) == 0);
        if (i == 0) {
            lanes.VisitCodeViews(
                ids + 1, 1, false, common.allocator_.get(), [&](uint64_t, const auto& nested) {
                    REQUIRE(std::memcmp(planes.GetCodeView(ids[1]).one_bit_code,
                                        nested.one_bit_code,
                                        hot) == 0);
                });
        }
        REQUIRE(std::memcmp(expected.one_bit_code, view.one_bit_code, hot) == 0);
        REQUIRE(std::memcmp(expected.supplement_code, view.supplement_code, cold) == 0);
    });
    for (auto* g : {&lanes, &planes}) {
        g->SetNodeCodes(0, 49, 5, one.data(), supplement.data());
        g->SetNodeCodes(130, 50, 6, one.data(), supplement.data());
    }
    const auto updated = snapshot(lanes);
    REQUIRE(updated == snapshot(planes));
    REQUIRE(lanes.CalcSerializeSize() == updated.size());
    REQUIRE(planes.CalcSerializeSize() == updated.size());
    load(planes, updated);
    REQUIRE(std::memcmp(planes.GetCodeView(0).one_bit_code, one.data(), hot) == 0);
    REQUIRE(snapshot(lanes) == updated);
}
}  // namespace vsag
