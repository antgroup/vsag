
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

#include "datacell/sparse_vector_datacell.h"

#include <atomic>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "datacell/sparse_read_execution.h"
#include "datacell/sparse_vector_datacell_parameter.h"
#include "framework/test_thread_pool.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/searcher/search_execution_context.h"
#include "index_common_param.h"
#include "io/reader_io/reader_io_parameter.h"
#include "quantization/sparse_quantization/sparse_quantizer_parameter.h"
#include "simd/fp16_simd.h"
#include "storage/serialization_template_test.h"
#include "unittest.h"

namespace vsag {

TEST_CASE("SparseDataCell Basic Test", "[ut][SparseDataCell] ") {
    std::string io_type = GENERATE("memory_io", "block_memory_io");
    constexpr const char* param_temp =
        R"(
        {{
            "io_params": {{
                "type": "{}"
            }},
            "quantization_params": {{
                "type": "sparse"
            }}
        }}
        )";
    int64_t max_dim = 100;
    auto param_str = fmt::format(param_temp, io_type);
    JsonType parsed_json = JsonType::Parse(param_str);
    auto param = std::make_shared<SparseVectorDataCellParameter>();
    param->FromJson(parsed_json);
    IndexCommonParam index_common_param;
    index_common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    index_common_param.metric_ = MetricType::METRIC_TYPE_IP;
    index_common_param.dim_ = max_dim;
    auto data_cell = FlattenInterface::MakeInstance(param, index_common_param);
    REQUIRE(data_cell->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_SPARSE);
    REQUIRE(data_cell->GetMetricType() == MetricType::METRIC_TYPE_IP);

    uint64_t base_count = 1000;
    auto sparse_vectors = fixtures::GenerateSparseVectors(base_count, max_dim);
    std::vector<InnerIdType> idx(base_count);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), std::mt19937(47));
    auto half_count = base_count / 2;
    data_cell->Train(sparse_vectors.data(), base_count);
    for (int i = 0; i < half_count; ++i) {
        data_cell->InsertVector(sparse_vectors.data() + i, idx[i]);
    }
    data_cell->BatchInsertVector(
        sparse_vectors.data() + half_count, half_count / 2, idx.data() + half_count);
    data_cell->BatchInsertVector(sparse_vectors.data() + half_count + half_count / 2,
                                 half_count / 2,
                                 idx.data() + half_count + half_count / 2);
    REQUIRE_NOTHROW(data_cell->Resize(base_count - 1));

    for (int i = 0; i < base_count - 1; ++i) {
        fixtures::dist_t distance = data_cell->ComputePairVectors(idx[i], idx[i + 1]);
        REQUIRE(distance == fixtures::GetSparseDistance(sparse_vectors[i], sparse_vectors[i + 1]));
    }
    SECTION("get sparse vector by inner id") {
        for (int i = 0; i < 10; ++i) {
            SparseVector data;
            data_cell->GetSparseVectorByInnerId(idx[i], &data, index_common_param.allocator_.get());
            std::vector<std::pair<uint32_t, float>> expected;
            std::vector<std::pair<uint32_t, float>> actual;
            for (uint32_t j = 0; j < sparse_vectors[i].len_; ++j) {
                expected.emplace_back(sparse_vectors[i].ids_[j], sparse_vectors[i].vals_[j]);
            }
            for (uint32_t j = 0; j < data.len_; ++j) {
                actual.emplace_back(data.ids_[j], data.vals_[j]);
            }
            std::sort(expected.begin(), expected.end());
            REQUIRE(actual == expected);
            index_common_param.allocator_->Deallocate(data.ids_);
            index_common_param.allocator_->Deallocate(data.vals_);
        }
    }
    auto query_sparse_vectors = fixtures::GenerateSparseVectors(1, 100);
    SECTION("accuracy") {
        auto computer = data_cell->FactoryComputer(query_sparse_vectors.data());
        std::vector<float> dist(base_count);
        data_cell->Query(dist.data(), computer, idx.data(), 1);
        data_cell->Query(dist.data() + 1, computer, idx.data() + 1, base_count - 1);
        for (int i = 0; i < base_count; ++i) {
            fixtures::dist_t distance =
                fixtures::GetSparseDistance(query_sparse_vectors[0], sparse_vectors[i]);
            REQUIRE(distance == dist[i]);
        }
    }
    SECTION("serialize and deserialize") {
        auto new_data_cell = FlattenInterface::MakeInstance(param, index_common_param);
        test_serializion(*data_cell, *new_data_cell);
        auto computer = new_data_cell->FactoryComputer(query_sparse_vectors.data());
        std::vector<float> dist(base_count);
        new_data_cell->Query(dist.data(), computer, idx.data(), 1);
        new_data_cell->Query(dist.data() + 1, computer, idx.data() + 1, base_count - 1);
        for (int i = 0; i < base_count; ++i) {
            fixtures::dist_t distance =
                fixtures::GetSparseDistance(query_sparse_vectors[0], sparse_vectors[i]);
            REQUIRE(distance == dist[i]);
        }
    }
    for (auto& item : sparse_vectors) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
    for (auto& item : query_sparse_vectors) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
}

TEST_CASE("SparseDataCell batched prefetch preserves query order", "[ut][SparseDataCell]") {
    std::string value_type = GENERATE("fp32", "fp16");
    auto param = std::make_shared<SparseVectorDataCellParameter>();
    param->FromJson(JsonType::Parse(fmt::format(R"({{
        "io_params": {{"type": "memory_io"}},
        "quantization_params": {{"type": "sparse", "value_type": "{}"}}
    }})",
                                                value_type)));
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = 100;
    auto cell = FlattenInterface::MakeInstance(param, common);
    auto* sparse = dynamic_cast<MemorySparseVectorDataCell*>(cell.get());
    REQUIRE(sparse != nullptr);

    uint32_t dims[] = {0, 2, 4, 7, 8, 11, 13, 17, 21};
    float vals[] = {1.0F, -0.4F, 0.33F, 0.9F, 0.8F, 0.5F, 0.7F, 0.2F, 0.1F};
    SparseVector docs[] = {{9, dims, vals}, {3, dims, vals}, {1, dims, vals}};
    sparse->Train(docs, 3);
    for (InnerIdType i = 0; i < 12; ++i) {
        sparse->InsertVector(&docs[i % 3], i);
    }
    auto computer = sparse->FactoryComputer(docs);
    REQUIRE_NOTHROW(sparse->PrefetchLocations(nullptr, 0));
    REQUIRE_NOTHROW(sparse->QueryPrefetched(nullptr, computer, nullptr, 0));
    const InnerIdType ids[] = {11, 2, 3, 0, 4, 5, 2, 1, 11, 7, 6};
    for (InnerIdType count = 1; count <= 11; ++count) {
        std::vector<float> expected(count), actual(count);
        sparse->Query(expected.data(), computer, ids, count);
        sparse->PrefetchLocations(ids, count);
        sparse->QueryPrefetched(actual.data(), computer, ids, count);
        REQUIRE(actual == expected);
    }
    const InnerIdType invalid[] = {0, 1, 2, 3, std::numeric_limits<InnerIdType>::max()};
    float output[5]{};
    REQUIRE_NOTHROW(sparse->PrefetchLocations(invalid, 5));
    REQUIRE_THROWS_AS(sparse->QueryPrefetched(output, computer, invalid, 5), VsagException);
}

TEST_CASE("SparseDataCell FP16 values", "[ut][SparseDataCell][fp16]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 16;

    auto make_parameter = [](const char* value_type) {
        const auto value_type_field = value_type == nullptr
                                          ? std::string{}
                                          : fmt::format(R"(, "value_type": "{}")", value_type);
        auto parameter = std::make_shared<SparseVectorDataCellParameter>();
        parameter->FromJson(JsonType::Parse(fmt::format(R"({{
            "io_params": {{"type": "memory_io"}},
            "quantization_params": {{"type": "sparse"{}}}
        }})",
                                                        value_type_field)));
        return parameter;
    };

    uint32_t ids0[] = {7, 1, 4};
    float values0[] = {0.3333F, 1.25F, -0.2F};
    uint32_t ids1[] = {4, 7, 2};
    float values1[] = {0.75F, -0.125F, 0.5F};
    SparseVector vectors[] = {{3, ids0, values0}, {3, ids1, values1}};

    auto fp16 = FlattenInterface::MakeInstance(make_parameter("fp16"), common_param);
    REQUIRE(fp16->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_SPARSE_FP16);
    fp16->Train(vectors, 2);
    fp16->BatchInsertVector(vectors, 2, nullptr);

    bool need_release = false;
    const auto* codes = fp16->GetCodesById(0, need_release);
    REQUIRE(*reinterpret_cast<const uint32_t*>(codes) == 3);
    const auto* stored_ids = reinterpret_cast<const uint32_t*>(codes + sizeof(uint32_t));
    REQUIRE(std::vector<uint32_t>(stored_ids, stored_ids + 3) == std::vector<uint32_t>{1, 4, 7});
    const auto* stored_values =
        reinterpret_cast<const uint16_t*>(codes + sizeof(uint32_t) + 3 * sizeof(uint32_t));
    REQUIRE(generic::FP16ToFloat(stored_values[0]) ==
            generic::FP16ToFloat(generic::FloatToFP16(values0[1])));
    REQUIRE(reinterpret_cast<uintptr_t>(codes) % alignof(uint32_t) == 0);
    REQUIRE(codes[22] == 0);
    REQUIRE(codes[23] == 0);
    if (need_release) {
        fp16->Release(codes);
    }

    bool second_need_release = false;
    const auto* second_codes = fp16->GetCodesById(1, second_need_release);
    REQUIRE(reinterpret_cast<uintptr_t>(second_codes) % alignof(uint32_t) == 0);
    if (second_need_release) {
        fp16->Release(second_codes);
    }

    SparseVector decoded{};
    fp16->GetSparseVectorByInnerId(0, &decoded, allocator.get());
    REQUIRE(decoded.len_ == 3);
    REQUIRE(std::vector<uint32_t>(decoded.ids_, decoded.ids_ + 3) ==
            std::vector<uint32_t>{1, 4, 7});
    REQUIRE(decoded.vals_[0] == generic::FP16ToFloat(generic::FloatToFP16(values0[1])));
    REQUIRE(decoded.vals_[1] == generic::FP16ToFloat(generic::FloatToFP16(values0[2])));
    REQUIRE(decoded.vals_[2] == generic::FP16ToFloat(generic::FloatToFP16(values0[0])));
    allocator->Deallocate(decoded.ids_);
    allocator->Deallocate(decoded.vals_);

    uint32_t query_ids[] = {7, 4};
    float query_values[] = {0.6F, -0.4F};
    SparseVector query{2, query_ids, query_values};
    auto computer = fp16->FactoryComputer(&query);
    InnerIdType inner_ids[] = {0, 1};
    float distances[2]{};
    SearchStatistics statistics;
    QueryContext context{.stats = &statistics};
    fp16->Query(distances, computer, inner_ids, 2, &context);
    const auto rounded = [](float value) {
        return generic::FP16ToFloat(generic::FloatToFP16(value));
    };
    const float expected_distance0 =
        1.0F - query_values[0] * rounded(values0[0]) - query_values[1] * rounded(values0[2]);
    const float expected_distance1 =
        1.0F - query_values[0] * rounded(values1[1]) - query_values[1] * rounded(values1[0]);
    REQUIRE(std::abs(distances[0] - expected_distance0) < 1e-6F);
    REQUIRE(std::abs(distances[1] - expected_distance1) < 1e-6F);
    REQUIRE(JsonType::Parse(statistics.Dump())["distance_evaluations_by_backend"]["sparse_fp16"]
                .GetUint64() == 2);

    const float expected_pair_distance = 1.0F - rounded(values0[0]) * rounded(values1[1]) -
                                         rounded(values0[2]) * rounded(values1[0]);
    REQUIRE(std::abs(fp16->ComputePairVectors(0, 1) - expected_pair_distance) < 1e-6F);

    auto fp32 = FlattenInterface::MakeInstance(make_parameter(nullptr), common_param);
    fp32->Train(vectors, 2);
    fp32->BatchInsertVector(vectors, 2, nullptr);
    std::stringstream fp16_stream;
    IOStreamWriter fp16_writer(fp16_stream);
    fp16->Serialize(fp16_writer);
    std::stringstream fp32_stream;
    IOStreamWriter fp32_writer(fp32_stream);
    fp32->Serialize(fp32_writer);
    const auto fp16_bytes = fp16_stream.str();
    const auto fp32_bytes = fp32_stream.str();
    REQUIRE(fp16_bytes.size() < fp32_bytes.size());

    std::stringstream header_stream(fp16_bytes);
    IOStreamReader header_reader(header_stream);
    fp16->FlattenInterface::Deserialize(header_reader);
    uint32_t sentinel = 0;
    uint32_t version = 0;
    uint8_t value_type = 0;
    StreamReader::ReadObj(header_reader, sentinel);
    StreamReader::ReadObj(header_reader, version);
    StreamReader::ReadObj(header_reader, value_type);
    REQUIRE(sentinel == std::numeric_limits<uint32_t>::max());
    REQUIRE(version == 3);
    REQUIRE(value_type == static_cast<uint8_t>(SparseQuantizerValueType::FP16));

    auto restored = FlattenInterface::MakeInstance(make_parameter("fp16"), common_param);
    std::stringstream restored_stream(fp16_bytes);
    IOStreamReader restored_reader(restored_stream);
    restored->Deserialize(restored_reader);
    auto restored_computer = restored->FactoryComputer(&query);
    float restored_distances[2]{};
    restored->Query(restored_distances, restored_computer, inner_ids, 2);
    REQUIRE(std::abs(restored_distances[0] - distances[0]) < 1e-6F);
    REQUIRE(std::abs(restored_distances[1] - distances[1]) < 1e-6F);

    auto mismatched = FlattenInterface::MakeInstance(make_parameter(nullptr), common_param);
    std::stringstream mismatched_stream(fp16_bytes);
    IOStreamReader mismatched_reader(mismatched_stream);
    REQUIRE_THROWS_WITH(
        mismatched->Deserialize(mismatched_reader),
        Catch::Matchers::ContainsSubstring("payload does not match sparse value_type"));
}

TEST_CASE("SparseDataCell Concurrent Test", "[ut][SparseDataCell][concurrent] ") {
    std::string io_type = GENERATE("memory_io", "block_memory_io");
    constexpr const char* param_temp =
        R"(
        {{
            "io_params": {{
                "type": "{}"
            }},
            "quantization_params": {{
                "type": "sparse"
            }}
        }}
        )";
    int64_t max_dim = 100;
    auto param_str = fmt::format(param_temp, io_type);
    JsonType parsed_json = JsonType::Parse(param_str);
    auto param = std::make_shared<SparseVectorDataCellParameter>();
    param->FromJson(parsed_json);
    IndexCommonParam index_common_param;
    index_common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    index_common_param.metric_ = MetricType::METRIC_TYPE_IP;
    index_common_param.dim_ = max_dim;
    auto data_cell = FlattenInterface::MakeInstance(param, index_common_param);
    REQUIRE(data_cell->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_SPARSE);
    REQUIRE(data_cell->GetMetricType() == MetricType::METRIC_TYPE_IP);

    uint64_t base_count = 1000;
    auto sparse_vectors = fixtures::GenerateSparseVectors(base_count, max_dim);
    std::vector<InnerIdType> idx(base_count);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), std::mt19937(47));
    data_cell->Train(sparse_vectors.data(), base_count);
    data_cell->Resize(base_count);
    fixtures::ThreadPool thread_pool(4);
    std::vector<std::future<void>> futures;
    if (auto* sparse = dynamic_cast<MemorySparseVectorDataCell*>(data_cell.get())) {
        futures.push_back(thread_pool.enqueue([&, sparse]() {
            for (int i = 0; i < 16; ++i) {
                sparse->PrefetchLocations(idx.data(), base_count);
            }
        }));
    }
    futures.push_back(thread_pool.enqueue([&]() {
        data_cell->BatchInsertVector(sparse_vectors.data(), base_count / 2, idx.data());
    }));
    for (int i = base_count / 2; i < base_count; ++i) {
        futures.push_back(thread_pool.enqueue(
            [&, i]() { data_cell->InsertVector(sparse_vectors.data() + i, idx[i]); }));
    }
    for (auto& future : futures) {
        future.get();
    }

    for (int i = 0; i < base_count - 1; ++i) {
        fixtures::dist_t distance = data_cell->ComputePairVectors(idx[i], idx[i + 1]);
        REQUIRE(distance == fixtures::GetSparseDistance(sparse_vectors[i], sparse_vectors[i + 1]));
    }
    auto query_sparse_vectors = fixtures::GenerateSparseVectors(1, 100);
    SECTION("accuracy") {
        auto computer = data_cell->FactoryComputer(query_sparse_vectors.data());
        std::vector<float> dist(base_count);
        data_cell->Query(dist.data(), computer, idx.data(), 1);
        data_cell->Query(dist.data() + 1, computer, idx.data() + 1, base_count - 1);
        for (int i = 0; i < base_count; ++i) {
            fixtures::dist_t distance =
                fixtures::GetSparseDistance(query_sparse_vectors[0], sparse_vectors[i]);
            REQUIRE(distance == dist[i]);
        }
    }
    for (auto& item : sparse_vectors) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
    for (auto& item : query_sparse_vectors) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
}

namespace {

class CountingReader : public Reader {
public:
    explicit CountingReader(std::string bytes) : bytes_(std::move(bytes)) {
    }

    void
    Read(uint64_t offset, uint64_t len, void* dest) override {
        std::memcpy(dest, bytes_.data() + offset, len);
    }

    void
    AsyncRead(uint64_t offset, uint64_t len, void* dest, CallBack callback) override {
        async_read_count_.fetch_add(1, std::memory_order_relaxed);
        Read(offset, len, dest);
        callback(IOErrorCode::IO_SUCCESS, "success");
    }

    [[nodiscard]] uint64_t
    Size() const override {
        return bytes_.size();
    }

    void
    ResetCount() {
        async_read_count_.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t
    GetAsyncReadCount() const {
        return async_read_count_.load(std::memory_order_relaxed);
    }

private:
    std::string bytes_;
    std::atomic<uint64_t> async_read_count_{0};
};

FlattenInterfacePtr
make_sparse_data_cell(const std::string& io_type,
                      uint64_t dim,
                      const IndexCommonParam& common_param) {
    const auto param_json = fmt::format(R"({{
        "io_params": {{"type": "{}"}},
        "quantization_params": {{"type": "sparse"}}
    }})",
                                        io_type);
    auto param = std::make_shared<SparseVectorDataCellParameter>();
    param->FromJson(JsonType::Parse(param_json));
    auto cell_param = common_param;
    cell_param.dim_ = dim;
    return FlattenInterface::MakeInstance(param, cell_param);
}

FlattenInterfacePtr
load_sparse_data_cell_with_reader(const FlattenInterfacePtr& source,
                                  uint64_t dim,
                                  const IndexCommonParam& common_param,
                                  std::shared_ptr<CountingReader>& counting_reader) {
    std::stringstream stream;
    IOStreamWriter writer(stream);
    source->Serialize(writer);
    const auto serialized = stream.str();

    auto loaded = make_sparse_data_cell(IO_TYPE_VALUE_READER_IO, dim, common_param);
    IOStreamReader stream_reader(stream);
    loaded->Deserialize(stream_reader);

    counting_reader = std::make_shared<CountingReader>(serialized);
    auto reader_param = std::make_shared<ReaderIOParameter>();
    reader_param->reader = counting_reader;
    loaded->InitIO(reader_param);
    return loaded;
}

// Rebuilds the byte layout produced by SparseVectorDataCell::Serialize before
// the 64-bit offset fix landed (the v1 layout):
//   [FlattenInterface header: total_count, max_capacity, code_size]
//   [uint32 current_offset_]
//   [uint64 io_size][io payload]
//   [uint64 offset_io_size][N × {uint32 offset, uint32 size}]
//   [quantizer payload]
// Used to exercise the deserialization-side compatibility path against bytes
// bit-identical to what a pre-fix VSAG would have emitted.
void
write_legacy_format(std::stringstream& legacy_stream,
                    uint32_t total_count,
                    uint32_t max_capacity,
                    uint32_t code_size,
                    const std::string& io_bytes,
                    const std::vector<std::pair<uint32_t, uint32_t>>& legacy_entries,
                    const std::string& quantizer_bytes) {
    auto write = [&](const void* data, uint64_t n) {
        legacy_stream.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
    };
    write(&total_count, sizeof(total_count));
    write(&max_capacity, sizeof(max_capacity));
    write(&code_size, sizeof(code_size));
    uint32_t current_offset_v1 = 0;
    for (const auto& [off, sz] : legacy_entries) {
        current_offset_v1 = std::max(current_offset_v1, off + sz);
    }
    write(&current_offset_v1, sizeof(current_offset_v1));
    uint64_t io_size = io_bytes.size();
    write(&io_size, sizeof(io_size));
    write(io_bytes.data(), io_size);
    uint64_t legacy_offset_io_size = legacy_entries.size() * 2 * sizeof(uint32_t);
    write(&legacy_offset_io_size, sizeof(legacy_offset_io_size));
    for (const auto& [off, sz] : legacy_entries) {
        write(&off, sizeof(off));
        write(&sz, sizeof(sz));
    }
    write(quantizer_bytes.data(), quantizer_bytes.size());
}

}  // namespace

TEST_CASE("SparseDataCell Query Merges Physical IO", "[ut][SparseDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    constexpr uint64_t vector_length = 40'000;
    constexpr uint32_t base_count = 4;
    std::vector<uint32_t> term_ids(vector_length);
    std::iota(term_ids.begin(), term_ids.end(), 0);
    std::vector<float> values(vector_length, 1.0F);
    std::vector<SparseVector> sparse_vectors(base_count);
    for (auto& vector : sparse_vectors) {
        vector.len_ = vector_length;
        vector.ids_ = term_ids.data();
        vector.vals_ = values.data();
    }

    auto source = make_sparse_data_cell("memory_io", vector_length, common_param);
    source->Train(sparse_vectors.data(), base_count);
    for (uint32_t i = 0; i < base_count; ++i) {
        source->InsertVector(sparse_vectors.data() + i, i);
    }

    std::shared_ptr<CountingReader> counting_reader;
    auto loaded =
        load_sparse_data_cell_with_reader(source, vector_length, common_param, counting_reader);
    auto computer = loaded->FactoryComputer(sparse_vectors.data());

    const auto query = [&](const std::vector<InnerIdType>& ids) {
        Vector<float> distances(ids.size(), allocator.get());
        QueryContext context;
        context.alloc = allocator.get();
        loaded->Query(
            distances.data(), computer, ids.data(), static_cast<InnerIdType>(ids.size()), &context);
        for (const auto distance : distances) {
            REQUIRE(distance == 1.0F - static_cast<float>(vector_length));
        }
    };

    SECTION("unordered contiguous payloads merge by physical offset") {
        const std::vector<InnerIdType> ids = {2, 1, 0};
        counting_reader->ResetCount();
        query(ids);
        REQUIRE(counting_reader->GetAsyncReadCount() == 1);
    }

    SECTION("one MiB limit splits a large contiguous range") {
        const std::vector<InnerIdType> ids = {3, 2, 1, 0};
        counting_reader->ResetCount();
        query(ids);
        REQUIRE(counting_reader->GetAsyncReadCount() == 2);
    }

    SECTION("a gap beyond the direct IO alignment is not merged") {
        const std::vector<InnerIdType> ids = {3, 0};
        counting_reader->ResetCount();
        query(ids);
        REQUIRE(counting_reader->GetAsyncReadCount() == 2);
    }

    SECTION("duplicate ids share one physical read") {
        const std::vector<InnerIdType> ids = {0, 0};
        counting_reader->ResetCount();
        query(ids);
        REQUIRE(counting_reader->GetAsyncReadCount() == 1);
    }
}

TEST_CASE("SparseDataCell MMap Query", "[ut][SparseDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    constexpr uint64_t dim = 100;
    constexpr uint32_t base_count = 16;
    fixtures::TempDir dir("sparse_datacell_mmap_query");
    const auto file_path = dir.GenerateRandomFile(false);
    const auto param_json = fmt::format(R"({{
        "io_params": {{"type": "mmap_io", "file_path": "{}"}},
        "quantization_params": {{"type": "sparse"}}
    }})",
                                        file_path);
    auto param = std::make_shared<SparseVectorDataCellParameter>();
    param->FromJson(JsonType::Parse(param_json));
    common_param.dim_ = dim;
    auto data_cell = FlattenInterface::MakeInstance(param, common_param);

    auto sparse_vectors = fixtures::GenerateSparseVectors(base_count, dim);
    data_cell->Train(sparse_vectors.data(), base_count);
    for (uint32_t i = 0; i < base_count; ++i) {
        data_cell->InsertVector(sparse_vectors.data() + i, i);
    }

    auto computer = data_cell->FactoryComputer(sparse_vectors.data());
    const std::vector<InnerIdType> ids = {15, 2, 8, 0, 2};
    std::vector<float> distances(ids.size());
    data_cell->Query(distances.data(), computer, ids.data(), static_cast<InnerIdType>(ids.size()));
    for (uint64_t i = 0; i < ids.size(); ++i) {
        const auto expected =
            fixtures::GetSparseDistance(sparse_vectors[0], sparse_vectors[ids[i]]);
        REQUIRE(std::abs(distances[i] - expected) < 1e-5F);
    }

    for (auto& item : sparse_vectors) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
}

TEST_CASE("SparseDataCell Backward Compat Deserialize", "[ut][SparseDataCell]") {
    constexpr const char* param_str = R"({
        "io_params": {"type": "memory_io"},
        "quantization_params": {"type": "sparse"}
    })";
    JsonType parsed_json = JsonType::Parse(param_str);
    auto param = std::make_shared<SparseVectorDataCellParameter>();
    param->FromJson(parsed_json);
    IndexCommonParam index_common_param;
    index_common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    index_common_param.metric_ = MetricType::METRIC_TYPE_IP;
    index_common_param.dim_ = 100;

    auto src = FlattenInterface::MakeInstance(param, index_common_param);
    constexpr uint32_t base_count = 16;
    auto sparse_vectors = fixtures::GenerateSparseVectors(base_count, 100);
    src->Train(sparse_vectors.data(), base_count);
    for (uint32_t i = 0; i < base_count; ++i) {
        src->InsertVector(sparse_vectors.data() + i, i);
    }

    std::string io_bytes;
    std::vector<std::pair<uint32_t, uint32_t>> entries;
    for (uint32_t i = 0; i < base_count; ++i) {
        bool need_release{false};
        const auto* codes = src->GetCodesById(i, need_release);
        uint32_t len = *reinterpret_cast<const uint32_t*>(codes);
        uint32_t blob_size = (len * 2 + 1) * sizeof(uint32_t);
        entries.emplace_back(static_cast<uint32_t>(io_bytes.size()), blob_size);
        io_bytes.append(reinterpret_cast<const char*>(codes), blob_size);
        if (need_release) {
            src->Release(codes);
        }
    }

    // Grab the quantizer's serialized bytes from the tail of a full new-format dump.
    std::stringstream full_ss;
    IOStreamWriter full_writer(full_ss);
    src->Serialize(full_writer);
    std::string full = full_ss.str();
    // new-format prefix: FlattenInterface(12) + sentinel(4) + version(4) + current_offset(8)
    //                  + io_section(8 + io_bytes.size())
    //                  + offset_section(8 + N * sizeof(DocLocation) where the packed
    //                    DocLocation is 12 bytes: uint64 offset + uint32 size, no padding).
    const uint64_t doc_location_size_on_disk = 12;
    const uint64_t prefix =
        12 + 4 + 4 + 8 + (8 + io_bytes.size()) + (8 + base_count * doc_location_size_on_disk);
    REQUIRE(full.size() > prefix);
    std::string quantizer_bytes = full.substr(prefix);

    std::stringstream legacy_ss;
    write_legacy_format(legacy_ss,
                        /*total_count=*/base_count,
                        /*max_capacity=*/base_count,
                        /*code_size=*/0,
                        io_bytes,
                        entries,
                        quantizer_bytes);

    auto loaded = FlattenInterface::MakeInstance(param, index_common_param);
    IOStreamReader reader(legacy_ss);
    loaded->Deserialize(reader);

    auto query_sparse_vectors = fixtures::GenerateSparseVectors(1, 100);
    auto computer_src = src->FactoryComputer(query_sparse_vectors.data());
    auto computer_loaded = loaded->FactoryComputer(query_sparse_vectors.data());
    std::vector<InnerIdType> all_ids(base_count);
    std::iota(all_ids.begin(), all_ids.end(), 0);
    std::vector<float> dist_src(base_count);
    std::vector<float> dist_loaded(base_count);
    src->Query(dist_src.data(), computer_src, all_ids.data(), base_count);
    loaded->Query(dist_loaded.data(), computer_loaded, all_ids.data(), base_count);
    auto* sparse = dynamic_cast<MemorySparseVectorDataCell*>(loaded.get());
    REQUIRE(sparse != nullptr);
    std::vector<float> prefetched(base_count);
    sparse->PrefetchLocations(all_ids.data(), base_count);
    sparse->QueryPrefetched(prefetched.data(), computer_loaded, all_ids.data(), base_count);
    REQUIRE(prefetched == dist_loaded);
    for (uint32_t i = 0; i < base_count; ++i) {
        REQUIRE(dist_src[i] == dist_loaded[i]);
    }

    for (auto& item : sparse_vectors) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
    for (auto& item : query_sparse_vectors) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
}

TEST_CASE("SparseDataCell New Format Sentinel", "[ut][SparseDataCell]") {
    // Confirms the post-fix Serialize() emits the 64-bit-capable v2 layout (a
    // 0xFFFFFFFF sentinel right after the FlattenInterface header) and that the
    // resulting bytes round-trip losslessly. Combined with the backward-compat
    // case above, this fully covers the format-detection branches.
    constexpr const char* param_str = R"({
        "io_params": {"type": "block_memory_io"},
        "quantization_params": {"type": "sparse"}
    })";
    JsonType parsed_json = JsonType::Parse(param_str);
    auto param = std::make_shared<SparseVectorDataCellParameter>();
    param->FromJson(parsed_json);
    IndexCommonParam index_common_param;
    index_common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    index_common_param.metric_ = MetricType::METRIC_TYPE_IP;
    index_common_param.dim_ = 100;

    auto cell = FlattenInterface::MakeInstance(param, index_common_param);
    constexpr uint32_t base_count = 32;
    auto sparse_vectors = fixtures::GenerateSparseVectors(base_count, 100);
    cell->Train(sparse_vectors.data(), base_count);
    for (uint32_t i = 0; i < base_count; ++i) {
        cell->InsertVector(sparse_vectors.data() + i, i);
    }

    std::stringstream ss;
    IOStreamWriter writer(ss);
    cell->Serialize(writer);
    std::string bytes = ss.str();

    REQUIRE(bytes.size() > 12 + sizeof(uint32_t));
    uint32_t sentinel_on_disk = 0;
    std::memcpy(&sentinel_on_disk, bytes.data() + 12, sizeof(uint32_t));
    REQUIRE(sentinel_on_disk == std::numeric_limits<uint32_t>::max());

    auto reloaded = FlattenInterface::MakeInstance(param, index_common_param);
    std::stringstream rss(bytes);
    IOStreamReader reader(rss);
    reloaded->Deserialize(reader);

    auto query_sparse_vectors = fixtures::GenerateSparseVectors(1, 100);
    auto computer = reloaded->FactoryComputer(query_sparse_vectors.data());
    std::vector<InnerIdType> all_ids(base_count);
    std::iota(all_ids.begin(), all_ids.end(), 0);
    std::vector<float> dist(base_count);
    SearchStatistics stats;
    QueryContext ctx{.stats = &stats};
    reloaded->Query(dist.data(), computer, all_ids.data(), base_count, &ctx);
    JsonType statistics = JsonType::Parse(stats.Dump());
    REQUIRE(statistics["distance_evaluations_by_backend"]["sparse_fp32"].GetUint64() == base_count);
    REQUIRE(statistics["complete"].GetBool());
    for (uint32_t i = 0; i < base_count; ++i) {
        fixtures::dist_t expected =
            fixtures::GetSparseDistance(query_sparse_vectors[0], sparse_vectors[i]);
        REQUIRE(expected == dist[i]);
    }

    for (auto& item : sparse_vectors) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
    for (auto& item : query_sparse_vectors) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
}

TEST_CASE("SparseDataCell rejects undersized legacy location tables", "[ut][SparseDataCell]") {
    constexpr const char* param_str = R"({
        "io_params": {"type": "memory_io"},
        "quantization_params": {"type": "sparse"}
    })";
    JsonType parsed_json = JsonType::Parse(param_str);
    auto param = std::make_shared<SparseVectorDataCellParameter>();
    param->FromJson(parsed_json);
    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 100;

    std::stringstream legacy_ss;
    write_legacy_format(legacy_ss,
                        /*total_count=*/2,
                        /*max_capacity=*/2,
                        /*code_size=*/0,
                        /*io_bytes=*/{},
                        /*legacy_entries=*/{{0, 0}},
                        /*quantizer_bytes=*/{});

    auto loaded = FlattenInterface::MakeInstance(param, common_param);
    IOStreamReader reader(legacy_ss);
    REQUIRE_THROWS_AS(loaded->Deserialize(reader), VsagException);
}

}  // namespace vsag

namespace vsag {
TEST_CASE("Sparse async rerank preserves global ranges and exact distances",
          "[ut][SparseDataCell][SparseReadExecution]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = vsag::MetricType::METRIC_TYPE_IP;
    common.dim_ = 1024;
    fixtures::TempDir dir("sparse_rerank_parallel_ranges");
    const auto path = dir.GenerateRandomFile(false);
    auto param = std::make_shared<vsag::SparseVectorDataCellParameter>();
    param->FromJson(vsag::JsonType::Parse(fmt::format(R"({{
        "io_params": {{"type":"async_io", "file_path":"{}"}},
        "quantization_params": {{"type":"sparse", "value_type":"fp16"}}
    }})",
                                                      path)));
    auto cell = vsag::FlattenInterface::MakeInstance(param, common);
    std::vector<uint32_t> ids(1024);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> values(1024, 0.125F);
    vsag::SparseVector vector{1024, ids.data(), values.data()};
    cell->Train(&vector, 1);
    for (uint32_t doc = 0; doc < 640; ++doc) {
        vector.len_ = 1024 - doc % 17;
        values[0] = static_cast<float>(doc % 11) / 16.0F;
        cell->InsertVector(&vector, doc);
    }
    auto computer = cell->FactoryComputer(&vector);
    vsag::SearchExecutionContext resources(3);
    const bool clustered = GENERATE(false, true);
    const bool caller_only_io = GENERATE(false, true);
    if (caller_only_io) {
        resources.reads = std::make_unique<SearchReadResources>(0);
    }
    std::vector<vsag::InnerIdType> candidates(300);
    for (uint32_t i = 0; i < candidates.size(); ++i) {
        candidates[i] = clustered ? i : 2 * i;
    }
    std::shuffle(candidates.begin(), candidates.end(), std::mt19937(424242));
    std::vector<float> expected(300), actual(300);
    vsag::SparseQueryProfile serial_profile, parallel_profile;
    vsag::QueryContext serial_context{.alloc = allocator.get()};
    serial_context.sparse_profile = &serial_profile;
    cell->Query(expected.data(), computer, candidates.data(), candidates.size(), &serial_context);
    vsag::SparseReadExecution execution;
    execution.resources = &resources;
    execution.requested = 4;
    const bool profile_search = GENERATE(false, true);
    execution.profile_search = profile_search;
    vsag::QueryContext context{.alloc = allocator.get()};
    context.sparse_profile = &parallel_profile;
    context.sparse_read_execution = &execution;
    cell->Query(actual.data(), computer, candidates.data(), candidates.size(), &context);
    REQUIRE(std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)) == 0);
    REQUIRE(execution.tasks >= 1);
    if (clustered || caller_only_io) {
        REQUIRE(execution.tasks == 1);
        REQUIRE(execution.granted == 1);
        REQUIRE(execution.read_sum_ns == execution.read_max_ns);
    }
    REQUIRE((execution.read_max_ns > 0) == profile_search);
    REQUIRE(execution.read_sum_ns >= execution.read_max_ns);
    REQUIRE(parallel_profile.read_ranges == serial_profile.read_ranges);
    REQUIRE(parallel_profile.read_bytes == serial_profile.read_bytes);
    REQUIRE(resources.busy == 0);
    REQUIRE(resources.callers == 0);
#if HAVE_LIBAIO
    REQUIRE(
        execution.granted ==
        (clustered || caller_only_io ? 1U : std::min({3U, resources.limit + 1, resources.slots})));
#endif
}

}  // namespace vsag
