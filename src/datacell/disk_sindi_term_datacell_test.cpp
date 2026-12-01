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

#include "disk_sindi_term_datacell.h"

#include <fmt/format.h>

#include <array>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstring>
#include <limits>
#include <sstream>

#include "datacell/mutable_sindi_term_datacell.h"
#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "inner_string_params.h"
#include "io/common/io_parameter.h"
#include "io/reader_io/reader_io_parameter.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "unittest.h"

using namespace vsag;

namespace {

class StringReader : public Reader {
public:
    explicit StringReader(std::string bytes) : bytes_(std::move(bytes)) {
    }

    void
    Read(uint64_t offset, uint64_t len, void* dest) override {
        ++read_count;
        REQUIRE(offset <= bytes_.size());
        REQUIRE(len <= bytes_.size() - offset);
        std::memcpy(dest, bytes_.data() + offset, len);
    }

    void
    AsyncRead(uint64_t offset, uint64_t len, void* dest, CallBack callback) override {
        Read(offset, len, dest);
        callback(IOErrorCode::IO_SUCCESS, "success");
    }

    [[nodiscard]] uint64_t
    Size() const override {
        return bytes_.size();
    }

public:
    uint64_t read_count{0};

private:
    std::string bytes_;
};

}  // namespace

TEST_CASE("DiskSindiTermDataCell restores payload io", "[ut][DiskSindiTermDataCell]") {
    fixtures::TempDir dir("disk_sindi_term_datacell");
    auto io_type = GENERATE(IO_TYPE_VALUE_MMAP_IO, IO_TYPE_VALUE_BUFFER_IO, IO_TYPE_VALUE_ASYNC_IO);
    auto io_path = dir.GenerateRandomFile(true);
    constexpr uint32_t term_id_limit = 10;
    constexpr uint32_t window_size = 10000;
    constexpr uint32_t target_inner_id = 7;
    constexpr uint32_t target_term_id = 3;
    constexpr float target_value = 2.0F;

    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();

    auto io_param = IOParameter::GetIOParameterByJson(
        JsonType::Parse(fmt::format(R"({{"type":"{}","file_path":"{}"}})", io_type, io_path)));

    SparseVector vector;
    uint32_t ids[] = {target_term_id};
    float vals[] = {target_value};
    vector.len_ = 1;
    vector.ids_ = ids;
    vector.vals_ = vals;
    auto source =
        std::make_shared<MutableSindiTermDataCell>(term_id_limit,
                                                   window_size,
                                                   common_param.allocator_.get(),
                                                   SparseValueQuantizationType::FP32,
                                                   std::make_shared<QuantizationParams>());
    source->InsertVector(vector, target_inner_id);
    source->Finalize();

    const auto term_dict_count = source->GetTermDictCount();
    REQUIRE(term_dict_count == target_term_id + 1);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    source->SerializeTermLayout(writer, term_dict_count);
    const auto bytes = stream.str();
    uint64_t serialized_term_dict_count = 0;
    std::memcpy(&serialized_term_dict_count, bytes.data(), sizeof(serialized_term_dict_count));
    REQUIRE(serialized_term_dict_count == term_dict_count);
    const auto payload_size_offset =
        sizeof(uint64_t) + static_cast<uint64_t>(term_dict_count) * sizeof(DiskTermEntry);
    uint64_t payload_size = 0;
    std::memcpy(&payload_size, bytes.data() + payload_size_offset, sizeof(payload_size));
    REQUIRE(writer.GetCursor() == payload_size_offset + sizeof(uint64_t) + payload_size);
    stream.seekg(0, std::ios::beg);

    auto restored = DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                                 common_param.allocator_.get(),
                                                                 SparseValueQuantizationType::FP32,
                                                                 nullptr,
                                                                 window_size,
                                                                 io_param,
                                                                 common_param);
    IOStreamReader reader(stream);
    restored->DeserializeTermLayout(reader, 1, target_inner_id + 1);
    REQUIRE(reader.GetCursor() == writer.GetCursor());

    Vector<uint32_t> query_terms(common_param.allocator_.get());
    query_terms.push_back(target_term_id);
    const auto memory_usage_before_load = restored->GetMemoryUsage();
    auto query_term_buffers = restored->LoadQueryTermBuffers(query_terms);

    REQUIRE(query_term_buffers.size() == 1);
    REQUIRE(query_term_buffers.count(target_term_id) == 1);
    const auto& term_buffer = query_term_buffers[target_term_id];
    REQUIRE(term_buffer.window_offsets.size() == 2);
    REQUIRE(term_buffer.window_offsets[0] == 0);
    REQUIRE(term_buffer.window_offsets[1] == 1);
    REQUIRE(term_buffer.window_offsets.back() == 1);
    REQUIRE(term_buffer.IdsData()[0] == target_inner_id);
    REQUIRE(term_buffer.ValuesSize() == sizeof(float));
    if (io_type == IO_TYPE_VALUE_MMAP_IO) {
        REQUIRE(term_buffer.external_ids != nullptr);
        REQUIRE(term_buffer.external_values != nullptr);
        REQUIRE(restored->GetMemoryUsage() == memory_usage_before_load);
        const auto reloaded_buffers = restored->LoadQueryTermBuffers(query_terms);
        REQUIRE(reloaded_buffers.at(target_term_id).IdsData() == term_buffer.IdsData());
        REQUIRE(reloaded_buffers.at(target_term_id).ValuesData() == term_buffer.ValuesData());
        REQUIRE(restored->GetMemoryUsage() == memory_usage_before_load);
    } else {
        REQUIRE(term_buffer.external_ids == nullptr);
        REQUIRE(term_buffer.external_values == nullptr);
    }
    float restored_value = 0.0F;
    std::memcpy(&restored_value, term_buffer.ValuesData(), sizeof(float));
    REQUIRE(restored_value == target_value);
}

TEST_CASE("DiskSindiTermDataCell validates payloads before query", "[ut][DiskSindiTermDataCell]") {
    fixtures::TempDir dir("disk_sindi_payload_validation");
    constexpr uint32_t term_id_limit = 8;
    constexpr uint32_t window_size = 4;
    constexpr uint32_t term_id = 3;

    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto source =
        std::make_shared<MutableSindiTermDataCell>(term_id_limit,
                                                   window_size,
                                                   common_param.allocator_.get(),
                                                   SparseValueQuantizationType::FP32,
                                                   std::make_shared<QuantizationParams>());
    uint32_t term = term_id;
    std::array<float, 2> values = {1.0F, 2.0F};
    for (uint32_t document = 0; document < values.size(); ++document) {
        SparseVector vector{1, &term, values.data() + document};
        source->InsertVector(vector, document);
    }
    source->Finalize();

    std::stringstream stream;
    IOStreamWriter writer(stream);
    source->SerializeTermLayout(writer, source->GetTermDictCount());
    const auto serialized = stream.str();
    uint64_t term_dict_count = 0;
    std::memcpy(&term_dict_count, serialized.data(), sizeof(term_dict_count));
    REQUIRE(term_dict_count == term_id + 1);
    std::vector<DiskTermEntry> term_dict(term_dict_count);
    std::memcpy(term_dict.data(),
                serialized.data() + sizeof(term_dict_count),
                term_dict.size() * sizeof(DiskTermEntry));
    const auto payload_size_offset =
        sizeof(term_dict_count) + term_dict.size() * sizeof(DiskTermEntry);
    uint64_t payload_size = 0;
    std::memcpy(&payload_size, serialized.data() + payload_size_offset, sizeof(payload_size));
    const auto payload_start = payload_size_offset + sizeof(payload_size);
    const auto& entry = term_dict[term_id];
    REQUIRE(entry.posting_count == 2);
    REQUIRE(payload_size == entry.posting_payload_size);
    const auto term_payload_start = payload_start + entry.posting_payload_offset;
    const auto ids_offset = sizeof(uint32_t) + sizeof(TermWindowMeta);
    const auto values_offset = ids_offset + entry.posting_count * sizeof(uint16_t) +
                               sindi_datacell_utils::GetIdsPadding(entry.posting_count);

    auto duplicate_ids = serialized;
    uint16_t first_id = 0;
    std::memcpy(
        &first_id, duplicate_ids.data() + term_payload_start + ids_offset, sizeof(first_id));
    std::memcpy(duplicate_ids.data() + term_payload_start + ids_offset + sizeof(first_id),
                &first_id,
                sizeof(first_id));
    const auto* duplicate_payload =
        reinterpret_cast<const uint8_t*>(duplicate_ids.data() + term_payload_start);
    REQUIRE_THROWS_WITH(sindi_datacell_utils::ViewTermPayload(duplicate_payload,
                                                              entry.posting_payload_size,
                                                              entry,
                                                              1,
                                                              window_size,
                                                              2,
                                                              sizeof(float),
                                                              common_param.allocator_.get()),
                        Catch::Matchers::ContainsSubstring("duplicate ids"));
    REQUIRE_NOTHROW(sindi_datacell_utils::ViewTrustedTermPayload(duplicate_payload,
                                                                 entry.posting_payload_size,
                                                                 entry,
                                                                 1,
                                                                 window_size,
                                                                 2,
                                                                 sizeof(float),
                                                                 common_param.allocator_.get()));

    auto non_finite_value = serialized;
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(non_finite_value.data() + term_payload_start + values_offset, &nan, sizeof(nan));
    const auto* non_finite_payload =
        reinterpret_cast<const uint8_t*>(non_finite_value.data() + term_payload_start);
    REQUIRE_THROWS_WITH(sindi_datacell_utils::ViewTermPayload(non_finite_payload,
                                                              entry.posting_payload_size,
                                                              entry,
                                                              1,
                                                              window_size,
                                                              2,
                                                              sizeof(float),
                                                              common_param.allocator_.get()),
                        Catch::Matchers::ContainsSubstring("non-finite"));
    REQUIRE_NOTHROW(sindi_datacell_utils::ViewTrustedTermPayload(non_finite_payload,
                                                                 entry.posting_payload_size,
                                                                 entry,
                                                                 1,
                                                                 window_size,
                                                                 2,
                                                                 sizeof(float),
                                                                 common_param.allocator_.get()));

    const auto io_type = GENERATE(IO_TYPE_VALUE_BUFFER_IO, IO_TYPE_VALUE_MMAP_IO);
    DYNAMIC_SECTION("deserialize validates io_type=" << io_type) {
        auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(
            R"({{"type":"{}","file_path":"{}"}})", io_type, dir.GenerateRandomFile(true))));
        auto restored =
            DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                         common_param.allocator_.get(),
                                                         SparseValueQuantizationType::FP32,
                                                         nullptr,
                                                         window_size,
                                                         io_param,
                                                         common_param);
        std::stringstream corrupted_stream(duplicate_ids);
        IOStreamReader reader(corrupted_stream);
        REQUIRE_THROWS_WITH(restored->DeserializeTermLayout(reader, 1, 2),
                            Catch::Matchers::ContainsSubstring("duplicate ids"));
    }

    auto reader_io_param =
        IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"reader_io"})"));
    auto reader_restored =
        DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                     common_param.allocator_.get(),
                                                     SparseValueQuantizationType::FP32,
                                                     nullptr,
                                                     window_size,
                                                     reader_io_param,
                                                     common_param);
    std::stringstream corrupted_stream(duplicate_ids);
    IOStreamReader layout_reader(corrupted_stream);
    REQUIRE_NOTHROW(reader_restored->DeserializeTermLayout(layout_reader, 1, 2));
    REQUIRE_THROWS_WITH(reader_restored->SetIO(std::make_shared<StringReader>(duplicate_ids)),
                        Catch::Matchers::ContainsSubstring("duplicate ids"));
}

TEST_CASE("DiskSindiTermDataCell applies term prune without term-list heap insertion",
          "[ut][DiskSindiTermDataCell]") {
    fixtures::TempDir dir("disk_sindi_term_prune");
    constexpr uint32_t term_id_limit = 8;
    constexpr uint32_t window_size = 4;
    uint32_t term = 3;

    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(
        fmt::format(R"({{"type":"buffer_io","file_path":"{}"}})", dir.GenerateRandomFile(true))));
    auto source =
        std::make_shared<MutableSindiTermDataCell>(term_id_limit,
                                                   window_size,
                                                   common_param.allocator_.get(),
                                                   SparseValueQuantizationType::FP32,
                                                   std::make_shared<QuantizationParams>());
    std::array<float, 6> values = {1.0F, 3.0F, 2.0F, 1.0F, 4.0F, 2.0F};
    for (uint32_t document = 0; document < values.size(); ++document) {
        SparseVector vector{1, &term, values.data() + document};
        source->InsertVector(vector, document);
    }
    source->SortByValue(0);
    source->SortByValue(1);
    source->Finalize();

    std::stringstream stream;
    IOStreamWriter writer(stream);
    source->SerializeTermLayout(writer, source->GetTermDictCount());
    stream.seekg(0, std::ios::beg);

    auto restored = DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                                 common_param.allocator_.get(),
                                                                 SparseValueQuantizationType::FP32,
                                                                 nullptr,
                                                                 window_size,
                                                                 io_param,
                                                                 common_param);
    IOStreamReader reader(stream);
    restored->DeserializeTermLayout(reader, 2, values.size());

    Vector<uint32_t> query_terms(common_param.allocator_.get());
    query_terms.push_back(term);
    SindiQueryContext query_context(common_param.allocator_.get());
    query_context.query_term_buffers = restored->LoadQueryTermBuffers(query_terms);

    float query_value = 1.0F;
    SparseVector query{1, &term, &query_value};
    SINDIV2SearchParameter search_parameter;
    search_parameter.term_retain_threshold = 2;
    auto computer = std::make_shared<SparseTermComputer>(
        query, search_parameter, common_param.allocator_.get(), 2);

    std::array<float, window_size> distances{};
    restored->QueryWindow(distances.data(), 0, computer, false, query_context);
    REQUIRE(distances[0] == 0.0F);
    REQUIRE(distances[1] == -3.0F);
    REQUIRE(distances[2] == 0.0F);
    REQUIRE(distances[3] == 0.0F);

    distances.fill(0.0F);
    restored->QueryWindow(distances.data(), 1, computer, false, query_context);
    REQUIRE(distances[0] == -4.0F);
    REQUIRE(distances[1] == 0.0F);
}

#if HAVE_LIBAIO
TEST_CASE("DiskSindiTermDataCell batch loads async term payloads", "[ut][DiskSindiTermDataCell]") {
    fixtures::TempDir dir("disk_sindi_async_term_multiread");
    constexpr uint32_t term_id_limit = 32;
    constexpr uint32_t window_size = 4;

    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(
        fmt::format(R"({{"type":"async_io","file_path":"{}"}})", dir.GenerateRandomFile(true))));

    auto source =
        std::make_shared<MutableSindiTermDataCell>(term_id_limit,
                                                   window_size,
                                                   common_param.allocator_.get(),
                                                   SparseValueQuantizationType::FP32,
                                                   std::make_shared<QuantizationParams>());
    uint32_t first_ids[] = {2, 5};
    float first_values[] = {1.25F, 0.5F};
    SparseVector first{2, first_ids, first_values};
    source->InsertVector(first, 1);

    uint32_t second_ids[] = {2, 9};
    float second_values[] = {2.5F, 3.0F};
    SparseVector second{2, second_ids, second_values};
    source->InsertVector(second, 6);

    uint32_t third_ids[] = {5, 9};
    float third_values[] = {4.0F, 5.0F};
    SparseVector third{2, third_ids, third_values};
    source->InsertVector(third, 10);
    source->Finalize();

    std::stringstream stream;
    IOStreamWriter writer(stream);
    source->SerializeTermLayout(writer, source->GetTermDictCount());
    stream.seekg(0, std::ios::beg);

    auto restored = DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                                 common_param.allocator_.get(),
                                                                 SparseValueQuantizationType::FP32,
                                                                 nullptr,
                                                                 window_size,
                                                                 io_param,
                                                                 common_param);
    IOStreamReader reader(stream);
    restored->DeserializeTermLayout(reader, 3, 11);

    Vector<uint32_t> query_terms(common_param.allocator_.get());
    query_terms = {2, 5, 2, 7, 9, term_id_limit + 1};
    const auto buffers = restored->LoadQueryTermBuffers(query_terms);

    REQUIRE(buffers.size() == 3);
    REQUIRE(buffers.count(7) == 0);
    REQUIRE(buffers.count(term_id_limit + 1) == 0);

    const auto& term_two = buffers.at(2);
    REQUIRE(term_two.window_offsets.size() == 4);
    REQUIRE(term_two.window_offsets[0] == 0);
    REQUIRE(term_two.window_offsets[1] == 1);
    REQUIRE(term_two.window_offsets[2] == 2);
    REQUIRE(term_two.window_offsets[3] == 2);
    REQUIRE(term_two.IdsData()[0] == 1);
    REQUIRE(term_two.IdsData()[1] == 2);

    const auto& term_five = buffers.at(5);
    REQUIRE(term_five.window_offsets.size() == 4);
    REQUIRE(term_five.window_offsets[0] == 0);
    REQUIRE(term_five.window_offsets[1] == 1);
    REQUIRE(term_five.window_offsets[2] == 1);
    REQUIRE(term_five.window_offsets[3] == 2);
    REQUIRE(term_five.IdsData()[0] == 1);
    REQUIRE(term_five.IdsData()[1] == 2);

    const auto& term_nine = buffers.at(9);
    REQUIRE(term_nine.window_offsets.size() == 4);
    REQUIRE(term_nine.window_offsets[0] == 0);
    REQUIRE(term_nine.window_offsets[1] == 0);
    REQUIRE(term_nine.window_offsets[2] == 1);
    REQUIRE(term_nine.window_offsets[3] == 2);
    REQUIRE(term_nine.IdsData()[0] == 2);
    REQUIRE(term_nine.IdsData()[1] == 2);

    float values[2]{};
    std::memcpy(values, term_two.ValuesData(), sizeof(values));
    REQUIRE(values[0] == 1.25F);
    REQUIRE(values[1] == 2.5F);
    std::memcpy(values, term_five.ValuesData(), sizeof(values));
    REQUIRE(values[0] == 0.5F);
    REQUIRE(values[1] == 4.0F);
    std::memcpy(values, term_nine.ValuesData(), sizeof(values));
    REQUIRE(values[0] == 3.0F);
    REQUIRE(values[1] == 5.0F);

    SparseVector restored_first;
    restored->GetSparseVector(1, &restored_first, common_param.allocator_.get());
    REQUIRE(restored_first.len_ == 2);
    REQUIRE(restored_first.ids_[0] == 2);
    REQUIRE(restored_first.ids_[1] == 5);
    REQUIRE(restored_first.vals_[0] == 1.25F);
    REQUIRE(restored_first.vals_[1] == 0.5F);
    common_param.allocator_->Deallocate(restored_first.ids_);
    common_param.allocator_->Deallocate(restored_first.vals_);
}
#endif

TEST_CASE("DiskSindiTermDataCell expands sparse window metadata", "[ut][DiskSindiTermDataCell]") {
    fixtures::TempDir dir("disk_sindi_sparse_window_metadata");
    constexpr uint32_t term_id_limit = 32;
    constexpr uint32_t window_size = 4;
    constexpr uint32_t term_id = 7;

    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(
        fmt::format(R"({{"type":"mmap_io","file_path":"{}"}})", dir.GenerateRandomFile(true))));
    auto source =
        std::make_shared<MutableSindiTermDataCell>(term_id_limit,
                                                   window_size,
                                                   common_param.allocator_.get(),
                                                   SparseValueQuantizationType::FP32,
                                                   std::make_shared<QuantizationParams>());
    uint32_t ids[] = {term_id};
    float values[] = {1.0F};
    SparseVector vector;
    vector.len_ = 1;
    vector.ids_ = ids;
    vector.vals_ = values;
    source->InsertVector(vector, 1);
    source->InsertVector(vector, 9);
    source->Finalize();

    const auto term_dict_count = source->GetTermDictCount();
    std::stringstream stream;
    IOStreamWriter writer(stream);
    source->SerializeTermLayout(writer, term_dict_count);

    stream.seekg(0, std::ios::beg);
    IOStreamReader reader(stream);
    uint64_t serialized_term_dict_count = 0;
    StreamReader::ReadObj(reader, serialized_term_dict_count);
    REQUIRE(serialized_term_dict_count == term_dict_count);
    const auto term_dict_size =
        static_cast<uint64_t>(serialized_term_dict_count) * sizeof(DiskTermEntry);
    std::vector<DiskTermEntry> term_dict(term_dict_count);
    reader.Read(reinterpret_cast<char*>(term_dict.data()), term_dict_size);
    uint64_t payload_size = 0;
    StreamReader::ReadObj(reader, payload_size);
    const auto payload_start = reader.GetCursor();
    REQUIRE(writer.GetCursor() == payload_start + payload_size);
    const auto& entry = term_dict[term_id];
    REQUIRE(entry.posting_count == 2);
    reader.PushSeek(payload_start + entry.posting_payload_offset);
    uint32_t non_empty_window_count = 0;
    StreamReader::ReadObj(reader, non_empty_window_count);
    REQUIRE(non_empty_window_count == 2);
    TermWindowMeta first;
    TermWindowMeta second;
    StreamReader::ReadObj(reader, first);
    StreamReader::ReadObj(reader, second);
    reader.PopSeek();
    REQUIRE(first.window_id == 0);
    REQUIRE(first.posting_count == 1);
    REQUIRE(second.window_id == 2);
    REQUIRE(second.posting_count == 1);

    auto restored = DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                                 common_param.allocator_.get(),
                                                                 SparseValueQuantizationType::FP32,
                                                                 nullptr,
                                                                 window_size,
                                                                 io_param,
                                                                 common_param);
    reader.Seek(0);
    restored->DeserializeTermLayout(reader, 3, 10);

    Vector<uint32_t> query_terms(common_param.allocator_.get());
    query_terms.push_back(term_id);
    const auto buffers = restored->LoadQueryTermBuffers(query_terms);
    const auto& buffer = buffers.at(term_id);
    REQUIRE(buffer.window_offsets.size() == 4);
    REQUIRE(buffer.window_offsets[0] == 0);
    REQUIRE(buffer.window_offsets[1] == 1);
    REQUIRE(buffer.window_offsets[2] == 1);
    REQUIRE(buffer.window_offsets[3] == 2);
    REQUIRE(buffer.window_offsets.back() == 2);
    REQUIRE(buffer.IdsData()[0] == 1);
    REQUIRE(buffer.IdsData()[1] == 1);
}

TEST_CASE("DiskSindiTermDataCell rejects memory io", "[ut][DiskSindiTermDataCell]") {
    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();

    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));

    REQUIRE_THROWS_WITH(
        DiskSindiTermDataCellInterface::MakeInstance(10,
                                                     common_param.allocator_.get(),
                                                     SparseValueQuantizationType::FP32,
                                                     nullptr,
                                                     10000,
                                                     io_param,
                                                     common_param),
        Catch::Matchers::ContainsSubstring("unsupported SINDIV2 term io type"));
}

TEST_CASE("DiskSindiTermDataCell LRU eviction and query lifetime", "[ut][DiskSindiTermDataCell]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto* allocator = common.allocator_.get();
    MutableSindiTermDataCell source(10,
                                    10000,
                                    allocator,
                                    SparseValueQuantizationType::FP32,
                                    std::make_shared<QuantizationParams>());
    uint32_t ids[] = {1, 2, 3};
    float values[] = {1, 2, 3};
    SparseVector vector;
    vector.len_ = 3;
    vector.ids_ = ids;
    vector.vals_ = values;
    source.InsertVector(vector, 7);
    source.Finalize();
    std::stringstream stream;
    IOStreamWriter writer(stream);
    source.SerializeTermLayout(writer, source.GetTermDictCount());
    auto io = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"reader_io"})"));
    auto disk = DiskSindiTermDataCellInterface::MakeInstance(
        10, allocator, SparseValueQuantizationType::FP32, nullptr, 10000, io, common);
    IOStreamReader layout(stream);
    disk->DeserializeTermLayout(layout, 1, 8);
    auto reader = std::make_shared<StringReader>(stream.str());
    disk->SetIO(reader);
    auto load = [&](uint32_t term) {
        Vector<uint32_t> terms(allocator);
        terms.push_back(term);
        return disk->LoadQueryTermBuffers(terms);
    };
    disk->SetCacheCapacity(4096);
    auto memory = disk->GetMemoryUsage();
    load(1);
    auto entry_bytes = disk->GetMemoryUsage() - memory;
    REQUIRE(entry_bytes > 0);
    disk->SetCacheCapacity(entry_bytes * 2);
    reader->read_count = 0;
    load(1);
    load(2);
    auto retained = load(1);
    REQUIRE(reader->read_count == 2);
    REQUIRE(retained.at(1).owner != nullptr);
    load(3);  // term 2 is least recently used.
    load(1);
    REQUIRE(reader->read_count == 3);
    load(2);
    REQUIRE(reader->read_count == 4);
    REQUIRE(disk->GetMemoryUsage() <= memory + entry_bytes * 2);
    disk->SetCacheCapacity(0);
    REQUIRE(retained.at(1).IdsData()[0] == 7);
    float value;
    std::memcpy(&value, retained.at(1).ValuesData(), sizeof(value));
    REQUIRE(value == 1);
    load(1);
    load(1);
    REQUIRE(reader->read_count == 6);
    disk->SetCacheCapacity(entry_bytes - 1);
    load(1);
    load(1);
    REQUIRE(reader->read_count == 8);
    REQUIRE(disk->GetMemoryUsage() == memory);
    disk->SetCacheCapacity(4096);
    load(1);
    auto before_rebind = reader->read_count;
    disk->SetIO(reader);
    auto after_rebind = reader->read_count;
    REQUIRE(after_rebind > before_rebind);
    load(1);
    REQUIRE(reader->read_count == after_rebind + 1);
}

namespace {

class FailingMultiReadReader : public StringReader {
public:
    using StringReader::StringReader;

    bool
    MultiRead(uint8_t* /*dest*/,
              const uint64_t* /*lens*/,
              const uint64_t* /*offsets*/,
              uint64_t /*count*/) override {
        if (fail_multiread) {
            return false;
        }
        return false;
    }

    bool fail_multiread{true};
};

class EvenLimitFilter : public Filter {
public:
    explicit EvenLimitFilter(uint64_t* remaining = nullptr) : remaining_(remaining) {
    }

    bool
    CheckValid(int64_t id) const override {
        if (remaining_ != nullptr && *remaining_ > 0) {
            --(*remaining_);
        }
        return (id % 2) == 0;
    }

private:
    uint64_t* remaining_{nullptr};
};

}  // namespace

TEST_CASE("DiskSindiTermDataCell covers serialize, IO rebind, search, and heap paths",
          "[ut][DiskSindiTermDataCell]") {
    fixtures::TempDir dir("disk_sindi_comprehensive");
    constexpr uint32_t term_id_limit = 16;
    constexpr uint32_t window_size = 4;

    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto* allocator = common.allocator_.get();

    // Build source with 2 windows (docs 0..3 in window 0; doc 5 in window 1).
    MutableSindiTermDataCell source(term_id_limit,
                                    window_size,
                                    allocator,
                                    SparseValueQuantizationType::FP32,
                                    std::make_shared<QuantizationParams>());
    for (uint32_t doc = 0; doc < 4; ++doc) {
        uint32_t tids[] = {1, 2};
        float tvals[] = {static_cast<float>(doc + 1), static_cast<float>(doc + 1) * 0.5F};
        SparseVector v{2, tids, tvals};
        source.InsertVector(v, doc);
    }
    {
        uint32_t tids[] = {2};
        float tvals[] = {2.0F};
        SparseVector v{1, tids, tvals};
        source.InsertVector(v, 5);
    }
    source.Finalize();

    const uint32_t term_dict_count = source.GetTermDictCount();
    std::stringstream serialized_stream;
    IOStreamWriter writer(serialized_stream);
    source.SerializeTermLayout(writer, term_dict_count);
    const std::string serialized_bytes = serialized_stream.str();

    SECTION(
        "unbound serialize, LoadQueryTermBuffers, SetIO before deserialize, and ReaderIO rebind") {
        auto buf_io = IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(
            R"({{"type":"buffer_io","file_path":"{}"}})", dir.GenerateRandomFile(true))));
        auto unbound =
            DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                         allocator,
                                                         SparseValueQuantizationType::FP32,
                                                         nullptr,
                                                         window_size,
                                                         buf_io,
                                                         common);

        Vector<uint32_t> qterms(allocator);
        qterms.push_back(1);
        REQUIRE(unbound->LoadQueryTermBuffers(qterms).empty());

        std::stringstream empty_out;
        IOStreamWriter empty_writer(empty_out);
        REQUIRE_NOTHROW(unbound->SerializeTermLayout(empty_writer, 0));
        REQUIRE_THROWS_AS(unbound->SerializeTermLayout(empty_writer, 1), VsagException);

        // SetIO on unbound ReaderIO binds payload_layout_ from scratch.
        auto empty_reader_io =
            IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"reader_io"})"));
        auto reader_cell =
            DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                         allocator,
                                                         SparseValueQuantizationType::FP32,
                                                         nullptr,
                                                         window_size,
                                                         empty_reader_io,
                                                         common);
        auto empty_str_reader = std::make_shared<StringReader>(std::string{});
        REQUIRE_NOTHROW(reader_cell->SetIO(empty_str_reader));
        auto str_reader = std::make_shared<StringReader>(serialized_bytes);

        // Re-deserializing a ReaderIO cell with null reader hits init_io early return.
        auto null_reader_cell =
            DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                         allocator,
                                                         SparseValueQuantizationType::FP32,
                                                         nullptr,
                                                         window_size,
                                                         empty_reader_io,
                                                         common);
        {
            std::stringstream ss1(serialized_bytes);
            IOStreamReader r1(ss1);
            REQUIRE_NOTHROW(null_reader_cell->DeserializeTermLayout(r1, 2, 6));
        }
        {
            std::stringstream ss2(serialized_bytes);
            IOStreamReader r2(ss2);
            REQUIRE_NOTHROW(null_reader_cell->DeserializeTermLayout(r2, 2, 6));
        }

        // Pre-populated ReaderIOParameter with non-null reader hits init_io InitIO on first & second deserialize.
        auto populated_param = std::make_shared<ReaderIOParameter>();
        populated_param->reader = str_reader;
        auto prebound_cell =
            DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                         allocator,
                                                         SparseValueQuantizationType::FP32,
                                                         nullptr,
                                                         window_size,
                                                         populated_param,
                                                         common);
        {
            std::stringstream ss1(serialized_bytes);
            IOStreamReader r1(ss1);
            REQUIRE_NOTHROW(prebound_cell->DeserializeTermLayout(r1, 2, 6));
        }
        {
            std::stringstream ss2(serialized_bytes);
            IOStreamReader r2(ss2);
            REQUIRE_NOTHROW(prebound_cell->DeserializeTermLayout(r2, 2, 6));
        }

        // MultiRead failure throws INTERNAL_ERROR in LoadQueryTermBuffers.
        auto failing_cell =
            DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                         allocator,
                                                         SparseValueQuantizationType::FP32,
                                                         nullptr,
                                                         window_size,
                                                         empty_reader_io,
                                                         common);
        {
            std::stringstream ss(serialized_bytes);
            IOStreamReader r(ss);
            REQUIRE_NOTHROW(failing_cell->DeserializeTermLayout(r, 2, 6));
        }
        auto failing_reader = std::make_shared<FailingMultiReadReader>(serialized_bytes);
        REQUIRE_NOTHROW(failing_cell->SetIO(failing_reader));
        REQUIRE_THROWS_AS(failing_cell->LoadQueryTermBuffers(qterms), VsagException);
    }

    SECTION(
        "bound serialize, QueryWindow/GetSparseVector/CalcDistance edges, and heap insertion "
        "modes") {
        auto buf_io = IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(
            R"({{"type":"buffer_io","file_path":"{}"}})", dir.GenerateRandomFile(true))));
        auto disk = DiskSindiTermDataCellInterface::MakeInstance(term_id_limit,
                                                                 allocator,
                                                                 SparseValueQuantizationType::FP32,
                                                                 nullptr,
                                                                 window_size,
                                                                 buf_io,
                                                                 common);
        {
            std::stringstream ss(serialized_bytes);
            IOStreamReader r(ss);
            disk->DeserializeTermLayout(r, 2, 6);
        }

        // Bound SerializeTermLayout.
        std::stringstream reserialized;
        IOStreamWriter rw(reserialized);
        REQUIRE_NOTHROW(disk->SerializeTermLayout(rw, term_dict_count));
        REQUIRE_THROWS_AS(disk->SerializeTermLayout(rw, term_dict_count + 1), VsagException);

        // Load terms {1, 2}.
        Vector<uint32_t> loaded_terms(allocator);
        loaded_terms.push_back(1);
        loaded_terms.push_back(2);
        SindiQueryContext qctx(allocator);
        qctx.query_term_buffers = disk->LoadQueryTermBuffers(loaded_terms);

        // Query containing terms {1, 2, 9} where term 9 is missing from buffers.
        uint32_t q_ids[] = {1, 2, 9};
        float q_vals[] = {1.0F, 1.0F, 1.0F};
        SparseVector q_vec{3, q_ids, q_vals};
        SINDIV2SearchParameter sp;
        auto computer = std::make_shared<SparseTermComputer>(q_vec, sp, allocator, 2);

        // QueryWindow edge cases: missing term 9, out-of-range window 5, empty window 1 for term 1.
        std::array<float, window_size> dists{};
        disk->QueryWindow(dists.data(), 5, computer, false, qctx);
        disk->QueryWindow(dists.data(), 1, computer, false, qctx);

        // GetSparseVector edge cases: out-of-range window & doc with no terms.
        SparseVector empty_sv;
        disk->GetSparseVector(20, &empty_sv, allocator);
        REQUIRE(empty_sv.len_ == 0);
        REQUIRE(empty_sv.ids_ == nullptr);
        REQUIRE(empty_sv.vals_ == nullptr);
        disk->GetSparseVector(4, &empty_sv, allocator);
        REQUIRE(empty_sv.len_ == 0);

        // CalcDistanceByInnerId edge cases: missing term 9 & out-of-range window & valid doc 0.
        REQUIRE(disk->CalcDistanceByInnerId(computer, 20, qctx.query_term_buffers) == 1.0F);
        REQUIRE(disk->CalcDistanceByInnerId(computer, 0, qctx.query_term_buffers) < 1.0F);

        ReasoningContext reasoning_ctx(allocator);
        auto make_heap = [&]() {
            return MaxHeap{CompareByFirst{}, Vector<std::pair<float, InnerIdType>>(allocator)};
        };

        // 1. InsertHeapByWindow: KNN_SEARCH + PURE (with threshold reject, fill, eviction, reasoning_ctx,
        //    already-full heap, missing term, and out-of-range window).
        {
            InnerSearchParam param;
            param.ef = 2;
            param.enable_reorder = false;
            param.distance_threshold = 0.5F;
            param.reasoning_ctx = &reasoning_ctx;

            auto heap = make_heap();
            std::array<float, window_size> w_dists{-0.2F, -1.0F, -2.0F, -3.0F};
            REQUIRE_FALSE(disk->InsertHeapByWindow(w_dists.data(),
                                                   0,
                                                   computer,
                                                   heap,
                                                   param,
                                                   0,
                                                   InnerSearchMode::KNN_SEARCH,
                                                   false,
                                                   qctx));
            REQUIRE(heap.size() == 2);

            // Already-full heap + threshold reject in insert_candidate_into_heap + out-of-range window.
            w_dists = {-0.1F, -4.0F, -0.2F, -5.0F};
            REQUIRE_FALSE(disk->InsertHeapByWindow(w_dists.data(),
                                                   0,
                                                   computer,
                                                   heap,
                                                   param,
                                                   0,
                                                   InnerSearchMode::KNN_SEARCH,
                                                   false,
                                                   qctx));
            REQUIRE_FALSE(disk->InsertHeapByWindow(w_dists.data(),
                                                   5,
                                                   computer,
                                                   heap,
                                                   param,
                                                   0,
                                                   InnerSearchMode::KNN_SEARCH,
                                                   false,
                                                   qctx));
        }

        // 2. InsertHeapByWindow: KNN_SEARCH + WITH_FILTER (filter reject in initial fill & second loop).
        {
            InnerSearchParam param;
            param.ef = 1;
            param.is_inner_id_allowed = std::make_shared<EvenLimitFilter>();
            param.reasoning_ctx = &reasoning_ctx;

            auto heap = make_heap();
            std::array<float, window_size> w_dists{-0.5F, -1.0F, -4.0F, -5.0F};
            // Swap order by testing doc 1 rejected in fill if doc 0 has dist 0.0 (not < 0).
            w_dists = {0.0F, -1.0F, -0.5F, -5.0F};
            REQUIRE_FALSE(disk->InsertHeapByWindow(w_dists.data(),
                                                   0,
                                                   computer,
                                                   heap,
                                                   param,
                                                   0,
                                                   InnerSearchMode::KNN_SEARCH,
                                                   true,
                                                   qctx));
            REQUIRE(heap.size() == 1);
            REQUIRE(heap.top().second == 2);
        }

        // 3. InsertHeapByWindow: KNN_SEARCH + WITH_FILTER_LIMIT (early return in initial fill & second loop).
        {
            uint64_t remaining = 1;
            InnerSearchParam param;
            param.ef = 2;
            param.is_inner_id_allowed = std::make_shared<EvenLimitFilter>(&remaining);
            param.reasoning_ctx = &reasoning_ctx;

            auto heap = make_heap();
            std::array<float, window_size> w_dists{-1.0F, -2.0F, -3.0F, -4.0F};
            REQUIRE(disk->InsertHeapByWindow(w_dists.data(),
                                             0,
                                             computer,
                                             heap,
                                             param,
                                             0,
                                             InnerSearchMode::KNN_SEARCH,
                                             true,
                                             qctx,
                                             &remaining));

            // Full heap -> hits second-loop limit check.
            remaining = 1;
            param.ef = 1;
            auto full_heap = make_heap();
            full_heap.emplace(-0.5F, 0);
            w_dists = {-1.0F, -2.0F, -3.0F, -4.0F};
            REQUIRE(disk->InsertHeapByWindow(w_dists.data(),
                                             0,
                                             computer,
                                             full_heap,
                                             param,
                                             0,
                                             InnerSearchMode::KNN_SEARCH,
                                             true,
                                             qctx,
                                             &remaining));
        }

        // 4. InsertHeapByWindow: RANGE_SEARCH (PURE, WITH_FILTER, WITH_FILTER_LIMIT; duplicate id across terms 1 & 2).
        {
            InnerSearchParam param;
            param.radius = 0.5F;
            param.reasoning_ctx = &reasoning_ctx;

            auto heap_pure = make_heap();
            std::array<float, window_size> w_dists{-1.0F, -2.0F, -0.1F, -3.0F};
            REQUIRE_FALSE(disk->InsertHeapByWindow(w_dists.data(),
                                                   0,
                                                   computer,
                                                   heap_pure,
                                                   param,
                                                   0,
                                                   InnerSearchMode::RANGE_SEARCH,
                                                   false,
                                                   qctx));
            REQUIRE(heap_pure.size() == 3);

            param.is_inner_id_allowed = std::make_shared<EvenLimitFilter>();
            auto heap_filt = make_heap();
            w_dists = {-1.0F, -2.0F, -3.0F, -4.0F};
            REQUIRE_FALSE(disk->InsertHeapByWindow(w_dists.data(),
                                                   0,
                                                   computer,
                                                   heap_filt,
                                                   param,
                                                   0,
                                                   InnerSearchMode::RANGE_SEARCH,
                                                   true,
                                                   qctx));
            REQUIRE(heap_filt.size() == 2);

            uint64_t remaining = 1;
            param.is_inner_id_allowed = std::make_shared<EvenLimitFilter>(&remaining);
            auto heap_lim = make_heap();
            w_dists = {-1.0F, -2.0F, -3.0F, -4.0F};
            REQUIRE(disk->InsertHeapByWindow(w_dists.data(),
                                             0,
                                             computer,
                                             heap_lim,
                                             param,
                                             0,
                                             InnerSearchMode::RANGE_SEARCH,
                                             true,
                                             qctx,
                                             &remaining));
        }

        // 5. InsertHeapByDists: KNN_SEARCH (full heap, WITH_FILTER_LIMIT) & RANGE_SEARCH (PURE, WITH_FILTER, WITH_FILTER_LIMIT).
        {
            InnerSearchParam param;
            param.ef = 1;
            param.radius = 0.5F;
            param.reasoning_ctx = &reasoning_ctx;

            auto full_heap = make_heap();
            full_heap.emplace(-0.5F, 0);
            std::array<float, window_size> d_dists{-1.0F, -2.0F, -3.0F, -4.0F};
            REQUIRE_FALSE(disk->InsertHeapByDists(d_dists.data(),
                                                  window_size,
                                                  full_heap,
                                                  param,
                                                  0,
                                                  InnerSearchMode::KNN_SEARCH,
                                                  false));

            uint64_t remaining = 1;
            param.ef = 2;
            param.is_inner_id_allowed = std::make_shared<EvenLimitFilter>(&remaining);
            auto lim_heap_1 = make_heap();
            d_dists = {-1.0F, -2.0F, -3.0F, -4.0F};
            REQUIRE(disk->InsertHeapByDists(d_dists.data(),
                                            window_size,
                                            lim_heap_1,
                                            param,
                                            0,
                                            InnerSearchMode::KNN_SEARCH,
                                            true,
                                            &remaining));

            remaining = 1;
            param.ef = 1;
            auto lim_heap_2 = make_heap();
            lim_heap_2.emplace(-0.5F, 0);
            d_dists = {-1.0F, -2.0F, -3.0F, -4.0F};
            REQUIRE(disk->InsertHeapByDists(d_dists.data(),
                                            window_size,
                                            lim_heap_2,
                                            param,
                                            0,
                                            InnerSearchMode::KNN_SEARCH,
                                            true,
                                            &remaining));

            auto range_pure = make_heap();
            d_dists = {-1.0F, -2.0F, -0.1F, -3.0F};
            REQUIRE_FALSE(disk->InsertHeapByDists(d_dists.data(),
                                                  window_size,
                                                  range_pure,
                                                  param,
                                                  0,
                                                  InnerSearchMode::RANGE_SEARCH,
                                                  false));
            REQUIRE(range_pure.size() == 3);

            param.is_inner_id_allowed = std::make_shared<EvenLimitFilter>();
            auto range_filt = make_heap();
            d_dists = {-1.0F, -2.0F, -3.0F, -4.0F};
            REQUIRE_FALSE(disk->InsertHeapByDists(d_dists.data(),
                                                  window_size,
                                                  range_filt,
                                                  param,
                                                  0,
                                                  InnerSearchMode::RANGE_SEARCH,
                                                  true));
            REQUIRE(range_filt.size() == 2);

            remaining = 1;
            param.is_inner_id_allowed = std::make_shared<EvenLimitFilter>(&remaining);
            auto range_lim = make_heap();
            d_dists = {-1.0F, -2.0F, -3.0F, -4.0F};
            REQUIRE(disk->InsertHeapByDists(d_dists.data(),
                                            window_size,
                                            range_lim,
                                            param,
                                            0,
                                            InnerSearchMode::RANGE_SEARCH,
                                            true,
                                            &remaining));
        }
    }
}
