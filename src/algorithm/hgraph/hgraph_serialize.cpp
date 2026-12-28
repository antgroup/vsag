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
#include <array>
#include <limits>
#include <nlohmann/json.hpp>

#include "common.h"
#include "datacell/rabitq_split_datacell.h"
#include "datacell/sparse_graph_datacell.h"
#include "hgraph.h"
#include "hgraph_component_names.h"  // IWYU pragma: keep
#include "hgraph_pipnn_add.h"
#include "impl/heap/standard_heap.h"
#include "impl/odescent/odescent_graph_builder.h"
#include "impl/pruning_strategy.h"
#include "storage/chunked_stream_writer.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/stream_reader.h"
#include "storage/tlv_section.h"
#include "typing.h"
#include "utils/slow_task_timer.h"
#include "utils/util_functions.h"
#include "vsag/options.h"

namespace vsag {

namespace {

constexpr uint64_t K_MCI_FORMAT_VERSION = 2;

// Validate both fields before any reader uses them. Only unmarked legacy
// snapshots may omit the logical count. Zero is a valid count for an empty graph.
std::optional<uint64_t>
serialized_label_count(const JsonType& basic_info) {
    if (basic_info.Contains(K_HAS_DELETED_IDS) and not basic_info[K_HAS_DELETED_IDS].IsBool()) {
        throw VsagException(ErrorType::INVALID_BINARY, "invalid HGraph has_deleted_ids flag");
    }
    if (not basic_info.Contains("total_count")) {
        if (basic_info.Contains(K_HAS_DELETED_IDS) and basic_info[K_HAS_DELETED_IDS].GetBool()) {
            throw VsagException(ErrorType::INVALID_BINARY,
                                "HGraph marked deletions require total_count");
        }
        return std::nullopt;
    }
    if (not basic_info["total_count"].IsNumberUnsigned()) {
        throw VsagException(ErrorType::INVALID_BINARY, "invalid HGraph total_count");
    }
    return basic_info["total_count"].GetUint64();
}

// Non-MCI graphs have no clique bitmap. Sort the IDs for deterministic snapshots.
Vector<InnerIdType>
snapshot_deleted_ids(const LabelTable& labels, Allocator* allocator) {
    auto ids = labels.GetAllDeletedIds(allocator);
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::string
dump_basic_info_for_log(const JsonType& basic_info) {
    JsonType log_basic_info = basic_info;  // NOLINT(performance-unnecessary-copy-initialization)
    if (log_basic_info.Contains(INDEX_PARAM) and log_basic_info[INDEX_PARAM].IsString()) {
        auto index_param = JsonType::Parse(log_basic_info[INDEX_PARAM].GetString(), false);
        if (not index_param.IsDiscarded() and index_param.IsObject()) {
            log_basic_info[INDEX_PARAM].SetJson(index_param);
        }
    }
    return log_basic_info.Dump(4);
}

class PayloadChecksumStreamReader : public StreamReader {
public:
    PayloadChecksumStreamReader(StreamReader& reader, const StreamBlockHeader& header)
        : StreamReader(header.value_len),
          reader_(reader),
          expected_checksum_(header.payload_checksum) {
    }

    void
    Read(char* data, uint64_t size) override {
        const auto cursor = reader_.GetCursor();
        if (cursor > length_ || size > length_ - cursor) {
            throw VsagException(ErrorType::READ_ERROR,
                                "checksum stream reader exceeds payload boundary");
        }
        if (cursor > checksum_cursor_) {
            checksum_range(checksum_cursor_, cursor - checksum_cursor_);
        }

        reader_.Read(data, size);
        if (cursor + size > checksum_cursor_) {
            const auto checksum_offset = checksum_cursor_ > cursor ? checksum_cursor_ - cursor : 0;
            const auto checksum_size = size - checksum_offset;
            crc_ = StreamHeader::UpdateChecksum(
                crc_, std::string_view(data + checksum_offset, checksum_size));
            checksum_cursor_ += checksum_size;
        }
    }

    void
    Seek(uint64_t cursor) override {
        if (cursor > length_) {
            throw VsagException(ErrorType::READ_ERROR,
                                "checksum stream reader seek exceeds payload boundary");
        }
        reader_.Seek(cursor);
    }

    [[nodiscard]] uint64_t
    GetCursor() const override {
        return reader_.GetCursor();
    }

    void
    Validate() {
        if (checksum_cursor_ < length_) {
            checksum_range(checksum_cursor_, length_ - checksum_cursor_);
        }
        if (StreamHeader::FinalizeChecksum(crc_) != expected_checksum_) {
            throw VsagException(ErrorType::INVALID_BINARY,
                                "streaming block payload checksum mismatch");
        }
    }

private:
    void
    checksum_range(uint64_t offset, uint64_t size) {
        constexpr uint64_t k_buffer_size = 8192;
        std::array<char, k_buffer_size> buffer{};
        const auto original_cursor = reader_.GetCursor();
        reader_.Seek(offset);
        uint64_t remaining = size;
        while (remaining > 0) {
            const auto read_size = std::min<uint64_t>(remaining, k_buffer_size);
            reader_.Read(buffer.data(), read_size);
            crc_ = StreamHeader::UpdateChecksum(crc_, std::string_view(buffer.data(), read_size));
            remaining -= read_size;
        }
        checksum_cursor_ += size;
        reader_.Seek(original_cursor);
    }

private:
    StreamReader& reader_;
    uint32_t expected_checksum_{0};
    uint32_t crc_{StreamHeader::InitialChecksum()};
    uint64_t checksum_cursor_{0};
};

}  // namespace

void
HGraph::serialize_basic_info_v0_14(StreamWriter& writer) const {
    StreamWriter::WriteObj(writer, this->use_reorder_);
    StreamWriter::WriteObj(writer, this->dim_);
    StreamWriter::WriteObj(writer, this->metric_);
    uint64_t max_level = this->route_graphs_.size();
    StreamWriter::WriteObj(writer, max_level);
    StreamWriter::WriteObj(writer, this->entry_point_id_);
    StreamWriter::WriteObj(writer, this->ef_construct_);
    StreamWriter::WriteObj(writer, this->mult_);
    auto capacity = this->max_capacity_.load();
    StreamWriter::WriteObj(writer, capacity);
    StreamWriter::WriteVector(writer, this->label_table_->label_table_);

    uint64_t size = this->label_table_->GetRemapSize();
    StreamWriter::WriteObj(writer, size);
    this->label_table_->ForEachRemap([&writer](LabelType key, InnerIdType value) {
        StreamWriter::WriteObj(writer, key);
        StreamWriter::WriteObj(writer, value);
    });
}

void
HGraph::deserialize_basic_info_v0_14(StreamReader& reader) {
    StreamReader::ReadObj(reader, this->use_reorder_);
    StreamReader::ReadObj(reader, this->dim_);
    StreamReader::ReadObj(reader, this->metric_);
    uint64_t max_level;
    StreamReader::ReadObj(reader, max_level);
    for (uint64_t i = 0; i < max_level; ++i) {
        this->route_graphs_.emplace_back(this->generate_one_route_graph());
    }
    StreamReader::ReadObj(reader, this->entry_point_id_);
    StreamReader::ReadObj(reader, this->ef_construct_);
    StreamReader::ReadObj(reader, this->mult_);
    InnerIdType capacity;
    StreamReader::ReadObj(reader, capacity);
    this->max_capacity_.store(capacity);
    StreamReader::ReadVector(reader, this->label_table_->label_table_);

    uint64_t size;
    StreamReader::ReadObj(reader, size);
    this->label_table_->ResetRemap(size);
    for (uint64_t i = 0; i < size; ++i) {
        LabelType key;
        StreamReader::ReadObj(reader, key);
        InnerIdType value;
        StreamReader::ReadObj(reader, value);
        this->label_table_->InsertRemap(key, value);
    }
    // Restore total_count from label_remap size
    this->label_table_->total_count_.store(static_cast<int64_t>(size));
}

#define TO_JSON_BASE64(json_obj, var) json_obj[#var].SetString(base64_encode_obj(this->var##_));

JsonType
HGraph::serialize_basic_info() const {
    JsonType jsonify_basic_info;
    jsonify_basic_info["use_reorder"].SetBool(this->use_reorder_);
    jsonify_basic_info["reorder_by_base"].SetBool(this->reorder_by_base_);
    jsonify_basic_info["dim"].SetInt(this->dim_);
    jsonify_basic_info["metric"].SetInt(static_cast<int64_t>(this->metric_));
    jsonify_basic_info["entry_point_id"].SetInt(this->entry_point_id_);
    jsonify_basic_info["ef_construct"].SetUint64(this->ef_construct_);
    jsonify_basic_info["extra_info_size"].SetUint64(this->extra_info_size_);
    jsonify_basic_info["data_type"].SetInt(static_cast<int64_t>(this->data_type_));
    jsonify_basic_info["persist_source_id"].SetBool(this->persist_source_id_);
    jsonify_basic_info[HGRAPH_USE_MCI].SetBool(this->mci_parameters_.enabled);
    if (this->mci_parameters_.enabled) {
        jsonify_basic_info["mci_format_version"].SetUint64(K_MCI_FORMAT_VERSION);
    }
    // logger::debug("mult: {}", this->mult_);
    TO_JSON_BASE64(jsonify_basic_info, mult);
    jsonify_basic_info["max_capacity"].SetUint64(this->max_capacity_.load());
    jsonify_basic_info["total_count"].SetUint64(this->total_count_.load());
    {
        std::shared_lock codes_lock(this->persistent_codes_mutex_);
        if (not this->pending_code_writes_.empty()) {
            nlohmann::json pending = nlohmann::json::array();
            for (const auto& [id, mask] : this->pending_code_writes_) {
                pending.push_back({id, mask});
            }
            jsonify_basic_info["pending_code_writes"].SetJson(JsonType::Parse(pending.dump()));
        }
    }
    jsonify_basic_info["max_level"].SetUint64(this->route_graphs_.size());
    jsonify_basic_info[INDEX_PARAM].SetString(this->create_param_ptr_->ToString());

    return jsonify_basic_info;
}

#define FROM_JSON(json_obj, var, type)                   \
    do {                                                 \
        if ((json_obj).Contains(#var)) {                 \
            this->var##_ = (json_obj)[#var].Get##type(); \
        }                                                \
    } while (0)

#define FROM_JSON_BASE64(json_obj, var) \
    base64_decode_obj((json_obj)[#var].GetString(), this->var##_);

void
HGraph::deserialize_basic_info(const JsonType& jsonify_basic_info) {
    logger::debug("jsonify_basic_info:\n{}", dump_basic_info_for_log(jsonify_basic_info));
    this->pending_code_writes_.clear();
    if (jsonify_basic_info.Contains("pending_code_writes")) {
        const auto pending =
            nlohmann::json::parse(jsonify_basic_info["pending_code_writes"].Dump());
        for (const auto& entry : pending) {
            this->pending_code_writes_.emplace(entry.at(0).get<InnerIdType>(),
                                               entry.at(1).get<uint8_t>());
        }
    }
    FROM_JSON(jsonify_basic_info, use_reorder, Bool);
    this->reorder_by_base_ = false;
    FROM_JSON(jsonify_basic_info, reorder_by_base, Bool);
    FROM_JSON(jsonify_basic_info, dim, Int);
    if (jsonify_basic_info.Contains("metric")) {
        this->metric_ = static_cast<MetricType>(jsonify_basic_info["metric"].GetInt());
    }
    FROM_JSON(jsonify_basic_info, entry_point_id, Int);
    FROM_JSON(jsonify_basic_info, ef_construct, Uint64);
    FROM_JSON(jsonify_basic_info, extra_info_size, Uint64);
    if (jsonify_basic_info.Contains("data_type")) {
        this->data_type_ = static_cast<DataTypes>(jsonify_basic_info["data_type"].GetInt());
    }
    if (jsonify_basic_info.Contains("persist_source_id")) {
        this->persist_source_id_ = jsonify_basic_info["persist_source_id"].GetBool();
    }
    if (jsonify_basic_info.Contains("use_mci")) {
        this->mci_parameters_.enabled = jsonify_basic_info[HGRAPH_USE_MCI].GetBool();
        if (this->mci_parameters_.enabled and this->mci_cliques_ == nullptr) {
            this->mci_cliques_ = std::make_shared<CliqueDataCell>(this->allocator_);
        }
    }
    FROM_JSON_BASE64(jsonify_basic_info, mult);
    // logger::debug("mult: {}", this->mult_);
    auto max_capacity = jsonify_basic_info["max_capacity"].GetUint64();
    if (max_capacity > std::numeric_limits<InnerIdType>::max()) {
        throw VsagException(
            ErrorType::INVALID_BINARY,
            fmt::format("HGraph max_capacity {} exceeds InnerIdType limit", max_capacity));
    }
    if (jsonify_basic_info.Contains("total_count")) {
        const auto reserved_count = jsonify_basic_info["total_count"].GetUint64();
        if (reserved_count > max_capacity or
            reserved_count > std::numeric_limits<InnerIdType>::max()) {
            throw VsagException(ErrorType::INVALID_BINARY,
                                "HGraph total_count exceeds capacity or InnerIdType limit");
        }
    }
    this->max_capacity_.store(static_cast<InnerIdType>(max_capacity));

    auto max_level = jsonify_basic_info["max_level"].GetUint64();
    for (uint64_t i = 0; i < max_level; ++i) {
        this->route_graphs_.emplace_back(this->generate_one_route_graph());
    }
    if (jsonify_basic_info.Contains(INDEX_PARAM)) {
        std::string index_param_string = jsonify_basic_info[INDEX_PARAM].GetString();
        HGraphParameterPtr index_param = std::make_shared<HGraphParameter>();
        index_param->data_type = this->data_type_;
        index_param->FromString(index_param_string);
        if (not this->create_param_ptr_->CheckCompatibility(index_param)) {
            auto message = fmt::format("HGraph index parameter not match, current: {}, new: {}",
                                       this->create_param_ptr_->ToString(),
                                       index_param->ToString());
            logger::error(message);
            throw VsagException(ErrorType::INVALID_ARGUMENT, message);
        }
        auto effective_param = std::make_shared<HGraphParameter>(
            *std::static_pointer_cast<HGraphParameter>(this->create_param_ptr_));
        effective_param->resize_increase_count_bit = index_param->resize_increase_count_bit;
        this->create_param_ptr_ = effective_param;
        this->resize_increase_count_bit_ = index_param->resize_increase_count_bit;
    }
}

// Magic header used to mark presence of an appended source_id_table block,
// enabling backward-compatible Deserialize against legacy index files written
// before source_id_table_ persistence was implemented.
static constexpr uint64_t SOURCE_ID_TABLE_MAGIC = 0x534F555243454944ULL;  // "SOURCEID"

void
HGraph::serialize_label_info(StreamWriter& writer) const {
    if (this->support_duplicate_) {
        this->label_table_->Serialize(writer);
    } else {
        StreamWriter::WriteVector(writer, this->label_table_->label_table_);
        uint64_t size = this->label_table_->GetRemapSize();
        StreamWriter::WriteObj(writer, size);
        this->label_table_->ForEachRemap([&writer](LabelType key, InnerIdType value) {
            StreamWriter::WriteObj(writer, key);
            StreamWriter::WriteObj(writer, value);
        });
    }

    // Append source_id_table_ block: [magic][count][str0][str1]...
    // Only persist when persist_source_id_ is enabled. Even an empty
    // source_id_table_ still emits the magic + count==0 so the reader can
    // unambiguously detect (and skip) the block.
    if (this->persist_source_id_) {
        const auto& sid_table = this->label_table_->GetSourceIdTableRef();
        StreamWriter::WriteObj(writer, SOURCE_ID_TABLE_MAGIC);
        uint64_t sid_count = sid_table.size();
        StreamWriter::WriteObj(writer, sid_count);
        for (uint64_t i = 0; i < sid_count; ++i) {
            StreamWriter::WriteString(writer, sid_table[i]);
        }
    }
}

void
HGraph::deserialize_label_info(StreamReader& reader, std::optional<uint64_t> logical_count) const {
    if (this->support_duplicate_) {
        this->label_table_->Deserialize(reader, logical_count);
    } else {
        StreamReader::ReadVector(reader, this->label_table_->label_table_);
        uint64_t size;
        StreamReader::ReadObj(reader, size);
        this->label_table_->ResetRemap(size);
        for (uint64_t i = 0; i < size; ++i) {
            LabelType key;
            StreamReader::ReadObj(reader, key);
            InnerIdType value;
            StreamReader::ReadObj(reader, value);
            this->label_table_->InsertRemap(key, value);
        }
        this->label_table_->total_count_.store(static_cast<int64_t>(size));
        this->label_table_->RebuildActivePaddingLabelIdsFromRemap();
    }

    // Optional source_id_table_ block. If the next 8 bytes don't match
    // SOURCE_ID_TABLE_MAGIC, the stream is from a legacy writer; rewind so
    // the parent reader can continue with the next field.
    const uint64_t cursor_before = reader.GetCursor();
    if (reader.Length() >= cursor_before + sizeof(uint64_t)) {
        uint64_t magic = 0;
        StreamReader::ReadObj(reader, magic);
        if (magic == SOURCE_ID_TABLE_MAGIC) {
            uint64_t sid_count = 0;
            StreamReader::ReadObj(reader, sid_count);
            // Defensive validation against corrupted / maliciously crafted
            // streams: an unchecked resize on a huge sid_count would cause
            // OOM / DoS. sid_count must not exceed the just-deserialized label
            // table size. It may be smaller (e.g. partial source_id assignment).
            const uint64_t label_table_size = this->label_table_->label_table_.size();
            if (sid_count > label_table_size) {
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    fmt::format("corrupted index: source_id_table sid_count ({}) "
                                                "exceeds label_table size ({})",
                                                sid_count,
                                                label_table_size));
            }
            Vector<std::string> sid_table(sid_count, std::string{}, allocator_);
            for (uint64_t i = 0; i < sid_count; ++i) {
                sid_table[i] = StreamReader::ReadString(reader);
            }
            this->label_table_->ReplaceSourceIdTable(std::move(sid_table));
        } else {
            reader.Seek(cursor_before);
        }
    }
}

void
HGraph::restore_deleted_ids(StreamReader& reader,
                            uint64_t payload_end,
                            uint64_t total,
                            bool exact_size) {
    auto& labels = *this->label_table_;
    uint64_t count = 0;
    StreamReader::ReadObj(reader, count);
    const auto cursor = reader.GetCursor();
    if (count == 0 or count > total or total > labels.label_table_.size() or cursor > payload_end or
        count > (payload_end - cursor) / sizeof(InnerIdType) or
        (exact_size and payload_end - cursor != count * sizeof(InnerIdType))) {
        throw VsagException(ErrorType::INVALID_BINARY, "invalid HGraph deleted ID count");
    }
    Vector<InnerIdType> ids(count, 0, this->allocator_);
    reader.Read(reinterpret_cast<char*>(ids.data()), count * sizeof(InnerIdType));
    if (ids.back() >= total or not std::is_sorted(ids.begin(), ids.end()) or
        std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
        throw VsagException(ErrorType::INVALID_BINARY, "invalid HGraph deleted IDs");
    }
    labels.RestoreDeletedIds(ids, total);
    this->delete_count_.store(static_cast<int64_t>(count));
}

void
HGraph::Serialize(StreamWriter& writer) const {
    std::unique_lock<std::mutex> mutation_lock(this->mci_mutation_mutex_, std::defer_lock);
    if (this->mci_parameters_.clique_retirement_interval != 0) {
        mutation_lock.lock();
        this->flush_pending_mci_single_adds();
    }
    if (this->ignore_reorder_) {
        this->use_reorder_ = false;
    }

    // FIXME(wxyu): this option is used for special purposes, like compatibility testing
    if (this->use_old_serial_format_) {
        CHECK_ARGUMENT(!pipnn_add_,
                       "incremental PiPNN state requires the current serialization format");
        if (this->use_conjugate_graph_) {
            throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                "HGraph conjugate graph does not support v0.14 serialization");
        }
        if (this->using_dedup_storage()) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "HGraph duplicate code slot mapping does not support v0.14 "
                                "serialization");
        }
        if (this->rabitq_fused_datacell_ != nullptr) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "HGraph RaBitQ fused datacell does not support v0.14 "
                                "serialization");
        }
        if (this->delete_count_.load() != 0) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "HGraph marked deletions do not support v0.14 serialization");
        }
        this->serialize_basic_info_v0_14(writer);
        this->basic_flatten_codes_->Serialize(writer);
        this->bottom_graph_->Serialize(writer);
        if (this->has_precise_reorder()) {
            this->high_precise_codes_->Serialize(writer);
        }
        for (const auto& route_graph : this->route_graphs_) {
            route_graph->Serialize(writer);
        }
        if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
            this->extra_infos_->Serialize(writer);
        }
        if (this->use_attribute_filter_ and this->attr_filter_index_ != nullptr) {
            this->attr_filter_index_->Serialize(writer);
        }
        return;
    }

    this->serialize_label_info(writer);
    if (this->using_dedup_storage()) {
        this->code_slot_map_->Serialize(writer);
    }
    this->basic_flatten_codes_->Serialize(writer);
    this->bottom_graph_->Serialize(writer);
    if (this->has_precise_reorder()) {
        this->high_precise_codes_->Serialize(writer);
    }
    for (const auto& route_graph : this->route_graphs_) {
        route_graph->Serialize(writer);
    }
    if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
        this->extra_infos_->Serialize(writer);
    }
    if (this->use_attribute_filter_ and this->attr_filter_index_ != nullptr) {
        this->attr_filter_index_->Serialize(writer);
    }
    if (create_new_raw_vector_) {
        this->raw_vector_->Serialize(writer);
    }
    auto jsonify_basic_info = this->serialize_basic_info();
    if (not this->mci_parameters_.enabled) {
        const auto deleted_ids = snapshot_deleted_ids(*this->label_table_, this->allocator_);
        if (not deleted_ids.empty()) {
            StreamWriter::WriteVector(writer, deleted_ids);
            jsonify_basic_info[K_HAS_DELETED_IDS].SetBool(true);
        }
    }

    if (this->mci_parameters_.enabled and this->mci_cliques_ != nullptr) {
        this->mci_cliques_->Serialize(writer);
    }
    if (this->use_conjugate_graph_) {
        std::shared_lock graph_lock(this->conjugate_graph_mutex_);
        this->conjugate_graph_->Serialize(writer);
    }

    if (pipnn_add_) {
        pipnn_add_->Write(writer, pipnn_param_.add_use_codes);
    }
    // serialize footer (introduced since v0.15)
    auto metadata = std::make_shared<Metadata>();
    metadata->Set(BASIC_INFO, jsonify_basic_info);
    if (this->support_duplicate_) {
        metadata->Set("duplicate_format_version", 1);
    }
    if (pipnn_add_) {
        pipnn_add_->WriteMetadata(*metadata, *this);
    }
    metadata->Set("has_conjugate_graph", this->use_conjugate_graph_);
    logger::debug(jsonify_basic_info.Dump());

    auto footer = std::make_shared<Footer>(metadata);
    footer->Write(writer);
}

// head = interface fields measured by a base-class-restricted dry run
// (covers optional fields like the graph duplicate tracker) + the 8B io
// size field written by ByteIO::Serialize
//
// The base class is qualified on purpose: it writes only the fixed
// interface-level fields (total_count, max_capacity, code_size, ...), while the
// derived Serialize would also emit the io data segment that the chunked stream
// writer records separately as its own frames. Calling the virtual form here
// would measure the whole component instead of just its head.
// ByteIO::Serialize emits the io size as one WriteObj and then the data, so a
// head frame is the interface-level fields plus that field. Measure the field
// rather than assuming sizeof(uint64_t): an encoding change in WriteObj would
// otherwise shift every recorded head boundary silently. The framing this
// relies on is pinned by the "ByteIO serialize framing" test in
// hgraph_chunked_serialize_test.cpp; if ByteIO::Serialize ever changes how it
// writes the size field, that test fails and this measurement must follow.
static uint64_t
io_size_field_bytes() {
    CountingStreamWriter counter;
    uint64_t io_size = 0;
    StreamWriter::WriteObj(counter, io_size);
    return counter.GetCursor();
}

static uint64_t
measure_head_size(const FlattenInterfacePtr& flatten) {
    CountingStreamWriter counter;
    flatten->FlattenInterface::Serialize(counter);
    return counter.GetCursor() + io_size_field_bytes();
}

static uint64_t
measure_head_size(const GraphInterfacePtr& graph) {
    CountingStreamWriter counter;
    graph->GraphInterface::Serialize(counter);
    return counter.GetCursor() + io_size_field_bytes();
}

void
HGraph::Serialize(SerializeWriter& writer, uint64_t chunk_size) const {
    std::unique_lock<std::mutex> mutation_lock(this->mci_mutation_mutex_, std::defer_lock);
    if (this->mci_parameters_.clique_retirement_interval != 0) {
        mutation_lock.lock();
        this->flush_pending_mci_single_adds();
    }
    if (this->ignore_reorder_) {
        this->use_reorder_ = false;
    }
    if (this->use_old_serial_format_) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "chunked serialization does not support v0.14 format");
    }

    ChunkedStreamWriter chunked_writer(writer, chunk_size);

    auto serialize_whole = [&chunked_writer](const char* name, const auto& serialize_func) {
        chunked_writer.BeginWholeComponent(name);
        serialize_func();
        chunked_writer.EndComponent();
    };
    // split a component into head / io data / tail frames when the
    // implementation exposes the strict three-part form (GetIOSize() > 0),
    // otherwise fall back to a single whole frame
    auto serialize_maybe_chunked =
        [&](const char* name, const auto& component, uint64_t head_size) {
            auto io_size = component->GetIOSize();
            if (io_size == 0) {
                serialize_whole(name, [&]() { component->Serialize(chunked_writer); });
                return;
            }
            chunked_writer.BeginChunkedComponent(name, head_size, io_size);
            component->Serialize(chunked_writer);
            chunked_writer.EndComponent();
        };

    // component order mirrors Serialize(StreamWriter&)
    serialize_whole(COMPONENT_LABEL_TABLE,
                    [this, &chunked_writer]() { this->serialize_label_info(chunked_writer); });
    if (this->using_dedup_storage()) {
        serialize_whole(COMPONENT_CODE_SLOT_MAP, [this, &chunked_writer]() {
            this->code_slot_map_->Serialize(chunked_writer);
        });
    }
    serialize_maybe_chunked(
        COMPONENT_BASE_CODES, basic_flatten_codes_, measure_head_size(basic_flatten_codes_));
    serialize_maybe_chunked(
        COMPONENT_BOTTOM_GRAPH, bottom_graph_, measure_head_size(bottom_graph_));
    if (this->has_precise_reorder()) {
        serialize_maybe_chunked(
            COMPONENT_PRECISE_CODES, high_precise_codes_, measure_head_size(high_precise_codes_));
    }
    serialize_whole(COMPONENT_ROUTE_GRAPHS, [this, &chunked_writer]() {
        for (const auto& route_graph : this->route_graphs_) {
            route_graph->Serialize(chunked_writer);
        }
    });
    if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
        serialize_whole(COMPONENT_EXTRA_INFOS, [this, &chunked_writer]() {
            this->extra_infos_->Serialize(chunked_writer);
        });
    }
    if (this->use_attribute_filter_ and this->attr_filter_index_ != nullptr) {
        serialize_whole(COMPONENT_ATTR_FILTER, [this, &chunked_writer]() {
            this->attr_filter_index_->Serialize(chunked_writer);
        });
    }
    if (create_new_raw_vector_) {
        serialize_maybe_chunked(COMPONENT_RAW_VECTOR, raw_vector_, measure_head_size(raw_vector_));
    }
    auto jsonify_basic_info = this->serialize_basic_info();
    if (not this->mci_parameters_.enabled) {
        const auto deleted_ids = snapshot_deleted_ids(*this->label_table_, this->allocator_);
        if (not deleted_ids.empty()) {
            serialize_whole(COMPONENT_DELETED_IDS,
                            [&]() { StreamWriter::WriteVector(chunked_writer, deleted_ids); });
            jsonify_basic_info[K_HAS_DELETED_IDS].SetBool(true);
        }
    }

    if (this->mci_parameters_.enabled and this->mci_cliques_ != nullptr) {
        serialize_whole(COMPONENT_MCI_CLIQUES, [this, &chunked_writer]() {
            this->mci_cliques_->Serialize(chunked_writer);
        });
    }
    // the conjugate graph is a tag adjacency map with no io extent behind it,
    // so it can only be a whole frame; the layout path still restores it as its
    // own concurrent task. Sparse under hand-fed Feedback, but Pretrain touches
    // one entry per searched tag, so treat its size as O(elements) rather than
    // small (uint32_t memory accounting caps it at 4 GiB)
    if (this->use_conjugate_graph_) {
        serialize_whole(COMPONENT_CONJUGATE_GRAPH, [this, &chunked_writer]() {
            std::shared_lock graph_lock(this->conjugate_graph_mutex_);
            this->conjugate_graph_->Serialize(chunked_writer);
        });
    }

    if (pipnn_add_) {
        serialize_whole("pipnn_incremental",
                        [&]() { pipnn_add_->Write(chunked_writer, pipnn_param_.add_use_codes); });
    }
    // footer: plaintext, outside any component/frame
    auto metadata = std::make_shared<Metadata>();
    metadata->Set(BASIC_INFO, jsonify_basic_info);
    if (this->support_duplicate_) {
        metadata->Set("duplicate_format_version", 1);
    }
    if (pipnn_add_) {
        pipnn_add_->WriteMetadata(*metadata, *this);
    }
    metadata->Set("has_conjugate_graph", this->use_conjugate_graph_);
    // physical bytes before the footer (same coordinate as the layout
    // offsets); chunked readers take the truth from the layout instead, the
    // key is recorded for formats and tools that consume the body as a whole
    metadata->Set("body_size", static_cast<int64_t>(chunked_writer.GetPhysicalCursor()));
    metadata->Set(CHUNKED_LAYOUT_KEY, chunked_writer.GetManifest().ToJson());
    auto footer = std::make_shared<Footer>(metadata);
    footer->Write(chunked_writer);
}

void
HGraph::SerializeStreaming(std::ostream& out_stream) const {
    SlowTaskTimer timer(this->GetName() + " Streaming Serialize");
    CHECK_ARGUMENT(!pipnn_add_,
                   "incremental PiPNN state requires file or binary-set serialization");
    if (this->mci_parameters_.enabled) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "HGraph MCI does not support streaming serialization");
    }
    // The manifest, checksum and payload must describe the same deletion snapshot.
    const auto deleted_ids = snapshot_deleted_ids(*this->label_table_, this->allocator_);
    IOStreamWriter writer(out_stream);
    auto metadata = this->make_streaming_header(not deleted_ids.empty());
    StreamHeader::Write(writer, metadata);
    if (not metadata->EmptyIndex()) {
        this->write_streaming_body(writer, deleted_ids);
    }
    StreamBlockHeader::WriteSectionEnd(writer);
}

MetadataPtr
HGraph::make_streaming_header(bool has_deleted_ids) const {
    auto metadata = std::make_shared<Metadata>();
    metadata->Set("format", "vsag_stream_v1");
    metadata->Set("index_name", this->GetName());

    auto jsonify_basic_info = this->serialize_basic_info();
    const bool include_precise_codes = this->has_precise_reorder() && !this->ignore_reorder_;
    if (this->ignore_reorder_) {
        jsonify_basic_info["use_reorder"].SetBool(false);
    }
    if (has_deleted_ids) {
        jsonify_basic_info[K_HAS_DELETED_IDS].SetBool(true);
    }
    metadata->Set(BASIC_INFO, jsonify_basic_info);
    if (this->support_duplicate_) {
        metadata->Set("duplicate_format_version", 1);
    }

    JsonType manifest;
    auto append_manifest = [&manifest](uint32_t tag, bool critical) {
        AppendStreamingManifestBlock(
            manifest, tag, StreamSerializationBlockCurrentVersion(tag), critical);
    };
    auto label_table_tag = static_cast<uint32_t>(StreamSerializationTag::LABEL_TABLE);
    auto base_codes_tag = static_cast<uint32_t>(StreamSerializationTag::BASE_CODES);
    auto bottom_graph_tag = static_cast<uint32_t>(StreamSerializationTag::BOTTOM_GRAPH);
    auto route_graphs_tag = static_cast<uint32_t>(StreamSerializationTag::ROUTE_GRAPHS);
    append_manifest(label_table_tag, StreamSerializationTagCritical(label_table_tag));
    if (has_deleted_ids) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::HGRAPH_DELETED_IDS);
        append_manifest(tag, StreamSerializationTagCritical(tag));
    }
    if (this->using_dedup_storage()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::CODE_SLOT_MAP);
        append_manifest(tag, StreamSerializationTagCritical(tag));
    }
    append_manifest(base_codes_tag, StreamSerializationTagCritical(base_codes_tag));
    append_manifest(bottom_graph_tag, StreamSerializationTagCritical(bottom_graph_tag));
    if (include_precise_codes) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::HIGH_PRECISION_CODES);
        append_manifest(tag, StreamSerializationTagCritical(tag));
    }
    append_manifest(route_graphs_tag, StreamSerializationTagCritical(route_graphs_tag));
    if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::EXTRA_INFO);
        append_manifest(tag, StreamSerializationTagCritical(tag));
    }
    if (this->use_attribute_filter_ && this->attr_filter_index_ != nullptr) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::ATTRIBUTE_FILTER);
        append_manifest(tag, StreamSerializationTagCritical(tag));
    }
    if (create_new_raw_vector_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::RAW_VECTOR);
        append_manifest(tag, StreamSerializationTagCritical(tag));
    }
    if (this->use_conjugate_graph_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::CONJUGATE_GRAPH);
        append_manifest(tag, StreamSerializationTagCritical(tag));
    }
    metadata->Set("block_manifest", manifest);
    // An all-marked graph still owns rows and tombstones that must round-trip.
    metadata->SetEmptyIndex(this->total_count_.load() == 0);
    return metadata;
}

void
HGraph::write_streaming_body(StreamWriter& writer, const Vector<InnerIdType>& deleted_ids) const {
    const bool include_precise_codes = this->has_precise_reorder() && !this->ignore_reorder_;

    auto label_table_tag = static_cast<uint32_t>(StreamSerializationTag::LABEL_TABLE);
    auto base_codes_tag = static_cast<uint32_t>(StreamSerializationTag::BASE_CODES);
    auto bottom_graph_tag = static_cast<uint32_t>(StreamSerializationTag::BOTTOM_GRAPH);
    auto route_graphs_tag = static_cast<uint32_t>(StreamSerializationTag::ROUTE_GRAPHS);

    WriteStreamingBlock(
        writer,
        label_table_tag,
        StreamSerializationTagCritical(label_table_tag),
        [this](StreamWriter& block_writer) { this->serialize_label_info(block_writer); });
    if (not deleted_ids.empty()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::HGRAPH_DELETED_IDS);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [&deleted_ids](StreamWriter& block) {
                StreamWriter::WriteVector(block, deleted_ids);
            });
    }
    if (this->using_dedup_storage()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::CODE_SLOT_MAP);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block_writer) {
                this->code_slot_map_->Serialize(block_writer);
            });
    }
    WriteStreamingBlock(writer,
                        base_codes_tag,
                        StreamSerializationTagCritical(base_codes_tag),
                        [this](StreamWriter& block_writer) {
                            this->basic_flatten_codes_->Serialize(block_writer);
                        });
    WriteStreamingBlock(
        writer,
        bottom_graph_tag,
        StreamSerializationTagCritical(bottom_graph_tag),
        [this](StreamWriter& block_writer) { this->bottom_graph_->Serialize(block_writer); });
    if (include_precise_codes) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::HIGH_PRECISION_CODES);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block_writer) {
                this->high_precise_codes_->Serialize(block_writer);
            });
    }
    WriteStreamingBlock(writer,
                        route_graphs_tag,
                        StreamSerializationTagCritical(route_graphs_tag),
                        [this](StreamWriter& block_writer) {
                            for (const auto& route_graph : this->route_graphs_) {
                                route_graph->Serialize(block_writer);
                            }
                        });
    if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::EXTRA_INFO);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block_writer) {
                this->extra_infos_->Serialize(block_writer);
            });
    }
    if (this->use_attribute_filter_ && this->attr_filter_index_ != nullptr) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::ATTRIBUTE_FILTER);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block_writer) {
                this->attr_filter_index_->Serialize(block_writer);
            });
    }
    if (create_new_raw_vector_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::RAW_VECTOR);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block_writer) {
                this->raw_vector_->Serialize(block_writer);
            });
    }
    if (this->use_conjugate_graph_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::CONJUGATE_GRAPH);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block_writer) {
                std::shared_lock graph_lock(this->conjugate_graph_mutex_);
                this->conjugate_graph_->Serialize(block_writer);
            });
    }
}

void
HGraph::deserialize_label_info_streaming(StreamReader& reader,
                                         std::optional<uint64_t> logical_count) const {
    if (this->support_duplicate_) {
        this->label_table_->Deserialize(reader, logical_count);
    } else {
        StreamReader::ReadVector(reader, this->label_table_->label_table_);
        uint64_t size;
        StreamReader::ReadObj(reader, size);
        this->label_table_->ResetRemap(size);
        for (uint64_t i = 0; i < size; ++i) {
            LabelType key;
            StreamReader::ReadObj(reader, key);
            InnerIdType value;
            StreamReader::ReadObj(reader, value);
            this->label_table_->InsertRemap(key, value);
        }
        this->label_table_->total_count_.store(static_cast<int64_t>(size));
        this->label_table_->RebuildActivePaddingLabelIdsFromRemap();
    }

    if (this->persist_source_id_) {
        uint64_t magic = 0;
        StreamReader::ReadObj(reader, magic);
        if (magic != SOURCE_ID_TABLE_MAGIC) {
            throw VsagException(ErrorType::READ_ERROR, "missing HGraph source_id_table marker");
        }
        uint64_t sid_count = 0;
        StreamReader::ReadObj(reader, sid_count);
        const uint64_t label_table_size = this->label_table_->label_table_.size();
        if (sid_count > label_table_size) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("corrupted index: source_id_table sid_count ({}) "
                                            "exceeds label_table size ({})",
                                            sid_count,
                                            label_table_size));
        }
        Vector<std::string> sid_table(sid_count, std::string{}, allocator_);
        for (uint64_t i = 0; i < sid_count; ++i) {
            sid_table[i] = StreamReader::ReadString(reader);
        }
        this->label_table_->ReplaceSourceIdTable(std::move(sid_table));
    }
}

void
HGraph::deserialize_streaming_body(StreamReader& reader, const MetadataPtr& metadata) {
    this->read_streaming_body(reader, metadata);
}

void
HGraph::load_streaming_body(StreamReader& reader,
                            const MetadataPtr& metadata,
                            const LoadParameters& parameters) {
    this->read_streaming_body(reader, metadata, &parameters);
}

void
HGraph::read_streaming_body(StreamReader& reader,
                            const MetadataPtr& metadata,
                            const LoadParameters* load_parameters) {
    auto basic_info = metadata->Get(BASIC_INFO);
    auto has_serialized_index_param = basic_info.Contains(INDEX_PARAM);
    const auto label_count = serialized_label_count(basic_info);
    const auto serialized_total_count = label_count.value_or(0);
    this->deserialize_basic_info(basic_info);
    if (this->mci_parameters_.enabled) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "HGraph MCI does not support streaming deserialization");
    }
    if (not has_serialized_index_param && this->using_dedup_storage()) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "HGraph deduplicate_storage requires serialized index parameter");
    }
    if (not label_count && this->using_dedup_storage()) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "HGraph deduplicate_storage requires serialized total_count");
    }

    int64_t dup_version = 0;
    if (metadata->Get("duplicate_format_version").IsNumberInteger()) {
        dup_version = metadata->Get("duplicate_format_version").GetInt();
    }
    this->label_table_->is_legacy_duplicate_format_ = (dup_version == 0);

    const bool has_deleted_ids =
        basic_info.Contains(K_HAS_DELETED_IDS) and basic_info[K_HAS_DELETED_IDS].GetBool();
    auto read_deleted_ids = [this, serialized_total_count](StreamReader& block) {
        this->restore_deleted_ids(block, block.Length(), serialized_total_count);
    };
    bool loaded_label_table = false;
    bool loaded_deleted_ids = false;
    bool loaded_code_slot_map = false;
    bool loaded_base_codes = false;
    bool loaded_bottom_graph = false;
    bool loaded_high_precision_codes = false;
    bool loaded_route_graphs = false;
    bool loaded_extra_info = false;
    bool loaded_attribute_filter = false;
    bool loaded_raw_vector = false;
    bool loaded_conjugate_graph = false;

    while (true) {
        auto block_header = StreamBlockHeader::Read(reader);
        if (block_header.IsSectionEnd()) {
            break;
        }
        BoundedForwardReader block_reader(&reader, block_header.value_len);
        if (!StreamSerializationBlockVersionSupported(block_header.tag,
                                                      block_header.block_version)) {
            if (block_header.IsCritical()) {
                throw VsagException(
                    ErrorType::UNSUPPORTED_INDEX_OPERATION,
                    fmt::format("unsupported HGraph streaming block version: tag={}, name={}, "
                                "version={}, flags={}, value_len={}",
                                block_header.tag,
                                StreamSerializationTagName(block_header.tag),
                                block_header.block_version,
                                block_header.flags,
                                block_header.value_len));
            }
            block_reader.SkipRemaining();
            continue;
        }

        switch (static_cast<StreamSerializationTag>(block_header.tag)) {
            case StreamSerializationTag::LABEL_TABLE:
                if (loaded_label_table) {
                    throw VsagException(ErrorType::INVALID_BINARY, "duplicate HGraph label table");
                }
                ReadSeekableBlockPayload(block_reader, block_header, [&](StreamReader& block) {
                    this->deserialize_label_info_streaming(block, label_count);
                    // Earlier v1 writers appended the deletion vector to the label table.
                    if (block.GetCursor() < block.Length()) {
                        if (has_deleted_ids) {
                            throw VsagException(ErrorType::INVALID_BINARY,
                                                "unexpected inline HGraph deleted IDs");
                        }
                        read_deleted_ids(block);
                    }
                });
                loaded_label_table = true;
                break;
                // 1.0 assigned 16 to this HGraph block. Newer branches already
            // use 16 for IVF bucket graphs, so only accept it in marked HGraph snapshots.
            case StreamSerializationTag::IVF_BUCKET_GRAPH:
            case StreamSerializationTag::HGRAPH_DELETED_IDS:
                if (not has_deleted_ids or not loaded_label_table or loaded_deleted_ids or
                    not block_header.IsCritical()) {
                    throw VsagException(ErrorType::INVALID_BINARY,
                                        "unexpected HGraph deleted IDs block");
                }
                ReadSeekableBlockPayload(block_reader, block_header, read_deleted_ids);
                loaded_deleted_ids = true;
                break;
            case StreamSerializationTag::CODE_SLOT_MAP:
                if (not this->using_dedup_storage()) {
                    throw VsagException(
                        ErrorType::INVALID_BINARY,
                        "HGraph streaming serialization has an unexpected code slot map block");
                }
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    this->code_slot_map_->Deserialize(block);
                });
                loaded_code_slot_map = true;
                break;
            case StreamSerializationTag::BASE_CODES:
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    this->basic_flatten_codes_->Deserialize(block);
                });
                loaded_base_codes = true;
                break;
            case StreamSerializationTag::BOTTOM_GRAPH:
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    this->bottom_graph_->Deserialize(block);
                });
                loaded_bottom_graph = true;
                break;
            case StreamSerializationTag::HIGH_PRECISION_CODES:
                if (this->has_precise_reorder()) {
                    constexpr const char* k_precise_reader = "precise_reader";
                    if (load_parameters != nullptr &&
                        load_parameters->HasReader(k_precise_reader)) {
                        auto reader_ptr = load_parameters->GetReader(k_precise_reader);
                        if (reader_ptr == nullptr) {
                            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                                "precise_reader is null");
                        }
                        if (reader_ptr->Size() != block_header.value_len) {
                            throw VsagException(
                                ErrorType::INVALID_ARGUMENT,
                                fmt::format("precise_reader size {} does not match streaming block "
                                            "payload size {}",
                                            reader_ptr->Size(),
                                            block_header.value_len));
                        }
                        auto read_func = [reader_ptr](uint64_t offset, uint64_t len, void* dest) {
                            reader_ptr->Read(offset, len, dest);
                        };
                        block_reader.SkipRemaining();
                        this->SetPreciseCodesIO(reader_ptr);
                        ReadFuncStreamReader external_reader(read_func, 0, reader_ptr->Size());
                        PayloadChecksumStreamReader checksum_reader(external_reader, block_header);
                        this->high_precise_codes_->Deserialize(checksum_reader);
                        checksum_reader.Validate();
                    } else {
                        ReadSeekableBlockPayload(
                            block_reader, block_header, [this](StreamReader& block) {
                                this->high_precise_codes_->Deserialize(block);
                            });
                    }
                    loaded_high_precision_codes = true;
                }
                break;
            case StreamSerializationTag::ROUTE_GRAPHS:
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    for (auto& route_graph : this->route_graphs_) {
                        route_graph->Deserialize(block);
                    }
                });
                loaded_route_graphs = true;
                break;
            case StreamSerializationTag::EXTRA_INFO:
                if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
                    ReadSeekableBlockPayload(
                        block_reader, block_header, [this](StreamReader& block) {
                            this->extra_infos_->Deserialize(block);
                        });
                    loaded_extra_info = true;
                }
                break;
            case StreamSerializationTag::ATTRIBUTE_FILTER:
                if (this->use_attribute_filter_ && this->attr_filter_index_ != nullptr) {
                    ReadSeekableBlockPayload(
                        block_reader, block_header, [this](StreamReader& block) {
                            this->attr_filter_index_->Deserialize(block);
                        });
                    loaded_attribute_filter = true;
                }
                break;
            case StreamSerializationTag::RAW_VECTOR:
                if (create_new_raw_vector_) {
                    ReadSeekableBlockPayload(
                        block_reader, block_header, [this](StreamReader& block) {
                            this->raw_vector_->Deserialize(block);
                        });
                    loaded_raw_vector = true;
                }
                break;
            case StreamSerializationTag::CONJUGATE_GRAPH:
                if (not this->use_conjugate_graph_) {
                    throw VsagException(
                        ErrorType::INVALID_ARGUMENT,
                        "serialized HGraph uses conjugate graph but the target does not");
                }
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    std::unique_lock graph_lock(this->conjugate_graph_mutex_);
                    auto result = this->conjugate_graph_->Deserialize(block);
                    if (not result) {
                        throw VsagException(result.error().type, result.error().message);
                    }
                });
                loaded_conjugate_graph = true;
                break;
            default:
                if (block_header.IsCritical()) {
                    throw VsagException(
                        ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        fmt::format("unknown HGraph streaming serialization block: tag={}, "
                                    "name={}, version={}, flags={}, value_len={}",
                                    block_header.tag,
                                    StreamSerializationTagName(block_header.tag),
                                    block_header.block_version,
                                    block_header.flags,
                                    block_header.value_len));
                }
                break;
        }
        block_reader.SkipRemaining();
    }

    if (has_deleted_ids and not loaded_deleted_ids) {
        throw VsagException(ErrorType::INVALID_BINARY, "missing HGraph deleted IDs block");
    }
    if (!loaded_label_table || !loaded_base_codes || !loaded_bottom_graph || !loaded_route_graphs) {
        throw VsagException(ErrorType::READ_ERROR,
                            "HGraph streaming serialization required block is missing");
    }
    if (this->using_dedup_storage() && !loaded_code_slot_map) {
        throw VsagException(ErrorType::READ_ERROR,
                            "HGraph streaming serialization code slot map block is missing");
    }
    if (this->has_precise_reorder() && !loaded_high_precision_codes) {
        throw VsagException(ErrorType::READ_ERROR,
                            "HGraph streaming serialization high precision block is missing");
    }
    if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr && !loaded_extra_info) {
        throw VsagException(ErrorType::READ_ERROR,
                            "HGraph streaming serialization extra info block is missing");
    }
    if (this->use_attribute_filter_ && this->attr_filter_index_ != nullptr &&
        !loaded_attribute_filter) {
        throw VsagException(ErrorType::READ_ERROR,
                            "HGraph streaming serialization attribute filter block is missing");
    }
    if (create_new_raw_vector_ && !loaded_raw_vector) {
        throw VsagException(ErrorType::READ_ERROR,
                            "HGraph streaming serialization raw vector block is missing");
    }
    auto new_size = max_capacity_.load();
    if (this->using_dedup_storage()) {
        auto logical_count = this->code_slot_map_->PublishedLogicalCount();
        auto physical_count = this->code_slot_map_->PhysicalCount();
        if (logical_count != serialized_total_count) {
            throw VsagException(ErrorType::INVALID_BINARY,
                                fmt::format("deduplicated HGraph logical count mismatch: {} != {}",
                                            logical_count,
                                            serialized_total_count));
        }
        if (logical_count > new_size) {
            throw VsagException(
                ErrorType::INVALID_BINARY,
                fmt::format("deduplicated HGraph logical count exceeds capacity: {} > {}",
                            logical_count,
                            new_size));
        }
        if (this->label_table_->label_table_.size() < logical_count) {
            throw VsagException(
                ErrorType::INVALID_BINARY,
                fmt::format("deduplicated HGraph label table is smaller than logical count: "
                            "{} < {}",
                            this->label_table_->label_table_.size(),
                            logical_count));
        }

        auto physical_capacity = std::numeric_limits<CodeSlotIdType>::max();
        auto validate_physical_flatten = [physical_count, &physical_capacity](
                                             const FlattenInterfacePtr& flatten, const char* name) {
            auto physical_flatten = GetCodeSlotPhysicalFlatten(flatten);
            auto actual_count = physical_flatten->TotalCount();
            if (actual_count != physical_count) {
                throw VsagException(
                    ErrorType::INVALID_BINARY,
                    fmt::format("deduplicated HGraph {} physical count mismatch: {} != {}",
                                name,
                                actual_count,
                                physical_count));
            }
            auto capacity = static_cast<CodeSlotIdType>(physical_flatten->max_capacity_);
            if (capacity < physical_count) {
                throw VsagException(
                    ErrorType::INVALID_BINARY,
                    fmt::format("deduplicated HGraph {} physical capacity is smaller than "
                                "physical count: {} < {}",
                                name,
                                capacity,
                                physical_count));
            }
            physical_capacity = std::min(physical_capacity, capacity);
        };
        validate_physical_flatten(this->basic_flatten_codes_, "base codes");
        if (this->has_precise_reorder()) {
            validate_physical_flatten(this->high_precise_codes_, "precise codes");
        }
        if (this->create_new_raw_vector_) {
            validate_physical_flatten(this->raw_vector_, "raw vectors");
        }
        for (InnerIdType inner_id = 0; inner_id < logical_count; ++inner_id) {
            (void)this->code_slot_map_->Resolve(inner_id);
        }

        this->physical_code_capacity_.store(physical_capacity, std::memory_order_release);
        this->code_slot_map_->ReserveLogicalSize(static_cast<InnerIdType>(new_size));
        this->total_count_.store(logical_count, std::memory_order_release);
        this->PublishThroughTotalCount();
    }
    this->neighbors_mutex_->Resize(new_size);
    pool_ = std::make_shared<VisitedListPool>(1, allocator_, new_size, allocator_);
    if (not this->using_dedup_storage()) {
        // Keep reservation and visibility separate: a failed Add may have reserved IDs
        // beyond the written codes. Older metadata without total_count uses the code count.
        const auto written_count = this->basic_flatten_codes_->TotalCount();
        this->total_count_ = std::max<uint64_t>(serialized_total_count, written_count);
        this->published_count_.store(written_count, std::memory_order_release);
    }
    if ((this->delete_count_.load() != 0 or (support_duplicate_ and label_count)) and
        this->total_count_.load() != serialized_total_count) {
        throw VsagException(ErrorType::INVALID_BINARY, "inconsistent HGraph logical count");
    }
    if (this->raw_vector_ != nullptr) {
        this->has_raw_vector_ = true;
    }
    PiPNNAdd::RestoreOrdinaryAdd(*this);
    this->restore_fused_codec();

    if (use_elp_optimizer_) {
        elp_optimize();
    }
    this->cal_memory_usage();
}

void
HGraph::Deserialize(StreamReader& reader) {
    auto d2_guard = lock_d2_mutation();
    uint64_t magic = 0;
    if (reader.Length() >= sizeof(magic)) {
        const auto cursor = reader.GetCursor();
        StreamReader::ReadObj(reader, magic);
        reader.Seek(cursor);
        CHECK_ARGUMENT(magic != 0x4C415A59494E4458ULL, "lazy envelope requires a lazy index");
    }
    // try to deserialize footer (only in new version)
    auto footer = Footer::Parse(reader);

    if (footer == nullptr) {  // old format, DON'T EDIT, remove in the future
        logger::debug("parse with v0.14 version format");

        this->deserialize_basic_info_v0_14(reader);
        if (this->using_dedup_storage()) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "HGraph duplicate code slot mapping does not support v0.14 "
                                "serialization");
        }

        this->basic_flatten_codes_->Deserialize(reader);
        this->bottom_graph_->Deserialize(reader);
        if (this->has_precise_reorder()) {
            this->high_precise_codes_->Deserialize(reader);
        }
        this->physical_code_capacity_.store(
            static_cast<InnerIdType>(
                GetCodeSlotPhysicalFlatten(this->basic_flatten_codes_)->max_capacity_),
            std::memory_order_release);

        for (auto& route_graph : this->route_graphs_) {
            route_graph->Deserialize(reader);
        }
        auto new_size = max_capacity_.load();
        this->neighbors_mutex_->Resize(new_size);

        pool_ = std::make_shared<VisitedListPool>(1, allocator_, new_size, allocator_);

        if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
            this->extra_infos_->Deserialize(reader);
        }
        this->total_count_ = this->basic_flatten_codes_->TotalCount();
        this->PublishThroughTotalCount();

        if (this->use_attribute_filter_ and this->attr_filter_index_ != nullptr) {
            this->attr_filter_index_->Deserialize(reader);
        }
    } else {  // create like `else if ( ver in [v0.15, v0.17] )` here if need in the future
        logger::debug("parse with new version format");

        auto metadata = footer->GetMetadata();
        // a compressed chunked body is a sequence of per-chunk frames and cannot
        // be consumed as one sequential stream
        auto layout_json = metadata->Get(CHUNKED_LAYOUT_KEY);
        if (layout_json.IsObject() and ChunkedManifest::FromJson(layout_json).codec_ != "none") {
            throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                "compressed chunked index requires ParallelDeserialize");
        }

        BufferStreamReader buffer_reader(
            &reader, std::numeric_limits<uint64_t>::max(), this->allocator_);

        const auto serialized_total_count = this->apply_footer_metadata(metadata);
        const auto basic_info = metadata->Get(BASIC_INFO);

        const auto label_count = basic_info.Contains("total_count")
                                     ? std::optional<uint64_t>(serialized_total_count)
                                     : std::nullopt;
        this->deserialize_label_info(buffer_reader, label_count);
        if (this->using_dedup_storage()) {
            this->code_slot_map_->Deserialize(buffer_reader);
            this->validate_and_publish_dedup_state(serialized_total_count);
            // The deduplicated path fills code slots directly, so the visibility mark has to
            // follow the logical count explicitly (nothing goes through the per-node Add flow).
            this->PublishThroughTotalCount();
        }

        this->basic_flatten_codes_->Deserialize(buffer_reader);
        this->bottom_graph_->Deserialize(buffer_reader);
        if (this->has_precise_reorder()) {
            this->high_precise_codes_->Deserialize(buffer_reader);
        }
        this->publish_physical_code_capacity();

        for (auto& route_graph : this->route_graphs_) {
            route_graph->Deserialize(buffer_reader);
        }
        this->initialize_deserialized_runtime_state();

        if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
            this->extra_infos_->Deserialize(buffer_reader);
        }
        if (not this->using_dedup_storage()) {
            // Preserve reserved IDs without publishing the unwritten tail. Missing legacy
            // total_count metadata falls back to the written code count.
            const auto written_count = this->basic_flatten_codes_->TotalCount();
            this->total_count_ = std::max<uint64_t>(serialized_total_count, written_count);
            this->published_count_.store(written_count, std::memory_order_release);
        }

        if (this->use_attribute_filter_ and this->attr_filter_index_ != nullptr) {
            this->attr_filter_index_->Deserialize(buffer_reader);
        }

        if (create_new_raw_vector_) {
            this->raw_vector_->Deserialize(buffer_reader);
        }
        const bool has_deleted_ids =
            basic_info.Contains(K_HAS_DELETED_IDS) and basic_info[K_HAS_DELETED_IDS].GetBool();
        if ((has_deleted_ids or (support_duplicate_ and label_count)) and
            this->total_count_.load() != serialized_total_count) {
            throw VsagException(ErrorType::INVALID_BINARY, "inconsistent HGraph logical count");
        }
        if (this->mci_parameters_.enabled) {
            this->deserialize_mci_cliques(buffer_reader, basic_info);
            this->restore_mci_label_state(basic_info);
        } else if (has_deleted_ids) {
            const bool has_suffix = (metadata->Get("has_conjugate_graph").IsBool() and
                                     metadata->Get("has_conjugate_graph").GetBool()) or
                                    metadata->Get("pipnn_incremental_version").IsNumberInteger();
            this->restore_deleted_ids(buffer_reader,
                                      reader.Length() - footer->Length(),
                                      serialized_total_count,
                                      not has_suffix);
        }
        if (metadata->Get("has_conjugate_graph").IsBool() &&
            metadata->Get("has_conjugate_graph").GetBool()) {
            CHECK_ARGUMENT(this->use_conjugate_graph_,
                           "serialized HGraph uses conjugate graph but the target does not");
            std::unique_lock graph_lock(this->conjugate_graph_mutex_);
            auto result = this->conjugate_graph_->Deserialize(buffer_reader);
            if (not result) {
                throw VsagException(result.error().type, result.error().message);
            }
        }
        if (pipnn_param_.incremental_add &&
            metadata->Get("pipnn_incremental_version").IsNumberInteger()) {
            pipnn_add_ = PiPNNAdd::Read(*this, buffer_reader, metadata, total_count_.load());
        }
        if (this->raw_vector_ != nullptr) {
            this->has_raw_vector_ = true;
        }
    }
    this->finish_deserialize();
}

int64_t
HGraph::PiPNNAdd::SnapshotVersion(bool use_codes) const {
    return exact_rows ? 3 : use_codes ? 2 : 1;
}

void
HGraph::PiPNNAdd::Write(StreamWriter& writer, bool use_codes) const {
    state.Serialize(writer, SnapshotVersion(use_codes) == 1);
}

void
HGraph::PiPNNAdd::WriteMetadata(Metadata& metadata, const HGraph& graph) const {
    metadata.Set("pipnn_incremental_version", SnapshotVersion(graph.pipnn_param_.add_use_codes));
    if (exact_rows) {
        const auto& store = exact_rows->Store();
        const int64_t source = store == graph.basic_flatten_codes_  ? BASE_CODE
                               : store == graph.high_precise_codes_ ? PRECISE_CODE
                                                                    : RAW_CODE;
        metadata.Set("pipnn_exact_source", source);
    }
}

std::unique_ptr<HGraph::PiPNNAdd>
HGraph::PiPNNAdd::Read(const HGraph& graph,
                       StreamReader& reader,
                       const MetadataPtr& metadata,
                       uint64_t count,
                       bool forward_only) {
    const auto version = metadata->Get("pipnn_incremental_version").GetInt();
    const bool borrowed = version == 3;
    const bool compatible_distance_mode =
        version == 1 || (version == 2 && graph.pipnn_param_.add_use_codes) || borrowed;
    CHECK_ARGUMENT(compatible_distance_mode,
                   "PiPNN snapshot distance mode does not match index configuration");
    auto incremental = std::make_unique<PiPNNAdd>();
    auto& state = incremental->state;
    if (!graph.pipnn_param_.add_use_codes) {
        int64_t source = 0;
        if (borrowed) {
            const auto saved = metadata->Get("pipnn_exact_source");
            const bool has_exact_source = saved.IsNumberInteger() && saved.GetInt() != 0;
            CHECK_ARGUMENT(has_exact_source, "missing PiPNN exact source");
            source = saved.GetInt();
        }
        if (auto exact = ExactStore(graph, source)) {
            incremental->exact_rows = std::make_unique<HGraphPiPNNRows>(std::move(exact));
        }
        const bool has_required_backing = !borrowed || incremental->exact_rows;
        CHECK_ARGUMENT(has_required_backing, "missing FP32 backing for PiPNN snapshot");
    }
    std::function<void(StreamReader&)> consume;
    if (version == 1 && incremental->exact_rows) {
        consume = [&](StreamReader& stream) {
            incremental->exact_rows->RestoreLegacy(stream, state, graph.dim_, graph.allocator_);
        };
    } else if (version == 1 && graph.pipnn_param_.add_use_codes && forward_only) {
        consume = [&](StreamReader& stream) {
            SkipForward(stream, state.ids.size() * graph.dim_ * sizeof(float));
        };
    }
    state.Deserialize(reader,
                      count,
                      graph.dim_,
                      graph.pipnn_param_.hash_plane_count,
                      graph.bottom_graph_->MaxCapacity(),
                      graph.allocator_,
                      version >= 2                       ? PiPNNVectorPayload::Absent
                      : graph.pipnn_param_.add_use_codes ? PiPNNVectorPayload::Skip
                                                         : PiPNNVectorPayload::Restore,
                      consume);
    if (!state.Rows().empty()) {
        incremental->exact_rows.reset();
    }
    return incremental;
}

void
HGraph::deserialize_mci_cliques(StreamReader& reader, const JsonType& basic_info) {
    const auto version = basic_info.Contains("mci_format_version")
                             ? basic_info["mci_format_version"].GetUint64()
                             : 1;
    const auto total = basic_info.Contains("total_count") ? basic_info["total_count"].GetUint64()
                                                          : std::numeric_limits<uint64_t>::max();
    if (this->mci_cliques_ == nullptr) {
        this->mci_cliques_ = std::make_shared<CliqueDataCell>(this->allocator_);
    }
    // Parallel component tasks must not read or modify the label table here.
    this->mci_cliques_->Deserialize(
        reader, version, total, this->mci_parameters_.clique_retirement_interval != 0);
    this->mci_pending_mutations_ = 0;
    this->mci_pending_single_add_ = false;
}

void
HGraph::restore_mci_label_state(const JsonType& basic_info) {
    const auto total = this->total_count_.load();
    // Labels may have spare capacity or omit shadowed MARK_REMOVE + Add slots.
    if ((basic_info.Contains("total_count") and basic_info["total_count"].GetUint64() != total) or
        this->label_table_->label_table_.size() < total or
        this->label_table_->GetRemapSize() > total or this->mci_cliques_ == nullptr or
        this->mci_cliques_->GetTotalNodes() != total) {
        throw VsagException(ErrorType::INVALID_BINARY,
                            "serialized HGraph MCI node and label counts are inconsistent");
    }
    if (this->support_force_remove()) {
        const auto removed_ids = this->mci_cliques_->GetInactiveNodeIds();
        this->label_table_->RestoreDeletedIds(removed_ids, total);
        this->delete_count_.store(static_cast<int64_t>(removed_ids.size()));
    }
}

uint64_t
HGraph::apply_footer_metadata(const MetadataPtr& metadata) {
    // metadata should NOT be nullptr if footer is not nullptr
    auto basic_info = metadata->Get(BASIC_INFO);
    const auto has_serialized_index_param = basic_info.Contains(INDEX_PARAM);
    const auto label_count = serialized_label_count(basic_info);
    this->deserialize_basic_info(basic_info);
    if (not has_serialized_index_param && this->using_dedup_storage()) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "HGraph deduplicate_storage requires serialized index parameter");
    }
    if (not label_count && this->using_dedup_storage()) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "HGraph deduplicate_storage requires serialized total_count");
    }

    int64_t dup_version = 0;
    if (metadata->Get("duplicate_format_version").IsNumberInteger()) {
        dup_version = metadata->Get("duplicate_format_version").GetInt();
    }
    // runs on the orchestrating thread, before any parallel task may touch
    // the label table
    this->label_table_->is_legacy_duplicate_format_ = (dup_version == 0);
    return label_count.value_or(0);
}

void
HGraph::validate_and_publish_dedup_state(uint64_t serialized_total_count) {
    if (not this->using_dedup_storage()) {
        return;
    }
    auto logical_count = this->code_slot_map_->PublishedLogicalCount();
    if (logical_count != serialized_total_count) {
        throw VsagException(ErrorType::INVALID_BINARY,
                            fmt::format("deduplicated HGraph logical count mismatch: {} != {}",
                                        logical_count,
                                        serialized_total_count));
    }
    if (this->label_table_->label_table_.size() < logical_count) {
        throw VsagException(
            ErrorType::INVALID_BINARY,
            fmt::format("deduplicated HGraph label table is smaller than logical count: {} < {}",
                        this->label_table_->label_table_.size(),
                        logical_count));
    }
    this->total_count_.store(logical_count, std::memory_order_release);
}

void
HGraph::publish_physical_code_capacity() {
    this->physical_code_capacity_.store(
        static_cast<InnerIdType>(
            GetCodeSlotPhysicalFlatten(this->basic_flatten_codes_)->max_capacity_),
        std::memory_order_release);
}

void
HGraph::initialize_deserialized_runtime_state() {
    auto new_size = max_capacity_.load();
    this->neighbors_mutex_->Resize(new_size);
    if (this->using_dedup_storage()) {
        this->code_slot_map_->ReserveLogicalSize(static_cast<InnerIdType>(new_size));
    }
    pool_ = std::make_shared<VisitedListPool>(1, allocator_, new_size, allocator_);
}

void
HGraph::PiPNNAdd::RestoreOrdinaryAdd(HGraph& graph) {
    if (graph.pipnn_add_ || !graph.pipnn_param_.incremental_add || graph.total_count_ == 0) {
        return;
    }
    graph.pipnn_param_.incremental_add = false;
    graph.pipnn_param_.add_use_codes = false;
    auto parameters = std::make_shared<HGraphParameter>(
        *std::static_pointer_cast<HGraphParameter>(graph.create_param_ptr_));
    parameters->pipnn_param = graph.pipnn_param_;
    graph.create_param_ptr_ = std::move(parameters);
    graph.InitFeatures();
}

void
HGraph::finish_deserialize() {
    // Ordinary snapshots can contain reservations beyond the written code range.
    // Publish written codes only; deduplicated snapshots validate all logical mappings below.
    this->published_count_.store(this->using_dedup_storage()
                                     ? this->total_count_.load()
                                     : this->basic_flatten_codes_->TotalCount(),
                                 std::memory_order_release);
    if (this->using_dedup_storage()) {
        auto logical_count = this->code_slot_map_->PublishedLogicalCount();
        auto physical_count = this->code_slot_map_->PhysicalCount();
        auto validate_physical_count = [physical_count](const FlattenInterfacePtr& flatten,
                                                        const char* name) {
            auto actual_count = GetCodeSlotPhysicalFlatten(flatten)->TotalCount();
            if (actual_count != physical_count) {
                throw VsagException(
                    ErrorType::INVALID_BINARY,
                    fmt::format("deduplicated HGraph {} physical count mismatch: {} != {}",
                                name,
                                actual_count,
                                physical_count));
            }
        };
        validate_physical_count(this->basic_flatten_codes_, "base codes");
        if (this->has_precise_reorder()) {
            validate_physical_count(this->high_precise_codes_, "precise codes");
        }
        if (this->create_new_raw_vector_) {
            validate_physical_count(this->raw_vector_, "raw vectors");
        }
        for (InnerIdType inner_id = 0; inner_id < logical_count; ++inner_id) {
            (void)this->code_slot_map_->Resolve(inner_id);
        }
    }
    PiPNNAdd::RestoreOrdinaryAdd(*this);
    this->restore_fused_codec();

    // post serialize procedure
    if (use_elp_optimizer_) {
        elp_optimize();
    }
    this->cal_memory_usage();
}

void
HGraph::restore_fused_codec() {
    if (rabitq_fused_datacell_ == nullptr) {
        return;
    }
    CHECK_ARGUMENT(rabitq_split_codes_ != nullptr, "fused HGraph lost its RaBitQ split codes");
    CHECK_ARGUMENT(rabitq_split_codes_->UsesExternalFusedCodeStorage(),
                   "fused HGraph split codes are not bound to the node slab");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        rabitq_split_codes_->OneBitCodeSize() == rabitq_fused_datacell_->OneBitCodeSize() and
            rabitq_split_codes_->SupplementCodeSize() ==
                rabitq_fused_datacell_->FusedSupplementCodeSize(),
        "fused HGraph split-code sizes do not match the serialized node layout");
    const auto base_count = basic_flatten_codes_->TotalCount();
    const auto graph_count = rabitq_fused_datacell_->TotalCount();
    CHECK_ARGUMENT(graph_count <= base_count,
                   "fused HGraph node count exceeds its base-code count");
    CHECK_ARGUMENT(rabitq_fused_datacell_->MaxCapacity() >= base_count,
                   "fused HGraph node capacity is smaller than its base-code count");
    if (rabitq_fused_datacell_->CodecModel().empty()) {
        CHECK_ARGUMENT(base_count == 0, "non-empty fused HGraph is missing its codec model");
        return;
    }
    rabitq_split_codes_->ImportFusedCodec(rabitq_fused_datacell_->CodecModel());
}

std::unordered_map<std::string, uint64_t>
HGraph::GetMemoryUsageDetail() const {
    std::unordered_map<std::string, uint64_t> memory_usage;
    memory_usage["pipnn_build_cache"] = pipnn_cache_memory_.load(std::memory_order_acquire);
    if (pipnn_add_) {
        memory_usage["pipnn_incremental"] = pipnn_add_->state.MemoryUsage();
        if (pipnn_add_->exact_rows) {
            memory_usage["pipnn_exact_row_view"] = pipnn_add_->exact_rows->MemoryUsage();
        }
    }
    memory_usage["neighbors_mutex"] = this->neighbors_mutex_->GetMemoryUsage();
    memory_usage["pool"] = this->pool_->GetMemoryUsage();
    memory_usage["label_table"] = this->label_table_->GetMemoryUsage();
    memory_usage["basic_flatten_codes"] = this->basic_flatten_codes_->GetMemoryUsage();
    if (this->code_slot_map_ != nullptr) {
        memory_usage["code_slot_map"] = this->code_slot_map_->GetMemoryUsage();
    }
    memory_usage["bottom_graph"] = this->bottom_graph_->GetMemoryUsage();
    uint64_t route_graph_memory = 0;
    for (const auto& route_graph : this->route_graphs_) {
        route_graph_memory += route_graph->GetMemoryUsage();
    }
    memory_usage["route_graph"] = route_graph_memory;
    if (this->has_precise_reorder()) {
        memory_usage["high_precise_codes"] = this->high_precise_codes_->GetMemoryUsage();
    }
    if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
        memory_usage["extra_infos"] = this->extra_infos_->GetMemoryUsage();
    }
    if (this->create_new_raw_vector_ && this->raw_vector_ != nullptr) {
        memory_usage["raw_vector"] = this->raw_vector_->GetMemoryUsage();
    }
    if (this->mci_cliques_ != nullptr) {
        memory_usage["mci_cliques"] = this->mci_cliques_->GetMemoryUsage();
    }
    if (this->conjugate_graph_ != nullptr) {
        std::shared_lock graph_lock(this->conjugate_graph_mutex_);
        memory_usage["conjugate_graph"] = this->conjugate_graph_->GetMemoryUsage();
    }
    return memory_usage;
}

}  // namespace vsag
