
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

#include "datacell/sindi_datacell_utils.h"
#include "sindi_v2.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/tlv_section.h"
#include "vsag_exception.h"

namespace vsag {
namespace {
// The original footerless format (ec0a7039) stored a second vector with
// per-term scan limits. Probe the complete framing, including the labels, so
// a label count equal to the dictionary size cannot be mistaken for a vector.
bool
has_legacy_scan_limits(StreamReader& reader, bool reorder) {
    const auto start = reader.GetCursor();
    auto probe = [&]() {
        auto available = [&](uint64_t bytes) {
            return reader.GetCursor() <= reader.Length() &&
                   bytes <= reader.Length() - reader.GetCursor();
        };
        auto skip_list = [&](uint64_t expected) {
            if (!available(sizeof(uint64_t))) {
                return false;
            }
            uint64_t size = 0;
            StreamReader::ReadObj(reader, size);
            if ((expected != UINT64_MAX && size != expected) ||
                size > (reader.Length() - reader.GetCursor()) / sizeof(uint32_t)) {
                return false;
            }
            reader.Seek(reader.GetCursor() + size * sizeof(uint32_t));
            return true;
        };
        if (!available(sizeof(uint64_t) + sizeof(uint32_t))) {
            return false;
        }
        uint64_t count = 0;
        uint32_t windows = 0;
        StreamReader::ReadObj(reader, count);
        StreamReader::ReadObj(reader, windows);
        if (windows == 0 || count > std::numeric_limits<InnerIdType>::max()) {
            return false;
        }
        for (uint32_t w = 0; w < windows; ++w) {
            if (!available(sizeof(uint32_t))) {
                return false;
            }
            uint32_t terms = 0;
            StreamReader::ReadObj(reader, terms);
            for (uint32_t term = 0; term < terms; ++term) {
                if (!skip_list(UINT64_MAX) || !skip_list(UINT64_MAX)) {
                    return false;
                }
            }
            if (!skip_list(terms) || !skip_list(terms)) {
                return false;
            }
        }
        if (!available(sizeof(uint64_t) + count * sizeof(int64_t))) {
            return false;
        }
        uint64_t labels = 0;
        StreamReader::ReadObj(reader, labels);
        if (labels != count) {
            return false;
        }
        const auto end = reader.GetCursor() + count * sizeof(int64_t);
        if (!reorder) {
            return end == reader.Length();
        }
        if (reader.Length() - end < sizeof(uint64_t)) {
            return false;
        }
        reader.Seek(end);
        uint64_t forward_count = 0;
        StreamReader::ReadObj(reader, forward_count);
        return forward_count == count;
    };
    const bool found = probe();
    reader.Seek(start);
    return found;
}

// Before the uint16_t local-ID format, windows defaulted to 100,000 documents.
// Load one original window at a time. Only retained FP32 postings are transferred,
// so neither document pruning nor quantization is applied a second time.
void
read_wide_windows(StreamReader& reader,
                  MutableSindiTermDataCell& cell,
                  uint32_t window_count,
                  uint32_t width,
                  bool has_scan_limits,
                  uint64_t count,
                  uint32_t term_limit,
                  Allocator* allocator) {
    CHECK_ARGUMENT(static_cast<uint64_t>(window_count) * width >= count,
                   "missing legacy SINDI windows");
    struct Posting {
        uint32_t local_id;
        float weight;
    };
    Vector<Posting> postings(allocator);
    Vector<uint64_t> offsets(allocator);
    Vector<uint32_t> ids(allocator);
    Vector<float> values(allocator);
    for (uint32_t w = 0; w < window_count; ++w) {
        uint32_t terms = 0;
        StreamReader::ReadObj(reader, terms);
        constexpr uint64_t min_bytes = 2 * sizeof(uint64_t) + sizeof(uint32_t);
        CHECK_ARGUMENT(terms <= (reader.Length() - reader.GetCursor()) / min_bytes,
                       "invalid legacy SINDI term capacity");
        postings.clear();
        offsets.clear();
        for (uint32_t term = 0; term < terms; ++term) {
            offsets.push_back(postings.size());
            sindi_datacell_utils::ReadWindowVector(reader, ids);
            sindi_datacell_utils::ReadWindowVector(reader, values);
            CHECK_ARGUMENT(ids.size() == values.size(), "mismatched legacy SINDI postings");
            for (uint64_t i = 0; i < ids.size(); ++i) {
                postings.push_back({ids[i], values[i]});
            }
        }
        offsets.push_back(postings.size());
        sindi_datacell_utils::ReadWindowVector(reader, ids);
        CHECK_ARGUMENT(ids.size() == terms, "invalid legacy SINDI term sizes");
        if (has_scan_limits) {
            Vector<uint32_t> limits(allocator);
            sindi_datacell_utils::ReadWindowVector(reader, limits);
            CHECK_ARGUMENT(limits.size() == terms, "invalid SINDI scan limits");
            for (uint32_t term = 0; term < terms; ++term) {
                CHECK_ARGUMENT(limits[term] <= ids[term],
                               "legacy SINDI scan limit exceeds posting count");
            }
            ids.swap(limits);
        }
        for (uint32_t term = 0; term < terms; ++term) {
            CHECK_ARGUMENT(ids[term] <= offsets[term + 1] - offsets[term],
                           "invalid legacy SINDI posting count");
            if (ids[term] == 0) {
                continue;
            }
            CHECK_ARGUMENT(term <= term_limit, "legacy SINDI term exceeds term_id_limit");
            for (uint64_t i = 0; i < ids[term]; ++i) {
                auto& posting = postings[offsets[term] + i];
                const auto doc = static_cast<uint64_t>(w) * width + posting.local_id;
                const bool valid = posting.local_id < width && doc < count;
                CHECK_ARGUMENT(valid, "legacy SINDI posting outside document range");
                cell.InsertVector({1, &term, &posting.weight}, static_cast<uint32_t>(doc));
            }
        }
    }
    // Pruning may have left trailing documents without any postings.
    if (count > 0) {
        cell.InsertVector({}, static_cast<uint32_t>(count - 1));
    }
    cell.Finalize();
}

void
read_legacy_labels(StreamReader& reader, LabelTable& labels) {
    uint64_t count = 0;
    reader.PushSeek(reader.GetCursor());
    StreamReader::ReadObj(reader, count);
    const bool valid_count = count <= std::numeric_limits<InnerIdType>::max() &&
                             count <= (reader.Length() - reader.GetCursor()) / sizeof(int64_t);
    CHECK_ARGUMENT(valid_count, "invalid SINDI label count");
    reader.PopSeek();
    labels.Deserialize(reader);
}

bool
has_sorted_posting_lists(const JsonType& basic_info) {
    return basic_info.Contains(SINDI_POSTING_LIST_FORMAT_VERSION_KEY) and
           basic_info[SINDI_POSTING_LIST_FORMAT_VERSION_KEY].GetInt() >=
               SINDI_SORTED_POSTING_LIST_FORMAT_VERSION;
}
void
deserialize_legacy_rerank_flat(StreamReader& reader,
                               const FlattenInterfacePtr& flat,
                               Allocator* allocator) {
    int64_t cur_element_count = 0;
    StreamReader::ReadObj(reader, cur_element_count);
    const bool valid_count =
        cur_element_count >= 0 && static_cast<uint64_t>(cur_element_count) <=
                                      (reader.Length() - reader.GetCursor()) / sizeof(uint32_t);
    CHECK_ARGUMENT(valid_count, "invalid SINDI rerank count");
    flat->Resize(cur_element_count);
    std::vector<uint32_t> ids;
    std::vector<float> vals;
    for (int64_t i = 0; i < cur_element_count; ++i) {
        uint32_t len = 0;
        StreamReader::ReadObj(reader, len);
        CHECK_ARGUMENT(
            len <= (reader.Length() - reader.GetCursor()) / (sizeof(uint32_t) + sizeof(float)),
            "invalid SINDI rerank vector length");
        ids.resize(len);
        vals.resize(len);
        reader.Read(reinterpret_cast<char*>(ids.data()),
                    static_cast<uint64_t>(len) * sizeof(uint32_t));
        reader.Read(reinterpret_cast<char*>(vals.data()),
                    static_cast<uint64_t>(len) * sizeof(float));
        SparseVector vector;
        vector.len_ = len;
        vector.ids_ = ids.data();
        vector.vals_ = vals.data();
        flat->InsertVector(&vector, i);
    }
    LabelTable legacy_label_table(allocator);
    read_legacy_labels(reader, legacy_label_table);
}

void
deserialize_rerank_flat(StreamReader& reader,
                        const FlattenInterfacePtr& flat,
                        Allocator* allocator,
                        bool has_datacell_format) {
    if (has_datacell_format) {
        flat->Deserialize(reader);
        return;
    }
    deserialize_legacy_rerank_flat(reader, flat, allocator);
}

bool
detect_datacell_rerank_flat(StreamReader& reader, int64_t cur_element_count) {
    if (reader.Length() < reader.GetCursor() + 4 * sizeof(uint32_t)) {
        return false;
    }

    uint32_t total_count = 0;
    uint32_t max_capacity = 0;
    uint32_t code_size = 0;
    uint32_t maybe_sentinel = 0;
    reader.PushSeek(reader.GetCursor());
    StreamReader::ReadObj(reader, total_count);
    StreamReader::ReadObj(reader, max_capacity);
    StreamReader::ReadObj(reader, code_size);
    StreamReader::ReadObj(reader, maybe_sentinel);
    reader.PopSeek();

    (void)max_capacity;
    (void)code_size;
    return total_count == static_cast<uint32_t>(cur_element_count) &&
           maybe_sentinel == std::numeric_limits<uint32_t>::max();
}
}  // namespace

// Legacy windows and V2 memory indexes share the same runtime cells. Decode once,
// preserving the original SQ8 calibration, remap dictionary, forward store and metadata.
void
SINDIV2::import_legacy(StreamReader& reader, const MetadataPtr& metadata, bool streaming) {
    CHECK_ARGUMENT(extra_info_size_ == 0, "SINDI snapshots contain no extra info");
    const bool compatible_rerank = !use_reorder_ || param_->rerank_io_parameter->GetTypeName() ==
                                                        IO_TYPE_VALUE_BLOCK_MEMORY_IO;
    CHECK_ARGUMENT(compatible_rerank, "import SINDI snapshots with block_memory_io rerank storage");
    // Stage the decode so a rejected image cannot replace live storage.
    SINDIV2 source(param_, common_param_);
    if (streaming) {
        source.read_legacy_streaming_body(reader, metadata);
    } else {
        source.read_legacy_body(reader, metadata);
    }
    CHECK_ARGUMENT(source.label_table_->GetTotalCount() == source.cur_element_count_.load(),
                   "SINDI label count does not match element count");
    doc_prune_ratio_ = source.doc_prune_ratio_;
    label_table_ = std::move(source.label_table_);
    term_datacell_ = std::move(source.term_datacell_);
    quantization_params_ = std::move(source.quantization_params_);
    term_id_mapper_ = std::move(source.term_id_mapper_);
    rerank_flat_ = std::move(source.rerank_flat_);
    metadata_filter_ = std::move(source.metadata_filter_);
    cur_element_count_ = source.cur_element_count_.load();
    delete_count_ = source.GetNumberRemoved();
    cal_memory_usage();
}

SINDIParameter
SINDIV2::legacy_parameters() const {
    SINDIParameter params;
    static_cast<SindiStorageOptions&>(params) = *param_;
    return params;
}
void
SINDIV2::read_legacy_windows(StreamReader& reader_ref,
                             bool postings_sorted,
                             uint32_t source_window_size,
                             bool has_scan_limits) {
    uint64_t cur_element_count = 0;
    StreamReader::ReadObj(reader_ref, cur_element_count);
    CHECK_ARGUMENT(cur_element_count <= std::numeric_limits<InnerIdType>::max(),
                   "SINDI element count exceeds internal ID range");
    cur_element_count_.store(static_cast<int64_t>(cur_element_count));

    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        StreamReader::ReadObj(reader_ref, quantization_params_->min_val);
        StreamReader::ReadObj(reader_ref, quantization_params_->max_val);
        StreamReader::ReadObj(reader_ref, quantization_params_->diff);
    }

    uint32_t window_term_list_size = 0;
    StreamReader::ReadObj(reader_ref, window_term_list_size);
    CHECK_ARGUMENT(
        window_term_list_size <= (reader_ref.Length() - reader_ref.GetCursor()) / sizeof(uint32_t),
        "invalid SINDI window count");
    if (immutable_enabled_) {
        auto immutable = std::make_shared<ImmutableSindiTermDataCell>(term_id_limit_,
                                                                      window_size_,
                                                                      remap_term_ids_,
                                                                      sparse_value_quant_type_,
                                                                      quantization_params_,
                                                                      allocator_);
        immutable->DeserializeWindows(reader_ref, window_term_list_size, postings_sorted);
        term_datacell_ = std::move(immutable);
    } else {
        auto mutable_datacell = std::make_shared<MutableSindiTermDataCell>(term_id_limit_,
                                                                           window_size_,
                                                                           allocator_,
                                                                           sparse_value_quant_type_,
                                                                           quantization_params_);
        if (has_scan_limits || (source_window_size != 0 && source_window_size != window_size_)) {
            CHECK_ARGUMENT(sparse_value_quant_type_ == SparseValueQuantizationType::FP32,
                           "legacy 32-bit windows require FP32 postings");
            read_wide_windows(reader_ref,
                              *mutable_datacell,
                              window_term_list_size,
                              source_window_size,
                              has_scan_limits,
                              cur_element_count,
                              term_id_limit_,
                              allocator_);
        } else {
            mutable_datacell->DeserializeWindows(
                reader_ref, window_term_list_size, postings_sorted);
        }
        term_datacell_ = std::move(mutable_datacell);
    }
    const auto element_count = static_cast<uint64_t>(cur_element_count_.load());
    const auto populated_window_count =
        element_count / window_size_ + static_cast<uint64_t>(element_count % window_size_ != 0);
    const auto serialized_window_count =
        term_datacell_ == nullptr ? 0 : term_datacell_->GetWindowCount();
    CHECK_ARGUMENT(serialized_window_count >= populated_window_count,
                   "serialized SINDI has fewer windows than its element count requires");
    if (auto immutable = std::dynamic_pointer_cast<ImmutableSindiTermDataCell>(term_datacell_)) {
        immutable->ResizeWindowCount(static_cast<uint32_t>(populated_window_count));
    } else {
        get_mutable_term_datacell()->ResizeWindowCount(
            static_cast<uint32_t>(populated_window_count));
    }
}
void
SINDIV2::read_legacy_streaming_body(StreamReader& reader, const MetadataPtr& metadata) {
    std::scoped_lock wlock(this->global_mutex_);

    auto basic_info = metadata->Get(BASIC_INFO);
    const auto postings_sorted = has_sorted_posting_lists(basic_info);
    const bool expects_host_metadata = basic_info.Contains(SINDI_HAS_HOST_METADATA_KEY) &&
                                       basic_info[SINDI_HAS_HOST_METADATA_KEY].GetBool();
    const bool expects_time_metadata = basic_info.Contains(SINDI_TIME_METADATA_FORMAT_VERSION_KEY);
    if (expects_time_metadata) {
        CHECK_ARGUMENT(IsSupportedSindiTimeMetadataVersion(
                           basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].GetInt()),
                       "unsupported SINDI streaming time metadata version");
    }
    CHECK_ARGUMENT(not(expects_host_metadata and expects_time_metadata),
                   "SINDI streaming metadata cannot contain separate host and time blocks");
    if (basic_info.Contains(INDEX_PARAM)) {
        auto index_param = std::make_shared<SINDIParameter>();
        index_param->FromString(basic_info[INDEX_PARAM].GetString());
        if (not legacy_parameters().CheckCompatibility(index_param)) {
            auto message = fmt::format("SINDI index parameter not match, current: {}, new: {}",
                                       legacy_parameters().ToString(),
                                       index_param->ToString());
            logger::error(message);
            throw VsagException(ErrorType::INVALID_ARGUMENT, message);
        }
    }

    bool loaded_windows = false;
    bool loaded_label_table = false;
    bool loaded_rerank = false;
    bool loaded_term_mapper = false;
    bool loaded_host_metadata = false;
    bool loaded_time_metadata = false;

    bool has_dmq_rerank_format = false;
    if (this->use_reorder_) {
        auto rerank_format = SINDI_RERANK_FLAT_FORMAT_DATACELL;
        if (basic_info.Contains(SINDI_RERANK_FLAT_FORMAT_KEY)) {
            rerank_format = basic_info[SINDI_RERANK_FLAT_FORMAT_KEY].GetInt();
        }
        has_dmq_rerank_format = rerank_format == SINDI_RERANK_FLAT_FORMAT_DMQ;
        const bool expects_dmq = this->rerank_type_ == SPARSE_RERANK_TYPE_DMQ8;
        CHECK_ARGUMENT(has_dmq_rerank_format == expects_dmq,
                       "SINDI streaming rerank format does not match rerank_type");
    }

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
                    fmt::format("unsupported SINDI streaming block version: tag={}, "
                                "name={}, version={}, flags={}, value_len={}",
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
            case StreamSerializationTag::SINDI_WINDOWS:
                ReadSeekableBlockPayload(
                    block_reader, block_header, [this, postings_sorted](StreamReader& block) {
                        this->read_legacy_windows(block, postings_sorted);
                    });
                loaded_windows = true;
                break;
            case StreamSerializationTag::LABEL_TABLE:
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    read_legacy_labels(block, *this->label_table_);
                });
                this->delete_count_.store(
                    static_cast<int64_t>(this->label_table_->GetAllDeletedIds().size()),
                    std::memory_order_relaxed);
                loaded_label_table = true;
                break;
            case StreamSerializationTag::SINDI_RERANK_INDEX:
                if (this->use_reorder_) {
                    ReadSeekableBlockPayload(
                        block_reader,
                        block_header,
                        [this, has_dmq_rerank_format](StreamReader& block) {
                            if (has_dmq_rerank_format) {
                                this->rerank_flat_->Deserialize(block);
                            } else {
                                deserialize_rerank_flat(
                                    block, this->rerank_flat_, this->allocator_, true);
                            }
                        });
                    loaded_rerank = true;
                }
                break;
            case StreamSerializationTag::SINDI_TERM_ID_MAPPER:
                if (this->remap_term_ids_ && this->term_id_mapper_) {
                    ReadSeekableBlockPayload(
                        block_reader, block_header, [this](StreamReader& block) {
                            this->term_id_mapper_->Deserialize(block);
                        });
                    loaded_term_mapper = true;
                }
                break;
            case StreamSerializationTag::SINDI_HOST_METADATA:
                CHECK_ARGUMENT(expects_host_metadata,
                               "unexpected SINDI streaming host metadata block");
                CHECK_ARGUMENT(not loaded_host_metadata,
                               "duplicate SINDI streaming host metadata block");
                CHECK_ARGUMENT(loaded_windows, "SINDI streaming host metadata must follow windows");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    metadata_filter_.DeserializeHostMetadata(
                        block, static_cast<uint64_t>(cur_element_count_.load()));
                });
                loaded_host_metadata = true;
                break;
            case StreamSerializationTag::SINDI_TIME_METADATA:
                CHECK_ARGUMENT(expects_time_metadata,
                               "unexpected SINDI streaming time metadata block");
                CHECK_ARGUMENT(not loaded_time_metadata,
                               "duplicate SINDI streaming time metadata block");
                CHECK_ARGUMENT(not loaded_host_metadata,
                               "SINDI streaming metadata cannot load host and time blocks");
                CHECK_ARGUMENT(loaded_windows, "SINDI streaming time metadata must follow windows");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    metadata_filter_.DeserializeTimeMetadata(
                        block, static_cast<uint64_t>(cur_element_count_.load()));
                });
                loaded_time_metadata = true;
                break;
            default:
                if (block_header.IsCritical()) {
                    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                        fmt::format("unknown SINDI streaming serialization block: "
                                                    "tag={}, name={}, version={}, flags={}, "
                                                    "value_len={}",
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

    if (!loaded_windows || !loaded_label_table) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SINDI streaming serialization required block is missing");
    }
    if (this->use_reorder_ && !loaded_rerank) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SINDI streaming serialization rerank block is missing");
    }
    if (this->remap_term_ids_ && this->term_id_mapper_ && !loaded_term_mapper) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SINDI streaming serialization term mapper block is missing");
    }
    if (expects_host_metadata && !loaded_host_metadata) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SINDI streaming serialization host metadata block is missing");
    }
    if (expects_time_metadata && !loaded_time_metadata) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SINDI streaming serialization time metadata block is missing");
    }
    if (!loaded_host_metadata && !loaded_time_metadata) {
        metadata_filter_.Clear();
    }
    this->cal_memory_usage();
}

void
SINDIV2::read_legacy_body(StreamReader& reader, const MetadataPtr& footer) {
    std::scoped_lock wlock(this->global_mutex_);
    metadata_filter_.Clear();

    bool has_datacell_rerank_format = false;
    const bool has_footer = footer != nullptr;
    bool has_dmq_rerank_format = false;
    bool has_host_metadata = false;
    bool has_time_metadata = false;
    bool postings_sorted = false;
    uint32_t source_window_size = has_footer ? 0 : param_->legacy_window_size;
    if (has_footer) {
        const auto jsonify_basic_info = footer->Get(BASIC_INFO);
        postings_sorted = has_sorted_posting_lists(jsonify_basic_info);
        // Check if the index parameter is compatible
        {
            auto stored = JsonType::Parse(jsonify_basic_info[INDEX_PARAM].GetString());
            const bool pre_quantization =
                !stored.Contains(USE_QUANTIZATION) && !stored.Contains(SPARSE_IMMUTABLE);
            if (pre_quantization && stored.Contains(SPARSE_WINDOW_SIZE)) {
                const auto width = stored[SPARSE_WINDOW_SIZE].GetInt();
                const bool valid = width > 0 && width <= 1'000'000;
                CHECK_ARGUMENT(valid, "invalid SINDI historical window size");
                source_window_size = static_cast<uint32_t>(width);
                stored[SPARSE_WINDOW_SIZE].SetInt(window_size_);
                if (!stored.Contains(SPARSE_TERM_ID_LIMIT)) {
                    stored[SPARSE_TERM_ID_LIMIT].SetInt(term_id_limit_);
                }
            }
            auto index_param = std::make_shared<SINDIParameter>();
            index_param->FromJson(stored);
            CHECK_ARGUMENT(index_param->immutable == immutable_enabled_,
                           fmt::format("SINDI immutable format mismatch: runtime={}, storage={}",
                                       immutable_enabled_,
                                       index_param->immutable));
            if (not legacy_parameters().CheckCompatibility(index_param)) {
                auto message = fmt::format("SINDI index parameter not match, current: {}, new: {}",
                                           legacy_parameters().ToString(),
                                           index_param->ToString());
                logger::error(message);
                throw VsagException(ErrorType::INVALID_ARGUMENT, message);
            }
            doc_prune_ratio_ = index_param->doc_prune_ratio;
        }
        if (jsonify_basic_info.Contains(SINDI_RERANK_FLAT_FORMAT_KEY)) {
            const auto rerank_format = jsonify_basic_info[SINDI_RERANK_FLAT_FORMAT_KEY].GetInt();
            has_datacell_rerank_format = rerank_format == SINDI_RERANK_FLAT_FORMAT_DATACELL;
            has_dmq_rerank_format = rerank_format == SINDI_RERANK_FLAT_FORMAT_DMQ;
        }
        if (jsonify_basic_info.Contains(SINDI_TIME_METADATA_FORMAT_VERSION_KEY)) {
            CHECK_ARGUMENT(IsSupportedSindiTimeMetadataVersion(
                               jsonify_basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].GetInt()),
                           "unsupported SINDI time metadata version");
            has_time_metadata = true;
        }
        has_host_metadata = jsonify_basic_info.Contains(SINDI_HAS_HOST_METADATA_KEY) &&
                            jsonify_basic_info[SINDI_HAS_HOST_METADATA_KEY].GetBool();
        CHECK_ARGUMENT(not(has_host_metadata and has_time_metadata),
                       "SINDI metadata cannot contain separate host and time payloads");
    }
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        has_footer || not immutable_enabled_,
        "cannot deserialize SINDI storage without immutable format metadata into "
        "immutable runtime");
    const bool has_scan_limits = !has_footer &&
                                 sparse_value_quant_type_ == SparseValueQuantizationType::FP32 &&
                                 !remap_term_ids_ && has_legacy_scan_limits(reader, use_reorder_);
    if (has_scan_limits && source_window_size == 0) {
        source_window_size = 100'000;
    }
    auto* reader_ptr = &reader;

    BufferStreamReader buffer_reader(
        &reader, std::numeric_limits<uint64_t>::max(), this->allocator_);
    if (not param_->deserialize_without_buffer && not immutable_enabled_) {
        reader_ptr = &buffer_reader;
    }
    auto& reader_ref = *reader_ptr;

    read_legacy_windows(reader_ref, postings_sorted, source_window_size, has_scan_limits);
    read_legacy_labels(reader_ref, *label_table_);
    delete_count_.store(static_cast<int64_t>(label_table_->GetAllDeletedIds().size()),
                        std::memory_order_relaxed);

    if (cur_element_count_ == 0) {
        this->cal_memory_usage();
        return;
    }

    if (use_reorder_ && rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
        const bool dmq_format = has_dmq_rerank_format || !has_footer;
        CHECK_ARGUMENT(dmq_format, "serialized SINDI rerank payload is not DMQ format");
        rerank_flat_->Deserialize(reader_ref);
    } else if (use_reorder_) {
        has_datacell_rerank_format = has_datacell_rerank_format ||
                                     detect_datacell_rerank_flat(reader_ref, cur_element_count_);
        deserialize_rerank_flat(reader_ref, rerank_flat_, allocator_, has_datacell_rerank_format);
    }

    if (remap_term_ids_ && term_id_mapper_) {
        term_id_mapper_->Deserialize(reader_ref);
    }

    if (has_host_metadata) {
        metadata_filter_.DeserializeHostMetadata(reader_ref,
                                                 static_cast<uint64_t>(cur_element_count_.load()));
    } else if (has_time_metadata) {
        metadata_filter_.DeserializeTimeMetadata(reader_ref,
                                                 static_cast<uint64_t>(cur_element_count_.load()));
    }
    this->cal_memory_usage();
}

}  // namespace vsag
