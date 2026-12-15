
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

#pragma once

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <limits>

#include "container_types.h"
#include "sparse_vector_datacell.h"
#include "vsag/options.h"

namespace vsag {
template <typename QuantTmpl, typename IOTmpl>
template <bool PrefetchPayload>
void
SparseVectorDataCell<QuantTmpl, IOTmpl>::query(float* result_dists,
                                               const std::shared_ptr<Computer<QuantTmpl>>& computer,
                                               const InnerIdType* idx,
                                               InnerIdType id_count,
                                               QueryContext* ctx) {
    if (id_count == 0) {
        return;
    }
    CHECK_ARGUMENT(idx != nullptr, "SparseVectorDataCell query ids are null");

    auto* profile = ctx ? ctx->sparse_profile : nullptr;
    const auto load_location = [this, profile](InnerIdType id) {
        QueryProfileTimer timer(profile ? &profile->read_ns : nullptr);
        const auto location = layout_.ReadLocation(id);
        if (not layout_.IsValidLocation(location)) {
            throw VsagException(ErrorType::READ_ERROR,
                                "SparseVectorDataCell read an invalid document location");
        }
        return location;
    };

    std::shared_lock lock(mutex_);

    const auto compute_direct = [&](const DocLocation& location, InnerIdType result_index) {
        auto lease = [&] {
            QueryProfileTimer timer(profile ? &profile->read_ns : nullptr);
            return layout_.Acquire(location);
        }();
        if (profile) {
            profile->read_bytes += location.length;
            ++profile->read_ranges;
        }
        if (not lease) {
            throw VsagException(ErrorType::READ_ERROR,
                                "SparseVectorDataCell failed to read vector codes");
        }
        QueryProfileTimer timer(profile ? &profile->compute_ns : nullptr);
        computer->ComputeDist(lease.Data(), result_dists + result_index);
    };

    if (profile)
        profile->io_strategy = "direct_read";
    if constexpr (PrefetchPayload and IOTmpl::InMemory) {
        // Resolve each variable-length record once. Keep only locations in the ring:
        // acquiring a lease can copy records that straddle memory blocks.
        constexpr InnerIdType kLookahead = 4;
        std::array<DocLocation, kLookahead> locations{};
        const auto prepare = [&](InnerIdType i) {
            auto& location = locations[i % kLookahead];
            location = load_location(idx[i]);
            if (location.length != 0) {
                layout_.Payload().Prefetch(location.offset, 64);
            }
        };
        for (InnerIdType i = 0; i < std::min(id_count, kLookahead); ++i) {
            prepare(i);
        }
        for (InnerIdType i = 0; i < id_count; ++i) {
            const auto current = locations[i % kLookahead];
            if (id_count - i > kLookahead) {
                prepare(i + kLookahead);
            }
            compute_direct(current, i);
        }
        return;
    }

    if (query_io_strategy_ == QueryIOStrategy::DIRECT_READ) {
        for (InnerIdType i = 0; i < id_count; ++i) {
            const auto location = load_location(idx[i]);
            compute_direct(location, i);
        }
        return;
    }

    struct QueryLocation {
        DocLocation location;
        InnerIdType result_index{0};
    };

    Allocator* query_allocator = select_query_allocator(ctx, allocator_);
    Vector<QueryLocation> locations(id_count, query_allocator);
    for (InnerIdType i = 0; i < id_count; ++i) {
        locations[i] = {load_location(idx[i]), i};
    }
    std::sort(locations.begin(), locations.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.location.offset != rhs.location.offset) {
            return lhs.location.offset < rhs.location.offset;
        }
        return lhs.result_index < rhs.result_index;
    });

    if (profile)
        profile->io_strategy = "sorted_direct_read";
    if (query_io_strategy_ == QueryIOStrategy::SORTED_DIRECT_READ) {
        for (const auto& item : locations) {
            compute_direct(item.location, item.result_index);
        }
        return;
    }

    const uint64_t merge_gap_limit = 1ULL << Options::Instance().direct_IO_object_align_bit();
    constexpr uint64_t max_merged_io_len = 1ULL << 20;

    struct MergedRange {
        uint64_t offset{0};
        uint64_t size{0};
        uint64_t first_location{0};
        uint64_t last_location{0};
    };

    Vector<MergedRange> ranges(query_allocator);
    ranges.reserve(id_count);
    for (uint64_t i = 0; i < static_cast<uint64_t>(id_count); ++i) {
        const auto& location = locations[i].location;
        const uint64_t location_end = location.offset + location.length;
        if (not ranges.empty()) {
            auto& range = ranges.back();
            const uint64_t range_end = range.offset + range.size;
            const uint64_t gap = location.offset > range_end ? location.offset - range_end : 0;
            const uint64_t merged_end = std::max(range_end, location_end);
            const uint64_t merged_size = merged_end - range.offset;
            if (gap <= merge_gap_limit && merged_size <= max_merged_io_len) {
                range.size = merged_size;
                range.last_location = i;
                continue;
            }
        }
        ranges.push_back({location.offset, location.length, i, i});
    }

    const uint64_t range_count = ranges.size();
    Vector<uint64_t> read_sizes(range_count, query_allocator);
    Vector<uint64_t> read_offsets(range_count, query_allocator);
    Vector<uint64_t> scratch_offsets(range_count, query_allocator);
    uint64_t scratch_size = 0;
    for (uint64_t i = 0; i < range_count; ++i) {
        read_sizes[i] = ranges[i].size;
        read_offsets[i] = ranges[i].offset;
        scratch_offsets[i] = scratch_size;
        scratch_size += ranges[i].size;
    }

    Vector<uint8_t> scratch(scratch_size, query_allocator);
    if (profile) {
        profile->io_strategy = "merged_batch_read";
        profile->read_bytes += scratch_size;
        profile->read_ranges += range_count;
    }
    {
        QueryProfileTimer timer(profile ? &profile->read_ns : nullptr);
        const auto read = [&](uint64_t first, uint64_t count) {
            if (not layout_.Payload().MultiRead(read_offsets.data() + first,
                                                read_sizes.data() + first,
                                                count,
                                                scratch.data() + scratch_offsets[first])) {
                throw VsagException(ErrorType::READ_ERROR,
                                    "SparseVectorDataCell failed to read vector-code batch");
            }
        };
        if constexpr (std::is_same_v<IOTmpl, AsyncIO>) {
            if (ctx != nullptr and ctx->sparse_read_execution != nullptr) {
                ReadSparseRanges(*ctx->sparse_read_execution, range_count, read);
            } else {
                read(0, range_count);
            }
        } else {
            read(0, range_count);
        }
    }
    QueryProfileTimer compute_timer(profile ? &profile->compute_ns : nullptr);
    for (uint64_t range_index = 0; range_index < range_count; ++range_index) {
        const auto& range = ranges[range_index];
        const auto* range_data = scratch.data() + scratch_offsets[range_index];
        for (uint64_t location_index = range.first_location; location_index <= range.last_location;
             ++location_index) {
            const auto& item = locations[location_index];
            const auto* codes = range_data + item.location.offset - range.offset;
            computer->ComputeDist(codes, result_dists + item.result_index);
        }
    }
}
template <typename QuantTmpl, typename IOTmpl>
void
SparseVectorDataCell<QuantTmpl, IOTmpl>::Deserialize(LvalueOrRvalue<StreamReader> reader) {
    FlattenInterface::Deserialize(reader);

    uint32_t maybe_sentinel = 0;
    StreamReader::ReadObj(reader, maybe_sentinel);

    if (maybe_sentinel == SERIALIZE_FORMAT_SENTINEL) {
        // New 64-bit format. Layout written by Serialize().
        uint32_t version = 0;
        StreamReader::ReadObj(reader, version);
        if (version == SERIALIZE_FORMAT_VERSION_V2) {
            CHECK_ARGUMENT(not typed_quantizer().IsFP16(),
                           "SparseVectorDataCell v2 payload requires fp32 sparse values");
        } else if (version == SERIALIZE_FORMAT_VERSION_V3) {
            uint8_t value_type = 0;
            StreamReader::ReadObj(reader, value_type);
            CHECK_ARGUMENT(value_type <= static_cast<uint8_t>(SparseQuantizerValueType::FP16),
                           "invalid SparseVectorDataCell sparse value type");
            const auto expected_value_type =
                static_cast<uint8_t>(typed_quantizer().IsFP16() ? SparseQuantizerValueType::FP16
                                                                : SparseQuantizerValueType::FP32);
            CHECK_ARGUMENT(value_type == expected_value_type,
                           "SparseVectorDataCell payload does not match sparse value_type");
        } else {
            throw VsagException(
                ErrorType::INVALID_ARGUMENT,
                fmt::format("unsupported SparseVectorDataCell serialization version: {}", version));
        }
        uint64_t current_offset = 0;
        StreamReader::ReadObj(reader, current_offset);
        layout_.SetNextOffset(current_offset);
        layout_.Payload().Deserialize(reader);
        layout_.Locations().Deserialize(reader);
    } else {
        // Legacy 32-bit format. The uint32 we just read is the old current_offset_.
        CHECK_ARGUMENT(not typed_quantizer().IsFP16(),
                       "legacy SparseVectorDataCell payload requires fp32 sparse values");
        layout_.SetNextOffset(static_cast<uint64_t>(maybe_sentinel));
        layout_.Payload().Deserialize(reader);
        // Legacy offset_io_ holds an array of 8-byte LegacyDocLocation records. We
        // load them and expand each entry to the new 12-byte DocLocation in memory
        // so the rest of the code can use a single internal representation.
        uint64_t legacy_offset_io_size = 0;
        StreamReader::ReadObj(reader, legacy_offset_io_size);
        const uint64_t legacy_entry_size = sizeof(LegacyDocLocation);
        if (legacy_offset_io_size % legacy_entry_size != 0) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("invalid legacy SparseVectorDataCell offset size: {}",
                                            legacy_offset_io_size));
        }
        const uint64_t doc_count = legacy_offset_io_size / legacy_entry_size;
        if (doc_count > std::numeric_limits<InnerIdType>::max() ||
            doc_count < total_count_.load(std::memory_order_relaxed)) {
            throw VsagException(
                ErrorType::INVALID_ARGUMENT,
                fmt::format("invalid legacy SparseVectorDataCell document count: {}", doc_count));
        }
        layout_.ResizeLocations(doc_count);
        if (doc_count > 0) {
            constexpr uint64_t BATCH = 4096;
            Vector<LegacyDocLocation> legacy_batch(allocator_);
            Vector<DocLocation> new_batch(allocator_);
            legacy_batch.reserve(BATCH);
            new_batch.reserve(BATCH);
            uint64_t remaining = doc_count;
            uint64_t cursor = 0;
            while (remaining > 0) {
                const uint64_t batch = std::min<uint64_t>(BATCH, remaining);
                legacy_batch.resize(batch);
                new_batch.resize(batch);
                reader->Read(reinterpret_cast<char*>(legacy_batch.data()),
                             batch * sizeof(LegacyDocLocation));
                for (uint64_t i = 0; i < batch; ++i) {
                    new_batch[i].offset = static_cast<uint64_t>(legacy_batch[i].offset);
                    new_batch[i].length = legacy_batch[i].size;
                }
                layout_.Locations().WriteRange(
                    cursor, reinterpret_cast<uint8_t*>(new_batch.data()), batch);
                cursor += batch;
                remaining -= batch;
            }
        }
    }
    this->quantizer_->Deserialize(reader);
    backend_ =
        QuantizerDistanceBackend<QuantTmpl>::Get(static_cast<const QuantTmpl&>(*this->quantizer_));
}

template <typename QuantTmpl, typename IOTmpl>
void
SparseVectorDataCell<QuantTmpl, IOTmpl>::Serialize(StreamWriter& writer) {
    FlattenInterface::Serialize(writer);
    const uint32_t sentinel = SERIALIZE_FORMAT_SENTINEL;
    const uint32_t version =
        typed_quantizer().IsFP16() ? SERIALIZE_FORMAT_VERSION_V3 : SERIALIZE_FORMAT_VERSION_V2;
    StreamWriter::WriteObj(writer, sentinel);
    StreamWriter::WriteObj(writer, version);
    if (version == SERIALIZE_FORMAT_VERSION_V3) {
        const uint8_t value_type = static_cast<uint8_t>(typed_quantizer().GetValueType());
        StreamWriter::WriteObj(writer, value_type);
    }
    StreamWriter::WriteObj(writer, layout_.GetNextOffset());
    layout_.Payload().Serialize(writer);
    layout_.Locations().Serialize(writer);
    this->quantizer_->Serialize(writer);
}

template <typename QuantTmpl, typename IOTmpl>
bool
SparseVectorDataCell<QuantTmpl, IOTmpl>::GetCodesById(InnerIdType id, uint8_t* codes) const {
    throw VsagException(
        ErrorType::INTERNAL_ERROR,
        "no implement in SparseVectorDataCell for GetCodesById without need_release");
}

template <typename QuantTmpl, typename IOTmpl>
void
SparseVectorDataCell<QuantTmpl, IOTmpl>::BatchInsertVector(const void* vectors,
                                                           InnerIdType count,
                                                           InnerIdType* idx_vec) {
    const auto* sparse_array = reinterpret_cast<const SparseVector*>(vectors);
    Vector<InnerIdType> idx_ptr(count, allocator_);
    if (idx_vec == nullptr) {
        idx_vec = idx_ptr.data();
        InnerIdType base = total_count_.fetch_add(count, std::memory_order_acq_rel);
        for (InnerIdType i = 0; i < count; ++i) {
            idx_vec[i] = base + i;
        }
    }
    for (InnerIdType i = 0; i < count; ++i) {
        this->InsertVector(sparse_array + i, idx_vec[i]);
    }
}

template <typename QuantTmpl, typename IOTmpl>
void
SparseVectorDataCell<QuantTmpl, IOTmpl>::InsertVector(const void* vector, InnerIdType idx) {
    auto sparse_vector = (const SparseVector*)vector;
    uint64_t code_size = typed_quantizer().GetCodeSizeByLength(sparse_vector->len_);
    if (code_size > std::numeric_limits<uint32_t>::max()) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            fmt::format("sparse vector code size {} exceeds uint32_t limit", code_size));
    }
    Vector<uint8_t> codes(code_size, allocator_);
    quantizer_->EncodeOne((const float*)vector, codes.data());
    {
        std::lock_guard lock(mutex_);
        total_count_.store(std::max(total_count_.load(std::memory_order_relaxed), idx + 1),
                           std::memory_order_release);
        max_code_size_ = std::max(max_code_size_, code_size);
        layout_.Write(idx, codes.data(), code_size);
    }
}

template <typename QuantTmpl, typename IOTmpl>
bool
SparseVectorDataCell<QuantTmpl, IOTmpl>::InMemory() const {
    return FlattenInterface::InMemory();
}

template <typename QuantTmpl, typename IOTmpl>
const uint8_t*
SparseVectorDataCell<QuantTmpl, IOTmpl>::GetCodesById(InnerIdType id, bool& need_release) const {
    std::shared_lock lock(mutex_);
    return this->get_codes_by_id_no_lock(id, need_release);
}

template <typename QuantTmpl, typename IOTmpl>
const uint8_t*
SparseVectorDataCell<QuantTmpl, IOTmpl>::get_codes_by_id_no_lock(InnerIdType id,
                                                                 bool& need_release) const {
    const auto* codes = layout_.Read(id, need_release);
    if (codes == nullptr) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SparseVectorDataCell failed to read vector codes");
    }
    return codes;
}

template <typename QuantTmpl, typename IOTmpl>
typename SparseVectorDataCell<QuantTmpl, IOTmpl>::ReadLease
SparseVectorDataCell<QuantTmpl, IOTmpl>::acquire_codes_by_id_no_lock(InnerIdType id) const {
    auto lease = layout_.Acquire(id);
    if (not lease) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SparseVectorDataCell failed to read vector codes");
    }
    return lease;
}

template <typename QuantTmpl, typename IOTmpl>
void
SparseVectorDataCell<QuantTmpl, IOTmpl>::GetSparseVectorByInnerId(
    InnerIdType inner_id, SparseVector* data, Allocator* specified_allocator) const {
    Allocator* allocator = specified_allocator != nullptr ? specified_allocator : allocator_;

    std::shared_lock lock(mutex_);

    auto lease = this->acquire_codes_by_id_no_lock(inner_id);
    const auto* codes = lease.Data();
    data->len_ = *reinterpret_cast<const uint32_t*>(codes);
    if (data->len_ == 0) {
        data->ids_ = nullptr;
        data->vals_ = nullptr;
        return;
    }
    data->ids_ = static_cast<uint32_t*>(allocator->Allocate(sizeof(uint32_t) * data->len_));
    try {
        data->vals_ = static_cast<float*>(allocator->Allocate(sizeof(float) * data->len_));
    } catch (...) {
        allocator->Deallocate(data->ids_);
        data->ids_ = nullptr;
        throw;
    }
    typed_quantizer().DecodeSparseVector(codes, data->ids_, data->vals_);
}

template <typename QuantTmpl, typename IOTmpl>
void
SparseVectorDataCell<QuantTmpl, IOTmpl>::Release(const uint8_t* data) const {
    layout_.Release(data);
}

template <typename QuantTmpl, typename IOTmpl>
MetricType
SparseVectorDataCell<QuantTmpl, IOTmpl>::GetMetricType() {
    return this->quantizer_->Metric();
}

template <typename QuantTmpl, typename IOTmpl>
std::string
SparseVectorDataCell<QuantTmpl, IOTmpl>::GetQuantizerName() {
    return this->quantizer_->Name();
}

template <typename QuantTmpl, typename IOTmpl>
void
SparseVectorDataCell<QuantTmpl, IOTmpl>::Train(const void* data, uint64_t count) {
    this->quantizer_->Train((const float*)data, count);
}

template <typename QuantTmpl, typename IOTmpl>
float
SparseVectorDataCell<QuantTmpl, IOTmpl>::ComputePairVectors(InnerIdType id1, InnerIdType id2) {
    std::shared_lock lock(mutex_);
    auto lease1 = this->acquire_codes_by_id_no_lock(id1);
    auto lease2 = this->acquire_codes_by_id_no_lock(id2);
    return this->quantizer_->Compute(lease1.Data(), lease2.Data());
}

template <typename QuantTmpl, typename IOTmpl>
SparseVectorDataCell<QuantTmpl, IOTmpl>::SparseVectorDataCell(
    const QuantizerParamPtr& quantization_param,
    const IOParamPtr& io_param,
    const IndexCommonParam& common_param)
    : allocator_(common_param.allocator_.get()) {
    this->quantizer_ = std::make_shared<QuantTmpl>(quantization_param, common_param);
    this->backend_ =
        QuantizerDistanceBackend<QuantTmpl>::Get(static_cast<const QuantTmpl&>(*this->quantizer_));
    auto io = std::make_shared<IOTmpl>(io_param, common_param);
    if constexpr (IOTmpl::InMemory) {
        this->query_io_strategy_ = QueryIOStrategy::DIRECT_READ;
    } else if constexpr (std::is_same_v<IOTmpl, MMapIO>) {
        this->query_io_strategy_ = QueryIOStrategy::SORTED_DIRECT_READ;
    } else {
        this->query_io_strategy_ = QueryIOStrategy::MULTI_READ;
    }
    auto offset_io =
        std::make_shared<MemoryBlockIO>(Options::Instance().block_size_limit(), allocator_);
    layout_.SetIO(std::move(offset_io), std::move(io));
    this->max_code_size_ =
        typed_quantizer().GetCodeSizeByLength(static_cast<uint32_t>(common_param.dim_));
    this->max_capacity_ = 0;
    this->code_size_ = this->quantizer_->GetCodeSize();
}

template <typename QuantTmpl, typename IOTmpl>
uint64_t
SparseVectorDataCell<QuantTmpl, IOTmpl>::GetMemoryUsage() const {
    uint64_t memory = sizeof(SparseVectorDataCell<QuantTmpl, IOTmpl>);
    memory += layout_.GetMemoryUsage();
    memory += sizeof(QuantTmpl);
    return memory;
}
}  // namespace vsag
