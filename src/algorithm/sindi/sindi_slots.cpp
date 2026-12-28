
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
#include "sindi_slots.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "sindi.h"

namespace vsag {

void
SindiSlots::SearchScope::CheckWrite(const SindiSlots* slots) {
    for (const auto* frame = current_; slots != nullptr && frame != nullptr;
         frame = frame->previous_) {
        CHECK_ARGUMENT(frame->slots_ != slots, "cannot modify SINDI inside its search callback");
    }
}

SindiSlots::SindiSlots(const SINDIParameter& param, const IndexCommonParam& common)
    : common_param(common),
      allocator(common.allocator_.get()),
      records(allocator),
      free_ids(allocator),
      term_refs(allocator),
      counts(allocator),
      pending(allocator),
      window_usage(allocator) {
    if (param.use_reorder) {
        auto config = std::make_shared<SparseQuantizerParameter>();
        if (param.rerank_type == SPARSE_RERANK_TYPE_FP16) {
            config->value_type = SparseQuantizerValueType::FP16;
        }
        quantizer = std::make_shared<SparseQuantizer<>>(config, common);
    }
}

Vector<uint8_t>
SindiSlots::Encode(const SparseVector& source, const SparseVector& pruned) const {
    Vector<uint8_t> code(allocator);
    if (quantizer) {
        code.resize(quantizer->GetCodeSizeByLength(source.len_));
        quantizer->EncodeOne(reinterpret_cast<const float*>(&source), code.data());
        return code;
    }
    Vector<uint32_t> ids(allocator);
    if (pruned.len_ != 0) {
        ids.assign(pruned.ids_, pruned.ids_ + pruned.len_);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    code.reserve(1 + ids.size() * 2);
    code.push_back(1);  // also distinguishes an entirely pruned document from a free slot
    uint32_t previous = 0;
    for (auto term : ids) {
        auto gap = term - previous;
        while (gap >= 128) {
            code.push_back(static_cast<uint8_t>(gap | 128));
            gap >>= 7;
        }
        code.push_back(static_cast<uint8_t>(gap));
        previous = term;
    }
    return code;
}

void
SindiSlots::Terms(InnerIdType id, Vector<uint32_t>& terms) const {
    const auto& code = records.at(id);
    terms.clear();
    CHECK_ARGUMENT(!code.empty(), "missing SINDI slot record");
    if (quantizer) {
        CHECK_ARGUMENT(code.size() >= sizeof(uint32_t), "truncated rerank code");
        uint32_t len;
        std::memcpy(&len, code.data(), sizeof(len));
        const bool valid_length = len != 0 && code.size() == quantizer->GetCodeSizeByLength(len);
        CHECK_ARGUMENT(valid_length, "invalid rerank code length");
        terms.resize(len);
        const auto stride = quantizer->IsFP16() ? sizeof(uint32_t) : sizeof(BufferEntry);
        for (uint32_t i = 0; i < len; ++i) {
            std::memcpy(&terms[i], code.data() + sizeof(len) + i * stride, sizeof(uint32_t));
        }
        return;
    }
    uint64_t term = 0;
    for (uint64_t pos = 1; pos < code.size();) {
        for (uint32_t shift = 0;; shift += 7) {
            const bool valid_delta = pos < code.size() && shift <= 28;
            CHECK_ARGUMENT(valid_delta, "invalid SINDI term delta");
            auto byte = code[pos++];
            term += static_cast<uint64_t>(byte & 127) << shift;
            if ((byte & 128) == 0) {
                break;
            }
        }
        CHECK_ARGUMENT(term <= UINT32_MAX, "SINDI term delta overflow");
        terms.push_back(static_cast<uint32_t>(term));
    }
}

uint64_t
SindiSlots::MemoryUsage() const {
    uint64_t bytes =
        sizeof(*this) + records.capacity() * sizeof(Vector<uint8_t>) +
        free_ids.capacity() * sizeof(InnerIdType) + term_refs.capacity() * sizeof(uint64_t) +
        (counts.capacity() + pending.capacity() + window_usage.capacity()) * sizeof(uint32_t);
    for (const auto& code : records) {
        bytes += code.capacity();
    }
    return bytes;
}

namespace {

class OccupiedSlots final : public Filter {
public:
    OccupiedSlots(const SindiSlots& slots, FilterPtr filter)
        : slots_(slots), filter_(std::move(filter)) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return static_cast<uint64_t>(id) < slots_.records.size() && !slots_.records[id].empty() &&
               (!filter_ || filter_->CheckValid(id));
    }

    void
    GetValidIds(const int64_t** ids, int64_t& count) const override {
        if (filter_) {
            filter_->GetValidIds(ids, count);
        }
    }

private:
    const SindiSlots& slots_;
    FilterPtr filter_;
};

}  // namespace

FilterPtr
SINDI::slot_filter(const FilterPtr& user_filter) const {
    auto filter = create_search_filter(user_filter);
    if (slots_ && !slots_->free_ids.empty()) {
        return std::make_shared<OccupiedSlots>(*slots_, std::move(filter));
    }
    return filter;
}

void
SINDI::query_rerank(float* results,
                    const ComputerInterfacePtr& computer,
                    const InnerIdType* ids,
                    InnerIdType count,
                    QueryContext* ctx) const {
    if (!slots_) {
        rerank_flat_->Query(results, computer, ids, count, ctx);
        return;
    }
    auto comp = std::static_pointer_cast<Computer<SparseQuantizer<>>>(computer);
    for (InnerIdType i = 0; i < count; ++i) {
        comp->ComputeDist(slots_->records[ids[i]].data(), results + i);
    }
    if (ctx != nullptr && ctx->stats != nullptr && ctx->track_distance_evaluations) {
        ctx->stats->AddDistance(
            ctx->distance_phase,
            QuantizerDistanceBackend<SparseQuantizer<>>::Get(*slots_->quantizer),
            count);
    }
}

void
SINDI::read_rerank(InnerIdType id, SparseVector* data, Allocator* allocator) const {
    if (!slots_) {
        rerank_flat_->GetSparseVectorByInnerId(id, data, allocator);
        return;
    }
    const auto& code = slots_->records.at(id);
    CHECK_ARGUMENT(!code.empty(), "unoccupied SINDI slot");
    auto* alloc = allocator != nullptr ? allocator : allocator_;
    std::memcpy(&data->len_, code.data(), sizeof(uint32_t));
    data->ids_ = static_cast<uint32_t*>(alloc->Allocate(data->len_ * sizeof(uint32_t)));
    try {
        data->vals_ = static_cast<float*>(alloc->Allocate(data->len_ * sizeof(float)));
    } catch (...) {
        alloc->Deallocate(data->ids_);
        data->ids_ = nullptr;
        throw;
    }
    slots_->quantizer->DecodeSparseVector(code.data(), data->ids_, data->vals_);
}

namespace {

// Originals remain untouched until all allocation and validation have succeeded.
// The map records one original prefix length per (window, term), not per posting.
class PostingBatch {
public:
    PostingBatch(MutableSindiTermDataCell& cell, SindiSlots& slots, TermIdMapper* mapper)
        : cell_(cell),
          slots_(slots),
          mapper_(mapper),
          original_(cell.allocator_),
          removed_(cell.allocator_),
          allocated_(cell.allocator_),
          terms_(cell.allocator_),
          width_(sindi_datacell_utils::GetValueCodeSize(cell.sparse_value_quant_type_)),
          windows_(cell.windows_.size()),
          limit_(cell.total_count_) {
    }

    ~PostingBatch() {
        if (committed_ && slots_.records.empty()) {
            slots_.pending.clear();
        } else {
            for (auto id : removed_) {
                slots_.pending[id] = 0;
            }
        }
        if (committed_) {
            return;
        }
        for (const auto& [key, size] : original_) {
            const auto w = key >> 32;
            const auto term = static_cast<uint32_t>(key);
            if (w < cell_.windows_.size() && term < cell_.windows_[w].term_capacity_) {
                truncate(cell_.windows_[w], term, size);
                cell_.windows_[w].postings_sorted_ = true;
            }
        }
        while (cell_.windows_.size() > windows_) {
            cell_.windows_.pop_back();
        }
        cell_.total_count_ = static_cast<int64_t>(limit_);
        slots_.window_usage.resize(windows_);
        while (slots_.records.size() > limit_) {
            slots_.records.pop_back();
        }
        slots_.counts.resize(limit_);
        slots_.pending.resize(limit_);
        for (auto id : allocated_) {
            mapper_->Release(id);
        }
    }

    void
    Touch(uint32_t window, uint32_t term) {
        const uint64_t key = (static_cast<uint64_t>(window) << 32) | term;
        if (original_.count(key) != 0) {
            return;
        }
        const bool exists =
            window < cell_.windows_.size() && term < cell_.windows_[window].term_capacity_;
        original_.emplace(key, exists ? cell_.windows_[window].term_sizes_[term] : 0);
    }

    // As the vocabulary mix changes, doubling each long list on its first
    // overflow can nearly double resident posting storage at fixed live count.
    void
    ReserveAppend(uint32_t w, uint32_t term) {
        if (w >= cell_.windows_.size()) {
            return;
        }
        auto& window = cell_.windows_[w];
        if (term >= window.term_capacity_) {
            return;
        }
        const uint64_t size = window.term_sizes_[term];
        if (size >= 64 && size == window.term_ids_[term]->capacity()) {
            const auto capacity = size + size / 8;
            window.term_ids_[term]->reserve(capacity);
            window.term_datas_[term]->reserve(capacity * width_);
        }
    }

    uint32_t
    Map(uint32_t term) {
        if (mapper_ == nullptr) {
            return term;
        }
        if (auto mapped = mapper_->TryMap(term)) {
            return *mapped;
        }
        mapper_->ReserveReleases(static_cast<uint64_t>(mapper_->Size()) + 1);
        allocated_.push_back(0);
        try {
            allocated_.back() = mapper_->Map(term);
        } catch (...) {
            allocated_.pop_back();
            throw;
        }
        return allocated_.back();
    }

    void
    Erase(InnerIdType id) {
        if (slots_.pending[id] != 0) {
            return;
        }
        removed_.push_back(id);
        slots_.pending[id] = 1;
        slots_.Terms(id, terms_);
        const auto window = id / cell_.window_size_;
        for (auto external : terms_) {
            auto mapped =
                mapper_ != nullptr ? mapper_->TryMap(external) : std::optional<uint32_t>(external);
            if (mapped && *mapped < cell_.windows_[window].term_capacity_ &&
                cell_.windows_[window].term_sizes_[*mapped] != 0) {
                Touch(window, *mapped);
            }
        }
    }

    void
    Verify() {
        if (removed_.empty()) {
            return;
        }
        for (const auto& [key, size] : original_) {
            const auto& window = cell_.windows_[key >> 32];
            const auto offset = (key >> 32) * cell_.window_size_;
            const auto term = static_cast<uint32_t>(key);
            if (size == 0) {
                continue;
            }
            const auto& ids = *window.term_ids_[term];
            for (uint32_t i = 0; i < size; ++i) {
                auto& hits = slots_.pending[offset + ids[i]];
                if (hits != 0) {
                    ++hits;
                }
            }
        }
        for (auto id : removed_) {
            CHECK_ARGUMENT(slots_.pending[id] - 1 == slots_.counts[id],
                           "incomplete SINDI slot membership");
        }
    }

    [[nodiscard]] uint32_t
    MaxSize() const {
        uint32_t result = 0;
        for (const auto& entry : original_) {
            const auto& window = cell_.windows_[entry.first >> 32];
            result = std::max(result, window.term_sizes_[static_cast<uint32_t>(entry.first)]);
        }
        return result;
    }

    // Called with preallocated sort scratch. Only the old prefix may refer
    // to the previous incarnation of a reinserted label.
    void
    Commit(Vector<uint32_t>& order,
           Vector<uint16_t>& sorted_ids,
           Vector<uint8_t>& sorted_data,
           bool build,
           float ratio,
           uint64_t threshold) {
        const auto retain =
            threshold != 0 ? threshold / std::max<uint64_t>(1, cell_.windows_.size()) : UINT64_MAX;
        for (const auto& [key, old_size] : original_) {
            auto& window = cell_.windows_[key >> 32];
            const auto offset = (key >> 32) * cell_.window_size_;
            const auto term = static_cast<uint32_t>(key);
            auto& ids = *window.term_ids_[term];
            auto& codes = *window.term_datas_[term];
            auto size = window.term_sizes_[term];
            const uint32_t appended = size - old_size;
            if (!removed_.empty()) {
                // Move contiguous survivors as runs. A single hard deletion
                // normally needs only one memmove per array, even for hot terms.
                uint32_t out = 0;
                uint32_t start = 0;
                auto keep = [&](uint32_t end) {
                    const auto length = end - start;
                    if (out != start && length) {
                        std::memmove(
                            ids.data() + out, ids.data() + start, length * sizeof(uint16_t));
                        std::memmove(codes.data() + static_cast<uint64_t>(out) * width_,
                                     codes.data() + static_cast<uint64_t>(start) * width_,
                                     static_cast<uint64_t>(length) * width_);
                    }
                    out += length;
                };
                for (uint32_t i = 0; i < old_size; ++i) {
                    if (slots_.pending[offset + ids[i]] != 0) {
                        keep(i);
                        start = i + 1;
                    }
                }
                keep(size);
                size = out;
            }
            if (appended != 0) {
                sindi_datacell_utils::SortPostingListByValue(ids.data(),
                                                             codes.data(),
                                                             size,
                                                             cell_.sparse_value_quant_type_,
                                                             order,
                                                             sorted_ids,
                                                             sorted_data,
                                                             size - appended);
            }
            if (build && size != 0 && (ratio > 0 || threshold != 0)) {
                auto kept = std::max<uint64_t>(
                    1,
                    std::min<uint64_t>(
                        static_cast<uint32_t>(static_cast<float>(size) * (1.0F - ratio)), retain));
                while (size > kept) {
                    --slots_.counts[offset + ids[--size]];
                }
            }
            if (mapper_ != nullptr) {
                auto& refs = slots_.term_refs[term];
                refs = refs - old_size + size;
            }
            truncate(window, term, size);
            // Hysteresis avoids reallocating on every erase/reinsert. A failed
            // shrink_to_fit leaves the original contiguous storage intact.
            if (size != 0 && ids.capacity() >= 64 && (build || size < ids.capacity() / 4)) {
                try {
                    ids.shrink_to_fit();
                    codes.shrink_to_fit();
                } catch (const std::bad_alloc&) {  // NOLINT(bugprone-empty-catch)
                    // Reclaiming excess capacity is optional after logical deletion.
                }
            }
            window.postings_sorted_ = true;
        }
        // A term may have been removed from several windows and added to another.
        if (mapper_ != nullptr) {
            for (const auto& entry : original_) {
                const auto term = static_cast<uint32_t>(entry.first);
                if (slots_.term_refs[term] == 0 &&
                    mapper_->TryMap(mapper_->ReverseMap(term)) == term) {
                    mapper_->Release(term);
                }
            }
        }
        committed_ = true;
    }

    MutableSindiTermDataCell& cell_;
    SindiSlots& slots_;
    TermIdMapper* mapper_;
    PGUnorderedMap<uint64_t, uint32_t> original_;
    Vector<InnerIdType> removed_;
    Vector<uint32_t> allocated_;
    Vector<uint32_t> terms_;
    const uint32_t width_;
    const uint64_t windows_;
    const uint64_t limit_;
    bool committed_{false};

private:
    void
    truncate(MutableSINDIWindow& window, uint32_t term, uint32_t size) const {
        window.term_sizes_[term] = size;
        if (size == 0) {
            window.term_ids_[term].reset();
            window.term_datas_[term].reset();
        } else {
            window.term_ids_[term]->resize(size);
            window.term_datas_[term]->resize(static_cast<uint64_t>(size) * width_);
        }
    }
};

}  // namespace

std::vector<int64_t>
SINDI::add_slots(const DatasetPtr& base, bool build) {
    const bool can_write = !immutable_.load() && (!build || cur_element_count_.load() == 0);
    CHECK_ARGUMENT(can_write, "cannot rebuild a populated or immutable SINDI slot index");
    CHECK_ARGUMENT(base && base->GetNumElements() > 0 && base->GetIds() && base->GetSparseVectors(),
                   "missing SINDI slot input");
    const bool no_metadata = base->GetStringMetadata(SINDI_HOST_METADATA_NAME) == nullptr &&
                             base->GetUInt32Metadata(SINDI_LEGACY_HOST_METADATA_NAME) == nullptr &&
                             base->GetInt64Metadata(SINDI_PUBLISH_TIME_METADATA_NAME) == nullptr;
    CHECK_ARGUMENT(no_metadata, "SINDI hard removal does not support host or time metadata");
    auto& slots = *slots_;
    auto& cell = *mutable_term_datacell_;
    const auto count = base->GetNumElements();
    const auto* vectors = base->GetSparseVectors();
    const bool half =
        data_type_ == DataTypes::DATA_TYPE_FP16 || data_type_ == DataTypes::DATA_TYPE_BF16;
    auto value = [&](const SparseVector& row, uint32_t i) {
        if (!half) {
            return row.vals_[i];
        }
        const auto val = reinterpret_cast<const uint16_t*>(row.vals_)[i];
        return data_type_ == DataTypes::DATA_TYPE_FP16 ? generic::FP16ToFloat(val)
                                                       : generic::BF16ToFloat(val);
    };
    float low = std::numeric_limits<float>::max();
    float high = std::numeric_limits<float>::lowest();
    for (int64_t n = 0; n < count; ++n) {
        const auto& row = vectors[n];
        const bool valid_row = row.len_ == 0 || (row.ids_ != nullptr && row.vals_ != nullptr);
        CHECK_ARGUMENT(valid_row, "missing sparse row data");
        for (uint32_t i = 0; i < row.len_; ++i) {
            const auto v = value(row, i);
            CHECK_ARGUMENT(std::isfinite(v), "nonfinite SINDI value");
            low = std::min(low, v);
            high = std::max(high, v);
        }
    }
    if (cur_element_count_.load() == 0 &&
        sparse_value_quant_type_ == SparseValueQuantizationType::SQ8 && high >= low) {
        CHECK_ARGUMENT(std::isfinite(high - low), "invalid SQ8 range");
        *quantization_params_ = {low, high, high - low < 1e-6F ? 1.0F : high - low};
    }

    PostingBatch batch(cell, slots, term_id_mapper_.get());
    Vector<std::pair<InnerIdType, LabelType>> bindings(allocator_);
    Vector<Vector<uint8_t>> records(allocator_);
    Vector<uint32_t> sizes(allocator_);
    Vector<std::pair<uint32_t, float>> sorted(allocator_);
    Vector<uint32_t> ids(allocator_);
    Vector<uint32_t> mapped(allocator_);
    Vector<float> values(allocator_);
    Vector<float> converted(allocator_);
    PGUnorderedMap<LabelType, bool> seen(allocator_);
    std::vector<int64_t> failed;
    auto available = slots.free_ids.size();
    for (int64_t n = 0; n < count; ++n) {
        const auto label = base->GetIds()[n];
        const auto& source = vectors[n];
        const auto [found, previous] = label_table_->TryGetIdByLabel(label, true);
        if (source.len_ == 0 || (found && !label_table_->IsRemoved(previous)) ||
            seen.count(label) != 0 ||
            (!remap_term_ids_ &&
             *std::max_element(source.ids_, source.ids_ + source.len_) > term_id_limit_)) {
            failed.push_back(label);
            continue;
        }
        seen.emplace(label, true);
        auto row = sort_and_prune_sparse_vector_for_build(source, sorted, ids, values);
        if (half && doc_prune_ratio_ == 0.0F) {
            converted.resize(source.len_);
            for (uint32_t i = 0; i < source.len_; ++i) {
                converted[i] = value(source, i);
            }
            row.vals_ = converted.data();
        }
        records.emplace_back(slots.Encode(source, row));
        if (remap_term_ids_) {
            mapped.resize(row.len_);
            for (uint32_t i = 0; i < row.len_; ++i) {
                mapped[i] = batch.Map(row.ids_[i]);
            }
            row.ids_ = mapped.data();
        }
        InnerIdType id;
        if (found) {
            id = previous;
            batch.Erase(id);
        } else if (available != 0) {
            id = slots.free_ids[--available];
        } else {
            CHECK_ARGUMENT(slots.records.size() < LabelTable::INVALID_ID, "SINDI slots exhausted");
            id = static_cast<InnerIdType>(slots.records.size());
            slots.records.emplace_back(allocator_);
            slots.counts.push_back(0);
            slots.pending.push_back(0);
        }
        bindings.emplace_back(id, label);
        sizes.push_back(row.len_);
        for (uint32_t i = 0; i < row.len_; ++i) {
            batch.Touch(id / window_size_, row.ids_[i]);
            if (!build) {
                batch.ReserveAppend(id / window_size_, row.ids_[i]);
            }
        }
        cell.InsertVector(row, id);
    }
    batch.Verify();
    if (remap_term_ids_) {
        slots.term_refs.resize(term_id_mapper_->Size(), 0);
    }
    const auto max_size = batch.MaxSize();
    Vector<uint32_t> order(max_size, allocator_);
    Vector<uint16_t> sorted_ids(max_size, allocator_);
    Vector<uint8_t> sorted_data(static_cast<uint64_t>(max_size) * batch.width_, allocator_);
    slots.window_usage.resize(cell.windows_.size(), 0);
    label_table_->BindSlots(bindings, slots.records.size());
    for (uint64_t i = 0; i < bindings.size(); ++i) {
        const auto id = bindings[i].first;
        if (slots.records[id].empty()) {
            ++slots.window_usage[id / window_size_];
        }
        slots.records[id].swap(records[i]);
        slots.counts[id] = sizes[i];
    }
    batch.Commit(order,
                 sorted_ids,
                 sorted_data,
                 build,
                 build_term_prune_ratio_,
                 build_term_retain_threshold_);
    slots.free_ids.resize(available);
    cur_element_count_.store(static_cast<int64_t>(slots.records.size()));
    delete_count_ -= static_cast<int64_t>(batch.removed_.size());
    live_count_ += static_cast<int64_t>(bindings.size());
    return failed;
}

uint32_t
SINDI::remove_slots(const std::vector<int64_t>& labels) {
    auto& slots = *slots_;
    auto& cell = *mutable_term_datacell_;
    PostingBatch batch(cell, slots, term_id_mapper_.get());
    uint32_t marked = 0;
    for (auto label : labels) {
        const auto [found, id] = label_table_->TryGetIdByLabel(label, true);
        if (found && slots.pending[id] == 0) {
            batch.Erase(id);
            marked += static_cast<uint32_t>(label_table_->IsRemoved(id));
        }
    }
    const auto removed = batch.removed_.size();
    if (removed == 0) {
        return 0;
    }
    batch.Verify();
    if (slots.free_ids.capacity() < slots.free_ids.size() + removed) {
        slots.free_ids.reserve(
            std::max<uint64_t>(slots.free_ids.size() + removed, slots.free_ids.capacity() * 2));
    }
    Vector<uint32_t> order(allocator_);
    Vector<uint16_t> sorted_ids(allocator_);
    Vector<uint8_t> sorted_data(allocator_);
    batch.Commit(order, sorted_ids, sorted_data, false, 0, 0);
    for (auto id : batch.removed_) {
        Vector<uint8_t>(allocator_).swap(slots.records[id]);
        const auto w = id / window_size_;
        if (--slots.window_usage[w] == 0) {
            cell.windows_[w] = MutableSINDIWindow(allocator_);
        }
        slots.counts[id] = 0;
        slots.free_ids.push_back(id);
    }
    const bool empty = slots.free_ids.size() == slots.records.size();
    label_table_->ReleaseSlots(batch.removed_, empty ? 0 : slots.records.size());
    if (empty) {
        slots.window_usage.clear();
        slots.records.clear();
        slots.counts.clear();
        slots.free_ids.clear();
        cell.windows_.clear();
        cell.total_count_ = 0;
        cur_element_count_.store(0);
    }
    delete_count_ -= marked;
    live_count_ -= static_cast<int64_t>(removed - marked);
    return static_cast<uint32_t>(removed);
}

BinarySet
SINDI::Serialize() const {
    std::shared_lock pin(slot_mutex_);
    return InnerIndexInterface::Serialize();
}

void
SINDI::SerializeStreaming(std::ostream& out_stream) const {
    std::shared_lock pin(slot_mutex_);
    InnerIndexInterface::SerializeStreaming(out_stream);
}

DatasetPtr
SINDI::GetVectorByIds(const int64_t* ids, int64_t count, Allocator* allocator) const {
    std::shared_lock pin(slot_mutex_);
    const bool valid_ids = count >= 0 && (count == 0 || ids != nullptr);
    CHECK_ARGUMENT(valid_ids, "invalid SINDI vector id list");
    return InnerIndexInterface::GetVectorByIds(ids, count, allocator);
}

bool
SINDI::CheckIdExist(int64_t id) const {
    if (slots_) {
        std::shared_lock labels(label_lookup_mutex_);
        return label_table_->CheckLabel(id);
    }
    return InnerIndexInterface::CheckIdExist(id);
}

DatasetPtr
SINDI::ExportIDs() const {
    if (!slots_) {
        return InnerIndexInterface::ExportIDs();
    }
    std::shared_lock lock(global_mutex_);
    const auto count = GetNumElements();
    auto result = Dataset::Make()->NumElements(count)->Dim(1)->Owner(true, allocator_);
    if (count != 0) {
        auto* ids = static_cast<int64_t*>(allocator_->Allocate(count * sizeof(int64_t)));
        result->Ids(ids);
        uint64_t pos = 0;
        for (InnerIdType i = 0; i < slots_->records.size(); ++i) {
            if (!slots_->records[i].empty() && !label_table_->IsRemoved(i)) {
                ids[pos++] = label_table_->GetLabelById(i);
            }
        }
    }
    return result;
}

bool
SINDI::UpdateId(int64_t old_id, int64_t new_id) {
    if (!slots_) {
        return InnerIndexInterface::UpdateId(old_id, new_id);
    }
    SindiSlots::SearchScope::CheckWrite(slots_.get());
    std::unique_lock pin(slot_mutex_);
    std::unique_lock lock(global_mutex_);
    std::unique_lock labels(label_lookup_mutex_);
    CHECK_ARGUMENT(!immutable_.load(), "cannot rename immutable SINDI labels");
    if (old_id != new_id) {
        label_table_->RenameSlot(old_id, new_id);
    }
    return true;
}

uint64_t
SINDI::GetMemoryUsage() const {
    if (!slots_) {
        return InnerIndexInterface::GetMemoryUsage();
    }
    std::shared_lock lock(global_mutex_);
    return sizeof(*this) + slots_->MemoryUsage() + label_table_->GetMemoryUsage() +
           term_datacell_->GetMemoryUsage() +
           (term_id_mapper_ ? term_id_mapper_->Size() * 54ULL : 0);
}

void
SINDI::serialize_labels(StreamWriter& writer) const {
    if (!slots_) {
        label_table_->Serialize(writer);
        return;
    }
    // Slot format v1 stores labels, deletion state and variable length records
    // together, omitting the contents of all free slots.
    StreamWriter::WriteObj(writer, static_cast<uint64_t>(slots_->records.size()));
    for (InnerIdType i = 0; i < slots_->records.size(); ++i) {
        const auto& record = slots_->records[i];
        const uint8_t state = record.empty() ? 0 : (label_table_->IsRemoved(i) ? 2 : 1);
        StreamWriter::WriteObj(writer, state);
        if (state != 0) {
            StreamWriter::WriteObj(writer, label_table_->GetLabelById(i));
            StreamWriter::WriteVector(writer, record);
        }
    }
}

void
SINDI::deserialize_labels(StreamReader& reader) {
    if (!slots_) {
        label_table_->Deserialize(reader);
        return;
    }
    uint64_t count;
    StreamReader::ReadObj(reader, count);
    const bool valid_count = count <= LabelTable::INVALID_ID &&
                             count == static_cast<uint64_t>(cur_element_count_.load());
    CHECK_ARGUMENT(valid_count, "SINDI slot count mismatch");
    auto& slots = *slots_;
    Vector<std::pair<InnerIdType, LabelType>> rows(allocator_);
    std::vector<int64_t> marked;
    slots.records.reserve(count);
    for (InnerIdType i = 0; i < count; ++i) {
        auto& record = slots.records.emplace_back(allocator_);
        uint8_t state;
        StreamReader::ReadObj(reader, state);
        CHECK_ARGUMENT(state <= 2, "invalid SINDI slot state");
        if (state == 0) {
            slots.free_ids.push_back(i);
            continue;
        }
        int64_t label;
        StreamReader::ReadObj(reader, label);
        rows.emplace_back(i, label);
        if (state == 2) {
            marked.push_back(label);
        }
        StreamReader::ReadVector(reader, record);
        CHECK_ARGUMENT(!record.empty(), "occupied slot has no record");
    }
    label_table_->BindSlots(rows, count);
    label_table_->MarkRemove(marked);
}

void
SINDI::load_slots(StreamReader& reader, const MetadataPtr& metadata) {
    CHECK_ARGUMENT(slots_->records.empty(), "SINDI slot storage must be empty before loading");
    // Keep malformed streams and failed allocations from publishing half-loaded slots.
    SINDI staged(std::static_pointer_cast<SINDIParameter>(create_param_ptr_), slots_->common_param);
    if (metadata) {
        staged.read_streaming_in_place(reader, metadata);
    } else {
        staged.deserialize_in_place(reader);
    }
    std::unique_lock labels(label_lookup_mutex_);
    slots_->records.swap(staged.slots_->records);
    slots_->free_ids.swap(staged.slots_->free_ids);
    slots_->term_refs.swap(staged.slots_->term_refs);
    slots_->counts.swap(staged.slots_->counts);
    slots_->pending.swap(staged.slots_->pending);
    slots_->window_usage.swap(staged.slots_->window_usage);
    label_table_.swap(staged.label_table_);
    term_datacell_.swap(staged.term_datacell_);
    mutable_term_datacell_.swap(staged.mutable_term_datacell_);
    quantization_params_.swap(staged.quantization_params_);
    term_id_mapper_.swap(staged.term_id_mapper_);
    cur_element_count_.store(staged.cur_element_count_.load());
    delete_count_.store(staged.delete_count_.load());
    live_count_.store(staged.live_count_.load());
}

void
SINDI::validate_slots() {
    const bool no_metadata =
        !metadata_filter_.HasHostMetadata() && !metadata_filter_.HasTimeMetadata();
    CHECK_ARGUMENT(no_metadata, "SINDI slot format cannot contain host or time metadata");
    auto& slots = *slots_;
    const auto limit = slots.records.size();
    CHECK_ARGUMENT(limit == static_cast<uint64_t>(cur_element_count_.load()),
                   "wrong number of SINDI slots");
    slots.pending.assign(limit, 0);
    slots.counts.assign(limit, 0);
    if (remap_term_ids_) {
        slots.term_refs.assign(term_id_mapper_->Size(), 0);
    }
    auto& cell = *mutable_term_datacell_;
    slots.window_usage.assign(cell.windows_.size(), 0);
    cell.total_count_ = static_cast<int64_t>(limit);
    for (uint64_t w = 0; w < cell.windows_.size(); ++w) {
        const auto& window = cell.windows_[w];
        for (uint32_t term = 0; term < window.term_capacity_; ++term) {
            const auto size = window.term_sizes_[term];
            if (size == 0) {
                continue;
            }
            CHECK_ARGUMENT(term <= term_id_limit_, "invalid SINDI term");
            if (remap_term_ids_) {
                const bool valid_mapping =
                    term < slots.term_refs.size() &&
                    term_id_mapper_->TryMap(term_id_mapper_->ReverseMap(term)) == term;
                CHECK_ARGUMENT(valid_mapping, "missing term mapping");
                slots.term_refs[term] += size;
            }
            for (auto local : *window.term_ids_[term]) {
                const auto id = w * window_size_ + local;
                const bool valid_slot =
                    local < window_size_ && id < limit && !slots.records[id].empty();
                CHECK_ARGUMENT(valid_slot, "SINDI posting references invalid slot");
                ++slots.counts[id];
            }
        }
    }
    Vector<uint32_t> terms(allocator_);
    for (InnerIdType id = 0; id < limit; ++id) {
        if (!slots.records[id].empty()) {
            ++slots.window_usage[id / window_size_];
            slots.Terms(id, terms);
            CHECK_ARGUMENT(std::is_sorted(terms.begin(), terms.end()), "unsorted SINDI record");
        }
    }
    live_count_.store(static_cast<int64_t>(limit - slots.free_ids.size()) - delete_count_.load());
}

}  // namespace vsag
