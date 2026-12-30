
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

#include "label_table.h"

namespace vsag {

class RemoveListFilter : public Filter {
public:
    explicit RemoveListFilter(const UnorderedSet<InnerIdType>& remove_ids,
                              std::shared_mutex& delete_ids_mutex)
        : Filter(), remove_ids_(remove_ids), delete_ids_mutex_(delete_ids_mutex) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t inner_id) const override {
        std::shared_lock rlock(delete_ids_mutex_);
        return remove_ids_.count(inner_id) == 0;
    }

private:
    const UnorderedSet<InnerIdType>& remove_ids_;
    std::shared_mutex& delete_ids_mutex_;
};

class RemoveListReadView : public Filter {
public:
    // The guard pins ids against mutation, but does not own its LabelTable or mutex.
    // The caller must keep the table alive until every copy of the view is destroyed.
    RemoveListReadView(const UnorderedSet<InnerIdType>& ids,
                       std::shared_lock<std::shared_mutex>&& guard)
        : guard_(std::move(guard)), ids_(ids) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return ids_.count(id) == 0;
    }

private:
    std::shared_lock<std::shared_mutex> guard_;
    const UnorderedSet<InnerIdType>& ids_;
};

FilterPtr
LabelTable::GetDeletedIdsReadView() const {
    std::shared_lock guard(delete_ids_mutex_);
    if (deleted_ids_.empty()) {
        return nullptr;
    }
    return std::make_shared<RemoveListReadView>(deleted_ids_, std::move(guard));
}

void
LabelTable::RestoreDeletedIds(const Vector<InnerIdType>& ids, uint64_t total) {
    std::scoped_lock lock(delete_ids_mutex_);
    CHECK_ARGUMENT(total <= label_table_.size(), "logical count exceeds label storage");
    UnorderedSet<InnerIdType> restored(allocator_);
    for (auto id : ids) {
        CHECK_ARGUMENT(id < total, "deleted inner ID exceeds logical count");
        restored.insert(id);
    }
    deleted_ids_.swap(restored);
    // Deserialization may have recorded -1 slots before the persisted MCI mask was known.
    // Only occupied live rows count; unused label capacity may also contain -1.
    active_padding_label_ids_.clear();
    // Prefer the live incarnation when tombstone moves changed physical row order.
    // This O(total) pass is required for shadowed labels; restoring deleted IDs alone
    // cannot identify all live labels overwritten by tombstones during deserialization.
    for (uint64_t id = 0; id < total; ++id) {
        if (deleted_ids_.count(static_cast<InnerIdType>(id)) == 0) {
            if (label_table_[id] == -1) {
                active_padding_label_ids_.insert(static_cast<InnerIdType>(id));
            }
            if (use_reverse_map_) {
                label_remap_.InsertOrAssign(label_table_[id], static_cast<InnerIdType>(id));
            }
        }
    }
    total_count_.store(static_cast<int64_t>(total));
}

LabelTable::LabelTable(Allocator* allocator,
                       bool use_reverse_map,
                       bool compress_redundant_data,
                       LabelRemapType label_remap_type)
    : label_table_(0, allocator),
      use_reverse_map_(use_reverse_map),
      label_remap_(allocator, label_remap_type),
      allocator_(allocator),
      deleted_ids_(allocator),
      active_padding_label_ids_(allocator),
      source_id_table_(0, allocator) {
    (void)compress_redundant_data;
    deleted_ids_filter_ = std::make_shared<RemoveListFilter>(deleted_ids_, delete_ids_mutex_);
}

bool
LabelTable::CheckLabel(LabelType label) const {
    bool is_exist = false;
    InnerIdType inner_id = INVALID_ID;
    if (use_reverse_map_) {
        is_exist = label_remap_.Find(label, inner_id);
        if (not is_exist) {
            return false;
        }
    } else {
        auto result = std::find(label_table_.begin(), label_table_.end(), label);
        is_exist = (result != label_table_.end());
        if (not is_exist) {
            return false;
        }
        inner_id = result - label_table_.begin();
    }
    {
        std::shared_lock rlock(this->delete_ids_mutex_);
        if (this->deleted_ids_.count(inner_id) > 0) {
            return false;
        }
    }
    return true;
}

InnerIdType
LabelTable::get_id_by_label_with_reverse_map(LabelType label) const noexcept {
    InnerIdType inner_id = INVALID_ID;
    if (not this->label_remap_.Find(label, inner_id)) {
        return INVALID_ID;
    }
    return inner_id;
}

InnerIdType
LabelTable::get_id_by_label_with_label_table(LabelType label) const noexcept {
    auto result = std::find(label_table_.begin(), label_table_.end(), label);
    if (result == label_table_.end()) {
        return INVALID_ID;
    }
    return result - label_table_.begin();
}

std::pair<bool, InnerIdType>
LabelTable::TryGetIdByLabel(LabelType label, bool return_even_removed) const noexcept {
    InnerIdType id;
    if (use_reverse_map_) {
        id = this->get_id_by_label_with_reverse_map(label);
    } else {
        id = this->get_id_by_label_with_label_table(label);
    }
    if (id == INVALID_ID) {
        return {false, 0};
    }
    if (not return_even_removed) {
        std::shared_lock rlock(delete_ids_mutex_);
        if (this->deleted_ids_.count(id) > 0) {
            return {false, 0};
        }
    }
    return {true, id};
}

InnerIdType
LabelTable::GetIdByLabel(LabelType label, bool return_even_removed) const {
    auto [success, inner_id] = TryGetIdByLabel(label, return_even_removed);
    if (not success) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            fmt::format("label {} does not exist or is removed", label));
    }
    return inner_id;
}

uint32_t
LabelTable::MarkRemove(const std::vector<LabelType>& labels) {
    std::vector<InnerIdType> ids;
    ids.reserve(labels.size());
    for (const auto& label : labels) {
        InnerIdType id;
        if (this->use_reverse_map_) {
            id = this->get_id_by_label_with_reverse_map(label);
        } else {
            id = this->get_id_by_label_with_label_table(label);
        }
        if (id != INVALID_ID) {
            ids.push_back(id);
        }
    }
    uint32_t removed_count = 0;
    std::scoped_lock wlock(delete_ids_mutex_);
    for (const auto& id : ids) {
        if (this->deleted_ids_.insert(id).second) {
            active_padding_label_ids_.erase(id);
            ++removed_count;
        }
    }
    return removed_count;
}

void
LabelTable::Deserialize(StreamReader& reader, std::optional<uint64_t> logical_count) {
    StreamReader::ReadVector(reader, label_table_);
    MarkLabelsMutated();
    // HGraph persists capacity-rounded storage. Spare slots must not shadow label zero.
    const auto total = logical_count.value_or(label_table_.size());
    if (total > label_table_.size() or total > INVALID_ID) {
        throw VsagException(ErrorType::INVALID_BINARY, "invalid logical label count");
    }
    RebuildActivePaddingLabelIds(total);
    if (use_reverse_map_) {
        ResetRemap(total);
        for (InnerIdType id = 0; id < total; ++id) {
            this->label_remap_.InsertOrAssign(label_table_[id], id);
        }
    }

    if (is_legacy_duplicate_format_ && duplicate_tracker_ != nullptr) {
        duplicate_tracker_->DeserializeFromLegacyFormat(reader, label_table_.size());
    }
    is_legacy_duplicate_format_ = false;

    this->total_count_.store(static_cast<int64_t>(total));
}

void
LabelTable::TrimUnusedSlots(uint64_t valid_count) {
    if (valid_count > label_table_.size()) {
        throw VsagException(ErrorType::READ_ERROR,
                            "label table is smaller than the stored vector count");
    }
    label_table_.resize(valid_count);
    total_count_.store(static_cast<int64_t>(valid_count));
    RebuildActivePaddingLabelIds();
    if (use_reverse_map_) {
        label_remap_.Clear();
        label_remap_.Reserve(valid_count);
        for (InnerIdType id = 0; id < valid_count; ++id) {
            label_remap_.InsertOrAssign(label_table_[id], id);
        }
    }
}

void
LabelTable::MergeOther(const LabelTablePtr& other, const IdMapFunction& id_map) {
    auto other_size = other->GetTotalCount();
    auto current_total_count = total_count_.load();
    auto other_size_u = static_cast<uint64_t>(other_size);
    auto current_total_count_u = static_cast<uint64_t>(current_total_count);
    this->label_table_.resize(current_total_count_u + other_size_u);
    if (use_reverse_map_) {
        this->label_remap_.Reserve(this->label_remap_.Size() + other_size_u);
        for (uint64_t i = 0; i < other_size_u; ++i) {
            auto new_label = std::get<1>(id_map(other->label_table_[i]));
            auto new_inner_id = static_cast<InnerIdType>(i + current_total_count_u);
            this->label_table_[i + current_total_count_u] = new_label;
            if (new_label == -1 && !other->IsRemoved(static_cast<InnerIdType>(i))) {
                std::scoped_lock wlock(delete_ids_mutex_);
                active_padding_label_ids_.insert(new_inner_id);
            }
            this->label_remap_.InsertOrAssign(new_label, new_inner_id);
        }
    } else {
        for (uint64_t i = 0; i < other_size_u; ++i) {
            auto new_label = std::get<1>(id_map(other->label_table_[i]));
            this->label_table_[i + current_total_count_u] = new_label;
            if (new_label == -1 && !other->IsRemoved(static_cast<InnerIdType>(i))) {
                std::scoped_lock wlock(delete_ids_mutex_);
                active_padding_label_ids_.insert(
                    static_cast<InnerIdType>(i + current_total_count_u));
            }
        }
    }
    MarkLabelsMutated();
    total_count_ += static_cast<int64_t>(other_size_u);
}
}  // namespace vsag
