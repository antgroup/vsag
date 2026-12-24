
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

#include "label_remap.h"

#include <numeric>
#include <type_traits>

namespace vsag {
namespace {

// robin_pg_map is a robin_map with a different growth policy. TSL can also
// cache hashes implicitly, but only if that leaves the bucket size unchanged.
template <class Key, class T, class Hash, class Equal, class Alloc, bool store_hash, class Growth>
uint64_t
bucket_bytes(const tsl::robin_map<Key, T, Hash, Equal, Alloc, store_hash, Growth>& map) {
    using Value = typename std::decay_t<decltype(map)>::value_type;
    using Bucket = tsl::detail_robin_hash::bucket_entry<Value, store_hash>;
    return map.bucket_count() * sizeof(Bucket);
}

}  // namespace

/**
 * @brief LabelRemap constructor implementation
 *
 * Initializes the appropriate hash table instance based on
 * the specified type and sets a reasonable load factor
 * for performance optimization.
 */
LabelRemap::LabelRemap(Allocator* allocator, LabelRemapType remap_type)
    : allocator_(allocator), remap_type_(remap_type), ids_(allocator) {
    Reset();
}

void
LabelRemap::Reset() {
    if (remap_type_ == LabelRemapType::ROBIN) {
        robin_map_ = std::make_unique<UnorderedMap<LabelType, InnerIdType>>(0, allocator_);
        robin_map_->max_load_factor(0.75F);
    } else {
        pg_map_ = std::make_unique<PGUnorderedMap<LabelType, InnerIdType>>(0, allocator_);
        pg_map_->max_load_factor(0.75F);
    }
    Vector<InnerIdType>(allocator_).swap(ids_);
    compact_limit_ = compact_size_ = non_identity_ = 0;
}

void
LabelRemap::ResetCompact(uint64_t count) {
    CHECK_ARGUMENT(count <= kMissing, "invalid compact label count");
    Reset();
    compact_limit_ = count;
}

void
LabelRemap::Materialize() {
    if (not ids_.empty()) {
        return;
    }
    // Allocate before changing the prefix. If the allocator fails all previous lookups still work.
    ids_.resize(compact_limit_, kMissing);
    std::iota(ids_.begin(),
              ids_.begin() + static_cast<Vector<InnerIdType>::difference_type>(compact_size_),
              InnerIdType{0});
}

void
LabelRemap::PrepareRelabel(LabelType old_label, LabelType new_label) {
    if (compact_limit_ == 0) {
        return;
    }
    // A hole in an identity prefix needs a materialized table. The destination
    // may also be the first label stored outside the compact domain.
    if (InDomain(old_label) or InDomain(new_label)) {
        Materialize();
    }
    if (not InDomain(new_label)) {
        const auto reserve_one = [](auto& map) {
            const auto threshold = static_cast<uint64_t>(static_cast<float>(map.bucket_count()) *
                                                         map.max_load_factor());
            if (map.size() >= threshold) {
                map.reserve(map.size() + 1);
            }
        };
        if (pg_map_) {
            reserve_one(*pg_map_);
        } else {
            reserve_one(*robin_map_);
        }
    }
}

void
LabelRemap::InsertCompact(InnerIdType label, InnerIdType inner_id, bool overwrite) {
    CHECK_ARGUMENT(inner_id != kMissing, "invalid compact label ID");
    if (ids_.empty()) {
        if (label < compact_size_ and (not overwrite or label == inner_id)) {
            return;
        }
        if (label == compact_size_ and label == inner_id) {
            ++compact_size_;
            return;
        }
        Materialize();
    }

    auto& current = ids_[label];
    if (current == kMissing) {
        ++compact_size_;
    } else if (not overwrite or current == inner_id) {
        return;
    } else if (current != label) {
        --non_identity_;
    }
    current = inner_id;
    if (inner_id != label) {
        ++non_identity_;
    }
    // A serialized hash table can enumerate an identity mapping in any order.
    if (compact_size_ == compact_limit_ and non_identity_ == 0) {
        Vector<InnerIdType>(allocator_).swap(ids_);
    }
}

uint64_t
LabelRemap::GetMemoryUsage() const {
    const auto buckets = pg_map_ ? bucket_bytes(*pg_map_) : bucket_bytes(*robin_map_);
    return buckets + ids_.capacity() * sizeof(InnerIdType);
}

/**
 * @brief Clear implementation
 *
 * Removes all elements from the hash table without releasing
 * the underlying memory. Useful when the table will be reused
 * with a similar number of elements.
 */
void
LabelRemap::Clear() {
    ids_.clear();
    compact_size_ = non_identity_ = 0;
    if (pg_map_ != nullptr) {
        pg_map_->clear();
        return;
    }
    robin_map_->clear();
}

/**
 * @brief Reserve implementation
 *
 * Pre-allocates memory for the specified number of elements,
 * improving performance when the expected size is known.
 */
void
LabelRemap::Reserve(uint64_t size) {
    if (size <= compact_limit_ and compact_limit_ != 0) {
        return;
    }
    size -= compact_limit_;
    if (pg_map_ != nullptr) {
        pg_map_->reserve(size);
        return;
    }
    robin_map_->reserve(size);
}

/**
 * @brief Size implementation
 *
 * Returns the current number of label-ID pairs stored in the
 * hash table.
 */
uint64_t
LabelRemap::Size() const {
    return compact_size_ + (pg_map_ ? pg_map_->size() : robin_map_->size());
}

/**
 * @brief InsertOrAssign implementation
 *
 * Inserts a new label-ID pair or updates the existing ID if
 * the label already exists. Uses direct indexing operator.
 */
void
LabelRemap::InsertOrAssign(LabelType label, InnerIdType inner_id) {
    if (InDomain(label)) {
        InsertCompact(static_cast<InnerIdType>(label), inner_id, true);
        return;
    }
    if (pg_map_ != nullptr) {
        (*pg_map_)[label] = inner_id;
        return;
    }
    (*robin_map_)[label] = inner_id;
}

/**
 * @brief Emplace implementation
 *
 * Inserts a new label-ID pair only if the label does not exist.
 * Does not update existing mappings.
 */
void
LabelRemap::Emplace(LabelType label, InnerIdType inner_id) {
    if (InDomain(label)) {
        InsertCompact(static_cast<InnerIdType>(label), inner_id, false);
        return;
    }
    if (pg_map_ != nullptr) {
        pg_map_->emplace(label, inner_id);
        return;
    }
    robin_map_->emplace(label, inner_id);
}

/**
 * @brief Erase implementation
 *
 * Removes the mapping for the specified label. Returns true
 * if the label was found and removed, false otherwise.
 */
bool
LabelRemap::Erase(LabelType label) {
    if (InDomain(label)) {
        if (ids_.empty()) {
            if (static_cast<uint64_t>(label) >= compact_size_) {
                return false;
            }
            if (static_cast<uint64_t>(label) + 1 == compact_size_) {
                --compact_size_;
                return true;
            }
            Materialize();
        }
        auto& current = ids_[label];
        if (current == kMissing) {
            return false;
        }
        if (current != label) {
            --non_identity_;
        }
        current = kMissing;
        --compact_size_;
        return true;
    }
    if (pg_map_ != nullptr) {
        return pg_map_->erase(label) > 0;
    }
    return robin_map_->erase(label) > 0;
}

/**
 * @brief Find implementation
 *
 * Searches for the specified label and returns the associated
 * internal ID if found. Returns false if the label is not found.
 */
bool
LabelRemap::Find(LabelType label, InnerIdType& inner_id) const {
    if (InDomain(label)) {
        if (ids_.empty()) {
            if (static_cast<uint64_t>(label) >= compact_size_) {
                return false;
            }
            inner_id = static_cast<InnerIdType>(label);
        } else {
            if (ids_[label] == kMissing) {
                return false;
            }
            inner_id = ids_[label];
        }
        return true;
    }
    if (pg_map_ != nullptr) {
        const auto iter = pg_map_->find(label);
        if (iter == pg_map_->end()) {
            return false;
        }
        inner_id = iter->second;
        return true;
    }

    const auto iter = robin_map_->find(label);
    if (iter == robin_map_->end()) {
        return false;
    }
    inner_id = iter->second;
    return true;
}

}  // namespace vsag
