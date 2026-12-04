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

#include "clique_datacell.h"

#include <fmt/format.h>

#include <algorithm>
#include <limits>
#include <tuple>
#include <utility>

#include "common.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "utils/search_lock.h"

namespace vsag {
namespace {

template <typename T>
uint64_t
capacity_bytes(const Vector<T>& values) noexcept {
    return values.capacity() * sizeof(T);
}

// Account for the actual allocation, including a resize that succeeds before a
// stream read throws. The row must remain in place until this guard is destroyed.
struct row_capacity_change {
    row_capacity_change(uint64_t& bytes, const Vector<InnerIdType>& row)
        : bytes(bytes), row(row), before(capacity_bytes(row)) {
    }

    ~row_capacity_change() {
        bytes = bytes - before + capacity_bytes(row);
    }

    uint64_t& bytes;
    const Vector<InnerIdType>& row;
    const uint64_t before;
};

void
append_membership(Vector<InnerIdType>& row, InnerIdType value, uint64_t& row_bytes) {
    row_capacity_change change(row_bytes, row);
    row.push_back(value);
}

void
write_nested_vector(StreamWriter& writer, const Vector<Vector<InnerIdType>>& values) {
    StreamWriter::WriteObj(writer, static_cast<uint64_t>(values.size()));
    for (const auto& row : values) {
        StreamWriter::WriteVector(writer, row);
    }
}

void
read_nested_vector(StreamReader& reader,
                   Vector<Vector<InnerIdType>>& values,
                   Allocator* allocator,
                   uint64_t& row_bytes) {
    uint64_t size = 0;
    StreamReader::ReadObj(reader, size);
    for (const auto& row : values) {
        row_bytes -= capacity_bytes(row);
    }
    values.clear();
    values.reserve(size);
    for (uint64_t i = 0; i < size; ++i) {
        values.emplace_back(allocator);
        row_capacity_change change(row_bytes, values.back());
        StreamReader::ReadVector(reader, values.back());
    }
}

}  // namespace

// Publish the correct total before releasing the write lock, including early
// returns and partially completed mutations. Updating the fixed outer vectors
// is constant work; changes to individual row payloads are recorded at the write.
struct CliqueDataCell::CapacityMutation {
    explicit CapacityMutation(CliqueDataCell& cell) : cell(cell), lock(cell.mutex_) {
    }

    ~CapacityMutation() {
        cell.refresh_memory_usage_unlocked();
    }

    CliqueDataCell& cell;
    std::unique_lock<std::shared_mutex> lock;
};

CliqueDataCell::CliqueDataCell(Allocator* allocator)
    : allocator_(allocator),
      p_maxc_(allocator),
      maxcs_(allocator),
      p_node_to_cid_(allocator),
      node_to_cids_(allocator),
      delta_cliques_(allocator),
      delta_clique_extra_(allocator),
      delta_node_to_cids_(allocator),
      inactive_nodes_(allocator),
      retired_cliques_(allocator),
      live_large_memberships_(allocator),
      clique_growth_(allocator),
      retirement_empty_cliques_(allocator) {
    p_maxc_.push_back(0);
    p_node_to_cid_.push_back(0);
    refresh_memory_usage_unlocked();
}

void
CliqueDataCell::Clear(uint64_t total) {
    CapacityMutation mutation(*this);
    retirement_degree_.reset();
    preserve_entrance_order_ = false;
    clique_growth_.clear();
    needs_compaction_ = true;
    p_maxc_.clear();
    maxcs_.clear();
    p_node_to_cid_.clear();
    node_to_cids_.clear();
    p_maxc_.push_back(0);
    p_node_to_cid_.assign(total + 1, 0);
    total_clique_count_ = 0;
    active_clique_count_ = 0;
    inactive_node_count_ = 0;
    retired_clique_count_ = 0;
    reset_delta_unlocked(total);
    inactive_nodes_.assign(total, 0);
    retired_cliques_.clear();
    needs_compaction_ = false;
    available_total_.store(0, std::memory_order_release);
}

void
CliqueDataCell::Assign(Vector<InnerIdType>&& p_maxc,
                       Vector<InnerIdType>&& maxcs,
                       Vector<InnerIdType>&& p_node_to_cid,
                       Vector<InnerIdType>&& node_to_cids,
                       uint64_t total) {
    CapacityMutation mutation(*this);
    retirement_degree_.reset();
    preserve_entrance_order_ = false;
    clique_growth_.clear();
    needs_compaction_ = true;
    p_maxc_ = std::move(p_maxc);
    maxcs_ = std::move(maxcs);
    p_node_to_cid_ = std::move(p_node_to_cid);
    node_to_cids_ = std::move(node_to_cids);
    total_clique_count_ = p_maxc_.empty() ? 0 : p_maxc_.size() - 1;
    active_clique_count_ = total_clique_count_;
    inactive_node_count_ = 0;
    retired_clique_count_ = 0;
    reset_delta_unlocked(total);
    inactive_nodes_.assign(total, 0);
    retired_cliques_.assign(total_clique_count_, 0);
    validate(total);
    // Assign may contain empty CSR rows; Flush must still be able to discard them.
    needs_compaction_ = std::adjacent_find(p_maxc_.begin(), p_maxc_.end()) != p_maxc_.end();
    available_total_.store(total, std::memory_order_release);
}

void
CliqueDataCell::reset_delta_unlocked(uint64_t total) {
    delta_cliques_.clear();
    delta_clique_extra_.clear();
    delta_node_to_cids_.clear();
    delta_row_bytes_ = 0;
    delta_clique_extra_.resize(total_clique_count_, Vector<InnerIdType>(allocator_));
    delta_node_to_cids_.reserve(total);
    for (uint64_t i = 0; i < total; ++i) {
        delta_node_to_cids_.emplace_back(allocator_);
    }
}

void
CliqueDataCell::Flush(uint64_t total) {
    CapacityMutation mutation(*this);
    CHECK_ARGUMENT(delta_node_to_cids_.size() == total, "cannot flush an incomplete MCI companion");
    if (needs_compaction_) {
        compact_unlocked(total, nullptr);
    }
}

uint64_t
CliqueDataCell::RetireRedundantCliques(uint64_t total, uint64_t degree_target) {
    CapacityMutation mutation(*this);
    CHECK_ARGUMENT(delta_node_to_cids_.size() == total, "cannot retire from an incomplete MCI");
    if (active_clique_count_ == 0 or degree_target >= total) {
        return 0;
    }
    Vector<InnerIdType> retained_clique_ids(allocator_);
    const auto retired =
        select_redundant_cliques_unlocked(total, degree_target, retained_clique_ids);
    if (retired != 0) {
        compact_unlocked(total, nullptr, &retained_clique_ids);
    }
    return retired;
}

void
CliqueDataCell::retirement_candidates_unlocked(uint64_t total,
                                               uint64_t degree_target,
                                               bool rebuild,
                                               Vector<InnerIdType>& candidates,
                                               Vector<InnerIdType>& members) {
    const auto count = total_logical_clique_count_unlocked();
    if (rebuild) {
        live_large_memberships_.assign(total, 0);
        retirement_empty_cliques_.clear();
        retirement_has_large_ = false;
    } else {
        live_large_memberships_.resize(total, 0);
    }

    auto gain = [&](InnerIdType id) {
        // An old small clique can lose its blocker at 0 -> 1; an old large one at 1 -> 2.
        // Higher counts cannot unblock a previously required clique.
        if (live_large_memberships_[id]++ < 2 and not rebuild) {
            collect_node_clique_ids_unlocked(id, candidates);
        }
    };
    if (not rebuild) {
        std::sort(clique_growth_.begin(), clique_growth_.end(), [](const auto& a, const auto& b) {
            return std::tie(a.cid, a.previous_size) < std::tie(b.cid, b.previous_size);
        });
        for (uint64_t i = 0; i < clique_growth_.size();) {
            const auto first = i;
            const auto cid = clique_growth_[i].cid;
            while (i < clique_growth_.size() and clique_growth_[i].cid == cid) {
                ++i;
            }
            candidates.push_back(cid);
            if (clique_growth_[first].previous_size > degree_target) {
                // The old members already contributed. Only new members gained a certificate.
                for (auto j = first; j < i; ++j) {
                    gain(clique_growth_[j].node);
                }
            } else if (clique_growth_[i - 1].previous_size >= degree_target) {
                // This row crossed the threshold once. Count its final live row exactly once.
                retirement_has_large_ = true;
                for_each_live_member_unlocked(cid, [&](InnerIdType id, bool) { gain(id); });
            }
        }
    }
    for (auto cid = rebuild ? uint64_t{0} : retirement_known_cliques_; cid < count; ++cid) {
        if (is_clique_retired_unlocked(cid)) {
            continue;
        }
        members.clear();
        get_clique_members_unlocked(cid, members);
        if (members.empty()) {
            // The full rule leaves empty rows alone until there is at least one large clique.
            retirement_empty_cliques_.push_back(cid);
            continue;
        }
        candidates.push_back(cid);
        if (members.size() > degree_target) {
            retirement_has_large_ = true;
            for (auto id : members) {
                gain(id);
            }
        }
    }
    if (retirement_has_large_) {
        candidates.insert(
            candidates.end(), retirement_empty_cliques_.begin(), retirement_empty_cliques_.end());
        retirement_empty_cliques_.clear();
    }
}

uint64_t
CliqueDataCell::RetireRedundantCliquesIncremental(uint64_t total, uint64_t degree_target) {
    CapacityMutation mutation(*this);
    CHECK_ARGUMENT(delta_node_to_cids_.size() == total, "cannot retire from an incomplete MCI");
    preserve_entrance_order_ = true;
    if (degree_target >= total) {
        retirement_degree_.reset();
        clique_growth_.clear();
        return 0;
    }
    const bool rebuild = retirement_degree_ != degree_target;
    // Preparing the plan may allocate after updating transient counts. On failure, no logical
    // retirement has been published. The next call reconstructs counts from the live graph.
    retirement_degree_.reset();
    Vector<InnerIdType> candidates(allocator_);
    Vector<InnerIdType> members(allocator_);
    retirement_candidates_unlocked(total, degree_target, rebuild, candidates, members);
    uint64_t retired = 0;
    if (retirement_has_large_) {
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        for (auto cid : candidates) {
            members.clear();
            get_clique_members_unlocked(cid, members);
            const bool large = members.size() > degree_target;
            if (std::any_of(members.begin(), members.end(), [&](InnerIdType id) {
                    return live_large_memberships_[id] <= (large ? 1U : 0U);
                })) {
                continue;
            }
            // Removing a certificate can only protect more old cliques. It never causes a
            // previously blocked, unscheduled clique to become removable.
            if (large) {
                for (auto id : members) {
                    --live_large_memberships_[id];
                }
            }
            candidates[retired++] = cid;
        }
    }
    for (uint64_t i = 0; i < retired; ++i) {
        retired_cliques_[candidates[i]] = 1;
    }
    active_clique_count_ -= retired;
    retired_clique_count_ += retired;
    needs_compaction_ |= retired != 0;
    retirement_degree_ = degree_target;
    retirement_known_cliques_ = total_logical_clique_count_unlocked();
    clique_growth_.clear();
    // A failed optional reclamation leaves the completed logical retirement published.
    if (retired_clique_count_ >= 4096 and retired_clique_count_ >= active_clique_count_) {
        try {
            compact_unlocked(total, nullptr);
        } catch (const std::bad_alloc&) {
            logger::warn("MCI retired clique compaction deferred: allocation failed");
        } catch (const VsagException& e) {
            if (e.error_.type != ErrorType::NO_ENOUGH_MEMORY) {
                throw;
            }
            logger::warn("MCI retired clique compaction deferred: allocation failed");
        }
    }
    return retired;
}

uint64_t
CliqueDataCell::select_redundant_cliques_unlocked(uint64_t total,
                                                  uint64_t degree_target,
                                                  Vector<InnerIdType>& retained_clique_ids) const {
    const auto count = total_logical_clique_count_unlocked();
    Vector<InnerIdType> large_memberships(total, 0, allocator_);
    Vector<InnerIdType> row(allocator_);
    bool has_large_clique = false;
    for (uint64_t cid = 0; cid < count; ++cid) {
        row.clear();
        get_clique_members_unlocked(static_cast<InnerIdType>(cid), row);
        if (row.size() > degree_target) {
            has_large_clique = true;
            for (auto id : row) {
                ++large_memberships[id];
            }
        }
    }
    if (not has_large_clique) {
        return 0;
    }

    constexpr auto removed = std::numeric_limits<InnerIdType>::max();
    retained_clique_ids.assign(count, removed);
    uint64_t retired = 0;
    InnerIdType next_id = 0;
    for (uint64_t cid = 0; cid < count; ++cid) {
        if (is_clique_retired_unlocked(static_cast<InnerIdType>(cid))) {
            continue;
        }
        row.clear();
        get_clique_members_unlocked(static_cast<InnerIdType>(cid), row);
        const bool large = row.size() > degree_target;
        // Removing a large clique costs each member one certificate. A small clique costs
        // none, but a node that never had a certificate must retain every original entrance.
        const bool required = std::any_of(row.begin(), row.end(), [&](auto id) {
            return large_memberships[id] <= (large ? 1U : 0U);
        });
        if (required) {
            CHECK_ARGUMENT(next_id != removed, "MCI CSR clique count exceeds ID capacity");
            retained_clique_ids[cid] = next_id++;
        } else {
            ++retired;
            if (large) {
                for (auto id : row) {
                    --large_memberships[id];
                }
            }
        }
    }
    return retired;
}

void
CliqueDataCell::RemapNodes(const Vector<InnerIdType>& old_to_new, uint64_t total) {
    CapacityMutation mutation(*this);
    // Callers commit the deletion batch before moving any slot: CommitDelete sizes inactive_nodes_
    // for the pre-compaction slot space, which is exactly the domain old_to_new is built for.
    CHECK_ARGUMENT(old_to_new.size() == inactive_nodes_.size(), "invalid MCI remap size");
    compact_unlocked(total, &old_to_new);
    available_total_.store(0, std::memory_order_release);
}

Vector<InnerIdType>
CliqueDataCell::GetInactiveNodeIds() const {
    auto lock = make_search_read_lock(mutex_);
    Vector<InnerIdType> ids(allocator_);
    ids.reserve(inactive_node_count_);
    for (uint64_t id = 0; id < inactive_nodes_.size(); ++id) {
        if (inactive_nodes_[id] != 0) {
            ids.push_back(static_cast<InnerIdType>(id));
        }
    }
    return ids;
}

void
CliqueDataCell::compact_unlocked(uint64_t total,
                                 const Vector<InnerIdType>* old_to_new,
                                 const Vector<InnerIdType>* retained_clique_ids) {
    // An ordinary flush can retain the fixed-point counts if all original mutations have
    // already been incorporated. The only change is a dense renumbering of surviving CIDs.
    const bool keep_counts = retirement_degree_.has_value() and old_to_new == nullptr and
                             retained_clique_ids == nullptr and clique_growth_.empty() and
                             retirement_known_cliques_ == total_logical_clique_count_unlocked();
    constexpr auto removed = std::numeric_limits<InnerIdType>::max();
    Vector<InnerIdType> clique_remap(allocator_);
    const bool remap_entrances =
        preserve_entrance_order_ and old_to_new == nullptr and retained_clique_ids == nullptr;
    if (remap_entrances) {
        clique_remap.assign(total_logical_clique_count_unlocked(), removed);
    }
    Vector<uint8_t> new_inactive(allocator_);
    uint64_t inactive_count = 0;
    if (old_to_new != nullptr) {
        new_inactive.assign(total, 0);
        Vector<uint8_t> seen(total, 0, allocator_);
        uint64_t mapped_count = 0;
        for (uint64_t old_id = 0; old_id < old_to_new->size(); ++old_id) {
            const auto id = (*old_to_new)[old_id];
            if (id == std::numeric_limits<InnerIdType>::max()) {
                continue;
            }
            CHECK_ARGUMENT(id < total, "MCI remapped node exceeds total");
            CHECK_ARGUMENT(seen[id] == 0, "duplicate MCI remapped node");
            seen[id] = 1;
            ++mapped_count;
            new_inactive[id] = inactive_nodes_[old_id];
            inactive_count += static_cast<uint64_t>(new_inactive[id] != 0);
        }
        CHECK_ARGUMENT(mapped_count == total, "incomplete MCI node permutation");
    }
    Vector<InnerIdType> offsets(allocator_);
    Vector<InnerIdType> members(allocator_);
    Vector<InnerIdType> inverse_offsets(total + 1, 0, allocator_);
    offsets.push_back(0);
    Vector<InnerIdType> row(allocator_);
    for (uint64_t cid = 0; cid < total_logical_clique_count_unlocked(); ++cid) {
        if (retained_clique_ids != nullptr and
            (*retained_clique_ids)[cid] == std::numeric_limits<InnerIdType>::max()) {
            continue;
        }
        row.clear();
        get_clique_members_unlocked(static_cast<InnerIdType>(cid), row);
        if (old_to_new != nullptr) {
            uint64_t live_count = 0;
            for (auto id : row) {
                const auto mapped = (*old_to_new)[id];
                if (mapped != std::numeric_limits<InnerIdType>::max()) {
                    row[live_count++] = mapped;
                }
            }
            row.resize(live_count);
        }
        if (row.empty()) {
            continue;
        }
        if (remap_entrances) {
            clique_remap[cid] = static_cast<InnerIdType>(offsets.size() - 1);
        }
        CHECK_ARGUMENT(members.size() + row.size() <= std::numeric_limits<InnerIdType>::max(),
                       "MCI CSR memberships exceed offset capacity");
        members.insert(members.end(), row.begin(), row.end());
        offsets.push_back(static_cast<InnerIdType>(members.size()));
        for (auto id : row) {
            ++inverse_offsets[id + 1];
        }
    }
    for (uint64_t id = 0; id < total; ++id) {
        inverse_offsets[id + 1] += inverse_offsets[id];
    }
    Vector<InnerIdType> inverse(allocator_);
    const auto count = offsets.size() - 1;
    if (retained_clique_ids != nullptr or remap_entrances) {
        const auto& mapping = retained_clique_ids != nullptr ? *retained_clique_ids : clique_remap;
        // A Build may assign a per-node activation order. Filter and remap the original
        // base and delta reverse rows in that order when retiring whole cliques.
        inverse.reserve(members.size());
        for (uint64_t id = 0; id < total; ++id) {
            row.clear();
            collect_node_clique_ids_unlocked(static_cast<InnerIdType>(id), row);
            for (auto cid : row) {
                const auto mapped = mapping[cid];
                if (mapped != removed) {
                    inverse.push_back(mapped);
                }
            }
            CHECK_ARGUMENT(inverse.size() == inverse_offsets[id + 1],
                           "inconsistent MCI reverse memberships during retirement");
        }
    } else {
        inverse.resize(members.size());
        Vector<InnerIdType> cursor(inverse_offsets, allocator_);
        for (uint64_t cid = 0; cid < count; ++cid) {
            for (auto offset = offsets[cid]; offset < offsets[cid + 1]; ++offset) {
                inverse[cursor[members[offset]]++] = static_cast<InnerIdType>(cid);
            }
        }
    }
    // Allocate every replacement before publishing, so allocation failure leaves the index intact.
    Vector<Vector<InnerIdType>> new_delta(allocator_);
    Vector<Vector<InnerIdType>> new_extra(count, Vector<InnerIdType>(allocator_), allocator_);
    Vector<Vector<InnerIdType>> new_node_delta(total, Vector<InnerIdType>(allocator_), allocator_);
    Vector<uint8_t> new_retired(count, 0, allocator_);
    // Flush/RemapNodes hold mutex_ exclusively across all swaps. Search views pin the
    // same mutex in shared mode, so no reader can observe a partially replaced generation.
    p_maxc_.swap(offsets);
    maxcs_.swap(members);
    p_node_to_cid_.swap(inverse_offsets);
    node_to_cids_.swap(inverse);
    delta_cliques_.swap(new_delta);
    delta_clique_extra_.swap(new_extra);
    delta_node_to_cids_.swap(new_node_delta);
    delta_row_bytes_ = 0;  // All replacement delta rows are empty.
    retired_cliques_.swap(new_retired);
    total_clique_count_ = count;
    active_clique_count_ = count;
    retired_clique_count_ = 0;
    if (old_to_new != nullptr) {
        inactive_nodes_.swap(new_inactive);
        inactive_node_count_ = inactive_count;
    }
    // Plain Flush keeps the inactive mask; physical compaction remaps surviving tombstones.
    needs_compaction_ = false;
    retirement_empty_cliques_.clear();
    clique_growth_.clear();
    retirement_known_cliques_ = count;
    if (not keep_counts) {
        retirement_degree_.reset();
    }
}

void
CliqueDataCell::ensure_delta_node_rows_unlocked(uint64_t total) {
    while (delta_node_to_cids_.size() < total) {
        needs_compaction_ = true;
        delta_node_to_cids_.emplace_back(allocator_);
    }
    if (delta_clique_extra_.size() < total_clique_count_) {
        needs_compaction_ = true;
        delta_clique_extra_.resize(total_clique_count_, Vector<InnerIdType>(allocator_));
    }
    if (inactive_nodes_.size() < total) {
        needs_compaction_ = true;
        inactive_nodes_.resize(total, 0);
    }
    const auto logical_count = total_logical_clique_count_unlocked();
    if (retired_cliques_.size() < logical_count) {
        needs_compaction_ = true;
        retired_cliques_.resize(logical_count, 0);
    }
}

void
CliqueDataCell::MarkUnavailable() {
    // Stop new search views; already-pinned views remain protected by mutex_.
    available_total_.store(0, std::memory_order_release);
}

void
CliqueDataCell::MarkAvailable(uint64_t total) {
    // Structural writes have finished under the exclusive lock. Pin only for validation;
    // publishing the atomic is safe alongside readers and does not mutate CSR/delta storage.
    auto lock = make_search_read_lock(mutex_);
    CHECK_ARGUMENT(delta_node_to_cids_.size() == total,
                   "cannot publish an incomplete MCI companion");
    available_total_.store(total, std::memory_order_release);
}

bool
CliqueDataCell::HasCliqueIndex(uint64_t total) const {
    auto lock = make_search_read_lock(mutex_);
    if (available_total_.load(std::memory_order_acquire) != total or
        p_maxc_.size() != total_clique_count_ + 1 or p_node_to_cid_.size() > total + 1 or
        delta_node_to_cids_.size() != total) {
        return false;
    }
    return active_clique_count_ > 0;
}

uint64_t
CliqueDataCell::TotalLogicalCliqueCount() const {
    auto lock = make_search_read_lock(mutex_);
    return total_logical_clique_count_unlocked();
}

uint64_t
CliqueDataCell::total_logical_clique_count_unlocked() const {
    return total_clique_count_ + delta_cliques_.size();
}

bool
CliqueDataCell::is_node_inactive_unlocked(InnerIdType node_id) const {
    return node_id < inactive_nodes_.size() and inactive_nodes_[node_id] != 0;
}

bool
CliqueDataCell::is_clique_retired_unlocked(InnerIdType clique_id) const {
    return clique_id < retired_cliques_.size() and retired_cliques_[clique_id] != 0;
}

void
CliqueDataCell::collect_node_clique_ids_unlocked(InnerIdType node_id,
                                                 Vector<InnerIdType>& clique_ids) const {
    if (is_node_inactive_unlocked(node_id)) {
        return;
    }
    const auto logical_count = total_logical_clique_count_unlocked();
    if (node_id + 1 < p_node_to_cid_.size()) {
        const auto begin = p_node_to_cid_[node_id];
        const auto end = p_node_to_cid_[node_id + 1];
        for (auto offset = begin; offset < end; ++offset) {
            const auto cid = node_to_cids_[offset];
            if (cid < logical_count and not is_clique_retired_unlocked(cid)) {
                clique_ids.push_back(cid);
            }
        }
    }
    if (node_id < delta_node_to_cids_.size()) {
        for (auto cid : delta_node_to_cids_[node_id]) {
            if (cid < logical_count and not is_clique_retired_unlocked(cid)) {
                clique_ids.push_back(cid);
            }
        }
    }
}

void
CliqueDataCell::CollectNodeCliqueIds(InnerIdType node_id, Vector<InnerIdType>& clique_ids) const {
    auto lock = make_search_read_lock(mutex_);
    collect_node_clique_ids_unlocked(node_id, clique_ids);
}

void
CliqueDataCell::get_clique_members_unlocked(InnerIdType clique_id,
                                            Vector<InnerIdType>& members) const {
    for_each_live_member_unlocked(clique_id, [&](InnerIdType id, bool) { members.push_back(id); });
}

void
CliqueDataCell::GetCliqueMembers(InnerIdType clique_id, Vector<InnerIdType>& members) const {
    auto lock = make_search_read_lock(mutex_);
    get_clique_members_unlocked(clique_id, members);
}

uint64_t
CliqueDataCell::GetCliqueMemberCount(InnerIdType clique_id) const {
    auto lock = make_search_read_lock(mutex_);
    uint64_t count = 0;
    for_each_live_member_unlocked(clique_id, [&](InnerIdType, bool) { ++count; });
    return count;
}

bool
CliqueDataCell::AppendNodeToClique(InnerIdType node_id,
                                   InnerIdType clique_id,
                                   uint64_t total,
                                   uint64_t max_members) {
    CapacityMutation mutation(*this);
    ensure_delta_node_rows_unlocked(total);
    if (clique_id >= total_logical_clique_count_unlocked() or
        node_id >= delta_node_to_cids_.size() or is_node_inactive_unlocked(node_id) or
        is_clique_retired_unlocked(clique_id)) {
        return false;
    }
    uint64_t member_count = 0;
    bool contains_node = false;
    for_each_live_member_unlocked(clique_id, [&](InnerIdType id, bool) {
        ++member_count;
        contains_node |= id == node_id;
    });
    if (member_count >= max_members or contains_node) {
        return false;
    }
    auto& node_cliques = delta_node_to_cids_[node_id];
    if (std::find(node_cliques.begin(), node_cliques.end(), clique_id) != node_cliques.end()) {
        return false;
    }
    auto& members = clique_id < total_clique_count_
                        ? delta_clique_extra_[clique_id]
                        : delta_cliques_[clique_id - total_clique_count_];
    const auto previous_entrances = node_cliques.size();
    append_membership(members, node_id, delta_row_bytes_);
    try {
        append_membership(node_cliques, clique_id, delta_row_bytes_);
        if (retirement_degree_ and clique_id < retirement_known_cliques_) {
            clique_growth_.push_back({clique_id, node_id, member_count});
        }
    } catch (...) {
        if (node_cliques.size() != previous_entrances) {
            node_cliques.pop_back();
        }
        members.pop_back();
        throw;
    }
    needs_compaction_ = true;
    return true;
}

void
CliqueDataCell::AppendNewClique(const Vector<InnerIdType>& members, uint64_t total) {
    if (members.empty()) {
        return;
    }
    CapacityMutation mutation(*this);
    ensure_delta_node_rows_unlocked(total);
    const auto new_clique_id = static_cast<InnerIdType>(total_logical_clique_count_unlocked());
    Vector<InnerIdType> normalized(allocator_);
    normalized.reserve(members.size());
    for (auto node_id : members) {
        if (node_id < total and not is_node_inactive_unlocked(node_id)) {
            normalized.push_back(node_id);
        }
    }
    std::sort(normalized.begin(), normalized.end());
    normalized.erase(std::unique(normalized.begin(), normalized.end()), normalized.end());
    if (normalized.empty()) {
        logger::debug("MCI discards a new clique with no live in-range members, input_members={}",
                      members.size());
        return;
    }
    delta_cliques_.push_back(std::move(normalized));
    delta_row_bytes_ += capacity_bytes(delta_cliques_.back());
    // Publish the complete relation, or roll back appended row sizes (capacity remains charged).
    uint64_t inserted = 0;
    try {
        for (auto node_id : delta_cliques_.back()) {
            append_membership(delta_node_to_cids_[node_id], new_clique_id, delta_row_bytes_);
            ++inserted;
        }
        retired_cliques_.push_back(0);
    } catch (...) {
        for (uint64_t i = 0; i < inserted; ++i) {
            delta_node_to_cids_[delta_cliques_.back()[i]].pop_back();
        }
        delta_row_bytes_ -= capacity_bytes(delta_cliques_.back());
        delta_cliques_.pop_back();
        throw;
    }
    ++active_clique_count_;
    needs_compaction_ = true;
}

MCIDeleteSnapshot
CliqueDataCell::PrepareDelete(const Vector<InnerIdType>& node_ids,
                              uint64_t clique_size_threshold,
                              uint64_t node_mct_threshold) const {
    auto lock = make_search_read_lock(mutex_);
    MCIDeleteSnapshot snapshot(allocator_);
    UnorderedSet<InnerIdType> deleting(allocator_);
    deleting.reserve(node_ids.size());
    for (auto node_id : node_ids) {
        if (node_id < inactive_nodes_.size() and not is_node_inactive_unlocked(node_id)) {
            deleting.insert(node_id);
            collect_node_clique_ids_unlocked(node_id, snapshot.affected_clique_ids);
        }
    }
    std::sort(snapshot.affected_clique_ids.begin(), snapshot.affected_clique_ids.end());
    snapshot.affected_clique_ids.erase(
        std::unique(snapshot.affected_clique_ids.begin(), snapshot.affected_clique_ids.end()),
        snapshot.affected_clique_ids.end());

    UnorderedSet<InnerIdType> repair_candidates(allocator_);
    Vector<InnerIdType> members(allocator_);
    for (auto clique_id : snapshot.affected_clique_ids) {
        members.clear();
        get_clique_members_unlocked(clique_id, members);
        uint64_t remaining_count = 0;
        for (auto member : members) {
            if (deleting.count(member) == 0) {
                ++remaining_count;
            }
        }
        if (remaining_count >= clique_size_threshold) {
            continue;
        }
        snapshot.retired_clique_ids.push_back(clique_id);
        for (auto member : members) {
            if (deleting.count(member) == 0) {
                repair_candidates.insert(member);
            }
        }
    }

    UnorderedSet<InnerIdType> retiring(allocator_);
    retiring.reserve(snapshot.retired_clique_ids.size());
    for (auto clique_id : snapshot.retired_clique_ids) {
        retiring.insert(clique_id);
    }
    // Project the whole batch: exclude every retiring clique together, then repair each
    // survivor only once if its remaining memberships fall below the threshold.
    Vector<InnerIdType> clique_ids(allocator_);
    for (auto node_id : repair_candidates) {
        clique_ids.clear();
        collect_node_clique_ids_unlocked(node_id, clique_ids);
        uint64_t projected_mct = 0;
        for (auto clique_id : clique_ids) {
            if (retiring.count(clique_id) == 0) {
                ++projected_mct;
            }
        }
        if (projected_mct < node_mct_threshold) {
            snapshot.repair_node_ids.push_back(node_id);
        }
    }
    std::sort(snapshot.repair_node_ids.begin(), snapshot.repair_node_ids.end());
    return snapshot;
}

void
CliqueDataCell::CommitDelete(const Vector<InnerIdType>& node_ids,
                             const Vector<InnerIdType>& retired_clique_ids,
                             uint64_t total) {
    CapacityMutation mutation(*this);
    retirement_degree_.reset();
    clique_growth_.clear();
    ensure_delta_node_rows_unlocked(total);
    for (auto node_id : node_ids) {
        if (node_id < inactive_nodes_.size() and inactive_nodes_[node_id] == 0) {
            needs_compaction_ = true;
            inactive_nodes_[node_id] = 1;
            ++inactive_node_count_;
        }
    }
    for (auto clique_id : retired_clique_ids) {
        if (clique_id < retired_cliques_.size() and retired_cliques_[clique_id] == 0) {
            needs_compaction_ = true;
            retired_cliques_[clique_id] = 1;
            --active_clique_count_;
            ++retired_clique_count_;
        }
    }
}

void
CliqueDataCell::Serialize(StreamWriter& writer) const {
    auto lock = make_search_read_lock(mutex_);
    StreamWriter::WriteVector(writer, p_maxc_);
    StreamWriter::WriteVector(writer, maxcs_);
    StreamWriter::WriteVector(writer, p_node_to_cid_);
    StreamWriter::WriteVector(writer, node_to_cids_);
    StreamWriter::WriteObj(writer, total_clique_count_);
    write_nested_vector(writer, delta_cliques_);
    write_nested_vector(writer, delta_clique_extra_);
    write_nested_vector(writer, delta_node_to_cids_);
    StreamWriter::WriteVector(writer, inactive_nodes_);
    StreamWriter::WriteVector(writer, retired_cliques_);
}

void
CliqueDataCell::Deserialize(StreamReader& reader,
                            uint64_t format_version,
                            uint64_t expected_total) {
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        format_version == 1 or format_version == 2,
        "unsupported clique datacell format version");
    CapacityMutation mutation(*this);
    retirement_degree_.reset();
    clique_growth_.clear();
    preserve_entrance_order_ = false;
    available_total_.store(std::numeric_limits<uint64_t>::max(), std::memory_order_release);
    // Keep failed/partial loads dirty; derive clean state only after validation succeeds.
    needs_compaction_ = true;
    StreamReader::ReadVector(reader, p_maxc_);
    StreamReader::ReadVector(reader, maxcs_);
    StreamReader::ReadVector(reader, p_node_to_cid_);
    StreamReader::ReadVector(reader, node_to_cids_);
    StreamReader::ReadObj(reader, total_clique_count_);
    read_nested_vector(reader, delta_cliques_, allocator_, delta_row_bytes_);
    read_nested_vector(reader, delta_clique_extra_, allocator_, delta_row_bytes_);
    read_nested_vector(reader, delta_node_to_cids_, allocator_, delta_row_bytes_);
    const auto base_total = p_node_to_cid_.empty() ? 0 : p_node_to_cid_.size() - 1;
    const auto total = std::max<uint64_t>(base_total, delta_node_to_cids_.size());
    if (expected_total != std::numeric_limits<uint64_t>::max() and total != expected_total) {
        throw VsagException(ErrorType::INVALID_BINARY,
                            "serialized MCI node count differs from HGraph node count");
    }
    if (format_version >= 2) {
        StreamReader::ReadVector(reader, inactive_nodes_);
        StreamReader::ReadVector(reader, retired_cliques_);
    } else {
        inactive_nodes_.assign(total, 0);
        retired_cliques_.assign(total_logical_clique_count_unlocked(), 0);
    }
    active_clique_count_ = 0;
    inactive_node_count_ = 0;
    retired_clique_count_ = 0;
    for (auto inactive : inactive_nodes_) {
        if (inactive != 0) {
            ++inactive_node_count_;
        }
    }
    for (auto retired : retired_cliques_) {
        if (retired == 0) {
            ++active_clique_count_;
        } else {
            ++retired_clique_count_;
        }
    }
    preserve_entrance_order_ = retired_clique_count_ != 0;
    validate(total);
    const auto has_members = [](const auto& rows) {
        return std::any_of(
            rows.begin(), rows.end(), [](const auto& row) { return not row.empty(); });
    };
    // Empty allocated delta rows and zero-filled masks do not require compaction. Retain
    // conservative compaction for tombstones and malformed member IDs, as well as real delta.
    needs_compaction_ =
        base_total != total or not delta_cliques_.empty() or inactive_node_count_ != 0 or
        retired_clique_count_ != 0 or
        std::adjacent_find(p_maxc_.begin(), p_maxc_.end()) != p_maxc_.end() or
        has_members(delta_clique_extra_) or has_members(delta_node_to_cids_) or
        std::any_of(maxcs_.begin(), maxcs_.end(), [total](auto id) { return id >= total; }) or
        std::any_of(node_to_cids_.begin(), node_to_cids_.end(), [&](auto cid) {
            return cid >= total_clique_count_;
        });
    available_total_.store(total, std::memory_order_release);
}

void
CliqueDataCell::refresh_memory_usage_unlocked() noexcept {
    memory_usage_bytes_ = sizeof(CliqueDataCell) + capacity_bytes(p_maxc_) +
                          capacity_bytes(maxcs_) + capacity_bytes(p_node_to_cid_) +
                          capacity_bytes(node_to_cids_) + capacity_bytes(delta_cliques_) +
                          capacity_bytes(delta_clique_extra_) +
                          capacity_bytes(delta_node_to_cids_) + capacity_bytes(inactive_nodes_) +
                          capacity_bytes(retired_cliques_) +
                          capacity_bytes(live_large_memberships_) + capacity_bytes(clique_growth_) +
                          capacity_bytes(retirement_empty_cliques_) + delta_row_bytes_;
}

uint64_t
CliqueDataCell::GetMemoryUsage() const {
    auto lock = make_search_read_lock(mutex_);
    return memory_usage_bytes_;
}

bool
CliqueDataCell::TryGetSearchView(uint64_t total, CliqueDataCellSearchView& view) const {
    auto lock = make_search_read_lock(mutex_);
    if (available_total_.load(std::memory_order_acquire) != total or active_clique_count_ == 0 or
        delta_node_to_cids_.size() != total or inactive_nodes_.size() != total) {
        return false;
    }
    // These counters are mutated only through the write path that also republishes
    // available_total_. An unlocked search is valid only on an immutable snapshot, so no
    // concurrent writer exists; the check below enforces the compact-CSR precondition.
    view.static_csr =
        not needs_compaction_ and inactive_node_count_ == 0 and retired_clique_count_ == 0;
    if (SearchLockScope::IsNoLock()) {
        CHECK_ARGUMENT(
            view.static_csr,
            "unlocked MCI search requires a compact immutable CSR; rebuild after mutation");
    }
    view.p_maxc = p_maxc_.data();
    view.maxcs = maxcs_.data();
    view.p_node_to_cid = p_node_to_cid_.data();
    view.node_to_cids = node_to_cids_.data();
    view.base_clique_count = total_clique_count_;
    view.base_node_count = p_node_to_cid_.size() - 1;
    view.total_clique_count = total_logical_clique_count_unlocked();
    view.total_nodes = total;
    view.delta_cliques = &delta_cliques_;
    view.delta_extra = &delta_clique_extra_;
    view.delta_node_cids = &delta_node_to_cids_;
    view.inactive_nodes = inactive_nodes_.data();
    view.retired_cliques = retired_cliques_.data();
    view.guard = std::move(lock);
    return true;
}

CliqueDataCellStats
CliqueDataCell::CollectStats(uint64_t total) const {
    auto lock = make_search_read_lock(mutex_);
    CliqueDataCellStats stats;
    stats.total_nodes = total;
    stats.base_clique_count = total_clique_count_;
    stats.delta_clique_count = delta_cliques_.size();
    stats.total_clique_count = total_clique_count_ + delta_cliques_.size();
    stats.inactive_node_count = inactive_node_count_;
    stats.retired_clique_count = retired_clique_count_;
    Vector<uint64_t> node_memberships(total, 0, allocator_);
    uint64_t active_clique_count = 0;
    for (InnerIdType clique_id = 0; clique_id < stats.total_clique_count; ++clique_id) {
        if (is_clique_retired_unlocked(clique_id)) {
            continue;
        }
        uint64_t member_count = 0;
        for_each_live_member_unlocked(clique_id, [&](InnerIdType member, bool from_base) {
            ++member_count;
            if (from_base) {
                ++stats.base_membership_count;
            } else if (clique_id < total_clique_count_) {
                ++stats.delta_extra_membership_count;
            } else {
                ++stats.delta_clique_membership_count;
            }
            if (member < node_memberships.size()) {
                ++node_memberships[member];
            }
        });
        if (member_count == 0) {
            continue;
        }
        ++active_clique_count;
        stats.max_clique_size = std::max(stats.max_clique_size, member_count);
        stats.total_membership_count += member_count;
    }
    for (uint64_t node_id = 0; node_id < node_memberships.size(); ++node_id) {
        if (is_node_inactive_unlocked(static_cast<InnerIdType>(node_id))) {
            continue;
        }
        const auto membership = node_memberships[node_id];
        if (membership > 0) {
            ++stats.covered_nodes;
        }
        stats.max_membership_per_node = std::max(stats.max_membership_per_node, membership);
    }
    if (total > 0) {
        stats.covered_node_ratio =
            static_cast<double>(stats.covered_nodes) / static_cast<double>(total);
        stats.avg_membership_per_node =
            static_cast<double>(stats.total_membership_count) / static_cast<double>(total);
    }
    if (active_clique_count > 0) {
        stats.avg_clique_size = static_cast<double>(stats.total_membership_count) /
                                static_cast<double>(active_clique_count);
    }
    // CSR rows include retired base cliques; active_clique_count measures live availability.
    stats.has_index = available_total_.load(std::memory_order_acquire) == total and
                      active_clique_count > 0 and p_maxc_.size() == total_clique_count_ + 1 and
                      p_node_to_cid_.size() <= total + 1 and delta_node_to_cids_.size() == total;
    return stats;
}

void
CliqueDataCell::validate(uint64_t total) const {
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        not p_maxc_.empty(),
        "clique datacell pMaxC must not be empty");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        not p_node_to_cid_.empty(),
        "clique datacell pNodeToCid must not be empty");
    // Live Add nodes may exist only in delta, so the base CSR can cover a shorter prefix.
    CHECK_ARGUMENT(p_node_to_cid_.size() <= total + 1,
                   fmt::format("clique datacell pNodeToCid size {} must not exceed total + 1 ({})",
                               p_node_to_cid_.size(),
                               total + 1));
    CHECK_ARGUMENT(delta_node_to_cids_.size() == total,
                   "clique datacell delta node rows size mismatch");
    CHECK_ARGUMENT(delta_clique_extra_.size() == total_clique_count_,
                   "clique datacell base clique extra rows size mismatch");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        p_maxc_.front() == 0 and p_node_to_cid_.front() == 0,
        "clique datacell CSR offsets must start from 0");
    CHECK_ARGUMENT(p_maxc_.back() == maxcs_.size(), "clique datacell pMaxC tail mismatch");
    CHECK_ARGUMENT(p_node_to_cid_.back() == node_to_cids_.size(),
                   "clique datacell pNodeToCid tail mismatch");
    CHECK_ARGUMENT(p_maxc_.size() == total_clique_count_ + 1,
                   "clique datacell pMaxC size inconsistent with clique count");
    CHECK_ARGUMENT(std::is_sorted(p_maxc_.begin(), p_maxc_.end()),
                   "clique datacell pMaxC offsets must be sorted");
    CHECK_ARGUMENT(std::is_sorted(p_node_to_cid_.begin(), p_node_to_cid_.end()),
                   "clique datacell pNodeToCid offsets must be sorted");
    CHECK_ARGUMENT(inactive_nodes_.size() == total,
                   "clique datacell inactive node mask size mismatch");
    CHECK_ARGUMENT(retired_cliques_.size() == total_logical_clique_count_unlocked(),
                   "clique datacell retired clique mask size mismatch");
}

}  // namespace vsag
