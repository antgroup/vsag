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

#include <new>

#include "hgraph.h"  // IWYU pragma: keep
#include "impl/pruning_strategy.h"
#include "utils/util_functions.h"

namespace vsag {

uint32_t
HGraph::Remove(const std::vector<int64_t>& ids, RemoveMode mode) {
    auto d2_guard = lock_d2_mutation();
    uint32_t delete_count = 0;
    if (mode == RemoveMode::MARK_REMOVE) {
        std::unique_lock<std::mutex> mci_mutation_lock(this->mci_mutation_mutex_, std::defer_lock);
        if (this->mci_parameters_.enabled) {
            mci_mutation_lock.lock();
        }

        Vector<InnerIdType> removed_inner_ids(this->allocator_);
        {
            std::scoped_lock label_lock(this->label_lookup_mutex_);
            if (this->mci_parameters_.enabled) {
                removed_inner_ids.reserve(ids.size());
                for (auto label : ids) {
                    auto [found, inner_id] = this->label_table_->TryGetIdByLabel(label);
                    if (found) {
                        removed_inner_ids.push_back(inner_id);
                    }
                }
                std::sort(removed_inner_ids.begin(), removed_inner_ids.end());
                removed_inner_ids.erase(
                    std::unique(removed_inner_ids.begin(), removed_inner_ids.end()),
                    removed_inner_ids.end());
            }
            if (not removed_inner_ids.empty()) {
                this->mci_cliques_->MarkUnavailable();
            }
            delete_count = this->label_table_->MarkRemove(ids);
        }
        delete_count_ += delete_count;
        if (not removed_inner_ids.empty()) {
            this->remove_from_mci(removed_inner_ids);
            this->maybe_compact_mci(delete_count);
            this->mci_cliques_->MarkAvailable(this->total_count_.load());
            // Same as Add: invalidate instead of paying the O(total) breakdown per call.
            this->mark_memory_usage_dirty();
        }
        return delete_count;
    }

    if (mode == RemoveMode::FORCE_REMOVE) {
        if (this->rabitq_fused_datacell_ != nullptr) {
            throw VsagException(
                ErrorType::UNSUPPORTED_INDEX_OPERATION,
                "fused RaBitQ HGraph without neighbor versions does not support force remove");
        }
        CHECK_ARGUMENT(this->support_force_remove(),
                       "force remove requires index_param.support_force_remove to be true");
        if (this->mci_parameters_.enabled) {
            return this->force_remove_with_mci(ids);
        }
        // Commit-before-destroy, under the exclusive mutation lock: an Add or
        // UpdateVector holding only the shared force-remove lock can arm a
        // deferred precise write AFTER a pre-lock flush and BEFORE removal
        // starts - with build_by_base that deferred row is what move_id later
        // reads through FixedLayout::Acquire. Acquire the exclusive
        // force_remove_mutex_ FIRST so no writer can commit a new pending
        // record behind this flush, then drain the deferred writes while
        // every label and code row is still intact. A deferred ENOSPC/EIO
        // latches here instead of halfway through the removal. In-memory and
        // already-committed stores no-op.
        std::unique_lock<std::shared_mutex> wlock(this->force_remove_mutex_);
        {
            std::shared_lock<std::shared_mutex> codes_lock(this->persistent_codes_mutex_);
            if (this->basic_flatten_codes_ != nullptr) {
                this->basic_flatten_codes_->Flush();
            }
            if (this->high_precise_codes_ != nullptr) {
                this->high_precise_codes_->Flush();
            }
            if (this->raw_vector_ != nullptr) {
                this->raw_vector_->Flush();
            }
        }
        for (const auto& id : ids) {
            delete_count += this->force_remove_one(id);
        }
        if (delete_count != 0) {
            try {
                this->shrink_to_fit();
            } catch (const VsagException& e) {
                if (e.error_.type != ErrorType::NO_ENOUGH_MEMORY) {
                    throw;
                }
                // Deletion has already completed; compaction is best effort when memory is exhausted.
            } catch (const std::bad_alloc&) {  // NOLINT(bugprone-empty-catch)
                // Cleanup must preserve the primary result or exception.
                // SafeAllocator reports failed storage shrinking as std::bad_alloc.
            }
        }
        return delete_count;
    }

    throw VsagException(ErrorType::INVALID_ARGUMENT, "RemoveMode not supported");
}

void
HGraph::find_new_entry_point() {
    bool find_new_ep = false;
    auto inner_id = this->entry_point_id_;
    while (not route_graphs_.empty()) {
        auto& upper_graph = route_graphs_.back();
        Vector<InnerIdType> neighbors(allocator_);
        upper_graph->GetNeighbors(this->entry_point_id_, neighbors);
        for (const auto& nb_id : neighbors) {
            if (inner_id == nb_id or nb_id >= this->total_count_.load() or
                this->label_table_->IsRemoved(nb_id)) {
                continue;
            }
            this->entry_point_id_ = nb_id;
            find_new_ep = true;
            break;
        }
        if (find_new_ep) {
            break;
        }
        route_graphs_.pop_back();
    }
    if (not find_new_ep and this->bottom_graph_ != nullptr and
        this->bottom_graph_->TotalCount() > 0) {
        const auto total = this->total_count_.load();
        auto fallback = LabelTable::INVALID_ID;
        for (InnerIdType candidate = 0; candidate < total; ++candidate) {
            if (candidate != inner_id and this->bottom_graph_->CheckIdExists(candidate)) {
                fallback = candidate;
                if (not this->label_table_->IsRemoved(candidate)) {
                    this->entry_point_id_ = candidate;
                    return;
                }
            }
        }
        // If only marked slots remain, retain a physical navigation entry for later Add.
        // Search filters tombstones from results; INVALID is only valid for an empty graph.
        if (fallback != LabelTable::INVALID_ID) {
            this->entry_point_id_ = fallback;
        }
    }
}

void
HGraph::graph_force_remove_one(const InnerIdType& inner_id,
                               const FlattenInterfacePtr& flatten,
                               const GraphInterfacePtr& graph) {
    Vector<InnerIdType> forward_neighbors(allocator_);
    graph->GetNeighbors(inner_id, forward_neighbors);
    Vector<InnerIdType> reverse_neighbors(allocator_);
    graph->GetIncomingNeighbors(inner_id, reverse_neighbors);
    if (forward_neighbors.empty() && reverse_neighbors.empty()) {
        return;
    }

    UnorderedSet<InnerIdType> affected_nodes(allocator_);
    auto current_count = this->total_count_.load();
    for (const auto& n : forward_neighbors) {
        if (n < current_count) {
            affected_nodes.insert(n);
        }
    }
    for (const auto& n : reverse_neighbors) {
        if (n < current_count) {
            affected_nodes.insert(n);
        }
    }

    auto max_degree = graph->MaximumDegree();

    for (const auto& neighbor : affected_nodes) {
        LockGuard lock(neighbors_mutex_, neighbor);

        Vector<InnerIdType> neighbors_of_neighbor(allocator_);
        graph->GetNeighbors(neighbor, neighbors_of_neighbor);

        UnorderedSet<InnerIdType> candidate_set(allocator_);
        for (const auto& nb : neighbors_of_neighbor) {
            if (nb != inner_id) {
                candidate_set.insert(nb);
            }
        }
        for (const auto& nb : forward_neighbors) {
            if (nb != inner_id && nb != neighbor) {
                candidate_set.insert(nb);
            }
        }

        Vector<InnerIdType> candidate_list(allocator_);
        auto current_count = this->total_count_.load();
        for (const auto& candidate : candidate_set) {
            if (candidate < current_count) {
                candidate_list.emplace_back(candidate);
            }
        }

        select_edges_by_heuristic(
            candidate_list, neighbor, max_degree, flatten, allocator_, alpha_);

        graph->InsertNeighborsById(neighbor, candidate_list);
    }

    Vector<InnerIdType> empty_neighbor(allocator_);
    graph->InsertNeighborsById(inner_id, empty_neighbor);
    // Drain the cleared adjacency before retiring the label. Otherwise a non-tail
    // move can first surface this write failure while reading the destination.
    graph->Flush();
}

void
HGraph::move_id(InnerIdType from, InnerIdType to) {
    const auto source = pending_code_writes_.find(from);
    const uint8_t source_pending = source == pending_code_writes_.end() ? 0 : source->second;
    // Allocate metadata before touching storage. A throwing Move may have written part of
    // its destination; only that storage becomes unknown, not every source-pending bit.
    auto& destination_pending = pending_code_writes_[to];
    auto move_codes = [&](const FlattenInterfacePtr& codes, uint8_t mask) {
        destination_pending |= mask;
        codes->Move(from, to);
        // Commit the moved store BEFORE clearing its pending bit and before
        // any graph edge or label redirect is published. With lazy fdatasync
        // the relocation write at `to` can be deferred: keeping the bit set
        // until the commit succeeds preserves the original eager-failure
        // contract (the write used to fail inside Move itself while the bit
        // was armed), so a deferred writeback error leaves the bit on and
        // the pending-codes re-read later re-reports it, instead of
        // stranding the surviving label at a replacement whose writeback can
        // fail after the graph links and the label were already moved.
        codes->Flush();
        destination_pending = (destination_pending & ~mask) | (source_pending & mask);
    };
    move_codes(basic_flatten_codes_,
               BASE_CODE | (raw_vector_ == basic_flatten_codes_ ? RAW_CODE : 0));
    if (high_precise_codes_) {
        move_codes(high_precise_codes_,
                   PRECISE_CODE | (raw_vector_ == high_precise_codes_ ? RAW_CODE : 0));
    }
    if (create_new_raw_vector_ and raw_vector_ != nullptr) {
        move_codes(raw_vector_, RAW_CODE);
    }
    if (destination_pending == 0) {
        pending_code_writes_.erase(to);
    }

    if (extra_infos_) {
        extra_infos_->Move(from, to);
    }

    bottom_graph_->Move(from, to);
    for (const auto& route_graph : route_graphs_) {
        route_graph->Move(from, to);
    }

    label_table_->Move(from, to);

    if (entry_point_id_ == from) {
        entry_point_id_ = to;
    }
}

uint32_t
HGraph::force_remove_one(int64_t label) {
    InnerIdType inner_id;
    {
        std::shared_lock lock(this->label_lookup_mutex_);
        bool found = false;
        std::tie(found, inner_id) = this->label_table_->TryGetIdByLabel(label, true);
        if (not found) {
            return 0;
        }
    }
    if (inner_id == this->entry_point_id_) {
        this->find_new_entry_point();
    }

    graph_force_remove_one(inner_id, basic_flatten_codes_, bottom_graph_);

    for (const auto& route_graph : route_graphs_) {
        graph_force_remove_one(inner_id, basic_flatten_codes_, route_graph);
    }
    InnerIdType swap_id = this->total_count_.load() - 1;

    bool was_mark_removed = false;
    {
        std::unique_lock lock(this->label_lookup_mutex_);
        // After move_id (or when swap_id == inner_id so move_id is skipped),
        // entry_point_id_ may still equal the deleted inner_id when
        // find_new_entry_point failed to locate an upper-level successor.
        // Retry with the bottom graph visible now that graph state is updated.
        if (this->entry_point_id_ == inner_id and this->total_count_.load() > 1) {
            this->find_new_entry_point();
        }
        was_mark_removed = this->label_table_->IsRemoved(inner_id);
        std::unique_lock codes_lock(this->persistent_codes_mutex_);
        this->label_table_->ForceRemove(label, inner_id);
        if (swap_id != inner_id) {
            this->move_id(swap_id, inner_id);
            // Commit the relocated record before its source row is retired.
            // move_id wrote the surviving vector to its new offset; with lazy
            // fdatasync that replacement could still be sitting in the buffer
            // when shrink_to_fit truncates the tail rows (the original source
            // record). A delayed writeback failure would then leave the
            // surviving vector with no valid copy anywhere. Flushing here,
            // inside the same codes lock that serialized the move, makes the
            // replacement durable before any truncation can observe it.
            // No-op for in-memory and already-committed stores.
            if (this->basic_flatten_codes_ != nullptr) {
                this->basic_flatten_codes_->Flush();
            }
            if (this->high_precise_codes_ != nullptr) {
                this->high_precise_codes_->Flush();
            }
            if (this->raw_vector_ != nullptr) {
                this->raw_vector_->Flush();
            }
        }
        this->pending_code_writes_.erase(swap_id);
    }
    if (was_mark_removed) {
        this->delete_count_.fetch_sub(1);
    }
    {
        std::scoped_lock lock(this->global_mutex_);
        if (this->total_count_.load() == 1) {
            this->entry_point_id_ = INVALID_ENTRY_POINT;
            this->bottom_graph_->SetTotalCount(0);
            this->route_graphs_.clear();
        }
        // acq_rel: the decrement must be visible to the acquire load in
        // PublishThroughTotalCount below, which lowers the visibility mark in step.
        this->total_count_.fetch_sub(1, std::memory_order_acq_rel);
        // Removal shrinks the id range; keep the visibility mark in step so it can never
        // exceed the reserved range.
        this->PublishThroughTotalCount();
    }
    return 1;
}

void
HGraph::shrink_to_fit() {
    auto total_count = this->total_count_.load();

    basic_flatten_codes_->ShrinkToFit(total_count);
    if (high_precise_codes_) {
        high_precise_codes_->ShrinkToFit(total_count);
    }
    if (create_new_raw_vector_ and raw_vector_ != nullptr) {
        raw_vector_->ShrinkToFit(total_count);
    }
    if (extra_infos_ != nullptr) {
        extra_infos_->ShrinkToFit(total_count);
    }
    bottom_graph_->ShrinkToFit(total_count);
    for (const auto& route_graph : route_graphs_) {
        route_graph->ShrinkToFit(total_count);
    }
    label_table_->ShrinkToFit(total_count);

    this->max_capacity_.store(total_count);
}

void
HGraph::UpdateAttribute(int64_t id, const AttributeSet& new_attrs) {
    auto d2_guard = lock_d2_mutation();
    auto inner_id = this->label_table_->GetIdByLabel(id);
    this->attr_filter_index_->UpdateBitsetsByAttr(new_attrs, inner_id, 0);
}

void
HGraph::UpdateAttribute(int64_t id,
                        const AttributeSet& new_attrs,
                        const AttributeSet& origin_attrs) {
    auto d2_guard = lock_d2_mutation();
    auto inner_id = this->label_table_->GetIdByLabel(id);
    this->attr_filter_index_->UpdateBitsetsByAttr(new_attrs, inner_id, 0, origin_attrs);
}

}  // namespace vsag
