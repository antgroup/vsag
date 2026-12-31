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

#include "datacell/graph_interface_parameter.h"
#include "hgraph.h"  // IWYU pragma: keep
#include "hgraph_storage_state.h"
#include "impl/pruning_strategy.h"
#include "inner_string_params.h"
#include "utils/util_functions.h"

namespace vsag {

uint32_t
HGraph::Remove(const std::vector<int64_t>& ids, RemoveMode mode) {
    auto mci_mutation_lock = StorageState::LockMutableMCI(*this);
    const bool force = mode == RemoveMode::FORCE_REMOVE;
    const char* unsupported_reason = nullptr;
    if (force) {
        CHECK_ARGUMENT(this->support_force_remove(),
                       "force remove requires index_param.support_force_remove to be true");
        // Older non-MCI indexes accept these options. Reject physical ID moves here
        // so those indexes can still load, search and mark labels for deletion.
        const auto config = std::dynamic_pointer_cast<HGraphParameter>(create_param_ptr_);
        if (config->bottom_graph_param->graph_storage_type_ !=
            GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT) {
            unsupported_reason = "force remove requires a flat graph";
        } else if (this->use_attribute_filter_) {
            unsupported_reason = "force remove cannot remap attribute storage";
        } else if (this->support_duplicate_) {
            unsupported_reason = "force remove cannot remap duplicate groups";
        }
    }
    // Standard RaBitQ has no stored-code pair distance for graph or clique repair.
    const bool repair_cliques = mode == RemoveMode::MARK_REMOVE and mci_parameters_.enabled;
    if (unsupported_reason == nullptr and (force or repair_cliques) and
        basic_flatten_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_RABITQ and
        not is_rabitq_split() and
        get_precise_codes()->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_RABITQ) {
        unsupported_reason =
            "standard RaBitQ removal requires raw vectors or an "
            "independent reorder store supporting pair distances";
    }
    if (unsupported_reason != nullptr) {
        std::shared_lock lock(label_lookup_mutex_);
        for (const auto label : ids) {
            if (label_table_->TryGetIdByLabel(label, force).first) {
                throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, unsupported_reason);
            }
        }
        return 0;
    }
    uint32_t delete_count = 0;
    if (mode == RemoveMode::MARK_REMOVE) {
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

    if (force) {
        if (this->mci_parameters_.enabled) {
            return this->force_remove_with_mci(ids);
        }
        std::unique_lock<std::shared_mutex> wlock(this->force_remove_mutex_);
        for (const auto& id : ids) {
            delete_count += this->force_remove_one(id);
        }
        if (delete_count != 0) {
            this->bottom_graph_->SetTotalCount(this->total_count_.load());
            try {
                this->shrink_to_fit();
            } catch (const VsagException& e) {
                if (e.error_.type != ErrorType::NO_ENOUGH_MEMORY) {
                    throw;
                }
                // Deletion has already completed; compaction is best effort when memory is exhausted.
            } catch (const std::bad_alloc&) {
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
}

void
HGraph::move_id(InnerIdType from, InnerIdType to) {
    basic_flatten_codes_->Move(from, to);
    if (high_precise_codes_) {
        high_precise_codes_->Move(from, to);
    }
    if (create_new_raw_vector_ and raw_vector_ != nullptr) {
        raw_vector_->Move(from, to);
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

    // Split uses its full codes unless a separate raw store is present. Standard
    // RaBitQ must use raw or independent reorder codes for the same pair comparisons.
    const auto repair_codes =
        basic_flatten_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_RABITQ
            ? get_precise_codes()
            : basic_flatten_codes_;
    graph_force_remove_one(inner_id, repair_codes, bottom_graph_);

    for (const auto& route_graph : route_graphs_) {
        graph_force_remove_one(inner_id, repair_codes, route_graph);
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
        this->label_table_->ForceRemove(label, inner_id);
        if (swap_id != inner_id) {
            this->move_id(swap_id, inner_id);
        }
    }
    if (was_mark_removed) {
        this->delete_count_.fetch_sub(1);
    }
    this->total_count_.fetch_sub(1);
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
    auto inner_id = this->label_table_->GetIdByLabel(id);
    this->attr_filter_index_->UpdateBitsetsByAttr(new_attrs, inner_id, 0);
}

void
HGraph::UpdateAttribute(int64_t id,
                        const AttributeSet& new_attrs,
                        const AttributeSet& origin_attrs) {
    auto inner_id = this->label_table_->GetIdByLabel(id);
    this->attr_filter_index_->UpdateBitsetsByAttr(new_attrs, inner_id, 0, origin_attrs);
}

}  // namespace vsag
