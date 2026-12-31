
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

#include "sparse_graph_datacell.h"

#include <algorithm>

#include "index_common_param.h"
#include "sparse_graph_datacell_parameter.h"
#include "utils/search_lock.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

// An edge can precede its target row during construction or merge. Its initial
// version is zero, but only a materialized row owns a serialized version entry.
uint32_t
neighbor_version(const UnorderedMap<InnerIdType, uint8_t>& versions, InnerIdType id) {
    auto it = versions.find(id);
    return it == versions.end() ? 0 : it->second;
}

}  // namespace

SparseGraphDataCell::SparseGraphDataCell(const SparseGraphDatacellParamPtr& graph_param,
                                         Allocator* allocator)
    : allocator_(allocator),
      neighbors_(allocator),
      node_version_(allocator),
      is_support_delete_(graph_param->support_delete_) {
    this->maximum_degree_ = graph_param->max_degree_;
    this->remove_flag_bit_ = graph_param->remove_flag_bit_;
    this->id_bit_ = sizeof(InnerIdType) * 8 - this->remove_flag_bit_;
    this->remove_flag_mask_ = (1 << this->id_bit_) - 1;
    GraphInterface::allocator_ = allocator;
    if (graph_param->support_duplicate_) {
        this->InitDuplicateTracker();
    }
    if (graph_param->use_reverse_edges_) {
        this->reverse_edges_ = std::make_unique<ReverseEdge>(allocator);
    }
}

SparseGraphDataCell::SparseGraphDataCell(const SparseGraphDatacellParamPtr& graph_param,
                                         const IndexCommonParam& common_param)
    : SparseGraphDataCell(graph_param, common_param.allocator_.get()) {
}

SparseGraphDataCell::SparseGraphDataCell(const GraphInterfaceParamPtr& param,
                                         const IndexCommonParam& common_param)
    : SparseGraphDataCell(std::dynamic_pointer_cast<SparseGraphDatacellParameter>(param),
                          common_param) {
}

void
SparseGraphDataCell::InsertNeighborsById(InnerIdType id, const Vector<InnerIdType>& neighbor_ids) {
    if (neighbor_ids.size() > this->maximum_degree_) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            fmt::format("insert neighbors count {} more than {}",
                                        neighbor_ids.size(),
                                        this->maximum_degree_));
    }
    auto size = std::min(this->maximum_degree_, (uint32_t)(neighbor_ids.size()));
    std::unique_lock<std::shared_mutex> wlock(this->neighbors_map_mutex_);
    this->max_capacity_ = std::max(this->max_capacity_, id + 1);

    Vector<InnerIdType> old_neighbors(allocator_);
    auto iter = this->neighbors_.find(id);
    if (iter == this->neighbors_.end()) {
        iter =
            this->neighbors_.emplace(id, std::make_unique<Vector<InnerIdType>>(allocator_)).first;
        total_count_++;
        if (is_support_delete_) {
            node_version_[id] = 0;
        }
    } else {
        old_neighbors.reserve(iter->second->size());
        for (const auto& old_neighbor : *iter->second) {
            old_neighbors.emplace_back(is_support_delete_ ? (old_neighbor & remove_flag_mask_)
                                                          : old_neighbor);
        }
    }

    wlock.unlock();
    UpdateReverseEdges(id, old_neighbors, neighbor_ids);
    wlock.lock();
    iter = this->neighbors_.find(id);
    if (iter == this->neighbors_.end()) {
        iter =
            this->neighbors_.emplace(id, std::make_unique<Vector<InnerIdType>>(allocator_)).first;
        ++total_count_;
        if (is_support_delete_) {
            node_version_[id] = 0;
        }
    }

    if (is_support_delete_) {
        iter->second->resize(size);
        for (uint32_t i = 0; i < size; ++i) {
            const auto version = neighbor_version(node_version_, neighbor_ids[i]);
            iter->second->at(i) = neighbor_ids[i] | (version << id_bit_);
        }
    } else {
        iter->second->assign(neighbor_ids.begin(), neighbor_ids.begin() + size);
    }
}

uint32_t
SparseGraphDataCell::GetNeighborSize(InnerIdType id) const {
    auto rlock = make_search_read_lock(this->neighbors_map_mutex_);
    auto iter = this->neighbors_.find(id);
    if (iter != this->neighbors_.end()) {
        return iter->second->size();
    }
    return 0;
}
void
SparseGraphDataCell::GetNeighbors(InnerIdType id, Vector<InnerIdType>& neighbor_ids) const {
    auto rlock = make_search_read_lock(this->neighbors_map_mutex_);
    auto iter = this->neighbors_.find(id);
    if (iter != this->neighbors_.end()) {
        const auto& ngbrs = iter->second;
        if (is_support_delete_) {
            neighbor_ids.clear();
            neighbor_ids.reserve(iter->second->size());
            for (unsigned int& neighbor_id : *ngbrs) {
                uint8_t cur_version = neighbor_id >> id_bit_;
                uint32_t real_id = neighbor_id & remove_flag_mask_;
                if (neighbor_version(node_version_, real_id) == cur_version) {
                    neighbor_ids.push_back(real_id);
                }
            }
        } else {
            neighbor_ids.assign(iter->second->begin(), iter->second->end());
        }
    }
}
void
SparseGraphDataCell::Serialize(StreamWriter& writer) {
    GraphInterface::Serialize(writer);
    StreamWriter::WriteObj(writer, this->code_line_size_);
    auto size = this->neighbors_.size();
    StreamWriter::WriteObj(writer, size);
    for (const auto& pair : this->neighbors_) {
        auto key = pair.first;
        StreamWriter::WriteObj(writer, key);
        StreamWriter::WriteVector(writer, *(pair.second));
    }
    if (is_support_delete_) {
        // The legacy format has no version count. The reader consumes one pair per row.
        for (const auto& row : this->neighbors_) {
            StreamWriter::WriteObj(writer, row.first);
            StreamWriter::WriteObj(writer, node_version_.at(row.first));
        }
    }
}

void
SparseGraphDataCell::Deserialize(StreamReader& reader) {
    GraphInterface::Deserialize(reader);
    StreamReader::ReadObj(reader, this->code_line_size_);
    uint64_t size;
    StreamReader::ReadObj(reader, size);
    neighbors_.clear();
    node_version_.clear();
    for (uint64_t i = 0; i < size; ++i) {
        InnerIdType key;
        StreamReader::ReadObj(reader, key);
        this->neighbors_[key] = std::make_unique<vsag::Vector<InnerIdType>>(allocator_);
        StreamReader::ReadVector(reader, *(this->neighbors_[key]));
    }
    this->total_count_ = size;
    if (is_support_delete_) {
        for (uint64_t i = 0; i < size; ++i) {
            InnerIdType key;
            StreamReader::ReadObj(reader, key);
            uint8_t value;
            StreamReader::ReadObj(reader, value);
            this->node_version_[key] = value;
        }
    }
    if (reverse_edges_) {
        // Match InsertNeighborsById: index every physical reference, including stale
        // versions. RecoverDelete can reactivate them and Move must remove them all.
        auto restored = std::make_unique<ReverseEdge>(allocator_);
        for (const auto& row : neighbors_) {
            for (auto encoded : *row.second) {
                const auto neighbor = is_support_delete_ ? (encoded & remove_flag_mask_) : encoded;
                restored->AddReverseEdge(row.first, neighbor);
            }
        }
        reverse_edges_.swap(restored);
    }
}

void
SparseGraphDataCell::Resize(InnerIdType new_size){};

bool
SparseGraphDataCell::CheckIdExists(InnerIdType id) const {
    auto rlock = make_search_read_lock(this->neighbors_map_mutex_);
    return this->neighbors_.find(id) != this->neighbors_.end();
}

void
SparseGraphDataCell::DeleteNeighborsById(vsag::InnerIdType id) {
    if (is_support_delete_) {
        std::unique_lock<std::shared_mutex> wlock(this->neighbors_map_mutex_);
        auto iter = node_version_.find(id);
        if (iter != node_version_.end()) {
            if (iter->second + 1 == 0) {
                throw VsagException(
                    ErrorType::INTERNAL_ERROR,
                    "remove point too many times in SparseGraphDatacell, please rebuild index");
            }
            iter.value()++;
        }
    } else {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "disable delete in sparse graph datacell");
    }
}

void
SparseGraphDataCell::RecoverDeleteNeighborsById(vsag::InnerIdType id) {
    if (is_support_delete_) {
        std::unique_lock<std::shared_mutex> wlock(this->neighbors_map_mutex_);
        auto iter = node_version_.find(id);
        if (iter != node_version_.end()) {
            if (iter->second == 0) {
                throw VsagException(
                    ErrorType::INTERNAL_ERROR,
                    "remove point too many times in SparseGraphDatacell, please rebuild index");
            }
            iter.value()--;
        } else {
            throw VsagException(
                ErrorType::INTERNAL_ERROR,
                fmt::format("recover point {} not exist in SparseGraphDatacell", id));
        }
    } else {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "disable delete in sparse graph datacell");
    }
}

void
SparseGraphDataCell::MergeOther(GraphInterfacePtr other, uint64_t bias) {
    auto other_graph = std::dynamic_pointer_cast<SparseGraphDataCell>(other);
    if (!other_graph) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "SparseGraphDataCell can only merge with SparseGraphDataCell");
    }
    if (this->maximum_degree_ != other_graph->maximum_degree_) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            fmt::format("SparseGraphDataCell maximum degree mismatch: {} vs {}",
                                        this->maximum_degree_,
                                        other_graph->maximum_degree_));
    }
    Vector<InnerIdType> neighbor_ids(allocator_);
    for (const auto& item : other_graph->neighbors_) {
        auto id = item.first;
        other_graph->GetNeighbors(id, neighbor_ids);
        for (auto& neighbor_id : neighbor_ids) {
            neighbor_id += bias;
        }
        this->InsertNeighborsById(id + bias, neighbor_ids);
        if (is_support_delete_) {
            this->node_version_[id + bias] = 0;
        }
    }
}

Vector<InnerIdType>
SparseGraphDataCell::GetIds() const {
    std::shared_lock rlock(neighbors_map_mutex_);
    Vector<InnerIdType> ids(allocator_);
    ids.reserve(neighbors_.size());
    for (const auto& item : neighbors_) {
        ids.push_back(item.first);
    }
    return ids;
}

uint64_t
SparseGraphDataCell::GetMemoryUsage() const {
    std::shared_lock rlock(neighbors_map_mutex_);
    auto memory = sizeof(SparseGraphDataCell);
    memory += neighbors_.size() * (sizeof(InnerIdType) + maximum_degree_ * sizeof(InnerIdType) +
                                   sizeof(std::nullptr_t));
    memory += node_version_.size() * (sizeof(uint8_t) + sizeof(InnerIdType));
    if (reverse_edges_) {
        memory += reverse_edges_->GetMemoryUsage();
    }
    return static_cast<uint64_t>(memory);
}

void
SparseGraphDataCell::GetIncomingNeighbors(InnerIdType id, Vector<InnerIdType>& neighbors) const {
    GraphInterface::GetIncomingNeighbors(id, neighbors);
    if (not is_support_delete_ or neighbors.empty()) {
        return;
    }

    // The reverse index lock has been released. Check only the candidate rows
    // against the current version, which can also decrease after a recovery.
    auto rlock = make_search_read_lock(neighbors_map_mutex_);
    const auto target = id | (neighbor_version(node_version_, id) << id_bit_);
    auto stale = [&](InnerIdType source) {
        const auto row = neighbors_.find(source);
        if (row == neighbors_.end()) {
            return true;
        }
        const auto& edges = *row->second;
        return std::find(edges.begin(), edges.end(), target) == edges.end();
    };
    neighbors.erase(std::remove_if(neighbors.begin(), neighbors.end(), stale), neighbors.end());
}

void
SparseGraphDataCell::Move(InnerIdType from, InnerIdType to) {
    if (from == to) {
        return;
    }

    Vector<InnerIdType> reverse_neighbors(allocator_);
    {
        auto rlock = make_search_read_lock(this->neighbors_map_mutex_);
        if (neighbors_.count(from) == 0) {
            return;
        }
        // HGraph force removal always enables reverse edges on every layer.
        if (not reverse_edges_) {
            for (const auto& row : neighbors_) {
                for (auto encoded : *row.second) {
                    const auto id = is_support_delete_ ? (encoded & remove_flag_mask_) : encoded;
                    if (id == from) {
                        reverse_neighbors.push_back(row.first);
                        break;
                    }
                }
            }
        }
    }
    if (reverse_edges_) {
        // Stale incoming edges must also be removed before reusing the source ID.
        reverse_edges_->GetIncomingNeighbors(from, reverse_neighbors);
    }

    Vector<InnerIdType> neighbors(allocator_);
    this->InsertNeighborsById(to, neighbors);
    for (const auto& reverse_nb : reverse_neighbors) {
        this->GetNeighbors(reverse_nb, neighbors);
        Vector<InnerIdType> new_neighbors(allocator_);
        bool has_from = false;
        bool has_to = false;
        for (const auto& nb : neighbors) {
            if (nb == from) {
                has_from = true;
            } else {
                new_neighbors.emplace_back(nb);
            }
            if (nb == to) {
                has_to = true;
            }
        }
        // A reverse edge may refer to an older, deleted version of the source.
        if (has_from and not has_to) {
            new_neighbors.emplace_back(to);
        }
        this->InsertNeighborsById(reverse_nb, new_neighbors);
        neighbors.clear();
    }

    Vector<InnerIdType> from_neighbors(allocator_);
    this->GetNeighbors(from, from_neighbors);
    this->InsertNeighborsById(to, from_neighbors);

    from_neighbors.clear();
    this->InsertNeighborsById(from, from_neighbors);

    std::unique_lock<std::shared_mutex> wlock(this->neighbors_map_mutex_);
    this->neighbors_.erase(from);
    if (is_support_delete_) {
        node_version_.erase(from);
    }
    total_count_ = static_cast<InnerIdType>(neighbors_.size());
}

}  // namespace vsag
