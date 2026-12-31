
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

#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "common.h"
#include "dense_duplicate_tracker.h"
#include "graph_datacell_parameter.h"
#include "graph_interface.h"
#include "graph_interface_parameter.h"
#include "impl/reverse_edge.h"
#include "index_common_param.h"
#include "layout/fixed_layout.h"
#include "vsag/constants.h"

namespace vsag {

/**
 * built by nn-descent or incremental insertion
 * add neighbors and pruning
 * retrieve neighbors
 */
template <typename IOTmpl>
class GraphDataCell;

template <typename IOTmpl>
class GraphDataCell : public GraphInterface {
public:
    explicit GraphDataCell(const GraphInterfaceParamPtr& graph_param,
                           const IndexCommonParam& common_param);

    explicit GraphDataCell(const GraphDataCellParamPtr& graph_param,
                           const IndexCommonParam& common_param);

    void
    InsertNeighborsById(InnerIdType id, const Vector<InnerIdType>& neighbor_ids) override;

    void
    DeleteNeighborsById(vsag::InnerIdType id) override;

    void
    RecoverDeleteNeighborsById(vsag::InnerIdType id) override;

    [[nodiscard]] uint32_t
    GetNeighborSize(InnerIdType id) const override;

    void
    GetNeighbors(InnerIdType id, Vector<InnerIdType>& neighbor_ids) const override;

    [[nodiscard]] bool
    CheckIdExists(InnerIdType id) const override {
        return id < this->total_count_ && id < this->max_capacity_;
    }

    void
    Resize(InnerIdType new_size) override;

    inline void
    SetIO(std::shared_ptr<IOTmpl> io) {
        this->layout_.SetIO(std::move(io));
    }

    virtual void
    InitIO(const IOParamPtr& io_param) override {
        this->layout_.InitIO(io_param);
    }

    void
    Flush() override {
        // Drains the layout's deferred writes (no-op for in-memory IOs,
        // see ByteIO::Flush / FixedLayout::Flush). Used by the HGraph merge
        // preflight to commit source graph edges before any destination
        // mutation.
        this->layout_.Flush();
    }

    /****
     * prefetch neighbors of a base point with id
     * @param id of base point
     * @param neighbor_i index of neighbor, 0 for neighbor size, 1 for first neighbor
     */
    void
    Prefetch(InnerIdType id, uint32_t neighbor_i) override {
        const uint64_t offset_in_record =
            NEIGHBORS_OFFSET + static_cast<uint64_t>(neighbor_i) * sizeof(InnerIdType);
        layout_.PrefetchAt(id, offset_in_record, 64);
    }

    void
    Serialize(StreamWriter& writer) override;

    [[nodiscard]] uint64_t
    GetIOSize() const override {
        // any io whose Write persists the bytes (in-memory or file-backed)
        // can be pre-allocated by ReserveIO and filled concurrently by
        // WriteRaw; only SkipDeserialize ios (e.g. reader_io, whose Write is
        // a no-op counter) opt out and fall back to the whole-component path
        if constexpr (not IOTmpl::SkipDeserialize) {
            return this->layout_.GetIOSize();
        } else {
            return 0;
        }
    }

    uint64_t
    ReserveIO(StreamReader& reader) override {
        if constexpr (not IOTmpl::SkipDeserialize) {
            GraphInterface::Deserialize(reader);
            uint64_t io_size = 0;
            StreamReader::ReadObj(reader, io_size);
            this->layout_.ResizeForOverwrite(io_size);
            return io_size;
        } else {
            return GraphInterface::ReserveIO(reader);
        }
    }

    void
    WriteRaw(const uint8_t* data, uint64_t size, uint64_t offset) override {
        if constexpr (not IOTmpl::SkipDeserialize) {
            this->layout_.WriteRaw(data, size, offset);
        } else {
            GraphInterface::WriteRaw(data, size, offset);
        }
    }

    void
    DeserializeTail(StreamReader& reader) override {
        if constexpr (not IOTmpl::SkipDeserialize) {
            StreamReader::ReadObj(reader, this->code_line_size_);
            this->layout_.SetCodeSize(this->code_line_size_);
            if (is_support_delete_) {
                StreamReader::ReadVector(reader, node_versions_);
            }
        } else {
            GraphInterface::DeserializeTail(reader);
        }
    }

    void
    Deserialize(StreamReader& reader) override;

    void
    FinishDeserialize() override;

    bool
    InMemory() const override {
        return IOTmpl::InMemory;
    }

    void
    MergeOther(GraphInterfacePtr other, uint64_t bias) override;

    std::function<void()>
    PrepareMergeRollback(const GraphInterfacePtr& source, InnerIdType bias) override {
        return prepare_range_rollback(bias, source->TotalCount());
    }

    std::function<void()>
    PrepareRewriteRollback(InnerIdType end) override {
        CHECK_ARGUMENT(TotalCount() <= end, "graph rewrite cannot shrink the old range");
        // Include the entire new range so even an interrupted write that updated
        // reverse edges before its row count leaves no incoming edges on new IDs.
        // Budget RAM through commit even for disk-backed graphs: old_count *
        // code_line_size_ bytes, plus end version bytes if deletion is enabled.
        // Reverse tracking adds one vector per old row and one ID per incoming
        // edge (plus capacity/allocator overhead). No outgoing copy at bias zero.
        return prepare_range_rollback(0, end);
    }

private:
    std::function<void()>
    prepare_range_rollback(InnerIdType bias, InnerIdType count) {
        const auto old_count = this->TotalCount();
        CHECK_ARGUMENT(static_cast<uint64_t>(bias) + count <= max_capacity_,
                       "merged graph exceeds destination capacity");
        // Force removal can leave physical rows above the logical append point.
        // Save only that overlap, not the entire destination graph.
        const auto overlap = old_count > bias ? std::min(old_count - bias, count) : 0;
        std::vector<uint8_t> rows(static_cast<uint64_t>(overlap) * code_line_size_);
        // The last row need not have allocated padding up to the maximum degree.
        for (InnerIdType i = 0; i < overlap; ++i) {
            auto* row = rows.data() + static_cast<uint64_t>(i) * code_line_size_;
            uint32_t degree = 0;
            if (!layout_.ReadAt(bias + i, COUNT_OFFSET, sizeof(degree), row)) {
                throw VsagException(ErrorType::READ_ERROR, "cannot snapshot graph degree");
            }
            std::memcpy(&degree, row, sizeof(degree));
            if (is_support_delete_) {
                degree &= remove_flag_mask_;
            }
            if (degree > maximum_degree_ ||
                (degree != 0 && !layout_.ReadAt(bias + i,
                                                NEIGHBORS_OFFSET,
                                                static_cast<uint64_t>(degree) * sizeof(InnerIdType),
                                                row + NEIGHBORS_OFFSET))) {
                throw VsagException(ErrorType::READ_ERROR, "cannot snapshot graph neighbors");
            }
        }
        std::vector<uint8_t> versions;
        if (is_support_delete_) {
            versions.assign(node_versions_.begin() + bias, node_versions_.begin() + bias + count);
        }
        // A copied edge always stays within the appended range. Only rows
        // overlapping the previous high-water mark can have old incoming edges.
        std::vector<Vector<InnerIdType>> incoming;
        std::vector<Vector<InnerIdType>> outgoing;
        if (reverse_edges_) {
            for (InnerIdType i = 0; i < overlap; ++i) {
                if (bias != 0) {
                    outgoing.emplace_back(allocator_);
                    GetNeighbors(bias + i, outgoing.back());
                }
                incoming.emplace_back(allocator_);
                reverse_edges_->GetIncomingNeighbors(bias + i, incoming.back());
            }
        }
        return [this,
                old_count,
                bias,
                count,
                overlap,
                rows = std::move(rows),
                outgoing = std::move(outgoing),
                incoming = std::move(incoming),
                versions = std::move(versions)] {
            this->SetTotalCount(old_count);
            if (is_support_delete_) {
                std::copy(versions.begin(), versions.end(), node_versions_.begin() + bias);
            }
            if (reverse_edges_) {
                for (InnerIdType i = 0; i < count; ++i) {
                    reverse_edges_->ClearIncomingNeighbors(bias + i);
                    if (i < overlap) {
                        if (bias != 0) {
                            for (auto to : outgoing[i]) {
                                if (to < bias) {
                                    reverse_edges_->AddReverseEdge(bias + i, to);
                                }
                            }
                        }
                        for (auto from : incoming[i]) {
                            reverse_edges_->AddReverseEdge(from, bias + i);
                        }
                    }
                }
            }
            if (overlap != 0) {
                layout_.WriteRange(bias, rows.data(), overlap);
                layout_.Flush();
            }
        };
    }

public:
    uint64_t
    GetMemoryUsage() const override {
        uint64_t memory = sizeof(GraphDataCell) + node_versions_.size() * sizeof(uint8_t);
        memory += layout_.GetMemoryUsage();
        if (reverse_edges_) {
            memory += reverse_edges_->GetMemoryUsage();
        }
        return memory;
    }

    void
    GetIncomingNeighbors(InnerIdType id, Vector<InnerIdType>& neighbors) const override {
        if (reverse_edges_) {
            reverse_edges_->GetIncomingNeighbors(id, neighbors);
        } else {
            neighbors.clear();
        }
    }

    DuplicateTrackerPtr
    CreateDuplicateTracker() override {
        return std::make_shared<DenseDuplicateTracker>(allocator_);
    }

    void
    Move(InnerIdType from, InnerIdType to) override;

    void
    ShrinkToFit(InnerIdType capacity) override {
        this->layout_.Shrink(capacity);
        if (is_support_delete_) {
            node_versions_.resize(capacity);
        }
        this->max_capacity_ = capacity;
    }

protected:
    static constexpr uint64_t COUNT_OFFSET = 0;
    static constexpr uint64_t NEIGHBORS_OFFSET = sizeof(uint32_t);

    FixedLayout<IOTmpl> layout_{};

    Vector<uint8_t> node_versions_;

    bool is_support_delete_{true};
    uint32_t remove_flag_bit_{8};
    uint32_t id_bit_{24};
    uint32_t remove_flag_mask_{0x00FFFFFF};

    uint32_t code_line_size_{0};
};

template <typename IOTmpl>
void
GraphDataCell<IOTmpl>::MergeOther(GraphInterfacePtr other, uint64_t bias) {
    auto other_graph = std::dynamic_pointer_cast<GraphDataCell<IOTmpl>>(other);
    if (!other_graph) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "GraphDataCell can only merge with GraphDataCell");
    }
    if (this->maximum_degree_ != other_graph->maximum_degree_) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            fmt::format("GraphDataCell maximum degree mismatch: {} vs {}",
                                        this->maximum_degree_,
                                        other_graph->maximum_degree_));
    }
    Vector<InnerIdType> neighbor_ids(allocator_);
    if (is_support_delete_) {
        for (int i = 0; i < other_graph->total_count_; ++i) {
            node_versions_[i + bias] = other_graph->node_versions_[i];
        }
    }
    for (int i = 0; i < other_graph->total_count_; ++i) {
        other_graph->GetNeighbors(i, neighbor_ids);
        for (auto& neighbor_id : neighbor_ids) {
            neighbor_id += bias;
        }
        this->InsertNeighborsById(i + bias, neighbor_ids);
    }
}

template <typename IOTmpl>
GraphDataCell<IOTmpl>::GraphDataCell(const GraphDataCellParamPtr& param,
                                     const IndexCommonParam& common_param)
    : node_versions_(common_param.allocator_.get()) {
    this->maximum_degree_ = param->max_degree_;
    this->max_capacity_ = param->init_max_capacity_;
    this->is_support_delete_ = param->support_remove_;
    this->remove_flag_bit_ = param->remove_flag_bit_;
    this->id_bit_ = sizeof(InnerIdType) * 8 - this->remove_flag_bit_;
    this->remove_flag_mask_ = (1 << this->id_bit_) - 1;
    this->code_line_size_ = this->maximum_degree_ * sizeof(InnerIdType) + sizeof(uint32_t);
    this->layout_.SetCodeSize(this->code_line_size_);
    this->layout_.SetIO(std::make_shared<IOTmpl>(param->io_parameter_, common_param));
    this->allocator_ = common_param.allocator_.get();
    if (this->is_support_delete_) {
        node_versions_.resize(max_capacity_);
    }
    if (param->use_reverse_edges_) {
        reverse_edges_ = std::make_unique<ReverseEdge>(this->allocator_);
    }

    if (param->support_duplicate_) {
        this->InitDuplicateTracker();
    }
}

template <typename IOTmpl>
GraphDataCell<IOTmpl>::GraphDataCell(const GraphInterfaceParamPtr& param,
                                     const IndexCommonParam& common_param)
    : GraphDataCell<IOTmpl>(std::dynamic_pointer_cast<GraphDataCellParameter>(param),
                            common_param) {
}

template <typename IOTmpl>
void
GraphDataCell<IOTmpl>::InsertNeighborsById(InnerIdType id,
                                           const Vector<InnerIdType>& neighbor_ids) {
    if (neighbor_ids.size() > this->maximum_degree_) {
        throw std::invalid_argument(fmt::format(
            "insert neighbors count {} more than {}", neighbor_ids.size(), this->maximum_degree_));
    }

    // Update reverse edges if enabled
    Vector<InnerIdType> old_neighbors(allocator_);
    if (reverse_edges_ && id < this->total_count_) {
        this->GetNeighbors(id, old_neighbors);
    }
    UpdateReverseEdges(id, old_neighbors, neighbor_ids);

    // weak is enough here: the loop reloads current on every failure and a spurious failure only
    // costs one retry. PublishNode uses the strong form because it exits once the mark already
    // covers the node, so it has no reload to hide behind.
    InnerIdType current = total_count_.load();
    while (current < id + 1 && !total_count_.compare_exchange_weak(current, id + 1)) {
    }
    if (is_support_delete_) {
        const auto neighbor_count =
            std::min((uint32_t)(neighbor_ids.size()), this->maximum_degree_);
        Vector<InnerIdType> neighbor_ids_ptr(neighbor_count, 0, this->allocator_);
        for (uint32_t i = 0; i < neighbor_count; ++i) {
            const auto neighbor_id = neighbor_ids[i];
            neighbor_ids_ptr[i] = neighbor_id | (node_versions_[neighbor_id] << id_bit_);
        }
        // Payload first, then the count with a release fence in between, so a reader that
        // observes the new count reads the matching payload rather than the previous list.
        // Readers hold the shared neighbour lock today; the fence pair is what a lock-free
        // reader would need in addition to re-reading the count.
        this->layout_.WriteAt(id,
                              NEIGHBORS_OFFSET,
                              reinterpret_cast<const uint8_t*>(neighbor_ids_ptr.data()),
                              static_cast<uint64_t>(neighbor_count) * sizeof(InnerIdType));
        std::atomic_thread_fence(std::memory_order_release);
        this->layout_.WriteAt(id,
                              COUNT_OFFSET,
                              reinterpret_cast<const uint8_t*>(&neighbor_count),
                              sizeof(neighbor_count));
    } else {
        const auto neighbor_count =
            std::min((uint32_t)(neighbor_ids.size()), this->maximum_degree_);
        // Publish the payload before the count, with a release fence in between, so a reader
        // that observes the new count reads the matching payload rather than bytes left over
        // from the previous list. Readers hold the shared neighbour lock today; the fence pair
        // is what a lock-free reader would additionally need.
        this->layout_.WriteAt(id,
                              NEIGHBORS_OFFSET,
                              reinterpret_cast<const uint8_t*>(neighbor_ids.data()),
                              static_cast<uint64_t>(neighbor_count) * sizeof(InnerIdType));
        std::atomic_thread_fence(std::memory_order_release);
        this->layout_.WriteAt(id,
                              COUNT_OFFSET,
                              reinterpret_cast<const uint8_t*>(&neighbor_count),
                              sizeof(neighbor_count));
    }
}

template <typename IOTmpl>
uint32_t
GraphDataCell<IOTmpl>::GetNeighborSize(InnerIdType id) const {
    uint32_t neighbor_count = 0;
    this->layout_.ReadAt(
        id, COUNT_OFFSET, sizeof(neighbor_count), reinterpret_cast<uint8_t*>(&neighbor_count));
    return neighbor_count;
}

template <typename IOTmpl>
void
GraphDataCell<IOTmpl>::GetNeighbors(InnerIdType id, Vector<InnerIdType>& neighbor_ids) const {
    // The matching release fence lives in InsertNeighborsById, between the payload and the count
    // write. The count itself is stored with a plain (non-atomic) write because the layout is a
    // byte array, so the count is what signals that a payload is ready, and the read order here
    // is part of the fence-to-fence pattern: the load that observes the released value has to be
    // sequenced *before* the acquire fence, which is why the count is read above and the payload
    // below. Readers hold the shared neighbour lock today (see BasicSearcher::visit), so this is
    // fallback protection rather than the live mechanism; a lock-free reader would additionally
    // have to re-read the count after the fence and bail out when it changed, because the first
    // read is itself unordered.
    uint32_t neighbor_count = 0;
    this->layout_.ReadAt(
        id, COUNT_OFFSET, sizeof(neighbor_count), reinterpret_cast<uint8_t*>(&neighbor_count));
    if (is_support_delete_) {
        neighbor_count &= remove_flag_mask_;
    }
    if (neighbor_count > this->maximum_degree_) {
        neighbor_ids.clear();
        return;
    }
    if (is_support_delete_) {
        std::atomic_thread_fence(std::memory_order_acquire);
        Vector<InnerIdType> shared_neighbor_ids(neighbor_count, this->allocator_);
        this->layout_.ReadAt(id,
                             NEIGHBORS_OFFSET,
                             static_cast<uint64_t>(neighbor_count) * sizeof(InnerIdType),
                             reinterpret_cast<uint8_t*>(shared_neighbor_ids.data()));
        neighbor_ids.clear();
        neighbor_ids.reserve(neighbor_count);
        const auto id_limit = static_cast<InnerIdType>(node_versions_.size());
        for (int i = 0; i < neighbor_count; ++i) {
            const uint8_t neighbor_version = shared_neighbor_ids[i] >> id_bit_;
            const InnerIdType neighbor_id = shared_neighbor_ids[i] & remove_flag_mask_;
            if (neighbor_id < id_limit and node_versions_[neighbor_id] == neighbor_version) {
                neighbor_ids.push_back(neighbor_id);
            }
        }
    } else {
        // Pair with the release fence in InsertNeighborsById: the count was read above, so the
        // payload below is safe to read.
        std::atomic_thread_fence(std::memory_order_acquire);
        // Read straight into the caller's vector (a traversal reuses it, so this does not
        // allocate) and compact out ids that do not exist yet: a neighbour list that is being
        // rewritten, or that was never written, must not leak unwritten ids into the walk.
        const auto id_limit =
            static_cast<InnerIdType>(total_count_.load(std::memory_order_acquire));
        neighbor_ids.resize(neighbor_count);
        this->layout_.ReadAt(id,
                             NEIGHBORS_OFFSET,
                             static_cast<uint64_t>(neighbor_count) * sizeof(InnerIdType),
                             reinterpret_cast<uint8_t*>(neighbor_ids.data()));
        uint32_t kept = 0;
        for (uint32_t i = 0; i < neighbor_count; ++i) {
            const InnerIdType neighbor_id = neighbor_ids[i];
            if (neighbor_id < id_limit) {
                neighbor_ids[kept++] = neighbor_id;
            }
        }
        neighbor_ids.resize(kept);
    }
}

template <typename IOTmpl>
void
GraphDataCell<IOTmpl>::Resize(InnerIdType new_size) {
    if (new_size < this->max_capacity_) {
        return;
    }
    if (is_support_delete_) {
        if (new_size > remove_flag_mask_) {
            // remove_flag_mask_ exactly matches the maximum size of the graph in dynamic mode.
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                fmt::format("the size of graph is limit ({})", remove_flag_mask_));
        }
        node_versions_.resize(new_size);
    }
    this->layout_.Resize(new_size);
    this->max_capacity_ = new_size;
    if (this->duplicate_tracker_ != nullptr) {
        this->duplicate_tracker_->Resize(new_size);
    }
}

template <typename IOTmpl>
void
GraphDataCell<IOTmpl>::Serialize(StreamWriter& writer) {
    GraphInterface::Serialize(writer);
    this->layout_.Serialize(writer);
    StreamWriter::WriteObj(writer, this->code_line_size_);
    if (is_support_delete_) {
        StreamWriter::WriteVector(writer, node_versions_);
    }
}

template <typename IOTmpl>
void
GraphDataCell<IOTmpl>::Deserialize(StreamReader& reader) {
    GraphInterface::Deserialize(reader);
    this->layout_.Deserialize(reader);
    StreamReader::ReadObj(reader, this->code_line_size_);
    this->layout_.SetCodeSize(this->code_line_size_);
    if (is_support_delete_) {
        StreamReader::ReadVector(reader, node_versions_);
    }
    this->FinishDeserialize();
}

template <typename IOTmpl>
void
GraphDataCell<IOTmpl>::FinishDeserialize() {
    if (reverse_edges_) {
        // Reverse edges are derived state, not part of the serialized graph. Restore them
        // after node versions, before any physical deletion can move a referenced tail ID.
        auto restored = std::make_unique<ReverseEdge>(this->allocator_);
        Vector<InnerIdType> neighbors(this->allocator_);
        for (InnerIdType id = 0; id < this->total_count_; ++id) {
            this->GetNeighbors(id, neighbors);
            for (auto neighbor : neighbors) {
                restored->AddReverseEdge(id, neighbor);
            }
        }
        reverse_edges_.swap(restored);
    }
}

template <typename IOTmpl>
void
GraphDataCell<IOTmpl>::DeleteNeighborsById(vsag::InnerIdType id) {
    if (is_support_delete_) {
        if (id < max_capacity_) {
            if (node_versions_[id] + 1 == 0) {
                throw VsagException(
                    ErrorType::INTERNAL_ERROR,
                    "remove point too many times in GraphDatacell, please rebuild index");
            }
        } else {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                fmt::format("remove point {} not exist in GraphDatacell", id));
        }
        node_versions_[id]++;
    } else {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "disable delete in graph datacell");
    }
}

template <typename IOTmpl>
void
GraphDataCell<IOTmpl>::RecoverDeleteNeighborsById(vsag::InnerIdType id) {
    if (is_support_delete_) {
        if (id < max_capacity_) {
            if (node_versions_[id] == 0) {
                throw VsagException(ErrorType::INTERNAL_ERROR,
                                    "recover remove point too many times in GraphDatacell");
            }
        } else {
            throw VsagException(
                ErrorType::INTERNAL_ERROR,
                fmt::format("recover remove point {} not exist in GraphDatacell", id));
        }
        node_versions_[id]--;
    } else {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "disable delete in graph datacell");
    }
}

template <typename IOTmpl>
void
GraphDataCell<IOTmpl>::Move(InnerIdType from, InnerIdType to) {
    if (from == to) {
        return;
    }

    Vector<InnerIdType> reverse_neighbors(allocator_);
    this->GetIncomingNeighbors(from, reverse_neighbors);

    Vector<InnerIdType> neighbors(allocator_);
    this->InsertNeighborsById(to, neighbors);
    for (const auto& reverse_nb : reverse_neighbors) {
        this->GetNeighbors(reverse_nb, neighbors);
        Vector<InnerIdType> new_neighbors(allocator_);
        bool has_to = false;
        for (const auto& nb : neighbors) {
            if (nb != from) {
                new_neighbors.emplace_back(nb);
            }
            if (nb == to) {
                has_to = true;
            }
        }
        if (not has_to) {
            new_neighbors.emplace_back(to);
        }
        this->InsertNeighborsById(reverse_nb, new_neighbors);
        neighbors.clear();
    }

    Vector<InnerIdType> from_neighbors(allocator_);
    this->GetNeighbors(from, from_neighbors);
    this->InsertNeighborsById(to, from_neighbors);

    // Commit the replacement adjacency before destroying its source: with
    // graph_io_type=async_io the InsertNeighborsById(to, ...) above is a
    // deferred write, and clearing the tail row below would truncate the
    // only committed copy if a later flush reported an unobserved EIO -
    // shrink_to_fit (invoked by move_id right after this) can even
    // truncate the physical row, making the replacement unrecoverable.
    // Draining here preserves the eager write-everything-then-clear
    // ordering: a hard writeback failure leaves 'from' intact instead of
    // a half-moved node. No-op for in-memory graph IOs.
    this->Flush();

    from_neighbors.clear();
    this->InsertNeighborsById(from, from_neighbors);

    if (is_support_delete_) {
        node_versions_[to] = node_versions_[from];
    }
}

}  // namespace vsag
