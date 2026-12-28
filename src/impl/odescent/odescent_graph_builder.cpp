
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

#include "odescent_graph_builder.h"

#include <atomic>
#include <chrono>
#include <exception>
#include <ios>

#include "datacell/flatten_datacell_parameter.h"
#include "inner_string_params.h"
#include "io/memory_io/memory_io_parameter.h"
#include "quantization/scalar_quantization/scalar_quantizer_parameter.h"
#include "simd/simd.h"
#include "utils/linear_congruential_generator.h"

namespace vsag {

bool
ODescent::Build(const Vector<InnerIdType>& ids_sequence, const GraphInterfacePtr& graph_storage) {
    graph_.clear();
    if (not ids_sequence.empty()) {
        data_num_ = static_cast<int64_t>(ids_sequence.size());
        valid_ids_ = ids_sequence.data();
    } else {
        data_num_ = flatten_interface_->TotalCount();
    }
    if (data_num_ <= 0) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "ODescent cannot build a graph with data_num less than 0");
    }
    if (data_num_ == 1) {
        graph_.emplace_back(allocator_);
        return true;
    }
    this->prepare_build_flatten();
    Vector<std::mutex>(data_num_, allocator_).swap(points_lock_);
    Vector<UnorderedSet<uint32_t>> old_neighbors(allocator_);
    Vector<UnorderedSet<uint32_t>> new_neighbors(allocator_);
    old_neighbors.resize(data_num_, UnorderedSet<uint32_t>(allocator_));
    new_neighbors.resize(data_num_, UnorderedSet<uint32_t>(allocator_));
    for (int i = 0; i < data_num_; ++i) {
        old_neighbors[i].reserve(odescent_param_->max_degree);
        new_neighbors[i].reserve(odescent_param_->max_degree);
    }
    init_graph(graph_storage);
    {
        for (int i = 0; i < odescent_param_->turn; ++i) {
            sample_candidates(old_neighbors, new_neighbors, odescent_param_->sample_rate);
            update_neighbors(old_neighbors, new_neighbors);
            repair_no_in_edge();
        }
        if (pruning_) {
            prune_graph();
            add_reverse_edges();
        }
    }
    return true;
}

void
ODescent::BuildRouteGraph(const Vector<InnerIdType>& ids,
                          GraphInterfacePtr& graph,
                          uint64_t build_thread_count,
                          const Vector<InnerIdType>* output_ids) {
    if (output_ids != nullptr) {
        CHECK_ARGUMENT(output_ids->size() == ids.size(), "route output ID count mismatch");
    }
    if (ids.empty()) {
        return;
    }
    if (thread_pool_ != nullptr and build_thread_count > 1) {
        const auto workers = std::min<uint64_t>(build_thread_count, ids.size());
        odescent_param_->block_size = static_cast<int64_t>((ids.size() + workers - 1) / workers);
    } else if (odescent_param_->block_size <= 0) {
        odescent_param_->block_size = static_cast<int64_t>(ids.size());
    }
    Build(ids);
    SaveGraph(graph, output_ids == nullptr ? nullptr : output_ids->data());
}

void
ODescent::prepare_build_flatten() {
    if (this->build_flatten_interface_ == nullptr) {
        this->build_flatten_interface_ = CreateBuildFlatten(
            this->flatten_interface_, this->build_vectors_, this->build_vector_count_);
    }
    this->distance_flatten_interface_ = this->build_flatten_interface_ == nullptr
                                            ? this->flatten_interface_.get()
                                            : this->build_flatten_interface_.get();
}

FlattenInterfacePtr
ODescent::CreateBuildFlatten(const FlattenInterfacePtr& flatten_interface,
                             const void* build_vectors,
                             int64_t build_vector_count) {
    if (build_vectors == nullptr or build_vector_count <= 0 or
        not flatten_interface->SupportSplitCodeStorage()) {
        return nullptr;
    }

    auto build_flatten = MakeSQ8BuildFlatten(flatten_interface->ExportCommonParam());
    build_flatten->Train(build_vectors, build_vector_count);
    build_flatten->BatchInsertVector(build_vectors, build_vector_count);
    return build_flatten;
}

FlattenInterfacePtr
ODescent::MakeSQ8BuildFlatten(const IndexCommonParam& common_param) {
    auto sq8_param = std::make_shared<FlattenDataCellParameter>();
    sq8_param->quantizer_parameter = std::make_shared<ScalarQuantizerParameter<8>>();
    sq8_param->io_parameter = std::make_shared<MemoryIOParameter>();
    return FlattenInterface::MakeInstance(sq8_param, common_param);
}

void
ODescent::SaveGraph(std::stringstream& out) {
    std::streamoff file_offset = 0;  // we will use this if we want
    out.seekp(file_offset, std::stringstream::beg);
    uint64_t index_size = 24;
    uint32_t max_degree = 0;
    out.write((char*)&index_size, sizeof(uint64_t));
    out.write((char*)&max_degree, sizeof(uint32_t));
    uint32_t ep_u32 = 0;
    uint64_t num_frozen = 0;
    out.write((char*)&ep_u32, sizeof(uint32_t));
    out.write((char*)&num_frozen, sizeof(uint64_t));
    // Note: at this point, either _nd == _max_points or any frozen points have
    // been temporarily moved to _nd, so _nd + _num_frozen_points is the valid
    // location limit.
    for (uint32_t i = 0; i < static_cast<uint32_t>(data_num_); i++) {
        Vector<uint32_t> edges(allocator_);
        edges.resize(graph_[i].neighbors.size());
        for (int j = 0; j < graph_[i].neighbors.size(); ++j) {
            edges[j] = graph_[i].neighbors[j].id;
        }
        auto gk = (uint32_t)edges.size();
        out.write((char*)&gk, sizeof(uint32_t));
        out.write((char*)edges.data(), static_cast<std::streamsize>(gk * sizeof(uint32_t)));
        max_degree = edges.size() > max_degree ? (uint32_t)edges.size() : max_degree;
        index_size += (uint64_t)(sizeof(uint32_t) * (gk + 1));
    }
    out.seekp(file_offset, std::stringstream::beg);
    out.write((char*)&index_size, sizeof(uint64_t));
    out.write((char*)&max_degree, sizeof(uint32_t));
}

void
ODescent::init_graph(const GraphInterfacePtr& graph_storage) {
    graph_.resize(data_num_, Linklist(allocator_));
    UnorderedMap<uint32_t, uint32_t> inner_ids_to_locs(allocator_);
    std::function<uint32_t(uint32_t)> id_map_func = nullptr;
    if (valid_ids_ != nullptr) {
        for (uint32_t i = 0; i < data_num_; ++i) {
            inner_ids_to_locs[valid_ids_[i]] = i;
        }
        id_map_func = [&](uint32_t id) -> uint32_t { return inner_ids_to_locs[id]; };
    }
    auto task = [&, this](int64_t start, int64_t end) {
        std::random_device rd;
        std::uniform_int_distribution<int64_t> k_generate(0, data_num_ - 1);
        std::mt19937 rng(rd());
        for (int64_t i = start; i < end; ++i) {
            this->init_one_edge(i, graph_storage, id_map_func, k_generate, rng);
        }
    };
    parallelize_task(task);
}

void
ODescent::update_neighbors(Vector<UnorderedSet<uint32_t>>& old_neighbors,
                           Vector<UnorderedSet<uint32_t>>& new_neighbors) {
    Vector<std::future<void>> futures(allocator_);
    auto task = [&, this](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            Vector<uint32_t> new_neighbors_candidates(allocator_);
            for (uint32_t node_id : new_neighbors[i]) {
                for (unsigned int neighbor_id : new_neighbors_candidates) {
                    float dist = get_distance(node_id, neighbor_id);
                    if (dist < graph_[node_id].greast_neighbor_distance) {
                        std::lock_guard<std::mutex> lock(points_lock_[node_id]);
                        graph_[node_id].neighbors.emplace_back(neighbor_id, dist);
                    }
                    if (dist < graph_[neighbor_id].greast_neighbor_distance) {
                        std::lock_guard<std::mutex> lock(points_lock_[neighbor_id]);
                        graph_[neighbor_id].neighbors.emplace_back(node_id, dist);
                    }
                }
                new_neighbors_candidates.push_back(node_id);

                for (uint32_t neighbor_id : old_neighbors[i]) {
                    if (node_id == neighbor_id) {
                        continue;
                    }
                    float dist = get_distance(neighbor_id, node_id);
                    if (dist < graph_[node_id].greast_neighbor_distance) {
                        std::lock_guard<std::mutex> lock(points_lock_[node_id]);
                        graph_[node_id].neighbors.emplace_back(neighbor_id, dist);
                    }
                    if (dist < graph_[neighbor_id].greast_neighbor_distance) {
                        std::lock_guard<std::mutex> lock(points_lock_[neighbor_id]);
                        graph_[neighbor_id].neighbors.emplace_back(node_id, dist);
                    }
                }
            }
            old_neighbors[i].clear();
            new_neighbors[i].clear();
        }
    };
    parallelize_task(task);

    auto reuint64_task = [&, this](int64_t start, int64_t end) {
        for (uint32_t i = start; i < end; ++i) {
            auto& neighbors = graph_[i].neighbors;
            std::sort(neighbors.begin(), neighbors.end());
            neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
            if (neighbors.size() > odescent_param_->max_degree) {
                neighbors.resize(odescent_param_->max_degree);
            }
            graph_[i].greast_neighbor_distance = neighbors.back().distance;
        }
    };
    parallelize_task(reuint64_task);
}

void
ODescent::add_reverse_edges() {
    Vector<Linklist> reverse_graph(allocator_);
    reverse_graph.resize(data_num_, Linklist(allocator_));
    if (thread_pool_ != nullptr and data_num_ >= 4096) {
        Vector<std::atomic<uint32_t>> reverse_counts(static_cast<uint64_t>(data_num_), allocator_);
        auto initialize_counts = [&](int64_t start, int64_t end) {
            for (int64_t i = start; i < end; ++i) {
                reverse_counts[i].store(0, std::memory_order_relaxed);
            }
        };
        parallelize_task(initialize_counts);

        auto count_edges = [&](int64_t start, int64_t end) {
            for (int64_t i = start; i < end; ++i) {
                for (const auto& node : graph_[i].neighbors) {
                    reverse_counts[node.id].fetch_add(1, std::memory_order_relaxed);
                }
            }
        };
        parallelize_task(count_edges);

        auto allocate_rows = [&](int64_t start, int64_t end) {
            for (int64_t i = start; i < end; ++i) {
                reverse_graph[i].neighbors.resize(
                    reverse_counts[i].exchange(0, std::memory_order_relaxed));
            }
        };
        parallelize_task(allocate_rows);

        auto fill_edges = [&](int64_t start, int64_t end) {
            for (int64_t i = start; i < end; ++i) {
                for (const auto& node : graph_[i].neighbors) {
                    const auto offset =
                        reverse_counts[node.id].fetch_add(1, std::memory_order_relaxed);
                    reverse_graph[node.id].neighbors[offset] =
                        Node(static_cast<uint32_t>(i), node.distance);
                }
            }
        };
        parallelize_task(fill_edges);
    } else {
        for (int64_t i = 0; i < data_num_; ++i) {
            reverse_graph[i].neighbors.reserve(odescent_param_->max_degree);
        }
        for (int64_t i = 0; i < data_num_; ++i) {
            for (const auto& node : graph_[i].neighbors) {
                reverse_graph[node.id].neighbors.emplace_back(i, node.distance);
            }
        }
    }

    auto task = [&, this](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            auto& neighbors = graph_[i].neighbors;
            neighbors.insert(neighbors.end(),
                             reverse_graph[i].neighbors.begin(),
                             reverse_graph[i].neighbors.end());
            std::sort(neighbors.begin(), neighbors.end());
            neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
            if (neighbors.size() > odescent_param_->max_degree) {
                neighbors.resize(odescent_param_->max_degree);
            }
        }
    };
    parallelize_task(task);
}

void
ODescent::sample_candidates(Vector<UnorderedSet<uint32_t>>& old_neighbors,
                            Vector<UnorderedSet<uint32_t>>& new_neighbors,
                            float sample_rate) {
    auto task = [&, this](int64_t start, int64_t end) {
        LinearCongruentialGenerator r;
        for (int64_t i = start; i < end; ++i) {
            auto& neighbors = graph_[i].neighbors;
            for (auto& neighbor : neighbors) {
                float current_state = r.NextFloat();
                if (current_state < sample_rate) {
                    if (neighbor.old) {
                        {
                            std::lock_guard<std::mutex> lock(points_lock_[i]);
                            old_neighbors[i].insert(neighbor.id);
                        }
                        {
                            std::lock_guard<std::mutex> inner_lock(points_lock_[neighbor.id]);
                            old_neighbors[neighbor.id].insert(i);
                        }
                    } else {
                        {
                            std::lock_guard<std::mutex> lock(points_lock_[i]);
                            new_neighbors[i].insert(neighbor.id);
                        }
                        {
                            std::lock_guard<std::mutex> inner_lock(points_lock_[neighbor.id]);
                            new_neighbors[neighbor.id].insert(i);
                        }
                        neighbor.old = true;
                    }
                }
            }
        }
    };
    parallelize_task(task);
}

void
ODescent::repair_no_in_edge() {
    auto in_edges_count = count_in_edges();

    Vector<int> replace_pos(
        data_num_,
        static_cast<int32_t>(std::min(data_num_ - 1, odescent_param_->max_degree) - 1),
        allocator_);
    auto min_in_degree = std::min(odescent_param_->min_in_degree, data_num_ - 1);
    for (int i = 0; i < data_num_; ++i) {
        auto& link = graph_[i].neighbors;
        int need_replace_loc = 0;
        while (in_edges_count[i] < min_in_degree &&
               need_replace_loc < static_cast<int>(link.size()) &&
               need_replace_loc < odescent_param_->max_degree) {
            uint32_t need_replace_id = link[need_replace_loc].id;
            bool has_connect = false;
            for (auto& neighbor : graph_[need_replace_id].neighbors) {
                if (neighbor.id == i) {
                    has_connect = true;
                    break;
                }
            }
            if (replace_pos[need_replace_id] >=
                static_cast<int>(graph_[need_replace_id].neighbors.size())) {
                replace_pos[need_replace_id] =
                    static_cast<int>(graph_[need_replace_id].neighbors.size()) - 1;
            }
            if (replace_pos[need_replace_id] > 0 &&
                replace_pos[need_replace_id] <
                    static_cast<int>(graph_[need_replace_id].neighbors.size()) &&
                not has_connect) {
                auto& replace_node =
                    graph_[need_replace_id].neighbors[replace_pos[need_replace_id]];
                auto replace_id = replace_node.id;
                if (in_edges_count[replace_id] > min_in_degree) {
                    in_edges_count[replace_id]--;
                    replace_node.id = i;
                    replace_node.distance = link[need_replace_loc].distance;
                    in_edges_count[i]++;
                }
                replace_pos[need_replace_id]--;
            }
            need_replace_loc++;
        }
    }
}

Vector<int>
ODescent::count_in_edges() {
    Vector<int> in_edges_count(data_num_, 0, allocator_);
    if (thread_pool_ != nullptr and data_num_ >= 4096) {
        Vector<std::atomic<int>> parallel_counts(static_cast<uint64_t>(data_num_), allocator_);
        auto initialize_counts = [&](int64_t start, int64_t end) {
            for (int64_t i = start; i < end; ++i) {
                parallel_counts[i].store(0, std::memory_order_relaxed);
            }
        };
        parallelize_task(initialize_counts);

        auto count_edges = [&](int64_t start, int64_t end) {
            for (int64_t i = start; i < end; ++i) {
                for (const auto& neighbor : graph_[i].neighbors) {
                    parallel_counts[neighbor.id].fetch_add(1, std::memory_order_relaxed);
                }
            }
        };
        parallelize_task(count_edges);

        auto copy_counts = [&](int64_t start, int64_t end) {
            for (int64_t i = start; i < end; ++i) {
                in_edges_count[i] = parallel_counts[i].load(std::memory_order_relaxed);
            }
        };
        parallelize_task(copy_counts);
    } else {
        for (int64_t i = 0; i < data_num_; ++i) {
            for (const auto& neighbor : graph_[i].neighbors) {
                in_edges_count[neighbor.id]++;
            }
        }
    }
    return in_edges_count;
}

void
ODescent::prune_graph() {
    auto in_edges_count = count_in_edges();

    auto min_in_degree = std::min(odescent_param_->min_in_degree, data_num_ - 1);
    auto task = [&, this](int64_t start, int64_t end) {
        for (int64_t loc = start; loc < end; ++loc) {
            auto& neighbors = graph_[loc].neighbors;
            std::sort(neighbors.begin(), neighbors.end());
            neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
            Vector<Node> candidates(allocator_);
            candidates.reserve(odescent_param_->max_degree);
            for (auto& neighbor : neighbors) {
                bool flag = true;
                int cur_in_edge = 0;
                {
                    std::lock_guard<std::mutex> lock(points_lock_[neighbor.id]);
                    cur_in_edge = in_edges_count[neighbor.id];
                }
                if (cur_in_edge > min_in_degree) {
                    for (auto& candidate : candidates) {
                        if (get_distance(neighbor.id, candidate.id) * odescent_param_->alpha <
                            neighbor.distance) {
                            flag = false;
                            {
                                std::lock_guard<std::mutex> lock(points_lock_[neighbor.id]);
                                in_edges_count[neighbor.id]--;
                            }
                            break;
                        }
                    }
                }
                if (flag) {
                    candidates.push_back(neighbor);
                }
            }
            neighbors.swap(candidates);
            if (neighbors.size() > odescent_param_->max_degree) {
                neighbors.resize(odescent_param_->max_degree);
            }
        }
    };
    parallelize_task(task);
}

void
ODescent::parallelize_task(const std::function<void(int64_t, int64_t)>& task) {
    if (this->thread_pool_ != nullptr and not this->thread_pool_->IsCurrentThread()) {
        Vector<std::future<void>> futures(allocator_);
        futures.reserve((data_num_ + odescent_param_->block_size - 1) /
                        odescent_param_->block_size);
        std::exception_ptr first_exception = nullptr;
        try {
            for (int64_t i = 0; i < data_num_; i += odescent_param_->block_size) {
                int64_t end = std::min(i + odescent_param_->block_size, data_num_);
                futures.push_back(thread_pool_->GeneralEnqueue(task, i, end));
            }
        } catch (...) {
            first_exception = std::current_exception();
        }
        // Workers reference builder state and temporary codes owned by the build session.
        // Drain every task before either owner can unwind and release that storage.
        for (auto& future : futures) {
            try {
                future.get();
            } catch (...) {
                if (first_exception == nullptr) {
                    first_exception = std::current_exception();
                }
            }
        }
        if (first_exception != nullptr) {
            std::rethrow_exception(first_exception);
        }
    } else {
        for (int64_t i = 0; i < data_num_; i += odescent_param_->block_size) {
            int64_t end = std::min(i + odescent_param_->block_size, data_num_);
            task(i, end);
        }
    }
}

void
ODescent::SaveGraph(GraphInterfacePtr& graph_storage, const InnerIdType* output_ids) {
    const auto* publish_ids = output_ids == nullptr ? valid_ids_ : output_ids;
    for (int i = 0; i < data_num_; ++i) {
        uint32_t id = i;
        if (publish_ids != nullptr) {
            id = publish_ids[i];
        }
        Vector<uint32_t> edges(allocator_);
        uint64_t size = graph_[i].neighbors.size();
        if (size > 0) {
            edges.resize(size);
            for (int j = 0; j < size; ++j) {
                edges[j] = graph_[i].neighbors[j].id;
                if (publish_ids != nullptr) {
                    edges[j] = publish_ids[graph_[i].neighbors[j].id];
                }
            }
        }
        graph_storage->InsertNeighborsById(id, edges);
    }
}

void
ODescent::init_one_edge(int64_t i,
                        const GraphInterfacePtr& graph_storage,
                        const std::function<uint32_t(uint32_t)>& id_map_func,
                        std::uniform_int_distribution<int64_t>& k_generate,
                        std::mt19937& rng) {
    UnorderedSet<uint32_t> ids_set(allocator_);
    ids_set.insert(i);
    graph_[i].neighbors.reserve(odescent_param_->max_degree);
    // extract graph from graph_storage
    uint64_t valid_id_count = 0;
    if (graph_storage != nullptr) {
        Vector<InnerIdType> edges(allocator_);
        InnerIdType id = i;
        if (valid_ids_ != nullptr) {
            id = valid_ids_[i];
        }
        graph_storage->GetNeighbors(id, edges);
        if (valid_ids_ == nullptr) {
            for (valid_id_count = 0; valid_id_count < edges.size(); ++valid_id_count) {
                uint32_t neighbor_loc = edges[valid_id_count];
                graph_[i].neighbors.emplace_back(neighbor_loc, get_distance(neighbor_loc, i));
                ids_set.insert(neighbor_loc);
            }
        } else {
            for (valid_id_count = 0; valid_id_count < edges.size(); ++valid_id_count) {
                uint32_t neighbor_loc = id_map_func(edges[valid_id_count]);
                graph_[i].neighbors.emplace_back(neighbor_loc, get_distance(neighbor_loc, i));
                ids_set.insert(neighbor_loc);
            }
        }
    }
    // fill with random points
    int64_t max_neighbors = std::min(data_num_ - 1, odescent_param_->max_degree);
    for (; valid_id_count < max_neighbors; ++valid_id_count) {
        uint32_t id = i;
        if (data_num_ - 1 < odescent_param_->max_degree) {
            id = (i + valid_id_count + 1) % data_num_;
            while (ids_set.find(id) != ids_set.end()) {
                id = (id + 1) % data_num_;
            }
        } else {
            while (ids_set.find(id) != ids_set.end()) {
                id = k_generate(rng);
            }
        }
        ids_set.insert(id);
        auto dist = get_distance(i, id);
        graph_[i].neighbors.emplace_back(id, dist);
        graph_[i].greast_neighbor_distance = std::max(graph_[i].greast_neighbor_distance, dist);
    }
}

}  // namespace vsag
