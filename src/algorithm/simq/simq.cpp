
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

#include "simq.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "analyzer/simq_analyzer.h"
#include "datacell/multi_vector_datacell_parameter.h"
#include "datacell/simq_split_storage.h"
#include "dataset_impl.h"
#include "impl/logger/logger.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "index_feature_list.h"
#include "inner_string_params.h"
#include "metric_type.h"
#include "query_context.h"
#include "simd/pipnn_half_simd.h"
#include "simq_utils.h"
#include "storage/serialization.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "typing.h"
#include "utils/multi_vector_input.h"
#include "utils/search_threshold.h"
#include "utils/timer.h"
#include "utils/util_functions.h"

namespace vsag {

static void
wait_all_futures(std::vector<std::future<void>>& futures);

namespace {

// Keep optional access local instead of coupling its dataflow to the search loops.
bool
matches_search_threshold(float distance, const std::optional<float>& threshold) {
    return not threshold.has_value() or (std::isfinite(distance) and distance <= threshold.value());
}

struct ClusterMemberEntry {
    InnerIdType vec_id;
    float distance;
};

std::string
dump_simq_statistics(const SearchStatistics& stats,
                     bool split_rerank,
                     uint64_t coarse_dist_cmp,
                     uint64_t coarse_probe_count,
                     uint64_t coarse_candidate_count,
                     uint64_t rerank_candidate_count,
                     uint64_t filtered_candidate_count,
                     uint64_t result_count,
                     bool limited_size_applied,
                     double coarse_ms,
                     double query_ms,
                     double sort_ms,
                     uint32_t mv_io_ms,
                     uint32_t mv_compute_ms,
                     uint32_t mv_candidates) {
    auto json = JsonType::Parse(stats.Dump());
    json["simq_coarse_dist_cmp"].SetUint64(coarse_dist_cmp);
    json["simq_coarse_probe_count"].SetUint64(coarse_probe_count);
    json["simq_coarse_candidate_count"].SetUint64(coarse_candidate_count);
    json["simq_rerank_candidate_count"].SetUint64(rerank_candidate_count);
    json["simq_filtered_candidate_count"].SetUint64(filtered_candidate_count);
    json["simq_result_count"].SetUint64(result_count);
    json["simq_limited_size_applied"].SetBool(limited_size_applied);
    json["simq_coarse_ms"].SetDouble(coarse_ms);
    json["simq_query_ms"].SetDouble(query_ms);
    json["simq_sort_ms"].SetDouble(sort_ms);
    json["simq_mv_io_ms"].SetInt(static_cast<int>(mv_io_ms));
    json["simq_mv_compute_ms"].SetInt(static_cast<int>(mv_compute_ms));
    json["simq_mv_candidates"].SetInt(static_cast<int>(mv_candidates));

    // Standard distance evaluation tracking (compatible with upstream PR #2545)
    uint64_t routing_dist_cmp = coarse_dist_cmp;
    uint64_t rerank_dist_cmp = stats.dist_cmp.load(std::memory_order_relaxed);
    uint64_t total_dist_cmp = routing_dist_cmp + rerank_dist_cmp;

    auto phase_json = JsonType::Parse("{}");
    phase_json["routing"].SetUint64(routing_dist_cmp);
    phase_json["rerank"].SetUint64(rerank_dist_cmp);
    json["distance_evaluations_by_phase"].SetJson(phase_json);

    json["distance_evaluations"].SetUint64(total_dist_cmp);

    auto backend_json = JsonType::Parse("{}");
    backend_json["fp32"].SetUint64(split_rerank ? routing_dist_cmp : total_dist_cmp);
    if (split_rerank) {
        backend_json["rabitq"].SetUint64(rerank_dist_cmp);
    }
    json["distance_evaluations_by_backend"].SetJson(backend_json);

    json["complete"].SetBool(true);

    return json.Dump();
}

uint64_t
read_dist_cmp(const DatasetPtr& result_ds) {
    if (result_ds == nullptr) {
        return 0;
    }
    auto values = result_ds->GetStatistics({"dist_cmp"});
    if (values.empty() || values[0].empty()) {
        return 0;
    }
    return std::strtoull(values[0].c_str(), nullptr, 10);
}

// Both HGraphs own independent quantizer models. Only decoded vectors cross
// graph boundaries; encoded pair distances always use the document model.
JsonType
simq_graph_parameters(const std::string& quantization,
                      int64_t threads,
                      bool support_duplicate,
                      bool deduplicate_storage) {
    auto param = JsonType::Parse(
        R"({"max_degree":32,"ef_construction":50,"use_reorder":false,"graph_type":"pipnn","build_by_base":true})");
    param["support_duplicate"].SetBool(support_duplicate);
    param["deduplicate_storage"].SetBool(deduplicate_storage);
    param["base_quantization_type"].SetString(quantization);
    param["build_thread_count"].SetInt(threads);
    return param;
}

// Bounded FP32 staging for graph APIs, not a full representative-vector copy.
void
insert_simq_representatives(const std::shared_ptr<HGraph>& graph,
                            const std::vector<uint64_t>& ids,
                            const uint8_t* codes,
                            const FlattenInterfacePtr& storage,
                            int64_t dim) {
    constexpr uint64_t batch_limit = 4096;
    const auto code_size = storage->GetQuantizerCodeSize();
    for (uint64_t offset = 0; offset < ids.size(); offset += batch_limit) {
        const uint64_t count = std::min(batch_limit, static_cast<uint64_t>(ids.size()) - offset);
        std::vector<float> scratch(count * dim);
        std::vector<int64_t> labels(count);
        for (uint64_t i = 0; i < count; ++i) {
            labels[i] = static_cast<int64_t>(ids[offset + i]);
            CHECK_ARGUMENT(
                ids[offset + i] <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "SIMQ representative id exceeds int64 range");
            storage->Decode(codes + ids[offset + i] * code_size, scratch.data() + i * dim);
        }
        auto ds = Dataset::Make()
                      ->NumElements(static_cast<int64_t>(count))
                      ->Dim(dim)
                      ->Float32Vectors(scratch.data())
                      ->Ids(labels.data())
                      ->Owner(false);
        if (offset == 0) {
            graph->Build(ds);
        } else {
            graph->Add(ds);
        }
    }
}

class HGraphDynamicClustering {
public:
    HGraphDynamicClustering(float init_cluster_ratio,
                            int64_t max_cluster_size,
                            int64_t split_start_idx,
                            int64_t random_seed,
                            int64_t build_thread_count,
                            bool enable_build_centroid_updates,
                            IndexCommonParam common_param,
                            FlattenInterfacePtr storage,
                            std::string quantization)
        : init_cluster_ratio_(init_cluster_ratio),
          max_cluster_size_(static_cast<int>(max_cluster_size)),
          split_start_idx_(static_cast<int>(split_start_idx)),
          random_seed_(static_cast<int>(random_seed)),
          build_thread_count_(build_thread_count),
          enable_build_centroid_updates_(enable_build_centroid_updates),
          common_param_(std::move(common_param)),
          storage_(std::move(storage)),
          quantization_(std::move(quantization)) {
        token_codes_ = std::dynamic_pointer_cast<TokenCodeInterface>(storage_);
        CHECK_ARGUMENT(token_codes_ != nullptr, "simq token-code capability missing");
    }

    ~HGraphDynamicClustering() = default;

    void
    Fit(const uint8_t* codes,
        int64_t num_vecs,
        int64_t dim,
        const std::shared_ptr<SafeThreadPool>& thread_pool);

    std::atomic<uint64_t> center_update_count_{0};
    std::vector<int> cluster_centers_;
    std::unordered_map<int, std::vector<ClusterMemberEntry>> clusters_;
    std::vector<int> vec_to_cluster_;

private:
    void
    build_hgraph(const std::vector<int>& center_ids, int64_t dim);

    int
    find_nearest_cluster(int vec_id) const;

    float
    ip_distance(int v1, int v2) const;

    static void
    sorted_insert(std::vector<ClusterMemberEntry>& members, InnerIdType vec_id, float dist);

    int
    split_cluster(int old_center_id);

    struct ClusterCenterState {
        std::vector<double> sum;
        std::vector<float> mean;
        std::vector<uint8_t> encoded_mean;
    };
    // Document-quantizer codes are never reused as HGraph-quantizer codes.
    std::unordered_map<int, ClusterCenterState> centers_;
    const float*
    center_vector(int cid) const {
        return centers_.at(cid).mean.data();
    }
    void
    refresh_center(int cid, bool in_graph);
    void
    split_overflow_clusters(int cid);
    void
    fit_fixed_centers(const std::vector<int>& all_indices,
                      int64_t first,
                      const std::shared_ptr<SafeThreadPool>& thread_pool);
    void
    rebuild_center_sum(int cid);
    void
    insert_token(int vid, int nearest, bool allow_split = true);
    float init_cluster_ratio_;
    int max_cluster_size_;
    int split_start_idx_;
    int random_seed_;
    int64_t build_thread_count_;
    bool enable_build_centroid_updates_;
    IndexCommonParam common_param_;

    FlattenInterfacePtr storage_;
    std::shared_ptr<TokenCodeInterface> token_codes_;
    std::string quantization_;
    const uint8_t* codes_{nullptr};
    uint64_t code_size_{0};
    int64_t num_vecs_{0};
    int64_t dim_{0};

    std::shared_ptr<HGraph> hgraph_{nullptr};
};

void
HGraphDynamicClustering::build_hgraph(const std::vector<int>& center_ids, int64_t dim) {
    IndexCommonParam cp = common_param_;
    cp.metric_ = MetricType::METRIC_TYPE_IP;
    cp.repr_ = RecordRepr::DENSE;
    cp.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    cp.dim_ = dim;

    auto param = HGraph::CheckAndMappingExternalParam(
        simq_graph_parameters(quantization_,
                              build_thread_count_,
                              false,
                              false),  // clustering-internal HGraph: duplicates never suppressed
        cp);
    hgraph_ = std::make_shared<HGraph>(param, cp);
    std::vector<uint64_t> center_ids_u64(center_ids.begin(), center_ids.end());
    insert_simq_representatives(hgraph_, center_ids_u64, codes_, storage_, dim);
}

int
HGraphDynamicClustering::find_nearest_cluster(int vec_id) const {
    if (vec_id < 0 || vec_id >= num_vecs_) {
        return cluster_centers_.empty() ? 0 : cluster_centers_[0];
    }

    thread_local std::vector<float> query;
    query.resize(static_cast<uint64_t>(dim_));
    storage_->Decode(codes_ + static_cast<uint64_t>(vec_id) * code_size_, query.data());
    auto query_ds = Dataset::Make();
    query_ds->NumElements(1)->Dim(dim_)->Float32Vectors(query.data())->Owner(false);
    auto result = hgraph_->KnnSearch(query_ds, 1, R"({"hgraph": {"ef_search": 100}})", nullptr);

    if (!result || result->GetIds() == nullptr || result->GetDim() == 0) {
        return cluster_centers_.empty() ? 0 : cluster_centers_[0];
    }

    int nearest_id = static_cast<int>(result->GetIds()[0]);

    return clusters_.count(nearest_id) != 0 ? nearest_id : cluster_centers_.front();
}

float
HGraphDynamicClustering::ip_distance(int v1, int v2) const {
    const auto center = centers_.find(v2);
    const auto* center_code = center == centers_.end()
                                  ? codes_ + static_cast<uint64_t>(v2) * code_size_
                                  : center->second.encoded_mean.data();
    return token_codes_->ComputeTokenCodes(codes_ + static_cast<uint64_t>(v1) * code_size_,
                                           center_code);
}

void
HGraphDynamicClustering::sorted_insert(std::vector<ClusterMemberEntry>& members,
                                       InnerIdType vec_id,
                                       float dist) {
    auto it = std::lower_bound(
        members.begin(), members.end(), dist, [](const ClusterMemberEntry& e, float val) {
            return e.distance < val;
        });
    members.insert(it, {vec_id, dist});
}

void
HGraphDynamicClustering::rebuild_center_sum(int cid) {
    // Membership changes occur only before workers start or under the graph write lock.
    auto& center = centers_[cid];
    center.sum.assign(dim_, 0.0);
    center.mean.resize(dim_);
    center.encoded_mean.resize(code_size_);
    std::vector<float> decoded(dim_);
    const auto& members = clusters_.at(cid);
    CHECK_ARGUMENT(not members.empty(), "simq: cannot initialize an empty cluster");
    for (const auto& member : members) {
        storage_->Decode(codes_ + static_cast<uint64_t>(member.vec_id) * code_size_,
                         decoded.data());
        for (int64_t d = 0; d < dim_; ++d) {
            center.sum[d] += decoded[d];
        }
    }
    const auto member_count = static_cast<double>(members.size());
    for (int64_t d = 0; d < dim_; ++d) {
        center.mean[d] = static_cast<float>(center.sum[d] / member_count);
    }
    token_codes_->EncodeToken(center.mean.data(), center.encoded_mean.data());
}

void
HGraphDynamicClustering::insert_token(int vid, int nearest, bool allow_split) {
    const bool valid_assignment = vid >= 0 and vid < num_vecs_ and clusters_.count(nearest) != 0;
    CHECK_ARGUMENT(valid_assignment, "simq: invalid token assignment");
    const float dist = ip_distance(vid, nearest);
    sorted_insert(clusters_.at(nearest), static_cast<InnerIdType>(vid), dist);
    vec_to_cluster_[vid] = nearest;
    thread_local std::vector<float> decoded;
    decoded.resize(static_cast<uint64_t>(dim_));
    storage_->Decode(codes_ + static_cast<uint64_t>(vid) * code_size_, decoded.data());
    auto& sum = centers_.at(nearest).sum;
    for (int64_t d = 0; d < dim_; ++d) {
        sum[d] += decoded[d];
    }
    refresh_center(nearest, true);
    if (allow_split and static_cast<int>(clusters_.at(nearest).size()) > max_cluster_size_) {
        split_overflow_clusters(nearest);
    }
}

void
HGraphDynamicClustering::refresh_center(int cid, bool in_graph) {
    auto& members = clusters_.at(cid);
    CHECK_ARGUMENT(not members.empty(), "simq: cannot update an empty cluster");
    auto& center = centers_.at(cid);
    auto& mean = center.mean;
    const auto& sum = center.sum;
    mean.resize(dim_);
    for (int64_t d = 0; d < dim_; ++d) {
        mean[d] = static_cast<float>(sum[d] / static_cast<double>(members.size()));
    }
    token_codes_->EncodeToken(mean.data(), center.encoded_mean.data());
    for (auto& member : members) {
        member.distance = ip_distance(static_cast<int>(member.vec_id), cid);
    }
    std::sort(members.begin(), members.end(), [](const auto& a, const auto& b) {
        return a.distance == b.distance ? a.vec_id < b.vec_id : a.distance < b.distance;
    });
    if (in_graph) {
        auto data = Dataset::Make();
        data->NumElements(1)->Dim(dim_)->Float32Vectors(mean.data())->Owner(false);
        CHECK_ARGUMENT(hgraph_->UpdateVector(cid, data, true), "simq: center update failed");
    }
    ++center_update_count_;
}

int
HGraphDynamicClustering::split_cluster(int old_center_id) {
    // The caller holds the exclusive graph lock (or there is only one worker).
    // HGraph's own Add acquires neighbor locks internally; temporarily remove
    // extra vector read locking to avoid recursive acquisition of those locks.
    struct RestoreVectorLocks {
        HGraph* graph;
        ~RestoreVectorLocks() {
            if (graph != nullptr) {
                graph->SetClusterVectorNodeLocks(true);
            }
        }
    } restore{enable_build_centroid_updates_ ? hgraph_.get() : nullptr};
    if (restore.graph != nullptr) {
        restore.graph->SetClusterVectorNodeLocks(false);
    }
    auto it = clusters_.find(old_center_id);
    if (it == clusters_.end()) {
        return -1;  // Cluster not found
    }
    auto& cluster = it->second;

    if (cluster.empty() || static_cast<int>(cluster.size()) < split_start_idx_) {
        return -1;  // Not enough elements to split
    }

    const auto split_it = cluster.begin() + (split_start_idx_ - 1);
    // Starting from the far end prefers a token in the moved partition.
    const auto candidate = std::find_if(cluster.rbegin(), cluster.rend(), [&](const auto& entry) {
        return clusters_.count(static_cast<int>(entry.vec_id)) == 0;
    });
    CHECK_ARGUMENT(candidate != cluster.rend(), "simq: split requires a fresh center label");
    const auto new_center_id = static_cast<int>(candidate->vec_id);
    if (candidate != cluster.rbegin() and
        (enable_build_centroid_updates_ or candidate.base() <= split_it)) {
        std::iter_swap(candidate, cluster.rbegin());
    }

    if (new_center_id < 0 || new_center_id >= num_vecs_) {
        return -1;
    }

    std::vector<ClusterMemberEntry> to_move(split_it, cluster.end());
    cluster.erase(split_it, cluster.end());

    std::vector<ClusterMemberEntry> new_cluster;
    new_cluster.push_back({static_cast<InnerIdType>(new_center_id), 0.0F});
    vec_to_cluster_[new_center_id] = new_center_id;

    for (auto& m : to_move) {
        if (static_cast<int>(m.vec_id) == new_center_id) {
            continue;
        }
        float d = ip_distance(static_cast<int>(m.vec_id), new_center_id);
        sorted_insert(new_cluster, m.vec_id, d);
        vec_to_cluster_[m.vec_id] = new_center_id;
    }

    clusters_[new_center_id] = std::move(new_cluster);
    cluster_centers_.push_back(new_center_id);
    std::vector<float> fixed_center;
    const float* center;
    if (enable_build_centroid_updates_) {
        // Splitting changes membership; rebuild both sums before publishing either mean.
        rebuild_center_sum(old_center_id);
        rebuild_center_sum(new_center_id);
        refresh_center(old_center_id, true);
        refresh_center(new_center_id, false);
        center = center_vector(new_center_id);
    } else {
        fixed_center.resize(dim_);
        storage_->Decode(codes_ + new_center_id * code_size_, fixed_center.data());
        center = fixed_center.data();
    }

    auto label = static_cast<int64_t>(new_center_id);
    auto new_ds = Dataset::Make();
    new_ds->NumElements(1)->Dim(dim_)->Float32Vectors(center)->Ids(&label)->Owner(false);
    auto failed = hgraph_->Add(new_ds);
    CHECK_ARGUMENT(failed.empty(), "simq: new cluster label already exists");
    return new_center_id;
}

void
HGraphDynamicClustering::split_overflow_clusters(int cid) {
    // The caller holds the graph write lock, or no insertion workers are running.
    std::vector<int> pending{cid};
    while (not pending.empty()) {
        const auto current = pending.back();
        pending.pop_back();
        if (clusters_.at(current).size() <= static_cast<uint64_t>(max_cluster_size_)) {
            continue;
        }
        const auto created = split_cluster(current);
        CHECK_ARGUMENT(created >= 0, "simq: failed to split an overflowing cluster");
        pending.push_back(current);
        pending.push_back(created);
    }
}

void
HGraphDynamicClustering::fit_fixed_centers(const std::vector<int>& all_indices,
                                           int64_t first,
                                           const std::shared_ptr<SafeThreadPool>& thread_pool) {
    constexpr int64_t batch_size = 10000;
    for (int64_t start = first; start < num_vecs_; start += batch_size) {
        const int64_t count = std::min(batch_size, num_vecs_ - start);
        std::vector<int> assignments(count);
        const auto assign = [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                assignments[i] = find_nearest_cluster(all_indices[start + i]);
            }
        };
        if (thread_pool && not thread_pool->IsCurrentThread() && build_thread_count_ > 1 &&
            count > 100) {
            const int64_t chunk_size = (count + build_thread_count_ - 1) / build_thread_count_;
            std::vector<std::future<void>> futures;
            futures.reserve((count + chunk_size - 1) / chunk_size);
            try {
                for (int64_t begin = 0; begin < count; begin += chunk_size) {
                    const auto end = std::min(begin + chunk_size, count);
                    futures.emplace_back(
                        thread_pool->GeneralEnqueue([&, begin, end]() { assign(begin, end); }));
                }
            } catch (...) {
                for (auto& future : futures) {
                    if (future.valid()) {
                        future.wait();
                    }
                }
                throw;
            }
            wait_all_futures(futures);
        } else {
            assign(0, count);
        }
        // The graph changes only after all assignments in the batch have completed.
        for (int64_t i = 0; i < count; ++i) {
            const int vid = all_indices[start + i];
            const int nearest = assignments[i];
            auto& members = clusters_.at(nearest);
            sorted_insert(members, static_cast<InnerIdType>(vid), ip_distance(vid, nearest));
            vec_to_cluster_[vid] = nearest;
            if (static_cast<int>(members.size()) > max_cluster_size_) {
                split_cluster(nearest);
            }
        }
    }
}

void
HGraphDynamicClustering::Fit(const uint8_t* codes,
                             int64_t num_vecs,
                             int64_t dim,
                             const std::shared_ptr<SafeThreadPool>& thread_pool) {
    codes_ = codes;
    code_size_ = storage_->GetQuantizerCodeSize();
    CHECK_ARGUMENT(code_size_ > 0, "simq: empty token encoding");
    num_vecs_ = num_vecs;
    dim_ = dim;

    vec_to_cluster_.assign(num_vecs, -1);

    auto num_init =
        std::max(1, static_cast<int>(static_cast<float>(num_vecs) * init_cluster_ratio_));
    std::vector<int> all_indices(num_vecs);
    std::iota(all_indices.begin(), all_indices.end(), 0);
    std::mt19937 rng(random_seed_);
    std::shuffle(all_indices.begin(), all_indices.end(), rng);

    std::vector<int> init_centers(all_indices.begin(), all_indices.begin() + num_init);

    cluster_centers_ = init_centers;
    for (int cid : init_centers) {
        auto& cluster = clusters_[cid];
        cluster.clear();
        cluster.push_back({static_cast<InnerIdType>(cid), 0.0F});
        vec_to_cluster_[cid] = cid;
        if (enable_build_centroid_updates_) {
            rebuild_center_sum(cid);
        }
    }

    build_hgraph(init_centers, dim);
    if (not enable_build_centroid_updates_) {
        fit_fixed_centers(all_indices, num_init, thread_pool);
        return;
    }
    hgraph_->SetClusterVectorNodeLocks(true);

    const auto insertion_start = std::chrono::steady_clock::now();
    const int64_t first = num_init;
    const int64_t workers =
        std::max<int64_t>(1, std::min<int64_t>(build_thread_count_, num_vecs_ - first));
    if (workers > 1) {
        // A dedicated VSAG pool avoids nested HGraph Add work blocking on the
        // same saturated pool while this worker holds the graph write lock.
        auto insertion_pool = SafeThreadPool::FactoryDefaultThreadPool();
        insertion_pool->SetPoolSize(workers);
        std::shared_mutex graph_mutex;
        std::atomic<int64_t> next{first};
        std::atomic<bool> stop{false};
        std::vector<std::future<void>> futures;
        try {
            for (int64_t t = 0; t < workers; ++t) {
                futures.push_back(insertion_pool->GeneralEnqueue([&]() {
                    try {
                        while (not stop.load(std::memory_order_relaxed)) {
                            const int64_t pos = next.fetch_add(1, std::memory_order_relaxed);
                            if (pos >= num_vecs_) {
                                break;
                            }
                            const int vid = all_indices[pos];
                            int nearest;
                            bool overflow = false;
                            {
                                std::shared_lock<std::shared_mutex> graph_read(graph_mutex);
                                nearest = find_nearest_cluster(vid);
                                // Reuse the HGraph node's existing PointsMutex write lock.
                                auto node_write = hgraph_->AcquireClusterNodeWriteLock(nearest);
                                insert_token(vid, nearest, false);
                                overflow = clusters_.at(nearest).size() > max_cluster_size_;
                            }
                            if (overflow) {
                                // Release both read/node locks before acquiring graph write.
                                std::unique_lock<std::shared_mutex> graph_write(graph_mutex);
                                if (clusters_.at(nearest).size() > max_cluster_size_) {
                                    split_overflow_clusters(nearest);
                                }
                            }
                        }
                    } catch (...) {
                        stop.store(true, std::memory_order_relaxed);
                        throw;
                    }
                }));
            }
        } catch (...) {
            stop.store(true, std::memory_order_relaxed);
            for (auto& future : futures) {
                future.wait();
            }
            throw;
        }
        // Drain every worker before any captured build state can be destroyed.
        std::exception_ptr error;
        for (auto& future : futures) {
            try {
                future.get();
            } catch (...) {
                if (not error) {
                    error = std::current_exception();
                }
            }
        }
        if (error) {
            std::rethrow_exception(error);
        }
    } else {
        for (int64_t pos = first; pos < num_vecs_; ++pos) {
            const int vid = all_indices[pos];
            insert_token(vid, find_nearest_cluster(vid));
        }
    }
    const double insertion_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - insertion_start).count();
    std::cerr << "SIMQ_TOKEN_INSERT_PROFILE threads=" << workers << " tokens=" << num_vecs_ - first
              << " seconds=" << insertion_seconds << " center_updates=" << center_update_count_
              << '\n';
}

}  // anonymous namespace

SIMQ::SIMQ(const SIMQParameterPtr& param, const IndexCommonParam& common_param)
    : InnerIndexInterface(param, common_param),
      representative_codes_(common_param.allocator_.get()),
      common_param_(common_param),
      cluster_lists_(allocator_),
      vec_to_cluster_(allocator_),
      token_to_doc_(allocator_),
      token_to_offset_(allocator_),
      token_to_dist_(allocator_),
      cluster_token_counts_(allocator_) {
    if (param->rabitq_split.enabled) {
        CHECK_ARGUMENT(common_param.data_type_ == DataTypes::DATA_TYPE_FLOAT,
                       "SIMQ split requires float32 input");
        mv_codes_ = MakeSIMQSplitStorage(
            param->base_codes_param->io_parameter, common_param, param->rabitq_split);
    } else {
        mv_codes_ = FlattenInterface::MakeInstance(param->base_codes_param, common_param);
    }
    token_codes_ = std::dynamic_pointer_cast<TokenCodeInterface>(mv_codes_);
    CHECK_ARGUMENT(token_codes_ != nullptr, "simq token-code capability missing");
    quantization_type_ = param->quantization_type;
    representative_quantization_type_ = quantization_type_;
    init_cluster_ratio_ = param->init_cluster_ratio;
    max_cluster_size_ = param->max_cluster_size;
    split_start_idx_ = param->split_start_idx;
    random_seed_ = param->random_seed;
    default_coarse_k_ = param->coarse_k;
    default_rerank_k_ = param->rerank_k;
    split_delay_seconds_ = param->split_delay_seconds;
    enable_build_centroid_updates_ = param->enable_build_centroid_updates;
    support_duplicate_ = param->support_duplicate;
    deduplicate_storage_ = param->deduplicate_storage;
    this->has_raw_vector_ = not param->rabitq_split.enabled;
}

SIMQ::~SIMQ() = default;

std::vector<int64_t>
SIMQ::Build(const DatasetPtr& data) {
    std::unique_lock lock(global_mutex_);

    final_graph_build_count_ = 0;
    const MultiVectorInput input(
        *data, common_param_.data_type_ == DataTypes::DATA_TYPE_FP16, dim_);

    int64_t mv_dim = data->GetMultiVectorDim();
    int64_t num_docs = data->GetNumElements();
    CHECK_ARGUMENT(num_docs >= 0, "SIMQ document count must not be negative");
    CHECK_ARGUMENT(static_cast<uint64_t>(num_docs) <= std::numeric_limits<InnerIdType>::max(),
                   "SIMQ document count exceeds capacity");
    const int64_t* labels = data->GetIds();
    CHECK_ARGUMENT(labels != nullptr, "simq build: labels (ids) is nullptr");

    uint64_t total_vecs = 0;
    for (int64_t i = 0; i < num_docs; ++i) {
        input.validate(i);
        total_vecs += input.length(i);
    }
    CHECK_ARGUMENT(total_vecs > 0, "simq build: total number of vectors must be > 0");

    CHECK_ARGUMENT(total_vecs <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
                   "simq token count exceeds clustering ID capacity");
    Vector<InnerIdType> vec_to_doc(total_vecs, allocator_);

    token_to_doc_.resize(total_vecs);
    token_to_offset_.resize(total_vecs);
    token_to_dist_.resize(total_vecs, 0.0F);

    uint64_t vec_off = 0;
    for (int64_t i = 0; i < num_docs; ++i) {
        for (uint32_t t = 0; t < input.length(i); ++t) {
            vec_to_doc[vec_off + t] = static_cast<InnerIdType>(i);
            token_to_doc_[vec_off + t] = static_cast<InnerIdType>(i);
            token_to_offset_[vec_off + t] = t;
        }
        vec_off += input.length(i);
    }

    total_count_ = static_cast<uint64_t>(num_docs);

    // Deterministic bounded sample; never allocate total_tokens * dim FP32.
    CHECK_ARGUMENT(mv_dim > 0, "SIMQ training dimension must be positive");
    CHECK_ARGUMENT(total_vecs <= std::numeric_limits<uint64_t>::max() /
                                     (static_cast<uint64_t>(mv_dim) * sizeof(float)),
                   "SIMQ training size overflow");
    const uint64_t sample_count = std::min<uint64_t>(total_vecs, 4096);
    {
        Vector<float> sample(sample_count * mv_dim, allocator_);
        std::mt19937_64 rng(random_seed_);
        std::uniform_int_distribution<uint64_t> pick(0, total_vecs - 1);
        for (uint64_t i = 0; i < sample_count; ++i) {
            const auto tid = sample_count == total_vecs ? i : pick(rng);
            auto* output = sample.data() + i * mv_dim;
            const auto* token = input.token(token_to_doc_[tid], token_to_offset_[tid], output);
            if (input.fp16 == nullptr) {
                std::memcpy(output, token, mv_dim * sizeof(float));
            }
        }
        mv_codes_->Train(sample.data(), sample_count);
    }
    mv_codes_->Resize(static_cast<InnerIdType>(num_docs));
    Vector<float> token_scratch(input.fp16 == nullptr ? 0 : input.dim, allocator_);
    if (input.fp16 != nullptr) {
        for (int64_t i = 0; i < num_docs; ++i) {
            token_codes_->InsertFloat16Document(
                input.fp16[i], static_cast<InnerIdType>(i), token_scratch.data());
        }
    } else {
        mv_codes_->BatchInsertVector(input.fp32, static_cast<InnerIdType>(num_docs), nullptr);
    }

    for (int64_t i = 0; i < num_docs; ++i) {
        this->label_table_->Insert(static_cast<InnerIdType>(i), labels[i]);
    }

    const auto code_size = mv_codes_->GetQuantizerCodeSize();
    CHECK_ARGUMENT(code_size != 0, "SIMQ token code size must be nonzero");
    CHECK_ARGUMENT(total_vecs <= std::numeric_limits<uint64_t>::max() / code_size,
                   "SIMQ token code size overflow");
    Vector<uint8_t> encoded_tokens(total_vecs * code_size, allocator_);
    for (uint64_t tid = 0; tid < total_vecs; ++tid) {
        const auto* token =
            input.token(token_to_doc_[tid], token_to_offset_[tid], token_scratch.data());
        token_codes_->EncodeToken(token, encoded_tokens.data() + tid * code_size);
    }
    run_clustering(encoded_tokens.data(), vec_to_doc, static_cast<int64_t>(total_vecs), mv_dim);
    build_rep_hgraph(encoded_tokens.data(), mv_dim);

    return {};
}

void
SIMQ::run_clustering(const uint8_t* token_codes,
                     const Vector<InnerIdType>& vec_to_doc,
                     int64_t num_vecs,
                     int64_t dim) {
    HGraphDynamicClustering clustering(init_cluster_ratio_,
                                       max_cluster_size_,
                                       split_start_idx_,
                                       random_seed_,
                                       static_cast<int64_t>(build_thread_count_),
                                       enable_build_centroid_updates_,
                                       common_param_,
                                       mv_codes_,
                                       quantization_type_);
    clustering.Fit(token_codes, num_vecs, dim, this->thread_pool_);
    center_update_count_ = clustering.center_update_count_;
    // Verify membership and capacity after all workers finish.
    if (enable_build_centroid_updates_) {
        std::vector<uint8_t> seen(static_cast<uint64_t>(num_vecs), 0);
        uint64_t assigned = 0;
        for (const auto& [cid, members] : clustering.clusters_) {
            CHECK_ARGUMENT(members.size() <= static_cast<uint64_t>(max_cluster_size_),
                           "simq: overflowing final cluster");
            for (const auto& member : members) {
                CHECK_ARGUMENT(member.vec_id < num_vecs, "simq: invalid member token");
                CHECK_ARGUMENT(not seen[member.vec_id], "simq: duplicate member token");
                CHECK_ARGUMENT(clustering.vec_to_cluster_[member.vec_id] == cid,
                               "simq: inconsistent token assignment");
                seen[member.vec_id] = 1;
                ++assigned;
            }
        }
        CHECK_ARGUMENT(assigned == num_vecs, "simq: missing member tokens");
    }

    auto nc = static_cast<int64_t>(clustering.cluster_centers_.size());
    num_clusters_ = nc;

    std::unordered_map<int, int> center_to_idx;
    center_to_idx.reserve(static_cast<uint64_t>(nc));
    for (int idx = 0; idx < nc; ++idx) {
        center_to_idx[clustering.cluster_centers_[idx]] = idx;
    }

    std::vector<std::unordered_set<InnerIdType>> cluster_doc_sets(static_cast<uint64_t>(nc));
    for (int64_t v = 0; v < num_vecs; ++v) {
        int cid = clustering.vec_to_cluster_[v];
        cluster_doc_sets[static_cast<uint64_t>(center_to_idx.at(cid))].insert(vec_to_doc[v]);
    }

    cluster_lists_.resize(static_cast<uint64_t>(nc), Vector<InnerIdType>(allocator_));
    for (int idx = 0; idx < nc; ++idx) {
        for (InnerIdType doc_id : cluster_doc_sets[static_cast<uint64_t>(idx)]) {
            cluster_lists_[static_cast<uint64_t>(idx)].push_back(doc_id);
        }
    }

    std::vector<float> vec_to_dist(static_cast<uint64_t>(num_vecs), 0.0F);
    for (auto& [cid, members] : clustering.clusters_) {
        for (auto& m : members) {
            vec_to_dist[m.vec_id] = m.distance;
        }
    }

    vec_to_cluster_.resize(static_cast<uint64_t>(num_vecs));
    cluster_token_counts_.assign(static_cast<uint64_t>(nc), 0);
    for (int64_t v = 0; v < num_vecs; ++v) {
        int cid = clustering.vec_to_cluster_[v];
        auto idx = static_cast<InnerIdType>(center_to_idx.at(cid));
        vec_to_cluster_[v] = idx;
        token_to_dist_[v] = vec_to_dist[v];
        ++cluster_token_counts_[idx];
    }
}

void
SIMQ::build_fixed_representatives(const uint8_t* codes,
                                  int64_t dim,
                                  const std::vector<std::vector<InnerIdType>>& members) {
    const auto code_size = mv_codes_->GetQuantizerCodeSize();
    const auto select_representative = [&](uint64_t cid) {
        thread_local std::vector<float> mean;
        thread_local std::vector<float> decoded;
        thread_local std::vector<uint8_t> mean_code;
        mean.assign(dim, 0.0F);
        decoded.resize(dim);
        mean_code.resize(code_size);
        CHECK_ARGUMENT(not members[cid].empty(), "simq empty partition");
        for (const auto tid : members[cid]) {
            mv_codes_->Decode(codes + tid * code_size, decoded.data());
            for (int64_t d = 0; d < dim; ++d) {
                mean[d] += decoded[d];
            }
        }
        for (auto& value : mean) {
            value /= static_cast<float>(members[cid].size());
        }
        token_codes_->EncodeToken(mean.data(), mean_code.data());
        float best = std::numeric_limits<float>::max();
        auto representative = members[cid].front();
        for (const auto tid : members[cid]) {
            const auto distance =
                token_codes_->ComputeTokenCodes(mean_code.data(), codes + tid * code_size);
            if (distance < best) {
                best = distance;
                representative = tid;
            }
        }
        std::memcpy(representative_codes_.data() + cid * code_size,
                    codes + representative * code_size,
                    code_size);
    };

    if (this->thread_pool_ && not this->thread_pool_->IsCurrentThread() && members.size() > 10) {
        std::vector<std::future<void>> futures;
        futures.reserve(members.size());
        try {
            for (uint64_t cid = 0; cid < members.size(); ++cid) {
                futures.emplace_back(
                    this->thread_pool_->GeneralEnqueue([&, cid]() { select_representative(cid); }));
            }
        } catch (...) {
            for (auto& future : futures) {
                if (future.valid()) {
                    future.wait();
                }
            }
            throw;
        }
        wait_all_futures(futures);
    } else {
        for (uint64_t cid = 0; cid < members.size(); ++cid) {
            select_representative(cid);
        }
    }

    std::vector<uint64_t> labels(members.size());
    std::iota(labels.begin(), labels.end(), uint64_t{0});
    insert_simq_representatives(rep_hgraph_, labels, representative_codes_.data(), mv_codes_, dim);
}

void
SIMQ::build_rep_hgraph(const uint8_t* codes, int64_t dim) {
    const auto cluster_count = static_cast<uint64_t>(num_clusters_);
    const auto code_size = mv_codes_->GetQuantizerCodeSize();
    std::vector<std::vector<InnerIdType>> members(cluster_count);
    for (uint64_t tid = 0; tid < vec_to_cluster_.size(); ++tid) {
        members[vec_to_cluster_[tid]].push_back(static_cast<InnerIdType>(tid));
    }
    representative_quantization_type_ = quantization_type_;
    representative_codes_.resize(cluster_count * code_size);
    IndexCommonParam cp = common_param_;
    cp.metric_ = MetricType::METRIC_TYPE_IP;
    cp.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    cp.repr_ = RecordRepr::DENSE;
    cp.dim_ = dim;
    auto param = HGraph::CheckAndMappingExternalParam(
        simq_graph_parameters(quantization_type_,
                              static_cast<int64_t>(build_thread_count_),
                              support_duplicate_,
                              deduplicate_storage_),
        cp);
    rep_hgraph_ = std::make_shared<HGraph>(param, cp);
    if (not enable_build_centroid_updates_) {
        build_fixed_representatives(codes, dim, members);
    } else {
        build_online_representatives(codes, dim, members);
    }
    for (uint64_t tid = 0; tid < vec_to_cluster_.size(); ++tid) {
        token_to_dist_[tid] = token_codes_->ComputeTokenCodes(
            codes + tid * code_size,
            representative_codes_.data() + vec_to_cluster_[tid] * code_size);
    }
    ++final_graph_build_count_;
}

void
SIMQ::build_online_representatives(const uint8_t* codes,
                                   int64_t dim,
                                   const std::vector<std::vector<InnerIdType>>& members) {
    const auto cluster_count = static_cast<uint64_t>(members.size());
    const auto code_size = mv_codes_->GetQuantizerCodeSize();
    constexpr uint64_t batch_limit = 4096;
    for (uint64_t offset = 0; offset < cluster_count; offset += batch_limit) {
        const uint64_t count = std::min(batch_limit, cluster_count - offset);
        std::vector<float> means(count * dim);
        std::vector<int64_t> labels(count);
        const auto compute_mean = [&](uint64_t i) {
            const auto cid = offset + i;
            CHECK_ARGUMENT(not members[cid].empty(), "simq empty partition");
            std::vector<double> sum(dim, 0.0);
            std::vector<float> decoded(dim);
            for (auto tid : members[cid]) {
                mv_codes_->Decode(codes + static_cast<uint64_t>(tid) * code_size, decoded.data());
                for (int64_t d = 0; d < dim; ++d) {
                    sum[d] += decoded[d];
                }
            }
            auto* mean = means.data() + i * dim;
            const auto member_count = static_cast<double>(members[cid].size());
            for (int64_t d = 0; d < dim; ++d) {
                mean[d] = static_cast<float>(sum[d] / member_count);
            }
            labels[i] = static_cast<int64_t>(cid);
            token_codes_->EncodeToken(mean, representative_codes_.data() + cid * code_size);
        };
        if (this->thread_pool_ && not this->thread_pool_->IsCurrentThread() && count > 10) {
            std::vector<std::future<void>> futures;
            futures.reserve(count);
            try {
                for (uint64_t i = 0; i < count; ++i) {
                    futures.emplace_back(
                        this->thread_pool_->GeneralEnqueue([&, i]() { compute_mean(i); }));
                }
            } catch (...) {
                for (auto& future : futures) {
                    if (future.valid()) {
                        future.wait();
                    }
                }
                throw;
            }
            wait_all_futures(futures);
        } else {
            for (uint64_t i = 0; i < count; ++i) {
                compute_mean(i);
            }
        }
        auto ds = Dataset::Make()
                      ->NumElements(static_cast<int64_t>(count))
                      ->Dim(dim)
                      ->Float32Vectors(means.data())
                      ->Ids(labels.data())
                      ->Owner(false);
        if (offset == 0) {
            rep_hgraph_->Build(ds);
        } else {
            rep_hgraph_->Add(ds);
        }
    }
}

static void
wait_all_futures(std::vector<std::future<void>>& futures) {
    std::exception_ptr first_exception = nullptr;
    for (auto& future : futures) {
        if (not future.valid()) {
            continue;
        }
        try {
            future.get();
        } catch (...) {
            if (not first_exception) {
                first_exception = std::current_exception();
            }
        }
    }
    if (first_exception) {
        std::rethrow_exception(first_exception);
    }
}

std::vector<int64_t>
SIMQ::Add(const DatasetPtr& data) {
    std::unique_lock lock(global_mutex_);
    if (std::dynamic_pointer_cast<SIMQSplitStorage>(mv_codes_)) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "SIMQ split currently supports static Build only");
    }
    if (this->immutable_.load(std::memory_order_acquire)) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "simq: cannot add to an immutable index");
    }

    if (rep_hgraph_ == nullptr) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "simq: must call Build before Add");
    }

    const MultiVectorInput input(
        *data, common_param_.data_type_ == DataTypes::DATA_TYPE_FP16, dim_);

    int64_t num_docs = data->GetNumElements();
    CHECK_ARGUMENT(num_docs >= 0, "SIMQ document count must not be negative");
    CHECK_ARGUMENT(static_cast<uint64_t>(num_docs) <= std::numeric_limits<InnerIdType>::max(),
                   "SIMQ document count exceeds capacity");
    const int64_t* labels = data->GetIds();
    CHECK_ARGUMENT(labels != nullptr, "simq add: labels (ids) is nullptr");

    CHECK_ARGUMENT(static_cast<uint64_t>(num_docs) <=
                       std::numeric_limits<InnerIdType>::max() - total_count_.load(),
                   "SIMQ document count exceeds capacity");
    uint64_t old_token_count = vec_to_cluster_.size();

    Vector<uint64_t> doc_token_offsets(num_docs + 1, allocator_);
    doc_token_offsets[0] = old_token_count;
    uint64_t total_new_tokens = 0;
    for (int64_t i = 0; i < num_docs; ++i) {
        input.validate(i);
        total_new_tokens += input.length(i);
        doc_token_offsets[i + 1] = old_token_count + total_new_tokens;
    }

    auto base_inner_id = static_cast<InnerIdType>(total_count_);

    uint64_t new_token_count = old_token_count + total_new_tokens;
    CHECK_ARGUMENT(new_token_count <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
                   "simq token count exceeds clustering ID capacity");
    vec_to_cluster_.resize(new_token_count);
    token_to_doc_.resize(new_token_count);
    token_to_offset_.resize(new_token_count);
    token_to_dist_.resize(new_token_count, 0.0F);

    mv_codes_->Resize(base_inner_id + static_cast<InnerIdType>(num_docs));

    // mv_codes_ and label_table_ have internal locks; inserting serially here
    // avoids contention during the parallel phase.  With MemoryIO this is
    // essentially free (memcpy).
    Vector<float> token_scratch(input.fp16 == nullptr ? 0 : input.dim, allocator_);
    for (int64_t i = 0; i < num_docs; ++i) {
        auto inner_id = static_cast<InnerIdType>(base_inner_id + i);
        if (input.fp16 != nullptr) {
            token_codes_->InsertFloat16Document(input.fp16[i], inner_id, token_scratch.data());
        } else {
            mv_codes_->InsertVector(&input.fp32[i], inner_id);
        }
        this->label_table_->Insert(inner_id, labels[i]);
    }

    // Each thread handles one doc: searches all its tokens on rep_hgraph_
    // and writes directly to pre-allocated token slots (disjoint ranges, no
    // cross-thread data race on the per-token vectors).
    // Cluster-level structures (cluster_lists_, cluster_token_counts_) are
    // collected per-thread and merged in Phase 4.
    struct PerThreadClusterData {
        // cluster_idx → list of inner_ids that touch it (unique per thread)
        std::unordered_map<InnerIdType, std::vector<InnerIdType>> cluster_docs;
        // cluster_idx → token count contribution
        std::unordered_map<InnerIdType, uint64_t> cluster_token_contrib;
    };

    const auto udim = static_cast<uint64_t>(dim_);
    bool use_parallel = this->thread_pool_ != nullptr and
                        not this->thread_pool_->IsCurrentThread() and num_docs > 1;

    add_completed_docs_.store(0, std::memory_order_relaxed);
    add_completed_tokens_.store(0, std::memory_order_relaxed);
    add_total_docs_ = static_cast<uint64_t>(num_docs);
    add_total_tokens_ = total_new_tokens;
    last_reported_pct_ = -1;

    if (use_parallel) {
        Vector<PerThreadClusterData> per_thread(num_docs, allocator_);
        std::vector<std::future<void>> futures;
        futures.reserve(num_docs);
        std::exception_ptr submit_error;
        try {
            for (int64_t i = 0; i < num_docs; ++i) {
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(
                    [this, i, input, &per_thread, &doc_token_offsets, base_inner_id, udim]() {
                        auto inner_id = static_cast<InnerIdType>(base_inner_id + i);
                        uint64_t tok_off = doc_token_offsets[i];
                        auto& td = per_thread[i];

                        std::unordered_set<InnerIdType> clusters_seen;
                        thread_local std::vector<float> worker_scratch;
                        if (input.fp16 != nullptr) {
                            worker_scratch.resize(udim);
                        }
                        for (uint32_t t = 0; t < input.length(i); ++t) {
                            thread_local std::vector<uint8_t> token_code;
                            token_code.resize(mv_codes_->GetQuantizerCodeSize());
                            const auto* token_vec = input.token(i, t, worker_scratch.data());
                            token_codes_->EncodeToken(token_vec, token_code.data());
                            auto query_ds = Dataset::Make();
                            query_ds->NumElements(1)
                                ->Dim(static_cast<int64_t>(udim))
                                ->Float32Vectors(token_vec)
                                ->Owner(false);
                            auto result_ds = rep_hgraph_->KnnSearch(
                                query_ds, 1, R"({"hgraph": {"ef_search": 100}})", nullptr);

                            auto cluster_idx = static_cast<InnerIdType>(result_ds->GetIds()[0]);
                            float token_dist = token_codes_->ComputeTokenCodes(
                                token_code.data(),
                                representative_codes_.data() +
                                    static_cast<uint64_t>(cluster_idx) * token_code.size());

                            // Write to pre-allocated token slot (no race:
                            // each thread owns a disjoint token range)
                            uint64_t tid = tok_off + t;
                            vec_to_cluster_[tid] = cluster_idx;
                            token_to_doc_[tid] = inner_id;
                            token_to_offset_[tid] = t;
                            token_to_dist_[tid] = token_dist;

                            if (clusters_seen.insert(cluster_idx).second) {
                                td.cluster_docs[cluster_idx].push_back(inner_id);
                            }
                            td.cluster_token_contrib[cluster_idx]++;
                        }

                        add_completed_docs_.fetch_add(1, std::memory_order_relaxed);
                        add_completed_tokens_.fetch_add(input.length(i), std::memory_order_relaxed);

                        uint64_t completed = add_completed_docs_.load(std::memory_order_relaxed);
                        int pct = static_cast<int>(100.0 * static_cast<double>(completed) /
                                                   static_cast<double>(add_total_docs_));
                        if (pct > last_reported_pct_) {
                            last_reported_pct_ = pct;
                            logger::info("[SIMQ Add] Progress: {}% ({}/{} docs, {}/{} tokens)",
                                         pct,
                                         completed,
                                         add_total_docs_,
                                         add_completed_tokens_.load(std::memory_order_relaxed),
                                         add_total_tokens_);
                        }
                    }));
            }
        } catch (...) {
            submit_error = std::current_exception();
        }

        try {
            wait_all_futures(futures);
        } catch (...) {
            if (submit_error == nullptr) {
                submit_error = std::current_exception();
            }
        }
        if (submit_error != nullptr) {
            std::rethrow_exception(submit_error);
        }

        for (int64_t i = 0; i < num_docs; ++i) {
            auto& td = per_thread[i];
            for (auto& [cluster_idx, doc_ids] : td.cluster_docs) {
                auto& list = cluster_lists_[cluster_idx];
                list.insert(list.end(), doc_ids.begin(), doc_ids.end());
            }
            for (auto& [cluster_idx, count] : td.cluster_token_contrib) {
                cluster_token_counts_[cluster_idx] += count;
                if (static_cast<int64_t>(cluster_token_counts_[cluster_idx]) > max_cluster_size_) {
                    pending_splits_.insert(cluster_idx);
                }
            }
        }
    } else {
        // Reuse the encoded-token buffer across documents (mirrors the parallel path).
        std::vector<uint8_t> token_code(mv_codes_->GetQuantizerCodeSize());
        for (int64_t i = 0; i < num_docs; ++i) {
            auto inner_id = static_cast<InnerIdType>(base_inner_id + i);
            uint64_t tok_off = doc_token_offsets[i];

            std::unordered_set<InnerIdType> clusters_seen;
            for (uint32_t t = 0; t < input.length(i); ++t) {
                const auto* token_vec = input.token(i, t, token_scratch.data());
                token_codes_->EncodeToken(token_vec, token_code.data());

                auto query_ds = Dataset::Make();
                query_ds->NumElements(1)
                    ->Dim(static_cast<int64_t>(udim))
                    ->Float32Vectors(token_vec)
                    ->Owner(false);
                auto result_ds = rep_hgraph_->KnnSearch(
                    query_ds, 1, R"({"hgraph": {"ef_search": 100}})", nullptr);

                auto cluster_idx = static_cast<InnerIdType>(result_ds->GetIds()[0]);
                float token_dist = token_codes_->ComputeTokenCodes(
                    token_code.data(),
                    representative_codes_.data() +
                        static_cast<uint64_t>(cluster_idx) * token_code.size());

                uint64_t tid = tok_off + t;
                vec_to_cluster_[tid] = cluster_idx;
                token_to_doc_[tid] = inner_id;
                token_to_offset_[tid] = t;
                token_to_dist_[tid] = token_dist;

                if (clusters_seen.insert(cluster_idx).second) {
                    cluster_lists_[cluster_idx].push_back(inner_id);
                }

                ++cluster_token_counts_[cluster_idx];
                if (static_cast<int64_t>(cluster_token_counts_[cluster_idx]) > max_cluster_size_) {
                    pending_splits_.insert(cluster_idx);
                }
            }

            add_completed_docs_.fetch_add(1, std::memory_order_relaxed);
            add_completed_tokens_.fetch_add(input.length(i), std::memory_order_relaxed);

            uint64_t completed = add_completed_docs_.load(std::memory_order_relaxed);
            int pct = static_cast<int>(100.0 * static_cast<double>(completed) /
                                       static_cast<double>(add_total_docs_));
            if (pct > last_reported_pct_) {
                last_reported_pct_ = pct;
                logger::info("[SIMQ Add] Progress: {}% ({}/{} docs, {}/{} tokens)",
                             pct,
                             completed,
                             add_total_docs_,
                             add_completed_tokens_.load(std::memory_order_relaxed),
                             add_total_tokens_);
            }
        }
    }

    total_count_ = base_inner_id + static_cast<uint64_t>(num_docs);

    flush_pending_splits();

    return {};
}

void
SIMQ::flush_pending_splits() {
    // Phase 1 (serial): Determine which clusters to split, collect tokens in one pass O(N)
    // Phase 2 (parallel): Execute splits concurrently (inter-cluster parallelism)
    // Phase 3 (serial): Finalize counters and check for re-split

    auto now = std::chrono::steady_clock::now();
    const bool immediate = split_delay_seconds_ <= 0.0;
    const auto delay = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(split_delay_seconds_));

    std::unordered_set<InnerIdType> clusters_to_split;
    std::unordered_map<InnerIdType, int64_t> cluster_to_task_idx;
    std::vector<SplitTask> tasks;

    std::unordered_set<InnerIdType> deferred;
    for (InnerIdType cluster_idx : pending_splits_) {
        if (cluster_idx >= static_cast<InnerIdType>(cluster_token_counts_.size())) {
            pending_split_first_overflow_.erase(cluster_idx);
            continue;
        }
        if (static_cast<int64_t>(cluster_token_counts_[cluster_idx]) <= max_cluster_size_) {
            pending_split_first_overflow_.erase(cluster_idx);
            continue;
        }

        auto ts_it = pending_split_first_overflow_.find(cluster_idx);
        if (ts_it == pending_split_first_overflow_.end()) {
            pending_split_first_overflow_[cluster_idx] = now;
            ts_it = pending_split_first_overflow_.find(cluster_idx);
        }

        if (immediate or (now - ts_it->second) >= delay) {
            clusters_to_split.insert(cluster_idx);
            cluster_to_task_idx[cluster_idx] = static_cast<int64_t>(tasks.size());

            SplitTask task;
            task.cluster_idx = cluster_idx;
            tasks.push_back(std::move(task));
        } else {
            deferred.insert(cluster_idx);
        }
    }

    if (clusters_to_split.empty()) {
        pending_splits_ = std::move(deferred);
        return;
    }

    // One-pass token collection: O(N) instead of O(K*N)
    const uint64_t total_tokens = vec_to_cluster_.size();
    for (uint64_t ti = 0; ti < total_tokens; ++ti) {
        InnerIdType cluster_idx = vec_to_cluster_[ti];
        auto it = clusters_to_split.find(cluster_idx);
        if (it != clusters_to_split.end()) {
            int64_t task_idx = cluster_to_task_idx[cluster_idx];
            tasks[task_idx].tokens.push_back(static_cast<InnerIdType>(ti));
        }
    }

    for (auto& task : tasks) {
        uint64_t n = task.tokens.size();
        if (n < 2) {
            continue;  // Nothing to split
        }

        std::sort(task.tokens.begin(), task.tokens.end(), [this](InnerIdType a, InnerIdType b) {
            return token_to_dist_[a] < token_to_dist_[b];
        });

        task.half = n / 2;

        for (uint64_t rank = 0; rank < n; ++rank) {
            InnerIdType tid = task.tokens[rank];
            if (rank < task.half) {
                task.old_docs.insert(token_to_doc_[tid]);
            } else {
                task.new_docs.insert(token_to_doc_[tid]);
            }
        }
    }

    tasks.erase(
        std::remove_if(
            tasks.begin(), tasks.end(), [](const SplitTask& t) { return t.tokens.size() < 2; }),
        tasks.end());

    // Re-assign contiguous new cluster indices after filtering.
    for (size_t i = 0; i < tasks.size(); ++i) {
        tasks[i].new_cluster_idx = static_cast<InnerIdType>(num_clusters_ + i);
    }

    pending_splits_ = std::move(deferred);
    if (not tasks.empty()) {
        // Commit-before-publish for the split path: an Add that overflows a
        // cluster reaches here with dirty multivector payloads when the
        // payload store defers its flush (async_io). execute_split_parallel
        // mutates vec_to_cluster_, both document lists and the token counts
        // BEFORE its first AcquireCodesById at simq.cpp:1483 can report a
        // deferred writeback error; even a transient ENOMEM would leave
        // tokens assigned to a cluster whose representative was never
        // inserted and whose count was never published, while the eager
        // policy failed during the insertion itself. Nothing between here
        // and the split has read the payload store, so draining it at this
        // boundary keeps every split mutation behind a committed baseline
        // WITHOUT paying an extra flush on the Add paths that do not
        // overflow (tasks empty). No-op for in-memory stores.
        mv_codes_->Flush();
        prepare_and_execute_splits(tasks);
    }
}

void
SIMQ::prepare_and_execute_splits(std::vector<SplitTask>& tasks) {
    // Use push_back to add new slots (resize doesn't work with AllocatorWrapper)
    const auto new_cluster_count = static_cast<int64_t>(tasks.size());
    representative_codes_.resize(static_cast<uint64_t>(num_clusters_ + new_cluster_count) *
                                 mv_codes_->GetQuantizerCodeSize());
    for (int64_t i = 0; i < new_cluster_count; ++i) {
        cluster_lists_.emplace_back(allocator_);
        cluster_token_counts_.push_back(0);
    }

    if (this->thread_pool_ && not this->thread_pool_->IsCurrentThread() && tasks.size() > 1) {
        std::vector<std::future<void>> futures;
        futures.reserve(tasks.size());
        std::exception_ptr submit_error;
        try {
            for (const auto& task : tasks) {
                const SplitTask* task_ptr = &task;
                futures.push_back(this->thread_pool_->GeneralEnqueue(
                    [this, task_ptr]() { execute_split_parallel(*task_ptr); }));
            }
        } catch (...) {
            submit_error = std::current_exception();
        }
        try {
            wait_all_futures(futures);
        } catch (...) {
            if (submit_error == nullptr) {
                submit_error = std::current_exception();
            }
        }
        if (submit_error != nullptr) {
            std::rethrow_exception(submit_error);
        }
    } else {
        for (const auto& task : tasks) {
            execute_split_parallel(task);
        }
    }

    num_clusters_ += new_cluster_count;

    for (const auto& task : tasks) {
        pending_split_first_overflow_.erase(task.cluster_idx);

        if (cluster_token_counts_[task.cluster_idx] > static_cast<uint64_t>(max_cluster_size_)) {
            pending_splits_.insert(task.cluster_idx);
        }
        if (cluster_token_counts_[task.new_cluster_idx] >
            static_cast<uint64_t>(max_cluster_size_)) {
            pending_splits_.insert(task.new_cluster_idx);
        }
    }
}

void
SIMQ::execute_split_parallel(const SplitTask& task) {
    for (uint64_t rank = task.half; rank < task.tokens.size(); ++rank) {
        InnerIdType tid = task.tokens[rank];
        vec_to_cluster_[tid] = task.new_cluster_idx;
    }

    cluster_lists_[task.cluster_idx].clear();
    for (InnerIdType doc_id : task.old_docs) {
        cluster_lists_[task.cluster_idx].push_back(doc_id);
    }

    cluster_lists_[task.new_cluster_idx].clear();
    for (InnerIdType doc_id : task.new_docs) {
        cluster_lists_[task.new_cluster_idx].push_back(doc_id);
    }

    cluster_token_counts_[task.cluster_idx] = task.half;
    cluster_token_counts_[task.new_cluster_idx] = task.tokens.size() - task.half;

    // Use the farthest token (from old center) in the new half as new center
    InnerIdType rep_tid = task.tokens[task.tokens.size() - 1];
    InnerIdType rep_doc = token_to_doc_[rep_tid];
    uint32_t rep_offset = token_to_offset_[rep_tid];

    const auto udim = static_cast<uint64_t>(dim_);
    const uint64_t code_size_per_token = mv_codes_->GetQuantizerCodeSize();
    auto rep_codes = mv_codes_->AcquireCodesById(rep_doc);
    CHECK_ARGUMENT(rep_codes, "failed to read simq representative vector");

    std::memcpy(representative_codes_.data() +
                    static_cast<uint64_t>(task.new_cluster_idx) * code_size_per_token,
                rep_codes.Data() + sizeof(uint32_t) +
                    static_cast<uint64_t>(rep_offset) * code_size_per_token,
                code_size_per_token);
    std::vector<float> new_rep_vec(udim);
    mv_codes_->Decode(rep_codes.Data() + sizeof(uint32_t) +
                          static_cast<uint64_t>(rep_offset) * code_size_per_token,
                      new_rep_vec.data());

    auto new_label = static_cast<int64_t>(task.new_cluster_idx);
    auto new_ds = Dataset::Make();
    new_ds->NumElements(1)
        ->Dim(dim_)
        ->Float32Vectors(new_rep_vec.data())
        ->Ids(&new_label)
        ->Owner(false);
    {
        std::lock_guard<std::mutex> lock(rep_hgraph_mutex_);
        rep_hgraph_->Add(new_ds);
    }

    // Consecutive tokens in the half usually share a document; cache the lease
    // per document to avoid redundant acquisitions in this cold split path.
    FlattenCodesLease cached_doc_codes;
    InnerIdType cached_doc_id = std::numeric_limits<InnerIdType>::max();
    for (uint64_t rank = task.half; rank < task.tokens.size(); ++rank) {
        const auto tid = task.tokens[rank];
        const auto doc_id = token_to_doc_[tid];
        if (not cached_doc_codes or doc_id != cached_doc_id) {
            cached_doc_codes = mv_codes_->AcquireCodesById(doc_id);
            CHECK_ARGUMENT(cached_doc_codes, "failed to read simq split vector");
            cached_doc_id = doc_id;
        }
        token_to_dist_[tid] = token_codes_->ComputeTokenCodes(
            rep_codes.Data() + sizeof(uint32_t) +
                static_cast<uint64_t>(rep_offset) * code_size_per_token,
            cached_doc_codes.Data() + sizeof(uint32_t) +
                static_cast<uint64_t>(token_to_offset_[tid]) * code_size_per_token);
    }
}

std::vector<std::pair<InnerIdType, float>>
SIMQ::coarse_search(const float* query_tokens,
                    uint32_t query_token_count,
                    int64_t coarse_k,
                    uint64_t* coarse_dist_cmp,
                    uint64_t* coarse_probe_count,
                    bool adaptive) const {
    const auto n_docs = static_cast<size_t>(total_count_);
    const auto probes = std::min(coarse_k, num_clusters_);
    if (probes <= 0) {
        return {};
    }
    struct TokenSearchResult {
        std::vector<std::pair<float, InnerIdType>> cscores;
        std::vector<InnerIdType> clusters;
        uint64_t dist_cmp{0};
    };
    std::vector<TokenSearchResult> routes(query_token_count);
    auto route = [&](uint32_t ti) {
        auto query_ds = Dataset::Make();
        query_ds->NumElements(1)->Dim(dim_)->Float32Vectors(query_tokens + ti * dim_)->Owner(false);
        auto result =
            rep_hgraph_->KnnSearch(query_ds, probes, R"({"hgraph": {"ef_search": 100}})", nullptr);
        auto& token = routes[ti];
        if (coarse_dist_cmp != nullptr) {
            token.dist_cmp = read_dist_cmp(result);
        }
        const auto count = result->GetDim();
        const auto* ids = result->GetIds();
        if (adaptive) {
            token.clusters.reserve(count);
            for (int64_t i = 0; i < count; ++i) {
                token.clusters.push_back(static_cast<InnerIdType>(ids[i]));
            }
            return;
        }
        const auto* distances = result->GetDistances();
        token.cscores.reserve(count);
        for (int64_t i = 0; i < count; ++i) {
            token.cscores.emplace_back(1.0F - distances[i], static_cast<InnerIdType>(ids[i]));
        }
        std::sort(token.cscores.begin(), token.cscores.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
    };
    if (this->thread_pool_ && not this->thread_pool_->IsCurrentThread() && query_token_count > 1) {
        std::vector<std::future<void>> futures;
        futures.reserve(query_token_count);
        std::exception_ptr submit_error;
        try {
            for (uint32_t ti = 0; ti < query_token_count; ++ti) {
                futures.push_back(this->thread_pool_->GeneralEnqueue([&, ti]() { route(ti); }));
            }
        } catch (...) {
            submit_error = std::current_exception();
        }
        try {
            wait_all_futures(futures);
        } catch (...) {
            if (submit_error == nullptr) {
                submit_error = std::current_exception();
            }
        }
        if (submit_error != nullptr) {
            std::rethrow_exception(submit_error);
        }
    } else {
        for (uint32_t ti = 0; ti < query_token_count; ++ti) {
            route(ti);
        }
    }
    if (coarse_probe_count != nullptr) {
        *coarse_probe_count += static_cast<uint64_t>(probes) * query_token_count;
    }
    if (coarse_dist_cmp != nullptr) {
        for (const auto& result : routes) {
            *coarse_dist_cmp += result.dist_cmp;
        }
    }

    // Adaptive KNN ranks the entire posting union by Split bounds, not by coarse score.
    if (adaptive) {
        std::vector<bool> collected(n_docs, false);
        std::vector<std::pair<InnerIdType, float>> candidates;
        for (const auto& result : routes) {
            for (const auto cid : result.clusters) {
                if (cid >= static_cast<InnerIdType>(num_clusters_)) {
                    continue;
                }
                for (const auto doc_id : cluster_lists_[cid]) {
                    if (!collected[doc_id]) {
                        collected[doc_id] = true;
                        candidates.emplace_back(doc_id, 0.0F);
                    }
                }
            }
        }
        return candidates;
    }

    std::vector<float> score_buf(n_docs, 0.0F);
    std::vector<bool> seen_buf(n_docs, false);
    std::vector<bool> collected_buf(n_docs, false);
    std::vector<InnerIdType> dirty_list;
    std::vector<InnerIdType> seen_dirty_list;
    dirty_list.reserve(n_docs);

    for (const auto& result : routes) {
        seen_dirty_list.clear();
        for (const auto& [cscore, cidx] : result.cscores) {
            if (cidx >= static_cast<InnerIdType>(num_clusters_)) {
                continue;
            }
            for (InnerIdType doc_id : cluster_lists_[cidx]) {
                if (seen_buf[doc_id]) {
                    continue;
                }
                seen_buf[doc_id] = true;
                seen_dirty_list.push_back(doc_id);
                // Membership is independent of the score, which may be zero
                // initially or after cancellation across query tokens.
                if (not collected_buf[doc_id]) {
                    collected_buf[doc_id] = true;
                    dirty_list.push_back(doc_id);
                }
                score_buf[doc_id] += cscore;
            }
        }
        for (InnerIdType doc_id : seen_dirty_list) {
            seen_buf[doc_id] = false;
        }
    }

    std::vector<std::pair<InnerIdType, float>> ranked;
    ranked.reserve(dirty_list.size());
    for (InnerIdType doc_id : dirty_list) {
        ranked.emplace_back(doc_id, score_buf[doc_id]);
    }

    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });
    return ranked;
}

void
SIMQ::SetImmutable() {
    if (this->immutable_.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock<std::shared_mutex> lock(global_mutex_);
    set_immutable_locked();
}

void
SIMQ::set_immutable_locked(bool restored_compact_stats) {
    if (this->immutable_.load(std::memory_order_relaxed)) {
        return;
    }
    if (this->rep_hgraph_ != nullptr) {
        this->rep_hgraph_->SetImmutable();
    }
    // Snapshot the only serving-time users of cluster_token_counts_ before releasing it.
    if (not restored_compact_stats) {
        immutable_empty_cluster_count_ =
            std::count(cluster_token_counts_.begin(), cluster_token_counts_.end(), 0);
        immutable_assigned_token_count_ = std::accumulate(
            cluster_token_counts_.begin(), cluster_token_counts_.end(), uint64_t{0});
    }
    // Swap with empty vectors to release capacity, not only the logical size.
    Vector<uint8_t>(allocator_).swap(representative_codes_);
    Vector<InnerIdType>(allocator_).swap(vec_to_cluster_);
    Vector<uint32_t>(allocator_).swap(token_to_offset_);
    Vector<float>(allocator_).swap(token_to_dist_);
    Vector<uint64_t>(allocator_).swap(cluster_token_counts_);
    this->immutable_.store(true, std::memory_order_release);
}

DatasetPtr
SIMQ::KnnSearch(const DatasetPtr& query,
                int64_t k,
                const std::string& parameters,
                const FilterPtr& filter) const {
    if (this->immutable_.load(std::memory_order_acquire)) {
        return KnnSearchImpl(query, k, parameters, filter);
    }
    std::unique_lock lock(global_mutex_);
    return KnnSearchImpl(query, k, parameters, filter);
}

DatasetPtr
SIMQ::KnnSearchImpl(const DatasetPtr& query,
                    int64_t k,
                    const std::string& parameters,
                    const FilterPtr& filter) const {
    SearchStatistics stats;
    const bool split_rerank = std::dynamic_pointer_cast<SIMQSplitStorage>(mv_codes_) != nullptr;

    CHECK_ARGUMENT(k >= 0, "simq search: k must be nonnegative");
    auto sp = SIMQSearchParameters::FromJson(parameters);
    if (sp.adaptive_rerank) {
        CHECK_ARGUMENT(split_rerank && sp.rabitq_pruning,
                       "simq: adaptive_rerank requires split KNN with rabitq_pruning enabled");
    }
    if (k == 0 || total_count_ == 0 || rep_hgraph_ == nullptr) {
        auto result = Dataset::Make();
        if (k == 0 && total_count_ != 0 && rep_hgraph_ != nullptr) {
            result->Dim(0)->NumElements(1);
        }
        result->Statistics(dump_simq_statistics(
            stats, split_rerank, 0, 0, 0, 0, 0, 0, false, 0.0, 0.0, 0.0, 0, 0, 0));
        return result;
    }

    CHECK_ARGUMENT(query->GetNumElements() > 0, "simq search: query.num_elements must be > 0");
    CHECK_ARGUMENT(query->GetNumElements() == 1,
                   "simq search: query.num_elements must be 1, batch search is not supported");
    Vector<float> query_scratch(allocator_);
    const auto query_vector =
        MultiVectorInput(*query, common_param_.data_type_ == DataTypes::DATA_TYPE_FP16, dim_)
            .query(query_scratch);

    int64_t coarse_k = sp.coarse_k > 0 ? sp.coarse_k : default_coarse_k_;
    int64_t rerank_k = sp.rerank_k > 0 ? sp.rerank_k : default_rerank_k_;
    rerank_k = std::min(rerank_k, static_cast<int64_t>(total_count_));
    k = std::min(k, static_cast<int64_t>(total_count_));
    const auto threshold = ParseSearchThreshold(parameters);
    std::shared_ptr<Timer> timer;
    if (sp.enable_time_record) {
        timer = std::make_shared<Timer>();
        timer->SetThreshold(sp.timeout_ms);
    }

    // Reject invalid split queries before passing tokens to FP32 routing.
    auto computer = split_rerank ? mv_codes_->FactoryComputer(&query_vector) : nullptr;

    uint64_t coarse_dist_cmp = 0;
    uint64_t coarse_probe_count = 0;
    auto t_coarse_start = std::chrono::steady_clock::now();
    auto coarse_results = coarse_search(query_vector.vectors_,
                                        query_vector.len_,
                                        coarse_k,
                                        &coarse_dist_cmp,
                                        &coarse_probe_count,
                                        sp.adaptive_rerank);
    double coarse_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_coarse_start)
            .count();
    if (timer and timer->CheckOvertime()) {
        stats.is_timeout.store(true, std::memory_order_relaxed);
    }
    uint64_t coarse_candidate_count = coarse_results.size();
    if (stats.is_timeout.load(std::memory_order_relaxed)) {
        coarse_results.clear();
    } else if (!sp.adaptive_rerank && static_cast<int64_t>(coarse_results.size()) > rerank_k) {
        coarse_results.resize(rerank_k);
    }
    uint64_t rerank_candidate_count = coarse_results.size();

    if (!split_rerank) {
        computer = mv_codes_->FactoryComputer(&query_vector);
    }
    std::vector<std::pair<float, InnerIdType>> reranked;
    reranked.reserve(coarse_results.size());
    uint64_t filtered_candidate_count = 0;

    std::vector<InnerIdType> batch_ids;
    batch_ids.reserve(coarse_results.size());
    for (auto& [doc_id, _] : coarse_results) {
        if (timer and timer->CheckOvertime()) {
            stats.is_timeout.store(true, std::memory_order_relaxed);
            break;
        }
        if (filter != nullptr && !filter->CheckValid(this->label_table_->GetLabelById(doc_id))) {
            ++filtered_candidate_count;
            continue;
        }
        batch_ids.push_back(doc_id);
    }

    // Batched Query calls (enable MultiRead in MultiVectorDataCell)
    auto t_query_start = std::chrono::steady_clock::now();
    uint32_t mv_io_ms = 0;
    uint32_t mv_compute_ms = 0;
    uint32_t mv_candidates = 0;
    if (!batch_ids.empty()) {
        std::vector<float> batch_dists(batch_ids.size());
        // Use QueryContext so MultiVectorDataCell can report fine-grained timing
        // back through SearchStatistics.
        QueryContext query_context{.stats = &stats,
                                   .distance_phase = DistanceEvaluationPhase::RERANK};
        // Preserve the single MultiRead batch when no timeout was requested.
        // With a deadline, finish at most one small batch before checking again.
        // Bound work between checks while retaining batched IO.
        constexpr size_t timeout_rerank_batch_size = 32;
        auto split = std::dynamic_pointer_cast<SIMQSplitStorage>(mv_codes_);
        if (split and sp.rabitq_pruning) {
            std::vector<float> bounds(batch_ids.size());
            const size_t batch_size = timer ? timeout_rerank_batch_size : batch_ids.size();
            for (size_t offset = 0; offset < batch_ids.size(); offset += batch_size) {
                if (timer and timer->CheckOvertime()) {
                    stats.is_timeout.store(true, std::memory_order_relaxed);
                    break;
                }
                const auto count = std::min(batch_size, batch_ids.size() - offset);
                split->QueryLowerBounds(bounds.data() + offset,
                                        computer,
                                        batch_ids.data() + offset,
                                        static_cast<InnerIdType>(count),
                                        &query_context);
            }
            // A deadline before scoring produced no refined results previously. Do not sort
            // or score partially evaluated bounds (or interpret uninitialized entries).
            if (timer and timer->CheckOvertime()) {
                stats.is_timeout.store(true, std::memory_order_relaxed);
            }
            if (stats.is_timeout.load(std::memory_order_relaxed)) {
                batch_ids.clear();
            }
            std::vector<std::pair<float, InnerIdType>> ordered;
            ordered.reserve(batch_ids.size());
            for (uint64_t i = 0; i < batch_ids.size(); ++i) {
                ordered.emplace_back(
                    std::isfinite(bounds[i]) ? bounds[i] : -std::numeric_limits<float>::max(),
                    batch_ids[i]);
            }
            std::sort(ordered.begin(), ordered.end(), simq_distance_less);
            for (uint64_t i = 0; i < ordered.size(); ++i) {
                batch_ids[i] = ordered[i].second;
            }
            std::priority_queue<float> top;
            uint64_t offset = 0;
            while (offset < batch_ids.size()) {
                if (timer and timer->CheckOvertime()) {
                    stats.is_timeout.store(true, std::memory_order_relaxed);
                    break;
                }
                // Keep equality for deterministic tie handling. Seed k, then
                // use the updated threshold to bound each subsequent batch.
                auto limit = top.size() < static_cast<uint64_t>(k)
                                 ? std::max<uint64_t>(1, k - top.size())
                                 : timeout_rerank_batch_size;
                if (timer) {
                    limit = std::min<uint64_t>(limit, timeout_rerank_batch_size);
                }
                uint64_t count = 0;
                while (offset + count < ordered.size() and count < limit and
                       (top.size() < static_cast<uint64_t>(k) or
                        ordered[offset + count].first <= top.top())) {
                    ++count;
                }
                if (count == 0) {
                    break;
                }
                mv_codes_->Query(batch_dists.data() + offset,
                                 computer,
                                 batch_ids.data() + offset,
                                 static_cast<InnerIdType>(count),
                                 &query_context);
                stats.dist_cmp.fetch_add(static_cast<uint32_t>(count), std::memory_order_relaxed);
                for (uint64_t i = offset; i < offset + count; ++i) {
                    const auto distance = batch_dists[i];
                    reranked.emplace_back(distance, batch_ids[i]);
                    if (std::isfinite(distance)) {
                        top.push(distance);
                        if (top.size() > static_cast<uint64_t>(k)) {
                            top.pop();
                        }
                    }
                }
                offset += count;
            }
        } else {
            const size_t batch_size = timer ? timeout_rerank_batch_size : batch_ids.size();
            for (size_t offset = 0; offset < batch_ids.size(); offset += batch_size) {
                if (timer and timer->CheckOvertime()) {
                    stats.is_timeout.store(true, std::memory_order_relaxed);
                    break;
                }
                const auto count = std::min(batch_size, batch_ids.size() - offset);
                mv_codes_->Query(batch_dists.data() + offset,
                                 computer,
                                 batch_ids.data() + offset,
                                 static_cast<InnerIdType>(count),
                                 &query_context);
                stats.dist_cmp.fetch_add(static_cast<uint32_t>(count), std::memory_order_relaxed);
                for (size_t i = offset; i < offset + count; ++i) {
                    reranked.emplace_back(batch_dists[i], batch_ids[i]);
                }
            }
        }
        mv_io_ms = stats.mv_io_time_ms.load(std::memory_order_relaxed);
        mv_compute_ms = stats.mv_compute_time_ms.load(std::memory_order_relaxed);
        mv_candidates = stats.mv_candidate_count.load(std::memory_order_relaxed);
    }
    double query_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_query_start)
            .count();

    auto t_sort_start = std::chrono::steady_clock::now();
    if (std::dynamic_pointer_cast<SIMQSplitStorage>(mv_codes_)) {
        std::sort(reranked.begin(), reranked.end(), [](const auto& lhs, const auto& rhs) {
            if (lhs.first == rhs.first) {
                return lhs.second < rhs.second;
            }
            return simq_distance_less(lhs, rhs);
        });
    } else {
        std::sort(reranked.begin(), reranked.end(), simq_distance_less);
    }
    double sort_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sort_start)
            .count();

    int64_t result_count = 0;
    for (const auto& [distance, _] : reranked) {
        if (result_count >= k) {
            break;
        }
        if (matches_search_threshold(distance, threshold)) {
            ++result_count;
        }
    }
    auto [result_ds, dists, ids] = create_fast_dataset(result_count, allocator_);
    int64_t result_index = 0;
    for (const auto& [distance, inner_id] : reranked) {
        if (result_index >= result_count) {
            break;
        }
        if (not matches_search_threshold(distance, threshold)) {
            continue;
        }
        dists[result_index] = distance;
        ids[result_index] = this->label_table_->GetLabelById(inner_id);
        ++result_index;
    }
    bool limited_size_applied = false;
    if (timer and timer->CheckOvertime()) {
        stats.is_timeout.store(true, std::memory_order_relaxed);
    }
    result_ds->Statistics(dump_simq_statistics(stats,
                                               split_rerank,
                                               coarse_dist_cmp,
                                               coarse_probe_count,
                                               coarse_candidate_count,
                                               rerank_candidate_count,
                                               filtered_candidate_count,
                                               static_cast<uint64_t>(result_count),
                                               limited_size_applied,
                                               coarse_ms,
                                               query_ms,
                                               sort_ms,
                                               mv_io_ms,
                                               mv_compute_ms,
                                               mv_candidates));
    return std::move(result_ds);
}

DatasetPtr
SIMQ::RangeSearch(const DatasetPtr& query,
                  float radius,
                  const std::string& parameters,
                  const FilterPtr& filter,
                  int64_t limited_size) const {
    if (this->immutable_.load(std::memory_order_acquire)) {
        return RangeSearchImpl(query, radius, parameters, filter, limited_size);
    }
    std::unique_lock lock(global_mutex_);
    return RangeSearchImpl(query, radius, parameters, filter, limited_size);
}

DatasetPtr
SIMQ::RangeSearchImpl(const DatasetPtr& query,
                      float radius,
                      const std::string& parameters,
                      const FilterPtr& filter,
                      int64_t limited_size) const {
    SearchStatistics stats;
    const bool split_rerank = std::dynamic_pointer_cast<SIMQSplitStorage>(mv_codes_) != nullptr;

    auto sp = SIMQSearchParameters::FromJson(parameters);
    CHECK_ARGUMENT(!sp.adaptive_rerank, "simq: adaptive_rerank is not supported for range search");
    if (total_count_ == 0 || rep_hgraph_ == nullptr) {
        auto result = Dataset::Make();
        result->Statistics(dump_simq_statistics(
            stats, split_rerank, 0, 0, 0, 0, 0, 0, false, 0.0, 0.0, 0.0, 0, 0, 0));
        return result;
    }

    CHECK_ARGUMENT(query->GetNumElements() > 0,
                   "simq range search: query.num_elements must be > 0");
    CHECK_ARGUMENT(
        query->GetNumElements() == 1,
        "simq range search: query.num_elements must be 1, batch search is not supported");
    Vector<float> query_scratch(allocator_);
    const auto query_vector =
        MultiVectorInput(*query, common_param_.data_type_ == DataTypes::DATA_TYPE_FP16, dim_)
            .query(query_scratch);

    int64_t coarse_k = sp.coarse_k > 0 ? sp.coarse_k : default_coarse_k_;
    int64_t rerank_k = sp.rerank_k > 0 ? sp.rerank_k : default_rerank_k_;
    rerank_k = std::min(rerank_k, static_cast<int64_t>(total_count_));
    std::shared_ptr<Timer> timer;
    if (sp.enable_time_record) {
        timer = std::make_shared<Timer>();
        timer->SetThreshold(sp.timeout_ms);
    }

    // Reject invalid split queries before passing tokens to FP32 routing.
    auto computer = split_rerank ? mv_codes_->FactoryComputer(&query_vector) : nullptr;

    uint64_t coarse_dist_cmp = 0;
    uint64_t coarse_probe_count = 0;
    auto t_coarse_start = std::chrono::steady_clock::now();
    auto coarse_results = coarse_search(
        query_vector.vectors_, query_vector.len_, coarse_k, &coarse_dist_cmp, &coarse_probe_count);
    double coarse_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_coarse_start)
            .count();
    if (timer and timer->CheckOvertime()) {
        stats.is_timeout.store(true, std::memory_order_relaxed);
    }
    uint64_t coarse_candidate_count = coarse_results.size();
    if (stats.is_timeout.load(std::memory_order_relaxed)) {
        coarse_results.clear();
    } else if (static_cast<int64_t>(coarse_results.size()) > rerank_k) {
        coarse_results.resize(rerank_k);
    }
    uint64_t rerank_candidate_count = coarse_results.size();

    if (!split_rerank) {
        computer = mv_codes_->FactoryComputer(&query_vector);
    }
    std::vector<std::pair<float, InnerIdType>> in_range;
    uint64_t filtered_candidate_count = 0;
    auto t_query_start = std::chrono::steady_clock::now();
    for (auto& [doc_id, _] : coarse_results) {
        if (timer and timer->CheckOvertime()) {
            stats.is_timeout.store(true, std::memory_order_relaxed);
            break;
        }
        if (filter != nullptr && !filter->CheckValid(this->label_table_->GetLabelById(doc_id))) {
            ++filtered_candidate_count;
            continue;
        }
        float dist = 0.0F;
        mv_codes_->Query(&dist, computer, &doc_id, 1);
        stats.dist_cmp.fetch_add(1, std::memory_order_relaxed);
        if (std::isfinite(dist) and dist <= radius) {
            in_range.emplace_back(dist, doc_id);
        }
    }
    double query_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_query_start)
            .count();

    bool limited_size_applied = false;
    if (limited_size >= 0 && static_cast<int64_t>(in_range.size()) > limited_size) {
        limited_size_applied = true;
        std::nth_element(
            in_range.begin(), in_range.begin() + limited_size, in_range.end(), simq_distance_less);
        in_range.resize(limited_size);
    }
    auto t_sort_start = std::chrono::steady_clock::now();
    std::sort(in_range.begin(), in_range.end(), simq_distance_less);
    double sort_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sort_start)
            .count();

    auto [result_ds, dists, ids] =
        create_fast_dataset(static_cast<int64_t>(in_range.size()), allocator_);
    for (uint64_t i = 0; i < in_range.size(); ++i) {
        dists[i] = in_range[i].first;
        ids[i] = this->label_table_->GetLabelById(in_range[i].second);
    }
    if (timer and timer->CheckOvertime()) {
        stats.is_timeout.store(true, std::memory_order_relaxed);
    }
    result_ds->Statistics(dump_simq_statistics(stats,
                                               split_rerank,
                                               coarse_dist_cmp,
                                               coarse_probe_count,
                                               coarse_candidate_count,
                                               rerank_candidate_count,
                                               filtered_candidate_count,
                                               static_cast<uint64_t>(in_range.size()),
                                               limited_size_applied,
                                               coarse_ms,
                                               query_ms,
                                               sort_ms,
                                               0,
                                               0,
                                               0));
    return std::move(result_ds);
}

void
SIMQ::serialize_rep_hgraph(StreamWriter& writer) const {
    // Serialize HGraph to a temp buffer, then write [size][data] so the
    // nested HGraph footer is properly bounded during deserialization.
    std::stringstream ss;
    IOStreamWriter tmp_writer(ss);
    rep_hgraph_->Serialize(tmp_writer);
    std::string blob = ss.str();
    auto blob_size = static_cast<uint64_t>(blob.size());
    StreamWriter::WriteObj(writer, blob_size);
    writer.Write(blob.data(), blob_size);
}

void
SIMQ::deserialize_rep_hgraph(StreamReader& reader) {
    uint64_t blob_size = 0;
    StreamReader::ReadObj(reader, blob_size);

    IndexCommonParam cp = common_param_;
    cp.metric_ = MetricType::METRIC_TYPE_IP;
    cp.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    cp.dim_ = dim_;
    cp.repr_ = RecordRepr::DENSE;

    auto param = HGraph::CheckAndMappingExternalParam(
        simq_graph_parameters(representative_quantization_type_,
                              static_cast<int64_t>(build_thread_count_),
                              support_duplicate_,
                              deduplicate_storage_),
        cp);
    rep_hgraph_ = std::make_shared<HGraph>(param, cp);

    // Use SliceStreamReader so HGraph's footer seeks within its own data only.
    SliceStreamReader slice(&reader, blob_size);
    rep_hgraph_->Deserialize(slice);
}

float
SIMQ::CalcDistanceById(const DatasetPtr& query, int64_t id, bool calculate_precise_distance) const {
    CHECK_ARGUMENT(query != nullptr, "distance query must not be null");
    CHECK_ARGUMENT(query->GetNumElements() == 1, "single-ID distance requires one query");
    Vector<float> query_scratch(allocator_);
    const auto query_vector =
        MultiVectorInput(*query, common_param_.data_type_ == DataTypes::DATA_TYPE_FP16, dim_)
            .query(query_scratch);
    auto compute = [&]() {
        const auto [valid, inner_id] = label_table_->TryGetIdByLabel(id);
        if (not valid) {
            ThrowLabelNotFound(id);
        }
        auto computer = mv_codes_->FactoryComputer(&query_vector);
        float distance = 0.0F;
        mv_codes_->Query(&distance, computer, &inner_id, 1);
        return distance;
    };
    if (this->immutable_.load(std::memory_order_acquire)) {
        return compute();
    }
    std::shared_lock lock(global_mutex_);
    return compute();
}

void
SIMQ::Serialize(StreamWriter& writer) const {
    std::shared_lock lock(global_mutex_);
    if (rep_hgraph_ == nullptr) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "simq: cannot serialize an unbuilt index");
    }
    uint64_t total_count_val = total_count_.load();
    StreamWriter::WriteObj(writer, total_count_val);
    StreamWriter::WriteObj(writer, num_clusters_);

    auto n_clusters = static_cast<uint64_t>(cluster_lists_.size());
    StreamWriter::WriteObj(writer, n_clusters);
    for (const auto& list : cluster_lists_) {
        StreamWriter::WriteVector(writer, list);
    }

    // v4 omits the four build-only vectors for immutable indexes of either storage type.
    // Mutable-layout archives retain v1 (regular) or v3 (split).
    const bool compact = immutable_.load(std::memory_order_acquire);
    const bool split = std::dynamic_pointer_cast<SIMQSplitStorage>(mv_codes_) != nullptr;
    if (not compact) {
        StreamWriter::WriteVector(writer, vec_to_cluster_);
    }
    StreamWriter::WriteVector(writer, token_to_doc_);
    if (compact) {
        StreamWriter::WriteObj(writer, immutable_empty_cluster_count_);
        StreamWriter::WriteObj(writer, immutable_assigned_token_count_);
    } else {
        StreamWriter::WriteVector(writer, token_to_offset_);
        StreamWriter::WriteVector(writer, token_to_dist_);
        StreamWriter::WriteVector(writer, cluster_token_counts_);
    }

    serialize_rep_hgraph(writer);

    mv_codes_->Serialize(writer);
    this->label_table_->Serialize(writer);
    StreamWriter::WriteVector(writer, representative_codes_);

    JsonType info;
    info["simq_format_version"].SetInt(compact ? 4 : (split ? 3 : 1));
    if (compact) {
        info["split_storage"].SetBool(split);
    }
    info["representative_quantization_type"].SetString(representative_quantization_type_);
    info["dim"].SetInt(dim_);
    info["total_count"].SetInt(total_count_.load());
    info[INDEX_PARAM].SetString(this->create_param_ptr_->ToString());
    write_index_footer(writer, info);
}

void
SIMQ::Deserialize(StreamReader& reader) {
    std::unique_lock lock(global_mutex_);

    JsonType info;
    if (!read_index_footer(reader, info)) {
        throw VsagException(ErrorType::READ_ERROR, "simq: failed to read index footer");
    }

    const auto format_version =
        info.Contains("simq_format_version") ? info["simq_format_version"].GetInt() : 0;
    if (format_version < 0 or format_version > 4) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "unsupported SIMQ format version");
    }
    const bool split = std::dynamic_pointer_cast<SIMQSplitStorage>(mv_codes_) != nullptr;
    const bool compact = format_version == 4;
    if (compact) {
        CHECK_ARGUMENT(info.Contains("split_storage") and info["split_storage"].IsBool(),
                       "SIMQ compact format requires split storage metadata");
        CHECK_ARGUMENT(info["split_storage"].GetBool() == split,
                       "SIMQ deserialize split storage must match serialized format");
    } else {
        CHECK_ARGUMENT((format_version == 3) == split,
                       "SIMQ deserialize rerank quantization must match serialized index format");
    }
    const bool has_serialized_params = info.Contains(INDEX_PARAM) and info[INDEX_PARAM].IsString();
    if (split or compact) {
        CHECK_ARGUMENT(has_serialized_params,
                       "SIMQ split or compact format requires serialized index parameters");
    }
    BufferStreamReader buf_reader(&reader, std::numeric_limits<uint64_t>::max(), allocator_);

    CHECK_ARGUMENT(dim_ == info["dim"].GetInt(), "SIMQ deserialize dimension mismatch");

    if (info.Contains(INDEX_PARAM) && info[INDEX_PARAM].IsString()) {
        auto inner = JsonType::Parse(info[INDEX_PARAM].GetString());
        SIMQParameter tmp_param;
        tmp_param.FromJson(inner);
        CHECK_ARGUMENT(quantization_type_ == tmp_param.quantization_type,
                       "SIMQ deserialize quantization must match serialized index");
        const auto current = std::dynamic_pointer_cast<SIMQParameter>(this->create_param_ptr_);
        CHECK_ARGUMENT(current and current->rabitq_split == tmp_param.rabitq_split,
                       "SIMQ deserialize rerank quantization must match serialized index");
        default_coarse_k_ = tmp_param.coarse_k;
        default_rerank_k_ = tmp_param.rerank_k;
        max_cluster_size_ = tmp_param.max_cluster_size;
        split_start_idx_ = tmp_param.split_start_idx;
        random_seed_ = tmp_param.random_seed;
        init_cluster_ratio_ = tmp_param.init_cluster_ratio;
        split_delay_seconds_ = tmp_param.split_delay_seconds;
        // NOLINTNEXTLINE(readability-simplify-boolean-expr)
        CHECK_ARGUMENT(not tmp_param.deduplicate_storage or tmp_param.support_duplicate,
                       "SIMQ deserialize deduplicate_storage requires support_duplicate");
        enable_build_centroid_updates_ = tmp_param.enable_build_centroid_updates;
        support_duplicate_ = tmp_param.support_duplicate;
        deduplicate_storage_ = tmp_param.deduplicate_storage;
        auto simq_param = std::dynamic_pointer_cast<SIMQParameter>(this->create_param_ptr_);
        if (simq_param) {
            simq_param->enable_build_centroid_updates = tmp_param.enable_build_centroid_updates;
            simq_param->support_duplicate = tmp_param.support_duplicate;
            simq_param->deduplicate_storage = tmp_param.deduplicate_storage;
        }
    }

    uint64_t total_count_val = 0;
    StreamReader::ReadObj(buf_reader, total_count_val);
    total_count_.store(total_count_val);
    StreamReader::ReadObj(buf_reader, num_clusters_);

    uint64_t n_clusters = 0;
    StreamReader::ReadObj(buf_reader, n_clusters);
    cluster_lists_.resize(n_clusters, Vector<InnerIdType>(allocator_));
    for (auto& list : cluster_lists_) {
        StreamReader::ReadVector(buf_reader, list);
    }

    if (not compact) {
        StreamReader::ReadVector(buf_reader, vec_to_cluster_);
    }
    StreamReader::ReadVector(buf_reader, token_to_doc_);
    uint64_t restored_empty_cluster_count = 0;
    uint64_t restored_assigned_token_count = 0;
    if (compact) {
        StreamReader::ReadObj(buf_reader, restored_empty_cluster_count);
        StreamReader::ReadObj(buf_reader, restored_assigned_token_count);
    } else {
        StreamReader::ReadVector(buf_reader, token_to_offset_);
        StreamReader::ReadVector(buf_reader, token_to_dist_);
        StreamReader::ReadVector(buf_reader, cluster_token_counts_);
    }
    // Reconstruct pending maintenance after load.
    pending_splits_.clear();
    pending_split_first_overflow_.clear();
    for (uint64_t c = 0; c < cluster_token_counts_.size(); ++c) {
        if (cluster_token_counts_[c] > static_cast<uint64_t>(max_cluster_size_)) {
            pending_splits_.insert(static_cast<InnerIdType>(c));
        }
    }

    // NOLINTNEXTLINE(readability-simplify-boolean-expr)
    CHECK_ARGUMENT(not(num_clusters_ < 0 or n_clusters != static_cast<uint64_t>(num_clusters_)),
                   "SIMQ cluster count mismatch");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr)
    CHECK_ARGUMENT(not compact or (restored_empty_cluster_count <= n_clusters and
                                   restored_assigned_token_count == token_to_doc_.size()),
                   "SIMQ immutable statistics out of bounds");
    if (not compact) {
        CHECK_ARGUMENT(cluster_token_counts_.size() == n_clusters,
                       "SIMQ cluster metadata mismatch");
        CHECK_ARGUMENT(vec_to_cluster_.size() == token_to_doc_.size(),
                       "SIMQ doc metadata mismatch");
        CHECK_ARGUMENT(vec_to_cluster_.size() == token_to_offset_.size(),
                       "SIMQ offset metadata mismatch");
        CHECK_ARGUMENT(vec_to_cluster_.size() == token_to_dist_.size(),
                       "SIMQ distance metadata mismatch");
    }
    for (uint64_t tid = 0; tid < token_to_doc_.size(); ++tid) {
        if (not compact) {
            CHECK_ARGUMENT(vec_to_cluster_[tid] < n_clusters, "SIMQ cluster ID out of bounds");
        }
        CHECK_ARGUMENT(token_to_doc_[tid] < total_count_val, "SIMQ document ID out of bounds");
    }
    if (format_version >= 1) {
        CHECK_ARGUMENT(info.Contains("representative_quantization_type"),
                       "SIMQ version 1/2/3/4 requires representative quantization metadata");
    }
    representative_quantization_type_ = info.Contains("representative_quantization_type")
                                            ? info["representative_quantization_type"].GetString()
                                            : "fp32";
    deserialize_rep_hgraph(buf_reader);

    mv_codes_->Deserialize(buf_reader);
    this->label_table_->Deserialize(buf_reader);
    const auto code_size = mv_codes_->GetQuantizerCodeSize();
    CHECK_ARGUMENT(code_size != 0, "invalid SIMQ representative code size");
    CHECK_ARGUMENT(
        static_cast<uint64_t>(num_clusters_) <= std::numeric_limits<uint64_t>::max() / code_size,
        "SIMQ representative code size overflow");
    const auto expected_size = static_cast<uint64_t>(num_clusters_) * code_size;
    if (format_version >= 1) {
        uint64_t stored_size = 0;
        StreamReader::ReadObj(buf_reader, stored_size);
        if (format_version == 2 or compact) {
            CHECK_ARGUMENT(stored_size == 0,
                           "SIMQ immutable format requires absent representative codes");
        } else {
            const bool valid_stored_size =
                stored_size == expected_size or (split and stored_size == 0);
            CHECK_ARGUMENT(valid_stored_size, "SIMQ representative code count mismatch");
        }
        if (stored_size == 0) {
            // Publish the read-only transition while retaining the exclusive
            // deserialize lock, so no reader sees partial statistics or state.
            if (compact) {
                immutable_empty_cluster_count_ = restored_empty_cluster_count;
                immutable_assigned_token_count_ = restored_assigned_token_count;
            }
            set_immutable_locked(compact);
        } else {
            representative_codes_.resize(expected_size);
            buf_reader.Read(reinterpret_cast<char*>(representative_codes_.data()), expected_size);
        }
    } else {
        // Old graphs stored FP32 representatives; migrate each independently.
        // Encoding under the restored document model gives one consistent metric
        // for later Add/split without changing the loaded search graph.
        logger::info(
            "[SIMQ] legacy index format detected, migrating {} representatives "
            "and recomputing token distances (one-time cost on first load)",
            num_clusters_);
        representative_codes_.resize(expected_size);
        for (int64_t c = 0; c < num_clusters_; ++c) {
            const int64_t label = c;
            auto recovered = rep_hgraph_->GetVectorByIds(&label, 1, nullptr);
            CHECK_ARGUMENT(recovered != nullptr, "SIMQ legacy representative recovery failed");
            CHECK_ARGUMENT(recovered->GetFloat32Vectors() != nullptr,
                           "SIMQ legacy representative vector missing");
            token_codes_->EncodeToken(recovered->GetFloat32Vectors(),
                                      representative_codes_.data() + c * code_size);
        }
        for (uint64_t tid = 0; tid < vec_to_cluster_.size(); ++tid) {
            auto codes = mv_codes_->AcquireCodesById(token_to_doc_[tid]);
            CHECK_ARGUMENT(codes, "SIMQ legacy migration token read failed");
            uint32_t token_count = 0;
            std::memcpy(&token_count, codes.Data(), sizeof(token_count));
            CHECK_ARGUMENT(token_to_offset_[tid] < token_count,
                           "SIMQ legacy token offset out of bounds");
            token_to_dist_[tid] = token_codes_->ComputeTokenCodes(
                codes.Data() + sizeof(uint32_t) +
                    static_cast<uint64_t>(token_to_offset_[tid]) * code_size,
                representative_codes_.data() +
                    static_cast<uint64_t>(vec_to_cluster_[tid]) * code_size);
        }
    }
}

void
SIMQ::InitFeatures() {
    index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID,
        IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID,
        IndexFeature::SUPPORT_BUILD,
        IndexFeature::SUPPORT_ADD_AFTER_BUILD,
        IndexFeature::SUPPORT_BATCH_ADD_WITH_MULTI_THREAD,
        IndexFeature::SUPPORT_KNN_SEARCH,
        IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
        IndexFeature::SUPPORT_RANGE_SEARCH,
        IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER,
        IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_DESERIALIZE_FILE,
        IndexFeature::SUPPORT_DESERIALIZE_READER_SET,
        IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_SERIALIZE_FILE,
        IndexFeature::SUPPORT_SERIALIZE_WRITE_FUNC,
        IndexFeature::SUPPORT_GET_MEMORY_USAGE,
        IndexFeature::SUPPORT_CHECK_ID_EXIST,
    });
    if (std::dynamic_pointer_cast<SIMQSplitStorage>(mv_codes_)) {
        index_feature_list_->SetFeatures({IndexFeature::SUPPORT_ADD_AFTER_BUILD,
                                          IndexFeature::SUPPORT_BATCH_ADD_WITH_MULTI_THREAD},
                                         false);
    }
}

// Helper functions for SIMQ::GetStats()

static float
stats_calculate_percentile(const std::vector<float>& sorted_values, float percentile) {
    if (sorted_values.empty()) {
        return 0.0F;
    }
    float index = percentile * static_cast<float>(sorted_values.size() - 1);
    auto lower = static_cast<uint64_t>(std::floor(index));
    auto upper = static_cast<uint64_t>(std::ceil(index));
    if (lower == upper) {
        return sorted_values[lower];
    }
    float weight = index - static_cast<float>(lower);
    return sorted_values[lower] * (1.0F - weight) + sorted_values[upper] * weight;
}

static JsonType
stats_make_doc_vector_count_json(std::vector<float> values) {
    JsonType json;
    if (values.empty()) {
        json["mean"].SetFloat(0.0F);
        json["p90"].SetFloat(0.0F);
        json["p99"].SetFloat(0.0F);
        json["min"].SetInt(0);
        json["max"].SetInt(0);
        return json;
    }

    std::sort(values.begin(), values.end());
    float sum = std::accumulate(values.begin(), values.end(), 0.0F);
    json["mean"].SetFloat(sum / static_cast<float>(values.size()));
    json["p90"].SetFloat(stats_calculate_percentile(values, 0.90F));
    json["p99"].SetFloat(stats_calculate_percentile(values, 0.99F));
    json["min"].SetInt(static_cast<int64_t>(values.front()));
    json["max"].SetInt(static_cast<int64_t>(values.back()));
    return json;
}

AnalyzerBasePtr
SIMQ::CreateAnalyzer(const AnalyzerParam& param) const {
    return std::make_shared<SIMQAnalyzer>(this, param);
}

std::string
SIMQ::GetStats() const {
    std::shared_lock lock(global_mutex_);
    JsonType stats;

    uint64_t count = total_count_.load();
    stats["final_graph_build_count"].SetUint64(final_graph_build_count_);
    stats["final_graph_node_count"].SetUint64(rep_hgraph_ ? rep_hgraph_->GetNumElements() : 0);
    stats["center_update_count"].SetUint64(center_update_count_);
    stats["num_clusters"].SetInt(num_clusters_);
    stats["empty_cluster_count"].SetUint64(
        immutable_.load(std::memory_order_acquire)
            ? immutable_empty_cluster_count_
            : std::count(cluster_token_counts_.begin(), cluster_token_counts_.end(), 0));
    stats["assigned_token_count"].SetUint64(immutable_.load(std::memory_order_acquire)
                                                ? immutable_assigned_token_count_
                                                : std::accumulate(cluster_token_counts_.begin(),
                                                                  cluster_token_counts_.end(),
                                                                  uint64_t{0}));
    stats["total_count"].SetUint64(count);
    stats["total_token_count"].SetUint64(token_to_doc_.size());

    JsonType dist_json;
    if (count == 0 || token_to_doc_.empty()) {
        dist_json = stats_make_doc_vector_count_json({});
    } else {
        std::unordered_map<InnerIdType, uint32_t> doc_token_counts;
        for (InnerIdType doc_id : token_to_doc_) {
            ++doc_token_counts[doc_id];
        }
        std::vector<float> values;
        values.reserve(count);
        for (uint64_t i = 0; i < count; ++i) {
            auto it = doc_token_counts.find(static_cast<InnerIdType>(i));
            values.push_back(static_cast<float>(it != doc_token_counts.end() ? it->second : 0));
        }
        dist_json = stats_make_doc_vector_count_json(std::move(values));
    }
    stats["doc_vector_count_distribution"].SetJson(dist_json);
    if (rep_hgraph_ != nullptr) {
        stats["rep_hgraph"].SetJson(JsonType::Parse(rep_hgraph_->GetStats()));
    }
    // Every static analysis reports the same `_analysis` metadata envelope.
    AddAnalysisMetadata(stats, GetName(), "stats", "complete");
    return stats.Dump();
}

JsonType
build_default_simq_param(const JsonType& external_param) {
    const auto io_type = external_param.Contains(BRUTE_FORCE_BASE_IO_TYPE)
                             ? external_param[BRUTE_FORCE_BASE_IO_TYPE].GetString()
                             : IO_TYPE_VALUE_ASYNC_IO;
    JsonType json;
    json[TYPE_KEY].SetString(INDEX_SIMQ);
    json[BASE_CODES_KEY].SetJson(MultiVectorDataCellParameter::CreateDefault(io_type)->ToJson());
    return json;
}

ParamPtr
SIMQ::CheckAndMappingExternalParam(const JsonType& external_param,
                                   const IndexCommonParam& common_param) {
    if (common_param.data_type_ != DataTypes::DATA_TYPE_FLOAT &&
        common_param.data_type_ != DataTypes::DATA_TYPE_FP16) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "simq only supports float32 or float16 datatype");
    }
    if (common_param.metric_ != MetricType::METRIC_TYPE_IP) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "simq only supports ip metric type");
    }

    auto inner_json = build_default_simq_param(external_param);
    for (const auto& [key, ignored] : external_param.GetInnerJson()->items()) {
        (void)ignored;
        auto value = external_param[key];
        if (key == BRUTE_FORCE_BASE_IO_TYPE) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == BRUTE_FORCE_BASE_FILE_PATH) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == "base_enable_read_cache") {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][READ_CACHE_ENABLED_KEY].SetJson(value);
        } else if (key == "base_cache_total_size") {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][READ_CACHE_TOTAL_CACHE_SIZE_KEY].SetJson(
                value);
        } else if (key == "init_cluster_ratio" || key == "max_cluster_size" ||
                   key == "split_start_idx" || key == "random_seed" || key == "coarse_k" ||
                   key == "rerank_k" || key == "quantization_type" ||
                   key == "rerank_quantization_type" || key == RABITQ_BITS_PER_DIM_BASE ||
                   key == RABITQ_BITS_PER_DIM_PRECISE || key == RABITQ_BITS_PER_DIM_QUERY ||
                   key == BUILD_THREAD_COUNT_KEY || key == "split_delay_seconds" ||
                   key == "support_duplicate" || key == "deduplicate_storage" ||
                   key == "enable_build_centroid_updates") {
            inner_json[key].SetJson(value);
        } else {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("invalid config param: {}", key));
        }
    }

    auto simq_param = std::make_shared<SIMQParameter>();
    simq_param->FromJson(inner_json);
    return simq_param;
}

}  // namespace vsag
