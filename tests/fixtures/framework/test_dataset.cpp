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

#include "test_dataset.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "functest.h"
#include "simd/fp32_simd.h"

namespace fixtures {

struct CompareByFirst {
    constexpr bool
    operator()(std::pair<float, int64_t> const& a,
               std::pair<float, int64_t> const& b) const noexcept {
        return a.first > b.first;
    }
};

vsag::FP32ComputeType
get_distance_func(const std::string& metric_str) {
    if (metric_str == "l2") {
        return vsag::FP32ComputeL2Sqr;
    } else if (metric_str == "ip") {
        return [](const float* query, const float* codes, uint64_t dim) -> float {
            return 1 - vsag::FP32ComputeIP(query, codes, dim);
        };
    } else if (metric_str == "cosine") {
        return [](const float* query, const float* codes, uint64_t dim) -> float {
            auto norm_query = std::unique_ptr<float[]>(new float[dim]);
            auto norm_codes = std::unique_ptr<float[]>(new float[dim]);
            vsag::Normalize(query, norm_query.get(), dim);
            vsag::Normalize(codes, norm_codes.get(), dim);
            return 1 - vsag::FP32ComputeIP(norm_query.get(), norm_codes.get(), dim);
        };
    } else {
        throw std::runtime_error("no such metric");
    }
}

using MaxHeap = std::priority_queue<std::pair<float, int64_t>,
                                    std::vector<std::pair<float, int64_t>>,
                                    CompareByFirst>;

static std::pair<std::vector<uint32_t>, uint64_t>
GenerateMultiVectorLens(uint64_t count, int seed, uint32_t min_len = 1, uint32_t max_len = 5) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<uint32_t> dist(min_len, max_len);

    std::vector<uint32_t> vector_lens(count);
    uint64_t total_vector_len = 0;
    for (uint64_t i = 0; i < count; ++i) {
        vector_lens[i] = dist(gen);
        total_vector_len += vector_lens[i];
    }
    return {vector_lens, total_vector_len};
}

// Calculate distance between two multi-vector documents using MaxSim similarity
// MaxSim: for each query vector, find the max similarity (min distance) with any base vector, then sum
static float
CalMultiVectorDistance(const vsag::DatasetPtr query,
                       uint64_t query_idx,
                       const vsag::DatasetPtr base,
                       uint64_t base_idx) {
    int64_t dim = base->GetMultiVectorDim();
    const vsag::MultiVector* query_mvs = query->GetMultiVectors();
    const vsag::MultiVector* base_mvs = base->GetMultiVectors();
    auto dist_func = get_distance_func("ip");

    const vsag::MultiVector& q_mv = query_mvs[query_idx];
    const vsag::MultiVector& b_mv = base_mvs[base_idx];

    // MaxSim: for each query vector, find min distance (max similarity), then sum
    float total_score = 0.0F;
    for (uint32_t qv = 0; qv < q_mv.len_; ++qv) {
        float min_dist = std::numeric_limits<float>::max();
        for (uint32_t bv = 0; bv < b_mv.len_; ++bv) {
            float dist = dist_func(q_mv.vectors_ + qv * dim, b_mv.vectors_ + bv * dim, dim);
            if (dist < min_dist) {
                min_dist = dist;
            }
        }
        total_score += min_dist;
    }
    return total_score;
}

static std::pair<float*, int64_t*>
CalMultiVectorDistanceMatrix(const vsag::DatasetPtr query, const vsag::DatasetPtr base) {
    uint64_t query_count = query->GetNumElements();
    uint64_t base_count = base->GetNumElements();

    auto* result = new float[query_count * base_count];
    auto* ids = new int64_t[query_count * base_count];
    auto* base_ids = base->GetIds();

#pragma omp parallel for schedule(dynamic)
    for (uint64_t i = 0; i < query_count; ++i) {
        MaxHeap heap;
        for (uint64_t j = 0; j < base_count; ++j) {
            float dist = CalMultiVectorDistance(query, i, base, j);
            heap.emplace(dist, base_ids[j]);
        }
        auto idx = 0;
        while (not heap.empty()) {
            auto [dist, id] = heap.top();
            result[i * base_count + idx] = dist;
            ids[i * base_count + idx] = id;
            ++idx;
            heap.pop();
        }
    }
    return {result, ids};
}

static TestDataset::DatasetPtr
GenerateRandomDataset(uint64_t dim,
                      uint64_t count,
                      std::string metric_str = "l2",
                      bool is_query = false,
                      uint64_t extra_info_size = 0,
                      std::string vector_type = "dense",
                      bool has_duplicate = false,
                      int64_t id_shift = 16,
                      int seed = 47) {
    auto base = vsag::Dataset::Make();
    bool need_normalize = (metric_str != "cosine");

    auto attr_sets = fixtures::generate_attributes(count);
    auto paths = new std::string[count];
    for (uint64_t i = 0; i < count; ++i) {
        paths[i] = create_random_string(!is_query);
    }
    std::vector<int64_t> ids(count);
    for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) {
        ids[i] = (i << id_shift);
    }
    base->Dim(dim)
        ->Ids(CopyVector(ids))
        ->Paths(paths)
        ->AttributeSets(attr_sets)
        ->NumElements(count)
        ->Owner(true);

    if (vector_type == "sparse") {
        auto vecs = fixtures::generate_vectors(count, dim, need_normalize, seed);
        auto vecs_int8 = fixtures::generate_int8_codes(count, dim, seed);
        if (not has_duplicate) {
            base->Float32Vectors(CopyVector(vecs))->Int8Vectors(CopyVector(vecs_int8));
            base->SparseVectors(CopyVector(GenerateSparseVectors(count, dim, 1000, 0.1F, 1.0F)));
        } else {
            base->Float32Vectors(DuplicateCopyVector(vecs))
                ->Int8Vectors(DuplicateCopyVector(vecs_int8));
            base->SparseVectors(
                DuplicateCopyVector(GenerateSparseVectors(count, dim, 1000, 0.1F, 1.0F)));
        }
    } else if (vector_type == "multi") {
        auto [vector_lens, total_vector_len] = GenerateMultiVectorLens(count, seed + 2);
        auto vecs = fixtures::generate_vectors(total_vector_len, dim, need_normalize, seed);
        auto* multi_vectors = new vsag::MultiVector[count];
        uint64_t vec_offset = 0;
        for (uint64_t i = 0; i < count; ++i) {
            uint32_t len = vector_lens[i];
            multi_vectors[i].len_ = len;
            uint64_t num_floats = static_cast<uint64_t>(len) * dim;
            multi_vectors[i].vectors_ = new float[num_floats];
            std::memcpy(multi_vectors[i].vectors_,
                        vecs.data() + vec_offset * dim,
                        num_floats * sizeof(float));
            vec_offset += len;
        }
        base->MultiVectorDim(dim)->MultiVectors(multi_vectors);
    } else {
        auto vecs = fixtures::generate_vectors(count, dim, need_normalize, seed);
        auto vecs_int8 = fixtures::generate_int8_codes(count, dim, seed);
        if (not has_duplicate) {
            base->Float32Vectors(CopyVector(vecs))->Int8Vectors(CopyVector(vecs_int8));
        } else {
            base->Float32Vectors(DuplicateCopyVector(vecs))
                ->Int8Vectors(DuplicateCopyVector(vecs_int8));
        }
    }

    if (extra_info_size != 0) {
        auto extra_infos = fixtures::generate_extra_infos(count, extra_info_size);
        base->ExtraInfos(CopyVector(extra_infos));
        base->ExtraInfoSize(extra_info_size);
    }
    return base;
}

static TestDataset::DatasetPtr
GenerateNanRandomDataset(uint64_t dim, uint64_t count, std::string metric_str = "l2") {
    auto base = vsag::Dataset::Make();
    bool need_normalize = (metric_str != "cosine");

    constexpr int nan_seed = 47;
    std::vector<float> vecs = fixtures::generate_vectors(count, dim, need_normalize, nan_seed);
    std::mt19937 g(nan_seed + 1);
    std::uniform_real_distribution<float> real(0.0f, 1.0f);
    for (int i = 0; i < count; ++i) {
        float r = real(g);
        if (r < 0.001) {
            vecs[i * dim] = std::numeric_limits<float>::quiet_NaN();
        } else if (r < 0.002) {
            for (int j = 0; j < dim; ++j) {
                vecs[i * dim + j] = 0.0F;
            }
        }
    }

    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 16);
    base->Dim(dim)
        ->Ids(CopyVector(ids))
        ->Float32Vectors(CopyVector(vecs))
        ->NumElements(count)
        ->Owner(true);
    return base;
}

static std::pair<float*, int64_t*>
CalDistanceFloatMetrix(const vsag::DatasetPtr query,
                       const vsag::DatasetPtr base,
                       const std::string& metric_str,
                       const std::string& vector_type = "dense") {
    uint64_t query_count = query->GetNumElements();
    uint64_t base_count = base->GetNumElements();

    auto* result = new float[query_count * base_count];
    auto* ids = new int64_t[query_count * base_count];
    auto dist_func = get_distance_func(metric_str);
    auto dim = base->GetDim();
    // Normalize each dense cosine row once, rather than allocating and normalizing
    // both rows for every distance. Keep the same SIMD distance and heap ordering.
    std::vector<float> normalized_base;
    std::vector<float> normalized_query;
    const bool cosine = vector_type == "dense" && metric_str == "cosine";
    if (cosine) {
        normalized_base.resize(base_count * dim);
        normalized_query.resize(query_count * dim);
#pragma omp parallel for schedule(static)
        for (uint64_t j = 0; j < base_count; ++j) {
            vsag::Normalize(
                base->GetFloat32Vectors() + j * dim, normalized_base.data() + j * dim, dim);
        }
#pragma omp parallel for schedule(static)
        for (uint64_t i = 0; i < query_count; ++i) {
            vsag::Normalize(
                query->GetFloat32Vectors() + i * dim, normalized_query.data() + i * dim, dim);
        }
    }
#pragma omp parallel for schedule(dynamic)
    for (uint64_t i = 0; i < query_count; ++i) {
        MaxHeap heap;
        for (uint64_t j = 0; j < base_count; ++j) {
            float dist;
            if (cosine) {
                dist = 1 - vsag::FP32ComputeIP(normalized_query.data() + i * dim,
                                               normalized_base.data() + j * dim,
                                               dim);
            } else if (vector_type == "dense") {
                dist = dist_func(
                    query->GetFloat32Vectors() + dim * i, base->GetFloat32Vectors() + dim * j, dim);
            } else if (vector_type == "sparse") {
                dist = GetSparseDistance(query->GetSparseVectors()[i], base->GetSparseVectors()[j]);
            } else {
                throw std::runtime_error("no such vector type");
            }
            heap.emplace(dist, base->GetIds()[j]);
        }
        auto idx = 0;
        while (not heap.empty()) {
            auto [dist, id] = heap.top();
            result[i * base_count + idx] = dist;
            ids[i * base_count + idx] = id;
            ++idx;
            heap.pop();
        }
    }
    return {result, ids};
}

static vsag::DatasetPtr
CalTopKGroundTruth(const std::pair<float*, int64_t*>& result,
                   uint64_t top_k,
                   uint64_t base_count,
                   uint64_t query_count) {
    auto gt = vsag::Dataset::Make();
    auto* ids = new int64_t[query_count * top_k];
    auto* dists = new float[query_count * top_k];
    // Generated labels are nonnegative. Initialize unused slots explicitly.
    std::fill_n(ids, query_count * top_k, int64_t{-1});
    std::fill_n(dists, query_count * top_k, std::numeric_limits<float>::infinity());
    for (uint64_t i = 0; i < query_count; ++i) {
        for (uint64_t j = 0; j < std::min(top_k, base_count); ++j) {
            ids[i * top_k + j] = result.second[i * base_count + j];
            dists[i * top_k + j] = result.first[i * base_count + j];
        }
    }
    gt->Dim(top_k)->Ids(ids)->Distances(dists)->Owner(true)->NumElements(query_count);
    return gt;
}

static vsag::DatasetPtr
CalFilterGroundTruth(const std::pair<float*, int64_t*>& result,
                     uint64_t top_k,
                     std::function<bool(int64_t)> filter,
                     uint64_t base_count,
                     uint64_t query_count) {
    auto gt = vsag::Dataset::Make();
    auto* ids = new int64_t[query_count * top_k];
    auto* dists = new float[query_count * top_k];
    // Generated labels are nonnegative. Initialize unused slots explicitly.
    std::fill_n(ids, query_count * top_k, int64_t{-1});
    std::fill_n(dists, query_count * top_k, std::numeric_limits<float>::infinity());
    for (uint64_t i = 0; i < query_count; ++i) {
        auto start = 0;
        for (int j = 0; j < top_k; ++j) {
            while (start < base_count) {
                if (not filter(result.second[i * base_count + start])) {
                    ids[i * top_k + j] = result.second[i * base_count + start];
                    dists[i * top_k + j] = result.first[i * base_count + start];
                    ++start;
                    break;
                }
                ++start;
            }
        }
    }
    gt->Dim(top_k)->Ids(ids)->Distances(dists)->Owner(true)->NumElements(query_count);
    return gt;
}

static vsag::DatasetPtr
CalGroundTruthWithPath(const std::pair<float*, int64_t*>& result,
                       uint64_t top_k,
                       const vsag::DatasetPtr base,
                       const vsag::DatasetPtr query,
                       std::function<bool(int64_t)> filter = nullptr,
                       int64_t id_shift = 16) {
    auto base_count = base->GetNumElements();
    auto query_count = query->GetNumElements();
    auto base_paths = base->GetPaths();
    auto query_paths = query->GetPaths();
    auto gt = vsag::Dataset::Make();
    auto* ids = new int64_t[query_count * top_k];
    auto* dists = new float[query_count * top_k];
    // Generated labels are nonnegative. Initialize unused slots explicitly.
    std::fill_n(ids, query_count * top_k, int64_t{-1});
    std::fill_n(dists, query_count * top_k, std::numeric_limits<float>::infinity());
    for (uint64_t i = 0; i < query_count; ++i) {
        auto start = 0;
        for (int j = 0; j < top_k; ++j) {
            while (start < base_count) {
                auto base_id = result.second[i * base_count + start];
                if (is_path_belong_to(query_paths[i], base_paths[base_id >> id_shift]) &&
                    (not filter || not filter(base_id))) {
                    ids[i * top_k + j] = base_id;
                    dists[i * top_k + j] = result.first[i * base_count + start];
                    ++start;
                    break;
                }
                ++start;
            }
        }
    }
    gt->Dim(top_k)->Ids(ids)->Distances(dists)->Owner(true)->NumElements(query_count);
    return gt;
}

TestDatasetPtr
TestDataset::CreateTestDataset(uint64_t dim,
                               uint64_t count,
                               std::string metric_str,
                               bool with_path,
                               float valid_ratio,
                               std::string vector_type,
                               uint64_t extra_info_size,
                               bool has_duplicate,
                               int64_t id_shift,
                               bool use_fixed_seed,
                               uint64_t query_count) {
    if (query_count == 0) {
        throw std::invalid_argument("test dataset query_count must be positive");
    }
    constexpr int fixed_seed = 47;
    int seed = use_fixed_seed ? fixed_seed : fixtures::RandomValue(0, 564);

    TestDatasetPtr dataset = std::shared_ptr<TestDataset>(new TestDataset);
    dataset->dim_ = dim;
    dataset->id_shift = id_shift;
    dataset->count_ = count;
    dataset->base_ = GenerateRandomDataset(dim,
                                           count,
                                           metric_str,
                                           false /*is_query*/,
                                           extra_info_size,
                                           vector_type,
                                           has_duplicate,
                                           dataset->id_shift,
                                           seed);
    dataset->query_ = GenerateRandomDataset(dim,
                                            query_count,
                                            metric_str,
                                            true,
                                            extra_info_size,
                                            vector_type,
                                            false,
                                            dataset->id_shift,
                                            seed + 1);
    dataset->filter_query_ = dataset->query_;
    dataset->range_query_ = dataset->query_;
    dataset->valid_ratio_ = valid_ratio;
    {
        dataset->top_k = 10;

        dataset->filter_function_ =
            [valid_ratio, count, shift = dataset->id_shift](int64_t id) -> bool {
            return (id >> shift) > valid_ratio * count;
        };

        dataset->ex_filter_function_ = [valid_ratio](const char* data) -> bool {
            uint8_t abs = *data - INT8_MIN;
            return abs > UINT8_MAX * valid_ratio;
        };

        auto help_filter_function = [&](int64_t id) -> bool {
            return extra_info_size != 0 &&
                   dataset->ex_filter_function_(dataset->base_->GetExtraInfos() +
                                                dataset->base_->GetExtraInfoSize() *
                                                    (id >> dataset->id_shift));
        };

        std::pair<float*, int64_t*> result;
        if (vector_type == "multi") {
            result = CalMultiVectorDistanceMatrix(dataset->query_, dataset->base_);
        } else {
            result =
                CalDistanceFloatMetrix(dataset->query_, dataset->base_, metric_str, vector_type);
        }

        if (with_path) {
            dataset->ground_truth_ = CalGroundTruthWithPath(result,
                                                            dataset->top_k,
                                                            dataset->base_,
                                                            dataset->query_,
                                                            nullptr,
                                                            dataset->id_shift);
            dataset->filter_ground_truth_ = CalGroundTruthWithPath(result,
                                                                   dataset->top_k,
                                                                   dataset->base_,
                                                                   dataset->query_,
                                                                   dataset->filter_function_,
                                                                   dataset->id_shift);
            dataset->ex_filter_ground_truth_ = CalGroundTruthWithPath(result,
                                                                      dataset->top_k,
                                                                      dataset->base_,
                                                                      dataset->query_,
                                                                      help_filter_function,
                                                                      dataset->id_shift);
        } else {
            dataset->ground_truth_ = CalTopKGroundTruth(result, dataset->top_k, count, query_count);
            dataset->filter_ground_truth_ = CalFilterGroundTruth(
                result, dataset->top_k, dataset->filter_function_, count, query_count);
            dataset->ex_filter_ground_truth_ = CalFilterGroundTruth(
                result, dataset->top_k, help_filter_function, count, query_count);
        }
        dataset->range_ground_truth_ = dataset->ground_truth_;
        dataset->range_radius_.resize(query_count);
        for (uint64_t i = 0; i < query_count; ++i) {
            const auto offset = i * dataset->top_k;
            const auto* ids = dataset->range_ground_truth_->GetIds() + offset;
            const auto* distances = dataset->range_ground_truth_->GetDistances() + offset;
            // A small base or a restrictive path can leave a padded suffix.
            auto valid = dataset->top_k;
            while (valid > 0 && ids[valid - 1] == -1) {
                --valid;
            }
            dataset->range_radius_[i] = valid == 0 ? 0.0F
                                        : valid == 1
                                            ? distances[0]
                                            : 0.5F * (distances[valid - 1] + distances[valid - 2]);
        }
        delete[] result.first;
        delete[] result.second;
    }
    return dataset;
}

int64_t
TestDataset::CountDenseKnnHits(uint64_t query_index,
                               const DatasetPtr& result,
                               const std::string& metric,
                               const std::vector<int64_t>& first_row_aliases,
                               bool filtered) const {
    const auto distance = get_distance_func(metric);
    const auto dim = base_->GetDim();
    const auto* base_vectors = base_->GetFloat32Vectors();
    const auto& queries = filtered ? filter_query_ : query_;
    const auto& ground_truth = filtered ? filter_ground_truth_ : ground_truth_;
    const auto* query = queries->GetFloat32Vectors() + query_index * dim;
    const auto* base_ids = base_->GetIds();
    const auto* base_end = base_ids + base_->GetNumElements();
    const auto is_allowed = [&](int64_t id) { return !filtered || !filter_function_(id); };
    const int64_t base_count =
        filtered ? std::count_if(base_ids, base_end, is_allowed) : base_->GetNumElements();
    const auto base_neighbors = std::min(top_k, base_count);
    const auto* base_top_k = ground_truth->GetDistances() + query_index * top_k;
    std::vector<float> nearest(base_top_k, base_top_k + base_neighbors);

    // The base oracle already contains its exact top-k. At most k added labels
    // can affect that cutoff, and all of them reference the first base vector.
    const int64_t alias_count =
        std::count_if(first_row_aliases.begin(), first_row_aliases.end(), is_allowed);
    if (alias_count > 0) {
        nearest.insert(
            nearest.end(), std::min(top_k, alias_count), distance(query, base_vectors, dim));
    }
    const auto answer_size = std::min(top_k, static_cast<int64_t>(nearest.size()));
    if (answer_size == 0) {
        REQUIRE(result->GetDim() == 0);
        return 0;
    }
    const auto kth = nearest.begin() + answer_size - 1;
    std::nth_element(nearest.begin(), kth, nearest.end());
    const auto cutoff = *kth;
    const int64_t strictly_closer =
        std::count_if(nearest.begin(), kth, [&](float dist) { return dist < cutoff; });

    const auto* result_ids = result->GetIds();
    int64_t closer_hits = 0;
    int64_t tied_hits = 0;
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        const auto id = result_ids[i];
        REQUIRE(is_allowed(id));
        REQUIRE(std::find(result_ids, result_ids + i, id) == result_ids + i);
        const auto* base_id = std::find(base_ids, base_end, id);
        if (base_id == base_end) {
            REQUIRE(std::find(first_row_aliases.begin(), first_row_aliases.end(), id) !=
                    first_row_aliases.end());
            base_id = base_ids;
        }
        const auto dist = distance(query, base_vectors + (base_id - base_ids) * dim, dim);
        closer_hits += dist < cutoff;
        tied_hits += dist == cutoff;
    }

    // Distinct labels at the cutoff are interchangeable, but only for the
    // slots left by strictly closer labels in the exact answer.
    return closer_hits + std::min(tied_hits, answer_size - strictly_closer);
}

TestDatasetPtr
TestDataset::CreateNanDataset(const std::string& metric_str) {
    TestDatasetPtr dataset = std::shared_ptr<TestDataset>(new TestDataset);
    dataset->dim_ = 64;
    dataset->count_ = 1000;
    constexpr uint64_t query_count = 100;
    dataset->base_ = GenerateNanRandomDataset(dataset->dim_, dataset->count_, metric_str);
    dataset->query_ = GenerateNanRandomDataset(dataset->dim_, query_count, metric_str);
    {
        auto result = CalDistanceFloatMetrix(dataset->query_, dataset->base_, metric_str);
        dataset->top_k = 10;
        dataset->ground_truth_ =
            CalTopKGroundTruth(result, dataset->top_k, dataset->count_, query_count);
        dataset->range_ground_truth_ = dataset->ground_truth_;
        dataset->range_radius_.resize(query_count);
        for (uint64_t i = 0; i < query_count; ++i) {
            dataset->range_radius_[i] =
                dataset->count_ == 0
                    ? 0.0F
                    : dataset->ground_truth_
                          ->GetDistances()[i * dataset->top_k +
                                           std::min<uint64_t>(dataset->count_, dataset->top_k) - 1];
        }
        delete[] result.first;
        delete[] result.second;
    }
    return dataset;
}

}  // namespace fixtures
