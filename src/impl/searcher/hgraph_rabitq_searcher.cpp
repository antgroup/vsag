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

#include "hgraph_rabitq_searcher.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

#include "attr/executor/executor.h"
#include "datacell/ginger_pca_codec.h"
#include "datacell/rabitq_split_datacell.h"
#include "hash_types.h"
#include "impl/heap/standard_heap.h"
#include "impl/reasoning/reasoning_context.h"
#include "impl/reorder/flatten_reorder.h"
#include "index_common_param.h"
#include "simd/rabitq_lane.h"
#include "simd/rabitq_simd.h"
#include "simd/sq8_local_simd.h"
#include "utils/search_lock.h"
#include "vsag/allocator.h"

namespace vsag {
namespace {

bool
has_traversal_filter(const InnerSearchParam& param) {
    return param.is_inner_id_allowed != nullptr or not param.executors.empty();
}

class MaybeSharedLock {
public:
    MaybeSharedLock(const MutexArrayPtr& mutexes, InnerIdType id) : mutexes_(mutexes), id_(id) {
        if (mutexes_ != nullptr) {
            mutexes_->SharedLock(id_);
        }
    }

    ~MaybeSharedLock() {
        if (mutexes_ != nullptr) {
            mutexes_->SharedUnlock(id_);
        }
    }

private:
    // Search owns the shared mutex array for longer than every per-node guard; retaining only a
    // reference avoids shared_ptr atomic traffic in the traversal hot loop.
    const MutexArrayPtr& mutexes_;
    InnerIdType id_;
};

constexpr uint32_t K_FULL_DISTANCE_AVAILABLE = 1U << 31U;
constexpr uint32_t K_CANDIDATE_INDEX_MASK = K_FULL_DISTANCE_AVAILABLE - 1U;
constexpr uint32_t K_INVALID_CANDIDATE_INDEX = K_CANDIDATE_INDEX_MASK;

struct SearchBufferRecord {
    float distance;
    InnerIdType id;
    bool checked;
    bool has_saved_bound;
};

static_assert(sizeof(SearchBufferRecord) == 12);

struct BoundedResultRecord {
    float distance;
    float filter_inner_product;
    InnerIdType id;
    uint32_t state;

    [[nodiscard]] bool
    FullDistanceAvailable() const {
        return (state & K_FULL_DISTANCE_AVAILABLE) != 0;
    }

    [[nodiscard]] uint32_t
    CandidateIndex() const {
        return state & K_CANDIDATE_INDEX_MASK;
    }
};

static_assert(sizeof(BoundedResultRecord) == 16);

class BoundedResults {
public:
    BoundedResults(uint64_t capacity, Allocator* allocator)
        : data_(capacity == 0 ? 0 : capacity + 1, allocator), capacity_(capacity) {
    }

    BoundedResults(BoundedResults&&) = default;

    BoundedResults&
    operator=(BoundedResults&&) noexcept(false) = default;

    void
    Insert(InnerIdType id,
           float distance,
           float filter_inner_product,
           bool full_distance_available = false,
           uint32_t candidate_index = K_INVALID_CANDIDATE_INDEX) {
        if (capacity_ == 0 or (size_ == capacity_ and distance > data_[size_ - 1].distance)) {
            return;
        }
        const auto position = binary_search(distance);
        std::memmove(data_.data() + position + 1,
                     data_.data() + position,
                     (size_ - position) * sizeof(BoundedResultRecord));
        data_[position] = {
            distance,
            filter_inner_product,
            id,
            candidate_index | (full_distance_available ? K_FULL_DISTANCE_AVAILABLE : 0U)};
        size_ += static_cast<uint64_t>(size_ < capacity_);
    }

    [[nodiscard]] uint64_t
    Size() const {
        return size_;
    }

    [[nodiscard]] float
    WorstDistance() const {
        return size_ != 0 and size_ == capacity_ ? data_[size_ - 1].distance
                                                 : std::numeric_limits<float>::max();
    }

    [[nodiscard]] const BoundedResultRecord&
    operator[](uint64_t index) const {
        return data_[index];
    }

    [[nodiscard]] InnerIdType
    WorstId() const {
        return data_[size_ - 1].id;
    }

private:
    [[nodiscard]] uint64_t
    binary_search(float distance) const {
        uint64_t lo = 0;
        uint64_t length = size_;
        // Advance by a conditionally selected half to keep this hot search branchless.
        while (length > 1) {
            const auto half = length >> 1U;
            length -= half;
            lo += static_cast<uint64_t>(data_[lo + half - 1].distance < distance) * half;
        }
        return lo < size_ and data_[lo].distance < distance ? lo + 1 : lo;
    }

private:
    Vector<BoundedResultRecord> data_;
    uint64_t size_{0};
    uint64_t capacity_{0};
};

inline float
read_float(const uint8_t* address) {
    float value = 0.0F;
    std::memcpy(&value, address, sizeof(value));
    return value;
}

struct FilterMetadata {
    float add;
    float rescale;
    float error;
};

inline FilterMetadata
read_filter_metadata(const uint8_t* address) {
    return {read_float(address),
            read_float(address + sizeof(float)),
            read_float(address + 2U * sizeof(float))};
}

struct FullMetadata {
    float add;
    float rescale;
};

inline FullMetadata
read_full_metadata(const uint8_t* address) {
    return {read_float(address), read_float(address + sizeof(float))};
}

template <uint32_t filter_bits>
struct AffineFilterIP;

template <>
struct AffineFilterIP<1> {
    static float
    Approximate(const RaBitQFusedTraversalQuery& query, const uint8_t* code) {
        const uint64_t packed = RaBitQSQ4UBinaryIPWithBaseSum(query.query_planes, code, query.dim);
        const auto raw_ip = static_cast<uint32_t>(packed);
        const auto base_sum = static_cast<uint32_t>(packed >> 32U);
        return query.query_delta * static_cast<float>(raw_ip) +
               query.query_vl * static_cast<float>(base_sum) - 0.5F * query.query_sum;
    }

    static float
    Exact(const RaBitQFusedTraversalQuery& query, const uint8_t* code) {
        return 0.5F * RaBitQFloatBinaryIP(query.transformed_query, code, query.dim, 1.0F);
    }

    static void
    ApproximateBatch4(const RaBitQFusedTraversalQuery& query,
                      const uint8_t* code0,
                      const uint8_t* code1,
                      const uint8_t* code2,
                      const uint8_t* code3,
                      float* results) {
        uint64_t packed[4];
        RaBitQSQ4UBinaryIPWithBaseSumBatch4(
            query.query_planes, code0, code1, code2, code3, query.dim, packed);
        for (uint32_t i = 0; i < 4; ++i) {
            const auto raw_ip = static_cast<uint32_t>(packed[i]);
            const auto base_sum = static_cast<uint32_t>(packed[i] >> 32U);
            results[i] = query.query_delta * static_cast<float>(raw_ip) +
                         query.query_vl * static_cast<float>(base_sum) - 0.5F * query.query_sum;
        }
    }
};

template <>
struct AffineFilterIP<2> {
    static float
    Exact(const RaBitQFusedTraversalQuery& query, const uint8_t* code) {
        return RaBitQFloatTwoBitCenteredIP(query.transformed_query, code, query.dim);
    }

    static void
    ExactBatch4(const RaBitQFusedTraversalQuery& query,
                const uint8_t* code0,
                const uint8_t* code1,
                const uint8_t* code2,
                const uint8_t* code3,
                float* results) {
        RaBitQFloatTwoBitCenteredIPBatch4(
            query.transformed_query, code0, code1, code2, code3, query.dim, results);
    }
};

template <>
struct AffineFilterIP<3> {
    static float
    Exact(const RaBitQFusedTraversalQuery& query, const uint8_t* code) {
        return RaBitQFloatThreeBitCenteredIP(query.transformed_query, code, query.dim);
    }

    static void
    ExactBatch4(const RaBitQFusedTraversalQuery& query,
                const uint8_t* code0,
                const uint8_t* code1,
                const uint8_t* code2,
                const uint8_t* code3,
                float* results) {
        RaBitQFloatThreeBitCenteredIPBatch4(
            query.transformed_query, code0, code1, code2, code3, query.dim, results);
    }
};

struct LaneFilterIP {
    static float
    Exact(const RaBitQFusedTraversalQuery& query, const uint8_t* code) {
        return RaBitQLaneIP(query.transformed_query, code, query.dim);
    }

    static void
    ExactBatch4(const RaBitQFusedTraversalQuery& query,
                const uint8_t* code0,
                const uint8_t* code1,
                const uint8_t* code2,
                const uint8_t* code3,
                float* results) {
        RaBitQLaneIPBatch4(query.transformed_query, code0, code1, code2, code3, query.dim, results);
    }
};

template <>
struct AffineFilterIP<4> {
    static float
    Exact(const RaBitQFusedTraversalQuery& query, const uint8_t* code) {
        return RaBitQFloatFourBitCenteredIP(query.transformed_query, code, query.dim);
    }

    static void
    ExactBatch4(const RaBitQFusedTraversalQuery& query,
                const uint8_t* code0,
                const uint8_t* code1,
                const uint8_t* code2,
                const uint8_t* code3,
                float* results) {
        RaBitQFloatFourBitCenteredIPBatch4(
            query.transformed_query, code0, code1, code2, code3, query.dim, results);
    }
};

template <uint32_t filter_bits, typename Filter = AffineFilterIP<filter_bits>>
class AffineScorer {
public:
    static constexpr bool K_EXACT_FILTER_HINT = filter_bits >= 2;

    AffineScorer(const RaBitQFusedTraversalQuery& query, float runtime_error_rate) : query_(query) {
        const float error_rate =
            IsFiniteRaBitQValue(runtime_error_rate) and runtime_error_rate > 0.0F
                ? runtime_error_rate
                : query.default_rabitq_error_rate;
        const auto count = std::min<uint32_t>(query.cluster_count, K_FUSED_CLUSTER_COUNT);
        for (uint32_t i = 0; i < count; ++i) {
            scaled_cluster_g_error_[i] = error_rate * query.cluster_g_error[i];
        }
    }

    [[nodiscard]] bool
    Estimate(const HGraphRaBitQFusedDataCell::CodeView& node,
             float* distance,
             float* lower_bound,
             float* filter_inner_product) const {
        if (node.cluster_id >= query_.cluster_count or
            node.cluster_id >= scaled_cluster_g_error_.size()) {
            return false;
        }
        if constexpr (filter_bits == 1) {
            *filter_inner_product = AffineFilterIP<1>::Approximate(query_, node.one_bit_code);
        } else {
            *filter_inner_product = Filter::Exact(query_, node.one_bit_code);
        }
        const auto* metadata = node.one_bit_code + query_.one_bit_metadata_offset;
        const auto filter_metadata = read_filter_metadata(metadata);
        *distance = filter_metadata.add + query_.cluster_g_add[node.cluster_id] +
                    filter_metadata.rescale * *filter_inner_product;
        const float raw_lower_bound =
            *distance - filter_metadata.error * scaled_cluster_g_error_[node.cluster_id];
        *lower_bound = raw_lower_bound - 1e-5F * std::max(1.0F, std::fabs(raw_lower_bound));
        return IsFiniteRaBitQValue(*distance) and IsFiniteRaBitQValue(*lower_bound) and
               IsFiniteRaBitQValue(*filter_inner_product);
    }

    void
    EstimateBatch4(const HGraphRaBitQFusedDataCell::CodeView* nodes,
                   float* distances,
                   float* lower_bounds,
                   float* filter_inner_products,
                   bool* valid) const {
        if constexpr (filter_bits == 1) {
            AffineFilterIP<1>::ApproximateBatch4(query_,
                                                 nodes[0].one_bit_code,
                                                 nodes[1].one_bit_code,
                                                 nodes[2].one_bit_code,
                                                 nodes[3].one_bit_code,
                                                 filter_inner_products);
        } else {
            Filter::ExactBatch4(query_,
                                nodes[0].one_bit_code,
                                nodes[1].one_bit_code,
                                nodes[2].one_bit_code,
                                nodes[3].one_bit_code,
                                filter_inner_products);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            valid[i] = nodes[i].cluster_id < query_.cluster_count and
                       nodes[i].cluster_id < scaled_cluster_g_error_.size();
            if (not valid[i]) {
                continue;
            }
            const auto* metadata = nodes[i].one_bit_code + query_.one_bit_metadata_offset;
            const auto filter_metadata = read_filter_metadata(metadata);
            distances[i] = filter_metadata.add + query_.cluster_g_add[nodes[i].cluster_id] +
                           filter_metadata.rescale * filter_inner_products[i];
            const float raw_lower_bound =
                distances[i] - filter_metadata.error * scaled_cluster_g_error_[nodes[i].cluster_id];
            lower_bounds[i] = raw_lower_bound - 1e-5F * std::max(1.0F, std::fabs(raw_lower_bound));
            valid[i] = IsFiniteRaBitQValue(distances[i]) and
                       IsFiniteRaBitQValue(lower_bounds[i]) and
                       IsFiniteRaBitQValue(filter_inner_products[i]);
        }
    }

    [[nodiscard]] bool
    FullWithHint(const HGraphRaBitQFusedDataCell::CodeView& node,
                 float exact_filter_inner_product,
                 float* distance) const {
        if constexpr (filter_bits == 1) {
            (void)node;
            (void)exact_filter_inner_product;
            (void)distance;
            return false;
        } else {
            return compute_full(node, exact_filter_inner_product, distance);
        }
    }

    [[nodiscard]] bool
    FullDirect(const HGraphRaBitQFusedDataCell::CodeView& node, float* distance) const {
        const float exact_filter_inner_product = Filter::Exact(query_, node.one_bit_code);
        return compute_full(node, exact_filter_inner_product, distance);
    }

    [[nodiscard]] bool
    HasValidFilterDistance(const HGraphRaBitQFusedDataCell::CodeView& node, float distance) const {
        return node.cluster_id < query_.cluster_count and
               node.cluster_id < scaled_cluster_g_error_.size() and
               IsFiniteRaBitQValue(distance) and distance < std::numeric_limits<float>::max();
    }

private:
    [[nodiscard]] bool
    compute_full(const HGraphRaBitQFusedDataCell::CodeView& node,
                 float exact_filter_inner_product,
                 float* distance) const {
        if (node.supplement_code == nullptr or node.cluster_id >= query_.cluster_count or
            not IsFiniteRaBitQValue(exact_filter_inner_product)) {
            return false;
        }
        const float supplement_ip = RaBitQFloatSupplementCodeIP(
            query_.transformed_query, node.supplement_code, query_.dim, query_.supplement_bits);
        const auto* metadata = node.supplement_code + query_.supplement_metadata_offset;
        const auto full_metadata = read_full_metadata(metadata);
        const float supplement_center =
            0.5F * static_cast<float>((1U << query_.supplement_bits) - 1U);
        const float full_inner_product =
            static_cast<float>(1U << query_.supplement_bits) * exact_filter_inner_product +
            supplement_ip - supplement_center * query_.query_sum;
        *distance = full_metadata.add + query_.cluster_g_add[node.cluster_id] +
                    full_metadata.rescale * full_inner_product;
        return IsFiniteRaBitQValue(*distance);
    }

private:
    const RaBitQFusedTraversalQuery& query_;
    std::array<float, K_FUSED_CLUSTER_COUNT> scaled_cluster_g_error_{};
};

class LegacyOneBitScorer {
public:
    static constexpr bool K_EXACT_FILTER_HINT = false;

    LegacyOneBitScorer(const RaBitQFusedTraversalQuery& query, float runtime_error_rate)
        : query_(query) {
        const float error_rate =
            IsFiniteRaBitQValue(runtime_error_rate) and runtime_error_rate > 0.0F
                ? runtime_error_rate
                : query.default_rabitq_error_rate;
        const float error_rate_scale =
            error_rate / RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE;
        const auto count = std::min<uint32_t>(query.cluster_count, K_FUSED_CLUSTER_COUNT);
        for (uint32_t i = 0; i < count; ++i) {
            scaled_cluster_g_error_[i] = error_rate_scale * query.cluster_g_error[i];
        }
    }

    [[nodiscard]] bool
    Estimate(const HGraphRaBitQFusedDataCell::CodeView& node,
             float* distance,
             float* lower_bound,
             float* filter_inner_product) const {
        if (node.cluster_id >= query_.cluster_count or
            node.cluster_id >= scaled_cluster_g_error_.size()) {
            return false;
        }
        const uint64_t packed =
            RaBitQSQ4UBinaryIPWithBaseSum(query_.query_planes, node.one_bit_code, query_.dim);
        const auto raw_ip = static_cast<uint32_t>(packed);
        const auto base_sum = static_cast<uint32_t>(packed >> 32U);
        const float uncentered_ip = query_.query_delta * static_cast<float>(raw_ip) +
                                    query_.query_vl * static_cast<float>(base_sum);
        *filter_inner_product = uncentered_ip - 0.5F * query_.query_sum;
        const auto* metadata = node.one_bit_code + query_.one_bit_metadata_offset;
        const auto filter_metadata = read_filter_metadata(metadata);
        *distance = filter_metadata.add + query_.cluster_g_add[node.cluster_id] +
                    filter_metadata.rescale * *filter_inner_product;
        const float raw_lower_bound =
            *distance - filter_metadata.error * scaled_cluster_g_error_[node.cluster_id];
        *lower_bound = raw_lower_bound - 1e-5F * std::max(1.0F, std::fabs(raw_lower_bound));
        return IsFiniteRaBitQValue(*distance) and IsFiniteRaBitQValue(*lower_bound) and
               IsFiniteRaBitQValue(*filter_inner_product);
    }

    void
    EstimateBatch4(const HGraphRaBitQFusedDataCell::CodeView* nodes,
                   float* distances,
                   float* lower_bounds,
                   float* filter_inner_products,
                   bool* valid) const {
        AffineFilterIP<1>::ApproximateBatch4(query_,
                                             nodes[0].one_bit_code,
                                             nodes[1].one_bit_code,
                                             nodes[2].one_bit_code,
                                             nodes[3].one_bit_code,
                                             filter_inner_products);
        for (uint32_t i = 0; i < 4; ++i) {
            valid[i] = nodes[i].cluster_id < query_.cluster_count and
                       nodes[i].cluster_id < scaled_cluster_g_error_.size();
            if (not valid[i]) {
                continue;
            }
            const auto* metadata = nodes[i].one_bit_code + query_.one_bit_metadata_offset;
            const auto filter_metadata = read_filter_metadata(metadata);
            distances[i] = filter_metadata.add + query_.cluster_g_add[nodes[i].cluster_id] +
                           filter_metadata.rescale * filter_inner_products[i];
            const float raw_lower_bound =
                distances[i] - filter_metadata.error * scaled_cluster_g_error_[nodes[i].cluster_id];
            lower_bounds[i] = raw_lower_bound - 1e-5F * std::max(1.0F, std::fabs(raw_lower_bound));
            valid[i] = IsFiniteRaBitQValue(distances[i]) and
                       IsFiniteRaBitQValue(lower_bounds[i]) and
                       IsFiniteRaBitQValue(filter_inner_products[i]);
        }
    }

    [[nodiscard]] static bool
    FullWithHint(const HGraphRaBitQFusedDataCell::CodeView& /*node*/,
                 float /*filter_inner_product*/,
                 float* /*distance*/) {
        return false;
    }

    [[nodiscard]] bool
    FullDirect(const HGraphRaBitQFusedDataCell::CodeView& node, float* distance) const {
        if (node.supplement_code == nullptr or node.cluster_id >= query_.cluster_count) {
            return false;
        }
        const float exact_centered_ip = AffineFilterIP<1>::Exact(query_, node.one_bit_code);
        const float supplement_ip =
            query_.supplement_bits == 7 and (query_.dim & 63U) == 0U
                ? RaBitQFloatExCode7IP(query_.transformed_query, node.supplement_code, query_.dim)
                : RaBitQFloatSupplementCodeIP(query_.transformed_query,
                                              node.supplement_code,
                                              query_.dim,
                                              query_.supplement_bits);
        const auto* metadata = node.supplement_code + query_.supplement_metadata_offset;
        const auto full_metadata = read_full_metadata(metadata);
        const auto supplement_scale = static_cast<float>(1U << query_.supplement_bits);
        const float supplement_center = 0.5F * (supplement_scale - 1.0F);
        *distance = full_metadata.add + query_.cluster_g_add[node.cluster_id] +
                    full_metadata.rescale * (supplement_scale * exact_centered_ip + supplement_ip -
                                             supplement_center * query_.query_sum);
        return IsFiniteRaBitQValue(*distance);
    }

    [[nodiscard]] bool
    HasValidFilterDistance(const HGraphRaBitQFusedDataCell::CodeView& node, float distance) const {
        return node.cluster_id < query_.cluster_count and
               node.cluster_id < scaled_cluster_g_error_.size() and
               IsFiniteRaBitQValue(distance) and distance < std::numeric_limits<float>::max();
    }

private:
    const RaBitQFusedTraversalQuery& query_;
    std::array<float, K_FUSED_CLUSTER_COUNT> scaled_cluster_g_error_{};
};

template <bool filtered>
class SearchBuffer;

// The unfiltered specialization keeps the original sorted candidate array.
template <>
class SearchBuffer<false> {
public:
    SearchBuffer(uint64_t capacity, Allocator* allocator)
        : data_(capacity + 1, allocator), capacity_(capacity) {
    }

    void
    Insert(InnerIdType id, float distance, bool /*allowed*/, bool has_saved_bound = false) {
        if (IsFull(distance)) {
            return;
        }
        const auto pos = binary_search(distance);
        std::memmove(
            data_.data() + pos + 1, data_.data() + pos, (size_ - pos) * sizeof(SearchBufferRecord));
        data_[pos] = {distance, id, false, has_saved_bound};
        size_ += static_cast<uint64_t>(size_ < capacity_);
        current_ = std::min(current_, pos);
    }

    [[nodiscard]] bool
    HasNext() const {
        return current_ < size_;
    }

    InnerIdType
    Pop() {
        const auto id = data_[current_].id;
        data_[current_].checked = true;
        ++current_;
        while (current_ < size_ and data_[current_].checked) {
            ++current_;
        }
        return id;
    }

    void
    Reset() {
        size_ = current_ = 0;
    }

    [[nodiscard]] float
    NextDistance() const {
        return data_[current_].distance;
    }

    [[nodiscard]] bool
    TopExpanded(uint64_t k) const {
        return current_ >= k;
    }

    // A sparse row can expose a large gap before the frontier fills. Wait
    // for the same width as calibration. Checked entries stay sorted, so
    // after the first k expand, entry k-1 is the k-th best expanded distance.
    [[nodiscard]] bool
    ShouldStop(uint64_t k, float alpha) const {
        return size_ == capacity_ and TopExpanded(k) and
               data_[current_].distance > alpha * std::max(0.0F, data_[k - 1].distance);
    }

    [[nodiscard]] InnerIdType
    NextId() const {
        return data_[current_].id;
    }

    [[nodiscard]] uint64_t
    Size() const {
        return size_;
    }

    [[nodiscard]] float
    WorstDistance() const {
        return size_ != 0 and size_ == capacity_ ? data_[size_ - 1].distance
                                                 : std::numeric_limits<float>::max();
    }

    [[nodiscard]] const SearchBufferRecord&
    operator[](uint64_t index) const {
        return data_[index];
    }

    [[nodiscard]] bool
    IsFull(float distance) const {
        return size_ == capacity_ and distance > data_[size_ - 1].distance;
    }

private:
    [[nodiscard]] uint64_t
    binary_search(float distance) const {
        const auto* first = data_.data();
        uint64_t length = size_;
        while (length > 1) {
            const auto half = length >> 1U;
            const auto* next = first + half;
            first = next[-1].distance < distance ? next : first;
            length -= half;
        }
        return static_cast<uint64_t>(first - data_.data()) +
               static_cast<uint64_t>(length != 0 and first->distance < distance);
    }

    Vector<SearchBufferRecord> data_;
    uint64_t size_{0};
    uint64_t current_{0};
    uint64_t capacity_{0};
};

// Only filtered traversal owns the frontier and accepted-candidate heaps.
template <>
class SearchBuffer<true> {
public:
    SearchBuffer(uint64_t capacity, Allocator* allocator)
        : capacity_(capacity),
          frontier_(allocator, -1),
          accepted_(allocator, static_cast<int64_t>(capacity)) {
    }

    void
    Insert(InnerIdType id, float distance, bool allowed, bool /*has_saved_bound*/ = false) {
        if (IsFull(distance)) {
            return;
        }
        // Equal accepted candidates must obey ef admission too. Rejected bridges remain
        // eligible at the cutoff so filtering cannot hide a better accepted descendant.
        if (allowed and accepted_.Size() == capacity_ and distance >= accepted_.Top().first) {
            return;
        }
        frontier_.Push(distance, id);
        if (allowed) {
            RecordAccepted(id, distance);
        }
    }

    // Aliases contribute a distance boundary but have no adjacency to expand.
    void
    RecordAccepted(InnerIdType id, float distance) {
        accepted_.Push(distance, id);
    }

    [[nodiscard]] bool
    HasNext() const {
        return not frontier_.Empty() and not IsFull(frontier_.Top().first);
    }

    InnerIdType
    Pop() {
        const auto id = frontier_.Top().second;
        frontier_.Pop();
        return id;
    }

    [[nodiscard]] InnerIdType
    NextId() const {
        return frontier_.Top().second;
    }

    [[nodiscard]] bool
    IsFull(float distance) const {
        return accepted_.Size() == capacity_ and distance > accepted_.Top().first;
    }

private:
    uint64_t capacity_;
    StandardHeap<false, false> frontier_;
    StandardHeap<true, true> accepted_;
};

template <bool filtered>
class FusedSearchFilter;

template <>
class FusedSearchFilter<false> {
public:
    FusedSearchFilter(const InnerSearchParam& /*param*/, Allocator* /*allocator*/) {
    }

    [[nodiscard]] static bool
    IsAllowed(InnerIdType /*id*/) {
        return true;
    }

    [[nodiscard]] static bool
    HasDeferred() {
        return false;
    }
};

template <>
class FusedSearchFilter<true> {
public:
    FusedSearchFilter(const InnerSearchParam& param, Allocator* allocator)
        : filter_(param.is_inner_id_allowed.get()), deferred_bridges_(allocator) {
        if (not param.executors.empty() and param.executors[0] != nullptr) {
            param.executors[0]->Clear();
            attribute_filter_ = param.executors[0]->Run();
        }
        if (filter_ != nullptr) {
            bitmap_ = filter_->GetValidBitmap(&bitmap_size_);
        }
        if (param.search_mode != RANGE_SEARCH and
            (filter_ != nullptr or attribute_filter_ != nullptr)) {
            const float ratio = filter_ == nullptr ? 1.0F : filter_->ValidRatio();
            skip_strategy_ = create_filter_search_skip_strategy(
                param.skip_strategy_type, ratio, param.skip_ratio);
        }
    }

    [[nodiscard]] bool
    IsAllowed(InnerIdType id) const {
        const bool allowed = bitmap_ != nullptr and id < bitmap_size_
                                 ? bitmap_[id] != 0
                                 : filter_ == nullptr or filter_->CheckValid(id);
        return allowed and (attribute_filter_ == nullptr or attribute_filter_->CheckValid(id));
    }

    [[nodiscard]] bool
    ShouldSkip() const {
        return skip_strategy_ != nullptr and not skip_strategy_->ShouldVisit();
    }

    void
    Defer(InnerIdType id) {
        deferred_bridges_.push_back(id);
    }

    [[nodiscard]] bool
    HasDeferred() const {
        return deferred_cursor_ < deferred_bridges_.size();
    }

    InnerIdType
    PopDeferred() {
        return deferred_bridges_[deferred_cursor_++];
    }

private:
    Filter* filter_;
    Filter* attribute_filter_{nullptr};
    const uint8_t* bitmap_{nullptr};
    uint64_t bitmap_size_{0};
    FilterSearchSkipStrategyPtr skip_strategy_;
    Vector<InnerIdType> deferred_bridges_;
    uint64_t deferred_cursor_{0};
};

// Greedy descent over the sparse upper layers. Only the winning ID and
// distance cross layers. Filtering and visited state belong to the bottom graph.
template <bool sampling = false>
void
route_tq4(const Vector<GraphInterfacePtr>& layers,
          const HGraphRaBitQFusedDataCell& graph,
          const GingerPcaCodec& codec,
          const uint8_t* packed_query,
          const MutexArrayPtr& neighbors_mutex,
          Allocator* allocator,
          InnerIdType& entry,
          float& best,
          InnerIdType excluded = 0) {
    Vector<InnerIdType> neighbors(allocator);
    const auto consider = [&](InnerIdType id, float distance) {
        // Same greedy tie rule as the full-dimensional route.
        if (distance < best) {
            entry = id;
            best = distance;
        }
    };
    for (uint64_t level = layers.size(); level > 0; --level) {
        const auto& layer = layers[level - 1];
        if (layer == nullptr) {
            continue;
        }
        InnerIdType current;
        do {
            current = entry;
            // A missing sparse row may leave the output buffer untouched.
            neighbors.clear();
            {
                MaybeSharedLock node_lock(neighbors_mutex, current);
                layer->GetNeighbors(current, neighbors);
            }
            // Capacity can include reserved rows. Only score published PCA codes,
            // preserving adjacency order just as in the bottom traversal.
            const auto total = graph.TotalCount();
            uint64_t kept = 0;
            for (const auto id : neighbors) {
                CHECK_ARGUMENT(id < graph.Capacity(), "invalid fused record id");
                if constexpr (sampling) {
                    if (id == excluded) {
                        continue;
                    }
                }
                if (id < total) {
                    graph.PrefetchPca(id);
                    neighbors[kept++] = id;
                }
            }
            neighbors.resize(kept);
            uint64_t i = 0;
            for (; i + 4 <= neighbors.size(); i += 4) {
                const uint8_t* codes[4];
                for (uint32_t lane = 0; lane < 4; ++lane) {
                    codes[lane] = graph.PcaCode(neighbors[i + lane]);
                }
                float distances[4];
                codec.DistanceBatch4(packed_query, codes, distances);
                for (uint32_t lane = 0; lane < 4; ++lane) {
                    consider(neighbors[i + lane], distances[lane]);
                }
            }
            for (; i < neighbors.size(); ++i) {
                const auto id = neighbors[i];
                consider(id, codec.Distance(packed_query, graph.PcaCode(id)));
            }
        } while (entry != current);
    }
}

// The graph is immutable here. Reconstruct only the navigation query, never
// decode a full vector or access the external supplement. Each probe uses
// the normal entry point and excludes its source ID on every layer.
float
calibrate_tq4(const HGraphRaBitQFusedDataCell& graph,
              const InnerSearchParam& param,
              VisitedList& visited,
              Allocator* allocator,
              const MutexArrayPtr& mutexes) {
    const uint64_t total = graph.TotalCount();
    const uint64_t ef = param.ef;
    const auto k = static_cast<uint64_t>(param.rerank_topk);
    const auto* codec = graph.PcaCodec();
    if (codec == nullptr or total < 512 or total <= ef or graph.CsrRowCount() != total or
        graph.BufferedRowCount() != 0 or not graph.CheckIdExists(param.ep) or k == 0 or k >= ef or
        ef > 1024) {
        return 0.0F;
    }
    // Bound the cold work at wide ef. One reproducible sample in each stratum
    // avoids clustering the probes when neighboring graph nodes were reordered.
    constexpr uint64_t max_samples = 256;
    const auto samples = ef <= 512 ? max_samples : max_samples / 2;
    std::array<float, max_samples> peaks{};
    size_t valid = 0;
    std::minstd_rand rng(42);
    Vector<uint8_t> query(GingerPcaCodec::QuerySize(graph.PcaDim()), allocator);
    Vector<InnerIdType> scratch(allocator);
    SearchBuffer<false> queue(ef, allocator);
    for (uint64_t i = 0; i < samples; ++i) {
        const auto begin = i * total / samples;
        const auto end = (i + 1) * total / samples;
        const auto sample = static_cast<InnerIdType>(begin + rng() % (end - begin));
        float regularizer = 0;
        if (sample == param.ep or
            not codec->EncodePseudoQuery(graph.PcaCode(sample), query.data(), regularizer)) {
            continue;
        }
        auto entry = param.ep;
        float best = codec->Distance(query.data(), graph.PcaCode(entry));
        if (param.rabitq_pca_routes != nullptr) {
            route_tq4<true>(*param.rabitq_pca_routes,
                            graph,
                            *codec,
                            query.data(),
                            mutexes,
                            allocator,
                            entry,
                            best,
                            sample);
        }
        visited.Reset();
        visited.Set(sample);
        visited.Set(entry);
        queue.Reset();
        queue.Insert(entry, best, true);
        float peak = 0;
        uint64_t hops = 0;
        // Skip pathological probes rather than calibrating on truncated ratios.
        while (queue.HasNext() and hops < 4 * ef) {
            if (hops >= 12 and queue.Size() == ef and queue.TopExpanded(k)) {
                const float kth = queue[k - 1].distance;
                if (kth > 0) {
                    // Near duplicates can make the k-th score arbitrarily
                    // small. Shrink the excess ratio towards one at that scale.
                    peak =
                        std::max(peak, 1.0F + (queue.NextDistance() - kth) / (kth + regularizer));
                }
            }
            ++hops;
            const auto id = queue.Pop();
            const auto [ids, count] = graph.GetNeighborView(id, &scratch);
            uint32_t n = 0;
            for (uint32_t j = 0; j < count; ++j) {
                const auto neighbor = ids[j];
                if (neighbor < total and not visited.TestAndSet(neighbor)) {
                    graph.PrefetchPca(neighbor);
                    scratch[n++] = neighbor;
                }
            }
            uint32_t j = 0;
            for (; j + 4 <= n; j += 4) {
                const uint8_t* codes[4];
                for (int lane = 0; lane < 4; ++lane) {
                    codes[lane] = graph.PcaCode(scratch[j + lane]);
                }
                float distances[4];
                codec->DistanceBatch4(query.data(), codes, distances);
                for (int lane = 0; lane < 4; ++lane) {
                    queue.Insert(scratch[j + lane], distances[lane], true);
                }
            }
            for (; j < n; ++j) {
                queue.Insert(
                    scratch[j], codec->Distance(query.data(), graph.PcaCode(scratch[j])), true);
            }
        }
        if (not queue.HasNext() and peak > 1 and IsFiniteRaBitQValue(peak) and
            queue[k - 1].distance > 0) {
            peaks[valid++] = peak;
        }
    }
    if (valid < samples / 4) {
        return 0.0F;
    }
    std::sort(peaks.begin(), peaks.begin() + valid);
    return 0.5F * peaks[(valid - 1) / 2] + 0.5F * peaks[valid / 2];
}

// Delay stopping while the k-th score is moving, or when a recent expansion
// improved the next candidate by more than the current distance gap.
struct Tq4StopState {
    uint32_t block{0};
    uint32_t boundary{0};
    uint32_t changed{0};
    float kth{0};
    float previous{0};
    float drop{0};
    float last_drop{0};

    bool
    ShouldStop(
        const SearchBuffer<false>& queue, uint64_t k, uint64_t ef, uint32_t hops, float ratio) {
        const float next = queue.NextDistance();
        if (hops == boundary) {
            boundary += block;
            last_drop = drop;
            drop = 0;
        }
        drop = std::max(drop, previous - next);
        previous = next;
        if (queue.Size() < k) {
            return false;
        }
        const auto d = queue[k - 1].distance;
        if (kth != d) {
            kth = d;
            changed = hops;
        }
        return hops >= 12 and hops - changed >= block and queue.Size() == ef and
               queue.TopExpanded(k) and d > 0 and next > ratio * d and
               next - d > std::max(last_drop, drop);
    }
};

template <bool filtered, typename Scorer>
DistHeapPtr
search_direct_fused(const HGraphRaBitQFusedDataCellPtr& graph,
                    const VisitedListPtr& visited_list,
                    const InnerSearchParam& search_param,
                    QueryContext* ctx,
                    RaBitQCandidateVector* lower_bound_candidates,
                    Allocator* allocator,
                    const MutexArrayPtr& neighbors_mutex,
                    const Scorer& scorer,
                    const float* projected_query) {
    if (search_param.ef == 0 or not graph->CheckIdExists(search_param.ep)) {
        return std::make_shared<StandardHeap<true, false>>(allocator, -1);
    }
    const bool external = graph->HasExternalSupplement();
    const bool use_pca = projected_query != nullptr;
    uint32_t duplicate_pca_count = 0;
    const auto* pca_codec = graph->PcaCodec();
    Vector<uint8_t> packed_query(allocator);
    if (use_pca and pca_codec != nullptr) {
        packed_query.resize(GingerPcaCodec::QuerySize(graph->PcaDim()));
        pca_codec->EncodeQuery(projected_query, packed_query.data());
    }
    const auto pca_distance = [&](InnerIdType id) {
        if (pca_codec != nullptr) {
            return pca_codec->Distance(packed_query.data(), graph->PcaCode(id));
        }
        return SQ8LocalComputeL2Sqr(projected_query, graph->PcaCode(id), graph->PcaDim());
    };
    if (use_pca) {
        // PCA estimates are not full-dimensional bounds or reusable RaBitQ inner products.
        // Only the final ef survivors may enter the full-dimensional reranker.
        lower_bound_candidates = nullptr;
    }
    if (lower_bound_candidates != nullptr) {
        lower_bound_candidates->clear();
        const uint64_t reserve_hint =
            external ? search_param.ef
                     : (static_cast<uint64_t>(search_param.ef) + 4U) * graph->MaximumDegree() + 1U;
        lower_bound_candidates->reserve(std::min<uint64_t>(graph->TotalCount(), reserve_hint));
    }

    const uint64_t rerank_topk = static_cast<uint64_t>(std::max<int64_t>(
        1, search_param.rerank_topk > 0 ? search_param.rerank_topk : search_param.topk));
    const bool range_search = search_param.search_mode == RANGE_SEARCH;
    const uint64_t result_limit =
        range_search ? (search_param.range_search_limit_size > 0
                            ? static_cast<uint64_t>(search_param.range_search_limit_size)
                            : static_cast<uint64_t>(graph->Capacity()))
                     : rerank_topk;
    const bool should_rerank =
        search_param.enable_rabitq_one_bit_search and search_param.enable_reorder;
    const bool deferred_rerank =
        external or (not range_search and HGraphRaBitQSearcher::ShouldDeferRerank(search_param));
    const uint64_t deferred_rerank_count = std::max<uint64_t>(search_param.ef, 2 * rerank_topk);
    const auto estimate_limit = external ? search_param.ef : deferred_rerank_count;
    // In plain external KNN every traversed ID is eligible, and both queues retain
    // the same ef survivors in the same tie order, including already-expanded nodes.
    const bool share_candidates =
        not filtered and external and not range_search and not search_param.consider_duplicate and
        not has_traversal_filter(search_param) and not search_param.distance_threshold.has_value();
    const auto result_capacity = deferred_rerank ? estimate_limit : result_limit;
    BoundedResults results(share_candidates ? 0 : result_capacity, allocator);
    SearchBuffer<filtered> candidate_set(search_param.ef, allocator);

    uint32_t rabitq_filter_count = 0;
    uint32_t rabitq_full_count = 0;
    uint32_t rabitq_filter_fallback_full_count = 0;
    uint32_t rabitq_hint_full_count = 0;
    uint32_t rabitq_reorder_fallback_full_count = 0;
    uint32_t deferred_finalize_full_count = 0;
    FusedSearchFilter<filtered> filter(search_param, allocator);

    const auto estimate_node = [&](const HGraphRaBitQFusedDataCell::CodeView& node,
                                   float* distance,
                                   float* lower_bound,
                                   float* filter_inner_product) {
        ++rabitq_filter_count;
        if (scorer.Estimate(node, distance, lower_bound, filter_inner_product)) {
            return true;
        }
        if (not external) {
            return false;
        }
        CHECK_ARGUMENT(node.cluster_id < K_FUSED_CLUSTER_COUNT, "invalid fused cluster id");
        if (not scorer.HasValidFilterDistance(node, *distance)) {
            *distance = std::numeric_limits<float>::max();
        }
        *lower_bound = std::numeric_limits<float>::max();
        *filter_inner_product = std::numeric_limits<float>::quiet_NaN();
        return true;
    };
    const auto score_node = [&](const HGraphRaBitQFusedDataCell::CodeView& node,
                                float* distance,
                                float* lower_bound,
                                float* filter_inner_product,
                                bool* full_distance_available) {
        *full_distance_available = false;
        if (search_param.enable_rabitq_one_bit_search) {
            if (estimate_node(node, distance, lower_bound, filter_inner_product)) {
                return true;
            }
            if (not should_rerank) {
                if (scorer.HasValidFilterDistance(node, *distance)) {
                    *lower_bound = *distance;
                    return true;
                }
            }
            ++rabitq_filter_fallback_full_count;
        }
        ++rabitq_full_count;
        *filter_inner_product = std::numeric_limits<float>::quiet_NaN();
        *full_distance_available = scorer.FullDirect(node, distance);
        if (not(*full_distance_available)) {
            return false;
        }
        *lower_bound = *distance;
        return true;
    };
    const auto refine_node = [&](const HGraphRaBitQFusedDataCell::CodeView& node,
                                 float filter_inner_product,
                                 float* distance) {
        ++rabitq_full_count;
        if constexpr (Scorer::K_EXACT_FILTER_HINT) {
            if (IsFiniteRaBitQValue(filter_inner_product)) {
                if (scorer.FullWithHint(node, filter_inner_product, distance)) {
                    ++rabitq_hint_full_count;
                    return true;
                }
            }
        }
        ++rabitq_reorder_fallback_full_count;
        return scorer.FullDirect(node, distance);
    };
    const auto record_lower_bound = [&](InnerIdType id,
                                        float lower_bound,
                                        float filter_inner_product,
                                        bool allowed,
                                        float full_distance) {
        if (lower_bound_candidates == nullptr or not allowed) {
            return K_INVALID_CANDIDATE_INDEX;
        }
        // As in BasicSearcher, retain additional candidates once the ef estimate heap is full.
        // A missing bound must survive for full scoring.
        if (external) {
            const auto skip_bound = [&](const auto& survivors) {
                return survivors.Size() < search_param.ef or
                       (lower_bound >= survivors.WorstDistance() and
                        lower_bound < std::numeric_limits<float>::max());
            };
            const bool skip = [&]() {
                if constexpr (not filtered) {
                    if (share_candidates) {
                        return skip_bound(candidate_set);
                    }
                }
                return skip_bound(results);
            }();
            if (skip) {
                return K_INVALID_CANDIDATE_INDEX;
            }
        }
        const auto candidate_index = lower_bound_candidates->size();
        if (candidate_index >= K_INVALID_CANDIDATE_INDEX) {
            return K_INVALID_CANDIDATE_INDEX;
        }
        lower_bound_candidates->push_back({lower_bound,
                                           Scorer::K_EXACT_FILTER_HINT
                                               ? filter_inner_product
                                               : std::numeric_limits<float>::quiet_NaN(),
                                           id,
                                           full_distance});
        return static_cast<uint32_t>(candidate_index);
    };
    const auto result_eligible = [&](float distance) {
        return not range_search or distance <= search_param.radius;
    };
    const auto insert_duplicates = [&](InnerIdType id, bool representative_allowed) {
        if (not search_param.consider_duplicate) {
            return;
        }
        const auto group_id = graph->GetGroupId(id);
        auto duplicate_ids = graph->GetDuplicateIds(group_id);
        duplicate_ids.push_back(group_id);
        float best_alias_distance = std::numeric_limits<float>::infinity();
        for (const auto duplicate : duplicate_ids) {
            if (duplicate == id) {
                continue;
            }
            if (not filter.IsAllowed(duplicate)) {
                continue;
            }
            float duplicate_distance = 0.0F;
            if (use_pca) {
                duplicate_distance = pca_distance(duplicate);
                ++duplicate_pca_count;
                if constexpr (filtered) {
                    best_alias_distance = std::min(best_alias_distance, duplicate_distance);
                }
                results.Insert(
                    duplicate, duplicate_distance, std::numeric_limits<float>::quiet_NaN(), false);
                continue;
            }
            if (external) {
                float bound = 0.0F;
                float hint = 0.0F;
                bool full = false;
                if (score_node(
                        graph->GetCodeView(duplicate), &duplicate_distance, &bound, &hint, &full)) {
                    const auto index = record_lower_bound(
                        duplicate, bound, hint, true, std::numeric_limits<float>::quiet_NaN());
                    if constexpr (filtered) {
                        best_alias_distance = std::min(best_alias_distance, duplicate_distance);
                    }
                    results.Insert(duplicate, duplicate_distance, hint, false, index);
                }
                continue;
            }
            ++rabitq_full_count;
            if (not scorer.FullDirect(graph->GetCodeView(duplicate), &duplicate_distance) or
                not result_eligible(duplicate_distance)) {
                continue;
            }
            const auto candidate_index = record_lower_bound(duplicate,
                                                            duplicate_distance,
                                                            std::numeric_limits<float>::quiet_NaN(),
                                                            true,
                                                            duplicate_distance);
            if constexpr (filtered) {
                best_alias_distance = std::min(best_alias_distance, duplicate_distance);
            }
            results.Insert(duplicate,
                           duplicate_distance,
                           std::numeric_limits<float>::quiet_NaN(),
                           true,
                           candidate_index);
        }
        if constexpr (filtered) {
            // Each graph representative contributes at most one entry to the traversal boundary.
            if (not representative_allowed and std::isfinite(best_alias_distance)) {
                candidate_set.RecordAccepted(id, best_alias_distance);
            }
        }
    };

    auto entry_point = search_param.ep;
    float entry_distance = 0.0F;
    float entry_lower_bound = 0.0F;
    float entry_filter_ip = std::numeric_limits<float>::quiet_NaN();
    bool entry_full_distance_available = false;
    if (use_pca) {
        entry_distance = pca_distance(entry_point);
        if (pca_codec != nullptr and search_param.rabitq_pca_routes != nullptr) {
            route_tq4(*search_param.rabitq_pca_routes,
                      *graph,
                      *pca_codec,
                      packed_query.data(),
                      neighbors_mutex,
                      allocator,
                      entry_point,
                      entry_distance);
        }
    }
    const auto entry_node = graph->GetCodeView(entry_point);
    if (not use_pca and not score_node(entry_node,
                                       &entry_distance,
                                       &entry_lower_bound,
                                       &entry_filter_ip,
                                       &entry_full_distance_available)) {
        return std::make_shared<StandardHeap<true, false>>(allocator, -1);
    }
    const bool entry_allowed = filter.IsAllowed(entry_point);
    if (not external and should_rerank and entry_allowed and not entry_full_distance_available) {
        if (not refine_node(entry_node, entry_filter_ip, &entry_distance)) {
            return std::make_shared<StandardHeap<true, false>>(allocator, -1);
        }
        entry_full_distance_available = true;
    }
    const auto entry_candidate_index = record_lower_bound(
        entry_point,
        entry_lower_bound,
        entry_filter_ip,
        entry_allowed,
        entry_full_distance_available ? entry_distance : std::numeric_limits<float>::quiet_NaN());
    candidate_set.Insert(
        entry_point,
        not external and should_rerank and not entry_allowed ? entry_lower_bound : entry_distance,
        entry_allowed,
        entry_candidate_index != K_INVALID_CANDIDATE_INDEX);
    visited_list->Set(entry_point);
    if (not share_candidates and entry_allowed and result_eligible(entry_distance)) {
        results.Insert(
            entry_point,
            entry_distance,
            Scorer::K_EXACT_FILTER_HINT ? entry_filter_ip : std::numeric_limits<float>::quiet_NaN(),
            entry_full_distance_available,
            entry_candidate_index);
    }
    insert_duplicates(entry_point, entry_allowed);

    uint32_t hops = 0;
    uint32_t distance_computations = 1;
    auto* reasoning = ctx == nullptr ? nullptr : ctx->reasoning_ctx;
    const bool stable_pca = use_pca and SearchLockScope::IsNoLock();
    const auto* csr_offsets = stable_pca ? graph->CsrSearchOffsets() : nullptr;
    const bool can_stop = use_pca and pca_codec != nullptr and share_candidates and
                          reasoning == nullptr and ctx != nullptr;
    const float stop_alpha = can_stop ? ctx->distance_early_stop_alpha : 0.0F;
    const float stop_ratio = search_param.rabitq_stop_ratio;
    Tq4StopState adaptive;
    if (stop_ratio > 0) {
        adaptive.block = static_cast<uint32_t>(std::ceil(
            std::sqrt(static_cast<double>(search_param.ef) * static_cast<double>(rerank_topk))));
    }
    if (stop_alpha > 0 and ctx->stats != nullptr) {
        ctx->stats->early_stop_armed.store(true, std::memory_order_relaxed);
    }
    InnerIdType last_prefetched_candidate = std::numeric_limits<InnerIdType>::max();
    const auto prefetch_next_candidate = [&]() {
        if (not candidate_set.HasNext()) {
            return;
        }
        const auto next_id = candidate_set.NextId();
        if (next_id != last_prefetched_candidate) {
            graph->PrefetchNodeHeader(next_id);
            last_prefetched_candidate = next_id;
        }
    };
    const auto process_scored_node = [&](InnerIdType neighbor,
                                         const HGraphRaBitQFusedDataCell::CodeView& node,
                                         float distance,
                                         float lower_bound,
                                         float filter_inner_product,
                                         bool supplement_prefetched,
                                         bool full_distance_available,
                                         bool filter_allowed) {
        const bool allowed = not filtered or filter_allowed;
        ++distance_computations;
        if (reasoning != nullptr) {
            reasoning->RecordVisit(neighbor, distance, hops);  // [reasoning]
        }

        if (deferred_rerank) {
            const auto candidate_index = record_lower_bound(
                neighbor,
                lower_bound,
                filter_inner_product,
                allowed,
                full_distance_available ? distance : std::numeric_limits<float>::quiet_NaN());
            // External traversal compares hot estimates for both accepted nodes and bridges.
            // Inline refinement compares a rejected bridge's bound with the accepted boundary.
            const float traversal_distance =
                not external and should_rerank and not allowed ? lower_bound : distance;
            candidate_set.Insert(neighbor,
                                 traversal_distance,
                                 allowed,
                                 candidate_index != K_INVALID_CANDIDATE_INDEX);
            if (allowed) {
                if (not share_candidates and result_eligible(distance)) {
                    results.Insert(neighbor,
                                   distance,
                                   filter_inner_product,
                                   full_distance_available,
                                   candidate_index);
                }
            } else if (reasoning != nullptr) {
                reasoning->RecordFilterReject(neighbor);  // [reasoning]
            }
            insert_duplicates(neighbor, allowed);
            prefetch_next_candidate();
            return;
        }

        const bool promising = results.Size() < rerank_topk or
                               (should_rerank ? lower_bound : distance) < results.WorstDistance();
        if (promising and allowed and should_rerank and not full_distance_available) {
            if (not supplement_prefetched) {
                graph->PrefetchFusedSupplement(neighbor);
            }
            if (not refine_node(node, filter_inner_product, &distance)) {
                return;
            }
            full_distance_available = true;
        }
        if (promising) {
            record_lower_bound(
                neighbor,
                lower_bound,
                filter_inner_product,
                allowed,
                full_distance_available ? distance : std::numeric_limits<float>::quiet_NaN());
        }
        const float traversal_distance =
            not external and should_rerank and not allowed ? lower_bound : distance;
        if (not candidate_set.IsFull(traversal_distance)) {
            candidate_set.Insert(neighbor, traversal_distance, allowed);
        }
        if (promising and allowed and result_eligible(distance)) {
            results.Insert(neighbor, distance, filter_inner_product, full_distance_available);
        } else if (not allowed and reasoning != nullptr) {
            reasoning->RecordFilterReject(neighbor);  // [reasoning]
        }
        if (promising) {
            insert_duplicates(neighbor, allowed);
        }
        prefetch_next_candidate();
    };

    // Preserve the order of candidate insertion, including ties. For CSR, wait
    // for all four scores before resolving an offset and prefetching the row.
    const auto score_pca_candidates = [&](const InnerIdType* ids,
                                          uint32_t count,
                                          bool compressed,
                                          const uint8_t* const* cached = nullptr) {
        distance_computations += count;
        uint64_t i = 0;
        if (pca_codec != nullptr) {
            for (; i + 4 <= count; i += 4) {
                const uint8_t* codes[4];
                float distances[4];
                for (uint32_t j = 0; j < 4; ++j) {
                    codes[j] = cached != nullptr ? cached[i + j] : graph->PcaCode(ids[i + j]);
                }
                pca_codec->DistanceBatch4(packed_query.data(), codes, distances);
                if (compressed) {
                    // The cutoff can only tighten while inserting this group.
                    // Discard definite misses now and recheck survivors in lane order.
                    uint32_t lanes = 0;
                    for (uint32_t j = 0; j < 4; ++j) {
                        lanes |= static_cast<uint32_t>(not candidate_set.IsFull(distances[j])) << j;
                    }
                    if (lanes == 0) {
                        continue;
                    }
                    do {
                        const auto j = std::countr_zero(lanes);
                        candidate_set.Insert(ids[i + j], distances[j], true);
                        lanes &= lanes - 1;
                    } while (lanes != 0);
                    prefetch_next_candidate();
                } else {
                    for (uint32_t j = 0; j < 4; ++j) {
                        candidate_set.Insert(ids[i + j], distances[j], true);
                        prefetch_next_candidate();
                    }
                }
            }
        }
        for (; i < count; ++i) {
            const auto id = ids[i];
            candidate_set.Insert(id,
                                 cached != nullptr and pca_codec != nullptr
                                     ? pca_codec->Distance(packed_query.data(), cached[i])
                                     : pca_distance(id),
                                 true);
            prefetch_next_candidate();
        }
    };

    Vector<InnerIdType> csr_neighbors(allocator);
    Vector<InnerIdType> fresh_neighbors(allocator);
    Vector<uint8_t> fresh_allowed(allocator);
    while (candidate_set.HasNext() or filter.HasDeferred()) {
        if constexpr (not filtered) {
            // Use the gap on squared TQ4 distances before charging the next hop.
            if (stop_alpha > 0 and
                (stop_ratio > 0
                     ? adaptive.ShouldStop(
                           candidate_set, rerank_topk, search_param.ef, hops, stop_ratio)
                     : hops >= 12 and candidate_set.ShouldStop(rerank_topk, stop_alpha))) {
                if (ctx->stats != nullptr) {
                    ctx->stats->early_stop_count.fetch_add(1, std::memory_order_relaxed);
                }
                break;
            }
        }
        const bool recovering = filtered and not candidate_set.HasNext();
        if (not recovering) {
            ++hops;
        }
        if (not recovering and hops >= search_param.hops_limit) {
            if (reasoning != nullptr) {
                reasoning->SetTermination(ReasoningTermination::kHopsLimitReached);  // [reasoning]
            }
            break;
        }
        if (search_param.time_cost != nullptr and search_param.time_cost->CheckOvertime()) {
            if (ctx != nullptr and ctx->stats != nullptr) {
                ctx->stats->is_timeout.store(true, std::memory_order_relaxed);
            }
            if (reasoning != nullptr) {
                reasoning->SetTermination(ReasoningTermination::kTimeout);  // [reasoning]
            }
            break;
        }
        if (reasoning != nullptr and not recovering) {
            reasoning->AddSearchHop();  // [reasoning]
        }

        // A skipped bridge is eventually scored against the accepted-candidate boundary.
        // It is not permanently lost merely because it was marked visited while gathering edges.
        const auto current_id = [&]() {
            if constexpr (filtered) {
                if (recovering) {
                    return filter.PopDeferred();
                }
            }
            return candidate_set.Pop();
        }();
        // Overlap the next offset lookup with decoding this row. Looking up
        // the byte range immediately would stall on a cold offset block.
        if (csr_offsets != nullptr) {
            if (candidate_set.HasNext()) {
                csr_offsets->Prefetch(candidate_set.NextId());
            }
        } else if (use_pca) {
            prefetch_next_candidate();
        }
        MaybeSharedLock node_lock(neighbors_mutex, current_id);
        const auto [row, count] = graph->GetNeighborView(current_id, &csr_neighbors);
        if (csr_offsets != nullptr) {
            prefetch_next_candidate();
        }
        const auto neighbor_count = recovering ? 1U : count;
        const auto* neighbors = recovering ? &current_id : row;
        if constexpr (not filtered) {
            if (stable_pca and share_candidates and reasoning == nullptr) {
                // Under the no-mutation contract, the publication limit is stable
                // across the entire row. Inline edges remain in the graph and
                // are unsorted, so check each ID and write to separate scratch.
                if (csr_offsets == nullptr) {
                    const auto total = graph->TotalCount();
                    fresh_neighbors.resize(graph->MaximumDegree());
                    uint32_t kept = 0;
                    for (uint32_t i = 0; i < neighbor_count; ++i) {
                        const auto id = neighbors[i];
                        if (id < total and not visited_list->TestAndSet(id)) {
                            graph->PrefetchPca(id);
                            fresh_neighbors[kept++] = id;
                        }
                    }
                    score_pca_candidates(fresh_neighbors.data(), kept, false);
                    continue;
                }
                // The decoded row is sorted and belongs to this query. Clip any
                // unpublished suffix once, then compact fresh IDs in place.
                const auto total = graph->TotalCount();
                auto valid = neighbor_count;
                if (valid != 0 and neighbors[valid - 1] >= total) {
                    valid = std::lower_bound(neighbors, neighbors + valid, total) - neighbors;
                }
                uint32_t kept = 0;
                const uint8_t* rows[64];
                const bool cache = pca_codec != nullptr and
                                   GingerPcaCodec::CodeSize(graph->PcaDim()) == 128 and
                                   valid <= std::size(rows);
                if (cache) {
                    // Issue both cache-line requests independently of the visited bits.
                    // An already-seen id has a published, usually hot code as well.
                    for (uint32_t i = 0; i < valid; ++i) {
                        const auto id = neighbors[i];
                        const auto* code = graph->PcaCode(id);
                        __builtin_prefetch(code, 0, 3);
                        __builtin_prefetch(code + 64, 0, 3);
                        rows[kept] = code;
                        csr_neighbors[kept] = id;
                        kept += static_cast<uint32_t>(not visited_list->TestAndSet(id));
                    }
                } else {
                    for (uint32_t i = 0; i < valid; ++i) {
                        const auto id = neighbors[i];
                        if (not visited_list->TestAndSet(id)) {
                            graph->PrefetchPca(id);
                            csr_neighbors[kept++] = id;
                        }
                    }
                }
                score_pca_candidates(csr_neighbors.data(), kept, true, cache ? rows : nullptr);
                continue;
            }
        }
        fresh_neighbors.clear();
        fresh_neighbors.reserve(neighbor_count);
        if constexpr (filtered) {
            fresh_allowed.clear();
            fresh_allowed.reserve(neighbor_count);
        }
        for (uint32_t i = 0; i < neighbor_count; ++i) {
            InnerIdType neighbor = 0;
            if (graph->ResolveNeighbor(neighbors[i], neighbor) and
                (recovering or not visited_list->TestAndSet(neighbor))) {
                if constexpr (filtered) {
                    const bool allowed = not recovering and filter.IsAllowed(neighbor);
                    if (not recovering and not fresh_neighbors.empty() and filter.ShouldSkip() and
                        not allowed) {
                        filter.Defer(neighbor);
                        continue;
                    }
                    fresh_allowed.push_back(allowed);
                }
                if (use_pca) {
                    graph->PrefetchPca(neighbor);
                } else {
                    graph->PrefetchFusedFilter(neighbor);
                }
                fresh_neighbors.push_back(neighbor);
            }
        }
        if (use_pca) {
            if constexpr (not filtered) {
                // Plain external KNN keeps its ef survivors in candidate_set alone. PCA
                // provides neither a saved bound nor an IP hint. Preserve insertion order.
                if (share_candidates and reasoning == nullptr) {
                    score_pca_candidates(fresh_neighbors.data(), fresh_neighbors.size(), false);
                    continue;
                }
            }
            for (uint64_t i = 0; i < fresh_neighbors.size(); ++i) {
                const auto id = fresh_neighbors[i];
                process_scored_node(id,
                                    {},
                                    pca_distance(id),
                                    0.0F,
                                    std::numeric_limits<float>::quiet_NaN(),
                                    false,
                                    false,
                                    not filtered or fresh_allowed[i]);
            }
            continue;
        }
        for (uint64_t begin = 0; begin < fresh_neighbors.size(); begin += 4) {
            const auto* batch_ids = fresh_neighbors.data() + begin;
            const auto batch_count = std::min<uint64_t>(4, fresh_neighbors.size() - begin);
            HGraphRaBitQFusedDataCell::CodeView batch_codes[4]{};
            for (uint32_t lane = 0; lane < batch_count; ++lane) {
                batch_codes[lane] = graph->GetCodeView(batch_ids[lane]);
            }

            float distances[4]{};
            float lower_bounds[4]{};
            float filter_inner_products[4]{std::numeric_limits<float>::quiet_NaN(),
                                           std::numeric_limits<float>::quiet_NaN(),
                                           std::numeric_limits<float>::quiet_NaN(),
                                           std::numeric_limits<float>::quiet_NaN()};
            bool valid[4]{};
            bool full_distance_available[4]{};
            if (batch_count == 4 and search_param.enable_rabitq_one_bit_search) {
                rabitq_filter_count += 4;
                scorer.EstimateBatch4(
                    batch_codes, distances, lower_bounds, filter_inner_products, valid);
                for (uint32_t lane = 0; lane < 4; ++lane) {
                    if (not valid[lane]) {
                        if (external) {
                            CHECK_ARGUMENT(batch_codes[lane].cluster_id < K_FUSED_CLUSTER_COUNT,
                                           "invalid fused cluster id");
                            valid[lane] = true;
                            if (not scorer.HasValidFilterDistance(batch_codes[lane],
                                                                  distances[lane])) {
                                distances[lane] = std::numeric_limits<float>::max();
                            }
                            lower_bounds[lane] = std::numeric_limits<float>::max();
                            filter_inner_products[lane] = std::numeric_limits<float>::quiet_NaN();
                            continue;
                        }
                        if (not should_rerank) {
                            if (scorer.HasValidFilterDistance(batch_codes[lane], distances[lane])) {
                                valid[lane] = true;
                                lower_bounds[lane] = distances[lane];
                                continue;
                            }
                        }
                        ++rabitq_filter_fallback_full_count;
                        ++rabitq_full_count;
                        filter_inner_products[lane] = std::numeric_limits<float>::quiet_NaN();
                        valid[lane] = scorer.FullDirect(batch_codes[lane], distances + lane);
                        full_distance_available[lane] = valid[lane];
                        lower_bounds[lane] = distances[lane];
                    }
                }
            } else {
                for (uint32_t lane = 0; lane < batch_count; ++lane) {
                    valid[lane] = score_node(batch_codes[lane],
                                             distances + lane,
                                             lower_bounds + lane,
                                             filter_inner_products + lane,
                                             full_distance_available + lane);
                }
            }

            bool supplement_prefetched[4]{};
            if (not deferred_rerank and should_rerank) {
                const bool result_not_full = results.Size() < rerank_topk;
                const float bound_snapshot = results.WorstDistance();
                for (uint32_t lane = 0; lane < batch_count; ++lane) {
                    if (valid[lane] and not full_distance_available[lane] and
                        (result_not_full or lower_bounds[lane] < bound_snapshot)) {
                        graph->PrefetchFusedSupplement(batch_ids[lane]);
                        supplement_prefetched[lane] = true;
                    }
                }
            }
            for (uint32_t lane = 0; lane < batch_count; ++lane) {
                if (valid[lane]) {
                    process_scored_node(batch_ids[lane],
                                        batch_codes[lane],
                                        distances[lane],
                                        lower_bounds[lane],
                                        filter_inner_products[lane],
                                        supplement_prefetched[lane],
                                        full_distance_available[lane],
                                        not filtered or fresh_allowed[begin + lane]);
                }
            }
        }
    }

    if (external and not use_pca) {
        // Supply the final ef survivors as well as the traversal's lower-bound candidates.
        // Probe only survivors without a saved hint, using the hot filter even for disk layouts.
        const auto probe_survivor = [&](InnerIdType id) {
            float estimate = 0.0F;
            float bound = 0.0F;
            float hint = 0.0F;
            if (estimate_node(graph->GetCodeView(id), &estimate, &bound, &hint)) {
                lower_bound_candidates->push_back({bound, hint, id});
            }
        };
        if constexpr (not filtered) {
            if (share_candidates) {
                for (uint64_t i = 0; i < candidate_set.Size(); ++i) {
                    if (not candidate_set[i].has_saved_bound) {
                        probe_survivor(candidate_set[i].id);
                    }
                }
            }
        }
        if (not share_candidates) {
            for (uint64_t i = 0; i < results.Size(); ++i) {
                if (results[i].CandidateIndex() == K_INVALID_CANDIDATE_INDEX) {
                    probe_survivor(results[i].id);
                }
            }
        }
    } else if (not external and deferred_rerank) {
        BoundedResults refined(rerank_topk, allocator);
        const auto has_valid_full_distance = [](float distance) {
            return IsFiniteRaBitQValue(distance) and distance < std::numeric_limits<float>::max();
        };
        constexpr uint32_t k_deferred_prefetch = 4;
        const auto initial_prefetch = std::min<uint64_t>(k_deferred_prefetch, results.Size());
        for (uint64_t i = 0; i < initial_prefetch; ++i) {
            if (not results[i].FullDistanceAvailable()) {
                graph->PrefetchFusedSupplement(results[i].id);
            }
        }
        for (uint64_t i = 0; i < results.Size(); ++i) {
            const auto lookahead = i + k_deferred_prefetch;
            if (lookahead < results.Size() and not results[lookahead].FullDistanceAvailable()) {
                graph->PrefetchFusedSupplement(results[lookahead].id);
            }
            const auto& candidate = results[i];
            float full_distance = candidate.distance;
            bool full_distance_available = candidate.FullDistanceAvailable();
            if (not full_distance_available) {
                const auto node = graph->GetCodeView(candidate.id);
                full_distance_available =
                    refine_node(node, candidate.filter_inner_product, &full_distance);
            }
            if (candidate.CandidateIndex() <
                (lower_bound_candidates == nullptr ? 0 : lower_bound_candidates->size())) {
                (*lower_bound_candidates)[candidate.CandidateIndex()].full_distance =
                    full_distance_available ? full_distance : std::numeric_limits<float>::max();
            } else if (full_distance_available) {
                refined.Insert(candidate.id,
                               full_distance,
                               Scorer::K_EXACT_FILTER_HINT
                                   ? candidate.filter_inner_product
                                   : std::numeric_limits<float>::quiet_NaN(),
                               true);
            }
        }

        if (lower_bound_candidates != nullptr) {
            const auto insert_refined = [&](const RaBitQCandidateRecord& candidate,
                                            float full_distance) {
                if (reasoning != nullptr) {
                    reasoning->RecordReorder(
                        candidate.id, candidate.lower_bound, full_distance);  // [reasoning]
                }
                const bool will_evict =
                    refined.Size() == rerank_topk and full_distance <= refined.WorstDistance();
                const auto evicted_id = will_evict ? refined.WorstId() : 0;
                refined.Insert(candidate.id, full_distance, candidate.filter_inner_product, true);
                if (will_evict and reasoning != nullptr) {
                    reasoning->RecordReorderEviction(evicted_id, 0);  // [reasoning]
                }
            };
            // Establish an exact kth threshold from every full distance already computed for the
            // shortlist or by a filter fallback before considering any missing supplement.
            for (const auto& candidate : *lower_bound_candidates) {
                if (has_valid_full_distance(candidate.full_distance)) {
                    insert_refined(candidate, candidate.full_distance);
                }
            }
            for (auto& candidate : *lower_bound_candidates) {
                if (has_valid_full_distance(candidate.full_distance) or
                    candidate.full_distance == std::numeric_limits<float>::max()) {
                    continue;
                }
                const bool promising = refined.Size() < rerank_topk or
                                       not IsFiniteRaBitQValue(candidate.lower_bound) or
                                       candidate.lower_bound < refined.WorstDistance();
                if (not promising) {
                    continue;
                }
                graph->PrefetchFusedSupplement(candidate.id);
                const auto node = graph->GetCodeView(candidate.id);
                float full_distance = 0.0F;
                ++deferred_finalize_full_count;
                if (not refine_node(node, candidate.filter_inner_product, &full_distance)) {
                    candidate.full_distance = std::numeric_limits<float>::max();
                    continue;
                }
                candidate.full_distance = full_distance;
                insert_refined(candidate, full_distance);
            }
        }
        results = std::move(refined);
    }

    auto output = std::make_shared<StandardHeap<true, false>>(allocator, -1);
    if constexpr (not filtered) {
        if (use_pca and share_candidates) {
            for (uint64_t i = 0; i < candidate_set.Size(); ++i) {
                output->Push(candidate_set[i].distance, candidate_set[i].id);
            }
        }
    }
    if (not external or (use_pca and not share_candidates)) {
        for (uint64_t i = 0; i < results.Size(); ++i) {
            output->Push(results[i].distance, results[i].id);
        }
    }
    if (ctx != nullptr and ctx->stats != nullptr) {
        if (use_pca and ctx->track_distance_evaluations) {
            ctx->stats->AddDistance(DistanceEvaluationPhase::APPROXIMATE,
                                    DistanceEvaluationBackend::SQ8,
                                    distance_computations + duplicate_pca_count);
        }
        ctx->stats->dist_cmp.fetch_add(distance_computations, std::memory_order_relaxed);
        ctx->stats->hops.fetch_add(hops, std::memory_order_relaxed);
        ctx->stats->rabitq_filter_count.fetch_add(rabitq_filter_count, std::memory_order_relaxed);
        ctx->stats->rabitq_full_count.fetch_add(rabitq_full_count, std::memory_order_relaxed);
        ctx->stats->rabitq_filter_fallback_full_count.fetch_add(rabitq_filter_fallback_full_count,
                                                                std::memory_order_relaxed);
        ctx->stats->rabitq_reorder_hint_full_count.fetch_add(rabitq_hint_full_count,
                                                             std::memory_order_relaxed);
        ctx->stats->rabitq_reorder_fallback_full_count.fetch_add(rabitq_reorder_fallback_full_count,
                                                                 std::memory_order_relaxed);
        ctx->stats->reorder_distance_count.fetch_add(deferred_finalize_full_count,
                                                     std::memory_order_relaxed);
        if (ctx->track_distance_evaluations and deferred_finalize_full_count > 0) {
            ctx->stats->AddDistance(DistanceEvaluationPhase::RERANK,
                                    DistanceEvaluationBackend::RABITQ,
                                    deferred_finalize_full_count);
        }
    }
    return output;
}

template <bool batch_filter = false, typename Scorer>
InnerIdType
route_direct_fused(const GraphInterfacePtr& route_graph,
                   const HGraphRaBitQFusedDataCellPtr& fused_graph,
                   InnerIdType entry_point,
                   Allocator* allocator,
                   const MutexArrayPtr& neighbors_mutex,
                   const Scorer& scorer) {
    const auto recover_score = [&scorer](const HGraphRaBitQFusedDataCell::CodeView& node,
                                         float* distance) {
        // An unusable bound can still leave a valid filter distance. Only inline views
        // expose a supplement for full scoring. Routing never fetches external records.
        return scorer.HasValidFilterDistance(node, *distance) or
               (node.supplement_code != nullptr and scorer.FullDirect(node, distance));
    };
    const auto score = [&](InnerIdType id, float* distance) {
        const auto node = fused_graph->GetCodeView(id);
        float lower_bound = 0.0F;
        float filter_inner_product = 0.0F;
        return scorer.Estimate(node, distance, &lower_bound, &filter_inner_product) or
               recover_score(node, distance);
    };
    float current_distance = 0.0F;
    if (not score(entry_point, &current_distance)) {
        return entry_point;
    }
    Vector<InnerIdType> neighbors(allocator);
    bool changed = true;
    while (changed) {
        changed = false;
        {
            MaybeSharedLock node_lock(neighbors_mutex, entry_point);
            route_graph->GetNeighbors(entry_point, neighbors);
        }
        uint64_t i = 0;
        if constexpr (batch_filter) {
            // Upper layers use full-dimensional filters even when the bottom graph uses PCA.
            // Keep the next batch warm while scoring this one, outside the adjacency lock.
            const auto prefetch = [&](uint64_t begin) {
                const auto end = std::min<uint64_t>(begin + 4, neighbors.size());
                for (uint64_t j = begin; j < end; ++j) {
                    CHECK_ARGUMENT(neighbors[j] < fused_graph->Capacity(),
                                   "invalid fused record id");
                    fused_graph->PrefetchFusedFilter(neighbors[j]);
                }
            };
            prefetch(0);
            for (; i + 4 <= neighbors.size(); i += 4) {
                prefetch(i + 4);
                HGraphRaBitQFusedDataCell::CodeView nodes[4];
                for (uint32_t lane = 0; lane < 4; ++lane) {
                    nodes[lane] = fused_graph->GetCodeView(neighbors[i + lane]);
                }
                float distances[4]{};
                float bounds[4];
                float ips[4];
                bool valid[4];
                scorer.EstimateBatch4(nodes, distances, bounds, ips, valid);
                // Keep the first minimum in adjacency order, including ties with the scalar tail.
                for (uint32_t lane = 0; lane < 4; ++lane) {
                    if ((valid[lane] or recover_score(nodes[lane], distances + lane)) and
                        distances[lane] < current_distance) {
                        current_distance = distances[lane];
                        entry_point = neighbors[i + lane];
                        changed = true;
                    }
                }
            }
        }
        for (; i < neighbors.size(); ++i) {
            const auto neighbor = neighbors[i];
            float distance = 0.0F;
            if (score(neighbor, &distance) and distance < current_distance) {
                current_distance = distance;
                entry_point = neighbor;
                changed = true;
            }
        }
    }
    return entry_point;
}

}  // namespace

HGraphRaBitQSearcher::HGraphRaBitQSearcher(const IndexCommonParam& common_param,
                                           MutexArrayPtr neighbors_mutex)
    : allocator_(common_param.allocator_.get()), neighbors_mutex_(std::move(neighbors_mutex)) {
}

float
HGraphRaBitQSearcher::CalibrateEarlyStop(const HGraphRaBitQFusedDataCellPtr& graph,
                                         const InnerSearchParam& param,
                                         VisitedList& visited) const {
    // A tombstone can install a filter even when the request supplied none.
    // Filtered traversal cannot use the ratio, so skip both probes and cache access.
    if (has_traversal_filter(param)) {
        return 0.0F;
    }
    const auto k = static_cast<uint64_t>(param.rerank_topk);
    std::shared_ptr<Calibration> current;
    {
        std::lock_guard<std::mutex> guard(calibration_mutex_);
        for (const auto& item : calibrations_) {
            if (item and item->ef == param.ef and item->k == k and item->graph.lock() == graph) {
                current = item;
                break;
            }
        }
        if (not current) {
            current = std::make_shared<Calibration>();
            current->graph = graph;
            current->k = k;
            current->ef = param.ef;
            calibrations_[next_calibration_] = current;
            next_calibration_ = (next_calibration_ + 1) % calibrations_.size();
        }
    }
    // Do not hold the cache lock across calibration. Concurrent readers of a
    // single key share the result, and eviction cannot invalidate their entry.
    std::call_once(current->once, [&] {
        current->ratio = calibrate_tq4(*graph, param, visited, allocator_, neighbors_mutex_);
    });
    return current->ratio;
}

InnerIdType
HGraphRaBitQSearcher::Route(const GraphInterfacePtr& route_graph,
                            const HGraphRaBitQFusedDataCellPtr& fused_graph,
                            const FlattenInterfacePtr& flatten,
                            const ComputerInterfacePtr& computer,
                            InnerIdType entry_point,
                            bool enable_one_bit_search) const {
    auto* split_codes = dynamic_cast<RaBitQSplitDataCellInterface*>(flatten.get());
    if (route_graph == nullptr or fused_graph == nullptr or split_codes == nullptr or
        computer == nullptr or not fused_graph->CheckIdExists(entry_point)) {
        return entry_point;
    }
    RaBitQFusedTraversalQuery traversal_query;
    if (enable_one_bit_search and split_codes->GetFusedTraversalQuery(computer, &traversal_query)) {
        if (not traversal_query.affine) {
            LegacyOneBitScorer scorer(traversal_query, std::numeric_limits<float>::quiet_NaN());
            return route_direct_fused(
                route_graph, fused_graph, entry_point, allocator_, neighbors_mutex_, scorer);
        }
        const float no_runtime_override = std::numeric_limits<float>::quiet_NaN();
        switch (traversal_query.filter_bits) {
            case 1: {
                AffineScorer<1> scorer(traversal_query, no_runtime_override);
                return route_direct_fused(
                    route_graph, fused_graph, entry_point, allocator_, neighbors_mutex_, scorer);
            }
            case 2: {
                AffineScorer<2> scorer(traversal_query, no_runtime_override);
                return route_direct_fused(
                    route_graph, fused_graph, entry_point, allocator_, neighbors_mutex_, scorer);
            }
            case 3: {
                if (fused_graph->UsesLanePacking()) {
                    AffineScorer<3, LaneFilterIP> scorer(traversal_query, no_runtime_override);
                    return route_direct_fused(route_graph,
                                              fused_graph,
                                              entry_point,
                                              allocator_,
                                              neighbors_mutex_,
                                              scorer);
                }
                AffineScorer<3> scorer(traversal_query, no_runtime_override);
                return route_direct_fused(
                    route_graph, fused_graph, entry_point, allocator_, neighbors_mutex_, scorer);
            }
            case 4: {
                AffineScorer<4> scorer(traversal_query, no_runtime_override);
                if (traversal_query.supplement_bits == 4 and fused_graph->HasExternalSupplement()) {
                    return route_direct_fused<true>(route_graph,
                                                    fused_graph,
                                                    entry_point,
                                                    allocator_,
                                                    neighbors_mutex_,
                                                    scorer);
                }
                return route_direct_fused(
                    route_graph, fused_graph, entry_point, allocator_, neighbors_mutex_, scorer);
            }
            default:
                break;
        }
    }
    CHECK_ARGUMENT(not fused_graph->HasExternalSupplement(),
                   "external supplement routing requires a filter traversal codec");
    const auto score = [&](InnerIdType id, float* distance) {
        const auto node = fused_graph->GetFullCodeView(id);
        *distance = std::numeric_limits<float>::max();
        if (not enable_one_bit_search) {
            return split_codes->ComputeFusedFull(computer,
                                                 node.cluster_id,
                                                 node.one_bit_code,
                                                 node.supplement_code,
                                                 distance,
                                                 nullptr);
        }
        float lower_bound = 0.0F;
        float filter_inner_product = 0.0F;
        if (split_codes->ComputeFusedOneBitWithFilterIP(computer,
                                                        node.cluster_id,
                                                        node.one_bit_code,
                                                        node.supplement_code,
                                                        distance,
                                                        &lower_bound,
                                                        &filter_inner_product,
                                                        nullptr) or
            (IsFiniteRaBitQValue(*distance) and *distance < std::numeric_limits<float>::max())) {
            return true;
        }
        return split_codes->ComputeFusedFull(
            computer, node.cluster_id, node.one_bit_code, node.supplement_code, distance, nullptr);
    };

    float current_distance = 0.0F;
    if (not score(entry_point, &current_distance)) {
        return entry_point;
    }
    Vector<InnerIdType> neighbors(allocator_);
    bool changed = true;
    while (changed) {
        changed = false;
        {
            MaybeSharedLock node_lock(neighbors_mutex_, entry_point);
            route_graph->GetNeighbors(entry_point, neighbors);
        }
        for (const auto neighbor : neighbors) {
            float distance = 0.0F;
            if (score(neighbor, &distance) and distance < current_distance) {
                current_distance = distance;
                entry_point = neighbor;
                changed = true;
            }
        }
    }
    return entry_point;
}

namespace {
template <bool filtered>
DistHeapPtr
search_fused(const HGraphRaBitQFusedDataCellPtr& graph,
             const FlattenInterfacePtr& flatten,
             const VisitedListPtr& visited_list,
             const void* query,
             const InnerSearchParam& search_param,
             QueryContext* ctx,
             RaBitQCandidateVector* lower_bound_candidates,
             bool* search_finalized,
             Allocator* default_allocator,
             const MutexArrayPtr& neighbors_mutex) {
    if (search_finalized != nullptr) {
        *search_finalized = false;
    }
    auto* allocator = select_query_allocator(ctx, default_allocator);
    auto* split_codes = dynamic_cast<RaBitQSplitDataCellInterface*>(flatten.get());
    if (graph == nullptr or split_codes == nullptr or search_param.find_duplicate) {
        return nullptr;
    }
    if (graph->HasExternalSupplement() and
        (not search_param.enable_rabitq_one_bit_search or not search_param.enable_reorder or
         search_param.search_mode != KNN_SEARCH)) {
        // Construction uses the generic full-distance computer.
        return nullptr;
    }
    if (search_param.ef == 0 or not graph->CheckIdExists(search_param.ep)) {
        return std::make_shared<StandardHeap<true, false>>(allocator, -1);
    }
    if (query == nullptr) {
        return nullptr;
    }
    if (lower_bound_candidates != nullptr) {
        lower_bound_candidates->clear();
    }
    const uint64_t rerank_topk = static_cast<uint64_t>(std::max<int64_t>(
        1, search_param.rerank_topk > 0 ? search_param.rerank_topk : search_param.topk));
    const bool range_search = search_param.search_mode == RANGE_SEARCH;
    const uint64_t result_limit =
        range_search ? (search_param.range_search_limit_size > 0
                            ? static_cast<uint64_t>(search_param.range_search_limit_size)
                            : static_cast<uint64_t>(graph->Capacity()))
                     : rerank_topk;
    const bool should_rerank =
        search_param.enable_rabitq_one_bit_search and search_param.enable_reorder;
    const bool deferred_rerank =
        not range_search and HGraphRaBitQSearcher::ShouldDeferRerank(search_param);
    const bool exact_filter_ip_hint = split_codes->FusedFilterBits() >= 2;
    const uint64_t deferred_rerank_count = std::max<uint64_t>(search_param.ef, 2 * rerank_topk);
    auto computer = search_param.rabitq_fused_computer != nullptr
                        ? search_param.rabitq_fused_computer
                        : split_codes->FactoryFusedComputer(query);
    if (computer == nullptr) {
        return nullptr;
    }
    RaBitQFusedTraversalQuery traversal_query;
    const bool has_direct_traversal_query =
        split_codes->GetFusedTraversalQuery(computer, &traversal_query);
    if (has_direct_traversal_query) {
        // The original query may contain FP16/BF16 values. The fused computer
        // owns the decoded and transformed FP32 query used by the scorer.
        const auto* float_query = traversal_query.transformed_query;
        for (uint64_t i = 0; i < traversal_query.dim; ++i) {
            if (not std::isfinite(float_query[i])) {
                return nullptr;
            }
        }
    }
    const float runtime_error_rate =
        ctx == nullptr ? std::numeric_limits<float>::quiet_NaN() : ctx->rabitq_error_rate;
    if (has_direct_traversal_query) {
        Vector<float> projected(allocator);
        if (graph->PcaDim() != 0) {
            // PCA is FP32-only and SetNodeCodes projects original vectors. Match that input
            // space even when the scorer transforms its own copy of the query.
            const auto* original = static_cast<const float*>(query);
            for (uint64_t i = 0; i < traversal_query.dim; ++i) {
                if (not std::isfinite(original[i])) {
                    return nullptr;
                }
            }
            projected.resize(graph->PcaDim());
            graph->Project(original, projected.data());
        }
        const auto run_direct_search = [&](const auto& scorer) {
            const bool external = graph->HasExternalSupplement();
            RaBitQCandidateVector external_candidates(allocator);
            auto result = search_direct_fused<filtered>(
                graph,
                visited_list,
                search_param,
                ctx,
                external ? &external_candidates : lower_bound_candidates,
                allocator,
                neighbors_mutex,
                scorer,
                projected.empty() ? nullptr : projected.data());
            if (search_finalized != nullptr) {
                *search_finalized = graph->HasExternalSupplement() or not deferred_rerank or
                                    lower_bound_candidates != nullptr;
            }
            if (external) {
                QueryContext default_ctx;
                return FlattenReorder(flatten, allocator, graph)
                    .ReorderFused(result,
                                  query,
                                  static_cast<int64_t>(rerank_topk),
                                  ctx != nullptr ? *ctx : default_ctx,
                                  nullptr,
                                  &external_candidates,
                                  search_param.distance_threshold,
                                  search_param.rabitq_rerank_candidates,
                                  computer);
            }
            return result;
        };
        if (not traversal_query.affine) {
            LegacyOneBitScorer scorer(traversal_query, runtime_error_rate);
            return run_direct_search(scorer);
        }
        switch (traversal_query.filter_bits) {
            case 1: {
                AffineScorer<1> scorer(traversal_query, runtime_error_rate);
                return run_direct_search(scorer);
            }
            case 2: {
                AffineScorer<2> scorer(traversal_query, runtime_error_rate);
                return run_direct_search(scorer);
            }
            case 3: {
                if (graph->UsesLanePacking()) {
                    AffineScorer<3, LaneFilterIP> scorer(traversal_query, runtime_error_rate);
                    return run_direct_search(scorer);
                }
                AffineScorer<3> scorer(traversal_query, runtime_error_rate);
                return run_direct_search(scorer);
            }
            case 4: {
                AffineScorer<4> scorer(traversal_query, runtime_error_rate);
                return run_direct_search(scorer);
            }
            default:
                break;
        }
    }
    CHECK_ARGUMENT(not graph->HasExternalSupplement(),
                   "external supplement requires fused traversal codec");
    auto result = std::make_shared<StandardHeap<true, false>>(allocator, -1);
    SearchBuffer<filtered> candidate_set(search_param.ef, allocator);
    uint32_t rabitq_filter_count = 0;
    uint32_t rabitq_full_count = 0;
    uint32_t rabitq_filter_fallback_full_count = 0;
    uint32_t rabitq_hint_full_count = 0;
    uint32_t rabitq_reorder_fallback_full_count = 0;
    QueryContext rate_context;
    QueryContext* rate_context_ptr = nullptr;
    if (ctx != nullptr) {
        rate_context.rabitq_error_rate = ctx->rabitq_error_rate;
        rate_context_ptr = &rate_context;
    }
    FusedSearchFilter<filtered> filter(search_param, allocator);

    auto score_node = [&](InnerIdType id,
                          float* distance,
                          float* lower_bound,
                          float* filter_inner_product) {
        const auto node = graph->GetFullCodeView(id);
        *distance = std::numeric_limits<float>::max();
        *lower_bound = std::numeric_limits<float>::max();
        *filter_inner_product = std::numeric_limits<float>::quiet_NaN();
        if (search_param.enable_rabitq_one_bit_search) {
            ++rabitq_filter_count;
            if (has_direct_traversal_query and node.cluster_id < traversal_query.cluster_count) {
                const uint64_t packed_ip = RaBitQSQ4UBinaryIPWithBaseSum(
                    traversal_query.query_planes, node.one_bit_code, traversal_query.dim);
                const auto raw_ip = static_cast<uint32_t>(packed_ip);
                const auto base_sum = static_cast<uint32_t>(packed_ip >> 32U);
                *filter_inner_product = traversal_query.query_delta * static_cast<float>(raw_ip) +
                                        traversal_query.query_vl * static_cast<float>(base_sum);

                const auto* metadata = node.one_bit_code + traversal_query.one_bit_metadata_offset;
                const auto filter_metadata = read_filter_metadata(metadata);
                *distance = filter_metadata.add + traversal_query.cluster_g_add[node.cluster_id] +
                            filter_metadata.rescale *
                                (*filter_inner_product - 0.5F * traversal_query.query_sum);
                const float effective_error_rate =
                    IsFiniteRaBitQValue(runtime_error_rate) and runtime_error_rate > 0.0F
                        ? runtime_error_rate
                        : traversal_query.default_rabitq_error_rate;
                const float error_rate_scale =
                    effective_error_rate / RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE;
                *lower_bound = *distance - error_rate_scale * filter_metadata.error *
                                               traversal_query.cluster_g_error[node.cluster_id];
                if (IsFiniteRaBitQValue(*distance) and
                    (not should_rerank or IsFiniteRaBitQValue(*lower_bound))) {
                    if (not should_rerank) {
                        *lower_bound = *distance;
                    }
                    return true;
                }
            }
            if (split_codes->ComputeFusedOneBitWithFilterIP(computer,
                                                            node.cluster_id,
                                                            node.one_bit_code,
                                                            node.supplement_code,
                                                            distance,
                                                            lower_bound,
                                                            filter_inner_product,
                                                            rate_context_ptr)) {
                return true;
            }
            if (not should_rerank and IsFiniteRaBitQValue(*distance) and
                *distance < std::numeric_limits<float>::max()) {
                *lower_bound = *distance;
                return true;
            }
            ++rabitq_filter_fallback_full_count;
            ++rabitq_full_count;
            *filter_inner_product = std::numeric_limits<float>::quiet_NaN();
            const bool computed = split_codes->ComputeFusedFull(computer,
                                                                node.cluster_id,
                                                                node.one_bit_code,
                                                                node.supplement_code,
                                                                distance,
                                                                nullptr);
            *lower_bound = *distance;
            return computed;
        }
        ++rabitq_full_count;
        *lower_bound = 0.0F;
        *filter_inner_product = std::numeric_limits<float>::quiet_NaN();
        const bool computed = split_codes->ComputeFusedFull(
            computer, node.cluster_id, node.one_bit_code, node.supplement_code, distance, nullptr);
        *lower_bound = *distance;
        return computed;
    };

    const auto refine_node = [&](InnerIdType id, float, float* distance) {
        const auto node = graph->GetFullCodeView(id);
        ++rabitq_full_count;
        ++rabitq_reorder_fallback_full_count;
        return split_codes->ComputeFusedFull(
            computer, node.cluster_id, node.one_bit_code, node.supplement_code, distance, nullptr);
    };

    const auto refine_node_with_hint = [&](InnerIdType id,
                                           float filter_inner_product,
                                           float* distance) {
        const auto node = graph->GetFullCodeView(id);
        ++rabitq_full_count;
        if (exact_filter_ip_hint and IsFiniteRaBitQValue(filter_inner_product) and
            split_codes->ComputeFusedFullWithFilterIP(computer,
                                                      node.cluster_id,
                                                      node.one_bit_code,
                                                      node.supplement_code,
                                                      filter_inner_product,
                                                      distance,
                                                      nullptr)) {
            ++rabitq_hint_full_count;
            return true;
        }
        ++rabitq_reorder_fallback_full_count;
        return split_codes->ComputeFusedFull(
            computer, node.cluster_id, node.one_bit_code, node.supplement_code, distance, nullptr);
    };
    const auto result_eligible = [&](float distance) {
        return not range_search or distance <= search_param.radius;
    };
    const auto push_duplicates = [&](InnerIdType id, bool representative_allowed) {
        if (not search_param.consider_duplicate) {
            return;
        }
        const auto group_id = graph->GetGroupId(id);
        auto duplicate_ids = graph->GetDuplicateIds(group_id);
        duplicate_ids.push_back(group_id);
        float best_alias_distance = std::numeric_limits<float>::infinity();
        for (const auto duplicate : duplicate_ids) {
            if (duplicate == id or not filter.IsAllowed(duplicate)) {
                continue;
            }
            const auto node = graph->GetFullCodeView(duplicate);
            float duplicate_distance = 0.0F;
            ++rabitq_full_count;
            if (split_codes->ComputeFusedFull(computer,
                                              node.cluster_id,
                                              node.one_bit_code,
                                              node.supplement_code,
                                              &duplicate_distance,
                                              nullptr) and
                result_eligible(duplicate_distance)) {
                if constexpr (filtered) {
                    best_alias_distance = std::min(best_alias_distance, duplicate_distance);
                }
                result->Push(duplicate_distance, duplicate);
            }
        }
        if constexpr (filtered) {
            // Each graph representative contributes at most one entry to the traversal boundary.
            if (not representative_allowed and std::isfinite(best_alias_distance)) {
                candidate_set.RecordAccepted(id, best_alias_distance);
            }
        }
    };

    float entry_distance = 0.0F;
    float entry_lower_bound = 0.0F;
    float entry_filter_ip = 0.0F;
    if (not score_node(search_param.ep, &entry_distance, &entry_lower_bound, &entry_filter_ip)) {
        return result;
    }
    const bool entry_allowed = filter.IsAllowed(search_param.ep);
    if (should_rerank and entry_allowed and not deferred_rerank) {
        const bool refined =
            exact_filter_ip_hint
                ? refine_node_with_hint(search_param.ep, entry_filter_ip, &entry_distance)
                : refine_node(search_param.ep, entry_filter_ip, &entry_distance);
        if (not refined) {
            return result;
        }
    }
    candidate_set.Insert(search_param.ep,
                         should_rerank and not entry_allowed ? entry_lower_bound : entry_distance,
                         entry_allowed);
    visited_list->Set(search_param.ep);
    if (entry_allowed and result_eligible(entry_distance)) {
        result->Push(entry_distance, search_param.ep);
    }
    push_duplicates(search_param.ep, entry_allowed);

    uint32_t hops = 0;
    uint32_t distance_computations = 1;
    auto* reasoning = ctx == nullptr ? nullptr : ctx->reasoning_ctx;
    const uint32_t prefetch_lookahead = [split_codes]() {
        switch (split_codes->FusedFilterBits()) {
            case 1:
                return 8U;
            case 2:
                return 5U;
            case 3:
                return 4U;
            default:
                return 3U;
        }
    }();
    const auto prefetch_codes_l1 = [&graph](InnerIdType id) { graph->PrefetchFusedFilter(id); };
    const auto prefetch_graph_l2 = [&graph](InnerIdType id) { graph->PrefetchNodeHeader(id); };
    Vector<InnerIdType> csr_neighbors(allocator);

    while (candidate_set.HasNext() or filter.HasDeferred()) {
        const bool recovering = filtered and not candidate_set.HasNext();
        if (not recovering) {
            ++hops;
        }
        if (not recovering and hops >= search_param.hops_limit) {
            if (reasoning != nullptr) {
                reasoning->SetTermination(ReasoningTermination::kHopsLimitReached);  // [reasoning]
            }
            break;
        }
        if (search_param.time_cost != nullptr and search_param.time_cost->CheckOvertime()) {
            if (ctx != nullptr and ctx->stats != nullptr) {
                ctx->stats->is_timeout.store(true, std::memory_order_relaxed);
            }
            if (reasoning != nullptr) {
                reasoning->SetTermination(ReasoningTermination::kTimeout);  // [reasoning]
            }
            break;
        }
        if (reasoning != nullptr and not recovering) {
            reasoning->AddSearchHop();  // [reasoning]
        }

        const auto current_id = [&]() {
            if constexpr (filtered) {
                if (recovering) {
                    return filter.PopDeferred();
                }
            }
            return candidate_set.Pop();
        }();
        MaybeSharedLock node_lock(neighbors_mutex, current_id);
        const auto node = graph->GetNodeView(current_id, &csr_neighbors);
        const auto neighbor_count = recovering ? 1U : node.neighbor_count;
        const auto* neighbors = recovering ? &current_id : node.neighbors;
        const auto initial_prefetch = std::min(prefetch_lookahead, neighbor_count);
        for (uint32_t i = 0; i < initial_prefetch; ++i) {
            InnerIdType neighbor = 0;
            if (graph->ResolveNeighbor(neighbors[i], neighbor)) {
                prefetch_codes_l1(neighbor);
            }
        }

        uint32_t selected_neighbors = 0;
        for (uint32_t i = 0; i < neighbor_count; ++i) {
            if (i + prefetch_lookahead < neighbor_count) {
                InnerIdType lookahead_neighbor = 0;
                if (graph->ResolveNeighbor(neighbors[i + prefetch_lookahead], lookahead_neighbor)) {
                    prefetch_codes_l1(lookahead_neighbor);
                }
            }
            InnerIdType neighbor = 0;
            if (not graph->ResolveNeighbor(neighbors[i], neighbor)) {
                continue;
            }
            if (not recovering and visited_list->TestAndSet(neighbor)) {
                continue;
            }
            const bool allowed = not recovering and filter.IsAllowed(neighbor);
            if constexpr (filtered) {
                if (not recovering and selected_neighbors > 0 and filter.ShouldSkip() and
                    not allowed) {
                    filter.Defer(neighbor);
                    continue;
                }
                ++selected_neighbors;
            }

            float distance = 0.0F;
            float lower_bound = 0.0F;
            float filter_ip = 0.0F;
            if (not score_node(neighbor, &distance, &lower_bound, &filter_ip)) {
                continue;
            }
            ++distance_computations;
            if (reasoning != nullptr) {
                reasoning->RecordVisit(neighbor, distance, hops);  // [reasoning]
            }

            if (deferred_rerank) {
                const float traversal_distance =
                    should_rerank and not allowed ? lower_bound : distance;
                if (not candidate_set.IsFull(traversal_distance)) {
                    candidate_set.Insert(neighbor, traversal_distance, allowed);
                }
                if (allowed) {
                    result->Push(distance, neighbor);
                    while (result->Size() > deferred_rerank_count) {
                        result->Pop();
                    }
                } else if (reasoning != nullptr) {
                    reasoning->RecordFilterReject(neighbor);  // [reasoning]
                }
                if (candidate_set.HasNext()) {
                    prefetch_graph_l2(candidate_set.NextId());
                }
                continue;
            }
            const auto result_bound = result->Size() < rerank_topk
                                          ? std::numeric_limits<float>::max()
                                          : result->Top().first;
            const bool promising =
                result->Size() < rerank_topk or
                (should_rerank ? lower_bound < result_bound : distance < result_bound);
            if (promising and allowed and should_rerank) {
                graph->PrefetchFusedSupplement(neighbor);
                const bool refined = exact_filter_ip_hint
                                         ? refine_node_with_hint(neighbor, filter_ip, &distance)
                                         : refine_node(neighbor, filter_ip, &distance);
                if (not refined) {
                    continue;
                }
            }

            // External traversal compares hot estimates for both accepted nodes and bridges.
            // Inline refinement compares a rejected bridge's bound with the accepted boundary.
            const float traversal_distance = should_rerank and not allowed ? lower_bound : distance;
            if (not candidate_set.IsFull(traversal_distance)) {
                candidate_set.Insert(neighbor, traversal_distance, allowed);
            }
            if (promising and allowed and result_eligible(distance)) {
                result->Push(distance, neighbor);
                while (result->Size() > rerank_topk) {
                    result->Pop();
                }
            } else if (not allowed and reasoning != nullptr) {
                reasoning->RecordFilterReject(neighbor);  // [reasoning]
            }
            if (promising) {
                push_duplicates(neighbor, allowed);
            }
            if (candidate_set.HasNext()) {
                prefetch_graph_l2(candidate_set.NextId());
            }
        }
    }

    if (deferred_rerank) {
        auto refined = std::make_shared<StandardHeap<true, false>>(allocator, -1);
        while (not result->Empty()) {
            const auto candidate = result->Top();
            result->Pop();
            float full_distance = candidate.first;
            float lower_bound = 0.0F;
            float filter_inner_product = 0.0F;
            const bool scored =
                score_node(candidate.second, &full_distance, &lower_bound, &filter_inner_product);
            bool refined_ok = false;
            if (scored) {
                refined_ok =
                    exact_filter_ip_hint
                        ? refine_node_with_hint(
                              candidate.second, filter_inner_product, &full_distance)
                        : refine_node(candidate.second, filter_inner_product, &full_distance);
            }
            if (refined_ok) {
                refined->Push(full_distance, candidate.second);
                while (refined->Size() > rerank_topk) {
                    refined->Pop();
                }
            }
        }
        result = std::move(refined);
    }
    while (result->Size() > result_limit) {
        result->Pop();
    }
    if (ctx != nullptr and ctx->stats != nullptr) {
        ctx->stats->dist_cmp.fetch_add(distance_computations, std::memory_order_relaxed);
        ctx->stats->hops.fetch_add(hops, std::memory_order_relaxed);
        ctx->stats->rabitq_filter_count.fetch_add(rabitq_filter_count, std::memory_order_relaxed);
        ctx->stats->rabitq_full_count.fetch_add(rabitq_full_count, std::memory_order_relaxed);
        ctx->stats->rabitq_filter_fallback_full_count.fetch_add(rabitq_filter_fallback_full_count,
                                                                std::memory_order_relaxed);
        ctx->stats->rabitq_reorder_hint_full_count.fetch_add(rabitq_hint_full_count,
                                                             std::memory_order_relaxed);
        ctx->stats->rabitq_reorder_fallback_full_count.fetch_add(rabitq_reorder_fallback_full_count,
                                                                 std::memory_order_relaxed);
    }
    return result;
}

}  // namespace

DistHeapPtr
HGraphRaBitQSearcher::Search(const HGraphRaBitQFusedDataCellPtr& graph,
                             const FlattenInterfacePtr& flatten,
                             const VisitedListPtr& visited_list,
                             const void* query,
                             const InnerSearchParam& search_param,
                             QueryContext* ctx,
                             RaBitQCandidateVector* lower_bound_candidates,
                             bool* search_finalized) const {
    if (has_traversal_filter(search_param)) {
        return search_fused<true>(graph,
                                  flatten,
                                  visited_list,
                                  query,
                                  search_param,
                                  ctx,
                                  lower_bound_candidates,
                                  search_finalized,
                                  allocator_,
                                  neighbors_mutex_);
    }
    return search_fused<false>(graph,
                               flatten,
                               visited_list,
                               query,
                               search_param,
                               ctx,
                               lower_bound_candidates,
                               search_finalized,
                               allocator_,
                               neighbors_mutex_);
}

}  // namespace vsag
