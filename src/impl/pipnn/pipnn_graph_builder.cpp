// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "pipnn_graph_builder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "common.h"
#include "datacell/flatten_interface.h"
#include "datacell/flatten_optimized_build_interface.h"
#include "datacell/flatten_pairwise_distance_interface.h"
#include "datacell/graph_interface.h"
#include "half_vector.h"
#include "hash_types.h"
#include "impl/blas/blas_function.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "pipnn_adaptive_pruning.h"
#include "pipnn_build_cache.h"
#include "pipnn_cng_pruning.h"
#include "pipnn_incremental.h"
#include "simd/basic_func.h"
#include "simd/bf16_simd.h"
#include "simd/fp32_simd.h"
#include "simd/pipnn_filter.h"
#include "simd/pipnn_ip_tile.h"
#include "simd/pipnn_sq8_simd.h"
#include "utils/cpu_relax.h"
#include "utils/float_utils.h"

namespace vsag {
namespace {

constexpr uint64_t MAX_HASH_PLANES = 15;
using pipnn_filter::COINCIDENT_HASH_FLAG;
constexpr uint64_t MAX_PARTITION_ITERATIONS = 30;
constexpr uint64_t LEADER_CAP = 1000;
constexpr uint64_t PARTITION_STRIPE_SIZE = 256;
constexpr uint64_t PARTITION_ASSIGNMENT_CHUNK_STRIPES = 16;
constexpr uint64_t PARTITION_SEED = 1000;
constexpr uint64_t MIN_PARALLEL_PARTITION_POINTS = 4096;
constexpr uint64_t SMALL_TOP_K_LIMIT = 16;
constexpr uint64_t LEAF_DOT_STRIP = 64;
constexpr uint64_t MIN_UNDERSIZED_LEAF_NEIGHBOR_COUNT = 4;
constexpr uint64_t CONCERNING_PARTITION_LEVEL = 2;
constexpr double MIN_PARTITION_SHRINK_RATIO = 0.8;
constexpr uint64_t SKETCH_STRIDE = 16;
constexpr uint64_t MAX_SQ8_LOCAL_DIMENSIONS = 65535;

void
require_argument(bool condition, const std::string& message) {
    if (not condition) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, message);
    }
}

uint64_t
checked_product(uint64_t lhs, uint64_t rhs, const char* name) {
    if (lhs != 0 and rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                            std::string("PiPNN ") + name + " size overflows");
    }
    return lhs * rhs;
}

uint64_t
checked_sum(uint64_t lhs, uint64_t rhs, const char* name) {
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                            std::string("PiPNN ") + name + " size overflows");
    }
    return lhs + rhs;
}

template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    ~AlignedBuffer() {
        Reset();
    }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer&
    operator=(const AlignedBuffer&) = delete;

    void
    Allocate(uint64_t count, Allocator* allocator, const char* name) {
        Reset();
        if (count == 0) {
            return;
        }
        const uint64_t payload_bytes = checked_product(count, sizeof(T), name);
        const uint64_t total_bytes = checked_sum(payload_bytes, 64ULL, name);
        raw_ = allocator->Allocate(total_bytes);
        if (raw_ == nullptr) {
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                std::string("PiPNN failed to allocate ") + name);
        }
        allocator_ = allocator;
        void* aligned_ptr = raw_;
        auto space = static_cast<size_t>(total_bytes);
        if (std::align(64, static_cast<size_t>(payload_bytes), aligned_ptr, space) == nullptr) {
            Reset();
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                std::string("PiPNN failed to align ") + name);
        }
        data_ = static_cast<T*>(aligned_ptr);
        count_ = count;
    }

    void
    Reset() {
        if (raw_ != nullptr and allocator_ != nullptr) {
            allocator_->Deallocate(raw_);
        }
        raw_ = nullptr;
        data_ = nullptr;
        allocator_ = nullptr;
        count_ = 0;
    }

    [[nodiscard]] T*
    Data() const {
        return data_;
    }

    [[nodiscard]] uint64_t
    Size() const {
        return count_;
    }

private:
    void* raw_{nullptr};
    T* data_{nullptr};
    Allocator* allocator_{nullptr};
    uint64_t count_{0};
};

// Compact 1-byte-per-vertex spinlock array. Keeping locks dense (1 MB for 1M vertices vs 64 MB
// if cache-line padded) keeps the lock table L2/L3-resident across large builds, while workers
// process scattered vertex IDs across leaves and batch updates per vertex to limit contention.
class SpinlockArray {
public:
    SpinlockArray() = default;
    ~SpinlockArray() {
        Reset();
    }

    SpinlockArray(const SpinlockArray&) = delete;
    SpinlockArray&
    operator=(const SpinlockArray&) = delete;

    void
    Init(uint64_t count, Allocator* allocator) {
        Reset();
        if (count == 0) {
            return;
        }
        static_assert(sizeof(std::atomic<uint8_t>) == 1 and alignof(std::atomic<uint8_t>) == 1);
        raw_ = allocator->Allocate(count);
        if (raw_ == nullptr) {
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "PiPNN failed to allocate spinlocks");
        }
        allocator_ = allocator;
        auto* bytes = static_cast<uint8_t*>(raw_);
        for (uint64_t i = 0; i < count; ++i) {
            new (bytes + i) std::atomic<uint8_t>(0);
        }
        locks_ = std::launder(reinterpret_cast<std::atomic<uint8_t>*>(bytes));
        count_ = count;
    }

    void
    Reset() {
        if (locks_ != nullptr) {
            for (uint64_t i = 0; i < count_; ++i) {
                locks_[i].~atomic();
            }
        }
        if (raw_ != nullptr and allocator_ != nullptr) {
            allocator_->Deallocate(raw_);
        }
        raw_ = nullptr;
        locks_ = nullptr;
        allocator_ = nullptr;
        count_ = 0;
    }

    [[nodiscard]] bool
    Active() const {
        return locks_ != nullptr;
    }

    [[nodiscard]] const void*
    Ptr(uint32_t idx) const {
        return locks_ + idx;
    }

    void
    Lock(uint32_t idx) const {
        auto& flag = locks_[idx];
        while (flag.exchange(1, std::memory_order_acquire) != 0) {
            while (flag.load(std::memory_order_relaxed) != 0) {
                CpuRelax();
            }
        }
    }

    void
    Unlock(uint32_t idx) const {
        locks_[idx].store(0, std::memory_order_release);
    }

private:
    void* raw_{nullptr};
    std::atomic<uint8_t>* locks_{nullptr};
    Allocator* allocator_{nullptr};
    uint64_t count_{0};
};

class SpinLockGuard {
public:
    SpinLockGuard(const SpinlockArray& locks, uint32_t idx) : locks_(locks), idx_(idx) {
        if (locks_.Active()) {
            locks_.Lock(idx_);
        }
    }

    ~SpinLockGuard() {
        if (locks_.Active()) {
            locks_.Unlock(idx_);
        }
    }

private:
    const SpinlockArray& locks_;
    uint32_t idx_;
};

class UninitializedFloatBuffer {
public:
    UninitializedFloatBuffer(uint64_t value_count, Allocator* allocator, const char* name)
        : allocator_(allocator) {
        const uint64_t bytes = checked_product(value_count, sizeof(float), name);
        data_ = static_cast<float*>(allocator_->Allocate(bytes));
        if (data_ == nullptr) {
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                std::string("PiPNN failed to allocate ") + name);
        }
    }

    ~UninitializedFloatBuffer() {
        allocator_->Deallocate(data_);
    }

    UninitializedFloatBuffer(const UninitializedFloatBuffer&) = delete;
    UninitializedFloatBuffer&
    operator=(const UninitializedFloatBuffer&) = delete;

    [[nodiscard]] float*
    Data() const {
        return data_;
    }

private:
    Allocator* allocator_;
    float* data_{nullptr};
};

uint64_t
mix_seed(uint64_t seed, uint64_t salt) {
    return seed * 6364136223846793005ULL + salt;
}

float
sanitize_distance(float distance) {
    if (not std::isfinite(distance)) {
        return std::numeric_limits<float>::infinity();
    }
    return distance == 0.0F ? 0.0F : distance;
}

uint16_t
distance_order_key(float distance) {
    return pipnn_simd::float_to_order_key(distance);
}

float
distance_from_order_key(uint16_t key) {
    const uint16_t bits =
        (key & 0x8000U) != 0 ? static_cast<uint16_t>(key ^ 0x8000U) : static_cast<uint16_t>(~key);
    return generic::BF16ToFloat(bits);
}

uint64_t
mix64(uint64_t value) {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return value;
}

uint64_t
fingerprint_fp32_row(const float* data, uint64_t dimensions) {
    const auto* bytes = reinterpret_cast<const char*>(data);
    uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ (dimensions * 0xbf58476d1ce4e5b9ULL);
    uint64_t h1 = 0xbf58476d1ce4e5b9ULL;
    uint64_t h2 = 0x94d049bb133111ebULL;
    uint64_t h3 = 0xd6e8feb86659fd93ULL;
    uint64_t offset = 0;
    const uint64_t total_bytes = dimensions * sizeof(float);
    while (offset + 32 <= total_bytes) {
        uint64_t w0 = 0;
        uint64_t w1 = 0;
        uint64_t w2 = 0;
        uint64_t w3 = 0;
        std::memcpy(&w0, bytes + offset, sizeof(w0));
        std::memcpy(&w1, bytes + offset + 8, sizeof(w1));
        std::memcpy(&w2, bytes + offset + 16, sizeof(w2));
        std::memcpy(&w3, bytes + offset + 24, sizeof(w3));
        h0 = (h0 ^ w0) * 0x9e3779b97f4a7c15ULL;
        h1 = (h1 ^ w1) * 0xbf58476d1ce4e5b9ULL;
        h2 = (h2 ^ w2) * 0x94d049bb133111ebULL;
        h3 = (h3 ^ w3) * 0xd6e8feb86659fd93ULL;
        offset += 32;
    }
    while (offset + 8 <= total_bytes) {
        uint64_t word = 0;
        std::memcpy(&word, bytes + offset, sizeof(word));
        h0 = (h0 ^ word) * 0x9e3779b97f4a7c15ULL;
        offset += 8;
    }
    if (offset + 4 <= total_bytes) {
        uint32_t tail = 0;
        std::memcpy(&tail, bytes + offset, sizeof(tail));
        h1 = (h1 ^ static_cast<uint64_t>(tail)) * 0xbf58476d1ce4e5b9ULL;
    }
    return mix64(h0 ^ std::rotl(h1, 13) ^ std::rotl(h2, 29) ^ std::rotl(h3, 47));
}

uint64_t
fingerprint_u16_row(const uint16_t* data, uint64_t dimensions) {
    const auto* bytes = reinterpret_cast<const char*>(data);
    uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ (dimensions * 0xd6e8feb86659fd93ULL);
    uint64_t h1 = 0xbf58476d1ce4e5b9ULL;
    uint64_t h2 = 0x94d049bb133111ebULL;
    uint64_t h3 = 0xd6e8feb86659fd93ULL;
    uint64_t offset = 0;
    const uint64_t total_bytes = dimensions * sizeof(uint16_t);
    while (offset + 32 <= total_bytes) {
        uint64_t w0 = 0;
        uint64_t w1 = 0;
        uint64_t w2 = 0;
        uint64_t w3 = 0;
        std::memcpy(&w0, bytes + offset, sizeof(w0));
        std::memcpy(&w1, bytes + offset + 8, sizeof(w1));
        std::memcpy(&w2, bytes + offset + 16, sizeof(w2));
        std::memcpy(&w3, bytes + offset + 24, sizeof(w3));
        h0 = (h0 ^ w0) * 0x9e3779b97f4a7c15ULL;
        h1 = (h1 ^ w1) * 0xbf58476d1ce4e5b9ULL;
        h2 = (h2 ^ w2) * 0x94d049bb133111ebULL;
        h3 = (h3 ^ w3) * 0xd6e8feb86659fd93ULL;
        offset += 32;
    }
    while (offset + 8 <= total_bytes) {
        uint64_t word = 0;
        std::memcpy(&word, bytes + offset, sizeof(word));
        h0 = (h0 ^ word) * 0x9e3779b97f4a7c15ULL;
        offset += 8;
    }
    if (offset < total_bytes) {
        uint64_t tail = 0;
        std::memcpy(&tail, bytes + offset, total_bytes - offset);
        h1 = (h1 ^ tail) * 0xbf58476d1ce4e5b9ULL;
    }
    return mix64(h0 ^ std::rotl(h1, 13) ^ std::rotl(h2, 29) ^ std::rotl(h3, 47));
}

constexpr uint16_t MAX_LEAF_REUSE_AGE = 8;
constexpr uint64_t MIN_LEAF_SURVIVAL_PERCENT = 70;
constexpr uint64_t MIN_ROUTE_LEADER_SURVIVAL_PERCENT = 70;

uint64_t
hash_source_id(std::string_view text) {
    uint64_t hash =
        0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(text.size()) * 0xbf58476d1ce4e5b9ULL);
    uint64_t offset = 0;
    while (offset + 8 <= text.size()) {
        uint64_t word = 0;
        std::memcpy(&word, text.data() + offset, sizeof(word));
        hash = mix64(hash ^ word);
        offset += 8;
    }
    if (offset < text.size()) {
        uint64_t tail = 0;
        std::memcpy(&tail, text.data() + offset, text.size() - offset);
        hash = mix64(hash ^ tail);
    }
    return hash;
}

uint64_t
id_gap(InnerIdType first, InnerIdType second) {
    const uint64_t left = first;
    const uint64_t right = second;
    return left >= right ? left - right : right - left;
}

template <typename Element>
void
group_duplicate_rows(const Vector<InnerIdType>& ids,
                     const Vector<uint32_t>& order,
                     const Vector<const Element*>& rows,
                     uint64_t dimensions,
                     Allocator* allocator,
                     Vector<InnerIdType>& representative_ids,
                     Vector<const Element*>& representative_rows,
                     Vector<std::pair<InnerIdType, InnerIdType>>& duplicates) {
    const uint64_t row_bytes = checked_product(dimensions, sizeof(Element), "row");
    require_argument(row_bytes <= std::numeric_limits<std::size_t>::max(),
                     "PiPNN row size exceeds the platform limit");
    UnorderedMap<std::string_view, InnerIdType> representatives(allocator);
    representatives.reserve(rows.size());

    representative_ids.reserve(ids.size());
    representative_rows.reserve(rows.size());
    for (uint64_t local_id = 0; local_id < ids.size(); ++local_id) {
        const auto input = order.empty() ? local_id : order[local_id];
        const auto key = std::string_view(reinterpret_cast<const char*>(rows[input]),
                                          static_cast<std::size_t>(row_bytes));
        const auto [it, inserted] = representatives.emplace(key, ids[input]);
        if (inserted) {
            representative_ids.emplace_back(ids[input]);
            representative_rows.emplace_back(rows[input]);
        } else {
            duplicates.emplace_back(it.value(), ids[input]);
        }
    }
}

struct ReservoirEntry {
    // A slot is fully assigned before ReservoirState::size makes it readable.
    // NOLINTNEXTLINE(modernize-use-equals-default)
    ReservoirEntry() noexcept {
    }

    ReservoirEntry(InnerIdType input_neighbor, uint16_t input_hash, uint16_t input_distance)
        : neighbor(input_neighbor), hash(input_hash), distance(input_distance) {
    }

    InnerIdType neighbor;
    uint16_t hash;
    uint16_t distance;
};

static_assert(sizeof(ReservoirEntry) == 8);

struct ReservoirState {
    uint16_t size{0};
    uint16_t farthest{0};
    uint16_t farthest_dist{0};
};

struct AddCandidate {
    uint32_t source;
    ReservoirEntry entry;
};
static_assert(sizeof(AddCandidate) == 12);

struct WorkItem {
    WorkItem(Vector<uint32_t>&& input_points,
             uint64_t input_level,
             uint64_t input_seed,
             PiPNNRoute* trace = nullptr)
        : route(trace), points(std::move(input_points)), level(input_level), seed(input_seed) {
    }

    WorkItem(WorkItem&&) = default;

    WorkItem&
    operator=(WorkItem&& other) noexcept(false) = default;

    PiPNNRoute* route;
    Vector<uint32_t> points;
    uint64_t level{0};
    uint64_t seed{0};
};

struct Leaf : Vector<uint32_t> {
    using Vector<uint32_t>::Vector;
    std::vector<PiPNNRoute*> terminals;
};
using Leaves = Vector<Leaf>;
using LeafAdditions = std::map<uint32_t, Leaf>;

enum class AssignmentMode { SERIAL, BUILD_CHUNKS, SPLIT_STRIPES, ROUTE_ROOT };

struct SplitResult {
    explicit SplitResult(Allocator* allocator) : pending(allocator), finished(allocator) {
    }

    Vector<WorkItem> pending;
    Leaves finished;
};

struct LeafSplit {
    uint64_t parent;
    PiPNNRoute replacement;
    Leaves children;
    uint64_t end_child{0};
};

struct EdgeUpdateScratch {
    explicit EdgeUpdateScratch(Allocator* allocator)
        : incoming(allocator), incumbents(allocator), neighbors(allocator) {
    }

    Vector<ReservoirEntry> incoming;
    Vector<ReservoirEntry> incumbents;
    Vector<InnerIdType> neighbors;
};

struct CertifiedEdge {
    uint32_t target{0};
    uint32_t old_target{0};
    uint16_t distance{0};
    uint64_t new_gap{0};
    InnerIdType new_id{0};
    uint64_t old_gap{0};
    InnerIdType old_id{0};
};

struct LeafEdgeBatchScratch {
    std::vector<uint64_t> offsets;
    std::vector<uint32_t> targets;
    std::vector<uint16_t> dist_keys;
    std::vector<uint16_t> hashes;
    std::vector<float> fp32_matrix;
    std::vector<float> fp32_dists;
};

struct PruneScratch {
    explicit PruneScratch(Allocator* allocator)
        : ordered_keys(allocator),
          ordered(allocator),
          ordered_ids(allocator),
          ordered_dists(allocator),
          selected(allocator),
          neighbors(allocator),
          certified_edges(allocator),
          selected_flags(allocator) {
    }

    Vector<std::pair<uint16_t, uint32_t>> ordered_keys;
    Vector<std::pair<float, uint32_t>> ordered;
    Vector<uint32_t> ordered_ids;
    Vector<float> ordered_dists;
    Vector<uint32_t> selected;
    Vector<InnerIdType> neighbors;
    Vector<CertifiedEdge> certified_edges;
    Vector<uint8_t> selected_flags;
};

class PagedReservoirArena {
public:
    static constexpr uint64_t PAGE_ROWS = 2048;
    static constexpr uint32_t UNALLOCATED_SLOT = std::numeric_limits<uint32_t>::max();

    explicit PagedReservoirArena(Allocator* allocator) : allocator_(allocator) {
    }

    ~PagedReservoirArena() {
        Reset();
    }

    PagedReservoirArena(const PagedReservoirArena&) = delete;
    PagedReservoirArena&
    operator=(const PagedReservoirArena&) = delete;

    void
    Init(uint64_t total_rows, uint64_t row_bytes) {
        Reset();
        total_rows_ = total_rows;
        row_bytes_ = row_bytes;
        if (total_rows_ == 0 or row_bytes_ == 0) {
            return;
        }
        num_pages_ = (total_rows_ + PAGE_ROWS - 1) / PAGE_ROWS;
        const uint64_t table_bytes =
            checked_product(num_pages_, sizeof(std::atomic<uint8_t*>), "reservoir page table");
        pages_ = static_cast<std::atomic<uint8_t*>*>(allocator_->Allocate(table_bytes));
        if (pages_ == nullptr) {
            total_rows_ = 0;
            row_bytes_ = 0;
            num_pages_ = 0;
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                "PiPNN failed to allocate reservoir page table");
        }
        const uint64_t raw_table_bytes =
            checked_product(num_pages_, sizeof(void*), "reservoir raw page table");
        raw_pages_ = static_cast<void**>(allocator_->Allocate(raw_table_bytes));
        if (raw_pages_ == nullptr) {
            allocator_->Deallocate(pages_);
            pages_ = nullptr;
            total_rows_ = 0;
            row_bytes_ = 0;
            num_pages_ = 0;
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                "PiPNN failed to allocate reservoir raw page table");
        }
        for (uint64_t page = 0; page < num_pages_; ++page) {
            new (&pages_[page]) std::atomic<uint8_t*>(nullptr);
            raw_pages_[page] = nullptr;
        }
        const uint64_t slots_bytes =
            checked_product(total_rows_, sizeof(std::atomic<uint32_t>), "reservoir row slots");
        row_slots_ = static_cast<std::atomic<uint32_t>*>(allocator_->Allocate(slots_bytes));
        if (row_slots_ == nullptr) {
            Reset();
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                "PiPNN failed to allocate reservoir row slots");
        }
        for (uint64_t row = 0; row < total_rows_; ++row) {
            new (&row_slots_[row]) std::atomic<uint32_t>(UNALLOCATED_SLOT);
        }
        next_slot_.store(0, std::memory_order_relaxed);
    }

    void
    Reset() {
        if (row_slots_ != nullptr) {
            for (uint64_t row = 0; row < total_rows_; ++row) {
                std::destroy_at(&row_slots_[row]);
            }
            allocator_->Deallocate(row_slots_);
            row_slots_ = nullptr;
        }
        if (pages_ != nullptr) {
            for (uint64_t page = 0; page < num_pages_; ++page) {
                if (raw_pages_ != nullptr and raw_pages_[page] != nullptr) {
                    allocator_->Deallocate(raw_pages_[page]);
                }
                std::destroy_at(&pages_[page]);
            }
            allocator_->Deallocate(pages_);
            pages_ = nullptr;
        }
        if (raw_pages_ != nullptr) {
            allocator_->Deallocate(raw_pages_);
            raw_pages_ = nullptr;
        }
        num_pages_ = 0;
        total_rows_ = 0;
        row_bytes_ = 0;
        next_slot_.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] bool
    Active() const {
        return pages_ != nullptr;
    }

    [[nodiscard]] const uint8_t*
    RowOrNull(uint32_t source) const {
        if (pages_ == nullptr or row_slots_ == nullptr) {
            return nullptr;
        }
        const uint32_t slot = row_slots_[source].load(std::memory_order_acquire);
        if (slot == UNALLOCATED_SLOT) {
            return nullptr;
        }
        const uint64_t page_index = static_cast<uint64_t>(slot) / PAGE_ROWS;
        const uint64_t row_offset = static_cast<uint64_t>(slot) % PAGE_ROWS;
        const uint8_t* page = pages_[page_index].load(std::memory_order_acquire);
        return page == nullptr ? nullptr : page + row_offset * row_bytes_;
    }

    // Caller must hold the per-row spinlock for `source` (or have exclusive ownership of `source`).
    // Slot publication still uses CAS so concurrent callers can never overwrite an existing row.
    uint8_t*
    EnsureRow(uint32_t source) {
        uint32_t slot = row_slots_[source].load(std::memory_order_acquire);
        bool newly_allocated = false;
        if (slot == UNALLOCATED_SLOT) {
            slot = next_slot_.fetch_add(1, std::memory_order_relaxed);
            if (slot >= total_rows_) {
                throw VsagException(ErrorType::INTERNAL_ERROR,
                                    "PiPNN reservoir arena slot limit exceeded");
            }
            newly_allocated = true;
        }
        auto resolve_page = [&](uint32_t target_slot) -> uint8_t* {
            const uint64_t page_index = static_cast<uint64_t>(target_slot) / PAGE_ROWS;
            const uint64_t row_offset = static_cast<uint64_t>(target_slot) % PAGE_ROWS;
            uint8_t* page = pages_[page_index].load(std::memory_order_acquire);
            if (page == nullptr) {
                std::scoped_lock lock(page_mutex_);
                page = pages_[page_index].load(std::memory_order_relaxed);
                if (page == nullptr) {
                    const uint64_t rows_in_page =
                        std::min<uint64_t>(PAGE_ROWS, total_rows_ - page_index * PAGE_ROWS);
                    const uint64_t payload_bytes =
                        checked_product(rows_in_page, row_bytes_, "reservoir page bytes");
                    const uint64_t total_bytes =
                        checked_sum(payload_bytes, 64ULL, "reservoir page aligned bytes");
                    void* raw = allocator_->Allocate(total_bytes);
                    if (raw == nullptr) {
                        throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                            "PiPNN failed to allocate reservoir page");
                    }
                    void* aligned_ptr = raw;
                    auto space = static_cast<size_t>(total_bytes);
                    if (std::align(64, static_cast<size_t>(payload_bytes), aligned_ptr, space) ==
                        nullptr) {
                        allocator_->Deallocate(raw);
                        throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                            "PiPNN failed to align reservoir page");
                    }
                    page = static_cast<uint8_t*>(aligned_ptr);
                    std::memset(page, 0, static_cast<size_t>(payload_bytes));
                    raw_pages_[page_index] = raw;
                    pages_[page_index].store(page, std::memory_order_release);
                }
            }
            return page + row_offset * row_bytes_;
        };
        uint8_t* row_ptr = resolve_page(slot);
        if (newly_allocated) {
            uint32_t expected = UNALLOCATED_SLOT;
            if (not row_slots_[source].compare_exchange_strong(
                    expected, slot, std::memory_order_release, std::memory_order_acquire)) {
                return resolve_page(expected);
            }
        }
        return row_ptr;
    }

private:
    Allocator* allocator_;
    std::atomic<uint8_t*>* pages_{nullptr};
    void** raw_pages_{nullptr};
    std::atomic<uint32_t>* row_slots_{nullptr};
    uint64_t num_pages_{0};
    uint64_t total_rows_{0};
    uint64_t row_bytes_{0};
    std::atomic<uint32_t> next_slot_{0};
    std::mutex page_mutex_;
};

// Only ordinary leaves with unchanged top-k width need an old-row bitmap.
struct ReplayRows {
    uint64_t old_count{0};
    std::vector<uint64_t> changed;
};

// Split children and leaves with a new top-k width replay every row. Otherwise only
// changed old rows and the appended rows can contain a member of the new batch.
template <typename Submit>
void
visit_leaf_candidates(const PiPNNCachedLeaf& leaf, const ReplayRows* changes, Submit submit) {
    if (leaf.nearest.Width() == 0) {
        return;
    }
    auto visit_row = [&](uint64_t row) {
        for (uint32_t rank = 0; rank < leaf.nearest.Width(); ++rank) {
            submit(leaf.points[row], leaf.Neighbor(row, rank));
        }
    };
    uint64_t first = 0;
    if (changes != nullptr) {
        for (uint64_t word = 0; word < changes->changed.size(); ++word) {
            auto bits = changes->changed[word];
            while (bits != 0) {
                visit_row(word * 64 + std::countr_zero(bits));
                bits &= bits - 1;
            }
        }
        first = changes->old_count;
    }
    for (uint64_t row = first; row < leaf.points.size(); ++row) {
        visit_row(row);
    }
}

// The source's local ID determines the owner even when physical graph IDs are sparse.
// Preserve arrival order within each source in both grouping paths.
Vector<AddCandidate>
group_add_candidates(const std::vector<Vector<AddCandidate>>& buffers,
                     uint64_t shard,
                     uint64_t shards,
                     uint64_t source_count,
                     Allocator* allocator) {
    uint64_t count = 0;
    for (uint64_t i = shard; i < buffers.size(); i += shards) {
        count += buffers[i].size();
    }
    Vector<AddCandidate> grouped(allocator);
    const uint64_t range = (source_count + shards - 1 - shard) / shards;
    // Sparse shards sort just their records. Dense shards use a linear counting sort.
    if (count < (range + 7) / 8) {
        grouped.reserve(count);
        for (uint64_t i = shard; i < buffers.size(); i += shards) {
            grouped.insert(grouped.end(), buffers[i].begin(), buffers[i].end());
        }
        std::stable_sort(grouped.begin(), grouped.end(), [](const auto& a, const auto& b) {
            return a.source < b.source;
        });
    } else {
        Vector<uint64_t> offsets(range, 0, allocator);
        for (uint64_t i = shard; i < buffers.size(); i += shards) {
            for (const auto& event : buffers[i]) {
                ++offsets[event.source / shards];
            }
        }
        std::exclusive_scan(offsets.begin(), offsets.end(), offsets.begin(), uint64_t{0});
        grouped.resize(count);
        for (uint64_t i = shard; i < buffers.size(); i += shards) {
            for (const auto& event : buffers[i]) {
                grouped[offsets[event.source / shards]++] = event;
            }
        }
    }
    return grouped;
}

// Materialize a distance tile from stored codes. For leaf tiles, first_diagonal is
// the position of the first source in targets; each unordered pair is visited once.
void
code_distances(FlattenInterface& codes,
               std::span<const InnerIdType> sources,
               std::span<const InnerIdType> targets,
               float* output,
               std::optional<uint64_t> first_diagonal = std::nullopt) {
    if (const auto* tiled = dynamic_cast<const FlattenPairwiseDistanceInterface*>(&codes);
        (tiled != nullptr) &&
        tiled->ComputePairwiseTile(sources, targets, output, first_diagonal)) {
        return;
    }
    for (uint64_t row = 0; row < sources.size(); ++row) {
        const auto end = first_diagonal ? *first_diagonal + row : targets.size();
        if (end != 0U) {
            codes.QueryById(output + row * targets.size(), sources[row], targets.data(), end);
        }
    }
}

using DuplicatePairs = Vector<std::pair<InnerIdType, InnerIdType>>;

class PiPNNPipeline {
public:
    PiPNNPipeline(const PiPNNGraphBuilderParameter& parameter,
                  uint64_t dimensions,
                  MetricType metric,
                  Allocator* allocator,
                  SafeThreadPool* thread_pool,
                  uint64_t thread_count,
                  GraphInterfacePtr graph,
                  std::span<const float* const> rows)
        : parameter_(parameter),
          allocator_(allocator),
          graph_(std::move(graph)),
          thread_pool_(thread_pool),
          thread_count_(thread_count),
          dimensions_(dimensions),
          metric_(metric),
          rows_(rows),
          fingerprints_(allocator),
          cached_rows_(allocator),
          cng_forward_offsets_(allocator),
          cng_forward_targets_(allocator),
          build_leaves_(allocator),
          build_leaf_ages_(allocator),
          paged_reservoirs_(allocator),
          reservoir_states_(allocator) {
    }

    PiPNNPipeline(const PiPNNGraphBuilderParameter& parameter,
                  uint64_t dimensions,
                  MetricType metric,
                  Allocator* allocator,
                  SafeThreadPool* thread_pool,
                  uint64_t thread_count,
                  GraphInterfacePtr graph,
                  const Vector<const uint16_t*>& rows,
                  DataTypes data_type)
        : parameter_(parameter),
          allocator_(allocator),
          graph_(std::move(graph)),
          thread_pool_(thread_pool),
          thread_count_(thread_count),
          dimensions_(dimensions),
          metric_(metric),
          data_type_(data_type),
          half_rows_(&rows),
          fingerprints_(allocator),
          cached_rows_(allocator),
          cng_forward_offsets_(allocator),
          cng_forward_targets_(allocator),
          build_leaves_(allocator),
          build_leaf_ages_(allocator),
          paged_reservoirs_(allocator),
          reservoir_states_(allocator) {
    }

    void
    SetBuildRows(const RaBitQBuildRows* rows) {
        build_codes_ = rows;
    }

    void
    SetCodeDistances(FlattenInterface* codes, const PiPNNProjectionState* shared) {
        codes_ = codes;
        shared_sketches_ = shared;
    }
    void
    AppendProjections(PiPNNProjectionState& state) {
        prepare_sketches(&state, state.projections.Size(), rows_);
    }
    void
    ObserveRows(const std::function<void(uint64_t, const float*)>& observe_row) {
        observe_row_ = observe_row;
    }

    void
    ConfigureCache(const std::string* source_ids,
                   uint64_t source_id_count,
                   const PiPNNBuildCache* imported,
                   std::shared_ptr<PiPNNBuildCache>* exported) {
        source_ids_ = source_ids;
        source_id_count_ = source_id_count;
        imported_cache_ = imported;
        exported_cache_ = exported;
    }

    ~PiPNNPipeline() {
        release_sketch_buffers();
    }
    void
    Build(const Vector<InnerIdType>& ids_sequence, DuplicatePairs* duplicates);
    void
    Increment(PiPNNIncrementalState& state, size_t old_count);
    void
    BuildCached(PiPNNIncrementalState& state);
    void
    RouteBatch(const PiPNNRoute& /*route*/,
               Leaf /*points*/,
               LeafAdditions& /*additions*/,
               PiPNNIncrementalState& /*state*/) const;
    void
    ExtendLeaf(PiPNNCachedLeaf& /*leaf*/, const Leaf& /*batch*/, ReplayRows& /*changes*/) const;
    void
    CachePartition(Leaves& /*leaves*/, PiPNNIncrementalState& /*state*/);
    void
    RebuildSplitLeaves(std::vector<LeafSplit>& splits,
                       const LeafAdditions& additions,
                       PiPNNIncrementalState& state);
    void
    ReplayAdd(const PiPNNIncrementalState& state,
              uint64_t first_new,
              std::span<const size_t> hit_leaves,
              std::span<const ReplayRows> rows);
    void
    MergeCandidate(ReservoirState& state, ReservoirEntry* row, const ReservoirEntry& candidate);
    void
    Emit(const Leaf& leaf,
         uint32_t source,
         uint32_t rank,
         uint32_t target,
         float distance,
         PiPNNLeafTopK* cache);

private:
    void
    update_existing_edges(uint32_t source,
                          uint64_t first_new,
                          const PiPNNIncrementalState& state,
                          ReservoirState& candidates,
                          ReservoirEntry* row,
                          EdgeUpdateScratch& scratch);

    void
    prepare_build_reservoirs(bool allow_sq8_local = true, bool lazy_paged = false);
    void
    validate_build_input() const;

    void
    prepare_hyperplanes();

    void
    prepare_sketches(PiPNNProjectionState* state = nullptr,
                     size_t start = 0,
                     std::span<const float* const> batch = {},
                     bool compute_norms = true,
                     bool compute_sketches = true,
                     bool compute_fingerprints = false);

    void
    prepare_active_sketches(const Vector<uint8_t>& active_mask);

    void
    release_sketch_buffers();

    bool
    try_warm_partition(Leaves& out_leaves, Vector<uint8_t>& force_rebuild_leaf);

    void
    route_points_to_leaves(const PiPNNRoute& root,
                           const Leaf& points,
                           std::vector<Leaf>& leaf_additions) const;

    static void
    assign_leaf_terminals(Leaves& leaves, uint32_t offset);

    void
    publish_cached_cng_final(std::span<const uint32_t> representatives);

    bool
    validate_and_index_source_ids(Vector<uint64_t>& source_hashes,
                                  Vector<uint32_t>& hash_table,
                                  uint64_t& table_mask,
                                  bool compute_fingerprints);

    void
    restore_cache();

    void
    read_reservoir(uint32_t source, Vector<ReservoirEntry>& entries) const;

    template <typename Lookup>
    void
    bridge_unreachable_rows(const Lookup& local_id);

    void
    finalize_cached_graph();

    void
    build_missing_leaf(const Leaf& leaf);

    [[nodiscard]] std::string
    cache_policy() const;

    [[nodiscard]] uint64_t
    fingerprint(uint32_t source) const;

    [[nodiscard]] Leaves
    partition(PiPNNRoute* root = nullptr,
              const Leaf* subset = nullptr,
              uint64_t level = 0,
              bool allow_parallelism = true) const;

    void
    split_work_item(const WorkItem& item,
                    Vector<WorkItem>& pending,
                    Leaves& finished,
                    bool allow_inner_parallelism,
                    bool incremental_split = false) const;

    [[nodiscard]] Vector<uint32_t>
    sample_leaders(const WorkItem& item) const;

    [[nodiscard]] Leaves
    assign_to_leaders(const Vector<uint32_t>& points,
                      std::span<const uint32_t> leaders,
                      uint64_t fanout,
                      AssignmentMode mode,
                      std::vector<float>* root_vectors = nullptr) const;

    void
    select_leaders(uint32_t source,
                   std::span<const uint32_t> leaders,
                   const float* dots,
                   uint64_t fanout,
                   Vector<std::pair<float, uint32_t>>& candidates) const;

    [[nodiscard]] Leaves
    merge_undersized_leaves(Leaves leaves) const;

    [[nodiscard]] uint64_t
    leaf_neighbor_count(uint64_t points) const;
    bool
    cache_split_rows(const Leaves& leaves, std::vector<PiPNNCachedLeaf>& caches);
    void
    select_leaf_neighbors(const Leaf& leaf,
                          PiPNNLeafTopK* cache,
                          const float* distances,
                          uint64_t neighbor_count,
                          uint64_t begin,
                          uint64_t end);
    void
    build_leaf(const Leaf& leaf, PiPNNLeafTopK* cache = nullptr);

    void
    flush_small_leaf_topk(const Leaf& leaf,
                          const Vector<std::pair<float, uint32_t>>& nearest,
                          uint64_t neighbor_count,
                          LeafEdgeBatchScratch& edge_scratch,
                          pipnn_simd::VnniScratch& leaf_scratch);

    void
    flush_leaf_edges(const Leaf& leaf,
                     const uint64_t* offsets,
                     const uint32_t* targets,
                     const uint16_t* dist_keys,
                     const uint16_t* hashes);

    void
    group_near_duplicates(Leaves& leaves,
                          DuplicatePairs& duplicates,
                          Vector<uint32_t>& representatives) const;

    [[nodiscard]] float
    coordinate(uint32_t point, uint64_t dimension) const;

    [[nodiscard]] bool
    within_duplicate_threshold(uint32_t lhs, uint32_t rhs) const;

    template <MetricType metric, uint64_t fixed_k = 0>
    void
    build_small_leaf(const Leaf& leaf,
                     uint64_t requested_k,
                     PiPNNLeafTopK* cache,
                     LeafEdgeBatchScratch* edge_scratch = nullptr,
                     pipnn_simd::VnniScratch* leaf_scratch = nullptr);

    void
    insert_pair(uint32_t source, uint32_t target, float distance);

    void
    insert_prehashed_batch(uint32_t source,
                           const uint32_t* targets,
                           const uint16_t* dist_keys,
                           const uint16_t* hashes,
                           uint64_t count);

    [[nodiscard]] pipnn_filter::RelativeHashes
    relative_hashes(uint32_t source, uint32_t target) const;

    void
    update_farthest(ReservoirState& state, const ReservoirEntry* row);

    void
    update_farthest(uint32_t source);

    void
    update_ids_identity();

    [[nodiscard]] float
    norm_of(uint32_t local_id) const {
        return build_norms_.Data() != nullptr ? build_norms_.Data()[local_id]
                                              : norms_rows_->Row(local_id)[0];
    }

    [[nodiscard]] float
    pair_distance(uint32_t lhs, uint32_t rhs) const;

    [[nodiscard]] float
    distance_from_dot(uint32_t lhs, uint32_t rhs, float dot) const;

    void
    robust_prune_ordered(uint32_t source, PruneScratch& scratch) const;

    void
    robust_prune(uint32_t source, uint16_t size, PruneScratch& scratch) const;

    void
    robust_prune(uint32_t source,
                 const ReservoirEntry* row,
                 uint16_t size,
                 PruneScratch& scratch) const;

    using CngRows = Vector<PiPNNCNGPruner::Row>;

    [[nodiscard]] float
    cng_distance(uint32_t lhs, uint32_t rhs) const;

    void
    prune_cng_rows(CngRows& rows, std::span<const uint32_t> representatives);

    void
    insert_reverse_edges(CngRows& rows, std::span<const uint32_t> representatives);

    void
    publish_cng_rows(const CngRows& rows, std::span<const uint32_t> representatives);

    void
    write_graph(std::span<const uint32_t> representatives = {});

    void
    seed_cached_row(uint32_t source);

    [[nodiscard]] bool
    certify_cached_graph(uint32_t source, PruneScratch& scratch) const;

    void
    write_graph_row(uint32_t source, PruneScratch& scratch);

    void
    parallel_for(uint64_t total,
                 uint64_t block_size,
                 const std::function<void(uint64_t, uint64_t)>& task) const;

    [[nodiscard]] pipnn_simd::MetricKind
    metric_kind() const {
        if (metric_ == MetricType::METRIC_TYPE_L2SQR) {
            return pipnn_simd::MetricKind::L2_SQR;
        }
        if (metric_ == MetricType::METRIC_TYPE_IP) {
            return pipnn_simd::MetricKind::IP;
        }
        return pipnn_simd::MetricKind::COSINE;
    }

    [[nodiscard]] InnerIdType
    id_of(uint32_t local_id) const {
        return ids_is_identity_ ? local_id : ids_[local_id];
    }

    [[nodiscard]] uint8_t*
    res_row_base(uint32_t source) {
        if (paged_reservoirs_.Active()) {
            return paged_reservoirs_.EnsureRow(source);
        }
        return res_storage_.Data() + static_cast<uint64_t>(source) * res_block_bytes_;
    }

    [[nodiscard]] const uint8_t*
    res_row_base_or_null(uint32_t source) const {
        if (paged_reservoirs_.Active()) {
            return paged_reservoirs_.RowOrNull(source);
        }
        if (res_storage_.Data() == nullptr) {
            return nullptr;
        }
        return res_storage_.Data() + static_cast<uint64_t>(source) * res_block_bytes_;
    }

    [[nodiscard]] const uint8_t*
    res_row_base(uint32_t source) const {
        return res_row_base_or_null(source);
    }

    [[nodiscard]] uint16_t*
    res_hashes_row(uint32_t source) {
        return reinterpret_cast<uint16_t*>(res_row_base(source));
    }

    [[nodiscard]] const uint16_t*
    res_hashes_row(uint32_t source) const {
        return reinterpret_cast<const uint16_t*>(res_row_base(source));
    }

    [[nodiscard]] uint16_t*
    res_dists_row(uint32_t source) {
        return reinterpret_cast<uint16_t*>(res_row_base(source) + res_stride_ * sizeof(uint16_t));
    }

    [[nodiscard]] const uint16_t*
    res_dists_row(uint32_t source) const {
        return reinterpret_cast<const uint16_t*>(res_row_base(source) +
                                                 res_stride_ * sizeof(uint16_t));
    }

    [[nodiscard]] uint32_t*
    res_neighbors_row(uint32_t source) {
        return reinterpret_cast<uint32_t*>(res_row_base(source) +
                                           res_stride_ * (2ULL * sizeof(uint16_t)));
    }

    [[nodiscard]] const uint32_t*
    res_neighbors_row(uint32_t source) const {
        return reinterpret_cast<const uint32_t*>(res_row_base(source) +
                                                 res_stride_ * (2ULL * sizeof(uint16_t)));
    }

    [[nodiscard]] bool
    native_half() const {
        return data_type_ != DataTypes::DATA_TYPE_FLOAT;
    }

    [[nodiscard]] pipnn_half::Format
    half_format() const {
        return data_type_ == DataTypes::DATA_TYPE_FP16 ? pipnn_half::Format::FP16
                                                       : pipnn_half::Format::BF16;
    }

    [[nodiscard]] const uint16_t*
    half_row(uint32_t local_id) const {
        return (*half_rows_)[local_id];
    }

    void
    gather_row(uint32_t local_id, float* buffer, uint64_t row) const {
        if (native_half()) {
            const auto* source = half_row(local_id);
            auto* destination = buffer + row * dimensions_;
            pipnn_half::DecodeRow(source, destination, dimensions_, half_format());
        } else {
            const auto* source = vector_by_local_id(local_id);
            std::copy(source,
                      source + static_cast<int64_t>(dimensions_),
                      buffer + static_cast<int64_t>(row * dimensions_));
        }
    }

    void
    gather_row_ptr(uint32_t local_id, float* destination) const {
        if (native_half()) {
            pipnn_half::DecodeRow(half_row(local_id), destination, dimensions_, half_format());
        } else {
            const auto* source = vector_by_local_id(local_id);
            std::copy(source, source + static_cast<int64_t>(dimensions_), destination);
        }
    }

    [[nodiscard]] const float*
    vector_by_local_id(uint32_t local_id) const {
        return rows_[local_id];
    }

private:
    const pipnn_filter::Kernels& filters_{pipnn_filter::GetKernels()};
    const PiPNNGraphBuilderParameter& parameter_;
    Allocator* allocator_;
    GraphInterfacePtr graph_;
    SafeThreadPool* thread_pool_;
    uint64_t thread_count_;

    uint64_t dimensions_;
    MetricType metric_;
    DataTypes data_type_{DataTypes::DATA_TYPE_FLOAT};
    // Build() is synchronous, so the pipeline borrows rows only for its own lifetime.
    std::span<const float* const> rows_;
    const RaBitQBuildRows* build_codes_{nullptr};
    Vector<RaBitQBuildRow> rq_rows_{allocator_};
    FlattenInterface* codes_{nullptr};
    const PiPNNProjectionState* shared_sketches_{nullptr};
    const Vector<const uint16_t*>* half_rows_{nullptr};
    const std::string* source_ids_{nullptr};
    uint64_t source_id_count_{0};
    const PiPNNBuildCache* imported_cache_{nullptr};
    std::shared_ptr<PiPNNBuildCache>* exported_cache_{nullptr};
    Vector<uint64_t> fingerprints_;
    Vector<uint8_t> cached_rows_;
    bool warm_build_{false};
    bool reuse_graph_{false};
    bool ids_are_strictly_increasing_{false};
    bool ids_is_identity_{false};
    bool has_build_route_{false};
    bool use_sq8_local_{false};
    uint64_t reusable_count_{0};
    uint64_t clean_graph_count_{0};
    uint64_t clean_cng_final_count_{0};
    std::vector<uint32_t> old_to_new_;
    std::vector<uint32_t> new_to_old_;
    std::vector<uint16_t> surviving_counts_;
    std::vector<uint8_t> seeded_rows_;
    std::vector<uint8_t> clean_graph_rows_;
    std::vector<uint8_t> clean_cng_final_rows_;
    std::vector<uint8_t> cng_forward_reused_;
    std::vector<uint8_t> reused_graph_rows_;
    std::vector<uint8_t> certificate_rows_;
    Vector<uint64_t> cng_forward_offsets_;
    Vector<uint32_t> cng_forward_targets_;
    PiPNNRoute build_route_;
    Leaves build_leaves_;
    Vector<uint16_t> build_leaf_ages_;
    uint64_t hyperplane_signature_{14695981039346656037ULL};
    const uint64_t reservoir_size_{
        graph_ ? std::max<uint64_t>(parameter_.reservoir_size, graph_->MaximumDegree()) : 0};
    uint64_t res_stride_{0};
    uint64_t res_block_bytes_{0};
    std::span<const InnerIdType> ids_;
    PiPNNFloatRows owned_norms_, owned_sketches_;
    PiPNNFloatRows* norms_rows_{&owned_norms_};
    PiPNNFloatRows* sketches_rows_{&owned_sketches_};
    AlignedBuffer<float> build_norms_;
    AlignedBuffer<float> build_sketches_;
    AlignedBuffer<uint16_t> sketches_u16_;
    AlignedBuffer<uint8_t> res_storage_;
    std::vector<float> build_hyperplanes_;
    PagedReservoirArena paged_reservoirs_;
    Vector<ReservoirState> reservoir_states_;
    SpinlockArray spinlocks_;
    std::function<void(uint64_t, const float*)> observe_row_;
    uint64_t q_dim_pad4_{0};
    uint64_t q_stride_{0};
    AlignedBuffer<uint8_t> q_data_u8_;
    AlignedBuffer<pipnn_simd::QMeta> q_meta_;
};

void
PiPNNPipeline::release_sketch_buffers() {
    build_norms_.Reset();
    build_sketches_.Reset();
    sketches_u16_.Reset();
    q_data_u8_.Reset();
    q_meta_.Reset();
    std::vector<float>().swap(build_hyperplanes_);
}

void
PiPNNPipeline::prepare_hyperplanes() {
    if (not build_hyperplanes_.empty()) {
        return;
    }
    const uint64_t plane_values =
        checked_product(parameter_.hash_plane_count, dimensions_, "hyperplane");
    if (shared_sketches_ != nullptr) {
        build_hyperplanes_ = shared_sketches_->planes;
    } else {
        build_hyperplanes_.resize(plane_values);
        std::mt19937_64 random(42);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        for (auto& value : build_hyperplanes_) {
            value = normal(random);
        }
    }
    require_argument(build_hyperplanes_.size() == plane_values, "bad PiPNN projection plane shape");
    hyperplane_signature_ = 14695981039346656037ULL;
    for (const auto value : build_hyperplanes_) {
        hyperplane_signature_ ^= BitCast<uint32_t>(value);
        hyperplane_signature_ *= 1099511628211ULL;
    }
}

void
PiPNNPipeline::Build(const Vector<InnerIdType>& ids_sequence, DuplicatePairs* duplicates) {
    using Clock = std::chrono::steady_clock;
    PiPNNBuildCache::PhaseTimes phase_seconds{};
    auto start = Clock::now();
    auto finish_phase = [&](uint64_t phase) {
        const auto now = Clock::now();
        phase_seconds[phase] = std::chrono::duration<double>(now - start).count();
        start = now;
    };
    ids_ = ids_sequence;
    update_ids_identity();
    validate_build_input();
    require_argument(!parameter_.UsesRaBitQ() || build_codes_ != nullptr,
                     "missing PiPNN RaBitQ build rows");
    if (ids_.empty()) {
        return;
    }
    prepare_hyperplanes();
    if (build_codes_ != nullptr) {
        rq_rows_.resize(ids_.size());
        parallel_for(ids_.size(), 256, [&](uint64_t begin, uint64_t end) {
            for (auto i = begin; i < end; ++i) {
                rq_rows_[i] = build_codes_->GetRaBitQBuildRow(ids_[i]);
            }
        });
        if (!rq_rows_.empty()) {
            for (uint64_t d = 0; d < dimensions_; ++d) {
                hyperplane_signature_ ^= BitCast<uint32_t>(rq_rows_.front().centroid[d]);
                hyperplane_signature_ *= 1099511628211ULL;
            }
        }
    }

    bool skip_leaf_pipeline = false;
    bool all_clean_graph = false;
    if (imported_cache_ != nullptr) {
        finish_phase(0);
        restore_cache();
        skip_leaf_pipeline =
            warm_build_ and reusable_count_ == ids_.size() and duplicates == nullptr;
        all_clean_graph =
            skip_leaf_pipeline and reuse_graph_ and not parameter_.adaptive_pruning and
            (parameter_.cng_reverse
                 ? (imported_cache_->has_cng_final and clean_cng_final_count_ == ids_.size())
                 : clean_graph_count_ == ids_.size());
        const bool need_norms = metric_ != MetricType::METRIC_TYPE_IP and not all_clean_graph;
        // On warm builds we defer hyperplane sketches until after partitioning so only
        // active points in leaves touching missing rows compute projections.
        const bool need_full_sketches = not skip_leaf_pipeline and not warm_build_;
        if (not all_clean_graph) {
            const bool lazy_paged = warm_build_ and reuse_graph_;
            prepare_build_reservoirs(/*allow_sq8_local=*/true, lazy_paged);
            if (warm_build_ and not lazy_paged) {
                parallel_for(ids_.size(), 256, [&](uint64_t begin, uint64_t end) {
                    for (uint64_t source = begin; source < end; ++source) {
                        if (cached_rows_[source] != 0) {
                            seed_cached_row(static_cast<uint32_t>(source));
                        }
                    }
                });
            }
        }
        if (need_norms or need_full_sketches or use_sq8_local_) {
            prepare_sketches(nullptr, 0, {}, need_norms, need_full_sketches, false);
        }
        finish_phase(1);
    } else {
        if (exported_cache_ != nullptr) {
            exported_cache_->reset();
        }
        bool compute_fingerprints = false;
        if (source_ids_ != nullptr and exported_cache_ != nullptr) {
            Vector<uint64_t> source_hashes(allocator_);
            Vector<uint32_t> hash_table(allocator_);
            uint64_t table_mask = 0;
            compute_fingerprints =
                validate_and_index_source_ids(source_hashes, hash_table, table_mask, false);
            if (not compute_fingerprints) {
                source_ids_ = nullptr;
                source_id_count_ = 0;
            }
        }
        prepare_build_reservoirs();
        if (compute_fingerprints) {
            fingerprints_.resize(ids_.size());
        }
        prepare_sketches(
            nullptr, 0, {}, metric_ != MetricType::METRIC_TYPE_IP, true, compute_fingerprints);
        finish_phase(0);
        finish_phase(1);
    }

    Vector<uint32_t> representatives(allocator_);
    if (not skip_leaf_pipeline) {
        Leaves leaves(allocator_);
        Vector<uint8_t> force_rebuild_leaf(allocator_);
        const bool record_route =
            exported_cache_ != nullptr and source_ids_ != nullptr and duplicates == nullptr;
        bool used_warm_route = false;
        if (warm_build_ and duplicates == nullptr) {
            used_warm_route = try_warm_partition(leaves, force_rebuild_leaf);
        }
        if (not used_warm_route) {
            build_route_ = {};
            leaves = partition(record_route ? &build_route_ : nullptr);
            force_rebuild_leaf.assign(leaves.size(), 0);
            if (record_route) {
                assign_leaf_terminals(leaves, 0);
                build_leaves_.clear();
                build_leaves_.reserve(leaves.size());
                for (const auto& leaf : leaves) {
                    Leaf copy(allocator_);
                    copy.assign(leaf.begin(), leaf.end());
                    build_leaves_.emplace_back(std::move(copy));
                }
                // Stagger the first refresh so equally old leaves do not all expire together.
                build_leaf_ages_.resize(leaves.size());
                for (uint64_t i = 0; i < leaves.size(); ++i) {
                    build_leaf_ages_[i] = static_cast<uint16_t>(i % MAX_LEAF_REUSE_AGE);
                }
                has_build_route_ = true;
            }
        }
        if (duplicates != nullptr) {
            group_near_duplicates(leaves, *duplicates, representatives);
        }
        if (warm_build_) {
            Vector<uint8_t> active_sketch_mask(ids_.size(), 0, allocator_);
            for (uint64_t leaf_idx = 0; leaf_idx < leaves.size(); ++leaf_idx) {
                const auto& leaf = leaves[leaf_idx];
                bool leaf_active = force_rebuild_leaf[leaf_idx] != 0;
                if (not leaf_active) {
                    for (const auto point : leaf) {
                        if (cached_rows_[point] == 0) {
                            leaf_active = true;
                            break;
                        }
                    }
                }
                if (leaf_active) {
                    for (const auto point : leaf) {
                        active_sketch_mask[point] = 1;
                    }
                }
            }
            prepare_active_sketches(active_sketch_mask);
        }
        finish_phase(2);
        parallel_for(leaves.size(), 1, [&](uint64_t begin, uint64_t end) {
            for (uint64_t leaf = begin; leaf < end; ++leaf) {
                if (warm_build_ and force_rebuild_leaf[leaf] == 0) {
                    build_missing_leaf(leaves[leaf]);
                } else {
                    build_leaf(leaves[leaf]);
                }
            }
        });
        finish_phase(3);
    } else {
        finish_phase(2);
        finish_phase(3);
    }
    if (parameter_.cng_reverse) {
        if (all_clean_graph) {
            finish_phase(6);
            finish_phase(7);
            publish_cached_cng_final(representatives);
        } else {
            CngRows rows(allocator_);
            prune_cng_rows(rows, representatives);
            finish_phase(6);
            insert_reverse_edges(rows, representatives);
            finish_phase(7);
            publish_cng_rows(rows, representatives);
        }
    } else {
        write_graph(representatives);
    }
    finish_phase(4);
    release_sketch_buffers();
    std::vector<uint8_t>().swap(clean_graph_rows_);
    std::vector<uint8_t>().swap(clean_cng_final_rows_);
    std::vector<uint8_t>().swap(cng_forward_reused_);
    finalize_cached_graph();
    finish_phase(5);
    if (exported_cache_ != nullptr and *exported_cache_ != nullptr) {
        (*exported_cache_)->phase_seconds = phase_seconds;
    }
}

std::string
PiPNNPipeline::cache_policy() const {
    return "pipnn-reservoir-v5/" + std::to_string(static_cast<int>(data_type_)) + "/" +
           std::to_string(dimensions_) + "/" + std::to_string(static_cast<int>(metric_)) + "/" +
           std::to_string(graph_->MaximumDegree()) + "/" +
           std::to_string(BitCast<uint32_t>(parameter_.alpha)) + "/" +
           std::to_string(hyperplane_signature_) + "/" + parameter_.ToJson().Dump();
}

uint64_t
PiPNNPipeline::fingerprint(uint32_t source) const {
    if (build_codes_ != nullptr) {
        uint64_t hash = 14695981039346656037ULL;
        const auto& row = rq_rows_[source];
        for (uint64_t d = 0; d < dimensions_; ++d) {
            hash = (hash ^ row.code[d]) * 1099511628211ULL;
        }
        if (row.fused != nullptr) {
            hash = (hash ^ row.fused->cluster) * 1099511628211ULL;
            hash = (hash ^ BitCast<uint32_t>(row.fused->scale)) * 1099511628211ULL;
            for (float term : row.fused->terms) {
                hash = (hash ^ BitCast<uint32_t>(term)) * 1099511628211ULL;
            }
        }
        for (float v : {row.norm, row.code_norm, row.raw_norm}) {
            hash = (hash ^ BitCast<uint32_t>(v)) * 1099511628211ULL;
        }
        const uint64_t raw_fp = native_half() ? fingerprint_u16_row(half_row(source), dimensions_)
                                              : fingerprint_fp32_row(rows_[source], dimensions_);
        return mix64(hash ^ raw_fp);
    }
    if (native_half()) {
        return fingerprint_u16_row(half_row(source), dimensions_);
    }
    return fingerprint_fp32_row(rows_[source], dimensions_);
}

bool
PiPNNPipeline::validate_and_index_source_ids(Vector<uint64_t>& source_hashes,
                                             Vector<uint32_t>& hash_table,
                                             uint64_t& table_mask,
                                             bool compute_fingerprints) {
    if (source_ids_ == nullptr or source_id_count_ != ids_.size()) {
        return false;
    }
    const uint64_t count = ids_.size();
    source_hashes.resize(count);
    if (compute_fingerprints) {
        fingerprints_.resize(count);
    }
    std::atomic<bool> has_empty{false};
    parallel_for(count, 256, [&](uint64_t begin, uint64_t end) {
        for (uint64_t source = begin; source < end; ++source) {
            const auto& id = source_ids_[source];
            if (id.empty()) {
                has_empty.store(true, std::memory_order_relaxed);
                continue;
            }
            source_hashes[source] = hash_source_id(id);
            if (compute_fingerprints) {
                fingerprints_[source] = fingerprint(static_cast<uint32_t>(source));
            }
        }
    });
    if (has_empty.load(std::memory_order_relaxed)) {
        return false;
    }
    constexpr uint32_t missing = std::numeric_limits<uint32_t>::max();
    const uint64_t cap = std::bit_ceil(std::max<uint64_t>(8, count * 2));
    table_mask = cap - 1;
    hash_table.assign(cap, missing);
    for (uint64_t source = 0; source < count; ++source) {
        const uint64_t h = source_hashes[source];
        const auto& id = source_ids_[source];
        uint64_t slot = h & table_mask;
        while (hash_table[slot] != missing) {
            const uint32_t existing = hash_table[slot];
            if (source_hashes[existing] == h and source_ids_[existing] == id) {
                return false;
            }
            slot = (slot + 1) & table_mask;
        }
        hash_table[slot] = static_cast<uint32_t>(source);
    }
    return true;
}

void
PiPNNPipeline::restore_cache() {
    if (exported_cache_ != nullptr) {
        exported_cache_->reset();
    }
    Vector<uint64_t> source_hashes(allocator_);
    Vector<uint32_t> hash_table(allocator_);
    uint64_t table_mask = 0;
    if (not validate_and_index_source_ids(source_hashes, hash_table, table_mask, true)) {
        source_ids_ = nullptr;
        source_id_count_ = 0;
        return;  // Partial/ambiguous source identities take the ordinary cold path.
    }
    if (imported_cache_ == nullptr or imported_cache_->policy != cache_policy() or
        imported_cache_->hashes.size() != imported_cache_->targets.size() or
        imported_cache_->graph_offsets.size() != imported_cache_->SourceIdCount() + 1 or
        imported_cache_->inner_ids.size() != imported_cache_->SourceIdCount()) {
        return;
    }
    const auto& cache = *imported_cache_;
    const uint64_t old_count = cache.SourceIdCount();
    constexpr uint32_t missing = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> remap(old_count, missing);
    parallel_for(old_count, 512, [&](uint64_t begin, uint64_t end) {
        for (uint64_t old = begin; old < end; ++old) {
            const auto old_id = cache.SourceId(old);
            if (old_id.empty()) {
                continue;
            }
            const uint64_t h = hash_source_id(old_id);
            uint64_t slot = h & table_mask;
            while (hash_table[slot] != missing) {
                const uint32_t candidate = hash_table[slot];
                if (source_hashes[candidate] == h and source_ids_[candidate] == old_id) {
                    if (fingerprints_[candidate] == cache.fingerprints[old]) {
                        remap[old] = candidate;
                    }
                    break;
                }
                slot = (slot + 1) & table_mask;
            }
        }
    });
    cached_rows_.assign(ids_.size(), 0);
    surviving_counts_.assign(ids_.size(), 0);
    const uint64_t max_degree = graph_->MaximumDegree();
    std::atomic<uint64_t> reusable_total{0};
    parallel_for(remap.size(), 512, [&](uint64_t begin, uint64_t end) {
        uint64_t local_reusable = 0;
        for (uint64_t old = begin; old < end; ++old) {
            const uint32_t source = remap[old];
            if (source == missing or cache.offsets[old] == cache.offsets[old + 1]) {
                continue;
            }
            const uint64_t cand_len = cache.offsets[old + 1] - cache.offsets[old];
            require_argument(cand_len <= reservoir_size_,
                             "PiPNN cached reservoir exceeds the configured capacity");
            require_argument(cache.graph_offsets[old + 1] - cache.graph_offsets[old] <= max_degree,
                             "PiPNN cached graph exceeds maximum degree");
            uint64_t live = 0;
            for (uint64_t edge = cache.offsets[old]; edge < cache.offsets[old + 1]; ++edge) {
                if (remap[cache.targets[edge]] != missing) {
                    ++live;
                }
            }
            surviving_counts_[source] = static_cast<uint16_t>(live);
            const uint64_t minimum = std::min<uint64_t>(max_degree, cand_len);
            if (live >= minimum) {
                cached_rows_[source] = 1;
                ++local_reusable;
            }
        }
        if (local_reusable > 0) {
            reusable_total.fetch_add(local_reusable, std::memory_order_relaxed);
        }
    });
    reusable_count_ = reusable_total.load(std::memory_order_relaxed);
    constexpr uint64_t minimum_cache_percent = 80;
    // Count guarded rows before applying the graph-wide eligibility threshold.
    // If too few identities survived, even recovering every row cannot reach it.
    const uint64_t required_rows = (ids_.size() * minimum_cache_percent + 99) / 100;
    const auto enough_matches = [&]() {
        return reusable_count_ >= required_rows or
               remap.size() - std::count(remap.begin(), remap.end(), missing) >= required_rows;
    };
    if (reusable_count_ < ids_.size() and cache.reuse_final_graph and not cache.strict_tie_order and
        not parameter_.adaptive_pruning and not parameter_.cng_reverse and enough_matches()) {
        constexpr uint8_t min_incoming = 3;
        constexpr uint64_t max_shortfall = 2;
        constexpr uint64_t min_survivors = 8;
        Vector<uint8_t> incoming(ids_.size(), 0, allocator_);
        for (uint64_t old = 0; old < old_count; ++old) {
            if (remap[old] == missing) {
                continue;
            }
            for (auto e = cache.graph_offsets[old]; e < cache.graph_offsets[old + 1]; ++e) {
                const auto target = remap[cache.graph_targets[e]];
                if (target != missing and incoming[target] < min_incoming) {
                    ++incoming[target];
                }
            }
        }
        for (uint64_t old = 0; old < old_count; ++old) {
            const auto source = remap[old];
            if (source == missing or cached_rows_[source] != 0 or incoming[source] < min_incoming) {
                continue;
            }
            const auto live = surviving_counts_[source];
            const auto required =
                std::min<uint64_t>(max_degree, cache.offsets[old + 1] - cache.offsets[old]);
            if (live >= min_survivors and live + max_shortfall >= required) {
                cached_rows_[source] = 1;
                ++reusable_count_;
            }
        }
    }
    warm_build_ = reusable_count_ >= required_rows;
    if (not warm_build_) {
        std::fill(cached_rows_.begin(), cached_rows_.end(), 0);
        reusable_count_ = 0;
        return;
    }
    old_to_new_ = std::move(remap);
    new_to_old_.assign(ids_.size(), missing);
    seeded_rows_.assign(ids_.size(), 1);
    clean_graph_rows_.assign(ids_.size(), 0);
    clean_cng_final_rows_.assign(ids_.size(), 0);
    reused_graph_rows_.assign(ids_.size(), 0);
    certificate_rows_.assign(ids_.size(), 0);
    reuse_graph_ = cache.reuse_final_graph;
    const bool strict_ties = cache.strict_tie_order;
    std::atomic<uint64_t> clean_total{0};
    std::atomic<uint64_t> clean_cng_final_total{0};
    parallel_for(old_to_new_.size(), 256, [&](uint64_t begin, uint64_t end) {
        uint64_t local_clean = 0;
        uint64_t local_clean_cng = 0;
        for (uint64_t old = begin; old < end; ++old) {
            const auto source = old_to_new_[old];
            if (source == missing) {
                continue;
            }
            new_to_old_[source] = static_cast<uint32_t>(old);
            if (cached_rows_[source] == 0) {
                continue;
            }
            seeded_rows_[source] = 0;
            const uint64_t g_begin = cache.graph_offsets[old];
            const uint64_t g_end = cache.graph_offsets[old + 1];
            bool complete = g_begin != g_end;
            uint16_t min_graph_dist = std::numeric_limits<uint16_t>::max();
            uint16_t max_graph_dist = 0;
            for (uint64_t edge = g_begin; edge < g_end; ++edge) {
                if (old_to_new_[cache.graph_targets[edge]] == missing) {
                    complete = false;
                    break;
                }
                const uint16_t d = cache.graph_distances[edge];
                min_graph_dist = std::min(min_graph_dist, d);
                max_graph_dist = std::max(max_graph_dist, d);
            }
            // In strict tie-order mode, preserve the old proof only if every selected neighbor
            // retains its BF16-distance tie ordering relative to every surviving tied candidate.
            if (complete and strict_ties and not parameter_.cng_reverse) {
                const auto old_source_id = cache.inner_ids[old];
                const auto new_source_id = ids_[source];
                for (uint64_t candidate = cache.offsets[old];
                     complete and candidate < cache.offsets[old + 1];
                     ++candidate) {
                    const uint16_t cand_dist = cache.distances[candidate];
                    if (cand_dist < min_graph_dist or cand_dist > max_graph_dist) {
                        continue;
                    }
                    const auto old_target = cache.targets[candidate];
                    const auto target = old_to_new_[old_target];
                    if (target == missing) {
                        continue;
                    }
                    const auto old_target_id = cache.inner_ids[old_target];
                    const auto new_target_id = ids_[target];
                    const auto old_target_key =
                        std::make_pair(id_gap(old_source_id, old_target_id), old_target_id);
                    const auto new_target_key =
                        std::make_pair(id_gap(new_source_id, new_target_id), new_target_id);
                    for (uint64_t edge = g_begin; edge < g_end; ++edge) {
                        if (cand_dist != cache.graph_distances[edge]) {
                            continue;
                        }
                        const auto old_selected = cache.graph_targets[edge];
                        const auto selected = old_to_new_[old_selected];
                        const auto old_selected_id = cache.inner_ids[old_selected];
                        const auto new_selected_id = ids_[selected];
                        const bool old_before =
                            std::make_pair(id_gap(old_source_id, old_selected_id),
                                           old_selected_id) < old_target_key;
                        const bool new_before =
                            std::make_pair(id_gap(new_source_id, new_selected_id),
                                           new_selected_id) < new_target_key;
                        if (old_before != new_before) {
                            complete = false;
                            break;
                        }
                    }
                }
            }
            if (complete) {
                clean_graph_rows_[source] = 1;
                ++local_clean;
                if (parameter_.cng_reverse and cache.has_cng_final and
                    cache.cng_final_offsets.size() == old_to_new_.size() + 1) {
                    const uint64_t cf_begin = cache.cng_final_offsets[old];
                    const uint64_t cf_end = cache.cng_final_offsets[old + 1];
                    bool final_complete = cf_begin != cf_end;
                    for (uint64_t edge = cf_begin; edge < cf_end; ++edge) {
                        if (old_to_new_[cache.cng_final_targets[edge]] == missing) {
                            final_complete = false;
                            break;
                        }
                    }
                    if (final_complete) {
                        clean_cng_final_rows_[source] = 1;
                        ++local_clean_cng;
                    }
                }
            }
        }
        if (local_clean > 0) {
            clean_total.fetch_add(local_clean, std::memory_order_relaxed);
        }
        if (local_clean_cng > 0) {
            clean_cng_final_total.fetch_add(local_clean_cng, std::memory_order_relaxed);
        }
    });
    clean_graph_count_ = clean_total.load(std::memory_order_relaxed);
    clean_cng_final_count_ = clean_cng_final_total.load(std::memory_order_relaxed);
}

void
PiPNNPipeline::seed_cached_row(uint32_t source) {
    if (seeded_rows_.empty() or seeded_rows_[source] != 0) {
        return;
    }
    seeded_rows_[source] = 1;
    const auto old = new_to_old_[source];
    const auto& cache = *imported_cache_;
    auto* hashes_row = res_hashes_row(source);
    auto* dists_row = res_dists_row(source);
    auto* neighbors_row = res_neighbors_row(source);
    auto& state = reservoir_states_[source];
    for (uint64_t edge = cache.offsets[old]; edge < cache.offsets[old + 1]; ++edge) {
        const auto target = old_to_new_[cache.targets[edge]];
        if (target != std::numeric_limits<uint32_t>::max()) {
            const uint16_t slot = state.size++;
            neighbors_row[slot] = target;
            hashes_row[slot] = cache.hashes[edge];
            dists_row[slot] = cache.distances[edge];
        }
    }
    if (state.size > 0) {
        update_farthest(source);
    }
}

void
PiPNNPipeline::read_reservoir(uint32_t source, Vector<ReservoirEntry>& entries) const {
    entries.clear();
    if (warm_build_ and reuse_graph_ and seeded_rows_[source] == 0) {
        const auto old = new_to_old_[source];
        const auto& cache = *imported_cache_;
        for (auto edge = cache.offsets[old]; edge < cache.offsets[old + 1]; ++edge) {
            const auto target = old_to_new_[cache.targets[edge]];
            if (target != std::numeric_limits<uint32_t>::max()) {
                entries.emplace_back(target, cache.hashes[edge], cache.distances[edge]);
            }
        }
    } else if (not reservoir_states_.empty() and reservoir_states_[source].size != 0) {
        const auto* hashes = res_hashes_row(source);
        const auto* distances = res_dists_row(source);
        const auto* targets = res_neighbors_row(source);
        for (uint16_t i = 0; i < reservoir_states_[source].size; ++i) {
            entries.emplace_back(targets[i], hashes[i], distances[i]);
        }
    }
}

// A deleted point may have supplied the only incoming edge to a surviving cluster.
// Only add edges already represented by the source reservoir, never evict a selected
// neighbor. Expanding the frontier also covers clusters with no zero-indegree vertex.
template <typename Lookup>
void
PiPNNPipeline::bridge_unreachable_rows(const Lookup& local_id) {
    Vector<uint8_t> seen(ids_.size(), 0, allocator_);
    Vector<uint32_t> frontier(allocator_);
    frontier.reserve(ids_.size());
    Vector<InnerIdType> neighbors(allocator_);
    uint64_t cursor = 0;
    auto visit = [&](uint32_t root) {
        seen[root] = 1;
        frontier.push_back(root);
        while (cursor < frontier.size()) {
            neighbors.clear();
            graph_->GetNeighbors(ids_[frontier[cursor++]], neighbors);
            for (const auto neighbor : neighbors) {
                const auto target = local_id(neighbor);
                if (not seen[target]) {
                    seen[target] = 1;
                    frontier.push_back(target);
                }
            }
        }
    };
    visit(0);
    Vector<ReservoirEntry> entries(allocator_);
    for (uint64_t i = 0; i < frontier.size() and frontier.size() < ids_.size(); ++i) {
        const auto source = frontier[i];
        if (graph_->GetNeighborSize(ids_[source]) >= graph_->MaximumDegree()) {
            continue;
        }
        read_reservoir(source, entries);
        const ReservoirEntry* best = nullptr;
        for (const auto& entry : entries) {
            if (not seen[entry.neighbor] and (best == nullptr or entry.distance < best->distance)) {
                best = &entry;
            }
        }
        if (best == nullptr) {
            continue;
        }
        neighbors.clear();
        graph_->GetNeighbors(ids_[source], neighbors);
        neighbors.push_back(ids_[best->neighbor]);
        graph_->InsertNeighborsById(ids_[source], neighbors);
        reused_graph_rows_[source] = 0;
        certificate_rows_[source] = 0;
        visit(best->neighbor);
    }
}

void
PiPNNPipeline::finalize_cached_graph() {
    const uint64_t count = ids_.size();
    // Strict tie order promises the same adjacency as full pruning. An extra
    // bridge would survive later cache hits and invalidate that guarantee.
    const bool check_reachability =
        warm_build_ and not imported_cache_->strict_tie_order and not parameter_.cng_reverse and
        not parameter_.adaptive_pruning and
        (reusable_count_ != count or imported_cache_->SourceIdCount() != count);
    if (source_ids_ == nullptr or (not check_reachability and exported_cache_ == nullptr)) {
        return;
    }
    constexpr uint32_t missing = std::numeric_limits<uint32_t>::max();
    const uint64_t graph_cap = graph_->MaxCapacity();
    const bool use_identity = ids_is_identity_;
    const bool need_local_lookup = not use_identity;
    const bool use_dense = need_local_lookup and
                           graph_cap <= checked_product(std::max<uint64_t>(count, 1), 4, "id");
    Vector<uint32_t> dense_local_ids(allocator_);
    Vector<std::pair<InnerIdType, uint32_t>> sorted_local_ids(allocator_);
    if (use_dense) {
        dense_local_ids.assign(graph_cap, missing);
        parallel_for(count, 256, [&](uint64_t begin, uint64_t end) {
            for (uint64_t source = begin; source < end; ++source) {
                dense_local_ids[ids_[source]] = static_cast<uint32_t>(source);
            }
        });
    } else if (need_local_lookup and not ids_are_strictly_increasing_) {
        sorted_local_ids.resize(count);
        for (uint64_t source = 0; source < count; ++source) {
            sorted_local_ids[source] = {ids_[source], static_cast<uint32_t>(source)};
        }
        std::sort(sorted_local_ids.begin(),
                  sorted_local_ids.end(),
                  [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    }
    auto lookup_local_id = [&](InnerIdType neighbor) -> uint32_t {
        if (use_identity) {
            return static_cast<uint32_t>(neighbor);
        }
        if (use_dense) {
            require_argument(neighbor < dense_local_ids.size(),
                             "PiPNN neighbor exceeds local ID map capacity");
            const uint32_t target = dense_local_ids[neighbor];
            require_argument(target != missing, "PiPNN neighbor is missing from local IDs");
            return target;
        }
        if (ids_are_strictly_increasing_) {
            const auto it = std::lower_bound(ids_.begin(), ids_.end(), neighbor);
            require_argument(it != ids_.end() and *it == neighbor,
                             "PiPNN neighbor is missing from sorted IDs");
            return static_cast<uint32_t>(it - ids_.begin());
        }
        const auto it = std::lower_bound(
            sorted_local_ids.begin(),
            sorted_local_ids.end(),
            neighbor,
            [](const auto& item, InnerIdType value) { return item.first < value; });
        require_argument(it != sorted_local_ids.end() and it->first == neighbor,
                         "PiPNN neighbor is missing from local IDs");
        return it->second;
    };

    if (check_reachability) {
        bridge_unreachable_rows(lookup_local_id);
    }
    if (exported_cache_ == nullptr) {
        return;
    }
    auto snapshot = std::make_shared<PiPNNBuildCache>(allocator_);
    snapshot->policy = cache_policy();
    snapshot->fingerprints = std::move(fingerprints_);
    snapshot->source_id_offsets.resize(count + 1, 0);
    snapshot->inner_ids.resize(count);
    snapshot->offsets.resize(count + 1, 0);
    snapshot->graph_offsets.resize(count + 1, 0);
    const bool capture_cng_final = parameter_.cng_reverse;
    const bool has_cng_forward =
        parameter_.cng_reverse and cng_forward_offsets_.size() == count + 1;
    const bool reuse_cached_cng_forward =
        parameter_.cng_reverse and not has_cng_forward and warm_build_ and reuse_graph_ and
        imported_cache_ != nullptr and
        imported_cache_->graph_offsets.size() == old_to_new_.size() + 1;
    if (capture_cng_final) {
        snapshot->has_cng_final = true;
        snapshot->cng_final_offsets.resize(count + 1, 0);
    }

    parallel_for(count, 256, [&](uint64_t begin, uint64_t end) {
        for (uint64_t source = begin; source < end; ++source) {
            snapshot->source_id_offsets[source + 1] = source_ids_[source].size();
            snapshot->inner_ids[source] = ids_[source];
            uint64_t cand_count = 0;
            if (warm_build_ and reuse_graph_ and seeded_rows_[source] == 0) {
                cand_count = surviving_counts_[source];
            } else if (not reservoir_states_.empty()) {
                cand_count = reservoir_states_[source].size;
            }
            snapshot->offsets[source + 1] = cand_count;
            if (not parameter_.cng_reverse) {
                snapshot->graph_offsets[source + 1] = graph_->GetNeighborSize(ids_[source]);
            } else {
                snapshot->cng_final_offsets[source + 1] = graph_->GetNeighborSize(ids_[source]);
                if (has_cng_forward) {
                    snapshot->graph_offsets[source + 1] =
                        cng_forward_offsets_[source + 1] - cng_forward_offsets_[source];
                } else if (reuse_cached_cng_forward and cached_rows_[source] != 0) {
                    const auto old = new_to_old_[source];
                    snapshot->graph_offsets[source + 1] =
                        imported_cache_->graph_offsets[old + 1] -
                        imported_cache_->graph_offsets[old];
                }
            }
        }
    });
    std::partial_sum(snapshot->source_id_offsets.begin(),
                     snapshot->source_id_offsets.end(),
                     snapshot->source_id_offsets.begin());
    std::partial_sum(snapshot->offsets.begin(), snapshot->offsets.end(), snapshot->offsets.begin());
    std::partial_sum(snapshot->graph_offsets.begin(),
                     snapshot->graph_offsets.end(),
                     snapshot->graph_offsets.begin());
    if (capture_cng_final) {
        std::partial_sum(snapshot->cng_final_offsets.begin(),
                         snapshot->cng_final_offsets.end(),
                         snapshot->cng_final_offsets.begin());
        snapshot->cng_final_targets.resize(snapshot->cng_final_offsets.back());
    }

    snapshot->source_id_bytes.resize(snapshot->source_id_offsets.back());
    snapshot->targets.resize(snapshot->offsets.back());
    snapshot->distances.resize(snapshot->offsets.back());
    snapshot->hashes.resize(snapshot->offsets.back());
    snapshot->graph_targets.resize(snapshot->graph_offsets.back());
    snapshot->graph_distances.resize(snapshot->graph_offsets.back());

    std::atomic<uint64_t> reused_rows{0};
    std::atomic<uint64_t> reused_graph_rows{0};
    std::atomic<uint64_t> certificate_rows{0};
    parallel_for(count, 256, [&](uint64_t begin, uint64_t end) {
        Vector<ReservoirEntry> entries(allocator_);
        Vector<InnerIdType> adjacency(allocator_);
        entries.reserve(reservoir_size_);
        uint64_t local_reused = 0;
        uint64_t local_reused_graph = 0;
        uint64_t local_cert = 0;
        for (uint64_t source = begin; source < end; ++source) {
            const auto& src_id = source_ids_[source];
            if (not src_id.empty()) {
                std::memcpy(snapshot->source_id_bytes.data() + snapshot->source_id_offsets[source],
                            src_id.data(),
                            src_id.size());
            }
            read_reservoir(static_cast<uint32_t>(source), entries);
            std::sort(entries.begin(), entries.end(), [](const auto& lhs, const auto& rhs) {
                return lhs.neighbor < rhs.neighbor;
            });
            const uint64_t cand_base = snapshot->offsets[source];
            for (uint64_t i = 0; i < entries.size(); ++i) {
                snapshot->targets[cand_base + i] = entries[i].neighbor;
                snapshot->distances[cand_base + i] = entries[i].distance;
                snapshot->hashes[cand_base + i] = entries[i].hash;
            }
            if (not parameter_.cng_reverse) {
                graph_->GetNeighbors(ids_[source], adjacency);
                const uint64_t graph_base = snapshot->graph_offsets[source];
                require_argument(
                    graph_base + adjacency.size() == snapshot->graph_offsets[source + 1],
                    "PiPNN graph neighbor count changed during snapshot capture");
                for (uint64_t i = 0; i < adjacency.size(); ++i) {
                    const auto target = lookup_local_id(adjacency[i]);
                    const auto it = std::lower_bound(
                        entries.begin(), entries.end(), target, [](const auto& entry, uint32_t id) {
                            return entry.neighbor < id;
                        });
                    require_argument(it != entries.end() and it->neighbor == target,
                                     "PiPNN final neighbor is absent from the reservoir");
                    snapshot->graph_targets[graph_base + i] = target;
                    snapshot->graph_distances[graph_base + i] = it->distance;
                }
            } else {
                const uint64_t graph_base = snapshot->graph_offsets[source];
                const uint64_t graph_end = snapshot->graph_offsets[source + 1];
                if (has_cng_forward) {
                    const uint64_t f_begin = cng_forward_offsets_[source];
                    for (uint64_t i = 0; i < graph_end - graph_base; ++i) {
                        const auto target = cng_forward_targets_[f_begin + i];
                        const auto it = std::lower_bound(entries.begin(),
                                                         entries.end(),
                                                         target,
                                                         [](const auto& entry, uint32_t id) {
                                                             return entry.neighbor < id;
                                                         });
                        require_argument(it != entries.end() and it->neighbor == target,
                                         "PiPNN CNG forward neighbor is absent from the reservoir");
                        snapshot->graph_targets[graph_base + i] = target;
                        snapshot->graph_distances[graph_base + i] = it->distance;
                    }
                } else if (reuse_cached_cng_forward and cached_rows_[source] != 0) {
                    const auto old = new_to_old_[source];
                    const uint64_t old_base = imported_cache_->graph_offsets[old];
                    for (uint64_t i = 0; i < graph_end - graph_base; ++i) {
                        const auto target =
                            old_to_new_[imported_cache_->graph_targets[old_base + i]];
                        require_argument(target != missing,
                                         "PiPNN cached CNG forward target is missing");
                        snapshot->graph_targets[graph_base + i] = target;
                        snapshot->graph_distances[graph_base + i] =
                            imported_cache_->graph_distances[old_base + i];
                    }
                }
                graph_->GetNeighbors(ids_[source], adjacency);
                const uint64_t cng_base = snapshot->cng_final_offsets[source];
                require_argument(
                    cng_base + adjacency.size() == snapshot->cng_final_offsets[source + 1],
                    "PiPNN CNG final neighbor count changed during snapshot capture");
                for (uint64_t i = 0; i < adjacency.size(); ++i) {
                    snapshot->cng_final_targets[cng_base + i] = lookup_local_id(adjacency[i]);
                }
            }
            if (warm_build_ and cached_rows_[source] != 0) {
                ++local_reused;
                local_reused_graph += reused_graph_rows_[source];
                local_cert += certificate_rows_[source];
            }
        }
        if (local_reused > 0) {
            reused_rows.fetch_add(local_reused, std::memory_order_relaxed);
            reused_graph_rows.fetch_add(local_reused_graph, std::memory_order_relaxed);
            certificate_rows.fetch_add(local_cert, std::memory_order_relaxed);
        }
    });
    snapshot->reused_rows = reused_rows.load(std::memory_order_relaxed);
    snapshot->reused_graph_rows = reused_graph_rows.load(std::memory_order_relaxed);
    snapshot->certificate_rows = certificate_rows.load(std::memory_order_relaxed);
    if (has_build_route_ and not build_leaves_.empty()) {
        snapshot->has_route = true;
        snapshot->route = std::move(build_route_);
        const uint64_t leaf_count = build_leaves_.size();
        snapshot->leaf_offsets.resize(leaf_count + 1, 0);
        for (uint64_t i = 0; i < leaf_count; ++i) {
            snapshot->leaf_offsets[i + 1] = snapshot->leaf_offsets[i] + build_leaves_[i].size();
        }
        snapshot->leaf_members.resize(snapshot->leaf_offsets.back());
        for (uint64_t i = 0; i < leaf_count; ++i) {
            std::copy(build_leaves_[i].begin(),
                      build_leaves_[i].end(),
                      snapshot->leaf_members.begin() +
                          static_cast<int64_t>(snapshot->leaf_offsets[i]));
        }
        snapshot->leaf_reuse_age = std::move(build_leaf_ages_);
        build_leaves_.clear();
        has_build_route_ = false;
    } else if (warm_build_ and imported_cache_ != nullptr and imported_cache_->has_route and
               imported_cache_->leaf_offsets.size() >= 2 and
               imported_cache_->leaf_reuse_age.size() + 1 == imported_cache_->leaf_offsets.size()) {
        // On 100% cache hits (including shrinking subsets) we skipped partitioning; preserve the
        // remapped route using the same leader-survival threshold and subtree pruning as warm
        // partitioning so subsequent partial-overlap builds still reuse it.
        const uint64_t old_leaf_count = imported_cache_->leaf_offsets.size() - 1;
        std::vector<uint32_t> old_leaf_to_new(old_leaf_count, missing);
        std::vector<uint32_t> new_leaf_to_old;
        new_leaf_to_old.reserve(old_leaf_count);
        auto remap_route = [&](auto&& self, const PiPNNRoute& src, PiPNNRoute& dst) -> bool {
            if (src.children.empty()) {
                if (src.leaf >= old_leaf_count) {
                    return false;
                }
                uint32_t mapped_leaf = old_leaf_to_new[src.leaf];
                if (mapped_leaf == missing) {
                    mapped_leaf = static_cast<uint32_t>(new_leaf_to_old.size());
                    old_leaf_to_new[src.leaf] = mapped_leaf;
                    new_leaf_to_old.push_back(src.leaf);
                }
                dst.fanout = 1;
                dst.leaf = mapped_leaf;
                dst.leaders.clear();
                dst.children.clear();
                return true;
            }
            if (src.leaders.empty() or src.leaders.size() != src.children.size()) {
                return false;
            }
            dst.leaders.clear();
            dst.children.clear();
            dst.leaders.reserve(src.leaders.size());
            dst.children.reserve(src.children.size());
            for (uint64_t i = 0; i < src.leaders.size(); ++i) {
                const uint32_t mapped = old_to_new_[src.leaders[i]];
                if (mapped == missing) {
                    continue;
                }
                PiPNNRoute child_dst;
                const auto checkpoint = new_leaf_to_old.size();
                if (not self(self, src.children[i], child_dst)) {
                    // A rejected subtree must not leave unreachable leaf memberships.
                    while (new_leaf_to_old.size() > checkpoint) {
                        old_leaf_to_new[new_leaf_to_old.back()] = missing;
                        new_leaf_to_old.pop_back();
                    }
                    continue;
                }
                dst.leaders.push_back(mapped);
                dst.children.emplace_back(std::move(child_dst));
            }
            const uint64_t min_required = std::min<uint64_t>(2, src.fanout);
            if (dst.leaders.size() < min_required or
                dst.leaders.size() * 100 < src.leaders.size() * MIN_ROUTE_LEADER_SURVIVAL_PERCENT) {
                return false;
            }
            dst.fanout = static_cast<uint32_t>(
                std::min<uint64_t>(src.fanout, static_cast<uint64_t>(dst.leaders.size())));
            dst.leaf = UINT32_MAX;
            return true;
        };
        PiPNNRoute remapped_route;
        const bool wants_overlap = not parameter_.fanout.empty() and parameter_.fanout.front() > 1;
        if (remap_route(remap_route, imported_cache_->route, remapped_route) and
            not new_leaf_to_old.empty() and
            (remapped_route.children.empty() or not wants_overlap or remapped_route.fanout >= 2)) {
            const uint64_t leaf_count = new_leaf_to_old.size();
            snapshot->has_route = true;
            snapshot->route = std::move(remapped_route);
            snapshot->leaf_offsets.resize(leaf_count + 1, 0);
            snapshot->leaf_members.reserve(imported_cache_->leaf_members.size());
            snapshot->leaf_reuse_age.resize(leaf_count, 0);
            for (uint64_t nl = 0; nl < leaf_count; ++nl) {
                const uint32_t ol = new_leaf_to_old[nl];
                const uint64_t old_begin = imported_cache_->leaf_offsets[ol];
                const uint64_t old_end = imported_cache_->leaf_offsets[ol + 1];
                const uint64_t old_size = old_end - old_begin;
                const uint64_t new_begin = snapshot->leaf_members.size();
                for (uint64_t p = old_begin; p < old_end; ++p) {
                    const uint32_t mapped = old_to_new_[imported_cache_->leaf_members[p]];
                    if (mapped != missing) {
                        snapshot->leaf_members.push_back(mapped);
                    }
                }
                const uint64_t new_size = snapshot->leaf_members.size() - new_begin;
                snapshot->leaf_offsets[nl + 1] = snapshot->leaf_members.size();
                const uint16_t old_age = imported_cache_->leaf_reuse_age[ol];
                snapshot->leaf_reuse_age[nl] =
                    new_size < old_size ? std::min<uint32_t>(old_age + 1, MAX_LEAF_REUSE_AGE)
                                        : old_age;
            }
        }
    }
    snapshot->reuse_mask = std::move(cached_rows_);
    *exported_cache_ = std::move(snapshot);
}

void
PiPNNPipeline::build_missing_leaf(const Leaf& leaf) {
    if (leaf.size() <= 1) {
        return;
    }
    const uint64_t requested =
        leaf.size() < parameter_.min_leaf_size
            ? std::max(parameter_.leaf_neighbor_count, MIN_UNDERSIZED_LEAF_NEIGHBOR_COUNT)
            : parameter_.leaf_neighbor_count;
    const uint64_t k = std::min<uint64_t>(requested, leaf.size() - 1);
    Vector<uint32_t> ordered(allocator_);
    ordered.reserve(leaf.size());
    for (const auto source : leaf) {
        if (cached_rows_[source] == 0) {
            ordered.push_back(source);
        }
    }
    const uint64_t missing_count = ordered.size();
    if (missing_count == 0) {
        return;
    }
    if (missing_count == leaf.size()) {
        build_leaf(leaf);
        return;
    }
    for (const auto source : leaf) {
        if (cached_rows_[source] != 0) {
            ordered.push_back(source);
        }
    }
    if (use_sq8_local_ or build_codes_ != nullptr) {
        Vector<std::pair<float, uint32_t>> nearest(allocator_);
        nearest.reserve(k);
        for (uint64_t row = 0; row < missing_count; ++row) {
            const auto source = ordered[row];
            const auto source_id = ids_[source];
            const auto less = [&](const auto& lhs, const auto& rhs) {
                if (lhs.first != rhs.first) {
                    return lhs.first < rhs.first;
                }
                const auto lhs_gap = id_gap(source_id, ids_[lhs.second]);
                const auto rhs_gap = id_gap(source_id, ids_[rhs.second]);
                if (lhs_gap != rhs_gap) {
                    return lhs_gap < rhs_gap;
                }
                return ids_[lhs.second] < ids_[rhs.second];
            };
            nearest.clear();
            bool has_best_cached = false;
            std::pair<float, uint32_t> best_cached{0.0F, 0};
            for (uint64_t column = 0; column < leaf.size(); ++column) {
                if (column == row) {
                    continue;
                }
                const auto target = ordered[column];
                const auto candidate = std::make_pair(pair_distance(source, target), target);
                if (column >= missing_count) {
                    if (not has_best_cached or less(candidate, best_cached)) {
                        best_cached = candidate;
                        has_best_cached = true;
                    }
                }
                if (nearest.size() < k) {
                    nearest.push_back(candidate);
                    std::push_heap(nearest.begin(), nearest.end(), less);
                } else if (less(candidate, nearest.front())) {
                    std::pop_heap(nearest.begin(), nearest.end(), less);
                    nearest.back() = candidate;
                    std::push_heap(nearest.begin(), nearest.end(), less);
                }
            }
            std::sort(nearest.begin(), nearest.end(), less);
            bool bridged_to_cached = false;
            for (const auto& [distance, target] : nearest) {
                if (cached_rows_[target] != 0) {
                    bridged_to_cached = true;
                }
                insert_pair(source, target, distance);
            }
            if (has_best_cached and not bridged_to_cached) {
                insert_pair(source, best_cached.second, best_cached.first);
            }
        }
        return;
    }
    // Pack missing rows first and cached rows second when falling back to Sgemm;
    // for small FP32 missing counts, compute batched dot products zero-copy via SIMD.
    constexpr uint64_t small_missing_threshold = 16;
    constexpr uint64_t stack_dots_capacity = 2048;
    const uint64_t dot_count = checked_product(missing_count, leaf.size(), "cache dots");
    std::array<float, stack_dots_capacity> small_dots;
    Vector<float> heap_dots(allocator_);
    float* dot_data = small_dots.data();
    if (dot_count > stack_dots_capacity) {
        heap_dots.resize(dot_count);
        dot_data = heap_dots.data();
    }
    if (not native_half() and missing_count <= small_missing_threshold) {
        std::array<const float*, small_missing_threshold> missing_ptrs{};
        for (uint64_t row = 0; row < missing_count; ++row) {
            missing_ptrs[row] = vector_by_local_id(ordered[row]);
        }
        uint64_t column = 0;
        for (; column + 4 <= leaf.size(); column += 4) {
            const float* t0 = vector_by_local_id(ordered[column + 0]);
            const float* t1 = vector_by_local_id(ordered[column + 1]);
            const float* t2 = vector_by_local_id(ordered[column + 2]);
            const float* t3 = vector_by_local_id(ordered[column + 3]);
            for (uint64_t row = 0; row < missing_count; ++row) {
                float d0 = 0.0F;
                float d1 = 0.0F;
                float d2 = 0.0F;
                float d3 = 0.0F;
                FP32ComputeIPBatch4(missing_ptrs[row], dimensions_, t0, t1, t2, t3, d0, d1, d2, d3);
                float* out = dot_data + row * leaf.size() + column;
                out[0] = d0;
                out[1] = d1;
                out[2] = d2;
                out[3] = d3;
            }
        }
        for (; column < leaf.size(); ++column) {
            const float* target = vector_by_local_id(ordered[column]);
            for (uint64_t row = 0; row < missing_count; ++row) {
                dot_data[row * leaf.size() + column] =
                    FP32ComputeIP(missing_ptrs[row], target, dimensions_);
            }
        }
    } else {
        UninitializedFloatBuffer points(
            checked_product(leaf.size(), dimensions_, "cache points"), allocator_, "cache points");
        for (uint64_t i = 0; i < leaf.size(); ++i) {
            gather_row(ordered[i], points.Data(), i);
        }
        BlasFunction::Sgemm(BlasFunction::RowMajor,
                            BlasFunction::NoTrans,
                            BlasFunction::Trans,
                            static_cast<int32_t>(missing_count),
                            static_cast<int32_t>(leaf.size()),
                            static_cast<int32_t>(dimensions_),
                            1.0F,
                            points.Data(),
                            static_cast<int32_t>(dimensions_),
                            points.Data(),
                            static_cast<int32_t>(dimensions_),
                            0.0F,
                            dot_data,
                            static_cast<int32_t>(leaf.size()));
    }

    Vector<std::pair<float, uint32_t>> nearest(allocator_);
    if (k > SMALL_TOP_K_LIMIT) {
        nearest.reserve(k);
    }
    std::array<std::pair<float, uint32_t>, SMALL_TOP_K_LIMIT> small_nearest;
    for (uint64_t row = 0; row < missing_count; ++row) {
        const auto source = ordered[row];
        const auto source_id = ids_[source];
        const auto less = [&](const auto& lhs, const auto& rhs) {
            if (lhs.first != rhs.first) {
                return lhs.first < rhs.first;
            }
            const auto lhs_gap = id_gap(source_id, ids_[lhs.second]);
            const auto rhs_gap = id_gap(source_id, ids_[rhs.second]);
            if (lhs_gap != rhs_gap) {
                return lhs_gap < rhs_gap;
            }
            return ids_[lhs.second] < ids_[rhs.second];
        };
        const float* dot_row = dot_data + row * leaf.size();
        bool has_best_cached = false;
        std::pair<float, uint32_t> best_cached{0.0F, 0};
        if (k <= SMALL_TOP_K_LIMIT) {
            uint64_t retained = 0;
            float worst_distance = std::numeric_limits<float>::infinity();
            for (uint64_t column = 0; column < leaf.size(); ++column) {
                if (column == row) {
                    continue;
                }
                const auto target = ordered[column];
                const float distance = distance_from_dot(source, target, dot_row[column]);
                const auto candidate = std::make_pair(distance, target);
                if (column >= missing_count) {
                    if (not has_best_cached or less(candidate, best_cached)) {
                        best_cached = candidate;
                        has_best_cached = true;
                    }
                }
                if (retained < k) {
                    uint64_t pos = retained;
                    while (pos > 0 and less(candidate, small_nearest[pos - 1])) {
                        small_nearest[pos] = small_nearest[pos - 1];
                        --pos;
                    }
                    small_nearest[pos] = candidate;
                    ++retained;
                    if (retained == k) {
                        worst_distance = small_nearest[k - 1].first;
                    }
                } else if (distance <= worst_distance and less(candidate, small_nearest[k - 1])) {
                    uint64_t pos = k - 1;
                    while (pos > 0 and less(candidate, small_nearest[pos - 1])) {
                        small_nearest[pos] = small_nearest[pos - 1];
                        --pos;
                    }
                    small_nearest[pos] = candidate;
                    worst_distance = small_nearest[k - 1].first;
                }
            }
            bool bridged_to_cached = false;
            for (uint64_t i = 0; i < retained; ++i) {
                const auto& [distance, target] = small_nearest[i];
                if (cached_rows_[target] != 0) {
                    bridged_to_cached = true;
                }
                insert_pair(source, target, distance);
            }
            if (has_best_cached and not bridged_to_cached) {
                insert_pair(source, best_cached.second, best_cached.first);
            }
        } else {
            nearest.clear();
            for (uint64_t column = 0; column < leaf.size(); ++column) {
                if (column == row) {
                    continue;
                }
                const auto target = ordered[column];
                const float distance = distance_from_dot(source, target, dot_row[column]);
                const auto candidate = std::make_pair(distance, target);
                if (column >= missing_count) {
                    if (not has_best_cached or less(candidate, best_cached)) {
                        best_cached = candidate;
                        has_best_cached = true;
                    }
                }
                if (nearest.size() < k) {
                    nearest.push_back(candidate);
                    std::push_heap(nearest.begin(), nearest.end(), less);
                } else if (distance <= nearest.front().first and less(candidate, nearest.front())) {
                    std::pop_heap(nearest.begin(), nearest.end(), less);
                    nearest.back() = candidate;
                    std::push_heap(nearest.begin(), nearest.end(), less);
                }
            }
            std::sort(nearest.begin(), nearest.end(), less);
            bool bridged_to_cached = false;
            for (const auto& [distance, target] : nearest) {
                if (cached_rows_[target] != 0) {
                    bridged_to_cached = true;
                }
                insert_pair(source, target, distance);
            }
            if (has_best_cached and not bridged_to_cached) {
                insert_pair(source, best_cached.second, best_cached.first);
            }
        }
    }
}

void
PiPNNPipeline::update_ids_identity() {
    if (ids_.empty()) {
        ids_are_strictly_increasing_ = false;
        ids_is_identity_ = false;
        return;
    }
    ids_are_strictly_increasing_ =
        std::adjacent_find(ids_.begin(), ids_.end(), [](InnerIdType lhs, InnerIdType rhs) {
            return lhs >= rhs;
        }) == ids_.end();
    ids_is_identity_ = ids_are_strictly_increasing_ and ids_.front() == 0 and
                       ids_.back() == static_cast<InnerIdType>(ids_.size() - 1);
}

void
PiPNNPipeline::validate_build_input() const {
    require_argument(ids_.size() == (native_half() ? half_rows_->size() : rows_.size()),
                     "PiPNN IDs and rows must have equal sizes");
    require_argument(ids_.size() <= std::numeric_limits<uint32_t>::max(),
                     "PiPNN point count exceeds the local ID limit");
    if (ids_.empty()) {
        return;
    }

    const uint64_t graph_capacity = graph_->MaxCapacity();
    UnorderedSet<InnerIdType> seen_ids(allocator_);
    if (not ids_are_strictly_increasing_) {
        seen_ids.reserve(ids_.size());
        for (uint64_t local_id = 0; local_id < ids_.size(); ++local_id) {
            const auto id = ids_[local_id];
            require_argument(id < graph_capacity, "PiPNN input ID is outside the graph capacity");
            require_argument(seen_ids.emplace(id).second, "PiPNN input IDs must be unique");
            require_argument(native_half()
                                 ? half_row(static_cast<uint32_t>(local_id)) != nullptr
                                 : vector_by_local_id(static_cast<uint32_t>(local_id)) != nullptr,
                             "PiPNN input rows must not be null");
        }
    } else {
        parallel_for(ids_.size(), 256, [&](uint64_t begin, uint64_t end) {
            for (uint64_t local_id = begin; local_id < end; ++local_id) {
                require_argument(ids_[local_id] < graph_capacity,
                                 "PiPNN input ID is outside the graph capacity");
                require_argument(
                    native_half() ? half_row(static_cast<uint32_t>(local_id)) != nullptr
                                  : vector_by_local_id(static_cast<uint32_t>(local_id)) != nullptr,
                    "PiPNN input rows must not be null");
            }
        });
    }
}

void
PiPNNPipeline::prepare_build_reservoirs(bool allow_sq8_local, bool lazy_paged) {
    if (ids_.empty()) {
        return;
    }
    res_stride_ = ((reservoir_size_ + 31ULL) / 32ULL) * 32ULL;
    res_block_bytes_ = checked_product(res_stride_, 8ULL, "reservoir block bytes");
    reservoir_states_.resize(ids_.size());
    if (lazy_paged) {
        paged_reservoirs_.Init(ids_.size(), res_block_bytes_);
    } else {
        const uint64_t reservoir_bytes =
            checked_product(ids_.size(), res_block_bytes_, "reservoir");
        res_storage_.Allocate(reservoir_bytes, allocator_, "reservoir storage");
        parallel_for(ids_.size(), 4096, [&](uint64_t begin, uint64_t end) {
            std::memset(res_storage_.Data() + begin * res_block_bytes_,
                        0,
                        (end - begin) * res_block_bytes_);
        });
    }
    if (thread_pool_ != nullptr and thread_count_ > 1) {
        spinlocks_.Init(ids_.size(), allocator_);
    }

    use_sq8_local_ = allow_sq8_local and
                     (parameter_.build_quantization_type == QUANTIZATION_TYPE_VALUE_SQ8_LOCAL);
    if (use_sq8_local_) {
        q_dim_pad4_ = (dimensions_ + 3ULL) & ~3ULL;
        q_stride_ = (dimensions_ + 63ULL) & ~63ULL;
        const uint64_t q_total = checked_product(ids_.size(), q_stride_, "quantized vectors");
        q_data_u8_.Allocate(q_total, allocator_, "quantized vectors");
        q_meta_.Allocate(ids_.size(), allocator_, "quantized metadata");
    }
}

void
PiPNNPipeline::prepare_sketches(PiPNNProjectionState* state,
                                size_t start,
                                std::span<const float* const> batch,
                                bool compute_norms,
                                bool compute_sketches,
                                bool compute_fingerprints) {
    const auto total = batch.empty() ? ids_.size() : start + batch.size();
    const uint64_t plane_values =
        checked_product(parameter_.hash_plane_count, dimensions_, "hyperplane");
    if (state == nullptr and build_hyperplanes_.empty()) {
        prepare_hyperplanes();
    }
    auto& hyperplanes = (state != nullptr) ? state->planes : build_hyperplanes_;
    if (state != nullptr) {
        sketches_rows_ = &state->projections;
        norms_rows_ = &state->norms;
    }
    if (state != nullptr and start == 0) {
        if (shared_sketches_ != nullptr) {
            hyperplanes = shared_sketches_->planes;
        } else if (hyperplanes.empty()) {
            hyperplanes.resize(plane_values);
            std::mt19937_64 random(42);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            for (auto& value : hyperplanes) {
                value = normal(random);
            }
        }
        require_argument(hyperplanes.size() == plane_values, "bad PiPNN projection plane shape");
        hyperplane_signature_ = 14695981039346656037ULL;
        for (const auto value : hyperplanes) {
            hyperplane_signature_ ^= BitCast<uint32_t>(value);
            hyperplane_signature_ *= 1099511628211ULL;
        }
    }

    if (state != nullptr) {
        sketches_rows_->Resize(total, parameter_.hash_plane_count, allocator_);
        if (metric_ != MetricType::METRIC_TYPE_IP) {
            norms_rows_->Resize(total, 1, allocator_);
        }
        parallel_for(total - start, 64, [&](uint64_t begin, uint64_t end) {
            for (uint64_t local_id = start + begin; local_id < start + end; ++local_id) {
                const auto lid = static_cast<uint32_t>(local_id);
                auto* sketch = sketches_rows_->Row(lid);
                if (shared_sketches_ != nullptr) {
                    const auto id = ids_[local_id];
                    std::copy_n(
                        shared_sketches_->projections.Row(id), parameter_.hash_plane_count, sketch);
                    if (metric_ != MetricType::METRIC_TYPE_IP) {
                        norms_rows_->Scalar(lid) = shared_sketches_->norms.Row(id)[0];
                    }
                    continue;
                }
                const float* vector = native_half() ? nullptr
                                                    : (batch.empty() ? vector_by_local_id(lid)
                                                                     : batch[local_id - start]);
                if (metric_ != MetricType::METRIC_TYPE_IP) {
                    const float norm = native_half()
                                           ? pipnn_half::Preparation(
                                                 half_row(lid), nullptr, dimensions_, half_format())
                                           : FP32ComputeIP(vector, vector, dimensions_);
                    if (metric_ == MetricType::METRIC_TYPE_COSINE) {
                        const float length = std::sqrt(std::max(0.0F, norm));
                        norms_rows_->Scalar(lid) =
                            length > 0.0F and std::isfinite(length) ? 1.0F / length : 0.0F;
                    } else {
                        norms_rows_->Scalar(lid) = norm;
                    }
                }
                for (uint64_t plane = 0; plane < parameter_.hash_plane_count; ++plane) {
                    const auto* hyperplane = hyperplanes.data() + plane * dimensions_;
                    float dot = native_half()
                                    ? pipnn_half::Preparation(
                                          half_row(lid), hyperplane, dimensions_, half_format())
                                    : FP32ComputeIP(vector, hyperplane, dimensions_);
                    if (metric_ == MetricType::METRIC_TYPE_COSINE) {
                        dot *= norms_rows_->Scalar(lid);
                    }
                    sketch[plane] = dot;
                }
            }
        });
        return;
    }

    if (build_codes_ != nullptr) {
        if (rq_rows_.size() != ids_.size()) {
            rq_rows_.resize(ids_.size());
            parallel_for(ids_.size(), 256, [&](uint64_t begin, uint64_t end) {
                for (auto i = begin; i < end; ++i) {
                    rq_rows_[i] = build_codes_->GetRaBitQBuildRow(ids_[i]);
                }
            });
        }
        if (compute_sketches and sketches_u16_.Data() == nullptr) {
            sketches_u16_.Allocate(
                checked_product(ids_.size(), SKETCH_STRIDE, "sketch"),
                allocator_,
                "RaBitQ sketches");
        }
        if (compute_sketches or compute_fingerprints) {
            parallel_for(ids_.size(), 256, [&](uint64_t begin, uint64_t end) {
                Vector<float> rotated(compute_sketches ? dimensions_ : 0, allocator_);
                for (auto i = begin; i < end; ++i) {
                    if (compute_fingerprints) {
                        fingerprints_[i] = fingerprint(static_cast<uint32_t>(i));
                    }
                    if (not compute_sketches) {
                        continue;
                    }
                    const auto& row = rq_rows_[i];
                    const float scale =
                        row.fused != nullptr
                            ? row.fused->scale
                            : (row.code_norm > 0.F ? row.norm / row.code_norm : 0.F);
                    for (uint64_t d = 0; d < dimensions_; ++d) {
                        rotated[d] =
                            row.centroid[d] + scale * (static_cast<float>(row.code[d]) - 127.5F);
                    }
                    const float inv = metric_ == MetricType::METRIC_TYPE_COSINE
                                          ? (row.raw_norm > 0.F ? 1.F / row.raw_norm : 0.F)
                                          : 1.F;
                    float projection[SKETCH_STRIDE]{};
                    for (uint64_t p = 0; p < parameter_.hash_plane_count; ++p) {
                        projection[p] = inv * FP32ComputeIP(rotated.data(),
                                                            hyperplanes.data() + p * dimensions_,
                                                            dimensions_);
                    }
                    pipnn_simd::convert_sketch_row_to_u16(
                        projection, sketches_u16_.Data() + i * SKETCH_STRIDE);
                }
            });
        }
        return;
    }
    if (compute_norms and metric_ != MetricType::METRIC_TYPE_IP and
        build_norms_.Data() == nullptr) {
        build_norms_.Allocate(ids_.size(), allocator_, "norms");
    }
    if (compute_sketches) {
        const uint64_t sketch_values = checked_product(ids_.size(), SKETCH_STRIDE, "sketch");
        if (use_sq8_local_) {
            sketches_u16_.Allocate(sketch_values, allocator_, "sketches u16");
        } else {
            build_sketches_.Allocate(sketch_values, allocator_, "sketches");
        }
    }

    const auto mkind = metric_kind();
    const auto& simd = pipnn_simd::get_dispatch();
    const auto prepare_rows = [&](uint64_t begin,
                                  uint64_t end,
                                  const float* window,
                                  uint64_t window_begin) {
        Vector<float> decoded_half(allocator_);
        if (native_half() and use_sq8_local_) {
            decoded_half.resize(dimensions_);
        }
        for (uint64_t local_id = begin; local_id < end; ++local_id) {
            const auto lid = static_cast<uint32_t>(local_id);
            const float* vector =
                native_half()
                    ? nullptr
                    : (window == nullptr ? vector_by_local_id(lid)
                                         : window + (local_id - window_begin) * dimensions_);
            if (compute_fingerprints) {
                fingerprints_[local_id] = fingerprint(lid);
            }
            float pre_scale = 1.0F;
            if (compute_norms and metric_ != MetricType::METRIC_TYPE_IP) {
                const float norm = native_half()
                                       ? pipnn_half::Preparation(
                                             half_row(lid), nullptr, dimensions_, half_format())
                                       : FP32ComputeIP(vector, vector, dimensions_);
                if (metric_ == MetricType::METRIC_TYPE_COSINE) {
                    const float length = std::sqrt(std::max(0.0F, norm));
                    pre_scale = length > 0.0F and std::isfinite(length) ? 1.0F / length : 0.0F;
                    build_norms_.Data()[local_id] = pre_scale;
                } else {
                    build_norms_.Data()[local_id] = norm;
                }
            } else if (metric_ == MetricType::METRIC_TYPE_COSINE and
                       build_norms_.Data() != nullptr) {
                pre_scale = build_norms_.Data()[local_id];
            }
            if (compute_sketches) {
                float tmp_sk[SKETCH_STRIDE];
                float* sketch_dst =
                    use_sq8_local_ ? tmp_sk : (build_sketches_.Data() + local_id * SKETCH_STRIDE);
                if (native_half()) {
                    for (uint64_t plane = 0; plane < parameter_.hash_plane_count; ++plane) {
                        const auto* hyperplane = hyperplanes.data() + plane * dimensions_;
                        float dot = pipnn_half::Preparation(
                            half_row(lid), hyperplane, dimensions_, half_format());
                        if (metric_ == MetricType::METRIC_TYPE_COSINE) {
                            dot *= pre_scale;
                        }
                        sketch_dst[plane] = dot;
                    }
                } else {
                    uint64_t plane = 0;
                    for (; plane + 4 <= parameter_.hash_plane_count; plane += 4) {
                        float d0 = 0.0F;
                        float d1 = 0.0F;
                        float d2 = 0.0F;
                        float d3 = 0.0F;
                        FP32ComputeIPBatch4(vector,
                                            dimensions_,
                                            hyperplanes.data() + (plane + 0) * dimensions_,
                                            hyperplanes.data() + (plane + 1) * dimensions_,
                                            hyperplanes.data() + (plane + 2) * dimensions_,
                                            hyperplanes.data() + (plane + 3) * dimensions_,
                                            d0,
                                            d1,
                                            d2,
                                            d3);
                        if (metric_ == MetricType::METRIC_TYPE_COSINE) {
                            d0 *= pre_scale;
                            d1 *= pre_scale;
                            d2 *= pre_scale;
                            d3 *= pre_scale;
                        }
                        sketch_dst[plane + 0] = d0;
                        sketch_dst[plane + 1] = d1;
                        sketch_dst[plane + 2] = d2;
                        sketch_dst[plane + 3] = d3;
                    }
                    for (; plane < parameter_.hash_plane_count; ++plane) {
                        float dot = FP32ComputeIP(
                            vector, hyperplanes.data() + plane * dimensions_, dimensions_);
                        if (metric_ == MetricType::METRIC_TYPE_COSINE) {
                            dot *= pre_scale;
                        }
                        sketch_dst[plane] = dot;
                    }
                }
                for (uint64_t plane = parameter_.hash_plane_count; plane < SKETCH_STRIDE; ++plane) {
                    sketch_dst[plane] = 0.0F;
                }
                if (use_sq8_local_) {
                    pipnn_simd::convert_sketch_row_to_u16(
                        tmp_sk, sketches_u16_.Data() + local_id * SKETCH_STRIDE);
                }
            }
            if (use_sq8_local_) {
                const float* quant_src = nullptr;
                if (native_half()) {
                    pipnn_half::DecodeRow(
                        half_row(lid), decoded_half.data(), dimensions_, half_format());
                    quant_src = decoded_half.data();
                } else {
                    quant_src = vector;
                }
                simd.quantize_row_sq8_local(quant_src,
                                            dimensions_,
                                            q_stride_,
                                            pre_scale,
                                            mkind,
                                            q_data_u8_.Data() + local_id * q_stride_,
                                            q_meta_.Data()[local_id]);
            }
        }
    };
    if (not observe_row_) {
        parallel_for(ids_.size(), 256, [&](uint64_t begin, uint64_t end) {
            prepare_rows(begin, end, nullptr, 0);
        });
        return;
    }
    require_argument(use_sq8_local_ and not native_half(),
                     "ordered PiPNN row observation requires FP32 sq8_local");
    // Read source rows once in physical order. Parallel preparation borrows only
    // this bounded window; the observer sees exact FP32 values in row order.
    const uint64_t window_rows = PiPNNGraphBuilder::ObservationWindowRows(ids_.size(), dimensions_);
    Vector<float> window(window_rows * dimensions_, allocator_);
    for (uint64_t first = 0; first < ids_.size(); first += window_rows) {
        const auto count = std::min<uint64_t>(window_rows, ids_.size() - first);
        for (uint64_t row = 0; row < count; ++row) {
            auto* dst = window.data() + row * dimensions_;
            std::copy_n(rows_[first + row], dimensions_, dst);
            observe_row_(first + row, dst);
        }
        parallel_for(count, 256, [&](uint64_t begin, uint64_t end) {
            prepare_rows(first + begin, first + end, window.data(), first);
        });
    }
}

void
PiPNNPipeline::prepare_active_sketches(const Vector<uint8_t>& active_mask) {
    bool any_active = false;
    for (const auto flag : active_mask) {
        if (flag != 0) {
            any_active = true;
            break;
        }
    }
    if (not any_active) {
        return;
    }
    if (build_hyperplanes_.empty()) {
        prepare_hyperplanes();
    }
    const auto& hyperplanes = build_hyperplanes_;
    const uint64_t sketch_values = checked_product(ids_.size(), SKETCH_STRIDE, "sketch");
    if (build_codes_ != nullptr) {
        if (sketches_u16_.Data() == nullptr) {
            sketches_u16_.Allocate(sketch_values, allocator_, "RaBitQ sketches");
        }
        parallel_for(ids_.size(), 256, [&](uint64_t begin, uint64_t end) {
            Vector<float> rotated(dimensions_, allocator_);
            for (uint64_t i = begin; i < end; ++i) {
                if (active_mask[i] == 0) {
                    continue;
                }
                const auto& row = rq_rows_[i];
                const float scale =
                    row.fused != nullptr
                        ? row.fused->scale
                        : (row.code_norm > 0.F ? row.norm / row.code_norm : 0.F);
                for (uint64_t d = 0; d < dimensions_; ++d) {
                    rotated[d] =
                        row.centroid[d] + scale * (static_cast<float>(row.code[d]) - 127.5F);
                }
                const float inv = metric_ == MetricType::METRIC_TYPE_COSINE
                                      ? (row.raw_norm > 0.F ? 1.F / row.raw_norm : 0.F)
                                      : 1.F;
                float projection[SKETCH_STRIDE]{};
                for (uint64_t p = 0; p < parameter_.hash_plane_count; ++p) {
                    projection[p] = inv * FP32ComputeIP(rotated.data(),
                                                        hyperplanes.data() + p * dimensions_,
                                                        dimensions_);
                }
                pipnn_simd::convert_sketch_row_to_u16(
                    projection, sketches_u16_.Data() + i * SKETCH_STRIDE);
            }
        });
        return;
    }
    if (use_sq8_local_) {
        if (sketches_u16_.Data() == nullptr) {
            sketches_u16_.Allocate(sketch_values, allocator_, "sketches u16");
        }
    } else if (build_sketches_.Data() == nullptr) {
        build_sketches_.Allocate(sketch_values, allocator_, "sketches");
    }
    parallel_for(ids_.size(), 256, [&](uint64_t begin, uint64_t end) {
        for (uint64_t local_id = begin; local_id < end; ++local_id) {
            if (active_mask[local_id] == 0) {
                continue;
            }
            const auto lid = static_cast<uint32_t>(local_id);
            float pre_scale = 1.0F;
            if (metric_ == MetricType::METRIC_TYPE_COSINE and build_norms_.Data() != nullptr) {
                pre_scale = build_norms_.Data()[local_id];
            }
            float tmp_sk[SKETCH_STRIDE];
            float* sketch_dst =
                use_sq8_local_ ? tmp_sk : (build_sketches_.Data() + local_id * SKETCH_STRIDE);
            if (native_half()) {
                for (uint64_t plane = 0; plane < parameter_.hash_plane_count; ++plane) {
                    const auto* hyperplane = hyperplanes.data() + plane * dimensions_;
                    float dot = pipnn_half::Preparation(
                        half_row(lid), hyperplane, dimensions_, half_format());
                    if (metric_ == MetricType::METRIC_TYPE_COSINE) {
                        dot *= pre_scale;
                    }
                    sketch_dst[plane] = dot;
                }
            } else {
                const float* vector = vector_by_local_id(lid);
                uint64_t plane = 0;
                for (; plane + 4 <= parameter_.hash_plane_count; plane += 4) {
                    float d0 = 0.0F;
                    float d1 = 0.0F;
                    float d2 = 0.0F;
                    float d3 = 0.0F;
                    FP32ComputeIPBatch4(vector,
                                        dimensions_,
                                        hyperplanes.data() + (plane + 0) * dimensions_,
                                        hyperplanes.data() + (plane + 1) * dimensions_,
                                        hyperplanes.data() + (plane + 2) * dimensions_,
                                        hyperplanes.data() + (plane + 3) * dimensions_,
                                        d0,
                                        d1,
                                        d2,
                                        d3);
                    if (metric_ == MetricType::METRIC_TYPE_COSINE) {
                        d0 *= pre_scale;
                        d1 *= pre_scale;
                        d2 *= pre_scale;
                        d3 *= pre_scale;
                    }
                    sketch_dst[plane + 0] = d0;
                    sketch_dst[plane + 1] = d1;
                    sketch_dst[plane + 2] = d2;
                    sketch_dst[plane + 3] = d3;
                }
                for (; plane < parameter_.hash_plane_count; ++plane) {
                    float dot = FP32ComputeIP(
                        vector, hyperplanes.data() + plane * dimensions_, dimensions_);
                    if (metric_ == MetricType::METRIC_TYPE_COSINE) {
                        dot *= pre_scale;
                    }
                    sketch_dst[plane] = dot;
                }
            }
            for (uint64_t plane = parameter_.hash_plane_count; plane < SKETCH_STRIDE; ++plane) {
                sketch_dst[plane] = 0.0F;
            }
            if (use_sq8_local_) {
                pipnn_simd::convert_sketch_row_to_u16(
                    tmp_sk, sketches_u16_.Data() + local_id * SKETCH_STRIDE);
            }
        }
    });
}

void
PiPNNPipeline::assign_leaf_terminals(Leaves& leaves, uint32_t offset) {
    for (uint64_t i = 0; i < leaves.size(); ++i) {
        for (auto* terminal : leaves[i].terminals) {
            terminal->leaf = offset + static_cast<uint32_t>(i);
        }
    }
}

void
PiPNNPipeline::route_points_to_leaves(const PiPNNRoute& root,
                                      const Leaf& points,
                                      std::vector<Leaf>& leaf_additions) const {
    struct NodeBatch {
        const PiPNNRoute* node;
        Leaf group;
    };
    std::vector<NodeBatch> pending;
    auto dispatch = [&](const PiPNNRoute& start, Leaf& group) {
        if (group.empty()) {
            return;
        }
        if (start.children.empty()) {
            if (start.leaf < leaf_additions.size()) {
                auto& target = leaf_additions[start.leaf];
                target.insert(target.end(), group.begin(), group.end());
            }
            return;
        }
        pending.push_back({&start, std::move(group)});
    };
    Leaf initial(allocator_);
    initial.assign(points.begin(), points.end());
    dispatch(root, initial);
    bool is_root = true;
    while (not pending.empty()) {
        std::vector<NodeBatch> layer;
        layer.swap(pending);
        std::vector<Leaves> children(layer.size(), Leaves(allocator_));
        auto assign = [&](uint64_t i, AssignmentMode mode) {
            const auto& [node, group] = layer[i];
            children[i] = assign_to_leaders(group, node->leaders, node->fanout, mode);
        };
        if (is_root) {
            assign(0, AssignmentMode::ROUTE_ROOT);
            is_root = false;
        } else {
            parallel_for(layer.size(), 1, [&](uint64_t begin, uint64_t end) {
                for (uint64_t i = begin; i < end; ++i) {
                    assign(i, AssignmentMode::SERIAL);
                }
            });
        }
        for (uint64_t i = 0; i < layer.size(); ++i) {
            for (uint64_t j = 0; j < children[i].size(); ++j) {
                dispatch(layer[i].node->children[j], children[i][j]);
            }
        }
    }
}

bool
PiPNNPipeline::try_warm_partition(Leaves& out_leaves, Vector<uint8_t>& force_rebuild_leaf) {
    if (imported_cache_ == nullptr or not imported_cache_->has_route or
        imported_cache_->leaf_offsets.size() < 2) {
        return false;
    }
    const auto& cache = *imported_cache_;
    const uint64_t old_leaf_count = cache.leaf_offsets.size() - 1;
    if (cache.leaf_reuse_age.size() != old_leaf_count) {
        return false;
    }
    constexpr uint32_t missing = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> old_leaf_to_new(old_leaf_count, missing);
    std::vector<uint32_t> new_leaf_to_old;
    new_leaf_to_old.reserve(old_leaf_count);

    PiPNNRoute remapped;
    auto remap_node = [&](auto&& self, const PiPNNRoute& src, PiPNNRoute& dst) -> bool {
        if (src.children.empty()) {
            if (src.leaf >= old_leaf_count) {
                return false;
            }
            uint32_t mapped_leaf = old_leaf_to_new[src.leaf];
            if (mapped_leaf == missing) {
                mapped_leaf = static_cast<uint32_t>(new_leaf_to_old.size());
                old_leaf_to_new[src.leaf] = mapped_leaf;
                new_leaf_to_old.push_back(src.leaf);
            }
            dst.fanout = 1;
            dst.leaf = mapped_leaf;
            dst.leaders.clear();
            dst.children.clear();
            return true;
        }
        if (src.leaders.empty() or src.leaders.size() != src.children.size()) {
            return false;
        }
        dst.leaders.clear();
        dst.children.clear();
        dst.leaders.reserve(src.leaders.size());
        dst.children.reserve(src.children.size());
        for (uint64_t i = 0; i < src.leaders.size(); ++i) {
            const uint32_t mapped_leader = old_to_new_[src.leaders[i]];
            if (mapped_leader == missing) {
                continue;
            }
            PiPNNRoute child_dst;
            const auto checkpoint = new_leaf_to_old.size();
            if (not self(self, src.children[i], child_dst)) {
                // A rejected subtree must not leave unreachable leaf memberships.
                while (new_leaf_to_old.size() > checkpoint) {
                    old_leaf_to_new[new_leaf_to_old.back()] = missing;
                    new_leaf_to_old.pop_back();
                }
                continue;
            }
            dst.leaders.push_back(mapped_leader);
            dst.children.emplace_back(std::move(child_dst));
        }
        const uint64_t min_required = std::min<uint64_t>(2, src.fanout);
        if (dst.leaders.size() < min_required or
            dst.leaders.size() * 100 < src.leaders.size() * MIN_ROUTE_LEADER_SURVIVAL_PERCENT) {
            return false;
        }
        dst.fanout = static_cast<uint32_t>(
            std::min<uint64_t>(src.fanout, static_cast<uint64_t>(dst.leaders.size())));
        dst.leaf = UINT32_MAX;
        return true;
    };
    if (not remap_node(remap_node, cache.route, remapped) or new_leaf_to_old.empty()) {
        return false;
    }
    const bool wants_overlap = not parameter_.fanout.empty() and parameter_.fanout.front() > 1;
    if (not remapped.children.empty() and wants_overlap and remapped.fanout < 2) {
        return false;
    }

    const uint64_t surviving_leaf_count = new_leaf_to_old.size();
    Leaves base_leaves(allocator_);
    base_leaves.reserve(surviving_leaf_count);
    std::vector<uint64_t> old_sizes(surviving_leaf_count, 0);
    std::vector<uint64_t> survived_counts(surviving_leaf_count, 0);
    std::vector<uint16_t> old_ages(surviving_leaf_count, 0);
    Vector<uint8_t> covered_cached(ids_.size(), 0, allocator_);
    for (uint64_t nl = 0; nl < surviving_leaf_count; ++nl) {
        const uint32_t ol = new_leaf_to_old[nl];
        const uint64_t begin = cache.leaf_offsets[ol];
        const uint64_t end = cache.leaf_offsets[ol + 1];
        old_sizes[nl] = end - begin;
        old_ages[nl] = cache.leaf_reuse_age[ol];
        Leaf leaf(allocator_);
        leaf.reserve(end - begin);
        for (uint64_t pos = begin; pos < end; ++pos) {
            const uint32_t mapped = old_to_new_[cache.leaf_members[pos]];
            if (mapped == missing) {
                continue;
            }
            ++survived_counts[nl];
            // A row being routed again must not retain its old memberships as well.
            if (cached_rows_[mapped] != 0) {
                leaf.push_back(mapped);
                covered_cached[mapped] = 1;
            }
        }
        base_leaves.emplace_back(std::move(leaf));
    }

    Leaf to_route(allocator_);
    for (uint64_t i = 0; i < ids_.size(); ++i) {
        if (covered_cached[i] == 0) {
            to_route.push_back(static_cast<uint32_t>(i));
        }
    }
    std::vector<Leaf> leaf_additions;
    leaf_additions.reserve(surviving_leaf_count);
    for (uint64_t nl = 0; nl < surviving_leaf_count; ++nl) {
        leaf_additions.emplace_back(allocator_);
    }
    if (not to_route.empty()) {
        route_points_to_leaves(remapped, to_route, leaf_additions);
    }

    for (uint64_t nl = 0; nl < surviving_leaf_count; ++nl) {
        if (not leaf_additions[nl].empty()) {
            base_leaves[nl].insert(
                base_leaves[nl].end(), leaf_additions[nl].begin(), leaf_additions[nl].end());
            std::sort(base_leaves[nl].begin(), base_leaves[nl].end());
            base_leaves[nl].erase(std::unique(base_leaves[nl].begin(), base_leaves[nl].end()),
                                  base_leaves[nl].end());
        }
    }

    // Collect terminal pointers per leaf so local splits can replace them cleanly.
    std::vector<std::vector<PiPNNRoute*>> terminals_by_leaf(surviving_leaf_count);
    Vector<uint64_t> depths(surviving_leaf_count, UINT64_MAX, allocator_);
    auto collect_terminals = [&](auto&& self, PiPNNRoute& node, uint64_t depth) -> void {
        if (node.children.empty()) {
            if (node.leaf < surviving_leaf_count) {
                terminals_by_leaf[node.leaf].push_back(&node);
                depths[node.leaf] = std::min(depths[node.leaf], depth);
            }
            return;
        }
        for (auto& child : node.children) {
            self(self, child, depth + 1);
        }
    };
    collect_terminals(collect_terminals, remapped, 0);

    out_leaves.clear();
    force_rebuild_leaf.clear();
    build_leaf_ages_.clear();
    for (uint64_t nl = 0; nl < surviving_leaf_count; ++nl) {
        if (base_leaves[nl].size() > parameter_.max_leaf_size) {
            PiPNNRoute replacement;
            // Merged leaves can have several terminals. Match incremental Add by
            // continuing at the shallowest terminal instead of replaying root fanout.
            auto split_children = partition(&replacement, &base_leaves[nl], depths[nl], false);
            const auto base_offset = static_cast<uint32_t>(out_leaves.size());
            assign_leaf_terminals(split_children, base_offset);
            for (auto* term : terminals_by_leaf[nl]) {
                *term = replacement;
            }
            for (auto& child_leaf : split_children) {
                out_leaves.emplace_back(std::move(child_leaf));
                force_rebuild_leaf.push_back(1);
                build_leaf_ages_.push_back(0);
            }
        } else {
            const auto new_idx = static_cast<uint32_t>(out_leaves.size());
            for (auto* term : terminals_by_leaf[nl]) {
                term->leaf = new_idx;
            }
            const uint32_t next_age = old_ages[nl] + 1;
            const bool low_survival =
                old_sizes[nl] > 0 and survived_counts[nl] * 100 <
                                          old_sizes[nl] * MIN_LEAF_SURVIVAL_PERCENT;
            const bool drift_refresh = low_survival or next_age >= MAX_LEAF_REUSE_AGE;
            out_leaves.emplace_back(std::move(base_leaves[nl]));
            force_rebuild_leaf.push_back(drift_refresh ? 1 : 0);
            build_leaf_ages_.push_back(drift_refresh ? 0 : static_cast<uint16_t>(next_age));
        }
    }

    build_route_ = std::move(remapped);
    if (exported_cache_ != nullptr and source_ids_ != nullptr) {
        build_leaves_.clear();
        build_leaves_.reserve(out_leaves.size());
        for (const auto& leaf : out_leaves) {
            Leaf copy(allocator_);
            copy.assign(leaf.begin(), leaf.end());
            build_leaves_.emplace_back(std::move(copy));
        }
        has_build_route_ = true;
    }
    return true;
}

Leaves
PiPNNPipeline::partition(PiPNNRoute* root,
                         const Leaf* subset,
                         uint64_t level,
                         bool allow_parallelism) const {
    Leaf initial(allocator_);
    if (subset != nullptr) {
        initial.assign(subset->begin(), subset->end());
    } else {
        initial.resize(ids_.size());
        for (uint64_t i = 0; i < ids_.size(); ++i) {
            initial[i] = static_cast<uint32_t>(i);
        }
    }
    Leaves finished(allocator_);
    if (initial.size() <= parameter_.max_leaf_size) {
        if (root != nullptr) {
            initial.terminals.push_back(root);
        }
        finished.emplace_back(std::move(initial));
        return finished;
    }

    Vector<WorkItem> work(allocator_);
    work.emplace_back(std::move(initial), level, PARTITION_SEED, root);
    for (uint64_t iteration = 0; iteration < MAX_PARTITION_ITERATIONS; ++iteration) {
        Vector<WorkItem> pending(allocator_);
        const bool all_items_are_small =
            std::all_of(work.begin(), work.end(), [](const auto& item) {
                return item.points.size() < MIN_PARALLEL_PARTITION_POINTS;
            });
        // Use one pool level at a time: outer work-item fan-out disables inner stripe fan-out.
        const bool parallelize_work_items = allow_parallelism and thread_pool_ != nullptr and
                                            thread_count_ > 1 and work.size() > 1 and
                                            (work.size() >= thread_count_ or all_items_are_small);
        if (parallelize_work_items) {
            Vector<std::unique_ptr<SplitResult>> results(allocator_);
            results.reserve(work.size());
            for (uint64_t item = 0; item < work.size(); ++item) {
                results.emplace_back(std::make_unique<SplitResult>(allocator_));
            }
            Vector<uint64_t> schedule(allocator_);
            schedule.resize(work.size());
            std::iota(schedule.begin(), schedule.end(), 0);
            // The assignment matrix has point_count * leader_count entries, which is a better
            // estimate than point_count alone when leader sampling has not reached its cap.
            auto estimated_assignment_work = [&](uint64_t item) {
                const uint64_t point_count = work[item].points.size();
                const auto sampled = static_cast<uint64_t>(
                    std::ceil(static_cast<double>(point_count) * parameter_.leader_sample_rate));
                const uint64_t leader_count =
                    std::min<uint64_t>(point_count, std::clamp<uint64_t>(sampled, 2, LEADER_CAP));
                return point_count * leader_count;
            };
            if (work.size() <= 4096) {
                std::sort(schedule.begin(), schedule.end(), [&](uint64_t lhs, uint64_t rhs) {
                    const uint64_t lhs_work = estimated_assignment_work(lhs);
                    const uint64_t rhs_work = estimated_assignment_work(rhs);
                    if (lhs_work != rhs_work) {
                        return lhs_work > rhs_work;
                    }
                    return lhs < rhs;
                });
            }
            uint64_t oversized_count = 0;
            uint64_t total_assignment_work = 0;
            uint64_t work_per_thread = 0;
            if (work.size() <= 4096) {
                for (uint64_t item = 0; item < work.size(); ++item) {
                    total_assignment_work += estimated_assignment_work(item);
                }
                work_per_thread = (total_assignment_work + thread_count_ - 1) / thread_count_;
                // An indivisible item larger than one worker's fair share creates a long tail.
                // Process those few items first with stripe-level parallelism across the pool.
                while (oversized_count < schedule.size() and
                       work[schedule[oversized_count]].points.size() >=
                           MIN_PARALLEL_PARTITION_POINTS and
                       estimated_assignment_work(schedule[oversized_count]) > work_per_thread) {
                    const uint64_t item = schedule[oversized_count];
                    split_work_item(
                        work[item], results[item]->pending, results[item]->finished, true);
                    ++oversized_count;
                }
            }
            parallel_for(work.size() - oversized_count, 1, [&](uint64_t begin, uint64_t end) {
                for (uint64_t slot = begin; slot < end; ++slot) {
                    const uint64_t item = schedule[oversized_count + slot];
                    split_work_item(
                        work[item], results[item]->pending, results[item]->finished, false);
                }
            });
            for (auto& result : results) {
                for (auto& item : result->pending) {
                    pending.emplace_back(std::move(item));
                }
                for (auto& leaf : result->finished) {
                    finished.emplace_back(std::move(leaf));
                }
            }
        } else {
            for (const auto& item : work) {
                split_work_item(item, pending, finished, allow_parallelism, subset != nullptr);
            }
        }
        if (pending.empty()) {
            return merge_undersized_leaves(std::move(finished));
        }
        work = std::move(pending);
    }

    throw VsagException(ErrorType::INTERNAL_ERROR, "PiPNN partition exceeded the iteration limit");
}

void
PiPNNPipeline::split_work_item(const WorkItem& item,
                               Vector<WorkItem>& pending,
                               Leaves& finished,
                               bool allow_inner_parallelism,
                               bool incremental_split) const {
    const uint64_t requested_fanout =
        item.level < parameter_.fanout.size() ? parameter_.fanout[item.level] : 1;
    const auto leaders = sample_leaders(item);
    const uint64_t fanout = std::min<uint64_t>(requested_fanout, leaders.size());
    const auto mode = !allow_inner_parallelism ? AssignmentMode::SERIAL
                      : incremental_split      ? AssignmentMode::SPLIT_STRIPES
                                               : AssignmentMode::BUILD_CHUNKS;
    auto clusters = assign_to_leaders(item.points, leaders, fanout, mode);

    bool every_cluster_is_parent = not clusters.empty();
    for (const auto& cluster : clusters) {
        every_cluster_is_parent = every_cluster_is_parent and cluster.size() == item.points.size();
    }
    if (every_cluster_is_parent and fanout > 1) {
        Leaf unchanged(item.points.begin(), item.points.end(), allocator_);
        pending.emplace_back(std::move(unchanged),
                             item.level + 1,
                             mix_seed(item.seed, item.points.size()),
                             item.route);
        return;
    }

    if (item.route != nullptr) {
        item.route->leaders.assign(leaders.begin(), leaders.end());
        item.route->fanout = fanout;
        item.route->children.resize(leaders.size());
    }
    // Assignment visits the sorted, unique parent points in order, so every child keeps that
    // invariant without another sort and deduplication pass.
    for (uint64_t cluster_id = 0; cluster_id < clusters.size(); ++cluster_id) {
        auto& cluster = clusters[cluster_id];
        auto* child = (item.route != nullptr) ? &item.route->children[cluster_id] : nullptr;
        if (child != nullptr) {
            cluster.terminals.push_back(child);
        }
        if (cluster.empty()) {
            if (child != nullptr) {
                finished.emplace_back(std::move(cluster));
            }
            continue;
        }
        if (cluster.size() <= parameter_.max_leaf_size) {
            finished.emplace_back(std::move(cluster));
            continue;
        }

        const bool did_not_shrink = cluster.size() == item.points.size() and fanout == 1;
        const bool shrank_too_slowly =
            item.level > CONCERNING_PARTITION_LEVEL &&
            static_cast<double>(cluster.size()) >
                static_cast<double>(item.points.size()) * MIN_PARTITION_SHRINK_RATIO;
        if (did_not_shrink or shrank_too_slowly) {
            if (shrank_too_slowly) {
                std::mt19937_64 random(mix_seed(item.seed, cluster.size()));
                std::shuffle(cluster.begin(), cluster.end(), random);
            }
            if (child != nullptr) {
                child->children.resize((cluster.size() - 2) / (parameter_.max_leaf_size - 1) + 1);
            }
            size_t part = 0;
            uint64_t begin = 0;
            while (begin < cluster.size()) {
                Leaf fallback(allocator_);
                if (begin > 0) {
                    fallback.emplace_back(cluster[begin - 1]);
                }
                const uint64_t capacity = parameter_.max_leaf_size - fallback.size();
                const uint64_t end = std::min<uint64_t>(begin + capacity, cluster.size());
                fallback.insert(fallback.end(),
                                cluster.begin() + static_cast<int64_t>(begin),
                                cluster.begin() + static_cast<int64_t>(end));
                if (child != nullptr) {
                    child->leaders.push_back(fallback.front());
                    fallback.terminals.push_back(&child->children.at(part++));
                }
                finished.emplace_back(std::move(fallback));
                begin = end;
            }
            continue;
        }

        pending.emplace_back(std::move(cluster),
                             item.level + 1,
                             mix_seed(item.seed, cluster_id + item.points.size()),
                             child);
    }
}

Vector<uint32_t>
PiPNNPipeline::sample_leaders(const WorkItem& item) const {
    const auto sampled = static_cast<uint64_t>(
        std::ceil(static_cast<double>(item.points.size()) * parameter_.leader_sample_rate));
    const uint64_t leader_count =
        std::min<uint64_t>(item.points.size(), std::clamp<uint64_t>(sampled, 2, LEADER_CAP));

    std::mt19937_64 random(mix_seed(item.seed, item.points.size()));
    if (leader_count * 4 < item.points.size()) {
        Vector<uint32_t> leaders(allocator_);
        leaders.reserve(leader_count);
        UnorderedSet<uint32_t> selected(allocator_);
        selected.reserve(leader_count);
        std::uniform_int_distribution<uint64_t> distribution(0, item.points.size() - 1);
        while (leaders.size() < leader_count) {
            const auto point = item.points[distribution(random)];
            if (selected.emplace(point).second) {
                leaders.emplace_back(point);
            }
        }
        return leaders;
    }

    Vector<uint32_t> leaders(item.points.begin(), item.points.end(), allocator_);
    std::shuffle(leaders.begin(), leaders.end(), random);
    leaders.resize(leader_count);
    return leaders;
}

void
PiPNNPipeline::select_leaders(uint32_t source,
                              std::span<const uint32_t> leaders,
                              const float* dots,
                              uint64_t fanout,
                              Vector<std::pair<float, uint32_t>>& candidates) const {
    auto less = [&](const auto& lhs, const auto& rhs) {
        if (lhs.first != rhs.first) {
            return lhs.first < rhs.first;
        }
        return ids_[leaders[lhs.second]] < ids_[leaders[rhs.second]];
    };
    candidates.clear();
    if (fanout <= SMALL_TOP_K_LIMIT) {
        uint64_t farthest = 0;
        float worst_distance = std::numeric_limits<float>::infinity();
        for (uint64_t leader = 0; leader < leaders.size(); ++leader) {
            const float distance = distance_from_dot(source, leaders[leader], dots[leader]);
            if (candidates.size() < fanout) {
                const auto candidate = std::make_pair(distance, static_cast<uint32_t>(leader));
                candidates.emplace_back(candidate);
                if (less(candidates[farthest], candidate)) {
                    farthest = candidates.size() - 1;
                }
                if (candidates.size() == fanout) {
                    worst_distance = candidates[farthest].first;
                }
            } else if (distance <= worst_distance) {
                const auto candidate = std::make_pair(distance, static_cast<uint32_t>(leader));
                if (less(candidate, candidates[farthest])) {
                    candidates[farthest] = candidate;
                    farthest = 0;
                    for (uint64_t selected = 1; selected < fanout; ++selected) {
                        if (less(candidates[farthest], candidates[selected])) {
                            farthest = selected;
                        }
                    }
                    worst_distance = candidates[farthest].first;
                }
            }
        }
        std::sort(candidates.begin(), candidates.end(), less);
        return;
    }
    for (uint64_t leader = 0; leader < leaders.size(); ++leader) {
        candidates.emplace_back(distance_from_dot(source, leaders[leader], dots[leader]),
                                static_cast<uint32_t>(leader));
    }
    std::partial_sort(candidates.begin(),
                      candidates.begin() + static_cast<int64_t>(fanout),
                      candidates.end(),
                      less);
}

Leaves
PiPNNPipeline::assign_to_leaders(const Vector<uint32_t>& points,
                                 std::span<const uint32_t> leaders,
                                 uint64_t fanout,
                                 AssignmentMode mode,
                                 std::vector<float>* root_vectors) const {
    Leaves clusters(allocator_);
    clusters.reserve(leaders.size());
    for (uint64_t leader = 0; leader < leaders.size(); ++leader) {
        clusters.emplace_back(allocator_);
    }

    if (codes_ != nullptr) {
        Vector<InnerIdType> targets(allocator_);
        for (auto leader : leaders) {
            targets.push_back(ids_[leader]);
        }
        Vector<uint32_t> selected(checked_product(points.size(), fanout, "route assignments"),
                                  allocator_);
        constexpr uint64_t stripe = 128;
        auto assign = [&](uint64_t begin, uint64_t end) {
            Vector<float> distances(std::min(end - begin, stripe) * targets.size(), allocator_);
            Vector<InnerIdType> sources(allocator_);
            Vector<std::pair<float, uint32_t>> candidates(allocator_);
            for (uint64_t first = begin; first < end; first += stripe) {
                const auto last = std::min(first + stripe, end);
                sources.clear();
                for (auto i = first; i < last; ++i) {
                    sources.push_back(ids_[points[i]]);
                }
                code_distances(*codes_, sources, targets, distances.data());
                for (auto i = first; i < last; ++i) {
                    select_leaders(points[i],
                                   leaders,
                                   distances.data() + (i - first) * targets.size(),
                                   fanout,
                                   candidates);
                    for (uint64_t j = 0; j < fanout; ++j) {
                        selected[i * fanout + j] = candidates[j].second;
                    }
                }
            }
        };
        if (mode == AssignmentMode::SERIAL) {
            assign(0, points.size());
        } else {
            parallel_for(
                points.size(),
                std::min<uint64_t>(stripe, (points.size() + thread_count_ - 1) / thread_count_),
                assign);
        }
        for (uint64_t i = 0; i < points.size(); ++i) {
            for (uint64_t j = 0; j < fanout; ++j) {
                clusters[selected[i * fanout + j]].push_back(points[i]);
            }
        }
        return clusters;
    }

    const uint64_t count = points.size();
    const bool root_chunks = mode == AssignmentMode::ROUTE_ROOT;
    const bool split_stripes = mode == AssignmentMode::SPLIT_STRIPES;
    const bool run_parallel =
        thread_pool_ != nullptr && thread_count_ > 1 &&
        ((root_chunks && count > 1) || (split_stripes && count > PARTITION_STRIPE_SIZE) ||
         (mode == AssignmentMode::BUILD_CHUNKS && count >= MIN_PARALLEL_PARTITION_POINTS));

    // Shared parallel chunk -> prefix-sum -> scatter driver for both sq8_local and FP32 paths.
    auto assign_parallel = [&](auto&& process_chunks) {
        const uint64_t assignment_count =
            checked_product(points.size(), fanout, "partition assignments");
        const uint64_t assignment_bytes =
            checked_product(assignment_count, sizeof(uint32_t), "partition assignment bytes");
        auto* assignment_data = static_cast<uint32_t*>(allocator_->Allocate(assignment_bytes));
        if (assignment_data == nullptr) {
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                "PiPNN failed to allocate partition assignments");
        }
        auto release_assignments = [this](uint32_t* data) { allocator_->Deallocate(data); };
        std::unique_ptr<uint32_t, decltype(release_assignments)> assignments(assignment_data,
                                                                             release_assignments);
        const uint64_t stripe_count = (count + PARTITION_STRIPE_SIZE - 1) / PARTITION_STRIPE_SIZE;
        const uint64_t stripes_per_chunk = split_stripes ? 1 : PARTITION_ASSIGNMENT_CHUNK_STRIPES;
        const uint64_t chunk_count =
            root_chunks ? std::min(thread_count_, count)
                        : (stripe_count + stripes_per_chunk - 1) / stripes_per_chunk;
        const uint64_t offset_count =
            checked_product(chunk_count, leaders.size(), "partition cluster offsets");
        Vector<uint64_t> cluster_offsets(offset_count, 0, allocator_);
        // Keep full BLAS stripes when enough exist. For a small root batch, split
        // rows directly so every nonempty task still owns a disjoint input range.
        auto chunk_start = [&](uint64_t chunk) -> uint64_t {
            if (!root_chunks) {
                return std::min(count, chunk * stripes_per_chunk * PARTITION_STRIPE_SIZE);
            }
            if (stripe_count < chunk_count) {
                return chunk * count / chunk_count;
            }
            return std::min(count, (chunk * stripe_count / chunk_count) * PARTITION_STRIPE_SIZE);
        };

        parallel_for(chunk_count, 1, [&](uint64_t chunk_begin, uint64_t chunk_end) {
            process_chunks(
                chunk_begin, chunk_end, chunk_start, assignment_data, cluster_offsets.data());
        });

        parallel_for(leaders.size(), 4, [&](uint64_t leader_begin, uint64_t leader_end) {
            for (uint64_t leader = leader_begin; leader < leader_end; ++leader) {
                uint64_t cluster_size = 0;
                for (uint64_t chunk = 0; chunk < chunk_count; ++chunk) {
                    auto& offset = cluster_offsets[chunk * leaders.size() + leader];
                    const uint64_t chunk_items = offset;
                    offset = cluster_size;
                    cluster_size += chunk_items;
                }
                clusters[leader].resize(cluster_size);
            }
        });
        parallel_for(chunk_count, 1, [&](uint64_t chunk_begin, uint64_t chunk_end) {
            for (uint64_t chunk = chunk_begin; chunk < chunk_end; ++chunk) {
                auto* offsets = cluster_offsets.data() + chunk * leaders.size();
                const uint64_t begin = chunk_start(chunk);
                const uint64_t end = chunk_start(chunk + 1);
                for (uint64_t point = begin; point < end; ++point) {
                    for (uint64_t selected = 0; selected < fanout; ++selected) {
                        const uint32_t leader = assignment_data[point * fanout + selected];
                        clusters[leader][offsets[leader]++] = points[point];
                    }
                }
            }
        });
    };

    if (build_codes_ != nullptr) {
        // Bound per-worker Top-K scratch even for a single large root partition.
        constexpr uint64_t stripe = 4096;
        auto assign = [&](uint64_t begin, uint64_t end, uint32_t* out) {
            thread_local pipnn_simd::VnniScratch scratch;
            pipnn_simd::get_dispatch().rabitq_topk(rq_rows_.data(),
                                                   ids_.data(),
                                                   points.data() + begin,
                                                   end - begin,
                                                   leaders.data(),
                                                   leaders.size(),
                                                   dimensions_,
                                                   metric_kind(),
                                                   static_cast<uint32_t>(fanout),
                                                   scratch,
                                                   out);
        };
        if (run_parallel) {
            assign_parallel([&](uint64_t first,
                                uint64_t last,
                                const auto& start,
                                uint32_t* out,
                                uint64_t* counts) {
                for (auto chunk = first; chunk < last; ++chunk) {
                    const auto begin = start(chunk);
                    const auto end = start(chunk + 1);
                    for (auto i = begin; i < end; i += stripe) {
                        assign(i, std::min(i + stripe, end), out + i * fanout);
                    }
                    auto* offsets = counts + chunk * leaders.size();
                    for (auto i = begin * fanout; i < end * fanout; ++i) {
                        ++offsets[out[i]];
                    }
                }
            });
        } else {
            Vector<uint32_t> out(
                checked_product(std::min(stripe, count), fanout, "route assignments"), allocator_);
            for (uint64_t begin = 0; begin < count; begin += stripe) {
                const auto end = std::min(begin + stripe, count);
                assign(begin, end, out.data());
                for (uint64_t i = begin; i < end; ++i) {
                    for (uint64_t j = 0; j < fanout; ++j) {
                        clusters[out[(i - begin) * fanout + j]].push_back(points[i]);
                    }
                }
            }
        }
        return clusters;
    }

    if (use_sq8_local_) {
        const auto mkind = metric_kind();
        const auto& simd = pipnn_simd::get_dispatch();
        auto pack_leaders = [&](pipnn_simd::VnniScratch& scratch) {
            simd.pack_leader_panels_sq8_local(leaders.data(),
                                              leaders.size(),
                                              q_data_u8_.Data(),
                                              q_meta_.Data(),
                                              ids_.data(),
                                              ids_is_identity_,
                                              dimensions_,
                                              q_dim_pad4_,
                                              q_stride_,
                                              scratch);
        };
        if (run_parallel) {
            pipnn_simd::VnniScratch leader_scratch;
            pack_leaders(leader_scratch);
            assign_parallel([&](uint64_t chunk_begin,
                                uint64_t chunk_end,
                                const auto& chunk_start,
                                uint32_t* assignment_data,
                                uint64_t* cluster_offsets) {
                thread_local pipnn_simd::VnniScratch worker_scratch;
                for (uint64_t chunk = chunk_begin; chunk < chunk_end; ++chunk) {
                    auto* offsets = cluster_offsets + chunk * leaders.size();
                    const uint64_t end = chunk_start(chunk + 1);
                    for (uint64_t begin = chunk_start(chunk); begin < end;
                         begin += PARTITION_STRIPE_SIZE) {
                        const uint64_t stripe_size = std::min(PARTITION_STRIPE_SIZE, end - begin);
                        uint32_t* stripe_out = assignment_data + begin * fanout;
                        simd.assign_stripe_to_leaders_sq8_local(points.data() + begin,
                                                                stripe_size,
                                                                leader_scratch,
                                                                leaders.size(),
                                                                q_data_u8_.Data(),
                                                                q_meta_.Data(),
                                                                dimensions_,
                                                                q_dim_pad4_,
                                                                q_stride_,
                                                                mkind,
                                                                static_cast<uint32_t>(fanout),
                                                                stripe_out,
                                                                worker_scratch);
                        const uint64_t total_out = stripe_size * fanout;
                        for (uint64_t idx = 0; idx < total_out; ++idx) {
                            ++offsets[stripe_out[idx]];
                        }
                    }
                }
            });
            return clusters;
        }

        thread_local pipnn_simd::VnniScratch leader_scratch;
        pack_leaders(leader_scratch);
        thread_local pipnn_simd::VnniScratch worker_scratch;
        thread_local std::vector<uint32_t> stripe_assign;
        stripe_assign.resize(PARTITION_STRIPE_SIZE * fanout);
        for (uint64_t begin = 0; begin < points.size(); begin += PARTITION_STRIPE_SIZE) {
            const uint64_t stripe_size =
                std::min<uint64_t>(PARTITION_STRIPE_SIZE, points.size() - begin);
            simd.assign_stripe_to_leaders_sq8_local(points.data() + begin,
                                                    stripe_size,
                                                    leader_scratch,
                                                    leaders.size(),
                                                    q_data_u8_.Data(),
                                                    q_meta_.Data(),
                                                    dimensions_,
                                                    q_dim_pad4_,
                                                    q_stride_,
                                                    mkind,
                                                    static_cast<uint32_t>(fanout),
                                                    stripe_assign.data(),
                                                    worker_scratch);
            for (uint64_t point = 0; point < stripe_size; ++point) {
                const uint32_t local_id = points[begin + point];
                for (uint64_t selected = 0; selected < fanout; ++selected) {
                    clusters[stripe_assign[point * fanout + selected]].emplace_back(local_id);
                }
            }
        }
        return clusters;
    }

    std::optional<UninitializedFloatBuffer> local_leaders;
    const float* leader_matrix = nullptr;
    if ((root_vectors != nullptr) && !root_vectors->empty()) {
        leader_matrix = root_vectors->data();
    } else {
        const auto leader_value_count =
            checked_product(leaders.size(), dimensions_, "leader matrix");
        float* values = nullptr;
        if (root_vectors != nullptr) {
            root_vectors->resize(leader_value_count);
            values = root_vectors->data();
        } else {
            local_leaders.emplace(leader_value_count, allocator_, "leader matrix");
            values = local_leaders->Data();
        }
        for (uint64_t i = 0; i < leaders.size(); ++i) {
            gather_row(leaders[i], values, i);
        }
        leader_matrix = values;
    }

    auto compute_fp32_stripe = [&](uint64_t begin,
                                   uint64_t stripe_size,
                                   UninitializedFloatBuffer& point_values,
                                   UninitializedFloatBuffer& dots) {
        for (uint64_t point = 0; point < stripe_size; ++point) {
            gather_row(points[begin + point], point_values.Data(), point);
        }
        BlasFunction::Sgemm(BlasFunction::RowMajor,
                            BlasFunction::NoTrans,
                            BlasFunction::Trans,
                            static_cast<int32_t>(stripe_size),
                            static_cast<int32_t>(leaders.size()),
                            static_cast<int32_t>(dimensions_),
                            1.0F,
                            point_values.Data(),
                            static_cast<int32_t>(dimensions_),
                            leader_matrix,
                            static_cast<int32_t>(dimensions_),
                            0.0F,
                            dots.Data(),
                            static_cast<int32_t>(leaders.size()));
    };

    const uint64_t max_stripe_size = std::min<uint64_t>(PARTITION_STRIPE_SIZE, points.size());
    if (run_parallel) {
        assign_parallel([&](uint64_t chunk_begin,
                            uint64_t chunk_end,
                            const auto& chunk_start,
                            uint32_t* assignment_data,
                            uint64_t* cluster_offsets) {
            UninitializedFloatBuffer point_values(
                checked_product(max_stripe_size, dimensions_, "partition stripe"),
                allocator_,
                "partition stripe");
            UninitializedFloatBuffer dots(
                checked_product(max_stripe_size, leaders.size(), "partition distances"),
                allocator_,
                "partition distances");
            Vector<std::pair<float, uint32_t>> candidates(allocator_);
            candidates.reserve(fanout <= SMALL_TOP_K_LIMIT ? fanout : leaders.size());
            for (uint64_t chunk = chunk_begin; chunk < chunk_end; ++chunk) {
                auto* offsets = cluster_offsets + chunk * leaders.size();
                const uint64_t end = chunk_start(chunk + 1);
                for (uint64_t begin = chunk_start(chunk); begin < end;
                     begin += PARTITION_STRIPE_SIZE) {
                    const uint64_t stripe_size = std::min(PARTITION_STRIPE_SIZE, end - begin);
                    compute_fp32_stripe(begin, stripe_size, point_values, dots);
                    for (uint64_t point = 0; point < stripe_size; ++point) {
                        const uint64_t point_index = begin + point;
                        const uint32_t local_id = points[point_index];
                        select_leaders(local_id,
                                       leaders,
                                       dots.Data() + point * leaders.size(),
                                       fanout,
                                       candidates);
                        for (uint64_t selected = 0; selected < fanout; ++selected) {
                            const uint32_t leader = candidates[selected].second;
                            assignment_data[point_index * fanout + selected] = leader;
                            ++offsets[leader];
                        }
                    }
                }
            }
        });
        return clusters;
    }

    UninitializedFloatBuffer point_values(
        checked_product(max_stripe_size, dimensions_, "partition stripe"),
        allocator_,
        "partition stripe");
    UninitializedFloatBuffer dots(
        checked_product(max_stripe_size, leaders.size(), "partition distances"),
        allocator_,
        "partition distances");
    Vector<std::pair<float, uint32_t>> candidates(allocator_);
    candidates.reserve(fanout <= SMALL_TOP_K_LIMIT ? fanout : leaders.size());
    for (uint64_t begin = 0; begin < points.size(); begin += PARTITION_STRIPE_SIZE) {
        const uint64_t stripe_size =
            std::min<uint64_t>(PARTITION_STRIPE_SIZE, points.size() - begin);
        compute_fp32_stripe(begin, stripe_size, point_values, dots);
        for (uint64_t point = 0; point < stripe_size; ++point) {
            const uint32_t local_id = points[begin + point];
            select_leaders(
                local_id, leaders, dots.Data() + point * leaders.size(), fanout, candidates);
            for (uint64_t selected = 0; selected < fanout; ++selected) {
                clusters[candidates[selected].second].emplace_back(local_id);
            }
        }
    }
    return clusters;
}

Leaves
PiPNNPipeline::merge_undersized_leaves(Leaves leaves) const {
    Leaves merged(allocator_);
    Leaves merged_small(allocator_);
    merged.reserve(leaves.size());

    auto merge_unique = [&](const Leaf& lhs, const Leaf& rhs) {
        Leaf result(allocator_);
        result.reserve(lhs.size() + rhs.size());
        std::set_union(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), std::back_inserter(result));
        result.terminals = lhs.terminals;
        result.terminals.insert(result.terminals.end(), rhs.terminals.begin(), rhs.terminals.end());
        return result;
    };

    Leaf accumulator(allocator_);
    for (auto& leaf : leaves) {
        if (leaf.empty() || leaf.size() >= parameter_.min_leaf_size) {
            merged.emplace_back(std::move(leaf));
            continue;
        }
        if (accumulator.empty()) {
            accumulator = std::move(leaf);
            continue;
        }
        auto candidate = merge_unique(accumulator, leaf);
        if (candidate.size() > parameter_.max_leaf_size) {
            merged_small.emplace_back(std::move(accumulator));
            accumulator = std::move(leaf);
        } else {
            accumulator = std::move(candidate);
        }
        if (accumulator.size() >= parameter_.min_leaf_size) {
            merged_small.emplace_back(std::move(accumulator));
            accumulator = Leaf(allocator_);
        }
    }

    if (not accumulator.empty()) {
        auto* preceding = merged_small.empty() ? &merged : &merged_small;
        if (not preceding->empty()) {
            auto candidate = merge_unique(preceding->back(), accumulator);
            if (candidate.size() <= parameter_.max_leaf_size) {
                preceding->back() = std::move(candidate);
                accumulator.clear();
            }
        }
        if (not accumulator.empty()) {
            merged_small.emplace_back(std::move(accumulator));
        }
    }
    for (auto& leaf : merged_small) {
        merged.emplace_back(std::move(leaf));
    }
    return merged;
}

float
PiPNNPipeline::coordinate(uint32_t point, uint64_t dimension) const {
    return native_half() ? pipnn_half::Decode(half_row(point)[dimension], half_format())
                         : vector_by_local_id(point)[dimension];
}

bool
PiPNNPipeline::within_duplicate_threshold(uint32_t lhs, uint32_t rhs) const {
    const double threshold = parameter_.duplicate_distance_threshold;
    double distance = 0.0;
    for (uint64_t dimension = 0; dimension < dimensions_; ++dimension) {
        const double diff =
            static_cast<double>(coordinate(lhs, dimension)) - coordinate(rhs, dimension);
        distance += diff * diff;
        if (distance > threshold) {
            return false;
        }
    }
    return std::isfinite(distance) and distance <= threshold;
}

void
PiPNNPipeline::group_near_duplicates(Leaves& leaves,
                                     DuplicatePairs& duplicates,
                                     Vector<uint32_t>& representatives) const {
    // A one-coordinate range check is a necessary condition for squared L2.
    // This avoids a second BLAS pass and cancellation in the norm-dot formula.
    Vector<float> first(ids_.size(), allocator_);
    Vector<uint64_t> offsets(ids_.size() + 1, 0, allocator_);
    for (uint64_t point = 0; point < ids_.size(); ++point) {
        first[point] = coordinate(static_cast<uint32_t>(point), 0);
    }
    // Overlapping partitions can contain more leaves than input points; check the
    // bound explicitly before storing leaf indices in 32 bits.
    require_argument(leaves.size() <= std::numeric_limits<uint32_t>::max(),
                     "PiPNN duplicate detection has too many leaves");
    for (auto& leaf : leaves) {
        for (const auto point : leaf) {
            if (std::isfinite(first[point])) {
                ++offsets[static_cast<uint64_t>(point) + 1];
            }
        }
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    Vector<uint32_t> memberships(offsets.back(), allocator_);
    {
        auto cursor = offsets;
        for (uint64_t leaf_id = 0; leaf_id < leaves.size(); ++leaf_id) {
            auto& leaf = leaves[leaf_id];
            std::sort(leaf.begin(), leaf.end(), [&](uint32_t lhs, uint32_t rhs) {
                const bool lhs_finite = std::isfinite(first[lhs]);
                const bool rhs_finite = std::isfinite(first[rhs]);
                if (lhs_finite != rhs_finite) {
                    return lhs_finite;
                }
                if (lhs_finite and first[lhs] != first[rhs]) {
                    return first[lhs] < first[rhs];
                }
                return lhs < rhs;
            });
            for (const auto point : leaf) {
                if (not std::isfinite(first[point])) {
                    break;
                }
                memberships[cursor[point]++] = static_cast<uint32_t>(leaf_id);
            }
        }
    }
    representatives.resize(ids_.size());
    Vector<uint32_t> checked(ids_.size(), std::numeric_limits<uint32_t>::max(), allocator_);
    const double threshold = parameter_.duplicate_distance_threshold;
    // Greedily process graph IDs in ascending order. Pick the lowest-ID existing
    // representative that shares a leaf and is within the threshold, or keep this point
    // as a new representative. Members never act as candidates: in the 1--2--4 test
    // chain, 2 joins 1 but cannot pull 4 into that group when 1 and 4 are too far apart.
    for (uint64_t point = 0; point < ids_.size(); ++point) {
        const auto source = static_cast<uint32_t>(point);
        auto representative = source;
        for (uint64_t pos = offsets[point]; pos < offsets[point + 1]; ++pos) {
            const auto& index = leaves[memberships[pos]];
            const auto begin = std::lower_bound(
                index.begin(), index.end(), first[source], [&](uint32_t target, float center) {
                    const double diff = static_cast<double>(first[target]) - center;
                    return std::isfinite(first[target]) and diff < 0.0 and diff * diff > threshold;
                });
            for (auto it = begin; it != index.end(); ++it) {
                const auto target = *it;
                const double diff = static_cast<double>(first[target]) - first[source];
                if (not std::isfinite(first[target]) or diff * diff > threshold) {
                    break;
                }
                if (target < representative and representatives[target] == target and
                    checked[target] != source) {
                    checked[target] = source;
                    if (within_duplicate_threshold(source, target)) {
                        representative = target;
                    }
                }
            }
        }
        representatives[source] = representative;
        if (representative != source) {
            duplicates.emplace_back(ids_[representative], ids_[source]);
        }
    }
    // Retain the union of leaf memberships without consuming Top-K slots on members.
    // Return the leaves to ID order before graph construction.
    for (auto& leaf : leaves) {
        if (not duplicates.empty()) {
            for (auto& point : leaf) {
                point = representatives[point];
            }
        }
        std::sort(leaf.begin(), leaf.end());
        if (not duplicates.empty()) {
            leaf.erase(std::unique(leaf.begin(), leaf.end()), leaf.end());
        }
    }
    if (duplicates.empty()) {
        representatives.clear();
    }
}

uint64_t
PiPNNPipeline::leaf_neighbor_count(uint64_t points) const {
    const auto requested =
        points < parameter_.min_leaf_size
            ? std::max(parameter_.leaf_neighbor_count, MIN_UNDERSIZED_LEAF_NEIGHBOR_COUNT)
            : parameter_.leaf_neighbor_count;
    return points < 2 ? 0 : std::min<uint64_t>(requested, points - 1);
}

// Keep the small-leaf BLAS strip shapes identical in serial and parallel rebuilds.
void
leaf_dot_strip(const float* matrix,
               uint64_t dims,
               uint64_t count,
               uint64_t begin,
               uint64_t end,
               float* output) {
    const auto k = static_cast<int32_t>(dims);
    const auto n = static_cast<int32_t>(end);
    const auto stride = static_cast<int32_t>(count);
    if (begin == 0) {
        BlasFunction::Ssyrk(BlasFunction::RowMajor,
                            BlasFunction::CblasLower,
                            BlasFunction::NoTrans,
                            n,
                            k,
                            1.0F,
                            matrix,
                            k,
                            0.0F,
                            output,
                            stride);
    } else {
        BlasFunction::Sgemm(BlasFunction::RowMajor,
                            BlasFunction::NoTrans,
                            BlasFunction::Trans,
                            static_cast<int32_t>(end - begin),
                            n,
                            k,
                            1.0F,
                            matrix + begin * dims,
                            k,
                            matrix,
                            k,
                            0.0F,
                            output,
                            stride);
    }
}

void
PiPNNPipeline::flush_small_leaf_topk(const Leaf& leaf,
                                     const Vector<std::pair<float, uint32_t>>& nearest,
                                     uint64_t neighbor_count,
                                     LeafEdgeBatchScratch& edge_scratch,
                                     pipnn_simd::VnniScratch& leaf_scratch) {
    const uint64_t count = leaf.size();
    const uint64_t padded_pts = (count + 15ULL) & ~15ULL;
    leaf_scratch.EnsureTopK(padded_pts, neighbor_count);
    for (uint64_t source = 0; source < count; ++source) {
        const auto* row = nearest.data() + source * neighbor_count;
        uint32_t* dst_idx = leaf_scratch.topk_idx + source * neighbor_count;
        float* dst_dists = leaf_scratch.topk_dists + source * neighbor_count;
        leaf_scratch.topk_count[source] = static_cast<uint32_t>(neighbor_count);
        for (uint64_t candidate = 0; candidate < neighbor_count; ++candidate) {
            dst_dists[candidate] = row[candidate].first;
            dst_idx[candidate] = row[candidate].second;
        }
    }
    pipnn_simd::group_and_hash_leaf_edges_fp32(leaf.data(),
                                               count,
                                               static_cast<uint32_t>(neighbor_count),
                                               leaf_scratch.topk_idx,
                                               leaf_scratch.topk_dists,
                                               leaf_scratch.topk_count,
                                               build_sketches_.Data(),
                                               parameter_.hash_plane_count,
                                               COINCIDENT_HASH_FLAG,
                                               leaf_scratch,
                                               edge_scratch.offsets.data(),
                                               edge_scratch.targets.data(),
                                               edge_scratch.dist_keys.data(),
                                               edge_scratch.hashes.data());
    flush_leaf_edges(leaf,
                     edge_scratch.offsets.data(),
                     edge_scratch.targets.data(),
                     edge_scratch.dist_keys.data(),
                     edge_scratch.hashes.data());
}

void
PiPNNPipeline::flush_leaf_edges(const Leaf& leaf,
                                const uint64_t* offsets,
                                const uint32_t* targets,
                                const uint16_t* dist_keys,
                                const uint16_t* hashes) {
    const uint64_t point_count = leaf.size();
    uint64_t start = 0;
    const bool locks_active = spinlocks_.Active();
    for (uint64_t i = 0; i < point_count; ++i) {
        if (i + 4 < point_count) {
            const uint32_t pf = leaf[i + 4];
            const uint8_t* pf_row = res_row_base_or_null(pf);
            if (pf_row != nullptr) {
                const uint64_t dist_off = res_stride_ * sizeof(uint16_t);
                Prefetch(pf_row);
                Prefetch(pf_row + dist_off);
                if (res_stride_ > 32) {
                    Prefetch(pf_row + 64);
                    Prefetch(pf_row + dist_off + 64);
                }
            }
            Prefetch(reservoir_states_.data() + pf);
            if (locks_active) {
                Prefetch(spinlocks_.Ptr(pf));
            }
        }
        const uint64_t end = offsets[i];
        if (end > start) {
            insert_prehashed_batch(
                leaf[i], targets + start, dist_keys + start, hashes + start, end - start);
        }
        start = end;
    }
}

void
PiPNNPipeline::build_leaf(const Leaf& leaf, PiPNNLeafTopK* cache) {
    if (leaf.size() <= 1) {
        return;
    }

    const uint64_t point_count = leaf.size();
    const auto neighbor_count = leaf_neighbor_count(point_count);
    if (cache != nullptr) {
        *cache = PiPNNLeafTopK(point_count, neighbor_count);
        if (codes_ == nullptr && neighbor_count <= SMALL_TOP_K_LIMIT) {
            if (metric_ == MetricType::METRIC_TYPE_L2SQR) {
                if (neighbor_count == 5) {
                    build_small_leaf<MetricType::METRIC_TYPE_L2SQR, 5>(leaf, neighbor_count, cache);
                } else {
                    build_small_leaf<MetricType::METRIC_TYPE_L2SQR>(leaf, neighbor_count, cache);
                }
                return;
            }
            if (metric_ == MetricType::METRIC_TYPE_IP) {
                if (neighbor_count == 5) {
                    build_small_leaf<MetricType::METRIC_TYPE_IP, 5>(leaf, neighbor_count, cache);
                } else {
                    build_small_leaf<MetricType::METRIC_TYPE_IP>(leaf, neighbor_count, cache);
                }
                return;
            }
        }
        const uint64_t distance_values =
            checked_product(point_count, point_count, "leaf distances");
        UninitializedFloatBuffer distances(distance_values, allocator_, "leaf distances");
        if (codes_ != nullptr) {
            Vector<InnerIdType> targets(allocator_);
            for (auto id : leaf) {
                targets.push_back(ids_[id]);
            }
            code_distances(*codes_, targets, targets, distances.Data(), 0);
        } else {
            UninitializedFloatBuffer matrix(
                checked_product(point_count, dimensions_, "leaf matrix"),
                allocator_,
                "leaf matrix");
            for (uint64_t point = 0; point < point_count; ++point) {
                gather_row(leaf[point], matrix.Data(), point);
            }
            BlasFunction::Ssyrk(BlasFunction::RowMajor,
                                BlasFunction::CblasLower,
                                BlasFunction::NoTrans,
                                static_cast<int32_t>(point_count),
                                static_cast<int32_t>(dimensions_),
                                1.0F,
                                matrix.Data(),
                                static_cast<int32_t>(dimensions_),
                                0.0F,
                                distances.Data(),
                                static_cast<int32_t>(point_count));
        }
        select_leaf_neighbors(leaf, cache, distances.Data(), neighbor_count, 0, point_count);
        return;
    }

    thread_local LeafEdgeBatchScratch edge_scratch;
    thread_local pipnn_simd::VnniScratch leaf_scratch;

    auto& offsets = edge_scratch.offsets;
    if (offsets.size() < point_count + 1) {
        offsets.resize(point_count + 1);
    }
    const uint64_t max_edges = point_count * neighbor_count * 2ULL;
    if (edge_scratch.targets.size() < max_edges) {
        edge_scratch.targets.resize(max_edges);
    }
    if (edge_scratch.dist_keys.size() < max_edges) {
        edge_scratch.dist_keys.resize(max_edges);
    }
    if (edge_scratch.hashes.size() < max_edges) {
        edge_scratch.hashes.resize(max_edges);
    }
    uint32_t* g_targets = edge_scratch.targets.data();
    uint16_t* g_dkeys = edge_scratch.dist_keys.data();
    uint16_t* g_hashes = edge_scratch.hashes.data();

    if (use_sq8_local_ || build_codes_ != nullptr) {
        if (build_codes_ != nullptr) {
            pipnn_simd::get_dispatch().rabitq_topk(rq_rows_.data(),
                                                   ids_.data(),
                                                   leaf.data(),
                                                   point_count,
                                                   leaf.data(),
                                                   point_count,
                                                   dimensions_,
                                                   metric_kind(),
                                                   static_cast<uint32_t>(neighbor_count),
                                                   leaf_scratch,
                                                   nullptr);
        } else {
            pipnn_simd::fused_leaf_topk_sq8_local(leaf.data(),
                                                  point_count,
                                                  q_data_u8_.Data(),
                                                  q_meta_.Data(),
                                                  ids_.data(),
                                                  ids_is_identity_,
                                                  dimensions_,
                                                  q_dim_pad4_,
                                                  q_stride_,
                                                  metric_kind(),
                                                  static_cast<uint32_t>(neighbor_count),
                                                  leaf_scratch);
        }

        pipnn_simd::group_and_hash_leaf_edges_u16(leaf.data(),
                                                  point_count,
                                                  static_cast<uint32_t>(neighbor_count),
                                                  leaf_scratch.topk_idx,
                                                  leaf_scratch.topk_dists,
                                                  leaf_scratch.topk_count,
                                                  sketches_u16_.Data(),
                                                  parameter_.hash_plane_count,
                                                  COINCIDENT_HASH_FLAG,
                                                  leaf_scratch,
                                                  offsets.data(),
                                                  g_targets,
                                                  g_dkeys,
                                                  g_hashes);
        flush_leaf_edges(leaf, offsets.data(), g_targets, g_dkeys, g_hashes);
        return;
    }

    if (neighbor_count <= SMALL_TOP_K_LIMIT) {
        if (metric_ == MetricType::METRIC_TYPE_L2SQR) {
            if (neighbor_count == 5) {
                build_small_leaf<MetricType::METRIC_TYPE_L2SQR, 5>(
                    leaf, neighbor_count, nullptr, &edge_scratch, &leaf_scratch);
            } else {
                build_small_leaf<MetricType::METRIC_TYPE_L2SQR>(
                    leaf, neighbor_count, nullptr, &edge_scratch, &leaf_scratch);
            }
            return;
        }
        if (metric_ == MetricType::METRIC_TYPE_IP) {
            if (neighbor_count == 5) {
                build_small_leaf<MetricType::METRIC_TYPE_IP, 5>(
                    leaf, neighbor_count, nullptr, &edge_scratch, &leaf_scratch);
            } else {
                build_small_leaf<MetricType::METRIC_TYPE_IP>(
                    leaf, neighbor_count, nullptr, &edge_scratch, &leaf_scratch);
            }
            return;
        }
    }

    const uint64_t matrix_values = checked_product(point_count, dimensions_, "leaf matrix");
    const uint64_t distance_values = checked_product(point_count, point_count, "leaf distances");
    if (edge_scratch.fp32_matrix.size() < matrix_values) {
        edge_scratch.fp32_matrix.resize(matrix_values);
    }
    if (edge_scratch.fp32_dists.size() < distance_values) {
        edge_scratch.fp32_dists.resize(distance_values);
    }
    float* matrix_data = edge_scratch.fp32_matrix.data();
    float* dist_data = edge_scratch.fp32_dists.data();
    for (uint64_t point = 0; point < point_count; ++point) {
        gather_row_ptr(leaf[point], matrix_data + point * dimensions_);
    }
    BlasFunction::Ssyrk(BlasFunction::RowMajor,
                        BlasFunction::CblasLower,
                        BlasFunction::NoTrans,
                        static_cast<int32_t>(point_count),
                        static_cast<int32_t>(dimensions_),
                        1.0F,
                        matrix_data,
                        static_cast<int32_t>(dimensions_),
                        0.0F,
                        dist_data,
                        static_cast<int32_t>(point_count));

    // Mirror lower triangle into upper triangle so per-row Top-K scans are contiguous.
    for (uint64_t r = 1; r < point_count; ++r) {
        const float* row_ptr = dist_data + r * point_count;
        for (uint64_t c = 0; c < r; ++c) {
            dist_data[c * point_count + r] = row_ptr[c];
        }
    }

    pipnn_simd::select_leaf_topk_from_dots_fp32(leaf.data(),
                                                point_count,
                                                dist_data,
                                                build_norms_.Data(),
                                                ids_.data(),
                                                ids_is_identity_,
                                                metric_kind(),
                                                static_cast<uint32_t>(neighbor_count),
                                                leaf_scratch);

    pipnn_simd::group_and_hash_leaf_edges_fp32(leaf.data(),
                                               point_count,
                                               static_cast<uint32_t>(neighbor_count),
                                               leaf_scratch.topk_idx,
                                               leaf_scratch.topk_dists,
                                               leaf_scratch.topk_count,
                                               build_sketches_.Data(),
                                               parameter_.hash_plane_count,
                                               COINCIDENT_HASH_FLAG,
                                               leaf_scratch,
                                               offsets.data(),
                                               g_targets,
                                               g_dkeys,
                                               g_hashes);
    flush_leaf_edges(leaf, offsets.data(), g_targets, g_dkeys, g_hashes);
}

void
PiPNNPipeline::select_leaf_neighbors(const Leaf& leaf,
                                     PiPNNLeafTopK* cache,
                                     const float* distances,
                                     uint64_t neighbor_count,
                                     uint64_t begin,
                                     uint64_t end) {
    const uint64_t point_count = leaf.size();
    if (neighbor_count <= SMALL_TOP_K_LIMIT) {
        std::array<std::pair<float, uint32_t>, SMALL_TOP_K_LIMIT> nearest{};
        for (uint64_t source = begin; source < end; ++source) {
            const auto source_id = ids_[leaf[source]];
            auto comparator = [&](const auto& lhs, const auto& rhs) {
                if (lhs.first != rhs.first) {
                    return lhs.first < rhs.first;
                }
                const auto lhs_id = ids_[leaf[lhs.second]];
                const auto rhs_id = ids_[leaf[rhs.second]];
                const auto lhs_gap = id_gap(source_id, lhs_id);
                const auto rhs_gap = id_gap(source_id, rhs_id);
                if (lhs_gap != rhs_gap) {
                    return lhs_gap < rhs_gap;
                }
                return lhs_id < rhs_id;
            };

            uint64_t retained = 0;
            uint64_t farthest = 0;
            for (uint64_t target = 0; target < point_count; ++target) {
                if (source == target) {
                    continue;
                }
                const uint64_t row = std::max(source, target);
                const uint64_t column = std::min(source, target);
                const float distance = distance_from_dot(
                    leaf[source], leaf[target], distances[row * point_count + column]);
                const auto candidate = std::make_pair(distance, static_cast<uint32_t>(target));

                if (retained < neighbor_count) {
                    nearest[retained] = candidate;
                    if (retained == 0 or comparator(nearest[farthest], candidate)) {
                        farthest = retained;
                    }
                    ++retained;
                    continue;
                }
                if (not comparator(candidate, nearest[farthest])) {
                    continue;
                }
                nearest[farthest] = candidate;
                farthest = 0;
                for (uint64_t selected = 1; selected < retained; ++selected) {
                    if (comparator(nearest[farthest], nearest[selected])) {
                        farthest = selected;
                    }
                }
            }

            std::sort(nearest.begin(), nearest.begin() + retained, comparator);
            for (uint64_t candidate = 0; candidate < retained; ++candidate) {
                const uint32_t target = nearest[candidate].second;
                Emit(leaf, source, candidate, target, nearest[candidate].first, cache);
            }
        }
        return;
    }

    Vector<std::pair<float, uint32_t>> candidates(allocator_);
    candidates.reserve(point_count - 1);
    for (uint64_t source = begin; source < end; ++source) {
        candidates.clear();
        for (uint64_t target = 0; target < point_count; ++target) {
            if (source == target) {
                continue;
            }
            const uint64_t row = std::max(source, target);
            const uint64_t column = std::min(source, target);
            const float distance = distance_from_dot(
                leaf[source], leaf[target], distances[row * point_count + column]);
            candidates.emplace_back(distance, static_cast<uint32_t>(target));
        }
        const uint64_t retained = std::min<uint64_t>(neighbor_count, candidates.size());
        auto comparator = [&](const auto& lhs, const auto& rhs) {
            if (lhs.first != rhs.first) {
                return lhs.first < rhs.first;
            }
            const auto source_id = ids_[leaf[source]];
            const auto lhs_id = ids_[leaf[lhs.second]];
            const auto rhs_id = ids_[leaf[rhs.second]];
            const auto lhs_gap = id_gap(source_id, lhs_id);
            const auto rhs_gap = id_gap(source_id, rhs_id);
            if (lhs_gap != rhs_gap) {
                return lhs_gap < rhs_gap;
            }
            return lhs_id < rhs_id;
        };
        std::partial_sort(candidates.begin(),
                          candidates.begin() + static_cast<int64_t>(retained),
                          candidates.end(),
                          comparator);
        for (uint64_t candidate = 0; candidate < retained; ++candidate) {
            const uint32_t target = candidates[candidate].second;
            Emit(leaf, source, candidate, target, candidates[candidate].first, cache);
        }
    }
}

template <MetricType metric, uint64_t fixed_k>
void
PiPNNPipeline::build_small_leaf(const Leaf& leaf,
                                uint64_t requested_k,
                                PiPNNLeafTopK* cache,
                                LeafEdgeBatchScratch* edge_scratch,
                                pipnn_simd::VnniScratch* leaf_scratch) {
    UninitializedFloatBuffer matrix_buffer(
        checked_product(leaf.size(), dimensions_, "leaf matrix"), allocator_, "leaf matrix");
    auto* matrix = matrix_buffer.Data();
    const uint64_t neighbor_count = fixed_k == 0 ? requested_k : fixed_k;
    static_assert(metric == MetricType::METRIC_TYPE_L2SQR || metric == MetricType::METRIC_TYPE_IP);
    const uint64_t count = leaf.size();
    Vector<std::pair<float, uint32_t>> nearest(
        checked_product(count, neighbor_count, "leaf candidates"), allocator_);
    Vector<float> worst_distances(count, 0.0F, allocator_);
    Vector<InnerIdType> ids(count, allocator_);
    Vector<float> norms(count, 0.0F, allocator_);
    for (uint64_t point = 0; point < count; ++point) {
        ids[point] = ids_[leaf[point]];
        if constexpr (metric == MetricType::METRIC_TYPE_L2SQR) {
            norms[point] = norm_of(leaf[point]);
        }
    }
    auto less = [&](uint64_t source, const auto& lhs, const auto& rhs) {
        if (lhs.first != rhs.first) {
            return lhs.first < rhs.first;
        }
        const auto left_gap = id_gap(ids[source], ids[lhs.second]);
        const auto right_gap = id_gap(ids[source], ids[rhs.second]);
        return left_gap != right_gap ? left_gap < right_gap : ids[lhs.second] < ids[rhs.second];
    };
    auto from_dot = [&](uint64_t source, uint64_t target, float dot) {
        if (native_half()) {
            return distance_from_dot(leaf[source], leaf[target], dot);
        }
        if constexpr (metric == MetricType::METRIC_TYPE_L2SQR) {
            const float sum = norms[source] + norms[target];
            const float two_dot = 2.0F * dot;
            return std::max(0.0F, sanitize_distance(sum - two_dot));
        } else {
            return sanitize_distance(1.0F - dot);
        }
    };
    // Rows stay sorted by the full distance/ID comparator, so the last slot
    // is always the current worst candidate; no separate position array is needed.
    auto sorted_insert =
        [&](uint64_t source, auto* row, const std::pair<float, uint32_t>& candidate) {
            uint64_t pos = neighbor_count - 1;
            while (pos > 0 and less(source, candidate, row[pos - 1])) {
                row[pos] = row[pos - 1];
                --pos;
            }
            row[pos] = candidate;
        };
    auto offer = [&](uint64_t source, uint32_t target, float distance) {
        auto* row = nearest.data() + source * neighbor_count;
        const auto candidate = std::make_pair(distance, target);
        const uint64_t worst = neighbor_count - 1;
        if (not less(source, candidate, row[worst])) {
            return;
        }
        sorted_insert(source, row, candidate);
        worst_distances[source] = row[worst].first;
    };
    constexpr uint64_t strip_rows = LEAF_DOT_STRIP;
    static_assert(strip_rows > SMALL_TOP_K_LIMIT);
    UninitializedFloatBuffer dot_buffer(
        checked_product(std::min(count, strip_rows), count, "leaf dot strip"),
        allocator_,
        "leaf dot strip");
    for (uint64_t row_begin = 0; row_begin < count; row_begin += strip_rows) {
        const auto row_end = std::min(count, row_begin + strip_rows);

        for (uint64_t point = row_begin; point < row_end; ++point) {
            if (native_half()) {
                gather_row(leaf[point], matrix_buffer.Data(), point);
            } else {
                const auto* source = vector_by_local_id(leaf[point]);
                std::copy(source, source + dimensions_, matrix + point * dimensions_);
            }
        }

        const auto* dots = dot_buffer.Data();
        leaf_dot_strip(matrix, dimensions_, count, row_begin, row_end, dot_buffer.Data());
        if (row_begin == 0) {
            // Seed the first K+1 lists from their lower triangle. All later offers see
            // full lists, and every endpoint keeps ascending target order.
            for (uint64_t row = 1; row <= neighbor_count; ++row) {
                for (uint64_t column = 0; column < row; ++column) {
                    const auto distance = from_dot(row, column, dots[row * count + column]);
                    nearest[row * neighbor_count + column] = {distance,
                                                              static_cast<uint32_t>(column)};
                    nearest[column * neighbor_count + row - 1] = {distance,
                                                                  static_cast<uint32_t>(row)};
                }
            }
            for (uint64_t source = 0; source <= neighbor_count; ++source) {
                auto* row = nearest.data() + source * neighbor_count;
                std::sort(row, row + neighbor_count, [&](const auto& a, const auto& b) {
                    return less(source, a, b);
                });
                worst_distances[source] =
                    nearest[source * neighbor_count + neighbor_count - 1].first;
            }
        }

        for (uint64_t row = std::max(row_begin, neighbor_count + 1); row < row_end; ++row) {
            const auto* dot_row = dots + (row - row_begin) * count;
            std::array<std::pair<float, uint32_t>, SMALL_TOP_K_LIMIT> current;
            for (uint64_t column = 0; column < neighbor_count; ++column) {
                const auto distance = from_dot(row, column, dot_row[column]);
                current[column] = {distance, static_cast<uint32_t>(column)};
                offer(column, static_cast<uint32_t>(row), distance);
            }
            std::sort(current.data(),
                      current.data() + neighbor_count,
                      [&](const auto& a, const auto& b) { return less(row, a, b); });
            const uint64_t worst = neighbor_count - 1;
            float current_threshold = current[worst].first;
            for (uint64_t block_begin = neighbor_count; block_begin < row; block_begin += 32) {
                const uint64_t length = std::min<uint64_t>(32, row - block_begin);
                std::array<float, 32> buffered_distances;
                uint32_t eligible = 0;
                // A stale threshold is only looser: prefiltering cannot discard
                // a valid candidate. Survivors are rechecked in original column order.
                const float stale_threshold = current_threshold;
                // Let the compiler choose whether to vectorize this loop (#3474).
                for (uint64_t offset = 0; offset < length; ++offset) {
                    const uint64_t column = block_begin + offset;
                    const float distance = from_dot(row, column, dot_row[column]);
                    buffered_distances[offset] = distance;
                    eligible |= static_cast<uint32_t>(
                                    distance <= std::max(stale_threshold, worst_distances[column]))
                                << offset;
                }
                while (eligible != 0) {
                    const uint64_t offset = std::countr_zero(eligible);
                    eligible &= eligible - 1;
                    const uint64_t column = block_begin + offset;
                    const auto distance = buffered_distances[offset];
                    // Equal distances must still reach the ID tie-breaker.
                    if (distance > std::max(current_threshold, worst_distances[column])) {
                        continue;
                    }
                    const auto candidate = std::make_pair(distance, static_cast<uint32_t>(column));
                    if (less(row, candidate, current[worst])) {
                        sorted_insert(row, current.data(), candidate);
                        current_threshold = current[worst].first;
                    }
                    offer(column, static_cast<uint32_t>(row), distance);
                }
            }
            std::copy_n(current.data(), neighbor_count, nearest.data() + row * neighbor_count);
            worst_distances[row] = current[worst].first;
        }
    }
    if (cache != nullptr) {
        for (uint64_t source = 0; source < count; ++source) {
            const auto* row = nearest.data() + source * neighbor_count;
            for (uint64_t candidate = 0; candidate < neighbor_count; ++candidate) {
                const auto [distance, target] = row[candidate];
                Emit(leaf, source, candidate, target, distance, cache);
            }
        }
        return;
    }
    flush_small_leaf_topk(leaf, nearest, neighbor_count, *edge_scratch, *leaf_scratch);
}

pipnn_filter::RelativeHashes
PiPNNPipeline::relative_hashes(uint32_t source, uint32_t target) const {
    if (use_sq8_local_ || build_codes_ != nullptr) {
        const uint16_t* sk_src =
            sketches_u16_.Data() + static_cast<uint64_t>(source) * SKETCH_STRIDE;
        const uint16_t* sk_dst =
            sketches_u16_.Data() + static_cast<uint64_t>(target) * SKETCH_STRIDE;
        return {pipnn_simd::relative_hash16_u16(
                    sk_src, sk_dst, parameter_.hash_plane_count, COINCIDENT_HASH_FLAG),
                pipnn_simd::relative_hash16_u16(
                    sk_dst, sk_src, parameter_.hash_plane_count, COINCIDENT_HASH_FLAG)};
    }
    if (build_sketches_.Data() != nullptr) {
        const float* sk_src =
            build_sketches_.Data() + static_cast<uint64_t>(source) * SKETCH_STRIDE;
        const float* sk_dst =
            build_sketches_.Data() + static_cast<uint64_t>(target) * SKETCH_STRIDE;
        return {pipnn_simd::relative_hash16(
                    sk_src, sk_dst, parameter_.hash_plane_count, COINCIDENT_HASH_FLAG),
                pipnn_simd::relative_hash16(
                    sk_dst, sk_src, parameter_.hash_plane_count, COINCIDENT_HASH_FLAG)};
    }
    const auto planes = parameter_.hash_plane_count;
    return filters_.hashes(sketches_rows_->Row(source), sketches_rows_->Row(target), planes);
}

void
PiPNNPipeline::Emit(const Leaf& leaf,
                    uint32_t source,
                    uint32_t rank,
                    uint32_t target,
                    float distance,
                    PiPNNLeafTopK* cache) {
    if (cache != nullptr) {
        cache->Row(source).Set(rank, {target, distance});
    } else {
        insert_pair(leaf[source], leaf[target], distance);
    }
}

void
PiPNNPipeline::insert_pair(uint32_t source, uint32_t target, float distance) {
    if (source == target) {
        return;
    }
    const auto hashes = relative_hashes(source, target);
    const auto key = distance_order_key(distance);
    insert_prehashed_batch(source, &target, &key, &hashes.forward, 1);
    insert_prehashed_batch(target, &source, &key, &hashes.reverse, 1);
}

// Caller owns the source row or holds its lock.
void
PiPNNPipeline::MergeCandidate(ReservoirState& state,
                              ReservoirEntry* row,
                              const ReservoirEntry& candidate) {
    const auto [target, hash, distance_key] = candidate;
    const auto incoming_key = std::make_tuple(distance_key, ids_[target], hash);

    if (state.size == reservoir_size_) {
        const auto& farthest = row[state.farthest];
        const auto farthest_key =
            std::make_tuple(farthest.distance, ids_[farthest.neighbor], farthest.hash);
        if (incoming_key >= farthest_key) {
            return;
        }
    }

    const bool is_coincident = (hash & COINCIDENT_HASH_FLAG) != 0;
    for (uint16_t index = 0; index < state.size; ++index) {
        auto& entry = row[index];
        const bool match = is_coincident ? (entry.neighbor == target) : (entry.hash == hash);
        if (not match) {
            continue;
        }
        if (incoming_key < std::make_tuple(entry.distance, ids_[entry.neighbor], entry.hash)) {
            const bool was_farthest = index == state.farthest;
            entry = ReservoirEntry{target, hash, distance_key};
            if (was_farthest) {
                update_farthest(state, row);
            }
        }
        return;
    }

    if (state.size < reservoir_size_) {
        const uint16_t inserted = state.size;
        row[inserted] = ReservoirEntry{target, hash, distance_key};
        ++state.size;
        if (inserted == 0 or incoming_key > std::make_tuple(row[state.farthest].distance,
                                                            ids_[row[state.farthest].neighbor],
                                                            row[state.farthest].hash)) {
            state.farthest = inserted;
        }
        return;
    }

    row[state.farthest] = ReservoirEntry{target, hash, distance_key};
    update_farthest(state, row);
}

void
PiPNNPipeline::update_farthest(ReservoirState& state, const ReservoirEntry* row) {
    state.farthest = 0;
    for (uint16_t index = 1; index < state.size; ++index) {
        const auto& candidate = row[index];
        const auto& farthest = row[state.farthest];
        if (std::make_tuple(candidate.distance, ids_[candidate.neighbor], candidate.hash) >
            std::make_tuple(farthest.distance, ids_[farthest.neighbor], farthest.hash)) {
            state.farthest = index;
        }
    }
}

void
PiPNNPipeline::insert_prehashed_batch(uint32_t source,
                                      const uint32_t* targets,
                                      const uint16_t* dist_keys,
                                      const uint16_t* hashes,
                                      uint64_t count) {
    if (count == 0) {
        return;
    }

    SpinLockGuard lock(spinlocks_, source);
    if (warm_build_) {
        seed_cached_row(source);
    }

    uint16_t* hashes_row = res_hashes_row(source);
    uint16_t* dists_row = res_dists_row(source);
    uint32_t* neighbors_row = res_neighbors_row(source);
    auto& state = reservoir_states_[source];
    const auto& simd = pipnn_simd::get_dispatch();
    bool modified = false;

    for (uint64_t e = 0; e < count; ++e) {
        const uint32_t target = targets[e];
        if (source == target) {
            continue;
        }
        const uint16_t distance_key = dist_keys[e];

        // Fast early-exit BEFORE hash lookup.
        if (state.size == reservoir_size_ and distance_key > state.farthest_dist) {
            continue;
        }

        const uint16_t hash = hashes[e];
        const InnerIdType target_id = id_of(target);

        if (state.size == reservoir_size_ and distance_key == state.farthest_dist) {
            const uint16_t f = state.farthest;
            const InnerIdType far_id = id_of(neighbors_row[f]);
            if (target_id > far_id or (target_id == far_id and hash >= hashes_row[f])) {
                continue;
            }
        }

        const bool is_coincident = (hash & COINCIDENT_HASH_FLAG) != 0;
        const uint16_t pos = is_coincident ? simd.find_id_u32(neighbors_row, state.size, target)
                                           : simd.find_hash_u16(hashes_row, state.size, hash);

        if (pos < state.size) {
            const uint16_t old_dist = dists_row[pos];
            bool better = (distance_key < old_dist);
            if (not better and distance_key == old_dist) {
                const InnerIdType old_id = id_of(neighbors_row[pos]);
                better = (target_id < old_id) or (target_id == old_id and hash < hashes_row[pos]);
            }
            if (better) {
                const bool was_farthest = (pos == state.farthest);
                neighbors_row[pos] = target;
                hashes_row[pos] = hash;
                dists_row[pos] = distance_key;
                modified = true;
                if (was_farthest) {
                    update_farthest(source);
                }
            }
            continue;
        }

        if (state.size < reservoir_size_) {
            const uint16_t inserted = state.size;
            neighbors_row[inserted] = target;
            hashes_row[inserted] = hash;
            dists_row[inserted] = distance_key;
            ++state.size;
            modified = true;
            if (inserted == 0) {
                state.farthest = 0;
                state.farthest_dist = distance_key;
            } else if (distance_key > state.farthest_dist) {
                state.farthest = inserted;
                state.farthest_dist = distance_key;
            } else if (distance_key == state.farthest_dist) {
                const uint16_t f = state.farthest;
                const InnerIdType far_id = id_of(neighbors_row[f]);
                if (target_id > far_id or (target_id == far_id and hash > hashes_row[f])) {
                    state.farthest = inserted;
                    state.farthest_dist = distance_key;
                }
            }
            continue;
        }

        const uint16_t f = state.farthest;
        neighbors_row[f] = target;
        hashes_row[f] = hash;
        dists_row[f] = distance_key;
        modified = true;
        update_farthest(source);
    }
    if (modified and warm_build_ and reuse_graph_) {
        clean_graph_rows_[source] = 0;
    }
}

void
PiPNNPipeline::update_farthest(uint32_t source) {
    auto& state = reservoir_states_[source];
    const uint16_t* hashes_row = res_hashes_row(source);
    const uint16_t* dists_row = res_dists_row(source);
    const uint32_t* neighbors_row = res_neighbors_row(source);

    uint16_t best_dist = 0;
    state.farthest = pipnn_simd::find_farthest_slot_u16(
        dists_row, hashes_row, neighbors_row, ids_.data(), ids_is_identity_, state.size, best_dist);
    state.farthest_dist = best_dist;
}

float
PiPNNPipeline::pair_distance(uint32_t lhs, uint32_t rhs) const {
    if (build_codes_ != nullptr) {
        const auto& a = rq_rows_[lhs];
        const auto& b = rq_rows_[rhs];
        return pipnn_simd::get_dispatch().rabitq_pair(a, b, dimensions_, metric_kind());
    }
    if (codes_ != nullptr) {
        return sanitize_distance(codes_->ComputePairVectors(ids_[lhs], ids_[rhs]));
    }
    if (use_sq8_local_) {
        return pipnn_simd::quantized_pair_distance(
            q_data_u8_.Data() + static_cast<size_t>(lhs) * q_stride_,
            q_meta_.Data()[lhs],
            q_data_u8_.Data() + static_cast<size_t>(rhs) * q_stride_,
            q_meta_.Data()[rhs],
            dimensions_,
            q_stride_,
            metric_kind());
    }
    if (native_half()) {
        return distance_from_dot(
            lhs, rhs, pipnn_half::Dot(half_row(lhs), half_row(rhs), dimensions_, half_format()));
    }
    const auto* left = vector_by_local_id(lhs);
    const auto* right = vector_by_local_id(rhs);
    const float dot = FP32ComputeIP(left, right, dimensions_);
    return distance_from_dot(lhs, rhs, dot);
}

float
PiPNNPipeline::distance_from_dot(uint32_t lhs, uint32_t rhs, float dot) const {
    if (codes_ != nullptr) {
        return sanitize_distance(dot);
    }
    if (metric_ == MetricType::METRIC_TYPE_L2SQR) {
        const float sum = norm_of(lhs) + norm_of(rhs);
        const float two_dot = 2.0F * dot;
        return std::max(0.0F, sanitize_distance(sum - two_dot));
    }
    if (metric_ == MetricType::METRIC_TYPE_IP) {
        return sanitize_distance(1.0F - dot);
    }
    const float similarity = std::clamp(dot * norm_of(lhs) * norm_of(rhs), -1.0F, 1.0F);
    return sanitize_distance(1.0F - similarity);
}

void
PiPNNPipeline::robust_prune(uint32_t source, uint16_t size, PruneScratch& scratch) const {
    auto& ordered_keys = scratch.ordered_keys;
    ordered_keys.clear();
    if (size > 0 and res_row_base(source) != nullptr) {
        const uint16_t* dists_row = res_dists_row(source);
        const uint32_t* neighbors_row = res_neighbors_row(source);
        ordered_keys.reserve(size);
        for (uint16_t index = 0; index < size; ++index) {
            ordered_keys.emplace_back(dists_row[index], neighbors_row[index]);
        }
    }
    robust_prune_ordered(source, scratch);
}

void
PiPNNPipeline::robust_prune(uint32_t source,
                            const ReservoirEntry* row,
                            uint16_t size,
                            PruneScratch& scratch) const {
    auto& ordered_keys = scratch.ordered_keys;
    ordered_keys.clear();
    ordered_keys.reserve(size);
    for (uint16_t index = 0; index < size; ++index) {
        ordered_keys.emplace_back(row[index].distance, row[index].neighbor);
    }
    robust_prune_ordered(source, scratch);
}

void
PiPNNPipeline::robust_prune_ordered(uint32_t source, PruneScratch& scratch) const {
    auto& ordered_keys = scratch.ordered_keys;
    auto& ordered = scratch.ordered;
    auto& ordered_ids = scratch.ordered_ids;
    auto& ordered_dists = scratch.ordered_dists;
    auto& selected = scratch.selected;
    auto& result = scratch.neighbors;
    const auto size = static_cast<uint16_t>(ordered_keys.size());

    ordered.clear();
    selected.clear();
    result.clear();
    const auto source_id = ids_[source];
    auto comparator = [&](const auto& lhs, const auto& rhs) {
        if (lhs.first != rhs.first) {
            return lhs.first < rhs.first;
        }
        const auto lhs_id = ids_[lhs.second];
        const auto rhs_id = ids_[rhs.second];
        const auto lhs_gap = id_gap(source_id, lhs_id);
        const auto rhs_gap = id_gap(source_id, rhs_id);
        if (lhs_gap != rhs_gap) {
            return lhs_gap < rhs_gap;
        }
        return lhs_id < rhs_id;
    };
    std::sort(ordered_keys.begin(), ordered_keys.end(), comparator);

    const uint64_t max_degree = graph_->MaximumDegree();
    // Use the original arithmetic path for a zero step as well. The adaptive
    // callback boundary can otherwise change floating-point rounding at a pruning tie.
    if (parameter_.adaptive_pruning and parameter_.adaptive_pruning_adjust_step != 0.0F) {
        ordered.reserve(size);
        for (const auto& [dist_key, cand] : ordered_keys) {
            ordered.emplace_back(distance_from_order_key(dist_key), cand);
        }
        const auto positions = select_pipnn_edges_adaptive(
            ordered,
            max_degree,
            parameter_.alpha,
            parameter_.adaptive_pruning_adjust_step,
            [this](uint32_t lhs, uint32_t rhs) { return pair_distance(lhs, rhs); },
            allocator_);
        result.reserve(positions.size());
        for (const auto position : positions) {
            result.emplace_back(ids_[ordered[position].second]);
        }
        return;
    }

    if (use_sq8_local_ || build_codes_ != nullptr) {
        ordered_ids.resize(size);
        ordered_dists.resize(size);
        for (uint16_t index = 0; index < size; ++index) {
            ordered_ids[index] = ordered_keys[index].second;
            ordered_dists[index] = distance_from_order_key(ordered_keys[index].first);
        }
        if (selected.size() < max_degree) {
            selected.resize(max_degree);
        }
        uint32_t kept;
        if (build_codes_ != nullptr) {
            kept = pipnn_simd::get_dispatch().rabitq_robust_prune(rq_rows_.data(),
                                                                  dimensions_,
                                                                  metric_kind(),
                                                                  ordered_ids.data(),
                                                                  ordered_dists.data(),
                                                                  size,
                                                                  static_cast<uint32_t>(max_degree),
                                                                  parameter_.alpha,
                                                                  selected.data());
        } else {
            kept = pipnn_simd::quantized_robust_prune_panels(q_data_u8_.Data(),
                                                             q_meta_.Data(),
                                                             dimensions_,
                                                             q_dim_pad4_,
                                                             q_stride_,
                                                             metric_kind(),
                                                             ordered_ids.data(),
                                                             ordered_dists.data(),
                                                             size,
                                                             static_cast<uint32_t>(max_degree),
                                                             parameter_.alpha,
                                                             selected.data());
        }
        result.reserve(kept);
        for (uint32_t i = 0; i < kept; ++i) {
            result.emplace_back(ids_[selected[i]]);
        }
        return;
    }

    selected.reserve(std::min<uint64_t>(ordered_keys.size(), max_degree));
    for (uint64_t candidate_index = 0; candidate_index < ordered_keys.size(); ++candidate_index) {
        constexpr uint64_t prefetch_distance = 4;
        if (codes_ == nullptr && candidate_index + prefetch_distance < ordered_keys.size()) {
            const auto local_id = ordered_keys[candidate_index + prefetch_distance].second;
            if (native_half()) {
                const auto* future = reinterpret_cast<const char*>(half_row(local_id));
                const uint64_t bytes = dimensions_ * sizeof(uint16_t);
                for (uint64_t offset = 0; offset < bytes; offset += 64) {
                    Prefetch(future + offset);
                }
            } else {
                const auto* future = vector_by_local_id(local_id);
                for (uint64_t dim = 0; dim < dimensions_; dim += 16) {
                    Prefetch(future + dim);
                }
            }
        }
        const float source_distance = distance_from_order_key(ordered_keys[candidate_index].first);
        const uint32_t candidate = ordered_keys[candidate_index].second;
        bool keep = true;
        for (const auto neighbor : selected) {
            if (parameter_.alpha * pair_distance(neighbor, candidate) < source_distance) {
                keep = false;
                break;
            }
        }
        if (keep) {
            selected.emplace_back(candidate);
            if (selected.size() == max_degree) {
                break;
            }
        }
    }

    result.reserve(selected.size());
    for (const auto neighbor : selected) {
        result.emplace_back(ids_[neighbor]);
    }
}

bool
PiPNNPipeline::certify_cached_graph(uint32_t source, PruneScratch& scratch) const {
    if (parameter_.adaptive_pruning or cached_rows_[source] == 0) {
        return false;
    }
    const auto& cache = *imported_cache_;
    const auto old = new_to_old_[source];
    const auto begin = cache.graph_offsets[old];
    const auto end = cache.graph_offsets[old + 1];
    if (begin == end) {
        return false;
    }
    const uint8_t* row_base = res_row_base(source);
    const auto size = reservoir_states_.empty() ? uint16_t{0} : reservoir_states_[source].size;
    if (row_base == nullptr or size == 0) {
        return false;
    }
    const uint32_t* neighbors_row = res_neighbors_row(source);
    const uint16_t* dists_row = res_dists_row(source);
    scratch.certified_edges.clear();
    scratch.selected_flags.assign(size, 0);
    const auto source_new_id = ids_[source];
    const auto source_old_id = cache.inner_ids[old];
    auto less = [](uint64_t lhs_gap,
                   InnerIdType lhs_id,
                   uint16_t lhs_key,
                   uint64_t rhs_gap,
                   InnerIdType rhs_id,
                   uint16_t rhs_key) {
        return std::tie(lhs_key, lhs_gap, lhs_id) < std::tie(rhs_key, rhs_gap, rhs_id);
    };
    constexpr uint32_t missing = std::numeric_limits<uint32_t>::max();
    for (uint64_t edge = begin; edge < end; ++edge) {
        const auto old_selected = cache.graph_targets[edge];
        const auto selected = old_to_new_[old_selected];
        if (selected == missing) {
            return false;
        }
        const auto distance = cache.graph_distances[edge];
        uint16_t found_pos = size;
        for (uint16_t pos = 0; pos < size; ++pos) {
            if (neighbors_row[pos] == selected and dists_row[pos] == distance) {
                found_pos = pos;
                break;
            }
        }
        if (found_pos == size) {
            return false;
        }
        scratch.selected_flags[found_pos] = 1;
        const auto new_id = ids_[selected];
        const auto new_gap = id_gap(source_new_id, new_id);
        const auto old_id = cache.inner_ids[old_selected];
        const auto old_gap = id_gap(source_old_id, old_id);
        if (not scratch.certified_edges.empty()) {
            const auto& prev = scratch.certified_edges.back();
            if (cache.strict_tie_order) {
                if (not less(prev.new_gap, prev.new_id, prev.distance, new_gap, new_id, distance)) {
                    return false;
                }
            } else if (prev.distance > distance) {
                return false;
            }
        }
        scratch.certified_edges.push_back(
            CertifiedEdge{selected, old_selected, distance, new_gap, new_id, old_gap, old_id});
    }
    const auto& last_edge = scratch.certified_edges.back();
    const bool full_degree = scratch.certified_edges.size() == graph_->MaximumDegree();
    const auto old_begin = cache.targets.begin() + static_cast<int64_t>(cache.offsets[old]);
    const auto old_end = cache.targets.begin() + static_cast<int64_t>(cache.offsets[old + 1]);
    for (uint64_t i = 0; i < size; ++i) {
        if (scratch.selected_flags[i] != 0) {
            continue;
        }
        const auto candidate = neighbors_row[i];
        const auto distance = dists_row[i];
        const auto cand_new_id = ids_[candidate];
        const auto cand_new_gap = id_gap(source_new_id, cand_new_id);
        if (full_degree and
            (cache.strict_tie_order ? less(last_edge.new_gap,
                                           last_edge.new_id,
                                           last_edge.distance,
                                           cand_new_gap,
                                           cand_new_id,
                                           distance)
                                    : last_edge.distance < distance)) {
            continue;
        }
        // Previously rejected candidates retain their proof if their relative order
        // against every selected neighbor survives inner-ID remapping.
        const auto old_target = new_to_old_[candidate];
        bool old_proof = false;
        if (old_target != missing) {
            const auto found = std::lower_bound(old_begin, old_end, old_target);
            old_proof = found != old_end and *found == old_target;
            if (old_proof) {
                const auto position = static_cast<uint64_t>(found - cache.targets.begin());
                old_proof = cache.distances[position] == distance;
            }
            if (old_proof and cache.strict_tie_order) {
                const auto cand_old_id = cache.inner_ids[old_target];
                const auto cand_old_gap = id_gap(source_old_id, cand_old_id);
                for (const auto& edge : scratch.certified_edges) {
                    const bool earlier = less(edge.old_gap,
                                              edge.old_id,
                                              edge.distance,
                                              cand_old_gap,
                                              cand_old_id,
                                              distance);
                    const bool new_earlier = less(edge.new_gap,
                                                  edge.new_id,
                                                  edge.distance,
                                                  cand_new_gap,
                                                  cand_new_id,
                                                  distance);
                    if (earlier != new_earlier) {
                        old_proof = false;
                        break;
                    }
                }
            }
        }
        if (old_proof) {
            continue;
        }
        if (not native_half()) {
            const auto* future = vector_by_local_id(candidate);
            for (uint64_t dim = 0; dim < dimensions_; dim += 16) {
                Prefetch(future + dim);
            }
        }
        bool blocked = false;
        const float cand_dist = distance_from_order_key(distance);
        for (const auto& edge : scratch.certified_edges) {
            if (less(edge.new_gap,
                     edge.new_id,
                     edge.distance,
                     cand_new_gap,
                     cand_new_id,
                     distance) and
                parameter_.alpha * pair_distance(edge.target, candidate) < cand_dist) {
                blocked = true;
                break;
            }
        }
        if (not blocked) {
            return false;
        }
    }
    return true;
}

// A streaming Add usually splits one parent into a handful of uneven children.
// Schedule disjoint strips from all children together; each phase drains the pool
// before readers consume the triangle or the new leaf caches become visible.
bool
PiPNNPipeline::cache_split_rows(const Leaves& leaves, std::vector<PiPNNCachedLeaf>& caches) {
    if ((thread_pool_ == nullptr) || leaves.size() >= thread_count_ || thread_count_ <= 1) {
        return false;
    }
    uint64_t values = 0;
    uint64_t largest = 0;
    for (const auto& leaf : leaves) {
        const uint64_t n = leaf.size();
        // Bound additional FP32 scratch to 4 MiB. For large batches keep the
        // established leaf-level schedule and the streaming FP32 kernels.
        if (n > 1024 || ((codes_ == nullptr) && (metric_ == MetricType::METRIC_TYPE_COSINE ||
                                                 leaf_neighbor_count(n) > SMALL_TOP_K_LIMIT))) {
            return false;
        }
        values += n * n;
        if (values > uint64_t{1024} * 1024) {
            return false;
        }
        largest = std::max(largest, n);
    }
    if (largest < LEAF_DOT_STRIP) {
        return false;
    }

    struct Child {
        std::vector<InnerIdType> targets;
        std::optional<UninitializedFloatBuffer> vectors, distances;
    };
    struct Strip {
        uint64_t child, begin, end;
    };
    std::vector<Child> children(leaves.size());
    std::vector<Strip> strips;
    const uint64_t width = (codes_ != nullptr) ? 8 : LEAF_DOT_STRIP;
    for (uint64_t i = 0; i < leaves.size(); ++i) {
        const auto& leaf = leaves[i];
        const uint64_t n = leaf.size();
        if (n < 2) {
            continue;
        }
        auto& child = children[i];
        caches[i].nearest = PiPNNLeafTopK(n, leaf_neighbor_count(n));
        child.distances.emplace(n * n, allocator_, "split distances");
        if (codes_ != nullptr) {
            child.targets.reserve(n);
            for (auto point : leaf) {
                child.targets.push_back(ids_[point]);
            }
        } else {
            child.vectors.emplace(
                checked_product(n, dimensions_, "split vectors"), allocator_, "split vectors");
        }
        // High rows touch more targets. Give them to the first available workers.
        for (uint64_t end = n; end != 0;) {
            const uint64_t begin = (end - 1) / width * width;
            strips.push_back({i, begin, end});
            end = begin;
        }
    }
    auto visit_strips = [&](auto task) {
        parallel_for(strips.size(), 1, [&](uint64_t begin, uint64_t end) {
            for (auto i = begin; i < end; ++i) {
                task(strips[i]);
            }
        });
    };
    if (codes_ == nullptr) {
        visit_strips([&](const Strip& s) {
            auto* data = children[s.child].vectors->Data();
            for (auto i = s.begin; i < s.end; ++i) {
                gather_row(leaves[s.child][i], data, i);
            }
        });
    }
    visit_strips([&](const Strip& s) {
        auto& child = children[s.child];
        const uint64_t n = leaves[s.child].size();
        auto* out = child.distances->Data() + s.begin * n;
        if (codes_ != nullptr) {
            const auto ids = std::span<const InnerIdType>(child.targets);
            code_distances(*codes_, ids.subspan(s.begin, s.end - s.begin), ids, out, s.begin);
        } else {
            leaf_dot_strip(child.vectors->Data(), dimensions_, n, s.begin, s.end, out);
        }
    });
    visit_strips([&](const Strip& s) {
        auto& nearest = caches[s.child].nearest;
        select_leaf_neighbors(leaves[s.child],
                              &nearest,
                              children[s.child].distances->Data(),
                              nearest.Width(),
                              s.begin,
                              s.end);
    });
    return true;
}

void
PiPNNPipeline::CachePartition(Leaves& leaves, PiPNNIncrementalState& state) {
    const auto offset = state.leaves.size();
    std::vector<PiPNNCachedLeaf> caches(leaves.size());
    const bool rebuilt = offset != 0 && cache_split_rows(leaves, caches);
    parallel_for(leaves.size(), 1, [&](uint64_t begin, uint64_t end) {
        for (size_t i = begin; i < end; ++i) {
            auto& leaf = leaves[i];
            for (auto* terminal : leaf.terminals) {
                terminal->leaf = offset + i;
            }
            auto& cached = caches[i];
            cached.points.assign(leaf.begin(), leaf.end());
            if (!rebuilt) {
                build_leaf(leaf, &cached.nearest);
            }
        }
    });
    if (state.leaves.empty()) {
        state.leaves.swap(caches);
    } else {
        state.leaves.insert(state.leaves.end(),
                            std::make_move_iterator(caches.begin()),
                            std::make_move_iterator(caches.end()));
    }
}

void
PiPNNPipeline::update_existing_edges(uint32_t source,
                                     uint64_t first_new,
                                     const PiPNNIncrementalState& state,
                                     ReservoirState& candidates,
                                     ReservoirEntry* row,
                                     EdgeUpdateScratch& scratch) {
    auto& [incoming, incumbents, neighbors] = scratch;
    neighbors.clear();
    graph_->GetNeighbors(ids_[source], neighbors);
    incumbents.clear();
    // Sanitized distances encode at most +infinity (0xff80).
    constexpr uint16_t unknown_distance = UINT16_MAX;
    auto edge_distance = [&](ReservoirEntry& edge) {
        if (edge.distance == unknown_distance) {
            edge.distance = distance_order_key(pair_distance(source, edge.neighbor));
        }
        return edge.distance;
    };
    // The row initially contains just the batch's candidates. When capacity
    // cannot bind, an incumbent can exclude a newcomer only in the same bucket.
    const bool capacity_can_bind = candidates.size + neighbors.size() > reservoir_size_;
    for (const auto id : neighbors) {
        const auto local = state.LocalId(id);
        auto& edge = incumbents.emplace_back(
            local, relative_hashes(source, local).forward, unknown_distance);
        auto* end = row + candidates.size;
        if (capacity_can_bind ||
            ((edge.hash & COINCIDENT_HASH_FLAG) == 0 &&
             std::any_of(row, end, [&](const auto& e) { return e.hash == edge.hash; }))) {
            edge_distance(edge);
            MergeCandidate(candidates, row, edge);
        }
    }
    incoming.clear();
    std::copy_if(
        row, row + candidates.size, std::back_inserter(incoming), [first_new](const auto& entry) {
            return entry.neighbor >= first_new;
        });
    // Reservoir insertion is parallel. Make batch competition independent of arrival order.
    std::sort(incoming.begin(), incoming.end(), [&](const auto& lhs, const auto& rhs) {
        return std::tie(lhs.distance, ids_[lhs.neighbor]) <
               std::tie(rhs.distance, ids_[rhs.neighbor]);
    });
    bool changed = false;
    for (const auto& candidate : incoming) {
        if (neighbors.size() < graph_->MaximumDegree()) {
            incumbents.push_back(candidate);
            neighbors.push_back(ids_[candidate.neighbor]);
            changed = true;
            continue;
        }
        // Break nearest-hash ties by the farthest source distance, then largest ID.
        auto hamming = [&](const ReservoirEntry& edge) {
            return std::popcount(
                static_cast<unsigned>((edge.hash ^ candidate.hash) & ~COINCIDENT_HASH_FLAG));
        };
        auto competitor = incumbents.begin();
        auto closest = hamming(*competitor);
        for (auto it = competitor + 1; it != incumbents.end(); ++it) {
            const auto bits = hamming(*it);
            if (bits < closest ||
                (bits == closest &&
                 std::make_pair(edge_distance(*it), ids_[it->neighbor]) >
                     std::make_pair(edge_distance(*competitor), ids_[competitor->neighbor]))) {
                competitor = it;
                closest = bits;
            }
        }
        if (candidate.distance < edge_distance(*competitor)) {
            neighbors[competitor - incumbents.begin()] = ids_[candidate.neighbor];
            *competitor = candidate;
            changed = true;
        }
    }
    if (changed) {
        graph_->InsertNeighborsById(ids_[source], neighbors);
    }
}

void
PiPNNPipeline::ReplayAdd(const PiPNNIncrementalState& state,
                         uint64_t first_new,
                         std::span<const size_t> hit_leaves,
                         std::span<const ReplayRows> rows) {
    const uint64_t batch = ids_.size() - first_new;
    // Keep small Adds cheap and give the pool enough independent shards for larger batches.
    const uint64_t shards = (thread_pool_ != nullptr) && thread_count_ > 1
                                ? std::min<uint64_t>(ids_.size(), batch < 8 ? 8 : 64)
                                : 1;
    const uint64_t chunks = std::clamp<uint64_t>((hit_leaves.size() + 15) / 16, 1, 128);
    std::vector<Vector<AddCandidate>> buffers;
    buffers.reserve(chunks * shards);
    for (uint64_t i = 0; i < chunks * shards; ++i) {
        buffers.emplace_back(allocator_);
    }
    // Each leaf task owns its buffers. Both directions share the leaf's distance key.
    parallel_for(chunks, 1, [&](uint64_t begin, uint64_t end) {
        for (uint64_t chunk = begin; chunk < end; ++chunk) {
            auto* output = buffers.data() + chunk * shards;
            auto submit = [&](uint32_t u, const PiPNNLocalNeighbor& neighbor) {
                const auto v = neighbor.target;
                if (u == v || (u < first_new && v < first_new)) {
                    return;
                }
                const auto hashes = relative_hashes(u, v);
                const auto key = distance_order_key(neighbor.distance);
                output[u % shards].push_back({u, {v, hashes.forward, key}});
                output[v % shards].push_back({v, {u, hashes.reverse, key}});
            };
            for (uint64_t pos = hit_leaves.size() * chunk / chunks;
                 pos < hit_leaves.size() * (chunk + 1) / chunks;
                 ++pos) {
                visit_leaf_candidates(state.leaves[hit_leaves[pos]],
                                      pos < rows.size() ? &rows[pos] : nullptr,
                                      submit);
            }
        }
    });
    // All events for a source now have a single owner. Consume one bounded reservoir at a time.
    parallel_for(shards, 1, [&](uint64_t begin, uint64_t end) {
        Vector<ReservoirEntry> row(reservoir_size_, allocator_);
        PruneScratch prune(allocator_);
        EdgeUpdateScratch update(allocator_);
        for (uint64_t shard = begin; shard < end; ++shard) {
            const auto grouped =
                group_add_candidates(buffers, shard, shards, ids_.size(), allocator_);
            auto it = grouped.begin();
            auto collect = [&](uint32_t source) {
                ReservoirState candidates;
                while (it != grouped.end() && it->source == source) {
                    MergeCandidate(candidates, row.data(), it->entry);
                    ++it;
                }
                return candidates;
            };
            while (it != grouped.end() && it->source < first_new) {
                const auto source = it->source;
                auto candidates = collect(source);
                update_existing_edges(source, first_new, state, candidates, row.data(), update);
            }
            // Every new ID owns a graph row, including singleton leaves with no candidates.
            const auto first = first_new + (shard + shards - first_new % shards) % shards;
            for (uint64_t source = first; source < ids_.size(); source += shards) {
                const auto candidates = collect(source);
                robust_prune(source, row.data(), candidates.size, prune);
                graph_->InsertNeighborsById(ids_[source], prune.neighbors);
            }
        }
    });
}

void
PiPNNPipeline::BuildCached(PiPNNIncrementalState& state) {
    ids_ = state.ids;
    update_ids_identity();
    prepare_build_reservoirs(/*allow_sq8_local=*/false);
    prepare_sketches(&state);
    auto leaves = partition(&state.root);
    CachePartition(leaves, state);
    state.UpdateLeafDepths(state.root, 0);
    parallel_for(state.leaves.size(), 4, [&](uint64_t begin, uint64_t end) {
        for (uint64_t i = begin; i < end; ++i) {
            visit_leaf_candidates(state.leaves[i], nullptr, [&](uint32_t u, const auto& neighbor) {
                insert_pair(u, neighbor.target, neighbor.distance);
            });
        }
    });
    write_graph();
}

void
PiPNNPipeline::RouteBatch(const PiPNNRoute& route,
                          Leaf points,
                          LeafAdditions& additions,
                          PiPNNIncrementalState& state) const {
    struct NodeBatch {
        const PiPNNRoute* node;
        Leaf points;
    };
    std::vector<NodeBatch> pending;
    // Merged terminals can share a leaf or replacement tree. Only the caller
    // publishes to additions, in route order, after a wave of workers has joined.
    auto dispatch = [&](const PiPNNRoute& start, Leaf& group) {
        if (group.empty()) {
            return;
        }
        const auto* node = &start;
        while (node->children.empty()) {
            const auto& replacement = state.leaves.at(node->leaf).replacement;
            if (replacement.children.empty() && replacement.leaf == UINT32_MAX) {
                auto& target = additions.try_emplace(node->leaf, allocator_).first->second;
                target.insert(target.end(), group.begin(), group.end());
                return;
            }
            node = &replacement;
        }
        pending.push_back({node, std::move(group)});
    };
    dispatch(route, points);
    bool root = true;
    while (!pending.empty()) {
        std::vector<NodeBatch> layer;
        layer.swap(pending);
        std::vector<Leaves> children(layer.size(), Leaves(allocator_));
        auto assign = [&](uint64_t i, AssignmentMode mode) {
            const auto& [node, group] = layer[i];
            // The first branching node stays the effective root when terminal leaves split.
            auto* cache = mode == AssignmentMode::ROUTE_ROOT ? &state.root_leader_vectors : nullptr;
            children[i] = assign_to_leaders(group, node->leaders, node->fanout, mode, cache);
        };
        if (root) {
            assign(0, AssignmentMode::ROUTE_ROOT);
            root = false;
        } else {
            // Each worker routes a whole node without submitting nested pool jobs.
            parallel_for(layer.size(), 1, [&](uint64_t begin, uint64_t end) {
                for (uint64_t i = begin; i < end; ++i) {
                    assign(i, AssignmentMode::SERIAL);
                }
            });
        }
        for (uint64_t i = 0; i < layer.size(); ++i) {
            for (uint64_t j = 0; j < children[i].size(); ++j) {
                dispatch(layer[i].node->children[j], children[i][j]);
            }
        }
    }
}

void
PiPNNPipeline::ExtendLeaf(PiPNNCachedLeaf& leaf, const Leaf& batch, ReplayRows& changes) const {
    const auto m = leaf.points.size();
    const auto b = batch.size();
    const auto n = m + b;
    const auto old_k = leaf.nearest.Width();
    auto requested = n < parameter_.min_leaf_size ? std::max(parameter_.leaf_neighbor_count,
                                                             MIN_UNDERSIZED_LEAF_NEIGHBOR_COUNT)
                                                  : parameter_.leaf_neighbor_count;
    const auto k = std::min<uint64_t>(requested, n - 1);
    // A single append can touch thousands of leaves. Bound spare member IDs in each
    // leaf while retaining geometric growth for repeated inserts.
    if (n > leaf.points.capacity()) {
        const auto next =
            std::min<uint64_t>(parameter_.max_leaf_size, m + std::max<size_t>(8, m / 8));
        leaf.points.reserve(std::max<uint64_t>(n, next));
    }
    leaf.points.insert(leaf.points.end(), batch.begin(), batch.end());
    if (k == 0U) {
        return;
    }
    // Read coordinates in place. One inner product supplies both endpoints' top-k updates.
    UninitializedFloatBuffer dots(
        checked_product(b, n, "incremental products"), allocator_, "incremental products");
    if (codes_ != nullptr) {
        Vector<InnerIdType> targets(allocator_);
        for (auto id : leaf.points) {
            targets.push_back(ids_[id]);
        }
        code_distances(
            *codes_, std::span<const InnerIdType>(targets).subspan(m), targets, dots.Data(), m);
    } else {
        const auto processed = ComputePiPNNOldRowTiles(
            rows_.data(), leaf.points.data(), m, b, dimensions_, dots.Data());
        for (size_t i = processed; i + 1 < n; ++i) {
            const auto* point = vector_by_local_id(leaf.points[i]);
            size_t j = std::max(m, i + 1);
            for (; j + 4 <= n; j += 4) {
                auto* out = dots.Data() + (j - m) * n + i;
                // The batch kernel adds its products to the four output slots.
                out[0] = out[n] = out[2 * n] = out[3 * n] = 0.0F;
                FP32ComputeIPBatch4(point,
                                    dimensions_,
                                    vector_by_local_id(leaf.points[j]),
                                    vector_by_local_id(leaf.points[j + 1]),
                                    vector_by_local_id(leaf.points[j + 2]),
                                    vector_by_local_id(leaf.points[j + 3]),
                                    out[0],
                                    out[n],
                                    out[2 * n],
                                    out[3 * n]);
            }
            for (; j < n; ++j) {
                dots.Data()[(j - m) * n + i] =
                    FP32ComputeIP(point, vector_by_local_id(leaf.points[j]), dimensions_);
            }
        }
    }
    // A width change also changes the row stride. Keep the old layout for that merge.
    PiPNNLeafTopK previous;
    if (old_k == k) {
        leaf.nearest.AppendRows(b);
    } else {
        PiPNNLeafTopK resized(n, k);
        previous = std::exchange(leaf.nearest, std::move(resized));
    }
    std::vector<PiPNNLocalNeighbor> row;
    row.reserve(std::max(n, b + old_k));
    const auto select_rows = filters_.kth;
    if (old_k == k) {
        changes.old_count = m;
        changes.changed.resize((m + 63) / 64);
    }
    const bool batch_filter = select_rows != nullptr && old_k == k && m >= 16;
    std::vector<float> thresholds(batch_filter ? m : 0);
    std::vector<uint32_t> selected(batch_filter ? m : 0);
    for (uint64_t i = 0; i < thresholds.size(); ++i) {
        thresholds[i] = leaf.nearest.Row(i).Distance(k - 1);
    }
    auto order_for = [&](uint32_t u) {
        return [&, u](const PiPNNLocalNeighbor& lhs, const PiPNNLocalNeighbor& rhs) {
            if (lhs.distance != rhs.distance) {
                return lhs.distance < rhs.distance;
            }
            const auto left = ids_[leaf.points[lhs.target]];
            const auto right = ids_[leaf.points[rhs.target]];
            return std::make_pair(id_gap(ids_[u], left), left) <
                   std::make_pair(id_gap(ids_[u], right), right);
        };
    };
    auto offer = [&](uint64_t i, PiPNNLocalNeighbor candidate) {
        const auto ranks = leaf.nearest.Row(i);
        const auto less = order_for(leaf.points[i]);
        if (less(candidate, ranks.Get(k - 1))) {
            uint32_t first = 0;
            uint32_t last = k - 1;
            while (first < last) {
                const auto mid = first + (last - first) / 2;
                if (less(ranks.Get(mid), candidate)) {
                    first = mid + 1;
                } else {
                    last = mid;
                }
            }
            ranks.ReplaceLast(first, k - 1, candidate);
            changes.changed[i / 64] |= uint64_t{1} << (i % 64);
        }
        return ranks.Distance(k - 1);
    };
    for (uint64_t i = batch_filter ? m : 0; i < n; ++i) {
        const auto u = leaf.points[i];
        if (i < m && old_k == k) {
            for (uint64_t j = m; j < n; ++j) {
                const auto v = leaf.points[j];
                const auto dot = dots.Data()[(j - m) * n + i];
                offer(i, {static_cast<uint32_t>(j), distance_from_dot(u, v, dot)});
            }
            continue;
        }

        row.clear();
        if (i < m && old_k != 0) {
            const auto old_row = previous.Row(i);
            for (uint32_t rank = 0; rank < old_k; ++rank) {
                row.push_back(old_row.Get(rank));
            }
        }
        for (uint64_t j = (i < m ? m : 0); j < n; ++j) {
            if (i == j) {
                continue;
            }
            const auto v = leaf.points[j];
            auto& dot = dots.Data()[(std::max(i, j) - m) * n + std::min(i, j)];
            const float distance = distance_from_dot(u, v, dot);
            row.push_back({static_cast<uint32_t>(j), distance});
            if (batch_filter && j < m) {
                // Neither endpoint needs this dot again. Cosine rounds in source-first order.
                dot = metric_ == MetricType::METRIC_TYPE_COSINE ? distance_from_dot(v, u, dot)
                                                                : distance;
            }
        }
        if (batch_filter) {
            const auto* distances = dots.Data() + (i - m) * n;
            const auto count = select_rows(distances, thresholds.data(), m, selected.data());
            for (uint64_t t = 0; t < count; ++t) {
                const auto old = selected[t];
                thresholds[old] = offer(old, {static_cast<uint32_t>(i), distances[old]});
            }
        }
        std::partial_sort(
            row.begin(), row.begin() + static_cast<std::ptrdiff_t>(k), row.end(), order_for(u));
        const auto ranks = leaf.nearest.Row(i);
        for (uint32_t rank = 0; rank < k; ++rank) {
            ranks.Set(rank, row[rank]);
        }
    }
}

void
PiPNNPipeline::RebuildSplitLeaves(std::vector<LeafSplit>& splits,
                                  const LeafAdditions& additions,
                                  PiPNNIncrementalState& state) {
    if (splits.empty()) {
        return;
    }
    // A lone parent can use the pool internally. With multiple parents the outer loop owns it.
    parallel_for(splits.size(), 1, [&](uint64_t begin, uint64_t end) {
        for (uint64_t i = begin; i < end; ++i) {
            auto& split = splits[i];
            const auto& points = state.leaves[split.parent].points;
            const auto& batch = additions.at(split.parent);
            Leaf all(points.begin(), points.end(), allocator_);
            all.insert(all.end(), batch.begin(), batch.end());
            std::sort(all.begin(), all.end());
            split.children = partition(
                &split.replacement, &all, state.leaves[split.parent].depth, splits.size() == 1);
        }
    });

    // Flatten in parent order so child IDs do not depend on worker completion order.
    Leaves children(allocator_);
    for (auto& split : splits) {
        children.insert(children.end(),
                        std::make_move_iterator(split.children.begin()),
                        std::make_move_iterator(split.children.end()));
        split.end_child = state.leaves.size() + children.size();
    }
    CachePartition(children, state);
}

void
PiPNNPipeline::Increment(PiPNNIncrementalState& state, size_t old_count) {
    ids_ = state.ids;
    update_ids_identity();
    prepare_sketches(&state,
                     old_count,
                     (codes_ != nullptr) && (shared_sketches_ == nullptr)
                         ? rows_
                         : std::span<const float* const>{});
    LeafAdditions additions;
    Leaf incoming(allocator_);
    for (size_t i = old_count; i < ids_.size(); ++i) {
        incoming.push_back(i);
    }
    RouteBatch(state.root, std::move(incoming), additions, state);
    std::vector<size_t> hit_leaves;
    std::vector<LeafSplit> splits;
    for (auto& [i, batch] : additions) {
        std::sort(batch.begin(), batch.end());
        batch.erase(std::unique(batch.begin(), batch.end()), batch.end());
        if (state.leaves[i].points.size() + batch.size() <= parameter_.max_leaf_size) {
            hit_leaves.push_back(i);
        } else {
            splits.push_back({i, {}, Leaves(allocator_)});
        }
    }
    uint64_t child = state.leaves.size();
    RebuildSplitLeaves(splits, additions, state);

    const auto ordinary_count = hit_leaves.size();
    for (auto& split : splits) {
        for (; child < split.end_child; ++child) {
            const auto& points = state.leaves[child].points;
            if (std::any_of(points.begin(), points.end(), [old_count](uint32_t id) {
                    return id >= old_count;
                })) {
                hit_leaves.push_back(child);
            }
        }
        auto& parent = state.leaves[split.parent];
        const auto depth = parent.depth;
        parent = {};
        parent.depth = depth;
        parent.replacement = std::move(split.replacement);
        state.UpdateLeafDepths(parent.replacement, depth);
    }
    // Ordinary hits come first. A hit split child already has a freshly rebuilt top-k.
    std::vector<ReplayRows> changed_rows(ordinary_count);
    parallel_for(ordinary_count, 1, [&](uint64_t begin, uint64_t end) {
        for (size_t j = begin; j < end; ++j) {
            const auto leaf = hit_leaves[j];
            ExtendLeaf(state.leaves[leaf], additions.at(leaf), changed_rows[j]);
        }
    });
    ReplayAdd(state, old_count, hit_leaves, changed_rows);
}

float
PiPNNPipeline::cng_distance(uint32_t lhs, uint32_t rhs) const {
    // Quantized scores are used for candidate generation only. Reusing quantized distances here would
    // change both the order and the absolute tau margin of the squared-L2 predicate.
    if (native_half()) {
        const auto distance =
            half_format() == pipnn_half::Format::FP16 ? FP16ComputeL2Sqr : BF16ComputeL2Sqr;
        return sanitize_distance(distance(reinterpret_cast<const uint8_t*>(half_row(lhs)),
                                          reinterpret_cast<const uint8_t*>(half_row(rhs)),
                                          dimensions_));
    }
    return sanitize_distance(
        FP32ComputeL2Sqr(vector_by_local_id(lhs), vector_by_local_id(rhs), dimensions_));
}

void
PiPNNPipeline::publish_cached_cng_final(std::span<const uint32_t> representatives) {
    const auto& cache = *imported_cache_;
    parallel_for(ids_.size(), 64, [&](uint64_t begin, uint64_t end) {
        Vector<InnerIdType> neighbors(allocator_);
        for (uint64_t i = begin; i < end; ++i) {
            if (not representatives.empty() and representatives[i] != i) {
                continue;
            }
            const auto old = new_to_old_[i];
            neighbors.clear();
            for (uint64_t edge = cache.cng_final_offsets[old];
                 edge < cache.cng_final_offsets[old + 1];
                 ++edge) {
                neighbors.push_back(ids_[old_to_new_[cache.cng_final_targets[edge]]]);
            }
            reused_graph_rows_[i] = 1;
            graph_->InsertNeighborsById(ids_[i], neighbors);
        }
    });
}

void
PiPNNPipeline::prune_cng_rows(CngRows& rows, std::span<const uint32_t> representatives) {
    rows.resize(ids_.size(), PiPNNCNGPruner::Row(allocator_));
    cng_forward_reused_.assign(ids_.size(), 0);
    const auto limit = graph_->MaximumDegree();
    const bool can_reuse_forward =
        warm_build_ and reuse_graph_ and imported_cache_ != nullptr and
        imported_cache_->graph_offsets.size() == old_to_new_.size() + 1;
    parallel_for(ids_.size(), 64, [&](uint64_t begin, uint64_t end) {
        PiPNNCNGPruner pruner(allocator_);
        PiPNNCNGPruner::Row pool(allocator_);
        for (uint64_t i = begin; i < end; ++i) {
            if (not representatives.empty() and representatives[i] != i) {
                continue;
            }
            const auto source = static_cast<uint32_t>(i);
            if (can_reuse_forward and clean_graph_rows_[source] != 0) {
                const auto old = new_to_old_[source];
                const auto& cache = *imported_cache_;
                auto& dst = rows[source];
                dst.clear();
                dst.reserve(cache.graph_offsets[old + 1] - cache.graph_offsets[old]);
                for (uint64_t edge = cache.graph_offsets[old];
                     edge < cache.graph_offsets[old + 1];
                     ++edge) {
                    const uint32_t target = old_to_new_[cache.graph_targets[edge]];
                    dst.emplace_back(cng_distance(source, target), target);
                }
                cng_forward_reused_[source] = 1;
                continue;
            }
            seed_cached_row(source);
            const auto size = reservoir_states_[source].size;
            pool.clear();
            const uint8_t* row_base = size > 0 ? res_row_base_or_null(source) : nullptr;
            if (row_base != nullptr) {
                const auto* candidates = reinterpret_cast<const uint32_t*>(
                    row_base + res_stride_ * (2ULL * sizeof(uint16_t)));
                // Quantized scores and compact reservoir keys are only used to generate candidates.
                for (uint16_t j = 0; j < size; ++j) {
                    const auto target = candidates[j];
                    pool.emplace_back(cng_distance(source, target), target);
                }
            }
            pruner.Select(
                pool, limit, false, [this](auto a, auto b) { return cng_distance(a, b); });
            pruner.WriteSelected(pool, rows[source]);
            if (can_reuse_forward and cached_rows_[source] != 0) {
                const auto old = new_to_old_[source];
                const auto& cache = *imported_cache_;
                const uint64_t g_begin = cache.graph_offsets[old];
                const uint64_t g_end = cache.graph_offsets[old + 1];
                if (g_end - g_begin == rows[source].size()) {
                    bool same = true;
                    for (uint64_t k = 0; k < rows[source].size(); ++k) {
                        if (old_to_new_[cache.graph_targets[g_begin + k]] !=
                            rows[source][k].second) {
                            same = false;
                            break;
                        }
                    }
                    if (same) {
                        cng_forward_reused_[source] = 1;
                    }
                }
            }
        }
    });
    if (exported_cache_ != nullptr and source_ids_ != nullptr) {
        cng_forward_offsets_.resize(ids_.size() + 1, 0);
        for (uint64_t i = 0; i < ids_.size(); ++i) {
            cng_forward_offsets_[i + 1] = cng_forward_offsets_[i] + rows[i].size();
        }
        cng_forward_targets_.resize(cng_forward_offsets_.back());
        for (uint64_t i = 0; i < ids_.size(); ++i) {
            const uint64_t base = cng_forward_offsets_[i];
            for (uint64_t j = 0; j < rows[i].size(); ++j) {
                cng_forward_targets_[base + j] = rows[i][j].second;
            }
        }
    }
}

void
PiPNNPipeline::insert_reverse_edges(CngRows& rows, std::span<const uint32_t> representatives) {
    // Transpose only the original forward edges. Each destination has one writer and
    // receives its proposals in local source order, independent of worker scheduling.
    const auto is_representative = [&](uint64_t id) {
        return representatives.empty() or representatives[id] == id;
    };
    const bool can_reuse_final =
        warm_build_ and reuse_graph_ and representatives.empty() and imported_cache_ != nullptr and
        imported_cache_->has_cng_final and
        imported_cache_->cng_final_offsets.size() == old_to_new_.size() + 1;
    // 0 = exact final reuse, 1 = incremental tail-append onto cached final row, 2 = full recompute
    Vector<uint8_t> reverse_mode(rows.size(), 2, allocator_);
    constexpr uint32_t missing = std::numeric_limits<uint32_t>::max();
    auto is_old_forward_edge = [&](uint32_t new_src, uint32_t new_dest) -> bool {
        if (not can_reuse_final or new_to_old_[new_src] == missing) {
            return false;
        }
        if (cng_forward_reused_[new_src] != 0) {
            return true;
        }
        const auto old_src = new_to_old_[new_src];
        const auto& cache = *imported_cache_;
        for (uint64_t e = cache.graph_offsets[old_src]; e < cache.graph_offsets[old_src + 1]; ++e) {
            if (old_to_new_[cache.graph_targets[e]] == new_dest) {
                return true;
            }
        }
        return false;
    };
    if (can_reuse_final) {
        bool monotonic_remap = true;
        uint32_t prev_mapped = 0;
        bool has_prev = false;
        for (const auto mapped : old_to_new_) {
            if (mapped == missing) {
                continue;
            }
            if (has_prev and mapped <= prev_mapped) {
                monotonic_remap = false;
                break;
            }
            prev_mapped = mapped;
            has_prev = true;
        }
        if (monotonic_remap) {
            const auto& cache = *imported_cache_;
            Vector<uint32_t> max_old_in(rows.size(), 0, allocator_);
            Vector<uint8_t> has_old_in(rows.size(), 0, allocator_);
            for (uint64_t i = 0; i < rows.size(); ++i) {
                reverse_mode[i] =
                    (cng_forward_reused_[i] != 0 and clean_cng_final_rows_[i] != 0) ? 0 : 2;
            }
            for (uint64_t old_src = 0; old_src < old_to_new_.size(); ++old_src) {
                const uint32_t new_src = old_to_new_[old_src];
                for (uint64_t edge = cache.graph_offsets[old_src];
                     edge < cache.graph_offsets[old_src + 1];
                     ++edge) {
                    const uint32_t new_dest = old_to_new_[cache.graph_targets[edge]];
                    if (new_dest == missing) {
                        continue;
                    }
                    if (new_src == missing) {
                        reverse_mode[new_dest] = 2;
                        continue;
                    }
                    bool kept = cng_forward_reused_[new_src] != 0;
                    if (not kept) {
                        for (const auto& cur : rows[new_src]) {
                            if (cur.second == new_dest) {
                                kept = true;
                                break;
                            }
                        }
                    }
                    if (not kept) {
                        reverse_mode[new_dest] = 2;
                    } else if (has_old_in[new_dest] == 0 or new_src > max_old_in[new_dest]) {
                        max_old_in[new_dest] = new_src;
                        has_old_in[new_dest] = 1;
                    }
                }
            }
            for (uint64_t source = 0; source < rows.size(); ++source) {
                if (cng_forward_reused_[source] != 0) {
                    continue;
                }
                const auto src_u32 = static_cast<uint32_t>(source);
                for (const auto& edge : rows[source]) {
                    const uint32_t dest = edge.second;
                    if (reverse_mode[dest] == 2) {
                        continue;
                    }
                    if (is_old_forward_edge(src_u32, dest)) {
                        continue;
                    }
                    if (has_old_in[dest] == 0 or src_u32 > max_old_in[dest]) {
                        reverse_mode[dest] = 1;
                    } else {
                        reverse_mode[dest] = 2;
                    }
                }
            }
        }
    }
    Vector<uint64_t> offsets(rows.size() + 1, 0, allocator_);
    for (uint64_t source = 0; source < rows.size(); ++source) {
        if (not is_representative(source)) {
            continue;
        }
        const auto src_u32 = static_cast<uint32_t>(source);
        for (const auto& edge : rows[source]) {
            const uint8_t mode = reverse_mode[edge.second];
            if (mode == 2 or (mode == 1 and not is_old_forward_edge(src_u32, edge.second))) {
                ++offsets[edge.second + 1];
            }
        }
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    PiPNNCNGPruner::Row incoming(offsets.back(), allocator_);
    auto cursor = offsets;
    for (uint64_t source = 0; source < rows.size(); ++source) {
        if (not is_representative(source)) {
            continue;
        }
        const auto src_u32 = static_cast<uint32_t>(source);
        for (const auto& edge : rows[source]) {
            const uint8_t mode = reverse_mode[edge.second];
            if (mode == 2 or (mode == 1 and not is_old_forward_edge(src_u32, edge.second))) {
                incoming[cursor[edge.second]++] = {edge.first, src_u32};
            }
        }
    }
    const auto limit = graph_->MaximumDegree();
    parallel_for(rows.size(), 64, [&](uint64_t begin, uint64_t end) {
        PiPNNCNGPruner pruner(allocator_);
        PiPNNCNGPruner::Row pool(allocator_);
        for (uint64_t i = begin; i < end; ++i) {
            if (not is_representative(i)) {
                continue;
            }
            auto& dest = rows[i];
            if (can_reuse_final and reverse_mode[i] == 0) {
                const auto old = new_to_old_[i];
                const auto& cache = *imported_cache_;
                dest.clear();
                dest.reserve(cache.cng_final_offsets[old + 1] - cache.cng_final_offsets[old]);
                for (uint64_t edge = cache.cng_final_offsets[old];
                     edge < cache.cng_final_offsets[old + 1];
                     ++edge) {
                    dest.emplace_back(0.0F, old_to_new_[cache.cng_final_targets[edge]]);
                }
                reused_graph_rows_[i] = 1;
                continue;
            }
            if (can_reuse_final and reverse_mode[i] == 1) {
                const auto old = new_to_old_[i];
                const auto& cache = *imported_cache_;
                const auto src_u32 = static_cast<uint32_t>(i);
                dest.clear();
                dest.reserve(cache.cng_final_offsets[old + 1] - cache.cng_final_offsets[old]);
                for (uint64_t edge = cache.cng_final_offsets[old];
                     edge < cache.cng_final_offsets[old + 1];
                     ++edge) {
                    const uint32_t target = old_to_new_[cache.cng_final_targets[edge]];
                    dest.emplace_back(cng_distance(src_u32, target), target);
                }
                certificate_rows_[i] = 1;
            }
            for (auto pos = offsets[i]; pos < offsets[i + 1]; ++pos) {
                const auto& edge = incoming[pos];
                if (std::any_of(dest.begin(), dest.end(), [&](const auto& neighbor) {
                        return neighbor.second == edge.second;
                    })) {
                    continue;
                }
                if (dest.size() < limit) {
                    dest.push_back(edge);
                    continue;
                }
                pool.assign(dest.begin(), dest.end());
                pool.push_back(edge);
                pruner.Select(
                    pool, limit, true, [this](auto a, auto b) { return cng_distance(a, b); });
                pruner.WriteSelected(pool, dest);
            }
        }
    });
}

void
PiPNNPipeline::publish_cng_rows(const CngRows& rows, std::span<const uint32_t> representatives) {
    parallel_for(rows.size(), 64, [&](uint64_t begin, uint64_t end) {
        Vector<InnerIdType> neighbors(allocator_);
        for (uint64_t i = begin; i < end; ++i) {
            if (not representatives.empty() and representatives[i] != i) {
                continue;
            }
            neighbors.clear();
            for (const auto& edge : rows[i]) {
                neighbors.push_back(ids_[edge.second]);
            }
            graph_->InsertNeighborsById(ids_[i], neighbors);
        }
    });
}

void
PiPNNPipeline::write_graph_row(uint32_t source, PruneScratch& scratch) {
    // Adaptive thresholds depend on rejected-candidate counts as well as selected edges.
    // Recompute them even when all previously selected neighbors survive.
    bool reuse =
        reuse_graph_ and not parameter_.adaptive_pruning and clean_graph_rows_[source] != 0;
    if (not reuse) {
        seed_cached_row(source);
        reuse = reuse_graph_ and certify_cached_graph(source, scratch);
        if (reuse) {
            certificate_rows_[source] = 1;
        }
    }
    if (reuse) {
        scratch.neighbors.clear();
        const auto& cache = *imported_cache_;
        const auto old = new_to_old_[source];
        for (uint64_t edge = cache.graph_offsets[old]; edge < cache.graph_offsets[old + 1];
             ++edge) {
            scratch.neighbors.push_back(ids_[old_to_new_[cache.graph_targets[edge]]]);
        }
        reused_graph_rows_[source] = 1;
    } else {
        const auto size = reservoir_states_.empty() ? uint16_t{0} : reservoir_states_[source].size;
        robust_prune(source, size, scratch);
    }
    graph_->InsertNeighborsById(ids_[source], scratch.neighbors);
}

void
PiPNNPipeline::write_graph(std::span<const uint32_t> representatives) {
    parallel_for(ids_.size(), 64, [&](uint64_t begin, uint64_t end) {
        PruneScratch scratch(allocator_);
        for (uint64_t source = begin; source < end; ++source) {
            if (not representatives.empty() and representatives[source] != source) {
                continue;
            }
            write_graph_row(static_cast<uint32_t>(source), scratch);
        }
    });
}

void
PiPNNPipeline::parallel_for(uint64_t total,
                            uint64_t block_size,
                            const std::function<void(uint64_t, uint64_t)>& task) const {
    if (total == 0) {
        return;
    }
    if (thread_pool_ == nullptr or thread_count_ <= 1 or total <= block_size) {
        task(0, total);
        return;
    }

    std::atomic<uint64_t> next{0};
    const uint64_t block_count = (total + block_size - 1) / block_size;
    const uint64_t worker_count = std::min(thread_count_, block_count);
    Vector<std::future<void>> futures(allocator_);
    futures.reserve(worker_count);
    std::exception_ptr first_exception;
    try {
        for (uint64_t worker = 0; worker < worker_count; ++worker) {
            futures.emplace_back(thread_pool_->GeneralEnqueue([&]() {
                while (true) {
                    const uint64_t begin = next.fetch_add(block_size, std::memory_order_relaxed);
                    if (begin >= total) {
                        return;
                    }
                    task(begin, std::min(begin + block_size, total));
                }
            }));
        }
    } catch (...) {
        first_exception = std::current_exception();
    }

    // Submitted workers borrow stack and pipeline state, even when a later submission fails.
    // Drain them before unwinding either lifetime.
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
}

}  // namespace

void
PiPNNGraphBuilderParameter::FromJson(const JsonType& json) {
    cng_reverse = false;
    if (json.Contains(PIPNN_PARAMETER_CNG_REVERSE)) {
        require_argument(json[PIPNN_PARAMETER_CNG_REVERSE].IsBool(),
                         "pipnn_cng_reverse must be a boolean");
        cng_reverse = json[PIPNN_PARAMETER_CNG_REVERSE].GetBool();
    }
    fanout = {10, cng_reverse ? 3U : 2U};
    adaptive_pruning = json.Contains(PIPNN_PARAMETER_ADAPTIVE_PRUNING)
                           ? json[PIPNN_PARAMETER_ADAPTIVE_PRUNING].GetBool()
                           : false;
    adaptive_pruning_adjust_step =
        json.Contains(PIPNN_PARAMETER_ADAPTIVE_PRUNING_ADJUST_STEP)
            ? json[PIPNN_PARAMETER_ADAPTIVE_PRUNING_ADJUST_STEP].GetFloat()
            : 0.06F;
    add_use_codes = json.Contains("pipnn_add_use_codes") && json["pipnn_add_use_codes"].GetBool();
    incremental_add =
        json.Contains("pipnn_incremental_add") && json["pipnn_incremental_add"].GetBool();
    require_argument(!add_use_codes || incremental_add,
                     "pipnn_add_use_codes requires pipnn_incremental_add");
    auto read_uint = [&](const char* key, uint64_t& target) {
        if (not json.Contains(key)) {
            return;
        }
        require_argument(json[key].IsNumberUnsigned(),
                         fmt::format("PiPNN {} must be a non-negative integer", key));
        target = json[key].GetUint64();
    };
    read_uint(PIPNN_PARAMETER_MAX_LEAF_SIZE, max_leaf_size);
    read_uint(PIPNN_PARAMETER_MIN_LEAF_SIZE, min_leaf_size);
    read_uint(PIPNN_PARAMETER_LEAF_NEIGHBOR_COUNT, leaf_neighbor_count);
    read_uint(PIPNN_PARAMETER_HASH_PLANE_COUNT, hash_plane_count);
    read_uint(PIPNN_PARAMETER_RESERVOIR_SIZE, reservoir_size);

    if (json.Contains(PIPNN_PARAMETER_LEADER_SAMPLE_RATE)) {
        require_argument(json[PIPNN_PARAMETER_LEADER_SAMPLE_RATE].IsNumber(),
                         "PiPNN pipnn_leader_sample_rate must be a number");
        leader_sample_rate = json[PIPNN_PARAMETER_LEADER_SAMPLE_RATE].GetFloat();
    }
    if (json.Contains(PIPNN_PARAMETER_FANOUT)) {
        const auto fanout_json = json[PIPNN_PARAMETER_FANOUT];
        require_argument(fanout_json.IsArray(), "PiPNN pipnn_fanout must be an array");
        fanout.clear();
        for (const auto& value : *fanout_json.GetInnerJson()) {
            const bool is_positive_signed = value.is_number_integer() and
                                            not value.is_number_unsigned() and
                                            value.get<int64_t>() > 0;
            const bool is_positive_unsigned =
                value.is_number_unsigned() and value.get<uint64_t>() > 0;
            require_argument(is_positive_signed or is_positive_unsigned,
                             "PiPNN pipnn_fanout values must be positive integers");
            fanout.emplace_back(value.get<uint64_t>());
        }
    }
    build_quantization_type =
        cng_reverse ? QUANTIZATION_TYPE_VALUE_SQ8_LOCAL : QUANTIZATION_TYPE_VALUE_FP32;
    if (json.Contains(PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE)) {
        require_argument(json[PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].IsString(),
                         "PiPNN pipnn_build_quantization_type must be a string");
        build_quantization_type = json[PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].GetString();
    }
}

JsonType
PiPNNGraphBuilderParameter::ToJson() const {
    JsonType json;
    if (cng_reverse) {
        json[PIPNN_PARAMETER_CNG_REVERSE].SetBool(true);
    }
    if (add_use_codes) {
        json["pipnn_add_use_codes"].SetBool(true);
    }
    if (incremental_add) {
        json["pipnn_incremental_add"].SetBool(true);
    }
    json[PIPNN_PARAMETER_MAX_LEAF_SIZE].SetUint64(max_leaf_size);
    json[PIPNN_PARAMETER_MIN_LEAF_SIZE].SetUint64(min_leaf_size);
    json[PIPNN_PARAMETER_LEADER_SAMPLE_RATE].SetFloat(leader_sample_rate);
    *json[PIPNN_PARAMETER_FANOUT].GetInnerJson() = fanout;
    json[PIPNN_PARAMETER_LEAF_NEIGHBOR_COUNT].SetUint64(leaf_neighbor_count);
    json[PIPNN_PARAMETER_HASH_PLANE_COUNT].SetUint64(hash_plane_count);
    json[PIPNN_PARAMETER_RESERVOIR_SIZE].SetUint64(reservoir_size);
    json[PIPNN_PARAMETER_ADAPTIVE_PRUNING].SetBool(adaptive_pruning);
    json[PIPNN_PARAMETER_ADAPTIVE_PRUNING_ADJUST_STEP].SetFloat(adaptive_pruning_adjust_step);
    json[PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].SetString(build_quantization_type);
    return json;
}

bool
PiPNNGraphBuilderParameter::CanLoadIncremental(const PiPNNGraphBuilderParameter& stored) const {
    if (!incremental_add || !stored.incremental_add) {
        return true;
    }
    // The encoded-distance reader can consume an exact snapshot's stored projections.
    // An exact reader cannot reconstruct the discarded historical vectors from codes.
    auto required = *this;
    if (add_use_codes) {
        required.add_use_codes = stored.add_use_codes;
    }
    return required.ToJson().Dump() == stored.ToJson().Dump();
}

void
PiPNNGraphBuilderParameter::ValidateBuildCodes(const FlattenInterface& codes, uint64_t dim) {
    const auto* rows = dynamic_cast<const RaBitQBuildRows*>(&codes);
    require_argument(rows != nullptr && rows->SupportsRaBitQBuildRows(dim),
                     "PiPNN rabitq requires fast_encode_rabitq, 8-bit RaBitQ split storage "
                     "without PCA or transforms, and dim <= 65535");
}

void
PiPNNGraphBuilder::SetBuildCodes(const FlattenInterface& codes) {
    require_argument(parameter_.UsesRaBitQ(), "unexpected PiPNN build codes");
    PiPNNGraphBuilderParameter::ValidateBuildCodes(codes, dimensions_);
    build_codes_ = dynamic_cast<const RaBitQBuildRows*>(&codes);
}

void
PiPNNGraphBuilderParameter::ValidateAddDistanceCodes(FlattenInterface& codes) const {
    if (add_use_codes) {
        require_argument(
            codes.SupportSplitCodeStorage() ||
                GetBaseQuantizerName(codes.GetQuantizerName()) != QUANTIZATION_TYPE_VALUE_RABITQ,
            "PiPNN code distances require RaBitQ split or a quantizer with symmetric distances");
    }
}

void
PiPNNGraphBuilderParameter::Validate(uint64_t max_degree) const {
    require_argument(max_leaf_size >= 2, "PiPNN max_leaf_size must be at least 2");
    require_argument(min_leaf_size > 0, "PiPNN min_leaf_size must be positive");
    require_argument(min_leaf_size <= max_leaf_size,
                     "PiPNN min_leaf_size must not exceed max_leaf_size");
    require_argument(max_leaf_size <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                     "PiPNN max_leaf_size exceeds the BLAS limit");
    require_argument(std::isfinite(leader_sample_rate) and leader_sample_rate > 0.0F and
                         leader_sample_rate <= 1.0F,
                     "PiPNN leader_sample_rate must be in (0, 1]");
    require_argument(not fanout.empty(), "PiPNN fanout must not be empty");
    require_argument(
        std::all_of(fanout.begin(), fanout.end(), [](uint64_t value) { return value > 0; }),
        "PiPNN fanout values must be positive");
    require_argument(leaf_neighbor_count > 0, "PiPNN leaf_neighbor_count must be positive");
    require_argument(hash_plane_count > 0 and hash_plane_count <= MAX_HASH_PLANES,
                     "PiPNN hash_plane_count must be in [1, 15]");
    require_argument(reservoir_size > 0, "PiPNN reservoir_size must be positive");
    require_argument(std::isfinite(alpha) and alpha >= 1.0F,
                     "PiPNN alpha must be finite and at least 1");
    require_argument(not cng_reverse or not incremental_add,
                     "pipnn_cng_reverse requires a batch build without pipnn_incremental_add");
    require_argument(
        not cng_reverse or not adaptive_pruning,
        "pipnn_cng_reverse and pipnn_adaptive_pruning select different pruning policies");
    if (adaptive_pruning) {
        validate_pipnn_adaptive_pruning(alpha, adaptive_pruning_adjust_step);
    }
    require_argument(
        build_quantization_type == QUANTIZATION_TYPE_VALUE_FP32 or
            build_quantization_type == QUANTIZATION_TYPE_VALUE_SQ8_LOCAL or UsesRaBitQ(),
        R"(PiPNN pipnn_build_quantization_type must be "fp32", "sq8_local" or "rabitq")");
    require_argument(not incremental_add or build_quantization_type == QUANTIZATION_TYPE_VALUE_FP32,
                     "PiPNN quantized build is not supported with pipnn_incremental_add");
    require_argument(max_degree > 0, "PiPNN graph degree must be positive");
    const uint64_t hash_capacity = 1ULL << hash_plane_count;
    require_argument(max_degree <= hash_capacity,
                     "PiPNN graph degree exceeds the relative-hash capacity");
    require_argument(std::max(reservoir_size, max_degree) <=
                         static_cast<uint64_t>(std::numeric_limits<uint16_t>::max()),
                     "PiPNN reservoir exceeds the supported size");
}

PiPNNGraphBuilder::PiPNNGraphBuilder(PiPNNGraphBuilderParameter parameter,
                                     uint64_t dimensions,
                                     MetricType metric,
                                     Allocator* allocator,
                                     SafeThreadPool* thread_pool,
                                     uint64_t thread_count)
    : parameter_(std::move(parameter)),
      dimensions_(dimensions),
      metric_(metric),
      allocator_(allocator),
      thread_pool_(thread_pool),
      thread_count_(std::max<uint64_t>(1, thread_count)) {
    require_argument(dimensions_ > 0, "PiPNN dimensions must be positive");
    require_argument(dimensions_ <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                     "PiPNN dimensions exceed the BLAS limit");
    require_argument(parameter_.build_quantization_type != QUANTIZATION_TYPE_VALUE_SQ8_LOCAL or
                         dimensions_ <= MAX_SQ8_LOCAL_DIMENSIONS,
                     "PiPNN sq8_local build quantization requires dimensions <= 65535");
    require_argument(metric_ == MetricType::METRIC_TYPE_L2SQR or
                         metric_ == MetricType::METRIC_TYPE_IP or
                         metric_ == MetricType::METRIC_TYPE_COSINE,
                     "PiPNN metric is not supported");
    require_argument(allocator_ != nullptr, "PiPNN allocator must not be null");
    require_argument(not parameter_.cng_reverse or metric_ == MetricType::METRIC_TYPE_L2SQR,
                     "PiPNN Alpha-CNG reverse insertion requires L2");
    require_argument(not parameter_.adaptive_pruning or metric_ == MetricType::METRIC_TYPE_L2SQR,
                     "PiPNN adaptive pruning only supports L2");
}

void
PiPNNGraphBuilder::Update(const GraphInterfacePtr& graph,
                          const Vector<InnerIdType>& batch_ids,
                          const Vector<const float*>& batch_vectors,
                          PiPNNIncrementalState& state) const {
    update(graph, batch_ids, batch_vectors, state, {});
}

void
PiPNNGraphBuilder::UpdateFromSharedRows(const GraphInterfacePtr& graph,
                                        const Vector<InnerIdType>& ids,
                                        std::span<const float* const> rows_by_id,
                                        PiPNNIncrementalState& state) const {
    require_argument(!graph->GetDuplicateTracker(), "shared PiPNN rows require unique graph IDs");
    Vector<const float*> input(allocator_);
    input.reserve(ids.size());
    for (auto id : ids) {
        require_argument(id < rows_by_id.size(), "missing global PiPNN row");
        input.push_back(rows_by_id[id]);
    }
    update(graph, ids, input, state, rows_by_id);
}

void
PiPNNGraphBuilder::AppendProjections(PiPNNProjectionState& sketches,
                                     std::span<const float* const> rows) const {
    if (rows.empty()) {
        return;
    }
    PiPNNPipeline pipeline(
        parameter_, dimensions_, metric_, allocator_, thread_pool_, thread_count_, nullptr, rows);
    pipeline.AppendProjections(sketches);
}

void
PiPNNGraphBuilder::UpdateWithCodes(const GraphInterfacePtr& graph,
                                   const Vector<InnerIdType>& ids,
                                   const Vector<const float*>& input,
                                   PiPNNIncrementalState& state,
                                   FlattenInterface& codes,
                                   const PiPNNProjectionState* shared) const {
    update(graph, ids, input, state, {}, &codes, shared);
}

void
PiPNNGraphBuilder::update(const GraphInterfacePtr& graph,
                          const Vector<InnerIdType>& ids,
                          const Vector<const float*>& input,
                          PiPNNIncrementalState& state,
                          std::span<const float* const> rows_by_id,
                          FlattenInterface* codes,
                          const PiPNNProjectionState* shared) const {
    require_argument(parameter_.build_quantization_type == QUANTIZATION_TYPE_VALUE_FP32,
                     "PiPNN quantized build does not support incremental Update");
    require_argument((shared != nullptr) ? input.empty() : ids.size() == input.size(),
                     "incremental row count mismatch");
    if (ids.empty()) {
        return;
    }
    parameter_.Validate(graph->MaximumDegree());
    const auto old = state.ids.size();
    require_argument(old + ids.size() <= UINT32_MAX, "too many PiPNN points");
    const auto capacity = graph->MaxCapacity();
    require_argument(state.RequiredCapacity() <= capacity,
                     "PiPNN historical ID exceeds graph capacity");
    const bool increasing =
        std::adjacent_find(ids.begin(), ids.end(), std::greater_equal<>()) == ids.end();
    UnorderedSet<InnerIdType> seen(allocator_);
    if (!increasing) {
        seen.reserve(ids.size());
    }
    for (uint64_t i = 0; i < ids.size(); ++i) {
        const auto id = ids[i];
        require_argument(
            ((shared != nullptr) ? id < shared->projections.Size() : input[i] != nullptr) &&
                id < capacity,
            "invalid incremental PiPNN row or ID");
        require_argument(!state.ContainsId(id) && graph->GetGroupId(id) == id &&
                             (increasing || seen.emplace(id).second),
                         "duplicate incremental PiPNN ID");
    }
    if (old != 0U) {
        require_argument(
            state.planes.size() == dimensions_ * parameter_.hash_plane_count &&
                state.projections.Width() == parameter_.hash_plane_count &&
                state.projections.Size() == old &&
                state.norms.Size() == (metric_ == MetricType::METRIC_TYPE_IP ? 0 : old),
            "incompatible PiPNN sketch state");
    }
    Vector<InnerIdType> unique_ids(allocator_);
    Vector<const float*> unique_rows(allocator_);
    std::vector<std::pair<InnerIdType, InnerIdType>> aliases;
    if (graph->GetDuplicateTracker()) {
        require_argument(!parameter_.add_use_codes, "coded PiPNN requires unique graph IDs");
        std::unordered_map<std::string_view, InnerIdType> owners;
        const auto key = [&](const float* v) {
            return std::string_view(reinterpret_cast<const char*>(v), dimensions_ * sizeof(float));
        };
        owners.reserve(old + ids.size());
        for (uint64_t i = 0; i < old; ++i) {
            owners.emplace(key(state.GetVector(i)), state.ids[i]);
        }
        for (uint64_t i = 0; i < ids.size(); ++i) {
            auto [it, added] = owners.emplace(key(input[i]), ids[i]);
            if (added) {
                unique_ids.push_back(ids[i]);
                unique_rows.push_back(input[i]);
            } else {
                aliases.emplace_back(it->second, ids[i]);
            }
        }
    }
    const auto& accepted = graph->GetDuplicateTracker() ? unique_ids : ids;
    const auto& accepted_rows = graph->GetDuplicateTracker() ? unique_rows : input;
    if (!accepted.empty()) {
        Vector<const float*> indirect(allocator_);
        std::span<const float* const> local_rows;
        if (parameter_.add_use_codes && rows_by_id.empty()) {
            require_argument((old == 0U) || (codes != nullptr), "missing PiPNN distance codes");
            state.AppendIds(accepted);
            local_rows = accepted_rows;
        } else if (rows_by_id.empty()) {
            state.ReserveVectors(old + accepted.size(), dimensions_, allocator_);
            state.AppendIds(accepted);
            for (uint64_t i = 0; i < accepted.size(); ++i) {
                state.SetVector(old + i, accepted_rows[i]);
            }
            local_rows = state.Rows();
        } else {
            require_argument(state.RequiredCapacity() <= rows_by_id.size(),
                             "missing historical PiPNN row");
            state.AppendIds(accepted);
            if (state.HasDenseIds()) {
                local_rows = rows_by_id.first(state.ids.size());
            } else {
                indirect.reserve(state.ids.size());
                for (auto id : state.ids) {
                    indirect.push_back(rows_by_id[id]);
                }
                local_rows = indirect;
            }
        }
        PiPNNPipeline pipeline(parameter_,
                               dimensions_,
                               metric_,
                               allocator_,
                               thread_pool_,
                               thread_count_,
                               graph,
                               local_rows);
        pipeline.SetCodeDistances(codes, shared);
        if (old != 0U) {
            pipeline.Increment(state, old);
        } else {
            pipeline.BuildCached(state);
        }
    }
    for (auto [owner, alias] : aliases) {
        graph->SetDuplicateId(owner, alias);
    }
}

void
PiPNNGraphBuilder::Build(const GraphInterfacePtr& graph,
                         const Vector<InnerIdType>& ids_sequence,
                         const Vector<const float*>& rows,
                         const std::vector<std::string>* source_ids,
                         const PiPNNBuildCache* imported_cache,
                         std::shared_ptr<PiPNNBuildCache>* exported_cache,
                         const std::function<void(uint64_t, const float*)>& observe_row) const {
    Build(graph,
          ids_sequence,
          rows,
          source_ids == nullptr ? nullptr : source_ids->data(),
          source_ids == nullptr ? 0 : source_ids->size(),
          imported_cache,
          exported_cache,
          observe_row);
}

void
PiPNNGraphBuilder::Build(const GraphInterfacePtr& graph,
                         const Vector<InnerIdType>& ids_sequence,
                         const Vector<const float*>& rows,
                         const std::string* source_ids,
                         uint64_t source_id_count,
                         const PiPNNBuildCache* imported_cache,
                         std::shared_ptr<PiPNNBuildCache>* exported_cache,
                         const std::function<void(uint64_t, const float*)>& observe_row) const {
    // Keep the imported snapshot alive in the caller when input and output share storage.
    build_typed(graph,
                ids_sequence,
                rows,
                DataTypes::DATA_TYPE_FLOAT,
                source_ids,
                source_id_count,
                imported_cache,
                exported_cache,
                observe_row);
}

void
PiPNNGraphBuilder::Build(const GraphInterfacePtr& graph,
                         const Vector<InnerIdType>& ids_sequence,
                         const Vector<const uint16_t*>& rows,
                         DataTypes data_type,
                         const std::string* source_ids,
                         uint64_t source_id_count,
                         const PiPNNBuildCache* imported_cache,
                         std::shared_ptr<PiPNNBuildCache>* exported_cache) const {
    require_argument(
        data_type == DataTypes::DATA_TYPE_FP16 or data_type == DataTypes::DATA_TYPE_BF16,
        "PiPNN native half rows require FP16 or BF16");
    build_typed(graph,
                ids_sequence,
                rows,
                data_type,
                source_ids,
                source_id_count,
                imported_cache,
                exported_cache);
}

template <typename ElementType>
void
PiPNNGraphBuilder::build_typed(
    const GraphInterfacePtr& graph,
    const Vector<InnerIdType>& ids_sequence,
    const Vector<const ElementType*>& rows,
    DataTypes data_type,
    const std::string* source_ids,
    uint64_t source_id_count,
    const PiPNNBuildCache* imported_cache,
    std::shared_ptr<PiPNNBuildCache>* exported_cache,
    const std::function<void(uint64_t, const float*)>& observe_row) const {
    require_argument(graph != nullptr, "PiPNN graph must not be null");
    parameter_.Validate(graph->MaximumDegree());
    require_argument(not observe_row or (graph->GetDuplicateTracker() == nullptr and
                                         source_ids == nullptr and imported_cache == nullptr),
                     "ordered PiPNN row observation requires a cold non-deduplicated build");
    const auto build_pipeline = [&](const Vector<InnerIdType>& ids,
                                    const Vector<const ElementType*>& input_rows,
                                    bool use_cache,
                                    DuplicatePairs* near_duplicates) {
        if constexpr (std::is_same_v<ElementType, float>) {
            PiPNNPipeline pipeline(parameter_,
                                   dimensions_,
                                   metric_,
                                   allocator_,
                                   thread_pool_,
                                   thread_count_,
                                   graph,
                                   input_rows);
            pipeline.SetBuildRows(build_codes_);
            if (use_cache) {
                pipeline.ConfigureCache(
                    source_ids, source_id_count, imported_cache, exported_cache);
            }
            pipeline.ObserveRows(observe_row);
            pipeline.Build(ids, near_duplicates);
        } else {
            PiPNNPipeline pipeline(parameter_,
                                   dimensions_,
                                   metric_,
                                   allocator_,
                                   thread_pool_,
                                   thread_count_,
                                   graph,
                                   input_rows,
                                   data_type);
            pipeline.SetBuildRows(build_codes_);
            if (use_cache) {
                pipeline.ConfigureCache(
                    source_ids, source_id_count, imported_cache, exported_cache);
            }
            pipeline.Build(ids, near_duplicates);
        }
    };
    if (graph->GetDuplicateTracker() == nullptr) {
        build_pipeline(ids_sequence, rows, true, nullptr);
        return;
    }

    if (exported_cache != nullptr) {
        exported_cache->reset();  // Duplicate-group reservoirs require a separate cache format.
    }
    require_argument(ids_sequence.size() == rows.size(),
                     "PiPNN IDs and rows must have equal sizes");
    require_argument(ids_sequence.size() <= std::numeric_limits<uint32_t>::max(),
                     "PiPNN point count exceeds the local ID limit");
    UnorderedSet<InnerIdType> seen_ids(allocator_);
    seen_ids.reserve(ids_sequence.size());
    for (uint64_t local_id = 0; local_id < ids_sequence.size(); ++local_id) {
        require_argument(ids_sequence[local_id] < graph->MaxCapacity(),
                         "PiPNN input ID is outside the graph capacity");
        require_argument(seen_ids.emplace(ids_sequence[local_id]).second,
                         "PiPNN input IDs must be unique");
        require_argument(rows[local_id] != nullptr, "PiPNN input rows must not be null");
    }
    Vector<InnerIdType> representative_ids(allocator_);
    Vector<const ElementType*> representative_rows(allocator_);
    DuplicatePairs duplicates(allocator_);
    DuplicatePairs near_duplicates(allocator_);
    const bool use_threshold =
        metric_ == MetricType::METRIC_TYPE_L2SQR and parameter_.duplicate_distance_threshold > 0.0F;
    Vector<uint32_t> order(allocator_);
    if (use_threshold and not std::is_sorted(ids_sequence.begin(), ids_sequence.end())) {
        order.resize(ids_sequence.size());
        std::iota(order.begin(), order.end(), uint32_t{0});
        std::sort(order.begin(), order.end(), [&](uint32_t lhs, uint32_t rhs) {
            return ids_sequence[lhs] < ids_sequence[rhs];
        });
    }
    group_duplicate_rows(ids_sequence,
                         order,
                         rows,
                         dimensions_,
                         allocator_,
                         representative_ids,
                         representative_rows,
                         duplicates);
    build_pipeline(
        representative_ids, representative_rows, false, use_threshold ? &near_duplicates : nullptr);
    UnorderedMap<InnerIdType, InnerIdType> final_representatives(allocator_);
    if (not duplicates.empty() and not near_duplicates.empty()) {
        final_representatives.reserve(near_duplicates.size());
    }
    for (const auto& [representative, duplicate] : near_duplicates) {
        graph->SetDuplicateId(representative, duplicate);
        if (not duplicates.empty()) {
            final_representatives.emplace(duplicate, representative);
        }
    }
    for (const auto& [representative, duplicate] : duplicates) {
        const auto it = final_representatives.find(representative);
        graph->SetDuplicateId(it == final_representatives.end() ? representative : it.value(),
                              duplicate);
    }
}

}  // namespace vsag
