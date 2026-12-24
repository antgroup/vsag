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

#include <array>
#include <utility>

#include "index_common_param.h"
#include "rabitq_split_datacell.h"
#include "utils/prefetch.h"

namespace vsag {

// Equivalent to main's temporary scalar records and code sums, with lazy blocks
// so that resuming Add on a snapshot does not first unpack the entire index.
class RaBitQSplitDataCellBase::ScalarBuildCache {
public:
    struct scalar_record {
        const uint8_t* code;
        uint64_t sum;
    };

    explicit ScalarBuildCache(RaBitQSplitDataCellBase& source)
        : allocator_(source.ExportCommonParam().allocator_),
          width_(source.GetScalarCodeSize()),
          blocks_(allocator_.get()) {
    }

    scalar_record
    Read(RaBitQSplitDataCellBase& source, InnerIdType id) {
        const auto index = id / BLOCK_SIZE;
        if (index >= blocks_.size()) {
            blocks_.resize(index + 1);
        }
        auto& block = blocks_[index];
        if (block == nullptr) {
            block = std::make_unique<scalar_block>(width_, allocator_.get());
            allocated_ += sizeof(scalar_block) + BLOCK_SIZE * width_;
        }
        const auto slot = id % BLOCK_SIZE;
        auto* code = block->codes.data + slot * width_;
        auto& sum = block->sums[slot];
        if (sum == EMPTY) {
            // Publish only a fully decoded row. A failed read may be retried.
            sum = source.ReadScalarCode(id, code);
        }
        return {code, sum};
    }

    void
    Invalidate(InnerIdType id) {
        const auto index = id / BLOCK_SIZE;
        if (index < blocks_.size() and blocks_[index] != nullptr) {
            blocks_[index]->sums[id % BLOCK_SIZE] = EMPTY;
        }
    }

    void
    Prefetch(InnerIdType id, uint64_t bytes) const {
        const auto index = id / BLOCK_SIZE;
        if (index < blocks_.size() and blocks_[index] != nullptr) {
            PrefetchLines(blocks_[index]->codes.data + (id % BLOCK_SIZE) * width_,
                          std::min(bytes, (width_ + 63) / 64 * 64));
        }
    }

    [[nodiscard]] uint64_t
    GetMemoryUsage() const {
        return sizeof(*this) + allocated_ + blocks_.capacity() * sizeof(blocks_[0]);
    }

private:
    static constexpr uint64_t BLOCK_SIZE = 256;
    static constexpr uint64_t EMPTY = std::numeric_limits<uint64_t>::max();

    struct scalar_block {
        scalar_block(uint64_t width, Allocator* allocator) : codes(BLOCK_SIZE * width, allocator) {
            sums.fill(EMPTY);
        }

        ByteBuffer codes;
        std::array<uint64_t, BLOCK_SIZE> sums;
    };

    // This cache belongs to a base class and may outlive the derived allocator.
    std::shared_ptr<Allocator> allocator_;
    const uint64_t width_;
    Vector<std::unique_ptr<scalar_block>> blocks_;
    uint64_t allocated_{0};
};

// A read-only adapter. Binding the query ID here leaves concurrent
// FP32 queries on the original split datacell and its regular computer.
class RaBitQSplitDataCellBase::ScalarBuildView final : public FlattenInterface {
public:
    ScalarBuildView(FlattenInterfacePtr source, InnerIdType query_id, bool use_cache)
        : source_(std::move(source)),
          query_id_(query_id),
          cached_source_(use_cache ? dynamic_cast<RaBitQSplitDataCellBase*>(source_.get())
                                   : nullptr) {
        total_count_ = source_->TotalCount();
        code_size_ = source_->code_size_;
        prefetch_stride_code_ = source_->prefetch_stride_code_;
        prefetch_depth_code_ = source_->prefetch_depth_code_;
    }

    ComputerInterfacePtr
    FactoryComputer(const void* /*query*/) override {
        // The raw input has already been encoded by insert_persistent_codes.
        return std::make_shared<build_computer>(query_id_);
    }

    void
    Query(float* dists,
          const ComputerInterfacePtr& computer,
          const InnerIdType* ids,
          InnerIdType count,
          QueryContext* /*ctx*/) override {
        const auto query_id = static_cast<const build_computer&>(*computer).id;
        if (cached_source_ == nullptr) {
            for (InnerIdType i = 0; i < count; ++i) {
                dists[i] = source_->ComputePairVectors(query_id, ids[i]);
            }
            return;
        }
        std::lock_guard guard(cached_source_->scalar_mutex_);
        auto& cache = cached_source_->scalar_cache_;
        InnerIdType i = 0;
        if (cache != nullptr) {
            try {
                const auto query = cache->Read(*cached_source_, query_id);
                const uint64_t bytes = 64ULL * prefetch_depth_code_;
                for (; i < count and i < prefetch_stride_code_; ++i) {
                    cache->Prefetch(ids[i], bytes);
                }
                for (i = 0; i < count; ++i) {
                    if (prefetch_stride_code_ < count - i) {
                        cache->Prefetch(ids[i + prefetch_stride_code_], bytes);
                    }
                    const auto row = cache->Read(*cached_source_, ids[i]);
                    dists[i] = cached_source_->ComputeScalarCodesDistance(
                        query.code, query.sum, row.code, row.sum);
                }
            } catch (const std::bad_alloc&) {
                cache.reset();
            }
        }
        // If this optional cache is released, preserve the same integer scoring.
        for (; i < count; ++i) {
            dists[i] = source_->ComputePairVectors(query_id, ids[i]);
        }
    }

    float
    ComputePairVectors(InnerIdType lhs, InnerIdType rhs) override {
        if (cached_source_ == nullptr) {
            return source_->ComputePairVectors(lhs, rhs);
        }
        std::lock_guard guard(cached_source_->scalar_mutex_);
        auto& cache = cached_source_->scalar_cache_;
        if (cache != nullptr) {
            try {
                const auto a = cache->Read(*cached_source_, lhs);
                const auto b = cache->Read(*cached_source_, rhs);
                return cached_source_->ComputeScalarCodesDistance(a.code, a.sum, b.code, b.sum);
            } catch (const std::bad_alloc&) {
                cache.reset();
            }
        }
        return source_->ComputePairVectors(lhs, rhs);
    }

    void
    Prefetch(InnerIdType id) override {
        if (cached_source_ == nullptr) {
            source_->Prefetch(id);
            return;
        }
        std::lock_guard guard(cached_source_->scalar_mutex_);
        if (cached_source_->scalar_cache_ != nullptr) {
            cached_source_->scalar_cache_->Prefetch(id, 64ULL * prefetch_depth_code_);
        }
    }

    std::string
    GetQuantizerName() override {
        return source_->GetQuantizerName();
    }

    MetricType
    GetMetricType() override {
        return source_->GetMetricType();
    }

    const uint8_t*
    GetCodesById(InnerIdType id, bool& release) const override {
        return source_->GetCodesById(id, release);
    }

    void
    Release(const uint8_t* codes) const override {
        source_->Release(codes);
    }

    bool
    GetCodesById(InnerIdType id, uint8_t* codes) const override {
        return source_->GetCodesById(id, codes);
    }

    bool
    Encode(const float* vector, uint8_t* codes) override {
        return source_->Encode(vector, codes);
    }

    bool
    Decode(const uint8_t* codes, float* vector) override {
        return source_->Decode(codes, vector);
    }

    void
    ExportModel(const FlattenInterfacePtr& other) const override {
        source_->ExportModel(other);
    }

    void
    Train(const void* /*data*/, uint64_t /*count*/) override {
        reject_write();
    }

    void
    InsertVector(const void* /*vector*/, InnerIdType /*idx*/) override {
        reject_write();
    }

    void
    BatchInsertVector(const void* /*vectors*/,
                      InnerIdType /*count*/,
                      InnerIdType* /*idx_vec*/) override {
        reject_write();
    }

    void
    Resize(InnerIdType /*capacity*/) override {
        reject_write();
    }

private:
    struct build_computer final : public ComputerInterface {
        explicit build_computer(InnerIdType query_id) : id(query_id) {
        }

        InnerIdType id;
    };

    [[noreturn]] static void
    reject_write() {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "RaBitQ scalar build view is read-only");
    }

    FlattenInterfacePtr source_;
    InnerIdType query_id_;
    RaBitQSplitDataCellBase* cached_source_;  // Borrowed from source_ only for insertion.
};

FlattenInterfacePtr
RaBitQSplitDataCellBase::MakeScalarBuildView(InnerIdType id) {
    auto source = weak_from_this().lock();
    // The serialized quantizer's metric field may contain its historical L2 default.
    // The datacell's common parameters describe the metric actually requested by the index.
    if (source == nullptr or not InMemory() or id >= TotalCount() or
        ExportCommonParam().metric_ != MetricType::METRIC_TYPE_L2SQR) {
        return nullptr;
    }
    try {
        auto view = std::make_shared<ScalarBuildView>(std::move(source), id, true);
        std::lock_guard guard(scalar_mutex_);
        if (scalar_cache_ == nullptr) {
            scalar_cache_ = std::make_shared<ScalarBuildCache>(*this);
        }
        return view;
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

FlattenInterfacePtr
RaBitQSplitDataCellBase::MakeStoredCodeView(const FlattenInterfacePtr& codes, InnerIdType id) {
    return std::make_shared<ScalarBuildView>(codes, id, false);
}

void
RaBitQSplitDataCellBase::ReleaseScalarBuildCache() {
    std::lock_guard guard(scalar_mutex_);
    scalar_cache_.reset();
}

std::unique_lock<std::mutex>
RaBitQSplitDataCellBase::lock_scalar_build_write(InnerIdType id) {
    if (not InMemory()) {
        return {};
    }
    std::unique_lock guard(scalar_mutex_);
    if (scalar_cache_ != nullptr) {
        scalar_cache_->Invalidate(id);
    }
    return guard;
}

uint64_t
RaBitQSplitDataCellBase::scalar_build_memory_usage() const {
    std::lock_guard guard(scalar_mutex_);
    return scalar_cache_ == nullptr ? 0 : scalar_cache_->GetMemoryUsage();
}

}  // namespace vsag
