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

// Handle definitions and error helpers shared by the C ABI implementations
// (vsag_c_api.cpp and the evaluation C ABI in tools/eval/vsag_eval_c_api.cpp).

#include <vsag/dataset.h>
#include <vsag/errors.h>
#include <vsag/index.h>
#include <vsag/vsag_c_api.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

struct vsag_error {
    int32_t code;
    std::string message;
};

struct vsag_dataset {
    int64_t num_elements{0};
    int64_t dim{0};
    const int64_t* ids{nullptr};
    const float* float32_vectors{nullptr};
    const uint16_t* float16_vectors{nullptr};
    const int8_t* int8_vectors{nullptr};
    const uint32_t* index_pointers{nullptr};
    const uint32_t* indices{nullptr};
    const float* values{nullptr};
    uint8_t multi_vector_kind{0};  // 0: none, 1: float32, 2: float16
    const uint64_t* multi_vector_offsets{nullptr};
    const float* float32_multi_vectors{nullptr};
    const uint16_t* float16_multi_vectors{nullptr};
};

struct vsag_index {
    std::shared_ptr<vsag::Index> index;
    // Keeps the engine's host resources alive for as long as the index exists.
    std::shared_ptr<void> owner;
};

namespace vsag::c_api {

// Returned when allocating an error object fails; vsag_error_destroy() never frees it.
inline vsag_error*
out_of_memory_error() {
    static vsag_error error{VSAG_NO_ENOUGH_MEMORY, "out of memory"};
    return &error;
}

inline vsag_error_t*
make_error(int32_t code, const std::string& message) noexcept {
    try {
        return new vsag_error{code, message};
    } catch (...) {
        return out_of_memory_error();
    }
}

inline vsag_error_t*
make_error(const vsag::Error& error) noexcept {
    return make_error(-static_cast<int32_t>(error.type), error.message);
}

inline vsag_error_t*
invalid_argument(const std::string& message) noexcept {
    return make_error(VSAG_INVALID_ARGUMENT, message);
}

template <typename Fn>
vsag_error_t*
guarded(Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return out_of_memory_error();
    } catch (const std::invalid_argument& e) {
        return invalid_argument(e.what());
    } catch (const std::exception& e) {
        return make_error(VSAG_INTERNAL_ERROR, e.what());
    } catch (...) {
        return make_error(VSAG_UNKNOWN_ERROR, "unknown error");
    }
}

template <typename T>
vsag_error_t*
to_error(const tl::expected<T, vsag::Error>& result) noexcept {
    return result.has_value() ? nullptr : make_error(result.error());
}

inline vsag_error_t*
require(bool condition, const char* message) noexcept {
    return condition ? nullptr : invalid_argument(message);
}

#define VSAG_REQUIRE(condition, message)                                            \
    do {                                                                            \
        if (vsag_error_t* _vsag_error = vsag::c_api::require(condition, message)) { \
            return _vsag_error;                                                     \
        }                                                                           \
    } while (0)

// A vsag::Dataset built from a handle, plus any sparse or multi-vector descriptors it points at.
struct DatasetView {
    vsag::DatasetPtr dataset;
    std::vector<vsag::SparseVector> sparse_vectors;
    std::vector<vsag::MultiVector> multi_vectors;
    std::vector<vsag::MultiVector16> float16_multi_vectors;
};

inline DatasetView
make_view(const vsag_dataset_t* handle,
          bool single_query,
          bool allow_zero_dim = false,
          bool require_ids = false,
          bool allow_multi_vector = false);

inline DatasetView
make_view(const vsag_dataset_t* handle,
          bool single_query,
          bool allow_zero_dim,
          bool require_ids,
          bool allow_multi_vector) {
    if (handle == nullptr) {
        throw std::invalid_argument("dataset is NULL");
    }
    if (handle->num_elements < 0) {
        throw std::invalid_argument("dataset num_elements must be positive");
    }
    if (single_query and handle->num_elements != 1) {
        throw std::invalid_argument("dataset must hold exactly one vector");
    }
    const bool is_multi_vector = handle->multi_vector_kind != 0;
    if (is_multi_vector and not allow_multi_vector) {
        throw std::invalid_argument(
            "multi-vector dataset is only supported by multi-vector indexes (simq, warp)");
    }
    if (handle->num_elements == 0) {
        if (handle->dim < 0) {
            throw std::invalid_argument("dataset dim must not be negative");
        }
        DatasetView empty;
        empty.dataset = vsag::Dataset::Make()->Owner(false)->NumElements(0)->Dim(handle->dim);
        if (is_multi_vector) {
            if (handle->dim <= 0) {
                throw std::invalid_argument("multi-vector dim must be positive");
            }
            if (handle->multi_vector_offsets == nullptr) {
                throw std::invalid_argument("multi-vector offsets must not be NULL");
            }
            if (handle->multi_vector_offsets[0] != 0) {
                throw std::invalid_argument("multi-vector offsets[0] must be 0");
            }
            static const vsag::MultiVector kEmptyFp32{0, nullptr};
            static const vsag::MultiVector16 kEmptyFp16{0, nullptr};
            static const int64_t kEmptyId = 0;
            empty.dataset->MultiVectorDim(handle->dim);
            if (handle->multi_vector_kind == 1) {
                empty.dataset->MultiVectors(&kEmptyFp32);
            } else {
                empty.dataset->Float16MultiVectors(&kEmptyFp16);
            }
            if (handle->ids != nullptr) {
                empty.dataset->Ids(handle->ids);
            } else if (require_ids) {
                empty.dataset->Ids(&kEmptyId);
            }
        }
        return empty;
    }
    // Write entry points dereference the ids array for every element, so a populated
    // dataset without ids is an argument error instead of a crash inside the backend.
    if (require_ids and handle->ids == nullptr) {
        throw std::invalid_argument("dataset ids are required for write operations");
    }
    const bool is_sparse = handle->index_pointers != nullptr;
    const bool is_dense = handle->float32_vectors != nullptr or
                          handle->float16_vectors != nullptr or handle->int8_vectors != nullptr;
    if (is_multi_vector and (is_dense or is_sparse)) {
        throw std::invalid_argument("dataset cannot mix multi-vector with dense or sparse vectors");
    }
    // Every populated dataset must carry storage: sparse, dense and multi-vector backends
    // dereference the arrays directly, so a missing pointer would crash instead of reporting
    // an error.
    if (not is_sparse and not is_dense and not is_multi_vector) {
        throw std::invalid_argument("dataset has no vectors");
    }
    if (is_multi_vector and handle->dim <= 0) {
        throw std::invalid_argument("multi-vector dim must be positive");
    }
    // A zero-dimensional dense buffer is only meaningful for the empty-index early return: on a
    // populated index the backend reads `dim` floats from the buffer before validating, so an
    // empty query would be an out-of-bounds read.
    if (is_dense and
        (handle->dim < 0 or (handle->dim == 0 and (not single_query or not allow_zero_dim)))) {
        throw std::invalid_argument("dataset dim must be positive");
    }

    DatasetView view;
    view.dataset = vsag::Dataset::Make();
    view.dataset->Owner(false)->NumElements(handle->num_elements);
    if (handle->dim > 0) {
        view.dataset->Dim(handle->dim);
    }
    if (handle->ids != nullptr) {
        view.dataset->Ids(handle->ids);
    }
    if (handle->float32_vectors != nullptr) {
        view.dataset->Float32Vectors(handle->float32_vectors);
    }
    if (handle->float16_vectors != nullptr) {
        view.dataset->Float16Vectors(handle->float16_vectors);
    }
    if (handle->int8_vectors != nullptr) {
        view.dataset->Int8Vectors(handle->int8_vectors);
    }
    if (is_sparse) {
        const auto* pointers = handle->index_pointers;
        if (pointers[0] != 0) {
            throw std::invalid_argument("index_pointers[0] must be 0");
        }
        view.sparse_vectors.resize(handle->num_elements);
        for (int64_t i = 0; i < handle->num_elements; ++i) {
            const uint32_t begin = pointers[i];
            const uint32_t end = pointers[i + 1];
            if (end < begin) {
                throw std::invalid_argument("index_pointers must be non-decreasing");
            }
            if (end > begin and (handle->indices == nullptr or handle->values == nullptr)) {
                throw std::invalid_argument("sparse indices and values must not be NULL");
            }
            auto& row = view.sparse_vectors[i];
            row.len_ = end - begin;
            row.ids_ = handle->indices == nullptr ? nullptr
                                                  : const_cast<uint32_t*>(handle->indices) + begin;
            row.vals_ =
                handle->values == nullptr ? nullptr : const_cast<float*>(handle->values) + begin;
        }
        view.dataset->SparseVectors(view.sparse_vectors.data());
    }
    if (is_multi_vector) {
        const auto* offsets = handle->multi_vector_offsets;
        if (offsets == nullptr) {
            throw std::invalid_argument("multi-vector offsets must not be NULL");
        }
        if (offsets[0] != 0) {
            throw std::invalid_argument("multi-vector offsets[0] must be 0");
        }
        const auto dim = static_cast<uint64_t>(handle->dim);
        const bool is_fp16 = handle->multi_vector_kind == 2;
        const uint64_t elem_size = is_fp16 ? sizeof(uint16_t) : sizeof(float);
        const uint64_t max_tokens = static_cast<uint64_t>(PTRDIFF_MAX) / elem_size / dim;
        const auto count = static_cast<uint64_t>(handle->num_elements);
        if (is_fp16) {
            view.float16_multi_vectors.resize(count);
        } else {
            view.multi_vectors.resize(count);
        }
        for (uint64_t i = 0; i < count; ++i) {
            const uint64_t begin = offsets[i];
            const uint64_t end = offsets[i + 1];
            if (end < begin) {
                throw std::invalid_argument("multi-vector offsets must be non-decreasing");
            }
            const uint64_t len = end - begin;
            if (len > std::numeric_limits<uint32_t>::max()) {
                throw std::invalid_argument("multi-vector document token count exceeds uint32");
            }
            if (end > max_tokens) {
                throw std::invalid_argument("multi-vector token buffer size overflow");
            }
            if (is_fp16) {
                if (len > 0 and handle->float16_multi_vectors == nullptr) {
                    throw std::invalid_argument("multi-vector token buffer must not be NULL");
                }
                auto& row = view.float16_multi_vectors[i];
                row.len_ = static_cast<uint32_t>(len);
                row.vectors_ = len == 0 ? nullptr
                                        : const_cast<uint16_t*>(handle->float16_multi_vectors) +
                                              begin * dim;
            } else {
                if (len > 0 and handle->float32_multi_vectors == nullptr) {
                    throw std::invalid_argument("multi-vector token buffer must not be NULL");
                }
                auto& row = view.multi_vectors[i];
                row.len_ = static_cast<uint32_t>(len);
                row.vectors_ = len == 0 ? nullptr
                                        : const_cast<float*>(handle->float32_multi_vectors) +
                                              begin * dim;
            }
        }
        view.dataset->MultiVectorDim(handle->dim);
        if (is_fp16) {
            view.dataset->Float16MultiVectors(view.float16_multi_vectors.data());
        } else {
            view.dataset->MultiVectors(view.multi_vectors.data());
        }
    }
    return view;
}

}  // namespace vsag::c_api
