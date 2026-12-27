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

#include "random_orthogonal_transformer.h"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "common.h"
#include "impl/blas/blas_function.h"
#include "impl/logger/logger.h"
#include "simd/fp32_simd.h"
#include "vsag_exception.h"

namespace vsag {
RandomOrthogonalMatrix::RandomOrthogonalMatrix(Allocator* allocator,
                                               int64_t dim,
                                               uint64_t retries,
                                               std::optional<uint64_t> seed)
    : VectorTransformer(allocator, dim),
      orthogonal_matrix_(allocator),
      generate_retries_(retries),
      seed_(seed) {
    orthogonal_matrix_.resize(dim * dim);
    this->type_ = VectorTransformerType::RANDOM_ORTHOGONAL;
}

void
RandomOrthogonalMatrix::Train(const float* data, uint64_t count) {
    // generate rom
    GenerateRandomOrthogonalMatrixWithRetry();

    // validate rom
    int retries = MAX_RETRIES;
    bool successful_gen = true;
    const float delta = 1e-4;
    double det = ComputeDeterminant();
    if (std::fabs(det - 1) > delta) {
        for (uint64_t i = 0; i < retries; i++) {
            successful_gen = seed_.has_value() ? GenerateRandomOrthogonalMatrix(*seed_ + i + 1)
                                               : GenerateRandomOrthogonalMatrix();
            if (successful_gen) {
                break;
            }
        }
    }
}

void
RandomOrthogonalMatrix::CopyOrthogonalMatrix(float* out_matrix) const {
    std::copy(orthogonal_matrix_.data(),
              orthogonal_matrix_.data() + this->input_dim_ * this->output_dim_,
              out_matrix);
}

void
RandomOrthogonalMatrix::Transform(const float* original_vec,
                                  float* transformed_vec,
                                  uint8_t* /*meta*/) const {
    // perform matrix-vector multiplication: y = Q * x
    auto dim = static_cast<int32_t>(this->input_dim_);
    BlasFunction::Sgemv(BlasFunction::RowMajor,
                        BlasFunction::NoTrans,
                        dim,
                        dim,
                        1.0F,
                        orthogonal_matrix_.data(),
                        dim,
                        original_vec,
                        1,
                        0.0F,
                        transformed_vec,
                        1);
}

void
RandomOrthogonalMatrix::TransformBatch(const float* original_vecs,
                                       float* transformed_vecs,
                                       uint64_t count) const {
    // y = Q * x for each vector. Each FP32ComputeIPBatch4 call takes one vector and four matrix
    // rows, so the vector is loaded once per four outputs; rows left over when dim is not a
    // multiple of four take one FP32ComputeIP each. Every output depends only on its own vector
    // and row, so a vector rotates to the same bits alone or in a batch of any size; the bits
    // can differ from Transform(), which uses BLAS. FP32ComputeIPBatch4 adds to its results, so
    // they start from zero rather than from whatever the output buffer holds.
    const auto dim = static_cast<uint64_t>(this->input_dim_);
    const float* matrix = orthogonal_matrix_.data();
    const uint64_t batch4_rows = dim - dim % 4;
    for (uint64_t begin = 0; begin < count; begin += TRANSFORM_GROUP_SIZE) {
        const auto group = std::min(TRANSFORM_GROUP_SIZE, count - begin);
        const float* input = original_vecs + begin * dim;
        float* output = transformed_vecs + begin * dim;
        for (uint64_t row = 0; row < batch4_rows; row += 4) {
            const float* row0 = matrix + row * dim;
            const float* row1 = row0 + dim;
            const float* row2 = row1 + dim;
            const float* row3 = row2 + dim;
            for (uint64_t i = 0; i < group; ++i) {
                float y0 = 0.0F;
                float y1 = 0.0F;
                float y2 = 0.0F;
                float y3 = 0.0F;
                FP32ComputeIPBatch4(input + i * dim, dim, row0, row1, row2, row3, y0, y1, y2, y3);
                float* out = output + i * dim + row;
                out[0] = y0;
                out[1] = y1;
                out[2] = y2;
                out[3] = y3;
            }
        }
        for (uint64_t row = batch4_rows; row < dim; ++row) {
            const float* matrix_row = matrix + row * dim;
            for (uint64_t i = 0; i < group; ++i) {
                output[i * dim + row] = FP32ComputeIP(matrix_row, input + i * dim, dim);
            }
        }
    }
}

void
RandomOrthogonalMatrix::InverseTransform(const float* transformed_vec, float* original_vec) const {
    // perform matrix-vector multiplication: x = Q^T * y
    auto dim = static_cast<int32_t>(this->input_dim_);
    BlasFunction::Sgemv(BlasFunction::RowMajor,
                        BlasFunction::Trans,
                        dim,
                        dim,
                        1.0F,
                        orthogonal_matrix_.data(),
                        dim,
                        transformed_vec,
                        1,
                        0.0F,
                        original_vec,
                        1);
}

bool
RandomOrthogonalMatrix::GenerateRandomOrthogonalMatrix() {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0, 1.0);

    auto dim = static_cast<uint64_t>(this->input_dim_);
    for (uint64_t i = 0; i < dim * dim; ++i) {
        orthogonal_matrix_[i] = dist(gen);
    }
    return OrthogonalizeRandomMatrix();
}

bool
RandomOrthogonalMatrix::GenerateRandomOrthogonalMatrix(uint64_t seed) {
    std::mt19937 gen(static_cast<uint32_t>(seed));
    std::normal_distribution<float> dist(0.0, 1.0);

    auto dim = static_cast<uint64_t>(this->input_dim_);
    for (uint64_t i = 0; i < dim * dim; ++i) {
        orthogonal_matrix_[i] = dist(gen);
    }
    return OrthogonalizeRandomMatrix();
}

bool
RandomOrthogonalMatrix::OrthogonalizeRandomMatrix() {
    auto dim = static_cast<uint64_t>(this->input_dim_);

    // QR decomposition with LAPACK
    std::vector<float> tau(dim, 0.0);
    auto lda = static_cast<int32_t>(dim);

    int32_t sgeqrf_result = BlasFunction::Sgeqrf(BlasFunction::RowMajor,
                                                 static_cast<int32_t>(dim),
                                                 static_cast<int32_t>(dim),
                                                 orthogonal_matrix_.data(),
                                                 lda,
                                                 tau.data());
    if (sgeqrf_result != 0) {
        logger::error(fmt::format("Error in sgeqrf: {}", sgeqrf_result));
        return false;
    }

    // generate Q matrix
    int32_t sorgqr_result = BlasFunction::Sorgqr(BlasFunction::RowMajor,
                                                 static_cast<int32_t>(dim),
                                                 static_cast<int32_t>(dim),
                                                 static_cast<int32_t>(dim),
                                                 orthogonal_matrix_.data(),
                                                 lda,
                                                 tau.data());
    if (sorgqr_result != 0) {
        logger::error(fmt::format("Error in sorgqr: {}", sorgqr_result));
        return false;
    }

    // make sure the determinant of the matrix is +1 (to avoid reflections)
    double det = ComputeDeterminant();  // TODO(ZXY): use another way to compute det
    if (det < 0) {
        // invert the first column
        // TODO(ZXY): use SIMD to accelerate
        for (uint64_t i = 0; i < dim; ++i) {
            orthogonal_matrix_[i * dim] = -orthogonal_matrix_[i * dim];
        }
    }

    return true;
}

void
RandomOrthogonalMatrix::GenerateRandomOrthogonalMatrixWithRetry() {
    for (uint64_t i = 0; i < generate_retries_; i++) {
        const bool result_gen = seed_.has_value() ? GenerateRandomOrthogonalMatrix(*seed_ + i)
                                                  : GenerateRandomOrthogonalMatrix();
        if (result_gen) {
            break;
        }
        logger::warn(fmt::format("Retrying generating random orthogonal matrix: {} times", i + 1));
    }
}

double
RandomOrthogonalMatrix::ComputeDeterminant() const {
    auto dim = static_cast<uint64_t>(this->input_dim_);
    // calculate determinants using LU decomposition
    // copy matrix
    std::vector<float> mat(orthogonal_matrix_.data(), orthogonal_matrix_.data() + dim * dim);
    std::vector<int> ipiv(dim);
    int32_t sgetrf_result = BlasFunction::Sgetrf(BlasFunction::RowMajor,
                                                 static_cast<int32_t>(dim),
                                                 static_cast<int32_t>(dim),
                                                 mat.data(),
                                                 static_cast<int32_t>(dim),
                                                 ipiv.data());
    if (sgetrf_result != 0) {
        logger::error(fmt::format("Error in sgetrf: {}", sgetrf_result));
        return 0;
    }

    double det = 1.0;
    int num_swaps = 0;
    for (uint64_t i = 0; i < dim; ++i) {
        det *= mat[i * dim + i];
        if (ipiv[i] != i + 1) {
            num_swaps++;
        }
    }
    if (num_swaps % 2 != 0) {
        det = -det;
    }
    return det;
}

void
RandomOrthogonalMatrix::Serialize(StreamWriter& writer) const {
    StreamWriter::WriteVector(writer, this->orthogonal_matrix_);
}

void
RandomOrthogonalMatrix::Deserialize(StreamReader& reader) {
    Vector<float> matrix(this->allocator_);
    StreamReader::ReadVector(reader, matrix);
    const uint64_t expected_size = this->input_dim_ * this->output_dim_;
    CHECK_ARGUMENT(matrix.size() == expected_size,
                   fmt::format("serialized random orthogonal matrix has {} elements; expected {}",
                               matrix.size(),
                               expected_size));
    CHECK_ARGUMENT(
        std::all_of(matrix.begin(), matrix.end(), [](float value) { return std::isfinite(value); }),
        "serialized random orthogonal matrix contains a non-finite value");
    this->orthogonal_matrix_ = std::move(matrix);
}

}  // namespace vsag
