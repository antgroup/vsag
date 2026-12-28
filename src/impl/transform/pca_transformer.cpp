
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

#include "pca_transformer.h"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>

#include "common.h"
#include "impl/blas/blas_function.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

bool
solve_pca(int32_t dim, float* eigen_vectors, float* eigen_values) {
    const auto status = BlasFunction::Ssyev(BlasFunction::RowMajor,
                                            BlasFunction::JobV,
                                            BlasFunction::Upper,
                                            dim,
                                            eigen_vectors,
                                            dim,
                                            eigen_values);
    if (status != 0) {
        logger::error(fmt::format("Error in ssyev: {}", status));
        return false;
    }
    return true;
}

void
copy_principal_axes(const float* eigen_vectors, uint64_t dim, uint64_t axes, float* matrix) {
    // LAPACKE returns columns in increasing order of variance, even in row-major storage.
    for (uint64_t i = 0; i < axes; ++i) {
        for (uint64_t j = 0; j < dim; ++j) {
            matrix[i * dim + j] = eigen_vectors[j * dim + (dim - 1 - i)];
        }
    }
}

uint64_t
ginger_output_dim(const Vector<float>& eigen_values) {
    // Ginger's squared-L2 layout packs two 4-bit values per byte with an 8-byte row tail.
    constexpr uint64_t alignment = 128;
    constexpr uint64_t tail = 16;
    const double target = 0.9F * std::accumulate(eigen_values.begin(), eigen_values.end(), 0.0);
    const uint64_t dim = eigen_values.size();
    double sum = 0.0;
    for (uint64_t i = 1; i <= dim; ++i) {
        sum += eigen_values[dim - i];
        if (sum >= target) {
            const auto aligned = ((i + tail + alignment - 1) / alignment) * alignment - tail;
            return 2 * aligned < dim ? aligned : 0;
        }
    }
    return 0;
}

}  // namespace

PCATransformer::PCATransformer(Allocator* allocator, int64_t input_dim, int64_t output_dim)
    : VectorTransformer(allocator, input_dim, output_dim),
      configured_output_dim_(output_dim),
      pca_matrix_(allocator),
      mean_(allocator) {
    pca_matrix_.resize(output_dim * input_dim);
    mean_.resize(input_dim);
    this->type_ = VectorTransformerType::PCA;
}

void
PCATransformer::Train(const float* data, uint64_t count) {
    if (data == nullptr) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "PCA training data pointer is null");
    }
    if (count < 2) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            fmt::format("PCA training requires at least 2 samples, got {}", count));
    }
    vsag::Vector<float> centralized_data(allocator_);
    centralized_data.resize(count * input_dim_, 0.0F);

    vsag::Vector<float> covariance_matrix(allocator_);
    covariance_matrix.resize(input_dim_ * input_dim_, 0.0F);

    // 1. compute mean (stored in mean_)
    ComputeColumnMean(data, count);

    // 2. centralize data
    for (uint64_t i = 0; i < count; ++i) {
        CentralizeData(data + i * input_dim_, centralized_data.data() + i * input_dim_);
    }

    // 3. get covariance matrix
    ComputeCovarianceMatrix(centralized_data.data(), count, covariance_matrix.data());

    // 4. eigen decomposition (stored in pca_matrix_)
    CHECK_ARGUMENT(PerformEigenDecomposition(covariance_matrix.data()),
                   "PCA eigen decomposition failed");
}

uint64_t
PCATransformer::TrainGinger(const float* data, uint64_t count, bool automatic) {
    const bool valid_input_dim =
        input_dim_ > 0 and input_dim_ <= std::numeric_limits<int32_t>::max();
    CHECK_ARGUMENT(valid_input_dim, "invalid Ginger PCA input dimension");
    if (automatic and input_dim_ < 512) {
        return 0;
    }
    const bool valid_output_dim =
        automatic or (configured_output_dim_ > 0 and configured_output_dim_ <= input_dim_);
    CHECK_ARGUMENT(valid_output_dim, "invalid Ginger PCA output dimension");
    const bool has_training_data = data != nullptr and count >= 2;
    CHECK_ARGUMENT(has_training_data, "Ginger PCA requires at least two vectors");
    const auto dim = static_cast<uint64_t>(input_dim_);
    const auto max_floats = static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(float);
    CHECK_ARGUMENT(std::max(count, dim) <= max_floats / dim, "Ginger PCA allocation overflow");

    // Accumulate the mean in double precision. Only covariance estimation uses this mean.
    Vector<double> sums(dim, 0.0, allocator_);
    for (uint64_t i = 0; i < count; ++i) {
        for (uint64_t j = 0; j < dim; ++j) {
            sums[j] += data[i * dim + j];
        }
    }
    Vector<float> center(dim, allocator_);
    for (uint64_t j = 0; j < dim; ++j) {
        center[j] = static_cast<float>(sums[j] / static_cast<double>(count));
    }

    // Bound scratch space independently of the training set size. SSYEV overwrites
    // this covariance matrix with its eigenvectors.
    const uint64_t block_rows = std::min<uint64_t>(count, 4096);
    Vector<float> centered(block_rows * dim, allocator_);
    Vector<float> covariance(dim * dim, allocator_);
    const auto d = static_cast<int32_t>(dim);
    for (uint64_t start = 0; start < count; start += block_rows) {
        const auto rows = std::min(block_rows, count - start);
        for (uint64_t i = 0; i < rows; ++i) {
            for (uint64_t j = 0; j < dim; ++j) {
                centered[i * dim + j] = data[(start + i) * dim + j] - center[j];
            }
        }
        // The eigensolver only reads the upper triangle of X^T X.
        BlasFunction::Ssyrk(BlasFunction::RowMajor,
                            BlasFunction::CblasUpper,
                            BlasFunction::Trans,
                            d,
                            static_cast<int32_t>(rows),
                            1.0F / static_cast<float>(count - 1),
                            centered.data(),
                            d,
                            start == 0 ? 0.0F : 1.0F,
                            covariance.data(),
                            d);
    }
    const auto finite = [](float value) { return std::isfinite(value); };
    CHECK_ARGUMENT(std::all_of(covariance.begin(), covariance.end(), finite),
                   "non-finite Ginger PCA covariance");
    Vector<float> eigen_values(dim, allocator_);
    CHECK_ARGUMENT(solve_pca(d, covariance.data(), eigen_values.data()) and
                       std::all_of(eigen_values.begin(), eigen_values.end(), finite),
                   "Ginger PCA eigen decomposition failed");
    const auto axes =
        automatic ? ginger_output_dim(eigen_values) : static_cast<uint64_t>(configured_output_dim_);
    if (axes == 0) {
        return 0;
    }

    Vector<float> matrix(axes * dim, allocator_);
    copy_principal_axes(covariance.data(), dim, axes, matrix.data());
    pca_matrix_.swap(matrix);
    output_dim_ = static_cast<int64_t>(axes);
    std::fill(mean_.begin(), mean_.end(), 0.0F);
    return axes;
}

void
PCATransformer::TrainRows(const TrainingRows& rows) {
    // Partial memory optimization: retain the original centralized N*D matrix,
    // covariance D*D matrix, original SGEMM shape and eigen decomposition.
    const bool valid_shape = rows.Dim() == input_dim_ && input_dim_ > 0 &&
                             input_dim_ <= std::numeric_limits<int32_t>::max() && output_dim_ > 0 &&
                             output_dim_ <= input_dim_ && rows.Count() >= 2;
    CHECK_ARGUMENT(valid_shape, "invalid PCA TrainingRows shape");
    const bool valid_extent =
        rows.Count() <= static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(float) / input_dim_ &&
        static_cast<uint64_t>(input_dim_) <=
            static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(float) / input_dim_;
    CHECK_ARGUMENT(valid_extent, "PCA TrainingRows allocation overflow");
    Vector<float> centralized_data(rows.Count() * input_dim_, 0.0F, allocator_);
    Vector<float> covariance_matrix(input_dim_ * input_dim_, 0.0F, allocator_);
    Vector<float> row(input_dim_, 0.0F, allocator_);
    std::fill(mean_.begin(), mean_.end(), 0.0F);
    for (uint64_t i = 0; i < rows.Count(); ++i) {
        rows.Read(i, row.data());
        for (uint64_t j = 0; j < input_dim_; ++j) {
            mean_[j] += row[j];
        }
    }
    for (uint64_t j = 0; j < input_dim_; ++j) {
        mean_[j] /= static_cast<float>(rows.Count());
    }
    for (uint64_t i = 0; i < rows.Count(); ++i) {
        rows.Read(i, row.data());
        CentralizeData(row.data(), centralized_data.data() + i * input_dim_);
    }
    ComputeCovarianceMatrix(centralized_data.data(), rows.Count(), covariance_matrix.data());
    PerformEigenDecomposition(covariance_matrix.data());
}

void
PCATransformer::Transform(const float* input_vec, float* output_vec, uint8_t* meta) const {
    vsag::Vector<float> centralized_vec(allocator_);
    centralized_vec.resize(input_dim_, 0.0F);

    // centralize
    this->CentralizeData(input_vec, centralized_vec.data());

    // output_vec[i] = sum_j(input_vec[j] * pca_matrix_[j, i])
    // e.g., input_dim == 3, output_dim == 2
    //       [1, 0, 0,] * [1,]  = [1,]
    //       [0, 0, 1 ]   [2,]  = [3 ]
    //                    [3 ]
    BlasFunction::Sgemv(BlasFunction::RowMajor,
                        BlasFunction::NoTrans,
                        static_cast<int32_t>(output_dim_),
                        static_cast<int32_t>(input_dim_),
                        1.0F,
                        pca_matrix_.data(),
                        static_cast<int32_t>(input_dim_),
                        centralized_vec.data(),
                        1,
                        0.0F,
                        output_vec,
                        1);

    if (meta != nullptr) {
        // Preserve the existing serialized code layout and value. The metadata is
        // currently not consumed by RecoveryDistance.
        const float residual_norm = 0.0F;
        std::memcpy(meta, &residual_norm, sizeof(residual_norm));
    }
}

void
PCATransformer::InverseTransform(const float* input_vec, float* output_vec) const {
    throw VsagException(ErrorType::INTERNAL_ERROR, "InverseTransform not implement");
}

void
PCATransformer::Serialize(StreamWriter& writer) const {
    StreamWriter::WriteVector(writer, this->pca_matrix_);
    StreamWriter::WriteVector(writer, this->mean_);
}

void
PCATransformer::Deserialize(StreamReader& reader) {
    // A zero configured width denotes automatic Ginger PCA. The original wire
    // format stores the matrix length, so the row count recovers the trained width.
    uint64_t size = 0;
    StreamReader::ReadObj(reader, size);
    const auto dim = static_cast<uint64_t>(input_dim_);
    const bool valid_length = input_dim_ > 0 and size % dim == 0 and size <= pca_matrix_.max_size();
    CHECK_ARGUMENT(valid_length, "invalid serialized PCA model shape");
    const auto axes = size / dim;
    const bool valid_width =
        axes <= dim and
        (configured_output_dim_ == 0 or axes == static_cast<uint64_t>(configured_output_dim_));
    CHECK_ARGUMENT(valid_width, "invalid serialized PCA model shape");

    // Keep the old matrix and width consistent until both extents have been
    // validated. A fixed-width restore normally reuses the constructor's buffer.
    const bool resize = size != pca_matrix_.size();
    Vector<float> replacement(allocator_);
    auto& matrix = resize ? replacement : pca_matrix_;
    if (size != 0) {
        matrix.resize(size);
        reader.Read(reinterpret_cast<char*>(matrix.data()), size * sizeof(float));
    }
    uint64_t mean_size = 0;
    StreamReader::ReadObj(reader, mean_size);
    // RaBitQ can project the origin immediately after loading to recover cached norms.
    // Automatic selection changes only the axis count, never the input mean length.
    CHECK_ARGUMENT(mean_size == mean_.size(), "invalid serialized PCA model shape");
    reader.Read(reinterpret_cast<char*>(mean_.data()), mean_size * sizeof(float));
    if (resize) {
        pca_matrix_.swap(replacement);
        output_dim_ = static_cast<int64_t>(axes);
    }
}

void
PCATransformer::ComputeColumnMean(const float* data, uint64_t count) {
    std::fill(mean_.begin(), mean_.end(), 0.0F);

    for (uint64_t i = 0; i < count; ++i) {
        for (uint64_t j = 0; j < input_dim_; ++j) {
            mean_[j] += data[i * input_dim_ + j];
        }
    }

    for (uint64_t j = 0; j < input_dim_; ++j) {
        mean_[j] /= static_cast<float>(count);
    }
}

void
PCATransformer::CentralizeData(const float* original_data, float* centralized_data) const {
    for (uint64_t j = 0; j < input_dim_; ++j) {
        centralized_data[j] = original_data[j] - mean_[j];
    }
}

void
PCATransformer::ComputeCovarianceMatrix(const float* centralized_data,
                                        uint64_t count,
                                        float* covariance_matrix) const {
    // Compute the covariance C = X^T X / (count - 1) with the configured BLAS backend.
    const auto dim = static_cast<int32_t>(input_dim_);
    const auto max_chunk = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    uint64_t processed = 0;
    while (processed < count) {
        const auto chunk = static_cast<int32_t>(std::min(count - processed, max_chunk));
        const float beta = processed == 0 ? 0.0F : 1.0F;
        BlasFunction::Sgemm(BlasFunction::RowMajor,
                            BlasFunction::Trans,
                            BlasFunction::NoTrans,
                            dim,
                            dim,
                            chunk,
                            1.0F / static_cast<float>(count - 1),
                            centralized_data + processed * input_dim_,
                            dim,
                            centralized_data + processed * input_dim_,
                            dim,
                            beta,
                            covariance_matrix,
                            dim);
        processed += static_cast<uint64_t>(chunk);
    }
}

bool
PCATransformer::PerformEigenDecomposition(const float* covariance_matrix) {
    std::vector<float> eigen_values(input_dim_);
    std::vector<float> eigen_vectors(input_dim_ * input_dim_);
    std::copy(
        covariance_matrix, covariance_matrix + input_dim_ * input_dim_, eigen_vectors.begin());

    if (not solve_pca(
            static_cast<int32_t>(input_dim_), eigen_vectors.data(), eigen_values.data())) {
        return false;
    }
    copy_principal_axes(eigen_vectors.data(), input_dim_, output_dim_, pca_matrix_.data());
    return true;
}

void
PCATransformer::CopyPCAMatrix(float* out_pca_matrix) const {
    for (uint64_t i = 0; i < pca_matrix_.size(); i++) {
        out_pca_matrix[i] = pca_matrix_[i];
    }
}

void
PCATransformer::CopyMean(float* out_mean) const {
    for (uint64_t i = 0; i < mean_.size(); i++) {
        out_mean[i] = mean_[i];
    }
}

void
PCATransformer::SetMeanForTest(const float* input_mean) {
    for (uint64_t i = 0; i < mean_.size(); i++) {
        mean_[i] = input_mean[i];
    }
}

void
PCATransformer::SetPCAMatrixForTest(const float* input_pca_matrix) {
    for (uint64_t i = 0; i < pca_matrix_.size(); i++) {
        pca_matrix_[i] = input_pca_matrix[i];
    }
}

}  // namespace vsag
