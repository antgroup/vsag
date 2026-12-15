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

#include "analyze_io.h"

#include <fmt/format.h>

#include <fstream>
#include <limits>
#include <memory>
#include <vector>

namespace vsag {
namespace {

std::streamsize
to_stream_size(uint64_t bytes) {
    return static_cast<std::streamsize>(bytes);
}

/// Reports the total size of `stream` in bytes without moving the read position. Returns false
/// when the size cannot be queried, in which case callers skip the pre-allocation guard and rely
/// on the read checks instead.
bool
get_file_size(std::fstream& stream, uint64_t* file_size) {
    const auto position = stream.tellg();
    stream.seekg(0, std::ios::end);
    const auto end_pos = stream.tellg();
    stream.seekg(position >= 0 ? position : std::streampos(0));
    if (end_pos < 0) {
        return false;
    }
    *file_size = static_cast<uint64_t>(end_pos);
    return true;
}

bool
checked_mul(uint64_t lhs, uint64_t rhs, uint64_t* result) {
    if (lhs != 0 and rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    *result = lhs * rhs;
    return true;
}

bool
checked_add(uint64_t lhs, uint64_t rhs, uint64_t* result) {
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        return false;
    }
    *result = lhs + rhs;
    return true;
}

}  // namespace

tl::expected<DatasetPtr, Error>
LoadDenseFloat32Dataset(const std::string& path) {
    std::fstream in_stream(path, std::ios::binary | std::ios::in);
    if (not in_stream.is_open()) {
        return tl::unexpected(Error(ErrorType::MISSING_FILE,
                                    fmt::format("Failed to open dense dataset file: {}", path)));
    }

    uint32_t rows = 0;
    uint32_t dim = 0;
    in_stream.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    in_stream.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if (not in_stream.good()) {
        return tl::unexpected(
            Error(ErrorType::READ_ERROR,
                  fmt::format("Failed to read dense dataset header from file: {}", path)));
    }
    // Reject headers the file cannot possibly back before allocating the payload.
    uint64_t element_count = 0;
    uint64_t payload_bytes = 0;
    uint64_t required_bytes = 0;
    uint64_t file_size = 0;
    if (not checked_mul(rows, dim, &element_count) or
        not checked_mul(element_count, sizeof(float), &payload_bytes) or
        not checked_add(sizeof(uint32_t) * 2, payload_bytes, &required_bytes) or
        (get_file_size(in_stream, &file_size) and file_size < required_bytes)) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  fmt::format("Failed to read dense dataset payload from file: {}", path)));
    }

    // Keep the allocation non-empty so Owner(true) always frees a valid array.
    std::unique_ptr<float[]> vectors(new float[element_count == 0 ? 1 : element_count]);
    in_stream.read(reinterpret_cast<char*>(vectors.get()), to_stream_size(payload_bytes));
    if (not in_stream.good()) {
        return tl::unexpected(
            Error(ErrorType::READ_ERROR,
                  fmt::format("Failed to read dense dataset payload from file: {}", path)));
    }

    // The buffer stays under RAII until the dataset owns it; Owner() only sets a flag.
    auto dataset = Dataset::Make();
    // A new dataset owns its buffers by default; keep ownership off until every setter succeeds.
    dataset->Owner(false);
    dataset->NumElements(rows)->Dim(dim)->Float32Vectors(vectors.get());
    dataset->Owner(true);
    vectors.release();
    return dataset;
}

tl::expected<DatasetPtr, Error>
LoadSparseCsrDataset(const std::string& path) {
    std::fstream in_stream(path, std::ios::binary | std::ios::in);
    if (not in_stream.is_open()) {
        return tl::unexpected(Error(ErrorType::MISSING_FILE,
                                    fmt::format("Failed to open sparse dataset file: {}", path)));
    }

    int64_t rows = 0;
    int64_t cols = 0;
    int64_t nnz = 0;
    in_stream.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    in_stream.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    in_stream.read(reinterpret_cast<char*>(&nnz), sizeof(nnz));
    if (rows < 0 || cols < 0 || nnz < 0) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  fmt::format("Invalid sparse dataset header in file: {}", path)));
    }

    // Reject headers the file cannot possibly back before allocating the CSR arrays.
    uint64_t row_count = 0;
    uint64_t indptr_bytes = 0;
    uint64_t indices_bytes = 0;
    uint64_t values_bytes = 0;
    uint64_t required_bytes = 0;
    uint64_t file_size = 0;
    const auto header_bytes = static_cast<uint64_t>(3 * sizeof(int64_t));
    const bool sizes_known =
        checked_add(static_cast<uint64_t>(rows), 1, &row_count) and
        checked_mul(row_count, sizeof(int64_t), &indptr_bytes) and
        checked_mul(static_cast<uint64_t>(nnz), sizeof(int32_t), &indices_bytes) and
        checked_mul(static_cast<uint64_t>(nnz), sizeof(float), &values_bytes) and
        checked_add(header_bytes, indptr_bytes, &required_bytes) and
        checked_add(required_bytes, indices_bytes, &required_bytes) and
        checked_add(required_bytes, values_bytes, &required_bytes);
    if (not sizes_known or (get_file_size(in_stream, &file_size) and file_size < required_bytes)) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  fmt::format("Failed to read sparse dataset CSR arrays from file: {}", path)));
    }

    std::vector<int64_t> indptr(static_cast<size_t>(row_count));
    std::vector<int32_t> indices(static_cast<size_t>(nnz));
    std::vector<float> values(static_cast<size_t>(nnz));

    in_stream.read(reinterpret_cast<char*>(indptr.data()), to_stream_size(indptr_bytes));
    in_stream.read(reinterpret_cast<char*>(indices.data()), to_stream_size(indices_bytes));
    in_stream.read(reinterpret_cast<char*>(values.data()), to_stream_size(values_bytes));
    if (not in_stream.good()) {
        return tl::unexpected(
            Error(ErrorType::READ_ERROR,
                  fmt::format("Failed to read sparse dataset CSR arrays from file: {}", path)));
    }

    if (indptr[0] != 0 || indptr[static_cast<size_t>(rows)] != nnz) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  fmt::format("Invalid sparse dataset indptr bounds in file: {}", path)));
    }
    for (int64_t row = 0; row < rows; ++row) {
        if (indptr[static_cast<size_t>(row)] > indptr[static_cast<size_t>(row + 1)] ||
            indptr[static_cast<size_t>(row)] < 0 || indptr[static_cast<size_t>(row + 1)] > nnz) {
            return tl::unexpected(
                Error(ErrorType::INVALID_ARGUMENT,
                      fmt::format("Invalid sparse dataset indptr monotonicity in file: {}", path)));
        }
    }
    for (int64_t offset = 0; offset < nnz; ++offset) {
        if (indices[static_cast<size_t>(offset)] < 0 ||
            indices[static_cast<size_t>(offset)] >= cols) {
            return tl::unexpected(
                Error(ErrorType::INVALID_ARGUMENT,
                      fmt::format("Invalid sparse dataset column index in file: {}", path)));
        }
    }

    auto dataset = Dataset::Make();
    // A new dataset owns its buffers by default; keep ownership off until every setter succeeds.
    dataset->Owner(false);
    dataset->NumElements(rows)->Dim(cols);
    auto* sparse_vectors = new SparseVector[static_cast<size_t>(rows)];
    try {
        for (int64_t row = 0; row < rows; ++row) {
            auto begin = indptr[static_cast<size_t>(row)];
            auto end = indptr[static_cast<size_t>(row + 1)];
            auto len = end - begin;
            sparse_vectors[row].len_ = static_cast<uint32_t>(len);
            sparse_vectors[row].ids_ = new uint32_t[static_cast<size_t>(len)];
            sparse_vectors[row].vals_ = new float[static_cast<size_t>(len)];
            for (int64_t offset = 0; offset < len; ++offset) {
                auto value_offset = static_cast<size_t>(begin + offset);
                sparse_vectors[row].ids_[offset] = static_cast<uint32_t>(indices[value_offset]);
                sparse_vectors[row].vals_[offset] = values[value_offset];
            }
        }
        dataset->SparseVectors(sparse_vectors);
    } catch (...) {
        // The dataset does not own the rows yet, so release the rows built so far. Unfilled rows
        // still hold the default null pointers.
        for (int64_t row = 0; row < rows; ++row) {
            delete[] sparse_vectors[row].ids_;
            delete[] sparse_vectors[row].vals_;
        }
        delete[] sparse_vectors;
        throw;
    }
    // Owner() only sets a flag, so ownership transfers last and cannot fail half-way.
    dataset->Owner(true);
    return dataset;
}

tl::expected<DatasetPtr, Error>
LoadGroundTruth(const std::string& path) {
    std::fstream in_stream(path, std::ios::binary | std::ios::in);
    if (not in_stream.is_open()) {
        return tl::unexpected(Error(ErrorType::MISSING_FILE,
                                    fmt::format("Failed to open ground truth file: {}", path)));
    }

    uint32_t rows = 0;
    uint32_t dim = 0;
    in_stream.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    in_stream.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if (not in_stream.good()) {
        return tl::unexpected(
            Error(ErrorType::READ_ERROR,
                  fmt::format("Failed to read ground truth header from file: {}", path)));
    }
    // Reject headers the file cannot possibly back before allocating the payload.
    uint64_t element_count = 0;
    uint64_t payload_bytes = 0;
    uint64_t required_bytes = 0;
    uint64_t file_size = 0;
    if (not checked_mul(rows, dim, &element_count) or
        not checked_mul(element_count, sizeof(int32_t) + sizeof(float), &payload_bytes) or
        not checked_add(sizeof(uint32_t) * 2, payload_bytes, &required_bytes) or
        (get_file_size(in_stream, &file_size) and file_size < required_bytes)) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  fmt::format("Failed to read ground truth payload from file: {}", path)));
    }
    std::vector<int32_t> ids32(static_cast<size_t>(element_count));
    std::vector<float> distance_buffer(static_cast<size_t>(element_count));
    in_stream.read(reinterpret_cast<char*>(ids32.data()),
                   to_stream_size(static_cast<uint64_t>(sizeof(int32_t)) * element_count));
    in_stream.read(reinterpret_cast<char*>(distance_buffer.data()),
                   to_stream_size(static_cast<uint64_t>(sizeof(float)) * element_count));
    if (not in_stream.good()) {
        return tl::unexpected(
            Error(ErrorType::READ_ERROR,
                  fmt::format("Failed to read ground truth payload from file: {}", path)));
    }

    std::unique_ptr<int64_t[]> ids64(new int64_t[element_count == 0 ? 1 : element_count]);
    std::unique_ptr<float[]> distances(new float[element_count == 0 ? 1 : element_count]);
    for (uint64_t i = 0; i < element_count; ++i) {
        ids64[i] = ids32[i];
        distances[i] = distance_buffer[i];
    }

    // The buffers stay under RAII until the dataset owns them; Owner() only sets a flag.
    auto dataset = Dataset::Make();
    // A new dataset owns its buffers by default; keep ownership off until every setter succeeds.
    dataset->Owner(false);
    dataset->NumElements(rows)->Dim(dim)->Ids(ids64.get())->Distances(distances.get());
    dataset->Owner(true);
    ids64.release();
    distances.release();
    return dataset;
}

tl::expected<void, Error>
SaveGroundTruth(const std::string& path, const DatasetPtr& groundtruth) {
    if (path.empty()) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT, "Ground truth output path is empty"));
    }
    if (groundtruth == nullptr) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  fmt::format("Invalid ground truth dataset for file: {}", path)));
    }
    std::fstream out_stream(path, std::ios::binary | std::ios::out | std::ios::trunc);
    if (not out_stream.is_open()) {
        return tl::unexpected(Error(ErrorType::MISSING_FILE,
                                    fmt::format("Failed to write ground truth file: {}", path)));
    }
    if (groundtruth->GetNumElements() < 0 || groundtruth->GetDim() < 0 ||
        groundtruth->GetNumElements() > std::numeric_limits<uint32_t>::max() ||
        groundtruth->GetDim() > std::numeric_limits<uint32_t>::max()) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  fmt::format("Ground truth shape exceeds file format limits for file: {}", path)));
    }
    auto rows = static_cast<uint32_t>(groundtruth->GetNumElements());
    auto dim = static_cast<uint32_t>(groundtruth->GetDim());
    auto total = static_cast<size_t>(rows) * dim;
    if (groundtruth->GetIds() == nullptr || groundtruth->GetDistances() == nullptr) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  fmt::format("Invalid ground truth dataset for file: {}", path)));
    }
    std::vector<int32_t> ids(total);
    for (size_t i = 0; i < total; ++i) {
        if (groundtruth->GetIds()[i] < std::numeric_limits<int32_t>::min() ||
            groundtruth->GetIds()[i] > std::numeric_limits<int32_t>::max()) {
            return tl::unexpected(
                Error(ErrorType::INVALID_ARGUMENT,
                      fmt::format("Ground truth id exceeds int32 range for file: {}", path)));
        }
        ids[i] = static_cast<int32_t>(groundtruth->GetIds()[i]);
    }
    out_stream.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out_stream.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    out_stream.write(reinterpret_cast<const char*>(ids.data()),
                     to_stream_size(sizeof(int32_t) * total));
    out_stream.write(reinterpret_cast<const char*>(groundtruth->GetDistances()),
                     to_stream_size(sizeof(float) * total));
    if (not out_stream.good()) {
        return tl::unexpected(Error(ErrorType::INTERNAL_ERROR,
                                    fmt::format("Failed to write ground truth file: {}", path)));
    }
    return {};
}

}  // namespace vsag
