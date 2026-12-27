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

#include <string>

#include "vsag/dataset.h"
#include "vsag/errors.h"

namespace vsag {

/// Dense float32 dataset in the VSAG layout: uint32 rows, uint32 dim, rows*dim float32.
tl::expected<DatasetPtr, Error>
LoadDenseFloat32Dataset(const std::string& path);

/// Sparse dataset in the VSAG CSR layout: int64 rows, int64 cols, int64 nnz,
/// int64 index_pointers[rows+1], int32 indices[nnz], float32 values[nnz].
tl::expected<DatasetPtr, Error>
LoadSparseCsrDataset(const std::string& path);

/// Ground truth in the VSAG layout: uint32 rows, uint32 dim, int32 ids[rows*dim],
/// float32 distances[rows*dim]. The returned dataset carries Ids() and Distances().
tl::expected<DatasetPtr, Error>
LoadGroundTruth(const std::string& path);

/// Writes a dataset produced by LoadGroundTruth() (or an equivalent one with
/// GetIds()/GetDistances()) back in the same layout.
tl::expected<void, Error>
SaveGroundTruth(const std::string& path, const DatasetPtr& groundtruth);

}  // namespace vsag
