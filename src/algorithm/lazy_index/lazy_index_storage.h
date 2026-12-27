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

#include <limits>
#include <vector>

#include "algorithm/bruteforce/bruteforce.h"

namespace vsag {

// The caller holds the phase lock exclusively for the entire export.
class LazyIndexStorage {
public:
    static DatasetPtr
    ExportBuildDataset(const BruteForce& flat) {
        auto id_dataset = flat.ExportIDs();
        if (id_dataset == nullptr) {
            return nullptr;
        }
        const auto total = id_dataset->GetNumElements();
        const auto* ids = id_dataset->GetIds();
        if (ids == nullptr) {
            return nullptr;
        }
        std::vector<int64_t> valid_ids;
        valid_ids.reserve(static_cast<uint64_t>(total));
        for (int64_t i = 0; i < total; ++i) {
            if (flat.CheckIdExist(ids[i])) {
                valid_ids.emplace_back(ids[i]);
            }
        }
        if (valid_ids.empty()) {
            return nullptr;
        }

        CHECK_ARGUMENT(
            valid_ids.size() <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
            "lazy_hgraph transition id count is too large");
        const auto valid_count = static_cast<int64_t>(valid_ids.size());

        auto build_data = flat.GetNativeDataByIds(valid_ids.data(), valid_count);
        if (build_data == nullptr) {
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "failed to get lazy_hgraph vectors");
        }

        return build_data;
    }
};

}  // namespace vsag
