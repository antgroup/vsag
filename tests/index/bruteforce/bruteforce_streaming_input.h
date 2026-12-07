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

#include "bruteforce_test_fixture.h"

namespace {

struct BruteForceStreamingInput {
    static constexpr int64_t dim = 16;
    static constexpr int64_t base_count = 100;
    static constexpr auto metric = "l2";

    explicit BruteForceStreamingInput(bool with_attributes)
        : build_params(fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString(
              metric, dim, "fp32", with_attributes)) {
    }

    vsag::IndexPtr
    Create() const {
        return fixtures::TestIndex::TestFactory(
            fixtures::BruteForceTestIndex::name, build_params, true);
    }

    fixtures::TestDatasetPtr
    MakeDataset() const {
        return fixtures::BruteForceTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    }

    const std::string build_params;
};

}  // namespace
