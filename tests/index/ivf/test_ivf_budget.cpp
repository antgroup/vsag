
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

#include "index/ivf/ivf_test_fixture.h"

TEST_CASE("IVF budget includes partition and independent PQ training iterations",
          "[ft][ivf][test_budget][pr]") {
    using fixtures::IVFBudgetTrainingIterations;
    REQUIRE(IVFBudgetTrainingIterations("IVF Build", "kmeans", "fp32") == 25);
    REQUIRE(IVFBudgetTrainingIterations("IVF Build", "random", "fp32") == 1);
    for (const auto* quantizer : {"pq,fp32", "pqfs,fp16"}) {
        REQUIRE(IVFBudgetTrainingIterations("IVF Build", "kmeans", quantizer) == 50);
        REQUIRE(IVFBudgetTrainingIterations("IVF Build", "random", quantizer) == 26);
        REQUIRE(IVFBudgetTrainingIterations("IVF GNO-IMI Build", "random", quantizer) == 55);
    }
    REQUIRE(IVFBudgetTrainingIterations("IVF GNO-IMI Build", "random", "fp32") == 30);
}
