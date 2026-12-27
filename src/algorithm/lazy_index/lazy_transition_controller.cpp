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

#include "lazy_transition_controller.h"

#include "algorithm/lazy_index/lazy_index_storage.h"
#include "impl/graph_build_helper.h"

namespace vsag {

void
LazyTransitionController::Promote() {
    std::unique_lock lock(mutex_);
    PromoteLocked();
}

void
LazyTransitionController::PromoteLocked() {
    if (GetPhase() != Phase::FLAT) {
        return;
    }
    auto data = LazyIndexStorage::ExportBuildDataset(*flat_);
    if (data == nullptr) {
        return;
    }
    Publish(GraphBuildHelper::BuildIndexCandidate(
        factory_, data, "lazy_hgraph transition failed to build all ids"));
}

}  // namespace vsag
