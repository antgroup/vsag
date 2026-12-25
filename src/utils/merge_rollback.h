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

#include "impl/logger/logger.h"

namespace vsag {

// Each cleanup is independent: neither a secondary I/O failure nor a throwing
// user logger may replace the original merge exception or skip later actions.
template <typename Action>
void
TryMergeRollback(const char* store, Action&& action) noexcept {
    try {
        action();
    } catch (...) {
        try {
            logger::error("Merge rollback failed for {}; rebuild the affected index", store);
        } catch (...) {
            // Preserve the primary exception even when logging fails.
        }
    }
}

}  // namespace vsag
