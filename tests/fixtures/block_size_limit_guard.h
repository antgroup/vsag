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

#include <cstdint>

#include "vsag/options.h"

namespace fixtures {

// Restore the process-wide option when this scope exits, including on assertion failure.
class BlockSizeLimitGuard {
public:
    explicit BlockSizeLimitGuard(uint64_t limit)
        : original_(vsag::Options::Instance().block_size_limit()) {
        vsag::Options::Instance().set_block_size_limit(limit);
    }

    BlockSizeLimitGuard(const BlockSizeLimitGuard&) = delete;
    BlockSizeLimitGuard&
    operator=(const BlockSizeLimitGuard&) = delete;
    BlockSizeLimitGuard(BlockSizeLimitGuard&&) = delete;
    BlockSizeLimitGuard&
    operator=(BlockSizeLimitGuard&&) = delete;

    ~BlockSizeLimitGuard() {
        vsag::Options::Instance().set_block_size_limit(original_);
    }

private:
    const uint64_t original_;
};

}  // namespace fixtures
