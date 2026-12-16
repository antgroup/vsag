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

#include <algorithm>

#include "graph_interface.h"
#include "hash_types.h"

namespace vsag {

// Resolves duplicate-group representatives (minimum member ID, same as GetGroupId) with a
// cache so each duplicate ring is walked once. Not thread-safe; the graph's duplicate groups
// must not change while the resolver is in use.
class DuplicateGroupResolver {
public:
    DuplicateGroupResolver(const GraphInterface* graph, Allocator* allocator)
        : graph_(graph), groups_(allocator) {
    }

    [[nodiscard]] InnerIdType
    Resolve(InnerIdType id) {
        auto iter = groups_.find(id);
        if (iter != groups_.end()) {
            return iter->second;
        }
        auto duplicates = graph_->GetDuplicateIds(id);
        if (duplicates.empty()) {
            // Singletons are not cached to keep the resolver's memory small.
            return id;
        }
        InnerIdType group_id = id;
        for (const auto& duplicate_id : duplicates) {
            group_id = std::min(group_id, duplicate_id);
        }
        groups_.reserve(groups_.size() + duplicates.size() + 1);
        groups_.insert_or_assign(id, group_id);
        for (const auto& duplicate_id : duplicates) {
            groups_.insert_or_assign(duplicate_id, group_id);
        }
        return group_id;
    }

private:
    const GraphInterface* graph_;
    UnorderedMap<InnerIdType, InnerIdType> groups_;
};

}  // namespace vsag
