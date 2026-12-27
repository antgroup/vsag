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

#include "mci_packed_filter.h"

#include <cstdint>
#include <limits>
#include <vector>

#include "unittest.h"

TEST_CASE("MCIPackedFilter Build and IsValid from IDs and dense bitmap", "[ut][MCIPackedFilter]") {
    vsag::MCIPackedFilter filter;
    REQUIRE_FALSE(filter.IsValid(0));
    REQUIRE_FALSE(filter.IsValid(std::numeric_limits<vsag::InnerIdType>::max()));

    SECTION("Build from unsorted, duplicate, and out-of-range IDs") {
        constexpr uint64_t total = 96;
        const std::vector<vsag::InnerIdType> ids{
            95,
            0,
            31,
            32,
            33,
            63,
            64,
            32,
            0,
            total,
            total + 17,
            std::numeric_limits<vsag::InnerIdType>::max(),
        };
        filter.Build(total, nullptr, ids.data(), ids.size());

        std::vector<bool> expected(total, false);
        for (auto id : ids) {
            if (id < total) {
                expected[id] = true;
            }
        }
        for (vsag::InnerIdType id = 0; id < total; ++id) {
            REQUIRE(filter.IsValid(id) == expected[id]);
        }
        REQUIRE_FALSE(filter.IsValid(total));
        REQUIRE_FALSE(filter.IsValid(total + 1));
        REQUIRE_FALSE(filter.IsValid(std::numeric_limits<vsag::InnerIdType>::max()));

        // Rebuilding with empty ID slice clears all previously set bits.
        const vsag::InnerIdType dummy = 0;
        filter.Build(total, nullptr, &dummy, 0);
        for (vsag::InnerIdType id = 0; id < total; ++id) {
            REQUIRE_FALSE(filter.IsValid(id));
        }
    }

    SECTION("Build from dense bitmap handles non-zero values and resizing") {
        constexpr uint64_t total = 67;
        std::vector<uint8_t> bitmap(total, 0);
        bitmap[0] = 1;
        bitmap[31] = 7;
        bitmap[32] = 255;
        bitmap[63] = 2;
        bitmap[66] = 128;

        filter.Build(total, bitmap.data(), nullptr, 0);
        for (vsag::InnerIdType id = 0; id < total; ++id) {
            REQUIRE(filter.IsValid(id) == (bitmap[id] != 0));
        }
        REQUIRE_FALSE(filter.IsValid(total));
        REQUIRE_FALSE(filter.IsValid(95));
        REQUIRE_FALSE(filter.IsValid(std::numeric_limits<vsag::InnerIdType>::max()));

        // Rebuilding with total == 0 invalidates every ID.
        filter.Build(0, bitmap.data(), nullptr, 0);
        REQUIRE_FALSE(filter.IsValid(0));
    }
}

TEST_CASE("MCIPackedFilter Filter matches scalar and SIMD across widths and bounds",
          "[ut][MCIPackedFilter]") {
    vsag::MCIPackedFilter filter;

    SECTION("empty member slice returns empty range") {
        const std::vector<uint8_t> bitmap{1, 0, 1, 1};
        filter.Build(bitmap.size(), bitmap.data(), nullptr, 0);

        const auto simd_empty = filter.Filter(nullptr, 0, bitmap.size(), true);
        REQUIRE(simd_empty.count == 0);
        REQUIRE(simd_empty.begin() == simd_empty.end());

        const auto scalar_empty = filter.Filter(nullptr, 0, bitmap.size(), false);
        REQUIRE(scalar_empty.count == 0);
        REQUIRE(scalar_empty.begin() == scalar_empty.end());
    }

    SECTION("scalar tail, AVX2, AVX-512 parity, out-of-range IDs, and total clamping") {
        constexpr uint64_t total = 100;
        std::vector<uint8_t> bitmap(total, 0);
        std::vector<vsag::InnerIdType> valid_ids;
        for (vsag::InnerIdType id = 0; id < total; ++id) {
            if (id % 3 == 0 or id % 5 == 0) {
                bitmap[id] = static_cast<uint8_t>((id % 7) + 1);
                valid_ids.push_back(id);
            }
        }
        // Include out-of-range values when building from IDs as well.
        valid_ids.push_back(total);
        valid_ids.push_back(std::numeric_limits<vsag::InnerIdType>::max());

        const bool from_ids = GENERATE(false, true);
        const uint64_t count = GENERATE(0, 1, 7, 8, 13, 16, 17, 32, 37, 64, 73);
        CAPTURE(from_ids, count);

        if (from_ids) {
            filter.Build(total, nullptr, valid_ids.data(), valid_ids.size());
        } else {
            filter.Build(total, bitmap.data(), nullptr, 0);
        }

        // Mix valid, invalid, duplicate, boundary, and high-bit unsigned IDs.
        std::vector<vsag::InnerIdType> members(count);
        for (uint64_t i = 0; i < count; ++i) {
            if (i % 11 == 0) {
                members[i] = static_cast<vsag::InnerIdType>(total);
            } else if (i % 11 == 1) {
                members[i] = 0x80000000U;
            } else if (i % 11 == 2) {
                members[i] = std::numeric_limits<vsag::InnerIdType>::max();
            } else {
                members[i] = static_cast<vsag::InnerIdType>((i * 29 + 3) % (total + 10));
            }
        }

        auto compute_expected = [&](uint64_t effective_total) {
            std::vector<vsag::InnerIdType> expected;
            for (auto id : members) {
                if (id < effective_total and id < total and bitmap[id] != 0) {
                    expected.push_back(id);
                }
            }
            return expected;
        };

        const auto expected_full = compute_expected(total);
        const auto scalar_res = filter.Filter(members.data(), count, total, false);
        const auto simd_res = filter.Filter(members.data(), count, total, true);
        REQUIRE(std::vector<vsag::InnerIdType>(scalar_res.begin(), scalar_res.end()) ==
                expected_full);
        REQUIRE(std::vector<vsag::InnerIdType>(simd_res.begin(), simd_res.end()) == expected_full);
        REQUIRE(simd_res.count == expected_full.size());

        // Passing total > total_ must clamp to total_.
        const auto clamped_res = filter.Filter(members.data(), count, total + 50, true);
        REQUIRE(std::vector<vsag::InnerIdType>(clamped_res.begin(), clamped_res.end()) ==
                expected_full);

        // Passing total < total_ must exclude valid IDs at or above the tighter limit.
        constexpr uint64_t tighter_total = 40;
        const auto expected_tighter = compute_expected(tighter_total);
        const auto tighter_simd = filter.Filter(members.data(), count, tighter_total, true);
        const auto tighter_scalar = filter.Filter(members.data(), count, tighter_total, false);
        REQUIRE(std::vector<vsag::InnerIdType>(tighter_simd.begin(), tighter_simd.end()) ==
                expected_tighter);
        REQUIRE(std::vector<vsag::InnerIdType>(tighter_scalar.begin(), tighter_scalar.end()) ==
                expected_tighter);
    }

    SECTION("all-valid and all-invalid member slices across buffer reuse") {
        constexpr uint64_t total = 64;
        std::vector<uint8_t> all_valid(total, 1);
        filter.Build(total, all_valid.data(), nullptr, 0);

        std::vector<vsag::InnerIdType> members(37);
        for (uint64_t i = 0; i < members.size(); ++i) {
            members[i] = static_cast<vsag::InnerIdType>(i);
        }
        const auto full = filter.Filter(members.data(), members.size(), total, true);
        REQUIRE(std::vector<vsag::InnerIdType>(full.begin(), full.end()) == members);

        // Reuse internal buffer with a smaller slice (7 elements) and all-zero bitmap.
        std::vector<uint8_t> all_invalid(total, 0);
        filter.Build(total, all_invalid.data(), nullptr, 0);
        const auto none = filter.Filter(members.data(), 7, total, true);
        REQUIRE(none.count == 0);
        REQUIRE(none.begin() == none.end());
    }
}
