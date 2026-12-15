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

#include "mci_packed_filter_simd.h"

#include <cstdint>
#include <vector>

#include "simd_status.h"
#include "unittest.h"

using namespace vsag;

namespace {

constexpr uint64_t WORD_BITS = 32;

std::vector<uint32_t>
MakePackedWords(uint64_t total) {
    std::vector<uint32_t> words((total + WORD_BITS - 1) / WORD_BITS, 0);
    for (uint64_t id = 0; id < total; id += 3) {
        words[id / WORD_BITS] |= uint32_t{1} << (id % WORD_BITS);
    }
    return words;
}

std::vector<InnerIdType>
MakeMembers(uint64_t count) {
    std::vector<InnerIdType> members(count);
    for (uint64_t i = 0; i < count; ++i) {
        members[i] = static_cast<InnerIdType>((i * 17) % 401);
    }
    return members;
}

// Straightforward single-id-at-a-time implementation of the same contract.
std::vector<InnerIdType>
ScalarSelection(const std::vector<uint32_t>& words,
                const InnerIdType* members,
                uint64_t begin,
                uint64_t end,
                uint64_t total) {
    std::vector<InnerIdType> selected;
    for (uint64_t i = begin; i < end; ++i) {
        const auto id = static_cast<uint64_t>(members[i]);
        if (id < total and ((words[id / WORD_BITS] >> (id % WORD_BITS)) & 1U) != 0) {
            selected.push_back(members[i]);
        }
    }
    return selected;
}

struct KernelRun {
    std::vector<InnerIdType> selected;
    uint64_t offset{0};
};

KernelRun
RunKernel(MCIPackedFilterFunc kernel,
          const std::vector<uint32_t>& words,
          const std::vector<InnerIdType>& members,
          uint64_t total) {
    std::vector<InnerIdType> selected(members.size() + 1, 0);
    uint64_t selected_count = 0;
    const uint64_t offset = kernel(
        words.data(), selected.data(), members.data(), members.size(), total, selected_count);
    selected.resize(selected_count);
    return {selected, offset};
}

// The runner mirrors GetFilterPackedKernel(): the highest compiled and supported tier wins.
uint64_t
ExpectedDispatchChunk() {
    if (SimdStatus::SupportAVX512()) {
        return 16;
    }
    if (SimdStatus::SupportAVX2()) {
        return 8;
    }
    return 0;
}

}  // namespace

TEST_CASE("MCI packed filter kernels agree with the scalar fallback", "[ut][simd]") {
    constexpr uint64_t total = 333;
    const auto words = MakePackedWords(total);
    const auto members = MakeMembers(40);

    const auto reference = ScalarSelection(words, members.data(), 0, members.size(), total);
    REQUIRE_FALSE(reference.empty());
    REQUIRE(reference.size() < members.size());

    auto check_kernel = [&](MCIPackedFilterFunc kernel, uint64_t chunk) {
        const auto run = RunKernel(kernel, words, members, total);
        const uint64_t expected_offset = chunk == 0 ? 0 : members.size() - members.size() % chunk;
        CAPTURE(chunk, expected_offset, run.offset);
        REQUIRE(run.offset == expected_offset);
        REQUIRE(run.selected == ScalarSelection(words, members.data(), 0, run.offset, total));

        // The caller finishes [offset, count) itself; the joined result must be exact.
        auto completed = run.selected;
        const auto tail = ScalarSelection(words, members.data(), run.offset, members.size(), total);
        completed.insert(completed.end(), tail.begin(), tail.end());
        REQUIRE(completed == reference);
    };

    check_kernel(generic::filter_packed, 0);
#if defined(ENABLE_AVX2)
    if (SimdStatus::SupportAVX2()) {
        check_kernel(avx2::filter_packed, 8);
    }
#endif
#if defined(ENABLE_AVX512)
    if (SimdStatus::SupportAVX512()) {
        check_kernel(avx512::filter_packed, 16);
    }
#endif

    // Dispatch must resolve to the same contract on every supported CPU tier.
    REQUIRE(FilterPackedKernel != nullptr);
    check_kernel(FilterPackedKernel, ExpectedDispatchChunk());
}

TEST_CASE("MCI packed filter kernels leave partial chunks to the scalar fallback", "[ut][simd]") {
    constexpr uint64_t total = 96;
    const auto words = MakePackedWords(total);
    const auto full = MakeMembers(40);

    // 0/5/7/8/16/22/31/32/40 split on the AVX2 (8) and AVX512 (16) chunk boundaries.
    for (const uint64_t count : {0UL, 5UL, 7UL, 8UL, 16UL, 22UL, 31UL, 32UL, 40UL}) {
        CAPTURE(count);
        const std::vector<InnerIdType> members(full.begin(), full.begin() + count);
        const auto run = RunKernel(FilterPackedKernel, words, members, total);
        auto completed = run.selected;
        const auto tail = ScalarSelection(words, members.data(), run.offset, count, total);
        completed.insert(completed.end(), tail.begin(), tail.end());
        REQUIRE(run.offset <= count);
        REQUIRE(completed == ScalarSelection(words, members.data(), 0, count, total));
    }
}

TEST_CASE("MCI packed filter kernels clamp members to the packed range", "[ut][simd]") {
    for (const uint64_t total : {0UL, 1UL, 31UL, 32UL, 33UL}) {
        CAPTURE(total);
        const auto words = MakePackedWords(total);
        const std::vector<InnerIdType> members = {0, 1, 2, 31, 32, 33, 64, 96, 99, 100, 0, 3};
        const auto reference = ScalarSelection(words, members.data(), 0, members.size(), total);

        const auto run = RunKernel(FilterPackedKernel, words, members, total);
        auto completed = run.selected;
        const auto tail = ScalarSelection(words, members.data(), run.offset, members.size(), total);
        completed.insert(completed.end(), tail.begin(), tail.end());
        REQUIRE(completed == reference);
        for (const auto id : completed) {
            REQUIRE(id < total);
        }
    }
}
