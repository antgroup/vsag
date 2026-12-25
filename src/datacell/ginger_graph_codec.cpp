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

// Portable adaptation of Google Ginger's graph/varint.h and
// graph/compression/adaptive_gap_codec.cc (google/ginger a340425,
// Copyright 2026 Google LLC, Apache-2.0). The wire layout and book order
// match CompressedGraphConfig. Decoding requires no SIMD overread padding.

#include "ginger_graph_codec.h"

#include <algorithm>
#include <cstring>
#include <limits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VSAG_GINGER_AVX2 1
#endif

#include "common.h"

namespace vsag::ginger_graph {
namespace {

// Two-bit selectors choose one width per gap from the row's width book.
constexpr uint8_t WIDTHS[16][4] = {{8, 16, 24, 32},
                                   {12, 16, 20, 28},
                                   {8, 12, 20, 28},
                                   {4, 12, 20, 28},
                                   {8, 16, 20, 28},
                                   {8, 12, 16, 28},
                                   {16, 20, 24, 28},
                                   {10, 14, 18, 26},
                                   {6, 14, 22, 26},
                                   {6, 10, 18, 26},
                                   {14, 18, 22, 26},
                                   {6, 14, 18, 26},
                                   {2, 4, 8, 24},
                                   {8, 12, 16, 24},
                                   {12, 16, 20, 24},
                                   {6, 10, 14, 22}};
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
// Ginger groups contain up to four gaps. Each gap fits in a 32-bit word
// starting at its first occupied byte, even for non-byte-aligned books.
struct Group {
    uint8_t offset[4];
    uint8_t left[4];
    uint8_t right[4];
    uint8_t bytes;
};

struct GroupTable {
    Group plans[16][256]{};
    bool valid{true};
    constexpr GroupTable() {
        for (uint32_t book = 0; book < 16; ++book) {
            for (uint32_t control = 0; control < 256; ++control) {
                auto& plan = plans[book][control];
                uint32_t bits = 0;
                for (uint32_t j = 0; j < 4; ++j) {
                    const auto width = WIDTHS[book][(control >> (2 * j)) & 3];
                    if (width + bits % 8 > 32) {
                        valid = false;
                    }
                    plan.offset[j] = bits / 8;
                    plan.left[j] = 32 - width - bits % 8;
                    plan.right[j] = 32 - width;
                    bits += width;
                }
                plan.bytes = (bits + 7) / 8;
            }
        }
    }
};
constexpr GroupTable GROUP_TABLE{};
static_assert(GROUP_TABLE.valid);
#endif

#if defined(VSAG_GINGER_AVX2)
// AVX2 vpshufb aligns each gap to one of four 32-bit lanes. Packed books
// use at most 28 bits, leaving the high three mask bits for the right shift.
struct alignas(16) ShufflePlan {
    uint8_t shuffle[16];
    uint32_t meta[4];
};

struct ShuffleTable {
    ShufflePlan plans[16][256]{};
    uint8_t bits[16][256]{};
    constexpr ShuffleTable() {
        for (uint32_t book = 0; book < 16; ++book) {
            for (uint32_t control = 0; control < 256; ++control) {
                auto& plan = plans[book][control];
                uint32_t start = 0;
                for (uint32_t lane = 0; lane < 4; ++lane) {
                    const auto width = WIDTHS[book][(control >> (2 * lane)) & 3];
                    const auto shift = start % 8;
                    plan.meta[lane] =
                        static_cast<uint32_t>((uint64_t{1} << width) - 1) | (shift << 29);
                    for (uint32_t j = 0; j < 4; ++j) {
                        plan.shuffle[4 * lane + j] = j * 8 < width + shift ? start / 8 + j : 0x80;
                    }
                    start += width;
                }
                bits[book][control] = start;
            }
        }
    }
};
constexpr ShuffleTable SHUFFLES{};

__attribute__((target("avx2"))) inline __m128i
unpack_group(const ShufflePlan& plan, const uint8_t* data, const uint8_t* last, uint32_t book) {
    // Clamp the final load to the row and shift its byte indices instead of
    // reading into the next row. Unused shuffle positions keep the high bit set.
    const auto* src = std::min(last, data);
    const auto shift = _mm_set1_epi8(static_cast<char>(data - src));
    const auto shuffle = _mm_load_si128(reinterpret_cast<const __m128i*>(plan.shuffle));
    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    auto gaps = _mm_shuffle_epi8(bytes, _mm_add_epi8(shuffle, shift));
    if (book != 0) {
        const auto meta = _mm_load_si128(reinterpret_cast<const __m128i*>(plan.meta));
        gaps = _mm_and_si128(_mm_srlv_epi32(gaps, _mm_srli_epi32(meta, 29)), meta);
    }
    gaps = _mm_add_epi32(gaps, _mm_slli_si128(gaps, 4));
    return _mm_add_epi32(gaps, _mm_slli_si128(gaps, 8));
}

__attribute__((target("avx2"))) bool
decode_groups_avx2(const uint8_t* data,
                   uint64_t size,
                   const uint8_t* controls,
                   uint32_t book,
                   uint32_t previous,
                   InnerIdType* output,
                   uint32_t count) {
    if (size > static_cast<uint64_t>(count) * 4) {
        return false;
    }
    alignas(16) uint8_t scratch[16];
    const uint8_t* last;
    if (size < 16) {
        std::memset(scratch, 0, sizeof(scratch));
        std::memcpy(scratch, data, size);
        data = last = scratch;
    } else {
        last = data + (size - 16);
    }

    const auto& plans = SHUFFLES.plans[book];
    const auto& bits = SHUFFLES.bits[book];
    auto carry = _mm_set1_epi32(static_cast<int>(previous));
    // All full groups are at most 16 bytes. Keep load clamping and the
    // per-group size check out of this loop while a whole vector is readable.
    for (; count >= 4 and size >= 16; count -= 4, output += 4) {
        const auto control = *controls++;
        const auto length = (bits[control] + 7U) / 8;
        const auto ids = _mm_add_epi32(carry, unpack_group(plans[control], data, data, book));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output), ids);
        carry = _mm_shuffle_epi32(ids, 0xff);
        size -= length;
        data += length;
    }
    for (; count >= 4; output += 4, count -= 4) {
        const auto control = *controls++;
        const auto length = (bits[control] + 7U) / 8;
        if (size < length) {
            return false;
        }
        const auto partial = unpack_group(plans[control], data, last, book);
        const auto ids = _mm_add_epi32(partial, carry);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output), ids);
        carry = _mm_shuffle_epi32(ids, 0xff);
        size -= length;
        data += length;
    }
    if (count == 0) {
        return size == 0;
    }
    const auto control = *controls;
    // Unused selectors are zero. Subtract their implicit minimum widths.
    if ((control >> (2 * count)) != 0 or
        size != (bits[control] - (4 - count) * WIDTHS[book][0] + 7U) / 8) {
        return false;
    }
    const auto partial = unpack_group(plans[control], data, last, book);
    const auto ids = _mm_add_epi32(partial, carry);
    std::memcpy(output, &ids, count * sizeof(InnerIdType));
    return true;
}
#endif

constexpr uint8_t ANCHOR = 0x20;
constexpr uint8_t SPARSE = 0x01;

// Prefix varints put the length in the top bits of the first byte, and
// the least significant value bits in the remainder of that byte.
constexpr uint8_t PREFIX[] = {0, 0, 0x80, 0xc0, 0xe0, 0xff};
constexpr uint8_t LOW_BITS[] = {0, 7, 6, 5, 4, 0};

uint32_t
varint_size(uint32_t value) {
    return 1 + static_cast<uint32_t>(value >= (1U << 7)) +
           static_cast<uint32_t>(value >= (1U << 14)) + static_cast<uint32_t>(value >= (1U << 21)) +
           static_cast<uint32_t>(value >= (1U << 28));
}

void
write_varint(uint32_t value, uint8_t*& dst) {
    const uint32_t count = varint_size(value);
    *dst++ = PREFIX[count] | (value & ((1U << LOW_BITS[count]) - 1));
    value >>= LOW_BITS[count];
    for (uint32_t i = 1; i < count; ++i) {
        *dst++ = static_cast<uint8_t>(value);
        value >>= 8;
    }
}

bool
parse_varint(const uint8_t*& data, uint64_t& size, uint32_t& value) {
    if (size == 0 or data == nullptr) {
        return false;
    }
    const uint8_t first = data[0];
    if (first < 128) {
        value = first;
        ++data;
        --size;
        return true;
    }
    const uint32_t count = 2 + static_cast<uint32_t>(first >= 0xc0) +
                           static_cast<uint32_t>(first >= 0xe0) +
                           static_cast<uint32_t>(first >= 0xf0);
    if (size < count or (count == 5 and first != 0xff)) {
        return false;
    }
    uint32_t result = first & ((1U << LOW_BITS[count]) - 1);
    for (uint32_t i = 1; i < count; ++i) {
        result |= static_cast<uint32_t>(data[i]) << (LOW_BITS[count] + 8 * (i - 1));
    }
    if (varint_size(result) != count) {
        return false;
    }
    data += count;
    size -= count;
    value = result;
    return true;
}

uint32_t
select_width(const uint8_t* widths, uint32_t gap) {
    return static_cast<uint32_t>(gap >= (1U << widths[0])) +
           static_cast<uint32_t>(gap >= (1U << widths[1])) +
           static_cast<uint32_t>(gap >= (1U << widths[2]));
}

uint32_t
id_gap(const InnerIdType* ids, uint64_t i) {
    return ids[i] - (i == 0 ? 0 : ids[i - 1]);
}

struct Plan {
    uint64_t size{std::numeric_limits<uint64_t>::max()};
    uint64_t controls{0};
    uint32_t book{0};
    bool anchor{false};
    bool sparse{false};
};

Plan
choose_plan(const InnerIdType* ids, uint32_t degree) {
    uint32_t largest_delta = 0;
    for (uint32_t i = 1; i < degree; ++i) {
        CHECK_ARGUMENT(ids[i] >= ids[i - 1], "Ginger row IDs must be sorted");
        largest_delta = std::max(largest_delta, id_gap(ids, i));
    }

    // Prefer in-band encoding and earlier books on ties. The optional anchor
    // moves the first absolute ID out of the groups, changing every boundary.
    Plan best;
    for (uint32_t start = 0; start < std::min(2U, degree); ++start) {
        const auto largest = start == 0 ? std::max(ids[0], largest_delta) : largest_delta;
        const uint64_t groups = (degree - start + 3ULL) / 4;
        const auto prefix = 1 + (start == 0 ? 0 : varint_size(ids[0]));
        for (uint32_t book = 0; book < 16; ++book) {
            const auto* widths = WIDTHS[book];
            if (largest >= (uint64_t{1} << widths[3])) {
                continue;
            }
            uint64_t payload = 0;
            uint64_t nonzero = 0;
            for (uint64_t i = start; i < degree; i += 4) {
                uint32_t bits = 0;
                uint32_t control = 0;
                const auto end = std::min<uint64_t>(i + 4, degree);
                for (uint64_t j = i; j < end; ++j) {
                    const auto selector = select_width(widths, id_gap(ids, j));
                    control |= selector;
                    bits += widths[selector];
                }
                payload += (bits + 7) / 8;
                nonzero += static_cast<uint64_t>(control != 0);
            }
            const bool sparse = groups <= 16 and nonzero + 2 < groups;
            const uint64_t controls = sparse ? nonzero + 2 : groups;
            const uint64_t size = prefix + controls + payload;
            if (size < best.size) {
                best = {size, controls, book, start != 0, sparse};
            }
        }
    }
    return best;
}
}  // namespace

void
EncodeRow(const InnerIdType* sorted, uint32_t degree, Vector<uint8_t>& bytes) {
    if (degree == 0) {
        bytes.push_back(0);
        return;
    }
    CHECK_ARGUMENT(sorted != nullptr, "missing Ginger row IDs");
    const auto plan = choose_plan(sorted, degree);
    const auto offset = bytes.size();
    const auto length = varint_size(degree) + plan.size;
    CHECK_ARGUMENT(length <= bytes.max_size() - offset, "Ginger row size overflow");
    bytes.resize(offset + length);
    auto* dst = bytes.data() + offset;
    write_varint(degree, dst);
    *dst++ = static_cast<uint8_t>((plan.book << 1) | (plan.anchor ? ANCHOR : 0) |
                                  (plan.sparse ? SPARSE : 0));
    if (plan.anchor) {
        write_varint(sorted[0], dst);
    }
    auto* controls = dst + (plan.sparse ? 2 : 0);
    auto* payload = dst + plan.controls;
    const auto* widths = WIDTHS[plan.book];
    for (uint64_t begin = plan.anchor ? 1 : 0; begin < degree; begin += 4) {
        uint64_t bits = 0;
        uint32_t pending = 0;
        uint8_t control = 0;
        const auto count = std::min<uint64_t>(4, degree - begin);
        for (uint32_t j = 0; j < count; ++j) {
            const auto gap = id_gap(sorted, begin + j);
            const auto selector = select_width(widths, gap);
            control |= static_cast<uint8_t>(selector << (2 * j));
            bits |= static_cast<uint64_t>(gap) << pending;
            pending += widths[selector];
            while (pending >= 8) {
                *payload++ = static_cast<uint8_t>(bits);
                bits >>= 8;
                pending -= 8;
            }
        }
        if (pending != 0) {
            *payload++ = static_cast<uint8_t>(bits);
        }
        if (not plan.sparse or control != 0) {
            if (plan.sparse) {
                const auto group = begin / 4;
                dst[group / 8] |= static_cast<uint8_t>(1U << (group % 8));
            }
            *controls++ = control;
        }
    }
}

bool
ReadDegree(const uint8_t* data, uint64_t size, uint32_t& degree) {
    return parse_varint(data, size, degree);
}

template <bool validated>
static bool
decode_row_impl(const uint8_t* data,
                uint64_t size,
                InnerIdType* output,
                uint32_t max_degree,
                uint32_t& degree) {
    uint32_t count = 0;
    if (not parse_varint(data, size, count) or count > max_degree) {
        return false;
    }
    if (count == 0) {
        degree = 0;
        return size == 0;
    }
    if (output == nullptr or size == 0) {
        return false;
    }
    const uint8_t tag = *data++;
    --size;
    if ((tag & 0xc0) != 0) {
        return false;
    }
    uint32_t next = 0;
    uint32_t previous = 0;
    if ((tag & ANCHOR) != 0) {
        if (count == 1 or not parse_varint(data, size, previous)) {
            return false;
        }
        output[next++] = previous;
    }
    const uint32_t groups = (count - next - 1) / 4 + 1;
    const auto* controls = data;
    uint8_t expanded[16]{};
    if ((tag & SPARSE) != 0) {
        if (groups > 16 or size < 2) {
            return false;
        }
        uint32_t mask = data[0] | (static_cast<uint32_t>(data[1]) << 8);
        if ((mask >> groups) != 0) {
            return false;
        }
        data += 2;
        size -= 2;
#if defined(__GNUC__) || defined(__clang__)
        // Only visit present controls, even for long sparse rows.
        while (mask != 0) {
            if (size == 0 or *data == 0) {
                return false;
            }
            expanded[__builtin_ctz(mask)] = *data++;
            mask &= mask - 1;
            --size;
        }
#else
        for (uint32_t i = 0; i < groups; ++i) {
            if ((mask & (1U << i)) != 0) {
                if (size == 0 or *data == 0) {
                    return false;
                }
                expanded[i] = *data++;
                --size;
            }
        }
#endif
        controls = expanded;
    } else {
        if (size < groups) {
            return false;
        }
        data += groups;
        size -= groups;
    }
    const auto book = (tag >> 1) & 15;
    const auto* widths = WIDTHS[book];
    uint32_t group = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if constexpr (validated) {
#if defined(VSAG_GINGER_AVX2)
        if (__builtin_cpu_supports("avx2")) {
            if (not decode_groups_avx2(
                    data, size, controls, book, previous, output + next, count - next)) {
                return false;
            }
            degree = count;
            return true;
        }
#endif
        // Full groups need at most 16 readable bytes. Use the bounded scalar
        // decoder for the tail, including the last row of a CSR or buffer.
        const auto& plans = GROUP_TABLE.plans[book];
        for (; size >= 16 and count - next >= 4; ++group) {
            const auto& plan = plans[controls[group]];
            uint32_t gaps[4];
            for (uint32_t j = 0; j < 4; ++j) {
                uint32_t word = 0;
                std::memcpy(&word, data + plan.offset[j], sizeof(word));
                gaps[j] = (word << plan.left[j]) >> plan.right[j];
            }
            for (const auto gap : gaps) {
                previous += gap;
                output[next++] = previous;
            }
            data += plan.bytes;
            size -= plan.bytes;
        }
    }
#endif
    for (; group < groups; ++group) {
        uint8_t control = controls[group];
        uint64_t bits = 0;
        uint32_t available = 0;
        const auto lanes = std::min(4U, count - next);
        for (uint32_t j = 0; j < lanes; ++j) {
            const uint32_t selector = control & 3;
            control >>= 2;
            const uint32_t width = widths[selector];
            while (available < width) {
                if (size == 0) {
                    return false;
                }
                bits |= static_cast<uint64_t>(*data++) << available;
                --size;
                available += 8;
            }
            const auto gap = static_cast<uint32_t>(bits & ((uint64_t{1} << width) - 1));
            bits >>= width;
            available -= width;
            if ((selector > 0 and gap < (1U << widths[selector - 1])) or
                gap > std::numeric_limits<InnerIdType>::max() - previous) {
                return false;
            }
            previous += gap;
            output[next++] = previous;
        }
        // A partial group's unused selectors and high padding bits must both be zero.
        if (control != 0 or bits != 0) {
            return false;
        }
    }
    if (size != 0) {
        return false;
    }
    degree = count;
    return true;
}

bool
DecodeRow(const uint8_t* data,
          uint64_t size,
          InnerIdType* output,
          uint32_t max_degree,
          uint32_t& degree) {
    return decode_row_impl<false>(data, size, output, max_degree, degree);
}

bool
DecodeValidatedRow(const uint8_t* data,
                   uint64_t size,
                   InnerIdType* output,
                   uint32_t max_degree,
                   uint32_t& degree) {
    return decode_row_impl<true>(data, size, output, max_degree, degree);
}

}  // namespace vsag::ginger_graph
