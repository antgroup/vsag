// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <nlohmann/json_fwd.hpp>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "io/async_io/async_io.h"
#include "tiered_plan.h"
#include "utils/float_utils.h"
#include "utils/timer.h"
#include "vsag/dataset.h"

namespace vsag::tiered {

// Once a bucket is sorted its directory owns the term ID. Only the low 44
// bits (weight and row) are needed by the planner and encoder. Use three
// aligned words so reads never cross the end of the last posting.
struct CompactPosting {
    uint16_t lo;
    uint16_t mid;
    uint16_t hi;

    operator uint64_t() const {
        return uint64_t(lo) | (uint64_t(mid) << 16) | (uint64_t(hi) << 32);
    }
};
static_assert(sizeof(CompactPosting) == 6);

// Build input is ordered by term, then by decreasing weight and increasing row.
// A temporary sort key contains a 20-bit term suffix, a descending 19-bit
// weight and a 25-bit block-local row. It is never part of the saved index.
template <typename Entry>
struct TermList {
    uint32_t id;
    uint32_t count;
    const Entry* entries;

    static constexpr uint32_t RADIX = 4096;
    static constexpr float SCALE = 4096.0F;
    static constexpr uint32_t ROW_BITS = 25;
    static constexpr uint32_t MAX_CODE = (1U << (44 - ROW_BITS)) - 1;
    static constexpr uint32_t BREAK_CODE = 1U << 18;
    static constexpr float BREAK_WEIGHT = BREAK_CODE / SCALE;
    static constexpr uint32_t BREAK_BITS = 0x42800000U;  // IEEE 754 binary32 for 64.0F.
    static_assert(BREAK_WEIGHT == 64.0F);
    static constexpr uint32_t DROP_BITS = 12;
    static_assert(BREAK_CODE + ((0x7f7fffffU - BREAK_BITS) >> DROP_BITS) <= MAX_CODE);

    static uint32_t
    Bucket(uint32_t id) {
        return (id ^ (id >> 12)) & (RADIX - 1);
    }

    static uint32_t
    Rounded(float value) {
        // Preserve the original non-negative fixed-point tie rule.
        const float biased = value + 0.5F;
        return static_cast<uint32_t>(biased);
    }

    static uint64_t
    Pack(uint32_t id, uint32_t row, float weight) {
        // Keep the old fixed-point rounding below 64. Above it, retain the
        // exponent and 11 fraction bits, including every finite FP16 value.
        const auto code =
            weight < BREAK_WEIGHT
                ? Rounded(weight * SCALE)
                : BREAK_CODE + ((BitCast<uint32_t>(weight) - BREAK_BITS) >> DROP_BITS);
        return PackCode(id, row, code);
    }

    static float
    ManualValue(uint64_t entry) {
        const auto code = Weight(entry);
        return code < BREAK_CODE ? static_cast<float>(code) / SCALE
                                 : BitCast<float>(BREAK_BITS + ((code - BREAK_CODE) << DROP_BITS));
    }

    static uint64_t
    PackCode(uint32_t id, uint32_t row, uint32_t code) {
        return (static_cast<uint64_t>(id >> 12) << 44) |
               (static_cast<uint64_t>(MAX_CODE - code) << ROW_BITS) | row;
    }

    static uint32_t
    Row(uint64_t entry) {
        return entry & ((1U << ROW_BITS) - 1);
    }

    static uint32_t
    Weight(uint64_t entry) {
        return MAX_CODE - ((entry >> ROW_BITS) & MAX_CODE);
    }

    static void
    Unpack(uint32_t bucket,
           std::vector<uint64_t>& data,
           std::vector<TermList>& out,
           std::vector<std::vector<CompactPosting>>& storage) {
        if (data.empty()) {
            return;
        }
        std::sort(data.begin(), data.end());
        const Entry* entries;
        if constexpr (std::is_same_v<Entry, CompactPosting>) {
            auto& compact = storage[bucket];
            compact.reserve(data.size());
            for (const auto x : data) {
                compact.push_back({static_cast<uint16_t>(x),
                                   static_cast<uint16_t>(x >> 16),
                                   static_cast<uint16_t>(x >> 32)});
            }
            entries = compact.data();
        } else {
            entries = data.data();
        }
        uint64_t begin = 0;
        while (begin < data.size()) {
            const uint32_t high = data[begin] >> 44;
            const auto term = (high << 12) | ((bucket ^ high) & (RADIX - 1));
            uint64_t end = begin + 1;
            while (end < data.size() && (data[end] >> 44) == high) {
                ++end;
            }
            out.push_back({term, static_cast<uint32_t>(end - begin), entries + begin});
            begin = end;
        }
        if constexpr (std::is_same_v<Entry, CompactPosting>) {
            std::vector<uint64_t>().swap(data);
        }
    }
};

using Term = TermList<uint64_t>;
using CompactTerm = TermList<CompactPosting>;

struct Config {
    bool adaptive{false};
    uint64_t memory_budget{0};
    uint32_t window_size{8192};
    uint32_t head_size{20506};
    uint32_t middle_end{262144};
    float min_weight{0.038F};
    float tail_threshold{0.045F};
};

struct Hit {
    float score;
    uint32_t row;

    bool
    operator<(const Hit& other) const {
        return score > other.score || (score == other.score && row < other.row);
    }
};

struct Cursor {
    const uint32_t* next;
    const uint32_t* end;
    float scale;
    uint32_t outlier;
};

struct OutlierCursor {
    const uint16_t* next;
    float weight;
};

struct Run {
    const uint16_t* next;
    const uint16_t* lengths;
    float scale;
    float bias;
};

// All search state belongs to one call. Only the terms present in the query
// need initialized lookup rows.
struct Scratch {
    // With a distance threshold, invalid scores must not displace finite hits
    // from a bounded shortlist. The distance limit itself applies only at the end.
    bool finite_only{false};

    void
    DropNonFinite(std::vector<Hit>& candidates) const {
        if (finite_only) {
            std::erase_if(candidates, [](const Hit& hit) { return !std::isfinite(hit.score); });
        }
    }

    // Check the deadline during both candidate collection and reranking.
    // A partial result must not be returned as a successful search.
    std::optional<Timer> timer;

    void
    CheckDeadline() {
        if (timer && timer->CheckOvertime()) {
            throw std::runtime_error("sindi_tiered search timed out");
        }
    }

    std::vector<uint32_t> head_codes;
    std::vector<uint16_t> middle_codes;
    std::vector<Cursor> heads;
    std::vector<OutlierCursor> outliers;
    std::vector<Run> runs;
    std::vector<Hit> hits;
    std::vector<float> lookup;
};

class Postings {
    friend struct Snapshot;
    static constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

    // All blocks append to one file. Each block stores its two packed arrays
    // consecutively, so the resident directory also addresses the disk layout.
    struct Disk {
        std::shared_ptr<AsyncIO> io;
        uint64_t start{0};
        uint64_t heads{0};
        uint64_t middle{0};

        uint64_t
        MiddleStart() const {
            return start + heads * sizeof(uint32_t);
        }
    };

    uint64_t
    HeadCount() const {
        return disk_.io ? disk_.heads : heads_.size();
    }

    uint64_t
    MiddleCount() const {
        return disk_.io ? disk_.middle : middle_.size();
    }

    struct Key {
        uint32_t term;
        uint32_t start;
        uint32_t index;
        float scale;
    };
    struct Segment {
        uint32_t start;
        uint32_t size;
        uint32_t tag;
        float scale;
        float bias;
        float tail_scale;
        float tail_bias;
    };

    static uint32_t
    checked_offset(uint64_t count) {
        if (count >= NONE) {
            throw std::overflow_error("sindi_tiered posting offset exceeds 32 bits");
        }
        return static_cast<uint32_t>(count);
    }

    // Retain the head unconditionally. The higher cutoff applies only to
    // postings outside the head.
    template <typename List>
    static uint32_t
    retained(const List& term, uint32_t head, uint32_t floor) {
        const auto* end = std::partition_point(
            term.entries + head, term.entries + term.count, [floor](uint64_t entry) {
                return Term::Weight(entry) >= floor;
            });
        return static_cast<uint32_t>(end - term.entries);
    }

    [[nodiscard]] float
    value(uint64_t entry) const {
        return adaptive_ ? WeightProfile::Decode(Term::Weight(entry)) : Term::ManualValue(entry);
    }

    [[nodiscard]] uint32_t
    quantize(uint64_t entry, float bias, float scale, uint32_t levels) const {
        const auto diff = value(entry) - bias;
        if (scale == 0) {
            return 0;
        }
        const auto code = adaptive_ ? (diff / scale) : (diff * (1.0F / scale));
        return static_cast<uint32_t>(std::clamp(code + 0.5F, 0.0F, static_cast<float>(levels)));
    }

public:
    static constexpr uint32_t MAX_ROWS = 1U << Term::ROW_BITS;

    template <typename List = Term>
    void
    Construct(const std::vector<List>& terms,
              uint32_t rows,
              const Config& config,
              uint64_t budget) {
        Plan plan;
        adaptive_ = config.adaptive;
        window_ = config.window_size;
        head_cap_ = config.head_size;
        middle_cap_ = config.middle_end;
        if (adaptive_) {
            plan.Fit(terms,
                     rows,
                     budget,
                     sizeof(Key),
                     sizeof(Segment),
                     config.memory_budget != 0,
                     config.window_size);
            outlier_lists_.reserve(plan.outlier_lists);
            outliers_.reserve(plan.outlier_count);
            window_ = plan.window;
            head_bits_ = plan.head_bits;
            tail_bits_ = plan.tail_bits;
            head_cap_ = plan.head_cap;
            middle_cap_ = plan.middle_cap;
            segments_.reserve(std::count_if(plan.cuts.begin(), plan.cuts.end(), [](const Cuts& c) {
                return c.middle > c.head;
            }));
        }
        if (window_ == 8192) {
            build<13>(terms, rows, config, plan.cuts);
        } else {
            build<12>(terms, rows, config, plan.cuts);
        }
    }
    [[nodiscard]] nlohmann::json
    Stats(uint32_t first) const;

private:
    // Each posting has one owner. High weights are stored with a global row ID,
    // medium weights with a window-local ID, and the rest in a forward row.
    template <unsigned bits, typename List>
    void
    build(const std::vector<List>& terms,
          uint32_t rows,
          const Config& config,
          const std::vector<Cuts>& cuts) {
        static_assert(bits == 12 || bits == 13);
        constexpr uint32_t width = 1U << bits;
        constexpr uint32_t levels = (1U << (16 - bits)) - 1;
        windows_ = (rows + width - 1) / width;
        const auto floor = Term::Rounded(config.tail_threshold * Term::SCALE);
        std::vector<uint32_t> tail_sizes;
        uint64_t high = 0;
        uint64_t medium = 0;
        uint64_t low = 0;
        keys_.reserve(terms.size() + 1);
        const uint32_t head_levels = (1U << head_bits_) - 1;
        const uint32_t tail_levels = (1U << tail_bits_) - 1;
        for (uint64_t i = 0; i < terms.size(); ++i) {
            const auto& term = terms[i];
            const auto* p = term.entries;
            const auto h = adaptive_ ? cuts[i].head : std::min(term.count, config.head_size);
            const auto end = adaptive_ ? cuts[i].end : retained(term, h, floor);
            const auto split = adaptive_ ? cuts[i].middle : std::min(end, config.middle_end);
            const auto outliers = adaptive_ ? cuts[i].outliers : 0U;
            const auto scale = value(p[outliers]) / static_cast<float>(head_levels);
            keys_.push_back({term.id, checked_offset(high), NONE, scale});
            high += h;
            if (split == h) {
                continue;
            }
            const auto min = value(p[split - 1]);
            const auto max = value(p[h]);
            keys_.back().index = checked_offset(segments_.size());
            segments_.push_back(
                {checked_offset(medium), split - h, NONE, (max - min) / levels, min, 0, 0});
            medium += split - h;
            if (end > split) {
                if (tail_sizes.size() >= (1U << (16 - tail_bits_))) {
                    throw std::invalid_argument("too many tail terms, increase middle_end");
                }
                auto& segment = segments_.back();
                segment.tag = static_cast<uint32_t>(tail_sizes.size());
                segment.tail_bias = value(p[end - 1]);
                segment.tail_scale =
                    (value(p[split]) - segment.tail_bias) / static_cast<float>(tail_levels);
                tail_sizes.push_back(end - split);
                low += end - split;
            }
        }
        keys_.push_back({0, checked_offset(high), NONE, 0});
        heads_.resize(high);
        middle_.resize(checked_offset(medium));
        lengths_.resize(segments_.size() * windows_);
        tail_.resize(checked_offset(low));
        if (low > 0) {
            offsets_.resize(rows + 1);
        }
        std::vector<uint32_t> pos(windows_);
        std::vector<std::pair<uint32_t, uint16_t>> exceptional;
        for (uint64_t i = 0; i < terms.size(); ++i) {
            const auto& key = keys_[i];
            const auto* p = terms[i].entries;
            const uint32_t h = keys_[i + 1].start - key.start;
            auto* top = heads_.data() + key.start;
            const float multiplier = adaptive_ ? 0.0F : 127.0F / Term::ManualValue(p[0]);
            const auto count = adaptive_ ? cuts[i].outliers : 0U;
            if (count) {
                // Zero was unused. Keep these rows in the sorted head so that
                // filters and callback limits see the same traversal order.
                outlier_lists_.push_back({key.index, checked_offset(outliers_.size())});
                exceptional.clear();
                for (uint32_t j = 0; j < count; ++j) {
                    const auto row = Term::Row(p[j]);
                    top[j] = row << head_bits_;
                    exceptional.emplace_back(row, static_cast<uint16_t>(Term::Weight(p[j])));
                }
                std::sort(exceptional.begin(), exceptional.end());
                for (const auto& entry : exceptional) {
                    outliers_.push_back(entry.second);
                }
            }
            for (uint32_t j = count; j < h; ++j) {
                const auto code = adaptive_ ? quantize(p[j], 0, key.scale, head_levels)
                                            : Term::Rounded(Term::ManualValue(p[j]) * multiplier);
                top[j] = (Term::Row(p[j]) << head_bits_) | std::clamp(code, 1U, head_levels);
            }
            std::sort(top, top + h);
            if (key.index == NONE) {
                continue;
            }
            const auto& seg = segments_[key.index];
            auto* counts = lengths_.data() + uint64_t(key.index) * windows_;
            for (uint32_t j = h; j < h + seg.size; ++j) {
                ++counts[Term::Row(p[j]) >> bits];
            }
            pos[0] = 0;
            for (uint32_t j = 1; j < windows_; ++j) {
                pos[j] = pos[j - 1] + counts[j - 1];
            }
            auto* output = middle_.data() + seg.start;
            for (uint32_t j = h; j < h + seg.size; ++j) {
                auto row = Term::Row(p[j]);
                auto value = quantize(p[j], seg.bias, seg.scale, levels);
                output[pos[row >> bits]++] =
                    static_cast<uint16_t>((value << bits) | (row & (width - 1)));
            }
            if (seg.tag != NONE) {
                for (uint32_t j = 0; j < tail_sizes[seg.tag]; ++j) {
                    ++offsets_[Term::Row(p[h + seg.size + j]) + 1];
                }
            }
        }
        if (!tail_sizes.empty()) {
            build_tail(terms, tail_sizes);
        }
        // Ordinary keys keep their segment index. A key with exceptional
        // weights points past the segment array to its sparse list descriptor.
        if (!outlier_lists_.empty()) {
            uint64_t next = segments_.size();
            for (uint64_t i = 0; i < cuts.size(); ++i) {
                if (cuts[i].outliers != 0) {
                    keys_[i].index = checked_offset(next++);
                }
            }
        }
    }

public:
    [[nodiscard]] bool
    HasOutliers() const {
        return !outliers_.empty();
    }

    void
    Offload(const std::shared_ptr<AsyncIO>& io) {
        disk_ = {io, io->Size(), heads_.size(), middle_.size()};
        auto append = [&](auto& codes) {
            if (!codes.empty()) {
                io->WriteAt(io->Size(),
                            reinterpret_cast<const uint8_t*>(codes.data()),
                            codes.size() * sizeof(codes.front()));
                std::decay_t<decltype(codes)>().swap(codes);
            }
        };
        append(heads_);
        append(middle_);
    }

    [[nodiscard]] uint64_t
    Bytes() const {
        return keys_.capacity() * sizeof(Key) + segments_.capacity() * sizeof(Segment) +
               outlier_lists_.capacity() * sizeof(OutlierList) +
               outliers_.capacity() * sizeof(uint16_t) +
               (heads_.capacity() + offsets_.capacity()) * sizeof(uint32_t) +
               (middle_.capacity() + lengths_.capacity() + tail_.capacity()) * sizeof(uint16_t);
    }

    template <typename Permit>
    void
    Search(const SparseVector& query,
           uint32_t k,
           uint32_t candidates,
           uint64_t& limit,
           Permit permit,
           Scratch& work) const {
        prepare(query, work);
        if (work.heads.empty()) {
            return;
        }
        const auto scan = [&]<unsigned bits>() {
            if (adaptive_) {
                search<bits, true>(k, candidates, limit, permit, work);
            } else {
                search<bits, false>(k, candidates, limit, permit, work);
            }
        };
        if (window_ == 8192) {
            scan.template operator()<13>();
        } else {
            scan.template operator()<12>();
        }
    }

private:
    template <unsigned bits, bool adaptive, typename Permit>
    void
    search(uint32_t k, uint32_t candidates, uint64_t& limit, Permit permit, Scratch& work) const {
        constexpr uint32_t width = 1U << bits;
        constexpr uint32_t mask = width - 1;
        const auto head_bits = adaptive ? head_bits_ : 7U;
        const auto head_mask = (1U << head_bits) - 1;
        auto& hits = work.hits;
        const bool late = !work.lookup.empty();
        const auto budget = late ? std::max(k, candidates) : k;
        uint64_t calls = 0;
        float cutoff = 0;
        // Each nonzero head contribution is positive, so zero marks a new row.
        // One extra slot absorbs duplicate writes after a full window.
        alignas(64) std::array<float, width> scores;
        alignas(64) std::array<uint16_t, width + 1> active;
        for (uint32_t window = 0; window < windows_ && calls < limit; ++window) {
            if ((window & 31U) == 0) {
                work.CheckDeadline();
            }
            const uint64_t end = uint64_t(window + 1) << (bits + head_bits);
            uint32_t used = 0;
            auto scan_heads = [&]<bool exceptional>() {
                for (auto& cursor : work.heads) {
                    if (cursor.next == cursor.end || *cursor.next >= end) {
                        continue;
                    }
                    if (used == 0) {
                        scores.fill(0.0F);
                    }
                    while (cursor.next != cursor.end && *cursor.next < end) {
                        const auto entry = *cursor.next++;
                        const auto local = (entry >> head_bits) & mask;
                        auto add = [&](float contribution) {
                            active[used] = static_cast<uint16_t>(local);
                            used += BitCast<uint32_t>(scores[local]) == 0;
                            scores[local] += contribution;
                        };
                        if constexpr (exceptional) {
                            if ((entry & head_mask) == 0) {
                                auto& outlier = work.outliers[cursor.outlier];
                                const auto delta =
                                    WeightProfile::Decode(*outlier.next++) * outlier.weight;
                                if (delta > 0) {
                                    add(delta);
                                }
                                continue;
                            }
                            if (!(cursor.scale > 0)) {
                                continue;
                            }
                        }
                        add(cursor.scale * (entry & head_mask));
                    }
                }
            };
            if (adaptive && !work.outliers.empty()) [[unlikely]] {
                scan_heads.template operator()<true>();
            } else {
                scan_heads.template operator()<false>();
            }
            for (auto& run : work.runs) {
                const auto size = run.lengths[window];
                const auto* data = run.next;
                run.next += size;
                if (used == 0) {
                    continue;
                }
                for (uint32_t j = 0; j < size; ++j) {
                    const auto token = data[j];
                    scores[token & mask] += run.bias + (token >> bits) * run.scale;
                }
            }
            for (uint32_t j = 0; j < used && calls < limit; ++j) {
                const auto local = active[j];
                const auto score = scores[local];
                if (score < cutoff || (work.finite_only && !std::isfinite(score))) {
                    continue;
                }
                const uint32_t doc = (window << bits) + local;
                ++calls;
                if (!permit(doc)) {
                    continue;
                }
                const Hit hit{score, doc};
                if (late) {
                    hits.push_back(hit);
                    if (hits.size() >= 2ULL * budget) {
                        auto pivot = hits.begin() + budget;
                        std::nth_element(hits.begin(), pivot, hits.end());
                        cutoff = pivot->score;
                        hits.resize(budget);
                    }
                } else {
                    if (hits.size() < k) {
                        hits.push_back(hit);
                        std::push_heap(hits.begin(), hits.end());
                    } else if (hit < hits.front()) {
                        std::pop_heap(hits.begin(), hits.end());
                        hits.back() = hit;
                        std::push_heap(hits.begin(), hits.end());
                    }
                    if (hits.size() == k) {
                        cutoff = hits.front().score;
                    }
                }
            }
        }
        limit -= calls;
        if (late) {
            trim(hits, budget);
            score_tail(work);
            work.DropNonFinite(hits);
            trim(hits, k);
            std::sort(hits.begin(), hits.end());
        } else {
            std::sort_heap(hits.begin(), hits.end());
        }
    }

    static void
    trim(std::vector<Hit>& hits, uint32_t count) {
        if (hits.size() > count) {
            std::nth_element(hits.begin(), hits.begin() + count, hits.end());
            hits.resize(count);
        }
    }

    template <typename List>
    void
    build_tail(const std::vector<List>& terms, const std::vector<uint32_t>& sizes) {
        std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
        auto next = offsets_;
        for (uint64_t i = 0; i < terms.size(); ++i) {
            auto index = keys_[i].index;
            if (index == NONE || segments_[index].tag == NONE) {
                continue;
            }
            const auto& seg = segments_[index];
            const auto* p = terms[i].entries + (keys_[i + 1].start - keys_[i].start) + seg.size;
            for (uint32_t j = 0; j < sizes[seg.tag]; ++j) {
                auto code = quantize(p[j], seg.tail_bias, seg.tail_scale, (1U << tail_bits_) - 1);
                tail_[next[Term::Row(p[j])]++] =
                    static_cast<uint16_t>((seg.tag << tail_bits_) | code);
            }
        }
    }

    // Bind the cursors only after sizing the per-query buffers. Reads for
    // both tiers share a batch, including terms with only a head.
    void
    fetch(std::vector<ReadRequest>& reads, Scratch& work) const {
        uint64_t high = 0;
        uint64_t medium = 0;
        const auto split = disk_.MiddleStart();
        for (const auto& read : reads) {
            if (read.offset < split) {
                high += read.size / sizeof(uint32_t);
            } else {
                medium += read.size / sizeof(uint16_t);
            }
        }
        work.head_codes.resize(high);
        work.middle_codes.resize(medium);
        auto* head = work.head_codes.data();
        auto* middle = work.middle_codes.data();
        auto cursor = work.heads.begin();
        auto run = work.runs.begin();
        for (auto& read : reads) {
            if (read.offset < split) {
                read.destination = reinterpret_cast<uint8_t*>(head);
                cursor->next = head;
                head += read.size / sizeof(uint32_t);
                cursor->end = head;
                ++cursor;
            } else {
                read.destination = reinterpret_cast<uint8_t*>(middle);
                run->next = middle;
                middle += read.size / sizeof(uint16_t);
                ++run;
            }
        }
        work.CheckDeadline();
        if (!disk_.io->ReadMany(reads.data(), reads.size())) {
            throw std::runtime_error("tiered posting batch read failed");
        }
        work.CheckDeadline();
    }

    void
    prepare(const SparseVector& query, Scratch& work) const {
        std::vector<ReadRequest> reads;
        work.heads.clear();
        work.outliers.clear();
        work.runs.clear();
        work.hits.clear();
        // One lookup table per block. Tail tags and code widths are block-local.
        work.lookup.clear();
        for (uint32_t j = 0; j < query.len_; ++j) {
            const float w = query.vals_[j];
            if (w == 0) {
                continue;
            }
            auto it = std::lower_bound(
                keys_.begin(), keys_.end() - 1, query.ids_[j], [](const Key& key, uint32_t id) {
                    return key.term < id;
                });
            if (it == keys_.end() - 1 || it->term != query.ids_[j]) {
                continue;
            }
            const auto gain = it->scale * w;
            auto segment = it->index;
            uint32_t outlier = 0;
            if (segment != NONE && segment >= segments_.size()) {
                const auto& list = outlier_lists_[segment - segments_.size()];
                segment = list.segment;
                outlier = static_cast<uint32_t>(work.outliers.size());
                work.outliers.push_back({outliers_.data() + list.start, w});
            } else if (!(gain > 0)) {
                continue;
            }
            const auto end = (it + 1)->start;
            if (disk_.io) {
                reads.push_back({nullptr,
                                 disk_.start + sizeof(uint32_t) * it->start,
                                 sizeof(uint32_t) * (end - it->start)});
                work.heads.push_back({nullptr, nullptr, gain, outlier});
            } else {
                work.heads.push_back(
                    {heads_.data() + it->start, heads_.data() + end, gain, outlier});
            }
            if (segment == NONE) {
                continue;
            }
            const auto& seg = segments_[segment];
            if (disk_.io) {
                reads.push_back({nullptr,
                                 disk_.MiddleStart() + sizeof(uint16_t) * seg.start,
                                 sizeof(uint16_t) * seg.size});
            }
            work.runs.push_back({disk_.io ? nullptr : middle_.data() + seg.start,
                                 lengths_.data() + uint64_t(segment) * windows_,
                                 seg.scale * w,
                                 seg.bias * w});
            if (seg.tag != NONE) {
                if (work.lookup.empty()) {
                    work.lookup.resize(1U << 16);
                }
                auto base = seg.tag << tail_bits_;
                for (uint32_t code = 0; code < (1U << tail_bits_); ++code) {
                    work.lookup[base + code] =
                        w * (seg.tail_bias + static_cast<float>(code) * seg.tail_scale);
                }
            }
        }
        if (!reads.empty()) {
            fetch(reads, work);
        }
    }

    void
    score_tail(Scratch& work) const {
        for (auto& hit : work.hits) {
            float delta = 0;
            for (auto i = offsets_[hit.row]; i < offsets_[hit.row + 1]; ++i) {
                delta += work.lookup[tail_[i]];
            }
            hit.score += delta;
        }
    }

    bool adaptive_{false};
    uint32_t window_{8192};
    uint32_t head_bits_{7};
    uint32_t tail_bits_{4};
    uint32_t head_cap_{0};
    uint32_t middle_cap_{0};
    uint32_t windows_{0};
    Disk disk_;
    std::vector<Key> keys_;
    std::vector<Segment> segments_;
    std::vector<uint32_t> heads_;
    std::vector<OutlierList> outlier_lists_;
    std::vector<uint16_t> outliers_;
    std::vector<uint16_t> middle_;
    std::vector<uint16_t> lengths_;
    std::vector<uint32_t> offsets_;
    std::vector<uint16_t> tail_;
};
}  // namespace vsag::tiered
