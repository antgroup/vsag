// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "utils/float_utils.h"

namespace vsag::tiered {

// Statistics are local to a block. No query samples or global vocabulary needed.
// Reserve one non-zero posting in each nonempty document even at a sharp cutoff.
struct WeightProfile {
    std::vector<uint64_t> counts = std::vector<uint64_t>(65536);
    uint64_t nonzero{0};

    static uint16_t
    Encode(float w) {
        // Non-negative IEEE floats sort by their bits. Keep the exponent and eight
        // fraction bits here; the final weight code is fitted to its term's range.
        return static_cast<uint16_t>(std::max(1U, BitCast<uint32_t>(w) >> 15));
    }

    static float
    Decode(uint32_t code) {
        return BitCast<float>(code << 15);
    }

    void
    Count(float w) {
        if (w > 0) {
            ++counts[Encode(w)];
            ++nonzero;
        }
    }

    static uint32_t
    HeadBits(uint32_t rows) {
        return std::min(16U, 32U - static_cast<uint32_t>(std::bit_width(rows - 1)));
    }

    // All values below this gap would round to zero on the larger scale.
    static bool
    Separated(double high, double low, uint32_t bits) {
        return high > 2.0 * ((1U << bits) - 1) * low;
    }

    [[nodiscard]] uint32_t
    Threshold(uint64_t bytes, bool explicit_budget = false, uint32_t rows = 1) const {
        // A 4-byte head and 2-byte middle/tail with a quarter of entries in
        // the head cost ~2.5 bytes/posting. Charge directories in the second pass.
        uint64_t left = std::max<uint64_t>(1, (bytes / 5) * 2);
        // Only the automatic budget stops once the highest weights cover
        // 98% of document energy. Explicit budgets can keep weaker postings.
        // Count isolated peaks against the space limit but do not let a small
        // detached upper group consume the energy target for the whole block.
        uint32_t ceiling = 65535;
        if (!explicit_budget) {
            uint64_t seen = 0;
            uint32_t previous = 0;
            for (uint32_t i = ceiling; i > 0 && seen < nonzero - seen; --i) {
                if (counts[i] == 0) {
                    continue;
                }
                if (previous != 0 && Separated(Decode(previous), Decode(i), HeadBits(rows))) {
                    ceiling = i;
                }
                previous = i;
                seen += counts[i];
            }
        }
        auto energy = [&](uint32_t code) {
            // Empty exponent bins include Inf and NaN bit patterns.
            if (code > ceiling || counts[code] == 0) {
                return 0.0;
            }
            const double value = Decode(code);
            return static_cast<double>(counts[code]) * value * value;
        };
        double total = 0;
        if (!explicit_budget) {
            for (uint32_t i = 1; i < counts.size(); ++i) {
                total += energy(i);
            }
        }
        double covered = 0;
        for (uint32_t i = 65535; i > 0; --i) {
            if (total > 0) {
                covered += energy(i);
            }
            if (counts[i] >= left || (total > 0 && covered >= 0.98 * total)) {
                return i;
            }
            left -= counts[i];
        }
        return 1;
    }
};

struct OutlierList {
    uint32_t segment;
    uint32_t start;
};

struct Cuts {
    uint32_t head;
    uint32_t middle;
    uint32_t end;
    uint32_t outliers;
};

// Calibrate the scan lengths from the empirical distribution of retained list
// lengths. C(x) = sum_t min(df_t, x) is a concave piecewise-linear function.
// Integrate its slope (# active lists) on a logarithmic grid, without sorting
// the vocabulary or allocating a histogram as large as the shard.
class ListLengths {
public:
    void
    Add(uint32_t df) {
        const auto key = WeightProfile::Encode(static_cast<float>(df));
        ++freq_[key];
        mass_[key] += df;
        ++terms_;
        total_ += df;
    }

    [[nodiscard]] uint32_t
    Limit(double fraction) const {
        auto goal = static_cast<uint64_t>(fraction * static_cast<double>(total_));
        uint64_t active = terms_;
        for (uint32_t i = 0; i < freq_.size() && active != 0; ++i) {
            if (freq_[i] == 0) {
                continue;
            }
            const auto mean = mass_[i] / freq_[i];
            if (mean * active >= goal || mass_[i] >= goal) {
                return static_cast<uint32_t>(goal / active);
            }
            goal -= mass_[i];
            active -= freq_[i];
        }
        return UINT32_MAX;
    }

private:
    std::vector<uint64_t> freq_ = std::vector<uint64_t>(65536);
    std::vector<uint64_t> mass_ = std::vector<uint64_t>(65536);
    uint64_t total_{0};
    uint64_t terms_{0};
};

struct Plan {
    std::vector<Cuts> cuts;
    uint64_t outlier_count{0};
    uint64_t outlier_lists{0};

    // Keep the entire prefix above the last gap. A second, smaller peak
    // must not set the scale for ordinary postings either.
    template <typename Term>
    static uint32_t
    Outliers(const Term& term, uint32_t head, uint32_t bits) {
        auto weight = [&](uint32_t i) {
            return WeightProfile::Decode(Term::Weight(term.entries[i]));
        };
        if (head < 2 || !WeightProfile::Separated(weight(0), weight(head - 1), bits)) {
            return 0;
        }
        for (uint32_t i = head - 1; i > 0; --i) {
            if (WeightProfile::Separated(weight(i - 1), weight(i), bits)) {
                return i;
            }
        }
        return 0;
    }

    uint32_t window{8192};
    uint32_t head_bits{7};
    uint32_t tail_bits{4};
    uint32_t head_cap{0};
    uint32_t middle_cap{0};

    // Give less scan space to a list whose weights have already fallen
    // steeply. Equal-sized lists with different profiles can have different cuts.
    template <typename Term>
    static uint32_t
    Bend(const Term& term, uint32_t cap) {
        if (term.count <= cap) {
            return term.count;
        }
        const auto* p = term.entries;
        const double hi = WeightProfile::Decode(Term::Weight(p[cap / 4]));
        const double lo = WeightProfile::Decode(Term::Weight(p[cap - 1]));
        const double decay = hi > 0 ? std::clamp(lo / hi, 0.0, 1.0) : 1.0;
        return static_cast<uint32_t>(cap * (0.5 + 0.5 * std::sqrt(decay)));
    }

    template <typename Term>
    void
    Fit(const std::vector<Term>& terms,
        uint32_t rows,
        uint64_t bytes,
        uint64_t key_bytes,
        uint64_t segment_bytes,
        bool hard_limit,
        uint32_t requested_window) {
        head_bits = WeightProfile::HeadBits(rows);
        ListLengths lengths;
        uint64_t input = 0;
        for (const auto& term : terms) {
            lengths.Add(term.count);
            input += term.count;
        }
        // Moving a posting from a two-byte tier to a four-byte head costs
        // two bytes. Spend that difference only after reserving the directory,
        // row offsets and the base two bytes for each retained posting.
        const double spare =
            static_cast<double>(bytes) - key_bytes * (terms.size() + 1) - (uint64_t(rows) + 1) * 4;
        const double head_share =
            input != 0 ? std::clamp(spare / (2.0 * static_cast<double>(input)) - 1.0, 0.25, 0.50)
                       : 0.25;
        // When the complete stream fits the soft target, avoid splitting
        // lists small enough for one 32 KiB head scan.
        const uint32_t min_head = !hard_limit && input <= bytes / 4 ? 8192U : 128U;
        head_cap = std::max(min_head, lengths.Limit(head_share));
        middle_cap = std::max(head_cap, lengths.Limit(head_share + 0.35));
        cuts.reserve(terms.size());
        uint64_t high = 0;
        uint64_t rest = 0;
        uint64_t segments = 0;
        uint64_t tails = 0;
        double noise = 0;
        double signal = 0;
        for (const auto& term : terms) {
            const auto h = Bend(term, head_cap);
            const auto mid = h == term.count ? h : std::max(h + 1, Bend(term, middle_cap));
            const auto outliers = Outliers(term, h, head_bits);
            outlier_count += outliers;
            outlier_lists += outliers != 0;
            cuts.push_back({h, mid, term.count, outliers});
            high += h;
            rest += term.count - h;
            if (mid > h) {
                ++segments;
                tails += term.count > mid;
                const double top = WeightProfile::Decode(Term::Weight(term.entries[h]));
                const double bottom = WeightProfile::Decode(Term::Weight(term.entries[mid - 1]));
                const double step = (top - bottom) / 7;
                noise += (mid - h) * step * step / 12;
                signal += (mid - h) * bottom * bottom;
            }
        }
        auto directory = [&](uint32_t width) {
            return 2 * segments * ((rows + width - 1) / width);
        };
        // Four bits instead of three when the estimated quantization error
        // is large and the finer window directory costs at most 1/32 extra.
        if (requested_window != 0) {
            window = requested_window;
        } else if (noise > 0.001 * signal && directory(4096) - directory(8192) <= bytes / 32) {
            window = 4096;
        }
        const auto fixed = key_bytes * (terms.size() + 1) + segment_bytes * segments +
                           outlier_lists * sizeof(OutlierList) + outlier_count * sizeof(uint16_t) +
                           directory(window) + (tails ? (uint64_t(rows) + 1) * 4 : 0);
        if (fixed + 4 * high > bytes && hard_limit) {
            throw std::invalid_argument("memory_budget cannot fit the term directory and heads");
        }
        const uint64_t remaining = bytes > fixed + 4 * high ? bytes - fixed - 4 * high : 0;
        if (remaining / 2 < rest && (hard_limit || remaining > 0)) {
            // Minimize squared loss for fixed heads by keeping the strongest
            // other entries globally. Split boundary ties across lists in
            // proportion to their multiplicity, not in term-ID order.
            std::vector<uint64_t> hist(65536);
            for (uint64_t i = 0; i < terms.size(); ++i) {
                const auto& t = terms[i];
                for (uint32_t j = cuts[i].head; j < t.count; ++j) {
                    ++hist[Term::Weight(t.entries[j])];
                }
            }
            auto keep = remaining / 2;
            uint32_t floor = 65535;
            while (floor && hist[floor] <= keep) {
                keep -= hist[floor--];
            }
            uint64_t ties = hist[floor];
            tails = 0;
            for (uint64_t i = 0; i < terms.size(); ++i) {
                auto& c = cuts[i];
                const auto& t = terms[i];
                if (c.head == t.count) {
                    continue;
                }
                auto bound = [&](uint32_t threshold) {
                    return static_cast<uint32_t>(std::partition_point(t.entries + c.head,
                                                                      t.entries + t.count,
                                                                      [=](uint64_t e) {
                                                                          return Term::Weight(e) >=
                                                                                 threshold;
                                                                      }) -
                                                 t.entries);
                };
                auto above = bound(floor + 1);
                auto equal = bound(floor) - above;
                const uint32_t extra = ties ? static_cast<uint32_t>(keep * equal / ties) : 0;
                ties -= equal;
                keep -= extra;
                c.end = above + extra;
                c.middle = std::min(c.middle, c.end);
                tails += c.middle < c.end;
            }
        }
        // Reserve at least two value bits. If the dictionary overflows,
        // keep the shortest excess tails in their existing middle segments.
        constexpr uint32_t max_tags = 1U << 14;
        if (tails > max_tags) {
            std::vector<uint32_t> indices;
            indices.reserve(tails);
            for (uint64_t i = 0; i < cuts.size(); ++i) {
                if (cuts[i].middle < cuts[i].end) {
                    indices.push_back(i);
                }
            }
            std::nth_element(indices.begin(),
                             indices.begin() + max_tags,
                             indices.end(),
                             [&](uint32_t a, uint32_t b) {
                                 const auto x = cuts[a].end - cuts[a].middle;
                                 const auto y = cuts[b].end - cuts[b].middle;
                                 return x != y ? x > y : a < b;
                             });
            for (auto p = indices.begin() + max_tags; p != indices.end(); ++p) {
                cuts[*p].middle = cuts[*p].end;
            }
            tails = max_tags;
        }
        if (tails) {
            tail_bits = std::min(8U, 16U - static_cast<uint32_t>(std::bit_width(tails - 1)));
        }
    }
};
}  // namespace vsag::tiered
