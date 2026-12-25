// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstring>

#include "bit_allocator.h"
#include "packed_distance.h"

namespace vsag::gdaq {

struct Axis {
    float scale;
    float shape;
    float radius;

    uint32_t
    Encode(float standardized, uint8_t width) const {
        // Histogram fitting calls this directly, outside JointCodec::Encode. Check
        // exponent bits since -ffast-math can optimize away std::isfinite.
        uint32_t raw = 0;
        std::memcpy(&raw, &standardized, sizeof(raw));
        if ((raw & 0x7f800000U) == 0x7f800000U) {
            throw std::invalid_argument("nonfinite GDAQ input");
        }
        const float warped = shape ? std::asinh(standardized * shape) : standardized;
        const uint32_t levels = 1U << width;
        const float index = (warped / radius + 1) * (0.5F * levels);
        return static_cast<uint32_t>(std::clamp(index, 0.0F, static_cast<float>(levels - 1)));
    }

    float
    Decode(uint32_t index, uint8_t width) const {
        const float value = ((2 * index + 1.0F) / (1U << width) - 1) * radius;
        return (shape ? std::sinh(value) / shape : value) * scale;
    }
};

// A group of eight symbols of width w occupies exactly w bytes. Neither stream
// requires padding, even for a zero-width group or the final row in a page.
class JointCodec {
public:
    JointCodec(std::vector<Axis> axes,
               const std::vector<uint8_t>& prefix,
               const std::vector<uint8_t>& leaf)
        : axes_(std::move(axes)) {
        if (axes_.empty() || axes_.size() % 8 || prefix.size() != axes_.size() / 8 ||
            prefix.size() != leaf.size()) {
            throw std::invalid_argument("GDAQ requires one width per eight axes");
        }
        for (uint64_t i = 0; i < prefix.size(); ++i) {
            if (leaf[i] > kMaxBits || prefix[i] > leaf[i]) {
                throw std::invalid_argument("invalid nested GDAQ widths");
            }
            groups_.push_back({prefix[i], static_cast<uint8_t>(leaf[i] - prefix[i])});
            base_size_ += prefix[i];
            tail_size_ += leaf[i] - prefix[i];
            for (uint64_t j = 0; j < 8; ++j) {
                const auto& axis = axes_[i * 8 + j];
                if (!(axis.radius > 0 && axis.scale > 0 && axis.shape >= 0) ||
                    !std::isfinite(axis.radius) || !std::isfinite(axis.shape) ||
                    !std::isfinite(axis.Decode(0, leaf[i]))) {
                    throw std::invalid_argument("invalid GDAQ axis");
                }
                offsets_.push_back(lut_.size());
                for (auto width : {prefix[i], leaf[i]}) {
                    for (uint32_t k = 0; k < (1U << width); ++k) {
                        lut_.push_back(axis.Decode(k, width));
                    }
                }
            }
        }
        packed_.Prepare(prefix, leaf, base_size_, tail_size_, offsets_);
    }

    bool
    HasPackedDistance() const {
        return packed_.Enabled();
    }

    template <bool Fine>
    float
    Score(const float* query, const uint8_t* base, const uint8_t* tail) const {
#ifdef VSAG_GDAQ_VBMI
        if (packed_.Enabled()) {
            return packed_.Score<Fine>(query, base, tail, lut_.data());
        }
#endif
        return Distance<Fine>(query, base, tail);
    }

    uint64_t
    BaseSize() const {
        return base_size_;
    }

    uint64_t
    TailSize() const {
        return tail_size_;
    }

    void
    Encode(const float* standardized, uint8_t* base, uint8_t* tail) const {
        uint64_t dim = 0;
        for (auto [high, low] : groups_) {
            Writer prefix{base};
            Writer suffix{tail};
            for (uint32_t j = 0; j < 8; ++j, ++dim) {
                const auto code = axes_[dim].Encode(standardized[dim], high + low);
                prefix.Put(code >> low, high);
                suffix.Put(code & ((1U << low) - 1), low);
            }
        }
    }

    void
    DecodePrefix(const uint8_t* base, float* output) const {
        uint64_t dim = 0;
        for (const auto& group : groups_) {
            Reader prefix{base};
            for (uint32_t j = 0; j < 8; ++j, ++dim) {
                output[dim] = lut_[offsets_[dim] + prefix.Get(group.first)];
            }
        }
    }

    float
    PrefixBias(const float* query) const {
        return packed_.Bias(query);
    }

    template <int Count>
    void
    PrefixBatch(const float* query,
                const uint8_t* const* rows,
                const float* coeff,
                float bias,
                float* out) const {
#ifdef VSAG_GDAQ_VBMI
        if (packed_.Enabled()) {
            packed_.Polynomial<Count>(query, rows, coeff, bias, out);
            return;
        }
#endif
        for (int j = 0; j < Count; ++j) {
            out[j] = ScalarPrefixScore(query, rows[j], coeff);
        }
    }

    float
    PrefixScore(const float* query, const uint8_t* base, const float* coeff) const {
        float result;
        PrefixBatch<1>(query, &base, coeff, PrefixBias(query), &result);
        return result;
    }

    float
    ScalarPrefixScore(const float* query, const uint8_t* base, const float* coeff) const {
        const uint64_t dim = axes_.size();
        uint64_t i = 0;
        float sum = 0;
        for (const auto& group : groups_) {
            Reader prefix{base};
            const int mask = (1 << group.first) - 1;
            for (uint32_t j = 0; j < 8; ++j, ++i) {
                const float x = 2 * static_cast<int>(prefix.Get(group.first)) - mask;
                const float z = x * x;
                const float h = coeff[i] + z * (coeff[dim + i] + z * coeff[2 * dim + i]);
                const float delta = query[i] - x * h;
                sum += delta * delta;
            }
        }
        return sum;
    }

    // Query coordinates are centered and rotated but not standardized.
    template <bool Fine>
    float
    Distance(const float* query, const uint8_t* base, const uint8_t* tail) const {
        float sum = 0;
        uint64_t dim = 0;
        for (auto [high, low] : groups_) {
            Reader prefix{base};
            Reader suffix{tail};
            for (uint32_t j = 0; j < 8; ++j, ++dim) {
                auto code = prefix.Get(high);
                if constexpr (Fine) {
                    code = (1U << high) + (code << low) + suffix.Get(low);
                }
                const float diff = query[dim] - lut_[offsets_[dim] + code];
                sum += diff * diff;
            }
        }
        return sum;
    }

private:
    struct Writer {
        uint8_t*& ptr;
        uint32_t bits{0};
        uint32_t count{0};
        void
        Put(uint32_t value, uint8_t width) {
            bits |= value << count;
            count += width;
            while (count >= 8) {
                *ptr++ = static_cast<uint8_t>(bits);
                bits >>= 8;
                count -= 8;
            }
        }
    };
    struct Reader {
        const uint8_t*& ptr;
        uint32_t bits{0};
        uint32_t count{0};
        uint32_t
        Get(uint8_t width) {
            while (count < width) {
                bits |= static_cast<uint32_t>(*ptr++) << count;
                count += 8;
            }
            const auto value = bits & ((1U << width) - 1);
            bits >>= width;
            count -= width;
            return value;
        }
    };
    PackedDistance packed_;
    std::vector<Axis> axes_;
    std::vector<std::pair<uint8_t, uint8_t>> groups_;
    std::vector<uint64_t> offsets_;
    std::vector<float> lut_;
    uint64_t base_size_{0};
    uint64_t tail_size_{0};
};

}  // namespace vsag::gdaq
