// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>

#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "tiered_rerank.h"

namespace vsag::tiered {

// The caller selects the storage backend on reload. Only the precision and
// encoded rows are part of the persisted rerank representation.
struct Snapshot {
    static constexpr uint64_t MAGIC = 0x5449455245440001ULL;

    static constexpr uint64_t WITH_OUTLIERS = 0x5449455245440002ULL;

    // Keep the original vector length and payload format in both directions.
    // Never materialize a whole disk-backed posting array during restore.
    static constexpr uint64_t CHUNK = 4ULL << 20;

    struct Writer {
        StreamWriter& stream;
        template <typename T>
        void
        operator()(const T& value) const {
            StreamWriter::WriteObj(stream, value);
        }
        template <typename T>
        void
        operator()(const std::vector<T>& vec) const {
            StreamWriter::WriteVector(stream, vec);
        }

        void
        operator()(const Postings::Disk& disk) const {
            std::vector<uint8_t> buffer;
            auto save = [&](uint64_t offset, uint64_t count, uint64_t width) {
                (*this)(count);
                const auto bytes = count * width;
                if (stream.IsForSizing()) {
                    stream.Write(nullptr, bytes);
                    return;
                }
                buffer.resize(std::min(CHUNK, bytes));
                for (uint64_t pos = 0; pos < bytes; pos += CHUNK) {
                    const auto n = std::min(CHUNK, bytes - pos);
                    Require(disk.io->ReadAt(offset + pos, n, buffer.data()));
                    stream.Write(reinterpret_cast<const char*>(buffer.data()), n);
                }
            };
            save(disk.start, disk.heads, sizeof(uint32_t));
            save(disk.MiddleStart(), disk.middle, sizeof(uint16_t));
        }
    };

    struct Reader {
        StreamReader& stream;
        uint64_t remaining;

        void
        Check(uint64_t bytes) {
            if (bytes > remaining) {
                throw VsagException(ErrorType::READ_ERROR, "truncated tiered index");
            }
            remaining -= bytes;
        }

        template <typename T>
        void
        operator()(T& value) {
            Check(sizeof(T));
            StreamReader::ReadObj(stream, value);
        }

        template <typename T>
        void
        Expect(T expected) {
            T value{};
            (*this)(value);
            Require(value == expected);
        }

        template <typename T>
        void
        operator()(std::vector<T>& vec) {
            uint64_t n = 0;
            (*this)(n);
            if (n > remaining / sizeof(T)) {
                throw VsagException(ErrorType::READ_ERROR, "invalid tiered vector size");
            }
            Check(n * sizeof(T));
            vec.resize(n);
            if (n != 0) {
                stream.Read(reinterpret_cast<char*>(vec.data()), n * sizeof(T));
            }
        }

        void
        operator()(Postings::Disk& disk) {
            std::vector<uint8_t> buffer;
            auto load = [&](uint64_t& count, uint64_t width) {
                (*this)(count);
                Require(count < Postings::NONE);
                const auto bytes = count * width;
                Check(bytes);
                buffer.resize(std::min(CHUNK, bytes));
                for (uint64_t pos = 0; pos < bytes; pos += CHUNK) {
                    const auto n = std::min(CHUNK, bytes - pos);
                    stream.Read(reinterpret_cast<char*>(buffer.data()), n);
                    disk.io->WriteAt(disk.io->Size(), buffer.data(), n);
                }
            };
            load(disk.heads, sizeof(uint32_t));
            load(disk.middle, sizeof(uint16_t));
        }
    };

    static void
    Require(bool valid) {
        if (!valid) {
            throw VsagException(ErrorType::READ_ERROR,
                                "invalid tiered snapshot or incompatible options");
        }
    }

    template <typename Archive, typename Block>
    static void
    Visit(Archive& archive, Block& p, bool with_outliers = false) {
        static_assert(sizeof(Postings::Key) == 16 && sizeof(Postings::Segment) == 28);
        archive(p.window_);
        archive(p.head_bits_);
        archive(p.tail_bits_);
        archive(p.head_cap_);
        archive(p.middle_cap_);
        archive(p.keys_);
        archive(p.segments_);
        if (p.disk_.io) {
            archive(p.disk_);
        } else {
            archive(p.heads_);
            archive(p.middle_);
        }
        archive(p.lengths_);
        archive(p.offsets_);
        archive(p.tail_);
        if (with_outliers) {
            archive(p.outlier_lists_);
            archive(p.outliers_);
        }
    }

    static void
    LoadBlock(Reader& in, Postings& p, bool extended, const std::shared_ptr<AsyncIO>& io) {
        if (io) {
            p.disk_ = {io, io->Size()};
        }
        Visit(in, p, extended);
    }

    static void
    Restore(Postings& p, uint32_t rows, const Config& config) {
        Require(rows > 0 && rows <= Postings::MAX_ROWS);
        Require(p.window_ == 4096 || p.window_ == 8192);
        if (config.adaptive && config.window_size != 0) {
            Require(p.window_ == config.window_size);
        }
        Require(p.head_bits_ >= 7 && p.head_bits_ <= 16 && p.tail_bits_ >= 2 && p.tail_bits_ <= 8);
        Require(config.adaptive || (p.head_bits_ == 7 && p.tail_bits_ == 4));
        p.adaptive_ = config.adaptive;
        p.windows_ = (rows + p.window_ - 1) / p.window_;
        Require(!p.keys_.empty() && p.keys_.front().start == 0 &&
                p.keys_.back().start == p.HeadCount() &&
                p.lengths_.size() == p.windows_ * p.segments_.size());
        // Validate the same row ordering and escapes on either backend.
        constexpr uint64_t batch = CHUNK / sizeof(uint32_t);
        std::vector<uint32_t> buffer;
        auto head_at = [&](uint64_t j) {
            if (!p.disk_.io) {
                return p.heads_[j];
            }
            if (j % batch == 0) {
                buffer.resize(std::min(batch, p.HeadCount() - j));
                Require(p.disk_.io->ReadAt(p.disk_.start + j * sizeof(uint32_t),
                                           buffer.size() * sizeof(uint32_t),
                                           reinterpret_cast<uint8_t*>(buffer.data())));
            }
            return buffer[j % batch];
        };
        uint64_t lists = 0;
        uint64_t extra = 0;
        for (uint64_t i = 0; i + 1 < p.keys_.size(); ++i) {
            const auto& key = p.keys_[i];
            const auto end = p.keys_[i + 1].start;
            Require(key.start < end && end <= p.HeadCount() && std::isfinite(key.scale) &&
                    key.scale >= 0 && (i == 0 || key.term > p.keys_[i - 1].term));
            const bool exceptional = key.index != Postings::NONE && key.index >= p.segments_.size();
            const auto first = extra;
            if (exceptional) {
                Require(config.adaptive && key.index == p.segments_.size() + lists &&
                        lists < p.outlier_lists_.size());
                const auto& list = p.outlier_lists_[lists++];
                Require(list.start == extra &&
                        (list.segment == Postings::NONE || list.segment < p.segments_.size()));
            }
            // A cursor advances by window and never revisits an earlier row.
            uint32_t next_row = 0;
            for (auto j = key.start; j < end; ++j) {
                const auto code = head_at(j);
                const auto row = code >> p.head_bits_;
                Require(row >= next_row && row < rows);
                if ((code & ((1U << p.head_bits_) - 1)) == 0) {
                    Require(exceptional && extra < p.outliers_.size());
                    const auto weight = p.outliers_[extra++];
                    Require(weight != 0 && std::isfinite(WeightProfile::Decode(weight)));
                }
                next_row = row + 1;
            }
            Require(!exceptional || (extra > first && extra - first < end - key.start));
        }
        Require(lists == p.outlier_lists_.size() && extra == p.outliers_.size());
        uint64_t total = 0;
        auto counts = p.lengths_.begin();
        for (const auto& s : p.segments_) {
            Require(s.size > 0 && s.start == total &&
                    (s.tag == Postings::NONE || s.tag < (1U << (16 - p.tail_bits_))));
            Require(std::isfinite(s.scale) && std::isfinite(s.bias) &&
                    std::isfinite(s.tail_scale) && std::isfinite(s.tail_bias));
            auto end = counts + p.windows_;
            total = std::accumulate(counts, end, total);
            Require(total == uint64_t(s.start) + s.size);
            counts = end;
        }
        Require(total == p.MiddleCount());
        if (!p.offsets_.empty()) {
            Require(p.offsets_.size() == uint64_t(rows) + 1 && p.offsets_.front() == 0 &&
                    p.offsets_.back() == p.tail_.size() &&
                    std::is_sorted(p.offsets_.begin(), p.offsets_.end()));
        } else {
            Require(p.tail_.empty());
            for (const auto& s : p.segments_) {
                Require(s.tag == Postings::NONE);
            }
        }
    }

    static void
    SaveFloats(Writer& out, const FloatReranker& rank) {
        out(rank.offsets_.words_);
        out(rank.offsets_.wraps_);
        std::visit([&](const auto& io) { io.Serialize(out.stream); }, rank.io_);
    }

    static void
    LoadFloats(Reader& in, FloatReranker& rank, uint64_t rows, uint64_t room) {
        auto& offsets = rank.offsets_;
        in(offsets.words_);
        in(offsets.wraps_);
        uint64_t bytes = 0;
        in(bytes);
        in.Check(bytes);
        const auto* memory = std::get_if<MemoryIO>(&rank.io_);
        const uint64_t resident = memory != nullptr ? bytes : 0;
        const bool fits = offsets.Bytes() <= room && resident <= room - offsets.Bytes();
        CHECK_ARGUMENT(fits, "index exceeds memory_budget");
        Require(offsets.words_.size() == rows + 1 && offsets.words_.front() == 0 &&
                std::is_sorted(offsets.wraps_.begin(), offsets.wraps_.end()) &&
                (offsets.wraps_.empty() || offsets.wraps_.front() > 0) &&
                offsets.At(static_cast<uint32_t>(rows)) == bytes);
        uint64_t previous = 0;
        for (uint64_t i = 1; i <= rows; ++i) {
            const auto value = offsets.At(static_cast<uint32_t>(i));
            Require(value > previous && value - previous <= UINT32_MAX);
            previous = value;
        }
        std::visit([&](auto& io) { io.DeserializePayload(in.stream, bytes); }, rank.io_);
        if (memory != nullptr) {
            // Validate once before exposing direct pointers to concurrent searches.
            const auto* data = memory->GetReadOnlyRawData();
            previous = 0;
            for (uint64_t i = 1; i <= rows; ++i) {
                const auto end = offsets.At(static_cast<uint32_t>(i));
                Require(rank.valid_row(data + previous, end - previous));
                previous = end;
            }
        }
    }
};
}  // namespace vsag::tiered
