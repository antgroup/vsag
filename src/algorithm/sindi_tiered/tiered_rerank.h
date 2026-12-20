// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "io/async_io/async_io.h"
#include "io/memory_io/memory_io.h"
#include "quantization/sparse_quantization/sparse_quantizer.h"
#include "tiered_postings.h"
#include "utils/prefetch.h"

namespace vsag::tiered {

inline constexpr uint32_t RERANK_BATCH = 256;

template <typename Score>
void
score_batches(std::span<Hit> hits, Scratch& work, Score score) {
    while (!hits.empty()) {
        work.CheckDeadline();
        auto batch = hits.first(std::min<uint64_t>(hits.size(), RERANK_BATCH));
        score(batch);
        hits = hits.subspan(batch.size());
    }
}

// One 32-bit word per row. SparseQuantizer pads both formats to four bytes.
// Store the row of each wrap so even a >16 GiB payload needs no reverse label map.
class RowOffsets {
    friend struct Snapshot;

public:
    void
    Reserve(uint64_t rows) {
        words_.reserve(rows + 1);
        words_.push_back(0);
    }

    void
    Append(uint64_t end) {
        if ((end >> 34) > wraps_.size()) {
            wraps_.push_back(static_cast<uint32_t>(words_.size()));
        }
        words_.push_back(static_cast<uint32_t>(end >> 2));
    }

    [[nodiscard]] uint64_t
    At(uint32_t i) const {
        const uint64_t upper = std::upper_bound(wraps_.begin(), wraps_.end(), i) - wraps_.begin();
        return (upper << 34) | (uint64_t(words_[i]) << 2);
    }

    [[nodiscard]] uint64_t
    Bytes() const {
        return (words_.capacity() + wraps_.capacity()) * sizeof(uint32_t);
    }

private:
    std::vector<uint32_t> words_;
    std::vector<uint32_t> wraps_;
};

// Reserve the caller's scratch name exclusively. An existing file is never
// truncated, and failed builds release their scratch file as well.
class Backing {
public:
    explicit Backing(const std::string& path) : path_(std::filesystem::absolute(path)) {
        int fd = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "rerank_io.file_path must be a new writable file");
        }
        struct stat file{};
        const bool ok = ::fstat(fd, &file) == 0;
        ::close(fd);
        if (!ok) {
            throw VsagException(ErrorType::INTERNAL_ERROR, "cannot identify rerank file");
        }
        device_ = file.st_dev;
        inode_ = file.st_ino;
    }
    [[nodiscard]] const std::filesystem::path&
    Path() const {
        return path_;
    }
    ~Backing() {
        struct stat file{};
        if (::lstat(path_.c_str(), &file) == 0 && file.st_dev == device_ && file.st_ino == inode_) {
            (void)::unlink(path_.c_str());
        }
    }
    Backing(const Backing&) = delete;
    Backing&
    operator=(const Backing&) = delete;

private:
    std::filesystem::path path_;
    dev_t device_;
    ino_t inode_;
};

// Both backends store the same packed rows. Only resident payloads count against
// the posting budget, and only disk reads need a gather buffer.
class FloatReranker {
    friend struct Snapshot;
    using IO = std::variant<MemoryIO, AsyncIO>;

public:
    FloatReranker(const std::string& path, bool fp16, const IndexCommonParam& common)
        : io_(path.empty() ? IO(std::in_place_type<MemoryIO>, common.allocator_.get())
                           : IO(std::in_place_type<AsyncIO>,
                                backing_.emplace(path).Path().string(),
                                common.allocator_.get())) {
        auto param = std::make_shared<SparseQuantizerParameter>();
        if (fp16) {
            param->value_type = SparseQuantizerValueType::FP16;
        }
        quantizer_ = std::make_shared<SparseQuantizer<>>(param, common);
    }

    uint64_t
    Plan(const SparseVector* vectors, uint32_t rows) {
        offsets_.Reserve(rows);
        uint64_t end = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            const auto len = quantizer_->GetCodeSizeByLength(vectors[i].len_);
            if (len > UINT32_MAX) {
                throw std::invalid_argument("sparse rerank row is too long");
            }
            end += len;
            offsets_.Append(end);
        }
        // Keep the same metadata allowance when switching storage backends.
        const auto metadata = (uint64_t(rows) + 1) * sizeof(uint32_t) + 4096;
        return std::max(metadata, Bytes()) + (backing_ ? 0 : end);
    }

    void
    Build(const SparseVector* vectors, uint32_t rows) {
        const auto bytes = offsets_.At(rows);
        if (auto* memory = std::get_if<MemoryIO>(&io_)) {
            memory->Resize(bytes);
        }
        // AsyncIO synchronizes each write. Pack multiple rows into a write.
        constexpr uint64_t batch = 8ULL << 20;
        std::vector<uint8_t> buf;
        buf.reserve(std::min(batch, bytes));
        uint64_t start = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            const auto end = offsets_.At(i + 1);
            const auto pos = buf.size();
            buf.resize(end - start);
            if (!quantizer_->EncodeOneImpl(reinterpret_cast<const float*>(&vectors[i]),
                                           buf.data() + pos)) {
                throw std::runtime_error("sparse vector encoding failed");
            }
            if (buf.size() >= batch || end == bytes) {
                std::visit([&](auto& io) { io.WriteAt(start, buf.data(), buf.size()); }, io_);
                start = end;
                buf.clear();
            }
        }
    }

    void
    Score(const SparseVector& query, std::vector<Hit>& hits, Scratch& work) const {
        auto computer = quantizer_->FactoryComputer();
        computer->SetQuery(reinterpret_cast<const float*>(&query));
        auto score = [&](Hit& hit, const uint8_t* code) {
            float distance;
            computer->ComputeDist(code, &distance);
            hit.score = -distance;
        };
        if (const auto* memory = std::get_if<MemoryIO>(&io_)) {
            const auto* data = memory->GetReadOnlyRawData();
            score_batches(hits, work, [&](std::span<Hit> batch) {
                constexpr uint64_t lookahead = 6;
                for (uint64_t i = 0; i < batch.size(); ++i) {
                    if (i + lookahead < batch.size()) {
                        const auto row = batch[i + lookahead].row;
                        const auto start = offsets_.At(row);
                        PrefetchLines(data + start, offsets_.At(row + 1) - start);
                    }
                    score(batch[i], data + offsets_.At(batch[i].row));
                }
            });
            return;
        }
        const auto& disk = std::get<AsyncIO>(io_);
        std::vector<uint8_t> codes;
        std::array<uint64_t, RERANK_BATCH> starts;
        std::array<uint64_t, RERANK_BATCH> sizes;
        score_batches(hits, work, [&](std::span<Hit> batch) {
            const auto n = batch.size();
            uint64_t bytes = 0;
            for (uint32_t j = 0; j < n; ++j) {
                const auto row = batch[j].row;
                starts[j] = offsets_.At(row);
                sizes[j] = offsets_.At(row + 1) - starts[j];
                bytes += sizes[j];
            }
            codes.resize(bytes);
            if (!disk.MultiRead(codes.data(), sizes.data(), starts.data(), n)) {
                throw std::runtime_error("rerank batch read failed");
            }
            auto* p = codes.data();
            for (uint32_t j = 0; j < n; ++j) {
                if (!valid_row(p, sizes[j])) {
                    throw std::runtime_error("invalid rerank row size");
                }
                score(batch[j], p);
                p += sizes[j];
            }
        });
    }

    [[nodiscard]] uint64_t
    Bytes() const {
        // PosixFileBackend reports logical file bytes, accounted separately below.
        const auto* memory = std::get_if<MemoryIO>(&io_);
        return offsets_.Bytes() + sizeof(FloatReranker) + sizeof(SparseQuantizer<>) +
               (memory != nullptr ? memory->Size() : 0);
    }
    [[nodiscard]] uint64_t
    DiskBytes() const {
        return backing_ ? std::get<AsyncIO>(io_).Size() : 0;
    }

private:
    [[nodiscard]] bool
    valid_row(const uint8_t* code, uint64_t bytes) const {
        uint32_t count = 0;
        std::memcpy(&count, code, sizeof(count));
        return quantizer_->GetCodeSizeByLength(count) == bytes;
    }

    std::optional<Backing> backing_;
    IO io_;
    std::shared_ptr<SparseQuantizer<>> quantizer_;
    RowOffsets offsets_;
};

}  // namespace vsag::tiered
