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
#include <span>
#include <string>
#include <vector>

#include "io/async_io/async_io.h"
#include "quantization/sparse_quantization/sparse_quantizer.h"
#include "tiered_postings.h"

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

// The disk format stores one packed offset per row, not a second copy of its length.
// Keep the format here and delegate encoding, batched reads and payload I/O to VSAG.
class DiskReranker {
    friend struct Snapshot;

public:
    DiskReranker(const std::string& path, bool fp16, const IndexCommonParam& common)
        : backing_(path), io_(backing_.Path().string(), common.allocator_.get()) {
        auto param = std::make_shared<SparseQuantizerParameter>();
        if (fp16) {
            param->value_type = SparseQuantizerValueType::FP16;
        }
        quantizer_ = std::make_shared<SparseQuantizer<>>(param, common);
    }

    void
    Build(const SparseVector* vectors, uint64_t rows) {
        offsets_.Reserve(rows);
        // AsyncIO synchronizes each write. Pack multiple rows into a write.
        constexpr uint64_t batch = 8ULL << 20;
        std::vector<uint8_t> buf;
        buf.reserve(batch);
        uint64_t end = 0;
        for (uint64_t i = 0; i < rows; ++i) {
            const auto& v = vectors[i];
            const auto len = quantizer_->GetCodeSizeByLength(v.len_);
            if (len > UINT32_MAX) {
                throw std::invalid_argument("sparse rerank row is too long");
            }
            if (!buf.empty() && buf.size() + len > batch) {
                io_.WriteAt(io_.Size(), buf.data(), buf.size());
                buf.clear();
            }
            const auto pos = buf.size();
            buf.resize(pos + len);
            if (!quantizer_->EncodeOneImpl(reinterpret_cast<const float*>(&v), buf.data() + pos)) {
                throw std::runtime_error("sparse vector encoding failed");
            }
            end += len;
            offsets_.Append(end);
        }
        if (!buf.empty()) {
            io_.WriteAt(io_.Size(), buf.data(), buf.size());
        }
    }

    void
    Score(const SparseVector& query, std::vector<Hit>& hits, Scratch& work) const {
        auto computer = quantizer_->FactoryComputer();
        computer->SetQuery(reinterpret_cast<const float*>(&query));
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
            if (!io_.MultiRead(codes.data(), sizes.data(), starts.data(), n)) {
                throw std::runtime_error("rerank batch read failed");
            }
            auto* p = codes.data();
            for (uint32_t j = 0; j < n; ++j) {
                uint32_t count = 0;
                std::memcpy(&count, p, sizeof(count));
                if (quantizer_->GetCodeSizeByLength(count) != sizes[j]) {
                    throw std::runtime_error("invalid rerank row size");
                }
                float distance;
                computer->ComputeDist(p, &distance);
                batch[j].score = -distance;
                p += sizes[j];
            }
        });
    }

    [[nodiscard]] uint64_t
    Bytes() const {
        // PosixFileBackend reports logical file bytes, accounted separately below.
        return offsets_.Bytes() + sizeof(DiskReranker) + sizeof(SparseQuantizer<>);
    }
    [[nodiscard]] uint64_t
    DiskBytes() const {
        return io_.Size();
    }

private:
    Backing backing_;
    AsyncIO io_;
    std::shared_ptr<SparseQuantizer<>> quantizer_;
    RowOffsets offsets_;
};

}  // namespace vsag::tiered
