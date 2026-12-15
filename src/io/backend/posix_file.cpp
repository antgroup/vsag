// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "io/backend/posix_file.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <filesystem>
#include <system_error>
#include <utility>

#include "fmt/format.h"
#include "io/common/io_syscall.h"
#include "vsag_exception.h"

namespace vsag {

namespace {

[[noreturn]] void
throw_file_error(const char* operation, const std::string& path) {
    const int saved_errno = errno;
    throw VsagException(
        ErrorType::INTERNAL_ERROR,
        fmt::format("{} file {} failed (errno={}): {}",
                    operation,
                    path,
                    saved_errno,
                    std::error_code(saved_errno, std::system_category()).message()));
}

[[noreturn]] void
throw_filesystem_error(const char* operation,
                       const std::string& path,
                       const std::error_code& error) {
    throw VsagException(
        ErrorType::INTERNAL_ERROR,
        fmt::format(
            "{} file {} failed (error={}): {}", operation, path, error.value(), error.message()));
}

// Query the open file, since two indexes in one process can live on different mounts.
uint32_t
query_direct_read_alignment(int fd) {
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(AT_EMPTY_PATH)
    struct statx info{};
    if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &info) == 0 and
        (info.stx_mask & STATX_DIOALIGN) != 0 and std::has_single_bit(info.stx_dio_mem_align) and
        std::has_single_bit(info.stx_dio_offset_align)) {
        return std::max(info.stx_dio_mem_align, info.stx_dio_offset_align);
    }
#else
    (void)fd;
#endif
    return 0;
}

}  // namespace

FileOwnership
OwnershipForPath(const std::string& path) {
    std::error_code error;
    const auto status = std::filesystem::status(path, error);
    if (error and error != std::errc::no_such_file_or_directory) {
        throw_filesystem_error("inspect", path, error);
    }
    return std::filesystem::exists(status) ? FileOwnership::Keep : FileOwnership::DeleteOnClose;
}

PosixFile::PosixFile(FileOpenOptions options) : options_(std::move(options)) {
    std::error_code error;
    const auto status = std::filesystem::status(options_.path, error);
    if (error and error != std::errc::no_such_file_or_directory) {
        throw_filesystem_error("inspect", options_.path, error);
    }
    if (std::filesystem::is_directory(status)) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            fmt::format("{} is a directory", options_.path));
    }

    int common_flags = O_RDWR | (options_.create ? O_CREAT : 0);
    int read_flags = common_flags;
#ifdef O_DIRECT
    if (options_.direct_read) {
        read_flags |= O_DIRECT;
    }
#else
    if (options_.direct_read) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "direct file reads are unsupported on this platform");
    }
#endif
    read_fd_ = open(options_.path.c_str(), read_flags, 0644);
    if (read_fd_ < 0) {
        throw_file_error("open", options_.path);
    }

    try {
        if (options_.separate_read_write_fd) {
            write_fd_ = open(options_.path.c_str(), common_flags, 0644);
            if (write_fd_ < 0) {
                throw_file_error("open write descriptor for", options_.path);
            }
        } else {
            write_fd_ = read_fd_;
        }

        struct stat file_stat{};
        if (fstat(write_fd_, &file_stat) != 0) {
            throw_file_error("fstat", options_.path);
        }
        size_ = static_cast<uint64_t>(file_stat.st_size);
        if (options_.direct_read) {
            const auto alignment = query_direct_read_alignment(read_fd_);
            direct_read_alignment_.store(alignment, std::memory_order_relaxed);
            if (alignment == 0 and size_ != 0) {
                probe_direct_read_alignment();
            }
        }
    } catch (...) {
        CleanupFailedConstruction();
        throw;
    }
}

void
PosixFile::probe_direct_read_alignment() {
    // Older kernels do not report STATX_DIOALIGN. Exercise both a 512-byte
    // transfer and an address aligned to exactly 512, never an empty file.
    // st_blksize describes preferred I/O size, not the direct I/O constraint.
    alignas(4096) uint8_t probe[1024];
    const int saved_errno = errno;
    ssize_t result;
    do {
        result = IOSyscall::PRead(read_fd_, probe + 512, 512, size_ > 512 ? 512 : 0);
    } while (result < 0 and errno == EINTR);
    if (result < 0 and errno != EINVAL) {
        throw_file_error("probe direct read alignment for", options_.path);
    }
    errno = saved_errno;
    direct_read_alignment_.store(result > 0 ? 512 : 4096, std::memory_order_relaxed);
}

PosixFile::~PosixFile() {
    if (write_fd_ >= 0 and write_fd_ != read_fd_) {
        (void)close(write_fd_);
    }
    if (read_fd_ >= 0) {
        (void)close(read_fd_);
    }
    if (options_.ownership == FileOwnership::DeleteOnClose) {
        std::error_code ignored;
        std::filesystem::remove(options_.path, ignored);
    }
}

void
PosixFile::Truncate(uint64_t size) {
    if (IOSyscall::FTruncate(write_fd_, size) != 0) {
        throw_file_error("ftruncate", options_.path);
    }
    size_ = size;
}

void
PosixFile::CleanupFailedConstruction() noexcept {
    if (write_fd_ >= 0 and write_fd_ != read_fd_) {
        (void)close(write_fd_);
    }
    if (read_fd_ >= 0) {
        (void)close(read_fd_);
    }
    write_fd_ = -1;
    read_fd_ = -1;
    if (options_.ownership == FileOwnership::DeleteOnClose) {
        std::error_code ignored;
        std::filesystem::remove(options_.path, ignored);
    }
}

}  // namespace vsag
