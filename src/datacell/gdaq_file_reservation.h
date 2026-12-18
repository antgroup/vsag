// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <filesystem>
#include <string>

#include "vsag_exception.h"

namespace vsag {
// AsyncIO sees the reserved file as pre-existing and therefore keeps it. Own
// the exclusive creation here, including failures during construction or Load.
class GDAQFileReservation final {
public:
    explicit GDAQFileReservation(const std::string& path)
        : path_(std::filesystem::absolute(path)),
          fd_(::open(path_.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600)) {
        if (fd_ < 0) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "GDAQ storage requires a new writable file");
        }
    }

    GDAQFileReservation(const GDAQFileReservation&) = delete;
    GDAQFileReservation&
    operator=(const GDAQFileReservation&) = delete;

    ~GDAQFileReservation() {
        // Pin the inode until after unlink. Never follow a replacement symlink
        // or remove a different file installed at the original path.
        struct stat owned{};
        struct stat current{};
        if (::fstat(fd_, &owned) == 0 && ::lstat(path_.c_str(), &current) == 0 &&
            owned.st_dev == current.st_dev && owned.st_ino == current.st_ino) {
            (void)::unlink(path_.c_str());
        }
        (void)::close(fd_);
    }

private:
    std::filesystem::path path_;
    int fd_;
};

}  // namespace vsag
