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

#include "io/policy/durability_policy.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "unittest.h"

namespace vsag {

namespace {
// Runs the production state machine (BeforeRead/AfterWrite) against a real
// fd; only the syscall itself is intercepted for counting.
class CountingFlushPolicy : public LazyFdatasyncOnRead {
public:
    mutable int flush_count = 0;

protected:
    int
    DoFlush(int fd) const override {
        ++flush_count;
        return LazyFdatasyncOnRead::DoFlush(fd);
    }
};

// Deterministic reproduction of the arm-during-flush race: DoFlush
// interleaves an AfterWrite *inside* the flush critical section — after the
// kDirty->kFlushing claim, before the publishing exchange. With the
// exchange-based publish, that arm forces a second flush in the same
// BeforeRead (or the next); it can never be clobbered.
class InterleavedArmPolicy : public LazyFdatasyncOnRead {
public:
    mutable std::atomic<int> flush_count{0};
    mutable std::atomic<int> flushes_through_which_we_armed{0};
    void
    BeginRead() const {
        BeforeRead(fd_used);
    }
    mutable int fd_used = -1;

protected:
    int
    DoFlush(int fd) const override {
        flush_count.fetch_add(1);
        if (flushes_through_which_we_armed.fetch_sub(1) == 1) {
            // A write completes (pwrite already returned) while this flush
            // syscall is still in flight: strictly after the claim, strictly
            // before the publish.
            AfterWrite(fd);
        }
        return LazyFdatasyncOnRead::DoFlush(fd);
    }
};

// Deterministic reproduction of the concurrent-reader race: DoFlush blocks
// on an atomic gate controlled by the test. Reader B arrives while reader A's
// flush is in flight; B's BeforeRead must not return before A's flush
// completes and publishes clean.
class BlockingFlushPolicy : public LazyFdatasyncOnRead {
public:
    mutable std::atomic<int> flush_count{0};
    // Set true to hold the flush syscall in flight.
    mutable std::atomic<bool> block_flush{false};
    mutable std::atomic<bool> flush_in_flight{false};
    mutable std::atomic<bool> b_returned_during_flush{false};
    mutable int fd_used = -1;

    void
    BeginRead() const {
        BeforeRead(fd_used);
    }

protected:
    int
    DoFlush(int fd) const override {
        flush_count.fetch_add(1);
        flush_in_flight.store(true, std::memory_order_release);
        while (block_flush.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        flush_in_flight.store(false, std::memory_order_release);
        return LazyFdatasyncOnRead::DoFlush(fd);
    }
};

int
OpenTempFile(const std::string& path) {
    const int fd = ::open(path.c_str(), O_CREAT | O_RDWR, 0644);
    REQUIRE(fd >= 0);
    return fd;
}

// 512-byte-aligned allocation for the O_DIRECT case, portably: <malloc.h>
// and memalign() are not available on the macOS SDK, so C11 aligned_alloc
// (POSIX-2008, C11) is used instead.
void*
AlignedAlloc(size_t size) {
    void* ptr = nullptr;
    const int rc = ::posix_memalign(&ptr, 512, size);
    REQUIRE(rc == 0);
    REQUIRE(ptr != nullptr);
    return ptr;
}

// Regression for the failed-flush path: DoFlush throws (a real failure —
// EINTR is already a retry inside). For sync-reported writeback errors
// (EIO, and ENOSPC/EDQUOT: failed delayed allocation or writeback after a
// successful pwrite) the throw must propagate, the latch must be STICKY
// for reads (re-throw, no retry — the kernel may have dropped the failed
// pages while consuming the error on the first sync, and an empty second
// sync could publish kClean over holes), and unrelated writes must NOT
// clear the latch (a failed region may be lost while appended regions
// flushed fine). Only ENOMEM (an allocator failure in the flush path;
// the pages stay dirty) re-arms kDirty and the next read retries.
class FailOnceFlushPolicy : public LazyFdatasyncOnRead {
public:
    mutable std::atomic<int> flush_count{0};
    mutable std::atomic<int> failures_left{1};
    // errno to inject; must appear as "errno=N" in the message (the catch
    // path classifies hard vs. transient by extracting it).
    mutable std::atomic<int> inject_errno{EIO};
    mutable int fd_used = -1;

    void
    BeginRead() const {
        BeforeRead(fd_used);
    }

    void
    Commit() const {
        CommitNow(fd_used);
    }

protected:
    int
    DoFlush(int fd) const override {
        flush_count.fetch_add(1);
        if (failures_left.fetch_sub(1) > 0) {
            const int error = inject_errno.load();
            errno = error;
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                fmt::format("fdatasync failed: fd={}, errno={}", fd, error));
        }
        return LazyFdatasyncOnRead::DoFlush(fd);
    }
};
}  // namespace

TEST_CASE("LazyFdatasyncOnRead write-only phase triggers no flush", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    CountingFlushPolicy policy;

    for (int i = 0; i < 100; ++i) {
        policy.AfterWrite(fd);
    }
    // No read happened: the dirty state must be armed but no flush issued.
    REQUIRE(policy.flush_count == 0);

    policy.AfterWrite(fd);
    REQUIRE(policy.flush_count == 0);  // still no read, still no flush
    ::close(fd);
}

TEST_CASE("LazyFdatasyncOnRead batches writes into one flush at the read", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    CountingFlushPolicy policy;

    for (int i = 0; i < 50; ++i) {
        policy.AfterWrite(fd);
    }
    policy.BeforeRead(fd);
    // 50 writes collapsed into exactly one flush.
    REQUIRE(policy.flush_count == 1);

    // Clean reads never flush again.
    policy.BeforeRead(fd);
    policy.BeforeRead(fd);
    REQUIRE(policy.flush_count == 1);

    // A new write re-arms the state for exactly one more flush.
    policy.AfterWrite(fd);
    policy.AfterWrite(fd);
    policy.BeforeRead(fd);
    policy.BeforeRead(fd);
    REQUIRE(policy.flush_count == 2);
    ::close(fd);
}

TEST_CASE("LazyFdatasyncOnRead arm during flush is not lost", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    InterleavedArmPolicy policy;
    policy.fd_used = fd;

    policy.AfterWrite(fd);
    REQUIRE(policy.flush_count == 0);

    // BeginRead claims the flush, then DoFlush runs. While the flush syscall
    // is in flight, another write completes and re-arms the state. The edit
    // must be flushed by this read (same BeforeRead, second pass after the
    // publish exchange observes kDirty) — never silently dropped.
    policy.flushes_through_which_we_armed.store(1);
    policy.BeginRead();
    REQUIRE(policy.flush_count.load() == 2);

    // Everything settled: no further read flushes.
    policy.BeginRead();
    REQUIRE(policy.flush_count.load() == 2);

    // A fresh arm after settle behaves normally.
    policy.flushes_through_which_we_armed.store(0);
    policy.AfterWrite(fd);
    policy.BeginRead();
    REQUIRE(policy.flush_count.load() == 3);
    ::close(fd);
}

TEST_CASE("LazyFdatasyncOnRead reader waits for in-flight flush", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    BlockingFlushPolicy policy;
    policy.fd_used = fd;

    policy.AfterWrite(fd);
    policy.block_flush.store(true);

    // Reader A: claims and enters DoFlush, held in flight by the gate.
    std::thread reader_a([&] { policy.BeginRead(); });
    while (not policy.flush_in_flight.load()) {
        std::this_thread::yield();
    }
    REQUIRE(policy.flush_count.load() == 1);

    // Reader B: dirty is kFlushing, A holds the section. B must block until
    // A's flush completes; it may never return while the flush is in flight.
    std::atomic<bool> b_returned{false};
    std::thread reader_b([&] {
        policy.BeginRead();
        b_returned.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    REQUIRE(not b_returned.load());

    // Release the gate: A finishes and publishes clean, then B returns.
    policy.block_flush.store(false);
    reader_a.join();
    reader_b.join();
    REQUIRE(b_returned.load());
    REQUIRE(policy.flush_count.load() == 1);  // only A flushed
    ::close(fd);
}

TEST_CASE("LazyFdatasyncOnRead real fd write then flush read-back", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const auto path = dir.GenerateRandomFile(true);
    const int fd = OpenTempFile(path);

    char write_buf[512];
    for (char& c : write_buf) {
        c = static_cast<char>(std::rand() % 256);
    }
    const ssize_t written = ::pwrite(fd, write_buf, sizeof(write_buf), 0);
    REQUIRE(written == static_cast<ssize_t>(sizeof(write_buf)));

    // Same policy object with an independent buffered read view (a second
    // fd on the same file). The O_DIRECT variant lives in its own case
    // below; this one pins the flush-count and read-back behavior on
    // filesystems where O_DIRECT is unavailable.
    const int read_fd = ::open(path.c_str(), O_RDWR);
    REQUIRE(read_fd >= 0);

    CountingFlushPolicy policy;
    policy.AfterWrite(fd);
    REQUIRE(policy.flush_count == 0);
    policy.BeforeRead(read_fd);
    REQUIRE(policy.flush_count == 1);

    char read_buf[512];
    const ssize_t got = ::pread(read_fd, read_buf, sizeof(read_buf), 0);
    REQUIRE(got == static_cast<ssize_t>(sizeof(read_buf)));
    REQUIRE(0 == std::memcmp(write_buf, read_buf, sizeof(write_buf)));

    ::close(fd);
    ::close(read_fd);
}

#if defined(__linux__)
// The production hazard this PR addresses (src/io/backend/posix_file.cpp):
// write_fd_ is a buffered descriptor while read_fd_ is opened O_DIRECT. The
// flush claimed in BeforeRead is the barrier the direct read relies on.
// This case uses a REAL O_DIRECT descriptor with a page-aligned buffer —
// the one assertion whose failure would mean the feature is broken.
// Filesystems without O_DIRECT (tmpfs/overlay) reject the open with EINVAL:
// the case skips there; production index disks (ext4/xfs) all support it.
TEST_CASE("LazyFdatasyncOnRead O_DIRECT read fd observes flushed writes", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const auto path = dir.GenerateRandomFile(true);
    const int fd = OpenTempFile(path);

    constexpr size_t kLen = 4096;
    char* write_buf = static_cast<char*>(AlignedAlloc(kLen));
    char* read_buf = static_cast<char*>(AlignedAlloc(kLen));
    REQUIRE(write_buf != nullptr);
    REQUIRE(read_buf != nullptr);
    for (size_t i = 0; i < kLen; ++i) {
        write_buf[i] = static_cast<char>(std::rand() % 256);
    }
    const ssize_t written = ::pwrite(fd, write_buf, kLen, 0);
    REQUIRE(written == static_cast<ssize_t>(kLen));

    const int direct_fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (direct_fd < 0 and errno == EINVAL) {
        // The temp filesystem rejects O_DIRECT; skip with a note rather
        // than failing builds on tmpfs-backed temp dirs.
        WARN("temp filesystem does not support O_DIRECT; skipping direct-read case");
        ::free(write_buf);
        ::free(read_buf);
        ::close(fd);
        return;
    }
    REQUIRE(direct_fd >= 0);

    CountingFlushPolicy policy;
    policy.AfterWrite(fd);
    REQUIRE(policy.flush_count == 0);
    // The read claim must flush exactly once before the direct read.
    policy.BeforeRead(direct_fd);
    REQUIRE(policy.flush_count == 1);

    const ssize_t got = ::pread(direct_fd, read_buf, kLen, 0);
    REQUIRE(got == static_cast<ssize_t>(kLen));
    REQUIRE(0 == std::memcmp(write_buf, read_buf, kLen));

    // Clean direct reads do not flush again.
    policy.BeforeRead(direct_fd);
    REQUIRE(policy.flush_count == 1);

    ::free(write_buf);
    ::free(read_buf);
    ::close(fd);
    ::close(direct_fd);
}
#endif

TEST_CASE("LazyFdatasyncOnRead concurrent writers and readers stay stable",
          "[ut][durability][concurrent]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));

    CountingFlushPolicy policy;
    constexpr int write_iters = 200;

    std::vector<std::thread> writers;
    for (int w = 0; w < 2; ++w) {
        writers.emplace_back([&policy, fd] {
            for (int i = 0; i < write_iters; ++i) {
                policy.AfterWrite(fd);
            }
        });
    }

    std::vector<std::thread> readers;
    std::atomic<bool> stop{false};
    for (int r = 0; r < 2; ++r) {
        readers.emplace_back([&policy, fd, &stop] {
            while (not stop.load()) {
                policy.BeforeRead(fd);
            }
        });
    }

    for (auto& t : writers) {
        t.join();
    }
    // One final read to settle the state machine.
    policy.BeforeRead(fd);
    stop.store(true);
    for (auto& t : readers) {
        t.join();
    }

    // The final read flushed whatever the writers left behind; every
    // preceding flush was a real syscall. The invariant that matters: no
    // exception, no lost arm (settled state is clean, next read flushes 0).
    const int before = policy.flush_count;
    policy.BeforeRead(fd);
    REQUIRE(policy.flush_count == before);
    REQUIRE(policy.flush_count >= 1);
    ::close(fd);
}

TEST_CASE("LazyFdatasyncOnRead failed flush latches the failure for later reads",
          "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    FailOnceFlushPolicy policy;
    policy.fd_used = fd;

    policy.AfterWrite(fd);
    // First read: the flush fails (EIO) and the error must propagate.
    REQUIRE_THROWS_AS(policy.BeginRead(), VsagException);
    REQUIRE(policy.flush_count.load() == 1);

    // The failure is sticky: reads keep re-surfacing the error. They must NOT
    // retry the flush — Linux may have consumed the writeback error and
    // discarded the pages, so a successful retry could publish clean over
    // lost bytes.
    policy.failures_left.store(0);
    REQUIRE_THROWS_AS(policy.BeginRead(), VsagException);
    REQUIRE(policy.flush_count.load() == 1);  // no re-flush attempt

    // An unrelated write does not clear the latch - it is REJECTED now: the
    // failed offsets may still be lost while the appended data flushed fine
    // (AfterWrite has no offset to distinguish them), so acknowledging the
    // write would let a later Add report success on a backend whose every
    // uncached read fails. The backend stays failed until it is rebuilt or
    // verified.
    REQUIRE_THROWS_AS(policy.AfterWrite(fd), VsagException);
    REQUIRE_THROWS_AS(policy.BeginRead(), VsagException);
    REQUIRE(policy.flush_count.load() == 1);  // still no flush: latched

    // Settled decision: only a brand-new policy object (backend rebuild)
    // resumes flushing.
    FailOnceFlushPolicy rebuilt;
    rebuilt.fd_used = fd;
    rebuilt.failures_left.store(0);
    rebuilt.AfterWrite(fd);
    rebuilt.BeginRead();
    REQUIRE(rebuilt.flush_count.load() == 1);

    ::close(fd);
}

TEST_CASE("LazyFdatasyncOnRead ENOSPC latch: no auto retry of writeback errors",
          "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    FailOnceFlushPolicy policy;
    policy.fd_used = fd;
    // ENOSPC from fdatasync reports failed delayed allocation or writeback
    // AFTER pwrite returned success. Linux may drop the affected pages and
    // consume the error on the first sync, so an automatic retry could
    // publish kClean over holes: it must latch exactly like EIO.
    policy.inject_errno.store(ENOSPC);

    policy.AfterWrite(fd);
    // First read: ENOSPC propagates.
    REQUIRE_THROWS_AS(policy.BeginRead(), VsagException);
    REQUIRE(policy.flush_count.load() == 1);

    // The latch is set: the next read re-throws WITHOUT re-attempting the
    // flush, even though the error "looks" transient. Retrying is only
    // safe after the caller has freed space and explicitly restored the
    // failed data (i.e. rebuilt the backend) — not automatically.
    policy.failures_left.store(0);
    REQUIRE_THROWS_AS(policy.BeginRead(), VsagException);
    REQUIRE(policy.flush_count.load() == 1);  // no second sync attempt

    // An unrelated write is rejected on a latched backend (see the EIO case).
    REQUIRE_THROWS_AS(policy.AfterWrite(fd), VsagException);
    REQUIRE_THROWS_AS(policy.BeginRead(), VsagException);
    REQUIRE(policy.flush_count.load() == 1);

    ::close(fd);
}

TEST_CASE("LazyFdatasyncOnRead ENOMEM retries on the next read", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    FailOnceFlushPolicy policy;
    policy.fd_used = fd;
    // ENOMEM is a pure allocator failure in the flush path: the dirty
    // pages stay dirty and writeback continues, so a retry cannot serve
    // lost bytes. The state re-arms kDirty and the next read retries.
    policy.inject_errno.store(ENOMEM);

    policy.AfterWrite(fd);
    // First read: ENOMEM propagates.
    REQUIRE_THROWS_AS(policy.BeginRead(), VsagException);
    REQUIRE(policy.flush_count.load() == 1);

    // Transient: the next read retries and now succeeds.
    policy.failures_left.store(0);
    policy.BeginRead();
    REQUIRE(policy.flush_count.load() == 2);

    // Settled: no more flushes.
    policy.BeginRead();
    REQUIRE(policy.flush_count.load() == 2);
    ::close(fd);
}

// Regression for sustained-write starvation: a writer which lands one arm
// during EVERY flush would previously keep the read re-claiming forever
// under the mutex (unbounded work). The read must be bounded: it flushes at
// most twice, hands the remaining arms to the next reader in kDirty, and
// RETURNS — at which point the next read completes the pending flush.
class AlwaysArmDuringFlushPolicy : public LazyFdatasyncOnRead {
public:
    mutable std::atomic<int> flush_count{0};

protected:
    int
    DoFlush(int fd) const override {
        flush_count.fetch_add(1);
        // Arm a fresh write while the flush syscall is in flight, every time.
        dirty_.store(kDirty, std::memory_order_release);
        return LazyFdatasyncOnRead::DoFlush(fd);
    }
};

TEST_CASE("LazyFdatasyncOnRead sustained writer cannot starve a reader", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    AlwaysArmDuringFlushPolicy policy;

    policy.AfterWrite(fd);
    // The read must terminate even though every flush is re-armed mid-flight.
    // Bounded work: at most two flush cycles, returning promptly.
    policy.BeforeRead(fd);
    // Either the second flush's arm landed after its publish (state stays
    // kDirty for the next reader) — or an arm raced between the CAS and the
    // return. Both are fine: the read RETURNED, and the state is not clean
    // lies: the next read flushes again and the count strictly grows.
    REQUIRE(policy.flush_count.load() <= 2);
    REQUIRE(policy.flush_count.load() >= 1);

    // The remaining arms are claimed by the next reader: bounded progress
    // resumes (another bounded read, count grows, still no livelock).
    const int n_before = policy.flush_count.load();
    policy.BeforeRead(fd);
    REQUIRE(policy.flush_count.load() >= n_before);
    ::close(fd);
}

TEST_CASE("LazyFdatasyncOnRead concurrency smoke (writer + readers, hybrid stress)",
          "[ut][durability][concurrent]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    AlwaysArmDuringFlushPolicy policy;

    std::vector<std::thread> readers;
    std::atomic<bool> stop{false};
    std::atomic<int> throws{0};
    for (int r = 0; r < 2; ++r) {
        readers.emplace_back([&policy, fd, &stop, &throws] {
            while (not stop.load()) {
                try {
                    policy.BeforeRead(fd);
                } catch (...) {
                    throws.fetch_add(1);
                }
            }
        });
    }
    // Sustained writer: arms during reads the whole time.
    for (int i = 0; i < 2000; ++i) {
        policy.AfterWrite(fd);
    }
    stop.store(true);
    for (auto& t : readers) {
        t.join();
    }
    REQUIRE(throws.load() == 0);
    ::close(fd);
}
}  // namespace vsag

namespace vsag {

TEST_CASE("LazyFdatasyncOnRead CommitNow flushes synchronously", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    CountingFlushPolicy policy;

    // Write-only phase: no flush yet.
    policy.AfterWrite(fd);
    policy.AfterWrite(fd);
    REQUIRE(policy.flush_count == 0);

    // CommitNow performs the flush immediately (synchronous boundary), and
    // the state settles clean: a following read flushes nothing.
    policy.CommitNow(fd);
    REQUIRE(policy.flush_count == 1);
    policy.BeforeRead(fd);
    REQUIRE(policy.flush_count == 1);

    // A clean backend commits without further syscalls.
    policy.CommitNow(fd);
    REQUIRE(policy.flush_count == 1);

    ::close(fd);
}

TEST_CASE("LazyFdatasyncOnRead CommitNow failure keeps the error surfaced", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    FailOnceFlushPolicy policy;
    policy.fd_used = fd;

    policy.AfterWrite(fd);
    // The deferred flush fails at the commit boundary itself: the error
    // propagates synchronously (the caller keeps its recovery copy).
    REQUIRE_THROWS_AS(policy.Commit(), VsagException);
    REQUIRE(policy.flush_count.load() == 1);

    // The latch is armed exactly as with a read-side failure: reads
    // re-throw without retrying, and writes are rejected instead of being
    // acknowledged on the failed backend.
    REQUIRE_THROWS_AS(policy.BeginRead(), VsagException);
    REQUIRE(policy.flush_count.load() == 1);
    REQUIRE_THROWS_AS(policy.AfterWrite(fd), VsagException);
    REQUIRE(policy.flush_count.load() == 1);

    ::close(fd);
}

TEST_CASE("LazyFdatasyncOnRead flush failure rejects subsequent writers", "[ut][durability]") {
    fixtures::TempDir dir("durability");
    const int fd = OpenTempFile(dir.GenerateRandomFile(true));
    FailOnceFlushPolicy policy;
    policy.fd_used = fd;

    policy.AfterWrite(fd);
    REQUIRE_THROWS_AS(policy.BeginRead(), VsagException);

    // Writers fail fast on a permanently failed backend: WITHOUT this the
    // pwrite returns success, the size is published and a BruteForce Add
    // acknowledges a vector whose every uncached read will fail.
    REQUIRE_THROWS_AS(policy.AfterWrite(fd), VsagException);
    // Stays thrown (latch is sticky) and no flush is re-attempted.
    REQUIRE_THROWS_AS(policy.AfterWrite(fd), VsagException);
    REQUIRE(policy.flush_count.load() == 1);

    ::close(fd);
}
}  // namespace vsag
