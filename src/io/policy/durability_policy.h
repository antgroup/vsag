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

#pragma once

#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <mutex>
#include <string>

#include "fmt/format.h"
#include "vsag_exception.h"

namespace vsag {

// macOS and other non-Linux POSIX platforms have no fdatasync; fsync is the
// portable fallback (metadata-free flushing is an optimization, not a
// semantic requirement, for this policy).
#if defined(__linux__)
#define VSAG_FLUSH_SYSCALL ::fdatasync
#else
#define VSAG_FLUSH_SYSCALL ::fsync
#endif

struct NoFlush {
    void
    AfterWrite(int) const {
    }

    void
    BeforeRead(int) const {
    }

    /// Synchronous commit boundary for replacement-style updates: no-op for
    /// policies that have no deferred flush state. See LazyFdatasyncOnRead.
    void
    CommitNow(int) const {
    }
};

struct FsyncAfterWrite {
    void
    AfterWrite(int fd) const {
        int result;
        do {
            result = fsync(fd);
        } while (result != 0 and errno == EINTR);
        if (result != 0) {
            const int error = errno;
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                fmt::format("fsync failed: fd={}, errno={}", fd, error));
        }
    }

    void
    BeforeRead(int) const {
    }

    /// Every write is already durable here, so the commit boundary is the
    /// write itself; CommitNow only re-confirms with one extra fsync.
    void
    CommitNow(int fd) const {
        AfterWrite(fd);
    }
};

/**
 * @brief Defers flushes from the write path to the read path.
 *
 * Writes only set an atomic state; the first read after a write issues a
 * single flush syscall under a mutex (double-checked). Pure write phases
 * therefore pay zero flushes, and clean reads only pay one acquire atomic
 * load.
 *
 * Durability semantics (narrowed relative to the eager FsyncAfterWrite
 * policy this replaces): an acknowledged write is NOT yet on stable storage,
 * and its delayed-writeback errors (ENOSPC/EIO reported by a later sync,
 * after pwrite already returned) are NOT observed until the flush boundary
 * below runs. Nothing flushes at teardown - the POSIX file backend only
 * close()s - and no destructor or finish path commits. A build that exits
 * without any later read through the same object never fdatasyncs its dirty
 * tail through this policy: the bytes survive only if the machine does,
 * and a disk-full condition that failed the build under the eager policy
 * can go unobserved here. Callers that need the old acknowledged-durable
 * contract at a completion point must run an explicit commit boundary
 * (ByteIO::Flush / CommitNow) at that point - one fsync per boundary
 * instead of one per write. The commit boundary is read-coherence +
 * error-observation: it is what makes any concurrently-open read fd
 * (O_DIRECT) observe completed writes, and it latches data-loss-class
 * sync errors so the error surfaces instead of a short index.
 *
 * Correctness contract: the flush pushes all dirty pages of the underlying
 * inode, so flushing WriteFd() makes any concurrently-open read fd (O_DIRECT
 * or filtered) observe the completed writes.
 *
 * State machine (dirty_ is a four-state, not a boolean):
 * - kClean: no pending write; readers pass through with one load.
 * - kDirty: writes are pending.
 * - kFlushing: a flush claim, in progress or unresolved.
 * - kFailed: a flush reported a data-loss-class error; reads re-throw the
 *   original error. Writes do NOT clear it (a failed region may be lost
 *   while appended regions flushed fine, and AfterWrite has no offset) —
 *   recovery is replacing/rebuilding the backend. All sync-reported
 *   errors, including ENOSPC/EDQUOT, are treated as data-loss-class
 *   here: fdatasync reports them for failed delayed allocation or
 *   writeback AFTER pwrite returned success, and Linux may drop those
 *   pages while consuming the error on the first sync — a retry could
 *   then publish kClean over holes. ENOMEM alone is transient (an
 *   allocator failure in the flush path, the pages stay dirty and
 *   writeback continues), so it re-arms kDirty and the next read
 *   retries.
 *
 * Every claim and every publish happens while holding flush_mutex_:
 * - A reader that observes kDirty/kFlushing takes the mutex first and only
 *   then claims the flush (kDirty -> kFlushing). A reader that arrives while
 *   a flush is in flight therefore blocks on the mutex — strictly behind the
 *   in-flight flush — instead of racing past it in the claim-to-lock gap.
 * - The publish is a conditional kFlushing -> kClean transition: if a write
 *   armed during the flush, the CAS fails (state is kDirty). The reader then
 *   performs at most one more flush cycle (bounded work: reads cannot be
 *   starved by a sustained stream of writes, because arms that keep landing
 *   are left in kDirty for the NEXT reader to claim). No arm is ever
 *   clobbered by a blind store, and an arm landing after a successful
 *   publish also leaves the state kDirty for the next reader.
 * - On a flush failure the claim classifies the errno before propagating.
 *   Only ENOMEM re-arms kDirty (a pure allocator failure in the sync
 *   path: the pages stay dirty and writeback continues, so the next read
 *   can retry without risk). Every other sync-reported error — including
 *   ENOSPC and EDQUOT, which fdatasync reports for failed delayed
 *   allocation/writeback after a successful pwrite — may have discarded
 *   the affected pages while consuming the error: a later successful
 *   sync could publish kClean over holes, so those (EIO, ENOMEDIUM,
 *   EROFS, ENOSPC, EDQUOT, ...) latch kFailed with the original
 *   message: every later read re-throws it instead of serving bytes
 *   that were never made durable, and no retry can publish kClean over
 *   lost bytes. Writes do not clear kFailed; recovery is rebuilding
 *   the backend.
 */
struct LazyFdatasyncOnRead {
    void
    AfterWrite(int fd) const {
        // Check the latch BEFORE the write-arming CAS below: on a permanently
        // failed backend the writer must fail fast instead of acknowledging a
        // write that every uncached read would reject. (The check is best
        // effort — a failure latched concurrently is still caught by the
        // post-write check, and by every read.)
        if (dirty_.load(std::memory_order_acquire) == kFailed) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                fmt::format("write to failed backend rejected: fd={}", fd));
        }
        // Arm kDirty unless the policy is latched in kFailed: writes never
        // CLEAR the latch (the failed offsets may still be lost while later
        // data flushed fine — AfterWrite has no offset/length to tell them
        // apart), but they must arm in every live state so no write is ever
        // lost: from kClean it schedules the next flush; from kFlushing the
        // in-flight claim's conditional publish (or the next reader) picks
        // the arm up. Only replacing the backend (a fresh policy object)
        // clears kFailed.
        int observed = dirty_.load(std::memory_order_relaxed);
        while (observed != kFailed) {
            if (dirty_.compare_exchange_weak(
                    observed, kDirty, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return;  // armed kDirty from a live state
            }
            // observed was refreshed with the current state; retry unless latched
        }
        // Latched kFailed (or raced into it while arming): the latch stays and
        // the writer is told now that the backend rejects writes — an
        // acknowledged write on a failed backend would poison every later
        // uncached read.
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            fmt::format("write to failed backend rejected: fd={}", fd));
    }

    void
    BeforeRead(int fd) const {
        if (dirty_.load(std::memory_order_acquire) == kClean) {
            // Fast path: every write before this load has been flushed by a
            // completed fdatasync (kClean is only published after success).
            return;
        }
        // Slow path (kDirty, kFlushing or kFailed). The mutex is taken BEFORE
        // any claim or re-read of the state: a concurrent flusher holds it
        // across its whole claim-publish critical section, so this read is
        // sequenced strictly behind an in-flight flush, never past it.
        const std::lock_guard<std::mutex> guard(flush_mutex_);
        if (dirty_.load(std::memory_order_acquire) == kFailed) {
            // A previous flush failed hard (e.g. EIO: Linux may have
            // discarded the failed pages, so a retry could publish kClean
            // over lost bytes). Re-throw the ORIGINAL error message so the
            // root cause stays diagnosable, and do not retry. Recovery is
            // rebuilding/replacing the backend; unrelated writes do not
            // clear this state (a failed region may still be lost while
            // the appended region flushed fine).
            throw VsagException(ErrorType::INTERNAL_ERROR, failed_message_);
        }
        // Stale kFlushing is impossible (every transition to kFlushing
        // happens and resolves under this mutex), but recovering from it
        // costs at most one extra flush rather than serving possibly
        // unflushed bytes, so the loop treats any non-clean state as pending.
        // The loop is bounded: one claim plus at most one re-flush for arms
        // that landed during the first flush. Arms that keep landing stay in
        // kDirty for the next reader, so a sustained writer cannot starve
        // every reader (no unbounded re-flush cycle under the mutex).
        for (int cycles = 0; dirty_.load(std::memory_order_acquire) != kClean; ++cycles) {
            dirty_.store(kFlushing, std::memory_order_release);
            try {
                DoFlush(fd);
            } catch (const VsagException& e) {
                // Hard failure (EINTR is already looped inside DoFlush).
                // Classify by the original errno: only ENOMEM re-arms
                // kDirty — it is an allocator failure in the flush path
                // (the dirty pages stay dirty, writeback continues), so
                // retrying on the next read cannot serve lost bytes.
                // Sync-reported writeback errors (ENOSPC, EDQUOT: failed
                // delayed allocation/writeback AFTER a successful pwrite)
                // are NOT retried: the kernel may have dropped those pages
                // while consuming the error on this first sync, so a
                // second sync with nothing left to write would succeed
                // and publish kClean over holes. They latch kFailed with
                // the original message; every later read re-throws it;
                // writes never clear the latch; recovery is rebuilding
                // the backend.
                if (IsTransientFlushError(FetchErrno(e))) {
                    dirty_.store(kDirty, std::memory_order_release);
                } else {
                    // The message is assigned BEFORE the latch store: writers
                    // that observe kFailed (acquire) are then guaranteed to see
                    // the fully-written message.
                    failed_message_ = e.what();
                    dirty_.store(kFailed, std::memory_order_release);
                }
                throw;
            }
            // Conditional publish: only a kFlushing -> kClean transition
            // succeeds. If a write armed during the flush, the CAS fails
            // (observed is refreshed to kDirty) and the loop flushes it once
            // more — the arm is preserved, never clobbered. Arms landing
            // after that cycle or after a successful publish are left in
            // kDirty for the NEXT reader's claim.
            int observed = kFlushing;
            if (dirty_.compare_exchange_strong(
                    observed, kClean, std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;  // published kClean while holding the mutex
            }
            // Bounded progress: after the extra sweep, hand the remaining
            // arms to the next reader instead of re-claiming forever.
            if (cycles > 0) {
                dirty_.store(kDirty, std::memory_order_release);
                break;
            }
        }
    }

    /**
     * @brief Synchronous commit boundary for replacement-style updates.
     *
     * Some update flows cannot tolerate a deferred flush: they keep a
     * recovery copy of the old on-disk record, publish the new record,
     * and then discard the copy. With the lazy policy the deferred flush
     * failure would only surface on some later read, long after the
     * recovery copy is gone. CommitNow performs the flush (and failure
     * latching) synchronously instead, so the caller can refuse to
     * discard the recovery copy when the commit fails.
     *
     * Same claim/publish/latch protocol as BeforeRead; the only
     * difference is the intent - the caller wants durability NOW, not
     * read-coherence.
     */
    void
    CommitNow(int fd) const {
        const std::lock_guard<std::mutex> guard(flush_mutex_);
        if (dirty_.load(std::memory_order_acquire) == kFailed) {
            // Already latched: replacement updates must not proceed over a
            // permanently failed backend. Re-throw the original error.
            throw VsagException(ErrorType::INTERNAL_ERROR, failed_message_);
        }
        for (int cycles = 0; dirty_.load(std::memory_order_acquire) != kClean; ++cycles) {
            dirty_.store(kFlushing, std::memory_order_release);
            try {
                DoFlush(fd);
            } catch (const VsagException& e) {
                // Same classification as BeforeRead: ENOMEM re-arms kDirty
                // (allocation failure, bytes stay dirty); everything else
                // latches kFailed with the original message.
                if (IsTransientFlushError(FetchErrno(e))) {
                    dirty_.store(kDirty, std::memory_order_release);
                } else {
                    // The message is assigned BEFORE the latch store: writers
                    // that observe kFailed (acquire) are then guaranteed to see
                    // the fully-written message.
                    failed_message_ = e.what();
                    dirty_.store(kFailed, std::memory_order_release);
                }
                throw;
            }
            int observed = kFlushing;
            if (dirty_.compare_exchange_strong(
                    observed, kClean, std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;  // published kClean while holding the mutex
            }
            if (cycles > 0) {
                // Concurrent writers keep arming; the bytes just synced are
                // durable, so hand the latest arms to the next flush rather
                // than looping forever under the mutex.
                dirty_.store(kDirty, std::memory_order_release);
                break;
            }
        }
    }

protected:
    /// Flush hook: the real syscall, looped on EINTR; throws with the
    /// original errno embedded in the message ("errno=N") on failure so
    /// the catch path can classify hard vs. transient. Subclasses override
    /// to count or interleave flushes while the production state machine
    /// runs; failures should embed errno= the same way.
    virtual int
    DoFlush(int fd) const {
        int result;
        do {
            result = VSAG_FLUSH_SYSCALL(fd);
        } while (result != 0 and errno == EINTR);
        if (result != 0) {
            const int error = errno;
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                fmt::format("{} failed: fd={}, errno={}", FlushName(), fd, error));
        }
        return result;
    }

    static constexpr const char*
    FlushName() {
#if defined(__linux__)
        return "fdatasync";
#else
        return "fsync";
#endif
    }

    static constexpr int kClean = 0;
    static constexpr int kDirty = 1;
    static constexpr int kFlushing = 2;
    static constexpr int kFailed = 3;

    /// Retriable flush failures. Only ENOMEM qualifies: it is an
    /// allocator failure inside the sync path, the dirty pages stay
    /// dirty and writeback continues, so a later flush cannot publish
    /// clean over lost bytes. Sync-reported writeback errors (ENOSPC,
    /// EDQUOT — failed delayed allocation/writeback reported at sync
    /// time, after pwrite already succeeded) may have had their pages
    /// dropped and the error consumed by the first sync, so they are
    /// latched as hard failures along with EIO, ENOMEDIUM and EROFS.
    static bool
    IsTransientFlushError(int error) {
        return error == ENOMEM;
    }

    /// VsagException does not expose the original errno; the base policy
    /// therefore embeds it in the thrown message ("errno=N") and the catch
    /// path extracts it for classification.
    static int
    FetchErrno(const VsagException& e) {
        const std::string msg(e.what());
        const auto pos = msg.rfind("errno=");
        if (pos == std::string::npos) {
            return EIO;  // unknown error: treat as hard failure (safe default)
        }
        return std::atoi(msg.c_str() + pos + 6);
    }

    mutable std::atomic<int> dirty_{kClean};
    mutable std::mutex flush_mutex_;
    /// Message of the failed flush that latched kFailed (guarded by
    /// flush_mutex_; empty otherwise). Later reads re-throw it verbatim so
    /// the root cause stays diagnosable.
    mutable std::string failed_message_;
};

#undef VSAG_FLUSH_SYSCALL

}  // namespace vsag
