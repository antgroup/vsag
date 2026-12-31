// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "vsag/person_agent.h"

#include <chrono>
#include <condition_variable>
#include <ctime>
#include <future>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_set>

#include "journal.h"
#include "memory_index.h"

namespace vsag {
namespace {
using agent::check_id;
using agent::check_text;
using agent::check_vector;

std::string
utc_now() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto seconds = floor<std::chrono::seconds>(now);
    const auto time = system_clock::to_time_t(seconds);
    std::tm utc{};
    gmtime_r(&time, &utc);
    std::ostringstream out;
    out << std::put_time(&utc, "%Y-%m-%dT%H:%M:%S.") << std::setfill('0') << std::setw(6)
        << duration_cast<microseconds>(now - seconds).count() << "+00:00";
    return out.str();
}

void
check_dimension(uint64_t expected, uint64_t actual) {
    if (expected != 0 && expected != actual) {
        throw std::invalid_argument("Vector dimension mismatch");
    }
}

template <typename Text, typename CopyVector>
std::vector<agent::Row>
make_batch(uint64_t size,
           const std::vector<std::string>& ids,
           const std::vector<Text>& texts,
           const std::vector<std::string>& metadatas,
           CopyVector copy_vector) {
    if (size == 0 || (!ids.empty() && ids.size() != size) ||
        (!texts.empty() && texts.size() != size) ||
        (!metadatas.empty() && metadatas.size() != size)) {
        throw std::invalid_argument("Expected nonempty vectors and aligned columns");
    }
    std::unordered_set<std::string> seen;
    std::vector<agent::Row> batch(size);
    for (uint64_t i = 0; i < size; ++i) {
        auto& info = batch[i].info;
        info.id = ids.empty() ? agent::new_id() : ids[i];
        check_id(info.id);
        if (!seen.insert(info.id).second) {
            throw std::invalid_argument("Duplicate ID in batch");
        }
        if (!texts.empty()) {
            info.text = texts[i];
            if (info.text) {
                check_text(*info.text);
            }
        }
        info.metadata = metadatas.empty() ? "{}" : agent::canonical_metadata(metadatas[i]);
        copy_vector(i, batch[i].vector);
        check_vector(batch[i].vector);
        check_dimension(batch.front().vector.size(), batch[i].vector.size());
    }
    return batch;
}

}  // namespace

class PersonAgent::Impl {
public:
    Impl(std::shared_ptr<AgentStore> store, PersonAgentOptions options)
        : journal(std::move(store), std::move(options)),
          index_key_(journal.scope + "/index.vsag"),
          worker_(&Impl::run, this) {
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping_ = true;
            ready_.notify_all();
        }
        worker_.join();
    }

    // Never hold mutex while waiting for embed_mutex_ or running user code.
    [[nodiscard]] std::vector<float>
    Embed(const std::string& text) const {
        check_text(text);
        if (!journal.options.embed) {
            throw std::invalid_argument("Text operations require an embedding callback");
        }
        std::lock_guard<std::mutex> lock(embed_mutex_);
        auto values = journal.options.embed(text);
        check_vector(values);
        return values;
    }

    std::vector<AgentMemory>
    Write(std::vector<agent::Row> batch, bool embed = false) {
        std::unique_lock<std::mutex> lock(mutex);
        journal.Refresh();
        if (embed) {
            // Remember supplies a single text row. A metadata-only update needs no callback.
            auto& row = batch.front();
            if (!row.info.text) {
                throw std::invalid_argument("Text is required for embedding");
            }
            const auto old = journal.Find(row.info.id);
            if (!old || old->info.text != row.info.text) {
                lock.unlock();
                row.vector = Embed(row.info.text.value());
                lock.lock();
            }
        }
        // Read the current rows and dimension after embedding. Commit checks the OSS
        // append position for writes from other instances.
        agent::View changes;
        std::vector<AgentMemory> result;
        result.reserve(batch.size());
        auto now = utc_now();
        for (auto& row : batch) {
            auto& info = row.info;
            const auto old = journal.Find(info.id);
            const bool same_text = old && old->info.text == info.text;
            if (embed && same_text) {
                row.vector = old->vector;
            }
            check_dimension(journal.dim, row.vector.size());
            if (same_text && old->info.metadata == info.metadata && old->vector == row.vector) {
                result.push_back(old->info);
                continue;
            }
            info.created_at = old ? old->info.created_at : now;
            info.updated_at = now;
            result.push_back(info);
            changes.push_back(std::make_shared<const agent::Row>(std::move(row)));
        }
        if (!changes.empty()) {
            journal.Commit(changes);
            auto_index_ |= !embed;
            Maintain();
        }
        return result;
    }

    // Called after confirmation. Rotation or maintenance failure cannot undo the append.
    void
    Maintain() {
        try {
            if (auto view = journal.Seal(false)) {
                pending_ = std::move(view);
            }
        } catch (...) {
            warn("OSS journal maintenance deferred. The write is durable.");
        }
        if (journal.rows.empty()) {
            reindex_ = false;
            index_.reset();
        } else if (auto_index_) {
            reindex_ = true;
        }
        ready_.notify_all();
    }

    bool
    Compact() {
        std::shared_future<bool> result;
        {
            std::lock_guard<std::mutex> lock(mutex);
            journal.Refresh();
            auto before = journal.digest;
            auto view = journal.Seal(true);
            if (!view) {
                return false;
            }
            if (!completion_) {
                completion_ = std::make_unique<std::promise<bool>>();
                future_ = completion_->get_future().share();
            }
            result = future_;
            pending_ = std::move(view);
            reindex_ |= auto_index_ && before != journal.digest && !journal.rows.empty();
            ready_.notify_all();
        }
        return result.get();
    }

    bool
    Wait(std::optional<std::chrono::milliseconds> timeout = std::nullopt) {
        std::unique_lock<std::mutex> lock(mutex);
        auto idle = [&] { return !busy_ && !pending_ && !reindex_; };
        if (timeout) {
            if (!ready_.wait_for(lock, *timeout, idle)) {
                return false;
            }
        } else {
            ready_.wait(lock, idle);
        }
        if (auto error = std::exchange(error_, nullptr)) {
            std::rethrow_exception(error);
        }
        return true;
    }

    std::vector<AgentHit>
    Search(const std::vector<float>& vector,
           uint64_t k,
           const std::string& where,
           const std::string* text = nullptr) {
        if (k == 0) {
            throw std::invalid_argument("Expected positive k");
        }
        auto filter = agent::canonical_metadata(where);
        std::unique_lock<std::mutex> lock(mutex);
        journal.Refresh();
        if (text == nullptr) {
            check_dimension(journal.dim, vector.size());
        }
        if (journal.rows.empty()) {
            return {};
        }
        // Pin the rows, dimension and digest from one refresh before the callback.
        const auto dim = journal.dim;
        auto index = index_;
        const bool cold = !index;
        const bool rebuild = cold || index->digest != journal.digest;
        if (rebuild) {
            index = std::make_shared<agent::MemoryIndex>(journal.digest, journal.Capture());
        }
        lock.unlock();
        std::vector<float> embedded;
        if (text != nullptr) {
            embedded = Embed(*text);
            check_dimension(dim, embedded.size());
        }
        if (rebuild) {
            bool loaded = false;
            if (cold) {
                try {
                    loaded = index->Load(*journal.store, index_key_);
                } catch (const std::exception&) {
                    warn("VSAG snapshot read failed. Rebuilding from the OSS journal.");
                }
            }
            if (!loaded) {
                index->Build();
            }
            std::lock_guard<std::mutex> guard(mutex);
            if (journal.digest == index->digest && (!index_ || index_->digest != index->digest)) {
                index_ = index;
                if (!loaded) {
                    reindex_ = true;
                    ready_.notify_all();
                }
            }
        }
        return index->Search(text == nullptr ? vector : embedded, k, filter);
    }

    std::mutex mutex;
    agent::Journal journal;

private:
    void
    warn(const char* message) const noexcept {
        if (journal.options.warning) {
            try {
                journal.options.warning(message);
            } catch (...) {
                // User diagnostics cannot invalidate acknowledged data.
                return;
            }
        }
    }

    bool
    publish(const agent::Checkpoint& checkpoint) {
        std::unique_lock<std::mutex> lock(mutex);
        auto publication = journal.Prepare(checkpoint);
        if (!publication) {
            return false;
        }
        lock.unlock();
        std::string key;
        try {
            key = journal.Publish(checkpoint, *publication);
        } catch (const agent::ManifestConflict&) {
            lock.lock();
            journal.Failed(*publication, true);
            throw;
        } catch (...) {
            lock.lock();
            journal.Failed(*publication, false);
            throw;
        }
        lock.lock();
        journal.Published(*publication, key);
        lock.unlock();
        journal.Retire(*publication);
        return true;
    }

    void
    persist_index() {
        std::unique_lock<std::mutex> lock(mutex);
        if (journal.rows.empty()) {
            return;
        }
        std::shared_ptr<agent::MemoryIndex> current;
        if (index_ && index_->digest == journal.digest) {
            current = index_;
        } else {
            current = std::make_shared<agent::MemoryIndex>(journal.digest, journal.Capture());
            // A shared index may be executing a search. Only mutate an exclusive prefix.
            auto prefix = index_.use_count() == 1 ? std::move(index_) : nullptr;
            lock.unlock();
            current->Build(prefix);
            lock.lock();
            if (current->digest != journal.digest) {
                return;
            }
            index_ = current;
        }
        lock.unlock();
        current->Save(*journal.store, index_key_);
    }

    void
    run() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || pending_ || reindex_; });
            if (!pending_ && !reindex_) {
                return;
            }
            busy_ = true;
            auto view = std::exchange(pending_, std::nullopt);
            auto completion = std::move(completion_);
            const auto save = std::exchange(reindex_, false);
            lock.unlock();
            std::exception_ptr error;
            if (view) {
                try {
                    const bool published = publish(*view);
                    if (completion) {
                        completion->set_value(published);
                    }
                } catch (const agent::ManifestConflict&) {
                    // Refresh follows the competing checkpoint. Manual callers
                    // still need to know that their checkpoint was superseded.
                    if (completion) {
                        completion->set_exception(std::current_exception());
                    }
                } catch (...) {
                    if (completion) {
                        completion->set_exception(std::current_exception());
                    } else {
                        const char* message =
                            "OSS memory snapshot failed. Committed writes are durable.";
                        warn(message);
                        error = std::make_exception_ptr(std::runtime_error(message));
                    }
                }
            }
            if (save) {
                try {
                    persist_index();
                } catch (...) {
                    const char* message =
                        "VSAG snapshot write failed. Committed writes are durable.";
                    warn(message);
                    error = std::make_exception_ptr(std::runtime_error(message));
                }
            }
            view.reset();
            lock.lock();
            if (error) {
                error_ = error;
            }
            busy_ = false;
            ready_.notify_all();
        }
    }

    const std::string index_key_;
    mutable std::mutex embed_mutex_;
    std::shared_ptr<agent::MemoryIndex> index_;
    std::condition_variable ready_;
    std::optional<agent::Checkpoint> pending_;
    std::unique_ptr<std::promise<bool>> completion_;
    std::shared_future<bool> future_;
    std::exception_ptr error_;
    bool reindex_{false};
    bool busy_{false};
    bool stopping_{false};
    bool auto_index_{!journal.options.defer_text_index};
    std::thread worker_;
};

PersonAgent::PersonAgent(std::shared_ptr<AgentStore> store, PersonAgentOptions options)
    : impl_(std::make_unique<Impl>(std::move(store), std::move(options))) {
}

PersonAgent::~PersonAgent() = default;

AgentMemory
PersonAgent::Add(const std::vector<float>& vector,
                 const std::string& id,
                 std::optional<std::string> text,
                 const std::string& metadata) {
    return AddBatch({vector},
                    {id.empty() ? agent::new_id() : id},
                    text ? std::vector<std::string>{*text} : std::vector<std::string>{},
                    {metadata})
        .front();
}

std::vector<AgentMemory>
PersonAgent::AddBatch(const std::vector<std::vector<float>>& vectors,
                      const std::vector<std::string>& ids,
                      const std::vector<std::string>& texts,
                      const std::vector<std::string>& metadatas) {
    return impl_->Write(
        make_batch(vectors.size(), ids, texts, metadatas, [&](uint64_t i, std::vector<float>& row) {
            row = vectors[i];
        }));
}

std::vector<AgentMemory>
PersonAgent::AddBatch(const float* values,
                      uint64_t count,
                      uint64_t dim,
                      const std::vector<std::string>& ids,
                      const std::vector<std::optional<std::string>>& texts,
                      const std::vector<std::string>& metadatas) {
    if (values == nullptr || dim == 0 ||
        count > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float) / dim) {
        throw std::invalid_argument("Invalid FP32 matrix");
    }
    return impl_->Write(
        make_batch(count, ids, texts, metadatas, [&](uint64_t i, std::vector<float>& row) {
            row.assign(values + i * dim, values + (i + 1) * dim);
        }));
}

AgentMemory
PersonAgent::Remember(const std::string& text, const std::string& id, const std::string& metadata) {
    if (!impl_->journal.options.embed) {
        throw std::invalid_argument("Text operations require an embedding callback");
    }
    AgentMemory info;
    info.id = id.empty() ? agent::new_id() : id;
    check_id(info.id);
    check_text(text);
    info.text = text;
    info.metadata = agent::canonical_metadata(metadata);
    return impl_->Write({{std::move(info), {}}}, true).front();
}

std::optional<AgentMemory>
PersonAgent::Get(const std::string& id) {
    check_id(id);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto& journal = impl_->journal;
    journal.Refresh();
    const auto row = journal.Find(id);
    return row ? std::optional<AgentMemory>(row->info) : std::nullopt;
}

std::vector<AgentMemory>
PersonAgent::List(uint64_t offset, uint64_t limit) {
    if (limit == 0) {
        throw std::invalid_argument("Expected positive limit");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto& journal = impl_->journal;
    journal.Refresh();
    std::vector<AgentMemory> rows;
    if (offset < journal.rows.size()) {
        auto it = std::next(journal.rows.rbegin(), static_cast<std::ptrdiff_t>(offset));
        while (it != journal.rows.rend() && rows.size() < limit) {
            rows.push_back((*it++)->info);
        }
    }
    return rows;
}

bool
PersonAgent::Delete(const std::string& id) {
    check_id(id);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto& journal = impl_->journal;
    journal.Refresh();
    if (!journal.Find(id)) {
        return false;
    }
    journal.Commit({}, id);
    impl_->Maintain();
    return true;
}

std::vector<AgentHit>
PersonAgent::SearchVector(const std::vector<float>& query, uint64_t k, const std::string& where) {
    check_vector(query);
    return impl_->Search(query, k, where);
}

std::vector<AgentHit>
PersonAgent::Search(const std::string& query, uint64_t k, const std::string& where) {
    check_text(query);
    if (!impl_->journal.options.embed) {
        throw std::invalid_argument("Text operations require an embedding callback");
    }
    return impl_->Search({}, k, where, &query);
}

bool
PersonAgent::Compact() {
    return impl_->Compact();
}

void
PersonAgent::WaitForBackground() {
    impl_->Wait();
}

bool
PersonAgent::WaitForBackground(std::chrono::milliseconds timeout) {
    return impl_->Wait(timeout);
}

}  // namespace vsag
