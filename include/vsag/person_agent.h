// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vsag {

/** OSS credentials are read from OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET and
 * optionally OSS_SESSION_TOKEN. Leave endpoint empty for the regional endpoint. */
struct OSSConfig {
    std::string bucket;
    std::string region;
    std::string prefix{"vsag-person-agent"};
    std::string endpoint;
};

/** A concurrent compactor may retire an object between Size and Get. */
class AgentInvalidOffset : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/** Store-level signal that the requested append position is stale. */
class AgentAppendConflict : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/** A competing writer committed a different payload at the same position. */
class AgentWriteConflict : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/** Thread-safe store for PersonAgent. Keys are relative to the configured prefix.
 * Return nullopt only for a missing object. Throw on all other errors.
 * Append must atomically check the byte position and confirm the whole payload. */
class AgentStore {
public:
    virtual ~AgentStore() = default;
    virtual std::optional<uint64_t>
    Size(const std::string& key) = 0;
    virtual std::optional<std::string>
    Get(const std::string& key, uint64_t offset = 0) = 0;
    /** Return the suffix and the total length of the same object version. */
    virtual std::optional<std::pair<std::string, uint64_t>>
    Tail(const std::string& key, uint64_t length) = 0;
    virtual void
    Append(const std::string& key, uint64_t position, const std::string& data) = 0;
    virtual void
    Put(const std::string& key, const std::string& data) = 0;
    virtual void
    Delete(const std::string& key) = 0;
};

/** Create a native Alibaba Cloud OSS client. */
std::shared_ptr<AgentStore>
CreateOSSStore(const OSSConfig& config);

/** Scope, journal thresholds and optional text embedding callback. */
struct PersonAgentOptions {
    std::string user_id{"default"};
    std::string agent_id{"default"};
    std::string model{"default"};
    uint64_t segment_bytes{4 * 1024 * 1024};
    uint64_t segment_events{1024};
    uint64_t compact_after_segments{4};
    std::function<std::vector<float>(const std::string&)> embed;
    /** Optional diagnostic hook. Do not reenter this agent from a callback. */
    std::function<void(const std::string&)> warning;
    /** Defer building the cache for text-only workloads until the first query. */
    bool defer_text_index{false};
};

/** Stored fields. Metadata is a UTF-8 JSON object and timestamps are UTC. */
struct AgentMemory {
    std::string id;
    std::optional<std::string> text;
    std::string metadata;
    std::string created_at;
    std::string updated_at;
};

/** A memory and its cosine similarity to the query. */
struct AgentHit {
    AgentMemory memory;
    float score;
};

/** Durable personal collection. Link vsag::agent. All calls synchronize with OSS.
 * Invalid input throws std::invalid_argument. Storage failures throw exceptions.
 * After an uncertain outcome, retry with the same IDs and content. */
class PersonAgent {
public:
    explicit PersonAgent(const OSSConfig& oss, PersonAgentOptions options = {});
    explicit PersonAgent(std::shared_ptr<AgentStore> store, PersonAgentOptions options = {});
    ~PersonAgent();
    PersonAgent(const PersonAgent&) = delete;
    PersonAgent&
    operator=(const PersonAgent&) = delete;

    /** Upsert one precomputed vector. Empty id generates a new ID. */
    AgentMemory
    Add(const std::vector<float>& vector,
        const std::string& id = {},
        std::optional<std::string> text = std::nullopt,
        const std::string& metadata = "{}");

    /** Validate aligned columns, then commit all changes in one confirmed append.
     * An empty column omits that field for every row. Results follow input order. */
    std::vector<AgentMemory>
    AddBatch(const std::vector<std::vector<float>>& vectors,
             const std::vector<std::string>& ids = {},
             const std::vector<std::string>& texts = {},
             const std::vector<std::string>& metadatas = {});

    /** Borrow a row-major FP32 matrix for this call. Text may be absent per row. */
    std::vector<AgentMemory>
    AddBatch(const float* values,
             uint64_t count,
             uint64_t dim,
             const std::vector<std::string>& ids,
             const std::vector<std::optional<std::string>>& texts,
             const std::vector<std::string>& metadatas);

    /** Matrix overload for callers supplying a column of IDs. */
    std::vector<AgentMemory>
    Add(const std::vector<std::vector<float>>& vectors,
        const std::vector<std::string>& ids,
        const std::vector<std::string>& texts = {},
        const std::vector<std::string>& metadatas = {}) {
        return AddBatch(vectors, ids, texts, metadatas);
    }

    /** Embed and store text. Requires options.embed. */
    AgentMemory
    Remember(const std::string& text,
             const std::string& id = {},
             const std::string& metadata = "{}");

    /** Look up a record by ID. */
    std::optional<AgentMemory>
    Get(const std::string& id);
    /** List records in reverse commit order. */
    std::vector<AgentMemory>
    List(uint64_t offset = 0, uint64_t limit = 100);
    /** Durably delete a record. Returns false for an absent ID. */
    bool
    Delete(const std::string& id);

    /** Top-k by cosine similarity, optionally requiring matching JSON fields. */
    std::vector<AgentHit>
    SearchVector(const std::vector<float>& query, uint64_t k = 5, const std::string& where = "{}");
    /** Embed a text query and search with the same metadata filter. */
    std::vector<AgentHit>
    Search(const std::string& query, uint64_t k = 5, const std::string& where = "{}");

    /** Seal and checkpoint outstanding changes. Returns false if already current. */
    bool
    Compact();
    /** Drain queued maintenance and report errors. Writes need no explicit flush. */
    void
    WaitForBackground();

    /** Return false on timeout. Pending work continues. */
    bool
    WaitForBackground(std::chrono::milliseconds timeout);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vsag
