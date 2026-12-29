// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <chrono>
#include <limits>
#include <nlohmann/json.hpp>

#include "vsag/oss_ivf.h"
#include "vsag/person_agent.h"
#include "vsag_c_api_internal.h"

struct VsagAgent {
    vsag::PersonAgent value;
};

namespace {
using Json = nlohmann::json;

class CallbackError : public std::runtime_error {
public:
    explicit CallbackError(uint64_t id = 0)
        : std::runtime_error("Agent host callback failed"), tag(id) {
    }

    const uint64_t tag;
};

struct Reply {
    std::string bytes;
    uint64_t total{0};
    bool received{false};
    bool invalid{false};
};

// Copy while the host still owns the buffer. No host allocation outlives the callback.
void
receive(void* context, const void* data, uint64_t length, uint64_t total) noexcept {
    auto& result = *static_cast<Reply*>(context);
    if (result.received || (data == nullptr && length != 0)) {
        result.invalid = true;
        return;
    }
    try {
        if (length != 0) {
            result.bytes.assign(static_cast<const char*>(data), length);
        }
        result.total = total;
        result.received = true;
    } catch (...) {
        result.invalid = true;
    }
}

class HostStore final : public vsag::AgentStore {
public:
    HostStore(vsag_agent_callback_fn callback, void* user_data)
        : callback_(callback), user_data_(user_data) {
    }

    std::optional<uint64_t>
    Size(const std::string& key) override {
        auto reply = read("size", key, 0);
        if (!reply) {
            return std::nullopt;
        }
        return reply->total;
    }

    std::optional<std::string>
    Get(const std::string& key, uint64_t offset) override {
        auto reply = read("get", key, offset);
        if (!reply) {
            return std::nullopt;
        }
        return std::move(reply->bytes);
    }

    std::optional<std::pair<std::string, uint64_t>>
    Tail(const std::string& key, uint64_t length) override {
        auto reply = read("tail", key, length);
        if (!reply) {
            return std::nullopt;
        }
        if (reply->bytes.size() != length || reply->total < length) {
            throw std::runtime_error("Invalid OSS manifest suffix");
        }
        return std::make_pair(std::move(reply->bytes), reply->total);
    }

    void
    Append(const std::string& key, uint64_t position, const std::string& data) override {
        invoke("append", key, position, data);
    }

    void
    Put(const std::string& key, const std::string& data) override {
        invoke("put", key, 0, data);
    }

    void
    Delete(const std::string& key) override {
        invoke("delete", key, 0, {});
    }

    [[nodiscard]] std::vector<float>
    Embed(const std::string& text) const {
        auto reply = invoke("embed", {}, 0, text);
        if (!reply || reply->bytes.empty() || reply->bytes.size() % sizeof(float) != 0) {
            throw CallbackError();
        }
        std::vector<float> vector(reply->bytes.size() / sizeof(float));
        std::memcpy(vector.data(), reply->bytes.data(), reply->bytes.size());
        return vector;
    }

    void
    Warn(const std::string& message) const {
        invoke("warning", {}, 0, message);
    }

private:
    std::optional<Reply>
    read(const char* op, const std::string& key, uint64_t offset) const {
        auto reply = invoke(op, key, offset, {}, true);
        if (reply && !reply->received) {
            throw CallbackError();
        }
        return reply;
    }

    std::optional<Reply>
    invoke(const char* op,
           const std::string& key,
           uint64_t offset,
           const std::string& data,
           bool allow_missing = false) const {
        Reply reply;
        const auto status = callback_(
            user_data_, op, key.c_str(), offset, data.data(), data.size(), receive, &reply);
        if (status == 1 && allow_missing) {
            return std::nullopt;
        }
        if (status == 2) {
            throw vsag::AgentInvalidOffset("Invalid OSS offset");
        }
        if (status == 3) {
            throw vsag::AgentAppendConflict("OSS append position changed");
        }
        if (status != 0 || reply.invalid) {
            throw CallbackError(status < 0 ? reply.total : 0);
        }
        return reply;
    }

    vsag_agent_callback_fn callback_;
    void* user_data_;
};

uint64_t
number(const Json& input, const char* key, uint64_t fallback) {
    if (!input.contains(key)) {
        return fallback;
    }
    const auto& value = input.at(key);
    if (!value.is_number_unsigned()) {
        throw std::invalid_argument("Expected an unsigned integer");
    }
    return value.get<uint64_t>();
}

vsag::PersonAgentOptions
options_from(const Json& input, const std::shared_ptr<HostStore>& host) {
    vsag::PersonAgentOptions options;
    options.user_id = input.value("user_id", options.user_id);
    options.agent_id = input.value("agent_id", options.agent_id);
    options.model = input.value("model", options.model);
    options.segment_bytes = number(input, "segment_bytes", options.segment_bytes);
    options.segment_events = number(input, "segment_events", options.segment_events);
    options.compact_after_segments =
        number(input, "compact_after_segments", options.compact_after_segments);
    if (input.value("embed", false)) {
        if (!host) {
            throw std::invalid_argument("Embedding requires a host callback");
        }
        options.embed = [host](const std::string& text) { return host->Embed(text); };
        options.defer_text_index = true;
    }
    if (host) {
        options.warning = [host](const std::string& message) { host->Warn(message); };
    }
    return options;
}

vsag::OSSConfig
oss_from(const Json& location) {
    vsag::OSSConfig config;
    config.bucket = location.at("bucket").get<std::string>();
    config.region = location.at("region").get<std::string>();
    config.prefix = location.value("prefix", config.prefix);
    if (location.contains("endpoint") && !location.at("endpoint").is_null()) {
        config.endpoint = location.at("endpoint").get<std::string>();
    }
    return config;
}

uint32_t
ivf_uint32(const Json& input, const char* key, uint32_t fallback) {
    const auto value = number(input, key, fallback);
    if (value > UINT32_MAX) {
        throw std::invalid_argument(std::string(key) + " exceeds uint32 range");
    }
    return static_cast<uint32_t>(value);
}

template <typename Operation>
vsag_error_t*
with_centroids(const char* options, float* output, uint64_t count, Operation operation) {
    return vsag::c_api::guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(options != nullptr, "Missing OSS IVF options");
        VSAG_REQUIRE(output != nullptr, "Missing centroid buffer");
        try {
            const auto input = Json::parse(options);
            const auto oss = oss_from(input.at("oss"));
            const auto key = input.at("key").get<std::string>();
            const auto dim = ivf_uint32(input, "dim", 0);
            const auto buckets = ivf_uint32(input, "buckets_count", 0);
            VSAG_REQUIRE(count == static_cast<uint64_t>(dim) * buckets,
                         "Invalid centroid buffer size");
            const auto values = operation(oss, key, dim, buckets, input);
            std::copy(values.begin(), values.end(), output);
            return nullptr;
        } catch (const Json::exception&) {
            return vsag::c_api::invalid_argument("Invalid OSS IVF options");
        }
    });
}

Json
memory(const vsag::AgentMemory& row) {
    return {{"id", row.id},
            {"text", row.text ? Json(*row.text) : Json(nullptr)},
            {"metadata", row.metadata},
            {"created_at", row.created_at},
            {"updated_at", row.updated_at}};
}

Json
memories(const std::vector<vsag::AgentMemory>& rows) {
    auto result = Json::array();
    for (const auto& row : rows) {
        result.push_back(memory(row));
    }
    return result;
}

Json
batch(vsag::PersonAgent& agent,
      const Json& request,
      const float* vectors,
      uint64_t rows,
      uint64_t dim) {
    const auto ids = request.value("ids", std::vector<std::string>{});
    const auto metadata = request.value("metadatas", std::vector<std::string>{});
    std::vector<std::optional<std::string>> texts;
    if (request.contains("texts")) {
        const auto& column = request.at("texts");
        if (!column.is_array() || column.size() != rows) {
            throw std::invalid_argument("Expected one text per vector");
        }
        for (const auto& item : column) {
            if (item.is_null()) {
                texts.emplace_back(std::nullopt);
            } else {
                texts.emplace_back(item.get<std::string>());
            }
        }
    }
    if ((request.contains("ids") && ids.size() != rows) ||
        (request.contains("metadatas") && metadata.size() != rows)) {
        throw std::invalid_argument("Expected aligned batch columns");
    }
    return memories(agent.AddBatch(vectors, rows, dim, ids, texts, metadata));
}

Json
execute(vsag::PersonAgent& agent,
        const Json& request,
        const float* vectors,
        uint64_t rows,
        uint64_t dim) {
    const auto op = request.at("op").get<std::string>();
    if (op != "add_batch" && op != "search_vector" &&
        (vectors != nullptr || rows != 0 || dim != 0)) {
        throw std::invalid_argument("Unexpected agent vector buffer");
    }
    if (op == "add_batch") {
        return batch(agent, request, vectors, rows, dim);
    }
    if (op == "search_vector" || op == "search") {
        const auto k = number(request, "k", 5);
        const auto where = request.value("where", "{}");
        std::vector<vsag::AgentHit> hits;
        if (op == "search_vector") {
            if (vectors == nullptr || rows != 1 || dim == 0 ||
                dim > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float)) {
                throw std::invalid_argument("Expected a single query vector");
            }
            hits = agent.SearchVector(std::vector<float>(vectors, vectors + dim), k, where);
        } else {
            hits = agent.Search(request.at("query"), k, where);
        }
        auto result = Json::array();
        for (const auto& hit : hits) {
            auto row = memory(hit.memory);
            row["score"] = hit.score;
            result.push_back(std::move(row));
        }
        return result;
    }
    if (op == "upsert") {
        return memory(agent.Remember(
            request.at("text"), request.value("id", ""), request.value("metadata", "{}")));
    }
    if (op == "get") {
        const auto row = agent.Get(request.at("id"));
        return row ? memory(*row) : Json(nullptr);
    }
    if (op == "list") {
        return memories(agent.List(number(request, "offset", 0), number(request, "limit", 100)));
    }
    if (op == "delete") {
        return agent.Delete(request.at("id"));
    }
    if (op == "compact") {
        return agent.Compact();
    }
    if (op == "wait") {
        if (request.contains("timeout_ms")) {
            const auto timeout = number(request, "timeout_ms", 0);
            if (timeout >
                static_cast<uint64_t>(std::chrono::nanoseconds::max().count()) / 2000000) {
                throw std::invalid_argument("Timeout too large");
            }
            return agent.WaitForBackground(std::chrono::milliseconds(timeout));
        }
        agent.WaitForBackground();
        return true;
    }
    throw std::invalid_argument("Unknown agent operation");
}

vsag_error_t*
create_agent(const char* options,
             vsag_agent_callback_fn callback,
             void* user_data,
             vsag_agent_t** out_agent,
             bool native_oss) {
    return vsag::c_api::guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_agent != nullptr, "out_agent is NULL");
        *out_agent = nullptr;
        VSAG_REQUIRE(options != nullptr, "Missing agent options");
        VSAG_REQUIRE(native_oss || callback != nullptr, "Missing storage callback");
        try {
            const auto input = Json::parse(options);
            auto host = callback ? std::make_shared<HostStore>(callback, user_data) : nullptr;
            auto config = options_from(input, host);
            std::shared_ptr<vsag::AgentStore> store = host;
            if (native_oss) {
                store = vsag::CreateOSSStore(oss_from(input.at("oss")));
            }
            *out_agent = new VsagAgent{vsag::PersonAgent(std::move(store), std::move(config))};
            return nullptr;
        } catch (const Json::exception&) {
            return vsag::c_api::invalid_argument("Invalid agent configuration");
        }
    });
}

}  // namespace

vsag_error_t*
vsag_agent_create(const char* options,
                  vsag_agent_callback_fn callback,
                  void* user_data,
                  vsag_agent_t** out_agent) {
    return create_agent(options, callback, user_data, out_agent, false);
}

vsag_error_t*
vsag_agent_create_oss(const char* options,
                      vsag_agent_callback_fn callback,
                      void* user_data,
                      vsag_agent_t** out_agent) {
    return create_agent(options, callback, user_data, out_agent, true);
}

vsag_error_t*
vsag_agent_call(vsag_agent_t* agent,
                const char* request,
                const float* vectors,
                uint64_t rows,
                uint64_t dim,
                char** out_json) {
    return vsag::c_api::guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_json != nullptr, "out_json is NULL");
        *out_json = nullptr;
        VSAG_REQUIRE(agent != nullptr && request != nullptr, "Missing agent or request");
        try {
            const auto parsed = Json::parse(request);
            const auto result = execute(agent->value, parsed, vectors, rows, dim);
            if (parsed.at("op") == "wait" && result == false) {
                return vsag::c_api::make_error(VSAG_AGENT_TIMEOUT,
                                               "Agent maintenance is still running");
            }
            *out_json = vsag::c_api::copy_string(result.dump());
            return nullptr;
        } catch (const vsag::AgentWriteConflict& error) {
            return vsag::c_api::make_error(VSAG_AGENT_WRITE_CONFLICT, error.what());
        } catch (const CallbackError& error) {
            return vsag::c_api::make_error(VSAG_AGENT_CALLBACK_ERROR, error.what(), error.tag);
        } catch (const Json::exception&) {
            return vsag::c_api::invalid_argument("Invalid agent request");
        }
    });
}

uint64_t
vsag_agent_callback_tag(const vsag_error_t* error) {
    return error == nullptr ? 0 : error->callback_tag;
}

void
vsag_agent_destroy(vsag_agent_t* agent) {
    delete agent;
}

vsag_error_t*
vsag_oss_ivf_train_centroids(const char* options,
                             float* out_centroids,
                             uint64_t value_count,
                             uint64_t* out_total_rows,
                             uint32_t* out_sampled_rows) {
    return with_centroids(
        options,
        out_centroids,
        value_count,
        [&](const vsag::OSSConfig& oss,
            const std::string& key,
            uint32_t dim,
            uint32_t buckets,
            const Json& input) {
            if (out_total_rows == nullptr || out_sampled_rows == nullptr) {
                throw std::invalid_argument("Missing OSS IVF row counts");
            }
            vsag::OSSIVFOptions config;
            config.dim = dim;
            config.buckets_count = buckets;
            config.format = input.value("format", config.format);
            config.sample_rows = ivf_uint32(input, "sample_rows", config.sample_rows);
            config.iterations = ivf_uint32(input, "iterations", config.iterations);
            config.seed = ivf_uint32(input, "seed", config.seed);
            config.block_bytes = number(input, "block_bytes", config.block_bytes);
            const auto shards = input.at("shards").get<std::vector<std::string>>();
            auto result = vsag::TrainIVFCentroidsFromOSS(oss, shards, key, config);
            *out_total_rows = result.total_rows;
            *out_sampled_rows = result.sampled_rows;
            return std::move(result.values);
        });
}

vsag_error_t*
vsag_oss_ivf_load_centroids(const char* options, float* out_centroids, uint64_t value_count) {
    return with_centroids(
        options,
        out_centroids,
        value_count,
        [](const vsag::OSSConfig& oss,
           const std::string& key,
           uint32_t dim,
           uint32_t buckets,
           const Json&) { return vsag::LoadIVFCentroidsFromOSS(oss, key, dim, buckets); });
}
