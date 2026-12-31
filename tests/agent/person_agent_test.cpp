// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "vsag/person_agent.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <future>
#include <limits>
#include <map>
#include <mutex>

namespace vsag {
namespace {

using namespace std::chrono_literals;

// Only inspect the counters and objects after background work has drained.
struct MemoryStore : AgentStore {
    std::mutex mutex;
    std::map<std::string, std::string> objects;
    std::vector<std::string> reads;
    std::vector<std::string> appends;
    uint64_t heads{0};
    uint64_t index_writes{0};
    bool lose_ack{false};
    bool truncate_readback{false};
    bool fail_delete{false};
    std::function<void()> before_append;
    std::function<void()> before_snapshot;

    std::optional<uint64_t>
    Size(const std::string& key) override {
        std::lock_guard lock(mutex);
        ++heads;
        if (objects.count(key) == 0) {
            return std::nullopt;
        }
        return objects.at(key).size();
    }

    std::optional<std::string>
    Get(const std::string& key, uint64_t offset) override {
        std::lock_guard lock(mutex);
        reads.push_back(key);
        if (objects.count(key) == 0) {
            return std::nullopt;
        }
        const auto& data = objects.at(key);
        if (offset >= data.size()) {
            throw AgentInvalidOffset("invalid range");
        }
        auto tail = data.substr(offset);
        if (std::exchange(truncate_readback, false)) {
            return tail.substr(0, tail.find('\n') + 1);
        }
        return tail;
    }

    std::optional<std::pair<std::string, uint64_t>>
    Tail(const std::string& key, uint64_t length) override {
        std::lock_guard lock(mutex);
        reads.push_back(key);
        if (objects.count(key) == 0) {
            return std::nullopt;
        }
        const auto& data = objects.at(key);
        if (data.size() < length) {
            throw AgentInvalidOffset("short suffix");
        }
        return std::make_pair(data.substr(data.size() - length), data.size());
    }

    void
    Append(const std::string& key, uint64_t position, const std::string& data) override {
        std::unique_lock lock(mutex);
        if (auto hook = std::exchange(before_append, {})) {
            lock.unlock();
            hook();
            lock.lock();
        }
        if (objects[key].size() != position || objects[key] == "compacted\n") {
            throw AgentAppendConflict("position conflict");
        }
        objects[key] += data;
        appends.push_back(data);
        if (std::exchange(lose_ack, false)) {
            throw std::runtime_error("timeout");
        }
    }

    void
    Put(const std::string& key, const std::string& data) override {
        std::unique_lock lock(mutex);
        if (key.find("/snapshots/") != std::string::npos) {
            if (auto hook = std::exchange(before_snapshot, {})) {
                lock.unlock();
                hook();
                lock.lock();
            }
        } else if (key.find("/index.vsag") != std::string::npos) {
            ++index_writes;
        }
        objects[key] = data;
    }

    void
    Delete(const std::string& key) override {
        std::lock_guard lock(mutex);
        if (fail_delete) {
            throw std::runtime_error("permission denied");
        }
        objects.erase(key);
    }

    [[nodiscard]] std::string
    Key(const std::string& part) const {
        for (const auto& item : objects) {
            if (item.first.find(part) != std::string::npos) {
                return item.first;
            }
        }
        throw std::runtime_error("missing " + part);
    }
};

TEST_CASE("Agent appends one batch, retries without writing and rebuilds a damaged index",
          "[agent]") {
    auto store = std::make_shared<MemoryStore>();
    PersonAgent agent(store);
    const std::vector<std::vector<float>> vectors{{1, 0}, {0, 1}, {-1, 0}};
    const std::vector<std::string> ids{"a", "b", "c"};
    const std::vector<std::string> texts{"绿茶", "coffee", "milk"};
    const std::vector<std::string> metadata{R"({"tags":["饮料"]})", "{}", R"({"cold":true})"};
    const auto rows = agent.AddBatch(vectors, ids, texts, metadata);
    REQUIRE(rows.size() == ids.size());
    for (uint64_t i = 0; i < rows.size(); ++i) {
        REQUIRE(rows[i].id == ids[i]);
        REQUIRE(rows[i].text == texts[i]);
        REQUIRE(rows[i].metadata == metadata[i]);
    }
    const auto retry = agent.Add(vectors, ids, texts, metadata);
    REQUIRE(retry.at(0).updated_at == rows[0].updated_at);
    agent.WaitForBackground();
    REQUIRE(store->heads == 1);
    REQUIRE(store->appends.size() == 1);
    const auto& data = store->appends.front();
    REQUIRE(std::count(data.begin(), data.end(), '\n') == 3);
    REQUIRE(store->index_writes == 1);
    store->objects.at(store->Key("/index.vsag")) = "corrupt";

    PersonAgent reader(store);
    const auto saved = reader.Get("a");
    REQUIRE((saved && saved->text == texts[0]));
    REQUIRE(reader.List(1, 1).at(0).id == "b");
    const auto hits = reader.SearchVector({1, 0}, 1, R"({"cold":true})");
    REQUIRE(hits.size() == 1);
    REQUIRE(hits[0].memory.id == "c");
    REQUIRE(hits[0].score < -0.99F);
    REQUIRE(reader.SearchVector({1, 0}, 1, R"({"cold":1})").empty());
    const auto update = reader.Add({0, -1}, "a", "new");
    REQUIRE(update.created_at == rows[0].created_at);
    REQUIRE(reader.SearchVector({0, -1}, 1).at(0).memory.id == "a");
    REQUIRE(reader.Delete("a"));
    REQUIRE_FALSE(reader.Delete("a"));
    REQUIRE_FALSE(agent.Get("a").has_value());
    REQUIRE(agent.SearchVector({1, 0}, 1).at(0).memory.id == "b");
}

TEST_CASE("Agent rejects an invalid row before committing any batch prefix", "[agent]") {
    auto store = std::make_shared<MemoryStore>();
    PersonAgent agent(store);
    const std::vector<std::vector<float>> vectors{{1, 0}, {0, 1}};
    REQUIRE_THROWS_AS(agent.AddBatch({}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch(vectors, {"a", "a"}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch(vectors, {"a", "../b"}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch(vectors, {"a"}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch(vectors, {}, {"a"}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch(vectors, {}, {"a", " "}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch(vectors, {}, {"a", "\xff"}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch(vectors, {}, {}, {"{}"}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch(vectors, {}, {}, {"{}", "[]"}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch(vectors, {}, {}, {"{}", R"({"id":018446744073709551617})"}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(agent.Add({1}, "x", "text", R"({"id":-9223372036854775809x})"),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch(vectors, {}, {}, {"{}", "{"}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch({{1}, {0, 1}}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.AddBatch({{1}, {0}}), std::invalid_argument);
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    REQUIRE_THROWS_AS(agent.AddBatch({{1}, {nan}}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.Remember("tea"), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.Search("tea"), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.List(0, 0), std::invalid_argument);
    REQUIRE(store->objects.empty());
    const auto generated = agent.AddBatch(vectors);
    REQUIRE_FALSE(generated.at(0).id.empty());
    REQUIRE(generated.at(0).id != generated.at(1).id);
    REQUIRE_FALSE(generated.at(1).text.has_value());
    REQUIRE_THROWS_AS(agent.Add({1}), std::invalid_argument);
    REQUIRE_THROWS_AS(agent.SearchVector({1, 0}, 0), std::invalid_argument);
    REQUIRE(agent.List().size() == 2);
    const std::string numeric =
        R"({"id":"18446744073709551617","max":18446744073709551615,"value":1e+30})";
    agent.Add({1, 0}, "numeric", "text", numeric);
    REQUIRE(agent.Compact());
    const auto saved = PersonAgent(store).Get("numeric");
    REQUIRE((saved && saved->metadata == numeric));
}

TEST_CASE("Agent preserves large JSON integers across journal replay, filtering and compaction",
          "[agent]") {
    auto store = std::make_shared<MemoryStore>();
    PersonAgent writer(store);
    const std::string array = "[4,-9223372036854775809," + std::string(400, '9') + "]";
    const std::string fields = R"("id":18446744073709551617,"quoted":"\"-9223372036854775809")";
    const auto metadata = R"({"arr":)" + array + "," + fields + "}";
    const auto first =
        writer.Add({1, 0}, "large", "text", "{" + fields + R"(,"arr":)" + array + "}");
    REQUIRE(first.metadata == metadata);
    writer.WaitForBackground();
    REQUIRE(store->appends.front().find(metadata) != std::string::npos);
    PersonAgent reader(store);
    const auto retry = reader.Add({1, 0}, "large", "text", metadata);
    REQUIRE(retry.updated_at == first.updated_at);
    REQUIRE(store->appends.size() == 1);
    REQUIRE(reader.SearchVector({1, 0}, 1, R"({"id":18446744073709551616})").empty());
    REQUIRE(reader.SearchVector({1, 0}, 1, R"({"id":"18446744073709551617"})").empty());
    REQUIRE(reader.SearchVector({1, 0}, 1, R"({"id":18446744073709551617})").size() == 1);
    REQUIRE(reader.Compact());
    const auto saved = PersonAgent(store).Get("large");
    REQUIRE((saved && saved->metadata == metadata));
}

TEST_CASE("Agent accepts only a full batch at the requested offset after timeout", "[agent]") {
    auto store = std::make_shared<MemoryStore>();
    PersonAgent writer(store);
    writer.Add({1, 0}, "old");
    writer.WaitForBackground();
    const std::vector<std::vector<float>> vectors{{1, 0}, {0, 1}};
    const std::vector<std::string> ids{"new", "other"};
    SECTION("the server rejects an append without changing the log") {
        store->before_append = [] { throw std::runtime_error("offline"); };
        REQUIRE_THROWS(writer.AddBatch(vectors, ids));
        REQUIRE(writer.List().size() == 1);
        REQUIRE(PersonAgent(store).List().at(0).id == "old");
    }
    SECTION("a competing writer wins the same position") {
        store->before_append = [&] { PersonAgent(store).Add({0, 1}, "winner"); };
        REQUIRE_THROWS_AS(writer.AddBatch(vectors, ids), AgentWriteConflict);
        REQUIRE_FALSE(writer.Get("new").has_value());
        REQUIRE(writer.Get("winner").has_value());
    }
    SECTION("a competing write at the seal offset leaves no unlinked successor") {
        store->before_append = [&] {
            store->before_append = [&] { PersonAgent(store).Add({0, 1}, "winner"); };
        };
        REQUIRE_THROWS_AS(writer.Compact(), AgentWriteConflict);
        writer.WaitForBackground();
        REQUIRE(std::none_of(store->objects.begin(), store->objects.end(), [](const auto& pair) {
            return pair.first.find("/segments/") != std::string::npos;
        }));
        REQUIRE(writer.Get("winner").has_value());
    }
    SECTION("reply lost after a successful write") {
        store->lose_ack = true;
        REQUIRE(writer.AddBatch(vectors, ids).size() == 2);
        REQUIRE(PersonAgent(store).List().size() == 3);
    }
    SECTION("readback returns only the first record") {
        store->lose_ack = true;
        store->truncate_readback = true;
        REQUIRE_THROWS(writer.AddBatch(vectors, ids));
        REQUIRE(writer.List().size() == 3);
        REQUIRE(writer.AddBatch(vectors, ids).size() == 2);
        writer.WaitForBackground();
        REQUIRE(store->appends.size() == 2);
    }
}

TEST_CASE("Agent keeps the journal available during embedding", "[agent][concurrent]") {
    auto store = std::make_shared<MemoryStore>();
    std::promise<void> started;
    std::promise<void> release;
    PersonAgentOptions options;
    options.embed = [&](const std::string&) {
        started.set_value();
        if (release.get_future().wait_for(15s) != std::future_status::ready) {
            throw std::runtime_error("embedding blocked foreground");
        }
        return std::vector<float>{1, 0};
    };
    PersonAgent agent(store, options);

    SECTION("a query sees its original rows even after replacement and compaction") {
        SECTION("cached index") {
            agent.Add({1, 0}, "old");
            agent.WaitForBackground();
        }
        SECTION("cold index") {
            PersonAgent(store).Add({1, 0}, "old");
        }
        auto query = std::async(std::launch::async, [&] { return agent.Search("query"); });
        REQUIRE(started.get_future().wait_for(5s) == std::future_status::ready);
        auto foreground = std::async(std::launch::async, [&] {
            agent.Delete("old");
            agent.Add({0, 1}, "new");
            agent.Compact();
            agent.WaitForBackground();
            return agent.SearchVector({0, 1});
        });
        const auto status = foreground.wait_for(5s);
        release.set_value();
        REQUIRE(status == std::future_status::ready);
        REQUIRE(foreground.get().at(0).memory.id == "new");
        REQUIRE(query.get().at(0).memory.id == "old");
        REQUIRE_FALSE(agent.Get("old"));
        REQUIRE(agent.SearchVector({0, 1}).at(0).memory.id == "new");
    }

    SECTION("a text write reuses a matching vector committed during embedding") {
        auto writing = std::async(std::launch::async, [&] { return agent.Remember("tea", "a"); });
        REQUIRE(started.get_future().wait_for(5s) == std::future_status::ready);
        auto direct = std::async(std::launch::async, [&] { return agent.Add({0, 1}, "a", "tea"); });
        const auto status = direct.wait_for(5s);
        release.set_value();
        REQUIRE(status == std::future_status::ready);
        REQUIRE(writing.get().updated_at == direct.get().updated_at);
        agent.WaitForBackground();
        REQUIRE(store->appends.size() == 1);
        REQUIRE(PersonAgent(store).SearchVector({0, 1}).at(0).score > 0.99F);
    }

    SECTION("a failed refresh cannot redirect a pending write to a missing segment") {
        auto writing = std::async(std::launch::async, [&] { return agent.Remember("tea", "a"); });
        REQUIRE(started.get_future().wait_for(5s) == std::future_status::ready);
        PersonAgent other(store);
        other.Add({0, 1}, "b");
        REQUIRE(other.Compact());
        other.WaitForBackground();
        const auto segment = store->Key("/segments/");
        store->objects.erase(segment);
        REQUIRE_THROWS(agent.List());
        release.set_value();
        REQUIRE_THROWS(writing.get());
        REQUIRE(store->objects.count(segment) == 0);
    }
}

TEST_CASE("Agent reads and writes during snapshot upload, then restores only the latest tail",
          "[agent][concurrent]") {
    auto store = std::make_shared<MemoryStore>();
    PersonAgentOptions options;
    options.segment_events = 2;
    options.compact_after_segments = 1;
    std::promise<void> started;
    std::promise<void> release;
    store->before_snapshot = [&] {
        started.set_value();
        if (release.get_future().wait_for(15s) != std::future_status::ready) {
            throw std::runtime_error("snapshot blocked foreground");
        }
    };
    PersonAgent writer(store, options);
    writer.AddBatch({{1, 0}, {0, 1}}, {"a", "b"});
    REQUIRE(started.get_future().wait_for(5s) == std::future_status::ready);
    auto foreground = std::async(std::launch::async, [&] {
        writer.Add({-1, 0}, "c");
        return writer.SearchVector({-1, 0}, 1);
    });
    const auto status = foreground.wait_for(5s);
    release.set_value();
    REQUIRE(status == std::future_status::ready);
    REQUIRE(foreground.get().at(0).memory.id == "c");
    writer.WaitForBackground();
    const auto old = store->Key("/snapshots/");
    REQUIRE(writer.Delete("a"));
    writer.WaitForBackground();
    REQUIRE(store->objects.count(old) == 0);
    writer.Add({0, -1}, "d");
    writer.WaitForBackground();
    store->reads.clear();
    PersonAgent reader(store);
    const auto rows = reader.List();
    REQUIRE(rows.size() == 3);
    REQUIRE(rows[0].id == "d");
    REQUIRE(rows[1].id == "c");
    REQUIRE(rows[2].id == "b");
    REQUIRE(store->reads.size() == 3);
    REQUIRE(store->reads[0] == store->Key("/manifest"));
    REQUIRE(store->reads[1] == store->Key("/snapshots/"));
    REQUIRE(store->reads[2] == store->Key("/segments/"));
}

TEST_CASE("Agent recovers a lost publication reply and a stale reader catches up", "[agent]") {
    auto store = std::make_shared<MemoryStore>();
    PersonAgentOptions options;
    options.segment_bytes = 1;
    options.compact_after_segments = 2;
    PersonAgent writer(store, options);
    const auto row = writer.Add({1, 0});
    writer.WaitForBackground();
    PersonAgent reader(store);
    REQUIRE(reader.SearchVector({1, 0}).at(0).memory.id == row.id);
    reader.WaitForBackground();
    store->before_snapshot = [&] { store->lose_ack = true; };
    REQUIRE(writer.Delete(row.id));
    writer.WaitForBackground();
    REQUIRE(store->objects.at(store->Key("/manifest")).size() == 65);
    REQUIRE(reader.List().empty());
    REQUIRE(PersonAgent(store).SearchVector({0, 1}).empty());
    REQUIRE_THROWS_AS(PersonAgent(store).Add({1}), std::invalid_argument);
    writer.Add({0, 1}, "next");
    REQUIRE(reader.SearchVector({0, 1}).at(0).memory.id == "next");
}

TEST_CASE("Agent scopes text memories and protects the recovery chain", "[agent]") {
    auto store = std::make_shared<MemoryStore>();
    PersonAgentOptions options;
    options.user_id = "a/b";
    options.agent_id = "c";
    uint64_t calls = 0;
    options.embed = [&](const std::string&) {
        ++calls;
        return std::vector<float>{1, 0};
    };
    PersonAgent writer(store, options);
    REQUIRE(writer.Search("empty").empty());
    REQUIRE(calls == 0);
    writer.Remember("绿茶", "tea");
    writer.Add({0, 1}, "milk", "milk");
    REQUIRE(calls == 1);
    REQUIRE(writer.Search("tea", 1).at(0).memory.id == "tea");
    REQUIRE(calls == 2);
    writer.WaitForBackground();
    SECTION("a corrupted event cannot be replayed") {
        store->objects.at(store->Key("/events")).front() ^= 1;
        REQUIRE_THROWS(PersonAgent(store, options).List());
    }
    SECTION("an unavailable segment fails closed and can be retried once restored") {
        auto events = store->objects.extract(store->Key("/events"));
        REQUIRE_THROWS(writer.List());
        store->objects.insert(std::move(events));
        REQUIRE(writer.List().size() == 2);
    }
    SECTION("a corrupted snapshot cannot be replayed") {
        REQUIRE(writer.Compact());
        REQUIRE_FALSE(writer.Compact());
        writer.WaitForBackground();
        store->objects.at(store->Key("/snapshots/")).front() ^= 1;
        REQUIRE_THROWS(PersonAgent(store, options).List());
    }
    SECTION("a failed snapshot leaves acknowledged rows recoverable") {
        store->before_snapshot = [] { throw std::runtime_error("offline"); };
        REQUIRE_THROWS(writer.Compact());
        REQUIRE(PersonAgent(store, options).List().size() == 2);
    }
    SECTION("a delayed publisher cannot overwrite a newer snapshot") {
        store->before_snapshot = [&] {
            PersonAgent other(store, options);
            other.Delete("tea");
            other.Compact();
        };
        REQUIRE_THROWS_AS(writer.Compact(), AgentWriteConflict);
        writer.WaitForBackground();
        REQUIRE(std::count_if(store->objects.begin(), store->objects.end(), [](const auto& pair) {
                    return pair.first.find("/snapshots/") != std::string::npos;
                }) == 1);
        REQUIRE_FALSE(writer.Get("tea").has_value());
        REQUIRE(PersonAgent(store, options).List().at(0).id == "milk");
    }
    SECTION("cleanup failure warns without invalidating the published snapshot") {
        REQUIRE(writer.Compact());
        writer.WaitForBackground();
        std::string warning;
        options.warning = [&](const std::string& value) { warning = value; };
        PersonAgent next(store, options);
        store->fail_delete = true;
        REQUIRE(next.Delete("tea"));
        REQUIRE(next.Compact());
        next.WaitForBackground();
        REQUIRE(warning.find("retire") != std::string::npos);
        REQUIRE(PersonAgent(store, options).List().at(0).id == "milk");
    }
    SECTION("restoring a snapshot needs no embedding and checks model and scope") {
        REQUIRE(writer.Compact());
        const auto restored = PersonAgent(store, options).Get("tea");
        REQUIRE((restored && restored->text == "绿茶"));
        REQUIRE(calls == 2);
        options.model = "other";
        REQUIRE_THROWS(PersonAgent(store, options).List());
        options.user_id = "a";
        options.agent_id = "b/c";
        REQUIRE(PersonAgent(store, options).List().empty());
    }
}

}  // namespace
}  // namespace vsag
