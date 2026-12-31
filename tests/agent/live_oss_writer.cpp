// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

// Driven by the live OSS test. Only the test process pauses, never the OSS server.
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "vsag/person_agent.h"

namespace {
using namespace std::chrono_literals;

std::string
required(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        throw std::invalid_argument(std::string("Missing ") + name);
    }
    return value;
}

[[noreturn]] void
await_kill() {
    // If the driver dies, never resume the interrupted publication or join a paused worker.
    std::this_thread::sleep_for(180s);
    std::cerr << "Timed out waiting for the driver to terminate the writer\n";
    std::_Exit(1);
}

class LiveStore final : public vsag::AgentStore {
public:
    LiveStore(const vsag::OSSConfig& config, std::string stage)
        : oss_(vsag::CreateOSSStore(config)), stage_(std::move(stage)) {
    }

    std::optional<uint64_t>
    Size(const std::string& key) override {
        ++other;
        return oss_->Size(key);
    }

    std::optional<std::string>
    Get(const std::string& key, uint64_t offset) override {
        if (key.find("/snapshots/") != std::string::npos) {
            ++snapshots;
        } else if (key.find("/segments/") != std::string::npos) {
            ++segments;
        } else {
            ++other;
        }
        return oss_->Get(key, offset);
    }

    std::optional<std::pair<std::string, uint64_t>>
    Tail(const std::string& key, uint64_t length) override {
        if (key.ends_with("/manifest") && length == 65) {
            ++tails;
        } else {
            ++other;
        }
        return oss_->Tail(key, length);
    }

    void
    Append(const std::string& key, uint64_t position, const std::string& data) override {
        const bool manifest = key.ends_with("/manifest");
        if (manifest && stage_ == "before") {
            paused.set_value();
            await_kill();
        }
        oss_->Append(key, position, data);
        // Drop the first data response after OSS accepted it. Confirmation must
        // read back the entire batch at its original position, without re-appending.
        if (data.find(R"("op":"upsert")") != std::string::npos && ++batches == 1 &&
            stage_ == "before") {
            throw std::runtime_error("Simulated loss of an OSS append acknowledgement");
        }
        if (manifest && stage_ == "after") {
            paused.set_value();
            await_kill();
        }
    }

    void
    Put(const std::string& key, const std::string& data) override {
        oss_->Put(key, data);
    }

    void
    Delete(const std::string& key) override {
        oss_->Delete(key);
    }

    std::promise<void> paused;
    std::atomic<uint64_t> tails{0};
    std::atomic<uint64_t> snapshots{0};
    std::atomic<uint64_t> segments{0};
    std::atomic<uint64_t> other{0};
    std::atomic<uint64_t> batches{0};

private:
    std::shared_ptr<vsag::AgentStore> oss_;
    std::string stage_;
};

void
add(vsag::PersonAgent& agent, uint64_t begin, uint64_t end) {
    std::vector<std::vector<float>> vectors;
    std::vector<std::string> ids;
    std::vector<std::string> texts;
    std::vector<std::string> metadata;
    for (uint64_t id = begin; id < end; ++id) {
        auto& row = vectors.emplace_back(64);
        for (uint64_t i = 0; i < row.size(); ++i) {
            row[i] = static_cast<float>((id * 17 + i * 13 + id * i * 7) % 1031 + 1);
        }
        auto n = std::to_string(id);
        ids.push_back("r" + n);
        texts.push_back("记忆-" + n);
        metadata.push_back(R"({"seq":)" + n + "}");
    }
    auto rows = agent.AddBatch(vectors, ids, texts, metadata);
    if (rows.size() != ids.size()) {
        throw std::runtime_error("Incomplete batch acknowledgement");
    }
    for (uint64_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        if (row.id != ids[i] || row.text != texts[i] || row.metadata != metadata[i] ||
            row.created_at != rows.front().created_at || row.updated_at != row.created_at) {
            throw std::runtime_error("Unexpected batch acknowledgement");
        }
    }
    std::cout << "ACK " << begin << ' ' << end << ' ' << rows.front().created_at << '\n'
              << std::flush;
}
}  // namespace

int
main(int argc, char** argv) {
    // Keep the agent alive on failure. Its destructor would join the intentionally paused worker.
    std::unique_ptr<vsag::PersonAgent> agent;
    try {
        const std::string stage = argc == 2 ? argv[1] : "";
        const auto prefix = required("OSS_PREFIX");
        const auto run = prefix.substr(prefix.rfind('/') + 1);
        if ((stage != "before" && stage != "after" && stage != "verify") || run.size() != 32 ||
            run.find_first_not_of("0123456789abcdef") != std::string::npos) {
            throw std::invalid_argument("Run through the live OSS test with a unique prefix");
        }
        const auto* endpoint = std::getenv("OSS_ENDPOINT");
        const vsag::OSSConfig oss{required("OSS_BUCKET"),
                                  required("OSS_REGION"),
                                  prefix,
                                  endpoint != nullptr ? endpoint : ""};
        auto store = std::make_shared<LiveStore>(oss, stage);
        const bool before = stage == "before";
        vsag::PersonAgentOptions options;
        options.segment_events = 64;
        // After the first crash, two sealed segments still follow the 256-row snapshot.
        options.compact_after_segments = before ? 2 : 4;
        agent = std::make_unique<vsag::PersonAgent>(store, options);
        const auto count = agent->List(0, 1000).size();
        if (stage == "verify") {
            std::cout << "VERIFY " << count << ' ' << store->tails << ' ' << store->snapshots << ' '
                      << store->segments << ' ' << store->other << '\n'
                      << std::flush;
            return 0;
        }
        if (count != (before ? 256 : 391)) {
            throw std::runtime_error("Unexpected initial row count");
        }
        const uint64_t boundary = before ? 384 : 512;
        add(*agent, count, boundary - 64);
        add(*agent, boundary - 64, boundary);
        if (store->paused.get_future().wait_for(120s) != std::future_status::ready) {
            agent->WaitForBackground(0ms);
            throw std::runtime_error("Automatic snapshot did not reach manifest publication");
        }
        // Foreground reads and writes must complete while the worker is paused.
        add(*agent, boundary, boundary + 7);
        if (store->batches != 3 || !agent->Get("r" + std::to_string(boundary + 6))) {
            throw std::runtime_error("Unexpected append count or missing acknowledged tail row");
        }
        std::cout << "READY " << stage << ' ' << boundary + 7 << '\n' << std::flush;
        await_kill();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n' << std::flush;
        std::_Exit(1);
    }
}
