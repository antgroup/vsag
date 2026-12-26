// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "vsag/person_agent.h"

namespace {

void
check(bool ok, const char* label) {
    if (!ok) {
        throw std::runtime_error(label);
    }
}

template <typename Error = std::runtime_error, typename Operation>
void
expect_error(Operation op) {
    try {
        op();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Expected operation to fail");
}

void
exercise(const std::string& endpoint) {
    const vsag::OSSConfig config{"test-bucket", "cn-hangzhou", "agents/茶 +%/", endpoint};
    auto bad_location = config;
    bad_location.bucket = "invalid_bucket";
    expect_error<std::invalid_argument>([&] { vsag::CreateOSSStore(bad_location); });
    bad_location = config;
    bad_location.region = "cn-hangzhou/other";
    expect_error<std::invalid_argument>([&] { vsag::CreateOSSStore(bad_location); });
    for (const auto* bad : {"", "/root", "a//b", "a/..", "a/ ./b", "a\\b"}) {
        auto invalid = config;
        invalid.prefix = bad;
        expect_error<std::invalid_argument>([&] { vsag::CreateOSSStore(invalid); });
    }
    for (const auto* bad : {"http://oss.example", "https://user@host", "https://host/path"}) {
        auto invalid = config;
        invalid.endpoint = bad;
        expect_error<std::invalid_argument>([&] { vsag::CreateOSSStore(invalid); });
    }

    auto store = vsag::CreateOSSStore(config);
    expect_error<std::invalid_argument>([&] { store->Get("../other"); });
    expect_error<std::invalid_argument>([&] { store->Tail("events", 0); });
    expect_error<std::invalid_argument>(
        [&] { store->Append("events", std::numeric_limits<uint64_t>::max(), "x"); });

    check(!store->Size("events"), "Missing HEAD");
    check(!store->Tail("events", 3), "Missing suffix");
    expect_error([&] { store->Size("bad-bucket"); });
    expect_error([&] { store->Tail("bad-bucket", 3); });
    expect_error([&] { store->Delete("denied"); });

    const std::string bytes("a\0b", 3);
    store->Append("events", 0, bytes);
    store->Append("events", 3, "xyz");
    expect_error([&] { store->Append("events", 3, "xyz"); });
    expect_error([&] { store->Append("bad-ack", 0, bytes); });
    expect_error([&] { store->Append("missing-ack", 0, bytes); });
    expect_error([&] { store->Append("duplicate-ack", 0, bytes); });
    expect_error([&] { store->Get("truncated"); });
    check(store->Size("events") == 6, "Object length");
    check(store->Get("events") == bytes + "xyz", "Binary body");
    check(store->Get("events", 3) == "xyz", "Offset");
    const auto tail = store->Tail("events", 3);
    check(tail && tail->first == "xyz" && tail->second == 6, "Suffix and size");
    expect_error<vsag::AgentInvalidOffset>([&] { store->Get("events", 6); });
    expect_error([&] { store->Tail("events", 7); });

    for (const auto* key : {"ignored-range", "wrong-range"}) {
        store->Put(key, bytes);
        expect_error([&] { store->Get(key, 1); });
        expect_error([&] { store->Tail(key, 2); });
    }
    auto writer = std::async(std::launch::async, [&] { store->Put("snapshot", bytes); });
    check(store->Get("events", 2) == "bxyz", "Read during upload");
    writer.get();
    check(store->Get("snapshot") == bytes, "Snapshot");
    expect_error([&] { store->Append("snapshot", 3, "more"); });
    store->Delete("snapshot");
    store->Delete("snapshot");
    check(!store->Get("snapshot"), "Deletion");
}

}  // namespace

int
main(int argc, char** argv) {
    try {
        check(argc == 2, "Run through tests/agent/oss_stub.py");
        exercise(argv[1]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
