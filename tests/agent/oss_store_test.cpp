// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "agent/oss_range.h"
#include "vsag/oss_ivf.h"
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
exercise_ranges(const vsag::OSSConfig& config, vsag::AgentStore& store) {
    vsag::agent::OSSRangeReader reader(config);
    expect_error<std::logic_error>([&] { (void)reader.Read(0, 1); });
    const std::string data("a\0bcdefg", 8);
    store.Put("shard", data);
    check(reader.Open("shard") == data.size(), "Shard size");
    check(reader.Read(0, 3) == data.substr(0, 3), "First range");
    check(reader.Read(2, 4) == "bcde", "Interior range");
    check(reader.Read(7, 1) == "g", "Last byte");
    check(reader.Read(8, 0).empty(), "Empty range at EOF");
    expect_error<std::invalid_argument>([&] { (void)reader.Read(9, 0); });
    expect_error<std::invalid_argument>(
        [&] { (void)reader.Read(1, std::numeric_limits<uint64_t>::max()); });

    auto original = reader;
    store.Put("shard", "replaced");
    expect_error([&] { (void)reader.Read(0, 8); });
    check(reader.Open("shard") == 8 && reader.Read(0, 8) == "replaced", "Reopen shard");
    expect_error([&] { (void)original.Read(0, 8); });
    expect_error([&] { reader.Open("missing"); });
    expect_error<std::logic_error>([&] { (void)reader.Read(0, 1); });
    store.Put("missing-etag", data);
    expect_error([&] { reader.Open("missing-etag"); });
    for (const auto* key : {"ignored-range", "wrong-range", "wrong-etag", "short-range"}) {
        store.Put(key, data);
        reader.Open(key);
        expect_error([&] { (void)reader.Read(0, 3); });
    }

    reader.Put("output", data);
    expect_error([&] { reader.Put("output", "second"); });
    check(store.Get("output") == data, "Existing output preserved");
    expect_error([&] { reader.Put("raced-output", data); });
    check(store.Get("raced-output") == "winner", "Concurrent output preserved");
}

void
exercise_centroids(const vsag::OSSConfig& config) {
    // The loopback fixture supplies one row in small.fbin and three in large.fbin.
    // A mean of shard means would incorrectly produce (4, 8).
    vsag::OSSIVFOptions options;
    options.dim = 2;
    options.buckets_count = 1;
    options.block_bytes = 9;  // Enough for one row or the fbin header.
    options.iterations = 2;
    const auto trained = vsag::TrainIVFCentroidsFromOSS(
        config, {"ivf/small.fbin", "ivf/large.fbin"}, "ivf/centroids.fbin", options);
    check(trained.total_rows == 4 && trained.sampled_rows == 4, "Rows across shards");
    check(trained.values == std::vector<float>{6, 12}, "Row-weighted global centroid");
    check(vsag::LoadIVFCentroidsFromOSS(config, "ivf/centroids.fbin", 2, 1) == trained.values,
          "Reload centroids");
    // Equal payload size, different matrix shape.
    expect_error<std::invalid_argument>(
        [&] { vsag::LoadIVFCentroidsFromOSS(config, "ivf/centroids.fbin", 1, 2); });

    expect_error<std::invalid_argument>([&] {
        vsag::TrainIVFCentroidsFromOSS(
            config, {"ivf/small.fbin", "ivf/bad.fbin"}, "ivf/unpublished.fbin", options);
    });
    for (const auto* key : {"ivf/corrupt.fbin", "ivf/truncated.fbin", "ivf/short-range"}) {
        expect_error(
            [&] { vsag::TrainIVFCentroidsFromOSS(config, {"ivf/small.fbin"}, key, options); });
    }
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
    exercise_ranges(config, *store);
    exercise_centroids(config);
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
