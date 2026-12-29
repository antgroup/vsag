// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <vsag/oss_ivf.h>
#include <vsag/vsag.h>

#include <charconv>
#include <cstdlib>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

namespace {
std::string
required(const char* name) {
    const auto* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        throw std::invalid_argument(std::string("Set ") + name);
    }
    return value;
}

uint32_t
positive(std::string_view text) {
    uint32_t value = 0;
    const auto* end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || ptr != end || value == 0) {
        throw std::invalid_argument("Expected a positive integer");
    }
    return value;
}

// Each shard worker can run this independently, using the same immutable OSS key.
vsag::IndexPtr
make_shard(const vsag::OSSConfig& oss, const std::string& key, uint32_t dim, uint32_t buckets) {
    auto values = vsag::LoadIVFCentroidsFromOSS(oss, key, dim, buckets);
    const nlohmann::json config = {{"dtype", "float32"},
                                   {"metric_type", "l2"},
                                   {"dim", dim},
                                   {"index_param",
                                    {{"ivf_train_type", "precomputed"},
                                     {"buckets_count", buckets},
                                     {"base_quantization_type", "fp32"},
                                     {"use_route_graph", false}}}};
    auto index = vsag::Factory::CreateIndex("ivf", config.dump()).value();
    auto centers = vsag::Dataset::Make();
    centers->NumElements(buckets)->Dim(dim)->Float32Vectors(values.data())->Owner(false);
    if (auto trained = index->Train(centers); !trained.has_value()) {
        throw std::runtime_error(trained.error().message);
    }
    // index->Add(local_rows) can now populate this shard with its own vectors and IDs.
    return index;
}
}  // namespace

int
main(int argc, char** argv) {
    if (argc < 6) {
        std::cout << "Usage: 411_ivf_oss_centroids DIM BUCKETS raw|fbin|fvecs OUTPUT SHARD...\n";
        return argc == 1 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    try {
        vsag::init();
        const auto* endpoint = std::getenv("OSS_ENDPOINT");
        const vsag::OSSConfig oss{required("OSS_BUCKET"),
                                  required("OSS_REGION"),
                                  required("OSS_PREFIX"),
                                  endpoint != nullptr ? endpoint : ""};
        vsag::OSSIVFOptions options;
        options.dim = positive(argv[1]);
        options.buckets_count = positive(argv[2]);
        options.format = argv[3];
        const std::string output = argv[4];
        const std::vector<std::string> shards(argv + 5, argv + argc);
        const auto result = vsag::TrainIVFCentroidsFromOSS(oss, shards, output, options);
        std::cout << "Trained on " << result.sampled_rows << " of " << result.total_rows
                  << " rows. Published " << options.buckets_count << " centers to " << output
                  << '\n';
        auto index = make_shard(oss, output, options.dim, options.buckets_count);
        std::cout << "Shard ready for Add, document count = " << index->GetNumElements() << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
