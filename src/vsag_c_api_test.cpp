// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <vsag/logger.h>
#include <vsag/options.h>
#include <vsag/vsag_c_api.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "json_types.h"
#include "simd/fp32_simd.h"
#include "unittest.h"

namespace {

// Reproducible graph; parallel build behavior is covered by dedicated HGraph tests.
constexpr const char* index_param = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 64,
            "ef_construction": 200,
            "build_thread_count": 1,
            "alpha":1.2
        }
    }
)";
constexpr const char* index_name = "hgraph";
constexpr const char* search_parameters = R"({"hgraph": {"ef_search": 200}})";
constexpr int64_t num_vectors = 500;
constexpr int64_t dim = 128;

// Releases the error and returns its code, so a test can compare against VSAG_SUCCESS.
int32_t
code_of(vsag_error_t* error) {
    const auto code = vsag_error_code(error);
    vsag_error_destroy(error);
    return code;
}

#define REQUIRE_OK(expr) REQUIRE(code_of(expr) == VSAG_SUCCESS)

struct CStringDeleter {
    void
    operator()(char* str) const {
        vsag_string_destroy(str);
    }
};
using CStringPtr = std::unique_ptr<char, CStringDeleter>;

// Takes ownership of a JSON string returned by the C API and parses it.
vsag::JsonType
take_json(char* raw) {
    REQUIRE(raw != nullptr);
    CStringPtr guard(raw);
    return vsag::JsonType::Parse(raw);
}

struct DatasetDeleter {
    void
    operator()(vsag_dataset_t* dataset) const {
        vsag_dataset_destroy(dataset);
    }
};
struct IndexDeleter {
    void
    operator()(vsag_index_t* index) const {
        vsag_index_destroy(index);
    }
};
struct EngineDeleter {
    void
    operator()(vsag_engine_t* engine) const {
        vsag_engine_destroy(engine);
    }
};
struct OptionsDeleter {
    void
    operator()(vsag_engine_options_t* options) const {
        vsag_engine_options_destroy(options);
    }
};
struct FilterDeleter {
    void
    operator()(vsag_filter_t* filter) const {
        vsag_filter_destroy(filter);
    }
};
struct ResultDeleter {
    void
    operator()(vsag_search_result_t* result) const {
        vsag_search_result_destroy(result);
    }
};
using DatasetPtr = std::unique_ptr<vsag_dataset_t, DatasetDeleter>;
using IndexPtr = std::unique_ptr<vsag_index_t, IndexDeleter>;
using EnginePtr = std::unique_ptr<vsag_engine_t, EngineDeleter>;
using OptionsPtr = std::unique_ptr<vsag_engine_options_t, OptionsDeleter>;
using FilterPtr = std::unique_ptr<vsag_filter_t, FilterDeleter>;
using ResultPtr = std::unique_ptr<vsag_search_result_t, ResultDeleter>;

DatasetPtr
make_dense(const float* vectors, int64_t count, const int64_t* ids = nullptr) {
    vsag_dataset_t* raw = nullptr;
    REQUIRE_OK(vsag_dataset_create(&raw));
    DatasetPtr dataset(raw);
    REQUIRE_OK(vsag_dataset_set_num_elements(raw, count));
    REQUIRE_OK(vsag_dataset_set_dim(raw, dim));
    REQUIRE_OK(vsag_dataset_set_float32_vectors(raw, vectors));
    if (ids != nullptr) {
        REQUIRE_OK(vsag_dataset_set_ids(raw, ids));
    }
    return dataset;
}

IndexPtr
make_index(const char* name = index_name, const char* param = index_param) {
    vsag_index_t* raw = nullptr;
    REQUIRE_OK(vsag_index_create(name, param, &raw));
    REQUIRE(raw != nullptr);
    return IndexPtr(raw);
}

struct TestData {
    std::vector<int64_t> ids;
    std::vector<float> datas;

    TestData() : ids(num_vectors), datas(num_vectors * dim) {
        std::mt19937 rng(47);
        std::uniform_real_distribution<float> distrib;
        for (int64_t i = 0; i < num_vectors; ++i) {
            ids[i] = i;
        }
        for (auto& value : datas) {
            value = distrib(rng);
        }
    }

    IndexPtr
    BuildIndex() const {
        auto index = make_index();
        auto base = make_dense(datas.data(), num_vectors, ids.data());
        REQUIRE_OK(vsag_index_build(index.get(), base.get()));
        return index;
    }

    const float*
    Row(int64_t i) const {
        return datas.data() + i * dim;
    }

    // Every vector must find itself among its own top-10 results.
    void
    CheckIndex(const vsag_index_t* index) const {
        for (int64_t i = 0; i < num_vectors; ++i) {
            auto query = make_dense(Row(i), 1);
            vsag_search_result_t* raw = nullptr;
            REQUIRE_OK(
                vsag_index_knn_search(index, query.get(), 10, search_parameters, nullptr, &raw));
            ResultPtr result(raw);
            const auto* result_ids = vsag_search_result_ids(raw);
            REQUIRE(std::find(result_ids, result_ids + vsag_search_result_count(raw), i) !=
                    result_ids + vsag_search_result_count(raw));
        }
    }
};

}  // namespace

TEST_CASE("vsag_c_api error objects", "[vsag_c_api][ut]") {
    REQUIRE(vsag_c_api_version() == VSAG_C_API_VERSION);
    REQUIRE(vsag_error_code(nullptr) == VSAG_SUCCESS);
    REQUIRE(std::string(vsag_error_message(nullptr)).empty());
    vsag_error_destroy(nullptr);

    vsag_index_t* index = nullptr;
    auto* error = vsag_index_create("no_such_index", index_param, &index);
    REQUIRE(error != nullptr);
    REQUIRE(vsag_error_code(error) == VSAG_UNSUPPORTED_INDEX);
    REQUIRE(index == nullptr);
    REQUIRE_FALSE(std::string(vsag_error_message(error)).empty());
    vsag_error_destroy(error);

    REQUIRE(code_of(vsag_index_create(nullptr, index_param, &index)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_create(index_name, index_param, nullptr)) == VSAG_INVALID_ARGUMENT);
    vsag_index_destroy(nullptr);
    vsag_dataset_destroy(nullptr);
    vsag_filter_destroy(nullptr);
    vsag_search_result_destroy(nullptr);
}

TEST_CASE("vsag_c_api build, search and serialize", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();
    data.CheckIndex(index.get());

    int64_t count = 0;
    REQUIRE_OK(vsag_index_get_num_elements(index.get(), &count));
    REQUIRE(count == num_vectors);
    int64_t memory = 0;
    REQUIRE_OK(vsag_index_get_memory_usage(index.get(), &memory));
    REQUIRE(memory > 0);
    int32_t exist = 0;
    REQUIRE_OK(vsag_index_check_id_exist(index.get(), 3, &exist));
    REQUIRE(exist == 1);
    REQUIRE_OK(vsag_index_check_id_exist(index.get(), 100000, &exist));
    REQUIRE(exist == 0);
    int64_t min_id = -1;
    int64_t max_id = -1;
    REQUIRE_OK(vsag_index_get_min_max_id(index.get(), &min_id, &max_id));
    REQUIRE(min_id == 0);
    REQUIRE(max_id == num_vectors - 1);

    auto dir = fixtures::TempDir("vsag_c_api");
    auto path = dir.GenerateRandomFile();
    REQUIRE_OK(vsag_index_serialize_file(index.get(), path.data()));
    auto loaded = make_index();
    REQUIRE_OK(vsag_index_deserialize_file(loaded.get(), path.data()));
    data.CheckIndex(loaded.get());

    REQUIRE(code_of(vsag_index_serialize_file(index.get(), "/nonexistent_dir/index.bin")) !=
            VSAG_SUCCESS);
    REQUIRE(code_of(vsag_index_deserialize_file(loaded.get(), "/nonexistent_dir/index.bin")) !=
            VSAG_SUCCESS);
}

namespace {
struct MemoryStorage {
    std::vector<char> bytes;
    int writes_before_failure{-1};  // -1: never fail
    int reads_before_failure{-1};
};

int32_t
write_to_memory(void* user_data, uint64_t offset, uint64_t size, const void* data) {
    auto* storage = static_cast<MemoryStorage*>(user_data);
    if (storage->writes_before_failure == 0) {
        return -1;
    }
    if (storage->writes_before_failure > 0) {
        --storage->writes_before_failure;
    }
    if (storage->bytes.size() < offset + size) {
        storage->bytes.resize(offset + size);
    }
    std::memcpy(storage->bytes.data() + offset, data, size);
    return 0;
}

int32_t
read_from_memory(void* user_data, uint64_t offset, uint64_t size, void* dest) {
    auto* storage = static_cast<MemoryStorage*>(user_data);
    if (storage->reads_before_failure == 0 or offset + size > storage->bytes.size()) {
        return -1;
    }
    if (storage->reads_before_failure > 0) {
        --storage->reads_before_failure;
    }
    std::memcpy(dest, storage->bytes.data() + offset, size);
    return 0;
}

uint64_t
size_of_memory(void* user_data) {
    return static_cast<MemoryStorage*>(user_data)->bytes.size();
}
}  // namespace

TEST_CASE("vsag_c_api serialize through host storage", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();

    MemoryStorage storage;
    REQUIRE_OK(vsag_index_serialize_writer(index.get(), write_to_memory, &storage));
    REQUIRE_FALSE(storage.bytes.empty());

    auto loaded = make_index();
    REQUIRE_OK(
        vsag_index_deserialize_reader(loaded.get(), read_from_memory, size_of_memory, &storage));
    data.CheckIndex(loaded.get());

    // A failing write or read callback surfaces as an error instead of a partial success.
    MemoryStorage failing_writer;
    failing_writer.writes_before_failure = 0;
    REQUIRE(code_of(vsag_index_serialize_writer(index.get(), write_to_memory, &failing_writer)) !=
            VSAG_SUCCESS);
    MemoryStorage failing_reader{storage.bytes};
    failing_reader.reads_before_failure = 1;
    auto target = make_index();
    REQUIRE(code_of(vsag_index_deserialize_reader(
                target.get(), read_from_memory, size_of_memory, &failing_reader)) != VSAG_SUCCESS);

    REQUIRE(code_of(vsag_index_serialize_writer(nullptr, write_to_memory, &storage)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_serialize_writer(index.get(), nullptr, &storage)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_deserialize_reader(
                nullptr, read_from_memory, size_of_memory, &storage)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_deserialize_reader(
                target.get(), read_from_memory, nullptr, &storage)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_deserialize_reader(target.get(), nullptr, nullptr, &storage)) ==
            VSAG_INVALID_ARGUMENT);
}

TEST_CASE("vsag_c_api add, train, remove and update", "[vsag_c_api][ut]") {
    TestData data;
    {
        auto index = make_index();
        auto base = make_dense(data.datas.data(), num_vectors, data.ids.data());
        REQUIRE_OK(vsag_index_train(index.get(), base.get()));
        uint64_t failed = 99;
        REQUIRE_OK(vsag_index_add(index.get(), base.get(), &failed));
        REQUIRE(failed == 0);
        data.CheckIndex(index.get());
        // Adding the same ids again only reports failures; the index is unchanged.
        REQUIRE_OK(vsag_index_add(index.get(), base.get(), nullptr));
    }

    auto index = data.BuildIndex();

    uint64_t removed = 0;
    std::vector<int64_t> to_remove{1, 2, 100000};
    REQUIRE_OK(vsag_index_remove(index.get(), to_remove.data(), to_remove.size(), &removed));
    REQUIRE(removed == 2);
    REQUIRE_OK(vsag_index_remove(index.get(), nullptr, 0, nullptr));

    std::vector<int64_t> old_ids{3, 4, 5};
    std::vector<int64_t> new_ids{3000, 4000, 5000};
    REQUIRE_OK(vsag_index_update_ids(index.get(), old_ids.data(), new_ids.data(), 3));
    std::vector<float> vectors(3 * dim);
    REQUIRE_OK(vsag_index_get_vectors_by_ids(index.get(), new_ids.data(), 3, vectors.data()));
    for (int64_t i = 0; i < 3; ++i) {
        REQUIRE(std::equal(
            vectors.begin() + i * dim, vectors.begin() + (i + 1) * dim, data.Row(old_ids[i])));
    }
    REQUIRE(code_of(vsag_index_update_ids(index.get(), old_ids.data(), new_ids.data(), 1)) !=
            VSAG_SUCCESS);

    auto replacement = make_dense(data.Row(6), 1);
    REQUIRE_OK(vsag_index_update_vector(index.get(), 6, replacement.get(), 0));
    REQUIRE_OK(vsag_index_update_vector(index.get(), 7, replacement.get(), 1));
    std::vector<int64_t> updated{6, 7};
    REQUIRE_OK(vsag_index_get_vectors_by_ids(index.get(), updated.data(), 2, vectors.data()));
    for (int64_t i = 0; i < 2; ++i) {
        REQUIRE(
            std::equal(vectors.begin() + i * dim, vectors.begin() + (i + 1) * dim, data.Row(6)));
    }
}

TEST_CASE("vsag_c_api filters", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();
    auto query = make_dense(data.Row(10), 1);

    auto search = [&](const vsag_filter_t* filter) {
        vsag_search_result_t* raw = nullptr;
        REQUIRE_OK(
            vsag_index_knn_search(index.get(), query.get(), 20, search_parameters, filter, &raw));
        ResultPtr result(raw);
        const auto* ids = vsag_search_result_ids(raw);
        return std::vector<int64_t>(ids, ids + vsag_search_result_count(raw));
    };
    REQUIRE(search(nullptr)[0] == 10);

    vsag_filter_t* raw = nullptr;
    std::vector<int64_t> listed{10, 11, 12};
    REQUIRE_OK(vsag_filter_create_id_list(listed.data(), listed.size(), VSAG_FILTER_ALLOW, &raw));
    FilterPtr allow(raw);
    auto allowed = search(allow.get());
    REQUIRE(allowed.size() <= 3);
    for (auto id : allowed) {
        REQUIRE(std::count(listed.begin(), listed.end(), id) == 1);
    }

    REQUIRE_OK(vsag_filter_create_id_list(listed.data(), listed.size(), VSAG_FILTER_DENY, &raw));
    FilterPtr deny(raw);
    for (auto id : search(deny.get())) {
        REQUIRE(std::count(listed.begin(), listed.end(), id) == 0);
    }

    std::vector<uint8_t> bitmap((num_vectors + 7) / 8, 0);
    for (int64_t id = 0; id < num_vectors; id += 2) {
        bitmap[id >> 3] |= static_cast<uint8_t>(1U << (id & 7));
    }
    REQUIRE_OK(vsag_filter_create_bitmap(bitmap.data(), num_vectors, &raw));
    FilterPtr even(raw);
    auto evens = search(even.get());
    REQUIRE_FALSE(evens.empty());
    for (auto id : evens) {
        REQUIRE(id % 2 == 0);
    }

    REQUIRE_OK(vsag_filter_create_id_range(100, 199, &raw));
    FilterPtr range(raw);
    auto in_range = search(range.get());
    REQUIRE_FALSE(in_range.empty());
    for (auto id : in_range) {
        REQUIRE((id >= 100 and id <= 199));
    }

    REQUIRE(code_of(vsag_filter_create_id_list(nullptr, 1, VSAG_FILTER_ALLOW, &raw)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_filter_create_id_list(listed.data(), 3, 7, &raw)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_filter_create_bitmap(nullptr, 8, &raw)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_filter_create_id_range(0, 1, nullptr)) == VSAG_INVALID_ARGUMENT);
}

TEST_CASE("vsag_c_api range search and statistics", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();
    auto query = make_dense(data.Row(10), 1);

    vsag_search_result_t* raw = nullptr;
    REQUIRE_OK(vsag_index_range_search(
        index.get(), query.get(), 1e9F, 5, search_parameters, nullptr, &raw));
    ResultPtr limited(raw);
    REQUIRE(vsag_search_result_count(raw) == 5);

    REQUIRE_OK(vsag_index_range_search(
        index.get(), query.get(), 0.0001F, -1, search_parameters, nullptr, &raw));
    ResultPtr tight(raw);
    REQUIRE(vsag_search_result_count(raw) >= 1);
    REQUIRE(vsag_search_result_ids(raw)[0] == 10);
    REQUIRE(vsag_search_result_distances(raw)[0] == 0.0F);

    REQUIRE(code_of(vsag_index_range_search(
                index.get(), query.get(), 1.0F, 0, search_parameters, nullptr, &raw)) ==
            VSAG_INVALID_ARGUMENT);

    REQUIRE_OK(
        vsag_index_knn_search(index.get(), query.get(), 5, search_parameters, nullptr, &raw));
    ResultPtr searched(raw);
    REQUIRE_FALSE(std::string(vsag_search_result_statistics(raw)).empty());
    REQUIRE(vsag_search_result_count(nullptr) == 0);
    REQUIRE(vsag_search_result_ids(nullptr) == nullptr);
    REQUIRE(vsag_search_result_distances(nullptr) == nullptr);
    REQUIRE(std::string(vsag_search_result_statistics(nullptr)).empty());
}

TEST_CASE("vsag_c_api flat float32 batch search", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();

    constexpr int64_t k = 10;
    constexpr uint64_t num_queries = 20;
    std::vector<int64_t> ids(num_queries * k, -1);
    std::vector<float> dists(num_queries * k, -1.0F);
    std::vector<int64_t> counts(num_queries, 0);
    REQUIRE_OK(vsag_index_knn_search_float32(index.get(),
                                             data.datas.data(),
                                             num_queries,
                                             dim,
                                             k,
                                             search_parameters,
                                             nullptr,
                                             ids.data(),
                                             dists.data(),
                                             counts.data()));
    for (uint64_t i = 0; i < num_queries; ++i) {
        REQUIRE(counts[i] == k);
        REQUIRE(ids[i * k] == static_cast<int64_t>(i));
    }

    vsag_filter_t* raw = nullptr;
    REQUIRE_OK(vsag_filter_create_id_range(100, 199, &raw));
    FilterPtr range(raw);
    REQUIRE_OK(vsag_index_knn_search_float32(index.get(),
                                             data.datas.data(),
                                             1,
                                             dim,
                                             k,
                                             search_parameters,
                                             range.get(),
                                             ids.data(),
                                             dists.data(),
                                             nullptr));
    REQUIRE((ids[0] >= 100 and ids[0] <= 199));

    REQUIRE(code_of(vsag_index_knn_search_float32(index.get(),
                                                  data.datas.data(),
                                                  1,
                                                  dim,
                                                  0,
                                                  search_parameters,
                                                  nullptr,
                                                  ids.data(),
                                                  dists.data(),
                                                  nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_knn_search_float32(index.get(),
                                                  data.datas.data(),
                                                  1,
                                                  dim + 1,
                                                  k,
                                                  search_parameters,
                                                  nullptr,
                                                  ids.data(),
                                                  dists.data(),
                                                  nullptr)) != VSAG_SUCCESS);
}

TEST_CASE("vsag_c_api batch float32 search reports native count under IVF routing",
          "[vsag_c_api][ut]") {
    // Routing answers with bucket IDs: the native count is scan_buckets_count, which the k-wide
    // output rows cannot fully hold. The batch entry copies the first k and must report the
    // native count in out_counts rather than silently truncating it to k.
    const char* ivf_param = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 128,
        "index_param": {"buckets_count": 4, "base_quantization_type": "sq8",
                        "use_reorder": false}
    })";
    auto index = make_index("ivf", ivf_param);
    TestData data;
    auto base = make_dense(data.datas.data(), num_vectors, data.ids.data());
    REQUIRE_OK(vsag_index_build(index.get(), base.get()));

    constexpr int64_t k = 2;
    constexpr uint64_t num_queries = 3;
    const char* routing_parameters =
        R"({"ivf": {"disable_bucket_scan": true, "scan_buckets_count": 3}})";
    std::vector<int64_t> ids(num_queries * k, -1);
    std::vector<float> dists(num_queries * k, -1.0F);
    std::vector<int64_t> counts(num_queries, 0);
    REQUIRE_OK(vsag_index_knn_search_float32(index.get(),
                                             data.datas.data(),
                                             num_queries,
                                             dim,
                                             k,
                                             routing_parameters,
                                             nullptr,
                                             ids.data(),
                                             dists.data(),
                                             counts.data()));
    for (uint64_t i = 0; i < num_queries; ++i) {
        REQUIRE(counts[i] == 3);
        // Only the first k entries are copied; the untouched slots stay sentinel-filled.
        REQUIRE(ids[i * k] != -1);
    }

    // Without routing the count stays bounded by k. IVF accepts its own search
    // parameter block here, not the hgraph one the other cases share.
    const char* plain_parameters = R"({"ivf": {"scan_buckets_count": 3}})";
    std::fill(counts.begin(), counts.end(), 0);
    REQUIRE_OK(vsag_index_knn_search_float32(index.get(),
                                             data.datas.data(),
                                             num_queries,
                                             dim,
                                             k,
                                             plain_parameters,
                                             nullptr,
                                             ids.data(),
                                             dists.data(),
                                             counts.data()));
    for (uint64_t i = 0; i < num_queries; ++i) {
        REQUIRE(counts[i] == k);
    }
}

TEST_CASE("vsag_c_api distances, clone and export model", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();

    std::vector<int64_t> query_ids{0, 1, 2};
    std::vector<float> distances(query_ids.size());
    auto query = make_dense(data.Row(5), 1);
    REQUIRE_OK(vsag_index_calc_distances_by_ids(
        index.get(), query.get(), query_ids.data(), query_ids.size(), distances.data()));
    for (size_t i = 0; i < query_ids.size(); ++i) {
        REQUIRE(distances[i] == vsag::FP32ComputeL2Sqr(data.Row(5), data.Row(query_ids[i]), dim));
    }

    vsag_index_t* raw = nullptr;
    REQUIRE_OK(vsag_index_clone(index.get(), &raw));
    IndexPtr cloned(raw);
    data.CheckIndex(cloned.get());

    REQUIRE_OK(vsag_index_export_model(index.get(), &raw));
    IndexPtr model(raw);
    auto base = make_dense(data.datas.data(), num_vectors, data.ids.data());
    REQUIRE_OK(vsag_index_add(model.get(), base.get(), nullptr));
    data.CheckIndex(model.get());
}

TEST_CASE("vsag_c_api float16 vectors", "[vsag_c_api][ut]") {
    const char* param = R"({
        "dtype": "float16", "metric_type": "l2", "dim": 16,
        "index_param": {"base_quantization_type": "fp16", "max_degree": 16,
                        "ef_construction": 100, "build_thread_count": 1}
    })";
    auto index = make_index("hgraph", param);

    constexpr int64_t n = 50;
    std::vector<uint16_t> vectors(n * 16);
    std::mt19937 rng(7);
    for (auto& value : vectors) {
        value = static_cast<uint16_t>(0x3C00 + rng() % 0x0400);  // finite halves in [1, 2)
    }
    std::vector<int64_t> ids(n);
    for (int64_t i = 0; i < n; ++i) {
        ids[i] = i;
    }
    vsag_dataset_t* raw = nullptr;
    REQUIRE_OK(vsag_dataset_create(&raw));
    DatasetPtr base(raw);
    REQUIRE_OK(vsag_dataset_set_num_elements(raw, n));
    REQUIRE_OK(vsag_dataset_set_dim(raw, 16));
    REQUIRE_OK(vsag_dataset_set_ids(raw, ids.data()));
    REQUIRE_OK(vsag_dataset_set_float16_vectors(raw, vectors.data()));
    REQUIRE_OK(vsag_index_build(index.get(), base.get()));

    int64_t count = 0;
    REQUIRE_OK(vsag_index_get_num_elements(index.get(), &count));
    REQUIRE(count == n);
}

TEST_CASE("vsag_c_api sparse vectors", "[vsag_c_api][ut]") {
    const char* param = R"({
        "dim": 16, "dtype": "sparse", "metric_type": "ip",
        "index_param": {"use_reorder": true, "doc_prune_ratio": 0.0,
                        "window_size": 10000, "term_id_limit": 16}
    })";
    auto index = make_index("sindi", param);

    std::vector<uint32_t> pointers{0, 2, 3};
    std::vector<uint32_t> indices{1, 3, 5};
    std::vector<float> values{1.0F, 2.0F, 3.0F};
    std::vector<int64_t> ids{10, 20};
    auto make_sparse = [&](const uint32_t* index_pointers, int64_t rows) {
        vsag_dataset_t* raw = nullptr;
        REQUIRE_OK(vsag_dataset_create(&raw));
        DatasetPtr dataset(raw);
        REQUIRE_OK(vsag_dataset_set_num_elements(raw, rows));
        REQUIRE_OK(vsag_dataset_set_ids(raw, ids.data()));
        REQUIRE_OK(
            vsag_dataset_set_sparse_vectors(raw, index_pointers, indices.data(), values.data()));
        return dataset;
    };

    std::vector<uint32_t> bad_pointers{1, 2, 3};
    REQUIRE(code_of(vsag_index_build(index.get(), make_sparse(bad_pointers.data(), 2).get())) ==
            VSAG_INVALID_ARGUMENT);
    std::vector<uint32_t> decreasing{0, 3, 2};
    REQUIRE(code_of(vsag_index_build(index.get(), make_sparse(decreasing.data(), 2).get())) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE_OK(vsag_index_build(index.get(), make_sparse(pointers.data(), 2).get()));

    // The first row doubles as the query.
    std::vector<int64_t> query_ids{0};
    vsag_dataset_t* raw = nullptr;
    REQUIRE_OK(vsag_dataset_create(&raw));
    DatasetPtr query(raw);
    REQUIRE_OK(vsag_dataset_set_num_elements(raw, 1));
    REQUIRE_OK(
        vsag_dataset_set_sparse_vectors(raw, pointers.data(), indices.data(), values.data()));
    vsag_search_result_t* result = nullptr;
    REQUIRE_OK(vsag_index_knn_search(
        index.get(), query.get(), 2, R"({"sindi": {"n_candidate": 10}})", nullptr, &result));
    ResultPtr guard(result);
    REQUIRE(vsag_search_result_count(result) >= 1);
    REQUIRE(vsag_search_result_ids(result)[0] == 10);

    // A populated SINDI index would build an empty candidate heap for k == 0 and then pop from
    // it, so zero k must be rejected before dispatch instead of reaching the term data cells.
    result = nullptr;
    auto* error = vsag_index_knn_search(
        index.get(), query.get(), 0, R"({"sindi": {"n_candidate": 0}})", nullptr, &result);
    REQUIRE(error != nullptr);
    REQUIRE(vsag_error_code(error) == VSAG_INVALID_ARGUMENT);
    REQUIRE(std::string(vsag_error_message(error)).find("k must be positive") != std::string::npos);
    vsag_error_destroy(error);
    REQUIRE(result == nullptr);
}

TEST_CASE("vsag_c_api invalid arguments", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();
    auto query = make_dense(data.Row(0), 1);
    vsag_search_result_t* result = nullptr;
    vsag_index_t* other = nullptr;

    REQUIRE(code_of(vsag_index_build(nullptr, query.get())) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_build(index.get(), nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_train(nullptr, query.get())) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_add(nullptr, query.get(), nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_remove(nullptr, nullptr, 0, nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_remove(index.get(), nullptr, 1, nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_update_ids(nullptr, nullptr, nullptr, 0)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_update_vector(nullptr, 0, query.get(), 0)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_knn_search(
                nullptr, query.get(), 1, search_parameters, nullptr, &result)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_knn_search(
                index.get(), query.get(), 0, search_parameters, nullptr, &result)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_knn_search(
                index.get(), query.get(), 1, nullptr, nullptr, &result)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_knn_search(
                index.get(), query.get(), 1, search_parameters, nullptr, nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_range_search(
                nullptr, query.get(), 1.0F, -1, search_parameters, nullptr, &result)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_calc_distances_by_ids(nullptr, query.get(), nullptr, 0, nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_get_vectors_by_ids(nullptr, nullptr, 1, nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_clone(nullptr, &other)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_export_model(nullptr, &other)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_serialize_file(nullptr, "x")) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_deserialize_file(index.get(), nullptr)) == VSAG_INVALID_ARGUMENT);
    int64_t value = 0;
    int32_t flag = 0;
    REQUIRE(code_of(vsag_index_get_num_elements(nullptr, &value)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_get_num_elements(index.get(), nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_get_memory_usage(nullptr, &value)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_check_id_exist(nullptr, 0, &flag)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_get_min_max_id(nullptr, &value, &value)) == VSAG_INVALID_ARGUMENT);

    // Dataset validation.
    vsag_dataset_t* raw = nullptr;
    REQUIRE(code_of(vsag_dataset_create(nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE_OK(vsag_dataset_create(&raw));
    DatasetPtr empty(raw);
    REQUIRE_OK(vsag_index_build(index.get(), empty.get()));
    REQUIRE_OK(vsag_dataset_set_num_elements(raw, 2));
    REQUIRE(code_of(vsag_index_build(index.get(), empty.get())) == VSAG_INVALID_ARGUMENT);
    REQUIRE_OK(vsag_dataset_set_float32_vectors(raw, data.datas.data()));
    REQUIRE(code_of(vsag_index_build(index.get(), empty.get())) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_knn_search(
                index.get(), empty.get(), 1, search_parameters, nullptr, &result)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_dataset_set_dim(nullptr, 1)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_dataset_set_num_elements(nullptr, 1)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_dataset_set_ids(nullptr, nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_dataset_set_float32_vectors(nullptr, nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_dataset_set_float16_vectors(nullptr, nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_dataset_set_int8_vectors(nullptr, nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_dataset_set_sparse_vectors(nullptr, nullptr, nullptr, nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_dataset_set_float32_multi_vectors(nullptr, nullptr, nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_dataset_set_float16_multi_vectors(nullptr, nullptr, nullptr)) ==
            VSAG_INVALID_ARGUMENT);
}

TEST_CASE("vsag_c_api rejects bad query data before backend dispatch", "[vsag_c_api][ut]") {
    auto index = make_index("brute_force", R"({"dtype":"float32","metric_type":"l2","dim":128})");
    std::vector<float> vector(dim, 0.0F);
    auto query = make_dense(vector.data(), 1);
    vsag_search_result_t* result = nullptr;

    // A negative k must be rejected by the ABI itself: the Python guard cannot protect
    // direct C callers, and sparse backends scale k before the result size is clamped.
    for (int64_t k : {int64_t{-1}, std::numeric_limits<int64_t>::min()}) {
        auto* error =
            vsag_index_knn_search(index.get(), query.get(), k, search_parameters, nullptr, &result);
        REQUIRE(error != nullptr);
        REQUIRE(vsag_error_code(error) == VSAG_INVALID_ARGUMENT);
        REQUIRE(std::string(vsag_error_message(error)).find("k must not be negative") !=
                std::string::npos);
        vsag_error_destroy(error);
        REQUIRE(result == nullptr);
    }

    // The k check runs before dataset validation, so it also covers a query that would
    // otherwise be rejected (or, for sparse backends, dereferenced) later.
    vsag_dataset_t* raw = nullptr;
    REQUIRE_OK(vsag_dataset_create(&raw));
    DatasetPtr storage_less(raw);
    REQUIRE_OK(vsag_dataset_set_num_elements(raw, 1));
    auto* error = vsag_index_knn_search(index.get(), raw, -1, search_parameters, nullptr, &result);
    REQUIRE(error != nullptr);
    REQUIRE(std::string(vsag_error_message(error)).find("k must not be negative") !=
            std::string::npos);
    vsag_error_destroy(error);

    // A populated dataset must carry storage: backends dereference the arrays directly, so
    // an absent pointer is an argument error instead of a crash.
    REQUIRE_OK(vsag_dataset_set_dim(raw, 0));
    error = vsag_index_knn_search(index.get(), raw, 1, search_parameters, nullptr, &result);
    REQUIRE(error != nullptr);
    REQUIRE(vsag_error_code(error) == VSAG_INVALID_ARGUMENT);
    REQUIRE(std::string(vsag_error_message(error)) == "dataset has no vectors");
    vsag_error_destroy(error);

    // The empty-dataset early return still validates the dimension it carries.
    auto empty = make_dense(nullptr, 0);
    REQUIRE_OK(vsag_dataset_set_dim(empty.get(), -1));
    REQUIRE(code_of(vsag_index_build(index.get(), empty.get())) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_knn_search(
                index.get(), empty.get(), 1, search_parameters, nullptr, &result)) ==
            VSAG_INVALID_ARGUMENT);
}

TEST_CASE("vsag_c_api keeps zero k and zero dimension on empty indexes only", "[vsag_c_api][ut]") {
    // An empty index still short-circuits before the backend runs, so the tolerated degenerate
    // arguments (k == 0, dim == 0) keep working there.
    auto index = make_index("brute_force", R"({"dtype":"float32","metric_type":"l2","dim":128})");
    vsag_search_result_t* result = nullptr;
    std::vector<float> vector(dim, 0.0F);
    // The query still carries a real buffer; only its declared dimension is zero.
    auto empty_query = make_dense(vector.data(), 1);
    REQUIRE_OK(vsag_dataset_set_dim(empty_query.get(), 0));
    REQUIRE_OK(vsag_index_knn_search(
        index.get(), empty_query.get(), 0, search_parameters, nullptr, &result));
    REQUIRE(result != nullptr);
    REQUIRE(vsag_search_result_count(result) == 0);
    vsag_search_result_destroy(result);

    // Populated indexes must reject both: zero k would make SINDI pop from an empty heap, and a
    // zero-dimensional dense buffer would be read as `dim` floats during query preprocessing.
    TestData data;
    auto populated = data.BuildIndex();
    auto query = make_dense(data.Row(0), 1);
    auto* error =
        vsag_index_knn_search(populated.get(), query.get(), 0, search_parameters, nullptr, &result);
    REQUIRE(error != nullptr);
    REQUIRE(vsag_error_code(error) == VSAG_INVALID_ARGUMENT);
    REQUIRE(std::string(vsag_error_message(error)).find("k must be positive") != std::string::npos);
    vsag_error_destroy(error);
    REQUIRE(result == nullptr);

    REQUIRE_OK(vsag_dataset_set_dim(query.get(), 0));
    error =
        vsag_index_knn_search(populated.get(), query.get(), 1, search_parameters, nullptr, &result);
    REQUIRE(error != nullptr);
    REQUIRE(vsag_error_code(error) == VSAG_INVALID_ARGUMENT);
    REQUIRE(std::string(vsag_error_message(error))
                .find("knn_search dim must be positive for a non-empty index") !=
            std::string::npos);
    vsag_error_destroy(error);
    REQUIRE(result == nullptr);

    error = vsag_index_range_search(
        populated.get(), query.get(), 1.0F, -1, search_parameters, nullptr, &result);
    REQUIRE(error != nullptr);
    REQUIRE(vsag_error_code(error) == VSAG_INVALID_ARGUMENT);
    vsag_error_destroy(error);
    REQUIRE(result == nullptr);
}

TEST_CASE("vsag_c_api callback filter", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();
    auto query = make_dense(data.Row(10), 1);

    std::atomic<int> calls{0};
    auto keep_even = [](void* user_data, int64_t id) -> int32_t {
        static_cast<std::atomic<int>*>(user_data)->fetch_add(1);
        return id % 2 == 0 ? 1 : 0;
    };
    vsag_filter_t* raw = nullptr;
    REQUIRE_OK(vsag_filter_create_callback(keep_even, &calls, &raw));
    FilterPtr filter(raw);

    vsag_search_result_t* result = nullptr;
    REQUIRE_OK(vsag_index_knn_search(
        index.get(), query.get(), 10, search_parameters, filter.get(), &result));
    ResultPtr guard(result);
    REQUIRE(vsag_search_result_count(result) > 0);
    for (int64_t i = 0; i < vsag_search_result_count(result); ++i) {
        REQUIRE(vsag_search_result_ids(result)[i] % 2 == 0);
    }
    REQUIRE(calls.load() > 0);

    REQUIRE(code_of(vsag_filter_create_callback(nullptr, nullptr, &raw)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_filter_create_callback(keep_even, nullptr, nullptr)) ==
            VSAG_INVALID_ARGUMENT);
}

namespace {
struct CountingAllocator {
    std::atomic<int64_t> allocations{0};
    std::atomic<int64_t> live{0};
};

void*
counting_allocate(void* user_data, uint64_t size) {
    auto* counters = static_cast<CountingAllocator*>(user_data);
    counters->allocations++;
    counters->live++;
    return std::malloc(size);
}

void
counting_deallocate(void* user_data, void* ptr) {
    if (ptr != nullptr) {
        static_cast<CountingAllocator*>(user_data)->live--;
    }
    std::free(ptr);
}

void*
counting_reallocate(void* user_data, void* ptr, uint64_t size) {
    auto* counters = static_cast<CountingAllocator*>(user_data);
    if (ptr == nullptr) {
        counters->allocations++;
        counters->live++;
    }
    return std::realloc(ptr, size);
}

// Runs every task on a fresh thread; the destructor joins them all.
struct ThreadPerTaskPool {
    std::mutex mutex;
    std::vector<std::thread> threads;
    std::atomic<int> submitted{0};
    std::atomic<int> rejected{0};
    std::atomic<bool> reject{false};

    ~ThreadPerTaskPool() {
        for (auto& thread : threads) {
            thread.join();
        }
    }
};

int32_t
submit_to_thread(void* user_data, vsag_task_fn task, void* task_data) {
    auto* pool = static_cast<ThreadPerTaskPool*>(user_data);
    if (pool->reject.load()) {
        pool->rejected++;
        return -1;
    }
    pool->submitted++;
    std::lock_guard lock(pool->mutex);
    pool->threads.emplace_back([task, task_data]() { task(task_data); });
    return 0;
}

constexpr const char* parallel_index_param = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 4
        }
    }
)";
}  // namespace

namespace {
std::atomic<bool> allocator_exhausted{false};

void*
exhaustible_allocate(void* /*user_data*/, uint64_t size) {
    return allocator_exhausted.load() ? nullptr : std::malloc(size);
}

void
exhaustible_deallocate(void* /*user_data*/, void* ptr) {
    std::free(ptr);
}

void*
exhaustible_reallocate(void* /*user_data*/, void* ptr, uint64_t size) {
    return allocator_exhausted.load() ? nullptr : std::realloc(ptr, size);
}
}  // namespace

TEST_CASE("vsag_c_api host allocator failure is an error, not a crash", "[vsag_c_api][ut]") {
    TestData data;
    vsag_engine_options_t* raw_options = nullptr;
    REQUIRE_OK(vsag_engine_options_create(&raw_options));
    OptionsPtr options(raw_options);
    REQUIRE_OK(vsag_engine_options_set_allocator(raw_options,
                                                 "exhaustible",
                                                 exhaustible_allocate,
                                                 exhaustible_deallocate,
                                                 exhaustible_reallocate,
                                                 nullptr));
    vsag_engine_t* raw_engine = nullptr;
    REQUIRE_OK(vsag_engine_create(raw_options, &raw_engine));
    EnginePtr engine(raw_engine);
    vsag_index_t* raw_index = nullptr;
    REQUIRE_OK(vsag_engine_create_index(raw_engine, index_name, index_param, &raw_index));
    IndexPtr index(raw_index);

    allocator_exhausted = true;
    auto base = make_dense(data.datas.data(), num_vectors, data.ids.data());
    auto* error = vsag_index_build(index.get(), base.get());
    allocator_exhausted = false;
    REQUIRE(error != nullptr);
    REQUIRE(vsag_error_code(error) == VSAG_NO_ENOUGH_MEMORY);
    vsag_error_destroy(error);
}

TEST_CASE("vsag_c_api engine with host allocator and thread pool", "[vsag_c_api][ut]") {
    TestData data;
    CountingAllocator counters;
    ThreadPerTaskPool pool;

    vsag_engine_options_t* raw_options = nullptr;
    REQUIRE_OK(vsag_engine_options_create(&raw_options));
    OptionsPtr options(raw_options);
    REQUIRE_OK(vsag_engine_options_set_allocator(raw_options,
                                                 "counting",
                                                 counting_allocate,
                                                 counting_deallocate,
                                                 counting_reallocate,
                                                 &counters));
    REQUIRE_OK(vsag_engine_options_set_thread_pool(raw_options, submit_to_thread, &pool));

    vsag_engine_t* raw_engine = nullptr;
    REQUIRE_OK(vsag_engine_create(raw_options, &raw_engine));
    EnginePtr engine(raw_engine);
    options.reset();

    vsag_index_t* raw_index = nullptr;
    REQUIRE_OK(vsag_engine_create_index(raw_engine, index_name, parallel_index_param, &raw_index));
    IndexPtr index(raw_index);
    // The index keeps the host resources alive after the engine handle is gone.
    engine.reset();

    auto base = make_dense(data.datas.data(), num_vectors, data.ids.data());
    REQUIRE_OK(vsag_index_build(index.get(), base.get()));
    data.CheckIndex(index.get());
    REQUIRE(counters.allocations.load() > 0);
    REQUIRE(pool.submitted.load() > 0);

    // A pool that refuses work makes the library run it on the calling thread.
    pool.reject = true;
    vsag_engine_options_t* reject_options = nullptr;
    REQUIRE_OK(vsag_engine_options_create(&reject_options));
    OptionsPtr reject_options_owner(reject_options);
    REQUIRE_OK(vsag_engine_options_set_thread_pool(reject_options, submit_to_thread, &pool));
    vsag_engine_t* rejecting_engine = nullptr;
    REQUIRE_OK(vsag_engine_create(reject_options, &rejecting_engine));
    EnginePtr rejecting(rejecting_engine);
    vsag_index_t* fallback_index = nullptr;
    REQUIRE_OK(vsag_engine_create_index(
        rejecting_engine, index_name, parallel_index_param, &fallback_index));
    IndexPtr fallback_owner(fallback_index);
    const int submitted_before = pool.submitted.load();
    REQUIRE_OK(vsag_index_build(fallback_index, base.get()));
    REQUIRE(pool.rejected.load() > 0);
    REQUIRE(pool.submitted.load() == submitted_before);
    data.CheckIndex(fallback_index);

    index.reset();
    REQUIRE(counters.live.load() == 0);

    REQUIRE(code_of(vsag_engine_create_index(nullptr, index_name, index_param, &raw_index)) ==
            VSAG_INVALID_ARGUMENT);
    vsag_engine_options_t* invalid_options = nullptr;
    REQUIRE_OK(vsag_engine_options_create(&invalid_options));
    OptionsPtr invalid(invalid_options);
    REQUIRE(code_of(vsag_engine_options_set_allocator(invalid_options,
                                                      nullptr,
                                                      nullptr,
                                                      counting_deallocate,
                                                      counting_reallocate,
                                                      nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_engine_options_set_thread_pool(invalid_options, nullptr, nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_engine_options_set_allocator(nullptr,
                                                      nullptr,
                                                      counting_allocate,
                                                      counting_deallocate,
                                                      counting_reallocate,
                                                      nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_engine_options_create(nullptr)) == VSAG_INVALID_ARGUMENT);
}

namespace {
struct LogRecords {
    std::atomic<int> count{0};
    std::atomic<int> max_level{-1};
};

void
collect_log(void* user_data, int32_t level, const char* message) {
    auto* records = static_cast<LogRecords*>(user_data);
    if (message == nullptr) {
        return;
    }
    records->count++;
    int previous = records->max_level.load();
    while (previous < level and not records->max_level.compare_exchange_weak(previous, level)) {
    }
}
}  // namespace

TEST_CASE("vsag_c_api logger callback", "[vsag_c_api][ut]") {
    REQUIRE(code_of(vsag_set_log_level(-1)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_set_log_level(VSAG_LOG_OFF + 1)) == VSAG_INVALID_ARGUMENT);

    LogRecords records;
    REQUIRE_OK(vsag_set_log_level(VSAG_LOG_INFO));
    REQUIRE_OK(vsag_set_logger(collect_log, &records));

    // Serializing logs at info level. Records may arrive from several threads at once.
    TestData data;
    auto index = data.BuildIndex();
    auto dir = fixtures::TempDir("vsag_c_api_log");
    std::vector<std::string> paths{dir.GenerateRandomFile(), dir.GenerateRandomFile()};
    std::vector<std::thread> threads;
    for (const auto& path : paths) {
        threads.emplace_back(
            [&]() { vsag_error_destroy(vsag_index_serialize_file(index.get(), path.c_str())); });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    REQUIRE(records.count.load() > 0);

    // Below the configured level nothing is delivered.
    REQUIRE_OK(vsag_set_log_level(VSAG_LOG_OFF));
    const int before = records.count.load();
    REQUIRE_OK(vsag_index_serialize_file(index.get(), paths[0].c_str()));
    REQUIRE(records.count.load() == before);

    // Restoring the built-in logger stops delivery to the callback.
    REQUIRE_OK(vsag_set_log_level(VSAG_LOG_INFO));
    REQUIRE_OK(vsag_set_logger(nullptr, nullptr));
    REQUIRE_OK(vsag_index_serialize_file(index.get(), paths[0].c_str()));
    REQUIRE(records.count.load() == before);
}

namespace {

struct ToggleReallocState {
    std::atomic<int> reallocs{0};
    std::atomic<bool> fail_realloc{false};
};

void*
toggle_allocate(void* /*user_data*/, uint64_t size) {
    return std::malloc(size == 0 ? 1 : size);
}

void
toggle_deallocate(void* /*user_data*/, void* pointer) {
    std::free(pointer);
}

void*
toggle_reallocate(void* user_data, void* pointer, uint64_t size) {
    auto* state = static_cast<ToggleReallocState*>(user_data);
    state->reallocs.fetch_add(1);
    if (state->fail_realloc.load() and size > 0) {
        return nullptr;
    }
    return std::realloc(pointer, size == 0 ? 1 : size);
}

}  // namespace

TEST_CASE("vsag_c_api edge paths, error propagation, and callbacks", "[vsag_c_api][ut]") {
    SECTION("bitmap bounds, filtered range search, error propagation, and int8 dataset") {
        const char* small_hgraph_param = R"({
            "dtype": "float32", "metric_type": "l2", "dim": 4,
            "index_param": {"base_quantization_type": "fp32", "max_degree": 8,
                            "ef_construction": 32, "build_thread_count": 1}
        })";
        auto empty_idx = make_index("hgraph", small_hgraph_param);
        int64_t min_id = 0;
        int64_t max_id = 0;
        REQUIRE(code_of(vsag_index_get_min_max_id(empty_idx.get(), &min_id, &max_id)) !=
                VSAG_SUCCESS);

        std::vector<int64_t> ids{-5, 0, 1, 100};
        std::vector<float> vecs{
            0.0F,
            0.0F,
            0.0F,
            0.0F,
            1.0F,
            0.0F,
            0.0F,
            0.0F,
            0.0F,
            1.0F,
            0.0F,
            0.0F,
            10.0F,
            10.0F,
            10.0F,
            10.0F,
        };
        auto make_small_dense = [&](const float* v, int64_t count, int64_t d, const int64_t* idp) {
            vsag_dataset_t* raw = nullptr;
            REQUIRE_OK(vsag_dataset_create(&raw));
            DatasetPtr ds(raw);
            REQUIRE_OK(vsag_dataset_set_num_elements(raw, count));
            REQUIRE_OK(vsag_dataset_set_dim(raw, d));
            REQUIRE_OK(vsag_dataset_set_float32_vectors(raw, v));
            if (idp != nullptr) {
                REQUIRE_OK(vsag_dataset_set_ids(raw, idp));
            }
            return ds;
        };

        auto idx = make_index("hgraph", small_hgraph_param);
        REQUIRE_OK(
            vsag_index_build(idx.get(), make_small_dense(vecs.data(), 4, 4, ids.data()).get()));

        // Bitmap covers ids [0, 4); ids -5 and 100 hit BitmapFilter out-of-range check.
        uint8_t bits = 0xFF;
        vsag_filter_t* raw_filter = nullptr;
        REQUIRE_OK(vsag_filter_create_bitmap(&bits, 4, &raw_filter));
        FilterPtr filter(raw_filter);

        auto query = make_small_dense(vecs.data() + 4, 1, 4, nullptr);
        vsag_search_result_t* raw_res = nullptr;
        REQUIRE_OK(vsag_index_knn_search(
            idx.get(), query.get(), 4, R"({"hgraph":{"ef_search":32}})", filter.get(), &raw_res));
        ResultPtr knn_res(raw_res);
        for (int64_t i = 0; i < vsag_search_result_count(knn_res.get()); ++i) {
            const auto id = vsag_search_result_ids(knn_res.get())[i];
            REQUIRE(id >= 0);
            REQUIRE(id < 4);
        }

        // Filtered range search hits the non-null filter branch in vsag_index_range_search.
        raw_res = nullptr;
        REQUIRE_OK(vsag_index_range_search(idx.get(),
                                           query.get(),
                                           100.0F,
                                           4,
                                           R"({"hgraph":{"ef_search":32}})",
                                           filter.get(),
                                           &raw_res));
        ResultPtr range_res(raw_res);
        REQUIRE(vsag_search_result_count(range_res.get()) >= 1);

        // Invalid search parameters hit make_result error path.
        raw_res = nullptr;
        REQUIRE(code_of(vsag_index_knn_search(
                    idx.get(), query.get(), 2, "{invalid_json", nullptr, &raw_res)) !=
                VSAG_SUCCESS);

        // Mismatched dimension hits Add and CalcDistancesById error paths.
        std::vector<float> bad_vec{1.0F, 2.0F};
        int64_t bad_id = 77;
        auto bad_ds = make_small_dense(bad_vec.data(), 1, 2, &bad_id);
        REQUIRE(code_of(vsag_index_add(idx.get(), bad_ds.get(), nullptr)) != VSAG_SUCCESS);
        float out_dist = 0.0F;
        int64_t calc_id = 0;
        REQUIRE(code_of(vsag_index_calc_distances_by_ids(
                    idx.get(), bad_ds.get(), &calc_id, 1, &out_dist)) != VSAG_SUCCESS);

        // UpdateVector without force_update returns false when new vector is closer to a neighbor.
        auto neighbor_vec = make_small_dense(vecs.data() + 12, 1, 4, nullptr);
        REQUIRE(code_of(vsag_index_update_vector(idx.get(), 0, neighbor_vec.get(), 0)) ==
                VSAG_INTERNAL_ERROR);

        // int8 dataset setter and build.
        const char* int8_hgraph_param = R"({
            "dtype": "int8", "metric_type": "l2", "dim": 4,
            "index_param": {"base_quantization_type": "int8", "max_degree": 8,
                            "ef_construction": 32, "build_thread_count": 1}
        })";
        auto int8_idx = make_index("hgraph", int8_hgraph_param);
        std::vector<int8_t> i8_vecs{1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<int64_t> i8_ids{0, 1};
        vsag_dataset_t* raw_i8 = nullptr;
        REQUIRE_OK(vsag_dataset_create(&raw_i8));
        DatasetPtr i8_ds(raw_i8);
        REQUIRE_OK(vsag_dataset_set_num_elements(raw_i8, 2));
        REQUIRE_OK(vsag_dataset_set_dim(raw_i8, 4));
        REQUIRE_OK(vsag_dataset_set_ids(raw_i8, i8_ids.data()));
        REQUIRE_OK(vsag_dataset_set_int8_vectors(raw_i8, i8_vecs.data()));
        REQUIRE_OK(vsag_index_build(int8_idx.get(), i8_ds.get()));
    }

    SECTION("unsupported operations on sindi and ivf hit C API error branches") {
        const char* sindi_param = R"({
            "dim": 16, "dtype": "sparse", "metric_type": "ip",
            "index_param": {"use_reorder": true, "doc_prune_ratio": 0.0,
                            "window_size": 10000, "term_id_limit": 16}
        })";
        auto sindi = make_index("sindi", sindi_param);
        std::vector<uint32_t> ptrs{0, 2, 3};
        std::vector<uint32_t> inds{1, 3, 5};
        std::vector<float> vals{1.0F, 2.0F, 3.0F};
        std::vector<int64_t> ids{10, 20};
        vsag_dataset_t* raw_sp = nullptr;
        REQUIRE_OK(vsag_dataset_create(&raw_sp));
        DatasetPtr sp_ds(raw_sp);
        REQUIRE_OK(vsag_dataset_set_num_elements(raw_sp, 2));
        REQUIRE_OK(vsag_dataset_set_ids(raw_sp, ids.data()));
        REQUIRE_OK(vsag_dataset_set_sparse_vectors(raw_sp, ptrs.data(), inds.data(), vals.data()));
        REQUIRE_OK(vsag_index_build(sindi.get(), sp_ds.get()));

        // GetRawVectorByIds on sindi returns sparse (non-float32) vectors.
        std::vector<float> out_vec(16, 0.0F);
        int64_t existing_id = 10;
        REQUIRE(code_of(vsag_index_get_vectors_by_ids(
                    sindi.get(), &existing_id, 1, out_vec.data())) == VSAG_INTERNAL_ERROR);
        int64_t missing_id = 999;
        REQUIRE(code_of(vsag_index_get_vectors_by_ids(
                    sindi.get(), &missing_id, 1, out_vec.data())) != VSAG_SUCCESS);

        const char* fused_rabitq_hgraph_param = R"({
            "dtype": "float32", "metric_type": "l2", "dim": 64,
            "index_param": {
                "base_quantization_type": "rabitq",
                "precise_quantization_type": "rabitq",
                "base_io_type": "memory_io",
                "base_supplement_io_type": "memory_io",
                "rabitq_bits_per_dim_base": 2,
                "rabitq_bits_per_dim_precise": 6,
                "graph_io_type": "memory_io",
                "graph_storage_type": "flat",
                "graph_type": "odescent",
                "max_degree": 8,
                "ef_construction": 32,
                "build_thread_count": 1,
                "use_reorder": true,
                "reorder_source": "base",
                "rabitq_fused_datacell": true
            }
        })";
        auto fused_hgraph = make_index("hgraph", fused_rabitq_hgraph_param);
        vsag_index_t* out_idx = nullptr;
        REQUIRE(code_of(vsag_index_clone(fused_hgraph.get(), &out_idx)) != VSAG_SUCCESS);
        REQUIRE(code_of(vsag_index_export_model(fused_hgraph.get(), &out_idx)) != VSAG_SUCCESS);

        const char* ivf_param = R"({
            "dtype": "float32", "metric_type": "l2", "dim": 4,
            "index_param": {"buckets_count": 2, "base_quantization_type": "sq8",
                            "use_reorder": false}
        })";
        auto ivf = make_index("ivf", ivf_param);
        std::vector<float> ivf_vecs(8 * 4, 1.0F);
        for (uint64_t i = 0; i < ivf_vecs.size(); ++i) {
            ivf_vecs[i] = static_cast<float>(i % 7);
        }
        std::vector<int64_t> ivf_ids{0, 1, 2, 3, 4, 5, 6, 7};
        vsag_dataset_t* raw_ivf = nullptr;
        REQUIRE_OK(vsag_dataset_create(&raw_ivf));
        DatasetPtr ivf_ds(raw_ivf);
        REQUIRE_OK(vsag_dataset_set_num_elements(raw_ivf, 8));
        REQUIRE_OK(vsag_dataset_set_dim(raw_ivf, 4));
        REQUIRE_OK(vsag_dataset_set_ids(raw_ivf, ivf_ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_vectors(raw_ivf, ivf_vecs.data()));
        REQUIRE_OK(vsag_index_build(ivf.get(), ivf_ds.get()));

        const char* attr_bf_param = R"({
            "dtype": "float32", "metric_type": "l2", "dim": 4,
            "index_param": {"base_quantization_type": "fp32", "use_attribute_filter": true}
        })";
        auto attr_bf = make_index("brute_force", attr_bf_param);
        int64_t rm_id = 0;
        REQUIRE(code_of(vsag_index_remove(attr_bf.get(), &rm_id, 1, nullptr)) != VSAG_SUCCESS);
        vsag_dataset_t* raw_one = nullptr;
        REQUIRE_OK(vsag_dataset_create(&raw_one));
        DatasetPtr one_ds(raw_one);
        REQUIRE_OK(vsag_dataset_set_num_elements(raw_one, 1));
        REQUIRE_OK(vsag_dataset_set_dim(raw_one, 4));
        REQUIRE_OK(vsag_dataset_set_float32_vectors(raw_one, ivf_vecs.data()));
        REQUIRE(code_of(vsag_index_update_vector(ivf.get(), 0, one_ds.get(), 1)) != VSAG_SUCCESS);
    }

    SECTION("CallbackAllocator Reallocate, CallbackThreadPool SetPoolSize, and Critical logger") {
        ToggleReallocState alloc_state;
        ThreadPerTaskPool pool;

        vsag_engine_options_t* raw_opts = nullptr;
        REQUIRE_OK(vsag_engine_options_create(&raw_opts));
        OptionsPtr opts(raw_opts);
        REQUIRE_OK(vsag_engine_options_set_allocator(raw_opts,
                                                     "toggle_realloc",
                                                     toggle_allocate,
                                                     toggle_deallocate,
                                                     toggle_reallocate,
                                                     &alloc_state));
        REQUIRE_OK(vsag_engine_options_set_thread_pool(raw_opts, submit_to_thread, &pool));

        vsag_engine_t* raw_engine = nullptr;
        REQUIRE_OK(vsag_engine_create(raw_opts, &raw_engine));
        EnginePtr engine(raw_engine);

        vsag_index_t* bad_idx = nullptr;
        REQUIRE(code_of(vsag_engine_create_index(
                    engine.get(), "no_such_index", index_param, &bad_idx)) ==
                VSAG_UNSUPPORTED_INDEX);

        // IVF with CallbackThreadPool triggers CallbackThreadPool::SetPoolSize.
        const char* ivf_param = R"({
            "dtype": "float32", "metric_type": "l2", "dim": 4,
            "index_param": {"buckets_count": 2, "base_quantization_type": "sq8",
                            "use_reorder": false}
        })";
        vsag_index_t* raw_ivf_idx = nullptr;
        REQUIRE_OK(vsag_engine_create_index(engine.get(), "ivf", ivf_param, &raw_ivf_idx));
        IndexPtr ivf_idx(raw_ivf_idx);
        std::vector<float> ivf_vecs(8 * 4, 0.5F);
        std::vector<int64_t> ivf_ids{0, 1, 2, 3, 4, 5, 6, 7};
        vsag_dataset_t* raw_ivf_ds = nullptr;
        REQUIRE_OK(vsag_dataset_create(&raw_ivf_ds));
        DatasetPtr ivf_ds(raw_ivf_ds);
        REQUIRE_OK(vsag_dataset_set_num_elements(raw_ivf_ds, 8));
        REQUIRE_OK(vsag_dataset_set_dim(raw_ivf_ds, 4));
        REQUIRE_OK(vsag_dataset_set_ids(raw_ivf_ds, ivf_ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_vectors(raw_ivf_ds, ivf_vecs.data()));
        REQUIRE_OK(vsag_index_build(ivf_idx.get(), ivf_ds.get()));

        // HGraph with memory_io triggers HeapRegion -> CallbackAllocator::Reallocate.
        const char* mem_hgraph_param = R"({
            "dtype": "float32", "metric_type": "l2", "dim": 4,
            "index_param": {"base_quantization_type": "fp32", "base_io_type": "memory_io",
                            "max_degree": 8, "ef_construction": 32, "build_thread_count": 1}
        })";
        vsag_index_t* raw_mem_idx = nullptr;
        REQUIRE_OK(
            vsag_engine_create_index(engine.get(), "hgraph", mem_hgraph_param, &raw_mem_idx));
        IndexPtr mem_idx(raw_mem_idx);

        std::vector<float> init_vecs(4 * 4, 1.0F);
        std::vector<int64_t> init_ids{0, 1, 2, 3};
        vsag_dataset_t* raw_init = nullptr;
        REQUIRE_OK(vsag_dataset_create(&raw_init));
        DatasetPtr init_ds(raw_init);
        REQUIRE_OK(vsag_dataset_set_num_elements(raw_init, 4));
        REQUIRE_OK(vsag_dataset_set_dim(raw_init, 4));
        REQUIRE_OK(vsag_dataset_set_ids(raw_init, init_ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_vectors(raw_init, init_vecs.data()));
        REQUIRE_OK(vsag_index_build(mem_idx.get(), init_ds.get()));
        REQUIRE(alloc_state.reallocs.load() > 0);

        // Failing Reallocate during CreateIndex/Build returns VSAG_NO_ENOUGH_MEMORY.
        alloc_state.fail_realloc.store(true);
        vsag_index_t* raw_fail_idx = nullptr;
        auto realloc_err = code_of(
            vsag_engine_create_index(engine.get(), "hgraph", mem_hgraph_param, &raw_fail_idx));
        if (realloc_err == VSAG_SUCCESS) {
            IndexPtr fail_idx(raw_fail_idx);
            realloc_err = code_of(vsag_index_build(fail_idx.get(), init_ds.get()));
        }
        alloc_state.fail_realloc.store(false);
        REQUIRE(realloc_err == VSAG_NO_ENOUGH_MEMORY);

        // CallbackLogger::Critical with sink and fallback forwarding.
        LogRecords records;
        struct LoggerRestoreGuard {
            ~LoggerRestoreGuard() {
                vsag_error_destroy(vsag_set_logger(nullptr, nullptr));
                vsag_error_destroy(vsag_set_log_level(VSAG_LOG_OFF));
            }
        } logger_guard;
        REQUIRE_OK(vsag_set_log_level(VSAG_LOG_INFO));
        REQUIRE_OK(vsag_set_logger(collect_log, &records));
        vsag::Options::Instance().logger()->Critical("c_api critical with sink");
        REQUIRE(records.count.load() > 0);
        REQUIRE_OK(vsag_set_logger(nullptr, nullptr));
        vsag::Options::Instance().logger()->Critical("c_api critical fallback");
    }
}

TEST_CASE("vsag_c_api failed ID lists preserve native results", "[vsag_c_api][ut]") {
    auto index = make_index("brute_force", R"({"dtype":"float32","metric_type":"l2","dim":128})");
    std::vector<float> vectors(3 * dim, 0.0F);
    std::vector<int64_t> ids{10, 20, 20};
    auto base = make_dense(vectors.data(), 3, ids.data());
    vsag_id_list_t* failed = nullptr;
    REQUIRE_OK(vsag_index_build_with_failed_ids(index.get(), base.get(), &failed));
    REQUIRE(failed != nullptr);
    REQUIRE(vsag_id_list_count(failed) == 1);
    REQUIRE(vsag_id_list_data(failed)[0] == 20);
    // Ownership is independent of the caller buffers and dataset handle.
    ids[2] = 99;
    base.reset();
    REQUIRE(vsag_id_list_data(failed)[0] == 20);
    vsag_id_list_destroy(failed);

    ids = {20, 30, 30};
    base = make_dense(vectors.data(), 3, ids.data());
    REQUIRE_OK(vsag_index_add_with_failed_ids(index.get(), base.get(), &failed));
    REQUIRE(vsag_id_list_count(failed) == 2);
    std::vector<int64_t> actual(vsag_id_list_data(failed), vsag_id_list_data(failed) + 2);
    std::sort(actual.begin(), actual.end());
    REQUIRE(actual == std::vector<int64_t>{20, 30});
    vsag_id_list_destroy(failed);

    auto empty = make_dense(nullptr, 0);
    REQUIRE_OK(vsag_index_build_with_failed_ids(index.get(), empty.get(), &failed));
    REQUIRE(vsag_id_list_count(failed) == 0);
    REQUIRE(vsag_id_list_data(failed) == nullptr);
    vsag_id_list_destroy(failed);
    REQUIRE_OK(vsag_index_add_with_failed_ids(index.get(), empty.get(), &failed));
    REQUIRE(vsag_id_list_count(failed) == 0);
    vsag_id_list_destroy(failed);
    REQUIRE_OK(vsag_index_build(index.get(), empty.get()));
    uint64_t failed_count = 999;
    REQUIRE_OK(vsag_index_add(index.get(), empty.get(), &failed_count));
    REQUIRE(failed_count == 0);

    failed = reinterpret_cast<vsag_id_list_t*>(1);
    REQUIRE(code_of(vsag_index_build_with_failed_ids(nullptr, base.get(), &failed)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(failed == nullptr);
    REQUIRE(code_of(vsag_index_add_with_failed_ids(index.get(), nullptr, &failed)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(failed == nullptr);
    REQUIRE(code_of(vsag_index_add_with_failed_ids(index.get(), base.get(), nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(vsag_id_list_count(nullptr) == 0);
    REQUIRE(vsag_id_list_data(nullptr) == nullptr);
    vsag_id_list_destroy(nullptr);
}

TEST_CASE("vsag_c_api write operations reject populated datasets without ids", "[vsag_c_api][ut]") {
    auto index = make_index("brute_force", R"({"dtype":"float32","metric_type":"l2","dim":128})");
    std::vector<float> vectors(3 * dim, 0.0F);
    std::vector<int64_t> ids{10, 20, 30};
    auto with_ids = make_dense(vectors.data(), 3, ids.data());
    uint64_t failed_count = 999;
    REQUIRE_OK(vsag_index_build(index.get(), with_ids.get()));
    REQUIRE_OK(vsag_index_add(index.get(), with_ids.get(), &failed_count));
    // Adding the same ids again reports every vector as failed (duplicate IDs); the
    // shared brute_force backend is built by now, so this reuse exercises the same
    // write path the negative cases below drive with a missing-ids dataset.
    REQUIRE(failed_count == 3);
    failed_count = 999;

    // The write entry points dereference the ids array for every element, so a populated
    // dataset without ids is an argument error, not a crash inside the backend.
    auto without_ids = make_dense(vectors.data(), 3);
    vsag_id_list_t* failed = reinterpret_cast<vsag_id_list_t*>(1);
    for (auto* error : {vsag_index_build(index.get(), without_ids.get()),
                        vsag_index_build_with_failed_ids(index.get(), without_ids.get(), &failed),
                        vsag_index_add(index.get(), without_ids.get(), &failed_count),
                        vsag_index_add_with_failed_ids(index.get(), without_ids.get(), &failed)}) {
        REQUIRE(error != nullptr);
        REQUIRE(vsag_error_code(error) == VSAG_INVALID_ARGUMENT);
        REQUIRE(std::string(vsag_error_message(error)) ==
                "dataset ids are required for write operations");
        vsag_error_destroy(error);
    }
    // The id-list outputs stay untouched (null) on failure. The count output differs:
    // vsag_index_add keeps the value from before the rejected call (999): the call
    // fails in make_view before any write, and the count is only ever set after a
    // successful Add.
    REQUIRE(failed == nullptr);
    REQUIRE(failed_count == 999);
}

TEST_CASE("vsag_c_api empty operations follow the native early return", "[vsag_c_api][ut]") {
    auto index = make_index();
    auto empty = make_dense(nullptr, 0);
    REQUIRE_OK(vsag_index_build(index.get(), empty.get()));
    REQUIRE_OK(vsag_index_add(index.get(), empty.get(), nullptr));
    std::vector<float> vector(dim, 0.0F);
    auto query = make_dense(vector.data(), 1);
    vsag_search_result_t* result = nullptr;
    REQUIRE_OK(
        vsag_index_knn_search(index.get(), query.get(), 0, search_parameters, nullptr, &result));
    ResultPtr owned(result);
    REQUIRE(vsag_search_result_count(result) == 0);
    REQUIRE_OK(vsag_dataset_set_dim(query.get(), 0));
    vsag_search_result_destroy(owned.release());
    REQUIRE_OK(
        vsag_index_knn_search(index.get(), query.get(), 0, search_parameters, nullptr, &result));
    owned.reset(result);
    REQUIRE(vsag_search_result_count(result) == 0);
    vsag_search_result_destroy(owned.release());
    REQUIRE_OK(vsag_index_range_search(
        index.get(), query.get(), -1.0F, -1, search_parameters, nullptr, &result));
    owned.reset(result);
    REQUIRE(vsag_search_result_count(result) == 0);
}

TEST_CASE("vsag_c_api file failures have distinct I/O messages", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();
    auto* error = vsag_index_serialize_file(index.get(), "/nonexistent_dir/index.bin");
    REQUIRE(error != nullptr);
    REQUIRE(std::string(vsag_error_message(error)).find("file I/O: ") == 0);
    vsag_error_destroy(error);
#if defined(__linux__)
    error = vsag_index_serialize_file(index.get(), "/dev/full");
    REQUIRE(error != nullptr);
    REQUIRE(vsag_error_code(error) == VSAG_INTERNAL_ERROR);
    REQUIRE(std::string(vsag_error_message(error)).find("file I/O: ") == 0);
    vsag_error_destroy(error);
#endif
}

TEST_CASE("vsag_c_api flat search checks pointer arithmetic before reads", "[vsag_c_api][ut]") {
    auto index = make_index();
    float query = 0.0F;
    int64_t id = -99;
    float distance = -99.0F;
    int64_t count = -99;
    REQUIRE(code_of(vsag_index_knn_search_float32(index.get(),
                                                  &query,
                                                  std::numeric_limits<uint64_t>::max(),
                                                  dim,
                                                  1,
                                                  search_parameters,
                                                  nullptr,
                                                  &id,
                                                  &distance,
                                                  &count)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_knn_search_float32(index.get(),
                                                  &query,
                                                  1,
                                                  std::numeric_limits<uint64_t>::max(),
                                                  1,
                                                  search_parameters,
                                                  nullptr,
                                                  &id,
                                                  &distance,
                                                  &count)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_knn_search_float32(index.get(),
                                                  &query,
                                                  1,
                                                  dim,
                                                  std::numeric_limits<int64_t>::max(),
                                                  search_parameters,
                                                  nullptr,
                                                  &id,
                                                  &distance,
                                                  &count)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(id == -99);
    REQUIRE(distance == -99.0F);
    REQUIRE(count == -99);
}

TEST_CASE("vsag_c_api inspection, analysis and feature queries", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();

    SECTION("get_stats renders the index statistics") {
        char* raw_json = nullptr;
        REQUIRE_OK(vsag_index_get_stats(index.get(), &raw_json));
        auto stats = take_json(raw_json);
        REQUIRE(stats.Contains("total_count"));
        REQUIRE(stats["total_count"].GetInt() == num_vectors);
        REQUIRE(stats["_analysis"]["index_type"].GetString() == index_name);
    }

    SECTION("analyze_by_search reports several queries at once") {
        auto query = make_dense(data.Row(0), 3);
        char* raw_json = nullptr;
        REQUIRE_OK(vsag_index_analyze_by_search(
            index.get(), query.get(), 10, search_parameters, nullptr, &raw_json));
        auto analysis = take_json(raw_json);
        REQUIRE(analysis.Contains("avg_distance_query"));
        REQUIRE(analysis["_analysis"]["index_type"].GetString() == index_name);
        REQUIRE(analysis["_analysis"].Contains("status"));
    }

    SECTION("inspect a serialized file and reopen it with and without parameters") {
        auto dir = fixtures::TempDir("vsag_c_api_inspect");
        auto path = dir.GenerateRandomFile();
        REQUIRE_OK(vsag_index_serialize_file(index.get(), path.c_str()));

        char* raw_json = nullptr;
        REQUIRE_OK(vsag_inspect_index_file(path.c_str(), &raw_json));
        auto info = take_json(raw_json);
        REQUIRE(info["index_name"].GetString() == index_name);
        REQUIRE(info["dim"].GetInt() == dim);
        REQUIRE(info["has_footer"].GetBool());
        REQUIRE(info["metadata_complete"].GetBool());
        REQUIRE_FALSE(info["build_params"].GetString().empty());

        // Without a build parameter the index is rebuilt from the recorded metadata.
        vsag_index_t* raw_index = nullptr;
        REQUIRE_OK(vsag_index_load_file(path.c_str(), nullptr, &raw_index));
        REQUIRE(raw_index != nullptr);
        IndexPtr loaded(raw_index);
        data.CheckIndex(loaded.get());
        for (int64_t i = 0; i < 3; ++i) {
            auto query = make_dense(data.Row(i), 1);
            vsag_search_result_t* expected_raw = nullptr;
            REQUIRE_OK(vsag_index_knn_search(
                index.get(), query.get(), 10, search_parameters, nullptr, &expected_raw));
            ResultPtr expected(expected_raw);
            vsag_search_result_t* actual_raw = nullptr;
            REQUIRE_OK(vsag_index_knn_search(
                loaded.get(), query.get(), 10, search_parameters, nullptr, &actual_raw));
            ResultPtr actual(actual_raw);
            REQUIRE(vsag_search_result_count(actual.get()) ==
                    vsag_search_result_count(expected.get()));
            REQUIRE(std::equal(
                vsag_search_result_ids(expected.get()),
                vsag_search_result_ids(expected.get()) + vsag_search_result_count(expected.get()),
                vsag_search_result_ids(actual.get())));
        }

        // An explicit build parameter takes precedence and yields the same search results. It is
        // the same string vsag_index_create accepted: the file footer supplies the index type.
        raw_index = nullptr;
        REQUIRE_OK(vsag_index_load_file(path.c_str(), index_param, &raw_index));
        REQUIRE(raw_index != nullptr);
        IndexPtr reloaded(raw_index);
        data.CheckIndex(reloaded.get());
    }

    SECTION("check_feature understands stable names") {
        int32_t supported = -1;
        REQUIRE_OK(vsag_index_check_feature(index.get(), "get_stats", &supported));
        REQUIRE(supported == 1);
        REQUIRE_OK(vsag_index_check_feature(index.get(), "analyze_index_by_search", &supported));
        REQUIRE(supported == 1);
        REQUIRE_OK(vsag_index_check_feature(index.get(), "knn_search", &supported));
        REQUIRE(supported == 1);
        REQUIRE_OK(vsag_index_check_feature(index.get(), "serialize_file", &supported));
        REQUIRE(supported == 1);
        REQUIRE_OK(vsag_index_check_feature(index.get(), "need_train", &supported));
        REQUIRE(supported == 0);
        REQUIRE(code_of(vsag_index_check_feature(index.get(), "no_such_feature", &supported)) ==
                VSAG_INVALID_ARGUMENT);
    }

    SECTION("get_stats agrees with the get_stats feature flag") {
        // An index that reports SUPPORT_GET_STATS must return stats; one that does not must fail
        // with VSAG_UNSUPPORTED_INDEX_OPERATION instead of crashing or leaking an exception.
        const char* ivf_param = R"({
            "dtype": "float32", "metric_type": "l2", "dim": 4,
            "index_param": {"base_quantization_type": "fp32", "buckets_count": 4}
        })";
        const char* brute_force_param = R"({
            "dtype": "float32", "metric_type": "l2", "dim": 4,
            "index_param": {"base_quantization_type": "fp32"}
        })";
        struct AnalysisCandidate {
            const char* name;
            const char* params;
            bool must_support_get_stats;
        };
        const AnalysisCandidate candidates[] = {
            {"ivf", ivf_param, false},
            // factory_test.cpp requires SUPPORT_GET_STATS for brute_force.
            {"brute_force", brute_force_param, true},
        };
        for (const auto& candidate : candidates) {
            vsag_index_t* raw_index = nullptr;
            REQUIRE_OK(vsag_index_create(candidate.name, candidate.params, &raw_index));
            IndexPtr other(raw_index);
            std::vector<int64_t> ids(32);
            std::vector<float> vectors(static_cast<uint64_t>(32) * 4, 0.5F);
            for (int64_t i = 0; i < 32; ++i) {
                ids[i] = i;
            }
            vsag_dataset_t* raw_base = nullptr;
            REQUIRE_OK(vsag_dataset_create(&raw_base));
            DatasetPtr base(raw_base);
            REQUIRE_OK(vsag_dataset_set_num_elements(raw_base, 32));
            REQUIRE_OK(vsag_dataset_set_dim(raw_base, 4));
            REQUIRE_OK(vsag_dataset_set_ids(raw_base, ids.data()));
            REQUIRE_OK(vsag_dataset_set_float32_vectors(raw_base, vectors.data()));
            REQUIRE_OK(vsag_index_build(other.get(), base.get()));

            INFO("index: " << candidate.name);
            int32_t supported = -1;
            REQUIRE_OK(vsag_index_check_feature(other.get(), "get_stats", &supported));
            if (candidate.must_support_get_stats) {
                REQUIRE(supported == 1);
            }
            char* raw_json = nullptr;
            auto* error = vsag_index_get_stats(other.get(), &raw_json);
            if (supported == 1) {
                REQUIRE(error == nullptr);
                REQUIRE(raw_json != nullptr);
                CStringPtr json(raw_json);
                REQUIRE(vsag::JsonType::Parse(raw_json).IsObject());
            } else {
                REQUIRE(error != nullptr);
                REQUIRE(vsag_error_code(error) == VSAG_UNSUPPORTED_INDEX_OPERATION);
                vsag_error_destroy(error);
                REQUIRE(raw_json == nullptr);
            }
        }
    }
}

TEST_CASE("vsag_c_api inspection and analysis invalid arguments", "[vsag_c_api][ut]") {
    TestData data;
    auto index = data.BuildIndex();
    auto query = make_dense(data.Row(0), 1);
    char* raw_json = nullptr;
    vsag_index_t* raw_index = nullptr;
    int32_t supported = 0;

    REQUIRE(code_of(vsag_index_get_stats(nullptr, &raw_json)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_get_stats(index.get(), nullptr)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_analyze_by_search(
                nullptr, query.get(), 1, search_parameters, nullptr, &raw_json)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_analyze_by_search(
                index.get(), nullptr, 1, search_parameters, nullptr, &raw_json)) ==
            VSAG_INVALID_ARGUMENT);
    // k must be positive and a query is required.
    REQUIRE(code_of(vsag_index_analyze_by_search(
                index.get(), query.get(), 0, search_parameters, nullptr, &raw_json)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_analyze_by_search(
                index.get(), query.get(), -1, search_parameters, nullptr, &raw_json)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_analyze_by_search(
                index.get(), nullptr, -1, search_parameters, nullptr, &raw_json)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_analyze_by_search(
                index.get(), nullptr, 0, nullptr, nullptr, &raw_json)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_analyze_by_search(
                index.get(), query.get(), 1, nullptr, nullptr, &raw_json)) ==
            VSAG_INVALID_ARGUMENT);
    // k wider than 32 bits would wrap inside the analyzers.
    REQUIRE(
        code_of(vsag_index_analyze_by_search(
            index.get(), query.get(), int64_t{1} << 32, search_parameters, nullptr, &raw_json)) ==
        VSAG_INVALID_ARGUMENT);
    {
        // The analysis cannot honor a filter, so it must not report unfiltered results.
        vsag_filter_t* raw_filter = nullptr;
        std::vector<int64_t> listed{0};
        REQUIRE_OK(vsag_filter_create_id_list(
            listed.data(), listed.size(), VSAG_FILTER_DENY, &raw_filter));
        FilterPtr filter(raw_filter);
        REQUIRE(code_of(vsag_index_analyze_by_search(
                    index.get(), query.get(), 1, search_parameters, filter.get(), &raw_json)) ==
                VSAG_UNSUPPORTED_INDEX_OPERATION);
        REQUIRE(raw_json == nullptr);
    }
    REQUIRE(code_of(vsag_index_analyze_by_search(
                index.get(), query.get(), 1, search_parameters, nullptr, nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_check_feature(nullptr, "get_stats", &supported)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_check_feature(index.get(), nullptr, &supported)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_check_feature(index.get(), "get_stats", nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_inspect_index_file(nullptr, &raw_json)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_inspect_index_file("/nonexistent_dir/index.bin", nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_load_file(nullptr, nullptr, &raw_index)) == VSAG_INVALID_ARGUMENT);
    REQUIRE(code_of(vsag_index_load_file("/nonexistent_dir/index.bin", nullptr, nullptr)) ==
            VSAG_INVALID_ARGUMENT);
    vsag_string_destroy(nullptr);

    // A missing file is reported, not fatal.
    raw_json = nullptr;
    REQUIRE(code_of(vsag_inspect_index_file("/nonexistent_dir/index.bin", &raw_json)) ==
            VSAG_MISSING_FILE);
    REQUIRE(raw_json == nullptr);
    raw_index = nullptr;
    REQUIRE(code_of(vsag_index_load_file("/nonexistent_dir/index.bin", nullptr, &raw_index)) ==
            VSAG_MISSING_FILE);
    REQUIRE(raw_index == nullptr);

    // A file without a usable footer cannot be reopened without an explicit build parameter.
    auto dir = fixtures::TempDir("vsag_c_api_bad_file");
    auto path = dir.GenerateRandomFile();
    REQUIRE_OK(vsag_index_serialize_file(index.get(), path.c_str()));
    {
        std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(file.is_open());
        file.seekp(-8, std::ios::end);
        const char zeros[8] = {};
        file.write(zeros, static_cast<std::streamsize>(sizeof(zeros)));
    }
    raw_json = nullptr;
    REQUIRE(code_of(vsag_inspect_index_file(path.c_str(), &raw_json)) != VSAG_SUCCESS);
    REQUIRE(raw_json == nullptr);
    raw_index = nullptr;
    REQUIRE(code_of(vsag_index_load_file(path.c_str(), nullptr, &raw_index)) != VSAG_SUCCESS);
    REQUIRE(raw_index == nullptr);
}

TEST_CASE("vsag_c_api load_file accepts hgraph indexes only", "[vsag_c_api][ut]") {
    TestData data;
    const char* brute_force_param = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 128,
        "index_param": {"base_quantization_type": "fp32"}
    })";
    auto index = make_index("brute_force", brute_force_param);
    auto base = make_dense(data.datas.data(), num_vectors, data.ids.data());
    REQUIRE_OK(vsag_index_build(index.get(), base.get()));

    auto dir = fixtures::TempDir("vsag_c_api_load_non_hgraph");
    auto path = dir.GenerateRandomFile();
    REQUIRE_OK(vsag_index_serialize_file(index.get(), path.c_str()));

    vsag_index_t* raw_index = nullptr;
    auto* error = vsag_index_load_file(path.c_str(), nullptr, &raw_index);
    REQUIRE(error != nullptr);
    REQUIRE(vsag_error_code(error) == VSAG_UNSUPPORTED_INDEX_OPERATION);
    const std::string message = vsag_error_message(error);
    REQUIRE(message.find("only hgraph index files can be loaded") != std::string::npos);
    REQUIRE(message.find("brute_force") != std::string::npos);
    vsag_error_destroy(error);
    REQUIRE(raw_index == nullptr);
}

TEST_CASE("vsag_c_api simq multi-vector parity and lifecycle", "[vsag_c_api][ut]") {
    constexpr int64_t mv_dim = 16;
    const std::string build_param = R"({
        "dtype": "float32",
        "dim": 16,
        "metric_type": "ip",
        "index_param": {
            "base_io_type": "memory_io",
            "init_cluster_ratio": 0.25,
            "max_cluster_size": 32,
            "split_start_idx": 16,
            "random_seed": 42,
            "coarse_k": 16,
            "rerank_k": 64,
            "build_thread_count": 1,
            "split_delay_seconds": 0.0,
            "quantization_type": "fp32"
        }
    })";
    const char* search_param = R"({"simq": {"coarse_k": 16, "rerank_k": 64}})";

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);

    const std::vector<uint32_t> base_lengths{3, 1, 5, 2, 4, 6, 2, 3, 5, 1, 4, 2};
    const int64_t num_base = static_cast<int64_t>(base_lengths.size());
    std::vector<uint64_t> base_offsets(num_base + 1, 0);
    std::vector<int64_t> base_ids(num_base);
    for (int64_t i = 0; i < num_base; ++i) {
        base_ids[i] = 100 + i;
        base_offsets[i + 1] = base_offsets[i] + base_lengths[i];
    }
    std::vector<float> base_tokens(base_offsets.back() * mv_dim);
    for (auto& v : base_tokens) {
        v = dist(rng);
    }

    const std::vector<uint32_t> add_lengths{2, 4, 1, 3};
    const int64_t num_add = static_cast<int64_t>(add_lengths.size());
    std::vector<uint64_t> add_offsets(num_add + 1, 0);
    std::vector<int64_t> add_ids(num_add);
    for (int64_t i = 0; i < num_add; ++i) {
        add_ids[i] = 200 + i;
        add_offsets[i + 1] = add_offsets[i] + add_lengths[i];
    }
    std::vector<float> add_tokens(add_offsets.back() * mv_dim);
    for (auto& v : add_tokens) {
        v = dist(rng);
    }

    const std::vector<uint64_t> query_offsets{0, 4};
    std::vector<float> query_tokens(4 * mv_dim);
    for (auto& v : query_tokens) {
        v = dist(rng);
    }

    // Native C++ SIMQ reference.
    auto cpp_created = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(cpp_created.has_value());
    auto cpp_index = cpp_created.value();

    std::vector<vsag::MultiVector> cpp_base_mvs(num_base);
    for (int64_t i = 0; i < num_base; ++i) {
        cpp_base_mvs[i].len_ = base_lengths[i];
        cpp_base_mvs[i].vectors_ = base_tokens.data() + base_offsets[i] * mv_dim;
    }
    auto cpp_base = vsag::Dataset::Make()
                        ->NumElements(num_base)
                        ->Dim(mv_dim)
                        ->Ids(base_ids.data())
                        ->MultiVectors(cpp_base_mvs.data())
                        ->MultiVectorDim(mv_dim)
                        ->Owner(false);
    REQUIRE(cpp_index->Build(cpp_base).has_value());

    std::vector<vsag::MultiVector> cpp_add_mvs(num_add);
    for (int64_t i = 0; i < num_add; ++i) {
        cpp_add_mvs[i].len_ = add_lengths[i];
        cpp_add_mvs[i].vectors_ = add_tokens.data() + add_offsets[i] * mv_dim;
    }
    auto cpp_add = vsag::Dataset::Make()
                       ->NumElements(num_add)
                       ->Dim(mv_dim)
                       ->Ids(add_ids.data())
                       ->MultiVectors(cpp_add_mvs.data())
                       ->MultiVectorDim(mv_dim)
                       ->Owner(false);
    REQUIRE(cpp_index->Add(cpp_add).has_value());

    vsag::MultiVector cpp_query_mv{4, query_tokens.data()};
    auto cpp_query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(mv_dim)
                         ->MultiVectors(&cpp_query_mv)
                         ->MultiVectorDim(mv_dim)
                         ->Owner(false);
    auto cpp_res = cpp_index->KnnSearch(cpp_query, 5, search_param);
    REQUIRE(cpp_res.has_value());

    // C API SIMQ index with identical data and parameters.
    auto c_index = make_index("simq", build_param.c_str());
    auto make_mv = [&](int64_t n, const int64_t* ids, const uint64_t* offsets, const float* vecs) {
        vsag_dataset_t* raw = nullptr;
        REQUIRE_OK(vsag_dataset_create(&raw));
        DatasetPtr ds(raw);
        REQUIRE_OK(vsag_dataset_set_num_elements(raw, n));
        REQUIRE_OK(vsag_dataset_set_dim(raw, mv_dim));
        if (ids != nullptr) {
            REQUIRE_OK(vsag_dataset_set_ids(raw, ids));
        }
        REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(raw, offsets, vecs));
        return ds;
    };

    auto c_base = make_mv(num_base, base_ids.data(), base_offsets.data(), base_tokens.data());
    vsag_id_list_t* failed = nullptr;
    REQUIRE_OK(vsag_index_build_with_failed_ids(c_index.get(), c_base.get(), &failed));
    REQUIRE(vsag_id_list_count(failed) == 0);
    vsag_id_list_destroy(failed);

    auto c_add = make_mv(num_add, add_ids.data(), add_offsets.data(), add_tokens.data());
    failed = nullptr;
    REQUIRE_OK(vsag_index_add_with_failed_ids(c_index.get(), c_add.get(), &failed));
    REQUIRE(vsag_id_list_count(failed) == 0);
    vsag_id_list_destroy(failed);

    int64_t num_elements = 0;
    REQUIRE_OK(vsag_index_get_num_elements(c_index.get(), &num_elements));
    REQUIRE(num_elements == num_base + num_add);

    auto c_query = make_mv(1, nullptr, query_offsets.data(), query_tokens.data());
    vsag_search_result_t* c_res = nullptr;
    REQUIRE_OK(
        vsag_index_knn_search(c_index.get(), c_query.get(), 5, search_param, nullptr, &c_res));
    ResultPtr c_res_guard(c_res);

    REQUIRE(vsag_search_result_count(c_res) == cpp_res.value()->GetDim());
    for (int64_t i = 0; i < vsag_search_result_count(c_res); ++i) {
        REQUIRE(vsag_search_result_ids(c_res)[i] == cpp_res.value()->GetIds()[i]);
        REQUIRE(vsag_search_result_distances(c_res)[i] == cpp_res.value()->GetDistances()[i]);
    }

    // Serialize and deserialize round-trip preserves exact IDs and distances.
    auto dir = fixtures::TempDir("vsag_c_api_simq");
    const std::string path = dir.GenerateRandomFile();
    REQUIRE_OK(vsag_index_serialize_file(c_index.get(), path.c_str()));

    auto loaded = make_index("simq", build_param.c_str());
    REQUIRE_OK(vsag_index_deserialize_file(loaded.get(), path.c_str()));
    vsag_search_result_t* loaded_res = nullptr;
    REQUIRE_OK(
        vsag_index_knn_search(loaded.get(), c_query.get(), 5, search_param, nullptr, &loaded_res));
    ResultPtr loaded_guard(loaded_res);
    REQUIRE(vsag_search_result_count(loaded_res) == vsag_search_result_count(c_res));
    for (int64_t i = 0; i < vsag_search_result_count(loaded_res); ++i) {
        REQUIRE(vsag_search_result_ids(loaded_res)[i] == vsag_search_result_ids(c_res)[i]);
        REQUIRE(vsag_search_result_distances(loaded_res)[i] ==
                vsag_search_result_distances(c_res)[i]);
    }
}

TEST_CASE("vsag_c_api multi-vector validation and float16", "[vsag_c_api][ut]") {
    constexpr int64_t mv_dim = 8;
    const char* fp32_param = R"({
        "dtype": "float32",
        "dim": 8,
        "metric_type": "ip",
        "index_param": {
            "base_io_type": "memory_io",
            "init_cluster_ratio": 0.5,
            "max_cluster_size": 16,
            "split_start_idx": 8,
            "random_seed": 7,
            "coarse_k": 8,
            "rerank_k": 16,
            "build_thread_count": 1,
            "quantization_type": "fp32"
        }
    })";
    auto index = make_index("simq", fp32_param);

    std::vector<int64_t> ids{1, 2};
    std::vector<float> tokens(4 * mv_dim, 0.5F);
    auto make_raw = [&]() {
        vsag_dataset_t* raw = nullptr;
        REQUIRE_OK(vsag_dataset_create(&raw));
        return DatasetPtr(raw);
    };

    // NULL offsets with non-NULL vectors.
    {
        auto ds = make_raw();
        REQUIRE_OK(vsag_dataset_set_num_elements(ds.get(), 2));
        REQUIRE_OK(vsag_dataset_set_dim(ds.get(), mv_dim));
        REQUIRE_OK(vsag_dataset_set_ids(ds.get(), ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(ds.get(), nullptr, tokens.data()));
        REQUIRE(code_of(vsag_index_build(index.get(), ds.get())) == VSAG_INVALID_ARGUMENT);
    }
    // Non-zero offsets[0].
    {
        std::vector<uint64_t> bad{1, 2, 4};
        auto ds = make_raw();
        REQUIRE_OK(vsag_dataset_set_num_elements(ds.get(), 2));
        REQUIRE_OK(vsag_dataset_set_dim(ds.get(), mv_dim));
        REQUIRE_OK(vsag_dataset_set_ids(ds.get(), ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(ds.get(), bad.data(), tokens.data()));
        REQUIRE(code_of(vsag_index_build(index.get(), ds.get())) == VSAG_INVALID_ARGUMENT);
    }
    // Decreasing offsets.
    {
        std::vector<uint64_t> bad{0, 3, 2};
        auto ds = make_raw();
        REQUIRE_OK(vsag_dataset_set_num_elements(ds.get(), 2));
        REQUIRE_OK(vsag_dataset_set_dim(ds.get(), mv_dim));
        REQUIRE_OK(vsag_dataset_set_ids(ds.get(), ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(ds.get(), bad.data(), tokens.data()));
        REQUIRE(code_of(vsag_index_build(index.get(), ds.get())) == VSAG_INVALID_ARGUMENT);
    }
    // NULL vectors with positive token count.
    {
        std::vector<uint64_t> offs{0, 2, 4};
        auto ds = make_raw();
        REQUIRE_OK(vsag_dataset_set_num_elements(ds.get(), 2));
        REQUIRE_OK(vsag_dataset_set_dim(ds.get(), mv_dim));
        REQUIRE_OK(vsag_dataset_set_ids(ds.get(), ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(ds.get(), offs.data(), nullptr));
        REQUIRE(code_of(vsag_index_build(index.get(), ds.get())) == VSAG_INVALID_ARGUMENT);
    }
    // Non-positive dim.
    {
        std::vector<uint64_t> offs{0, 2, 4};
        auto ds = make_raw();
        REQUIRE_OK(vsag_dataset_set_num_elements(ds.get(), 2));
        REQUIRE_OK(vsag_dataset_set_dim(ds.get(), 0));
        REQUIRE_OK(vsag_dataset_set_ids(ds.get(), ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(ds.get(), offs.data(), tokens.data()));
        REQUIRE(code_of(vsag_index_build(index.get(), ds.get())) == VSAG_INVALID_ARGUMENT);
    }
    // Mixing dense and multi-vector on one dataset.
    {
        std::vector<uint64_t> offs{0, 2, 4};
        auto ds = make_raw();
        REQUIRE_OK(vsag_dataset_set_num_elements(ds.get(), 2));
        REQUIRE_OK(vsag_dataset_set_dim(ds.get(), mv_dim));
        REQUIRE_OK(vsag_dataset_set_ids(ds.get(), ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_vectors(ds.get(), tokens.data()));
        REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(ds.get(), offs.data(), tokens.data()));
        REQUIRE(code_of(vsag_index_build(index.get(), ds.get())) == VSAG_INVALID_ARGUMENT);
    }
    // Empty document (0 tokens) rejected by SIMQ.
    {
        std::vector<uint64_t> offs{0, 2, 2};
        auto ds = make_raw();
        REQUIRE_OK(vsag_dataset_set_num_elements(ds.get(), 2));
        REQUIRE_OK(vsag_dataset_set_dim(ds.get(), mv_dim));
        REQUIRE_OK(vsag_dataset_set_ids(ds.get(), ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(ds.get(), offs.data(), tokens.data()));
        REQUIRE(code_of(vsag_index_build(index.get(), ds.get())) == VSAG_INVALID_ARGUMENT);
    }
    // Overflowing per-document token count (> UINT32_MAX).
    {
        const uint64_t too_many =
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1ULL;
        std::vector<uint64_t> bad{0, too_many};
        auto ds = make_raw();
        REQUIRE_OK(vsag_dataset_set_num_elements(ds.get(), 1));
        REQUIRE_OK(vsag_dataset_set_dim(ds.get(), mv_dim));
        REQUIRE_OK(vsag_dataset_set_ids(ds.get(), ids.data()));
        REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(ds.get(), bad.data(), tokens.data()));
        REQUIRE(code_of(vsag_index_build(index.get(), ds.get())) == VSAG_INVALID_ARGUMENT);
    }
    // Empty build (0 docs) follows the native IndexImpl empty-batch early return.
    {
        std::vector<uint64_t> offs{0};
        auto ds = make_raw();
        REQUIRE_OK(vsag_dataset_set_num_elements(ds.get(), 0));
        REQUIRE_OK(vsag_dataset_set_dim(ds.get(), mv_dim));
        REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(ds.get(), offs.data(), nullptr));
        REQUIRE_OK(vsag_index_build(index.get(), ds.get()));
        int64_t count = -1;
        REQUIRE_OK(vsag_index_get_num_elements(index.get(), &count));
        REQUIRE(count == 0);
    }

    // Float16 SIMQ end-to-end.
    const char* fp16_param = R"({
        "dtype": "float16",
        "dim": 8,
        "metric_type": "ip",
        "index_param": {
            "base_io_type": "memory_io",
            "init_cluster_ratio": 0.5,
            "max_cluster_size": 16,
            "split_start_idx": 8,
            "random_seed": 7,
            "coarse_k": 8,
            "rerank_k": 16,
            "build_thread_count": 1,
            "quantization_type": "fp32"
        }
    })";
    auto fp16_index = make_index("simq", fp16_param);
    // 0x3C00 = 1.0 in IEEE 754 binary16, 0x3800 = 0.5
    std::vector<uint16_t> fp16_tokens(5 * mv_dim, 0x3800);
    for (int64_t d = 0; d < mv_dim; ++d) {
        fp16_tokens[d] = 0x3C00;
    }
    std::vector<uint64_t> fp16_offsets{0, 2, 5};
    auto fp16_ds = make_raw();
    REQUIRE_OK(vsag_dataset_set_num_elements(fp16_ds.get(), 2));
    REQUIRE_OK(vsag_dataset_set_dim(fp16_ds.get(), mv_dim));
    REQUIRE_OK(vsag_dataset_set_ids(fp16_ds.get(), ids.data()));
    REQUIRE_OK(vsag_dataset_set_float16_multi_vectors(
        fp16_ds.get(), fp16_offsets.data(), fp16_tokens.data()));
    REQUIRE_OK(vsag_index_build(fp16_index.get(), fp16_ds.get()));

    std::vector<uint16_t> fp16_query_tokens(2 * mv_dim, 0x3C00);
    std::vector<uint64_t> fp16_query_offsets{0, 2};
    auto fp16_query = make_raw();
    REQUIRE_OK(vsag_dataset_set_num_elements(fp16_query.get(), 1));
    REQUIRE_OK(vsag_dataset_set_dim(fp16_query.get(), mv_dim));
    REQUIRE_OK(vsag_dataset_set_float16_multi_vectors(
        fp16_query.get(), fp16_query_offsets.data(), fp16_query_tokens.data()));
    vsag_search_result_t* res = nullptr;
    REQUIRE_OK(vsag_index_knn_search(fp16_index.get(),
                                     fp16_query.get(),
                                     2,
                                     R"({"simq": {"coarse_k": 8, "rerank_k": 16}})",
                                     nullptr,
                                     &res));
    ResultPtr guard(res);
    REQUIRE(vsag_search_result_count(res) == 2);
    REQUIRE(vsag_search_result_ids(res)[0] == 1);

    // SIMQ supports CalcDistancesById and AnalyzeIndexBySearch with multi-vector queries.
    std::vector<float> calc_dists(2, 0.0F);
    REQUIRE_OK(vsag_index_calc_distances_by_ids(
        fp16_index.get(), fp16_query.get(), ids.data(), ids.size(), calc_dists.data()));
    REQUIRE(std::isfinite(calc_dists[0]));
    REQUIRE(std::isfinite(calc_dists[1]));
    REQUIRE(calc_dists[0] < calc_dists[1]);

    char* simq_analysis_raw = nullptr;
    REQUIRE_OK(vsag_index_analyze_by_search(fp16_index.get(),
                                            fp16_query.get(),
                                            2,
                                            R"({"simq": {"coarse_k": 8, "rerank_k": 16}})",
                                            nullptr,
                                            &simq_analysis_raw));
    auto simq_analysis = take_json(simq_analysis_raw);
    REQUIRE(simq_analysis["_analysis"]["index_type"].GetString() == "simq");
    REQUIRE(simq_analysis["result_count"].GetInt() == 2);

    // Concurrent builds on an empty SIMQ index must serialize under SIMQ::Build write lock so
    // exactly one succeeds and the other fails with VSAG_INVALID_ARGUMENT.
    {
        auto race_index = make_index("simq", fp16_param);
        std::atomic<bool> go{false};
        std::atomic<int> ok_count{0};
        std::atomic<int> invalid_count{0};
        auto run_build = [&](bool with_failed_ids) {
            while (not go.load(std::memory_order_acquire)) {
            }
            vsag_error_t* e = nullptr;
            if (with_failed_ids) {
                vsag_id_list_t* failed = nullptr;
                e = vsag_index_build_with_failed_ids(race_index.get(), fp16_ds.get(), &failed);
                if (failed != nullptr) {
                    vsag_id_list_destroy(failed);
                }
            } else {
                e = vsag_index_build(race_index.get(), fp16_ds.get());
            }
            if (e == nullptr) {
                ok_count.fetch_add(1, std::memory_order_relaxed);
            } else {
                if (vsag_error_code(e) == VSAG_INVALID_ARGUMENT) {
                    invalid_count.fetch_add(1, std::memory_order_relaxed);
                }
                vsag_error_destroy(e);
            }
        };
        std::thread t1(run_build, false);
        std::thread t2(run_build, true);
        go.store(true, std::memory_order_release);
        t1.join();
        t2.join();
        REQUIRE(ok_count.load() == 1);
        REQUIRE(invalid_count.load() == 1);
    }

    // Repeated non-empty build on an already populated SIMQ index must be rejected in both
    // build entry points without corrupting existing documents.
    vsag_error_t* rebuild_err = vsag_index_build(fp16_index.get(), fp16_ds.get());
    REQUIRE(rebuild_err != nullptr);
    REQUIRE(vsag_error_code(rebuild_err) == VSAG_INVALID_ARGUMENT);
    REQUIRE(std::string(vsag_error_message(rebuild_err)).find("already populated SIMQ index") !=
            std::string::npos);
    vsag_error_destroy(rebuild_err);

    vsag_id_list_t* rebuild_failed = nullptr;
    rebuild_err =
        vsag_index_build_with_failed_ids(fp16_index.get(), fp16_ds.get(), &rebuild_failed);
    REQUIRE(rebuild_err != nullptr);
    REQUIRE(vsag_error_code(rebuild_err) == VSAG_INVALID_ARGUMENT);
    REQUIRE(rebuild_failed == nullptr);
    vsag_error_destroy(rebuild_err);

    // Unsupported multi-vector operations (update_vector, train) are rejected at argument
    // validation rather than dispatched into dense-only backend paths.
    vsag_error_t* upd_err = vsag_index_update_vector(fp16_index.get(), 1, fp16_query.get(), 0);
    REQUIRE(upd_err != nullptr);
    REQUIRE(vsag_error_code(upd_err) == VSAG_INVALID_ARGUMENT);
    vsag_error_destroy(upd_err);

    vsag_error_t* train_err = vsag_index_train(fp16_index.get(), fp16_ds.get());
    REQUIRE(train_err != nullptr);
    REQUIRE(vsag_error_code(train_err) == VSAG_INVALID_ARGUMENT);
    vsag_error_destroy(train_err);

    // Original SIMQ index remains intact and searchable after rejected calls.
    vsag_search_result_t* post_res = nullptr;
    REQUIRE_OK(vsag_index_knn_search(fp16_index.get(),
                                     fp16_query.get(),
                                     2,
                                     R"({"simq": {"coarse_k": 8, "rerank_k": 16}})",
                                     nullptr,
                                     &post_res));
    ResultPtr post_guard(post_res);
    REQUIRE(vsag_search_result_count(post_res) == 2);
    REQUIRE(vsag_search_result_ids(post_res)[0] == 1);

    // Passing a multi-vector dataset to incompatible backends (e.g. SINDI or HGraph) must return
    // VSAG_INVALID_ARGUMENT before reaching the backend rather than dereferencing null storage.
    auto sindi_index = make_index(
        "sindi",
        R"({"dtype": "sparse", "metric_type": "ip", "index_param": {"use_reorder": false}})");
    auto hgraph_index = make_index("hgraph",
                                   R"({"dtype": "float32", "metric_type": "l2", "dim": 8,
            "index_param": {"max_degree": 16, "ef_construction": 32}})");
    std::vector<float> bad_tokens(2 * mv_dim, 1.0F);
    std::vector<uint64_t> bad_offsets{0, 2};
    std::vector<int64_t> bad_ids{7};
    auto bad_mv_ds = make_raw();
    REQUIRE_OK(vsag_dataset_set_num_elements(bad_mv_ds.get(), 1));
    REQUIRE_OK(vsag_dataset_set_dim(bad_mv_ds.get(), mv_dim));
    REQUIRE_OK(vsag_dataset_set_ids(bad_mv_ds.get(), bad_ids.data()));
    REQUIRE_OK(vsag_dataset_set_float32_multi_vectors(
        bad_mv_ds.get(), bad_offsets.data(), bad_tokens.data()));

    vsag_error_t* err = vsag_index_build(sindi_index.get(), bad_mv_ds.get());
    REQUIRE(err != nullptr);
    REQUIRE(vsag_error_code(err) == VSAG_INVALID_ARGUMENT);
    vsag_error_destroy(err);

    err = vsag_index_build(hgraph_index.get(), bad_mv_ds.get());
    REQUIRE(err != nullptr);
    REQUIRE(vsag_error_code(err) == VSAG_INVALID_ARGUMENT);
    vsag_error_destroy(err);

    vsag_search_result_t* bad_res = nullptr;
    err = vsag_index_knn_search(sindi_index.get(),
                                bad_mv_ds.get(),
                                1,
                                R"({"sindi": {"query_prune_ratio": 0}})",
                                nullptr,
                                &bad_res);
    REQUIRE(err != nullptr);
    REQUIRE(vsag_error_code(err) == VSAG_INVALID_ARGUMENT);
    REQUIRE(bad_res == nullptr);
    vsag_error_destroy(err);
}
