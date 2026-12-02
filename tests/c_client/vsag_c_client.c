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
//
// Pure C11 client for the standalone VSAG C archive. It builds a small HGraph from generated
// float32 vectors, checks that every query finds itself as its nearest neighbour, then
// serializes the index through host memory, deserializes it into a fresh index and searches
// again. It must compile with: cc -std=c11 -Wall -Wextra -Werror -pedantic.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vsag/vsag_c_api.h>

#define NUM_VECTORS 256
#define DIM 32
#define NUM_QUERIES 4
#define TOP_K 1

static const char* index_param = "{\"dtype\":\"float32\",\"metric_type\":\"l2\",\"dim\":32,"
                                 "\"index_param\":{\"base_quantization_type\":\"fp32\","
                                 "\"max_degree\":16,\"ef_construction\":100,"
                                 "\"build_thread_count\":1}}";
static const char* search_param = "{\"hgraph\":{\"ef_search\":64}}";

// Reports one failed call and releases the error object. Returns 0 on success.
static int
check(vsag_error_t* error, const char* what) {
    if (error == NULL) {
        return 0;
    }
    fprintf(stderr, "error: %s: %s (code %d)\n", what, vsag_error_message(error),
            (int)vsag_error_code(error));
    vsag_error_destroy(error);
    return -1;
}

// A growable byte buffer owned by this client, used by the serialization callbacks.
struct memory_storage {
    unsigned char* data;
    uint64_t size;
    uint64_t capacity;
};

static int32_t
write_storage(void* user_data, uint64_t offset, uint64_t size, const void* data) {
    struct memory_storage* storage = (struct memory_storage*)user_data;
    const uint64_t end = offset + size;
    if (end < offset) {
        return -1;
    }
    if (end > storage->capacity) {
        uint64_t capacity = storage->capacity == 0 ? 4096 : storage->capacity;
        unsigned char* grown = NULL;
        while (capacity < end) {
            capacity *= 2;
        }
        grown = (unsigned char*)realloc(storage->data, (size_t)capacity);
        if (grown == NULL) {
            return -1;
        }
        storage->data = grown;
        storage->capacity = capacity;
    }
    if (size > 0) {
        memcpy(storage->data + offset, data, (size_t)size);
    }
    if (end > storage->size) {
        storage->size = end;
    }
    return 0;
}

static int32_t
read_storage(void* user_data, uint64_t offset, uint64_t size, void* dest) {
    const struct memory_storage* storage = (const struct memory_storage*)user_data;
    if (offset + size < offset || offset + size > storage->size) {
        return -1;
    }
    if (size > 0) {
        memcpy(dest, storage->data + offset, (size_t)size);
    }
    return 0;
}

static uint64_t
size_storage(void* user_data) {
    return ((const struct memory_storage*)user_data)->size;
}

// Deterministic vectors: query i is a copy of base vector i, so its nearest neighbour is
// itself with a distance of exactly zero.
static void
fill_vectors(float* vectors) {
    uint32_t state = 0x9E3779B9U;
    int64_t index = 0;
    for (index = 0; index < NUM_VECTORS * DIM; ++index) {
        state = state * 1664525U + 1013904223U;
        vectors[index] = (float)((state >> 8) & 0xFFFFU) / 65535.0F;
    }
}

static int
make_dataset(const float* vectors, const int64_t* ids, int64_t count, vsag_dataset_t** out) {
    vsag_dataset_t* dataset = NULL;
    if (check(vsag_dataset_create(&dataset), "vsag_dataset_create") != 0) {
        return -1;
    }
    if (check(vsag_dataset_set_num_elements(dataset, count), "vsag_dataset_set_num_elements") !=
            0 ||
        check(vsag_dataset_set_dim(dataset, DIM), "vsag_dataset_set_dim") != 0 ||
        check(vsag_dataset_set_float32_vectors(dataset, vectors),
              "vsag_dataset_set_float32_vectors") != 0 ||
        check(vsag_dataset_set_ids(dataset, ids), "vsag_dataset_set_ids") != 0) {
        vsag_dataset_destroy(dataset);
        return -1;
    }
    *out = dataset;
    return 0;
}

// Searches `queries` and requires query i to return base id i as the single top hit.
static int
check_top1(const vsag_index_t* index, const float* queries, const int64_t* expected) {
    int64_t ids[NUM_QUERIES * TOP_K];
    float distances[NUM_QUERIES * TOP_K];
    int64_t counts[NUM_QUERIES];
    int64_t query = 0;

    memset(ids, 0, sizeof(ids));
    memset(distances, 0, sizeof(distances));
    memset(counts, 0, sizeof(counts));
    if (check(vsag_index_knn_search_float32(index, queries, NUM_QUERIES, DIM, TOP_K, search_param,
                                            NULL, ids, distances, counts),
              "vsag_index_knn_search_float32") != 0) {
        return -1;
    }
    for (query = 0; query < NUM_QUERIES; ++query) {
        const float distance = distances[query * TOP_K];
        if (counts[query] != TOP_K) {
            fprintf(stderr, "error: query %d returned %d results, expected %d\n", (int)query,
                    (int)counts[query], (int)TOP_K);
            return -1;
        }
        if (ids[query * TOP_K] != expected[query]) {
            fprintf(stderr, "error: query %d returned id %d, expected %d\n", (int)query,
                    (int)ids[query * TOP_K], (int)expected[query]);
            return -1;
        }
        if (!(isfinite(distance) && fabs(distance) <= 1e-5)) {
            fprintf(stderr, "error: query %d returned distance %f, expected a finite 0\n",
                    (int)query, (double)distance);
            return -1;
        }
    }
    return 0;
}

int
main(void) {
    float* base_vectors = NULL;
    float* query_vectors = NULL;
    int64_t* ids = NULL;
    int64_t* expected = NULL;
    vsag_dataset_t* base = NULL;
    vsag_dataset_t* queries = NULL;
    vsag_index_t* index = NULL;
    vsag_index_t* loaded = NULL;
    struct memory_storage storage;
    int64_t num_elements = 0;
    int64_t i = 0;
    int status = 1;

    memset(&storage, 0, sizeof(storage));

    if (vsag_c_api_version() != VSAG_C_API_VERSION) {
        fprintf(stderr, "error: C API version %u, header expects %u\n",
                (unsigned)vsag_c_api_version(), (unsigned)VSAG_C_API_VERSION);
        return 1;
    }

    base_vectors = (float*)malloc(sizeof(float) * NUM_VECTORS * DIM);
    query_vectors = (float*)malloc(sizeof(float) * NUM_QUERIES * DIM);
    ids = (int64_t*)malloc(sizeof(int64_t) * NUM_VECTORS);
    expected = (int64_t*)malloc(sizeof(int64_t) * NUM_QUERIES);
    if (base_vectors == NULL || query_vectors == NULL || ids == NULL || expected == NULL) {
        fprintf(stderr, "error: out of memory while generating test data\n");
        goto cleanup;
    }
    fill_vectors(base_vectors);
    for (i = 0; i < NUM_VECTORS; ++i) {
        ids[i] = i;
    }
    for (i = 0; i < NUM_QUERIES; ++i) {
        expected[i] = i;
        memcpy(query_vectors + i * DIM, base_vectors + i * DIM, sizeof(float) * DIM);
    }

    if (make_dataset(base_vectors, ids, NUM_VECTORS, &base) != 0 ||
        make_dataset(query_vectors, expected, NUM_QUERIES, &queries) != 0) {
        goto cleanup;
    }
    if (check(vsag_index_create("hgraph", index_param, &index), "vsag_index_create") != 0) {
        goto cleanup;
    }
    if (check(vsag_index_build(index, base), "vsag_index_build") != 0 ||
        check(vsag_index_get_num_elements(index, &num_elements),
              "vsag_index_get_num_elements") != 0) {
        goto cleanup;
    }
    if (num_elements != NUM_VECTORS) {
        fprintf(stderr, "error: index holds %d elements, expected %d\n", (int)num_elements,
                NUM_VECTORS);
        goto cleanup;
    }
    if (check_top1(index, query_vectors, expected) != 0) {
        goto cleanup;
    }

    // Round-trip through host-provided memory: no file system access is required.
    if (check(vsag_index_serialize_writer(index, write_storage, &storage),
              "vsag_index_serialize_writer") != 0) {
        goto cleanup;
    }
    if (storage.size == 0) {
        fprintf(stderr, "error: serialized index is empty\n");
        goto cleanup;
    }
    if (check(vsag_index_create("hgraph", index_param, &loaded), "vsag_index_create") != 0 ||
        check(vsag_index_deserialize_reader(loaded, read_storage, size_storage, &storage),
              "vsag_index_deserialize_reader") != 0) {
        goto cleanup;
    }
    if (check_top1(loaded, query_vectors, expected) != 0) {
        goto cleanup;
    }

    printf("ok: C API version %u, %d vectors of dim %d, %d queries matched, "
           "serialized %llu bytes\n",
           (unsigned)vsag_c_api_version(), NUM_VECTORS, DIM, NUM_QUERIES,
           (unsigned long long)storage.size);
    status = 0;

cleanup:
    vsag_index_destroy(loaded);
    vsag_index_destroy(index);
    vsag_dataset_destroy(queries);
    vsag_dataset_destroy(base);
    free(storage.data);
    free(expected);
    free(ids);
    free(query_vectors);
    free(base_vectors);
    return status;
}
