<!-- vsag-doc
tier: 2
category: api
status: specialized
languages: c
-->

# C API

VSAG exports a versioned pure C ABI in `include/vsag/vsag_c_api.h`, backed by the shared library `libvsag_c`. It wraps the same native index implementations as the [C++ API](../api/) and serves both standalone C applications and foreign-function language bindings (including [Python (`pyvsag`)](pyvsag.md), Go, Rust, and Java).

| Item | Details |
| --- | --- |
| Header & library | `#include <vsag/vsag_c_api.h>`, shared library `libvsag_c` (`ENABLE_PYBINDS=ON`) |
| Tier / Status | Tier 2 — Specialized C ABI and FFI foundation |
| ABI version | `VSAG_C_API_VERSION` (`3`), verified at runtime via `vsag_c_api_version()` |
| Language baseline | C11+ (`<stdint.h>` fixed-width integers; also compatible with C++17+) |
| Prebuilt archive | Linux `x86_64` `vsag-c-vX.Y.Z-linux-x86_64.tar.gz` (glibc 2.28+, requires only `libgomp.so.1`) |
| Related | [Installation](installation.md), [C++ API Reference](../api/), [Online Optimization and Diagnostics](../tuning/diagnostics.md) |

## ABI conventions and error handling

`libvsag_c` exports only `vsag_*` symbols. Verify `vsag_c_api_version() == VSAG_C_API_VERSION` when dynamically loading the shared library:

- **Opaque handles:** `vsag_index_t`, `vsag_dataset_t`, `vsag_filter_t`, `vsag_search_result_t`, `vsag_id_list_t`, `vsag_engine_options_t`, `vsag_engine_t`, `vsag_agent_t`, and `vsag_error_t` are opaque types. Each handle has a matching `*_destroy` function, and passing `NULL` is always a no-op.
- **Explicit error return:** Every fallible function returns `vsag_error_t*` (`NULL` on success). Inspect failures with `vsag_error_code(err)` and `vsag_error_message(err)`, then release the object with `vsag_error_destroy(err)`. No C++ exceptions cross the boundary and no thread-local error state is used.
- **File-I/O prefix contract:** File open and stream failures during `vsag_index_serialize_file` or `vsag_index_deserialize_file` start their error message with `VSAG_FILE_IO_PREFIX` (`"file I/O: "`), allowing FFI bindings to distinguish OS I/O errors from index format errors.
- **Borrowed input buffers:** The dataset and filter APIs borrow vector arrays, ID arrays and bitmap buffers. Buffers attached to a `vsag_dataset_t` or `vsag_filter_t` bitmap must stay valid for the lifetime of that handle.
- **Returned pointers and strings:** Pointers returned by getters (`vsag_search_result_ids`, `vsag_id_list_data`) remain valid until their owning handle is destroyed. JSON strings written to `char**` out-parameters are caller-owned and must be released with `vsag_string_destroy(str)` (`NULL` on error).
- **Thread safety:** `vsag_index_t` supports concurrent searches. `vsag_dataset_t`, `vsag_filter_t`, and `vsag_search_result_t` handles may be read concurrently but must not be mutated or destroyed while in use.

### Error codes

| Macro | Value | Meaning |
| --- | --- | --- |
| `VSAG_SUCCESS` | `0` | Operation succeeded (`vsag_error_code(NULL)` also returns `0`). |
| `VSAG_UNKNOWN_ERROR` | `-1` | Unclassified unexpected failure. |
| `VSAG_INTERNAL_ERROR` | `-2` | Internal engine error or failing host `vsag_write_fn` callback. |
| `VSAG_INVALID_ARGUMENT` | `-3` | Null required pointer, malformed JSON parameter, or out-of-range argument. |
| `VSAG_WRONG_STATUS` | `-4` | Index state does not permit the requested transition. |
| `VSAG_BUILD_TWICE` | `-5` | `vsag_index_build` called on an already built index. |
| `VSAG_INDEX_NOT_EMPTY` | `-6` | Operation requires an empty index. |
| `VSAG_UNSUPPORTED_INDEX` | `-7` | Unknown index factory name. |
| `VSAG_UNSUPPORTED_INDEX_OPERATION` | `-8` | Selected index does not implement the requested operation. |
| `VSAG_DIMENSION_NOT_EQUAL` | `-9` | Dataset or query dimension does not match the index dimension. |
| `VSAG_INDEX_EMPTY` | `-10` | Operation cannot run on an empty index. |
| `VSAG_NO_ENOUGH_MEMORY` | `-11` | Memory allocation failed (including `NULL` from host `vsag_allocate_fn`). |
| `VSAG_READ_ERROR` | `-12` | Stream read error or failing host `vsag_read_fn` callback. |
| `VSAG_MISSING_FILE` | `-13` | Target file path does not exist. |
| `VSAG_INVALID_BINARY` | `-14` | Corrupted binary stream or missing serialization footer. |
| `VSAG_AGENT_WRITE_CONFLICT` | `-15` | Another writer advanced the journal or manifest. Refresh before retrying. |
| `VSAG_AGENT_TIMEOUT` | `-16` | The wait timed out. Background work continues. |
| `VSAG_AGENT_CALLBACK_ERROR` | `-17` | A host callback failed or returned an invalid reply. |

## Minimal working example

Build with `-DENABLE_PYBINDS=ON` (or extract the standalone Linux `x86_64` C archive from [Installation](installation.md)) and link against `-lvsag_c`:

```c
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <vsag/vsag_c_api.h>

static int
check_vsag(vsag_error_t* err, const char* step) {
    if (err == NULL) {
        return 0;
    }
    fprintf(stderr, "%s failed (%d): %s\n",
            step, vsag_error_code(err), vsag_error_message(err));
    vsag_error_destroy(err);
    return -1;
}

int
run_hgraph_demo(const float* vectors, const int64_t* ids, int64_t count, const float* query) {
    const char* build_params =
        "{\"dtype\":\"float32\",\"metric_type\":\"l2\",\"dim\":128,"
        "\"index_param\":{\"base_quantization_type\":\"sq8\","
        "\"precise_quantization_type\":\"fp32\",\"use_reorder\":true,"
        "\"max_degree\":32,\"ef_construction\":200}}";

    vsag_index_t* index = NULL;
    if (check_vsag(vsag_index_create("hgraph", build_params, &index), "create") != 0) {
        return -1;
    }

    vsag_dataset_t* base = NULL;
    vsag_id_list_t* failed = NULL;
    vsag_error_t* err = vsag_dataset_create(&base);
    if (err == NULL) err = vsag_dataset_set_num_elements(base, count);
    if (err == NULL) err = vsag_dataset_set_dim(base, 128);
    if (err == NULL) err = vsag_dataset_set_ids(base, ids);
    if (err == NULL) err = vsag_dataset_set_float32_vectors(base, vectors);
    if (err == NULL) err = vsag_index_build_with_failed_ids(index, base, &failed);
    vsag_dataset_destroy(base);
    if (check_vsag(err, "build") != 0) {
        vsag_index_destroy(index);
        return -1;
    }
    printf("failed IDs: %" PRIu64 "\n", vsag_id_list_count(failed));
    vsag_id_list_destroy(failed);

    int64_t out_ids[10];
    float out_dists[10];
    int64_t out_count = 0;
    err = vsag_index_knn_search_float32(
        index, query, 1, 128, 10, "{\"hgraph\":{\"ef_search\":100}}",
        NULL, out_ids, out_dists, &out_count);
    if (check_vsag(err, "knn_search_float32") != 0) {
        vsag_index_destroy(index);
        return -1;
    }
    for (int64_t i = 0; i < out_count; ++i) {
        printf("hit[%" PRId64 "] id=%" PRId64 " dist=%.4f\n", i, out_ids[i], out_dists[i]);
    }

    vsag_index_destroy(index);
    return 0;
}
```

## Datasets

A `vsag_dataset_t` wraps caller-owned buffers for both base vectors and queries. Set `vsag_dataset_set_num_elements` first, attach `vsag_dataset_set_ids` for `build` and `add`, and attach one vector representation:

| Function | Signature summary | Notes |
| --- | --- | --- |
| `vsag_dataset_create` / `vsag_dataset_destroy` | `(vsag_dataset_t** out)` / `(vsag_dataset_t* ds)` | Allocates and releases the lightweight view handle without touching caller buffers. |
| `vsag_dataset_set_num_elements` | `(vsag_dataset_t* ds, int64_t num_elements)` | Number of vectors (`1` for single-query search). |
| `vsag_dataset_set_dim` | `(vsag_dataset_t* ds, int64_t dim)` | Dense vector dimension; omit or ignore for CSR sparse vectors. |
| `vsag_dataset_set_ids` | `(vsag_dataset_t* ds, const int64_t* ids)` | Borrowed array of `num_elements` 64-bit IDs (required for `build` and `add`). |
| `vsag_dataset_set_float32_vectors` | `(vsag_dataset_t* ds, const float* vectors)` | Row-major buffer of `num_elements * dim` `float` values (`dtype: "float32"`). |
| `vsag_dataset_set_float16_vectors` | `(vsag_dataset_t* ds, const uint16_t* vectors)` | Raw 16-bit elements for indexes created with `dtype: "float16"` or `"bfloat16"`. |
| `vsag_dataset_set_int8_vectors` | `(vsag_dataset_t* ds, const int8_t* vectors)` | Row-major buffer of `num_elements * dim` `int8_t` values (`dtype: "int8"`). |
| `vsag_dataset_set_sparse_vectors` | `(vsag_dataset_t* ds, const uint32_t* ptrs, const uint32_t* idx, const float* vals)` | CSR sparse vectors: `ptrs` holds `num_elements + 1` offsets starting at `0`. |

## Index lifecycle and mutation

| Function | Purpose |
| --- | --- |
| `vsag_index_create(name, param, &index)` | Creates an index using the default process allocator and thread pool. |
| `vsag_index_destroy(index)` | Releases the index (`NULL` is a no-op). |
| `vsag_index_build(index, base)` | Builds the index from `base`, discarding any per-ID rejection list. |
| `vsag_index_build_with_failed_ids(index, base, &failed)` | Builds the index and writes rejected IDs to an owning `vsag_id_list_t*`. |
| `vsag_index_train(index, data)` | Trains quantizer or cluster parameters before incremental `vsag_index_add` calls. |
| `vsag_index_add(index, base, &failed_count)` | Inserts vectors from `base`; `failed_count` (may be `NULL`) receives rejected count. |
| `vsag_index_add_with_failed_ids(index, base, &failed)` | Inserts vectors and returns the exact rejected IDs in a `vsag_id_list_t*`. |
| `vsag_id_list_count` / `vsag_id_list_data` / `vsag_id_list_destroy` | Reads element count and `const int64_t*` buffer (`NULL` when empty), and frees the list. |
| `vsag_index_remove(index, ids, count, &removed)` | Deletes `count` IDs and writes the actual removed count to `removed`. |
| `vsag_index_update_ids(index, old_ids, new_ids, count)` | Renames `count` existing IDs, stopping at the first failure. |
| `vsag_index_update_vector(index, id, vector, force)` | Replaces the stored vector of `id` with single-element `vector` (`force` is `0` or `1`). |
| `vsag_index_clone(index, &out)` / `vsag_index_export_model(index, &out)` | Clones the full index or exports an empty trained model sharing trained parameters. |

## Search, filters, and data access

### Search and result handles

| Function | Purpose |
| --- | --- |
| `vsag_index_knn_search(index, query, k, params, filter, &res)` | Searches single-query `query` (`k > 0`, or `k == 0` on an empty index); `filter` may be `NULL`. |
| `vsag_index_range_search(index, query, radius, limit, params, filter, &res)` | Returns neighbors within `radius` of single-query `query` (`limit == -1` removes the cap). |
| `vsag_index_knn_search_float32(index, queries, nq, dim, k, params, filter, out_ids, out_dists, out_counts)` | Allocation-free hot path for `nq` dense `float32` queries into caller buffers of `nq * k` elements. |
| `vsag_search_result_count` / `ids` / `distances` / `statistics` / `destroy` | Reads hit count, `int64_t*` IDs, `float*` distances, and statistics JSON, then destroys the handle. |
| `vsag_index_calc_distances_by_ids(index, query, ids, count, out_dists)` | Writes `count` distances from single-query `query` into `out_dists` (`NaN` for missing IDs). |
| `vsag_index_get_vectors_by_ids(index, ids, count, out_vectors)` | Copies `count` stored `float32` vectors (`count * dim` floats) into `out_vectors`. |
| `vsag_index_get_num_elements` / `get_memory_usage` / `check_id_exist` / `get_min_max_id` | Reads element count, byte footprint, ID existence (`0`/`1`), or `[min_id, max_id]`. |

Note on `vsag_index_knn_search_float32`: for ordinary k-NN queries, `out_counts[i] <= k` and slots beyond `min(out_counts[i], k)` in row `i` are untouched. When IVF bucket routing (`ivf.disable_bucket_scan` with `ivf.scan_buckets_count`) is active, `out_counts[i]` reports total routed buckets while at most `k` entries are copied; size `k >= scan_buckets_count` or call `vsag_index_knn_search` when routing exceeds `k`.

### Filters

Data filters evaluate inside C++ without crossing the FFI boundary per candidate:

- `vsag_filter_create_id_list(ids, count, mode, &filter)` — copies `ids` and keeps (`VSAG_FILTER_ALLOW`) or excludes (`VSAG_FILTER_DENY`) listed IDs.
- `vsag_filter_create_bitmap(bitmap, num_ids, &filter)` — borrows `bitmap` and keeps ID `i` in `[0, num_ids)` when `(bitmap[i / 8] >> (i % 8)) & 1` is non-zero; `bitmap` must outlive `filter`.
- `vsag_filter_create_id_range(min_id, max_id, &filter)` — keeps IDs in the inclusive interval `[min_id, max_id]`.
- `vsag_filter_create_callback(filter_fn, user_data, &filter)` — calls `filter_fn(user_data, id)` per candidate (non-zero keeps `id`). Because searches may invoke `filter_fn` concurrently, the callback must be thread-safe, non-throwing, and must not re-enter VSAG.

Destroy every filter handle with `vsag_filter_destroy(filter)`.

## Serialization and host storage callbacks

- **File persistence:** `vsag_index_serialize_file(index, file_path)` and `vsag_index_deserialize_file(index, file_path)` write and read standard VSAG single-file streams.
- **Custom host storage:** `vsag_index_serialize_writer(index, write_fn, user_data)` streams chunks to `write_fn(user_data, offset, size, data)`, while `vsag_index_deserialize_reader(index, read_fn, size_fn, user_data)` reads from `read_fn(user_data, offset, size, dest)` and `size_fn(user_data)`. Both `read_fn` and `size_fn` are required because deserialization reads footer metadata from the end of the stream. Return `0` from `write_fn` / `read_fn` on success; non-zero aborts with `VSAG_INTERNAL_ERROR` (write) or `VSAG_READ_ERROR` (read).

## Shared IVF centroids on OSS

Allocate a buffer of `buckets_count * dim` floats. Pass its element count and both
row-count pointers to `vsag_oss_ivf_train_centroids`. The JSON options contain
`oss` (bucket, region, prefix and optional endpoint), `dim`, `buckets_count`,
`shards` (an ordered array of relative keys), `format` and a fresh output `key`.
Use `vsag_oss_ivf_load_centroids` with `oss`, `key`, `dim` and `buckets_count`
on each worker. Wrap the matrix in a float32 dataset and call `vsag_index_train`
with [precomputed IVF](../indexes/ivf.md) before adding local rows.

## Personal agent callbacks

[Personal agent memory](../scenarios/person_agent.md) uses the following C ABI. Build the header and shared library together when upgrading an older v3 library.

1. For Alibaba Cloud OSS, call `vsag_agent_create_oss(options, callback, user_data, &agent)`. A minimal configuration is `{"oss":{"bucket":"my-private-bucket","region":"cn-hangzhou"}}`. Optional `prefix` and `endpoint` belong inside `oss`. Use the credential environment variables in the [OSS guide](../scenarios/person_agent.md). The native client signs and performs all storage requests. The callback receives only `embed` and `warning`, and may be `NULL` when `embed` is false. For host-provided storage, use `vsag_agent_create` with the object callbacks in the header. Both constructors accept the same collection and journal settings. Reply bytes are copied synchronously. Callbacks may run on a worker thread and must avoid reentering the same agent.
2. Call `vsag_agent_call(agent, request, vectors, rows, dim, &json)`. A request such as `{"op":"add_batch","ids":["a","b"],"texts":["tea",null],"metadatas":["{}","{}"]}` takes a row-major FP32 buffer with two rows. Keep the buffer valid until the call returns. Only `add_batch` and `search_vector` take a vector buffer. Pass `NULL, 0, 0` for all other operations. Each metadata value and the optional search filter `where` are JSON object strings.
3. Free successful JSON results with `vsag_string_destroy`. For callback errors, read any host-provided tag with `vsag_agent_callback_tag` before calling `vsag_error_destroy`. Keep the callback and context alive until `vsag_agent_destroy(agent)` has drained the worker and returned.

## Diagnostics, feature checks, and file loading

These functions expose index introspection and diagnosis without C++ headers. Release all returned `char*` JSON strings with `vsag_string_destroy`:

| Function | Behavior |
| --- | --- |
| `vsag_index_get_stats(index, &json)` | Writes static structure and health metrics JSON (matching `Index::GetStats()`); returns `VSAG_UNSUPPORTED_INDEX_OPERATION` if unsupported. |
| `vsag_index_analyze_by_search(index, query, k, params, filter, &json)` | Searches `query` (`1 <= k <= 4294967295`, `filter` must be `NULL`) and returns recall, latency, and `_analysis` JSON. |
| `vsag_index_check_feature(index, feature_name, &supported)` | Sets `supported` to `1` or `0` for a lowercase `IndexFeature` string; unknown names return `VSAG_INVALID_ARGUMENT`. |
| `vsag_inspect_index_file(file_path, &json)` | Reads footer metadata (`index_name`, `dim`, `data_type`, `metric_type`, `has_footer`) without rebuilding the index. |
| `vsag_index_load_file(file_path, build_parameter, &index)` | Reopens a saved `hgraph` file (`build_parameter` may be `NULL` when footer metadata is complete); non-HGraph files return `VSAG_UNSUPPORTED_INDEX_OPERATION`. |

```c
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <vsag/vsag_c_api.h>

int
inspect_and_diagnose(const char* path) {
    char* meta_json = NULL;
    vsag_error_t* err = vsag_inspect_index_file(path, &meta_json);
    if (err != NULL) {
        vsag_error_destroy(err);
        return -1;
    }
    printf("footer: %s\n", meta_json);
    vsag_string_destroy(meta_json);

    vsag_index_t* index = NULL;
    err = vsag_index_load_file(path, NULL, &index);
    if (err != NULL) {
        vsag_error_destroy(err);
        return -1;
    }

    int32_t supported = 0;
    if (vsag_index_check_feature(index, "get_stats", &supported) == NULL && supported == 1) {
        char* stats_json = NULL;
        if (vsag_index_get_stats(index, &stats_json) == NULL) {
            printf("stats: %s\n", stats_json);
            vsag_string_destroy(stats_json);
        }
    }
    vsag_index_destroy(index);
    return 0;
}
```

### Feature names for `vsag_index_check_feature`

Feature tokens correspond to `vsag::IndexFeature` in `include/vsag/index_features.h` without the `SUPPORT_` prefix, in lowercase:

| Group | Feature tokens |
| --- | --- |
| Build & mutation | `need_train`, `build`, `add_after_build`, `add_from_empty`, `delete_by_id`, `reset`, `merge_index`, `clone`, `export_model`, `tune` |
| Search & filters | `knn_search`, `knn_search_with_id_filter`, `knn_search_with_ex_filter`, `knn_iterator_filter_search`, `range_search`, `range_search_with_id_filter`, `batch_search`, `continue_search_session`, `feedback` |
| Metrics | `metric_type_l2`, `metric_type_inner_product`, `metric_type_cosine` |
| Serialization | `serialize_file`, `serialize_binary_set`, `serialize_write_func`, `deserialize_file`, `deserialize_binary_set`, `deserialize_reader_set` |
| Data & distance | `cal_distance_by_id`, `batch_calc_distance_by_id`, `estimate_memory`, `get_memory_usage`, `check_id_exist`, `get_extra_info_by_id`, `get_raw_vector_by_ids`, `get_data_by_ids`, `export_ids` |
| Multi-threading | `train_with_multi_thread`, `build_with_multi_thread`, `batch_add_with_multi_thread`, `search_one_with_multi_thread`, `batch_search_with_multi_thread` |
| Concurrency | `add_concurrent`, `update_id_concurrent`, `update_vector_concurrent`, `update_extra_info_concurrent`, `search_concurrent`, `delete_concurrent`, `add_search_concurrent`, `add_delete_concurrent`, `search_delete_concurrent`, `add_search_delete_concurrent` |
| Diagnostics | `get_stats`, `analyze_index_by_search` |

## Host logging, allocator, and thread pool

- **Logging:** Call `vsag_set_log_level(level)` with `VSAG_LOG_TRACE` (`0`) through `VSAG_LOG_OFF` (`6`). Install a custom thread-safe sink with `vsag_set_logger(log_fn, user_data)` before worker threads start logging, or pass `NULL` to restore the default logger.
- **Custom engine resources:** Configure `vsag_engine_options_t` with host `malloc`/`free`/`realloc`-style allocator callbacks and a thread-pool `submit_fn(user_data, task, task_data)` callback (`0` when accepted; non-zero falls back to inline execution on the calling thread). Keep `user_data` alive until the engine and every index created from it are destroyed:

```c
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <vsag/vsag_c_api.h>

static void*
host_alloc(void* user_data, uint64_t size) {
    (void)user_data;
    return malloc((size_t)size);
}

static void
host_free(void* user_data, void* ptr) {
    (void)user_data;
    free(ptr);
}

static void*
host_realloc(void* user_data, void* ptr, uint64_t size) {
    (void)user_data;
    return realloc(ptr, (size_t)size);
}

static int32_t
host_submit(void* user_data, vsag_task_fn task, void* task_data) {
    (void)user_data;
    task(task_data);
    return 0;
}

vsag_error_t*
create_with_host_engine(const char* params, void* host_ctx, vsag_index_t** out_index) {
    vsag_engine_options_t* options = NULL;
    vsag_error_t* err = vsag_engine_options_create(&options);
    if (err != NULL) return err;

    err = vsag_engine_options_set_allocator(
        options, "host_alloc", host_alloc, host_free, host_realloc, host_ctx);
    if (err == NULL) {
        err = vsag_engine_options_set_thread_pool(options, host_submit, host_ctx);
    }

    vsag_engine_t* engine = NULL;
    if (err == NULL) {
        err = vsag_engine_create(options, &engine);
    }
    vsag_engine_options_destroy(options);
    if (err != NULL) return err;

    err = vsag_engine_create_index(engine, "hgraph", params, out_index);
    vsag_engine_destroy(engine);
    return err;
}
```

## Next steps

- [Installation](installation.md) — download the standalone Linux `x86_64` C archive or build `libvsag_c` with `VSAG_ENABLE_PYBINDS=ON`.
- [Index Overview](../indexes/) — check index-specific JSON build and search parameters.
- [Online Optimization and Diagnostics](../tuning/diagnostics.md) — inspect `_analysis` schemas for `vsag_index_get_stats` and `vsag_index_analyze_by_search`.
- [C++ API Reference](../api/), [Python (`pyvsag`)](pyvsag.md), and [Node.js / TypeScript (`vsag`)](../api/typescript.md) — compare language bindings.
