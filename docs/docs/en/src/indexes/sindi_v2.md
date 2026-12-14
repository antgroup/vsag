# SINDI_V2

SINDI_V2 is VSAG's term-first sparse-vector index. It uses the same windowed
inverted-list scoring model and `1 - inner_product` distance as
[SINDI](sindi.md), but persists postings by term so a search can read only the
lists needed by the query.

- Factory entry: `sindi_v2`
- Source: `src/algorithm/sindi_v2/`
- Required `dtype`: `sparse`
- Required `metric_type`: `ip`

## Storage layout

Each term payload stores only non-empty windows:

```text
non_empty_window_count
ordered {window_id, posting_count}[]
local_doc_ids[]
alignment padding
encoded_values[]
```

At query time, SINDI_V2 expands the sparse metadata into `window_count + 1`
window offsets. A query loads postings only for its retained terms through
`reader_io`, `mmap_io`, `buffer_io`, `async_io`, or an in-memory backend.

This differs from SINDI's window-first serialization. The two factory entries
therefore require different persisted formats and must not be used
interchangeably when loading an index.

## Quick start

```cpp
#include <vsag/vsag.h>

std::string params = R"({
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 1024,
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": true,
        "use_reorder": true,
        "remap_term_ids": true,
        "term_io": {
            "type": "buffer_io",
            "file_path": "/tmp/sindi_v2.terms"
        },
        "rerank_io": {
            "type": "block_memory_io"
        }
    }
})";
auto index = vsag::Factory::CreateIndex("sindi_v2", params).value();
index->Build(base);

auto result = index->KnnSearch(
    query, 10,
    R"({"sindi_v2": {
        "n_candidate": 100,
        "filter_callback_limit": 10000,
        "query_prune_ratio": 0.1,
        "term_prune_ratio": 0.2,
        "term_retain_threshold": 10000
    }})").value();
```

## Build parameters

Build parameters live under `index_param`. `dim` is a **top-level** field, not an
`index_param` member: for sparse data it may be omitted and then defaults to `4096`
(`MAX_DIM_SPARSE`).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `term_id_limit` | int | `1000000` | Upper bound on term IDs; maximum 50 000 000. |
| `window_size` | int | `50000` | Documents per window, from 10 000 to 60 000. |
| `doc_prune_ratio` | float | `0.0` | Fraction of lowest-weight document terms removed during build (`[0.0, 1.0)`). |
| `term_prune_ratio` | float | `0.0` | Fraction of lowest-weight postings permanently removed per term per window during `Build`; `[0, 1)`, disabled by default. |
| `term_retain_threshold` | integer | `0` | Build-time posting cap per term, divided across windows; `0` disables the cap. |
| `use_quantization` | bool or string | `false` | `false` stores FP32, `true` stores SQ8, and `"fp16"` stores FP16 values. |
| `use_reorder` | bool | `false` | Store high-precision vectors and rerank coarse candidates. |
| `rerank_type` | string | `"fp32"` | Rerank storage type: `fp32`, `fp16`, or `dmq8`. FP16 stores document values in half precision and scores in FP32. |
| `dmq_shared_codebook_threshold` | int | `1024` | Low-frequency term threshold for the shared DMQ codebook. |
| `remap_term_ids` | bool | `false` | Compact sparse or widely separated external term IDs. |
| `avg_doc_term_length` | int | `100` | Memory-estimation hint only. |
| `immutable` | bool | `false` | Select the compact read-only in-memory term DataCell. |
| `posting_cache_capacity_bytes` | uint64 | `0` | LRU budget in bytes for parsed term postings on disk read backends. `0` disables caching; memory and mmap backends do not populate this cache. |
| `term_io` | object | `{"type": "reader_io"}` | Backend used for term-first postings after load. |
| `rerank_io` | object | `{"type": "block_memory_io"}` | Backend used for rerank vectors. |
| `rerank_layout` | uint32 | `0` | Number of leading terms in the top-terms-signature layout; `0` disables it. |

File-backed `term_io` supports `mmap_io`, `buffer_io`, and `async_io`, and
requires `file_path`. If a file-backed `rerank_io` omits `file_path`, VSAG
derives it as `<term_io.file_path>.rerank`.

With `async_io`, acknowledged writes are not yet on stable storage: the
backend defers the flush to the first read that goes back through the same
index object (or to an explicit commit boundary that VSAG runs before index
mutation results are published). Delayed writeback errors are raised at that
boundary, not on the writing call. A process that exits without any later
read does not flush its last writes through this policy, so the on-disk
state is final only after that boundary - rely on a search, a
serialize/deserialize round-trip, or the mutation boundaries rather than
process exit for durability.

`rerank_type: "fp16"` requires `use_reorder: true` and supports the same rerank I/O and layout
options as `fp32`. `rerank_layout > 0` requires `use_reorder: true`. `rerank_type: "dmq8"`
requires `rerank_layout: 0` and the default `block_memory_io` rerank backend.

Of the inherited `IndexSearchParameter` fields only `timeout_ms` is honoured, applied as a soft
timer over posting scans; `parallelism`, `factor` and `enable_reorder` are accepted but have no
SINDI_V2 effect (`enable_reorder` comes from the build-time `use_reorder`). The root-level
`threshold` key (sibling of `sindi_v2`) is also honoured: a finite numeric value discards KNN
candidates whose distance exceeds it.

### Host filtering

SINDI_V2 supports the same string `host` build and KNN-query metadata contract as
[SINDI](sindi.md#host-filtering). Both mutable and immutable indexes are supported. It uses the
shared host grouping and routing component while retaining its own term-first posting storage.
Host membership is enforced during posting-window search, including multiple ranges created by
mutable `Add()`. The empty-string missing-host value, persisted internal dictionary, mutable `Add()`
metadata rules, streaming serialization, and the KNN-only scope are the same as SINDI.

### Publish-time filtering

SINDI_V2 supports the same [SINDI Unix-second input, UTC-day matching, and inclusive time-range
contract](sindi.md#publish-time-filtering). The two indexes share one metadata filtering component
for time-only, host-only, and combined time-and-host KNN routing. SINDI_V2 retains its term-first
posting layout. Publish-time filtering supports mutable and immutable indexes with either
`use_reorder` setting and is preserved by standard and streaming serialization; range search
remains unfiltered. Mutable time-aware SINDI_V2 follows SINDI's incremental `Add()` rules:
every batch supplies timestamps, preserves host metadata mode, and may backfill older dates.
Base timestamp `0` uses the
same missing-time semantics: unfiltered and host-only queries include those documents, while time
queries exclude them. Exact day filtering disables term-level posting pruning in each selected
window, so time queries may scan more postings than host-only queries. Host-only queries on
time-enabled indexes share the boundary-window behavior documented for SINDI.

## Search parameters

Search parameters live under `{"sindi_v2": {...}}`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_candidate` | int | `0` | Coarse candidate count; `0` uses the index default derived from `topk`. |
| `window_parallelism` | integer | `1` | Requested execution slots including the caller, `[1,16]`; eligible immutable in-memory KNN partitions compute, filter and collect candidates independently. |
| `parallel_n_candidate_ratio` | number | `2` | Total local capacity multiplier R (finite, >=1); merged rerank candidates remain bounded by N. |
| `parallel_rerank_reads` | bool | `false` | Parallelize multiple AsyncIO/libaio rerank read batches within the existing slot limit. |
| `profile_search` | bool | `false` | Collect partition phases, cumulative work and logical rerank reads. |
| `diagnose_search` | bool | `false` | Collect bounded candidate and result digests for controlled quality comparisons. Hashes are diagnostic evidence, not proof of equality. |
| `profile_cpu` | bool | `false` | Sample caller and background-worker CPU time; unavailable clocks are explicitly marked. |
| `filter_callback_limit` | uint64 | `0` | Maximum user `Filter::CheckValid` callback invocations for one filtered search. `0` disables the limit. Reaching a positive limit stops candidate and window scanning after processing the final callback result and returns the candidates accepted so far, so the result may be partial. The limit applies to the regular KNN and range-search APIs. |
| `query_prune_ratio` | float | `0.0` | Fraction of the lowest-weight query terms skipped (`[0.0, 1.0)`). |
| `term_prune_ratio` | float | `0.0` | Fraction of the lowest stored values skipped in each term list (`[0.0, 1.0)`). |
| `term_retain_threshold` | uint64 | `0` | Maximum postings for one term across all windows. `0` disables the limit; positive values allow each non-empty window posting list to scan at most `max(1, floor(threshold / window_count))` postings. |

After combining the ratio and threshold limits, SINDI V2 scans at least one posting from every
non-empty term list.

SINDI V2 chooses the heap-insertion strategy automatically from the build-time
`doc_prune_ratio` and search-time `query_prune_ratio`. With the current `0.1`
threshold, it uses distance-array insertion when both ratios are `<= 0.1`; if
either ratio is greater than `0.1`, it uses term-list heap insertion.

### Partitioned parallel KNN

Inject a shared `SearchResource` through `Engine` before index creation/loading. Request
`{"sindi_v2":{"window_parallelism":4,"parallel_n_candidate_ratio":2}}`.
P1, missing resources, mutable/file postings, range and reasoning retain serial execution.
An eligible search with only one granted slot retains its partition plan and deadline.

The original `SearchResource` constructor keeps one-time helper admission and shared CPU/read
helpers. To request fair helper refill and a separate pool for blocking reads, use the optional
execution settings when creating the shared resource:

```cpp
vsag::SearchExecutionOptions execution;
execution.helper_policy = vsag::SearchHelperPolicy::ELASTIC;
execution.io = vsag::SearchIOResourceOptions{};
vsag::SearchResource search_resource(common_resources, {}, execution);
```

CPU helpers default to the visible CPU budget minus the caller. Isolated IO helpers default to
`min(32, max(4, 2 * visible CPU slots))`; explicit IO worker counts above 512 are rejected, and
zero keeps reads on the caller without borrowing CPU helpers. Omitting `execution.io` retains
shared CPU/read helpers. Keep the resource alive while the Engine borrows it.
ELASTIC refills runnable work when resources return; it does not reserve or guarantee the requested
width. CPU and IO admission are independent, so retrieval and read concurrency may differ.

Each partition has a local candidate heap. Persistent slots compute distances, evaluate independent
Filters and update those heaps; the caller merges at most N candidates before reranking.
With `parallel_rerank_reads=true`, AsyncIO/libaio reranking can distribute multiple batches of
globally merged read ranges using the
same execution-slot limit and shared admission. A single libaio batch remains intact. Range planning,
distance evaluation and final heap insertion order are preserved; range reads drain before computation
or error propagation. Memory, mmap and other rerank backends retain their original execution path.
Read admission is separate from partition admission, so the granted slot counts can differ.
Parallel reads hold shared worker slots and can increase in-flight IO buffer memory.
A non-null parallel Filter must implement `ConcurrentFilterProvider`; a serial fallback leases one
evaluator. Ordinary filters are not made parallel by a global lock.

Parallel rerank reads default off and only affect eligible partition searches. P1 and serial
fallbacks retain their original execution. Enable `parallel_rerank_reads=true` to compare parallel
reading with the existing P4 path; it does not alter P/R/N or partition quotas.

Let C=ceil(R*N), W be routed windows, K_plan=K (N for a distance threshold).
The plan has G=min(16,W,floor(C/K_plan)); quotas sum to C. The partition count is
independent of the requested and granted execution slots. Slot admission does not change G
or quotas. Local truncation and pruning may change results, including ties; serial approximate
output is a comparator, not ground truth. P1 does not apply R or partitions.

Parallel deadlines cover lock wait, preparation, partition work, merge, rerank and publication.
Cancellation is cooperative. Submitted tasks drain before errors escape. Callback permits are
shared across partitions for one invocation; reaching the limit can return partial candidates.
Parallel deadline failures return `ErrorType::INTERNAL_ERROR` after draining, with no result
Dataset. The serial timeout path can still return partial results and set `is_timeout=true` in
the search statistics; enabling window parallelism changes this timeout result contract.

Per-slot distance scratch is initialized once. Sparse immutable windows then clear only the scanned
posting IDs, including signed residuals; dense windows retain contiguous full clearing. Windows
with no matching postings require no extra scratch writes.

`profile_search` reports partition wall time, cumulative compute/consume/clear/filter time,
join wait, merge and rerank read/compute. Cumulative times overlap wall time and must not be added.
`profile_cpu` reports caller and background-worker CPU. `diagnose_search` hashes bounded candidates
and results, never full window scratch arrays. All diagnostics default off. `execution_complete`
tracks scan termination; the original `complete` only describes distance-count coverage.

Rerank read diagnostics distinguish caller wall time (`sindi_v2_rerank_read_us`) from overlapping
read-task time (`sindi_v2_rerank_read_sum_us`), plus read slots, planned tasks, admission and join wait.
With `profile_search` enabled, a non-empty direct fallback in `ReadSparseRanges` (for example, at most
100 ranges, zero IO workers or unavailable libaio) schedules no executor work but records one logical
read task (`sindi_v2_rerank_read_tasks=1`) and includes the synchronous read duration in
`sindi_v2_rerank_read_sum_us`. The task count therefore does not imply background-task submission.
Empty reads add no task or read duration; read wall time, ranges and bytes describe the actual reads.

## Choosing between SINDI and SINDI_V2

Use SINDI when the full sparse index remains in memory and window-first
serialization is appropriate. Use SINDI_V2 when persisted postings should be
organized by term or when searches should fetch only the query's term lists
from external storage.

### Build-time term pruning

The index creation parameters also accept `term_prune_ratio` (float in `[0, 1)`, default `0`) and `term_retain_threshold` (non-negative integer, default `0`). Both default to disabled. During `Build`, each term's postings in each window are sorted by stored weight and permanently trimmed to the smaller of `floor(posting_count * (1 - term_prune_ratio))` and `floor(term_retain_threshold / window_count)`; a zero threshold imposes no cap, and non-empty lists retain at least one posting. Mutable and immutable builds support FP32, FP16 and SQ8. Rerank vectors and document labels are preserved. Search-time pruning operates on the retained postings; it cannot restore removed postings. Subsequent `Add` calls do not apply build-time pruning.

For example, set `"term_prune_ratio": 0.2, "term_retain_threshold": 0` inside the index's build parameters to remove the lowest-weight 20% of each posting list per window.

The posting cache is runtime-only and is cleared on reload or IO rebinding. Its budget covers resident parsed buffers and estimated entry overhead. Query-held buffers can outlive eviction, so process memory can temporarily exceed this budget. It does not cache rerank vectors.
