# SINDI

![SINDI: per-term inverted lists grouped by window; only the lists matching the query's non-zero terms are walked and accumulated into an n_candidate-sized heap](../figures/indexes/sindi-overview.svg)

SINDI (**S**parse **IN**verted **D**ense **I**ndex) is VSAG's index for **sparse
vectors** — the kind produced by BM25, SPLADE, and other learned-sparse encoders.
Unlike the dense indexes (HGraph, IVF), SINDI operates directly on term/value
pairs and is one of the VSAG indexes that accepts `dtype: "sparse"`.

- Source: `src/algorithm/sindi/`
- Example: [`examples/cpp/109_index_sindi.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/109_index_sindi.cpp)
- Python example: [`examples/python/109_index_sindi.py`](https://github.com/antgroup/vsag/blob/main/examples/python/109_index_sindi.py)

## How it works

1. **Window-based inverted lists.** Documents are grouped into fixed-size windows
   (`window_size`). Within each window, an inverted list per term maps a term id
   to the `(doc_id, value)` pairs that mention it.
2. **Optional pruning and quantization.** During construction, `doc_prune_ratio`
   drops low-weight terms per document. `use_quantization: true` stores SQ8 values,
   while `use_quantization: "fp16"` stores half-precision values.
3. **Scoring.** At query time, SINDI iterates the non-zero terms of the query,
   walks the corresponding inverted lists in each window, aggregates contributions
   into a max-heap of size `n_candidate`, and returns the top-k. When `use_reorder`
   is enabled, the candidates are re-scored against a forward store. The default
   forward store keeps FP32 values. `rerank_type: "fp16"` stores half-precision
   values and converts them to FP32 for scoring, while `rerank_type: "dmq8"` uses
   a compressed DMQ store to reduce rerank memory further.

Distance is returned as `1 - inner_product` so results sort ascending as in the
dense indexes.

For deployments that need both in-memory and disk-based I/O, use
[SINDI_V2](sindi_v2.md).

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
        "doc_prune_ratio": 0.0,
        "use_quantization": false,
        "use_reorder": false,
        "remap_term_ids": false
    }
})";
auto index = vsag::Factory::CreateIndex("sindi", params).value();

// Build a dataset of SparseVector.
auto base = vsag::Dataset::Make();
base->NumElements(n)
    ->SparseVectors(sparse_vectors)  // vsag::SparseVector*
    ->Ids(ids)
    ->Owner(false);
index->Build(base);

// Search.
auto query = vsag::Dataset::Make();
query->NumElements(1)->SparseVectors(&query_vec)->Owner(false);
auto result = index->KnnSearch(
    query, /*topk=*/10,
    R"({"sindi": {"n_candidate": 100}})").value();
```

## Build parameters

Build-time parameters live under `index_param`. `dtype` **must** be `"sparse"`
and `metric_type` **must** be `"ip"`. `dim` is a **top-level** field, not an
`index_param` member: for sparse data it may be omitted and then defaults to `4096`
(`MAX_DIM_SPARSE`), so size `term_id_limit` explicitly instead of relying on `dim`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `term_id_limit` | int | `1000000` | Upper bound on term id values (≥ max term id + 1, up to 50 000 000). |
| `window_size` | int | `50000` | Documents per window (range: 10 000 – 60 000). |
| `doc_prune_ratio` | float | `0.0` | Fraction of lowest-weight terms dropped per doc at build time (`[0.0, 1.0)`). |
| `term_prune_ratio` | float | `0.0` | Fraction of lowest-weight postings permanently removed per term per window during `Build`; `[0, 1)`, disabled by default. |
| `term_retain_threshold` | integer | `0` | Build-time posting cap per term, divided across windows; `0` disables the cap. |
| `use_quantization` | bool or string | `false` | `false` stores FP32 values, `true` stores SQ8 values, and `"fp16"` stores FP16 values. |
| `use_reorder` | bool | `false` | Keep a forward store and rescore candidates after coarse SINDI scoring. |
| `rerank_type` | string | `"fp32"` | Forward-store type used when `use_reorder` is enabled. `fp32` keeps exact values, `fp16` stores half-precision values while scoring in FP32, and `dmq8` stores compressed 8-bit DMQ codes. |
| `dmq_shared_codebook_threshold` | int | `1024` | With `rerank_type: "dmq8"`, terms occurring at most this many times share one codebook; more frequent terms keep independent codebooks. Set to `0` to disable sharing. |
| `remap_term_ids` | bool | `false` | Remap term IDs before indexing; useful when term IDs are sparse or have large gaps. |
| `avg_doc_term_length` | int | `100` | Hint for memory estimation only. |
| `immutable` | bool | `false` | Build or load the compact read-only runtime. `Build()` compacts completed windows as it proceeds to reduce peak memory; incremental `Add()` is rejected. |
| `deserialize_without_footer` | bool | `false` | On load, skip reading the trailing footer. Only needed for legacy snapshots written before footers existed; without the footer, posting-list sortedness and the DMQ rerank format are assumed rather than detected. |
| `deserialize_without_buffer` | bool | `false` | On load, deserialize straight from the supplied `Reader` instead of first streaming it into an in-memory buffer, trading load-time memory for more IO reads. Ignored when the index was built with `immutable: true`, which always reads from the reader. |

> **`dim` vs `term_id_limit`.** For the sparse vector `{0:0.1, 2:0.5, 177:0.8}`,
> `dim` is `3` (three non-zero entries) while `term_id_limit` must be ≥ `178`
> (largest term id + 1). Sizing `term_id_limit` to your vocabulary is the most
> common first-time mistake.

### Sparse value formats

`use_quantization` retains its legacy boolean behavior and also accepts one string value:

| Value | Stored value format | Trade-off |
| --- | --- | --- |
| `false` | FP32 | Highest value precision and largest posting payload |
| `true` | SQ8 | Smallest posting values; quantization range is learned during the initial build |
| `"fp16"` | FP16 | Half the FP32 value bytes without SQ8 range calibration |

Indexes built with `false` or `true` retain the legacy serialization representation. Older VSAG
versions cannot parse a SINDI index that uses the new `"fp16"` value format; upgrade readers
before deploying FP16 artifacts.

### Rerank value formats

`rerank_type` controls the separate forward store created by `use_reorder: true`; it is independent
of the posting-list `use_quantization` setting. `fp16` keeps query values and accumulation in FP32
but stores document values in FP16. Because term IDs remain 32-bit, the core bytes per non-zero
forward-store entry decrease from 8 to 6 before record and block overhead. FP16 conversion adds
compute work, so latency may improve for memory-bound workloads but can regress for short or
cache-resident vectors. Measure with representative data.

Both `fp16` and `dmq8` require `use_reorder: true`. Older VSAG versions cannot read the FP16 rerank
payload.

### Immutable low-memory build

Set `immutable: true` when the completed SINDI index is read-only:

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 1024,
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "use_quantization": "fp16",
        "remap_term_ids": true,
        "immutable": true
    }
}
```

During `Build()`, each completed mutable window is compacted into an immutable payload and the
temporary window is released before construction continues. In the Sparse4M FP16 measurement
reported with this feature, peak build memory fell from 27.03 GB to 6.08 GB (77.51% lower), while
build time increased from about 330 seconds to 599 seconds. Treat these figures as workload-specific
evidence, not a capacity guarantee.

The immutable runtime supports KNN and range search plus legacy `Serialize`/`Deserialize`.
It rejects incremental `Add` and `GetSparseVectorByInnerId`. Single-ID
`CalcDistanceById` and batch `CalcDistancesById` (including the legacy `CalDistanceById` alias)
are supported; see [distance-by-ID](../advanced/calc_distance_by_id.md). Mutable and immutable runtimes both support `SerializeStreaming`,
`DeserializeStreaming`, and `Index::Load`.
The serialized index must be loaded into a SINDI created with the same `immutable` setting.
New indexes record the sorted posting-list format version and skip normalization when loaded.
Indexes written without this marker remain compatible and are normalized during loading.

### Host filtering

Mutable and immutable SINDI and [SINDI_V2](sindi_v2.md) indexes can group documents by their source
host and avoid returning documents from other hosts. Attach a complete string `host` array to a
host-aware `Build()` or mutable `Add()` batch. Use an empty string for a document with no host:

```cpp
base->NumElements(n)
    ->SparseVectors(sparse_vectors)
    ->Ids(ids)
    ->StringMetadata("host", base_hosts)
    ->Owner(false);
index->Build(base);

std::string query_host = "example.com";
query->NumElements(1)
    ->SparseVectors(&query_vec)
    ->StringMetadata("host", &query_host)
    ->Owner(false);
```

Each `Build()` or mutable `Add()` batch groups internal IDs by host while preserving external
labels. Host queries scan the relevant posting windows and apply exact membership checks over the
host's one or more internal-ID ranges. Repeated mutable `Add()` calls may append disjoint ranges for
the same host. Tombstones and an additional user `Filter` are applied together with host membership.

Host strings are matched byte for byte without case folding or URL normalization. VSAG assigns
compact internal IDs and persists the string-to-ID dictionary with the index; callers never provide
those IDs. The empty string is the missing-host bucket. Once a mutable index contains host metadata,
every later `Add()` must provide a complete `host` array; host metadata cannot be introduced after
host-unaware documents. An empty-string query searches only missing-host documents, while omitting
`host` preserves full-index KNN behavior. An unknown host returns an empty result. Indexes built
without base host metadata ignore query host metadata and retain their previous behavior. The old
numeric `host_id` input is rejected. Host filtering currently applies only to KNN; range search keeps
its existing full-index behavior.

### Publish-time filtering

Mutable and immutable SINDI can filter KNN queries by a document publication timestamp, with or
without reranking. Supply one Unix timestamp in seconds per base document through int64 metadata.
`0` means that the document has no publication time:

```cpp
int64_t base_times[] = {0, 1777593600, 1777680000};
base->Int64Metadata("publish_time_stamp", base_times);

int64_t query_time = 1777593600;
query->Int64Metadata("publish_time_stamp", &query_time)->Owner(false);

int64_t time_begin = 1777593600;
int64_t time_end = 1777766399;
query->Int64Metadata("publish_time_stamp_begin", &time_begin)
    ->Int64Metadata("publish_time_stamp_end", &time_end)
    ->Owner(false);
```

SINDI normalizes every positive timestamp to a UTC epoch day with `timestamp / 86400`. A single
timestamp matches every document on the same UTC day. A range is inclusive after both endpoints
are normalized to UTC days. The two range endpoints must be supplied together, must satisfy
`begin <= end`, and cannot be combined with the single-value selector. Query values must be
positive. Base values must be non-negative; negative values are rejected. Timestamps whose epoch
day exceeds `INT32_MAX` are rejected.

Documents with base value `0` remain searchable when a query omits time selectors, including
host-only queries, but never match a time query. Every base document still needs one array entry.
An index built without `publish_time_stamp` rejects a query that supplies any time selector.

A time-aware build orders documents by publication timestamp, cuts the ordered sequence into
logical partitions of `window_size` documents, and groups by host inside each partition. Missing
times form one final partition. Search first selects partitions whose UTC-day range intersects the
query, then applies exact per-document day and optional host checks before candidates enter the
heap. Time, host, tombstone, and user `Filter` conditions use AND semantics. Failed or skipped
documents can make adjacent logical partitions share a physical window; the exact day check keeps
boundary results correct.

Mutable time-aware indexes support incremental `Add()`. The initial `Build()` or first `Add()` on
an empty index must supply one `publish_time_stamp` value per vector; every later `Add()` must
also supply it and preserve whether host metadata is present. Each batch is sorted internally by
time and appended as a contiguous ID segment. Dates may overlap across batches, so older dates
can be backfilled. Missing-time documents remain at the end of each segment, and queries route
through matching partitions in every segment. An existing index without time metadata cannot
gain it through `Add()`. Publish-time filtering applies only to KNN and is preserved by standard
and streaming serialization; a restored mutable index can continue to accept time-aware `Add()`.
Immutable and DMQ8 rerank runtimes still reject incremental writes.
Many small `Add()` batches create many segments, so time-filtered queries check more segment
directories; batch inserts when practical.
The new time metadata format is v2: current readers accept v1 snapshots, while older readers
cannot load snapshots written in v2.

Queries without a time selector scan every time and missing-time partition. Host-only queries
select that host from every partition. Exact time filtering disables term-level posting pruning in
each selected window, so time queries may scan more postings than host-only queries; wider ranges
also select more windows. A host-only query on a time-enabled index can require a full scan for
windows that cross partition or host boundaries.

## Search parameters

Search-time parameters live under the `sindi` sub-object:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_candidate` | int | `0` | Approximate candidate budget; the effective size is `N = max(n_candidate, topk)`. Omitted or zero therefore uses topk, not 500. Set a larger budget explicitly to retain more candidates for reranking at additional cost; exact recall or serial/parallel equality is not guaranteed. |
| `window_parallelism` | int | `1` | Maximum execution slots, including the caller (`1` to `16`). Omitted or `1` uses the original serial candidate heap. Greater values select the fixed-partition approximate executor, supported for immutable in-memory KNN only. Actual slots may be reduced by resource admission without changing the candidate plan. |
| `parallel_n_candidate_ratio` | number | `2` | Finite value ≥1. Total local heap capacity is `ceil(ratio × max(n_candidate, topk))`; capacity is distributed over fixed logical partitions independently of the execution slot count. Larger capacity retains more candidates at additional cost; it does not guarantee the serial candidate set or a particular recall. Validated but unapplied in serial mode. |
| `profile_cpu` | bool | `false` | Diagnostic only, for serial and parallel KNN. Measures calling-thread CPU after parameter parsing and before statistics serialization, plus background window-worker CPU. Disabled requests do not read thread CPU clocks. |
| `filter_callback_limit` | uint64 | `0` | Maximum user `Filter::CheckValid` callback invocations for one filtered search request. A value of `0` disables the limit. Internal checks such as the deleted-ID filter do not count. Reaching a positive limit stops candidate and window scanning after processing the final callback result and returns the already filtered candidates, so the result may be partial. The limit applies to KNN and range search through both the regular APIs and `SearchWithRequest`. |
| `query_prune_ratio` | float | `0.0` | Fraction of lowest-weight query terms skipped (`[0.0, 1.0)`). |
| `term_prune_ratio` | float | `0.0` | Fraction of the lowest-value postings skipped from each term list (`[0.0, 1.0)`). |
| `term_retain_threshold` | uint64 | `0` | Maximum postings for one term across all windows. A value of `0` disables this limit; positive values allow each non-empty window posting list to scan at most `max(1, floor(threshold / window_count))` postings. |

Of the inherited `IndexSearchParameter` fields, only `timeout_ms` is honoured: it bounds the
window scan and is applied as a soft timer. `parallelism`, `factor` and `enable_reorder` are
accepted but have no SINDI effect — worker control is `window_parallelism` and `enable_reorder`
is taken from the build-time `use_reorder`. The root-level `threshold` key (sibling of `sindi`)
is also honoured: a finite numeric value discards KNN candidates whose distance exceeds it.
`worker_n_candidate`, `filter_callback_limit_weight` and `window_scheduler` are rejected.

The partition count is capped by `floor(total_capacity / topk)`, so each local heap can retain at least TopK candidates without exceeding the total budget. A small candidate budget can therefore reduce useful execution slots.

For example, omitting `n_candidate` uses N=topk. With the default ratio 2, even P4/P8/P16 is limited to at most two partitions and two active slots (fewer if windows or resources are limited). With topk=100, n_candidate=500 and ratio=2, the capacity is 1000 and at most ten partitions are available, allowing P4/P8 when resources permit. P is an upper bound; requesting more slots does not automatically increase the candidate budget. To make more partitions available, explicitly increase N or the ratio and evaluate the result quality and additional work. These partition counts differ from the earlier benchmark build; historical P4/P8 performance figures are not a benchmark of the current revision.


Parallel KNN through either entry point retains the original invocation start, including time waiting for the structural index lock. Delegation from `SearchWithRequest` does not reset the timeout. Parallel candidate-insertion loops poll the shared stop condition, including when remaining scores cannot trigger another filter callback; the final permitted callback result is processed before stopping. Uncancellable insertion keeps the original specialized loops.

### Parallel candidate quality and tuning

Parallel search changes candidate selection as well as execution. A serial query uses one global candidate heap; parallel queries distribute `ceil(parallel_n_candidate_ratio * N)` capacity over fixed partitions, then merge to N candidates before the same reranking stage. A concentrated group of good candidates can exceed one partition quota. Approximate-distance ties can also select different documents whose reranked distances differ. Setting `query_prune_ratio=0` removes query-term pruning but does not remove partition quotas, build-time pruning or quantization; it is not a guarantee of identical serial and parallel results.

Tune one dimension at a time while keeping the query, filter, output top-k and deadlines fixed:

- `window_parallelism` changes execution slots; it does not enlarge the candidate plan.
- `parallel_n_candidate_ratio` enlarges local heaps and can alleviate partition quota loss. It does not enlarge the final N-candidate cutoff, so increasing it may not resolve approximate-score ties there.
- `n_candidate` enlarges both the local budget and the final pool reaching reranking. It can improve the returned scores while increasing work and latency, and may change serial results too.
- Lower `query_prune_ratio` retains more query terms at extra cost. It changes the quality baseline, so compare serial and parallel with the same pruning setting and N.

For accuracy comparisons, distinguish identical results, equal-score document substitutions, and changes in ranked scores. Verify a representative workload before changing defaults; higher returned scores are not by themselves a measurement of ground-truth recall or business relevance. A tuning example can establish a mitigation for that example without establishing a universal setting.

The parallel executor keeps reranking serial, including DMQ8. It uses up to `min(16, selected_windows, max(n_candidate, topk))` stable contiguous candidate partitions; tasks exchange ownership at four-window chunk boundaries. Candidate heaps belong to partitions rather than operating-system threads. Range, reasoning and mutable/disk datacells are rejected in parallel mode.

Filtered parallel calls require a `Filter` that also implements the optional `ConcurrentFilterProvider` capability from `vsag/concurrent_filter.h`. Its nonblocking lease supplies independent evaluators in label space, each exclusive to one logical slot. Unsupported providers fail explicitly. One invocation shares the callback budget across all partitions. A deadline stops new work and returns an error after workers drain; callback-budget exhaustion may return already validated candidates.

An explicitly shared query resource bounds additional workers using CPU affinity, readable cgroup CPU quota and active callers in that resource group. `SearchResourceOptions::max_background_workers` can lower the worker budget. `VSAG_SINDI_MAX_CANDIDATES` sets the per-invocation heap-capacity limit (default 1,048,576), read when a plan is created. Scratch is isolated from caller-owned arenas. These controls cover this executor, not all service CPU or memory usage. Validate quality and P95/P99 under the intended concurrency before selecting production parameters.

CPU admission resolves the process membership and cgroup mounts, and takes the minimum readable quota across its visible ancestors (v1 or v2). Pool limits are a startup snapshot, not a service-wide CPU limiter or dynamic resize policy.

Parallel result statistics include `sindi_requested_slots`, `sindi_granted_slots`, `sindi_filter_slots` (the initial filter-lease capacity), `sindi_cpu_slots`, `sindi_worker_limit`, `sindi_partitions`, `sindi_candidate_capacity`, `sindi_n_candidate`, `sindi_windows_processed`, `sindi_execution_complete` and `sindi_stop_reason`. The existing `complete` field describes distance-counter coverage and is false when approximate work is untracked; it does not mean that the window plan failed to finish. Deadline and worker failures still fail the search after all workers drain. Deadline polling is cooperative at window boundaries and every 32 filter callbacks; the callback permit limit is checked on every callback.

A successful parallel result reports `sindi_stop_reason=none` or `callback_limit`. Deadline and worker errors return no result Dataset; their internal stop state is not a promise of returned failure statistics. In contrast, the original serial timeout path can return partial results with `is_timeout=true`. Parallel deadline failures use `ErrorType::INTERNAL_ERROR` with a deadline message, after joining workers. `VSAG_SINDI_MAX_CANDIDATES` must contain unsigned decimal digits and fit a positive uint32.

With `profile_cpu:true`, `sindi_cpu_time_enabled` and `sindi_cpu_time_complete` describe availability; `sindi_search_cpu_us` sums caller and background-worker CPU and `sindi_worker_cpu_us` reports the background part. CPU values are omitted if unavailable. They exclude caller-side SQL/filter preparation, statistics serialization and the final threshold-result wrapper, and are not whole SQL request CPU costs. Keep the same profiling setting in a serial/parallel comparison and measure service CPU separately.

After combining the ratio and threshold limits, SINDI scans at least one posting from every
non-empty term list.

Within each window, postings for a term are sorted by their stored value in descending
order, then by internal document id in ascending order. If both term-prune limits are
enabled, the scanned prefix is the smaller of
`floor(list_size · (1 - ratio))` and `floor(threshold / window_count)`.
SINDI chooses the heap-insertion strategy automatically from the build-time
`doc_prune_ratio` and search-time `query_prune_ratio`. With the current `0.1`
threshold, SINDI uses the distance-array insertion path when both ratios are
`<= 0.1`; if either ratio is greater than `0.1`, it uses term-list heap
insertion. The legacy
`use_term_lists_heap_insert` search parameter is ignored; configure pruning
ratios instead.

```cpp
auto result = index->KnnSearch(
    query, topk,
    R"({"sindi": {"n_candidate": 200, "filter_callback_limit": 10000, "query_prune_ratio": 0.1}})").value();
```

## When to use SINDI

- Sparse retrieval with BM25, SPLADE, uniCOIL, or similar learned-sparse encoders.
- Hybrid dense+sparse pipelines where SINDI handles the sparse leg in parallel with
  HGraph / IVF for dense embeddings.
- Memory-constrained deployments of sparse corpora (`use_quantization: true` selects SQ8,
  while `"fp16"` halves FP32 posting value bytes; `use_reorder: true` trades
  forward-store memory for recall, `rerank_type: "fp16"` reduces forward-store
  value bytes with modest precision loss, and `rerank_type: "dmq8"` compresses
  that store further).
- Read-only snapshots that need lower peak build memory (`immutable: true`), accepting slower
  construction and no incremental writes.

SINDI does **not** accept dense vectors and supports only inner-product similarity.
Range search and id-based filtering are supported; see the example for usage.
When `rerank_type` is `dmq8`, codebooks are fixed by the initial build, so incremental
`Add` after the model is established and `UpdateVector` are not supported.

## Practical guidance

- For Chinese corpora, we recommend encoding sparse vectors with BGE-M3. For
    English corpora, SPLADE is the more common default.
- BGE-M3 can emit both sparse and dense vectors. Today SINDI handles the sparse
    leg, and VSAG plans to support fused sparse+dense scoring in a future release.
- Sparse vectors are not a complete replacement for BM25 full-text retrieval. In
    practice, three-way recall with BM25 + sparse + dense usually outperforms any
    two-way combination.
- At the index level, SINDI can also serve BM25-style scoring: use inverse
    document frequency as the query-side term weight, and use term-frequency-based
    weights as the document-side term value.
- SINDI does not store [extra info](../advanced/extra_info.md): creating it with
    `extra_info_size > 0` fails with `INVALID_ARGUMENT`. Use SINDI_V2 when each
    sparse vector needs an extra-info payload.

## Common configurations

1. Flat brute-force sparse index. Keep all non-zero terms in the inverted index
     (`doc_prune_ratio: 0.0`), disable the flat reranker (`use_reorder: false`),
     and disable quantization (`use_quantization: false`). This is the simplest
     high-recall baseline.
2. Pruned high-accuracy index. Prune most low-weight terms during build
     (`doc_prune_ratio: 0.4`), keep the flat copy for reranking
     (`use_reorder: true`), and enable quantization to shrink inverted-list memory
     (`use_quantization: true`). This is a common balance between memory and
     recall.
3. Pruned high-accuracy index with compressed reranking. Use the same pruning and
     inverted-list quantization as above, but set `rerank_type: "fp16"` together
     with `use_reorder: true` for a precision-oriented reduction in forward-store
     memory, or select `dmq8` for stronger compression.
4. Very large sparse vocabularies. When term IDs are sparse within the `uint32`
     range, such as hash-based tokenizers, external vocabulary IDs, or vocabularies
     with large gaps, enable `remap_term_ids: true`. This avoids managing many
     empty posting lists and helps stay below the `term_id_limit` ceiling.
5. Read-only low-memory build. Add `immutable: true`, normally together with
     `use_quantization: "fp16"` and `remap_term_ids: true`, when peak build memory matters more
     than build speed and the finished index will not receive incremental writes.

## Mark remove

SINDI supports `RemoveMode::MARK_REMOVE`. Calling `Remove(ids)` (the default mode)
tombstones the given ids so they no longer appear in search results;
`GetNumElements()` drops accordingly and `GetNumberRemoved()` reports the running
total. Removing an id that is absent or already removed is a no-op.
`RemoveMode::FORCE_REMOVE` is not supported and returns an error.

Mark-removed documents still occupy memory until the index is rebuilt; the space
is not physically reclaimed.

## See also

- [Creating an Index](../guide/create_index.md)
- [Index Parameters](../resources/index_parameters.md)
- [k-Nearest Neighbor Search](../guide/knn_search.md)

### Build-time term pruning

The index creation parameters also accept `term_prune_ratio` (float in `[0, 1)`, default `0`) and `term_retain_threshold` (non-negative integer, default `0`). Both default to disabled. During `Build`, each term's postings in each window are sorted by stored weight and permanently trimmed to the smaller of `floor(posting_count * (1 - term_prune_ratio))` and `floor(term_retain_threshold / window_count)`; a zero threshold imposes no cap, and non-empty lists retain at least one posting. Mutable and immutable builds support FP32, FP16 and SQ8. Rerank vectors and document labels are preserved. Search-time pruning operates on the retained postings; it cannot restore removed postings. Subsequent `Add` calls do not apply build-time pruning.

For example, set `"term_prune_ratio": 0.2, "term_retain_threshold": 0` inside the index's build parameters to remove the lowest-weight 20% of each posting list per window.

### Search resource preparation

Construct `vsag::SearchResource` from a common `vsag::Resource` during runtime initialization and pass it to `vsag::Engine` before creating indices. This index-independent resource owns a query execution group separate from the common pool. Construction confirms every worker has started before returning; failures throw and the caller can retry construction. `SearchResourceOptions::max_background_workers` is optional (visible CPU budget minus the caller, capped at 512); zero creates a ready group without background workers. SINDI itself still limits a request to 16 slots.

Keep the resource alive while Engine borrows it. Indices retain the query group; its final owner releases the pool. Separate SearchResource objects create independent groups. To share admission and query workers with different common resources, construct `SearchResource(other_common, existing_search_resource)`. Ordinary Resource users acquire no query workers. The integration layer decides process-wide ownership; VSAG has no hidden global query pool.

Queries never create the pool. Until preparation succeeds, a KNN request with P>1
uses effective P1 and follows the original serial search path: one global candidate
heap, the original filter callback budget and serial timeout handling. The parallel
candidate ratio is not applied and no partition candidate plan is created. A
concurrent filter provider leases one evaluator for that serial call.
Diagnostics report serial strategy, requested slots, granted=1 and
`sindi_resources_ready=false`. Serial fallback results should be compared with
explicit P1, not assumed identical to the prepared parallel candidate plan.
Serial requests need no preparation. VSAG does not read VecBase online policy JSON.


Each independent SearchResource synchronously creates its own worker group during construction. Hosts with several index groups should set `max_background_workers` explicitly and reuse a shared SearchResource where appropriate; VSAG does not enforce a process-wide thread budget across independent groups.


### Isolated blocking reads

Hosts can construct `SearchResource(common, cpu_options, execution_options)` to separate eligible parallel file-read helpers from CPU workers. `SearchIOResourceOptions::workers` defaults to `min(32, max(4, 2 * visible_cpu_slots))`, using affinity and cgroup quota. Explicit values are 0–512; zero reads on the caller without borrowing CPU helpers. This does not parallelize distance computation after reading, or change memory and single-batch paths.

The original two-argument constructor retains shared CPU/read execution. Independent resources own independent pools; use the sharing constructor across index groups. Pools start during construction and require matching headers and runtime libraries. Increasing read workers does not increase per-request requested parallelism.

With SINDI v2 `profile_search`, `sindi_v2_rerank_io_workers` reports the background pool size, `io_denied_helpers` reports unavailable helper permits, `io_queue_sum_us/max_us` measures submission-to-worker entry, and `rerank_read_max_us` measures the longest read callback. These names have the `sindi_v2_rerank_` prefix. Existing `rerank_read_wait_us` measures caller future joins. Read slots include the caller; IO workers do not. Resource-wide busy/running snapshots and denied/failure totals are diagnostic snapshots, not additive per-query counters or coherent multi-field samples.


`SearchExecutionOptions` selects `SearchHelperPolicy::ONCE` (default) or `ELASTIC` for the shared sparse helper executor. ELASTIC returns task permits promptly, refills active work and yields under competition; it does not guarantee requested width or govern all service CPU. Its optional `io` field accepts `SearchIOResourceOptions`: omitted shares CPU/read helpers; `io.emplace()` enables automatic isolated IO workers. The two settings are independent and immutable after resource publication. Existing two-argument construction remains ONCE/shared.
