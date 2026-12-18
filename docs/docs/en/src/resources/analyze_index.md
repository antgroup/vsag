# Index Analysis (`AnalyzeIndexBySearch` & `pyvsag-analyze-index`)

VSAG ships an introspection capability for inspecting an index that has already been built or
loaded, so you can diagnose recall regressions, quantization quality, graph health and search
performance **without** rebuilding the index. It is exposed through:

- the pip-installed command line tool `pyvsag analyze` (also the legacy `pyvsag-analyze-index`;
  **recommended** for HGraph indexes; see *Command line (pip)* below);
- the Python API `Index.get_stats()` / `Index.analyze()` and the report builder `pyvsag.analyze`
  (see *Diagnosis Report* below);
- the C++ API `Index::AnalyzeIndexBySearch` (declared in `include/vsag/index.h`);
- the C++ command line tool `analyze_index` under `tools/analyze_index/`, which is **deprecated**
  in favour of `pyvsag-analyze-index` for HGraph indexes and will be removed in a future release;
  until then it remains available for other index types. Its section is kept only to document the
  old flags and how they map to the pip CLI.

## Command line (pip)

The `pyvsag` wheel installs the `pyvsag` command; `pyvsag analyze` (also `python -m pyvsag
analyze`) loads a serialized index file, collects the static analysis (`Index.get_stats()`),
optionally analyzes a query dataset (`Index.analyze()`), applies the diagnosis rules of
`pyvsag.analyze`, and renders a self-contained report. It is the quickest way to turn an index
file into a reviewable diagnosis. The historical `pyvsag-analyze-index` command (also `python -m
pyvsag.analyze`) still works with its original defaults — see *Legacy command* below.

The command supports **HGraph indexes only**. An index of any other type is rejected before it is
loaded: the command prints `pyvsag analyze: only HGraph indexes are supported; ...` on
stderr and exits with status `1`. The index is always loaded into memory, so an HGraph index that
stores raw vectors in file-backed storage (`store_raw_vector` with a `raw_vector_io_type` such as
`buffer_io` or `mmap_io`) next to FP32 base or reorder codes cannot be analyzed: in memory those raw
vectors share the FP32 codes, which does not match the file, so loading fails with an error instead.

```bash
pip install pyvsag
# If the command is not found right after installing into an active zsh session, run `rehash`.

# Static analysis: structure and health of a built index, JSON on piped stdout.
pyvsag analyze index.bin > report.json

# Query analysis: recall, distance quality and latency.
pyvsag analyze hgraph.index -q queries.fvecs -b base.bin \
    --ef 300 -k 50 -f text

# Reuse or generate ground truth and keep the report in a file (format from the extension).
pyvsag analyze index.bin -q queries.bin -g gt.bin -k 10 -o report.md
pyvsag analyze index.bin -q queries.bin -k 10 --save-gt gt.bin > /dev/null

# Missed-recall attribution (HGraph only) is on by default with a query; tune its caps.
pyvsag analyze index.bin -q query.bin -g gt.bin --missed_recall_max_details 10 -o report.md
```

### Options

Every underscore spelling also accepts the dash spelling (`--index_path` and `--index-path` are
the same option).

| Option | Alias | Description |
| --- | --- | --- |
| `INDEX` | | Positional path of the serialized HGraph index file. Give it either as `INDEX` or as `--index_path`, not both. |
| `--index_path` | `--index-path`, `-i` | Path of the serialized HGraph index file. |
| `--build_parameter` | `--build-parameter`, `-bp` | Build parameter JSON. Only needed for files whose footer does not record enough metadata to reopen them. File-backed storage it names is ignored; the index is loaded in memory. |
| `--query_path` | `--query-path`, `--query`, `-qp`, `-q`* | Query dataset path. Without it only the static analysis runs. *`-q` is the query path in `pyvsag analyze`; in the legacy command `-q` is `--quiet`. |
| `--query_data_type` | `--query-data-type` | `auto` (default), `dense`, `npy`, `fvecs`, `bvecs` or `ivecs`. `auto` detects the layout and `dense` is the VSAG `(uint32 rows, uint32 dim, values...)` layout. `bvecs`/`ivecs` integers are converted to the index dtype when every value fits exactly (magnitude up to 2^24 for `float32`, 2^11 for `float16`, 2^8 for `bfloat16`, and [-128, 127] for `int8`). |
| `--base_path` | `--base-path`, `--base`, `-b` | Base dataset of the query analysis: the exact reference vectors used to compute ground truth. It requires `--query_path`; without it the option is ignored with a warning on stderr. |
| `--groundtruth_path` | `--groundtruth-path`, `--groundtruth`, `--gt`, `-g` | Existing ground truth file (`uint32 rows, uint32 k, int32 ids, float32 distances`). For HGraph it is checked before the analysis, with or without `--max_queries`: a missing or truncated file, too few rows, or fewer than `--topk` columns exits with status `1`. |
| `--save_groundtruth_path` | `--save-groundtruth-path`, `--save-gt` | Writes the ground truth the analyzer generated to this path. The file is replaced only by a complete ground truth; if the analyzer does not write one, an existing file is left unchanged, the report still goes to stdout, and the command exits with status `1`. An existing destination must be a regular file; a symbolic link is replaced itself, never written through. Its directory is opened during argument validation, so renaming or replacing that directory with a link while the index loads cannot redirect the write; the ground truth is then not saved and the command exits with status `1`. Cannot be combined with `--groundtruth_path`. |
| `--search_parameter` | `--search-parameter`, `-sp` | Search parameter JSON, for example `{"hgraph": {"ef_search": 128}}`; requires `--query_path`. Omitted means the binding's default for the index type. Its `analyze` object must not set `base_path`, `groundtruth_path` or `save_groundtruth_path`; use the dedicated options, which validate those files. |
| `--ef` | | Shorthand for `--search_parameter '{"hgraph": {"ef_search": N}}'` (N >= 1). Requires `--query_path` and cannot be combined with `--search_parameter`. |
| `--topk` | `--top-k`, `-k` | Neighbors kept per query (default `10` in `pyvsag analyze`, `100` in the legacy command, the same as the C++ tool). |
| `--max_queries` | `--max-queries` | Analyzes only the first N queries. |
| `--missed_recall` | `--missed-recall`, `-m` | Attributes the reference neighbors the search missed and adds a **Missed recall** section to the report. On by default in `pyvsag analyze` when `--query_path` is given; opt-in in the legacy command. Requires `--query_path`; see *Missed-recall attribution* below. |
| `--no-missed` | | Turns missed-recall attribution off in `pyvsag analyze`. |
| `--missed_recall_max_queries` | `--missed-recall-max-queries` | Attributes at most N of the analyzed queries (positive integer, default `100`). Requires missed-recall attribution. |
| `--missed_recall_max_details` | `--missed-recall-max-details` | Keeps at most M sample misses in the report (non-negative integer, default `20`). Requires missed-recall attribution. |
| `--format` | `-f` | `text`, `json`, `markdown` or `html`. In `pyvsag analyze` the default is inferred from the `--output` extension (`.json`, `.md`/`.markdown`, `.html`/`.htm`, `.txt`; anything else is `json`), or `text` when stdout is a terminal and `json` otherwise. The legacy command defaults to `json`. |
| `--lang` | | Language of the report labels and finding texts: `en` or `zh` (default: the `VSAG_REPORT_LANG` environment variable when set, else `en`). An explicit `--lang` overrides the environment variable without an error; an unsupported `VSAG_REPORT_LANG` value is an argument error (exit status `2`) when `--lang` is not given. Finding codes, metric names, statistics keys, cause names, parameter names and severity tokens stay in English in every language. |
| `--output` | `-o` | Writes the rendered report to this file instead of stdout. It must not name the same file (including through a symbolic or hard link) as `--save_groundtruth_path` or any input file; the same holds for `--save_groundtruth_path`. The check is repeated on the opened file just before the report is written, so a link changed during the analysis, an input renamed onto the output name while the analysis runs (the file is compared with the inputs recorded at validation as well as the current ones), or two names of one file on a case-insensitive filesystem exit with status `1` instead of overwriting an input or the saved ground truth. The saved ground truth is likewise not published over an input renamed onto its name. |
| `--quiet` | `-q` (legacy only) | Turns the native VSAG logger off. |

`--groundtruth_path`, `--save_groundtruth_path`, `--search_parameter`, `--ef` and `--max_queries`
require `--query_path`. `--base_path` also requires it: without `--query_path` the option is
ignored with a warning on stderr, because it only feeds the search analysis.
`--missed_recall` needs `--query_path`, and the two `--missed_recall_max_*` flags need
missed-recall attribution (`--missed_recall`, or a query dataset in `pyvsag analyze`). Note that
`--max_queries` limits how many queries are analyzed at all, while
`--missed_recall_max_queries` limits how many of those analyzed queries are attributed.

### Legacy command

`pyvsag-analyze-index` (also `python -m pyvsag.analyze`) keeps the original defaults: `-q` is
`--quiet`, `-k` defaults to `100`, the format defaults to `json` regardless of `--output`, and
missed-recall attribution is opt-in (`--missed_recall` / `-m`). It also accepts the new
non-conflicting conveniences: the positional `INDEX`, `--query`, `--ef`, `-b`/`--base`,
`-g`/`--gt`, `--save-gt`, `-m`/`--missed`, `--no-missed` and `-f`. If the command is not found
right after installing into an active zsh session, run `rehash`.

Dense query datasets are decoded as float32 and converted to the index's native representation,
so `-qp` works for `float16` and `bfloat16` indexes as well.

### Output

The report formats are `text`, `json`, `markdown` and `html`; `json` is the default and is what
tooling should consume. The JSON report contains the `index` information block, the normalized
`analysis_meta` summary, the `reference` block, the rule `findings`, the raw `stats` and — for
query analysis — the raw `analysis` block with fields such as `recall_query` and
`time_cost_query`.

The rendered report is the **only** content written to stdout. Native VSAG log output, including
the start-up banner, goes to stderr, so `pyvsag analyze index.bin | jq .` is safe;
`--output` writes the report to a file and leaves stdout empty. Failures while loading, reading or
analyzing print `<prog>: <message>` on stderr (`pyvsag analyze:` or, in the legacy command,
`pyvsag-analyze-index:`) and exit with status 1, without a traceback; invalid arguments exit with
status 2.

### Report language

Reports are written in English by default. `--lang zh`, or `VSAG_REPORT_LANG=zh` when `--lang` is
omitted, switches the report labels and the finding texts to Chinese: the report title, section
titles, summary rows, table headers, finding titles/details/recommendations, missed-recall labels
and the HTML `lang` attribute. A Chinese JSON report carries `"lang": "zh"` at the top level; an
English report omits the key, and a report payload without `"lang"` is English.

The data stays in English in every language: metric names and statistics keys (`recall_base`,
`total_count`, ...), finding codes (`low-recall-base`, ...), missed-recall cause names
(`never_reached`, `evicted_from_candidates`, ...), parameter names (`ef_search`, `max_degree`,
...), severity tokens (`CRITICAL` / `WARNING` / `INFO`), numbers, and the reason strings the
native analyzer emits (for example the `_analysis.skipped` reasons). Scripts that match on those
tokens therefore do not depend on the report language.

`--lang` takes precedence over `VSAG_REPORT_LANG`; the environment variable is only consulted when
the flag is omitted. Values are matched case-insensitively (`EN`, `Zh`). An unsupported
`VSAG_REPORT_LANG` value (anything other than `en` or `zh`) is an argument error when `--lang` is
not given: the command prints a message naming `VSAG_REPORT_LANG` on stderr and exits with status
`2`. A valid `--lang` flag overrides an invalid environment value without an error.

The plain-text renderer keeps English output ASCII; for Chinese it emits UTF-8 and wraps by
display width (CJK wide characters count as two columns), so every line stays within 96 columns.
The JSON renderer emits real UTF-8 Chinese text instead of `\u` escapes.

### Truncating queries

`--max_queries N` analyzes the first `N` queries only. A `--groundtruth_path` file is sliced to
the same `N` rows automatically, so recall stays meaningful when the query dataset is larger than
the sample you want to evaluate.

## The `AnalyzeIndexBySearch` API

```cpp
// include/vsag/index.h
virtual std::string
AnalyzeIndexBySearch(const SearchRequest& request);
```

- **Input**: a `SearchRequest` (query dataset + `topk` + search parameter JSON).
- **Output**: a JSON-formatted string containing dynamic, query-driven metrics.
- **Supported indexes**: every factory-registered index (for example `HGraph`, `Pyramid`, `SINDI`,
  `SIMQ`, `IVF`, `BruteForce`, `WARP`, `SINDI_V2`, `LazyHGraph`). All of them set
  `IndexFeature::SUPPORT_GET_STATS` and `IndexFeature::SUPPORT_ANALYZE_INDEX_BY_SEARCH`.
  `HGraph`, `Pyramid`, `SINDI`, and `SIMQ` provide a dedicated analyzer with index-specific
  metrics and `IVF` implements its own query analysis (quantization metrics); the remaining
  indexes fall back to the generic analyzer, which reports counts, `GetStats()` structure fields,
  search latency, and `_analysis.skipped` entries for metrics and `analyze` options it cannot
  compute.

It is complementary to `Index::GetStats()`, which reports static structural properties of the
index without needing query data. For graph-based indexes, additional graph-health details such
as degree distribution, entry-point quality, sub-index recall and low-recall hot-spots are
exposed through `GetStats()` rather than through `AnalyzeIndexBySearch`.

### Common output contract

Every successful static or dynamic analysis returns a JSON object with an `_analysis` member:

```json
{
  "_analysis": {
    "schema_version": 1,
    "index_type": "hgraph",
    "analysis_type": "search",
    "status": "partial",
    "reference": "exact",
    "sample_count": 10,
    "topk": 10,
    "consistency": "weak_snapshot",
    "skipped": { "recall_query": "ground truth was not requested" }
  }
}
```

Existing index-specific fields remain at the JSON root for compatibility. `status` is `complete`
when all applicable metrics were computed, `partial` when individual metrics are listed under
`skipped`, and `not_applicable` when the request is valid but no metric can be computed (for
example, search analysis on an empty index). Invalid arguments and execution failures still throw.
Specialized analyzers may report an unavailable root-level metric as an object containing a
string `skipped_reason`; the common metadata layer mirrors that reason into
`_analysis.skipped.<metric>`. Indexes write skipping reasons for unsupported metrics and for
unsupported `analyze` options directly to `_analysis.skipped`. Consumers should rely on
`_analysis.skipped`, while `skipped_reason` remains an index-specific compatibility detail.

`_analysis.reference` states how the recall reference was obtained (see below). `HGraph` and
`SINDI` compute recall against supplied, generated or indexed vectors, `Pyramid` computes
path-scoped ground truth from its decodable codes, and `SIMQ` reports static cluster statistics
without computing recall. The generic analyzer and `SIMQ` query analysis do not compute recall
either, so they report latency (`time_cost_query`, `result_count`) with `reference` set to `none`.

### Recall reference (`_analysis.reference`)

Every payload that carries `_analysis` also carries `_analysis.reference`, which states how the
recall reference was obtained:

| Value | Meaning |
| --- | --- |
| `exact` | Recall is measured against true nearest neighbors: supplied ground truth, supplied original base vectors, or lossless vectors stored in the index (raw fp32 / precise codes) |
| `approximate` | Recall is measured against neighbors produced from lossy (quantized) codes stored in the index, so the reported recall can be optimistic |
| `none` | No recall was computed, so there is no reference |

| Index | `reference` |
| --- | --- |
| `HGraph` | `exact` with `analyze.groundtruth_path`, with `analyze.base_path`, or when the index retains raw fp32 codes; `approximate` when ground truth is derived from quantized codes; `none` for an empty index or when no reference neighbor passes the filter |
| `Pyramid` | `exact` when the decodable codes are raw fp32, `approximate` otherwise; `none` when no recall was measured: sampling or search parameters are missing, no leaf graph is large enough to evaluate (`GetStats`), or no query has any reference neighbor in its path scope |
| `SINDI` | `exact` with `analyze.groundtruth_path`, with `analyze.base_path`, or when ground truth is generated from fp32 rerank vectors; `approximate` when it is generated from lossy (`fp16`/`dmq8`) rerank vectors; `none` when no sparse ground truth can be produced. `GetStats()` reports the reference of `recall_base` the same way |
| `SIMQ` | `none`, because SIMQ never computes recall; query analysis still reports latency for a single query |
| `IVF` and other indexes | `none`, because their analysis does not compute recall |

Analysis is synchronous and intended for offline diagnostics. It can scan substantial parts of an
index and specialized analyzers may compute exact ground truth. Analysis never changes search or
serialization configuration and is safe with concurrent read-only search. Unless an index offers a
stronger lock-protected view, `_analysis.consistency` is `weak_snapshot`; do not run analysis
concurrently with Add, Remove, Update, or phase transition.

Pyramid query analysis follows the same path-scoping rules as `KnnSearch`. For the default
hierarchy, attach paths with `Dataset::Paths`. For a named hierarchy, use
`Dataset::Paths(hierarchy_name, paths)` and select that hierarchy in the Pyramid search parameters.
A path is required when the selected hierarchy's root is `NO_INDEX`. In a batched query dataset,
the outer path collection has one row per query. The legacy overload stores one path string per
row and interprets `|` as a union; the structured overload stores one or many atomic paths
per row and treats `|` as an ordinary path character. Pyramid calculates ground truth only from
vectors eligible for each query's hierarchy and path union, excluding mark-removed vectors.
Pyramid query analysis currently supports KNN requests only and uses `query_`, `topk_`, and
`params_str_` from `SearchRequest`; filtered and iterator requests are not supported. Run analysis
against a stable index without concurrent add or remove operations.

### Static metrics from `GetStats()`

#### HGraph metrics

| Metric | Meaning |
| --- | --- |
| `total_count` | Total number of vectors in the index |
| `deleted_count` | Vectors marked for deletion |
| `connect_components` | Connected components in the proximity graph |
| `maximal_component_size` | Size of the largest connected component |
| `in_degree_distribution` | Histogram of graph in-degrees |
| `out_degree_distribution` | Histogram of graph out-degrees |
| `average_degree` | Average graph degree over valid nodes |
| `duplicate_ratio` | Proportion of duplicate vectors in the dataset |
| `avg_distance_base` | Average distance on sampled base vectors |
| `recall_base` | Self-recall on sampled base vectors |
| `time_cost_query` | Average latency when sampled base vectors are searched as queries |
| `proximity_recall_neighbor` | Recall of graph neighbor lists against true nearest neighbors |
| `quantization_bias_ratio` | Quantized-distance bias against exact distance |
| `quantization_inversion_count_rate` | Rate of distance-order inversions caused by quantization |
| `build_cache_hit_rate` | Fraction of nodes warm-started from an imported cache during the last `Build()`; emits a `skipped_reason` when the index was not built from a cache imported via `ImportCache()` |
| `build_cache_hit_nodes` / `build_cache_missed_nodes` | Node counts behind `build_cache_hit_rate` (only present when the index was built from an imported cache) |

`HGraph::GetStats()` runs a fused directed BFS and degree pass over the bottom graph, computes
base ground truth in L2-sized candidate blocks, reuses the first sample's exact distances inside
the duplicate-ratio sieve with a flat CSR layout, and memoizes quantization error and inversion
rate per call. When the index is configured with `build_thread_count > 1` on a default thread
pool, large scans parallelize on the index's existing thread pool without modifying search or
build hot paths or retaining stale state across calls. To reproduce `HGraph::GetStats()` stage
profiling and latency benchmarks locally, build and run `examples/cpp/hgraph_getstats_benchmark.cpp`.

#### Pyramid metrics

| Metric | Meaning |
| --- | --- |
| `total_count` | Total number of vectors in the index |
| `index_node_structure` | Path-tree node count, depth, nodes by level, and node-status distribution |
| `leaf_node_size_distribution` | Distribution of vector counts across leaf nodes |
| `subindex_quality` | Per-leaf GRAPH/FLAT status and size, plus graph/flat counts and vector coverage |
| `recall_base` | Size-weighted recall across graph-backed nodes; present when sampling and analysis search parameters are available |
| `graph_node_count` / `total_graph_size` | Number and combined size of graph-backed nodes included in recall analysis |
| `skipped_node_count` / `low_recall_nodes` | Nodes excluded from recall analysis and details of nodes below the recall threshold |
| `duplicate_ratio` | Duplicate-vector ratio within the hierarchy |
| `hierarchy_count` / `hierarchies` | Multi-hierarchy count and a per-name object containing the metrics above; single unnamed hierarchies expose them at the top level |

#### SINDI metrics

| Metric | Meaning |
| --- | --- |
| `total_count` | Total number of sparse vectors in the index |
| `window_count` | Number of SINDI windows |
| `active_term_count.mean` / `min` / `max` | Per-window ratio of non-empty terms to term capacity |
| `active_term_count.avg_count` | Average count of non-empty terms per window |
| `posting_length_distribution.mean` / `max` / `p95` / `p99` | Distribution of non-empty posting-list lengths |
| `posting_length_distribution.long_tail_threshold` | P99 posting-list length used as the long-tail threshold |
| `posting_length_distribution.long_tail_mean` | Ratio of posting lists longer than the P99 threshold |
| `mean_doc_retained.mean` | Average ratio of retained terms after document pruning |
| `recall_base` | Self-recall using sampled base vectors as queries and exact sparse ground truth |
| `doc_prune_recall` | Candidate recall from the doc-pruned index with query pruning disabled |
| `doc_prune_bias_mean` | Average relative distance bias between doc-pruned distance and exact sparse distance |
| `doc_prune_inversion_count_rate` | Candidate-pair order inversion rate introduced by document pruning |
| `quantization_range.min_val` / `max_val` / `diff` | SQ8 quantization range, emitted only when quantization is enabled |
| `quantization_recall` | Candidate recall from quantized coarse scoring, emitted only when quantization is enabled |
| `quantization_bias_ratio` | Average relative distance bias between quantized distance and decoded doc-pruned distance |
| `quantization_inversion_count_rate` | Candidate-pair order inversion rate introduced by quantization |

Metrics that require original base vectors output a `skipped_reason` object when the data is not
available. Original vectors are available inside the index when `use_reorder=true`; otherwise pass
SINDI `base_path` through the analyze parameters or the command-line option described below.

### Dynamic metrics from `AnalyzeIndexBySearch`

#### HGraph metrics

| Metric | Meaning |
| --- | --- |
| `recall_query` | Recall on the supplied query set against the recall reference described by `_analysis.reference` (filtered when the request carries a filter) |
| `avg_distance_query` | Average distance between query vectors and retrieved neighbors |
| `time_cost_query` | Average per-query latency in milliseconds |
| `quantization_bias_ratio_query` | Quantization bias observed during query search |
| `quantization_inversion_count_rate_query` | Query-time ordering errors introduced by quantization |

#### Pyramid metrics

| Metric | Meaning |
| --- | --- |
| `recall_query` | Recall against exact ground truth within each query's selected hierarchy and path |
| `avg_distance_query` | Average distance of the path-scoped exact ground-truth neighbors |
| `time_cost_query` | Average per-query latency in milliseconds |
| `quantization_error_query` | Query-time distance error introduced by base quantization; emitted when reorder is enabled |
| `quantization_inversion_ratio_query` | Query-time ordering inversion ratio introduced by base quantization; emitted when reorder is enabled |

#### SINDI metrics

| Metric | Meaning |
| --- | --- |
| `recall_query` | Search-result recall against supplied or generated sparse ground truth |
| `mean_latency_ms` | Average per-query latency measured while running `KnnSearch` |
| `time_cost_query` | Alias of `mean_latency_ms`, kept consistent with other analyzers |
| `postings_scanned.query_term_count_after_prune_mean` | Average number of query terms left after query pruning |
| `postings_scanned.query_term_with_posting_mean` | Average number of retained query terms that hit at least one non-empty posting list |
| `postings_scanned.posting_hit_mean` | Average hit ratio of retained query terms against non-empty posting lists |
| `doc_prune_recall` | Recall of doc-pruned pre-rerank candidates against sparse ground truth with query pruning disabled |
| `doc_prune_bias_mean` | Average relative distance bias between doc-pruned distance and exact sparse distance on sampled queries |
| `doc_prune_inversion_count_rate` | Candidate-pair order inversion rate introduced by document pruning on sampled queries |
| `quantization_recall` | Recall of quantized pre-rerank candidates, emitted only when quantization is enabled |
| `quantization_bias_ratio` | Average relative distance bias between quantized distance and decoded doc-pruned distance |
| `quantization_inversion_count_rate` | Candidate-pair order inversion rate introduced by quantization |
| `reorder_recall.before_reorder_recall_k_at_k` | Recall of coarse top-k candidates before precise reorder |
| `reorder_recall.after_reorder_recall_k_at_k` | Recall of final top-k candidates after precise reorder |
| `last_topk_rank_in_heap.mean` / `p95` / `p99` / `max` | Rank distribution of final top-k results inside the pre-rerank candidate heap |

SINDI dynamic recall and distance-quality metrics need ground truth. Pass `groundtruth_path` to
reuse an existing `.dev.gt` file, or pass `base_path` so the analyzer can generate exact sparse
ground truth. `save_groundtruth_path` can persist generated ground truth for later runs. Without
ground truth, those fields return `skipped_reason`; `postings_scanned` still runs because it only
needs the query and index postings.

Quantization-related fields differ by index type — they are not unified across implementations:

| Index | Field | Meaning |
| --- | --- | --- |
| `HGraph` | `quantization_bias_ratio_query` | Quantization bias observed during search |
| `HGraph` | `quantization_inversion_count_rate_query` | Quantization-induced ordering errors during search |
| `IVF` | `quantization_bias_ratio` | Quantization bias observed during search (only when `use_reorder_` is enabled; otherwise, or for an empty index, the field holds a `skipped_reason`) |
| `IVF` | `quantization_inversion_count_rate` | Quantization-induced ordering errors during search (only when `use_reorder_` is enabled; otherwise, or for an empty index, the field holds a `skipped_reason`) |
| `Pyramid` | `quantization_error_query` | Quantization distance error during search (only when reorder is enabled) |
| `Pyramid` | `quantization_inversion_ratio_query` | Quantization-induced ordering inversions during search (only when reorder is enabled) |

### The `analyze` parameters

`AnalyzeIndexBySearch` reads an optional `analyze` object from the request parameter string:

```json
{
  "hgraph": { "ef_search": 128 },
  "analyze": {
    "base_path": "/data/base.f32",
    "groundtruth_path": "/data/base.gt",
    "save_groundtruth_path": "/data/out.gt"
  }
}
```

| Option | File layout | Effect |
| --- | --- | --- |
| `base_path` | dense: `uint32 rows, uint32 dim, float32 rows*dim`; sparse: CSR `int64 rows, int64 cols, int64 nnz, int64 indptr[rows+1], int32 indices[nnz], float32 values[nnz]` | Original base vectors used to compute an exact recall reference. `rows` must equal the index element count and `dim` the index dimension. |
| `groundtruth_path` | `uint32 rows, uint32 dim, int32 ids[rows*dim], float32 distances[rows*dim]` (the `.dev.gt` layout) | Reuses a precomputed ground truth instead of computing one. `rows` must equal the number of query vectors. |
| `save_groundtruth_path` | same as `groundtruth_path` | Persists the ground truth the analyzer generated. A supplied ground truth is never rewritten. `HGraph` always writes at least `topk` columns and pads short rows with id `-1`, so the file can be loaded back as `groundtruth_path` for the same `topk`; ids that are not live labels, including the `-1` padding, are ignored when loading. If rows need padding and `-1` is a live label in the index, the file is not written and a warning is logged. |

`HGraph` (dense files) and `SINDI` (CSR files) honour all three options. `Pyramid`, `SIMQ`, and
`IVF` cannot consume input files: they record `_analysis.skipped.<option>` with a reason of the
form `<index> analysis does not use <option>`. The generic analyzer used by the remaining index
types records `"generic analyzer does not use analyze input files"` for every requested option.
Skipped options turn the analysis `status` into `partial`, or leave it `not_applicable` when no
metric can be computed at all. An unreadable or malformed `base_path` makes the analysis throw for
both `HGraph` and `SINDI`. An unreadable or malformed `groundtruth_path` also makes `HGraph` throw,
whereas `SINDI` logs a warning and skips the recall metrics. `SINDI` only warns when
`save_groundtruth_path` cannot be written.
The loaders accept trailing bytes after a complete payload but reject files that are shorter than
their header claims, before allocating the declared size. A non-string value for one of these
options is rejected with `INVALID_ARGUMENT` instead of being ignored.

`HGraph` query analysis also honours `SearchRequest::filter_` (with `enable_filter_ = true`): the
reference applies the same filter the search builds, so it honours
`hgraph.use_extra_info_filter` (the filter then checks each vector's extra info instead of its
label) and excludes removed vectors. Recall is therefore measured against the filtered reference,
for both auto-generated and supplied ground truth.

For static structure and health information, including degree distributions, entry-point
analysis, and Pyramid subindex quality, use the `GetStats()` JSON.

### Missed-recall attribution (`analyze.missed_recall`)

Missed-recall attribution answers a single question for each reference neighbor that a search did
**not** return: *why was this neighbor missed?* For every sampled query the analyzer replays the
same search with search reasoning enabled and classifies each missing reference neighbor from the
recorded reasoning evidence (visited or not, when it was visited, and how it left the candidate
pool).

The feature is opt-in and analysis-only:

- It is disabled by default. While disabled, nothing is recorded and no `missed_recall` key is
  emitted, so existing analysis output is unchanged.
- It only runs inside `AnalyzeIndexBySearch`. Normal `KnnSearch` behavior, latency, and result
  quality are unaffected.
- It is implemented for `HGraph` only.
- It runs two **single-query** HGraph searches per analyzed query: the reasoning replay, and one
  pool probe that reproduces the candidate pool of that replay with reorder disabled and the result
  size raised to the pool width. The cost grows roughly linearly with `max_queries` and is about
  twice that of a plain replay. Attribution is a sampling-based diagnosis; analyze a representative
  subset of queries rather than an entire workload.

#### Enabling attribution

`missed_recall` is a nested object inside the `analyze` object of the search parameters:

```json
{
  "hgraph": { "ef_search": 100 },
  "analyze": {
    "missed_recall": { "enable": true, "max_queries": 100, "max_details": 20 }
  }
}
```

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable` | boolean | `false` | Turns attribution on. While `false`, no attribution runs and no `missed_recall` key is emitted. |
| `max_queries` | positive integer | `100` | Number of sampled queries, in query sample order, whose misses are attributed. |
| `max_details` | non-negative integer | `20` | Total cap on the number of `samples` entries in the output. |

A wrong value type, a non-positive `max_queries`, or a negative `max_details` is rejected with
`INVALID_ARGUMENT` naming the offending field.

#### Output schema

Attribution results are reported under the `missed_recall` root key of the analysis JSON:

```json
{
  "missed_recall": {
    "reference": { "type": "exact", "source": "groundtruth" },
    "queries_analyzed": 100,
    "expected_total": 1000,
    "missed_total": 87,
    "excluded": { "removed": 12, "filtered_out": 0 },
    "summary": {
      "never_reached":           { "count": 51, "ratio": 0.586 },
      "evicted_from_candidates": { "count": 22, "ratio": 0.253 },
      "lost_in_reorder":         { "count": 9,  "ratio": 0.103 },
      "topk_cut":                { "count": 4,  "ratio": 0.046 },
      "unknown":                 { "count": 1,  "ratio": 0.011 }
    },
    "quantization": {
      "evaluated": false,
      "contributor_count": 0,
      "reason": "the index does not keep lossless precise vectors"
    },
    "samples": [
      {
        "query_index": 3,
        "label": 42,
        "cause": "lost_in_reorder",
        "true_distance": 0.8125,
        "quantized_distance": 0.814,
        "visited": true,
        "visited_at_hop": 2
      }
    ]
  }
}
```

| Field | Meaning |
| --- | --- |
| `reference.type` / `reference.source` | How the reference neighbors were obtained: `exact` or `approximate`, from `groundtruth`, `base`, or the vectors stored in the `index`. It matches `_analysis.reference`. |
| `queries_analyzed` | Number of queries actually attributed. |
| `expected_total` | Eligible reference neighbors over the analyzed queries, i.e. the denominator of recall for those queries. |
| `missed_total` | Eligible reference neighbors that the search did not return. |
| `excluded.removed` | Reference labels that are absent from the index or deleted. Not counted as misses. |
| `excluded.filtered_out` | Reference labels that the request filter rejected. Not counted as misses. |
| `summary.<cause>.count` / `.ratio` | Misses per cause, and the share of `missed_total`. All five causes are always present; `ratio` is `0` when `missed_total` is `0`. |
| `quantization` | Quantization contribution. See below. |
| `samples[]` | Up to `max_details` individual misses with `query_index`, `label`, `cause`, `true_distance`, `quantized_distance`, `visited`, and `visited_at_hop`. `true_distance` is the reference distance and is omitted when `reference.type` is `approximate`, because only the quantized distance is known. `quantization_contributor` is added per sample only when `quantization.evaluated` is `true`. |

#### Causes

| Cause | Meaning | Typical action |
| --- | --- | --- |
| `never_reached` | The neighbor was never visited by the bottom-layer graph traversal. | Increase `ef_search`; check graph connectivity (`connect_components`, `maximal_component_size`, `proximity_recall_neighbor`) and the entry point quality. |
| `evicted_from_candidates` | The neighbor was visited, but it is not in the final candidate pool: it was pushed out of the pool, or it was rejected because the pool was already full. | Increase `ef_search` so the candidate pool is larger. |
| `lost_in_reorder` | The neighbor is in the final candidate pool, and reorder ranked it out of the result. | Enlarge the reorder candidate pool, or use more precise codes for the precise stage. |
| `topk_cut` | The neighbor is in the final candidate pool, no reorder ran, and the search codes ranked it below the result cut. | Enable reorder, or use a finer quantizer for the search codes. |
| `unknown` | No evidence explains the miss: the reasoning report is unavailable, the route does not record its events, or the pool probe did not reproduce the candidate pool of the reasoning search. | Inspect the corresponding `samples` entries and the raw reasoning trace. |

Causes are read from the **final candidate pool** of the bottom-layer search rather than from
eviction flags, because the search can also drop a candidate without recording an eviction: it never
admits a neighbor whose distance does not beat a full pool, and the reorder stage drops candidates it
does not push into its own bounded heap. The analyzer therefore runs one additional single-query
search per attributed query with the same parameters, filter and distance threshold, but with reorder
disabled and the requested result size raised to the bottom-layer candidate-pool width
(`max(ef_search, topk)` of the analyzed search). With reorder disabled that search returns exactly
the pre-reorder candidate pool the analyzed search worked from, so a missed neighbor is classified as
`evicted_from_candidates` when it is absent from the pool, and as `lost_in_reorder` or `topk_cut`
when it is present. When the labels the reasoning search returned are not all inside that pool, the
query's misses are reported as `unknown`. Attribution is also reported as `unknown` for routes whose
pool the probe cannot reproduce: fused RaBitQ layouts, parallel search, duplicate-capable indexes,
the conjugate graph, a distance threshold, distance early stop, and the MCI, hybrid or brute-force
routes.

Only reference neighbors that exist, are not removed, and are accepted by the request filter can be
misses. Removed and filtered-out targets are reported in `excluded` and are not counted in
`expected_total`, `missed_total`, or any cause bucket. Excluded targets are counted from the
reference rows before they are cut to `topk`, so the buckets describe reference neighbors the search
was actually expected to return.

#### Quantization contribution

`quantization` reports whether quantization ordering could explain any of the misses:

- It is evaluated only when the recall reference is `exact` *and* the index keeps lossless precise
  vectors separately from its search codes (for example, with reorder enabled). In that case
  `evaluated` is `true` and each sample carries a `quantization_contributor` flag.
- Otherwise `evaluated` is `false`, `contributor_count` is `0`, and `reason` states why, for example
  because the reference is approximate or because no lossless precise vectors are available.
  `quantization_contributor` is then omitted from `samples`.
- Quantization is **never** reported as a primary cause. The five cause buckets always name the
  structural reason the neighbor was lost; the quantizer flag only marks misses whose ordering could
  additionally be explained by quantization.
- Unreachability is never inferred. A neighbor that was not visited is reported as
  `never_reached`; the analyzer does not claim it cannot be reached.

#### Behavior for other indexes

Attribution is implemented for `HGraph` only. Requesting it on another index writes
`_analysis.skipped.missed_recall` with the reason
`"missed-recall attribution is only implemented for HGraph"` and does not affect the other metrics,
which are still computed normally.

#### From Python (`Index.analyze`)

`pyvsag` exposes the same option as the `missed_recall` keyword argument of `Index.analyze`, so
attribution does not have to be spelled out inside the search parameter JSON:

```python
report = index.analyze(
    queries, 10, {"hgraph": {"ef_search": 100}},
    groundtruth=ground_truth,
    missed_recall=True,
)
print(report["missed_recall"]["summary"])
```

- `missed_recall=True` enables attribution with the defaults (`max_queries=100`,
  `max_details=20`); the default `None` (or `False`) leaves it off.
- A mapping enables it with caps, for example `missed_recall={"max_queries": 50, "max_details": 10}`.
  Only the `enable`, `max_queries` and `max_details` keys are accepted: an unknown key raises
  `ValueError`, a value of the wrong type raises `TypeError`, and an out-of-range count
  (`max_queries < 1`, `max_details < 0`) raises `ValueError`.
- Passing `missed_recall` together with `parameters` that already contain
  `analyze.missed_recall` raises `ValueError`.
- The result dictionary gains the `missed_recall` root key described above.

The full Python diagnosis layer is described in [pyvsag](../guide/pyvsag.md#diagnosis).

#### From the command line

`pyvsag analyze` turns the same option into flags; attribution runs by default whenever a query
dataset is given, so `-m` is only needed to force it on in the legacy command:

```bash
pyvsag analyze index.bin -q query.bin -g gt.bin \
    --missed_recall_max_details 10 -o report.md
```

| Flag | Meaning |
| --- | --- |
| `--missed_recall` / `-m` | Runs attribution and adds the **Missed recall** section to the report. Requires `--query_path`. Default on in `pyvsag analyze` when a query dataset is given; opt-in in the legacy command. |
| `--no-missed` | Turns attribution off (`pyvsag analyze`). Cannot be combined with the `--missed_recall_max_*` flags. |
| `--missed_recall_max_queries N` | Attributes at most `N` of the analyzed queries (positive integer, default `100`). Requires missed-recall attribution (`--missed_recall`, or `pyvsag analyze` with a query). |
| `--missed_recall_max_details M` | Keeps at most `M` sample misses in the report (non-negative integer, default `20`). Requires missed-recall attribution (`--missed_recall`, or `pyvsag analyze` with a query). |

The dash spellings (`--missed-recall`, `--missed-recall-max-queries`,
`--missed-recall-max-details`) are equivalent. `--max_queries` still limits how many queries are
analyzed at all; `--missed_recall_max_queries` limits how many of those analyzed queries are
attributed, which is the relevant cost knob because attribution replays one single-query search
per attributed query.

#### In the diagnosis report

When attribution ran, every rendered format (`text`, `json`, `markdown`, `html`) contains a
**Missed recall** section:

- the reference the misses were measured against — `exact` or `approximate`, with a warning when
  the reference is approximate;
- the totals `queries_analyzed`, `expected_total` and `missed_total`, plus the `excluded`
  `removed` / `filtered_out` counts;
- the five causes ranked by their share of `missed_total`;
- the quantization result — whether it was evaluated, how many misses it could explain, and the
  reason when it was not evaluated;
- a samples table with up to `max_details` individual misses.

The JSON report carries the same data under the `missed_recall` key. When a report is assembled by
hand with `build_report`, pass the block through its `missed_recall` argument; the CLI fills it in
automatically.

The health checks add a `missed-recall-<cause>` finding when a single cause dominates the misses:
its share of `missed_total` must reach `missed_recall_dominant_share`, and at least
`missed_recall_min_misses` misses must have been observed. The *Rules* table under
*Diagnosis Report* below lists the condition and the recommendation of each rule. When the
reference is approximate the severity drops one step and the detail adds a caveat.

The advice follows the cause semantics: because `quantization.evaluated` is only `true` when HGraph
already keeps a lossless precise copy and reorders, the `evicted_from_candidates` recommendation
never asks for reorder — it adds *use finer search codes* only when the analyzer flagged quantization
contributors. `topk_cut` is the opposite case: it is attributed only when no reorder stage ran, so
its recommendation asks for a precise reorder stage or finer search codes, except when
`quantization.reason` is `the search codes are lossless`, where the misses are genuine near-ties at
the cut and raising `topk` is the advice.

## The `analyze_index` Tool (deprecated)

> **Deprecated:** the C++ `analyze_index` executable is deprecated and will be removed in a future
> release. Use the pip-installed `pyvsag-analyze-index` command instead
> (`pip install pyvsag && pyvsag-analyze-index --help`). `pyvsag-analyze-index` supports HGraph
> indexes only; until it is removed, the deprecated C++ `analyze_index` tool remains available for
> other index types. For HGraph indexes it reads the same index files, applies the same analyzers
> and additionally produces the diagnosis report. The rest of this section documents the old flags
> and their `pyvsag-analyze-index` equivalents for migration only.

`analyze_index` is the user-facing wrapper around the analyzer APIs. It loads a serialized VSAG
index from disk, prints its metadata and `GetStats()` output, and (optionally) runs
`AnalyzeIndexBySearch` against a query file.

### Migrating to `pyvsag-analyze-index`

The pip CLI supports HGraph indexes only; for other index types the C++ tool remains available
(deprecated) until its removal. For HGraph indexes the pip CLI accepts the same option names as the
C++ tool, so most command lines only need the executable replaced:

```bash
# before
./build-release/tools/analyze_index/analyze_index \
    --index_path my_index.hgraph --query_path q.bin --topk 50

# after
pyvsag-analyze-index -i my_index.hgraph --query_path q.bin --topk 50 --format json
```

| `analyze_index` | `pyvsag-analyze-index` | Notes |
| --- | --- | --- |
| `--index_path` / `-i` | `--index_path` / `-i` | Same meaning; the pip CLI also accepts the `--index-path` spelling of every underscore option. |
| `--build_parameter` / `-bp` | `--build_parameter` / `-bp` | Same meaning; only needed for files whose footer does not record enough metadata. |
| `--query_path` / `-qp` | `--query_path` / `-qp` | Same meaning; without it only the static analysis runs. |
| `--query_data_type` | `--query_data_type` | The pip CLI accepts `auto`, `dense`, `npy`, `fvecs`, `bvecs` and `ivecs`, and detects the layout by default (`auto`). The C++ `sparse` value has no equivalent: the pip CLI reads dense query datasets only. |
| `--base_path` | `--base_path` | Base dataset of the query analysis (ground-truth generation); requires `--query_path` and is ignored with a warning on stderr without it. |
| `--groundtruth_path` | `--groundtruth_path` | Same meaning; the pip CLI slices it together with `--max_queries`. |
| `--save_groundtruth_path` | `--save_groundtruth_path` | Same meaning. |
| `--search_parameter` / `-sp` | `--search_parameter` / `-sp` | Same meaning. |
| `--topk` / `-k` | `--topk` / `-k` | Both default to `100`. |
| — | `--max_queries` | New in the pip CLI: analyze only the first N queries. |
| — | `--format`, `--output`, `--quiet` | New in the pip CLI: report format (`json` by default, also `text`, `markdown` and `html`), report file and native logger switch. |

The C++ tool prints log lines to stdout that carry the index metadata, the `GetStats()` JSON and —
with `--query_path` — the `Search Analyze: { ... }` JSON. `pyvsag-analyze-index` prints a single structured report
instead: use `--format json` (the default) and read the same data from its `stats` and `analysis`
fields, which carry the raw JSON produced by `GetStats()` and `AnalyzeIndexBySearch`.

### Building

Tools are not built by default — enable them explicitly:

```bash
# via the project Makefile
VSAG_ENABLE_TOOLS=ON make release

# or directly through CMake
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_TOOLS=ON
cmake --build build-release -j
# Output: ./build-release/tools/analyze_index/analyze_index
```

### Command-line arguments

| Argument | Alias | Required | Description |
| --- | --- | --- | --- |
| `--index_path` | `-i` | **Yes** | Path to the serialized VSAG index file. |
| `--build_parameter` | `-bp` | No | Build parameters (JSON) that override what is embedded in the index file. Only needed for files whose footer does not record enough to reopen them. |
| `--query_path` | `-qp` | No | Binary query vector dataset path. This is not Pyramid hierarchy-path metadata. If omitted, only static analysis is performed. |
| `--query_data_type` | | No | Query dataset type: `auto`, `dense`, or `sparse`. `auto` uses sparse loading for SINDI, SINDI_V2 and any index built with `dtype: sparse`. Query analysis is not yet supported for SINDI/SINDI_V2 indexes over float16/bfloat16 values; the tool reports an error instead of producing wrong scores. |
| `--base_path` | | No | Optional sparse CSR base dataset for SINDI analysis and ground-truth generation. |
| `--groundtruth_path` | | No | Optional SINDI `.dev.gt` ground-truth file. If present, it is reused. |
| `--save_groundtruth_path` | | No | Optional path for saving generated SINDI ground truth. |
| `--search_parameter` | `-sp` | No | Search parameters (JSON) used during dynamic analysis. |
| `--topk` | `-k` | No | Top-K for dynamic analysis (default `100`). |

The query file format is the simple binary `(uint32 rows, uint32 cols, float32 data...)` layout
consumed by `load_query()` in `tools/analyze_index/analyze_index.cpp`.

The dense query format contains vectors only. The tool does not currently provide a way to attach
default or named Pyramid hierarchy paths to the loaded `Dataset`. Therefore it cannot express
path-scoped Pyramid queries or run dynamic analysis when the selected hierarchy's root is
`NO_INDEX`. Static Pyramid analysis through `GetStats()` remains available. For path-scoped
dynamic analysis, call the C++ API and attach the paths to the query dataset.

For SINDI, query and base datasets use CSR sparse binary layout:
`int64 nrow, int64 ncol, int64 nnz`, followed by `int64 indptr[nrow + 1]`,
`int32 indices[nnz]`, and `float32 data[nnz]`. SINDI ground truth uses `.dev.gt` layout:
`uint32 query_count, uint32 topk`, followed by flattened `int32 ids` and `float32 distances`.
If `--groundtruth_path` is not provided but `--base_path` is available, SINDI analysis generates
ground truth from the original sparse base vectors and can save it through `--save_groundtruth_path`.

### Two analysis modes

**1. Static analysis (no query file)**

```bash
./build-release/tools/analyze_index/analyze_index \
    --index_path /path/to/my_index.hgraph
```

Reports the index name, dimension, data type, metric, build parameters, and `GetStats()` JSON.

**2. Static + dynamic analysis**

```bash
./build-release/tools/analyze_index/analyze_index \
    --index_path /path/to/my_index.hgraph \
    --query_path /path/to/queries.bin \
    --search_parameter '{"hgraph":{"ef_search":128}}' \
    --topk 50
```

In addition to the static section, prints a `Search Analyze: { ... }` JSON block produced by
`AnalyzeIndexBySearch`.

Index files written by this release record the full metadata needed to reopen them — the
dimension, the metric, the data type (including float32/float16/bfloat16 values of sparse indexes),
the extra-info size and the index parameters — so `analyze_index` reopens HGraph, IVF, Pyramid,
SINDI, SINDI_V2 and BruteForce/WARP files **without** `--build_parameter`. The tool rebuilds the
index through the same parameter form the file stores (the internal index parameters), which is
what makes the override unnecessary. Storage that the index kept outside memory (for example
`buffer_io` or `mmap_io` with a file path) is reopened in memory, so the tool never opens or
overwrites the backing files of the process that wrote the index.

Files whose metadata is incomplete are refused without `--build_parameter`, because guessing can
silently load the wrong data. This covers files written by older releases whose footers only embed
`index_param` (no dimension, metric, data type or extra-info size), SINDI/SINDI_V2 files written
before the data type was recorded (their values may be float16/bfloat16), and SINDI files with
extra info (SINDI does not serialize the extra-info block). Pass the build parameters that created
such an index; the tool then loads it through `--build_parameter` exactly as before.

While loading, the tool also logs the VSAG version that wrote the file (`index vsag version`), read
from the footer's `_version` record; files written by older releases do not carry it and log
`unknown`.

## Diagnosis Report (`pyvsag.analyze`)

The analyzers above return raw JSON. `pyvsag.analyze` turns that JSON into a self-contained,
reviewable diagnosis report: a normalised `_analysis` summary, the raw inputs, and the findings
produced by a fixed registry of health rules. The registry is versioned by
`RULES_VERSION` (importable from `pyvsag.analyze`) — currently `RULES_VERSION = 2` — which is
bumped whenever a rule is added, removed, re-scoped to other index types or given a different
default threshold.

### Building and rendering a report

```python
from pyvsag.analyze import build_report, render_report

stats = open("stats.json").read()             # Index::GetStats() JSON (string or dict)
analysis = open("analysis.json").read()       # optional: Index::AnalyzeIndexBySearch() JSON
report = build_report(
    stats=stats,
    analysis=analysis,                        # optional
    index={"index_name": "hgraph", "dim": 128},  # optional descriptive metadata
    missed_recall=None,                       # optional missed-recall block
    thresholds=None,                          # optional rule thresholds, see below
    lang="en",                                # optional: "en" (default) or "zh"
)

print(render_report(report, "text"))          # text | markdown | html | json
```

- `stats` and `analysis` are the dictionaries (or JSON strings) returned by `Index::GetStats()` and
  `Index::AnalyzeIndexBySearch`. The `_analysis` block embedded in the stats dictionary is used
  first and the analysis block overlays it, so `build_report(stats=stats)` on its own still selects
  the index-specific rules.
- `index` adds summary rows (index name, dimension, data type, metric, element count, VSAG version)
  and is the last-resort source of the index type when no `_analysis.index_type` exists.
- `missed_recall` is an optional block describing missed neighbours. The report's reference type
  comes from its `reference.type` first, then from the `_analysis.reference` the analyzer records
  (`exact`, `approximate` or `none`), drives the `approximate-reference` rule. The block is rendered as the **Missed recall** section
  of every format (see *Missed-recall attribution* above).
- `stats`, `analysis`, `missed_recall` and `index` may also be JSON text; text that is not a JSON
  object raises `ValueError`.
- `lang` selects the report language, `"en"` (the default) or `"zh"` (matched case-insensitively
  after stripping whitespace); any other value raises `ValueError`. It controls the renderer
  labels (titles, summary rows, table headers) and the finding titles, details and
  recommendations. The language is fixed when the report is built, because the finding texts are
  produced at build time: `report.lang` records it, and `render_report(report, fmt, lang=...)`
  accepts an optional `lang` that must match `report.lang` — asking for another language raises
  `ValueError` and the report has to be rebuilt with `build_report(..., lang=...)`. Metric names,
  statistics keys, finding codes, missed-recall cause names, parameter names, severity tokens
  (`CRITICAL` / `WARNING` / `INFO`), numbers and native reason strings stay in English in every
  language, so scripts that match on them do not depend on the report language.
  `Report.to_dict()` carries `"lang"` only for non-English reports; a payload without `"lang"`
  is read back as English. The command line exposes the same choice as `--lang` /
  `VSAG_REPORT_LANG`.
- `render_report(report, fmt)` accepts four format names:

| Format | Description |
| --- | --- |
| `text` | Plain-text report for terminals and logs. English output is ASCII; Chinese output is UTF-8. Lines wrap to at most 96 display columns (CJK wide characters count as two). |
| `markdown` | Markdown tables, suitable for pull-request comments and wiki pages. |
| `html` | Single self-contained HTML document with inline CSS and no external assets; its `<html lang>` attribute names the report language. |
| `json` | The `Report.to_dict()` structure, JSON encoded (real UTF-8 text for Chinese, ASCII escapes for English). |

Rendering is deterministic — it never reads the clock, never uses random ordering and never emits
absolute paths — so two reports of the same input render byte-identically. Besides
`render_report`, the module exposes `Report.to_dict()` / `Report.from_dict()` (a JSON round-trip),
`report.findings`, `report.sorted_findings()` (severity first, then code) and
`report.summary_counts()`.

### Rules

Every check lives in the rule registry (`pyvsag.analyze.rules.RULES`). Rules are defensive: a
missing, non-numeric or non-finite metric simply means the rule does not fire. The rules cover
HGraph indexes: the index-specific rules apply only to `hgraph`, and the generic rules read the
metric keys HGraph emits.

| Code | Applies to | What it checks | Stat keys read | Default threshold(s) | Severity | Recommendation summary |
| --- | --- | --- | --- | --- | --- | --- |
| `empty-index` | all | The index holds no measurable element, so no metric can be evaluated | `total_count`; without it, any known metric key or a numeric search-analysis metric marks the index as populated | — | info | Build the index before diagnosing it. |
| `hgraph-components` | `hgraph` | The proximity graph is split into several components, or the largest component does not cover the reachable slots | `connect_components`, `maximal_component_size`, `total_count`, `deleted_count`, `duplicate_ratio` | `min_max_component_ratio` = 0.99 | warning | Rebuild the index, or raise `max_degree` so the graph stays connected. |
| `isolated-nodes` | `hgraph` | Too many nodes have out-degree 0 | `out_degree_distribution`, `total_count` | `isolated_degree_ratio_warning` = 0.05 | warning | Rebuild; check the graph degree and the insertion order. |
| `low-average-degree` | `hgraph` | The average node degree is too low | `average_degree` | `average_degree_warning` = 4.0 | warning | Raise `max_degree` (or `base_degree`) and rebuild. |
| `low-recall-base` | all | Recall measured on the base data is low | `recall_base` (stats) | `low_recall_warning` = 0.90, `low_recall_critical` = 0.70 | critical below 0.70, warning up to 0.90 | Raise `ef_search` or the graph degree, and check the quantization parameters. |
| `low-recall-query` | all | Recall measured on the query sample is low | `recall_query` (stats or analysis) | `low_recall_warning` = 0.90 | warning | Raise `ef_search`, or analyze more queries. |
| `quantization-bias` | all | Quantized distances drift away from the exact distances | `quantization_bias_ratio` (stats), `quantization_bias_ratio_query` (analysis) | `quantization_bias_warning` = 0.10 | warning | Enable reorder, or use a finer quantizer such as `sq8`/`fp32`. |
| `quantization-inversion` | all | Quantization inverts the ranking of neighbour pairs | `quantization_inversion_count_rate` (stats), `quantization_inversion_count_rate_query` (analysis) | `quantization_inversion_warning` = 0.05 | warning | Enable reorder, or use a finer quantizer. |
| `deleted-ratio` | all | Too many deleted slots remain in the index | `deleted_count`, `total_count` (no finding without `total_count`) | `deleted_ratio_warning` = 0.20 | warning | Rebuild the index or run a compaction. |
| `duplicate-ratio` | `hgraph` | Many duplicate vectors | `duplicate_ratio` | `duplicate_ratio_info` = 0.10 | info | Deduplicate the base data if the duplicates are not intentional. |
| `skipped-analysis:<key>` | all | One finding per entry of `_analysis.skipped` | `_analysis.skipped` | — | info | Re-run the analysis with the inputs that `<key>` requires. |
| `approximate-reference` | all | Recall was measured against approximate instead of exact reference results | `missed_recall.reference.type`, else `_analysis.reference` | — | info | Provide brute-force ground truth. |
| `missed-recall-never-reached` | `hgraph` | Most missed reference neighbors were never visited by the graph search | `missed_recall.summary.never_reached`, `missed_recall.missed_total` | `missed_recall_dominant_share` = 0.30, `missed_recall_min_misses` = 10 | warning | Raise `ef_search`; check connectivity and the entry point, or rebuild with a higher `max_degree`. |
| `missed-recall-evicted-from-candidates` | `hgraph` | Most missed neighbors were visited but the ef_search-sized candidate pool did not keep them | `missed_recall.summary.evicted_from_candidates`, `missed_recall.missed_total` | `missed_recall_dominant_share` = 0.30, `missed_recall_min_misses` = 10 | warning | Raise `ef_search`; when quantization contributed, use finer search codes (`sq8`, or `fp32` as `base_quantization_type`) — never enable reorder, which that mode already uses. |
| `missed-recall-lost-in-reorder` | `hgraph` | Most missed neighbors reached the reorder stage but were ranked out of the top-k | `missed_recall.summary.lost_in_reorder`, `missed_recall.missed_total` | `missed_recall_dominant_share` = 0.30, `missed_recall_min_misses` = 10 | warning | Raise the reorder pool (reorder candidate count or `ef_search`), or use more precise reorder codes (`fp32` as `precise_quantization_type`). |
| `missed-recall-topk-cut` | `hgraph` | Most missed neighbors reached the candidate pool but ranked just outside the top-k by the search distance, with no reorder step re-ranking them | `missed_recall.summary.topk_cut`, `missed_recall.missed_total` | `missed_recall_dominant_share` = 0.30, `missed_recall_min_misses` = 10 | warning | Enable precise reorder (`use_reorder` with a finer `precise_quantization_type`) or use finer search codes; when `quantization.reason` is `the search codes are lossless`, the misses are genuine near-ties and raising `topk` is the advice. |
| `missed-recall-unknown` | `hgraph` | Most missed neighbors have no recorded explanation | `missed_recall.summary.unknown`, `missed_recall.missed_total` | `missed_recall_dominant_share` = 0.30, `missed_recall_min_misses` = 10 | info | Inspect the matching `missed_recall.samples`; some search routes are not fully attributable. |

Notes:

- `low-recall-base` is declared `critical`; it is reported as `warning` inside the band
  `low_recall_critical <= recall_base < low_recall_warning`.
- `all` means every index type that reports the key; rules whose keys are not emitted by an index
  stay silent for it. The rules are scoped to HGraph indexes, the only index type the pyvsag
  diagnosis tool accepts.
- Steps that an analyzer puts into `_analysis.skipped` are surfaced as *not evaluated*: they are
listed in the **Not evaluated** section of the text, Markdown and HTML renderers (the label is
translated together with the other fixed labels when the report is built with `lang="zh"`),
and each one also produces an `info` finding `skipped-analysis:<key>`. The report never guesses
a metric the analyzer explicitly skipped. Finding titles, details and recommendations are
translated for `lang="zh"`; their codes, severities and `evidence` values stay unchanged.
- The `missed-recall-*` rules read the `missed_recall` block instead of the statistics. One fires
  per cause whose share of `missed_total` reaches `missed_recall_dominant_share`, and only once at
  least `missed_recall_min_misses` misses were observed, so small samples stay silent. When the
  reference is `approximate`, the severity drops one step (`warning` → `info`) and the detail says
  the shares are relative to an approximate reference.
- `missed-recall-evicted-from-candidates` adds *use finer search codes* only when
  `missed_recall.quantization.evaluated` is `true` and `contributor_count` is greater than zero; it
  never asks for reorder, because that evaluated mode already reorders. `missed-recall-topk-cut`
  takes no quantization-contributor branch (the two cannot co-occur): it asks for a precise reorder
  stage, or — when `quantization.reason` is `the search codes are lossless` — for a larger `topk`,
  because the misses are then genuine near-ties at the cut.

### Thresholds

`build_report(thresholds=...)` accepts either a mapping of threshold names to values or an already
built `Thresholds` instance; a mapping may override only some names.

| Threshold | Default | Consumed by |
| --- | --- | --- |
| `low_recall_warning` | 0.90 | `low-recall-base`, `low-recall-query` |
| `low_recall_critical` | 0.70 | `low-recall-base` (severity switch) |
| `quantization_bias_warning` | 0.10 | `quantization-bias` |
| `quantization_inversion_warning` | 0.05 | `quantization-inversion` |
| `deleted_ratio_warning` | 0.20 | `deleted-ratio` |
| `duplicate_ratio_info` | 0.10 | `duplicate-ratio` |
| `average_degree_warning` | 4.0 | `low-average-degree` |
| `isolated_degree_ratio_warning` | 0.05 | `isolated-nodes` |
| `min_max_component_ratio` | 0.99 | `hgraph-components` |
| `missed_recall_dominant_share` | 0.30 | `missed-recall-*` |
| `missed_recall_min_misses` | 10 | `missed-recall-*` |

```python
from pyvsag.analyze import Thresholds, build_report, render_report

report = build_report(stats=stats, thresholds={"low_recall_warning": 0.95})
# equivalent, with every other threshold left at its default:
report = build_report(stats=stats, thresholds=Thresholds(low_recall_warning=0.95))

print(render_report(report, "json"))
```

An unknown threshold name raises `ValueError` listing the valid names, and a non-numeric or
non-finite value raises `TypeError` / `ValueError`, so a typo cannot silently fall back to a
default.

## Typical Use Cases

- **Recall regression triage**: confirm whether a drop is caused by quantization
  (`quantization_*` metrics), graph structure (`connect_components`,
  `proximity_recall_neighbor`), or query-side parameters (`recall_query` vs. `recall_base`).
- **Capacity / health checks**: detect duplicated data (`duplicate_ratio`), disconnected
  components, or excessive deletions.
- **Parameter tuning**: re-run `AnalyzeIndexBySearch` with different `search_parameter` values to
  pick an operating point that balances `recall_query` and `time_cost_query` — without rebuilding
  the index.
- **What-if experiments**: override `--build_parameter` on load to evaluate alternative settings
  for indexes whose parameters are not embedded in the file.

## References

- API: `Index::AnalyzeIndexBySearch` in `include/vsag/index.h`
- Implementations: `src/analyzer/{analyzer,hgraph_analyzer,pyramid_analyzer}.h`
- Tool source: `tools/analyze_index/`
- Python report helpers: `python/pyvsag/analyze/` (`report.py`, `rules.py`, `render.py`)
- Local tool entry point: `tools/analyze_index/README.md`
