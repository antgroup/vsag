<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp
-->

# Dataset Profiling

`profile_dataset` measures the properties of a dense or sparse HDF5 dataset that drive index choice, quantization, recall, and search speed, and writes them to a versioned JSON report and a self-contained HTML report. Run it before you choose an index or quantizer, then confirm the choice with [`eval_performance`](autotune_and_eval.md#evaluation-tool).

| At a glance | Summary |
| --- | --- |
| Tier / Status | Tier 2 — Specialized offline analysis tool |
| Input | Dense or sparse files in the [HDF5 dataset format](autotune_and_eval.md#hdf5-dataset-format) |
| Output | `<stem>.profile.json` and `<stem>.profile.html` |
| Network access | None, unless you configure an AI provider |
| Related | [Index and Quantizer Selection Guide](selection_guide.md), [Automated Tuning and Evaluation](autotune_and_eval.md), [Dataset Profiling: Technical Report](../development/profile_dataset_design.md) |

## When to use it

`profile_dataset` reads vectors, not indexes. To examine an index that is already built, use [index diagnosis](diagnostics.md#index-diagnosis).

| Question | Report sections | Next step |
| --- | --- | --- |
| Is the file valid for the metric and for `eval_performance`? | `input`, `invalid_values`, `norms` | Clean the rows or fix the file layout before you build an index. |
| Can you trust the stored ground truth? | `ground_truth` | Recompute it before you measure recall. |
| How hard is the search problem? | `relative_contrast`, `intrinsic_dimensionality`, `hubness` | Sweep a wider range of `ef_search` or `scan_buckets_count`. |
| Which quantizers are candidates? | `quantization`, `dimensions`, `pca` | Benchmark them with and without `use_reorder`. |
| Do the queries resemble the base vectors? | `cross_split` | Tune with real queries, not with base rows. |
| How should a sparse index be sized? | `terms` | Set `term_id_limit`, then test `doc_prune_ratio`. |

## Quick start

```bash
VSAG_ENABLE_TOOLS=ON make release
./build-release/tools/profile_dataset/profile_dataset \
    --datapath /tmp/data/sift-128-euclidean.hdf5
```

The tool profiles every split in the file (`/train`, `/test`) and writes `sift-128-euclidean.profile.json` and `sift-128-euclidean.profile.html` to the current directory. Open the HTML report in a browser; it needs no server. Progress goes to stderr. The summary on stdout lists the report paths, a digest of the metrics, and the number of observations by severity:

```text
profile_dataset: sift-128-euclidean.hdf5 (dense, metric l2)
  JSON report: sift-128-euclidean.profile.json
  HTML report: sift-128-euclidean.profile.html
  metrics SHA-256: 3c1f...
  observations: 0 critical 1 warning 3 notice 2 info
  AI analysis: disabled
```

- Default builds leave the tools out. With plain CMake, pass `-DENABLE_TOOLS=ON` and keep `ENABLE_CXX11_ABI` at its default, `ON`.
- The binary does not link `libvsag`, so it runs without `LD_LIBRARY_PATH`.

## Supported inputs

| Layout | `type` attribute | What the tool reads |
| --- | --- | --- |
| Dense | `dense` or missing | `/train` and `/test` as `(N, D)` matrices of `float32` or `int8`. It also reads `uint8`, `float64`, and wider integers, and flags them. |
| Sparse | `sparse` | `/train` and `/test` record streams. `/train_offsets` and `/test_offsets`, when present, fix the record count; the tool rejects a stream with more or fewer records. |
| Multi-vector | `multi_vector` | Not supported. The tool exits with an error. |

- **Optional data**: the tool also checks `/neighbors` with `/distances`, `/train_labels` with `/test_labels`, and `/valid_ratios` when the file contains them.
- **Metric**: the `distance` attribute selects it (`euclidean` → `l2`, `ip` → `ip`, `angular` → `cosine`), and `--metric` overrides it. The tool also reads the names `l2` and `cosine`, but flags them because `eval_performance` rejects them.
- **Sparse metrics**: the tool supports `ip` and `cosine`; `eval_performance` accepts only `ip` for sparse files.
- **Compatibility**: `input.eval_compatibility` lists everything that `eval_performance` would reject or misread, such as missing ground truth, `uint8` storage, or label arrays of the wrong length. The report shows each item as a warning.

## Command-line options

| Option | Default | Meaning |
| --- | --- | --- |
| `--datapath`, `-d` | | HDF5 file to profile |
| `--output`, `-o` / `--html` | `<stem>.profile.json` / `<stem>.profile.html` | Report paths; `--no-html` skips the HTML report |
| `--splits` | all present | `train`, `test`, or `train,test` |
| `--metric` | `auto` | `auto`, `l2`, `ip`, or `cosine` |
| `--seed` | `42` | Seed of every sample |
| `--sample-size` | `10000` | Rows sampled per split |
| `--knn-queries`, `--knn-k` | `1000`, `20` | Sampled rows whose exact neighbors are searched in the full split, and neighbors per row |
| `--pair-count` | `100000` | Random row pairs for the pairwise-distance distribution |
| `--clusters` | `16` | Number of k-means clusters; `0` skips clustering |
| `--pca-max-dim` | `2048` | Highest dimensionality for which PCA runs |
| `--near-duplicate-threshold` | `0.01` | Near-duplicate distance as a fraction of the median pairwise distance |
| `--disable` | | Sections to skip: `duplicates`, `knn`, `pca`, `clustering`, `hubness`, `quantization`, `ground_truth`, `labels` |
| `--duplicate-memory-mb` | `4096` | Memory budget for duplicate detection (24 bytes per row); above it, only the sample is checked |
| `--threads`, `--chunk-mb` | all cores, `64` | Worker threads (at most 4096) and I/O chunk size; neither changes a result |
| `--from-profile` | | Start from a saved JSON report: render the HTML again or run the AI step without reading the dataset |

With `--from-profile`, a saved AI analysis is kept unless you request a new one, and `--output` writes a copy of the report. Run `profile_dataset --help` for the complete list.

## Read the report

### Sections

| Section | Content |
| --- | --- |
| `schema`, `schema_version`, `generator` | `vsag.dataset_profile`, layout version `1.0`, and the VSAG version of the build |
| `input` | File name and size, vector type, attributes, HDF5 datasets, `eval_compatibility`, and warnings |
| `config` | Every option that can change a value, the metric in use, and where it came from |
| `splits.train`, `splits.test` | The metrics of each split; see [Metric reference](#metric-reference) |
| `cross_split` | Queries (`test`) compared with base vectors (`train`) |
| `ground_truth`, `labels` | Checks of the stored neighbors and distances; label and filter statistics |
| `signals` | Rule-based observations |
| `determinism` | `metrics_sha256`, a digest of every section except `run` and `ai_analysis` |
| `run` | Start time, duration, threads, chunk size, and peak memory |
| `ai_analysis` | Result of the optional AI step, present only when it ran |

### Scope and samples

Every metric section states its `definition` and its `scope`: `full` covers the whole split, `sample` covers a sample, and `mixed` combines both and marks each field. Sampled sections add a `sample` object with the method, the split size (`population`), the number of sampled and valid rows, and the number of rows that the analysis used (`used_rows`). Histograms count the values `below` and `above` the plotted range; summaries always cover every value.

### Rule-based observations

`signals` lists the observations that fixed rules raise. Each one records its severity, its rule, and the report keys it cites. No AI provider is involved. Examples:

| Observation | Rule | Severity |
| --- | --- | --- |
| NaN or infinite values | `invalid_values.total > 0` | `critical` |
| Ground truth does not match the data | `ground_truth.distance_recall_at_k < 0.99` | `critical` |
| Exact duplicates | `duplicates.duplicate_ratio > 0` | `info`; `warning` above 1% |
| Low relative contrast | `relative_contrast.summary.p50 < 2` | `notice`; `warning` below 1.5 |
| Hubs | `hubness.skewness > 1` | `notice` |
| Variance in few components | `pca.components_for_variance.90 <= 0.25 * dim` | `info` |
| Recall loss of 8-bit codes | `quantization.schemes.sq8.recall_at_k < 0.95` | `notice` |
| Queries differ from the base | Norm KS statistic above 0.1, or out-of-distribution ratio above 0.1 | `warning` |
| Few terms hold most postings | `terms.top_1pct_terms_posting_share > 0.5` | `notice` |

## Metric reference

Distances follow VSAG's [metric semantics](../guide/core_concepts.md#metric-semantics): `l2` is squared L2, `ip` is `1 - <x, y>`, and `cosine` is `1 - cos(x, y)`. Intrinsic dimensionality, relative contrast, and near duplicates need a true metric. They use the *geometric* distance instead: Euclidean distance, or for `cosine` the chord distance between normalized rows.

### Dense splits

| Key | Scope | Definition | Why it matters |
| --- | --- | --- | --- |
| `basic` | full | Rows, dimensionality, and element type | Memory use and `dtype` choice |
| `invalid_values` | full | NaN and infinite coordinates, and the rows that contain them | Distances to such rows are undefined, so norm and distance metrics leave them out |
| `norms` | full | L2 norm of every valid row: summary, histogram, coefficient of variation, `unit_norm_ratio`, zero rows, outliers | On unit-norm data, `l2`, `ip`, and `cosine` rank neighbors alike; spread-out norms bias `ip` |
| `values` | full | Distribution of all finite coordinates, and the share beyond 6 standard deviations of their dimension | How well a scalar quantizer uses its range |
| `dimensions` | full | Mean, standard deviation, range, zero ratio, skewness, and kurtosis of each dimension, plus a summary over all dimensions | Dead dimensions; per-dimension `sq8` against single-range `sq8_uniform` |
| `sparsity` | full | Exact zeros, all-zero rows, and non-zeros per row | Whether a sparse representation fits better |
| `duplicates` | full | Rows with identical values, with example row ids | Wasted memory; top-k lists filled with copies |
| `pairwise_distances` | sample | Distances and cosine similarity of random row pairs; `concentration_ratio` is the standard deviation divided by the mean | Concentrated distances make neighbors hard to separate |
| `nearest_neighbors` | sample against full | Exact neighbors of sampled rows in the full split: first and k-th distance, exact duplicates, near duplicates, isolated rows | Range-search radii, duplicates, and rows that a graph connects poorly |
| `intrinsic_dimensionality` | sample | Levina-Bickel estimate (LID) from the k nearest distances, and TwoNN estimate from the first two | A high LID needs more candidates per query |
| `relative_contrast` | sample | Mean distance to sampled rows divided by the first-neighbor distance | Low contrast means a harder search and a larger `ef_search` |
| `hubness` | sample | How often each sampled row appears in the neighbor lists of the others: skewness, share of rows that never appear, share of the top 1% | Hubs attract graph traversal; rows that never appear are hard to reach |
| `anisotropy` | mixed | Mean pairwise cosine, norm of the mean vector relative to the mean norm, share of the first principal component | Rows in a narrow cone compress cosine distances |
| `pca` | sample | Explained variance, components needed for 50% to 99% of the variance, effective rank, participation ratio | Whether a `pca` stage in `tq_chain` is a candidate |
| `clustering` | sample | k-means cluster sizes, imbalance, and silhouette | Whether coarse partitions such as IVF buckets will balance |
| `projection` | sample | 2-D PCA coordinates of sampled rows | Feeds the scatter plot in the HTML report |
| `quantization` | sample | Recall and reconstruction error of six [simulated quantizers](#simulated-quantization) | Which codes need `use_reorder` |

- **Unit norm**: `unit_norm_ratio` is the share of rows whose norm is within 1e-3 of 1.
- **Duplicates**: the tool treats `-0.0` and `0.0` as equal and all NaN values as one value, and it compares rows by a 128-bit hash.
- **Outliers and isolated rows**: a norm outlier lies more than three interquartile ranges outside the quartiles. A row is isolated when its first-neighbor distance is that far above the upper quartile.

### Simulated quantization

`quantization` encodes sampled base rows as `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, and `sq4_uniform`, searches them with sampled queries, and compares the results with exact search on the same rows. It reports recall@k, the mean relative reconstruction error, and the bytes per vector, including metadata and alignment.

- The simulation follows VSAG's training ranges and encoding. `sq8` and `sq4` use one range per dimension; `sq8_uniform` and `sq4_uniform` use a single range for all dimensions.
- As in VSAG, queries are encoded too for `fp16`, `bf16`, and the uniform quantizers. For `sq8` and `sq4`, queries keep full precision.
- The search is exhaustive, so the recall shows the loss from the codes alone, without the loss of a graph or of IVF buckets. Confirm it with [`eval_performance`](autotune_and_eval.md#evaluation-tool).

### Sparse splits

| Key | Scope | Definition |
| --- | --- | --- |
| `basic` | full | Records, stored entries, stream size, `max_nonzeros` (the `dim` that `eval_performance` derives), presence of offsets, and records with unsorted or repeated ids |
| `invalid_values`, `norms`, `values` | full | As for dense data, over the stored values; `values` also counts negative values and explicit zeros |
| `sparsity` | full | Empty records, stored entries per record, and density over the id space |
| `terms` | full | Term ids, postings, document frequencies, and the effect of document pruning |
| `duplicates` | full | Records with identical ids and values |
| `pairwise_distances` | sample | Distance and cosine similarity of random pairs, and the share of pairs without a common term |
| `nearest_neighbors` | sample against full | Exact neighbors of sampled records in the full split |
| `hubness` | sample | As for dense data |

- **Term ids**: `terms.min_term_id_limit` is the smallest `term_id_limit` that fits the data. A low `terms.term_id_density` makes `remap_term_ids` a candidate.
- **Posting lists**: the document-frequency summary, the Zipf exponent, the Gini coefficient, and the posting share of the top 1% of terms show whether a few long lists dominate the work.
- **Pruning**: `terms.doc_prune_retained_term_fraction` is the mean share of a record's terms that remain with a `doc_prune_ratio` of 0.1, 0.2, 0.3, and 0.5.
- **Neighbors without a common term**: their distance is exactly 1. They rank in row order, ahead of records with a negative inner product. `nearest_neighbors.queries_with_fewer_than_k_overlaps` counts the queries that share terms with fewer than k records.
- **Excluded records**: neighbor metrics leave out records with non-finite values or repeated term ids.

### Queries, ground truth, and labels

| Key | Scope | Definition |
| --- | --- | --- |
| `cross_split.norm_ks_statistic` | full | Two-sample Kolmogorov-Smirnov statistic of the train and test norms |
| `cross_split.standardized_mean_shift` | full | Dense only: shift of each dimension's mean, in train standard deviations. `shifted_constant_dimensions` counts dimensions that are constant in train but have another mean in test. |
| `cross_split.out_of_distribution_ratio` | sample | Share of sampled queries whose nearest train row is farther away than the 95th percentile of nearest-neighbor distances within train |
| `cross_split.query_term_coverage`, `postings_per_query`, `nonzeros_ks_statistic` | sample / full | Sparse only: query terms that occur in train, postings that an exhaustive scan reads, and the Kolmogorov-Smirnov statistic of the entry counts |
| `ground_truth` | sample | Stored neighbors and distances of sampled queries compared with recomputed exact neighbors |
| `labels` | full | Label counts, share of the largest label, entropy, filter selectivity per query, queries whose label no base row has, and a summary of `/valid_ratios` |

- **Recall**: `ground_truth.id_recall_at_k` compares ids. `ground_truth.distance_recall_at_k` counts the distinct stored ids whose recomputed distance is within the exact k-th distance, so ties are not errors.
- **Defects**: the section counts repeated ids, ids outside `/train`, non-finite distances, and rows that are not sorted by distance.
- **Distance convention**: `ground_truth.best_matching_distance_convention` names the formula that fits the stored distances best, for example `sqrt(L2Sqr)` or squared L2 for `euclidean`.
- **Label-filtered ground truth**: when the file has both label arrays, the tool also searches each query among the rows with its label, as the `knn_filter` mode of `eval_performance` does. `search_scope` names the search that the stored neighbors match better, and `scope_distance_recall` gives the score of both.

## Reproducibility, sampling, and memory

- **Same input, same metrics**: the same file, options, and seed give the same metrics for any `--threads` and `--chunk-mb`. Compare `determinism.metrics_sha256` to check two runs.
- **Sampling**: rows are drawn uniformly without replacement and put in a seeded random order. Each analysis uses the first rows of that order, so every subset is a uniform sample too. A seed selects the same rows with any compiler and on any platform.
- **Time**: the tool reads each split twice. The exact neighbor search takes most of the time on large files; reduce `--knn-queries` to shorten it.
- **Memory**: for dense data, the tool keeps 13 bytes per row, plus 16 bytes per row for duplicate detection (24 while it groups them). The options bound all sample-based work, and the tool never builds an `N x N` distance matrix.

To check this on a public [ann-benchmarks](https://github.com/erikbern/ann-benchmarks) dataset (`scripts/download_annbench_datasets.sh` downloads several):

```bash
mkdir -p /tmp/data
wget http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5 \
    -O /tmp/data/fashion-mnist-784-euclidean.hdf5
./build-release/tools/profile_dataset/profile_dataset \
    -d /tmp/data/fashion-mnist-784-euclidean.hdf5 -o run1.json --html run1.html
./build-release/tools/profile_dataset/profile_dataset \
    -d /tmp/data/fashion-mnist-784-euclidean.hdf5 -o run2.json --no-html --threads 3 --chunk-mb 8
```

Both runs print the same `metrics SHA-256`, and the two JSON files differ only in the `run` section. Another `--seed` changes the sampled sections, while `norms`, `dimensions`, and the other full-split sections stay the same.

## HTML report

The HTML report is one file with inline styles, charts, and a small script. Its content security policy blocks every network request and runs only the page's own script.

- The overview shows headline numbers and the rule-based observations.
- Each split has its own tab, with charts for dense or sparse data.
- Further tabs cover queries against base vectors, ground truth, labels, and the AI analysis.
- The configuration tab has a searchable index of every metric and a button that downloads the JSON report.

Every chart shows its metric key, its definition, and its coverage: `N = ...` for the full split, or `n = ... of ...` with the seed for a sample. Histograms can switch to a log scale. Evidence links lead from an observation to the chart that supports it.

## AI-assisted interpretation

An AI provider can turn the aggregate metrics into findings and into hypotheses to benchmark. The step is off by default and runs only when you configure a provider. The tool writes the deterministic reports before it sends a request, so a failed request does not affect them.

### Configure a provider

| Option | Environment variable | Default | Meaning |
| --- | --- | --- | --- |
| `--ai-provider` | `VSAG_PROFILE_AI_PROVIDER` | `none` | `openai` for the OpenAI API and any compatible chat-completions server, or `anthropic` for the Messages API |
| `--ai-endpoint` | `VSAG_PROFILE_AI_ENDPOINT` | provider default | Base URL, for example `https://api.openai.com/v1`; a URL that ends in `/chat/completions` is used as is |
| `--ai-model` | `VSAG_PROFILE_AI_MODEL` | | Model name; required |
| `--ai-api-key-env` | | `VSAG_PROFILE_AI_API_KEY` | Name of the environment variable that holds the key |
| `--ai-auth-header` | | `Authorization` | Header for the key. `Authorization` sends `Bearer <key>`; any other name, such as `api-key` for Azure OpenAI, sends the key alone. |
| `--ai-language` | `VSAG_PROFILE_AI_LANGUAGE` | `en` | Language of the generated text: `en` or `zh` |
| `--ai-max-tokens` | | `8192` | Output limit of one reply; it includes the thinking of models that think before they answer |
| `--ai-timeout` | | `300` | Time limit of one attempt in seconds, at most 3600 |
| `--ai-retries` | | `1` | Retries after network errors, HTTP 429, and HTTP 5xx, at most 10 |
| `--ai-dry-run`, `--ai-request-out` | | | Build the request without sending it, and save its body to a file |
| `--ai-output` | | | Also write the `ai_analysis` section to a separate file |
| `--ai-required` | | off | Exit with code 3 when the AI step fails; needs `--ai-provider` |

```bash
# OpenAI, or a compatible service with --ai-endpoint
export VSAG_PROFILE_AI_API_KEY=...        # never pass the key as an argument
./build-release/tools/profile_dataset/profile_dataset -d /tmp/data/sift-128-euclidean.hdf5 \
    --ai-provider openai --ai-model gpt-5.4-mini

# A local model served by Ollama: no key, and no data leaves the machine
./build-release/tools/profile_dataset/profile_dataset -d /tmp/data/sift-128-euclidean.hdf5 \
    --ai-provider openai --ai-endpoint http://127.0.0.1:11434/v1 --ai-model qwen2.5:7b

# Review exactly what would be sent, without sending it
./build-release/tools/profile_dataset/profile_dataset -d /tmp/data/sift-128-euclidean.hdf5 \
    --ai-provider openai --ai-dry-run --ai-request-out request.json

# Interpret a saved report in Chinese, without reading the dataset again
./build-release/tools/profile_dataset/profile_dataset --from-profile sift-128-euclidean.profile.json \
    --ai-provider anthropic --ai-model claude-sonnet-5-5 --ai-language zh
```

- **API keys**: the tool reads the key only from the environment variable that `--ai-api-key-env` names. No option takes a key, so it does not reach the shell history or the process list. The key is sent only in the request header and is removed from every message and report.
- **Endpoints**: the tool checks the URL before it starts to profile. Write an IPv6 address in brackets (`http://[::1]:8000/v1`). An `https://` endpoint needs OpenSSL 3 at build time (`apt install libssl-dev`); without it, the tool reports that only `http://` works.
- **Azure OpenAI**: use the v1 endpoint, `https://<resource>.openai.azure.com/openai/v1`. Dated API versions before `2024-09-01-preview` do not accept `max_completion_tokens`, the field in which the tool sends the output limit.
- **Proxies**: the tool honors `HTTPS_PROXY`, `HTTP_PROXY`, and `NO_PROXY`. A proxy must be an `http://` URL; any other value stops the request with an error. Loopback endpoints never use a proxy.
- **Time limit**: all attempts and the delays between them end within (retries + 1) x timeout, which is 10 minutes with the defaults. An invalid endpoint or proxy setting is not retried.

### What is sent

- **Sent**: an allow list of aggregate metrics (summaries, ratios, counts, short spectra), the rule-based observations, the metric, and the sampling configuration.
- **Never sent**: vectors, sampled rows, row ids, PCA coordinates, per-dimension arrays, histograms, term ids, label values, file paths, and credentials.
- **File name**: sent only with `--ai-include-file-name`.
- **Size**: at most 48 KiB, whatever the number of rows. When the metrics exceed this limit, the tool drops percentiles, sample details, and spectra first; `evidence_dropped_keys` counts the dropped keys.

`--ai-dry-run` shows the exact request. The report records its hash (`request_sha256`) and `raw_vectors_sent: false`.

### How replies are checked

The model must answer with one JSON object that holds a summary, findings, recommendations, uncertainties, and additional measurements. The tool rejects an item when its evidence is missing or was not part of the request, when a field is invalid, or when it presents a setting as guaranteed or optimal. `ai_analysis.rejected_items` lists the rejected items.

| `ai_analysis.status` | Meaning |
| --- | --- |
| `ok` | At least one finding or recommendation passed the checks |
| `invalid_response` | The reply is malformed or incomplete, the model declined the request, or no item is valid |
| `failed` | A setting is invalid, or the provider is unreachable, returned an error, or sent more than 1 MiB |
| `dry_run` | The request was built but not sent |

When the step fails, the tool prints a warning and exits with code 0, or with code 3 if you set `--ai-required`. The HTML report escapes all model output.

### Validate a recommendation

Treat every recommendation as a hypothesis:

1. Follow its evidence links in the HTML report. If a sampled metric is close to a threshold, repeat the run with a larger `--sample-size`.
2. Turn the hypothesis into an [`eval_performance`](autotune_and_eval.md#evaluation-tool) comparison with a baseline, for example `sq8` with and without `use_reorder`, or `sq8` against `"rom, sq8_uniform"` in a `tq_chain`.
3. Tune `ef_search` or `scan_buckets_count` for each candidate, and compare latency and QPS at the same recall with the real queries of the dataset.
4. Keep the change only if the benchmark confirms it. Store the profile's `metrics_sha256` and the benchmark configuration with the result.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | The reports were written; warnings about the AI step, if any, were printed |
| `1` | Invalid options or an invalid input file |
| `3` | `--ai-required` was set and the AI step failed; the reports were still written |

## Common pitfalls

- **Sampled values are estimates.** Check `used_rows` before you compare two datasets, and increase `--sample-size` when a value decides between two options.
- **Simulated recall is not index recall.** It leaves out the graph, the buckets, and reordering.
- **LID and TwoNN can disagree.** TwoNN reads only the first two neighbors, while LID reads all k. Both assume that the data is locally uniform.
- **Reports contain data derived from rows**, such as example row ids and 2-D coordinates. Share them with the same care as the dataset.
- **Sparse data has fewer metrics.** Intrinsic dimensionality, relative contrast, PCA, clustering, and simulated quantization are available only for dense data.
- **AI text can be wrong even after the checks.** It suggests what to benchmark; it does not decide.

## Next steps

- Choose an index and a quantizer with the [Index and Quantizer Selection Guide](selection_guide.md).
- Benchmark and tune the candidates with [Automated Tuning and Evaluation](autotune_and_eval.md).
- Read how the metrics are computed and validated in the [technical report](../development/profile_dataset_design.md).
