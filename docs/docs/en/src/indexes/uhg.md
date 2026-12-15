# UHG

UHG (Unified Hybrid Graph) retrieves paired dense and sparse representations under a query-specific weight. Create it with `Factory::CreateIndex("uhg", parameters)` and provide both `Float32Vectors` and `SparseVectors` in the same Dataset. Both representations share the external document IDs.

The returned distance is `alpha * (1 - dense_dot) + (1 - alpha) * (1 - sparse_dot)`. Smaller distances rank first. Normalize dense embeddings before ingestion if cosine-equivalent dense distances are desired; the index does not normalize either representation or calibrate their score scales.

## Construction

```json
{
  "dtype": "float32",
  "metric_type": "ip",
  "dim": 1024,
  "index_param": {
    "max_degree": 64,
    "neighbors_per_alpha": 32,
    "construction_candidates": 200,
    "alpha_intervals": 10,
    "hgraph": {"max_degree": 64, "ef_construction": 200},
    "sindi": {"term_id_limit": 500000, "window_size": 50000}
  }
}
```

HGraph and SINDI generate candidate pools offline. For every document, UHG merges the candidates, evaluates their exact component distances, by default selects the best `neighbors_per_alpha` neighbors at each weight `a / alpha_intervals` for `a=0,...,alpha_intervals`, and retains at most `max_degree` neighbors with the highest selection frequencies. Frequency ties are resolved by external ID. Each guide retrieves up to `construction_candidates + 1` documents, including the center if returned. The graph remains fixed across query weights.

Set `index_param.alpha_sampling` to `legal_interval` for interval-based construction. Each node retains up to four witnesses. The sparse and dense nearest neighbors come first, followed by candidates from the leading Pareto layers. A witness blocks a candidate only where it is itself legal and both alternative distances are strictly smaller. The default 11 weights include 0 and 1, up to four interior samples for intervals shorter than 0.1, and samples in the largest remaining gaps within legal segments. With the default budget of 64 edges, the graph retains the witnesses, one targeted candidate per narrow sample if it reaches the top 32, and the best four at each sample. Remaining neighbors are selected by interval-weighted votes. Smaller degrees or larger sampling budgets limit these reservations. Intervals are temporary build data. Searches traverse ordinary adjacency lists. Load with the same sampling mode and use `uniform` for older archives.

With `alpha_sampling="grid_rng"`, greedy RNG pruning runs independently at the 21 weights `k/20` for `k=0,…,20` over each node’s deduplicated dual-guide pool. Every distinct selected neighbor has one 32-bit ID and one 32-bit mask in the v4 archive. Bit `k` marks membership at weight `k/20`. The union has no degree cap. During search, routing uses the nearest grid weight and rounds a midpoint to the higher slot. Distance scoring continues to use the original query weight.

With `candidate_search="reverse"`, construction freezes all dual-guide pools. If u nominates v and v has yet to nominate u, u becomes an additional candidate at v. Each pool accepts up to `construction_candidates` new proposals, favoring sources with fewer incoming nominations and breaking ties by internal ID. At most three times the per-guide budget enter the 21 independent RNG passes. Only edges surviving a pass are active in that slot. This option temporarily stores all candidate IDs and can increase degree and query cost. Rebuild the graph and select the same mode on load.

Set `alpha_sampling` to `exact_rng` to build a directed RNG over the deduplicated dual-guide candidates for each node. For a fixed query weight, process candidates by increasing hybrid distance from the center. A previously retained neighbor blocks a candidate only if both its distance from the center and its distance to the candidate are strictly smaller than the center-to-candidate distance. The builder tracks where these comparisons change across the entire weight range. Each physical neighbor ID is stored once with all its active intervals, including isolated weights. The query checks the edge before marking the neighbor visited. The candidate pool limits the reference graph. The voting parameters `max_degree`, `neighbors_per_alpha`, and `alpha_intervals` do not truncate exact RNG rows. New interval archives use format v3. Existing uniform and legal archives retain their original formats.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `candidate_search` | `dual_guide` | With `legal_weighted`, set this to `pareto` to search multiple Pareto layers on the initial dual-guide graph before selecting positive-weight edges. Use the build setting when loading the index. With `grid_rng` or `grid_cng`, use `reverse` to propose additional candidates before pruning. |
| `grid_rng_candidates_per_alpha` | 0 | Both `grid_rng` and `grid_cng` accept a positive rank cutoff. At each weight, keep the closest candidates including all ties at the cutoff before RNG pruning. Zero includes the entire pool. The output degree remains uncapped. |
| `cng_alpha_slots` | 21 | Number of hybrid weights for `grid_cng`, either 8 or 21, including 0 and 1 |
| `cng_alpha_r` | `[1,1.01,1.02,1.05,1.10]` | Strictly increasing array of 1–32 pruning coefficients in [1, 2), up to six fractional digits |
| `cng_target_degree` | 18 | Positive soft target for each node and hybrid weight. Does not cap degree |
| `cng_tau` | 0 | Finite nonnegative pruning margin in distance units |
| `cng_alpha_r_by_slot` | omitted | Optional array of `cng_alpha_slots` coefficients drawn from `cng_alpha_r`, in ascending hybrid weight order. Overrides automatic selection |
| `max_degree` | 64 | Maximum UHG outgoing degree for voting modes |
| `neighbors_per_alpha` | 32 | Neighbors selected per sampled weight |
| `construction_candidates` | 200 | Candidate count per guide, excluding the center allowance; must be at least `neighbors_per_alpha` for voting modes |
| `alpha_intervals` | 10 | Number of samples minus one for voting modes, in the range 1–1000. |
| `alpha_sampling` | `uniform` | `uniform` and `legal_positions` use the same Top-k frequency vote over the full candidate pool. Their weights are respectively evenly spaced and derived from per-node legal intervals. `legal_interval` also uses interval-based edge selection. `legal_weighted` ranks the legal Top-k at each sample, sums their interval-overlap weights and selects up to `max_degree` positive-weight edges. Equal weights use ascending external label. `exact_rng` stores the per-weight greedy RNG neighbors with their active intervals. `grid_rng` uses 21 weights for RNG pruning. `grid_cng` uses 8 or 21 weights for Alpha-CNG pruning. |
| `hgraph` | `{}` | Dense guide options: `max_degree`, `ef_construction`, `build_thread_count` |
| `sindi` | `{"window_size":50000}` | Sparse guide options: `term_id_limit`, `window_size`, `remap_term_ids` |

HGraph and SINDI remain guide indexes. UHG additionally stores FP32 dense and sparse forward vectors for batched graph distances, trading storage for avoiding per-node public API calls and inverted-list point lookups. It also stores adjacency lists and sparse norms. Exact FP32 component distances are required: HGraph uses `base_quantization_type="fp32"`, SINDI uses `use_quantization=false` and `doc_prune_ratio=0`, and both use `use_reorder=false`. Conflicting values are rejected.

With `"alpha_sampling":"legal_weighted","candidate_search":"pareto"`, a second build pass starts from each node's initial neighbors and expands the shallowest Pareto layer with unexplored adjacency lists. Neighbors of neighbors can enter the pool. Each node retains at most `min(node count − 1, 2 × construction_candidates)` candidates for the same interval-weighted edge selection. The second pass reads a frozen graph and needs space for two sets of adjacency lists during construction. Only the final graph is serialized.

### Two-dimensional Alpha-CNG

Choose `alpha_sampling="grid_cng"` to select the pruning coefficient independently at every node and each hybrid weight `k/(cng_alpha_slots−1)`. The following settings go inside `index_param`. Only this mode accepts the `cng_*` options.

```json
{
  "alpha_sampling": "grid_cng",
  "cng_alpha_slots": 8,
  "candidate_search": "reverse",
  "construction_candidates": 100,
  "grid_rng_candidates_per_alpha": 150,
  "cng_alpha_r": [1, 1.01, 1.02, 1.05, 1.10],
  "cng_target_degree": 18,
  "cng_tau": 0
}
```

Candidate selection uses the same guide pools, optional reverse proposals and per-weight candidate rank cutoff as `grid_rng`. Neighbors at the same distance from the center cannot occlude one another. For a candidate v at distance X from the center, let Y be the hybrid distance between v and a strictly nearer, already retained neighbor. That neighbor blocks v if `X − Y − 2τ > (r − 1)(|Y| + τ)`. For nonnegative Y this is the Alpha-CNG predicate. With negative 1−IP distances the absolute value keeps the pruning margin nondecreasing in r.

A temporary bit per r tracks independent greedy selections in a shared pass. The first coefficient reaching the target wins. When none does, use the highest resulting degree, resolving ties by the smallest coefficient. Each selected row is kept in full. A fixed per-slot schedule evaluates just the requested coefficient. On the default 21-slot grid with `cng_alpha_r=[1]` and `cng_tau=0`, the same pools yield the original grid RNG masks.

The 21-slot v4 format stores a 32-bit ID and a 32-bit mask per physical neighbor, with 21 bits in use. The 8-slot v5 format stores a 64-bit degree, contiguous 32-bit neighbor IDs and an equal number of 8-bit masks. A row of degree d takes `8 + 5d` bytes. Each neighbor appears once, even for disjoint sets of active slots. Bit k enables traversal at `k/7`.

Search uses the nearest slot and rounds midpoint ties up. For example, α=0.5 uses edges at 4/7 and scores vectors at 0.5. The 8-slot search prefetches masks and IDs for the head of the pending heap. On supported x86-64 CPUs, AVX-512BW checks up to 64 edges per block and AVX2 checks 32 edges at a time with tail handling. Other systems have a scalar fallback. Both layouts share dense batch scoring and sparse forward vector prefetching.

Changing these build options requires rebuilding the graph and loading it with matching settings. The offline benchmark reports how often each coefficient was selected at every weight in `metadata.json` under `grid_cng_histogram`.

## Search

```cpp
auto index = vsag::Factory::CreateIndex("uhg", build_parameters).value();
auto base = vsag::Dataset::Make()
                ->Owner(false)
                ->NumElements(count)
                ->Dim(1024)
                ->Ids(ids)
                ->Float32Vectors(dense_vectors)
                ->SparseVectors(sparse_vectors);
auto built = index->Build(base);
if (!built.has_value()) {
    throw std::runtime_error(built.error().message);
}
auto query = vsag::Dataset::Make()
                 ->Owner(false)
                 ->NumElements(1)
                 ->Dim(1024)
                 ->Float32Vectors(query_dense)
                 ->SparseVectors(&query_sparse);
auto result = index->KnnSearch(query, 10, R"({
    "uhg": {
        "alpha": 0.3,
        "ef_search": 300,
        "entry_points": 8,
        "guide_ef_search": 100,
        "use_pruning": true,
        "pruning_scale": 1.0
    }
})");
```

By default, UHG uses SINDI when `alpha <= 0.5` and the query has a nonempty sparse vector. Otherwise it uses HGraph. If no guide entry is available, traversal starts from the first vertex.

Set `sparse_entry_points` to choose guide quotas independently of the query weight. This example targets 602 distinct seeds, 450 from SINDI and 152 from HGraph. Each enabled guide returns up to 602 candidates. UHG interleaves the ranked lists in proportion to their quotas and skips duplicate IDs within the current list. If one list runs out, the other enabled guide fills the remaining slots when possible. For smaller datasets the budgets scale down proportionally. Empty sparse queries still use HGraph only.

```json
{
  "uhg": {
    "alpha": 0.5,
    "entry_points": 602,
    "sparse_entry_points": 450,
    "guide_ef_search": 602,
    "ef_search": 602
  }
}
```

Explicit quotas allow `entry_points` to exceed `ef_search`. UHG scores every distinct seed with the original hybrid distance before limiting the beam. Changing guide quotas leaves the stored graph untouched. A `grid_rng` or `grid_cng` search still expands only edges active in the selected weight slot.

You can reduce the work of each guide independently. For 301 seeds per guide, setting `dense_guide_ef_search=365` requests 365 HGraph candidates on the first pass, leaving 64 extra candidates for duplicates. Setting `sindi_query_prune_ratio=0.5` keeps the highest-weight half of the sparse query terms, with at least one term for a nonempty query. Both settings may affect entry coverage and recall. UHG still computes hybrid distances with the complete query.

Use `sindi_term_retain_threshold=T` to limit the initial SINDI lookup. For W windows and a positive T, the guide reads at most the first `max(1, floor(T / W))` postings in descending weight order per retained term per nonempty window. The remainder is discarded. When T is smaller than W, the total can exceed T. This limit and query term pruning are independent. Both leave the full vectors available for hybrid scoring.

For lower recall targets, tune the seed count and `max_graph_expansions` separately on a validation set. The latter counts nodes actually expanded. With a limit of 0 and at least k candidates, UHG returns the top k seeds by hybrid score. Traversal may continue until k candidates are available. Filtered searches ignore this limit. Smaller budgets may reduce recall. These search settings require no index rebuild.

When deduplication leaves too few candidates, a shortened HGraph search can retry once with the full seed budget. A pruned SINDI search can retry once with both query term pruning and posting truncation disabled. Retries preserve selected seeds and skip duplicate IDs.

With `rerank_entries=true`, UHG scores each guide’s candidates with the full query and current hybrid weight. It sorts the lists independently, including any replacement list from a retry, then interleaves them with the same quotas and skips duplicates. UHG marks only selected seeds as visited and reuses their scores. Traversal can still discover the other candidates. Reranking adds scoring and sorting work and can affect entry coverage and recall.

| Query parameter | Default | Meaning |
| --- | --- | --- |
| `alpha` | 0.5 | Dense weight in [0,1], independently chosen per query |
| `ef_search` | 100 | Traversal beam size; must be at least requested k |
| `entry_points` | 8 | Target number of distinct seeds, capped by the beam width when quotas are omitted |
| `sparse_entry_points` | omitted | Integer SINDI quota from 0 through `entry_points`. HGraph provides the rest |
| `guide_ef_search` | 100 | SINDI candidate budget and default HGraph beam, raised to at least the entry count |
| `dense_guide_ef_search` | omitted | Initial HGraph beam, an integer from 1 to 1000000, raised to at least the dense quota |
| `sindi_query_prune_ratio` | 0 | Fraction of query terms to prune in the SINDI guide, in [0, 1) |
| `sindi_term_retain_threshold` | 0 | Nonnegative integer budget for postings per term. Zero disables this limit |
| `max_graph_expansions` | omitted | Nonnegative expansion budget enforced once k candidates are available. Omit for normal termination |
| `rerank_entries` | false | Boolean. Rank each guide’s candidates by full hybrid distance before selecting seeds |
| `sparse_prefetch` | true | For hybrid scores, prefetch in-memory sparse locations before dense scoring and prefetch surviving records four positions ahead. Set to false to disable both hints. |
| `use_pruning` | true | Enable dense-first sparse-distance pruning |
| `pruning_scale` | 1.0 | Gamma in [0,1]; 1 uses the Cauchy–Schwarz lower bound; smaller values are heuristic and may reduce recall |

The pruning estimate is `alpha * dense_distance + (1-alpha) * (1-gamma*query_sparse_norm*document_sparse_norm)`. A float32 rounding margin is applied before pruning. Exact sparse evaluation is skipped only after the traversal beam is full and this estimate exceeds its worst distance. At alpha=0, dense distance calculation is skipped; at alpha=1, sparse distance calculation is skipped. Setting `use_pruning=false` disables this estimate test.

## Supported operations and limits

This implementation supports Build on an empty index, single-query KNN, external-ID filters, concurrent reads, ID export, memory usage, and BinarySet/stream/ReaderSet serialization. Load with the same construction parameters and dimension. Build and load publish state only after the complete operation succeeds. It does not support Add, Remove, UpdateId/UpdateVector, range search, quantized vectors, extra info, or attribute filters.

Base sparse vectors must be nonempty, with strictly increasing unique term IDs and finite nonnegative FP32 values. Empty sparse queries are accepted. Dense values must be finite. Base IDs must be unique and cannot be -1. Filtering keeps excluded vertices available for traversal, but highly selective filters may return fewer than k matches; increasing `ef_search` can improve coverage.

Recall depends on the offline candidate pool, graph degree, query beam, and pruning scale. No full-dataset exact-search fallback is used. The paper's reported speedups are not performance guarantees for this implementation; benchmark with paired embeddings and exact hybrid ground truth for the query weights used in production.

## MS MARCO comparison benchmark

The standalone `tools/uhg_benchmark` executable compares production UHG search with equal-budget HGraph + SINDI retrieval. Each route retrieves 100, 150, 200, 300, or 500 candidates. The baseline unions the returned IDs, calculates both exact component distances for every candidate, and reranks the union to top-100. Timings include retrieval, deduplication, and complete reranking. UHG uses beam widths 100, 200, 300, 500, and 1000, with equally many guide entries and pruning scale 0.3. Both methods use unpruned sparse queries.

```sh
cmake -S tools/uhg_benchmark -B build-uhg-benchmark \
  -DVSAG_BUILD="$PWD/build-release" -DVSAG_DEPS="$PWD/build-release/_deps"
cmake --build build-uhg-benchmark --parallel 8
OPENBLAS_NUM_THREADS=64 OMP_NUM_THREADS=64 \
  build-uhg-benchmark/uhg_benchmark \
  /data/datasets/msmarco-1024-8m-ip.hdf5 /data/results/uhg-msmarco-full 0 0 64 3
```

Build VSAG in release mode first. The benchmark additionally requires HDF5, BLAS, and OpenMP development libraries. `VSAG_DEPS` points to extracted VSAG dependency sources. The final arguments select maximum base count, maximum query count (0 means all), offline build threads, and measurement repetitions. Search runs sequentially on one thread. Fixed weights are 0.3, 0.5, and 0.7; the fourth scenario assigns those three weights approximately equally to queries and shuffles them with seed 42.

Ground truth exhaustively scores the entire selected base using FP32 dense/sparse inner products and double precision weighted scores. Recall@100 measures overlap with these exact hybrid neighbors, rather than MS MARCO relevance judgments. Index archives and ground truth are cached in the output directory. Use a new directory when changing data or parameters.

Append `legal_positions`, `legal_interval`, `legal_weighted`, `exact_rng`, `grid_rng`, or `grid_cng` after the repetition count to select the build mode. To validate small exact pools, append `exact_rng dual_guide 4` for four candidates per guide. Use a separate output directory for each build mode.

For the large dataset, the benchmark constructs the graph in parallel using the selected native neighbor rule, then loads it through the production UHG deserializer. It reuses the baseline guide indexes, with offline dense beam 200 and sparse query pruning 0.9; this offline construction is separate from the public serial `UHG::Build` path. Reports distinguish guide build time, graph construction time, and query latency. `metadata.json` records the parameters; `results.json` records Recall@100, QPS, latency percentiles, and mean union size.

## Query implementation and compatibility

Each query creates component computers once, reuses neighbor-batch scratch buffers and a pooled visited list, batches dense evaluation, then evaluates sparse distances for surviving nodes. Unfiltered queries reuse the traversal beam for results; filtered queries retain a separate output heap so excluded nodes remain traversable bridges. Pruning thresholds are fixed within each batch, so heuristic-pruning recall may differ slightly from per-node evaluation.

Static adjacency uses v2, exact RNG intervals use v3, 21-slot masks use v4, and 8-slot Alpha-CNG masks use v5. All four formats store forward vectors. Rebuild the graph to change the slot count. Version 1 remains readable through the public-distance fallback. The benchmark upgrades cached indexes using the original data while retaining the original graph and guides. UHG can reuse HGraph guide distances when IDs, FP32 codes and scoring agree.
