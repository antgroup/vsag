# UHG benchmark

See the [canonical benchmark documentation](../../docs/docs/en/src/indexes/uhg.md#ms-marco-comparison-benchmark) for dataset format, build commands, measurement scope, and offline construction details.

Generate tables and plots after a completed run:

```sh
python3 -m pip install -r tools/uhg_benchmark/requirements.txt
python3 tools/uhg_benchmark/report.py /data/results/uhg-msmarco-full
```

The independent small-subset oracle compares top-100 membership and allows FP32 rounding differences in near-tied ordering:

```sh
python3 tools/uhg_benchmark/verify_gold.py \
  /data/datasets/msmarco-1024-8m-ip.hdf5 /data/results/uhg-msmarco-pilot 10000 32
```

Compare original and optimized query runs with the same cached graph:

```sh
python3 tools/uhg_benchmark/compare.py \
  /data/results/uhg-msmarco-full /data/results/uhg-msmarco-optimized
```

Use a separate output directory containing a copy of the matching `metadata.json`, links to the original guide/ground-truth caches and a hard link or copy of the original UHG archive. The benchmark upgrades the archive atomically with forward vectors, retaining the graph and guides; the original archive remains unchanged. New vector storage increases memory and disk usage.

Append `legal_positions` after the repetition count to use interval-based samples with the original Top-k frequency vote over all candidates, or `legal_interval` for interval-based edge selection. Use `legal_weighted` for legal Top-k interval weights and positive-vote truncation. The default is `uniform`. Use a separate output directory for each sampling mode.

For a DEG-style multi-layer Pareto candidate search with `legal_weighted`, pass `pareto` as the final argument. For example, to build and query a 10,000-document NQ subset:

```sh
uhg_benchmark /data/datasets/nq-1024-2m-ip.hdf5 /data/results/nq-weighted-pareto 10000 32 8 1 legal_weighted pareto
```

The first pass builds a weighted UHG from the dense and sparse guides. The second pass searches its read-only adjacency lists and feeds the retained Pareto candidates to the same weighted selector. Each node keeps at most twice `construction_candidates` search candidates, capped at the number of other documents. The default `dual_guide` uses one pass. Use distinct output directories for the two candidate modes; archives created before this option use `dual_guide`. The metadata records the routing and refinement phases as well as total graph construction time.

For small pools with uncapped per-weight RNG pruning, append `exact_rng dual_guide 4` to use up to four candidates per guide per document. The index stores the union of active neighbors with their exact weight intervals.


### Grid RNG with reverse candidates

```sh
uhg_benchmark /data/datasets/nq-1024-2m-ip.hdf5 /data/results/nq-reverse 10000 32 8 1 grid_rng reverse 100 150
```

The last argument sets `grid_rng_candidates_per_alpha`. Here each weight uses its closest 150 candidates and any ties at rank 150, followed by independent greedy RNG pruning. With 0 or no last argument, the selector processes the full union. Use `grid_rng dual_guide 100` for the original pools. Both use a SINDI window of 50,000. Start a fresh directory for older 10,000-window caches. To reuse the same guides, copy the original matching `metadata.json` and link `hgraph.index`, `sindi.index` and `ground_truth.bin` in a directory without a UHG graph. Use the same dataset, sizes, thread count and build of VSAG. The tool checks the saved guide settings before loading the files. For a controlled comparison, also verify the guide files by digest.

The optional reverse mode first collects both routes, adds up to one route budget of incoming nominations, then runs the same per-weight greedy RNG selector on each enlarged pool. This can increase build memory, mean degree and traversal time. The search parameter `sparse_prefetch` defaults to true and can be changed without rebuilding the graph.

### Two-dimensional Alpha-CNG

Use `grid_cng` with either `dual_guide` or `reverse`. The optional final argument is a JSON object containing only the pruning options. This example uses the same guide budgets, reverse nominations and per-weight Top-150 pools as the grid RNG example above.

```sh
uhg_benchmark /data/datasets/nq-1024-2m-ip.hdf5 /data/results/nq-cng \
  10000 32 8 1 grid_cng reverse 100 150 \
  '{"cng_alpha_r":[1,1.01,1.02,1.05,1.1],"cng_tau":0,"cng_target_degree":18}'
```

The example shows the defaults. For each node and each hybrid weight, the selector computes an independent greedy result for each pruning coefficient. It chooses the first coefficient reaching the target degree. If none does, it takes the largest achieved degree, breaking ties by the smallest coefficient. The target is a soft threshold and retained rows may exceed it. The graph stores one neighbor ID and one hybrid weight mask per physical edge.

To build the compact eight-slot graph, use a separate output directory and set `cng_alpha_slots` to 8.

```sh
uhg_benchmark /data/datasets/nq-1024-2m-ip.hdf5 /data/results/nq-cng8 \
  10000 32 8 1 grid_cng reverse 100 150 '{"cng_alpha_slots":8}'
```

The compact graph uses weights k/7 for k from 0 through 7. Each row stores a count, a contiguous array of 32-bit neighbor IDs and an equal-length array of 8-bit masks. Bit k enables traversal at slot k. Search selects the nearest weight, rounding midpoint ties up, and scores candidates with the original query weight. The default 21-slot graph retains its previous archive format and weights k/20.

| Option | Meaning |
| --- | --- |
| `cng_alpha_slots` | Number of hybrid weights, either 8 or 21 (default). Only valid with `grid_cng` |
| `cng_alpha_r` | Strictly increasing array of 1–32 coefficients in [1, 2), each with at most six decimal places |
| `cng_target_degree` | Positive integer target for automatic selection |
| `cng_tau` | Nonnegative finite distance margin |
| `cng_alpha_r_by_slot` | Optional array of exactly `cng_alpha_slots` values from `cng_alpha_r` in increasing hybrid weight order. This overrides automatic selection |

Use `'{"cng_alpha_r":[1],"cng_tau":0}'` on the default 21-slot grid for a grid RNG equivalence check with identical guide files and candidate settings. Place different pruning configurations in separate output directories. The tool checks the archive format and normalized options against the UHG archive header before loading a cached graph.

On a fresh build, `metadata.json` records `grid_cng_histogram.alpha_r_ppm` and `grid_cng_histogram.counts`. The histogram has one row for each of the 8 or 21 slots. Row k counts selections at weight `k / (cng_alpha_slots - 1)`, and column j corresponds to coefficient `alpha_r_ppm[j] / 1000000`. Each row sums to the base count. A cached run preserves this histogram when matching metadata is available. The masks alone cannot reconstruct the chosen pruning coefficients.
