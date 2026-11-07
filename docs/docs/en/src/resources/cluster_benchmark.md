<!-- vsag-doc
tier: 3
category: guide
status: specialized
languages: cpp
-->

# Clustering Benchmark (`cluster_benchmark`)

`cluster_benchmark` compares the two IVF trainers, `kmeans` and `balanced_kmeans`, on the same vectors. It reports how even the clusters are, the clustering loss, the training time and the peak memory the trainer allocates, and with `--ivf` it builds IVF indexes with both trainers and searches them.

The clustering comparison is seeded, and `balanced_kmeans` repeats its result exactly. `kmeans` runs as an index build runs it, merging its per-block sums in completion order, so its numbers vary slightly between runs. The `--ivf` builds go through the public API, which takes no seed.

See [IVF: Balanced k-means training](../indexes/ivf.md#balanced-k-means-training) for what the balanced trainer does, and [Measured results](#measured-results) for numbers from this tool.

## Build

```bash
VSAG_ENABLE_TOOLS=ON make release
# Output: ./build-release/tools/cluster_benchmark/cluster_benchmark
```

## Clustering comparison

```bash
# Uniform, skewed and not-divisible synthetic data, both trainers
./build-release/tools/cluster_benchmark/cluster_benchmark --dataset suite \
    --count 100000 --dim 64 -k 256 --threads 32

# A skewed mixture whose components overlap
./build-release/tools/cluster_benchmark/cluster_benchmark --dataset skewed --spread 0.5 \
    --count 100000 --dim 64 -k 256 --threads 32

# The first 262144 vectors of an ann-benchmarks file, at IVF scale
./build-release/tools/cluster_benchmark/cluster_benchmark \
    --dataset sift-128-euclidean.hdf5 --count 262144 -k 4096 --threads 32
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--dataset` | `suite` | `uniform`, `skewed`, `indivisible`, `suite` (all three), or a `.hdf5` (ann-benchmarks `train` split) or `.fvecs` file |
| `--count` | `100000` | Vectors (synthetic data) or the most to read from a file |
| `--dim` | `64` | Dimension of synthetic data |
| `-k`, `--clusters` | `256` | Clusters (IVF buckets) |
| `--iterations` | `25` | Lloyd iterations for both trainers |
| `--threads` | `16` | Threads of the shared thread pool |
| `--seed` | `2870` | Seed of the data and of both trainers |
| `--algorithms` | `kmeans,balanced_kmeans` | Trainers to run |
| `--candidates` | `16` | `balanced_kmeans`: clusters remembered per vector |
| `--init` | `random` | `balanced_kmeans`: seeding, `random` or `kmeans++` |
| `--epsilon` | `1e-4` | `balanced_kmeans`: auction tolerance relative to the cost gap, in (0, 1] |
| `--work-budget` | `1` | `balanced_kmeans`: scale of the per-assignment work bound; `inf` never switches to the two-level path, `0` always does |
| `--spread` | `4` | Skewed data: half-width of the box holding the mixture centers (the noise is 0.25) |
| `--duplicates` | `0.05` | Skewed data: fraction of rows that repeat one of eight hot vectors |
| `--json` | none | Also write the results to this file |

The synthetic sets are: `uniform`, uniform in `[0, 1)^dim`; `skewed`, a mixture of 64 Gaussian components with Zipf weights (exponent 1.2) whose centers are uniform in `[-spread, spread]^dim`, plus repeated hot vectors; and `indivisible`, uniform data with `k / 2` vectors more than a multiple of `k`.

Every row of the output reports, per trainer:

| Column | Meaning |
| --- | --- |
| `min`, `max`, `mean`, `std`, `CV` | Cluster sizes and their coefficient of variation (`std / mean`) |
| `loss (MSE)` | Mean squared distance of every vector to its centroid |
| `time (s)` | Training time |
| `peak MiB` | Peak of the memory the trainer allocates through the VSAG allocator; the input vectors are excluded |
| `bids/n`, `rescored` | `balanced_kmeans`: auction bids per vector and vectors scored again |
| `path` | `balanced_kmeans`: `flat`, or `two-level` when the work bound switched to the two-level decomposition |

## IVF comparison

With `--ivf` the tool reads an ann-benchmarks file (`train`, `test` and `neighbors`), builds one IVF index per trainer with the public API, and searches it at several `scan_buckets_count` values:

```bash
./build-release/tools/cluster_benchmark/cluster_benchmark --ivf \
    --dataset sift-128-euclidean.hdf5 --metric l2 -k 4096 --scan 8,16,32,64 --threads 32
```

It reports the build time, the bucket sizes from `GetStats()`, recall@10 against the file's ground truth, queries per second, and the distance evaluations of an average query, which grow with the number of vectors in the probed buckets.

On a machine with several NUMA nodes, run it on one node (`numactl --cpunodebind=0 --membind=0 ./build-release/...`). Otherwise the two indexes can end up with their memory on different nodes, and their QPS then differ by more than their distance evaluations explain.

## Measured results

Clustering was measured with 32 threads on one NUMA node and 25 iterations. Loss is the mean squared distance to the assigned centroid, and peak memory is what the trainer allocates beyond its input. Each row is the run with the median time of three.

| Data (`n x d`, `k`) | Trainer | Sizes | CV | Loss | Time | Peak memory |
| --- | --- | --- | --- | --- | --- | --- |
| Uniform (100,000 x 64, 256) | `kmeans` | 342–448 | 0.049 | 4.5991 | 0.97 s | 64.4 MiB |
| | `balanced_kmeans` | 390–391 | 0.001 | 4.6000 | 0.85 s | 19.0 MiB |
| Not divisible (99,968 x 64, 256) | `kmeans` | 340–455 | 0.050 | 4.5964 | 1.06 s | 64.4 MiB |
| | `balanced_kmeans` | 390–391 | 0.001 | 4.5966 | 0.85 s | 19.0 MiB |
| Skewed, overlapping (100,000 x 64, 256) | `kmeans` | 5–1327 | 0.393 | 3.5829 | 0.97 s | 64.4 MiB |
| | `balanced_kmeans` | 390–391 | 0.001 | 3.7463 | 4.00 s | 19.0 MiB |
| Skewed, separated + duplicates (100,000 x 64, 256) | `kmeans` | 2–801 | 0.526 | 3.5803 | 1.03 s | 64.4 MiB |
| | `balanced_kmeans` (two-level) | 390–391 | 0.001 | 19.2430 | 4.23 s | 41.8 MiB |
| SIFT1M, first 262,144 (128, 4096) | `kmeans` | 1–355 | 0.525 | 43694 | 53.6 s | 1027 MiB |
| | `balanced_kmeans` | 64–64 | 0 | 43818 | 13.9 s | 60.4 MiB |
| GloVe-100, first 262,144 (100, 4096) | `kmeans` | 1–733 | 1.297 | 21.370 | 40.0 s | 1027 MiB |
| | `balanced_kmeans` | 64–64 | 0 | 21.142 | 21.9 s | 59.9 MiB |
| Skewed, overlapping (262,144 x 128, 4096) | `kmeans` | 1–1698 | 1.305 | 6.9019 | 53.7 s | 1027 MiB |
| | `balanced_kmeans` (two-level) | 64–64 | 0 | 6.9823 | 38.7 s | 95.9 MiB |

The skewed sets are Zipf-weighted Gaussian mixtures. "Separated" places 64 components far apart, so many small ones have to share clusters, and repeats eight vectors in 5% of the rows.

- Balanced cluster sizes are exact on every set. Plain k-means leaves its largest cluster at 1.1 to 26.5 times the mean size, and at 4096 clusters some clusters hold one vector.
- Seeding does not explain the speed: with `--init kmeans++`, the balanced trainer takes 12.5 s on SIFT at a 0.05% higher loss.

For the IVF comparison, the full SIFT1M (`l2`) and GloVe-100 (`cosine`) files were built with 4096 buckets and `fp32` codes, then searched by 32 threads on one NUMA node at `scan_buckets_count` 16 / 64 / 128. Each row is the run with the median build time of three, with the median QPS at each setting.

| Data | Trainer | Build | Bucket sizes | Recall@10 | Distances per query | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| SIFT1M | `kmeans` | 65.2 s | 1–1613 | 0.835 / 0.972 / 0.992 | 5238 / 19504 / 37445 | 127k / 38.8k / 20.5k |
| | `balanced_kmeans` | 30.0 s | 244–245 | 0.827 / 0.971 / 0.993 | 4160 / 16190 / 32078 | 149k / 46.2k / 23.4k |
| GloVe-100 | `kmeans` | 55.5 s | 1–2638 | 0.775 / 0.901 / 0.941 | 11829 / 43286 / 81713 | 77.5k / 24.8k / 13.2k |
| | `balanced_kmeans` | 48.1 s | 288–289 | 0.699 / 0.853 / 0.908 | 5000 / 19461 / 38521 | 150k / 45.8k / 24.6k |

Queries follow the data, so plain k-means probes buckets that are larger than the mean. At the same `scan_buckets_count` it computes 17% to 26% more distances on SIFT and 2.1 to 2.4 times as many on GloVe, which buys it recall on GloVe. At about the same throughput, the balanced index has the same or higher recall (GloVe: 0.908 at 24.6k QPS against 0.901 at 24.8k; SIFT: 0.993 at 23.4k against 0.992 at 20.5k).
