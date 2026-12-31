# Balanced k-means evaluation

Build with tools enabled and run each measurement in a fresh process. The filter keeps CSV rows separate from library startup messages.

```bash
cmake -S . -B build-release -DENABLE_TOOLS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target balanced_kmeans_bench -j4
export OPENBLAS_NUM_THREADS=1
set -eo pipefail
for seed in $(seq 42 51); do
    for dataset in uniform skewed remainder; do
        for trainer in kmeans balanced_kmeans; do
            ./build-release/tools/balanced_kmeans_bench "$dataset" "$trainer" "$seed" | grep "^$dataset,"
        done
    done
done
```

The program generates 16-dimensional FP32 rows with a fixed data seed of 42 and uses 32 clusters. The optional last argument sets the training seed, 42 by default. The uniform case contains 8,192 rows in the unit cube. In the skewed case, 90% of the rows are concentrated near zero and the remaining rows lie in a separate cube starting at 2. The remainder case uses 8,195 uniform rows.

To measure other data, pass a headerless file of row-major little-endian FP32 values with the cluster count and dimension.

```bash
./build-release/tools/balanced_kmeans_bench vectors.f32 balanced_kmeans 391 128 42
```

The baseline runs 25 Lloyd iterations with the default settings of IVF `kmeans` training, followed by assignment to the final centroids. Balanced training uses three E-Means passes with occupancy penalties and includes quota repair and centroid recomputation in the timer. The iteration counts differ, so the timings compare the two trainers as configured, not the cost of one iteration. Both report population standard deviation and mean squared L2 distance to the assigned centroid. `peak_rss_kib` is the Linux peak RSS of the process, including startup and the input dataset. `peak_rss_growth_kib` is its increase during training. Other platforms report `NA`. Compare repeated runs of the same build on an idle host.

## Algorithm and cost

For n rows, k clusters and dimension d, the first n mod k clusters receive one extra slot. Each E-Means update estimates occupancy from exponentially weighted counts. The assignment bias is the prior batch's unbiased mean squared error multiplied by the relative occupancy excess and an epoch weight of 0, 0.05 or 0.10. The final assignment uses 0.10. At k ≥ 10,000, the trainer uses VSAG's Lloyd path with HGraph centroid lookup and per-worker sums.

For each row in an overfull cluster, a min-heap tracks the cheapest migration to a cluster with room. A full destination invalidates a candidate. Since the set of destinations only shrinks, its previous cost remains a lower bound. Recompute that candidate when it reaches the top. Each accepted move reduces total excess by one. The final means minimize squared error for the resulting fixed groups. This greedy assignment has no global optimality guarantee.

- E passes cost O(E n k d) for distance calculations. Reviving dead clusters can add O(k² + k d) per revival round. The large-k path adds O(n k d) for k-means++ seeding and the cost of graph construction and approximate queries per Lloyd iteration.
- For r initial or refreshed heap candidates, repair costs O(n + r (k d + log n)) with r at most n k. Severe skew and many invalidations can make repair expensive.
- E-Means uses O(n + k d + B d) auxiliary storage for batch size B, plus at most 64 MiB of distance scratch. Repair stores O(n + k) additional entries. The graph path uses O(n + (1 + workers) k d) storage plus the centroid graph. No full n-by-k distance table is required.

## Measurements

Release build with GCC 11.4 on an Intel Core i7-13650HX under WSL2, four building threads and single-threaded OpenBLAS. Synthetic rows use training seeds 42 to 51 and SIFT rows use 42 to 44. Min and max are the extreme cluster sizes over all seeds. Other columns are medians over seeds, with the range of the loss in brackets.

| Dataset | k | Trainer | Min | Max | Mean | Std. dev. | Mean squared L2 | Train ms | Peak RSS MiB | RSS growth MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Uniform | 32 | Lloyd | 204 | 310 | 256 | 17.71 | 0.940 [0.937, 0.942] | 22.0 | 42.8 | 3.8 |
| Uniform | 32 | Balanced | 256 | 256 | 256 | 0 | 0.940 [0.938, 0.942] | 9.8 | 41.4 | 2.4 |
| Skewed | 32 | Lloyd | 5 | 7372 | 256 | 1278 | 0.085 [0.085, 0.086] | 23.3 | 42.8 | 3.8 |
| Skewed | 32 | Balanced | 256 | 256 | 256 | 0 | 2.844 [0.576, 6.513] | 12.2 | 41.6 | 2.6 |
| Remainder | 32 | Lloyd | 204 | 305 | 256.09 | 18.30 | 0.940 [0.939, 0.942] | 21.9 | 43.2 | 4.2 |
| Remainder | 32 | Balanced | 256 | 257 | 256.09 | 0.29 | 0.940 [0.938, 0.942] | 10.1 | 41.4 | 2.4 |
| SIFT 100K | 391 | Lloyd | 17 | 702 | 255.75 | 81.76 | 55,030 [55,000, 55,030] | 8,373 | 188.7 | 101.5 |
| SIFT 100K | 391 | Balanced | 255 | 256 | 255.75 | 0.43 | 61,180 [58,740, 64,540] | 1,328 | 99.8 | 12.7 |
| SIFT 100K | 1000 | Lloyd | 1 | 459 | 100 | 42.74 | 49,950 [49,890, 49,960] | 21,500 | 375.0 | 287.7 |
| SIFT 100K | 1000 | Balanced | 100 | 100 | 100 | 0 | 52,670 [52,350, 53,640] | 3,141 | 112.5 | 25.2 |

SIFT 100K holds 100,000 rows drawn without replacement from the training set of [`sift-128-euclidean.hdf5`](http://ann-benchmarks.com/sift-128-euclidean.hdf5).

```python
import h5py
import numpy as np

with h5py.File("sift-128-euclidean.hdf5") as f:
    train = f["train"][:]
rows = np.random.RandomState(42).choice(len(train), 100000, replace=False)
train[rows].astype("<f4").tofile("sift-100k.f32")
```

- Balance costs nothing measurable in loss on uniform rows. On SIFT, the median loss rises by 11% at 391 clusters and 5% at 1,000.
- On the skewed rows, equal capacities force points from both populations to share clusters. The loss also depends strongly on the seed, and different builds can reach different results for the same seed. Compare several seeds on strongly skewed data.
- Lower loss is not the goal of equal capacities. Search throughput and recall require a separate end-to-end evaluation of the index.

## Choice of trainer

The table above compares against ordinary Lloyd. A separate study compared two ways of training the balanced partitioner, both followed by the same quota repair. One runs Lloyd with k-means++ initialization. The other is the penalized E-Means used here. The study covered 100,000-row samples of nine datasets (SIFT, GIST, GloVe, Deep Image, Deep-CNN, COCO-CLIP, OpenAI arXiv, Cohere Wikipedia and Turing) at 391, 500 and 1,000 clusters. Each run used four cores and was repeated with three seeds. The raw records are not part of this repository.

| Penalized E-Means relative to Lloyd | Result |
| --- | --- |
| Build speed | 3.6 to 6.3 times faster in all 27 dataset and cluster-count pairs, geometric mean 4.3 |
| Mean squared L2 | 2.2% lower by geometric mean, higher in 2 of 27 pairs (SIFT at 391 and 500 clusters, about 3%) |
| Peak RSS | 0.74 to 1.07 times |
| Recall@10 when scanning 1,600 rows | 3.1 percentage points higher on average over 30 query workloads, lower in 2 |

Both recall regressions are COCO-CLIP text-to-image queries, 0.2 points at 500 clusters and 1.95 points at 391. Validate cross-modal workloads separately.
