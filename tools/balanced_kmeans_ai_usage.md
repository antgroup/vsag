# AI usage strategy for balanced k-means

Codex assisted with repository research, algorithm design, implementation, test generation and analysis of the [comparison benchmark](./balanced_kmeans_bench.md). Claude Code assisted with a review of the finished change, the merge with upstream refactoring, additional tests and the Release measurements.

## Design decisions

The investigation followed the existing K-Means and E-Means trainers, the shared nearest-centroid routine and both phases of IVF construction. Capacity penalties can discourage overload but cannot enforce exact quotas on tied distances. A greedy repair step enforces the integer bounds. The penalty schedule stays in the balanced partitioner. Ordinary trainers retain their defaults.

Reviewing the call sites exposed a second issue. IVF may train on a sample and classify a different batch for insertion. Reusing the sample's labels would associate buckets with the wrong rows. The first insertion therefore repairs the actual routing output before writing postings. The implementation uses bounded distance blocks and avoids storing one full centroid accumulator per input block during large-k Lloyd training.

## Choosing between candidates

The trainer was chosen by measurement. Two candidates shared the same quota repair and differed only in how they trained centroids. One used Lloyd with k-means++ initialization and the other used E-Means with a capacity penalty. Both ran on nine datasets at three cluster counts with three seeds. E-Means was faster in every pair and usually reached lower loss. The [trainer comparison](./balanced_kmeans_bench.md#choice-of-trainer) lists the results, including the cases where it was worse.

## A problem found in review

Review of the IVF call sites raised a question about `use_residual`. The residual quantizer trained on nearest-bucket residuals, while the first insertion encoded residuals from the balanced buckets. A small constructed case confirmed the effect. Rows identical to the query decoded at a squared distance of 0.14 instead of 0.

Quantizer training now uses the same balanced assignment as the insertion. Recall over all buckets was then compared with and without the change on 5,000-row samples.

| Data | SQ8 and SQ4 | RaBitQ |
| --- | --- | --- |
| Gaussian clusters with power-law sizes, 6 datasets | Higher in all 12 comparisons, by 0.3 to 5.5 points | Between -2.2 and +1.3 points |
| SIFT, 3 samples | SQ4 higher by 0.8 to 1.9 points, SQ8 between -0.5 and +0.2 | Between -1.5 and +0.4 points |
| 90% of rows in one tiny region, 1 dataset | Lower, SQ8 from 0.43 to 0.21 and SQ4 from 0.16 to 0.06 | Higher, from 0.01 to 0.19 |

The last case is a real cost. Covering the moved rows widens the scalar range and leaves fewer steps for the dense region. The change was kept because it helped scalar quantization on the less extreme data, and the IVF documentation states the limitation.

## Independent checks

- Tests count returned labels, check the exact quotient and remainder, and recompute expected means on a skewed example. A hand-calculated migration example checks candidate refresh after a destination fills.
- An IVF test uses 1,027 identical rows and eight buckets. Direct arithmetic predicts five lists of 128 and three of 129. The test reads physical list statistics after building, after separate training and insertion, and after serialization. It also checks ordinary routing after a subsequent insertion. A separate test checks cosine centroid norms.
- Half-precision tests cover training and insertion for both formats and all three metrics. A residual test fails without the quantizer change described above.
- The evaluation program computes loss directly from coordinates and final labels, independently of the trainer's error estimate. Separate processes isolate the RSS high-water marks. On the deliberately skewed input, strict balance raised loss substantially. These measurements do not establish an improvement in query throughput.
- Compilation, Catch2 assertions, formatting and static analysis provide reproducible checks for generated code. The benchmark covers synthetic inputs and a 100,000-row SIFT sample. Larger datasets and other platforms require separate runs.
