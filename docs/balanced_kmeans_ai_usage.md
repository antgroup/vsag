# AI usage strategy for balanced k-means

Codex assisted with repository research, algorithm design, implementation, test generation and analysis of the [comparison benchmark](../tools/balanced_kmeans_bench.md).

## Design decisions

The investigation followed the existing K-Means and E-Means trainers, the shared nearest-centroid routine and both phases of IVF construction. Capacity penalties can discourage overload but cannot enforce exact quotas on tied distances. A greedy repair step enforces the integer bounds. The penalty schedule stays in the balanced partitioner. Ordinary trainers retain their defaults.

Reviewing the call sites exposed a second issue. IVF may train on a sample and classify a different batch for insertion. Reusing the sample's labels would associate buckets with the wrong rows. The first insertion therefore repairs the actual routing output before writing postings. The implementation uses bounded distance blocks and avoids storing one full centroid accumulator per input block during large-k Lloyd training.

## Independent checks

- Tests count returned labels, check the exact quotient and remainder, and recompute expected means on a skewed example. A hand-calculated migration example checks candidate refresh after a destination fills.
- An IVF test uses 1,027 identical rows and eight buckets. Direct arithmetic predicts five lists of 128 and three of 129. The test reads physical list statistics after building, after separate training and insertion, and after serialization. It also checks ordinary routing after a subsequent insertion. A separate test checks cosine centroid norms.
- The evaluation program computes loss directly from coordinates and final labels, independently of the trainer's error estimate. Separate processes isolate the RSS high-water marks. On the deliberately skewed input, strict balance raised loss substantially. These measurements do not establish an improvement in query throughput.
- Compilation, Catch2 assertions, formatting and static analysis provide reproducible checks for generated code. The comparison uses synthetic inputs. Large-scale performance and platform-specific validation require separate runs.
