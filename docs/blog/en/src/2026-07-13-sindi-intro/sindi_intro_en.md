# Sparse Vector Search with SINDI: Design and Implementation in VSAG (ICDE 2026)

Author: Ruoxuan Li, VSAG Team, Ant Group

## 1. Why SINDI?

### What do people actually search for?

This article assumes familiarity with vector search and inverted indexes. It covers three questions. What makes sparse vector search difficult? How does SINDI use windowed inverted lists, pruning, quantization and reranking? And how do you configure and tune a SINDI index in VSAG?

Queries in retrieval-augmented generation (RAG), search engines and recommender systems mix several kinds of intent. A user might type a product model, an error code or a proper name. They might describe a vague need, use a synonym or abbreviation, or ask a question in everyday language. The retrieval system has to recognize the meaning of a query and pick up exact keywords. A single retrieval method struggles to cover this range.

**Dense retrieval** generalizes across wording. A model can retrieve a relevant passage even when the user does not use the words in it. Fine-grained terms such as proper names, product models, error codes, rare entities and code symbols often need a more precise matching signal.

**Lexical retrieval** with BM25 or TF-IDF produces consistent, interpretable scores based on matching terms. BM25 (Best Match 25) uses a probabilistic term-weighting model. These methods are less sensitive to paraphrases, context and implicit intent.

A common production setup combines **BM25, sparse vectors and dense vectors**. BM25 handles literal matches. Sparse vectors match semantically related terms in a way that can be inspected. Dense vectors capture broader semantic similarity. These signals complement each other, and retrieving with all three often yields better recall than combining any two.

SINDI addresses the sparse-vector part of this system. Its goal is to increase retrieval throughput while lowering index costs.

### What is a sparse vector?

A **sparse vector** records the few nonzero terms in a high-dimensional vocabulary or feature space, together with their weights. Three properties matter for retrieval.

1. **High dimensionality and extreme sparsity.** A vocabulary may contain tens or hundreds of thousands of dimensions. Each document or query uses only a small fraction.
2. **Semantic term expansion.** A learned sparse model can activate contextually relevant terms and synonyms in addition to weighting words that appear in the text.
3. **Interpretability.** Each nonzero dimension refers to an identifiable term or feature. When a production query retrieves a poor result, an engineer can inspect the terms and weights that contributed to the score.

<img src="sparse_dense_vector.svg" alt="Dense and sparse representations of the sentence I love black cat" />

Figure 1. Sparse and dense representations of the same sentence.

> **Example 1.** In Figure 1, a dense model encodes “I love black cat” as a fixed-length array of floating-point values, for example, `[0.18, -0.42, 0.07, ...]`. The dimensions jointly represent the meaning of the sentence. An individual dimension usually has no direct interpretation as a word or feature.
>
> The sparse vector in the figure has a vocabulary of about 30,000 dimensions. Only a few carry weight. It records the words `love`, `black` and `cat` from the sentence. A learned sparse model may also activate `feline` and `kitty` because they are related to `cat`.
>
> Storage only needs the nonzero entries. The resulting representation looks like `{love: 0.71, black: 0.82, cat: 0.93, feline: 0.51, kitty: 0.28}`. An implementation stores a sequence of `(term_id, weight)` pairs. This preserves the terms behind the score and avoids allocating space for the other zero values.
>
> A dense vector encodes meaning across its dimensions. A sparse vector assigns meaning to individual dimensions and can represent semantic relationships by activating related terms.

Sparse search can therefore go beyond keyword matching while remaining in vocabulary space. Its central operation is **maximum inner product search (MIPS)**. For a sparse query $ q $ and document $ d $, the score is the sum of weight products over shared terms.

$$
score(q,d)=\sum_{t \in q \cap d}q_t \cdot d_t
$$

VSAG's SINDI index is designed around this computation.

### What SINDI offers

The VSAG team and East China Normal University developed SINDI together. Their paper appeared at ICDE, the IEEE International Conference on Data Engineering, a CCF-A database conference. SINDI handles sparse representations used in BM25, SPLADE (a Transformer-based learned sparse model) and BGE-M3 sparse (the sparse representation from BAAI's open-source multilingual embedding model).

**Build cost.** On a Chinese dataset of 10 million documents, SINDI took **33.0 seconds** to build and produced a **4.99 GB** index. A conventional inverted index took **551.4 seconds** and occupied **19.18 GB**. An open-source graph index was close to SINDI in size but took **1915.77 seconds** to build.

<img src="index_build_compare.svg" alt="Index size and build time for SINDI, a conventional inverted index and a graph index" />

Figure 2. Index size and build time on the 10-million-document dataset.

**Throughput at high recall.** The table compares SINDI with Zilliz, the state-of-the-art index on the BigANN Benchmark sparse track in this comparison, and PyANNS, an open-source state-of-the-art index. SINDI delivered the highest queries per second (QPS) at each recall target. Its throughput also declined more gradually as the target rose from 90% to 99%.

| Index | QPS at 90% recall | QPS at 95% recall | QPS at 99% recall |
| --- | ---: | ---: | ---: |
| SINDI | 14236 | 11839 | 3920 |
| Zilliz | 13815 | 8046 | <2000 |
| PyANNS | 12427 | 6025 | <2000 |

**Tuning and diagnosis.** SINDI supports both static and dynamic index analysis. Developers can inspect memory utilization, check whether the vocabulary matches the preprocessing pipeline and identify unusually long posting lists. They can also measure how pruning, quantization, candidate-pool size and reranking affect recall and latency. These measurements help tune the candidate count, query, term and document pruning, quantization and reranking against the cost of serving queries.

The team evaluated pure graph indexes and pure inverted indexes. Graph indexes perform well at very high recall, but they are costly to build and involve more complex tuning. Conventional inverted indexes are simple and fast to build, but long posting lists and random access can limit query throughput. SINDI's windowed, weighted inverted lists reflect this tradeoff among build cost, query performance, memory and recall.

## 2. How SINDI works

### Windowed, weighted inverted lists

<img src="window_batch_layout.svg" alt="A dataset divided into fixed-size windows, each with its own set of posting lists" />

Figure 3. SINDI's windowed inverted-index layout.

Sparse vector search spends time on memory access as well as multiplication and addition. If an inverted list or graph index stores only a document ID, scoring requires a separate lookup in the original vectors to find the term weight. Repeated random accesses reduce CPU cache hit rates. Frequent cache misses can make memory latency the throughput bottleneck.

SINDI uses **weighted inverted lists**. Each term's posting list stores both a document ID and the term's weight in that document. A query can read local document IDs and document-side weights sequentially, multiply each weight by its query-side counterpart and add the product to the distance table. This avoids repeated jumps back to the original vectors.

SINDI divides consecutively numbered documents into fixed-size **windows**. Each window owns its term lists and needs a distance table only for the documents in that window. That table is more likely to fit in cache than a score table spanning the full collection. Window-local document IDs fit in a `uint16_t`, an unsigned 16-bit integer with values from 0 to 65535. VSAG limits `window_size` to between 10,000 and 60,000. Local IDs also reduce storage per posting.

Together these choices let SINDI read sequentially, compute scores where the data resides and spend less time following pointers.

### Scoring by query term

<img src="term_based.svg" alt="Term weights are multiplied, accumulated by local document ID and used to update the candidate heap" />

Figure 4. The term-at-a-time scoring process in SINDI.

For each window, SINDI visits the inverted lists for the nonzero query terms. Each posting contributes the query-side weight multiplied by the document-side weight to a slot in the window's **distance table**. After processing all the query terms, the accumulated score for a candidate is its inner product over the entries scanned. SINDI then updates the global top-k candidate heap with high-scoring documents from the window.

Driving the scan with query terms lets SINDI visit documents that could contribute to the score. Most queries and documents have only a few terms in common. The inverted lists identify those matches without comparing the query against every full document vector.

Only the current window needs a temporary distance table. Scanning postings, updating scores and collecting candidates stay within a small memory region, which improves locality and lets SINDI spend more computation on promising documents.

> **Example 2.** Figure 4 shows two nested loops. The outer loop visits windows. The inner loop visits query terms. For `Window i`, SINDI allocates or reuses a distance table covering the documents in that window. After scanning the query terms, it updates the global top-k heap with that window's best documents and advances to the next window.
>
> Suppose the query contains `t2` with weight `0.5`. Its term list in `Window i` contains the postings `(D3, 0.8)`, `(D8, 0.6)`, `(D1, 0.3)` and `(D6, 0.5)`. Each pair identifies a document containing `t2` and the weight it assigns to that term. The query weight multiplies each document weight directly.
>
> $$D3: 0.5 \times 0.8 = 0.40$$
>
> $$D8: 0.5 \times 0.6 = 0.30$$
>
> $$D1: 0.5 \times 0.3 = 0.15$$
>
> $$D6: 0.5 \times 0.5 = 0.25$$
>
> The distance table now assigns `D3` a contribution of `0.40` from `t2`. If `D3` also matches `t7` or `t9`, their products accumulate in the same slot. Once all the query terms have been processed, the table holds approximate inner-product scores for the candidate documents in the window. SINDI updates the global top-k heap, clears or reuses the table and processes the next window.

VSAG's API returns distances, with smaller distances indicating more similar results. SINDI converts an inner product to a distance as follows.

$ distance = 1 - inner\_product $

A larger inner product then yields a smaller distance, consistent with the ordering of other VSAG indexes.

### Three levels of pruning

<img src="pruning_strategy.svg" alt="Document pruning during the build and query and term-list pruning during search" />

Figure 5. SINDI's three pruning strategies.

The cost of sparse retrieval depends largely on the number of query terms and the lengths of their posting lists. SINDI reduces both through three kinds of pruning.

**Document pruning** happens at build time. Within each document, SINDI accumulates term weights in descending order and retains the terms that account for most of the weight mass. Dropped terms never enter the inverted index, so the lists become shorter and the index smaller. This works particularly well when a few large weights dominate and the many small weights in the tail contribute little to inner products.

**Query pruning** happens at search time. SINDI can retain only the higher-weight query terms. A dropped term's posting list is never accessed for that query. Fewer lists mean less work, which is especially useful for latency-sensitive services.

**Term-list pruning** reduces work within the lists that survive query pruning. A frequent term may have a very long posting list. SINDI can scan the more valuable initial portion and skip the remaining postings, limiting the work attributable to one term.

> **Example 3.** The upper half of Figure 5 shows build-time document pruning. Document `D3` has five terms, `t7:0.42`, `t2:0.28`, `t9:0.18`, `t5:0.08` and `t1:0.04`, with total mass `1.00`. With `doc_prune_ratio = 0.2`, SINDI aims to retain roughly `80%` of the mass. Starting from the largest weights, it accumulates:
>
> $$t7: 0.42$$
>
> $$t7 + t2: 0.42 + 0.28 = 0.70$$
>
> $$t7 + t2 + t9: 0.42 + 0.28 + 0.18 = 0.88$$
>
> At `0.88`, the retained terms cover the target. SINDI writes `t7`, `t2` and `t9` to the index and drops `t5` and `t1`. The diagram shows `D3` in the lists for retained terms such as `t7` and `t2`. It has no entry for `D3` in the lists for `t5` or `t1`.
>
> The lower half shows both types of search-time pruning. The query contains `t2:0.50`, `t7:0.31`, `t4:0.12` and `t9:0.07`. With `query_prune_ratio = 25%`, the three highest-weight terms survive. SINDI visits the lists for `t2`, `t7` and `t4` and skips `t9`.
>
> Each list shown contains four postings. With `term_prune_ratio = 0.3`, SINDI rounds `4 × (1 − 0.3) = 2.8` down and scans the first two postings in each list. For `t2`, it scans `D3` and `D8` and skips `D1` and `D6`. For `t7`, it scans `D2` and `D3` and skips `D9` and `D5`. Together, the three levels of pruning reduce the number of terms written to the index, the number of lists visited per query and the length scanned within each list.

These mechanisms can be combined. A useful tuning sequence is to start with light pruning, inspect the index-analysis output and measure recall, QPS and index size, then increase pruning gradually.

### Quantization and reranking

Pruning reduces search cost and index size by discarding information, so it can also reduce accuracy. SINDI supports **reranking** to recover some of that accuracy. The inverted index retrieves a candidate set quickly. SINDI then recomputes scores with the original sparse vectors so that the final top-k is closer to the exact result.

<img src="quantization_layout.svg" alt="Window-local posting lists and the document-oriented sparse-vector blocks used for reranking" />

Figure 6. The inverted index and forward data used by SINDI.

The left side of Figure 6 shows the inverted index, `window_term_list_`. Each window has a `SparseTermDatacell`. Within a cell, each term has two arrays, `doc_id[]` and `value[]`. Document IDs are local to the window, so the index can use a smaller integer type. Each value is the weight of the term in the corresponding document.

The right side shows the **forward data**, the sparse vectors used for reranking. Each document has a sparse-vector block containing its `len`, `term_id[]` and `value[]`. The offset table maps a document ID to its vector block. Once the first-stage index identifies a candidate, SINDI follows the offset to that document's full sparse vector and recomputes its inner product with the query.

Reranking requires keeping a second copy of the vector data. At scale, compressing both the inverted index and the forward data becomes important.

**Inverted-index compression.** Windowing reduces local document IDs from `uint32` to `uint16`. SINDI can also use 8-bit scalar quantization (SQ8) to compress posting weights. First-stage scoring uses the quantized values directly without first decoding them to floating point. In the reported experiments, combining quantized inverted lists with reranking had a negligible effect on final accuracy.

Inverted-list quantization roughly halved the memory used by the inverted index. On an English dataset with 8.8 million documents, memory fell from **9.26 GB** to **4.25 GB**, a **54.10%** reduction. On the 10-million-document Chinese dataset it fell from **6.82 GB** to **3.19 GB**, a **53.23%** reduction.

| Dataset | Dataset size | Index memory before quantization | Index memory after quantization | Reduction |
| --- | ---: | ---: | ---: | ---: |
| English | 8.42 GB | 9.26 GB | 4.25 GB | 54.10% |
| Chinese | 3.06 GB | 6.82 GB | 3.19 GB | 53.23% |

**Forward-data compression.** Distribution Maintenance Quantization (DMQ) compresses the sparse vectors stored for reranking. SINDI bit-packs term IDs to match the vocabulary range and stores weights as 8-bit DMQ codes. At decode time, it uses a codebook for each term along with the mean and scale for each document to reconstruct approximate weights for reranking.

On the 10-million-document dataset, DMQ reduced the size of the reranking data by about **50%**. Recall decreased by about **1%** and QPS by less than **10%**. This trades a modest loss of recall and throughput for a substantial reduction in memory.

## 3. Using SINDI in VSAG

> **Current documentation:** In current VSAG releases, the `"sindi"` factory name shown below is maintained as a `[Legacy]` (Tier 3) index. New sparse-vector deployments should use `"sindi_v2"` (Tier 1, supporting in-memory and disk-backed postings plus attribute filtering); see the [SINDI_V2 reference](https://vsag.io/docs/en/indexes/sindi_v2.html) and [Sparse Vector Search guide](https://vsag.io/docs/en/scenarios/sparse_search.html).

### Build and search examples

The following configuration creates a sparse index for maximum inner product search.

```cpp
std::string sindi_build_parameters = R"({
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 128,
    "index_param": {
        "term_id_limit": 1000000,
        "window_size": 60000,
        "doc_prune_ratio": 0.0,
        "use_quantization": false,
        "use_reorder": true,
        "remap_term_ids": false
    }
})";

auto index = vsag::Factory::CreateIndex("sindi", sindi_build_parameters).value();
```

The factory returns a sparse-vector index. For a search, put the parameters under the `sindi` key.

```cpp
std::string sindi_search_parameters = R"({
    "sindi": {
        "n_candidate": 200,
        "query_prune_ratio": 0.0,
        "term_prune_ratio": 0.0
    }
})";

auto result = index->KnnSearch(query, 10, sindi_search_parameters).value();
```

This call returns the top-k nearest neighbors for the query.

### Parameter reference

| Stage | Parameter | Location | Range and default | Meaning | Usage |
| --- | --- | --- | --- | --- | --- |
| **Required** | `dtype` | Top level | `"sparse"` | Declares sparse-vector input. | Set to `"sparse"` for SINDI. |
| | `metric_type` | Top level | `"ip"` | Selects maximum inner product search. VSAG returns `1 - inner_product` as the distance. | Set to `"ip"` for SINDI. |
| | `dim` | Top level | Positive integer | Maximum number of nonzero entries allowed in one sparse vector. The vocabulary size is specified separately. | Match the largest number of nonzero terms produced by the model. If the model retains at most 128 terms per vector, set this to 128. |
| **Optional at build time** | `term_id_limit` | `index_param` | `(0, 50000000]`, default `1000000` | Upper bound on term IDs. It must be at least the largest term ID plus one. Without remapping it affects the addressable range of the inverted index. | Set to the vocabulary size or the largest term ID plus one. Consider `remap_term_ids` if IDs are widely spaced. |
| | `window_size` | `index_param` | `[10000, 60000]`, default `50000` | Number of documents per window. Local IDs use `uint16_t`. Window size affects how well the distance table fits in cache. | Start with the default. For throughput-oriented workloads, try values between 50000 and 60000. |
| | `doc_prune_ratio` | `index_param` | `[0.0, 1.0)`, default `0.0` | Prunes lower-contribution terms from each document by weight at build time. | Use `0.0` for a high-recall baseline. To reduce index size or improve speed, try `0.1`, then `0.2`, and use the analysis output to track recall loss. |
| | `use_quantization` | `index_param` | `true` or `false`, default `false` | Applies 8-bit scalar quantization (SQ8) to inverted-list weights to reduce index memory. | Enable for memory-sensitive deployments. Leave off initially for a maximum-accuracy baseline. |
| | `use_reorder` | `index_param` | `true` or `false`, default `false` | Keeps a high-precision copy of the original sparse vectors to rerank candidates. | Enable when recall is a priority. Disable when memory is tight and some recall loss is acceptable. |
| | `remap_term_ids` | `index_param` | `true` or `false`, default `false` | Remaps term IDs before building the index to reduce memory wasted on gaps in the vocabulary. | Enable for external vocabularies, hashed IDs or widely spaced term IDs. A compact, consecutive vocabulary can use the original IDs. |
| | `avg_doc_term_length` | `index_param` | Positive integer, default `100` | Average number of nonzero terms per document. Used only for memory estimation. Index construction and search results are unaffected. | Supply the dataset average when calling `EstimateMemory`. Ordinary builds can omit it. |
| **Optional at search time** | `n_candidate` | `sindi` | `[0, 500 * topk]`, default `0` | Size of the first-stage candidate heap. At `0`, the effective size is at least `topk`. An explicit value cannot exceed `500 * topk`. | With reranking enabled, start between `10 * topk` and `50 * topk`. Increase it if recall is too low, or reduce it if latency is too high. |
| | `query_prune_ratio` | `sindi` | `[0.0, 1.0)`, default `0.0` | Drops low-weight query terms during search. | Try `0.1` or `0.2` for latency-sensitive workloads. Use `0.0` for high recall. |
| | `term_prune_ratio` | `sindi` | `[0.0, 1.0)`, default `0.0` | Skips lower-weight postings in the tail of each term list. | Try increasing it for very long lists or frequent terms. If recall drops significantly, decrease it or increase `n_candidate`. |

For k-NN search, SINDI chooses the heap insertion strategy from `doc_prune_ratio` and `query_prune_ratio`. The legacy `use_term_lists_heap_insert` key is ignored and produces a warning, so omit it from search configurations.

## 4. Where SINDI fits

SINDI is VSAG's high-performance inverted index for sparse vectors. Because few terms are nonzero, maximum inner product search can scan the relevant lists in order and accumulate scores. Window-local data, weighted postings, pruning, 8-bit quantization and high-precision reranking offer tradeoffs among build cost, query performance and recall.

In a RAG or search system, SINDI can provide the sparse retrieval stage. Learned sparse representations can expand a query beyond literal matches while keeping retrieval decisions traceable to individual terms. For teams already using VSAG's dense indexes, SINDI provides a complementary signal for hybrid retrieval.

SINDI is a good fit when semantic term expansion matters, when a large collection puts pressure on memory, build cost and query throughput, or when engineers need to diagnose poor results by inspecting matching terms. If a task calls only for dense semantic retrieval, a dense index such as VSAG's HGraph is a more direct choice. Very small datasets may also see little benefit from the inverted-index structure.

The implementation described here does not support hard deletion, and filtering support is limited. Window size, candidate count, pruning ratios and quantization settings all depend on the data distribution. Use the index-analysis output together with measured recall to tune them incrementally.

## 5. References

### Datasets

1. [sparse-1M dataset](https://storage.googleapis.com/ann-challenge-sparse-vectors/csr/base_1M.csr.gz)
2. [sparse-full dataset](https://storage.googleapis.com/ann-challenge-sparse-vectors/csr/base_full.csr.gz)

### Further reading

1. [SINDI paper](https://arxiv.org/abs/2509.08395)
2. [SINDI blog post (Chinese)](https://mp.weixin.qq.com/s/A5pu7YBtApECJz4uAWMhBQ)

### Source code

1. [VSAG](https://github.com/antgroup/vsag)
