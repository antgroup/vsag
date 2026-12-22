# RaBitQ: Binary Quantization and Its Implementation in VSAG

Authors: @ShawnShawnYou and @mingyu-hkustgz

## 1. Introduction

### Why compress vectors?

Vector search underlies retrieval-augmented generation (RAG), search engines, and recommender systems. High-dimensional embeddings capture semantic information that makes it possible to match a query with relevant material. An OpenAI text embedding can have 1,536 or even 3,072 dimensions. Those dimensions affect both the cost of comparing vectors and the memory needed to store them.

**Distance computation.** In high-dimensional vector search, computing distances can account for more than 90% of query time. The work per comparison grows with the number of dimensions. Reducing it improves both response time and throughput.

**Memory.** The OpenAI-1536 dataset in Figure 1 contains one million vectors, each with 1,536 32-bit floating-point coordinates. Its Hugging Face dataset card reports a size of 9.55 GB, before adding a search index.

![Hugging Face dataset card for one million OpenAI-1536 embeddings](fig1.png)

Figure 1: The OpenAI-1536 dataset on Hugging Face. The highlighted panel shows the size of the published dataset and the number of rows.

### What is quantization?

Quantization maps a high-precision vector to a lower-precision representation. It has two practical benefits.

1. **Faster computation.** Replacing 32-bit floats with 4-bit or 8-bit integers reduces the work in each distance computation. Quantized distance calculations can run more than twice as fast.
2. **Lower memory use.** A 4-bit scalar quantizer needs only one eighth of the space used by the original 32-bit coordinates. At the scale of millions of vectors, the difference is substantial.

### One bit per dimension with RaBitQ

Jianyang Gao and Cheng Long of Nanyang Technological University introduced **RaBitQ** at SIGMOD 2024. RaBitQ encodes each coordinate of a database vector as one bit. Compared with FP32 coordinates, that gives the vector code a compression ratio of up to 32:1.

RaBitQ has several properties that make it useful alongside product quantization (PQ) and scalar quantization (SQ).

1. **Compression.** Each dimension contributes a single 0 or 1 to the code.
2. **Accuracy.** Random rotation, residual quantization, and an unbiased estimator give RaBitQ accuracy comparable to methods that devote more bits to each vector.
3. **Graph indexes.** RaBitQ fits graph-based search without relying as heavily on FastScan as PQ does. It can offer better accuracy and compression than SQ.
4. **Inverted indexes.** RaBitQ can also use FastScan in an inverted-file index for fast, accurate distance estimates.

How can a single bit carry enough information for accurate search? The answer depends on how the vectors are prepared, how the distance is estimated, and how the estimate is computed.

## 2. How RaBitQ works

### When does a sign bit suffice?

For two D-dimensional vectors $x$ and $y$, their squared Euclidean distance is

$$
dis = \|x-y\|^2 = \sum_{d =1}^D(x[d]-y[d])^2
$$

> **Example 1.** Suppose the vectors $x=[1,1,1,...,1,1,1],y=[0,0,0...,0,0,0]$ each have 1,000 coordinates. Then $\|x-y\|^2 = 1000$. The first coordinate contributes $(x[1]-y[1] )^2= 1$, or one thousandth of the total. In the same example with three dimensions, it contributes one third.

![Coordinate contributions to squared distance in three and one thousand dimensions](fig2.png)

Figure 2: In this example, all coordinates contribute equally. A unit difference accounts for one third of the squared distance in three dimensions and one thousandth in 1,000 dimensions.

When a few coordinates account for much of the distance, a large error in one coordinate can change the search result. In high dimensions, if contributions are spread more evenly, the total can be less sensitive to a coarse approximation of an individual coordinate. This observation motivates using just the sign of each coordinate: encode a positive value as 1 and the other values as 0. A D-dimensional vector then occupies D bits. For example, $x = [1, 1, -1,-1,1,1,-1,-1]$ fits in one byte as $\bar{x}=00110011_b$, with the least significant bit on the right.

A sign code loses magnitude. Multiplying every coordinate in that eight-dimensional example by 100 leaves the code unchanged, even though the values differ by a factor of 100. The bits alone cannot recover the original coordinates. RaBitQ addresses this error through preprocessing, unbiased estimation, and bitwise distance computation.

### Three components of RaBitQ

#### Preprocessing

A sign bit carries very little information about a coordinate. Large differences in variance across dimensions or in magnitude across vectors can therefore hurt accuracy. RaBitQ uses three preprocessing steps.

- **Random rotation** spreads the signal more evenly across dimensions before quantization.
- **Residual quantization** encodes the difference between a vector and its centroid, as in residual IVFPQ.
- **Normalization** puts the residuals on the unit sphere, giving the estimator a known vector length.

Let $o_r$ be a database vector, $q_r$ a query vector, and $c$ a centroid. The squared distance is

$$
\|o_r-q_r\|^2 = \|(o_r-c)-(q_r-c)\|^2 \\
=\|o_r-c\|^2+\|q_r-c\|^2 - 2 \cdot \|o_r-c\|\cdot \|q_r-c\|\cdot < o,q >
$$

Here $o=\frac{(o_r-c)}{\|(o_r-c)\|},q= \frac{(q_r-c)}{\|(q_r-c)\|}$ are the normalized residuals. We can store the database residual norm $\|o_r-c\|$ and compute the query residual norm $\|q_r-c\|$ once for the relevant centroid. This reduces repeated distance calculations to estimating the inner product $< o,q >$.

> **Example 2.** Suppose the binary codes are $\bar{o}=00110011_b,\bar{q} = 00110011_b$. A bitwise AND followed by a population count gives the number of positions where both codes have a 1. Modern CPUs provide a fast `popcnt` instruction for this operation.

This count gives a comparison score in the binary representation. To estimate a distance in the space of the original vectors, we also need to account for the effect of quantization.

#### Accuracy through unbiased estimation

RaBitQ uses an unbiased estimator to recover the inner product needed for the distance calculation.

1. **Binary codebook.** Decode a 1 as $+\frac{1}{\sqrt{D}}$ and a 0 as $-\frac{1}{\sqrt{D}}$. The decoded vector has unit length.
2. **Inner-product estimator.** The paper shows that $\frac{< \bar{o}, q >}{< \bar{o}, o >}$ estimates $< o, q >$. Here $\bar{o}$ represents the quantized database vector. We can precompute and store $< \bar{o}, o >$ at indexing time. At search time we only need the inner product between the coded database vector and the preprocessed FP32 query.

The index can therefore store database coordinates as bits, together with the correction terms. The estimator retains much of the accuracy of the original distances while compressing each FP32 coordinate to one bit.

> **Example 3.** Take $o_r = [1, 1, -1,-1,1,1,-1,-1]$ and $c = [0, 0, 0,0,0,0,0,0]$. After centering and normalization, $o = [0.353, 0.353, -0.353,-0.353,0.353,0.353,-0.353,-0.353]$. Its binary encoding is $\bar{o}=00110011_b$. Decoding gives $\bar{o} = [\frac{1}{\sqrt{8}}, \frac{1}{\sqrt{8}}, -\frac{1}{\sqrt{8}},-\frac{1}{\sqrt{8}},\frac{1}{\sqrt{8}}, \frac{1}{\sqrt{8}},-\frac{1}{\sqrt{8}},-\frac{1}{\sqrt{8}}]$, which is $\bar{o} = [0.353, 0.353, -0.353,-0.353,0.353,0.353,-0.353,-0.353]$ to three decimal places. We can store $< \bar{o}, o > = 1.0$ when building the index.
>
> For the query $q_r = [1, 1, -1,-1,1,1,-1,-1]$, the normalized residual is likewise $q = [0.353, 0.353, -0.353,-0.353,0.353,0.353,-0.353,-0.353]$. At query time, $< \bar{o}, q> = 1.0$, so the estimate of the inner product is $< o, q > = \frac{< \bar{o}, q >}{< \bar{o}, o >} = \frac{1.0}{1.0}=1.0$. Substituting into the squared-distance formula gives $\|o_r-q_r\|^2 = \|(o_r-c)-(q_r-c)\|^2 \\
> =\|o_r-c\|^2+\|q_r-c\|^2 -2\cdot \|o_r-c\|\cdot \|q_r-c\|\cdot < o,q > \\
> =8 + 8 -2 * \sqrt{8}*\sqrt{8}*1.0=0$. The original FP32 vectors also give $\|o_r-q_r\|^2 =0$. In this example, the quantization error is zero.

Expanding the stored bits back to FP32 before every comparison would still leave the computation comparable in cost to an ordinary FP32 inner product. RaBitQ avoids that expansion with bitwise operations.

#### Speed through bitwise distance computation

The database vectors are already bit strings. The query still uses FP32 coordinates. An AVX-512 instruction can load 512 bits at a time, so packing coordinates into 8 bits or fewer allows each load to cover more dimensions. Scalar quantization can convert a query to INT4 or INT8 for this purpose.

With a 4-bit query, one AVX-512 load holds eight times as many coordinates as an FP32 load. This gives an eightfold **theoretical** increase in coordinates loaded per instruction. RaBitQ exploits that representation by splitting the query into bit planes, one plane for each bit position.

![A four-bit query laid out by coordinate and then by bit plane alongside the database code](fig3.png)

Figure 3: Each blue column holds one of the query’s four-bit coordinates. Read across the columns to form four bit planes. The red row is the binary database vector.

> **Example 4.** Consider the two-dimensional query $\bar{q}_u=[1010_b,0101_b]=[10,5]$ and the binary database code $\bar{x}_b=01_b$. The least significant bits of the two query coordinates are 0 and 1. The next bits are 1 and 0. Grouping the bits of $\bar{q}_u$ by position gives $\bar{q}_u=[\bar{q}^{(0)}_u,\bar{q}^{(1)}_u,\bar{q}^{(2)}_u,\bar{q}^{(3)}_u]=[10_b,01_b,10_b,01_b]$. AND the database code with each plane, count the set bits, and add the four counts with their place-value weights.

$$ \lt \bar{x}_b,\bar{q}_u \gt = $$

$$ \sum_{j=0}^{3}2^j\cdot < \bar{x}_b,\bar{q}_u^{(j)} > = $$

$$ 2^0 * 0 + 2^1 * 1+2^2 * 0+2^3 * 1 = 10 $$

One vector comparison becomes four bitwise ANDs on D-bit strings, with population counts and a weighted sum. AVX-512 accelerates these operations. The original paper and implementation go further by combining RaBitQ with FastScan, which uses table lookups to improve throughput.

## 3. Beyond one bit per original dimension: MRQ

RaBitQ uses as many code bits as the vector has dimensions. That fixes the compression ratio. Our team developed **Minimized Residual Quantization (MRQ)** to let the data distribution guide both compression and distance correction. In our experiments, MRQ-IVF achieved up to three times the search efficiency of competing vector-quantization methods for approximate k-nearest-neighbor search at the same accuracy, using only one third as many quantization bits.

### Where does the variance go?

Many audio, image, and text embeddings have more than 1,000 dimensions. We examined the variance of each component after principal component analysis (PCA) and found a long-tailed distribution.

For the OpenAI-1536 text embeddings, the first 512 principal components capture close to 90% of the variance. The remaining roughly 1,000 components account for about 10%. We saw a similar pattern in the DEEP image embeddings: after PCA rotation, just 128 components retain about 90% of the original variance.

![Variance by PCA component for the DEEP and OpenAI-1536 datasets](fig4.png)

Figure 4: Component variance after PCA on DEEP and OpenAI-1536. In both datasets, most variance is concentrated in the leading components.

### Minimized Residual Quantization

This observation suggests projecting the data into a lower-dimensional space before applying quantization. The number of retained dimensions then controls the code length. To keep distance correction possible, MRQ also analyzes the error introduced by the discarded components.

For a vector $x \in \mathbb{R}^{D}$, write its coordinates in the orthonormal PCA basis as $(x_d,x_r)$. The first $d$ coordinates form the projection $x_d$ that RaBitQ quantizes. The remaining $r=D-d$ coordinates form the residual $x_r$. Applying the same basis to a query $q$ gives the following decomposition of squared Euclidean distance:

$$
\|x-q\|^2 = \|x_d-q_d\|^2 + \|x_r-q_r\|^2
$$

To compute the projected distance $||x_d-q_d||^2$, RaBitQ centers and normalizes the vectors. Let $c$ be the centroid of the projected data $x_d$. After normalization, we can express $||x_d - q_d||^2$ in terms of an inner product and vector norms. RaBitQ encodes the projected part using $d$ bits per database vector. What remains is the residual term $\|x_r-q_r\|^2$. Expanding it separates the contributions of the projection and the residual:

$$
||x-q||^2 = ||x_d -q_d||^2  + ||x_r||^2 + ||q_r||^2 -2 \cdot < x_r,q_r>
$$

The norm terms $||x_r||^2 + ||q_r||^2$ can be precomputed: store the database residual norm and compute the query residual norm once per search. The residual inner product $-2 \cdot < x_r,q_r>$ contributes the error term. RaBitQ estimates $||x_d -q_d||^2$ from the two PCA-projected vectors.

![The first 512 dimensions form the quantized projection and the remaining dimensions form the residual](fig5.png)

Figure 5: MRQ splits the PCA-rotated vector into a quantized part with most of the variance and a residual part with less variance.

### Experimental results

We also optimized cache locality in a variant called MRQ+. Shorter codes lower the cost of in-memory approximate nearest-neighbor search. On GIST, MRQ used one seventh as many quantization bits as RaBitQ and halved search latency. The reported performance gain relative to HNSW was fourfold.

![Recall at 20 versus latency for five search methods on GIST and DEEP](fig6.png)

Figure 6: Recall at 20 versus latency on GIST and DEEP for IVF-RaBitQ, IVF-MRQ, IVF-MRQ+, PEOs, and HNSW.

MRQ gains speed because each distance calculation processes fewer bits. Dimensionality reduction can reduce the accuracy of an individual distance estimate. The contribution of the residual dimensions to the overall quantization error depends strongly on the data distribution, as discussed in the MRQ paper.

## 4. Using RaBitQ in VSAG

> **Current documentation:** For up-to-date build and search parameters, `x+y` split storage, and disk-backed reranking recipes in current VSAG releases, see the [RaBitQ Quantization reference](https://vsag.io/docs/en/quantization/rabitq.html).

### Example configuration

This HGraph configuration enables RaBitQ and uses FP32 vectors on disk for reranking.

```c++
std::string hgraph_build_parameters = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 960,
        "index_param": {
            "base_quantization_type":"rabitq",
            "rabitq_use_fht":true,
            "rabitq_pca_dim":512,
            "rabitq_bits_per_dim_query":4,
            "use_reorder":true,
            "precise_file_path":"./rabitq_fht_500_36_reorder",
            "precise_quantization_type":"fp32",
            "precise_io_type":"buffer_io",
            "max_degree": 72,
            "ef_construction": 500
        }
    }
    )";
```

| Group | Parameter | Values | Purpose | Recommended setting |
| --- | --- | --- | --- | --- |
| Required | `base_quantization_type` | `"rabitq"` | Enables RaBitQ. | `"rabitq"` |
| | `use_reorder` | `true` | Reranks candidates using higher-precision vectors. | `true` |
| | `precise_quantization_type` | `"fp32"`, `"sq8"`, and others | Sets the representation of the higher-precision vectors. | Use `"fp32"` when accuracy is critical and `"sq8"` when memory is limited. |
| | `precise_io_type` | `"buffer_io"`, `"async_io"`, and others | Selects the I/O method for reranking vectors on disk. | `"buffer_io"` |
| | `precise_file_path` | File path | Locates the higher-precision vectors on disk. | Choose a path for the deployment. |
| Optional | `rabitq_use_fht` | `true` or `false` | Uses the fast Hadamard transform to accelerate search. A small accuracy loss is possible, with higher QPS in most scenarios tested. | `true` |
| | `rabitq_pca_dim` | Less than the input dimension, e.g. 512 for 1,024 dimensions | Applies PCA before quantization to further reduce memory use. | Use one half to three quarters of the input dimensions. A multiple of 256 helps SIMD efficiency. |
| | `rabitq_bits_per_dim_query` | `4` or `32` | Sets the query’s scalar quantization precision. Four bits can balance accuracy, throughput, and implementation cost. | For the HGraph version tested here, the authors recommend leaving the default of 32. The four-bit path showed limited gains pending FastScan support. |

Table 1. RaBitQ parameters in VSAG.

### Performance on GIST1M

We tested RaBitQ on GIST1M using VSAG commit `dec00f`. That implementation included the PCA step from MRQ. FastScan and the cache optimizations were outside the scope of this benchmark. Table 2 reports performance and memory use at recall above 90%.

| Quantization | QPS | Vector memory | Total memory |
| --- | ---: | ---: | ---: |
| FP32 | 528 | 3.57 GB (baseline) | 3.91 GB (baseline) |
| SQ8 | 558 | 0.89 GB (about 1/4) | 1.19 GB (about 1/3) |
| RaBitQ | **779 (about 1.5×)** | 0.11 GB (about 1/32) | 0.55 GB (about 1/8) |
| RaBitQ + PCA, 480 dimensions | 512 | **0.05 GB (about 1/64)** | **0.37 GB (about 1/10)** |

Table 2. HGraph throughput and memory use by quantization method, relative to the FP32 baseline.

RaBitQ and its PCA variant reduced vector memory by roughly 32 to 64 times, and total memory by roughly eight to ten times. Both used substantially less memory than SQ8. Plain RaBitQ also improved throughput, from 528 QPS with FP32 and 558 with SQ8 to 779. The 480-dimensional PCA variant had the smallest memory footprint and delivered 512 QPS.

## 5. Takeaways

RaBitQ compresses FP32 database coordinates by a factor of 32 while retaining high recall and accelerating distance calculations. Combining it with PCA and techniques from MRQ lets VSAG reach compression ratios of 64:1 or higher for the vector codes. A memory-constrained system can keep the original vectors on disk or in an external database and retrieve them for reranking. Searching the quantized vectors yielded up to a tenfold reduction in total memory in this benchmark. Plain RaBitQ also delivered a substantial QPS gain.

## 6. References

### Datasets

1. [OpenAI-1536 on Hugging Face](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M)
2. [OpenAI-3072 on Hugging Face](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M)
3. [GIST-1M](http://corpus-texmex.irisa.fr/)

### Papers and further reading

1. [RaBitQ paper](https://doi.org/10.1145/3654970)
2. [The authors’ introduction to RaBitQ](https://dev.to/gaoj0017/quantization-in-the-counterintuitive-high-dimensional-space-4feg)
3. [MRQ paper](https://arxiv.org/abs/2411.06158)

### Implementations

1. [VSAG](https://github.com/antgroup/vsag)
2. [RaBitQ](https://github.com/VectorDB-NTU/RaBitQ-Library)
3. [MRQ](https://github.com/mingyu-hkustgz/RESQ)
