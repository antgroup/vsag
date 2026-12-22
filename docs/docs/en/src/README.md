<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python, c, typescript
-->

# VSAG Documentation

VSAG is a C++ vector indexing library for similarity search across dense, sparse, and multi-vector collections, with bindings for Python (`pyvsag`), C, and Node.js / TypeScript (`vsag`). Released under the Apache 2.0 license, it provides configurable vector quantization, single-stage filtering, streaming and buffer persistence, and automated parameter tuning on Linux (`x86_64`, `aarch64`) and macOS (`arm64`).

| At a glance | Details |
| --- | --- |
| First steps | [Installation](guide/installation.md) -> [5-Minute Quickstart](guide/quickstart.md) -> [Core Concepts](guide/core_concepts.md) |
| Supported metrics | `l2` (squared Euclidean), `ip` (`1 - dot(q, x)`), `cosine` (`1 - cos(q, x)`) |
| Platforms | Linux (`x86_64`, `aarch64`, glibc 2.28+) and macOS Apple Silicon (`arm64`) |
| Runnable samples | C++ (`examples/cpp/103_index_hgraph.cpp`, `examples/cpp/403_persistent_streaming_load.cpp`) and Python (`examples/python/103_index_hgraph.py`) |
| License | Apache License 2.0 |

## Core capabilities

Start with the recommended Tier 1 defaults below unless your workload requires a specialized index or quantizer from the [Reference Manual](#how-to-navigate-this-book).

| Workload or area | Recommended defaults (Tier 1) | Reference |
| --- | --- | --- |
| Dense vector search | [HGraph](indexes/hgraph.md) (`"hgraph"`) for low-latency graph search and incremental updates; [IVF](indexes/ivf.md) (`"ivf"`) for bucket-partitioned batch or SSD-backed scans. | [Dense Vector Search](scenarios/dense_search.md), [Indexes](indexes/) |
| Sparse vector search | [SINDI_V2](indexes/sindi_v2.md) (`"sindi_v2"`) for BM25 and learned sparse vectors on `ip`, supporting in-memory and disk-backed inverted lists. | [Sparse Vector Search](scenarios/sparse_search.md), [SINDI_V2](indexes/sindi_v2.md) |
| Multi-vector (MaxSim) search | [SIMQ](indexes/simq.md) (`"simq"`) for ColBERT-style token sets scored with MaxSim aggregation and quantized candidate pruning. | [Multi-Vector Search](scenarios/multi_vector_search.md), [SIMQ](indexes/simq.md) |
| Quantization & reorder | `fp32` and `fp16` without training; `sq8` / `sq8_uniform` and `rabitq` ([`x+y` split](quantization/rabitq_split.md)) with optional `use_reorder: true` precise reranking. | [Quantization](quantization/) |
| Filtering & persistence | In-traversal ID and attribute predicates (`Bitset`, callback, `Filter`, `AttributeSet`); persistence via `SerializeStreaming` / `Index::Load` or `BinarySet` / `ReaderSet`. | [Filtering and Hybrid Search](advanced/filtered_search.md), [Persistence and Loading](scenarios/persistence.md) |
| Language bindings | C++17+ public headers (`include/vsag/vsag.h`), Python 3.10+ ([`pyvsag`](guide/pyvsag.md)), versioned [C API](guide/c_api.md) (`include/vsag/vsag_c_api.h`), and [Node.js / TypeScript (`vsag`)](api/typescript.md). | [C++ API](api/), [Python (`pyvsag`)](guide/pyvsag.md), [C API](guide/c_api.md), [Node.js / TypeScript (`vsag`)](api/typescript.md) |

Specialized options cover workloads outside those defaults:

- **Specialized indexes**: [LazyHGraph](indexes/lazy_hgraph.md) starts small `float32`, `float16`, or `bfloat16` collections as exact scans before converting to a graph; [Pyramid](indexes/pyramid.md) scopes queries by `/` hierarchical path prefixes (see [Multi-Tenant and Partitioned Search](scenarios/multi_tenant_search.md)); [BruteForce](indexes/brute_force.md) and [WARP](indexes/warp.md) provide exact single-vector and multi-vector baselines.
- **Specialized compression**: [Product Quantization (`pq`)](quantization/pq.md), [PQ FastScan (`pqfs`)](quantization/pqfs.md), [SAQ](quantization/saq.md), and [Transform Quantizer (`tq`)](quantization/quantization_transform.md) address tighter memory budgets or skewed vector distributions.
- **Evaluation and auto-tuning**: [AutoTune](tuning/autotune_and_eval.md#autotune) and the [Evaluation Tool](tuning/autotune_and_eval.md#evaluation-tool) search build and query parameter combinations against target recall thresholds.
- **Lightweight runtime**: [VSAG Lite](development/lite_first.md) (`[Experimental]`) builds a reduced-dependency standalone C++17 subset for resource-constrained deployments.

## How to navigate this book

This documentation is organized into five parts matching the sidebar navigation:

- **Start Here** — Set up your environment and learn the core abstractions before writing application code:
  - [Installation](guide/installation.md): install prebuilt `pyvsag`, `vsag`, or C++/C archives, or compile from Docker or source.
  - [5-Minute Quickstart](guide/quickstart.md): build, query, save, and reload an `hgraph` index in Python and C++.
  - [Core Concepts](guide/core_concepts.md): review `Dataset` memory ownership, distance metric formulas, base-plus-reorder quantization, and Build/Search JSON parameter schemas.
- **Scenario Guides** — Implement specific retrieval, persistence, and index-lifecycle workflows:
  - Vector modalities and isolation: [Dense Vector Search](scenarios/dense_search.md), [Sparse Vector Search](scenarios/sparse_search.md), [Multi-Vector Search](scenarios/multi_vector_search.md), and [Multi-Tenant and Partitioned Search](scenarios/multi_tenant_search.md).
  - Search and filtering modes: [Filtering and Hybrid Search](advanced/filtered_search.md), [Extra Info](advanced/extra_info.md), and [Query Modes: Range, Iterator, and ID Distance](scenarios/query_modes.md).
  - Persistence and disk layouts: [Disk-Backed and Low-Memory Search](scenarios/disk_search.md) and [Persistence and Loading](scenarios/persistence.md).
  - Construction and updates: [Index Lifecycle and Updates](scenarios/index_lifecycle.md).
- **Selection, Tuning, and Production** — Select configurations, measure recall versus throughput, and integrate with host runtime resources:
  - Selection and parameter tuning: [Index and Quantizer Selection Guide](tuning/selection_guide.md), [Automated Tuning and Evaluation](tuning/autotune_and_eval.md), and [Online tuning (`Index::Tune`)](tuning/diagnostics.md#online-tuning).
  - Benchmarking and diagnostics: [Online Optimization and Diagnostics](tuning/diagnostics.md), [Index diagnosis (`pyvsag-analyze-index`)](tuning/diagnostics.md#index-diagnosis), and [Per-query search statistics](tuning/diagnostics.md#search-statistics).
  - Host runtime integration: [Production Runtime Integration](tuning/runtime_integration.md) (custom `Allocator`, `ThreadPool`, per-search allocator, custom `Reader` IO, `Logger`, and binary compatibility checks).
- **Reference Manual** — Look up exact JSON keys, data types, and public API contracts:
  - Algorithms and compression: [Indexes](indexes/), [Quantization](quantization/), and [Index Parameters](resources/index_parameters.md).
  - Language APIs: [C++ API Reference](api/), [Python (`pyvsag`)](guide/pyvsag.md), [C API](guide/c_api.md), and [Node.js / TypeScript (vsag)](api/typescript.md).
  - Lightweight subset: [VSAG Lite](development/lite_first.md) (`[Experimental]`).
- **Contributing and Project** — Build and test VSAG from source, contribute changes, or consult project records:
  - Source builds and layout: [Building](development/building.md), [Offline / Air-gapped Builds](development/offline_build.md), [Code Structure](development/code_structure.md), and [Running Tests](development/testing.md).
  - Contribution workflow: [Contributing](development/contributing.md), [C++ Coding Guide](development/coding_style.md), [New Index Integration Checklist](development/new_index_checklist.md), and [Filing Issues with an AI Agent](resources/filing_issues_with_agent.md).
  - Project resources: [FAQ](resources/faq.md), [Release Notes](resources/release_notes.md), [Research Papers](resources/research_papers.md), [Related Projects](resources/related_projects.md), [Community](resources/community.md), and [Contributors](misc/contributors.md).

If you are evaluating VSAG for the first time, complete **Start Here** end to end before tuning index parameters. If you already run an index in production and need higher throughput, lower memory usage, or custom host allocators and I/O readers, jump directly to **Selection, Tuning, and Production** and the corresponding **Reference Manual** page.

## Using VSAG with AI assistants

VSAG publishes machine-readable documentation, JSON Schemas, and a packaged coding-agent skill for LLM chat tools, IDE `@Docs` indexers, and automated validators:

- **Doc crawlers and IDE `@Docs`**: index <https://vsag.io/llms.txt> (5-Part catalog of raw `.md` URLs with tier tags), or fetch any single page as raw Markdown via the top-bar **Copy Markdown** button or by replacing `.html` with `.md` (`README.md` for directory URLs ending in `/` or `/index.html`).
- **Single-file chat context**: attach <https://vsag.io/llms-core.txt> when prompting an LLM directly (includes full Tier 1 pages and concise Tier 2 quick-starts while omitting experimental or legacy features and contributor internals).
- **JSON configuration validation**: validate `CreateIndex` and `KnnSearch` JSON payloads against the Draft 2020-12 schemas at <https://vsag.io/docs/schemas/index-build.schema.json> and <https://vsag.io/docs/schemas/index-search.schema.json>.
- **Local coding-agent skill (`vsag-usage`)**: after `pip install pyvsag`, run `pyvsag skill --path` (or `pyvsag.get_skill_path()` in Python; `pyvsag skill --print` outputs `SKILL.md`) to attach the bundled skill in Claude Code, Cursor, Codex, or Antigravity.

## Project links

- **GitHub repository**: <https://github.com/antgroup/vsag>
- **Releases and prebuilt archives**: <https://github.com/antgroup/vsag/releases>
- **Issue tracker**: <https://github.com/antgroup/vsag/issues>
- **VSAG Blog**: <https://vsag.io/blogs/en/>
- **Chinese documentation**: <https://vsag.io/docs/zh/>
