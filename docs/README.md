# VSAG Documentation

The canonical user-facing documentation lives under `docs/docs/{en,zh}/src/` in a 5-Part architecture and is published at <https://vsag.io/docs/en/> (English) and <https://vsag.io/docs/zh/> (Chinese).

Use the local links when working in the repository, and use the website links when reading or sharing the published documentation.

## English

| Topic | Local source | Website |
| --- | --- | --- |
| Documentation home | [docs/docs/en/src/README.md](docs/en/src/README.md) | <https://vsag.io/docs/en/> |
| Installation | [docs/docs/en/src/guide/installation.md](docs/en/src/guide/installation.md) | <https://vsag.io/docs/en/guide/installation.html> |
| 5-Minute Quickstart | [docs/docs/en/src/guide/quickstart.md](docs/en/src/guide/quickstart.md) | <https://vsag.io/docs/en/guide/quickstart.html> |
| Core Concepts | [docs/docs/en/src/guide/core_concepts.md](docs/en/src/guide/core_concepts.md) | <https://vsag.io/docs/en/guide/core_concepts.html> |
| Dense Vector Search | [docs/docs/en/src/scenarios/dense_search.md](docs/en/src/scenarios/dense_search.md) | <https://vsag.io/docs/en/scenarios/dense_search.html> |
| Sparse Vector Search (`SINDI_V2`) | [docs/docs/en/src/scenarios/sparse_search.md](docs/en/src/scenarios/sparse_search.md) | <https://vsag.io/docs/en/scenarios/sparse_search.html> |
| Multi-Vector Search (`SIMQ` / ColBERT MaxSim) | [docs/docs/en/src/scenarios/multi_vector_search.md](docs/en/src/scenarios/multi_vector_search.md) | <https://vsag.io/docs/en/scenarios/multi_vector_search.html> |
| Filtering and Hybrid Search | [docs/docs/en/src/advanced/filtered_search.md](docs/en/src/advanced/filtered_search.md) | <https://vsag.io/docs/en/advanced/filtered_search.html> |
| Extra Info | [docs/docs/en/src/advanced/extra_info.md](docs/en/src/advanced/extra_info.md) | <https://vsag.io/docs/en/advanced/extra_info.html> |
| Query Modes: Range, Iterator, and ID Distance | [docs/docs/en/src/scenarios/query_modes.md](docs/en/src/scenarios/query_modes.md) | <https://vsag.io/docs/en/scenarios/query_modes.html> |
| Multi-Tenant and Partitioned Search | [docs/docs/en/src/scenarios/multi_tenant_search.md](docs/en/src/scenarios/multi_tenant_search.md) | <https://vsag.io/docs/en/scenarios/multi_tenant_search.html> |
| Disk-Backed and Low-Memory Search | [docs/docs/en/src/scenarios/disk_search.md](docs/en/src/scenarios/disk_search.md) | <https://vsag.io/docs/en/scenarios/disk_search.html> |
| Persistence and Loading | [docs/docs/en/src/scenarios/persistence.md](docs/en/src/scenarios/persistence.md) | <https://vsag.io/docs/en/scenarios/persistence.html> |
| Index Lifecycle and Updates | [docs/docs/en/src/scenarios/index_lifecycle.md](docs/en/src/scenarios/index_lifecycle.md) | <https://vsag.io/docs/en/scenarios/index_lifecycle.html> |
| Index and Quantizer Selection Guide | [docs/docs/en/src/tuning/selection_guide.md](docs/en/src/tuning/selection_guide.md) | <https://vsag.io/docs/en/tuning/selection_guide.html> |
| Automated Tuning and Evaluation (`AutoTune`, `eval_performance`) | [docs/docs/en/src/tuning/autotune_and_eval.md](docs/en/src/tuning/autotune_and_eval.md) | <https://vsag.io/docs/en/tuning/autotune_and_eval.html> |
| Dataset Profiling (`profile_dataset`) | [docs/docs/en/src/tuning/profile_dataset.md](docs/en/src/tuning/profile_dataset.md) | <https://vsag.io/docs/en/tuning/profile_dataset.html> |
| Online Optimization and Diagnostics (`Index::Tune`, `pyvsag-analyze-index`) | [docs/docs/en/src/tuning/diagnostics.md](docs/en/src/tuning/diagnostics.md) | <https://vsag.io/docs/en/tuning/diagnostics.html> |
| Production Runtime Integration | [docs/docs/en/src/tuning/runtime_integration.md](docs/en/src/tuning/runtime_integration.md) | <https://vsag.io/docs/en/tuning/runtime_integration.html> |
| Index Overview | [docs/docs/en/src/indexes/README.md](docs/en/src/indexes/README.md) | <https://vsag.io/docs/en/indexes/> |
| HGraph (Tier 1 dense default) | [docs/docs/en/src/indexes/hgraph.md](docs/en/src/indexes/hgraph.md) | <https://vsag.io/docs/en/indexes/hgraph.html> |
| IVF (Tier 1 partitioned / batch dense) | [docs/docs/en/src/indexes/ivf.md](docs/en/src/indexes/ivf.md) | <https://vsag.io/docs/en/indexes/ivf.html> |
| SINDI_V2 (Tier 1 sparse in-memory & disk) | [docs/docs/en/src/indexes/sindi_v2.md](docs/en/src/indexes/sindi_v2.md) | <https://vsag.io/docs/en/indexes/sindi_v2.html> |
| SIMQ (Tier 1 multi-vector MaxSim) | [docs/docs/en/src/indexes/simq.md](docs/en/src/indexes/simq.md) | <https://vsag.io/docs/en/indexes/simq.html> |
| LazyHGraph (Tier 2 adaptive dense) | [docs/docs/en/src/indexes/lazy_hgraph.md](docs/en/src/indexes/lazy_hgraph.md) | <https://vsag.io/docs/en/indexes/lazy_hgraph.html> |
| Pyramid (Tier 2 multi-tenant paths) | [docs/docs/en/src/indexes/pyramid.md](docs/en/src/indexes/pyramid.md) | <https://vsag.io/docs/en/indexes/pyramid.html> |
| BruteForce (Tier 2 exact baseline) | [docs/docs/en/src/indexes/brute_force.md](docs/en/src/indexes/brute_force.md) | <https://vsag.io/docs/en/indexes/brute_force.html> |
| WARP (Tier 2 exact MaxSim baseline) | [docs/docs/en/src/indexes/warp.md](docs/en/src/indexes/warp.md) | <https://vsag.io/docs/en/indexes/warp.html> |
| Quantization Overview (`fp16`, `sq8`, `rabitq`, `saq`) | [docs/docs/en/src/quantization/README.md](docs/en/src/quantization/README.md) | <https://vsag.io/docs/en/quantization/> |
| Index Parameters Reference | [docs/docs/en/src/resources/index_parameters.md](docs/en/src/resources/index_parameters.md) | <https://vsag.io/docs/en/resources/index_parameters.html> |
| C++ API Reference | [docs/docs/en/src/api/README.md](docs/en/src/api/README.md) | <https://vsag.io/docs/en/api/> |
| Python (`pyvsag`) | [docs/docs/en/src/guide/pyvsag.md](docs/en/src/guide/pyvsag.md) | <https://vsag.io/docs/en/guide/pyvsag.html> |
| C API | [docs/docs/en/src/guide/c_api.md](docs/en/src/guide/c_api.md) | <https://vsag.io/docs/en/guide/c_api.html> |
| Node.js / TypeScript (`vsag`) | [docs/docs/en/src/api/typescript.md](docs/en/src/api/typescript.md) | <https://vsag.io/docs/en/api/typescript.html> |
| Release Notes | [docs/docs/en/src/resources/release_notes.md](docs/en/src/resources/release_notes.md) | <https://vsag.io/docs/en/resources/release_notes.html> |

## Chinese

| Topic | Local source | Website |
| --- | --- | --- |
| 文档首页 | [docs/docs/zh/src/README.md](docs/zh/src/README.md) | <https://vsag.io/docs/zh/> |
| 安装 | [docs/docs/zh/src/guide/installation.md](docs/zh/src/guide/installation.md) | <https://vsag.io/docs/zh/guide/installation.html> |
| 5 分钟快速上手 | [docs/docs/zh/src/guide/quickstart.md](docs/zh/src/guide/quickstart.md) | <https://vsag.io/docs/zh/guide/quickstart.html> |
| 核心概念 | [docs/docs/zh/src/guide/core_concepts.md](docs/zh/src/guide/core_concepts.md) | <https://vsag.io/docs/zh/guide/core_concepts.html> |
| 稠密向量检索 | [docs/docs/zh/src/scenarios/dense_search.md](docs/zh/src/scenarios/dense_search.md) | <https://vsag.io/docs/zh/scenarios/dense_search.html> |
| 稀疏向量检索（`SINDI_V2`） | [docs/docs/zh/src/scenarios/sparse_search.md](docs/zh/src/scenarios/sparse_search.md) | <https://vsag.io/docs/zh/scenarios/sparse_search.html> |
| 多向量检索（`SIMQ` / ColBERT MaxSim） | [docs/docs/zh/src/scenarios/multi_vector_search.md](docs/zh/src/scenarios/multi_vector_search.md) | <https://vsag.io/docs/zh/scenarios/multi_vector_search.html> |
| 过滤与混合搜索 | [docs/docs/zh/src/advanced/filtered_search.md](docs/zh/src/advanced/filtered_search.md) | <https://vsag.io/docs/zh/advanced/filtered_search.html> |
| Extra Info（附加信息） | [docs/docs/zh/src/advanced/extra_info.md](docs/zh/src/advanced/extra_info.md) | <https://vsag.io/docs/zh/advanced/extra_info.html> |
| 查询模式：范围、迭代与按 ID 算距离 | [docs/docs/zh/src/scenarios/query_modes.md](docs/zh/src/scenarios/query_modes.md) | <https://vsag.io/docs/zh/scenarios/query_modes.html> |
| 多租户与分区检索 | [docs/docs/zh/src/scenarios/multi_tenant_search.md](docs/zh/src/scenarios/multi_tenant_search.md) | <https://vsag.io/docs/zh/scenarios/multi_tenant_search.html> |
| 磁盘与低内存检索 | [docs/docs/zh/src/scenarios/disk_search.md](docs/zh/src/scenarios/disk_search.md) | <https://vsag.io/docs/zh/scenarios/disk_search.html> |
| 持久化与加载 | [docs/docs/zh/src/scenarios/persistence.md](docs/zh/src/scenarios/persistence.md) | <https://vsag.io/docs/zh/scenarios/persistence.html> |
| 索引生命周期与增量更新 | [docs/docs/zh/src/scenarios/index_lifecycle.md](docs/zh/src/scenarios/index_lifecycle.md) | <https://vsag.io/docs/zh/scenarios/index_lifecycle.html> |
| 索引与量化选型指南 | [docs/docs/zh/src/tuning/selection_guide.md](docs/zh/src/tuning/selection_guide.md) | <https://vsag.io/docs/zh/tuning/selection_guide.html> |
| 自动调优与性能评估（`AutoTune`、`eval_performance`） | [docs/docs/zh/src/tuning/autotune_and_eval.md](docs/zh/src/tuning/autotune_and_eval.md) | <https://vsag.io/docs/zh/tuning/autotune_and_eval.html> |
| 数据集特征分析（`profile_dataset`） | [docs/docs/zh/src/tuning/profile_dataset.md](docs/zh/src/tuning/profile_dataset.md) | <https://vsag.io/docs/zh/tuning/profile_dataset.html> |
| 在线调优与索引诊断（`Index::Tune`、`pyvsag-analyze-index`） | [docs/docs/zh/src/tuning/diagnostics.md](docs/zh/src/tuning/diagnostics.md) | <https://vsag.io/docs/zh/tuning/diagnostics.html> |
| 生产运行时与内核集成 | [docs/docs/zh/src/tuning/runtime_integration.md](docs/zh/src/tuning/runtime_integration.md) | <https://vsag.io/docs/zh/tuning/runtime_integration.html> |
| 索引总览 | [docs/docs/zh/src/indexes/README.md](docs/zh/src/indexes/README.md) | <https://vsag.io/docs/zh/indexes/> |
| HGraph（Tier 1 稠密默认） | [docs/docs/zh/src/indexes/hgraph.md](docs/zh/src/indexes/hgraph.md) | <https://vsag.io/docs/zh/indexes/hgraph.html> |
| IVF（Tier 1 分区与批量稠密检索） | [docs/docs/zh/src/indexes/ivf.md](docs/zh/src/indexes/ivf.md) | <https://vsag.io/docs/zh/indexes/ivf.html> |
| SINDI_V2（Tier 1 内存与磁盘稀疏检索） | [docs/docs/zh/src/indexes/sindi_v2.md](docs/zh/src/indexes/sindi_v2.md) | <https://vsag.io/docs/zh/indexes/sindi_v2.html> |
| SIMQ（Tier 1 多向量 MaxSim） | [docs/docs/zh/src/indexes/simq.md](docs/zh/src/indexes/simq.md) | <https://vsag.io/docs/zh/indexes/simq.html> |
| LazyHGraph（Tier 2 自适应稠密索引） | [docs/docs/zh/src/indexes/lazy_hgraph.md](docs/zh/src/indexes/lazy_hgraph.md) | <https://vsag.io/docs/zh/indexes/lazy_hgraph.html> |
| Pyramid（Tier 2 多租户路径索引） | [docs/docs/zh/src/indexes/pyramid.md](docs/zh/src/indexes/pyramid.md) | <https://vsag.io/docs/zh/indexes/pyramid.html> |
| BruteForce（Tier 2 精确基线） | [docs/docs/zh/src/indexes/brute_force.md](docs/zh/src/indexes/brute_force.md) | <https://vsag.io/docs/zh/indexes/brute_force.html> |
| WARP（Tier 2 精确多向量 MaxSim 基线） | [docs/docs/zh/src/indexes/warp.md](docs/zh/src/indexes/warp.md) | <https://vsag.io/docs/zh/indexes/warp.html> |
| 量化总览（`fp16`、`sq8`、`rabitq`、`saq`） | [docs/docs/zh/src/quantization/README.md](docs/zh/src/quantization/README.md) | <https://vsag.io/docs/zh/quantization/> |
| 索引参数参考 | [docs/docs/zh/src/resources/index_parameters.md](docs/zh/src/resources/index_parameters.md) | <https://vsag.io/docs/zh/resources/index_parameters.html> |
| C++ API 参考 | [docs/docs/zh/src/api/README.md](docs/zh/src/api/README.md) | <https://vsag.io/docs/zh/api/> |
| Python (`pyvsag`) | [docs/docs/zh/src/guide/pyvsag.md](docs/zh/src/guide/pyvsag.md) | <https://vsag.io/docs/zh/guide/pyvsag.html> |
| C API | [docs/docs/zh/src/guide/c_api.md](docs/zh/src/guide/c_api.md) | <https://vsag.io/docs/zh/guide/c_api.html> |
| Node.js / TypeScript（`vsag`） | [docs/docs/zh/src/api/typescript.md](docs/zh/src/api/typescript.md) | <https://vsag.io/docs/zh/api/typescript.html> |
| 版本日志 | [docs/docs/zh/src/resources/release_notes.md](docs/zh/src/resources/release_notes.md) | <https://vsag.io/docs/zh/resources/release_notes.html> |

## AI-Native Context, Schemas, and Landing Assets

| Resource | Local path | Published URL / Discovery |
| --- | --- | --- |
| Build & Search JSON Schemas (Draft 2020-12) | [docs/schemas/README.md](schemas/README.md) | <https://vsag.io/docs/schemas/index-build.schema.json>, <https://vsag.io/docs/schemas/index-search.schema.json> |
| Documentation index for LLMs (`llms.txt`) | [docs/landing/llms.txt](landing/llms.txt) | <https://vsag.io/llms.txt> |
| Core caller context bundle (`llms-core.txt`) | [docs/landing/llms-core.txt](landing/llms-core.txt) | <https://vsag.io/llms-core.txt> |
| VSAG coding-agent skill (`vsag-usage`) | [skills/vsag-usage/SKILL.md](../skills/vsag-usage/SKILL.md), [references/json-recipes.md](../skills/vsag-usage/references/json-recipes.md) | Bundled in `pyvsag` (`pyvsag.get_skill_path()`, `pyvsag skill --path`) |
| Landing page | [docs/landing/index.html](landing/index.html) | <https://vsag.io/> |
| Agent authoring & style rules | [docs/agents/docs-map.md](agents/docs-map.md), [docs/agents/docs-style-guide.md](agents/docs-style-guide.md) | In-repository contributor & AI agent guidance |

## Validation

Before submitting documentation changes, run from the repository root:

```bash
node .github/scripts/check-docs.mjs
node --test .github/scripts/*.test.mjs
```

`check-docs.mjs` verifies English/Chinese file parity, `SUMMARY.md` navigation coverage, local links and anchors, mdBook redirects, `<!-- vsag-doc -->` metadata and style rules (table-cell brevity and caller-facing path isolation), JSON Schema conformance across doc JSON blocks, and `llms.txt` / `llms-core.txt` freshness. After editing pages under `docs/docs/en/src/`, regenerate the LLM bundles with `node .github/scripts/generate-llms-txt.mjs`. To verify HTML rendering locally, run `mdbook build docs/docs/en` and `mdbook build docs/docs/zh`.
