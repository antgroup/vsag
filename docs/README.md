# VSAG Documentation

The canonical user-facing documentation lives under `docs/docs/` and is published at
<https://vsag.io/docs>.

Use the local links when working in the repository, and use the website links when you want the
published documentation.

## English

| Topic | Local source | Website |
| --- | --- | --- |
| Documentation home | [docs/docs/en/src/README.md](docs/en/src/README.md) | <https://vsag.io/docs/> |
| Index overview | [docs/docs/en/src/indexes/README.md](docs/en/src/indexes/README.md) | <https://vsag.io/docs/indexes/> |
| HGraph | [docs/docs/en/src/indexes/hgraph.md](docs/en/src/indexes/hgraph.md) | <https://vsag.io/docs/indexes/hgraph.html> |
| IVF | [docs/docs/en/src/indexes/ivf.md](docs/en/src/indexes/ivf.md) | <https://vsag.io/docs/indexes/ivf.html> |
| SINDI | [docs/docs/en/src/indexes/sindi.md](docs/en/src/indexes/sindi.md) | <https://vsag.io/docs/indexes/sindi.html> |
| BruteForce | [docs/docs/en/src/indexes/brute_force.md](docs/en/src/indexes/brute_force.md) | <https://vsag.io/docs/indexes/brute_force.html> |
| Disk-backed and low-memory search | [docs/docs/en/src/scenarios/disk_search.md](docs/en/src/scenarios/disk_search.md) | <https://vsag.io/docs/scenarios/disk_search.html> |
| Persistence and loading | [docs/docs/en/src/scenarios/persistence.md](docs/en/src/scenarios/persistence.md) | <https://vsag.io/docs/scenarios/persistence.html> |
| Index lifecycle and updates | [docs/docs/en/src/scenarios/index_lifecycle.md](docs/en/src/scenarios/index_lifecycle.md) | <https://vsag.io/docs/scenarios/index_lifecycle.html> |
| Index and quantizer selection | [docs/docs/en/src/tuning/selection_guide.md](docs/en/src/tuning/selection_guide.md) | <https://vsag.io/docs/tuning/selection_guide.html> |
| Automated tuning and evaluation (`autotune`, `eval_performance`, HDF5 format) | [docs/docs/en/src/tuning/autotune_and_eval.md](docs/en/src/tuning/autotune_and_eval.md) | <https://vsag.io/docs/tuning/autotune_and_eval.html> |
| Online optimization and diagnostics (`Index::Tune`, `pyvsag-analyze-index`) | [docs/docs/en/src/tuning/diagnostics.md](docs/en/src/tuning/diagnostics.md) | <https://vsag.io/docs/tuning/diagnostics.html> |
| Production runtime integration (memory, custom IO, compatibility check) | [docs/docs/en/src/tuning/runtime_integration.md](docs/en/src/tuning/runtime_integration.md) | <https://vsag.io/docs/tuning/runtime_integration.html> |

## Chinese

| Topic | Local source | Website |
| --- | --- | --- |
| Documentation home | [docs/docs/zh/src/README.md](docs/zh/src/README.md) | <https://vsag.io/docs/zh/> |
| Index overview | [docs/docs/zh/src/indexes/README.md](docs/zh/src/indexes/README.md) | <https://vsag.io/docs/zh/indexes/> |
| HGraph | [docs/docs/zh/src/indexes/hgraph.md](docs/zh/src/indexes/hgraph.md) | <https://vsag.io/docs/zh/indexes/hgraph.html> |
| IVF | [docs/docs/zh/src/indexes/ivf.md](docs/zh/src/indexes/ivf.md) | <https://vsag.io/docs/zh/indexes/ivf.html> |
| SINDI | [docs/docs/zh/src/indexes/sindi.md](docs/zh/src/indexes/sindi.md) | <https://vsag.io/docs/zh/indexes/sindi.html> |
| BruteForce | [docs/docs/zh/src/indexes/brute_force.md](docs/zh/src/indexes/brute_force.md) | <https://vsag.io/docs/zh/indexes/brute_force.html> |
| 磁盘与低内存检索 | [docs/docs/zh/src/scenarios/disk_search.md](docs/zh/src/scenarios/disk_search.md) | <https://vsag.io/docs/zh/scenarios/disk_search.html> |
| 持久化与加载 | [docs/docs/zh/src/scenarios/persistence.md](docs/zh/src/scenarios/persistence.md) | <https://vsag.io/docs/zh/scenarios/persistence.html> |
| 索引生命周期与增量更新 | [docs/docs/zh/src/scenarios/index_lifecycle.md](docs/zh/src/scenarios/index_lifecycle.md) | <https://vsag.io/docs/zh/scenarios/index_lifecycle.html> |
| 索引与量化选型指南 | [docs/docs/zh/src/tuning/selection_guide.md](docs/zh/src/tuning/selection_guide.md) | <https://vsag.io/docs/zh/tuning/selection_guide.html> |
| 自动调优与性能评估（`autotune`、`eval_performance`、HDF5 格式） | [docs/docs/zh/src/tuning/autotune_and_eval.md](docs/zh/src/tuning/autotune_and_eval.md) | <https://vsag.io/docs/zh/tuning/autotune_and_eval.html> |
| 在线调优与索引诊断（`Index::Tune`、`pyvsag-analyze-index`） | [docs/docs/zh/src/tuning/diagnostics.md](docs/zh/src/tuning/diagnostics.md) | <https://vsag.io/docs/zh/tuning/diagnostics.html> |
| 生产运行时与内核集成（内存管理、自定义 IO、兼容性检查） | [docs/docs/zh/src/tuning/runtime_integration.md](docs/zh/src/tuning/runtime_integration.md) | <https://vsag.io/docs/zh/tuning/runtime_integration.html> |

## Historical Design Notes

The remaining top-level markdown files in `docs/` are design notes that have not been fully
merged into the website source yet. Keep new user-facing documentation in `docs/docs/{en,zh}/src/`.

## Validation

Before submitting documentation changes, run:

```bash
node .github/scripts/check-docs.mjs
```

The checker verifies English/Chinese file parity, `SUMMARY.md` coverage, local links and anchors,
mdBook-safe overview links, and backticked references to repository files. To verify rendering as
well, build each affected book with `mdbook build`.
