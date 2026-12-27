# VSAG Index Analysis Tool (`analyze_index`, deprecated)

> **Deprecated:** the C++ `analyze_index` executable is deprecated and will be removed in a future
> release. Use the pip-installed CLI instead:
>
> ```bash
> pip install pyvsag
> pyvsag-analyze-index --help
> ```
>
> `pyvsag-analyze-index` supports HGraph indexes only; until it is removed, the deprecated C++
> `analyze_index` tool remains available for other index types. For HGraph indexes it reads the same
> index files and additionally produces the diagnosis report; the same pipeline is available from
> Python through `Index.get_stats()` / `Index.analyze()` and `pyvsag.analyze`.

The canonical documentation for index analysis (the `pyvsag-analyze-index` workflow) lives in the
website source tree.

- Local English docs: [docs/docs/en/src/tuning/diagnostics.md](../../docs/docs/en/src/tuning/diagnostics.md#index-diagnosis)
- Local Chinese docs: [docs/docs/zh/src/tuning/diagnostics.md](../../docs/docs/zh/src/tuning/diagnostics.md#索引诊断)
- English website: <https://vsag.io/docs/en/tuning/diagnostics.html#index-diagnosis>
- Chinese website: <https://vsag.io/docs/zh/tuning/diagnostics.html#索引诊断>
