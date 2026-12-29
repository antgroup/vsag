# VSAG 索引分析工具（`analyze_index`，已废弃）

> **已废弃：** C++ 可执行文件 `analyze_index` 已废弃，将在后续版本中移除。请改用 pip 安装的 CLI：
>
> ```bash
> pip install pyvsag
> pyvsag-analyze-index --help
> ```
>
> `pyvsag-analyze-index` 仅支持 HGraph 索引；在移除之前，其它索引类型仍可使用（已废弃的）C++
> `analyze_index` 工具。对 HGraph 索引，它读取同样的索引文件，并能额外生成诊断报告；同一套流程
> 也可以通过 Python 的 `Index.get_stats()` / `Index.analyze()` 与 `pyvsag.analyze` 使用。

索引分析（`pyvsag-analyze-index` 工作流）的规范文档位于网站源码目录。

- 本地英文文档：[docs/docs/en/src/tuning/diagnostics.md](../../docs/docs/en/src/tuning/diagnostics.md#index-diagnosis)
- 本地中文文档：[docs/docs/zh/src/tuning/diagnostics.md](../../docs/docs/zh/src/tuning/diagnostics.md#索引诊断)
- 英文网站：<https://vsag.io/docs/en/tuning/diagnostics.html#index-diagnosis>
- 中文网站：<https://vsag.io/docs/zh/tuning/diagnostics.html#索引诊断>
