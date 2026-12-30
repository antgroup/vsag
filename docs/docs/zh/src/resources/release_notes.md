<!-- vsag-doc
tier: 3
category: project
status: recommended
-->

# 版本日志

VSAG 网站按 `MAJOR.MINOR` 系列维护版本日志，每个系列一个页面，覆盖该系列的首个版本和后续全部补丁版本。
逐 tag 的完整 PR 清单、发布产物和贡献者名单，请以 [GitHub Releases](https://github.com/antgroup/vsag/releases) 为准。

## 版本系列

| 系列 | 首个版本 | 最新补丁 | 维护分支 | 状态 |
| --- | --- | --- | --- | --- |
| [VSAG 1.1](release_notes/v1.1.md) | [v1.1.0](https://github.com/antgroup/vsag/releases/tag/v1.1.0)，2026 年 10 月 24 日 | `v1.1.0` | `main` | 最新功能版本 |
| [VSAG 1.0](release_notes/v1.0.md) | [v1.0.0](https://github.com/antgroup/vsag/releases/tag/v1.0.0)，2026 年 7 月 12 日 | [v1.0.4](https://github.com/antgroup/vsag/releases/tag/v1.0.4)，2026 年 12 月 18 日 | `1.0` | 长期支持（LTS） |

表中日期均为 GitHub Release 的发布日期（UTC）。VSAG 1.0 作为 LTS 系列在 `1.0` 分支上持续维护，
因此其补丁版本可能晚于 `v1.1.0` 发布（`v1.0.3` 和 `v1.0.4` 即是如此），内容以从 `main` 回合的修复为主。

## 版本与日志归档方式

- Release tag 采用 `vMAJOR.MINOR.PATCH` 形式。
- 网站按 `MAJOR.MINOR` 聚合 tag，在一个页面中说明整个系列；发布补丁版本时更新所属系列页面，不再新建页面。
- 后续系列沿用相同结构，例如 `v1.2`、`v2.0`。

## 如何获取特定版本

### C++ / 源码

```bash
git checkout vX.Y.Z
make release
```

每个 GitHub Release 还附带 Linux `x86_64` 预编译 C++ 包：`vsag-vX.Y.Z-cxx11-abi.tar.gz` 与
`vsag-vX.Y.Z-pre-cxx11-abi.tar.gz`。各包对应的 ABI 与 glibc 基线参见[安装指南](../guide/installation.md)。

### Python

`pyvsag` 的版本号独立于 C++ core tag，并非每个 core tag 都有对应的 `pyvsag` 版本。
请先在 [PyPI](https://pypi.org/project/pyvsag/) 查看已发布版本，再安装指定的精确版本：

```bash
pip install pyvsag==X.Y.Z
```

- **当前 wheel：** 现行发布流程及其 `X.Y.0.devN` 开发版，每个版本发布三个 `py3-none` wheel，均支持 CPython 3.10 及以上：
  - `manylinux_2_28_x86_64` 与 `manylinux_2_28_aarch64`（Linux，glibc 2.28 及以上）；
  - `macosx_15_0_arm64`（Apple Silicon 上的 macOS 15 及以上）。
- **早期 wheel：** `0.18.5` 等早期稳定版本为每个 CPython 版本（最低到 3.6）各发布一个 `manylinux2014` wheel。
  如需更老的解释器或 glibc，请固定到这些版本。
- **开发版：** 执行 `pip install --pre pyvsag` 安装最新开发版。

仓库中的 C 与 Node.js/TypeScript 绑定各自独立发布。
具体支持范围和打包状态，请以对应版本系列页面和仓库示例为准。

## 升级建议

- 升级前先阅读目标系列的兼容性说明。例如 VSAG 1.1 移除了 `hnsw` 与 `diskann` 索引，参见
  [VSAG 1.1 兼容性说明](release_notes/v1.1.md#从-v10-升级的兼容性说明)。
- 序列化格式有变化时，先在测试环境用[二进制兼容性校验](../tuning/runtime_integration.md#二进制兼容性校验)验证旧索引产物。
- 对于 [RaBitQ Split](../quantization/rabitq_split.md) 以及启用 PCA 降维且使用 `ip` 或 `cosine`
  的标准 [RaBitQ](../quantization/rabitq.md)，请先升级所有读取端，再写入新训练模型的快照。
  旧读取端无法加载新增的模型版本头。已有索引在重建前仍沿用原有评分规则。
- 生产环境分批灰度，并用[性能评估工具](../tuning/autotune_and_eval.md#性能评估工具)对比召回率、延迟和资源消耗。

完整的逐补丁发布历史请查看
[GitHub 上的全部 VSAG Releases](https://github.com/antgroup/vsag/releases)。
