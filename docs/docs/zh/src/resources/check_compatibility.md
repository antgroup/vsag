# 兼容性检查工具（`check_compatibility`）

`check_compatibility` 用于验证当前 VSAG 构建是否能够加载并搜索旧版本 VSAG 生成的索引文件。
它主要用于 CI，帮助发现序列化格式和向后兼容性回归。

## 构建

使用项目 Makefile 时，通过 `VSAG_ENABLE_TOOLS=ON` 开启工具构建；底层对应的 CMake
选项是 `ENABLE_TOOLS=ON` 与 `ENABLE_CXX11_ABI=ON`：

```bash
VSAG_ENABLE_TOOLS=ON make release
# 产物：./build-release/tools/check_compatibility/check_compatibility
```

如果直接调用 CMake，需要显式传入两个选项：

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_TOOLS=ON -DENABLE_CXX11_ABI=ON
cmake --build build-release -j
```

## 输入

命令接收一个形如 `<tag>_<algo_name>` 的位置参数，例如 `v1.1.0_hgraph`。对于该标识，工具会在
`/tmp/` 下查找以下文件：

| 文件 | 用途 |
| --- | --- |
| `/tmp/<tag>_<algo_name>.index` | 旧版本 VSAG 生成的序列化索引 |
| `/tmp/<tag>_<algo_name>_build.json` | 构建该索引时使用的参数 |
| `/tmp/<tag>_<algo_name>_search.json` | 搜索校验使用的参数 |
| `/tmp/random_512d_10K.bin` | 搜索校验使用的测试向量 |

这些文件通常由旧版本兼容性 fixture 生成。

## 使用

```bash
./build-release/tools/check_compatibility/check_compatibility v1.1.0_hgraph
```

工具会创建当前版本的索引实例，反序列化旧索引文件，然后执行一次小规模 KNN 搜索。加载和搜索都成功
时输出 `<identifier> success`；否则输出 `<identifier> failed` 并以非零状态退出。


可选的第二个参数指定输入目录；未指定时读取 `COMPATIBILITY_INDEX_DIR`，环境变量未设置或为空则使用
`/tmp`。索引、两个 JSON 文件和向量数据必须来自同一目录，该目录可只读挂载。

```bash
COMPATIBILITY_INDEX_DIR=/path/to/fixtures BUILD_DIR=./build bash scripts/check_compatibility.sh
./build/tools/check_compatibility/check_compatibility v1.1.0_hgraph /path/to/fixtures
```

脚本需要 Python 3，按实际发布的 `v*_*.index` 文件确定测试用例。在调用工具前，检查每个受维护
索引及其两个参数文件均非空，且参数必须是 JSON 对象。孤立的 JSON 配套文件会被报告，但不会据此
新增测试用例；这些文件仍须参与完整发布资产清单校验。向量文件大小必须恰好为 20,480,000 字节
（10,000 个 512 维 float32 向量）；缺失、截断或过大的输入均失败。工具仍用前 500 个向量执行 top-1
查询并核对原始 ID。已移除的 HNSW、fresh-HNSW、DiskANN 索引继续排除；没有受维护索引时不能通过。

上述检查验证本地文件结构，不验证发布资产全集及内容摘要。CI 缓存或下载的生成方必须在发布输入前
独立核对完整预期资产清单和摘要；仅枚举目录、检查大小无法识别整个索引文件组缺失或同长度向量文件损坏。

## 发布门禁

发布候选版本由 `.github/workflows/release.yml` 中的两个任务把关，两者都在固定的候选提交上运行。

### 固定的索引文件清单

`scripts/release/compatibility_fixtures.json` 是经过评审的兼容性索引文件清单，记录了发布必须成功
加载的全部文件。它保存 `compatibility-indexes` 发布的 release id，以及每个文件的名称、资产 id、大小
和 SHA-256 摘要：`random_512d_10K.bin`，以及每个已发布的 `v*_hgraph.index` 及其 `_build.json` 和
`_search.json` 配套文件。HNSW、fresh-HNSW、DiskANN 索引以及没有对应索引的孤立配套文件不在清单内。

需要更新清单时，使用已认证的 `gh` 重新生成，并把结果作为普通代码变更评审：

```bash
python3 scripts/release/pin_compatibility_fixtures.py \
  --output scripts/release/compatibility_fixtures.json
```

`scripts/release/fetch_compatibility_fixtures.py` 按资产 id 只下载清单中固定的文件到一个全新目录，
把清单复制到该目录，然后校验文件全集、大小和摘要。缺少任何文件或资产 id 都会直接失败，并在错误
信息中指出该文件。随后发布任务在该目录上运行 `scripts/check_compatibility.sh`，要求每个固定标识都
出现 `Checking compatibility for: <标识>`，并以 `All compatibility checks passed` 结尾。

### HGraph 并发测试

在 Linux x86_64 上，发布流程会以完整规模运行 `tests/index/hgraph/test_hgraph_concurrency.cpp` 中的
`(Daily) HGraph Concurrent Add` 与 `(Daily) HGraph Concurrent Add Search Remove` 两个用例，超时时间
为 300 分钟。运行时显式清除所有 `VSAG_DAILY_*` 变量，避免 Daily 规划器缩减工作量。Catch2 的 JUnit
报告必须恰好包含这两个通过的用例，不允许失败、错误或跳过。

### Nightly 证据

v1 的发布门禁不复用 Nightly 证据：两个门禁始终在候选提交上执行，因此结果不依赖于 Nightly 的源码
SHA、索引文件清单或测试配置是否一致。

## 本地入口

`tools/check_compatibility/README_zh.md` 保留为浏览工具目录时的简短入口。
