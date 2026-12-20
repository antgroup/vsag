<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# 运行测试

VSAG 使用 [Catch2](https://github.com/catchorg/Catch2) 编写 C++ 测试，分为两层：

- **单元测试**：与源码放在一起，位于 `src/` 下。
- **功能测试**：位于 `tests/` 下，覆盖跨模块、端到端的行为，例如 `tests/index/` 下的场景文件和 `tests/regression/test_memleak.cpp`。

## 构建并运行全部测试

`make test` 以 Debug 配置开启测试并运行全部单元测试和功能测试：

```bash
make test
```

每次提交 PR 前都应运行。该命令不开启覆盖率插桩。

## 构建并运行单个单元测试模块

想缩短“修改—构建—测试”的循环时，可以只构建并运行一个单元测试模块：

```bash
make test-module MODULE=datacell
make test-module MODULE=algorithm CASE='[ut][sample_train_data]'
```

可用模块：`simd`、`common`、`algorithm`、`factory`、`attr`、`datacell`、`layout`、`quantization`、`storage`、`io`、`utils` 和 `impl`。每条命令只编译共享依赖和所选模块的测试源码。对应的 CMake 目标和可执行文件名为 `unittests_<module>`：

```bash
cmake -S . -B build -DENABLE_TESTS=ON
cmake --build build --target unittests_datacell
./build/tests/unittests_datacell '[ut][AttributeInvertedInterfaceParameter]'
```

模块目标只用于加速本地开发。完整验证仍要运行 `make test`，其聚合的 `unittests` 可执行文件包含全部模块。

## 仅运行单个测试二进制

```bash
./build/tests/functests "[hgraph]"
./build/tests/functests "[hgraph][concurrent]"
```

Catch2 支持按名称、tag 和通配符筛选用例，详见 `--help`。

## 覆盖率

贡献代码时，`src/` 与 `include/` 的 C++ 行覆盖率不得低于 **90%**。在本地复现覆盖率 CI：先以 `ENABLE_COVERAGE=ON` 编译，再用固定种子运行非 daily 测试，最后采集数据：

```bash
make cov
VSAG_TEST_SEED=424242 bash scripts/testing/test_parallel_bg.sh
bash scripts/coverage/collect_cpp_coverage.sh
bash scripts/coverage/check_cov.sh
```

采集脚本生成 `coverage/coverage.info`，包含仓库相对路径和分支数据。统计范围是 `src/` 下维护中的源码和 `include/` 下的公开头文件，排除构建时由 `src/version.h.in` 生成的 `version.h` 以及第三方头文件 `include/vsag/expected.hpp`。只在其他平台编译的代码不计入 Linux x86 报告，需要由对应平台的任务统计。

<a id="合并前的-simd-覆盖率阶段"></a>

### 合并前 SIMD 阶段

`PR SIMD Coverage` 只在目标为 `main` 的 PR 修改了 SIMD 源码、SIMD 测试或相关构建与覆盖率设施时运行，发布分支不运行。

- 在同一台 Linux x86 机器上依次构建 PR 基准版本和合并候选版本，使用 4 个构建任务、OpenBLAS、`[simd]~[!benchmark]`、种子 `424242` 和字典序。
- 每次测试限时 15 分钟，整个任务限时 90 分钟。
- **只报告维护中的 `src/simd/` 行覆盖率**。新增可执行代码行覆盖率必须达到 80%，且整体不得低于本次重新测量的基准。
- 覆盖率数据缺失、SHA 或 profile 不匹配、变更文件未被测量，或源码记录意外消失，都会导致失败。没有新增可执行代码行时结果为 N/A，而不是 100%。
- 依赖定义变更时，报告会标记为无法比较。
- 任务只有只读权限，不使用密钥，也不使用构建缓存；局部覆盖率数据不会上传到 Codecov。

这只是范围有限的第一阶段，不提供全项目的覆盖率回退保护。部分测试使用 `random_device`，因此种子无法控制所有输入。

比较已采集的数据时，把 `base.info`、`head.info`、`base.json` 和 `head.json` 放进同一个报告目录。JSON 文件包含 `sha` 和 `profile`，其中 `profile` 必须与 `scripts/coverage/compare_simd_coverage.py` 中的 `PROFILE` 常量一致：

```bash
python3 scripts/coverage/compare_simd_coverage.py --root . \
  --base "$BASE_SHA" --head "$MERGE_SHA" --reports simd-coverage
```

## 内存泄漏与多线程

- `tests/regression/test_memleak.cpp`：在 AddressSanitizer / LeakSanitizer 下检查构造与析构路径。
- `tests/test_index/test_index_concurrent.cpp`：对声明了相应 feature flag 的索引检查并发添加与搜索。
- 怀疑存在内存或多线程问题时，使用 `make test_asan` 或 `make test_tsan`。

## Python 测试

请测试构建出的 wheel，而不是源码树：

```bash
make pyvsag
python -m venv .venv-test && . .venv-test/bin/activate
pip install wheelhouse/pyvsag-*.whl pytest
cd tests/python && pytest -q
```

`make pyvsag` 只运行 `tests/python` 的一部分用例。像上面这样在干净的虚拟环境中安装，可以运行完整用例且不受当前环境影响。针对源码树中的构建结果测试，见 [pyvsag](../guide/pyvsag.md#从源码构建)。`test_openmp_coexistence.py` 需要 `torch` 和 `scikit-learn`，缺少时自动跳过。

## 统计 testcase 预算与耗时

`scripts/testing/test_budget_report.py` 只读取已保存的测试列表、结果和成本记录，不会运行测试：

```bash
build/tests/functests '~[daily]' --list-tests --reporter xml > functests-list.xml
build/tests/unittests '~[daily]' --list-tests --reporter xml > unittests-list.xml
python3 scripts/testing/test_budget_report.py \
  --list-tests tests/functests=functests-list.xml \
  --list-tests tests/unittests=unittests-list.xml \
  --source-root "$PWD" --output budget-report.md
```

要从同一份 Catch2 执行 XML 中补充耗时和成本，把它同时传给 `--xml`（耗时）和 `--cost`（读取 `StdOut` 中的 `[test-budget]` 行）：

```bash
python3 scripts/testing/test_budget_report.py \
  --list-tests tests/functests=functests-list.xml \
  --xml tests/functests=report.xml --cost tests/functests=report.xml \
  --source-root "$PWD" --output budget-report.md
```

也可以用 Team CI 产物提供库存和执行结果：

```bash
python3 scripts/testing/test_budget_report.py \
  --inventory team-plan-RUN-ATTEMPT.zip \
  --result team-results-0-RUN-ATTEMPT.zip \
  --result team-results-1-RUN-ATTEMPT.zip \
  --result team-results-2-RUN-ATTEMPT.zip \
  --result team-results-3-RUN-ATTEMPT.zip \
  --output budget-report.md
```

报告规则：

- `--list-tests` 接收 Catch2 列表 XML，而不是执行结果 XML；所有列出的用例（包括模板展开）都会计入。
- 其他选项：`--binary tests/functests` 只统计功能测试，`--group-by family` 按索引族分组，`--format json` 输出每个用例的分类。
- 同时编入两个二进制的用例计为两项。分类基于名称、标签和源码位置启发式判断，不代表断言覆盖率。
- 成本记录使用 schema 1，包含 `model_version`、`unit`、`policy`、`case`、`cap_points` 和 `total_points`；格式错误的记录会报错。
- 缺失的数据标为 **unknown**，不会当作零。case 秒数之和**既不是 CI 墙钟耗时，也不是 CPU 时间**。
- 源码路径按完整身份精确匹配，不按文件名匹配。只有需要映射绝对路径时才使用 `--source-root`。

报告脚本的本地回归命令：`python3 tests/scripts/test_test_budget_report.py`。

## 预算策略

`tests/fixtures/core/test_budget.h` 根据 N、D、Q 以及数据准备、训练、构建、搜索、参考答案计算、序列化和修改操作的声明次数估算逻辑成本。

- 一个 testcase 的完整配置矩阵共用一个预算上限；没有合法候选能满足上限时，计划失败。
- Catch generator 重入时复用同一份计划，不会重新获得预算。
- `CurrentPolicy` 使用 `--rng-seed` 作为种子，因此资源选择可复现。
- 已接入的范围：HGraph、IVF、BruteForce、Warp 和 Dataset 测试中的随机资源族。
- PR 中 HGraph Tune 保留四类转换，Q=20、N≤400；PiPNN 保留一类，Q=10、N=256。Daily 保留全部十类，Q=100。

逻辑点数不等于秒数。预算不替代断言或超时，也绝不会静默跳过 testcase，或把未完成的运行判为通过。
