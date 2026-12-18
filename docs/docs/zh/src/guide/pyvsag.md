# pyvsag

`pyvsag` 是 VSAG 官方的 Python 绑定，是一个纯 Python 层，通过 [cffi](https://cffi.readthedocs.io/) 调用 [C API](c_api.md)（`libvsag_c`）。每个 CPU 架构只需一个 `py3-none` 平台 wheel，即可适用于所有 CPython 3.10+ 版本。数据仅以指针、形状和 dtype 的形式跨越边界，因此不依赖 NumPy 的 ABI。源代码位于 [`python/`](https://github.com/antgroup/vsag/tree/main/python)。

## 安装

```bash
pip install pyvsag
```

要求：

- **平台：** Linux `x86_64` 或 `aarch64`，glibc 2.28 及以上（`manylinux_2_28`，例如 Ubuntu 20.04+、
  Debian 10+、RHEL/Alma/Rocky 8+）。正式 PyPI 暂无 macOS、Windows 以及 Alpine 等基于 musl 的发行版 wheel；macOS arm64 可通过下文的 TestPyPI 工作流获取，也可在本机构建。
- **Python：** CPython 3.10 及以上。支持 3.10 到 3.14；wheel 不依赖 Python ABI，更新的版本无需新的 wheel。
- **依赖：** `numpy` 和 `cffi`，会自动安装。wheel 自带 OpenMP 运行时，不依赖 libaio、libcurl 和 OpenBLAS。

### 每晚构建（TestPyPI）

`pyvsag TestPyPI` 工作流会在每晚和手动触发时，用 `main` 构建 wheel 并发布到 TestPyPI（上传可暂停）。
覆盖 Linux x86_64/aarch64 和 macOS Apple Silicon arm64（`macosx_15_0_arm64`）。
版本号带 `.devN`，需要加 `--pre`；依赖仍从正式 PyPI 安装：

```bash
pip install numpy cffi
pip install --pre --no-deps --index-url https://test.pypi.org/simple/ pyvsag
```

macOS 作业执行 `make pyvsag` 和 Mach-O 审计，然后在干净环境中安装同一个经 SHA-256 校验的 wheel：
CPython 3.10–3.14 搭配 NumPy 2.x，CPython 3.10–3.12 额外覆盖 NumPy 1.26.4。
两个 Python 3.12 作业分别搭配 NumPy 1.26.4 和 2.x，强制安装 `torch==2.15.0`、`scikit-learn==1.9.1`，
以 `KMP_DUPLICATE_LIB_OK=FALSE` 运行全部六种 OpenMP 导入顺序；缺少依赖或跳过 OpenMP 测试均视为失败。
最低支持 macOS 15，与 CI 的运行系统版本一致。最低版本已从 macOS 14 提高到 15；
macOS 14 不再属于支持范围，本地默认源码构建同样以 15.0 为目标。

Linux 与 macOS 独立上传；只有 macOS 上传等待 macOS 矩阵全部通过。上传后，新的 macOS 作业仅从 TestPyPI 下载精确版本
（不下载依赖、不使用 pip 缓存），对照构建清单校验文件名和 SHA-256，再审计并在干净环境中运行普通测试集。
下载最多重试十分钟，等待索引更新。如果 TestPyPI 已有同名 macOS 文件，上传前会明确报错；
应在原上传运行中仅重跑验证作业，或使用新版本。依赖单独从正式 PyPI 安装。
手动运行时取消勾选 `publish`，可验证任意分支，只保留构建和测试产物，不上传也不执行发布后验证。
工作流产物保留源码 SHA、wheel 哈希、依赖版本和测试报告。正式 PyPI 发布流程仍只包含 Linux。

### 从源码构建

```bash
make pyvsag
pip install wheelhouse/pyvsag-*.whl
```

`make pyvsag` 在仓库根目录运行 `scripts/python/local_build_wheel.sh`，并把 wheel 写入 `wheelhouse/`。
在 Linux 上，有 Docker 时在 `manylinux_2_28` 镜像中构建，并在镜像内运行 `tests/python` 的一部分用例；
没有 Docker 时使用 `python -m build` 构建原生 `linux_<arch>` wheel，安装到当前虚拟环境并运行 `tests/python`。
如果当前不在虚拟环境中，脚本会在仓库内创建 `.venv/`。

在 macOS Apple Silicon 上，先安装 Xcode Command Line Tools 和 Homebrew，再运行：

```bash
bash scripts/deps/install_deps_macos.sh
# 激活 Python 3.10+ 虚拟环境，或确保 PATH 中的 python3 为 3.10+。
make pyvsag
```

macOS 始终原生构建，即使 Docker 正在运行。构建要求 CMake 3.20+ 和 `PATH` 中的 Perl（可用 `perl -v` 检查，缺少时运行 `brew install perl`），静态链接 OpenBLAS 和 LLVM OpenMP 20.1.8，
仅导出 VSAG C API，以隔离其他包的 OpenMP 运行时。固定版本的 OpenMP 源码会自动下载并编译，
仅 macOS wheel 包含其 Apache-2.0-with-LLVM-exception 许可证及归属声明。
源码构建需要访问 GitHub Release 下载地址，或通过 `VSAG_THIRDPARTY_OPENMP_20_1_8` 和
`VSAG_THIRDPARTY_LLVM_CMAKE_20_1_8` 配置镜像 URL，分别提供未修改的 `openmp-20.1.8.src.tar.xz` 和
`cmake-20.1.8.src.tar.xz`；镜像文件仍须通过 SHA256 校验。OpenMP 子构建使用与 VSAG 相同的
`CMAKE_BUILD_PARALLEL_LEVEL` 并发上限。
构建会自动安装 `delocate`，修复动态依赖并检查本机架构；随后运行 Mach-O 审计，要求唯一原生库为
`libvsag_c.dylib`、仅依赖系统库、仅导出 C API、包含许可证元数据，并且部署目标不高于 wheel 标签，最后安装并运行测试。

默认 `MACOSX_DEPLOYMENT_TARGET` 为 `15.0`，统一应用于 VSAG 及从源码构建的依赖；默认构建无需设置环境变量。
如需调整部署目标，可设置 `MACOSX_DEPLOYMENT_TARGET`；如需限制编译并发，可设置 `CMAKE_BUILD_PARALLEL_LEVEL`。
`macosx_15_0_arm64` 标签声明最低支持 macOS 15，CI 也在此系统版本上运行。
TestPyPI 包含 macOS arm64，正式 PyPI 发布仍只包含 Linux。在测试环境中安装 `torch` 和 `scikit-learn` 可同时运行可选的 OpenMP 共存测试。

macOS wheel 构建启用 `VSAG_OPENMP_STATIC`，普通 C++ 构建仍使用动态 OpenMP。
C++ 构建可通过 Homebrew 安装 `libomp`，或向 CMake 传入 `-DLIBOMP_PREFIX=/path/to/libomp`。
wheel 构建可通过可选的 `LIBOMP_PREFIX` 环境变量指定包含 `$LIBOMP_PREFIX/include/omp.h` 和 `$LIBOMP_PREFIX/lib/libomp.a` 的自定义安装；
静态库的最低系统要求不能高于部署目标。构建会拒绝要求较新系统的 Homebrew 库，而不会仅修改标签。
取消 `LIBOMP_PREFIX` 即恢复使用兼容部署目标的源码构建。

如果想直接使用源码树中的构建结果，而不打包 wheel：

```bash
make debug VSAG_ENABLE_PYBINDS=ON              # 生成 build/src/libvsag_c.so
bash scripts/python/prepare_python_build.sh    # 生成 python/pyvsag/_version.py
export PYVSAG_LIBRARY="$PWD/build/src/libvsag_c.so"
export PYTHONPATH="$PWD/python"
```

macOS 上将 `build/src/libvsag_c.so` 替换为 `build/src/libvsag_c.dylib`。

`PYVSAG_LIBRARY` 指定要加载的 `libvsag_c`；未设置时，`pyvsag` 加载与 Python 文件放在一起的那一份。

## 快速开始

`pyvsag.Index(name, parameters)` 接受索引名称和 JSON 字符串形式的参数，与 C++ 的
`vsag::Factory::CreateIndex` 签名对应。也接受 `dict`（或任意 `Mapping`）并序列化为 JSON，
便于在代码中直接构造参数：

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 10_000

data = np.random.random((num_elements, dim)).astype(np.float32)
ids = np.arange(num_elements, dtype=np.int64)

index_params = json.dumps({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "index_param": {
        "base_quantization_type": "fp32",
        "max_degree": 32,
        "ef_construction": 300,
    },
})

index = pyvsag.Index("hgraph", index_params)
index.build(vectors=data, ids=ids, num_elements=num_elements, dim=dim)

query = np.random.random(dim).astype(np.float32)
search_params = json.dumps({"hgraph": {"ef_search": 100}})
result_ids, result_dists = index.knn_search(
    vector=query, k=10, parameters=search_params,
)
for rid, rdist in zip(result_ids, result_dists):
    print(f"{rid}: {rdist}")
```

可用的索引类型和参数请参考 [5 分钟快速上手](quickstart.md) 和 [索引参数](../resources/index_parameters.md)。完整示例位于仓库的
[`examples/python/`](https://github.com/antgroup/vsag/tree/main/examples/python) 目录，建议从
`103_index_hgraph.py` 开始。

## 数据类型与输入规则

| 索引 `dtype` | 传给 `build`、`add` 和各搜索方法的向量 |
| --- | --- |
| `float32` | `numpy.float32` |
| `float16` | `numpy.float16` |
| `bfloat16` | 包含 bfloat16 原始位模式的 `numpy.uint16` 数组 |
| `sparse` | CSR 数组：`index_pointers`（`uint32`）、`indices`（`uint32`）、`values`（`float32`） |

`pyvsag` 不会转换或复制稠密向量，以保持零拷贝；不匹配的输入会以 `ValueError` 拒绝：

- 稠密数组的 dtype 必须与上表完全一致，使用本机字节序，并且是 C 连续的（二维矩阵必须是行优先，且每行长度等于 `dim`）；
- ID 数组以及稀疏的 `index_pointers`、`indices` 必须是整数数组，数值要落在目标类型（`int64`、`uint32`）范围内；
  浮点 ID 和越界数值会被拒绝，而不是被截断；
- `build` 和 `add` 的 `ids` 必须是一维数组，每个向量对应一个元素。

## 搜索

| 方法 | 返回值 |
| --- | --- |
| `knn_search(vector, k, parameters)` | `(ids, distances)`：形状为 `(actual_count,)` 的数组（`int64`、`float32`）。只返回实际命中，不补齐到 k。 |
| `knn_search(index_pointers, indices, values, k, parameters)` | 稀疏查询批次的矩形结果，形状为 `(num_queries, k)`，以 ID `-1` / 距离 `+inf` 补齐。 |
| `range_search(point, threshold, parameters)` | `threshold` 范围内所有结果的 `(ids, distances)`；没有结果时为空数组。 |
| `knn_search_with_statistics(...)` / `range_search_with_statistics(...)` | 上述数组，外加 JSON 字符串形式的搜索统计信息（稀疏批次为字符串列表）。见 [搜索统计](search_statistics.md)。 |

参数可以按位置或按关键字传递（`vector=`、`k=`、`parameters=`、`point=`、`threshold=`）。

## 稀疏向量

稀疏向量使用 CSR 布局：第 `i` 行拥有 `indices[index_pointers[i]:index_pointers[i + 1]]` 及对应的
`values`；`index_pointers` 从 `0` 开始且不递减。

```python
index = pyvsag.Index("sindi", json.dumps({
    "dtype": "sparse",
    "dim": 128,
    "metric_type": "ip",
    "index_param": {"use_reorder": True, "doc_prune_ratio": 0.0, "window_size": 50000},
}))
index.build(index_pointers=ptrs, indices=cols, values=vals, ids=ids)
index.add(ptrs, cols, vals, new_ids)
result_ids, result_dists = index.knn_search(
    q_ptrs, q_cols, q_vals, 10, json.dumps({"sindi": {"n_candidate": 100}}),
)
```

`pyvsag.sparse` 还提供稀疏 HDF5 基准数据布局的解码，见 [数据集格式](../resources/dataset_format.md)。

## 保存与加载

```python
index.save("index.bin")

new_index = pyvsag.Index("hgraph", index_params)
new_index.load("index.bin")
```

文件打开或最终 stream I/O 失败时，`save` 与 `load` 抛出 `OSError`；核心序列化/反序列化失败抛出 `VsagError`。保存失败不保证事务性回滚，可能留下部分文件。这里沿用 native stream 格式，不引入 Python 专属持久化格式。

## 诊断

`pyvsag` 暴露了库的诊断能力：已构建索引的静态分析、针对搜索质量的查询分析，以及序列化索引
文件的元信息读取。这些能力都不会重建索引，也不会改变索引配置。诊断功能（`get_stats`、
`analyze`、`Index.from_file`、`supports` 的诊断特性以及命令行）仅支持 HGraph 索引；
`pyvsag.analyze.inspect_file` 可读取任意序列化索引文件的元信息。

| 接口 | 返回值 | 用途 |
| --- | --- | --- |
| `index.get_stats()` | `dict` | HGraph 索引的静态结构与健康度指标；其他索引会抛出 `ValueError`。 |
| `index.analyze(queries, k, parameters=None, *, groundtruth=None, base=None, save_groundtruth=None, filter=None, missed_recall=None)` | `dict` | 对 `queries` 执行搜索，每个查询保留 `k` 个近邻，并报告召回率与时延；`missed_recall` 可对未召回的参照近邻做逐查询归因。仅支持 HGraph，其他索引会抛出 `ValueError`。 |
| `index.supports(feature)` | `bool` | 索引是否支持指定特性，例如 `"get_stats"`、`"analyze_index_by_search"`、`"knn_search"` 或 `"serialize_file"`。名称未知时抛出 `ValueError`。诊断特性 `"get_stats"` 与 `"analyze_index_by_search"` 对非 HGraph 索引返回 `False`。 |
| `Index.from_file(path, build_parameter=None)` | `Index` | 重新打开已保存的 HGraph 索引文件，名称、数据类型与维度取自文件。加载其他类型的索引会抛出 `RuntimeError`，错误信息中指明索引类型。 |
| `pyvsag.analyze.inspect_file(path)` | `dict` | 在不重建索引的情况下读取文件元信息（`index_name`、`dim`、`data_type`、`metric_type`、`build_params` 等）。 |

同一条诊断流水线也可以从命令行使用：安装 wheel 后会提供 `pyvsag` 命令；`pyvsag analyze`
加载已保存的 HGraph 索引文件、可选地做查询分析，并以 JSON、文本、Markdown 或 HTML 输出报告
（标准输出是终端时默认 `text`，否则默认 JSON，也可由 `-o` 扩展名推断）：

```bash
pyvsag analyze hgraph.index -q query.bin -b base.bin --ef 300
```

旧命令 `pyvsag-analyze-index`（也可 `python -m pyvsag.analyze`）仍保持原有默认值。详见
[索引分析](../resources/analyze_index.md)文档中的「命令行（pip）」一节。

诊断报告默认以英文输出，也可以渲染为中文：调用 `pyvsag.analyze.build_report` 时传入
`lang="zh"`（默认 `lang="en"`），或在命令行使用 `--lang zh`，未指定该选项时回退到环境变量
`VSAG_REPORT_LANG=zh`。渲染器的固定标签以及结论的标题、详情与建议会被翻译；结论 code、指标名、
统计字段名、未召回原因名、参数名与严重度标记在任何语言下都保持英文。语言在构建报告时即已确定：
`pyvsag.analyze.render_report(report, fmt, lang=...)` 中的 `lang` 与 `report.lang` 不一致时会抛出
`ValueError`，应改用 `build_report(..., lang=...)` 重新构建报告。

每个统计或分析结果都带有 `_analysis` 对象：

```json
{
  "_analysis": {
    "schema_version": 1,
    "index_type": "hgraph",
    "analysis_type": "stats",
    "status": "complete",
    "consistency": "weak_snapshot",
    "reference": "none"
  }
}
```

`analysis_type` 在 `get_stats` 中为 `"stats"`，在 `analyze` 中为 `"search"`。`status` 为 `complete`
表示所有可用指标都已计算，`partial` 表示部分指标被记录在 `_analysis.skipped` 中，
`not_applicable` 表示请求合法但没有任何指标可计算（例如对空索引做查询分析）。

### 静态分析

`get_stats()` 报告 HGraph 索引在不执行搜索时已知的信息。其他索引类型会抛出 `ValueError`。

```python
stats = index.get_stats()
print(stats["total_count"], stats["average_degree"])
```

### 查询分析

`analyze` 在 HGraph 索引上执行搜索，并报告结果与参考近邻的接近程度。其他索引类型会抛出
`ValueError`。`queries` 是二维稠密查询矩阵；`k` 是每个查询保留的近邻数，`parameters` 是搜索参数。

计算召回率需要参考结果，通过下列关键字参数提供。每个参数既可以传内存中的数组（调用期间会被写入
临时文件），也可以传路径：

- `groundtruth`：`(num_queries, >= k)` 的整数 id 矩阵（或 `(ids, distances)` 二元组），或
  `.dev.gt` 文件的路径。只给 id 矩阵时距离会被写为 0，因此 `recall_query` 仍然有效，但
  `avg_distance_query` 没有意义；需要距离时请传 `(ids, distances)` 二元组。HGraph 的
  分析器会读取该文件，分析开始前按与数组相同的规则检查其文件头与大小：文件缺失或被截断、行数不等于查询数、列数少于 `k` 时抛出
  `ValueError`。
- `base`：原始底库数据，`float32` 矩阵或这类文件的路径。分析器据此计算精确的标准答案。
- `save_groundtruth`：分析器生成的标准答案的写出路径。分析器先写入该路径旁的私有（权限 0700）目录，只有完整的标准答案文件才会替换它；否则已有文件保持不变，报告在 `_analysis.skipped.save_groundtruth_path` 中给出原因。若该路径已存在但不是普通文件（例如设备节点或 FIFO），抛出 `ValueError`。若该路径是符号链接，替换的是链接本身，不会写入其指向的文件。该路径所在目录在 `analyze` 开始时即被打开，调用期间重命名该目录或将其替换为链接都无法改变写出位置。

`_analysis.reference` 说明召回率参考结果的来源：由用户提供的标准答案或原始底库向量得到时为
`exact`，由量化编码推导得到时为 `approximate`，未计算召回率时为 `none`。索引无法使用的选项会被
记录在 `_analysis.skipped` 中。文件布局与各索引的指标见
[索引分析](../resources/analyze_index.md)。

```python
report = index.analyze(
    queries, 10, {"hgraph": {"ef_search": 100}}, base=base_vectors,
)
print(report["_analysis"]["reference"], report["recall_query"])
```

`missed_recall` 进一步回答**为什么**这些参照近邻被漏掉，而不仅仅是漏掉了多少。归因仅由 `HGraph`
实现，结果放在结果字典根节点的 `missed_recall` 键下；其它索引会改为把 `missed_recall` 记录在
`_analysis.skipped` 中。

- `missed_recall=True` 以默认值开启归因（最多归因 `100` 个查询、最多 `20` 条明细）；默认的
  `None`（或 `False`）表示关闭。
- 传入字典可限制规模，例如 `{"max_queries": 50, "max_details": 10}`。只接受 `enable`、
  `max_queries` 与 `max_details` 三个键；出现未知键或计数越界抛出 `ValueError`，取值类型错误
  抛出 `TypeError`。
- 同时传入 `missed_recall` 与已经包含 `analyze.missed_recall` 的 `parameters` 会抛出
  `ValueError`。

```python
report = index.analyze(
    queries, 10, {"hgraph": {"ef_search": 100}},
    groundtruth=ground_truth,
    missed_recall={"max_queries": 50, "max_details": 10},
)
print(report["missed_recall"]["summary"])
```

暂不支持过滤条件，请传 `filter=None`。参数非法（例如 `k < 1`、数据类型或维度不匹配，或在
`parameters` 与关键字参数中同时设置了同一个 `analyze` 键）时抛出 `ValueError`，库返回的失败信息
抛出 `RuntimeError`。

### 重新打开索引文件

`Index.from_file` 可以在不重复构建参数的情况下加载已保存的 HGraph 索引。加载其他类型的索引会抛出
`RuntimeError`，错误信息中指明文件中记录的索引类型：

```python
info = pyvsag.analyze.inspect_file("index.bin")
print(info["index_name"], info["dim"], info["metric_type"])

loaded = pyvsag.Index.from_file("index.bin")
assert loaded.get_num_elements() == index.get_num_elements()
```

`build_parameter`（JSON `str`、`dict` 或 `Mapping`）会覆盖文件中记录的参数，仅当文件记录的元信息
不足以自行重开索引时才需要提供。此时索引名称、数据类型与维度都取自该参数，因此请在其中写上
`type`（或 `index_param.type`），使加载出的索引被识别为 HGraph，从而可通过诊断接口使用。
其中指定的文件存储（`buffer_io`、`mmap_io`、`async_io` 或 `uring_io` 及其文件路径）会被忽略，
加载的副本保留在内存中，因此重开快照不会写入生产者的底层文件。

## 索引操作

| 方法 | 返回值 | 说明 |
| --- | --- | --- |
| `build(...)` | 失败 ID 的 `list[int]` | 稠密 `build(vectors, ids, num_elements, dim)` 或稀疏 `build(index_pointers, indices, values, ids)`。 |
| `add(...)` | 失败 ID 的 `list[int]` | 与 `build` 相同的两种形式。 |
| `remove(ids)` | `int` | 删除一维整数 ID 数组，返回实际删除的数量。成功但没有删除时返回 `0`；失败抛出异常。 |
| `get_num_elements()` | `int` | 索引当前元素数量。 |
| `get_memory_usage()` | `int` | 索引占用的内存字节数。 |
| `check_id_exist(id)` | `bool` | 指定 ID 当前是否存在。 |
| `get_min_max_id()` | `(min_id, max_id)` | 返回 native 最小/最大 ID；失败抛出异常，不返回伪造哨兵。 |
| `calc_distances_by_id(query, ids)`（旧别名 `cal_distance_by_id`） | `numpy.ndarray` | 每个 ID 一个 float32 距离；缺失或已删除的 ID 为 `NaN`，可用 `numpy.isnan` 判断。 |

```python
# 添加两条稠密向量
new_vectors = np.random.random((2, dim)).astype(np.float32)
new_ids = np.array([10_001, 10_002], dtype=np.int64)
index.add(new_vectors, new_ids, len(new_ids), dim)

assert index.check_id_exist(10_001)
print(index.get_num_elements(), index.get_memory_usage())
print(index.get_min_max_id())

# 计算一个 query 到候选 ID 列表的距离
candidate_ids = np.array([10_001, 10_002], dtype=np.int64)
distances = index.calc_distances_by_id(query, candidate_ids)

# 删除 ID；返回值为实际删除数量
removed = index.remove(candidate_ids)
```

`add` 接受展开的连续数组或行优先的二维矩阵。具体操作是否受支持仍取决于索引类型。

`calc_distances_by_id` 接受一个一维 float32 query（长度等于索引维度）和一个一维 ID 数组。长度不对的 query
和空 query 会以 `RuntimeError` 拒绝，不会被当作缺失 ID。其他 NumPy 输入会按需转为连续的 float32 / int64
数组，正负步长的视图都保持逻辑顺序。它不支持稀疏、多向量或多 query 输入。

## 错误处理与迁移

- 核心操作失败统一抛出 `pyvsag.VsagError`（`RuntimeError` 子类），包含整数 `.code`、公开方法名 `.operation` 和核心错误消息；普通搜索与统计版一致，不再吞错。
- `.code` 沿用 C++ 的正错误码，在 Python 边界将 C ABI 的负错误码取反，不改变现有 C ABI。
- `save` / `load` 的文件打开或最终 stream I/O 失败抛出 `OSError`；其他 native 错误仍为 `VsagError`。
- dtype、形状、布局、字节序、可表示范围错误为 `ValueError`；调用参数类型错误为 `TypeError`。
- dense KNN 返回实际命中数量的一维数组，不再补齐到 k；稀疏 batch 保留 `(num_queries, k)` 矩形结果，以 ID `-1` 和距离 `+inf` 填充不足部分。
- build/add 返回失败 ID 列表，部分成功仍返回失败项，空列表表示无失败；忽略返回值的原有调用不受影响。remove/minmax 操作失败不再伪装为 0 或 `(-1, -1)`。
- CSR 整数在转为 uint32 前检查，拒绝负数和越界；float32 转换溢出拒绝为 `ValueError`，不能静默把有限大数变成 inf。支持的非连续 ID/CSR 数组按逻辑顺序复制，dense 向量的严格 dtype/layout 要求不变。

```python
try:
    ids, distances = index.knn_search(query, 10, search_params)
except pyvsag.VsagError as error:
    print(error.operation, error.code, str(error))
```

## 日志

```python
pyvsag.set_logger_off()     # 关闭库的日志输出
pyvsag.set_logger_info()    # 仅输出重要信息
pyvsag.set_logger_debug()   # 输出详细调试信息
```

`pyvsag.__version__` 为包的版本号。

## 线程与进程

- 每次调用 C++ 库时都会释放 GIL，库内部的 OpenMP 线程不受 GIL 影响，线程数可通过 `OMP_NUM_THREADS` 控制。
  支持多个 Python 线程并发搜索；其他并发操作遵循 C++ 索引的规则。
- `pyvsag` 可以与 PyTorch、scikit-learn 等其他 OpenMP 使用者共存于同一进程；
  `tests/python/test_openmp_coexistence.py` 覆盖了所有导入顺序。
- 使用 `multiprocessing` 时请选择 `spawn` 启动方式，不要在 `fork` 之间共享索引。
- 对 `copy.copy(index)` 得到的浅拷贝与原对象共享同一个原生索引；最后一个引用消失时才释放原生索引。

## 稀疏词权重辅助函数

`pyvsag.sparse` 提供了把人类可读的 `{词: 权重}` 映射转换为 SINDI 等稀疏索引所需的 CSR 数组的辅助函数。它们只依赖 NumPy，不引入新的运行时依赖。

| 辅助函数 | 返回值 | 说明 |
| --- | --- | --- |
| `build_term_vocabulary(documents)` | `dict[str, int]` | 对所有唯一词条按字典序排序并从 `0` 开始编号，因此词表不受字典插入顺序或文档顺序影响。ID 在辅助函数层面始终落在 `uint32` 范围内；SINDI 另行要求 `term_id_limit` 位于 `(0, 50_000_000]`，因此超过 50,000,000 个词条的词表无法直接用于 SINDI。空映射会引发 `ValueError`（SINDI 无法存储空行）。 |
| `TermVocabulary(vocabulary)` | 可复用的映射 | 包装 `build_term_vocabulary` 的结果并只校验一次 ID。同一份词表需要转换大量查询时传入它而不是原始字典，查询转换的耗时便只与查询词条数相关，而不再随词表大小增长。 |
| `term_weights_to_csr(documents, vocabulary)` | `(index_pointers, indices, values)` | 返回 `uint32` / `uint32` / `float32` 数组，可直接传给 `index.build(...)` 和 `index.knn_search(...)`。每行按词条 ID 排序。**空映射被拒绝**（引发 `ValueError`），因为 SINDI::add 在添加时会静默丢弃空文档，而 SINDI::KnnSearch 排斥空查询。**词表中的 ID 必须唯一**——重复 ID 会引发 `ValueError`。 |

两个函数都接受任意可迭代的映射序列，因此文档和查询可以复用同一份词表。同一语料需要多次转换时（例如先传给 `build_term_vocabulary`，再传给 `term_weights_to_csr`），必须传入可重复迭代的 sequence，不能传一次性 iterator。构建词表会耗尽一次性 iterator，再把已耗尽的 iterator 传给 CSR 转换会静默产生零行。查询中出现词表之外的词条会抛出 `KeyError`；非字符串词条、非整数 ID、超出 `uint32` 范围的 ID、非有限权重以及无法用 `float32` 表示的权重都会被显式拒绝，不会被静默截断。

```python
import json
import numpy as np
import pyvsag

from pyvsag.sparse import TermVocabulary, build_term_vocabulary, term_weights_to_csr

documents = [
    {"vector": 1.0, "search": 0.8, "guide": 0.6},
    {"sparse": 1.0, "retrieval": 0.9, "sindi": 0.8},
    {"vector": 1.0, "database": 0.7, "index": 0.9},
]
ids = np.arange(len(documents), dtype=np.int64)

vocabulary = build_term_vocabulary(documents)
index_pointers, indices, values = term_weights_to_csr(documents, vocabulary)

index_params = json.dumps({
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {"term_id_limit": len(vocabulary), "window_size": 10000},
})
index = pyvsag.Index("sindi", index_params)
index.build(
    index_pointers=index_pointers,
    indices=indices,
    values=values,
    ids=ids,
)

# 复用词表只校验一次；之后每次查询转换只处理查询本身的词条，
# 不再扫描整个词表。
query_vocabulary = TermVocabulary(vocabulary)

query = {"vector": 1.0, "search": 0.8}
query_pointers, query_indices, query_values = term_weights_to_csr(
    [query], query_vocabulary
)
result_ids, result_distances = index.knn_search(
    query_pointers,
    query_indices,
    query_values,
    2,
    json.dumps({"sindi": {"n_candidate": 3}}),
)
```

对于稀疏 SINDI 索引，`dim` 可省略，默认值为 `4096`。显式传入时只需是正整数；它既不限制单个向量中的非零词条数，也不表示词表大小。`term_id_limit` 必须覆盖最大词条 ID 加一，且取值范围为 `(0, 50_000_000]`。完整可运行示例见
[`examples/python/109_index_sindi.py`](https://github.com/antgroup/vsag/blob/main/examples/python/109_index_sindi.py)。

## 与 C++ 库的关系

`pyvsag` 封装的是同一份 `vsag::Index` 实现，并与 C++ 共享底层索引二进制，因此行为和性能特征一致。
只要参数匹配，就可以在 Python 中构建索引、在 C++ 中加载（反之亦然）。大多数 C++ 参数在 Python 中以相同的
JSON 字段传递；C++ 新增的索引类型、量化方式和距离度量会随 `pyvsag` 的下一个 release 发布。

发布的 wheel 使用 `ENABLE_LIBAIO=OFF` 构建，因此不依赖 libaio。`async_io` 仍可选用，但会退化为带缓冲的
兼容后端（单次 `buffer_io` 读取，且写入后不做 fsync），并只打印一次警告；需要真正的 libaio 路径时，请在本地用
`VSAG_ENABLE_LIBAIO=ON pip install python/` 自行构建。详见[磁盘索引](../resources/disk_index.md)。

## Node.js 对应接口

Node.js 的 `calcDistancesById(query, ids)` 和旧别名 `calDistanceById(query, ids)` 返回一维
`Float32Array`。query 必须为 `Float32Array`，ID 必须为 `BigInt64Array`，其他数组类型抛出 `TypeError`；
实际 query 长度通过 C++ Dataset API 校验，底层操作失败时抛出包含 C++ 信息的 `Error`。缺失或已删除的
ID 返回 `NaN` 距离（可用 `Number.isNaN` 判断），不属于操作失败。
