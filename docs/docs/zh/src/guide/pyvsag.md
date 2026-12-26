<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: python
-->

# Python（pyvsag）

`pyvsag` 是 VSAG 官方 Python 绑定，通过 `cffi` 调用版本化的 [C API](c_api.md)（`libvsag_c`）。每种 CPU 架构只需一个 `py3-none` wheel 即可支持所有 CPython 3.10+ 版本，且不依赖 CPython 或 NumPy 的 C ABI。

| 项目 | 说明 |
| --- | --- |
| 安装命令 | `pip install pyvsag`（可选评测扩展：`pip install "pyvsag[eval]"`） |
| 层级 / 状态 | Tier 1 — 推荐使用的 Python 接口 |
| Python 与运行时 | CPython 3.10+（已在 3.10–3.14 验证）；自动安装 `numpy` 与 `cffi>=1.15`，自带 OpenMP 运行时 |
| 预编译 wheel | Linux `manylinux_2_28_x86_64`、`manylinux_2_28_aarch64`（glibc 2.28+），以及 macOS 15+ `macosx_15_0_arm64`（Apple Silicon） |
| 支持的向量模态 | 稠密向量（`float32`、`float16`、以 `uint16` 位模式传入的 `bfloat16`）与稀疏 CSR 向量（`uint32` 指针/下标、`float32` 权重） |
| 命令行入口 | `pyvsag`（`pyvsag analyze`、`pyvsag eval`、`pyvsag skill`）、`pyvsag-analyze-index`、`pyvsag-eval` |
| 相关文档 | [安装](installation.md)、[5 分钟快速上手](quickstart.md)、[在线调优与索引诊断](../tuning/diagnostics.md) |

## 安装

从 PyPI 安装最新正式版 wheel：

```bash
pip install pyvsag

# 可选：为 pyvsag.eval 与 pyvsag.sparse.load_sparse_hdf5 安装 h5py 和 pyyaml
pip install "pyvsag[eval]"
```

平台与运行时说明：

- **支持平台：** glibc 2.28 及以上的 Linux `x86_64` 与 `aarch64`（`manylinux_2_28`，如 Ubuntu 20.04+、Debian 10+、RHEL/Rocky/AlmaLinux 8+），以及 Apple Silicon 上的 macOS 15+（`macosx_15_0_arm64`）。Windows、Intel 架构 macOS 以及 Alpine 等基于 musl 的 Linux 发行版暂无预编译 wheel。
- **内置依赖：** 预编译 wheel 自带 OpenMP 运行时，不依赖宿主机提供 `libaio`、`libcurl` 或系统 OpenBLAS。
- **Linux `async_io` 回退行为：** 预编译 wheel 以 `ENABLE_LIBAIO=OFF` 构建，选择 `async_io` 时会打印一次警告并退化为带缓冲读取。如需原生 `libaio` 异步 I/O，请执行 `VSAG_ENABLE_LIBAIO=ON pip install python/` 本地构建，详见[磁盘与低内存检索](../scenarios/disk_search.md)。

### 每晚构建（TestPyPI）

基于 `main` 分支每晚构建的 `.devN` 预发布 wheel（覆盖 Linux `x86_64`/`aarch64` 与 Apple Silicon `macosx_15_0_arm64`）会发布到 TestPyPI。先从正式 PyPI 安装运行时依赖，再通过 `--no-deps` 从 TestPyPI 安装预发布版：

```bash
pip install numpy cffi
pip install --pre --no-deps --index-url https://test.pypi.org/simple/ pyvsag
```

### 从源码构建

在 VSAG 仓库根目录构建 wheel 并从 `wheelhouse/` 安装：

```bash
make pyvsag
pip install wheelhouse/pyvsag-*.whl
```

`make pyvsag` 会调用仓库根目录下的 `scripts/python/local_build_wheel.sh`：

- **Linux：** 检测到 Docker 时在 `manylinux_2_28` 容器内编译并运行测试；无 Docker 时通过 `python -m build` 构建本机 `linux_<arch>` wheel，并在当前虚拟环境中安装测试（未激活虚拟环境时自动创建 `.venv/`）。
- **macOS 15+（Apple Silicon）：** 需预先安装 Xcode Command Line Tools、Homebrew、CMake 3.20+，并确保 `PATH` 中包含 `perl`：
  ```bash
  bash scripts/deps/install_deps_macos.sh
  make pyvsag
  ```
  macOS wheel 静态链接 OpenBLAS 与 LLVM OpenMP 20.1.8，并仅导出 C ABI 符号，以避免与其他包的 OpenMP 运行时冲突。离线构建时可通过 `VSAG_THIRDPARTY_OPENMP_20_1_8` 与 `VSAG_THIRDPARTY_LLVM_CMAKE_20_1_8` 指定未修改的 `openmp-20.1.8.src.tar.xz` 与 `cmake-20.1.8.src.tar.xz` 镜像地址，或设置 `LIBOMP_PREFIX` 指向目标系统不高于 macOS 15.0 的静态 `libomp`。可通过 `MACOSX_DEPLOYMENT_TARGET`（默认 `15.0`）和 `CMAKE_BUILD_PARALLEL_LEVEL` 调整部署基线与编译并发度。

如果希望直接加载源码树中的 CMake 编译产物而不打包 wheel：

```bash
make debug VSAG_ENABLE_PYBINDS=ON              # 生成 libvsag_c.so（macOS 为 .dylib）
bash scripts/python/prepare_python_build.sh    # 生成 python/pyvsag/_version.py
export PYVSAG_LIBRARY="$PWD/build/src/libvsag_c.so"
export PYTHONPATH="$PWD/python"
```

在 macOS 上将 `PYVSAG_LIBRARY` 指向 `$PWD/build/src/libvsag_c.dylib`。未设置 `PYVSAG_LIBRARY` 时，`pyvsag` 默认加载随包安装的 `libvsag_c` 动态库。

## 最小可运行示例

`pyvsag.Index(name, parameters)` 接收索引工厂名称，以及 JSON 字符串或 Python `dict`（任意 `Mapping`）：

```python
import numpy as np
import pyvsag

dim = 128
num_elements = 10_000
rng = np.random.default_rng(42)

vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

index_params = {
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8",
        "precise_quantization_type": "fp32",
        "use_reorder": True,
        "max_degree": 32,
        "ef_construction": 200,
    },
}

index = pyvsag.Index("hgraph", index_params)
failed_ids = index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)
assert failed_ids == []

query = rng.random(dim, dtype=np.float32)
result_ids, result_dists = index.knn_search(
    vector=query,
    k=10,
    parameters={"hgraph": {"ef_search": 100}},
)
for neighbor_id, distance in zip(result_ids, result_dists):
    print(f"id={neighbor_id} dist={distance:.4f}")
```

完整可运行脚本位于 [`examples/python/`](https://github.com/antgroup/vsag/tree/main/examples/python)（推荐从 `103_index_hgraph.py`、`106_index_ivf.py` 和 `109_index_sindi.py` 开始）。索引选型与调参方法见 [5 分钟快速上手](quickstart.md) 和[稠密向量检索](../scenarios/dense_search.md)。

## `pyvsag.Index` 接口参考

`Index` 各方法的 `parameters` 参数均接受 JSON `str` 或可 JSON 序列化的 `Mapping`（`dict`）。快照序列化与 C++ 共用同一套二进制流格式，参数一致时可在 Python 与 C++ 之间直接互读。

| 方法签名 | 返回值 | 说明 |
| --- | --- | --- |
| `Index(name, parameters)` | `Index` | 创建索引，对应 `vsag::Factory::CreateIndex`；索引名未知或参数非法时抛出 `RuntimeError`。 |
| `Index.from_file(path, build_parameter=None)` | `Index` | 类方法，从文件 footer 元信息直接重新打开 `hgraph` 快照；非 HGraph 文件抛出 `RuntimeError`。 |
| `build(vectors, ids, num_elements, dim)` | `list[int]` | 构建稠密索引，返回插入失败的 ID 列表（全部成功时返回 `[]`）。 |
| `build(index_pointers, indices, values, ids)` | `list[int]` | 从 CSR 数组构建稀疏索引，返回插入失败的 ID 列表。 |
| `add(vectors, ids, num_elements, dim)` | `list[int]` | 向索引增量写入稠密向量，返回插入失败的 ID 列表。 |
| `add(index_pointers, indices, values, ids)` | `list[int]` | 向索引增量写入稀疏 CSR 向量，返回插入失败的 ID 列表。 |
| `remove(ids)` | `int` | 按一维整数 ID 数组删除向量，返回实际删除条数。 |
| `knn_search(vector, k, parameters)` | `(ndarray, ndarray)` | 单条稠密查询检索，返回长度为 `actual_count <= k` 的一维 `(ids, distances)` 数组（不填充补齐）。 |
| `knn_search(index_pointers, indices, values, k, parameters)` | `(ndarray, ndarray)` | 稀疏 CSR 批量检索，返回 `(num_queries, k)` 二维数组，不足 `k` 处以 ID `-1` 与距离 `+inf` 填充。 |
| `knn_search_with_statistics(...)` | `(ndarray, ndarray, str \| list[str])` | 执行稠密或稀疏 `knn_search`，并附带查询统计 JSON（稠密为 `str`，稀疏批量为 `list[str]`）。 |
| `range_search(point, threshold, parameters)` | `(ndarray, ndarray)` | 单条稠密查询范围检索，返回距离不超过 `threshold` 的一维 `(ids, distances)` 数组。 |
| `range_search_with_statistics(point, threshold, parameters)` | `(ndarray, ndarray, str)` | 执行 `range_search`，并额外返回查询统计 JSON 字符串。 |
| `calc_distances_by_id(query, ids)` | `ndarray` | 计算单条一维 `float32` 查询到一维候选 `ids` 的距离（缺失或已删除 ID 返回 `NaN`）。 |
| `cal_distance_by_id(query, ids)` | `ndarray` | `calc_distances_by_id(query, ids)` 的兼容旧别名。 |
| `save(filename)` | `None` | 以原生流格式将索引写入 `filename`；文件 I/O 失败抛出 `OSError`。 |
| `load(filename)` | `None` | 将 `filename` 反序列化至参数匹配的 `Index` 实例；文件 I/O 失败抛出 `OSError`。 |
| `get_num_elements()` | `int` | 返回索引当前包含的向量条数。 |
| `get_memory_usage()` | `int` | 返回索引当前占用的内存字节数。 |
| `check_id_exist(id)` | `bool` | 判断指定 `id` 当前是否存在于索引中。 |
| `get_min_max_id()` | `(int, int)` | 返回当前有效 ID 的 `(min_id, max_id)`；空索引或不支持时抛出 `VsagError`。 |
| `supports(feature)` | `bool` | 查询小写特性名（去掉 `SUPPORT_` 前缀，如 `"knn_search"`、`"delete_by_id"`、`"get_stats"`）。 |
| `get_stats()` | `dict` | 返回内存 `hgraph` 索引的静态图结构与健康度指标；其他索引抛出 `ValueError`。 |
| `analyze(queries, k, parameters=None, *, groundtruth=None, base=None, save_groundtruth=None, filter=None, missed_recall=None)` | `dict` | 对 `hgraph` 索引执行基于查询的召回率、耗时与未召回归因分析。 |

接口使用边界：

- **不提供单独的 `train()` 方法：** `pyvsag.Index` 在 `build(...)` 内一次性完成训练与建库。如需先独立 `Train` 再分批 `Add`，请使用 [C++ API](../api/) 或 [C API](c_api.md) 中的 `vsag_index_train`。
- **尚未在 `pyvsag` 暴露的能力：** ID/属性过滤器、附加信息（Extra Info）、迭代式搜索、原地更新 ID/向量，以及多向量检索（`simq` / `warp`）目前仅在 C++ 接口提供（数据型与回调型 ID 过滤器亦可通过 [C API](c_api.md) 调用）。
- **`calc_distances_by_id` 的输入转换：** 与 `build` / `knn_search` 不同，`calc_distances_by_id` 会按逻辑顺序将带步长的一维 NumPy 视图自动转换为连续的 `float32` / `int64` 数组。空查询或维度不匹配会抛出 `VsagError`，缺失或已删除的候选 ID 则产出 `NaN`（用 `np.isnan` 检测）。

## 稠密 NumPy 与稀疏 CSR 输入

| 索引 `dtype` | 传给 `build`、`add` 及检索方法的输入格式 |
| --- | --- |
| `float32` | `numpy.float32` 一维连续数组，或行优先二维 `(num_elements, dim)` 矩阵 |
| `float16` | `numpy.float16` 一维连续数组，或行优先二维 `(num_elements, dim)` 矩阵 |
| `bfloat16` | 保存原始 16 位 `bfloat16` 位模式的 `numpy.uint16` 数组 |
| `sparse` | CSR 数组：`index_pointers`（`uint32`）、`indices`（`uint32`）、`values`（`float32`） |

输入校验规则：

- **稠密向量零拷贝校验：** 在 `build`、`add`、`knn_search` 与 `range_search` 中，`pyvsag` 不会隐式转换或拷贝稠密数组。输入数组必须与上表 dtype 完全一致、采用本机字节序且为 C 连续内存（`array.flags.c_contiguous`），否则抛出 `ValueError`。
- **整数 ID 与 CSR 范围校验：** `ids`（`int64`）与稀疏 `index_pointers` / `indices`（`uint32`）必须为一维整数数组且数值落在目标类型范围内，绝不静默截断。浮点 ID、负数下标、非单调递增的 `index_pointers` 或转为 `float32` 时溢出的稀疏权重均会抛出 `ValueError`。

### 稀疏 CSR 示例与 `pyvsag.sparse`

CSR 布局中，第 `i` 条向量占据 `indices[index_pointers[i] : index_pointers[i + 1]]` 与对应 `values`，且 `index_pointers[0] == 0`：

```python
import numpy as np
import pyvsag

ptrs = np.array([0, 3, 7, 10], dtype=np.uint32)
cols = np.array([0, 3, 12, 1, 2, 12, 25, 0, 1, 2], dtype=np.uint32)
vals = np.array([1.0, 2.0, 0.4, 1.5, 1.0, 0.8, 3.0, 0.8, 0.9, 1.1], dtype=np.float32)
ids = np.array([1001, 1002, 1003], dtype=np.int64)

index = pyvsag.Index("sindi_v2", {
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 128,
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": "fp16",
        "use_reorder": True,
        "rerank_type": "fp32",
        "term_io": {"type": "memory_io"},
    },
})
index.build(index_pointers=ptrs, indices=cols, values=vals, ids=ids)

q_ptrs = np.array([0, 2], dtype=np.uint32)
q_cols = np.array([0, 3], dtype=np.uint32)
q_vals = np.array([1.0, 1.5], dtype=np.float32)
res_ids, res_dists = index.knn_search(
    q_ptrs, q_cols, q_vals, k=2, parameters={"sindi_v2": {"n_candidate": 50}}
)
```

读取 `eval_performance` 使用的稀疏 HDF5 评测数据集时，可调用 `pyvsag.sparse` 模块中的 `load_sparse_hdf5(path, splits=("train", "test"), *, require_sparse=True)`（需安装 `h5py`）与 `decode_sparse_bytes(buffer)`。详见[稀疏与词项检索](../scenarios/sparse_search.md)与 [HDF5 数据集格式](../tuning/autotune_and_eval.md#hdf5-数据集格式)。

## 诊断、评测与命令行入口

`pyvsag` 内置索引健康诊断模块（`pyvsag.analyze`）、性能评测模块（`pyvsag.eval`）、随包分发的 `vsag-usage` AI 编程助手技能查询接口以及对应的命令行工具。

| 入口 | 类型 | 说明 |
| --- | --- | --- |
| `pyvsag analyze <index_path> [options]` | CLI | 检查 `hgraph` 索引快照，可选执行查询召回与未召回归因分析，输出文本、JSON、Markdown 或 HTML 报告。 |
| `pyvsag-analyze-index` / `python -m pyvsag.analyze` | CLI | 保留原有默认行为的兼容诊断命令。 |
| `pyvsag eval <job.yaml>` / `pyvsag-eval` | CLI | 运行与 `eval_performance` 兼容的 YAML 评测任务（`python -m pyvsag.eval`；需安装 `pyvsag[eval]`）。 |
| `pyvsag skill [--path \| --print]` | CLI | 输出内置 `vsag-usage` 技能包目录路径（`--path`，默认），或将 `SKILL.md` 内容打印至标准输出（`--print`）。 |
| `pyvsag.get_skill_path()` | Python | 返回指向内置 `vsag-usage` 技能包目录（含 `SKILL.md`）的 `pathlib.Path` 对象。 |
| `pyvsag.analyze.inspect_file(path)` | Python | 在不重建索引的前提下读取任意序列化索引文件的 footer 元信息（`index_name`、`dim`、`data_type`、`metric_type` 等）。 |
| `pyvsag.analyze.build_report(...)` / `render_report(...)` | Python | 按规则集评估诊断结论（支持 `lang="en"` 或 `"zh"`），并渲染为 `"text"`、`"json"`、`"markdown"` 或 `"html"`。 |
| `pyvsag.eval`（`EvalDataset`、`evaluate_build`、`evaluate_search`、`run_job`） | Python | 基于原生评测内核，直接对 NumPy 数组或 HDF5 数据集测量建库吞吐、内存、召回率与 QPS。 |

Python 代码诊断示例（`get_stats`、`analyze` 与 `Index.from_file` 仅支持 `hgraph` 索引）：

```python
import pyvsag

info = pyvsag.analyze.inspect_file("hgraph.index")
loaded = pyvsag.Index.from_file("hgraph.index")

stats = loaded.get_stats()
report = loaded.analyze(
    queries,
    10,
    {"hgraph": {"ef_search": 100}},
    base=base_vectors,
    missed_recall={"max_queries": 50, "max_details": 10},
)
print(stats["_analysis"]["status"], report["recall_query"])
```

`analyze(...)` 关键规则：

- **召回真值来源：** 传入 `base`（二维 `float32` 矩阵或文件路径）实时计算精确真值，或传入 `groundtruth`（`(num_queries, >= k)` 整数 ID 矩阵、`(ids, distances)` 二元组，或 `.dev.gt` 文件路径）。设置 `save_groundtruth` 可将生成的真值原子写入普通文件路径。
- **未召回归因（`missed_recall`）：** 传 `missed_recall=True` 启用默认上限（最多 `100` 条查询、`20` 条明细），或传入包含 `enable`、`max_queries`、`max_details` 的字典。切勿同时在 `parameters` 内重复设置 `analyze.missed_recall`。
- **双语报告与 `_analysis` 元数据：** 向 `build_report(...)` 传 `lang="zh"` 或在命令行指定 `--lang zh`（或环境变量 `VSAG_REPORT_LANG=zh`）可生成中文报告。`get_stats()` 与 `analyze()` 返回的字典均包含 `_analysis` 字段，记录 `schema_version`、`analysis_type`（`"stats"` 或 `"search"`）、`status`（`"complete"`、`"partial"` 或 `"not_applicable"`）以及 `reference`（`"exact"`、`"approximate"` 或 `"none"`）。
- **`Index.from_file` 内存保护：** 重新打开 `hgraph` 快照时，`build_parameter` 中指定的文件型存储（`buffer_io`、`mmap_io`、`async_io`、`uring_io`）会被自动转为内存加载，防止诊断操作修改生产索引的底层文件。

完整命令行参数、报告字段定义与 `pyvsag.eval` 用法见[在线调优与索引诊断](../tuning/diagnostics.md)和[自动调优与性能评估](../tuning/autotune_and_eval.md)。

## 错误处理、日志与并发

| 异常场景 | 抛出异常类型 | 说明 |
| --- | --- | --- |
| 底层索引操作失败（`build`、`add`、`remove`、检索、`calc_distances_by_id`） | `pyvsag.VsagError` | `RuntimeError` 子类，携带正整数错误码 `.code`、方法名 `.operation` 与消息 `.message`。 |
| `save` / `load` 文件打开或底层流 I/O 失败 | `OSError` | `save` 失败不保证事务回滚，可能留下半写文件；生产环境建议先写临时文件再原子重命名。 |
| dtype、形状、内存连续性、字节序或数值范围不合法 | `ValueError` / `TypeError` | 在跨越 C ABI 边界前即拦截报错（向 `analyze` 传入非 `None` 的 `filter` 抛出 `NotImplementedError`）。 |
| 构造函数、`Index.from_file` 或原生 `analyze` 执行失败 | `RuntimeError` | 索引名称不支持或建库 JSON 参数有误时，`Index(...)` 抛出 `RuntimeError`。 |

```python
try:
    result_ids, distances = index.knn_search(query, 10, {"hgraph": {"ef_search": 100}})
except pyvsag.VsagError as err:
    print(err.operation, err.code, err.message)
```

日志与版本接口：

```python
pyvsag.set_logger_off()     # 关闭原生 VSAG 日志输出
pyvsag.set_logger_info()    # 仅输出 INFO 及以上级别日志
pyvsag.set_logger_debug()   # 输出 DEBUG 及以上级别详细日志
print(pyvsag.__version__)
```

- **多线程与 GIL：** 每次进入底层 C++ 库时都会释放 Python GIL。支持多个 Python 线程并发执行 `knn_search` 与 `range_search`；库内部 OpenMP 并行线程数由环境变量 `OMP_NUM_THREADS` 控制。
- **OpenMP 共存与多进程：** `pyvsag` 对自带的 OpenMP 符号做了隔离，可与 PyTorch、scikit-learn 按任意顺序在同一进程内导入（已在 `torch==2.15.0`、`scikit-learn==1.9.1` 与 `KMP_DUPLICATE_LIB_OK=FALSE` 下验证）。使用 `multiprocessing` 时请务必采用 `spawn` 启动方式，切勿跨 `fork` 共享 `Index` 实例。
- **浅拷贝语义：** `copy.copy(index)` 与原对象共享同一个原生索引句柄，底层资源在最后一个 Python 引用被回收时释放。

## 用可读的词项表示稀疏向量（SINDI）

`pyvsag` 的稀疏向量采用 CSR 格式，效率高但不便于手写：三个数组里放的是数字形式的
term ID，而不是词本身。处理文本、标签或关键词时，可以用 `pyvsag.sparse` 把
`{词项: 权重}` 的映射转换成 CSR 格式。

两个辅助函数覆盖完整流程：

```python
import pyvsag
from pyvsag.sparse import build_term_vocabulary, term_weights_to_csr

documents = [
    {"vector": 1.0, "search": 0.8},
    {"database": 1.2, "index": 0.6},
    {"vector": 0.7, "database": 0.9},
]

# ID 按词项字典序分配，因此映射结果与字典插入顺序无关。
vocabulary = build_term_vocabulary(documents)
index_pointers, indices, values = term_weights_to_csr(documents, vocabulary)
```

`term_weights_to_csr` 返回连续的 `numpy` 数组，dtype 与绑定层要求一致：
`index_pointers` 和 `indices` 为 `uint32`，`values` 为 `float32`；每个向量内部的
词项按 term ID 升序输出。空映射会保留为长度为零的行，因此 `index_pointers` 长度
恒为 `len(documents) + 1`，且首元素为 `0`。注意原生 SINDI 的 build/add 路径会
跳过长度为零的行，并通过失败 ID 列表报告，因此空文档（或词项被
`unknown_terms="ignore"` 全部丢弃的文档）不会被索引；如需确认，请检查
`build()` / `add()` 的返回值。

### 查询必须复用同一份词表

查询向量必须与入库文档使用相同的 term ID。用基础数据构建的词表来转换查询：

```python
query_pointers, query_indices, query_values = term_weights_to_csr(
    [{"vector": 1.0, "database": 0.5}], vocabulary
)
```

默认情况下遇到词表中不存在的词项会抛出 `ValueError`，并在错误信息中列出所有缺失的
词项。传入 `unknown_terms="ignore"` 则忽略未知词项，已知词项的 ID 不受影响：

```python
query_pointers, query_indices, query_values = term_weights_to_csr(
    [{"vector": 1.0, "unseen": 0.3}], vocabulary, unknown_terms="ignore"
)
```

### 两个容易混淆的参数

| 参数 | 位置 | 含义 |
| --- | --- | --- |
| `dim` | 顶层 | 对 `dtype: "sparse"` 是可选参数，SINDI 不会强制执行；它既不限制单个向量的非零项数量，也不限制 term ID 大小，可以省略。但省略并非无副作用：索引会采用内部默认值 4096（`MAX_DIM_SPARSE`），该值会写入序列化元信息，并由 `pyvsag.analyze.inspect_file` 报告。 |
| `term_id_limit` | `index_param` 内 | 词表上界，必须不小于 `max_term_id + 1`（且不超过 50,000,000）。 |

```python
import json

parameters = json.dumps({
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": len(vocabulary),   # ID 连续时取词表大小即可
        "window_size": 50000,
        "use_reorder": True,
        "rerank_type": "fp32",
    },
})

index = pyvsag.Index("sindi", parameters)
index.build(
    index_pointers=index_pointers,
    indices=indices,
    values=values,
    ids=[1001, 1002, 1003],
)
```

如果外部 term ID 存在较大空洞，可以启用 `remap_term_ids: true`，或相应放大
`term_id_limit`。

### 什么时候直接写 CSR

CSR 数组本身就是传输格式。如果上游流程已经产出稠密的 term ID（例如离线构建的
BM25 索引），直接构造 `index_pointers`、`indices` 和 `values` 可以少一次转换，
是更快的路径。这两个辅助函数解决的是可读性，不是性能。

完整可运行示例见 `examples/python/109_index_sindi.py`。

## 下一步

- [5 分钟快速上手](quickstart.md) 与[核心概念](core_concepts.md) — 回顾索引生命周期、距离度量公式与 JSON 参数结构。
- [稠密向量检索](../scenarios/dense_search.md) 与[稀疏与词项检索](../scenarios/sparse_search.md) — 为 `hgraph`、`ivf` 与 `sindi_v2` 选择 Tier 1 生产配置。
- [持久化与序列化](../scenarios/persistence.md) 与[索引生命周期与可变性](../scenarios/index_lifecycle.md) — 管理快照落盘、增量 `add` / `remove` 与跨 C++/Python 加载。
- [在线调优与索引诊断](../tuning/diagnostics.md) 与[自动调优与性能评估](../tuning/autotune_and_eval.md) — 深入使用 `pyvsag analyze` 与 `pyvsag.eval`。
- [C++ API 参考](../api/)、[C API](c_api.md) 与 [Node.js / TypeScript（`vsag`）](../api/typescript.md) — 对比各语言绑定的接口覆盖范围。
