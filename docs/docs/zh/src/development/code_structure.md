<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# 代码目录结构

本页说明 VSAG 仓库的顶层目录、C++ 核心子系统划分以及默认构建产物目录。

## 项目结构

| 路径 | 内容说明 |
| --- | --- |
| `include/vsag/` | 对外稳定的 C++17 与 C ABI 公开头文件（`index.h`、`engine.h`、`dataset.h`、`resource.h`、`constants.h`、`vsag_c_api.h`） |
| `src/` | 核心 C++ 实现及同目录单元测试（`*_test.cpp`） |
| `tests/` | Catch2 功能测试、回归测试、兼容性测试，以及 C、Python、Node.js 测试套件 |
| `examples/cpp/` | 可直接运行的 C++ 示例 |
| `examples/python/` | 可直接运行的 Python 示例 |
| `examples/typescript/` | 可直接运行的 Node.js / TypeScript 示例 |
| `python/` | `pyvsag` Python 包（基于 cffi 的绑定层与 wheel 打包脚本） |
| `typescript/`、`node_bindings/` | Node.js / TypeScript 绑定（npm 包 `vsag`） |
| `lite/` | 独立的 C++17 `VSAG Lite` 子集 |
| `tools/` | 评测、自动调参、诊断与兼容性工具（`eval_performance`、`tools/autotune/`、`check_compatibility`） |
| `extern/` | 第三方依赖的 CMake 集成定义（非依赖变更请勿修改） |
| `cmake/`、`scripts/`、`docker/` | CMake 模块、构建/测试/发布辅助脚本与容器镜像定义 |
| `docs/` | 网站文档源（`docs/docs/{en,zh}/src/`）、博客、JSON Schema 与协作规范 |

## 核心源代码（`src/`）

- **`src/index/` 与 `src/algorithm/`**：公开 `Index` 适配层（`IndexImpl<T>`）与具体索引算法（`hgraph`、`ivf`、`sindi_v2`、`simq`、`pyramid`、`lazy_hgraph`、`brute_force`、`warp` 及旧版 `sindi`）。
- **`src/datacell/`**：图结构、倒排桶、量化编码、属性与 extra info 的模块化存储单元。
- **`src/quantization/`**：量化器（`fp32`、`fp16`、`bf16`、`sq8`、`sq8_uniform`、`sq4_uniform`、`rabitq`、`pq`、`pqfs`、`saq`）与向量变换。
- **`src/simd/`**：面向 x86_64 与 AArch64 的运行时指令集分发与距离算子。
- **`src/attr/` 与 `src/impl/`**：属性倒排索引、过滤求值、内存分配器、线程池、聚类与图辅助算子。
- **`src/io/` 与 `src/storage/`**：内存与磁盘 IO 后端（`memory_io`、`buffer_io`、`async_io`、`uring_io`）及序列化读写流。
- **`src/factory/`**：索引注册表、公共参数解析与工厂创建入口。

## 命名与目录约定

- 公开 C++ API 放在 `include/vsag/`，统一使用 `vsag` 命名空间。
- 实现代码放在 `src/`，除特殊模块外同样位于 `vsag` 命名空间，源文件统一使用 `.cpp` 后缀（不使用 `.cc`）。
- 代码格式、命名与静态检查规则见 [C++ 编码指南](coding_style.md)。

## 构建产物目录

- `make debug`、`make dev`、`make test`、`make asan` 和 `make tsan` 默认输出到 `build/`（`DEBUG_BUILD_DIR`）。
- `make release` 默认输出优化后的库与二进制文件到 `build-release/`（`RELEASE_BUILD_DIR`）。
- `make pyvsag` 将构建好的 Python wheel 写入 `wheelhouse/`。
