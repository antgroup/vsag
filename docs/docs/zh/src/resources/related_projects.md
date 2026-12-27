<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# 关联项目

本页汇总集成了 VSAG 的下游系统、算法设计参考库、评测工具以及各语言绑定。

## 使用 VSAG 的项目

- **[OceanBase](https://github.com/oceanbase/oceanbase)**：蚂蚁集团开源的分布式关系数据库，其向量索引与检索能力基于 VSAG 构建。
- **其他集成项目**：如果你的数据库或服务集成了 VSAG，欢迎提交 Pull Request 或 [GitHub Issue](https://github.com/antgroup/vsag/issues) 补充到本页。

## 算法与工程参考

- **[Faiss](https://github.com/facebookresearch/faiss)**：Meta Research 开源的向量相似性检索库，VSAG 在 IVF 与量化设计上参考了其中的做法。
- **[SPANN / SPTAG](https://github.com/microsoft/SPTAG)**：微软开源的大规模近似最近邻检索库，为 VSAG 的分区检索设计提供了参考。

## 生态工具

- **[ann-benchmarks](https://github.com/erikbern/ann-benchmarks)**：通用的 ANN 基准评测套件，VSAG 的[性能评估工具](../tuning/autotune_and_eval.md#性能评估工具)可直接读取其 HDF5 数据集格式。
- **[cffi](https://cffi.readthedocs.io/)**：`pyvsag` Python 绑定所使用的 C 外部函数接口库。
- **[node-addon-api](https://github.com/nodejs/node-addon-api)** 与 **[cmake-js](https://github.com/cmake-js/cmake-js)**：`node_bindings/` 与 `typescript/` 目录下 C++17 Node.js / TypeScript 绑定所使用的 Node-API 封装库与 CMake 构建工具。

## 语言绑定

- **C++17**：原生主接口，头文件位于 `include/vsag/`。
- **Python**：[`pyvsag`](../guide/pyvsag.md)，源码位于 `python/`。
- **C**：稳定 C ABI，头文件为 [`include/vsag/vsag_c_api.h`](../guide/c_api.md)。
- **Node.js / TypeScript**：npm 包名 [`vsag`](../api/typescript.md)，源码位于 `node_bindings/` 与 `typescript/`。
