<!-- vsag-doc
tier: 3
category: api
status: experimental
languages: cpp
-->

# VSAG Lite（实验性）

> **[Experimental]** `libvsag-lite`（`vsag::lite::Index`）是面向资源受限环境的独立、单线程 C++17 稠密 L2 向量检索库，第三方依赖精简且拥有独立的二进制快照格式（`VSAGLT01` / `VSAGLQ01`）。它不链接完整版 `libvsag`，与完整版 [`vsag::Index`](../api/) **不具备** ABI 或快照兼容性。

| 项目 | 说明 |
| --- | --- |
| 层级 / 状态 | Tier 3 —— `[Experimental]` 独立 C++17 轻量子集 |
| 公开头文件 | `include/vsag/lite/index.h`（可选 `include/vsag/lite/persistent_index.h`） |
| CMake 包与目标 | `find_package(vsag-lite CONFIG REQUIRED)` -> `vsag::lite`（`libvsag-lite`） |
| 输入与距离语义 | `float32` 输入向量 + `int64_t` 外部 ID；返回平方 L2 距离或 `RABITQ8` 量化 L2 估计值 |
| 存储后端 | `BackendKind::BRUTE_FORCE`（默认 `FP32`）与 `BackendKind::GRAPH`（`FP32`、`FP16`、可选 `RABITQ8`） |
| 快照格式 | 小端 `VSAGLT01`（`FP32` 扁平 v1、`FP32` 图 v2、`FP16` 图 v3）与 `VSAGLQ01` v1（`RABITQ8`） |
| 并发契约 | 单实例单线程；调用方必须在外部串行化同一实例的所有读写与查询调用 |

## 构建与 CMake 集成

从仓库 `lite/` 子目录独立配置并安装动态库与静态库 `libvsag-lite`。如需启用 8 位 RaBitQ 图后端（`VectorStorage::RABITQ8`），显式添加 `-DENABLE_RABITQ_LITE_BACKEND=ON`：

```bash
cmake -S lite -B build-lite -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_RABITQ_LITE_BACKEND=ON
cmake --build build-lite -j
cmake --install build-lite --prefix "$PWD/install-lite"
```

下游 C++17 工程通过 `vsag::lite` 目标链接安装产物（完整消费示例见 `lite/example/CMakeLists.txt`、`lite/example/main.cpp` 与 `lite/example/rabitq_example.cpp`）：

```cmake
cmake_minimum_required(VERSION 3.18)
project(lite_consumer LANGUAGES CXX)
find_package(vsag-lite CONFIG REQUIRED)
add_executable(lite_app main.cpp)
target_link_libraries(lite_app PRIVATE vsag::lite)
```

## `vsag::lite::Index` 生命周期与检索接口

| 方法 | 签名 / 返回类型 | 行为说明 |
| --- | --- | --- |
| `Index::Create` | `Create(uint64_t dim)` -> `tl::expected<std::unique_ptr<Index>, Error>` | 创建空的固定维度 `FP32` `BRUTE_FORCE` 索引（要求 `dim > 0`）。 |
| `Add` / `Update` | `(int64_t id, const float* vector, uint64_t dim)` -> `tl::expected<void, Error>` | `Add` 拒绝重复 ID；`Update` 要求 ID 已存在且向量坐标均为有限值。 |
| `Remove` | `Remove(int64_t id)` -> `bool` | 物理删除记录并紧缩槽位；ID 不存在或图分配失败时返回 `false`。 |
| `BuildGraph` | `BuildGraph([VectorStorage,] max_degree = 16, ef_search = 128)` -> `tl::expected<void, Error>` | 显式构建单层图后端（`2 <= max_degree <= 64` 且 `ef_search >= max_degree`）。 |
| `Search` / `SearchWithOptions` | `(query, dim, k, [options,] [filter])` -> `tl::expected<std::vector<Neighbor>, Error>` | 返回最多 `k` 个满足 `IdFilter` 的 `{id, distance}`；`ef_search = 0` 沿用默认预算。 |
| `Save` / `Load` | `Save(std::ostream&)` / `Index::Load(std::istream&)` | 写入或从可定位 `istream` 加载完整快照（拒绝尾部多余字节）。 |
| 状态自省 | `Size()`、`Dim()`、`ActiveBackend()`、`ActiveVectorStorage()` | 查询当前记录数、向量维度以及生效的后端与存储精度。 |

```cpp
#include <vsag/lite/index.h>

#include <cstdio>
#include <fstream>
#include <iostream>

int main() {
    auto created = vsag::lite::Index::Create(3);
    if (!created) return 1;
    auto& index = **created;

    const float v1[]{1.0F, 2.0F, 3.0F};
    const float v2[]{2.0F, 3.0F, 4.0F};
    if (!index.Add(10, v1, 3) || !index.Add(20, v2, 3)) return 1;
    if (!index.BuildGraph(vsag::lite::VectorStorage::FP16, 4, 32)) return 1;
    if (!index.Update(10, v2, 3) || !index.Add(30, v1, 3) || !index.Remove(20)) return 1;

    auto hits = index.SearchWithOptions(
        v1, 3, 2, vsag::lite::SearchOptions{64}, [](int64_t id) { return id != 10; });
    if (!hits || hits->empty()) return 1;
    std::cout << "top id=" << hits->front().id << " l2=" << hits->front().distance << "\n";

    const char* tmp_path = "/tmp/lite_snapshot.vsag.tmp";
    const char* final_path = "/tmp/lite_snapshot.vsag";
    {
        std::ofstream out(tmp_path, std::ios::binary);
        if (!out || !index.Save(out)) return 1;
        out.close();
        if (!out) return 1;
    }
    if (std::rename(tmp_path, final_path) != 0) return 1;

    std::ifstream in(final_path, std::ios::binary);
    auto loaded = vsag::lite::Index::Load(in);
    return (loaded && (*loaded)->Size() == 2) ? 0 : 1;
}
```

## 可选持久化 Add

<a id="可选-add-自动持久化"></a>

在本地 POSIX 文件系统上，构建时开启 `-DENABLE_LITE_PERSISTENT_ADD=ON` 可安装 `include/vsag/lite/persistent_index.h`（`vsag::lite::PersistentIndex`）。调用 `PersistentIndex::Create(new_directory, std::move(seed_index))` 初始化包含基线快照 `checkpoint.vsag` 与同步追加日志 `add.log`（每次 `Add` 追加 `12 + 4 * dim` 字节并落盘校验值）的独占目录；进程退出重启后通过 `PersistentIndex::Open(directory)` 按序重放完整日志记录并丢弃末尾半写记录。单目录仅限单个外部串行化句柄操作，支持 `Add`、`Search`、`Size` 及导出普通快照的 `Save`。若追加或同步出现 I/O 错误，当前句柄即失效，需重新 `Open` 并核对外部 ID 后再决定是否重试。

## 运行约束与边界

- **与完整版 `libvsag` 隔离**：`libvsag-lite` 不提供 JSON `Factory` 配置、多线程并发、`sq8`、`mmap`、稀疏/多向量索引以及 Python/C/TypeScript 绑定，`VSAGLT01` / `VSAGLQ01` 快照也无法由 `vsag::Index` 加载；常规服务端集成请使用 [C++ API 参考](../api/)。
- **外部串行化并发控制**：单个 `vsag::lite::Index` 实例不支持并发调用（包括多线程只读 `Search`）。传入的 `const float*` 缓冲区仅在单次调用期间借用，结果与存储状态由索引独立持有。
- **显式切图与距离精度**：索引不会随数据量增长自动切换为图结构；`BuildGraph` 或图变更内存分配失败时会回滚逻辑状态（已扩容的底层内存可能保留）。`VectorStorage::RABITQ8` 要求 `BuildGraph` 时已有非空训练数据，转换后不保留原始 `float32` 向量，返回值为量化 L2 距离估计值而非精确平方 L2。
- **原子快照替换与异常映射**：`Save` 仅向输出流顺序写字节，不执行 `fsync`、校验和或原子文件替换；生产保存务必先写临时文件、检查流关闭状态后再原子重命名替换。`IdFilter` 回调抛出的 `std::bad_alloc` / `std::length_error` 会映射为 `NO_ENOUGH_MEMORY`，其余异常映射为 `INTERNAL_ERROR`，且不会破坏索引状态。
