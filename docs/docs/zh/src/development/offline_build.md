<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# 离线 / 内网环境构建

VSAG 在 CMake 配置与构建阶段通过 `ExternalProject_Add` 和 `FetchContent` 下载第三方依赖。在无外网或受限网络环境中，可将各依赖指向本地压缩包或内网镜像（内网 HTTP 服务、对象存储、Artifactory 等）以离线完成编译。

## 第三方下载的解析顺序

对每个需下载的依赖，VSAG 会构造有序候选 URL 列表，由 CMake 依次尝试并使用第一个成功的来源。以 `antlr4`（[`extern/antlr4/antlr4.cmake`](https://github.com/antgroup/vsag/blob/main/extern/antlr4/antlr4.cmake)）为例：

```cmake
set (antlr4_urls
    https://github.com/antlr/antlr4/archive/refs/tags/4.13.2.tar.gz
)
vsag_resolve_thirdparty_override (ANTLR4 4.13.2 antlr4_urls)

ExternalProject_Add (antlr4
    URL ${antlr4_urls}
    URL_HASH MD5=3b75610fc8a827119258cba09a068be5
    ...)
```

解析优先级如下：

1. **固定版本变量** `VSAG_THIRDPARTY_<LIB>_<PIN_SUFFIX>`（对应当前分支的确切依赖版本）。
2. **未带版本的旧变量** `VSAG_THIRDPARTY_<LIB>`（已弃用的兼容兜底；设置固定版本变量时忽略）。
3. **上游默认 URL**（定义在 `extern/<lib>/<lib>.cmake` 中）。

VSAG 不维护官方镜像源。CMake 只读取当前分支确切 pin 对应的变量，其余版本的变量会被忽略，因此同一套 CI 镜像或 shell 环境可以同时配置多个 VSAG 分支的依赖变量。

## 固定版本变量命名

后缀 `<PIN_SUFFIX>` 由依赖的固定版本标识符派生：

- **数字版本号**去掉开头单个 `v`/`V` 及紧邻数字前的库名前缀，ASCII 字母转大写，其余连续字符合并为 `_`。例如 `10.2.1` 和 `v10.2.1` 得到 `10_2_1`，`hdf5_1.14.4` 得到 `1_14_4`，`yaml-cpp-0.9.0` 得到 `0_9_0`。
- **完整提交哈希**生成 `COMMIT_<12_HEX>`，例如 `VSAG_THIRDPARTY_CPUINFO_COMMIT_CA678952A9A8`。
- **其他标签或 ref** 生成 `TAG_<NORMALIZED>_H<12_HEX>`，其中 `<12_HEX>` 为对大小写敏感的原始标识符取 SHA-256 后的大写前缀。
- 同一依赖若在 12 位十六进制处冲突，变量名会逐字符确定性扩展；完整摘要仍无法区分时，CMake 配置直接报错。

## 开始前的关键事项

- **支持本地路径或 URL：** 可传绝对路径（`/data/deps/fmt-10.2.1.tar.gz`）、`file://` URL 或任意 `http(s)://` URL。
- **保留哈希校验：** 每个依赖都会校验 `URL_HASH`（MD5 或 SHA-256），镜像或本地压缩包必须与上游文件逐字节一致。
- **配置阶段读取：** 修改环境变量后需重新运行 CMake 配置或先执行 `make clean`。
- **切勿设为空字符串：** `export VSAG_THIRDPARTY_FMT_10_2_1=` 会被 CMake 视为已定义并插入空 URL。停用覆盖请使用 `unset`。
- **按依赖独立配置：** 没有单一的全局镜像变量，只需配置当前构建实际拉取的依赖（见[我需要哪些依赖？](#我需要哪些依赖)）。
- **日志脱敏：** CMake 日志会打印命中的依赖、pin 与变量名，但不会输出可能含凭据的变量值。

## 环境变量

| `main` 上的固定版本变量 | 库 | 需镜像的上游压缩包 | 何时被拉取 |
| --- | --- | --- | --- |
| `VSAG_THIRDPARTY_JSON_3_11_3` | nlohmann/json 3.11.3 | `github.com/nlohmann/json/.../v3.11.3.tar.gz` | 始终 |
| `VSAG_THIRDPARTY_ANTLR4_4_13_2` | ANTLR4 runtime 4.13.2 | `github.com/antlr/antlr4/.../4.13.2.tar.gz` | 始终 |
| `VSAG_THIRDPARTY_OPENBLAS_0_3_34` | OpenBLAS 0.3.34 | `github.com/OpenMathLib/OpenBLAS/.../OpenBLAS-0.3.34.tar.gz` | 默认 BLAS（未使用系统 OpenBLAS 或 MKL 时） |
| `VSAG_THIRDPARTY_CPUINFO_COMMIT_CA678952A9A8` | pytorch/cpuinfo | `github.com/pytorch/cpuinfo/archive/ca678952...tar.gz` | 始终 |
| `VSAG_THIRDPARTY_FMT_10_2_1` | fmt 10.2.1 | `github.com/fmtlib/fmt/.../10.2.1.tar.gz` | 始终（未使用系统 `fmt` 时） |
| `VSAG_THIRDPARTY_THREAD_POOL_COMMIT_3507796E172D` | log4cplus/ThreadPool | `github.com/log4cplus/ThreadPool/archive/3507796e...tar.gz` | 始终 |
| `VSAG_THIRDPARTY_TSL_1_4_0` | Tessil/robin-map 1.4.0 | `github.com/Tessil/robin-map/.../v1.4.0.tar.gz` | 始终 |
| `VSAG_THIRDPARTY_ROARINGBITMAP_3_0_1` | CRoaring 3.0.1 | `github.com/RoaringBitmap/CRoaring/.../v3.0.1.tar.gz` | 始终 |
| `VSAG_THIRDPARTY_CATCH2_3_7_1` | Catch2 3.7.1 | `github.com/catchorg/Catch2/.../v3.7.1.tar.gz` | `ENABLE_TESTS=ON` |
| `VSAG_THIRDPARTY_HDF5_1_14_4` | HDF5 1.14.4 | `github.com/HDFGroup/hdf5/.../hdf5_1.14.4.tar.gz` | `ENABLE_TOOLS=ON` 且 `ENABLE_CXX11_ABI=ON` |
| `VSAG_THIRDPARTY_ARGPARSE_3_1` | p-ranav/argparse 3.1 | `github.com/p-ranav/argparse/.../v3.1.tar.gz` | `ENABLE_TOOLS=ON` 且 `ENABLE_CXX11_ABI=ON` |
| `VSAG_THIRDPARTY_YAML_CPP_0_9_0` | yaml-cpp 0.9.0 | `github.com/jbeder/yaml-cpp/.../yaml-cpp-0.9.0.tar.gz` | `ENABLE_TOOLS=ON` 且 `ENABLE_CXX11_ABI=ON` |
| `VSAG_THIRDPARTY_TABULATE_COMMIT_3A58301067BB` | p-ranav/tabulate | `github.com/p-ranav/tabulate/archive/3a583010...tar.gz` | `ENABLE_TOOLS=ON` 且 `ENABLE_CXX11_ABI=ON` |
| `VSAG_THIRDPARTY_HTTPLIB_0_35_0` | cpp-httplib 0.35.0 | `github.com/yhirose/cpp-httplib/.../v0.35.0.tar.gz` | `ENABLE_TOOLS=ON` 且 `ENABLE_CXX11_ABI=ON` |

每个依赖的上游 URL 与 `URL_HASH` 以对应的 [`extern/<lib>/<lib>.cmake`](https://github.com/antgroup/vsag/tree/main/extern) 为准。Intel MKL 不会下载，由 CMake 通过 `find_path` 在本机查找。

## 我需要哪些依赖？

- **核心库**（`make debug` / `make release`）：`JSON`、`ANTLR4`、`OPENBLAS`、`CPUINFO`、`FMT`、`THREAD_POOL`、`TSL`、`ROARINGBITMAP`。使用 Intel MKL（x86_64 下 `ENABLE_INTEL_MKL=ON`）或系统 OpenBLAS 时不下载 `OPENBLAS`；使用系统 `fmt` 时不下载 `FMT`。
- **测试**（`make test` 或 `ENABLE_TESTS=ON`）：额外需要 `CATCH2`。
- **工具**（`ENABLE_TOOLS=ON` **且** `ENABLE_CXX11_ABI=ON`）：额外需要 `HDF5`、`ARGPARSE`、`YAML_CPP`、`TABULATE`、`HTTPLIB`（见 [`cmake/VSAGThirdParty.cmake`](https://github.com/antgroup/vsag/blob/main/cmake/VSAGThirdParty.cmake)）。

## 示例

### A. 内网 HTTP 服务或对象存储（推荐）

```bash
export VSAG_MIRROR=https://mirror.corp.example.com/vsag-thirdparty

export VSAG_THIRDPARTY_JSON_3_11_3=$VSAG_MIRROR/v3.11.3.tar.gz
export VSAG_THIRDPARTY_ANTLR4_4_13_2=$VSAG_MIRROR/antlr4-4.13.2.tar.gz
export VSAG_THIRDPARTY_OPENBLAS_0_3_34=$VSAG_MIRROR/OpenBLAS-0.3.34.tar.gz
export VSAG_THIRDPARTY_CPUINFO_COMMIT_CA678952A9A8=$VSAG_MIRROR/cpuinfo-ca678952.tar.gz
export VSAG_THIRDPARTY_FMT_10_2_1=$VSAG_MIRROR/fmt-10.2.1.tar.gz
export VSAG_THIRDPARTY_THREAD_POOL_COMMIT_3507796E172D=$VSAG_MIRROR/thread_pool-3507796e.tar.gz
export VSAG_THIRDPARTY_TSL_1_4_0=$VSAG_MIRROR/robin-map-1.4.0.tar.gz
export VSAG_THIRDPARTY_ROARINGBITMAP_3_0_1=$VSAG_MIRROR/CRoaring-3.0.1.tar.gz

make release
```

### B. 预先下载的本地文件（完全离线）

先将上游压缩包拷入本机目录（如 `/data/vsag-deps`），再把变量指向绝对路径或 `file://` URL：

```bash
export VSAG_THIRDPARTY_JSON_3_11_3=/data/vsag-deps/v3.11.3.tar.gz
export VSAG_THIRDPARTY_ANTLR4_4_13_2=/data/vsag-deps/antlr4-4.13.2.tar.gz
export VSAG_THIRDPARTY_OPENBLAS_0_3_34=/data/vsag-deps/OpenBLAS-0.3.34.tar.gz
export VSAG_THIRDPARTY_CPUINFO_COMMIT_CA678952A9A8=/data/vsag-deps/cpuinfo-ca678952.tar.gz
export VSAG_THIRDPARTY_FMT_10_2_1=/data/vsag-deps/fmt-10.2.1.tar.gz
export VSAG_THIRDPARTY_THREAD_POOL_COMMIT_3507796E172D=/data/vsag-deps/thread_pool-3507796e.tar.gz
export VSAG_THIRDPARTY_TSL_1_4_0=/data/vsag-deps/robin-map-1.4.0.tar.gz
export VSAG_THIRDPARTY_ROARINGBITMAP_3_0_1=/data/vsag-deps/CRoaring-3.0.1.tar.gz

make release
```

### C. 只覆盖单个依赖

```bash
export VSAG_THIRDPARTY_OPENBLAS_0_3_34=https://mirror.example.com/OpenBLAS-0.3.34.tar.gz
make release
```

### D. 同时保留多个分支的 pin

不同分支的固定版本变量可以共存，切换分支时自动选用对应版本：

```bash
export VSAG_THIRDPARTY_OPENBLAS_0_3_23=/data/vsag-deps/OpenBLAS-0.3.23.tar.gz
export VSAG_THIRDPARTY_OPENBLAS_0_3_34=/data/vsag-deps/OpenBLAS-0.3.34.tar.gz
export VSAG_THIRDPARTY_YAML_CPP_0_8_0=/data/vsag-deps/yaml-cpp-0.8.0.tar.gz
export VSAG_THIRDPARTY_YAML_CPP_0_9_0=/data/vsag-deps/yaml-cpp-0.9.0.tar.gz

git switch main   # 选择 OpenBLAS 0.3.34 与 yaml-cpp 0.9.0
make release
```

## 备选方案：复用系统库

对于本机已安装的依赖，可设置 `VSAG_USE_SYSTEM_DEPS=ON` 或按依赖设置 `VSAG_USE_SYSTEM_<DEP>=ON` 直接跳过下载。支持复用的依赖列表见 [`DEVELOPMENT.md`](https://github.com/antgroup/vsag/blob/main/DEVELOPMENT.md#system-third-party-dependencies)。

## 常见问题

- **`HASH mismatch` 错误：** 本地或镜像文件与上游不一致。请重新下载原始压缩包，并核对 `extern/<lib>/<lib>.cmake` 中的 `URL_HASH`。
- **覆盖项未生效：** 确认在执行 `make` 或 `cmake` 的同一 shell 中 `export` 了变量，并重新配置或执行 `make clean`；查看配置日志中的 `Third-party override` 输出。
- **仍在访问外网：** 对照[我需要哪些依赖？](#我需要哪些依赖)检查已开启的选项（`ENABLE_TESTS`、`ENABLE_TOOLS`、Python 绑定）是否引入了未配置的依赖。

## 版本可用性

固定版本变量已在 `main` 提供；各发布分支各自维护对应的 pin。已弃用的无版本号覆盖项 `VSAG_THIRDPARTY_<LIB>`（PR #1606 引入，[#2308](https://github.com/antgroup/vsag/issues/2308) 回移）、上游默认 URL 兜底与[复用系统库](#备选方案复用系统库)保持兼容。
