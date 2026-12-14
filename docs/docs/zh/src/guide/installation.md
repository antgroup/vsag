<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python, c, typescript
-->

# 安装

可以通过预编译包直接安装 VSAG 的 Python（`pyvsag`）、Node.js（`vsag` 发布后）以及 Linux `x86_64` C++/C 运行库，也可以在 Linux 或 Apple Silicon macOS 上从源码编译。预编译 C++ 归档包及安装后的公开头文件支持 C++17 客户端工程，调用方无需升级到 C++20 编译器。

| 安装方式 | 适用场景 | 支持平台 | 入口命令或地址 |
| --- | --- | --- | --- |
| 安装预编译包 | 在 Python、C++17+、C11+ 或 Node.js 应用中直接集成，免去源码编译 | Python wheel 支持 Linux（`x86_64`、`aarch64`）与 macOS 15+（`arm64`）；C++/C 归档包支持 Linux `x86_64`；Node.js 22+ 需匹配的平台包 | `pip install pyvsag`、`npm install vsag`（发布后）或 [GitHub Releases](https://github.com/antgroup/vsag/releases) |
| Docker 开发容器 | 参与 VSAG 开发或运行测试，直接使用预置的完整工具链 | 支持运行 Linux 容器的宿主机 | `docker pull vsaglib/vsag:ubuntu` |
| 从源码编译 | 需要自定义 CMake 选项（`ENABLE_INTEL_MKL`、`ENABLE_LIBURING`、`ENABLE_CUDA`）、静态链接或适配特定 Linux 环境 | Linux（`x86_64`、`aarch64`）与 macOS 15+（Apple Silicon `arm64`） | `./scripts/deps/install_deps.sh` 与 `make release` |

## 安装预编译包

### Python（`pyvsag`）

```bash
pip install pyvsag
```

`pyvsag` 通过 `cffi` 调用 VSAG C ABI（`libvsag_c`），不依赖 CPython 或 NumPy 的 C ABI，因此每种 CPU 架构只需一个 `py3-none` wheel 即可通用于各受支持的 CPython 版本：

- **支持平台**：glibc 2.28 及以上的 Linux `x86_64` 与 `aarch64`（`manylinux_2_28_x86_64`、`manylinux_2_28_aarch64`），以及 Apple Silicon 上的 macOS 15+ `arm64`（`macosx_15_0_arm64`）。早期稳定版 PyPI 仅发布 Linux `manylinux_2_28` wheel；当前发布与每周开发版流水线（以及 [TestPyPI](pyvsag.md#每晚构建testpypi) 每晚构建和本地 `make pyvsag`）已同时产出 `macosx_15_0_arm64` wheel。Windows 与基于 musl 的发行版（如 Alpine）暂无预编译 wheel。
- **Python 版本**：CPython 3.10 及以上（已在 3.10–3.14 验证）。安装时会自动拉取 `numpy` 与 `cffi`，wheel 内已自带 OpenMP 运行时。

TestPyPI 安装方式、本地打包流程及接口说明详见 [Python (pyvsag)](pyvsag.md)。

### Node.js / TypeScript（`vsag`）

使用 Node.js 22+ 和 npm。预编译 CI 目标为 Linux x64/arm64（Ubuntu 24.04，glibc 2.39+）和 Apple Silicon（macOS 15+），不代表已公开发布。请在可信仓库确认 `vsag` 和同版本平台包均已发布后再运行 `npm install vsag`，不要关闭可选依赖。源码构建需准备 C++ 依赖和 Node 头文件，然后执行：

```bash
cd typescript
npm ci
npm run build
npm test
```

示例见 `examples/typescript/103_index_hgraph.ts`。稠密向量使用 `Float32Array`，同步操作会阻塞调用线程。调用 `close()` 释放索引。

#### JavaScript 升级时的不兼容变更

- `build` 和 `add` 以 `BigInt64Array` 返回失败的 ID。`getMinMaxId()` 的字段改为 `bigint`。`checkIdExist` 接受有符号 64 位范围内的 `bigint` 或安全整数。
- 请捕获异常并检查 `error.code`。参数类型错误可能抛出 `TypeError`（`INVALID_ARGUMENT`），原生操作失败则抛出 `Error`。`remove` 失败时不再返回 `0`，`0` 仅表示未删除任何向量。`calcDistancesById` 在原生距离数量与 ID 数量不一致时抛出 `INTERNAL_ERROR`。

### 独立 C++ 与 C 预编译包

[GitHub Releases](https://github.com/antgroup/vsag/releases) 提供面向 **Linux `x86_64`** 的三种预编译归档包：

| 归档包文件名 | 目标 ABI 与 glibc 基线 | 包含内容 |
| --- | --- | --- |
| `vsag-vX.Y.Z-cxx11-abi.tar.gz` | C++ `libstdc++` ABI 1（`-D_GLIBCXX_USE_CXX11_ABI=1`），glibc 2.28+（`manylinux_2_28`） | `include/vsag/`、`lib/libvsag.so`、`lib/libvsag_static.a` 及 CMake 包 `vsag::vsag` |
| `vsag-vX.Y.Z-pre-cxx11-abi.tar.gz` | C++ `libstdc++` ABI 0（`-D_GLIBCXX_USE_CXX11_ABI=0`），glibc 2.17+（`manylinux2014`） | 头文件、库文件与 `vsag::vsag` CMake 包，面向旧版 pre-C++11 ABI 工具链 |
| `vsag-c-vX.Y.Z-linux-x86_64.tar.gz` | 纯 C ABI，glibc 2.28+（`manylinux_2_28`） | `include/vsag/vsag_c_api.h`、`include/vsag/vsag_eval_c_api.h` 与 `lib/libvsag_c.so` |

客户端集成注意事项：

- **安装后的公开 C++ 头文件支持 C++17 客户端**：虽然 VSAG 内部实现按 C++20 编译，但 `include/vsag/` 下的全部公开头文件以及导出的 `vsag::vsag` CMake 目标仅要求 C++17（`-std=c++17` 或更高版本）。
- **保持 `_GLIBCXX_USE_CXX11_ABI` 一致**：编译 C++ 客户端时，`-D_GLIBCXX_USE_CXX11_ABI=1` 或 `0` 必须与所选归档包一致，否则会因 `std::string` 等符号 ABI 不匹配而链接失败。
- **运行时动态库依赖**：`libvsag.so` 已静态链接 `libstdc++`，运行时需要宿主机提供对应基线版本的 `glibc`、`libgomp.so.1` 和 `libaio.so.1`（Ubuntu 24.04+ 默认仅安装 `libaio1t64` 提供的 `libaio.so.1t64`，缺失 `libaio.so.1` 时需创建软链接）。独立 C 归档包已静态链接 `libstdc++` 与 `libgcc`，运行时仅依赖 `glibc` 2.28+ 与 `libgomp.so.1`，详见 [C API](c_api.md)。

解压 C++ 归档包（或执行 `make install`）后，将 `CMAKE_PREFIX_PATH` 指向安装前缀即可在 CMake 工程中引入：

```cmake
find_package(vsag CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE vsag::vsag)
```

## 从源码编译

### 官方 Docker 镜像

官方开发镜像已预装 GCC 13、Clang/LLVM 20（含精确版本 `clang-format` 20 与 `clang-tidy` 20）、CMake 3.18+、Ninja 及 HDF5：

```bash
docker pull vsaglib/vsag:ubuntu
docker run -it --rm -v "$(pwd)":/work -w /work vsaglib/vsag:ubuntu bash
```

### 宿主机环境要求

- **语言标准**：完整版 VSAG CPU 目标在内部使用 **C++20** 编译；安装后的公开头文件（`include/vsag/`）与 `vsag::vsag` 保持 **C++17** 兼容。可选 CUDA 后端（`ENABLE_CUDA=ON`，需 CUDA Toolkit 11.8+）、Node.js 绑定（`ENABLE_NODE_BINDS=ON`）以及独立构建的 [VSAG Lite](../development/lite_first.md)（`lite/CMakeLists.txt`）均使用 **C++17**。
- **编译器**：Linux 源码编译最低兼容基线为 **GCC 10.5.0+** 或 **Clang 13.0.0+**（由 CI 持续验证），日常开发与主线 CI 使用 **GCC 13** 与 **Clang 20**；macOS 使用 Xcode Command Line Tools 提供的 **Apple Clang**。
- **操作系统与 `./scripts/deps/install_deps.sh` 自动安装范围**：
  - **Ubuntu 24.04+（`x86_64`、`aarch64`）**：运行 `./scripts/deps/install_deps.sh` 会自动配置 GCC 13、LLVM 20（`clang-20`、`clang-format-20`、`clang-tidy-20`、`lld-20`、`libomp-20-dev`）、CMake、Ninja、`ccache`、OpenBLAS、LAPACKE、`libaio-dev`、`liburing-dev`、`libcurl4-openssl-dev`、`python3-dev`，并在 `x86_64` 上默认安装 `intel-mkl`（设置 `VSAG_INSTALL_INTEL_MKL=OFF` 可跳过）。
  - **较早版本或 RHEL 系 Linux 发行版（`x86_64`、`aarch64`）**：Ubuntu 工具链自动安装脚本仅支持 Ubuntu 24.04+；在 CentOS、RHEL、Rocky、AlmaLinux、Alibaba Cloud Linux 或 Anolis 上，`scripts/deps/install_deps_centos.sh` 会通过 `yum` 安装系统依赖库（`openblas-devel`、`lapack-devel`、`libaio-devel`、`libcurl-devel`、`libgomp`、`python3-devel`），但不会升级编译器。在 Ubuntu 20.04/22.04 或 CentOS 7 / RHEL 8 等系统上，请先自行准备 GCC 10.5.0+（或 Clang 13.0.0+）与 CMake 3.18+。
  - **Apple Silicon 上的 macOS 15+（`arm64`）**：需预先安装 Xcode Command Line Tools（`xcode-select --install`）和 [Homebrew](https://brew.sh/)。`./scripts/deps/install_deps.sh` 会通过 Homebrew 安装 `cmake`、`ninja`、`ccache`、`llvm@20`、`libomp`、`openblas` 与 `gcc`（提供 `gfortran`），CMake 则调用 Apple Clang（`libc++`）并链接系统 **Accelerate** 框架提供 LAPACK。不支持 macOS 14 及更早版本或 Intel Mac。
- **CMake 与生成器**：**CMake 3.18+**（在 macOS 本地执行 `make pyvsag` 构建 wheel 时需 **CMake 3.20+** 且 `PATH` 中包含 `perl`）。`Makefile` 检测到 `ninja` 可用时默认使用 **Ninja**，否则回退到 `Unix Makefiles`。
- **代码格式与静态检查工具**：执行 `make fmt` 或 `make lint` 时，`clang-format` 与 `clang-tidy` 必须精确为 **20** 版本（仅编译 `make release` 时无需安装）。

### 编译步骤与常用 `Makefile` 目标

```bash
git clone https://github.com/antgroup/vsag.git
cd vsag
./scripts/deps/install_deps.sh
make release
sudo make install   # 可选：安装至 CMAKE_INSTALL_PREFIX（默认为 /usr/local/）
```

常用 `Makefile` 目标：

| 目标 | 说明 |
| --- | --- |
| `make release` | 在 `build-release/` 目录构建可复现的 Release 产物（默认关闭 `ccache`、测试、工具与示例）。 |
| `make install` | 将 `build-release/` 中的头文件、库文件及 CMake 包配置安装到 `CMAKE_INSTALL_PREFIX`。 |
| `make debug` | 在 `build/` 目录执行普通 Debug 构建（开启 `ccache`，不含 Sanitizer，默认关闭测试、工具与示例）。 |
| `make dev` | 在 `build/` 目录执行完整开发构建（Debug + 测试 + Python C 绑定 + 工具 + 示例）。 |
| `make test` | 编译 Debug 测试目标并运行单元测试与功能测试套件。 |
| `make pyvsag` | 调用 `scripts/python/local_build_wheel.sh` 在 `wheelhouse/` 目录生成 `py3-none` Python wheel。 |
| `make dist-cxx11-abi` / `make dist-pre-cxx11-abi` / `make dist-libcxx` | 构建对应 `_GLIBCXX_USE_CXX11_ABI=1`、`0` 或 `libc++` 的可分发 Release 产物。 |
| `make asan` / `make tsan` / `make cov` | 分别启用 AddressSanitizer、ThreadSanitizer 或测试覆盖率插桩进行构建。 |
| `make fmt` / `make lint` | 使用 `clang-format` 20 格式化代码，或运行 `clang-tidy` 20 静态检查。 |

并行编译参数调优与 Sanitizer 用法见[编译构建](../development/building.md)，离线或内网镜像配置见[离线构建](../development/offline_build.md)。

### 可选 CMake 与 `Makefile` 功能开关

| `Makefile` 变量 | CMake 缓存选项 | 默认值 | 作用 |
| --- | --- | --- | --- |
| `VSAG_ENABLE_INTEL_MKL` | `ENABLE_INTEL_MKL` | `OFF` | 使用 Intel MKL 加速 BLAS 运算（仅支持 `x86_64`）。 |
| `VSAG_ENABLE_LIBAIO` | `ENABLE_LIBAIO` | Linux 为 `ON` / macOS 为 `OFF` | 启用基于 Linux `libaio` 的 `async_io` 磁盘后端。 |
| *（通过 `EXTRA_DEFINED` 传入）* | `ENABLE_LIBURING` | `OFF` | 启用 Linux `io_uring`（`uring_io`）后端；需安装 `liburing`，未启用时自动回退至 `buffer_io`，见[磁盘与低内存检索](../scenarios/disk_search.md)。 |
| `VSAG_ENABLE_TOOLS` | `ENABLE_TOOLS` | `OFF` | 编译 `tools/` 下的命令行工具（含 `eval_performance`，要求 `ENABLE_CXX11_ABI=ON`）。 |
| `VSAG_ENABLE_EXAMPLES` | `ENABLE_EXAMPLES` | `OFF` | 编译 `examples/cpp/` 下的 C++ 示例程序。 |
| *（通过 `EXTRA_DEFINED` 传入）* | `ENABLE_CUDA` | `OFF` | 编译可选的 CUDA 后端（C++17，要求 CUDA Toolkit 11.8+）。 |

可通过 `make` 传入 `VSAG_ENABLE_*` 变量或 `EXTRA_DEFINED`，也可直接调用 CMake 配置：

```bash
make release VSAG_ENABLE_TOOLS=ON VSAG_ENABLE_EXAMPLES=ON EXTRA_DEFINED="-DENABLE_LIBURING=ON"
# 或直接调用 CMake：
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_INTEL_MKL=ON -DENABLE_LIBURING=ON
cmake --build build-release --parallel 6
```

## 下一步

- [5 分钟快速上手](quickstart.md) — 使用 Python 或 C++ 完成第一个 `hgraph` 索引的构建、检索、落盘与加载。
- [核心概念](core_concepts.md) — 了解 `Dataset` 内存所有权、距离度量公式、量化重排流水线与 JSON 参数结构。
- [Python (pyvsag)](pyvsag.md)、[C API](c_api.md) 与 [Node.js / TypeScript（vsag）](../api/typescript.md) — 查看各语言绑定的安装细节与运行时行为。
- [编译构建](../development/building.md) — 配置离线依赖镜像、自定义构建目录及开发者测试目标。
