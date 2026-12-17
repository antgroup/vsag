# 安装

VSAG 是一个向量检索库，支持在 C++、Python 和 Node.js / TypeScript 程序中使用。核心 C++
库支持 Linux，也支持在 Apple Silicon 上使用 macOS 15 或更高版本从源码构建。完整 CI
仍以 Linux 为主；预编译 C++ 包和正式 PyPI wheel 仍只面向 Linux，macOS wheel 可通过
[TestPyPI](pyvsag.md#每晚构建testpypi) 获取。

如果使用的是 Python，可以从官方第三方包仓库 PyPI 下载，包名为 [`pyvsag`](https://pypi.org/project/pyvsag/)。`pyvsag` 的版本与源代码版本一一对应，版本功能可以直接参考 [GitHub 发布日志](https://github.com/antgroup/vsag/releases)。Python 包是 `py3-none-manylinux_2_28` wheel，可以在 glibc 2.28 及以上的 Linux（x86_64 或 aarch64）和 CPython 3.10 及以上版本中运行，详见 [pyvsag](pyvsag.md)。通过如下命令获得最新版本：

```bash
pip install pyvsag
```

## Node.js / TypeScript

使用 Node.js 22+ 和 npm。预编译 CI 目标为 Linux x64/arm64（Ubuntu 24.04，glibc 2.39+）和 Apple Silicon（macOS 15+），不代表已公开发布。请在可信仓库确认 `vsag` 和同版本平台包均已发布后再运行 `npm install vsag`，不要关闭可选依赖。源码构建需准备 C++ 依赖和 Node 头文件，然后执行：

```bash
cd typescript
npm ci
npm run build
npm test
```

示例见 `examples/typescript/103_index_hgraph.ts`。稠密向量使用 `Float32Array`，同步操作会阻塞调用线程。调用 `close()` 释放索引。

### JavaScript 升级时的不兼容变更

- `build` 和 `add` 以 `BigInt64Array` 返回失败的 ID。`getMinMaxId()` 的字段改为 `bigint`。`checkIdExist` 接受有符号 64 位范围内的 `bigint` 或安全整数。
- 请捕获异常并检查 `error.code`。参数类型错误可能抛出 `TypeError`（`INVALID_ARGUMENT`），原生操作失败则抛出 `Error`。`remove` 失败时不再返回 `0`，`0` 仅表示未删除任何向量。`calcDistancesById` 在原生距离数量与 ID 数量不一致时抛出 `INTERNAL_ERROR`。

## 下载预编译二进制包

我们为 C++ 用户提供预编译的二进制包，可以在 [GitHub Releases](https://github.com/antgroup/vsag/releases) 中找到。

预编译二进制分为两个版本：

- **旧的 pre-C++11 ABI**：文件名为 `vsag-vX.Y.Z-pre-cxx11-abi.tar.gz`，使用 `-D_GLIBCXX_USE_CXX11_ABI=0` 编译；
- **C++11 ABI**：文件名为 `vsag-vX.Y.Z-cxx11-abi.tar.gz`，使用 `-D_GLIBCXX_USE_CXX11_ABI=1` 编译。

其中 `X.Y.Z` 是版本号。两个版本分别满足不同应用对 ABI 的需求。

## 使用 Docker 镜像

我们也提供了包含完整开发工具链的 Docker 镜像，推荐用于开发和 CI：

```bash
docker pull vsaglib/vsag:ubuntu
```

镜像内的工具版本（clang-format / clang-tidy 等）与项目要求保持一致。

## 从源代码构建

VSAG 可以使用 CMake 从源代码构建，支持 Linux `x86_64` / `aarch64`，以及 macOS
arm64。macOS 当前验证范围是核心 C++ 库的 `make debug`、`make release` 与
`make test`；Python wheel 打包仍以 Linux 为主。

构建依赖：

- 操作系统：
  - **Ubuntu 20.04** 或更高版本
  - 或 **CentOS 7** 或更高版本
  - 或 **macOS 15** 或更高版本（Apple Silicon）
- 编译器：
  - **GCC 10.5.0** 或更高版本
  - 或 **Clang 13.0.0** 或更高版本
  - macOS 使用 Xcode Command Line Tools 提供的 Apple Clang
- 构建工具：
  - **CMake 3.18.0** 或更高版本
  - **clang-format 20**（精确版本，用于代码格式化）
  - **clang-tidy 20**（精确版本，用于静态检查）
- 其他依赖项：
  - Linux：gfortran、OpenMP、libaio、Python 3.10+、curl
  - macOS：Xcode Command Line Tools、Homebrew

依赖项可以通过以下脚本安装：

```bash
# 自动识别当前平台
./scripts/deps/install_deps.sh

# 也可以直接调用平台脚本
./scripts/deps/install_deps_ubuntu.sh  # Debian / Ubuntu
./scripts/deps/install_deps_centos.sh  # CentOS / AliOS
./scripts/deps/install_deps_macos.sh   # macOS
```

如需 Linux `io_uring` 存储后端，请安装 liburing，并在直接配置 CMake 时添加
`-DENABLE_LIBURING=ON`。未启用时，`uring_io` 配置会回退到 `buffer_io`。用法与
限制见[磁盘索引](../resources/disk_index.md#启用-uring_io)。

VSAG 使用 CMake 管理工程，常用构建目标封装在项目根目录的 `Makefile` 中。运行以下命令可以在发布模式下编译并安装：

```bash
make release && make install
```

更多构建选项请参考 [编译构建](../development/building.md)。

## C++ 客户端兼容性

Full VSAG 源码构建在内部使用 C++20；安装后的公开头文件和 API 支持 C++17 客户端。CUDA、Node.js 绑定和独立 Lite 保持 C++17。Ubuntu 自动安装脚本要求 Ubuntu 24.04+，安装 GCC 13 和 LLVM 20；旧发行版需要自行准备对应工具链。预编译包保持既有 glibc 基线，客户端的 `_GLIBCXX_USE_CXX11_ABI` 必须与所选包一致。
