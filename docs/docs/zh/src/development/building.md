<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# 编译构建

本页介绍如何从源码编译 VSAG、打包产物以及发布版本。

## 环境要求

- **操作系统**：Ubuntu 20.04+、CentOS 7+，或 Apple Silicon 上的 macOS 15+。
- **编译器**：GCC 10.5.0+、Clang 13.0.0+，或 Xcode Command Line Tools 自带的 Apple Clang。
- **CMake**：3.18.0+。
- **Ninja**：可用时优先使用，否则回退到 Unix Makefiles。
- **clang-format / clang-tidy**：必须为 20 版本，CI 会强制检查。
- 可选依赖：HDF5（`tools/eval/eval_performance` 需要）、libaio（`async_io` 后端）、liburing（Linux 上的 `uring_io`）以及 Intel MKL。

官方 Docker 开发镜像已包含匹配的工具链：

```bash
docker pull vsaglib/vsag:ubuntu
```

## 快速开始

```bash
git clone https://github.com/antgroup/vsag.git
cd vsag
./scripts/deps/install_deps.sh
make release
```

依赖脚本会根据 Linux 发行版或 macOS 自动选择安装流程。官方 `pyvsag` 预编译 wheel 同时发布 Linux（`manylinux_2_28_x86_64`、`manylinux_2_28_aarch64`）与 Apple Silicon macOS 15+（`macosx_15_0_arm64`）版本；独立 C++ 与 C 归档包面向 Linux `x86_64`。直接运行 `make release` 会生成 `build-release/src/libvsag.{a,so}`（macOS 为 `.dylib`）。

## Makefile 目标

完整列表可通过 `make help` 查看，常用目标如下：

```text
debug       调试构建（默认不编译测试、工具和示例）
release     发布构建（默认不编译测试、工具和示例）
dev         开发者构建：debug + 测试 + 工具 + 示例
test        启用测试并运行单元测试和功能测试
cov         启用覆盖率插桩
asan / tsan 使用 AddressSanitizer / ThreadSanitizer 构建
test_asan / test_tsan  在 Sanitizer 下运行单元测试
fmt         运行 clang-format
lint        运行 clang-tidy
fix-lint    就地应用 clang-tidy 修复（会直接改源码）
pyvsag      构建 py3-none 的 pyvsag wheel
dist-pre-cxx11-abi / dist-cxx11-abi / dist-libcxx  构建可分发的压缩包
clean / clean-release  清理构建目录
```

存在可用的 `ninja` 时使用 Ninja，否则使用 Unix Makefiles。显式指定的生成器优先，例如 `make debug CMAKE_GENERATOR='Unix Makefiles'`。构建目录与生成器绑定，切换生成器前先运行对应的清理目标。

`DEBUG_BUILD_DIR` 传入普通路径即可，例如 `make asan DEBUG_BUILD_DIR="custom build"`。Makefile 调用 CMake 时会自动加引号，变量值里不要再写字面引号。

## 环境变量

Makefile 会把 `VSAG_ENABLE_*` 变量转换为 CMake 缓存选项（`ENABLE_*`）。下表默认值对应直接运行 `make release` 的情况。

| Makefile 变量 | CMake 选项 | 默认值 | 作用 |
| --- | --- | --- | --- |
| `VSAG_ENABLE_INTEL_MKL` | `ENABLE_INTEL_MKL` | `OFF` | 使用 Intel MKL 作为 BLAS 后端，否则使用 OpenBLAS |
| `VSAG_ENABLE_LIBAIO` | `ENABLE_LIBAIO` | Linux 上为 `ON` | 通过 libaio 启用 `async_io` 后端 |
| `VSAG_ENABLE_TOOLS` | `ENABLE_TOOLS` | `OFF` | 编译 `tools/` 下的工具 |
| `VSAG_ENABLE_EXAMPLES` | `ENABLE_EXAMPLES` | `OFF` | 编译 `examples/cpp/` 下的示例 |
| 无 | `ENABLE_LIBURING` | `OFF` | 安装 liburing 后启用 Linux `uring_io` 后端 |
| 无 | `ENABLE_CUDA` | `OFF` | 编译可选的 CUDA 后端，需要 NVIDIA 工具链 |
| 无 | `CMAKE_BUILD_TYPE` | 由目标决定 | Debug 或 Release |

其他 Makefile 变量：`COMPILE_JOBS`（默认 `6`）、`DEBUG_BUILD_DIR`（默认 `./build/`）、`RELEASE_BUILD_DIR`（默认 `./build-release/`）、`CMAKE_INSTALL_PREFIX` 和 `CMAKE_GENERATOR`。

直接调用 CMake 时使用缓存选项名：

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_INTEL_MKL=ON
cmake --build build-release -j
```

在非 Linux 平台或未安装 liburing 时，请求 `uring_io` 的配置会打印一次告警并回退到 `buffer_io`。`ENABLE_CUDA=OFF` 时会编译一份导出相同符号的空实现，调用方可以无条件链接，在运行时再判断是否有设备。

### Datacell 编译并行度

`COMPILE_JOBS` 控制整个项目的编译并行度。`DATACELL_COMPILE_JOBS=0`（默认值）不设单独上限。使用 Ninja 且内存有限时，可以设为正整数，让 datacell 和 RaBitQ factory 两个对象库共用这个上限：

```bash
make asan COMPILE_JOBS=24                         # 所有源文件共享 24 路
make asan COMPILE_JOBS=3 DATACELL_COMPILE_JOBS=1   # ARM CI：datacell 最多同时编译一个文件
```

直接调用 CMake 时使用 `-DVSAG_DATACELL_COMPILE_JOBS=N`。该上限对所有构建模式生效，且不会超过全局上限。正整数要求 Ninja，其他生成器只能用 `0`。ARM Linux/macOS 的 ASan 任务显式设为 `1`，其他任务跟随全局并行度。

### 构建性能基准

每周的构建性能基准是 nightly 工作流的一个 profile。从 `main` 触发，`ref` 可以是 `main`，也可以是 `main` 历史中的完整 commit SHA：

```bash
gh workflow run nightly-ci.yml --ref main -f profile=build-performance -f ref=main
gh workflow run nightly-ci.yml --ref main -f profile=build-performance -f ref=<full-main-history-sha>
```

## 离线 / 内网环境构建

VSAG 在配置和构建阶段下载第三方库。网络受限时，可以通过按依赖划分的 `VSAG_THIRDPARTY_*` 变量指向本地路径或内网镜像，详见[离线 / 内网环境构建](offline_build.md)。

## 工具链分层验证

Full VSAG 的 CPU 目标使用 C++20 编译；安装后的公开头文件和 `vsag::vsag` 目标支持 C++17 客户端。CUDA 源文件、Node.js 绑定和独立 Lite 继续使用 C++17。

Linux 开发以 GCC 13 为主编译器、Clang 20 为第二编译器。GCC 10.5.0 / Clang 13.0.0 基线保留为兼容性验证目标：Nightly CI 用它编译库和测试，发布流程只复查库本身。Ubuntu 依赖安装脚本要求 Ubuntu 24.04+，会安装 GCC 13 和 LLVM 20；其他发行版需要自行准备工具链。CI 镜像基于 Ubuntu 26.04，Ubuntu 24.04 仍是开发与运行兼容目标。发布包保持原有 manylinux/glibc 基线，客户端不需要 C++20 编译器。

每个编译器使用独立的构建目录：

```bash
make test DEBUG_BUILD_DIR=build_gcc13 EXTRA_DEFINED="-DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13"
make test DEBUG_BUILD_DIR=build_clang20 EXTRA_DEFINED="-DCMAKE_C_COMPILER=clang-20 -DCMAKE_CXX_COMPILER=clang++-20"
```

启用 CUDA 时，需要选择已安装 CUDA toolkit 支持的 host compiler。CMake 默认把 `CMAKE_CUDA_HOST_COMPILER` 设为 CPU 编译器；组合不受支持时，用 `EXTRA_DEFINED="-DENABLE_CUDA=ON -DCMAKE_CUDA_HOST_COMPILER=/path/to/toolkit-supported-g++"` 显式指定。只做 CPU 检查无法验证 CUDA 构建。

## 编译 pyvsag 包

```bash
make pyvsag
pip install wheelhouse/pyvsag-*.whl
```

- wheel 为 `py3-none` 包，每个架构构建一次即可覆盖所有 CPython 3.10+。
- `make pyvsag` 运行 `scripts/python/local_build_wheel.sh`，产物写入 `wheelhouse/`。
- 在安装有 Docker 的 Linux 上，cibuildwheel 在 `manylinux_2_28` 镜像中构建并运行部分 `tests/python` 用例；随后 `scripts/python/check_wheel_libs.py` 检查 wheel 是否打包或链接了 libgfortran、libquadmath、libaio 或 liburing（只有 `VSAG_USE_SYSTEM_DEPS=OFF` 时才执行该检查）。
- 在未安装 Docker 的 Linux 或 Apple Silicon macOS 15+（`arm64`）上，脚本构建本机 wheel（Linux 标签为 `linux_<arch>`，macOS 标签为 `macosx_15_0_arm64` 并静态链接 OpenBLAS 与 LLVM OpenMP 20.1.8），安装到当前虚拟环境（或新建的 `.venv/`）并运行 `tests/python`。
- wheel 内含 `libvsag_c`，以 `ENABLE_PYBINDS=ON` 和 `ENABLE_LIBAIO=OFF` 构建。不用 Docker 时可以通过 `VSAG_ENABLE_LIBAIO=ON python -m build --wheel python` 覆盖。

安装方式与运行时行为见 [pyvsag](../guide/pyvsag.md)。

## 分发压缩包

```bash
make dist-pre-cxx11-abi   # _GLIBCXX_USE_CXX11_ABI=0
make dist-cxx11-abi       # _GLIBCXX_USE_CXX11_ABI=1
make dist-libcxx          # libc++（Clang）
```

压缩包包含头文件、静态库、动态库和版本元数据。在本地试跑发布打包脚本：

```bash
COMPILE_JOBS=6 bash ./scripts/release/dist.sh
VSAG_THIRDPARTY_ENV_FILE="/path/to/dependency urls.env" bash ./scripts/release/dist.sh
```

`VSAG_THIRDPARTY_ENV_FILE` 可选，文件每行写一条 ASCII 格式的 `VSAG_THIRDPARTY_<NAME>=URL`，也支持[带版本标识的变量名](offline_build.md)。值按字面解析，不要写 `export`、引号或行尾注释。重复键或非法行会在构建镜像前报错；显式设为空或不可读的路径同样报错。只有机器内存充足时才调高 `COMPILE_JOBS`。

### 独立 C 产物包

`bash scripts/release/dist_c.sh` 在 `manylinux_2_28` 镜像中构建 `dist/vsag-c-<tag>-linux-x86_64.tar.gz`，需要 Docker。它沿用 `python/setup.py` 中 `vsag_c` 的编译选项，因此与 `pyvsag` 加载的是同一个库。压缩包包含 `include/vsag/vsag_c_api.h`、`include/vsag/vsag_eval_c_api.h`、`lib/libvsag_c.so`（静态链接 `libstdc++` 与 `libgcc`，只导出 `vsag_*` 符号）、说明运行时依赖的 `README.txt`，以及源码树中存在时附带的 `LICENSE` 和 `NOTICE`。

运行环境为 glibc 2.28+ 的 Linux x86_64，需要 `libgomp.so.1`，不需要 C++ 运行时：

```bash
cc -std=c11 -I<prefix>/include client.c -L<prefix>/lib -lvsag_c
```

`bash scripts/release/check_c_archive.sh <archive> <tag>` 会检查目录结构、glibc 符号版本、导出符号、`DT_NEEDED`、`RPATH`，以及精确的 `VSAG_RELEASE_VERSION=<tag>` 标记，然后把 `tests/c_client/vsag_c_client.c` 作为纯 C 客户端编译运行。发布工作流在 AlmaLinux 8（glibc 2.28）容器中执行该检查。

### 发布用 C++ 压缩包

发布时基于固定的 `source_sha` 只构建一次两个 Linux x86_64 压缩包：`vsag-vX.Y.Z-pre-cxx11-abi.tar.gz`（glibc 2.17 基线）和 `vsag-vX.Y.Z-cxx11-abi.tar.gz`（glibc 2.28 基线）。构建前 `scripts/release/tag_source.sh` 会先打标签，确保 `libvsag.so` 与 `BUILD_INFO` 中记录的是发布版本。

每个压缩包都会在干净的 Ubuntu 24.04 环境中安装，并分别用 GCC 13 和 Clang 20 按对应的 libstdc++ ABI 测试。客户端需要 C++17 工具链，且 `-D_GLIBCXX_USE_CXX11_ABI` 取值必须匹配。运行时依赖满足基线的 glibc、`libaio.so.1`、`libgomp.so.1`、`libm` 和 `libgcc_s`；C++ 标准库已静态链接。Ubuntu 24.04 及以后只提供 `libaio.so.1t64`，需要手动创建 `libaio.so.1` 兼容链接。

## 发布流程

只有拥有 `Maintain` 或 `Admin` 角色的用户才能运行 `Release` 工作流（`.github/workflows/release.yml`），且只能从 `main` 触发。所有 job 都基于同一个固定提交构建，不支持预发布版本。

### 正式发布（operation=release）

输入参数：`release_version`（不带 `v` 前缀的 `X.Y.Z`，远端不能已存在 `vX.Y.Z` 标签）与 `source_sha`（`main` 上可达的完整 40 位 SHA，且 `src/vsag.cpp` 中必须包含 `VSAG_RELEASE_VERSION` 标记行）。

一次运行会构建并校验六个文件：`vsag-vX.Y.Z-pre-cxx11-abi.tar.gz`、`vsag-vX.Y.Z-cxx11-abi.tar.gz`、`vsag-c-vX.Y.Z-linux-x86_64.tar.gz`、`pyvsag-X.Y.Z-py3-none-manylinux_2_28_x86_64.whl`、`pyvsag-X.Y.Z-py3-none-manylinux_2_28_aarch64.whl` 与 `pyvsag-X.Y.Z-py3-none-macosx_15_0_arm64.whl`。每个 wheel 的版本必须为 `X.Y.Z`，原生库中必须嵌入精确的 `VSAG_RELEASE_VERSION=vX.Y.Z` 标记，并在目标平台上通过安装测试。

### 封存已验证的发布文件

所有检查通过后，`release-manifest` job 调用 `scripts/release/make_release_manifest.py create` 生成记录大小与 SHA-256 的 `release-manifest.json`，并上传保留 30 天的 `release-bundle-vX.Y.Z`（六个文件和 manifest）与 `release-reports-vX.Y.Z`（全部校验报告）。运行摘要会显示恢复截止时间，过期后只能重新发起发布。校验已下载的 bundle：

```bash
python3 scripts/release/make_release_manifest.py verify --manifest release-manifest.json --files-dir files [--version X.Y.Z --tag vX.Y.Z --source-sha <sha>]
```

### 审批并发布

- 封存时会读取仓库变量 `VSAG_RELEASE_PYPI`（默认 `testpypi`，可设为 `pypi`）并记录下来，之后再修改变量不影响本次运行。
- `publish` job 等待受保护环境 `release` 的审批人批准。
- 批准后先重新校验 bundle，再在 `source_sha` 上创建 `vX.Y.Z` 标签。
- 随后把六个文件和 manifest 上传到草稿 GitHub Release，通过 PyPI Trusted Publishing 上传 wheel，最后公开 Release。已存在且一致的文件会跳过，内容冲突则中止。
- 目标为 `testpypi` 时，GitHub Release 保持草稿状态。
- `publish-verify` 在三个平台上检查公开产物并运行 `scripts/release/smoke_pyvsag.py`。

这是唯一的发布途径，不使用 PyPI API token。标签由工作流创建，不会触发兼容性索引生成，公开发布后需要手动触发：

```bash
gh workflow run release.yml -f operation=index -f version=vX.Y.Z
```

切换生产发布到 PyPI：先完成[预演](#预演发布)，为 `pyvsag` 注册 PyPI Trusted Publisher（工作流 `release.yml`、环境 `release`），把 `release` 环境限制为 `main` 分支，设置 `VSAG_RELEASE_PYPI=pypi` 并完成首次发布，最后删除 `PYPI_API_TOKEN` secret 并吊销该 token。

### 恢复中断的发布

如果 `publish` 中途失败，且 bundle 仍在有效期内，不要重新发起发布，而是执行：

```bash
gh workflow run release.yml -f operation=recover -f original_run_id=<release run id>
```

原运行必须已成功封存，且恰好有一个未过期的 bundle 及对应的发布意图记录。`publish` 重新审批后只上传缺失的文件；遇到哈希冲突或标签指向其他提交时会中止。

### 开发版发布（operation=dev）

`Maintain` 或 `Admin` 可以把某个 `main` 提交的 pyvsag wheel 作为开发版发布：

```bash
gh workflow run release.yml --ref main -f operation=dev
gh workflow run release.yml --ref main -f operation=dev -f source_sha=<sha>
```

- 版本号为 `X.(Y+1).0.devN`：`vX.Y.Z` 是最近的稳定标签，`N` 是其后的提交数。例如 `v1.1.0` 之后 240 个提交对应 `1.2.0.dev240`。
- 已打标签的提交会被拒绝，应改用 `operation=release`。
- 开发版只发布 wheel，不创建标签或 GitHub Release，不构建压缩包，也跳过兼容性和并发检查。
- 同一版本只能发布一次。nightly TestPyPI 工作流使用相同的版本规则，因此对它已发布过的提交运行 `testpypi` 开发版会提前失败。
- 用户通过 `pip install --pre pyvsag` 安装。从 TestPyPI 安装：

```bash
pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ pyvsag==<version>
```

### 每周自动开发版发布

`release.yml` 每周一 UTC 02:00 把 `main` 最新提交发布为开发版，只在 `antgroup/vsag` 中运行。若该提交已有标签或版本已存在则跳过。定时任务使用 `dev-release` 环境：无需审批、只允许 `main`，并拒绝非开发版版本号。PyPI 上需要为 `dev-release` 环境另行注册一个 Trusted Publisher。如需暂停，由 Admin 给 `dev-release` 添加必需审批人。

### 处理有缺陷的发布

不要删除或移动已发布的标签和 GitHub Release。

1. 修改 Release 标题和说明，写明缺陷内容以及替代版本。
2. 评估是否 [yank](https://docs.pypi.org/project-management/yanking/) 该版本；安装行为有误的 wheel 应当 yank。
3. 不要复用版本号，通过新的发布运行发布 `X.Y.(Z+1)`。

### 预演发布

首次正式发布前，在 fork 仓库中针对 TestPyPI 完整预演：为工作流 `release.yml`、环境 `release` 注册 TestPyPI Trusted Publisher，保持 `VSAG_RELEASE_PYPI=testpypi` 并使用未用过的版本号，在 fork 的 `scripts/release/release_candidate.py` 中调整 `REPOSITORY` 和 `REF`。依次验证正常发布、中断后执行 `operation=recover`，以及哈希冲突时 `publish` 能正确中止。运行链接记录在 [#3541](https://github.com/antgroup/vsag/issues/3541)。
