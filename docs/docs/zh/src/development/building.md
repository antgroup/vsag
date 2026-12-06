# 编译构建

VSAG 使用 CMake 构建。Full VSAG 的内部 CPU 源码使用 C++20，Linux 保留 GCC 10.5.0+ / Clang 13.0.0+ 的源码编译器基线，开发和 CI 固定使用 GCC 13 / Clang 20，并单独验证旧基线。公开头文件和 API 保持 C++17 可用；CUDA 源文件、Node.js 绑定和独立 Lite 继续使用 C++17。clang-format 和 clang-tidy 固定为版本 20。

支持的平台包括 Ubuntu 20.04+、CentOS 7+，以及 Apple Silicon 上的 macOS 15+。
macOS 使用 Xcode Command Line Tools 提供的 Apple Clang 和 Homebrew 依赖；当前支持范围是
arm64 核心 C++ 构建，预编译 C++ 包与 Python wheel 仍以 Linux 为主。首次构建前运行：

```bash
./scripts/deps/install_deps.sh
```

脚本会自动选择 Linux 发行版或 macOS 对应的依赖安装流程。

如果需要启用 Linux `io_uring` 后端，请安装 liburing，并在直接配置 CMake 时添加
`-DENABLE_LIBURING=ON`。默认值为 `OFF`；在非 Linux 平台或未找到 liburing 时，
请求 `uring_io` 的配置会打印一次性告警并回退到 `buffer_io`。

如果需要构建可选的 CUDA 后端，请安装 NVIDIA 工具链（`nvcc` 在 `PATH` 中或设置
`CMAKE_CUDA_COMPILER`），并在直接配置 CMake 时添加 `-DENABLE_CUDA=ON`。默认值为 `OFF`；
关闭时会编译一份导出相同符号的空实现，调用方无条件链接、在运行时判断是否有设备。

在 CMake 配置中，有许多参数和编译目标。为了方便使用，我们将常用的编译目标（或命令）写到了 Makefile 中，以避免记忆各种配置或者从命令行输入大段参数。当存在可用的 `ninja` 且 CMake 支持 Ninja 生成器时，这些目标会优先使用 Ninja；否则会回退到 Unix Makefiles。显式设置的 `CMAKE_GENERATOR` 始终优先，例如可以使用 `make debug CMAKE_GENERATOR='Unix Makefiles'` 直接指定回退生成器。由于 CMake 构建目录与生成器绑定，更换现有构建目录的生成器前应先运行对应的清理目标。这些编译目标（或命令）可以通过在项目根目录运行 `make help` 查看：

```bash
Usage: make <target>

Targets:
help:                    ## Show the help.
##
## ================ development ================
debug:                   ## Build vsag with debug options.
dev:                     ## Build full developer configuration.
test:                    ## Build and run unit tests.
asan:                    ## Build with AddressSanitizer option.
test_asan: asan          ## Run unit tests with AddressSanitizer option.
tsan:                    ## Build with ThreadSanitizer option.
test_tsan: tsan          ## Run unit tests with ThreadSanitizer option.
clean:                   ## Clear build/ directory.
##
## ================ integration ================
fmt:                     ## Format codes.
cov:                     ## Build unit tests with code coverage enabled.
lint:                    ## Check coding styles defined in `.clang-tidy`.
fix-lint:                ## Fix coding style issues in-place via clang-apply-replacements, use it be careful!!!
test_parallel:           ## Run all tests parallel (used in CI).
test_asan_parallel: asan ## Run unit tests parallel with AddressSanitizer option.
test_tsan_parallel: tsan ## Run unit tests parallel with ThreadSanitizer option.
##
## ================ distribution ================
release:                 ## Build vsag with release options.
dist-pre-cxx11-abi:      ## Build vsag with distribution options.
dist-cxx11-abi:          ## Build vsag with distribution options.
dist-libcxx:             ## Build vsag using libc++.
pyvsag:                  ## Build the pyvsag wheel (one py3-none wheel per architecture) into wheelhouse/.
clean-release:           ## Clear build-release/ directory.
install:                 ## Build and install the release version of vsag.
```

## 构建阶段与缓存报告

采集器在干净构建、暖缓存重建和未改动的 no-op 阶段间保留 Ninja 历史。
只有命令成功且可用的 Ninja 数据记录零条构建边时，才验证为 no-op；缺少数据时明确标记为未验证。
JSON 和 Markdown 包含所有类别，包括 datacell 等嵌套生产模块、工具、示例及未分类工作。
多输出边只计一次。累计边耗时包含并行重叠时间，不等于墙钟时间；嵌套 ExternalProject
工作计入父边，而非逐个命令单独计时。

可缓存请求命中率为 `hits / (hits + misses)`。可用的不可缓存原因（包括
`could_not_use_precompiled_header`）单独报告；缺失计数及零分母在 JSON 中为 `null`，
在 Markdown 中为 `n/a`。由于未统计绕过 ccache 的编译器调用，整体缓存覆盖率不可用。
JSON 保留原始计数。报告不会修改 PCH 或缓存正确性设置。

依赖准备计时只覆盖 configure 前的源码准备和压缩包恢复，不代表全部依赖工作；后续下载、
配置、编译和安装位于配置或构建阶段。`/usr/bin/time -v` 的 Peak RSS 是被计时命令及其
等待子进程所报告的最大驻留集大小，并非所有同时运行构建进程的内存总和。

## 依赖大小指标

构建指标 JSON 使用 schema 版本 3。每个依赖的 `local_bytes`（Markdown 报告中的
**Local size**）是文件大小的合计，而不是实际分配的磁盘空间。它替代了 `source_bytes` 和
`build_bytes`：HDF5 和 OpenBLAS 在源码目录内构建，ANTLR4 的二进制目录也位于源码目录内，
因此无法可靠地将源码和构建产物分开统计。

对于 ExternalProject 依赖，合计值将整个依赖前缀目录统计一次，包含源码、构建产物、安装文件及
前缀目录内的元数据。共享 `BUILD_INFO_DIR`（默认为 `.vsag-build-info`）中的临时文件、
stamp、日志和元数据不计入 `local_bytes`，也不计入准备阶段表格的 `external_build_bytes`；
这两项均不代表 ExternalProject 的全部存储。对于 FetchContent 依赖，合计同级的 `<name>-src` 和 `<name>-build` 目录。
不统计符号链接项。单独缓存的 ExternalProject 归档在准备阶段表格中报告，不计入 `local_bytes`。
系统依赖显示为零，因为不测量主机上的安装文件；未分类或缺失的目录也贡献零字节。这是被测本地目录
的快照，既不是纯源码大小，也不是单独的构建产物大小。
## PR ASan 构建与独立构建基准

> **[ #2899 ](https://github.com/antgroup/vsag/pull/2899) 修复前，旧版 no-op 测量不可信。** 独立工作流会对缺少受支持 schema 3 `true_noop` 报告能力的 collector 明确预检失败。拆分 PR 构建本身并不修复 collector；前置 PR 尚未合并时，定时任务会失败，而不是发布误导性的旧版基线。

PR CI 的 **ASan Build X86** 只运行一次 `make asan COMPILE_JOBS=3`，保留 Ninja、compile commands、system OpenBLAS、examples 和 tools。Makefile 仍启用 tests、Sanitize 和 ASan/UBSan，changed-source lint、下游测试、兼容性检查及构建产物契约保持不变。`ccache --zero-stats` 只重置统计，**不删除缓存对象**。构建步骤记录耗时，always 步骤输出 verbose/兼容回退缓存诊断，不掩盖真实构建失败；ccache 仍启用并使用一次性 GitHub-hosted VM 上的默认目录，不跨 job 恢复或保存编译缓存。PR X86 的依赖归档缓存有意从恢复并保存改为**只恢复**（`actions/cache/restore@v5`），防止 PR 上下文将归档写回共享缓存；这项策略并不只适用于独立 benchmark。

**Nightly CI / Build Performance X86** 配置（`.github/workflows/nightly-ci.yml`, `profile=build-performance`）每周一 UTC 03:23 测 upstream `main`，也可通过 Actions 手动运行。它不是 PR required check，使用独立 concurrency、Ubuntu 24.04 hosted runner、180 分钟超时和 14 天报告保留期。工作流进入默认分支后，可运行：

```bash
gh workflow run nightly-ci.yml --ref main -f profile=build-performance -f ref=main
# 或指定本仓库 main 历史中可达的完整 40 位 commit SHA：
gh workflow run nightly-ci.yml --ref main -f profile=build-performance -f ref=<full-main-history-sha>
```

工作流本身必须从 `main` dispatch（其他工作流分支会被跳过），并显式 checkout `antgroup/vsag` upstream `main`，只接受 `main` 或该已获取 upstream 历史中的完整 SHA，并将实际 checkout 的 SHA（不是 dispatch 事件 SHA）及 main 基线写入 `target.txt`。PR ref、任意分支和未合并功能提交均被有意拒绝，因此迁移草稿分支无法通过此入口测量自己；hosted dispatch 和端到端验收需等工作流及受支持 collector 进入 main 后完成。fork 的定时任务被禁用。

安全边界采取保守策略：contents 只读权限、不使用业务 secrets、不保留 checkout 凭据，通过环境变量传递并引用输入，校验 SHA 及祖先关系；Ubuntu 安装使用工作流自身固定的包列表，而不以特权运行目标 ref 的安装脚本。包列表与 PR 的 OpenBLAS-only host 准备一致，后续应保持同步。现有 composite action checkout 固定版本的依赖源码；下载归档缓存只恢复、**不保存**，编译缓存完全不跨运行恢复或保存。全新 benchmark job 独占 `build/` 和 `.benchmark-ccache`，`--clear-ccache` 不触碰普通 PR 缓存；保留默认 `build/` 以兼容现有 collector/Makefile API。

“Cold”表示全新构建和空的**编译缓存**，不意味着网络或依赖下载也是冷启动。保持 collector 原有 CLI，流程为 configure → cold build → clean → warm ccache rebuild → no-op，warm 与 no-op 之间不再 clean。报告保留 JSON、Markdown、分阶段日志、峰值 RSS、Ninja 统计和 ccache 细项；`toolchain.txt` 记录工具版本和工作流实际环境变量值，`collector-command.txt` 记录工作流执行的、经过 shell 转义的 collector 调用命令。底层构建命令/选项以 collector 的分阶段日志为准，其报告保留依赖准备耗时与缓存元数据。compiler-cache key 只是说明性元数据，不证明恢复过缓存。并行累计 edge 时间不是墙钟时间，命中率不覆盖 bypass/PCH/link 工作；缺失遥测不能当作零。

预检不执行 collector，只检查已知 schema 3 能力，不证明测量逻辑本身正确。采集结束后还要求成功状态、Ninja 遥测可用、`true_noop: true` 和零 build edges。#2899 在 no-op 为 false 时可以只报告而不返回失败，因此此工作流会额外使该运行失败，并保留原始报告供诊断。残余生成/检查 edge 需要结合日志和 collector 的 build-edge 分类解释。未来未知 schema 也会保守失败，等待审核后适配。这是以暂时的红灯/缺失基线换取避免错误标记的权衡，不应绕过预检恢复旧报告。#2899 合并后需重新核验最终 API 及测试，包括日志缺失、历史重写、多输出 edge、源文件/头文件修改后的重建。本迁移不修改 collector、PCH、编译选项或持久化缓存。

## 编译 VSAG 库

`make debug` 是我们开发中最常用的命令，它会以开发模式编译整个项目，禁用大多数优化（`-O0`）并生成调试信息（`-g`）。该目标默认关闭测试、示例、工具和 Python 绑定；如需同时启用它们，可使用 `make dev`。

在默认设置下，开发模式的编译产物会生成在 `./build/` 目录中。可以通过如下命令运行单元测试：

```bash
./build/tests/unittests
```

以及通过如下命令运行功能测试：

```bash
./build/tests/functests
```

## 运行测试用例

除了上面提到的方法——编译后手动运行测试用例，VSAG 还支持用一条命令完成编译和运行所有测试：

```bash
make test
```

在我们的开发工作流中，代码修改完成后需要使用上述命令通过所有测试后，才会提交到 GitHub 仓库中。

## 内存和多线程测试

VSAG 是一个索引库，有大量的内存分配和并行计算的代码。我们依赖 AddressSanitizer 和 ThreadSanitizer 来检查发现内存和多线程的问题。当你在开发过程中遇到可疑的内存问题或者多线程问题，可以使用 `make test_asan` 或者 `make test_tsan` 来帮助问题发现。

## 清除编译工作区

当你在调试第三方库引入，或者 CMake options 时，可能会遇到明明修改了 cmake 文件却没有变化的问题，不妨试试 `make clean` 指令。它会清除掉 `build/` 目录的所有内容，然后你就可以像刚下载的新项目一样从头编译了。

## 格式化代码

我们使用 clang-format 工具来保持代码风格的统一，对应的配置文件路径是 `vsag/.clang-format`。

`make fmt` 命令会自动将 VSAG 的源代码格式化。这个命令需要你的环境中安装有 [clang-format](https://clang.llvm.org/docs/ClangFormat.html)。GitHub CI 会在每一个 Pull Request 中运行代码风格检查，以保证合并进主分支的代码风格一致。

## 代码覆盖率统计

`make cov` 会使用 coverage 参数来编译 VSAG 项目，使得测试用例运行后能够得到代码覆盖率统计文件。

## 静态代码分析

VSAG 使用 [clang-tidy](https://clang.llvm.org/extra/clang-tidy/) 工具来实现静态代码分析，旨在提前暴露一些编程规范上的问题，对应的配置文件路径是 `vsag/.clang-tidy`。

使用 `make lint` 可以在本地执行静态代码分析任务。同样地，可以使用 `make fix-lint` 来自动完成代码修复。

> 需要注意的是，fix-lint 命令会在源文件上直接修改，请确定你希望这样做！

## 编译发布模式

在生产环境中，我们需要使用发布模式的 VSAG 库。在此模式下，编译器会尽可能优化代码生成，以实现更好的运行性能。使用以下命令生成发布模式的 VSAG 库：

```bash
make release
```

为了和开发模式的产物区分开，发布模式的产物默认生成在 `./build-release/` 目录中。

如果你需要分发预编译产物，可使用以下目标以控制 ABI：

- `make dist-pre-cxx11-abi`：使用 `-D_GLIBCXX_USE_CXX11_ABI=0` 构建（pre-C++11 ABI）；
- `make dist-cxx11-abi`：使用 `-D_GLIBCXX_USE_CXX11_ABI=1` 构建（C++11 ABI）；
- `make dist-libcxx`：使用 `libc++` 代替 `libstdc++` 构建。

## 编译 pyvsag 包

pyvsag 是 VSAG 的 Python 版本。通过 `pip install pyvsag` 下载安装的 wheel 包就是通过 `make pyvsag` 命令构建出来的。

wheel 为 `py3-none` 平台包，不区分 Python 版本，每个架构只需构建一次，即可适用于所有受支持的 CPython（3.10+）：

```bash
make pyvsag
pip install wheelhouse/pyvsag-*.whl
```

`make pyvsag` 在仓库根目录运行 `scripts/python/local_build_wheel.sh`，并把 wheel 写入 `wheelhouse/`。
有 Docker 时通过 cibuildwheel 在 `manylinux_2_28` 镜像中构建，并在镜像内运行 `tests/python` 的一部分用例，
不会改动宿主机环境，随后运行 `scripts/python/check_wheel_libs.py`，如果 wheel 打包或链接了 libgfortran、libquadmath、libaio、liburing 就会失败（当 `VSAG_USE_SYSTEM_DEPS` 不是 `OFF` 时跳过，因为系统 OpenBLAS 会引入 libgfortran）。没有 Docker 时退回普通的 `python -m build`，把 wheel 安装到当前虚拟环境，并针对它运行
`tests/python`；这样得到的 wheel 带 `linux_<arch>` 标签，而不是 `manylinux_2_28`。如果当前不在虚拟环境中，
脚本会在仓库内创建 `.venv/`。

wheel 中包含 `libvsag_c`，使用 `ENABLE_PYBINDS=ON` 和 `ENABLE_LIBAIO=OFF` 构建。不使用 Docker 的构建可以用
`VSAG_ENABLE_LIBAIO=ON` 覆盖（例如 `VSAG_ENABLE_LIBAIO=ON python -m build --wheel python`）；该变量不会被转发到
Docker 构建中。安装 wheel、使用源码树中的构建结果以及运行时行为，见 [pyvsag](../guide/pyvsag.md)。

## 环境变量

在 Makefile 文件的开始可以看到一些 VSAG 编译系统定义的环境变量。这些变量可以通过命令行运行 `export` 命令，或者在 `.bashrc` / `.zshrc` 等 shell 配置文件中设置来修改。

环境变量说明如下：

- `CMAKE_GENERATOR`：显式指定 CMake 使用的生成器；未设置时优先选择可用的 Ninja，否则回退到 Unix Makefiles。其他可选值请参考 [CMake Generators](https://cmake.org/cmake/help/latest/manual/cmake-generators.7.html)；
- `CMAKE_INSTALL_PREFIX`：安装路径，即运行 `make install` 后头文件和库文件会被安装到哪里，一般不需要修改；
- `COMPILE_JOBS`：编译并行度，默认是 6 并行编译，建议设置成你的 CPU 核数以提高编译速度；
- `DEBUG_BUILD_DIR`：开发模式产物目录，非必要不修改；
- `RELEASE_BUILD_DIR`：发布模式产物目录，非必要不修改；
- `VSAG_ENABLE_INTEL_MKL`：是否启用 Intel MKL 作为 BLAS 后端，默认 `OFF`；关闭时使用 OpenBLAS；
- `VSAG_ENABLE_LIBAIO`：是否启用 `libaio`，默认 `ON`。

配置和构建目标的 `DEBUG_BUILD_DIR` 应传入普通路径，例如 `make asan DEBUG_BUILD_DIR="custom build"`。命令行引号由 shell 去除，Makefile 在调用 CMake 时会为路径加引号；不要在变量值中嵌入字面引号。

## 离线 / 内网环境构建

VSAG 会在配置 / 构建阶段下载第三方库。在离线或网络受限的环境中，可以设置按依赖的
`VSAG_THIRDPARTY_*` 环境变量，从本地路径或内网镜像（内网 HTTP 服务、OSS 存储桶等）获取每个
压缩包。完整的变量列表与示例见[离线 / 内网环境构建](offline_build.md)。

## 发布流程

如果要在 GitHub 上手动发布 Release，请在 `main` 分支上运行 `Release` 工作流，选择 `operation=release` 并填写以下参数：

- `release_version`：稳定版本号 `X.Y.Z`（不带 `v` 前缀）。工作流据此推导发布标签 `vX.Y.Z`，该标签不能已存在于远端。
- `source_sha`：要发布的完整 40 位 commit SHA，必须是 `main` 上可达的提交。候选校验
  （`Require release entry points in the candidate`）只要求 `src/vsag.cpp` 中包含
  `VSAG_RELEASE_VERSION` 标记行，且 `source_sha` 处存在候选侧的全部构建入口，因此只要满足这些
  条件，较旧的候选提交同样可以发布。

发布工具按作用对象分成两层：只检查最终产物的校验脚本（`release_candidate.py`、
`tag_source.sh`、`fetch_compatibility_fixtures.py` 及其 `compatibility_fixtures.json`、
`check_concurrency_report.py`、`check_c_archive.sh`、`check_cxx_archive.sh`、
`check_verified_digests.sh`、`check_release_wheels.py`、`make_release_manifest.py`）都取自
工作流版本（`github.workflow_sha`），并解压到源码树之外运行，因此修复校验脚本不需要重新选择
发布源码；其中 `check_c_archive.sh` 仍会编译候选提交自带的 `tests/c_client`。构建候选自身源码
的构建步骤与检查（`dist.sh`、`dist_c.sh`、wheel 构建/测试复合 action 以及兼容性测试）则取自
候选提交。

只有仓库角色为 `Maintain` 或 `Admin` 的用户才能启动该工作流。其他发起人、非 `main` 的分支、非法版本号或在 `main` 之外的提交都会在开始构建前被拒绝。所有 job 都基于该固定提交构建，即使运行期间 `main` 继续前进，发布内容也保持不变。不支持预发布版本。

### pyvsag 发布 wheel

同一次 `operation=release` 运行还会基于固定提交构建最终发布的三个 pyvsag wheel：Linux x86_64、Linux aarch64（manylinux 2.28）和 macOS 15 arm64。构建前会把该检出打上 `vX.Y.Z` 标签，因此 wheel 元数据和内置的 `libvsag_c` 都恰好报告 `X.Y.Z`，校验 job 只接受以下三个文件：

- `pyvsag-X.Y.Z-py3-none-manylinux_2_28_x86_64.whl`
- `pyvsag-X.Y.Z-py3-none-manylinux_2_28_aarch64.whl`
- `pyvsag-X.Y.Z-py3-none-macosx_15_0_arm64.whl`

该校验 job 会检查每个 wheel 的 `METADATA` 名称与版本、`WHEEL` 标签、必需的 `pyvsag/_version.py`（其内容必须声明 `X.Y.Z`），以及原生库中嵌入的、带分隔符的 `VSAG_RELEASE_VERSION=vX.Y.Z` 标记，并记录其 SHA-256 和大小。该标记必须精确匹配，包括前缀 `VSAG_RELEASE_VERSION=` 和结尾的 NUL 字节，因此携带 `vX.Y.Z0` 或 `vX.Y.Z-dirty` 的原生库会被拒绝。随后每个 wheel 都会在对应的目标平台上安装并实际运行测试（Linux x86_64、Linux aarch64 和 macOS 15 arm64），安装后的 `pyvsag.__version__` 必须等于 `X.Y.Z`。这些 wheel 随后会封存进发布 bundle，并在发布获批后作为 GitHub Release 资产和包索引内容发布，详见[审批并发布](#审批并发布)。

如果你想在本地手动执行同样的打包流程，可以运行：

```bash
COMPILE_JOBS=6 bash ./scripts/release/dist.sh
```

如需加速两个 ABI 容器中的依赖下载，可将 `VSAG_THIRDPARTY_ENV_FILE` 设置为宿主机上可读的普通文件路径（路径包含空格时需要引号）：

```bash
VSAG_THIRDPARTY_ENV_FILE="/path/to/dependency urls.env" bash ./scripts/release/dist.sh
```

文件使用 ASCII `VSAG_THIRDPARTY_<NAME>=URL` 行，变量名仅包含大写字母、数字和下划线，支持[带版本后缀的变量名](offline_build.md)。
URL 必须以 `https://` 等协议开头且不含空白；不要使用 `export`、引号或行尾注释。
允许空行和整行 `#` 注释，支持 LF、CRLF 和末行无换行符。
值按字面传递，保留 `=`、`&`、`#` 和 `$`，不执行 shell 展开。重复键、无效条目及超过 65,534 字节的行（不含行尾符）会在构建镜像前报错。
文件值覆盖镜像默认值；不会转发或修改宿主机的依赖环境变量。
CMake 优先使用带版本后缀的变量，再使用旧变量，并保留默认 URL 作为下载回退。
不设置该路径时保持原有行为；显式设置为空或不可读路径会报错。

如果机器内存足够，可以适当调大 `COMPILE_JOBS`；默认值会比较保守，以避免 CI 里再次触发
内存不足。

### 独立 C 产物包

`bash scripts/release/dist_c.sh` 生成 `dist/vsag-c-<tag>-linux-x86_64.tar.gz`，供没有 C++ 工具链的
宿主使用，需要 Docker。产物在与 C++ 包相同的 `manylinux_2_28` 镜像中构建，使用
`python/setup.py` 里 `vsag_c` 的选项（`ENABLE_PYBINDS=ON`），因此其中就是 `pyvsag` 加载的那个库。
`COMPILE_JOBS` 与可选的 `VSAG_THIRDPARTY_ENV_FILE` 的用法与 `dist.sh` 相同。

压缩包内容：

- `include/vsag/vsag_c_api.h`：公开 C ABI（`vsag_*` 函数与不透明句柄）。
- `include/vsag/vsag_eval_c_api.h`：同一 ABI 的评测扩展。
- `lib/libvsag_c.so`：共享库；`libstdc++` 与 `libgcc` 静态链接，只导出 `vsag_*` 符号。
- `README.txt`：该二进制自身的运行时依赖说明。
- 源码树提供时包含 `LICENSE` 和 `NOTICE`。

运行时要求为 Linux x86_64、glibc >= 2.28，以及 `README.txt` 中列出的 `DT_NEEDED` 依赖
（C 库与 GCC OpenMP 运行时 `libgomp.so.1`）。不需要任何 C++ 运行时包，C 客户端可直接构建：

```bash
cc -std=c11 -I<prefix>/include client.c -L<prefix>/lib -lvsag_c
```

`bash scripts/release/check_c_archive.sh <archive> <tag>` 不需要构建目录即可校验产物：检查目录结构，
所有必需的 glibc 符号版本不超过 `VSAG_MAX_GLIBC`（默认 `2.28`），随包的每个头文件都能针对包内
`include/` 目录正常完成预处理（编译失败即校验失败），所有导出的动态符号以 `vsag_` 开头且这些头文件
声明的每个函数都已导出，`DT_NEEDED` 位于运行时白名单内（不允许 `libstdc++`、`libgcc_s`、`libgfortran`、
`libaio`、`liburing`），没有泄漏绝对 `RPATH`/`RUNPATH`，并且库中包含完整的、以 NUL 结尾的标记串
`VSAG_RELEASE_VERSION=<tag>`。该行必须整行匹配，因此 `v1.2.30` 或 `v1.2.3-dirty` 无法满足 `v1.2.3`
的产物。随后它把 `tests/c_client/vsag_c_client.c` 当作纯 C 客户端编译（`-std=c11`，不带 `-lstdc++`，
并链接 `-lm`），并用包中的库运行。`Release` 工作流在 AlmaLinux 8（glibc 2.28）容器中运行该校验，因此
产物在支持的最老 glibc 上得到验证。该产物随后会与其他已验证文件一起封存进发布 bundle 并发布。

### 发布用 C++ 压缩包

两个 Linux x86_64 C++ 压缩包 `vsag-vX.Y.Z-pre-cxx11-abi.tar.gz` 与
`vsag-vX.Y.Z-cxx11-abi.tar.gz` 只基于固定的 `source_sha` 构建一次。容器构建前，
`scripts/release/tag_source.sh` 会用最终版本号给检出的提交打标签，并断言 `git describe`
只会解析出该标签，因此 `libvsag.so` 中嵌入的版本与 `BUILD_INFO` 记录的版本就是发布版本。
每个压缩包都必须包含精确、带分隔符的标记 `VSAG_RELEASE_VERSION=<tag>`；由其他修订构建的库
（例如 `v9.9.90` 或 `v9.9.9-dirty`）不会被当作子串命中，而是直接失败。

随后按用户实际获取的方式校验每个压缩包：下载到干净的 Ubuntu 24.04 环境、安装，并针对每种
受支持的 libstdc++ ABI，分别使用 GCC 13 与 Clang 20 执行以下检查：

- 使用匹配的 `_GLIBCXX_USE_CXX11_ABI` 值编译、链接并运行 C++17 客户端；
- 最高所需的 glibc 符号版本不超过压缩包基线：pre-C++11 ABI 为 2.17（manylinux2014），
  C++11 ABI 为 2.28（manylinux_2_28）；
- `libvsag.so` 导出 `vsag::init()`、`vsag::version()` 与 `vsag::Factory::CreateIndex(...)`，
  嵌入精确的 `VSAG_RELEASE_VERSION=vX.Y.Z` 标记，并附带公开头文件、`vsag` CMake 包，以及与
  tag、version、commit 匹配的 `BUILD_INFO`；
- 所有 `NEEDED` 条目均可解析，且 `RPATH`/`RUNPATH` 中不残留构建机路径。

发布前必须通过两道相互独立的校验。源码构建校验会在固定提交上用 GCC 13 与 Clang 20、针对
两种 libstdc++ ABI 从源码构建 VSAG，运行既有单元测试，审计 debug 与 release 产物的 C++
标准等级，并针对安装后的库编译运行 C++17 客户端。压缩包校验则按用户实际获取的方式校验
上述两个压缩包。只有两道校验都通过才会封存发布文件；封存要求压缩包的实际字节与每个成功的
压缩包校验任务记录的 SHA-256 摘要一致：每个校验任务都会记录它所校验压缩包的摘要，
`release-manifest` 任务会断言四条记录齐备、每个压缩包各有两条匹配记录，且每条记录的摘要都等于
它即将封存的文件摘要。因此发布阶段只会重新上传已被校验任务记录摘要的压缩包，这并不等于声称独立
重建可以逐字节复现。

两个压缩包在构建时需要按对应 ABI 配置的 C++17 工具链（`-D_GLIBCXX_USE_CXX11_ABI=0` 或
`1`，不匹配会导致链接失败），运行时需要以下库，主流发行版均已提供：不低于上述基线的
glibc、`libaio`（`libaio.so.1`）、GNU OpenMP 运行时（`libgomp.so.1`）、`libm` 与
`libgcc_s`。C++ 标准库已静态链接进 `libvsag.so`，因此该压缩包不会额外引入 `libstdc++`
运行时依赖；客户端仍会从自己的工具链链接标准库。Ubuntu 24.04 及更高版本只提供 libaio 的
time64 重建版本 `libaio.so.1t64`，此时需要为压缩包创建 `libaio.so.1` 兼容链接，校验环境
即按此方式准备。

### 封存已验证的发布文件

当所有校验都通过后——兼容性、HGraph 并发、C 产物包校验、C++ 压缩包校验矩阵、工具链校验，
以及 wheel 校验与安装测试——`release-manifest` 任务（“Seal the verified release files”）会下载
最终的六个文件：`vsag-vX.Y.Z-pre-cxx11-abi.tar.gz`、`vsag-vX.Y.Z-cxx11-abi.tar.gz`、
`vsag-c-vX.Y.Z-linux-x86_64.tar.gz`，以及
`pyvsag-X.Y.Z-py3-none-{manylinux_2_28_x86_64,manylinux_2_28_aarch64,macosx_15_0_arm64}.whl`
三个 wheel。它会按各校验任务记录的摘要重新核对两个 C++ 压缩包，并按 glibc 2.28 校验任务记录的
摘要重新核对 C 产物包，然后用 `scripts/release/make_release_manifest.py create` 写出
`release-manifest.json`。

清单按固定顺序记录 `schema_version`（`1`）、`repository`、`version`、`tag`、`source_sha`、
`run_id`、`run_attempt` 和 `files`；`files` 中的每一项包含 `name`、`kind`
（`cxx-archive`、`c-archive` 或 `wheel`）、`size` 与 `sha256`：

```json
{
  "schema_version": 1,
  "repository": "antgroup/vsag",
  "version": "X.Y.Z",
  "tag": "vX.Y.Z",
  "source_sha": "<40 位 commit sha>",
  "run_id": 1234567890,
  "run_attempt": 1,
  "files": [
    {"name": "vsag-vX.Y.Z-pre-cxx11-abi.tar.gz", "kind": "cxx-archive",
     "size": 96234051, "sha256": "<64 位小写十六进制>"},
    ...
  ]
}
```

运行摘要中会展示该清单表格、每个校验任务的结果表格、产物 ID 以及恢复截止时间。

该任务上传 `release-bundle-vX.Y.Z` 与 `release-reports-vX.Y.Z`，两者均自上传时起保留 30 天：
前者包含 `files/` 目录，其中恰好是这六个文件加上 `release-manifest.json`；后者包含全部校验
报告与清单（包括 Linux wheel 安装测试报告与已安装客户端工具链报告），每个来源产物一个目录。恢复
截止时间取两个产物实际 `expires_at` 中较早的一个；
如果仓库的产物保留期限会让它短于 29 天，该任务会直接失败。发布与恢复都必须在该截止时间之前
使用这个 bundle；一旦过期，需要重新发起一次发布运行。

任何人都可以针对已下载的 bundle 用清单重新校验，校验会要求文件集合恰好为这六个，并核对每个
文件的大小与 SHA-256：

```bash
python3 scripts/release/make_release_manifest.py verify --manifest release-manifest.json --files-dir files [--version X.Y.Z --tag vX.Y.Z --source-sha <sha>]
```

`publish` 现在会等待封存好的 bundle 并等待 `release` 环境的审批，因此只有在 bundle 创建并重新校验通过后才会发布。

### 审批并发布

“Seal the verified release files” 任务在封存发布文件的同时，就从仓库变量 `VSAG_RELEASE_PYPI`（默认
`testpypi`，也可为 `pypi`）解析出包索引，并将其写入与 `release-bundle-vX.Y.Z` 并列的
`release-publish-intent-vX.Y.Z` 产物。因此在封存之后再修改 `VSAG_RELEASE_PYPI` 不会影响该次运行：
发布流程，以及基于同一封存 bundle 发起的任何恢复，始终使用记录下来的索引。

`release-manifest` 成功后，`publish` 任务（“Publish the approved release”）会等待受保护的 GitHub 环境
`release` 的指定审核人批准：审核人由仓库管理员指定；“Prevent self-review” 保持关闭，因此同时具备
审核人身份的合规发起人可以批准自己的运行，强制第二人审批暂缓实施。

批准后，该任务按产物 ID 下载 `release-bundle-vX.Y.Z` 和 `release-publish-intent-vX.Y.Z`，在联系任何
外部服务之前用 `make_release_manifest.py verify` 重新校验 bundle，并检查该 intent 属于同一标签和
同一运行。随后它：

- 发布到发布 intent 中记录的包索引，因此事后修改 `VSAG_RELEASE_PYPI` 无法改变已批准发布的去向；
- 在固定的 `source_sha` 上创建标签 `vX.Y.Z`；已存在的标签必须已指向该提交；
- 创建或复用草稿 GitHub Release，并上传六个文件和 `release-manifest.json`：内容一致的资产会跳过，
  不完整的上传会被替换，冲突的资产会终止本次运行；
- 通过 PyPI Trusted Publishing 上传三个 wheel：已存在且完全相同的文件会跳过，同名但内容不同的
  文件会终止本次运行；随后轮询索引 JSON，直到三个文件都与清单一致；
- 把 GitHub Release 转为公开。

在 `antgroup/vsag` 上，如果包索引是 `testpypi`，GitHub Release 会保持草稿状态；只有发布到 PyPI 的
生产版本才会公开。同一标签的发布由按标签划分的 concurrency 组串行化。`publish-report` 总会在发布
尝试之后运行，把标签、Release、资产与索引状态写入运行摘要，使只完成一部分的发布可见。

本工作流是唯一的发布路径：手动发布 GitHub Release 不再构建或上传 wheel，也不再使用 PyPI API
token。

前提条件：`release` 环境已存在；在目标索引上为仓库 `antgroup/vsag`、工作流 `release.yml` 和环境
`release` 注册 Trusted Publisher，它不同于 `pyvsag-testpypi.yml` 使用的发布者；仓库变量
`VSAG_RELEASE_PYPI` 已设置。

### 切换生产发布到 PyPI

`VSAG_RELEASE_PYPI` 默认为 `testpypi`，因此在它保持 `testpypi` 期间，`antgroup/vsag` 上的每次发布
都会保持草稿状态。要将生产发布切换到 PyPI：

1. 完成 TestPyPI 预演（见“预演发布”一节）。
2. 为项目 `pyvsag` 注册 PyPI Trusted Publisher：owner 为 `antgroup`，repository 为 `vsag`，
   workflow 为 `release.yml`，environment 为 `release`。
3. 将 `release` 环境的部署分支限制为 `main`。
4. 将仓库变量 `VSAG_RELEASE_PYPI` 设置为 `pypi`。
5. 运行首次生产发布，确认 `publish` 与三个 `publish-verify` 任务全部成功，且 GitHub Release
   已公开。
6. 完成以上步骤后，再删除仓库 secret `PYPI_API_TOKEN`，并在 PyPI 上吊销该 token。

### 校验发布结果

`publish-verify` 在发布之后于 Linux x86_64、Linux aarch64 和 macOS 15 arm64 上运行。每个任务都会
检查公开标签指向 `source_sha`、Release 已公开，然后下载公开的 `release-manifest.json`（其哈希必须
与封存版本一致），并在 x86_64 上下载每个资产，比较大小与 SHA-256。随后每个任务用 `pip` 从索引
安装 `pyvsag==X.Y.Z`（CDN 尚未同步时重试），确认下载到的文件就是该平台对应的清单 wheel 且
SHA-256 相同、安装后的版本为 `X.Y.Z`，并运行冒烟测试 `scripts/release/smoke_pyvsag.py`。

标签由工作流的 `GITHUB_TOKEN` 创建，因此不会触发 `push: tags` 的兼容性索引生成。公开版本发布
后，需要显式调度一次，为该标签补充兼容性索引。将 `version` 填成刚刚发布的标签：工作流不为
`version` 提供默认值，并会拒绝任何不是已存在 `vX.Y.Z` 标签的取值，因此漏填时会直接失败，而不会
为错误的标签生成索引：

```bash
gh workflow run release.yml -f operation=index -f version=vX.Y.Z
```

### 恢复中断的发布

如果 `publish` 中途停止，只要 `release-bundle-vX.Y.Z` 仍可用，就不要重新发起发布运行。用
`operation=recover` 和 `original_run_id` 重新调度同一工作流，`original_run_id` 指向需要发布其
bundle 的那次发布运行：

```bash
gh workflow run release.yml -f operation=recover -f original_run_id=<release run id>
```

`recover-locate` 会检查发起人具有 `Maintain` 或 `Admin` 角色、原始运行是 `main` 上已完成的
`release.yml` `workflow_dispatch` 运行且其 “Seal the verified release files” 任务成功，并且恰好
存在一个未过期的 `release-bundle-v*` 产物。bundle 已过期或候选 bundle 不止一个都会被拒绝，此时
应重新发起一次发布运行。

`recover-locate` 还要求同一次运行存在 `release-publish-intent-v*` 产物：恢复会发布到该 intent 中
记录的索引，因此没有该产物的运行会被拒绝。intent 由封存任务写入，所以凡 “Seal the verified
release files” 任务成功的运行都具备；从未完成封存的运行只能改为重新发起一次发布运行。

随后 `publish` 会带着新的审批重新运行，跳过所有已发布且哈希一致的内容——标签、已有 release 资产
和已有 wheel——只上传缺失的部分；遇到哈希冲突或标签指向其他提交时会停止。恢复必须在原始运行
摘要中显示的恢复截止时间之前发起；bundle、其报告和 intent 三个产物都保留 30 天。

### 开发版发布（operation=dev）

为了让用户能尝试 `main` 上尚未发布的改动，`Maintain` 或 `Admin` 可以手动把某个 `main` 提交的
pyvsag wheel 发布到包索引；用户随后用 `pip install --pre pyvsag` 安装最新的开发版，或用
`pip install pyvsag==<version>` 安装指定版本。

启动方式：在 `main` 上进入 Actions → Release → Run workflow，选择 `operation=dev`，`release_version`
留空，`source_sha` 可选（留空表示当前 `main` 的最新提交，否则必须是 `main` 上可达的完整 40 位 SHA）：

```bash
gh workflow run release.yml --ref main -f operation=dev
gh workflow run release.yml --ref main -f operation=dev -f source_sha=<sha>
```

版本号由工作流自动推导为 `X.(Y+1).0.devN`：其中 `vX.Y.Z` 是该提交可达的最近稳定标签，`N` 是自该
标签以来的提交数，例如 `v1.1.0` 之后有 240 个提交时版本为 `1.2.0.dev240`。这与 nightly TestPyPI
构建使用同一套规则。已带标签的提交会被拒绝，请改用 `operation=release`。开发版属于预发布版本，
因此直接执行 `pip install pyvsag` 仍会安装最新的稳定版。
当 `VSAG_RELEASE_PYPI` 选择 TestPyPI（或未设置）时，wheel 只存在于 TestPyPI，需要让 pip 指向该
索引，同时保留 PyPI 用于安装依赖：

```bash
pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ pyvsag==<version>
```

工作流运行摘要会给出与本次发布索引对应的完整安装命令。

### 每周自动开发版发布

`release.yml` 还会按计划在每周一 02:00 UTC（北京时间 10:00）自动运行，把当前 `main` 的最新提交
发布为开发版，版本号规则、wheel 校验和发布后验证都与手动 `operation=dev` 运行一致。该计划任务
只在 `antgroup/vsag` 仓库中运行。

当 `main` 的最新提交已带标签，或其版本号已存在于索引上（即自上次开发版发布以来 `main` 上没有新
提交）时，本次运行会被跳过，并以 “Dev release skipped” 摘要报告为成功。

审批方式与手动运行不同：手动 dev 运行在 `release` 环境中等待审批，而计划运行通过 `dev-release`
环境发布——该环境没有必需审批人，且只允许 `main` 分支。只有 dev 发布任务可以使用 `dev-release`，
并且它会拒绝上传任何版本号不是开发版（`X.Y.0.devN`）的内容，因此该环境无法发布稳定版。

维护者需要做一次性初始化配置：创建 `dev-release` 环境（部署分支仅限 `main`，不设必需审批人），
并在 PyPI 上为 `pyvsag` 项目新增第二个 Trusted Publisher，仓库填 `antgroup/vsag`、工作流填
`release.yml`、环境填 `dev-release`。缺少这一步时，计划任务的上传会在 Trusted Publishing 阶段
失败。

计划本身无法单独暂停，除非停用整个工作流；如需临时阻止，可由 Admin 给 `dev-release` 增加必需
审批人，此后运行会像手动运行一样等待审批。

dev 运行首先执行候选校验（角色、`main` 可达性，以及该版本尚未出现在索引上），随后构建三个
wheel（Linux x86_64、Linux aarch64、macOS arm64），逐个校验（版本元数据，以及原生库中与提交匹配
的 `git describe` 标记）并安装测试；接着 `dev-publish` 任务在 `release` 环境中等待审批，通过
Trusted Publishing 上传到由仓库变量 `VSAG_RELEASE_PYPI` 选择的索引（`pypi` 或 `testpypi`，默认
`testpypi`）；最后由各平台下载已发布的 wheel 并执行冒烟测试。

dev 运行不会创建 git 标签，不会创建 GitHub Release，不会构建 C / C++ 产物包，也不会执行兼容性与
并发校验。

同一个版本只能发布一次，因此对同一提交重新运行会在候选校验阶段失败，请改为发布更新的 `main`
提交。由于 nightly 的 pyvsag TestPyPI 工作流已经用同一套版本规则上传 `main` 构建，针对 nightly
已发布过的提交、目标索引为 `testpypi` 的 dev 运行会按设计提前失败。

### 处理有缺陷的发布

不要删除已发布的标签或 GitHub Release 记录：用户和镜像可能已经获取，移动或删除标签会破坏可
复现性。应：

1. 编辑 GitHub Release 的标题和说明，明确标注该版本有缺陷、问题是什么，并链接替代版本。
2. 决定是否在索引上 yank 该版本，参见
   [Yanking](https://docs.pypi.org/project-management/yanking/)。yank 会让新的解析避开该版本，
   同时保持已固定版本的安装可用，因此无法正确安装的 wheel 应当 yank。
3. 绝不复用版本号：通过新的发布运行发布修复后的 `X.Y.(Z+1)`。

### 预演发布

在工作流合并之后、首次生产发布之前，应先在测试仓库（fork）中配合 TestPyPI 完整预演一次：

- 为该仓库、`release.yml` 和 `release` 环境注册 TestPyPI Trusted Publisher，并在其中创建
  `release` 环境。
- 保持 `VSAG_RELEASE_PYPI=testpypi`。
- 使用 TestPyPI 上尚未使用过的版本号。`scripts/release/release_candidate.py` 只接受
  `antgroup/vsag` 和 `refs/heads/main`，因此测试仓库必须修改其副本中的 `REPOSITORY` 和 `REF`。
  如果从 `main` 以外的分支触发，`REF` 必须指向该分支，且 `release` environment 必须允许该分支。
- 场景一，正常发布：以 `operation=release` 运行并批准 `publish`，确认 Release、资产、wheel 以及
  三个 `publish-verify` 任务全部正确。
- 场景二，中断与恢复：在部分资产已上传后取消 `publish`，然后执行 `operation=recover`，确认只上传
  缺失的文件。
- 场景三，哈希冲突：把草稿 Release 中的一个资产替换为内容不同的文件，执行 `operation=recover`，
  确认 `publish` 停止而不是覆盖它。

将预演运行链接记录在 [#3541](https://github.com/antgroup/vsag/issues/3541)。

### Datacell 编译并行度

`COMPILE_JOBS` 控制整个项目的编译并行度。`DATACELL_COMPILE_JOBS=0`（默认值）
不添加单独上限，datacell 和 RaBitQ factory 文件与其他文件共享总并行额度。
使用 Ninja 且内存有限时，可设置正整数，让这两个对象库共用一个编译上限：

```bash
make asan COMPILE_JOBS=24                         # 所有源文件共享 24 路
make asan COMPILE_JOBS=3 DATACELL_COMPILE_JOBS=1   # ARM CI：datacell 最多同时编译一个文件
```

直接调用 CMake 时使用 `-DVSAG_DATACELL_COMPILE_JOBS=N`。该上限适用于所有构建模式，
不改变编译选项或测试范围，实际并行度仍受全局上限约束。
正整数设置要求 Ninja；其他生成器使用 `0` 并通过全局并行度限制资源。
ARM Linux/macOS ASan 任务显式设为 `1`，其他任务跟随全局并行度。
提高并行度需要更多内存；这个调度选项不能解决缓存未命中问题。

## 工具链分层验证

Linux 开发以 GCC 13 为主编译器、Clang 20 为第二编译器。分别使用独立目录执行 `make test DEBUG_BUILD_DIR=build_gcc13 EXTRA_DEFINED="-DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13"` 和 `make test DEBUG_BUILD_DIR=build_clang20 EXTRA_DEFINED="-DCMAKE_C_COMPILER=clang-20 -DCMAKE_CXX_COMPILER=clang++-20"`。

Ubuntu 自动依赖安装脚本要求 Ubuntu 24.04+，安装 GCC 13 和 LLVM 20（必要时使用 apt.llvm.org）；其他发行版需要自行准备对应工具链。源码编译器要求不改变预编译包的 glibc 基线或 libstdc++ ABI 选择，客户端仍可使用 C++17。

开发工具链版本不等于客户端或源码构建的最低编译器版本。GCC 10.5.0 / Clang 13.0.0 的既有源码基线保持为兼容性验证目标；Nightly CI 会使用这些编译器编译库与测试代码，发布流程仅重新校验库本身。这里的 C++20 表示本库采用的构建模式，不代表旧编译器完整实现了所有 C++20 特性。

启用 CUDA 时，必须单独选择已安装 CUDA toolkit 支持的 host compiler。CMake 默认将 `CMAKE_CUDA_HOST_COMPILER` 设为 CPU 编译器；如果该组合不受 toolkit 支持，请通过 `EXTRA_DEFINED="-DENABLE_CUDA=ON -DCMAKE_CUDA_HOST_COMPILER=/path/to/toolkit-supported-g++"` 显式指定。CUDA 使用 C++17 并不改变 nvcc 对 host compiler 的支持范围；CPU 检查不能替代实际 CUDA toolkit 的构建验证。

维护中的 CI 容器镜像以 Ubuntu 26.04 为基线，使用 GCC 13 和 LLVM 20。Ubuntu 24.04 是开发与运行兼容性目标。发布包继续保持既有 manylinux/glibc 基线；Ubuntu 24.04 上的运行兼容性应独立于 Ubuntu 26.04 的 CI 构建进行验证。
