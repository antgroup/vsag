<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# C++ 编码指南

VSAG 以 [Google C++ 风格指南](https://google.github.io/styleguide/cppguide.html)为基础，并通过仓库根目录的两份配置文件执行格式、命名和静态检查规则：

- [`.clang-format`](https://github.com/antgroup/vsag/blob/main/.clang-format)：定义代码自动格式化规则。
- [`.clang-tidy`](https://github.com/antgroup/vsag/blob/main/.clang-tidy)：定义命名与静态分析检查项。

VSAG 固定要求 **clang-format 20** 和 **clang-tidy 20**，其他版本的输出存在差异，无法通过 CI。

## 代码组织

- 公开 API 放在 `include/vsag/`，内部实现放在 `src/`。
- C++ 源文件统一使用 `.cpp` 后缀，不使用 `.cc`。
- 除有特殊要求的文件外，代码均放在 `vsag` 命名空间内。
- 修改 `include/vsag/` 时保持公开 API 兼容，并同步更新 Doxygen 注释。
- 新代码优先使用 `uint64_t` 而非 `size_t`，避免 macOS 平台上的类型不匹配。
- 除非任务本身更新第三方依赖，否则不要修改 `extern/`。
- 所有提交的文本文件必须以单个换行符结尾。

## 格式化规则

| 规则 | VSAG 风格 |
| --- | --- |
| 缩进 | 4 个空格 |
| C++ 行宽 | 最多 100 列（Markdown 等非 C++ 文本不限行宽） |
| 访问控制符 | 相对成员代码减少一级缩进 |
| 返回类型 | 独占一行，位于函数名上方 |
| 简短代码块、函数和 `if` 语句 | 不折叠为单行 |
| 指针与引用符号 | `*`、`&` 紧贴类型（如 `const DatasetPtr&`） |
| 头文件引用 | 自动排序 |
| 换行后的形参与实参 | 每行一个，不使用 bin-pack |
| 行尾注释 | 连续成组时自动对齐 |
| 已有注释正文 | 不自动重新折行 |

clang-format 20 格式化示例：

```cpp
class Example {
public:
    Result<DatasetPtr>
    Build(const DatasetPtr& base, const std::string& parameters);

private:
    void
    reset_state();

    DatasetPtr dataset_;
};
```

## 命名规则

`.clang-tidy` 中的 `readability-identifier-naming` 强制检查以下命名：

| 实体 | 风格 | 示例 |
| --- | --- | --- |
| 命名空间 | `lower_case` | `vsag::storage` |
| 类与结构体 | `CamelCase` | `HGraphIndex`、`SearchResult` |
| 类型模板参数 | `CamelCase` | `DataType` |
| 值模板参数 | `lower_case` | `max_degree` |
| 自由函数或 C 风格函数 | `lower_case` | `normalize_vector` |
| 公有成员函数 | `CamelCase` | `Build` |
| 私有成员函数 | `lower_case` | `reset_state` |
| 变量 | `lower_case` | `search_result` |
| 私有或受保护数据成员 | `lower_case_` | `search_result_` |
| 宏、枚举值与全局常量 | `UPPER_CASE` | `CHECK_ARGUMENT`、`ROUTING` |

`make lint` 还会运行 `scripts/linters/check-struct-names.py` 扫描全仓受 Git 跟踪的 C/C++ 文件。除 `include/vsag/vsag_c_api.h` 中白名单豁免的公开 C ABI 不透明句柄（`vsag_<name>_t`）外，新建具名结构体必须使用 `CamelCase`。未单独规定的实体遵循 Google C++ 风格及所在模块既有约定。

## 选择 `class` 还是 `struct`

被动、透明的值语义数据载体使用 `struct`（如 `Binary`、`SparseVector`、`MultiVector`）：

- 数据成员公开，调用方可按任意顺序独立读写各个字段。
- 无需维护内部不变量、隐藏表示形式或管理资源生命周期。
- 包含默认初始化器、构造函数或简单辅助函数时，只要仍是透明数据值，仍用 `struct`。

表达行为或需受控状态的类型使用 `class`（如 `BinarySet`、`Dataset`、`Filter`、`Index`）：

- 通过公有方法维护对象不变量或管理资源生命周期。
- 实现细节封装在 `private` 或 `protected` 成员中。
- 定义接口或多态基类（含 `virtual` 方法）。

两者均使用 `CamelCase`。对已有公开类型保持原有关键字，不要仅作风格替换。

## 静态检查

所有已启用的 clang-tidy 诊断均按错误处理，覆盖 `bugprone-*`、`clang-analyzer-*`、`clang-diagnostic-*`、`modernize-*`、`openmp-*`、`performance-*` 和 `readability-*`。

以下检查因与底层高性能代码冲突或噪声过高而显式关闭：

| 禁用的检查 | 原因 |
| --- | --- |
| `clang-analyzer-deadcode.DeadStores` | “写入但未读取”误报噪声过多 |
| `clang-diagnostic-deprecated-builtins` | 工具链与跨平台兼容仍需部分旧 builtin |
| `bugprone-easily-swappable-parameters` | 数值函数签名上误报过多 |
| `modernize-use-trailing-return-type` | 与返回类型独立成行的项目风格冲突 |
| `modernize-avoid-c-arrays` | SIMD 与底层算子有意使用定长 C 数组 |
| `readability-identifier-length` | 数值上下文中允许清晰的短变量名（`d`、`k`、`n`） |
| `readability-magic-numbers` | 向量索引与 SIMD 算术常量噪声过高 |
| `readability-function-cognitive-complexity` | 待存量复杂函数重构后再启用 |
| `readability-redundant-access-specifiers` | 允许用重复访问控制符分组方法 |

### 抑制诊断

优先修复问题本身。确属误报，或出于性能与兼容性必须保留的写法，应在最小作用域上写明具体检查项及安全理由：

```cpp
// NOLINTNEXTLINE(performance-no-int-to-ptr): platform API 将该句柄存储为整数。
auto* handle = reinterpret_cast<Handle*>(raw_handle);
```

使用精确的 `NOLINTNEXTLINE(<check>)` 或紧凑的 `NOLINTBEGIN(<check>)` / `NOLINTEND(<check>)`，避免无参数 `NOLINT` 或整文件屏蔽。

## 运行检查

安装 LLVM 20 工具：

```bash
# Ubuntu / Debian
sudo apt-get install clang-format-20 clang-tidy-20 clang-tools-20

# macOS
brew install llvm@20
```

格式化代码并检查空白字符：

```bash
make fmt
git diff --check
```

先构建 `build-release/` 生成编译数据库，再运行 `make lint`（检查 `src/` 下排除 `*_test.cpp` 的生产源码，并运行 `scripts/linters/check-struct-names.py`）：

```bash
make release
make lint
```

`make fix-lint` 会就地改写源码。仅在干净工作区上执行，完成后检查完整 diff 并重新验证：

```bash
make fix-lint
make fmt
make lint
make test
```

## 提交修改前

- 运行 `make fmt`（clang-format 20）和 `make lint`（clang-tidy 20）。
- 确认所有新增命名符合规范，尤其是具名结构体使用 `CamelCase`。
- 确认每处 `NOLINT` 均指定了具体检查项并附有说明。
- 为新功能补充测试、为 bug 修复补充回归测试，保持 `src/` 与 `include/` 的 C++ 行覆盖率不低于 90%。
- 运行 `git diff --check` 并审阅完整 diff。
