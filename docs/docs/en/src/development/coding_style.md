<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# C++ Coding Guide

VSAG follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) with project-specific formatting, naming, and static-analysis rules enforced by two root configuration files:

- [`.clang-format`](https://github.com/antgroup/vsag/blob/main/.clang-format) for code formatting.
- [`.clang-tidy`](https://github.com/antgroup/vsag/blob/main/.clang-tidy) for naming and static analysis.

VSAG requires **clang-format 20** and **clang-tidy 20** exactly. Other versions produce different output and fail CI.

## Code layout

- Put public APIs in `include/vsag/` and implementation code in `src/`.
- Use `.cpp` for C++ source files, never `.cc`.
- Keep code in the `vsag` namespace unless a file explicitly requires otherwise.
- Preserve public API compatibility and update Doxygen comments when modifying `include/vsag/`.
- Prefer `uint64_t` over `size_t` in new code to avoid macOS type-mismatch issues.
- Do not modify `extern/` unless the task explicitly updates a third-party dependency.
- End every committed text file with a trailing newline.

## Formatting rules

| Rule | VSAG style |
| --- | --- |
| Indentation | 4 spaces |
| C++ line length | At most 100 columns (does not apply to Markdown) |
| Access specifiers | Outdented by one level (`public:` at column 0 in top-level classes) |
| Return types | Placed on the line above the function name |
| Short blocks, functions, and `if` statements | Never collapsed onto a single line |
| Pointer and reference alignment | `*` and `&` bind to the type (`const DatasetPtr&`) |
| Includes | Sorted automatically |
| Wrapped parameters and arguments | One per line instead of bin-packed |
| Trailing comments | Aligned across consecutive lines |
| Existing comment text | Not automatically reflowed |

Example formatted by clang-format 20:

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

## Naming rules

`readability-identifier-naming` enforces these styles:

| Entity | Style | Example |
| --- | --- | --- |
| Namespace | `lower_case` | `vsag::storage` |
| Class or struct | `CamelCase` | `HGraphIndex`, `SearchResult` |
| Type template parameter | `CamelCase` | `DataType` |
| Value template parameter | `lower_case` | `max_degree` |
| Free or C-style function | `lower_case` | `normalize_vector` |
| Public method | `CamelCase` | `Build` |
| Private method | `lower_case` | `reset_state` |
| Variable | `lower_case` | `search_result` |
| Private or protected data member | `lower_case_` | `search_result_` |
| Macro, enum constant, or global constant | `UPPER_CASE` | `CHECK_ARGUMENT`, `ROUTING` |

`make lint` also runs `scripts/linters/check-struct-names.py` across all tracked C and C++ files. Every new named struct must use `CamelCase`, except allowlisted opaque handles in `include/vsag/vsag_c_api.h` (`vsag_<name>_t`). For entities without a custom rule, follow Google C++ style and surrounding code.

## Choosing between `class` and `struct`

Use `struct` for passive, transparent data carriers (`Binary`, `SparseVector`, `MultiVector`):

- Callers read and modify public data members independently in any order.
- No invariants, hidden representation, or owned resource lifetimes require protection.
- Constructors, default initializers, and small helpers are fine if the type remains a plain value.

Use `class` when the type enforces behavior or controls state (`BinarySet`, `Dataset`, `Filter`, `Index`):

- Public methods maintain invariants or manage resource lifetimes.
- Implementation details stay `private` or `protected`.
- The type defines a behavioral or polymorphic (`virtual`) interface.

Both use `CamelCase`. Keep the existing keyword on public types to avoid unnecessary ABI or API churn.

## Static analysis

All enabled clang-tidy diagnostics are treated as errors across `bugprone-*`, `clang-analyzer-*`, `clang-diagnostic-*`, `modernize-*`, `openmp-*`, `performance-*`, and `readability-*`.

The following checks are disabled because they conflict with VSAG's low-level code or create excessive noise:

| Disabled check | Reason |
| --- | --- |
| `clang-analyzer-deadcode.DeadStores` | High false-positive noise on stored-but-unread values |
| `clang-diagnostic-deprecated-builtins` | Needed for toolchain and platform compatibility |
| `bugprone-easily-swappable-parameters` | High false-positive rate on numeric signatures |
| `modernize-use-trailing-return-type` | Conflicts with VSAG's return-type break style |
| `modernize-avoid-c-arrays` | C arrays are intentional in SIMD and low-level kernels |
| `readability-identifier-length` | Short names (`d`, `k`, `n`) are clear in numeric context |
| `readability-magic-numbers` | Too noisy in vector-index and SIMD arithmetic |
| `readability-function-cognitive-complexity` | Deferred until legacy violations are refactored |
| `readability-redundant-access-specifiers` | Repeated specifiers can group related methods |

### Suppressing a diagnostic

Fix the underlying issue first. When a construct is a false positive or required for performance or compatibility, name the exact check on the narrowest scope and explain why it is safe:

```cpp
// NOLINTNEXTLINE(performance-no-int-to-ptr): the platform API stores this handle as an integer.
auto* handle = reinterpret_cast<Handle*>(raw_handle);
```

Never use an unqualified `NOLINT` or file-wide suppression when `NOLINTNEXTLINE(<check>)` or a tight `NOLINTBEGIN(<check>)` / `NOLINTEND(<check>)` block works.

## Running the checks

Install version 20 of the LLVM tools:

```bash
# Ubuntu / Debian
sudo apt-get install clang-format-20 clang-tidy-20 clang-tools-20

# macOS
brew install llvm@20
```

Format C++ files and check whitespace:

```bash
make fmt
git diff --check
```

Generate the `build-release/` compilation database and run `clang-tidy` (which lints production `.cpp` files under `src/`, excluding `*_test.cpp`, and runs `scripts/linters/check-struct-names.py`):

```bash
make release
make lint
```

`make fix-lint` applies clang-tidy fixes in place. Run it only on a clean working tree, inspect the full diff, and re-verify:

```bash
make fix-lint
make fmt
make lint
make test
```

## Before submitting a change

- Run `make fmt` (clang-format 20) and `make lint` (clang-tidy 20).
- Confirm new types follow naming rules, including `CamelCase` struct names.
- Keep every `NOLINT` check-specific with an inline rationale.
- Add unit or functional tests and keep C++ line coverage over `src/` and `include/` at or above 90%.
- Run `git diff --check` and review the full diff.
