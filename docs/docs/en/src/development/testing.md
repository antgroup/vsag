<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# Running Tests

VSAG uses [Catch2](https://github.com/catchorg/Catch2) for C++ tests, organized in two layers:

- **Unit tests** live next to the source files under `src/`.
- **Functional tests** live under `tests/` and cover cross-module, end-to-end behavior, such as the `tests/index/` scenario files and `tests/regression/test_memleak.cpp`.

## Run the full suite

`make test` configures a Debug build with tests enabled and runs all unit and functional tests:

```bash
make test
```

Run it before every PR. It does not enable coverage instrumentation.

## Build and run one unit-test module

For a shorter edit-build-test loop, build and run one unit-test module:

```bash
make test-module MODULE=datacell
make test-module MODULE=algorithm CASE='[ut][sample_train_data]'
```

Modules: `simd`, `common`, `algorithm`, `factory`, `attr`, `datacell`, `layout`, `quantization`, `storage`, `io`, `utils`, and `impl`. Each command builds the shared dependencies plus only that module's tests. The CMake target and executable are named `unittests_<module>`:

```bash
cmake -S . -B build -DENABLE_TESTS=ON
cmake --build build --target unittests_datacell
./build/tests/unittests_datacell '[ut][AttributeInvertedInterfaceParameter]'
```

Module targets only speed up local work. Use `make test` for full validation; its aggregate `unittests` executable contains every module.

## Run a single binary

```bash
./build/tests/functests "[hgraph]"
./build/tests/functests "[hgraph][concurrent]"
```

Catch2 filters by name, tag, and wildcard; see `--help`.

## Coverage

Contributions must keep C++ line coverage over `src/` and `include/` at **90%** or higher. To reproduce the coverage CI locally, build with `ENABLE_COVERAGE=ON`, run the non-daily suites with the fixed seed, and collect the trace:

```bash
make cov
VSAG_TEST_SEED=424242 bash scripts/testing/test_parallel_bg.sh
bash scripts/coverage/collect_cpp_coverage.sh
bash scripts/coverage/check_cov.sh
```

The collector writes `coverage/coverage.info` with repository-relative paths and branch data. It measures maintained sources under `src/` and public headers under `include/`. It excludes the generated `version.h` (built from `src/version.h.in`) and the vendored `include/vsag/expected.hpp`. Code compiled only on other platforms is outside the Linux x86 report and needs its own platform job.

### Pre-merge SIMD stage

`PR SIMD Coverage` runs on pull requests to `main` that change SIMD sources, SIMD tests, or their build and coverage infrastructure. Release branches do not run it.

- It builds the PR base and the merge candidate in sequence on one Linux x86 runner, with four build jobs, OpenBLAS, `[simd]~[!benchmark]`, seed `424242`, and lexical order.
- Each test run has a 15-minute limit; the job has a 90-minute limit.
- It reports **only maintained `src/simd/` line coverage**. Added executable lines must reach 80%, and scoped coverage must not drop below the fresh base measurement.
- Missing traces, SHA or profile mismatches, unmeasured changed files, or vanished source records fail the job. No added executable lines means N/A, not 100%.
- Changes to dependency definitions report the comparison as unavailable.
- It uses read-only permissions, no secrets, and no build caches. Partial traces are never uploaded to Codecov.

This is a limited first stage, not full-project regression protection. Some tests use `random_device`, so the seed does not control every input.

To compare collected traces, put `base.info`, `head.info`, `base.json`, and `head.json` in a report directory. Each JSON file holds `sha` and `profile`, which must equal the `PROFILE` constant in `scripts/coverage/compare_simd_coverage.py`:

```bash
python3 scripts/coverage/compare_simd_coverage.py --root . \
  --base "$BASE_SHA" --head "$MERGE_SHA" --reports simd-coverage
```

## Memory & Concurrency

- `tests/regression/test_memleak.cpp` runs under AddressSanitizer / LeakSanitizer to check construction and destruction paths.
- `tests/test_index/test_index_concurrent.cpp` checks concurrent add and search for indexes that advertise the matching feature flags.
- Use `make test_asan` or `make test_tsan` when you suspect a memory or threading bug.

## Python tests

Test the built wheel, not the source tree:

```bash
make pyvsag
python -m venv .venv-test && . .venv-test/bin/activate
pip install wheelhouse/pyvsag-*.whl pytest
cd tests/python && pytest -q
```

`make pyvsag` runs only part of `tests/python`. A clean virtual environment, as above, runs the full suite without depending on your current environment. To test an in-tree build, see [pyvsag](../guide/pyvsag.md#build-from-source). `test_openmp_coexistence.py` needs `torch` and `scikit-learn` and is skipped without them.

## Report testcase budgets and time

`scripts/testing/test_budget_report.py` reads saved test listings, results, and cost records. It never runs tests:

```bash
build/tests/functests '~[daily]' --list-tests --reporter xml > functests-list.xml
build/tests/unittests '~[daily]' --list-tests --reporter xml > unittests-list.xml
python3 scripts/testing/test_budget_report.py \
  --list-tests tests/functests=functests-list.xml \
  --list-tests tests/unittests=unittests-list.xml \
  --source-root "$PWD" --output budget-report.md
```

To add time and cost from one saved Catch2 execution XML, pass it to both `--xml` (time) and `--cost` (`[test-budget]` lines in `StdOut`):

```bash
python3 scripts/testing/test_budget_report.py \
  --list-tests tests/functests=functests-list.xml \
  --xml tests/functests=report.xml --cost tests/functests=report.xml \
  --source-root "$PWD" --output budget-report.md
```

Team CI artifacts can supply the inventory and results instead:

```bash
python3 scripts/testing/test_budget_report.py \
  --inventory team-plan-RUN-ATTEMPT.zip \
  --result team-results-0-RUN-ATTEMPT.zip \
  --result team-results-1-RUN-ATTEMPT.zip \
  --result team-results-2-RUN-ATTEMPT.zip \
  --result team-results-3-RUN-ATTEMPT.zip \
  --output budget-report.md
```

Report rules:

- `--list-tests` takes Catch2 listing XML, not execution XML. All listed cases count, including template expansions.
- Other options: `--binary tests/functests` (functional subset), `--group-by family` (index families), and `--format json` (per-case assignments).
- A case compiled into two binaries counts twice. Categories are name, tag, and source heuristics, not assertion coverage.
- Cost records use schema 1 with `model_version`, `unit`, `policy`, `case`, `cap_points`, and `total_points`. Malformed records fail.
- Missing data stays **unknown**, never zero. Case-second sums are **neither elapsed CI time nor CPU time**.
- Source paths match by exact identity, never by basename. Use `--source-root` only to map absolute paths.

Run the report's fixture tests with `python3 tests/scripts/test_test_budget_report.py`.

## Budget policy

`tests/fixtures/core/test_budget.h` models logical work from N, D, Q and declared counts for data preparation, training, building, searching, reference-oracle work, serialization, and mutations.

- A testcase plans its whole configuration matrix under one cap. If no legal candidate fits, planning fails.
- Catch generator re-entry shares the same plan instead of getting a fresh cap.
- `CurrentPolicy` takes its seed from `--rng-seed`, so resource selection is reproducible.
- Instrumented families: randomized resources in HGraph, IVF, BruteForce, Warp, and Dataset tests.
- PR HGraph Tune keeps four transitions with Q=20 and N≤400; PiPNN uses one with Q=10 and N=256. Daily keeps all ten with Q=100.

Logical points are not seconds. The budget does not replace assertions or timeouts, and it never silently skips a testcase or turns an incomplete run into a pass.
