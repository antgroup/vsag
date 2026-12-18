# pyvsag

`pyvsag` is the official Python binding for VSAG. It is a pure-Python layer that calls the
[C API](c_api.md) (`libvsag_c`) through [cffi](https://cffi.readthedocs.io/), so one
`py3-none` platform wheel per architecture serves every CPython 3.10+ release. Data crosses
the boundary only as pointer, shape and dtype, hence it does not depend on the NumPy ABI. Sources
live under [`python/`](https://github.com/antgroup/vsag/tree/main/python).

## Installation

```bash
pip install pyvsag
```

Requirements:

- **Platform:** Linux `x86_64` or `aarch64` with glibc 2.28 or later (`manylinux_2_28`; for example
  Ubuntu 20.04+, Debian 10+, RHEL/Alma/Rocky 8+). macOS, Windows and musl-based distributions such as
  Alpine have no wheels on the production PyPI index. macOS arm64 wheels are available through
  the TestPyPI workflow below, or can be built locally.
- **Python:** CPython 3.10 or later. 3.10 to 3.14 are supported; later releases need no new wheel, because the wheel does not depend on the Python ABI.
- **Dependencies:** `numpy` and `cffi`, installed automatically. The wheel bundles its OpenMP runtime
  and has no libaio, libcurl or OpenBLAS dependency.

### Nightly builds (TestPyPI)

Wheels built from `main` are published to TestPyPI by the `pyvsag TestPyPI` workflow (nightly and
manual runs; uploads can be paused). They carry a `.devN` version, so `--pre` is required, and the
dependencies still come from the real PyPI. The workflow includes Linux x86_64/aarch64 and
macOS Apple Silicon arm64 (`macosx_15_0_arm64`):

```bash
pip install numpy cffi
pip install --pre --no-deps --index-url https://test.pypi.org/simple/ pyvsag
```

The macOS job runs `make pyvsag` and the Mach-O audit, then tests the same SHA-256-verified
wheel in clean environments: CPython 3.10–3.14 with NumPy 2.x, plus NumPy 1.26.4 on
CPython 3.10–3.12. Two Python 3.12 lanes require `torch==2.15.0` and `scikit-learn==1.9.1` and all six OpenMP
import orders, with NumPy 1.26.4 and 2.x and `KMP_DUPLICATE_LIB_OK=FALSE`; missing dependencies
or skipped OpenMP tests fail the job. The minimum supported macOS is 15, matching the CI runner. This raises the previous macOS 14
minimum: macOS 14 is no longer supported, including by the default local source build.

Linux and macOS upload independently; only macOS upload waits for the macOS matrix. After upload, a new macOS job downloads the exact
version from TestPyPI alone (without dependencies or pip cache), verifies the filename and
SHA-256 against the build manifest, audits it and runs the ordinary suite in a clean environment.
The download retries for up to ten minutes to allow index propagation. A same-name macOS file already on
TestPyPI is rejected before upload: rerun only verification in the original upload run, or use a new version.
Dependencies are installed separately from PyPI. Manual runs with `publish` unchecked can validate any branch and retain
build/test artifacts without uploading or running the published-wheel check. Source SHA, wheel
hash, dependency versions and test reports are retained with the workflow artifacts.
The production PyPI release workflow remains Linux-only.

### Build from source

```bash
make pyvsag
pip install wheelhouse/pyvsag-*.whl
```

`make pyvsag` runs `scripts/python/local_build_wheel.sh` from the repository root and writes the
wheel to `wheelhouse/`. On Linux, with Docker it builds inside the `manylinux_2_28` image and runs
all of `tests/python` there. Without Docker it builds a native `linux_<arch>` wheel using
`python -m build`, installs it into the active virtual environment and runs `tests/python`.
Outside an active virtual environment the script creates `.venv/` in the repository.

On macOS Apple Silicon, install Xcode Command Line Tools and Homebrew, then run:

```bash
bash scripts/deps/install_deps_macos.sh
# Activate a Python 3.10+ virtual environment, or put python3 3.10+ on PATH.
make pyvsag
```

macOS always builds natively, even when Docker is running. The build requires CMake 3.20+ and
Perl on `PATH` (`perl -v`; install with `brew install perl` if missing), and
statically links OpenBLAS and LLVM OpenMP 20.1.8, with only the VSAG C API exported to isolate
OpenMP from other packages. The pinned OpenMP source is downloaded and built automatically;
its Apache-2.0-with-LLVM-exception license and attribution are included in macOS wheels only.
The source build needs access to GitHub release downloads, or mirrors configured through
`VSAG_THIRDPARTY_OPENMP_20_1_8` and `VSAG_THIRDPARTY_LLVM_CMAKE_20_1_8` (URLs for the unchanged
`openmp-20.1.8.src.tar.xz` and `cmake-20.1.8.src.tar.xz` archives; SHA256 checks remain enforced).
The OpenMP sub-build uses the same `CMAKE_BUILD_PARALLEL_LEVEL` limit as VSAG.
`delocate` is installed automatically, repairs dynamic dependencies and checks the native architecture.
A Mach-O audit then requires exactly `libvsag_c.dylib`, only system dependencies, C API exports,
license metadata, and a deployment target no newer than the wheel tag, before installation and tests.

The default `MACOSX_DEPLOYMENT_TARGET` is `15.0`, applied to VSAG and its source-built dependencies.
No environment variables are needed for the default build. Set `MACOSX_DEPLOYMENT_TARGET` to
choose another deployment target, or `CMAKE_BUILD_PARALLEL_LEVEL` to limit build concurrency.
The `macosx_15_0_arm64` tag declares macOS 15 as the minimum; CI runs on that OS version. TestPyPI includes macOS arm64; production PyPI releases
remain Linux-only. Install `torch` and `scikit-learn` in the test environment to include the optional OpenMP
coexistence tests.

The macOS wheel build enables `VSAG_OPENMP_STATIC`; ordinary C++ builds keep dynamic OpenMP.
For C++ builds, install `libomp` with Homebrew or pass `-DLIBOMP_PREFIX=/path/to/libomp` to CMake.
For a wheel, an optional `LIBOMP_PREFIX` environment variable selects a custom installation containing
`$LIBOMP_PREFIX/include/omp.h` and `$LIBOMP_PREFIX/lib/libomp.a`; the archive must target the requested macOS version or older.
Newer Homebrew bottles are rejected instead of being silently relabeled. Unset `LIBOMP_PREFIX` to
return to the compatible source build.

To develop against an in-tree build without packaging a wheel:

```bash
make debug VSAG_ENABLE_PYBINDS=ON              # builds build/src/libvsag_c.so
bash scripts/python/prepare_python_build.sh    # generates python/pyvsag/_version.py
export PYVSAG_LIBRARY="$PWD/build/src/libvsag_c.so"
export PYTHONPATH="$PWD/python"
```

On macOS, use `build/src/libvsag_c.dylib` instead of `.so`.

`PYVSAG_LIBRARY` selects the `libvsag_c` to load; without it, `pyvsag` loads the copy packaged next
to the Python files.

## Quick Start

`pyvsag.Index(name, parameters)` accepts the index name and a JSON-encoded parameter string,
matching the C++ `vsag::Factory::CreateIndex` signature. A `dict` (or any `Mapping`) is also
accepted and serialized to JSON, which is convenient when the parameters are built in code:

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 10_000

data = np.random.random((num_elements, dim)).astype(np.float32)
ids = np.arange(num_elements, dtype=np.int64)

index_params = json.dumps({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "index_param": {
        "base_quantization_type": "fp32",
        "max_degree": 32,
        "ef_construction": 300,
    },
})

index = pyvsag.Index("hgraph", index_params)
index.build(vectors=data, ids=ids, num_elements=num_elements, dim=dim)

query = np.random.random(dim).astype(np.float32)
search_params = json.dumps({"hgraph": {"ef_search": 100}})
result_ids, result_dists = index.knn_search(
    vector=query, k=10, parameters=search_params,
)
for rid, rdist in zip(result_ids, result_dists):
    print(f"{rid}: {rdist}")
```

For the available index types and parameters, see [5-Minute Quickstart](quickstart.md) and
[Index Parameters](../resources/index_parameters.md). Complete programs live in
[`examples/python/`](https://github.com/antgroup/vsag/tree/main/examples/python); start with
`103_index_hgraph.py`.

## Data Types and Input Rules

| Index `dtype` | Vectors passed to `build`, `add` and the search methods |
| --- | --- |
| `float32` | `numpy.float32` |
| `float16` | `numpy.float16` |
| `bfloat16` | `numpy.uint16` array holding the raw bfloat16 bit patterns |
| `sparse` | CSR arrays: `index_pointers` (`uint32`), `indices` (`uint32`), `values` (`float32`) |

`pyvsag` never converts or copies dense vectors, which keeps the call zero-copy; input that does not
match is rejected with `ValueError`:

- dense arrays must have exactly the dtype above, in native byte order, and be C-contiguous (a 2D
  matrix must be row-major, and its row length must equal `dim`);
- ID arrays and sparse `index_pointers` / `indices` must be integer arrays whose values fit the
  target type (`int64` and `uint32`); floating-point IDs and out-of-range values are rejected instead
  of being truncated;
- `ids` for `build` and `add` must be one-dimensional with one entry per vector.

## Searching

| Method | Returns |
| --- | --- |
| `knn_search(vector, k, parameters)` | `(ids, distances)`: arrays of shape `(actual_count,)` (`int64`, `float32`), without padding. |
| `knn_search(index_pointers, indices, values, k, parameters)` | Rectangular arrays of shape `(num_queries, k)`, padded with ID `-1` and distance `+inf`. |
| `range_search(point, threshold, parameters)` | `(ids, distances)` of all results within `threshold`; empty arrays if none. |
| `knn_search_with_statistics(...)` / `range_search_with_statistics(...)` | The arrays above plus the search statistics as a JSON string (a list of strings for sparse batches). See [Search Statistics](search_statistics.md). |

Arguments can be passed by position or by keyword (`vector=`, `k=`, `parameters=`, `point=`,
`threshold=`).

## Sparse Vectors

Sparse vectors use the CSR layout: row `i` owns
`indices[index_pointers[i]:index_pointers[i + 1]]` and the matching `values`; `index_pointers` starts
at `0` and is non-decreasing.

```python
index = pyvsag.Index("sindi", json.dumps({
    "dtype": "sparse",
    "dim": 128,
    "metric_type": "ip",
    "index_param": {"use_reorder": True, "doc_prune_ratio": 0.0, "window_size": 50000},
}))
index.build(index_pointers=ptrs, indices=cols, values=vals, ids=ids)
index.add(ptrs, cols, vals, new_ids)
result_ids, result_dists = index.knn_search(
    q_ptrs, q_cols, q_vals, 10, json.dumps({"sindi": {"n_candidate": 100}}),
)
```

`pyvsag.sparse` additionally decodes the sparse HDF5 benchmark layout; see
[Dataset Format](../resources/dataset_format.md).

## Sparse Term-Weight Helpers

`pyvsag.sparse` includes helpers that turn human-readable `{term: weight}`
mappings into the CSR arrays accepted by sparse indexes such as SINDI. They
are pure Python and only require NumPy, which `pyvsag` already uses.

| Helper | Result | Notes |
| --- | --- | --- |
| `build_term_vocabulary(documents)` | `dict[str, int]` | Sorts the unique terms lexicographically and assigns IDs from `0`, so the vocabulary is deterministic regardless of dict insertion order or document order. IDs fit in `uint32` at the helper layer; SINDI separately requires `term_id_limit` in `(0, 50_000_000]`, so vocabularies with more than 50,000,000 terms cannot be indexed directly. Empty mappings are rejected with `ValueError` (SINDI cannot store empty rows). |
| `TermVocabulary(vocabulary)` | reusable mapping | Wraps a vocabulary produced by `build_term_vocabulary` and validates its IDs once. Pass it instead of the raw dict when the same vocabulary converts many queries, so query-time conversion scans the query terms rather than the whole vocabulary. |
| `term_weights_to_csr(documents, vocabulary)` | `(index_pointers, indices, values)` | Returns `uint32` / `uint32` / `float32` arrays for `index.build(...)` and `index.knn_search(...)`. Rows are ordered by term ID. **Empty mappings are rejected** (raise `ValueError`) because SINDI::add silently drops empty documents and SINDI::KnnSearch rejects empty queries. **Vocabulary IDs must be unique** — duplicate IDs raise `ValueError`. |

Both helpers accept any iterable of mappings, so the same vocabulary can be
reused for documents and queries. When the same corpus must be converted more
than once—for example, first by `build_term_vocabulary` and then by
`term_weights_to_csr`—pass a sequence that supports repeated iteration, not a
one-shot iterator. Building the vocabulary consumes a one-shot iterator, so
passing that exhausted iterator to the CSR conversion silently produces no rows.
A term that is absent from the vocabulary raises `KeyError`; non-string terms,
non-integer IDs, IDs outside the `uint32` range, and non-finite weights are
rejected instead of being silently truncated. Weights that do not fit in
`float32` are also rejected.

```python
import json
import numpy as np
import pyvsag

from pyvsag.sparse import TermVocabulary, build_term_vocabulary, term_weights_to_csr

documents = [
    {"vector": 1.0, "search": 0.8, "guide": 0.6},
    {"sparse": 1.0, "retrieval": 0.9, "sindi": 0.8},
    {"vector": 1.0, "database": 0.7, "index": 0.9},
]
ids = np.arange(len(documents), dtype=np.int64)

vocabulary = build_term_vocabulary(documents)
index_pointers, indices, values = term_weights_to_csr(documents, vocabulary)

index_params = json.dumps({
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {"term_id_limit": len(vocabulary), "window_size": 10000},
})
index = pyvsag.Index("sindi", index_params)
index.build(
    index_pointers=index_pointers,
    indices=indices,
    values=values,
    ids=ids,
)

# Validate the reuse vocabulary once; every query conversion then costs
# only the query's terms, not the whole vocabulary.
query_vocabulary = TermVocabulary(vocabulary)

query = {"vector": 1.0, "search": 0.8}
query_pointers, query_indices, query_values = term_weights_to_csr(
    [query], query_vocabulary
)
result_ids, result_distances = index.knn_search(
    query_pointers,
    query_indices,
    query_values,
    2,
    json.dumps({"sindi": {"n_candidate": 3}}),
)
```

For sparse SINDI indexes, `dim` is optional and defaults to `4096`. If supplied,
it must be a positive integer; it is not a limit on the number of non-zero terms
per vector or the vocabulary size. `term_id_limit` must cover the largest term
ID plus one and be in `(0, 50_000_000]`. A complete runnable version is in
[`examples/python/109_index_sindi.py`](https://github.com/antgroup/vsag/blob/main/examples/python/109_index_sindi.py).

## Saving & Loading

```python
index.save("index.bin")

new_index = pyvsag.Index("hgraph", index_params)
new_index.load("index.bin")
```

`save` and `load` raise `OSError` for file open/final stream I/O failures, and `VsagError` for native serialization/deserialization failures. A failed save is not transactional: it may leave a partial file. These methods use the native stream format; they do not add a new Python-only persistence format.

## Diagnosis

`pyvsag` exposes the diagnosis layer of the library: static analysis of a built index, query-driven
analysis of its search quality, and inspection of a serialized index file. None of them rebuilds
the index or changes its configuration. Diagnosis (`get_stats`, `analyze`, `Index.from_file`, the
diagnosis features of `supports` and the command line) supports HGraph indexes only;
`pyvsag.analyze.inspect_file` reads the metadata of any serialized index file.

| API | Returns | Purpose |
| --- | --- | --- |
| `index.get_stats()` | `dict` | Static structure and health metrics of the HGraph index. Other indexes raise `ValueError`. |
| `index.analyze(queries, k, parameters=None, *, groundtruth=None, base=None, save_groundtruth=None, filter=None, missed_recall=None)` | `dict` | Searches `queries`, keeps `k` neighbors per query and reports recall and latency. `missed_recall` adds per-query attribution of the missed reference neighbors. HGraph only; other indexes raise `ValueError`. |
| `index.supports(feature)` | `bool` | Whether the index supports a named feature such as `"get_stats"`, `"analyze_index_by_search"`, `"knn_search"` or `"serialize_file"`. An unknown name raises `ValueError`. The diagnosis features `"get_stats"` and `"analyze_index_by_search"` return `False` for non-HGraph indexes. |
| `Index.from_file(path, build_parameter=None)` | `Index` | Reopens a saved HGraph index file; the name, dtype and dimension come from the file. Loading another index type raises `RuntimeError` with a message naming the type. |
| `pyvsag.analyze.inspect_file(path)` | `dict` | Reads the file metadata (`index_name`, `dim`, `data_type`, `metric_type`, `build_params`, ...) without rebuilding the index. |

The same diagnosis pipeline is available from the command line. The wheel installs the `pyvsag`
command; `pyvsag analyze` loads a saved HGraph index file, optionally analyzes queries, and prints
the report as JSON, text, Markdown or HTML (on a terminal the default format is text, otherwise
JSON, or inferred from `-o`):

```bash
pyvsag analyze hgraph.index -q query.bin -b base.bin --ef 300
```

The legacy `pyvsag-analyze-index` command (also `python -m pyvsag.analyze`) keeps the original
defaults. See [Command line (pip)](../resources/analyze_index.md#command-line-pip) and
[Index Analysis](../resources/analyze_index.md).

Diagnosis reports are written in English by default and can be rendered in Chinese: pass
`lang="zh"` to `pyvsag.analyze.build_report` (the default is `lang="en"`), or `--lang zh` to the
command line, with `VSAG_REPORT_LANG=zh` as the fallback when the flag is omitted. The renderer
labels and the finding titles, details and recommendations are translated; finding codes, metric
names, statistics keys, missed-recall cause names, parameter names and severity tokens stay in
English in every language. The language is fixed when the report is built:
`pyvsag.analyze.render_report(report, fmt, lang=...)` raises `ValueError` when `lang` differs
from `report.lang` — rebuild the report with `build_report(..., lang=...)` instead.

Every statistics and analysis document carries an `_analysis` object:

```json
{
  "_analysis": {
    "schema_version": 1,
    "index_type": "hgraph",
    "analysis_type": "stats",
    "status": "complete",
    "consistency": "weak_snapshot",
    "reference": "none"
  }
}
```

`analysis_type` is `"stats"` for `get_stats` and `"search"` for `analyze`. `status` is `complete`
when every applicable metric was computed, `partial` when some are listed under
`_analysis.skipped`, and `not_applicable` when the request is valid but nothing can be computed
(for example, search analysis of an empty index).

### Static analysis

`get_stats()` reports what the HGraph index knows about itself without running a search. Other
index types raise `ValueError`.

```python
stats = index.get_stats()
print(stats["total_count"], stats["average_degree"])
```

### Query analysis

`analyze` runs searches against the HGraph index and reports how close they are to the reference
neighbors. Other index types raise `ValueError`. `queries` is a two-dimensional matrix of dense
queries; `k` is the number of neighbors kept per query and `parameters` takes the search
parameters.

Recall needs a reference, supplied with one of the keyword arguments below. Each accepts either an
in-memory array, which is written to a temporary file for the duration of the call, or a path:

- `groundtruth`: an `(num_queries, >= k)` integer matrix of ids (or an `(ids, distances)` pair), or
  a path to a `.dev.gt` file. An ids-only matrix is stored with zero distances, so `recall_query`
  is meaningful but `avg_distance_query` is not; pass the `(ids, distances)` pair when the
  distances matter. For HGraph, whose analyzer reads the file, its header and size
  are checked like an array before the analysis starts: a missing or truncated file, a row count
  other than the number of queries, or fewer than `k` columns raises `ValueError`.
- `base`: the original base data as a `float32` matrix, or a path to such a file. The analyzer
  computes exact ground truth from it.
- `save_groundtruth`: a path that receives the ground truth the analyzer generated. The analyzer writes into a private (mode 0700) directory next to the path, and the path is replaced only by a complete ground truth file; otherwise an existing file is left unchanged and the report gives the reason under `_analysis.skipped.save_groundtruth_path`. An existing path that is not a regular file (a device node or FIFO, for example) raises `ValueError`. If the path is a symbolic link, the link itself is replaced and its target is never written. The directory of the path is opened when `analyze` starts, so renaming or replacing it with a link during the call cannot redirect the write.

`_analysis.reference` states how the recall reference was obtained: `exact` for supplied ground
truth or original base vectors, `approximate` when it is derived from quantized codes, and `none`
when no recall was computed. Options an index cannot consume are reported under
`_analysis.skipped`. See [Index Analysis](../resources/analyze_index.md) for the file layouts and
the per-index metrics.

```python
report = index.analyze(
    queries, 10, {"hgraph": {"ef_search": 100}}, base=base_vectors,
)
print(report["_analysis"]["reference"], report["recall_query"])
```

`missed_recall` explains *why* the reference neighbors were missed, not just how many. Attribution
is implemented for `HGraph` only, and its result is stored under the `missed_recall` root key of
the dictionary; other indexes list `missed_recall` under `_analysis.skipped` instead.

- `missed_recall=True` enables attribution with the defaults (up to `100` attributed queries and
  `20` sample details); the default `None` (or `False`) leaves it off.
- A mapping enables it with caps, for example `{"max_queries": 50, "max_details": 10}`. Only the
  `enable`, `max_queries` and `max_details` keys are accepted; an unknown key or an out-of-range
  count raises `ValueError`, and a value of the wrong type raises `TypeError`.
- Combining `missed_recall` with `parameters` that already contain `analyze.missed_recall` raises
  `ValueError`.

```python
report = index.analyze(
    queries, 10, {"hgraph": {"ef_search": 100}},
    groundtruth=ground_truth,
    missed_recall={"max_queries": 50, "max_details": 10},
)
print(report["missed_recall"]["summary"])
```

Filters are not supported yet; pass `filter=None`. Invalid arguments (for example `k < 1`, a wrong
dtype or dimension, or an `analyze` key set both in `parameters` and as a keyword argument) raise
`ValueError`, and failures reported by the library raise `RuntimeError`.

### Reopening an index file

`Index.from_file` loads a saved HGraph index without repeating its build parameters. Loading a
file of another index type raises `RuntimeError` with a message naming the type found in the file:

```python
info = pyvsag.analyze.inspect_file("index.bin")
print(info["index_name"], info["dim"], info["metric_type"])

loaded = pyvsag.Index.from_file("index.bin")
assert loaded.get_num_elements() == index.get_num_elements()
```

`build_parameter` (a JSON `str`, `dict` or `Mapping`) overrides the parameters recorded in the
file; it is only needed for files that do not record enough metadata to reopen themselves. For
those files the index name, data type and dimension come from it, so include a `type` entry (or
`index_param.type`) so the loaded index is recognized as HGraph and diagnosis operations accept
it.
File-backed storage named in it (`buffer_io`, `mmap_io`, `async_io` or `uring_io` with a file
path) is ignored and the loaded copy is kept in memory, so reopening a snapshot never writes to
the producer's backing files.

## Index Operations

| Method | Result | Notes |
| --- | --- | --- |
| `build(...)` | `list[int]` of failed IDs | Dense `build(vectors, ids, num_elements, dim)` or sparse `build(index_pointers, indices, values, ids)`. |
| `add(...)` | `list[int]` of failed IDs | The same two forms as `build`. |
| `remove(ids)` | `int` | Removes a one-dimensional integer ID array and returns the number actually removed. A successful removal of no IDs returns `0`; errors raise. |
| `get_num_elements()` | `int` | Current number of elements. |
| `get_memory_usage()` | `int` | Index memory usage in bytes. |
| `check_id_exist(id)` | `bool` | Whether an ID currently exists. |
| `get_min_max_id()` | `(min_id, max_id)` | Native min/max IDs; errors raise rather than becoming a sentinel. |
| `calc_distances_by_id(query, ids)` (legacy alias `cal_distance_by_id`) | `numpy.ndarray` | One float32 distance per ID. Missing or removed IDs produce `NaN`; test with `numpy.isnan`. |

```python
# Add two dense vectors.
new_vectors = np.random.random((2, dim)).astype(np.float32)
new_ids = np.array([10_001, 10_002], dtype=np.int64)
index.add(new_vectors, new_ids, len(new_ids), dim)

assert index.check_id_exist(10_001)
print(index.get_num_elements(), index.get_memory_usage())
print(index.get_min_max_id())

# Distances from one query to a candidate list.
candidate_ids = np.array([10_001, 10_002], dtype=np.int64)
distances = index.calc_distances_by_id(query, candidate_ids)

# Remove IDs; the return value is the number actually removed.
removed = index.remove(candidate_ids)
```

`add` accepts a flat contiguous array or a row-major two-dimensional matrix. Operation support
remains index-dependent.

`calc_distances_by_id` takes one 1D float32 query whose length equals the index dimension and a 1D
ID array. Queries of the wrong length and empty queries are rejected with `RuntimeError`, not
treated as missing IDs. Other NumPy inputs are converted to contiguous float32 / int64 arrays, so
views with positive or negative strides keep their logical order. It does not support sparse,
multi-vector or multi-query input.

## Error Handling

| Failure | What happens |
| --- | --- |
| Native operation failure, including ordinary and statistics searches | `pyvsag.VsagError`, a `RuntimeError` subclass, with integer `.code`, public `.operation` and native message |
| File open or final stream I/O failure in `save` / `load` | `OSError` |
| Wrong dtype, shape, layout, byte order or representable range | `ValueError`; invalid call arguments raise `TypeError` |

`.code` uses the positive native C++ error value (the negative C ABI code is converted at the Python boundary). Ordinary searches no longer silently substitute empty or padded results for errors. Successful dense KNN returns only actual hits; sparse batches keep their rectangular shape and use `(-1, +inf)` padding. Build/add return failed IDs even when some vectors were inserted successfully; an empty list means none failed. Existing code that ignores their return values still works.

```python
try:
    result_ids, distances = index.knn_search(query, 10, search_params)
except pyvsag.VsagError as error:
    print(error.operation, error.code, str(error))
```

CSR integer inputs are range-checked before conversion to `uint32`; negative and overflowing indices are rejected. Sparse values that overflow during conversion to float32 are rejected rather than passed as infinities. Non-contiguous supported ID/CSR inputs are copied in logical order; dense vector dtype/layout rules remain unchanged.

## Logging

```python
pyvsag.set_logger_off()     # silence the library
pyvsag.set_logger_info()    # important information only
pyvsag.set_logger_debug()   # detailed debug output
```

`pyvsag.__version__` holds the package version.

## Threads and Processes

- The GIL is released during every call into the C++ library, and the library's internal OpenMP
  threads are unaffected by it. Control their count with `OMP_NUM_THREADS`. Concurrent searches
  from several Python threads are supported; other concurrent operations follow the rules of the
  C++ index.
- `pyvsag` can share a process with other OpenMP users such as PyTorch and scikit-learn;
  `tests/python/test_openmp_coexistence.py` runs every import order.
- With `multiprocessing`, use the `spawn` start method; do not share an index across `fork`.
- A shallow `copy.copy(index)` shares the same native index; the native index is released when the
  last reference goes away.

## Relationship with the C++ Library

`pyvsag` wraps the same `vsag::Index` implementation as C++ and shares the underlying index
binaries, so behavior and performance characteristics match. You can build an index in Python and
load it in C++ (and vice versa) as long as parameters match. Most C++ parameters are passed as the
same JSON fields, and new index types, quantizers and metrics ship with the next `pyvsag` release.

The released wheel is built with `ENABLE_LIBAIO=OFF`, so it has no libaio dependency. The
`async_io` I/O type can still be selected, but it falls back to a buffered compatibility backend
(single `buffer_io`-style reads and no fsync after writes) and logs a one-time warning. To get the
real libaio path, build locally with `VSAG_ENABLE_LIBAIO=ON pip install python/`. See
[Disk Index](../resources/disk_index.md).

## Node.js Equivalents

The Node.js `calcDistancesById(query, ids)` and legacy `calDistanceById(query, ids)` return a 1D
`Float32Array`. They require exactly `Float32Array` queries and `BigInt64Array` IDs (other array
kinds throw `TypeError`), validate the actual query length through the C++ Dataset API, and throw
`Error` with the C++ message on operation failure. Missing or removed IDs produce a `NaN`
distance (test with `Number.isNaN`); they are not operation failures.
