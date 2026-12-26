<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: python
-->

# Python (pyvsag)

`pyvsag` is the official Python binding for VSAG. It calls the versioned [C API](c_api.md) (`libvsag_c`) through `cffi`, so one `py3-none` wheel per CPU architecture serves every CPython 3.10+ release without depending on the CPython or NumPy C ABI.

| Item | Details |
| --- | --- |
| Package | `pip install pyvsag` (optional evaluation extras: `pip install "pyvsag[eval]"`) |
| Tier / Status | Tier 1 — Recommended Python API |
| Python & runtime | CPython 3.10+ (verified on 3.10–3.14); installs `numpy` and `cffi>=1.15` automatically with bundled OpenMP |
| Prebuilt wheels | Linux `manylinux_2_28_x86_64`, `manylinux_2_28_aarch64` (glibc 2.28+), and macOS 15+ `macosx_15_0_arm64` (Apple Silicon) |
| Vector modalities | Dense (`float32`, `float16`, `bfloat16` as `uint16` bits) and sparse CSR (`uint32` pointers/indices, `float32` values) |
| CLI entry points | `pyvsag` (`pyvsag analyze`, `pyvsag eval`, `pyvsag skill`), `pyvsag-analyze-index`, `pyvsag-eval` |
| Related | [Installation](installation.md), [5-Minute Quickstart](quickstart.md), [Online Optimization and Diagnostics](../tuning/diagnostics.md) |

## Installation

Install the latest release wheel from PyPI:

```bash
pip install pyvsag

# Optional: add h5py and pyyaml for pyvsag.eval and pyvsag.sparse.load_sparse_hdf5
pip install "pyvsag[eval]"
```

Platform and runtime notes:

- **Supported platforms:** Linux `x86_64` and `aarch64` with glibc 2.28+ (`manylinux_2_28`, such as Ubuntu 20.04+, Debian 10+, RHEL/Rocky/AlmaLinux 8+) and macOS 15+ on Apple Silicon (`macosx_15_0_arm64`). Windows, Intel macOS, and musl-based Linux distributions (such as Alpine) do not have prebuilt wheels.
- **Bundled dependencies:** Prebuilt wheels bundle their OpenMP runtime and do not require `libaio`, `libcurl`, or system OpenBLAS.
- **Linux `async_io` fallback:** Prebuilt wheels compile with `ENABLE_LIBAIO=OFF`, so selecting `async_io` logs a one-time warning and falls back to buffered reads. Build locally with `VSAG_ENABLE_LIBAIO=ON pip install python/` when native `libaio` is required; see [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md).

### Nightly builds (TestPyPI)

Nightly `.devN` pre-release wheels built from `main` for Linux (`x86_64`, `aarch64`) and Apple Silicon macOS (`macosx_15_0_arm64`) are published to TestPyPI. Install runtime dependencies from PyPI first, then install the pre-release wheel from TestPyPI with `--no-deps`:

```bash
pip install numpy cffi
pip install --pre --no-deps --index-url https://test.pypi.org/simple/ pyvsag
```

### Build from source

Build a wheel from a VSAG checkout and install it from `wheelhouse/`:

```bash
make pyvsag
pip install wheelhouse/pyvsag-*.whl
```

`make pyvsag` runs `scripts/python/local_build_wheel.sh` from the repository root:

- **Linux:** Uses the `manylinux_2_28` container when Docker is available, or builds a native `linux_<arch>` wheel via `python -m build` and runs the Python test suite in the active virtual environment (creating `.venv/` when none is active).
- **macOS 15+ (Apple Silicon):** Requires Xcode Command Line Tools, Homebrew, CMake 3.20+, and `perl` on `PATH`:
  ```bash
  bash scripts/deps/install_deps_macos.sh
  make pyvsag
  ```
  The macOS wheel build links OpenBLAS and LLVM OpenMP 20.1.8 statically and exports only C ABI symbols so `pyvsag` coexists with other OpenMP packages. For offline environments, point `VSAG_THIRDPARTY_OPENMP_20_1_8` and `VSAG_THIRDPARTY_LLVM_CMAKE_20_1_8` to mirrors of the unmodified `openmp-20.1.8.src.tar.xz` and `cmake-20.1.8.src.tar.xz` archives, or set `LIBOMP_PREFIX` to a static `libomp` installation targeting macOS 15.0 or older. Use `MACOSX_DEPLOYMENT_TARGET` (default `15.0`) and `CMAKE_BUILD_PARALLEL_LEVEL` to customize the target OS baseline and build concurrency.

To develop against an in-tree CMake build without packaging a wheel:

```bash
make debug VSAG_ENABLE_PYBINDS=ON              # produces libvsag_c.so (.dylib on macOS)
bash scripts/python/prepare_python_build.sh    # generates python/pyvsag/_version.py
export PYVSAG_LIBRARY="$PWD/build/src/libvsag_c.so"
export PYTHONPATH="$PWD/python"
```

On macOS, set `PYVSAG_LIBRARY` to `$PWD/build/src/libvsag_c.dylib`. When `PYVSAG_LIBRARY` is unset, `pyvsag` loads the `libvsag_c` shared library bundled inside the installed package.

## Minimal working example

`pyvsag.Index(name, parameters)` accepts an index factory name and either a JSON string or a Python `dict` (or any `Mapping`):

```python
import numpy as np
import pyvsag

dim = 128
num_elements = 10_000
rng = np.random.default_rng(42)

vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

index_params = {
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8",
        "precise_quantization_type": "fp32",
        "use_reorder": True,
        "max_degree": 32,
        "ef_construction": 200,
    },
}

index = pyvsag.Index("hgraph", index_params)
failed_ids = index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)
assert failed_ids == []

query = rng.random(dim, dtype=np.float32)
result_ids, result_dists = index.knn_search(
    vector=query,
    k=10,
    parameters={"hgraph": {"ef_search": 100}},
)
for neighbor_id, distance in zip(result_ids, result_dists):
    print(f"id={neighbor_id} dist={distance:.4f}")
```

Runnable scripts live under [`examples/python/`](https://github.com/antgroup/vsag/tree/main/examples/python) (start with `103_index_hgraph.py`, `106_index_ivf.py`, and `109_index_sindi.py`). See [5-Minute Quickstart](quickstart.md) and [Dense Vector Search](../scenarios/dense_search.md) for parameter selection.

## `pyvsag.Index` API reference

All `parameters` arguments on `Index` methods accept either a JSON `str` or a JSON-serializable `Mapping` (`dict`). Snapshot serialization uses the same binary stream format as C++, so files saved in Python load directly in C++ and vice versa when index parameters match.

| Signature | Returns | Description |
| --- | --- | --- |
| `Index(name, parameters)` | `Index` | Creates an index matching `vsag::Factory::CreateIndex`. Raises `RuntimeError` on unknown index names or invalid parameters. |
| `Index.from_file(path, build_parameter=None)` | `Index` | Class method that reopens a saved `hgraph` snapshot from its file footer; raises `RuntimeError` for non-HGraph files. |
| `build(vectors, ids, num_elements, dim)` | `list[int]` | Builds a dense index and returns any rejected IDs (`[]` when all vectors succeed). |
| `build(index_pointers, indices, values, ids)` | `list[int]` | Builds a sparse index from CSR arrays and returns any rejected IDs. |
| `add(vectors, ids, num_elements, dim)` | `list[int]` | Appends dense vectors to an index and returns any rejected IDs. |
| `add(index_pointers, indices, values, ids)` | `list[int]` | Appends sparse CSR rows to an index and returns any rejected IDs. |
| `remove(ids)` | `int` | Deletes a 1D integer array of IDs and returns the number of elements removed. |
| `knn_search(vector, k, parameters)` | `(ndarray, ndarray)` | Searches one dense query; returns 1D `(ids, distances)` arrays (`int64`, `float32`) of length `actual_count <= k` without padding. |
| `knn_search(index_pointers, indices, values, k, parameters)` | `(ndarray, ndarray)` | Searches a sparse CSR query batch; returns 2D `(num_queries, k)` arrays padded with ID `-1` and distance `+inf`. |
| `knn_search_with_statistics(...)` | `(ndarray, ndarray, str \| list[str])` | Runs dense or sparse `knn_search` and appends per-query search statistics JSON (`str` for dense, `list[str]` for sparse). |
| `range_search(point, threshold, parameters)` | `(ndarray, ndarray)` | Returns 1D `(ids, distances)` arrays for all vectors within distance `threshold` of one dense query. |
| `range_search_with_statistics(point, threshold, parameters)` | `(ndarray, ndarray, str)` | Runs `range_search` and appends the search statistics JSON string. |
| `calc_distances_by_id(query, ids)` | `ndarray` | Computes `float32` distances from one 1D dense `float32` query to 1D `ids` (`NaN` for missing or deleted IDs). |
| `cal_distance_by_id(query, ids)` | `ndarray` | Legacy alias for `calc_distances_by_id(query, ids)`. |
| `save(filename)` | `None` | Writes the index to `filename` in native VSAG stream format; raises `OSError` on file I/O failure. |
| `load(filename)` | `None` | Deserializes `filename` into an `Index` constructed with matching parameters; raises `OSError` on file I/O failure. |
| `get_num_elements()` | `int` | Returns the number of vectors currently stored in the index. |
| `get_memory_usage()` | `int` | Returns the current index memory footprint in bytes. |
| `check_id_exist(id)` | `bool` | Returns `True` if `id` currently exists in the index. |
| `get_min_max_id()` | `(int, int)` | Returns `(min_id, max_id)` across active IDs; raises `VsagError` if empty or unsupported. |
| `supports(feature)` | `bool` | Checks a lowercase `IndexFeature` token (without `SUPPORT_`, e.g., `"knn_search"`, `"delete_by_id"`, `"get_stats"`). |
| `get_stats()` | `dict` | Returns static graph and health statistics for an in-memory `hgraph` index; other indexes raise `ValueError`. |
| `analyze(queries, k, parameters=None, *, groundtruth=None, base=None, save_groundtruth=None, filter=None, missed_recall=None)` | `dict` | Runs query-driven recall, latency, and missed-recall attribution analysis on an `hgraph` index. |

Operation notes:

- **No separate `train()` method:** `pyvsag.Index` trains and inserts vectors together inside `build(...)`. Callers that need standalone `Train` followed by incremental `Add` batches should use the [C++ API](../api/) or `vsag_index_train` in the [C API](c_api.md).
- **Capabilities outside `pyvsag`:** ID/attribute filter objects, extra-info payloads, iterator search, in-place ID/vector updates, and multi-vector datasets (`simq` / `warp`) are currently exposed only in C++ (with data/callback ID filters also available in the [C API](c_api.md)).
- **`calc_distances_by_id` input handling:** Unlike `build` and `knn_search`, `calc_distances_by_id` automatically converts strided 1D NumPy views to contiguous `float32` / `int64` arrays in logical order. Empty or wrong-dimension queries raise `VsagError`, while missing IDs yield `NaN` (check with `np.isnan`).

## Dense NumPy and sparse CSR inputs

| Index `dtype` | Input passed to `build`, `add`, and search methods |
| --- | --- |
| `float32` | `numpy.float32` 1D array or row-major 2D `(num_elements, dim)` matrix |
| `float16` | `numpy.float16` 1D array or row-major 2D `(num_elements, dim)` matrix |
| `bfloat16` | `numpy.uint16` array holding raw 16-bit `bfloat16` bit patterns |
| `sparse` | CSR arrays: `index_pointers` (`uint32`), `indices` (`uint32`), `values` (`float32`) |

Validation rules:

- **Zero-copy dense vectors:** `pyvsag` never implicitly casts or copies dense vectors during `build`, `add`, `knn_search`, or `range_search`. Dense arrays must match the exact NumPy dtype above in native byte order and be C-contiguous (`array.flags.c_contiguous`); mismatches raise `ValueError`.
- **Integer IDs and CSR bounds:** `ids` (`int64`) and sparse `index_pointers` / `indices` (`uint32`) must be 1D integer arrays whose values fit the target integer range without truncation. Floating-point IDs, negative CSR indices, non-monotonic `index_pointers`, or sparse `values` that overflow `float32` raise `ValueError`.

### Sparse CSR example and `pyvsag.sparse`

In CSR format, row `i` owns `indices[index_pointers[i] : index_pointers[i + 1]]` and the corresponding `values`, with `index_pointers[0] == 0`:

```python
import numpy as np
import pyvsag

ptrs = np.array([0, 3, 7, 10], dtype=np.uint32)
cols = np.array([0, 3, 12, 1, 2, 12, 25, 0, 1, 2], dtype=np.uint32)
vals = np.array([1.0, 2.0, 0.4, 1.5, 1.0, 0.8, 3.0, 0.8, 0.9, 1.1], dtype=np.float32)
ids = np.array([1001, 1002, 1003], dtype=np.int64)

index = pyvsag.Index("sindi_v2", {
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 128,
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": "fp16",
        "use_reorder": True,
        "rerank_type": "fp32",
        "term_io": {"type": "memory_io"},
    },
})
index.build(index_pointers=ptrs, indices=cols, values=vals, ids=ids)

q_ptrs = np.array([0, 2], dtype=np.uint32)
q_cols = np.array([0, 3], dtype=np.uint32)
q_vals = np.array([1.0, 1.5], dtype=np.float32)
res_ids, res_dists = index.knn_search(
    q_ptrs, q_cols, q_vals, k=2, parameters={"sindi_v2": {"n_candidate": 50}}
)
```

For sparse HDF5 benchmark datasets used by `eval_performance`, `pyvsag.sparse` exports `load_sparse_hdf5(path, splits=("train", "test"), *, require_sparse=True)` (requires `h5py`) and `decode_sparse_bytes(buffer)`. See [Sparse and Lexical Search](../scenarios/sparse_search.md) and [HDF5 Dataset Format](../tuning/autotune_and_eval.md#hdf5-dataset-format).

## Diagnostics, evaluation, and CLI entry points

`pyvsag` includes programmatic modules and console commands for index health diagnosis (`pyvsag.analyze`), benchmark evaluation (`pyvsag.eval`), and locating the bundled `vsag-usage` AI coding-agent skill.

| Entry point | Scope | Description |
| --- | --- | --- |
| `pyvsag analyze <index_path> [options]` | CLI | Inspects an `hgraph` snapshot, optionally runs query recall/attribution analysis, and renders text, JSON, Markdown, or HTML reports. |
| `pyvsag-analyze-index` / `python -m pyvsag.analyze` | CLI | Legacy diagnosis command preserving the original CLI option defaults. |
| `pyvsag eval <job.yaml>` / `pyvsag-eval` | CLI | Executes `eval_performance`-compatible YAML evaluation jobs (`python -m pyvsag.eval`; requires `pyvsag[eval]`). |
| `pyvsag skill [--path \| --print]` | CLI | Prints the directory containing the bundled `vsag-usage` `SKILL.md` (`--path`, default) or writes `SKILL.md` to stdout (`--print`). |
| `pyvsag.get_skill_path()` | Python | Returns a `pathlib.Path` to the bundled `vsag-usage` skill directory containing `SKILL.md`. |
| `pyvsag.analyze.inspect_file(path)` | Python | Reads footer metadata (`index_name`, `dim`, `data_type`, `metric_type`, `build_params`) from any serialized index file. |
| `pyvsag.analyze.build_report(...)` / `render_report(...)` | Python | Evaluates diagnostic rules (`lang="en"` or `"zh"`) and formats findings as `"text"`, `"json"`, `"markdown"`, or `"html"`. |
| `pyvsag.eval` (`EvalDataset`, `evaluate_build`, `evaluate_search`, `run_job`) | Python | Measures build throughput, memory, recall, and QPS from NumPy arrays or HDF5 datasets using the native evaluation core. |

Programmatic diagnosis example (`hgraph` only for `get_stats`, `analyze`, and `Index.from_file`):

```python
import pyvsag

info = pyvsag.analyze.inspect_file("hgraph.index")
loaded = pyvsag.Index.from_file("hgraph.index")

stats = loaded.get_stats()
report = loaded.analyze(
    queries,
    10,
    {"hgraph": {"ef_search": 100}},
    base=base_vectors,
    missed_recall={"max_queries": 50, "max_details": 10},
)
print(stats["_analysis"]["status"], report["recall_query"])
```

Key `analyze(...)` rules:

- **Recall references:** Pass `base` (2D `float32` array or file path) to compute exact ground truth, or `groundtruth` (`(num_queries, >= k)` integer ID matrix, `(ids, distances)` tuple, or `.dev.gt` path). Use `save_groundtruth` to atomically persist generated ground truth to a regular file path.
- **Missed-recall attribution:** Pass `missed_recall=True` (defaults: up to `100` queries, `20` detailed samples) or a dict with `enable`, `max_queries`, and `max_details`. Do not set `analyze.missed_recall` simultaneously inside `parameters`.
- **Report language and `_analysis` envelope:** Pass `lang="zh"` to `build_report(...)` or `--lang zh` (or `VSAG_REPORT_LANG=zh`) on the CLI for Chinese report text. Every `get_stats()` and `analyze()` dict contains an `_analysis` block reporting `schema_version`, `analysis_type` (`"stats"` or `"search"`), `status` (`"complete"`, `"partial"`, or `"not_applicable"`), and `reference` (`"exact"`, `"approximate"`, or `"none"`).
- **`Index.from_file` memory safety:** When reopening an `hgraph` snapshot, any file-backed IO paths (`buffer_io`, `mmap_io`, `async_io`, `uring_io`) in `build_parameter` are loaded into memory so diagnosis never mutates the producer's backing files.

See [Online Optimization and Diagnostics](../tuning/diagnostics.md) and [Automated Tuning and Evaluation](../tuning/autotune_and_eval.md) for full CLI flags, report schemas, and `pyvsag.eval` workflows.

## Error handling, logging, and concurrency

| Failure category | Exception raised | Details |
| --- | --- | --- |
| Native index operation failure (`build`, `add`, `remove`, search, `calc_distances_by_id`) | `pyvsag.VsagError` | Subclass of `RuntimeError` exposing positive integer `.code`, method name `.operation`, and `.message`. |
| File open or stream I/O failure in `save` / `load` | `OSError` | Failed `save` calls are not transactional and may leave partial output files; write to a temp file and rename atomically in production. |
| Invalid dtype, shape, contiguity, byte order, or value range | `ValueError` / `TypeError` | Raised before crossing the C ABI boundary (`NotImplementedError` if `filter` is non-`None` in `analyze`). |
| Constructor, `Index.from_file`, or native `analyze` failure | `RuntimeError` | `Index(...)` raises `RuntimeError` on unsupported index names or malformed creation JSON. |

```python
try:
    result_ids, distances = index.knn_search(query, 10, {"hgraph": {"ef_search": 100}})
except pyvsag.VsagError as err:
    print(err.operation, err.code, err.message)
```

Logging and runtime controls:

```python
pyvsag.set_logger_off()     # disable native VSAG log output
pyvsag.set_logger_info()    # log INFO and above
pyvsag.set_logger_debug()   # log DEBUG and above
print(pyvsag.__version__)
```

- **Threads and GIL:** Every native call releases the Python GIL. Concurrent `knn_search` and `range_search` calls from multiple Python threads are safe; internal OpenMP build/search parallelism is controlled via `OMP_NUM_THREADS`.
- **OpenMP coexistence and `multiprocessing`:** `pyvsag` isolates its bundled OpenMP symbols so it can be imported alongside PyTorch and scikit-learn in any order (verified against `torch==2.15.0` and `scikit-learn==1.9.1` with `KMP_DUPLICATE_LIB_OK=FALSE`). With `multiprocessing`, always use the `spawn` start method — never share an `Index` across `fork`.
- **Shallow copies:** `copy.copy(index)` shares the underlying native handle; the native index is destroyed when the last Python reference is garbage-collected.

## Sparse vectors with readable terms (SINDI)

`pyvsag` accepts sparse vectors in CSR form, which is efficient but hard to write by
hand: the three arrays name numeric term IDs, not words. For text, tags or keywords,
`pyvsag.sparse` converts `{term: weight}` mappings into that CSR form.

Two helpers cover the whole path:

```python
import pyvsag
from pyvsag.sparse import build_term_vocabulary, term_weights_to_csr

documents = [
    {"vector": 1.0, "search": 0.8},
    {"database": 1.2, "index": 0.6},
    {"vector": 0.7, "database": 0.9},
]

# IDs are assigned in lexicographic term order, so the mapping never depends on
# dictionary insertion order.
vocabulary = build_term_vocabulary(documents)
index_pointers, indices, values = term_weights_to_csr(documents, vocabulary)
```

`term_weights_to_csr` returns contiguous `numpy` arrays with the dtypes the bindings
require — `uint32` for `index_pointers` and `indices`, `float32` for `values` — with
terms inside each vector emitted in ascending term-ID order. An empty mapping is
preserved as a zero-length row, so `index_pointers` always has `len(documents) + 1`
entries and starts at `0`. Note that the native SINDI build/add paths skip
zero-length rows and report them through the failed-ID list, so an empty document
(or one whose terms were all dropped by `unknown_terms="ignore"`) is not indexed —
check the list returned by `build()` / `add()` if that matters.

### Reuse the vocabulary for queries

Query vectors must use the same term IDs as the indexed documents. Convert queries with
the vocabulary built for the base data:

```python
query_pointers, query_indices, query_values = term_weights_to_csr(
    [{"vector": 1.0, "database": 0.5}], vocabulary
)
```

By default an unknown term raises `ValueError` naming every missing term. Pass
`unknown_terms="ignore"` to drop unknown terms instead, which leaves the IDs of known
terms unchanged:

```python
query_pointers, query_indices, query_values = term_weights_to_csr(
    [{"vector": 1.0, "unseen": 0.3}], vocabulary, unknown_terms="ignore"
)
```

### Sizing the index

Two parameters are easy to confuse:

| Parameter | Where | Meaning |
| --- | --- | --- |
| `dim` | top level | Optional for `dtype: "sparse"` and not enforced by SINDI: it neither caps the number of non-zero terms per vector nor bounds term IDs, so it can be omitted. Omitting it is not a no-op, though — the index adopts an internal `dim` of 4096 (`MAX_DIM_SPARSE`), which is stored in the serialized metadata and reported back by `pyvsag.analyze.inspect_file`. |
| `term_id_limit` | `index_param` | Vocabulary bound; must be at least `max_term_id + 1` (and at most 50,000,000). |

```python
import json

parameters = json.dumps({
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": len(vocabulary),   # IDs are dense: 0 .. len(vocabulary) - 1
        "window_size": 50000,
        "use_reorder": True,
        "rerank_type": "fp32",
    },
})

index = pyvsag.Index("sindi", parameters)
index.build(
    index_pointers=index_pointers,
    indices=indices,
    values=values,
    ids=[1001, 1002, 1003],
)
```

When external term IDs have large gaps, set `remap_term_ids: true` or raise
`term_id_limit` accordingly.

### When to skip the helpers

The CSR arrays are the wire format. If your pipeline already produces dense term IDs
(for example a BM25 index built offline), building `index_pointers`, `indices` and
`values` directly avoids one conversion pass and is the faster path. The helpers are
about readability, not speed.

See `examples/python/109_index_sindi.py` for a complete runnable example.

## Next steps

- [5-Minute Quickstart](quickstart.md) and [Core Concepts](core_concepts.md) — review end-to-end index creation, distance metrics, and JSON parameter structure.
- [Dense Vector Search](../scenarios/dense_search.md) and [Sparse and Lexical Search](../scenarios/sparse_search.md) — choose Tier 1 configurations for `hgraph`, `ivf`, and `sindi_v2`.
- [Persistence and Serialization](../scenarios/persistence.md) and [Index Lifecycle and Mutability](../scenarios/index_lifecycle.md) — manage snapshots, incremental `add` / `remove`, and cross-language C++/Python loading.
- [Online Optimization and Diagnostics](../tuning/diagnostics.md) and [Automated Tuning and Evaluation](../tuning/autotune_and_eval.md) — run `pyvsag analyze` and `pyvsag.eval`.
- [C++ API Reference](../api/), [C API](c_api.md), and [Node.js / TypeScript (`vsag`)](../api/typescript.md) — compare capabilities across language bindings.
