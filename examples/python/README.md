# VSAG Python Examples

Short Python programs that exercise `pyvsag`, VSAG's official Python
binding. Pick an example as a template and swap in your data.

## Prerequisites

- Linux (`x86_64` or `aarch64`, glibc 2.28+) or macOS 15+ on Apple Silicon (`arm64`), with CPython 3.10+. See the
  [pyvsag guide](../../docs/docs/en/src/guide/pyvsag.md) for the full requirements.
- `pyvsag` itself, which installs NumPy as a dependency:
  ```bash
  pip install pyvsag
  ```

For local development against an in-tree build of VSAG, build the wheel
with `make pyvsag` and install it, or load the in-tree library directly;
both are described in the
[pyvsag guide](../../docs/docs/en/src/guide/pyvsag.md#build-from-source).

## Run

```bash
pip install pyvsag
python examples/python/103_index_hgraph.py
```

## File naming convention

Numbered examples mirror the numbering in
[`../cpp/`](../cpp/README.md) so a given prefix means the same topic
across languages. Use the numbered examples for new code.

## Examples

| File | Index | Notes |
| --- | --- | --- |
| [`103_index_hgraph.py`](103_index_hgraph.py) | HGraph | VSAG's headline in-memory graph index; start here. |
| [`104_index_hgraph_fp16_bf16.py`](104_index_hgraph_fp16_bf16.py) | HGraph (FP16 / BF16) | Half-precision vectors: `numpy.float16`, and `numpy.uint16` bit patterns for bfloat16. |
| [`105_index_brute_force.py`](105_index_brute_force.py) | BruteForce | Exact reference for recall calibration. |
| [`106_index_ivf.py`](106_index_ivf.py) | IVF | Inverted file, tuned for large-`k` / batch queries. |
| [`109_index_sindi.py`](109_index_sindi.py) | SINDI | Sparse vector index (text / inverted retrieval). |
| [`110_index_sindi_sq8_dmq_reorder.py`](110_index_sindi_sq8_dmq_reorder.py) | SINDI SQ8 + DMQ8 | Sparse vectors with SQ8 quantization + DMQ reranking. |
| [`333_feature_eval_api.py`](333_feature_eval_api.py) | HGraph / BruteForce | `pyvsag.eval` Python API: `EvalDataset.from_arrays`, `evaluate_build` / `evaluate_search`, `num_threads_building`, table / JSON export. |
| [`334_feature_eval_job.py`](334_feature_eval_job.py) | HGraph | `pyvsag.eval` HDF5 dataset + YAML job (`run_job`) and the `pyvsag-eval` CLI. Needs `pip install "pyvsag[eval]"`. |
| [`410_person_agent_recovery.py`](410_person_agent_recovery.py) | PersonAgent | Batch-write vectors to OSS, let the worker publish a snapshot and recover the snapshot and log in a new process. |
| [`411_ivf_oss_centroids.py`](411_ivf_oss_centroids.py) | IVF | Train global centroids across OSS vector shards and load them into a worker index. |

### Recover personal memories from OSS

Use a wheel with [PersonAgent](../../docs/docs/en/src/scenarios/person_agent.md) support.
The demo uses precomputed vectors and the native OSS client. It needs no embedding
service or Python OSS SDK. Set `OSS_BUCKET`, `OSS_REGION`, `OSS_ACCESS_KEY_ID` and
`OSS_ACCESS_KEY_SECRET`. For temporary credentials also set `OSS_SESSION_TOKEN`.
Use `OSS_ENDPOINT` for a custom HTTPS endpoint. Only legacy endpoints that require
V1 need `OSS_SIGNATURE_VERSION=v1`.

```bash
export OSS_PREFIX="vsag-demo-$(python -c 'import uuid; print(uuid.uuid4().hex)')"
python examples/python/410_person_agent_recovery.py demo
```

This writes five records to a real bucket under `$OSS_PREFIX/person-agent-demo`
and leaves them there for subsequent reads. Two batches of two rows trigger an
automatic snapshot. The writer waits for publication, adds `oolong` to the next
log and calls `os._exit(0)` immediately after acknowledgement. A new process
recovers all five rows and searches for drinks. Expect `oolong` from the log
followed by `tea` from the snapshot.

To run the steps yourself, use `crash` and then `recover` with the same environment.
Use `write` for a normal exit. Both languages use the same IDs and model, so you can
also run `recover` with the [C++ example](../cpp/410_person_agent_recovery.cpp).
Use a fresh prefix to repeat the full demo. Identical writes to existing IDs are
idempotent.

### Share IVF centroids across OSS shards

Use the OSS variables above and set `OSS_PREFIX` to the directory containing the
shards. All keys are relative to that prefix. Use a new output key for each run.
The [IVF guide](../../docs/docs/en/src/indexes/ivf.md) describes the binary formats
and sampling. For many shards, pass `@shards.txt` with one relative key per line.

```bash
python examples/python/411_ivf_oss_centroids.py --dim 128 --buckets 256 \
    --format fbin --output models/v1.fbin part-00.fbin part-01.fbin
python examples/python/411_ivf_oss_centroids.py --dim 128 --buckets 256 \
    --output models/v1.fbin --load-only
```

## Where to go next

- The C++ examples in [`../cpp/`](../cpp/README.md) cover topics not yet
  available in Python (custom allocator / thread pool, filtered search,
  `Tune` optimizer, extra info, persistent streaming, …). Contributions to add Python counterparts
  are welcome — see
  [`CONTRIBUTING.md`](../../CONTRIBUTING.md).
- For deeper conceptual material, see the user guide at
  [https://vsag.io/docs/en/](https://vsag.io/docs/en/).
