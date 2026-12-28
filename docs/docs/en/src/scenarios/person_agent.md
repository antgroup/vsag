<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp, python
-->

# Personal Agent Memory on OSS

Use `pyvsag.agent.PersonAgent` to store and search a small personal collection in Alibaba Cloud OSS. Add precomputed vectors directly or supply a Python embedding function or an HTTP endpoint for text. VSAG manages IDs, timestamps, vectors, the index and restart recovery. You do not need a local database or an explicit save step.

The Python API and HTTP server use the same C++ `vsag::PersonAgent` as the native client. The native OSS client signs requests and reads and writes objects directly. Only embeddings and warnings call back into Python. The C++ engine confirms writes, rotates segments, publishes snapshots, replays changes and maintains the index. A batch crosses the binding once as a contiguous FP32 matrix with its aligned columns.

## Quick start

Install `pyvsag` for the Python API. Use `pyvsag[agent]` for the HTTP service shown below. Neither requires the Alibaba Cloud Python SDK.

On macOS the client uses system libcurl and CommonCrypto. On Linux it loads libcurl 7.55+ with TLS (`libcurl.so.4`) and OpenSSL (`libcrypto.so.3` or `libcrypto.so.1.1`) when opening OSS. Install the corresponding runtime libraries and CA certificates if your image lacks them. A [source build](../guide/pyvsag.md#build-from-source) needs the development headers. Run `make pyvsag` and install the wheel from `wheelhouse/`.

The wheel includes the engine in `libvsag_c`. The `ENABLE_PERSON_AGENT` option is only needed to build the standalone C++ client. When upgrading, install the wheel and its bundled library together. If you set `PYVSAG_LIBRARY`, point it at the matching build. Existing Python calls and segmented OSS data work without conversion. Keep the same collection settings. Create a new `PersonAgent` in each child process after a fork.

```bash
python -m pip install "pyvsag[agent]"
export OSS_BUCKET=my-private-bucket
export OSS_REGION=cn-hangzhou
export EMBEDDING_URL=http://127.0.0.1:8080/v1/embeddings
export EMBEDDING_MODEL=my-embedding-model
pyvsag agent --port 8000
```

Set `OSS_ACCESS_KEY_ID` and `OSS_ACCESS_KEY_SECRET` in the process environment. Include `OSS_SESSION_TOKEN` for STS credentials. Use a private prefix with `oss:GetObject` and `oss:PutObject` permissions and support for [AppendObject](https://help.aliyun.com/en/oss/developer-reference/appendobject). The native client derives the endpoint from the region. To override it, use `OSSConfig.endpoint` in Python or `OSS_ENDPOINT` for the CLI. Use HTTPS for remote endpoints. Plain HTTP is limited to `localhost` and `127.0.0.1`. Grant `oss:DeleteObject` on this prefix for cleanup of retired segments and snapshots.

Both clients default to OSS V4 signatures. Only for a legacy endpoint that requires [V1](https://www.alibabacloud.com/help/en/oss/developer-reference/include-signatures-in-the-authorization-header), set `OSS_SIGNATURE_VERSION=v1` before creating the agent. The client keeps that choice for the lifetime of the store. An authentication error never triggers a downgrade.

The service sends `{"model":"my-embedding-model","input":"text"}` to the configured URL and reads `data[0].embedding` from the JSON response. Set `EMBEDDING_API_KEY` if the endpoint requires a bearer token. The service sends text and queries to that endpoint. Credentials stay outside the persisted data.

Try these requests in another terminal. Stop and restart the service with the same settings between the two commands to test recovery.

```bash
curl -fsS http://127.0.0.1:8000/memories \
  -H 'Content-Type: application/json' \
  -d '{"id":"drink","text":"I like green tea without sugar.","metadata":{"kind":"preference"}}'

curl -fsS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"What should I order?","k":3,"where":{"kind":"preference"}}'
```

The CLI listens only on `127.0.0.1`. By default, local processes can access the collection. Set `VSAG_AGENT_TOKEN` to require `Authorization: Bearer <token>` on every request. Each process serves one `VSAG_USER_ID` and `VSAG_AGENT_ID` pair, both defaulting to `default`. The default `OSS_PREFIX` is `vsag-person-agent`. Separate identities select separate collections. Restrict bucket access independently.

## Add precomputed vectors

An OSS configuration is sufficient when the application already has embeddings. The following example writes one vector with optional text and metadata and another with just an ID. A second instance can search both immediately, even while the first instance is building the index.

```python
import os
from pyvsag.agent import OSSConfig, PersonAgent

oss = OSSConfig(bucket=os.environ["OSS_BUCKET"], region=os.environ["OSS_REGION"])
agent = PersonAgent(oss=oss, agent_id="vectors", model="example-v1")
agent.add([1.0, 0.0], id="tea", text="Green tea", metadata={"kind": "drink"})
agent.add([0.0, 1.0], id="rice")

restored = PersonAgent(oss=oss, agent_id="vectors", model="example-v1")
print(restored.search_vector([0.9, 0.1], k=1)[0]["text"])  # Green tea
```

For HTTP, omit `EMBEDDING_URL` to run in vector-only mode. Set `EMBEDDING_MODEL` to identify the model that produced the vectors (default `default`). Use the same model and collection identity on restart. To use the Python example's collection, set `VSAG_AGENT_ID=vectors` and `EMBEDDING_MODEL=example-v1` before starting the service.

```bash
curl -fsS http://127.0.0.1:8000/memories \
  -H 'Content-Type: application/json' \
  -d '{"id":"tea","vector":[1,0],"text":"Green tea","metadata":{"kind":"drink"}}'

curl -fsS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"vector":[0.9,0.1],"k":1,"where":{"kind":"drink"}}'
```

- Provide nonempty, one-dimensional numeric vectors with finite, nonzero FP32 norms. The first write sets the dimension. Use the same embedding space for direct vectors and text in one collection.
- A supplied vector bypasses embedding, including when text is attached. Reusing an ID replaces the record, even if only the vector changed. Omitted text becomes `None` in Python or `null` in JSON. Results omit the raw vector. For searches supply either `query` or `vector`. Text-only requests require an embedding provider.
- `add` confirms the OSS journal append and automatically schedules index construction and persistence before any search. The worker can extend the index for new IDs appended locally. Replacements, deletions or external changes can require a rebuild. A query that arrives before the cache is ready can build from the committed vectors. Use `wait_for_background()` only if you need to wait for the cache.

### Add a batch of vectors

Pass a nested list or a two-dimensional NumPy array to `add`, or call `add_batch(vectors, ids=..., texts=..., metadatas=...)` explicitly. Each vector maps to the ID, text and metadata at the same position. The result list follows input order.

```python
rows = agent.add(
    [[1.0, 0.0], [0.0, 1.0]],
    ids=["drink-1", "food-1"],
    texts=["Green tea", "Rice"],
    metadatas=[{"kind": "drink"}, {"kind": "food"}],
)
print([row["id"] for row in rows])  # ["drink-1", "food-1"]
```

```bash
curl -fsS http://127.0.0.1:8000/memories/batch \
  -H 'Content-Type: application/json' \
  -d '{"vectors":[[1,0],[0,1]],"ids":["drink-1","food-1"],"texts":["Green tea","Rice"],"metadatas":[{"kind":"drink"},{"kind":"food"}]}'
```

- Only `vectors` is required. Supply at least one vector, all with the same dimension. Each supplied column must have one entry per vector. IDs must be unique within a batch. Any invalid row rejects the entire batch before writing.
- Omitting `ids` generates an ID per row. Omitted text and metadata columns or individual `None` entries (`null` in JSON) reset those fields to null and `{}` respectively. Use stable IDs for retries. Identical records require no new append. Changed records replace the previous value for that ID.
- The agent refreshes OSS state once per batch and writes all changes in one position-checked journal append. It confirms the full payload before reporting success and scheduling background indexing. After a lost acknowledgement, it checks the complete batch at the original offset. If the outcome remains uncertain, check the IDs before retrying. Rotation, snapshots and index uploads require additional requests.
- Allow enough memory to encode a batch and keep it within the OSS single-append limit. For larger imports, submit smaller batches. Each call commits independently.
- `POST /memories/batch` accepts up to 1024 rows by default. Set `VSAG_BATCH_MAX_ROWS` to a positive integer before starting the server. If any column exceeds this limit, the server returns HTTP 422 before calling the agent. Set a request body limit at the gateway to bound the size of individual vectors, text and metadata. The row limit applies only to HTTP.

## Native C++ API

Install the development files for libcurl 7.55+ and, on Linux, OpenSSL. Enable the optional `ENABLE_PERSON_AGENT` build from the VSAG source directory. The native client connects directly to OSS and runs without Python or a local HTTP service.

```bash
cmake -S . -B build-agent -DENABLE_PERSON_AGENT=ON -DENABLE_EXAMPLES=ON
cmake --build build-agent --target 409_person_agent --parallel 4
```

Set the OSS credentials described above. Run `build-agent/examples/cpp/409_person_agent my-private-bucket cn-hangzhou my-prefix` to write two records, reopen the collection and perform a filtered search. After installing this build, downstream CMake projects can use `find_package(vsag CONFIG REQUIRED)` and `target_link_libraries(my_app PRIVATE vsag::agent)`.

```cpp
#include <vsag/person_agent.h>

int main() {
    vsag::OSSConfig oss{"my-private-bucket", "cn-hangzhou", "vsag-person-agent", {}};
    vsag::PersonAgent agent(oss);
    auto rows = agent.AddBatch({{1.0F, 0.0F}, {0.0F, 1.0F}},
                               {"tea", "rice"},
                               {"绿茶", "米饭"},
                               {R"({"kind":"drink"})", R"({"kind":"food"})"});
    auto hits = agent.SearchVector({1.0F, 0.0F}, 1, R"({"kind":"drink"})");
    return hits.empty() || hits.front().memory.id != rows.front().id;
}
```

- Use `Add(vector, id, text, metadata)` for a single vector. Both `AddBatch` and `Add(vectors, ids, texts, metadatas)` accept a matrix. Pass metadata as JSON object strings. Empty columns omit that field for all rows. Align supplied columns by row and retry with the same IDs and content. For contiguous data use `AddBatch(values, count, dim, ids, texts, metadatas)` with row-major FP32 values. The text column accepts `std::nullopt` per row. Large integer metadata survives checkpoints and exact filters.
- Pass `vsag::PersonAgentOptions` as the second constructor argument to configure `user_id`, `agent_id`, `model` and the three rotation settings below. To use `Remember` and `Search`, assign a callback taking `const std::string&` and returning `std::vector<float>` to `options.embed`. Avoid reentering the same instance from the callback.
- Use `Get`, `List` and `Delete` for lookup, pagination and deletion. `Compact()` forces a checkpoint. `WaitForBackground()` waits for maintenance and reports failures. The destructor drains pending tasks. A successful write is already durable. After an exception check the IDs before retrying.
- Python and C++ share the journal and data snapshot formats. Match the bucket, prefix, user, agent, model and dimensions. Switching runtimes may rebuild the disposable native index cache.

## Python embedding callback

For a custom model, pass a synchronous function returning a one-dimensional, finite, nonzero numeric vector. The example uses two fixed vectors to demonstrate recovery. Replace `embed` with your model and use a distinct model name for your data.

```python
import os
from pyvsag.agent import OSSConfig, PersonAgent

def embed(text):
    return [1.0, 0.0] if "tea" in text.lower() else [0.0, 1.0]

oss = OSSConfig(bucket=os.environ["OSS_BUCKET"], region=os.environ["OSS_REGION"])
agent = PersonAgent(embed, oss, user_id="alice", agent_id="demo", model="example-v1")
agent.upsert("Green tea", id="drink", metadata={"kind": "preference"})
restored = PersonAgent(embed, oss, user_id="alice", agent_id="demo", model="example-v1")
print(restored.search("Tea", k=1)[0]["text"])
```

| Python | HTTP | Behavior |
| --- | --- | --- |
| `upsert(text, id=None, metadata=None)` | `POST /memories` | Create or replace. Returns `id`, `text`, `metadata`, `created_at` and `updated_at` in UTC. Omitted metadata becomes `{}`. |
| `add(vector, id=None, text=None, metadata=None)` | `POST /memories` | Store a precomputed vector with optional text and metadata. |
| `add_batch(vectors, ids=None, texts=None, metadatas=None)` | `POST /memories/batch` | Append all changes together and return every record in input order. |
| `get(id)` | `GET /memories/{id}` | An absent ID returns `None` in Python or HTTP 404. |
| `list(offset=0, limit=100)` | `GET /memories?offset=0&limit=100` | Return live memories, most recently written first. |
| `search(query, k=5, where=None)` | `POST /search` | Return up to `k` matches by descending cosine `score`. All supplied top-level metadata fields must match. |
| `search_vector(vector, k=5, where=None)` | `POST /search` | Search by vector with the same scoring and filters. |
| `delete(id)` | `DELETE /memories/{id}` | Logically delete a memory. Returns `True` or HTTP 204 on success, `False` or HTTP 404 if absent. |

Use a stable ID for retries. An omitted ID generates a new one. IDs accept 1–128 ASCII letters, digits, hyphens or underscores. Metadata must be a JSON object. Updating only metadata reuses the stored vector. For HTTP with a custom callback, wrap the instance with `pyvsag.agent.create_app(agent, token=...)`.

## Log rotation and automatic compaction

Each user and agent pair has its own scope under the configured OSS prefix. The default settings need no configuration. The service seals the current segment after a write reaches either limit. Every four sealed segments it merges the live memories into a new data snapshot. Each changed row counts as one event. The service checks limits after committing the entire batch, so a segment can exceed either target.

| Python constructor option | CLI environment variable | Default |
| --- | --- | --- |
| `segment_events` | `VSAG_LOG_SEGMENT_EVENTS` | 1,024 upserts or deletions per segment |
| `segment_bytes` | `VSAG_LOG_SEGMENT_BYTES` | 4,194,304 bytes (4 MiB) |
| `compact_after_segments` | `VSAG_COMPACT_AFTER_SEGMENTS` | 4 sealed segments |

All three settings take positive integers. Smaller limits reduce replay work and increase snapshot traffic. Background compaction is enabled by default.

### Write acknowledgements and background snapshots

1. The service acknowledges a change only after confirming the position-checked OSS append. Each upsert includes the text, metadata and vector needed for recovery. A deletion appends a tombstone. Acknowledged changes survive a process kill.
2. At rotation the foreground creates the successor and seals the current segment. When compaction is due, it captures references to the live rows and the recovery position under the lock. A worker serializes, uploads and reads back the snapshot for verification, then appends its pointer to `manifest` at the expected position. Reads and writes can continue on the following segments.
3. Only after confirming publication does the worker retire the covered segments and the previous data snapshot. An ambiguous response triggers a manifest check. Unconfirmed publication leaves the recovery data intact. Recovery replays changes made during the upload in commit order.

One worker per instance serializes data snapshots and native index cache writes. Each kind retains at most one pending version, updated to the latest request. Graceful HTTP shutdown waits for outstanding work. Acknowledged writes require no manual flush.

| Python method | Behavior |
| --- | --- |
| `agent.wait_for_background(timeout=30)` | Wait for idle without sealing the current segment. A timeout raises `TimeoutError` and leaves the work running. A failed automatic snapshot or index save is reported once as `RuntimeError` after the wait. Omit the timeout to wait indefinitely. |
| `agent.compact()` | Seal a partial segment and wait for compaction while other callers can read and write. Returns `False` when already current. A competing publication can raise `WriteConflict` during manual compaction. |

### Upgrading an existing collection

Stop older writers first. The service reads the original `events` object as the first segment. Run `agent.compact()` once to migrate immediately or let automatic compaction handle it. The first compaction replaces `events` with a short marker that prevents a delayed writer from recreating the old log. Older clients cannot follow the new segments.

## Incremental recovery

1. On first access, read the final 65 bytes of `manifest` to locate the latest committed snapshot. No bucket listing or scan of earlier manifest entries is required.
2. Verify and load `snapshots/<hash>`. It contains the live text, metadata, timestamps, ordered IDs, FP32 vectors, model, dimension and the starting point of the remaining log. Superseded versions and deleted rows are omitted.
3. Replay only the linked `segments/<id>` objects starting at that point. Before the first checkpoint, replay from `events`. Later calls check the active segment length and read only appended bytes. An instance that falls behind cleanup resumes from the newer snapshot.
4. Search loads the separate [BruteForce](../indexes/brute_force.md) FP32 cache `index.vsag` on demand. If the cache is missing, stale or damaged, the query builds the index from the recovered vectors. Only the query requires embedding. Serialization and upload run in the background. The journal digest and native format identify stale uploads so search can ignore them. The native index is serialized in memory.

## Failure handling and limits

- The agent serializes embedding callbacks per instance. While a callback runs, vector operations, lookups and compaction can proceed. A text search uses the records visible when it started. If the embedding service returns an invalid vector, the server logs a warning without the input or provider response and returns HTTP 502.
- A change commits with one position-checked append. On `WriteConflict` or HTTP 409, read the current value before retrying. Check the ID after a timeout. Keep the same model and vector dimension even after deleting all memories.
- Alibaba Cloud OSS provides [atomic object operations](https://www.alibabacloud.com/help/en/oss/terms-2). A partial readback never confirms a batch. If only complete records are present, check the stored IDs and retry with the same IDs and content. If recovery reports `Incomplete journal data`, stop writers and verify the active segment. Restore a damaged segment from a verified backup that includes all acknowledged writes. The agent never truncates the log automatically.
- Automatic compaction failures emit a warning. Retry with `compact()` or wait for another rotation. If instances compete to publish, the first manifest append wins and others follow the new manifest. A backlog increases the number of segments to replay after restart.
- Treat the manifest, latest data snapshot and following segments as durable data. Missing or damaged required objects stop recovery. Protect them from manual changes, deletion and expiration. Allow memory for live rows, older versions referenced by the worker, serialized snapshots and indexes.
- Cleanup runs after publication. Failed cleanup, interrupted uploads, bucket versioning or older index caches can retain historical data. Logical deletion does not guarantee immediate physical erasure.
