<!-- vsag-doc
tier: 2
category: api
status: specialized
languages: typescript
-->

# Node.js / TypeScript (vsag)

The `vsag` npm package wraps VSAG through a C++17 Node-API v8 native addon (`vsag_node.node`) paired with TypeScript declarations (`dist/index.d.ts`). It exposes dense `float32` index construction, k-NN and range search, distance-by-ID calculation, binary snapshot persistence, and logger level controls for Node.js 16+ applications.

| Item | Details |
| --- | --- |
| Package | `npm install vsag` |
| Tier / Status | Tier 2 — Specialized Node.js / TypeScript binding |
| Runtime & ABI | Node.js `>= 16.0.0`, Node-API v8 (`node-addon-api` `^7.0.0`) |
| Module & types | CommonJS (`dist/index.js`) with ES2020 TypeScript declarations (`dist/index.d.ts`, TypeScript `^5.0.0`) |
| Vector inputs | Dense `float32` (`Float32Array`) with signed 64-bit integer IDs (`BigInt64Array`) |
| Persistence | Native binary stream format via `save(filename)` and `load(filename)` (interoperable with C++ and `pyvsag`) |
| Related | [Installation](../guide/installation.md), [C++ API Reference](./), [Python (`pyvsag`)](../guide/pyvsag.md) |

## Installation and building from source

### Install from npm

```bash
npm install vsag
```

### Build from a VSAG git checkout

Building the native addon locally requires Node.js 16+, npm, CMake 3.18+, and the VSAG C++ toolchain dependencies (see [Installation](../guide/installation.md)).

1. Install the package development dependencies (`cmake-js`, `node-addon-api`, `typescript`) declared in `typescript/package.json`:

   ```bash
   npm --prefix typescript install
   ```

2. Build the `vsag_node` CMake target (`ENABLE_NODE_BINDS=ON`) from the repository root, place `vsag_node.node` under `typescript/build/Release/` (where `typescript/dist/index.js` loads `../build/Release/vsag_node.node`), and compile the TypeScript wrapper:

   ```bash
   cmake -S . -B build-node -DCMAKE_BUILD_TYPE=Release -DENABLE_NODE_BINDS=ON
   cmake --build build-node --target vsag_node --parallel 6
   mkdir -p typescript/build/Release
   cp build-node/vsag_node.node typescript/build/Release/vsag_node.node
   npm --prefix typescript run build:ts
   ```

   Alternatively, run `cmake-js` against the root `CMakeLists.txt` directly:

   ```bash
   npx --prefix typescript cmake-js compile --directory . --out typescript/build --CDENABLE_NODE_BINDS=ON
   npm --prefix typescript run build:ts
   ```

Scripts defined in `typescript/package.json`:

| Script | Command | Purpose |
| --- | --- | --- |
| `build:native` | `cmake-js compile --CDENABLE_NODE_BINDS=ON` | Compiles the `vsag_node.node` native addon via `cmake-js`. |
| `build:ts` | `tsc` | Compiles TypeScript wrapper sources into `typescript/dist/` (`index.js` and `index.d.ts`). |
| `build` | `npm run build:native && npm run build:ts` | Runs native compilation followed by TypeScript compilation. |
| `clean` | `cmake-js clean && rm -rf dist` | Removes native build artifacts and `typescript/dist/`. |

### Running TypeScript examples

Execute `examples/typescript/103_index_hgraph.ts` directly with `ts-node`, or compile to CommonJS JavaScript first:

```bash
npx ts-node examples/typescript/103_index_hgraph.ts

# Or compile with tsc and run under Node.js:
npx tsc examples/typescript/103_index_hgraph.ts \
    --target es2020 --module commonjs --esModuleInterop
node examples/typescript/103_index_hgraph.js
```

## Minimal working example

The following self-contained program extends [`examples/typescript/103_index_hgraph.ts`](https://github.com/antgroup/vsag/blob/main/examples/typescript/103_index_hgraph.ts) (which runs `build`, `knnSearch`, `save`, `load`, and `getNumElements`) by also enabling `setLoggerInfo` and computing candidate distances with `calcDistancesById`:

```typescript
import { Index, SearchResult, setLoggerInfo } from "vsag";

function main(): void {
    setLoggerInfo();

    const numVectors = 1000;
    const dim = 128;
    const ids = new BigInt64Array(numVectors);
    const vectors = new Float32Array(numVectors * dim);

    for (let i = 0; i < numVectors; i++) {
        ids[i] = BigInt(i);
    }
    for (let i = 0; i < numVectors * dim; i++) {
        vectors[i] = Math.random();
    }

    const indexParams = JSON.stringify({
        dtype: "float32",
        metric_type: "l2",
        dim,
        index_param: {
            base_quantization_type: "fp32",
            max_degree: 16,
            ef_construction: 100,
            alpha: 1.2,
        },
    });

    const index = new Index("hgraph", indexParams);
    index.build(vectors, ids, numVectors, dim);

    const queryVector = new Float32Array(dim);
    for (let i = 0; i < dim; i++) {
        queryVector[i] = Math.random();
    }

    const searchParams = JSON.stringify({ hgraph: { ef_search: 100 } });
    const topk = 10;
    const result: SearchResult = index.knnSearch(queryVector, topk, searchParams);

    for (let i = 0; i < result.ids.length; i++) {
        console.log(`${result.ids[i]}: ${result.distances[i]}`);
    }

    const candidateIds = new BigInt64Array([0n, 1n, 99999n]);
    const exactOrQuantDists = index.calcDistancesById(queryVector, candidateIds);
    console.log("Missing ID is NaN:", Number.isNaN(exactOrQuantDists[2]));

    const filename = "/tmp/103_index_hgraph_ts.index";
    index.save(filename);

    const reloaded = new Index("hgraph", indexParams);
    reloaded.load(filename);
    console.log(`After load, index contains: ${reloaded.getNumElements()} elements`);
}

main();
```

## API reference

### Exported interfaces

```typescript
export interface SearchResult {
    ids: BigInt64Array;
    distances: Float32Array;
}

export interface MinMaxId {
    minId: number;
    maxId: number;
}
```

| Interface | Fields | Description |
| --- | --- | --- |
| `SearchResult` | `ids: BigInt64Array`, `distances: Float32Array` | Matched neighbor IDs and distances ordered nearest-first, sized to the actual hit count (`<= k` for `knnSearch`). |
| `MinMaxId` | `minId: number`, `maxId: number` | Minimum and maximum active IDs, or `{ minId: -1, maxId: -1 }` when empty or unsupported. |

### `Index` class

| Signature | Returns | Description |
| --- | --- | --- |
| `new Index(name: string, parameters: string)` | `Index` | Creates a native index via `vsag::Factory::CreateIndex(name, parameters)`. Both arguments must be strings. |
| `build(vectors: Float32Array, ids: BigInt64Array, numElements: number, dim: number)` | `void` | Builds the index from a flat row-major `Float32Array` (`numElements * dim`) and `numElements` IDs. |
| `add(vectors: Float32Array, ids: BigInt64Array, numElements: number, dim: number)` | `void` | Dynamically inserts `numElements` dense `float32` vectors and matching 64-bit IDs. |
| `remove(ids: BigInt64Array)` | `number` | Removes the specified IDs and returns the removed count (`0` if none removed or unsupported). |
| `knnSearch(vector: Float32Array, k: number, parameters: string)` | `SearchResult` | Searches `k` nearest neighbors for one dense `float32` query vector (`vector.length` elements). |
| `rangeSearch(vector: Float32Array, threshold: number, parameters: string)` | `SearchResult` | Returns all neighbors within distance `threshold` of one dense `float32` query vector. |
| `calcDistancesById(query: Float32Array, ids: BigInt64Array)` | `Float32Array` | Computes distances from one dense `float32` query to each ID in `ids` (`NaN` for missing or deleted IDs). |
| `calDistanceById(query: Float32Array, ids: BigInt64Array)` | `Float32Array` | Legacy alias forwarding directly to `calcDistancesById(query, ids)`. |
| `save(filename: string)` | `void` | Serializes the index to `filename` in native VSAG binary stream format. |
| `load(filename: string)` | `void` | Deserializes `filename` into an `Index` constructed with identical `name` and `parameters`. |
| `getNumElements()` | `number` | Returns the current number of stored elements. |
| `getMemoryUsage()` | `number` | Returns the current index memory footprint in bytes. |
| `checkIdExist(id: number)` | `boolean` | Returns `true` if `id` currently exists in the index, `false` otherwise. |
| `getMinMaxId()` | `MinMaxId` | Returns `{ minId, maxId }`, or `{ minId: -1, maxId: -1 }` on empty or unsupported indexes. |

### Module-level logging functions

| Signature | Returns | Description |
| --- | --- | --- |
| `setLoggerOff()` | `void` | Disables all native VSAG logger output (`Logger::Level::kOFF`). |
| `setLoggerInfo()` | `void` | Sets the native VSAG logger threshold to `INFO`. |
| `setLoggerDebug()` | `void` | Sets the native VSAG logger threshold to `DEBUG`. |

### Input, ID, and error contracts

- **JSON string parameters:** Unlike `pyvsag`, `new Index`, `knnSearch`, and `rangeSearch` require `parameters` to be a serialized JSON `string` (`JSON.stringify(...)`). Passing a plain JavaScript object throws `TypeError`.
- **Exact TypedArray types and views:** `calcDistancesById` (and `calDistanceById`) strictly checks `Float32Array` for `query` and `BigInt64Array` for `ids` (passing `Float64Array`, `Int32Array`, `BigUint64Array`, or plain arrays throws `TypeError`). TypedArray `.subarray(...)` views with non-zero byte offsets are supported.
- **64-bit IDs vs JavaScript `number`:** `build`, `add`, `remove`, `knnSearch`, `rangeSearch`, and `calcDistancesById` exchange full 64-bit signed integer IDs via `BigInt64Array`. However, `checkIdExist(id: number)` and `getMinMaxId()` use JavaScript IEEE-754 `number`, which represents integers exactly only within `±Number.MAX_SAFE_INTEGER` (`±(2^53 - 1)`).
- **Error signaling:**
  - `new Index(...)` throws `Error` with `"error type: UNSUPPORTED_INDEX"`, `"error type: INVALID_ARGUMENT"`, or `"error type: unexpectedError"`.
  - `build`, `add`, `knnSearch`, `save`, `load`, and `calcDistancesById` throw `Error` when the underlying C++ operation fails (for example, an empty query or wrong query dimension in `calcDistancesById`).
  - Missing or deleted candidate IDs in `calcDistancesById` are not errors; their distance slot is set to `NaN` (check with `Number.isNaN`).
  - `rangeSearch` currently returns empty `{ ids: BigInt64Array(0), distances: Float32Array(0) }` both when zero neighbors match and when the underlying C++ `RangeSearch` call returns an error.

## Limitations compared with C++ and Python

The Node.js binding covers dense `float32` workflows and intentionally exposes a smaller surface than the [C++ API](./) and [Python (`pyvsag`)](../guide/pyvsag.md):

| Capability | C++ API | Python (`pyvsag`) | Node.js / TypeScript (`vsag`) |
| --- | --- | --- | --- |
| Dense `float32` build, add, remove, search, save/load | Supported | Supported | Supported |
| `float16`, `bfloat16`, and `int8` vector inputs | Supported | `float16`, `bfloat16` (`uint16` bits) | Not exposed (`Float32Array` only) |
| Bit-packed `binary` vector inputs | Supported | `binary` (`uint8` rows) | Not exposed (`Float32Array` only) |
| Sparse CSR vectors (`sindi_v2` / `sindi`) | Supported | Supported | Not exposed |
| Multi-vector datasets (`simq` / `warp`) | Supported | Not exposed | Not exposed |
| ID filters, attribute filters, extra info, iterators | Supported | Not exposed | Not exposed |
| Separate `Train`, in-place `Update*`, `Merge`, `Tune` | Supported | Not exposed | Not exposed |
| Failed-ID lists returned by `build` / `add` | Supported | Supported (`list[int]`) | Not exposed (`void`; throws on total failure) |
| Search statistics, `get_stats`, `analyze`, `from_file` | Supported | Supported | Not exposed |

Operational caveat for Node.js services:

- **Synchronous event-loop calls:** All `Index` methods run synchronously on the calling Node.js thread (while VSAG's internal OpenMP threads parallelize graph build or batch operations where supported). Offload large `build`, `load`, or high-QPS search loops to Node.js `worker_threads` when sharing a process with latency-sensitive HTTP handlers.

## Next steps

- [5-Minute Quickstart](../guide/quickstart.md) and [Dense Vector Search](../scenarios/dense_search.md) — choose Tier 1 `hgraph` and `ivf` JSON parameters.
- [HGraph](../indexes/hgraph.md) and [Index Overview](../indexes/) — inspect build and search JSON fields accepted by `new Index` and `knnSearch`.
- [Persistence and Serialization](../scenarios/persistence.md) — share binary index files across C++, Python, and Node.js processes.
- [C++ API Reference](./), [Python (`pyvsag`)](../guide/pyvsag.md), and [C API](../guide/c_api.md) — access sparse, filtered, multi-vector, or asynchronous host integrations.
