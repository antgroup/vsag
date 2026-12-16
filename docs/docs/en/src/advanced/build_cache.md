# HGraph Build Cache

HGraph can export graph-neighbor information from one build and import it before a later
`Build()`. Vectors are matched by stable string source IDs, so unchanged data can warm-start from
the previous graph while new or changed data is refined normally.

This workflow is intended for recurring snapshot builds, such as rebuilding an index every day
from a mostly overlapping corpus. It is a build accelerator, not an index serialization format:
use the normal [Serialization](serialization.md) APIs to persist a searchable index.

## Requirements

- The index type must be HGraph.
- Every base dataset used in the workflow must set `Dataset::SourceID`.
- Source IDs must be stable and unique for the logical records you want to match across builds.
- Import the cache into a fresh, empty, compatible HGraph before calling `Build()`.
- Keep dimensions, metrics, and storage/quantization parameters compatible between builds.

The numeric label in `Dataset::Ids` may change between snapshots. Cache matching uses the
corresponding `SourceID` string instead.

Pass the complete current snapshot to each `Build()`. Records may be added, removed, or reordered;
retained records keep their stable Source IDs. Importing a cache supplies graph seeds, not vectors
from the previous snapshot.

## First build and cache export

Provide one source ID per vector when building the source index:

```cpp
std::vector<std::string> source_ids = load_stable_source_ids();

auto base = vsag::Dataset::Make();
base->NumElements(count)
    ->Dim(dim)
    ->Ids(ids.data())
    ->Float32Vectors(vectors.data())
    ->SourceID(source_ids.data())
    ->Owner(false);

auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
index->Build(base).value();

std::ofstream cache_out("hgraph.cache", std::ios::binary);
index->ExportCache(cache_out).value();
```

Keep the `std::string` array alive for the duration of `Build()`. The cache contains source-ID to
neighbor information used by a later build; it is not directly searchable.

## Warm-starting a later build

Create an empty compatible HGraph, import the previous cache, and then build with the new snapshot:

```cpp
auto next_index = vsag::Factory::CreateIndex("hgraph", build_params).value();

std::ifstream cache_in("hgraph.cache", std::ios::binary);
next_index->ImportCache(cache_in).value();

auto next_base = vsag::Dataset::Make();
next_base->NumElements(next_count)
    ->Dim(dim)
    ->Ids(next_ids.data())
    ->Float32Vectors(next_vectors.data())
    ->SourceID(next_source_ids.data())
    ->Owner(false);

next_index->Build(next_base).value();
```

`Build()` automatically takes the cache-assisted path after `ImportCache()`. Source IDs found in
both snapshots are warm-started from cached neighbors; unmatched records are treated as cache
misses and refined by the normal build path. Calling cache-assisted `Build()` without
`Dataset::SourceID` returns an invalid-argument error.

When cache misses exist, a final serial connectivity pass first scans the entry's reachable
component, then runs a fresh entry-point construction search for each miss that is still
unreachable. It looks for capacity in the reachable component, protecting its spanning tree
and entry backlinks while respecting the degree limit. Each successful join also traverses
the newly reachable component. A miss can remain unreachable if no safe backlink is found;
this pass does not guarantee full reachability. Temporary memory is proportional to the
snapshot's node count. Include the traversal and per-unreachable-miss searches when measuring
rebuild time and peak memory. Unchanged all-hit snapshots retain their warm-start fast path.

## Persisting source IDs with the index

Source-ID metadata is not included in HGraph serialization by default. Set
`persist_source_id: true` in `index_param` when a deserialized index must later call
`ExportCache()`:

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "ef_construction": 400,
        "persist_source_id": true
    }
}
```

This option adds source-ID metadata to the serialized index. It is unnecessary if cache export
always happens from the original in-memory build and the restored index never needs the source
mapping.

## Measuring cache reuse

After the warm-started build, call `GetStats()` and inspect:

| Field | Meaning |
| --- | --- |
| `build_cache_hit_rate` | Fraction of nodes warm-started from the imported cache |
| `build_cache_hit_nodes` | Matched node count |
| `build_cache_missed_nodes` | Nodes built without a matching cache entry |

A 100% hit rate can also occur when the current snapshot is a subset of the previous one: the
rate measures reuse of the current input, not retention of every old record.

When no imported cache participated in the last build, the statistics include a
`skipped_reason` instead. See [Index Analysis](../resources/analyze_index.md) for the rest of the
HGraph statistics.

## Limitations and operational guidance

- Import before `Build()`; cache-assisted build requires an empty index.
- A build cache is tied to compatible HGraph configuration and should be regenerated after
  incompatible parameter changes.
- `deduplicate_storage: true` cannot be combined with cache-assisted build.
- Validate recall and build time against a full rebuild before adopting the cache in production.
- Check stream-open and API return values. A cache file is separate from the searchable serialized
  index and should be versioned or replaced atomically with the snapshot that produced it.

API signatures are listed under [Index Cache](../api/index_class.md#cache-build-acceleration), and
the source-ID dataset field is documented on the [Dataset](../api/dataset.md) page.

### PiPNN reservoir cache

HGraph and Pyramid also support `ExportCache` / `ImportCache` with `graph_type: "pipnn"`.
Use the same API sequence as NSW: build with unique, nonempty `Dataset::SourceID` values,
export the cache, import it into a fresh index, and build the next snapshot. Pyramid matches
caches separately by hierarchy name and node path; routing overlays are rebuilt normally.

PiPNN exports a versioned reservoir snapshot (v3 compact framing, backward-compatible with v1/v2 imports) containing flat-buffered stable source IDs, 64-bit raw-input fingerprints (supporting FP32, FP16, and BF16), candidate IDs and BF16 distance keys, final adjacency with source-distance keys, and an optional RBC routing tree (`PiPNNRoute`) with leaf memberships. Input order and numeric labels
may change. Removed or modified candidates are discarded; new/modified sources and rows with
too few surviving candidates compute their leaf neighbors again. Reusable rows skip leaf Top-K;
missing rows use zero-copy SIMD or rectangular GEMM, update both candidate reservoirs, and bridge tight new micro-clusters to their nearest cached neighbor in shared leaves. Untouched valid adjacency
is reused directly (even when numeric `Dataset::Ids` are reordered). Changed rows can reuse a fixed-alpha pruning certificate; other rows are
pruned again. Cached reservoirs are materialized lazily via paged arenas when an incoming candidate needs them.
When all rows are eligible and there are no duplicate groups, PiPNN skips partitioning and leaf Top-K.
On a partial match, it reuses the routing tree if enough leaders survive. Rows that need fresh neighbors
are routed once, without keeping stale leaf memberships. Oversized leaves split at their current tree
depth. The first periodic refresh is staggered across eight partial updates. A leaf can refresh sooner
if fewer than 70% of its members survive. Only active leaves need new sketches.

Fixed-alpha builds with relaxed tie ordering can
reuse a row up to two candidates short of its usual threshold if at least eight candidates and three
incoming links from surviving rows remain. These rows count toward the 80% eligibility threshold.
On partial updates and shrinking subsets, this mode also
tries to reconnect regions unreachable from the first input row using spare reservoir edges, without
exceeding the degree limit. These two optimizations exclude adaptive pruning and reverse CNG.
Connectivity depends on the available candidates. Measure Recall and QPS on your workload, including
repeated updates, because warm construction is approximate.

Input data type, dimensions, metric, maximum degree, random projection signature and all PiPNN policy parameters must match. Missing/ambiguous
source IDs, incompatible policies, and legacy caches without a reservoir snapshot use cold
PiPNN construction. Fewer than 80% eligible rows in a graph also triggers graph-level cold fallback.
Duplicate-group graphs (`support_duplicate: true`) also use cold construction;
their grouped reservoirs are not exported in this version. Existing fused-storage cache API
restrictions still apply. Adaptive PiPNN pruning can reuse reservoirs when its policy matches;
all adaptive rows are pruned again because their thresholds depend on candidate counts. Fingerprints detect accidental content changes, not adversarial
collisions. Keep cache files within the same trusted boundary as index files.

The snapshot remains in memory after `Build` and consumes additional space proportional to the
number of points times `reservoir_size`. Large snapshot buffers use the index's supplied allocator.
`GetMemoryUsage()` includes retained snapshot capacity, and `GetMemoryUsageDetail()` exposes it as
`pipnn_build_cache`, including snapshots loaded by `ImportCache`. The component counts snapshot
objects, flat buffer capacities, and retained routing metadata; allocator metadata and process RSS are different
measurement scopes. Export captures a slim snapshot of the last PiPNN batch build (omitting the legacy NSW `source_ids_` /
`neighbors_` section to avoid duplicating graph data); later `Add` / `Remove` mutations are not
reflected in exported caches. Importing this slim PiPNN cache into a non-PiPNN index such as NSW
falls back cleanly with zero cache hits. Equal-distance BF16 neighbors use relaxed tie-order
validation by default when `Dataset::Ids` are reordered so graph rows remain reusable (without
promising edge-for-edge identity with a cold build). Normal index serialization does not retain these
reservoirs, even with `persist_source_id: true`: export the cache separately after construction.
A restored index without a retained reservoir exports legacy graph seeds and cold-builds PiPNN.
NSW-only caches retain their existing binary encoding. Readers predating this feature cannot read
the versioned v3 PiPNN payload. Unsupported versions, invalid offsets/targets and truncated payloads
are rejected without replacing a previously imported cache. Adjacency must reference its own candidate
row with matching distance keys; self-edges and duplicate graph targets are rejected on import.

`GetStats()` reports actual reused rows as `build_cache_hit_nodes` and their fraction as
`build_cache_hit_rate`. Pyramid additionally counts reuse per graph in `build_cache_hit_memberships`;
a vector reused in several graphs counts once in the node total. Recomputed graphs contribute
membership misses. `build_cache_restored_edges` counts directly restored graph edges, not reservoir
candidates; PiPNN graph reuse is reported separately as `pipnn_build.reused_graph_rows`, including
`pipnn_build.certificate_rows`. These are per-graph row counts in Pyramid. The transient
`pipnn_build.phase_seconds` object reports prepare, cache matching, partitioning, leaf calculation
and merge, graph writing and cache capture. It excludes index training, routing and stream I/O.

For HGraph with `pipnn_cng_reverse`, `cng_forward` measures forward pruning and `cng_reverse` measures proposal grouping, reverse insertion and full-row re-pruning. In this mode `graph` measures final publication. v3 snapshots persist both forward CNG edges and post-reverse final edges, so unaffected rows reuse their cached forward and final CNG adjacency directly (reflected in `reused_graph_rows`), while missing, touched, and reverse-invalidated rows re-run CNG locally.

Native FP16 and BF16 inputs are supported with the same `ExportCache` / `ImportCache` flow using 64-bit raw-byte fingerprints and dtype-scoped policies.
