# HGraph MCI Companion

HGraph can optionally build an MCI (Maximal Clique Index) companion for filtered KNN
search. The companion stores clique metadata beside the HGraph index and shares HGraph's
vector storage. It is not a standalone index type: create the index as `hgraph`, not `mci`.

Use this feature when filtered search is the main workload and the filter keeps only a
small fraction of vectors. HGraph chooses between normal graph traversal and the MCI
companion by comparing `Filter::ValidRatio()` with a threshold.

## Build Configuration

MCI build parameters are flat fields in `index_param`. Set `use_mci` to true or specify
an MCI build parameter to enable the companion. If `mci_clique_retirement_interval` is
the only MCI option, a positive value enables MCI. With zero or the field omitted,
HGraph uses its ordinary graph. The `mci_knng_source`
parameter selects whether clique construction derives its KNN graph from the completed
HGraph bottom graph or builds a dedicated ODescent graph:

```json
{
  "dtype": "float32",
  "metric_type": "l2",
  "dim": 128,
  "index_param": {
    "base_quantization_type": "fp32",
    "max_degree": 32,
    "ef_construction": 400,
    "mci_mcs": 200,
    "mci_clique_max": 50,
    "mci_alpha": 1.2,
    "mci_knng_source": "odescent"
  }
}
```

The default source is `hgraph`, which preserves the existing behavior. Set the source to
`odescent` to build the MCI KNN graph directly from the stored vectors. An internally configured
external KNN graph path takes precedence over this selector.

Both the float fast path and the generic full-build path share a final coverage pass.
Any node still uncovered after clique enumeration is placed in a fallback clique with graph
neighbors (or a singleton when none are available). This pass relaxes clique distance constraints,
preserves the seed under the clique-size cap, and counts only stored memberships.

| Parameter | Purpose |
| --- | --- |
| `use_mci` | Enables MCI with default build parameters when set to `true`. |
| `mci_mcs` | Candidate neighbor count used when constructing cliques. |
| `mci_knng_source` | KNN graph source: `hgraph` (default) or `odescent`. |
| `mci_clique_max` | Minimum size of a maximal clique the full build must keep. Cliques are stored in full, so this is a lower bound, not a cap. |
| `mci_alpha` | Clique construction expansion factor. |

### Incremental Maintenance Parameters

These parameters also belong in `index_param`. They control ADD and survivor repair after deletion.
Repair shares multi-row ADD's existing-clique join and new-clique construction routines; it does not
reinsert the existing vector into HGraph.

Degree is the size of the deduplicated union of other live members of all effective cliques
covering the current point. It is neither HGraph out-degree nor the point's clique-membership count.
The degree stopping target is:

```cpp
target = N <= 1 ? 0 :
    min(N - 1,
        max(mci_incremental_degree_min,
            min(N / mci_incremental_degree_n_divisor,
                mcs / mci_incremental_degree_mcs_divisor)));
```

`N` is the current live vector count, including the completed HGraph insertion batch but excluding
marked removals; `mcs` means `mci_mcs`. Integer division rounds down. This is a stopping target,
not a guaranteed minimum degree or a hard cap: joining a whole clique can overshoot it,
and exhausted candidates or stalled construction can stop below it.

Migration warning: `mci_incremental_added_mct` is no longer supported. Remove this old
clique-count setting from `index_param` and configure `mci_incremental_degree_min`,
`mci_incremental_degree_n_divisor`, and `mci_incremental_degree_mcs_divisor` instead.
The old key is **not** ignored: the HGraph parameter mapper has no branch for it, so leaving it
in the JSON fails the build with `invalid config param: mci_incremental_added_mct`. Remove it and
set the new degree keys instead. There is no equivalent one-to-one mapping
because overlapping cliques contribute different numbers of unique neighbors. Recheck recall
and mutation cost, and rebuild old snapshots with the new configuration rather than assuming
that a removed parameter provides snapshot compatibility.

The default MCS divisor `2` limits the adaptive term to half the KNN candidate budget before
the floor is applied; it does not cap the final target at half a clique size. MCS defaults to
`200` and is distinct from `mci_clique_max`. If `mcs=32` and the floor is `50`, the target is
`min(N-1, 50)` for every N, not `max(50, N/10000)`. This is a tuning heuristic, not a guarantee
that half the candidates become neighbors; the floor can dominate and a whole-clique join
can exceed the target.

| Parameter | Default and range | Meaning |
| --- | --- | --- |
| `mci_clique_retirement_interval` | Nonnegative integer, default `0` (off). | Check for redundant whole cliques after a single-row Add brings the physical row count to a multiple of the interval. |
| `mci_incremental_join_ratio_threshold` | Default `0.6`; range `[0, 1]`. | Overlap threshold for joining an existing clique: the number of its live members present in the point's KNN candidates, divided by its live member count. For a 10-member clique with 6 members in the candidates, the ratio is `0.6`: threshold `0.6` qualifies, whereas `0.7` does not. The clique must also have room and add new neighbors. This ratio does not revalidate distance constraints against every member. Lowering the threshold relaxes joining; raising it is stricter and may leave more degree deficits for new-clique construction. Compare `0.5 / 0.6 / 0.7` while measuring recall, ADD time, and total memberships. |
| `mci_incremental_degree_min` | Default `50`; positive integer. | Floor in the degree-target formula, still capped at `N-1`. At `N=10000, mcs=200`, the default target is `50`; setting the floor to `70` makes the target `70`. At `N≈3m, mcs=200`, both floors produce target `100`. If many points have low degree, try a higher floor and verify recall; a lower floor can reduce maintenance needed to reach the target but may reduce search connectivity. First check whether the floor actually determines the target. |
| `mci_incremental_degree_n_divisor` | Default `10000`; positive integer. | Controls the size-dependent term `N / divisor`. At `N=800000, mcs=200, degree_min=50`, the default target is `80`. Changing the divisor to `20000` makes this term `40`, so the floor sets the final target to `50`. A smaller divisor raises the size-dependent term; a larger divisor lowers it. Use it to adjust how the target grows with the dataset, noting that the floor or MCS term can make a change ineffective. |
| `mci_incremental_degree_mcs_divisor` | Default `2`; positive integer. | Controls `mcs / divisor`, which is combined with the size-dependent term before applying the floor. At `N≈3m, mcs=200, degree_min=50`, divisor `2` gives target `100`; divisor `4` gives target `50`. A smaller divisor can raise the target and a larger one can lower it, subject to the other terms. This parameter does not change the number of KNN candidates; change `mci_mcs` to change that candidate budget. |
| `mci_incremental_clique_max` | Default `50`, integer at least `2`. | With retirement enabled, single-row Add uses this as the initial clique threshold and may expand a clique beyond it. For multi-row Add, deletion repair and the default single-row path it caps both new cliques and joins. At the default cap, a 49-member clique can grow to 50. |
| `mci_delete_clique_size_threshold` | Default `30`; positive integer. | Retire a clique affected by the deletion batch only if its remaining live member count after the entire batch is strictly below the threshold: 29 is retired, 30 is retained by default. Retirement removes the clique and its memberships, not surviving vectors; unrelated small cliques are not scanned for retirement. This is not a construction size cap. A higher threshold expands retirement and may increase repair cost and structural change; a lower threshold retains more small cliques. Start at `30` and adjust in steps of `10`, comparing retired cliques, repair counts, deletion time, and recall rather than assuming higher is better. If a construction size cap is below this threshold, every affected clique of that size is retired; evaluate the settings together. |
| `mci_delete_node_mct_threshold` | Default `3`; positive integer. | Selects surviving members of retired cliques whose projected effective clique count is strictly below the threshold. Counts exclude all cliques retiring in the batch, and repair candidates are deduplicated. By default, projected counts 0, 1, and 2 qualify; 3 does not. This counts cliques, not unique neighbors. Raising the threshold expands the candidate set; lowering it narrows the set. Value `1` selects only candidates projected to lose all clique coverage. Compare `3 → 4 → 5 → 6` for repair cost and query quality. Coverage is checked again before repair, so selection does not guarantee creation of a new clique. |

These tuning directions follow the implementation; they are not validated optimal settings.
Keep dataset stages, mutation IDs, ground truth, and other settings fixed while changing one
parameter at a time. Compare quality, throughput, mutation time, and memory together.
For example, at `N≈3m, mcs=100, degree_min=50`, the default target is `50`; changing only the
live-count divisor leaves it unchanged whenever the size-dependent term remains at least 50.
Explicit settings override defaults, and loading an existing index requires matching its stored
parameters. Historical experiments using retirement threshold 3 do not measure the current default 30.

## Search Configuration

Search parameters live under the `hgraph` search object:

```json
{
    "hgraph": {
      "ef_search": 120,
      "use_mci": true,
      "mci_seed_ratio": 0.1,
      "hgraph_valid_ratio_threshold": 0.2
    }
}
```

`use_mci` defaults to true for search and can be set to false to disable MCI for a single
query. `hgraph_valid_ratio_threshold` is the search routing threshold: use MCI when
`ValidRatio()` is below this value; otherwise use HGraph. The default is `0.05`.

The seed count is
`ceil(sqrt(current_vector_count) * mci_seed_ratio)`, with a minimum of one seed.
`mci_seed_ratio` defaults to `0.1` and must be finite and non-negative. The resulting
seed count is capped at the number of points that satisfy the filter.

`mci_seed_coverage` raises that budget to `ceil(mci_seed_coverage * valid_count)` whenever the
target fits into `mci_seed_max_count` and does not exceed the vector count; otherwise the
coverage term is dropped entirely rather than truncated. `mci_seed_coverage` defaults to `1.0`
and `mci_seed_max_count` to `32768` (`0` means unlimited). The budget never drops below one, so
seeding cannot be disabled completely -- set both terms to `0` to leave a single seed.

Because that term is dropped rather than clamped, `mci_seed_coverage` has no effect once the
valid set exceeds `mci_seed_max_count`: for those (wide-filter) queries the budget silently
falls back to the `ceil(sqrt(N) * mci_seed_ratio)` floor. Raising the cap is what extends the
exact-seeding regime, at the cost of a larger seed phase. The default of `32768` keeps that
enumeration cheap in absolute terms -- 32768 inner ids are 128 KiB and therefore stay in cache --
so the saturated skip stays a win instead of turning a wide predicate into a scan-sized seed
phase.

For the pure MCI route, a certified complete, sorted, unique seed list is validated before
scoring. With static CSR and no timeout, it rechecks the user predicate when required and checks
the pinned deletion view, then uses the same batched scoring code as ordinary traversal. Both
contiguous FP32 and non-contiguous storage are supported; a bitmap is optional. This path keeps
the ordinary locking policy and does not require `search_no_lock=true`. It creates no visited
marks or expansion frontier. Failed validation falls back to ordinary traversal with its full
candidate budget. Clique marks and packed filters are initialized only if expansion is needed.

When no duplicate-aware or conjugate-search candidate retention is required, the complete-seed
path keeps only the requested `k` results; otherwise it preserves the larger candidate budget.
Equal-distance ties may select different equivalent IDs. Seed budgets, distance precision,
timeout behavior and serialized indexes remain unchanged. Fully covered lists are enumerated
directly instead of applying the general strided sampling formula.

The companion needs a `Filter` object with a meaningful `ValidRatio()` hint. Bitset and
function filters are accepted, but a custom `Filter` gives the search planner better
selectivity information.

## Dynamic Neighbor Traversal

`use_hybrid_traversal` (default `false`) replaces the either/or routing above with a single
traversal that handles both neighbor sources of every expanded vector in one pass:

- the sparse HGraph neighbors are scored first and pushed into the candidate heap, so the
  search subgraph stays connected regardless of selectivity;
- the clique members of the same vector are scored predicate-first, and that part is cut short
  by a virtual-overhead budget.

The budget stops the clique part once
`considered * (hybrid_filter_cost_ratio + local_selectivity)` reaches `hybrid_vob`, where
`hybrid_filter_cost_ratio` is `O_filter / O_dist` (the cost of one predicate filtering relative
to one distance computation) and `local_selectivity` is the running predicate hit rate of the
current neighbor traversal. A non-positive `hybrid_vob` disables the early stop. The two
parameters default to `0.0` and `1.0`, and `hybrid_vob` is expressed in units of `O_dist`.

```json
{
    "hgraph": {
      "ef_search": 600,
      "use_hybrid_traversal": true,
      "hybrid_vob": 32.0,
      "mci_seed_ratio": 1.0,
      "mci_seed_coverage": 1.0
    }
}
```

The traversal is seeded from the predicate's valid set using the same budget and samplers as
the MCI route, so the two can be compared without the seed strategy confounding the result.
When that budget ends up covering every valid point, all valid distances are already known and
the traversal answers from the seeds directly; the expansion is skipped because it is provably
redundant, not as an approximation. `GetStatistics()` reports the behavior through
`mci_hybrid_route` (`"hybrid"` when the traversal ran), `hybrid_seed_budget`,
`hybrid_seeded_entries`, `hybrid_expansion_skipped`, `hybrid_expanded_nodes`,
`hybrid_mci_members_considered`, `hybrid_dist_computations` and `hybrid_mci_stopped_early`.

## Code Map and Maintenance

Paths below are relative to the repository root.

| File | Entry points / responsibility |
| --- | --- |
| `include/vsag/index.h`, `src/index/index_impl.h` | Public Build/Add/Remove/Search and error wrapping |
| `src/algorithm/hgraph/hgraph_build.cpp` | `Add` → `add_impl`: insert into HGraph, then maintain MCI for successful insertions |
| `src/algorithm/hgraph/hgraph_mci.cpp` | Full construction, `search_mci_knn`, `incremental_update_mci_clique`, `repair_mci_clique`, `force_remove_with_mci`, `maybe_compact_mci` |
| `src/algorithm/mci/mci_local_builder.h` | Shared local graph construction, maximal-clique enumeration/selection and alpha policy for Build and incremental construction |
| `src/algorithm/hgraph/hgraph_modify.cpp` | Removal dispatch, graph repair, tail-slot moves, shrinking |
| `src/datacell/clique_datacell.{h,cpp}` | Bidirectional CSR, delta, deletion snapshots, retirement, remapping, Flush |
| `src/impl/searcher/mci_searcher.cpp` | `search_clique_view`: base CSR + delta + deletion markers |
| `src/impl/label_table/label_table.{h,cpp}` | External-label mapping and a deletion-set read view pinned once per query |
| `src/algorithm/hgraph/hgraph_parameter.{h,cpp}`, `hgraph_param_mapping.cpp` | Defaults, validation, external JSON mapping |
| `src/algorithm/hgraph/hgraph_serialize.cpp` | Format version and restoration |
| `src/analyzer/hgraph_analyzer.cpp` | Coverage, clique sizes, memberships, memory |

The base has `clique → nodes` and `node → cliques` CSR. ADD and deletion repair share:

| Field | Contents |
| --- | --- |
| `delta_cliques_` | Complete membership of new cliques |
| `delta_clique_extra_` | Members appended to base cliques |
| `delta_node_to_cids_` | Incremental node-to-clique relationships |

Node-deletion and clique-retirement markers are separate. Flush merges delta into CSR,
preserves vector inner IDs, and may renumber cliques. FORCE_REMOVE also moves vector inner IDs.

The default Add path, multi-row Add and deletion repair share the following steps. Enabling
whole-clique retirement selects a separate local clique builder for single-row Add.

1. Insert an ADD batch into HGraph, then maintain the successful points: each chunk is planned
   in parallel and merged in inner-ID order by a single thread, and every row still follows the
   rules in steps 2-3. `search_mci_knn` calls HGraph `KnnSearch` with `use_mci=false`, not MCI search.
2. Target `min(mci_mcs, visible_total - 1)` neighbors. Internal ef is `max(query_k, 100)`,
   not benchmark ef=320. Remove self, deleted, and out-of-range points; enlarge the request if needed.
3. Try existing cliques with `|KNN ∩ C| / |C| >= join_ratio` and room below the incremental cap,
   stopping at the unique-neighbor degree target rather than a clique-count limit. If degree remains
   below target, invoke the same local clique builder as full Build on not-yet-adjacent KNN candidates,
   repeating until the target is reached, candidates run out, or progress stops. Empty candidates
   yield a singleton. Incremental construction no longer stops alpha expansion at two members.
4. Deletion retires only affected cliques whose surviving size is **less than** `delete_size`.
   Select surviving members whose projected effective coverage is **less than** `delete_mct`;
   recheck coverage before repairing.
5. Pure-FP32 repair reads/decodes the existing point and uses the shared candidate/join/build path.
   It does not insert the vector again through public ADD. ADD sees its insertion prefix;
   repair can see the whole current HGraph.

The ADD clique-count limit has been removed; `delete_mct` still triggers repair.
The degree target is `max(mci_incremental_degree_min, min(N/10000, mcs/2))`, with zero for N≤1 and otherwise
capped at N-1; integer division rounds down. N counts live vectors including the completed graph
insertion batch. The floor defaults to 50, so at N=10000 and mcs=200 the target is 50.
Whole-clique joins may overshoot;
candidate exhaustion or lack of progress can stop below target. Non-FP32 repair retains pair-distance
candidate generation; FP32 findings do not establish RaBitQ behavior.

| Operation | Vector storage | MCI work | Persistence |
| --- | --- | --- | --- |
| MARK_REMOVE, default | Retain physical slots | Retire small cliques, repair under-covered points into delta | None |
| FORCE_REMOVE | Move tail points into holes; reduce slots and attempt shrinking | Snapshot, remap, repair, automatic Flush | None |
| Internal automatic compaction | No vector deletion/movement | Merge delta, remove retired memberships, rebuild CSR | None |

By default, Add and MARK_REMOVE share a counter for every 100 successful vector mutations.
A serial Add checks per point and a parallel batch checks after a chunk merges. MARK_REMOVE
checks after repairing the batch. With a positive retirement interval, a single-row Add uses
its own checkpoints. Incremental changes remain searchable before compaction.

MCI mutations share a serialization mutex. Physical moves and final shrinking hold exclusive
force-remove protection. Repair releases that lock so internal HGraph queries can acquire read
locks; MCI is unpublished and external searches may fall back to HGraph. Queries are not
necessarily blocked for the entire operation. Mutations are not transactionally rolled back.

## Benchmark Profile and C++ Integration

Pass this JSON string to `Factory::CreateIndex("hgraph", config_json)`. MCI build keys are flat
under `index_param`, not in a nested `mci` object. This is the Codefilter benchmark profile,
not the defaults for every library option.

```json
{
  "dtype": "float32",
  "metric_type": "cosine",
  "dim": 384,
  "index_param": {
    "base_quantization_type": "fp32",
    "base_io_type": "memory_io",
    "graph_type": "nsw",
    "max_degree": 32,
    "ef_construction": 200,
    "build_thread_count": 16,
    "support_force_remove": true,
    "use_mci": true,
    "mci_knng_source": "hgraph",
    "mci_mcs": 200,
    "mci_clique_max": 50,
    "mci_alpha": 1.2,
    "mci_incremental_join_ratio_threshold": 0.6,
    "mci_incremental_degree_min": 50,
    "mci_incremental_degree_n_divisor": 10000,
    "mci_incremental_degree_mcs_divisor": 2,
    "mci_incremental_clique_max": 50,
    "mci_delete_clique_size_threshold": 30,
    "mci_delete_node_mct_threshold": 3
  }
}
```

Enable `support_force_remove` at creation. MCI physical removal requires flat graph storage,
enables reverse edges, and rejects incompatible deduplication, duplicate-group, or attribute storage.

| Parameter | Library default | Benchmark CLI / meaning |
| --- | ---: | --- |
| `mci_mcs` | 200 | `--mci-mcs`; benchmark default 50, candidate count |
| `mci_clique_max` | 50 | `--mci-clique-max`; full-build clique cap |
| `mci_alpha` | 1.2 | `--mci-alpha`; expansion coefficient |
| `mci_incremental_join_ratio_threshold` | 0.6 | `--mci-incremental-join-ratio-threshold`; [0,1] |
| `mci_clique_retirement_interval` | 0 | Physical row interval for whole-clique retirement after single-row Add |
| `mci_incremental_degree_min` | 50 | Positive degree-target floor; serialized with the index |
| `mci_incremental_degree_n_divisor` | 10000 | Positive live-count divisor for the degree target |
| `mci_incremental_degree_mcs_divisor` | 2 | Positive MCS divisor for the degree target |
| `mci_incremental_clique_max` | 50 | `--mci-incremental-clique-max`; at least 2; benchmark inherits the full-build cap when omitted |
| `mci_delete_clique_size_threshold` | 30 | Positive; retire affected cliques with fewer than 30 live members by default, retain those with exactly 30 |
| `mci_delete_node_mct_threshold` | 3 | `--mci-delete-node-mct-threshold`; positive, strict less-than repair |

For example, `delete_size=4` considers affected cliques with 0–3 survivors, not all cliques
containing a deleted point. Increasing `delete_mct` alone may do nothing if no small clique retires.

Search JSON uses `hgraph`, not `index_param`:

```json
{
  "hgraph": {
    "ef_search": 320,
    "use_mci": true,
    "mci_seed_ratio": 0.1,
    "hgraph_valid_ratio_threshold": 1.0
  }
}
```

The library's route threshold defaults to **0.05**, while this profile and benchmark use **1.0**.
Filtered queries with selectivity below the threshold may use MCI; routing is not guaranteed.
Supply an actual filter with accurate `ValidRatio()`, not an artificially low estimate.
Set query `use_mci=false` for an ordinary-HGraph comparison on the same index.

The following integration fragment assumes JSON strings above, caller-prepared `base`, `added`,
and `query` Datasets, a `filter`, and an external-label vector `removed_labels`.
Include VSAG and standard exception headers. Keep non-owned Dataset buffers alive during calls.

```cpp
auto created = vsag::Factory::CreateIndex("hgraph", config_json);
if (!created.has_value()) {
    throw std::runtime_error(created.error().message);
}
auto index = created.value();
auto check = [](const auto& result) {
    if (!result.has_value()) {
        throw std::runtime_error(result.error().message);
    }
};
auto built = index->Build(base);
check(built);
if (!built.value().empty()) {
    throw std::runtime_error("some initial vectors were not inserted");
}
auto removed = index->Remove(removed_labels, vsag::RemoveMode::FORCE_REMOVE);
check(removed);
auto appended = index->Add(added);
check(appended);
if (!appended.value().empty()) {
    throw std::runtime_error("some added vectors were not inserted");
}
// MCI compaction is automatic; no public Flush call is required or available.
auto result = index->KnnSearch(query, 10, search_json, filter);
check(result);
```

Build/Add also return failed-insertion labels: checking only `expected` is insufficient.
`removed.value()` is the actual removal count. MARK_REMOVE retains physical slots.
Compaction is automatic, including at the end of FORCE_REMOVE; it does not serialize.
Remove accepts external labels, not inner slots; do not retain internal node/clique IDs across compaction.
See `examples/cpp/324_feature_hgraph_mci_companion.cpp` for Dataset and Filter construction.

## Add, Delete, Serialize, and Stats

`HGraph::Add()` first inserts the HGraph batch, then updates MCI for the successfully inserted
rows. The default path tries to join existing cliques before creating more to meet the degree target.

Parallel batch Add works in chunks. Inside a chunk the candidate KNN, the clique JOIN proposals and the
local clique construction of every row are planned in parallel against one frozen read view, and a
single thread then merges the plans in inner-ID order and applies them. Per-row coverage and the
degree target do not depend on the planning order, but the candidate KNN comes from concurrent
graph search, so as in the full parallel build the resulting clique structure may depend on the
thread count and on scheduling.

Prefer `Build()` when the initial data is available in bulk. To ingest a stream from an empty
index, create the HGraph and call `Add()` with a one-row dataset for each vector.

When the default ADD path needs a new clique, it shares the local graph, maximal-clique enumeration and selection
core with full `BuildMCICliques`. The incremental size cap determines the local size threshold;
it no longer accepts two members as the alpha-expansion stopping criterion. JOIN and construction
use the degree target defined by the incremental maintenance parameters above, stopping when
the target is reached, candidates are exhausted, or construction stalls.
High-alpha fallback may still emit smaller cliques.

### Whole-clique retirement on single-row Add

Set `index_param.mci_clique_retirement_interval` to a positive integer to enable this mode.
For a single-row Add, MCI builds an initial clique around the new point, then extends it over
the full local candidate pool at the same distance radius until it is locally maximal.
`mci_incremental_clique_max` is the initial threshold in this mode. The final clique can be larger.
For IP, if the nearest candidate has zero similarity, the strict seed radius moves one float
above distance 1. This admits ties at zero similarity while excluding negative similarities.

For in-memory FP32 squared L2, a single insertion can reuse the HGraph candidates
before edge pruning when `ef_construction >= mci_mcs`, duplicate tracking and storage
deduplication are disabled, and the index uses no precise reorder. Bottom-only insertions
start this search at the graph entry point. MCI takes the closest distinct live predecessors,
breaking distance ties by inner ID. If fewer than `min(mci_mcs, previous_row_count)` qualify,
MCI runs its own neighbor search. The same local maximality rule applies to both paths.

A retirement pass checks live cliques from oldest to newest using their memberships, independently
of query filters. A clique qualifies as large when its live size exceeds the current adaptive
degree target. For example, at a target of 50, a 51-member clique gives each member 50 distinct
neighbors. Each point that had a large clique keeps at least one. A point without one keeps all
its memberships. A clique can retire only if every member still meets its rule after removal.

Set the interval to `1` to retire eligible cliques before each single-row `Add()` returns.
MCI keeps a count of live large cliques for each point. With a fixed degree target, it updates
the counts of affected members and checks new or affected cliques in creation order. If
`L(v)` is this count, a small clique can retire when every member has `L(v) >= 1`. A large
clique requires `L(v) >= 2` for every member because retiring it removes one qualifying
membership. Only increases from 0 to 1 or 1 to 2 can make an unchanged old clique newly
eligible. MCI finds these old cliques through the affected points' reverse memberships.
A retired clique immediately disappears from both lookup directions. Surviving cliques keep all their
members and the local maximality established at construction.

At interval `1`, the first check after a load or a change in the adaptive degree target
rebuilds the counts. Once at least 4,096 clique slots
are retired and they occupy at least half the slots, the triggering Add synchronously rebuilds
both CSR maps. This can cause a latency spike. If allocation for this compaction fails, the
Add and logical retirements remain visible. Each subsequent incremental pass rechecks the
threshold. Retired slots can remain allocated while the index is idle. `Serialize()` and
`SetImmutable()` flush pending single-row changes even below the threshold.

For an interval `N > 1`, a single-row Add triggers a full retirement pass when the physical
row count reaches a multiple of `N`. MARK_REMOVE keeps its slots, so consecutive single-row
appends still reach the next multiple. FORCE_REMOVE can reduce the count, and a batch can
cross a multiple. Mixed workloads therefore have no guarantee of a pass every `N` calls.
Compaction triggered by multi-row Add or MARK_REMOVE merges pending changes without a
retirement pass. If single-row changes are still pending, `Serialize()` and `SetImmutable()`
run a full retirement pass.

For either interval, the public `Serialize()` and `SetImmutable()` calls must finish flushing
pending single-row changes before writing the snapshot or freezing the index. If that flush
runs out of memory, the call returns `NO_ENOUGH_MEMORY`. The index stays mutable and keeps
the pending work. Retry the call after memory becomes available.

Measure recall and throughput at the intended selectivity, including during ingestion for
concurrent workloads.

To resume, create an HGraph with the same parameters, call `Deserialize()`, then add the next row.
The [C++ example](https://github.com/antgroup/vsag/blob/main/examples/cpp/333_feature_hgraph_mci_clique_retirement.cpp)
retires after each addition, saves 152 one-hot vectors, restores the index, and finds the next
inserted vector with a filtered MCI query. Run these commands from the repository root.

```sh
cmake -S . -B build -DENABLE_EXAMPLES=ON
cmake --build build --target 333_feature_hgraph_mci_clique_retirement
./build/examples/cpp/333_feature_hgraph_mci_clique_retirement
```

### Removal and compaction

`MARK_REMOVE` updates the MCI companion as part of the same operation. After removing a node, MCI
keeps every affected clique whose remaining live size is at least
`mci_delete_clique_size_threshold`. It retires only smaller cliques and collects only their live
members whose projected clique count is below `mci_delete_node_mct_threshold`. Those
under-covered nodes are repaired with the incremental join/build routine used by multi-row `Add()`, so
the new memberships and cliques share Add's delta storage. This avoids rebuilding the full
one-hop neighborhood when most members still have sufficient clique coverage.
`MARK_REMOVE` remains the default: logical deletion does not reclaim vector slots.

Set `index_param.support_force_remove: true` to enable
`index->Remove(ids, vsag::RemoveMode::FORCE_REMOVE)`. MCI automatically enables reverse graph
edges and requires flat graph storage. Physical deletion remains incompatible with
`deduplicate_storage`, duplicate groups, and attribute-inverted storage. Indexes built without
force-remove support must be rebuilt to enable it.

Physical deletion repairs HGraph edges and fills removed slots with tail vectors, updating labels
and graph references. MCI rebuilds both CSR directions using the same node-ID mapping, preserves
unrelated soft-deletion markers, and repairs under-covered members of small affected cliques with
Add's incremental clique routine. It then flushes metadata and shrinks vector/graph storage.
Repeated IDs in one request count once; missing IDs count zero. Explicitly requested soft-deleted
IDs can also be physically removed. Subsequent Add starts at the compacted tail.

FORCE_REMOVE is serialized with Add, MARK_REMOVE, and Flush. Queries wait during ID moves and
final shrinking; repair releases the force-remove lock while MCI remains unpublished, so queries
may fall back to HGraph. This is not a transactional operation: deletions completed before an error may
remain, and an unfinished companion is not published to fast search. CSR replacement itself
commits only after allocation succeeds; temporary old/new buffers coexist during compaction.
Allocator retention and IO block granularity mean RSS need not fall proportionally to index
memory accounting.

With the retirement interval at `0`, Add and MARK_REMOVE trigger compaction at 100 successful
vector mutations. For a positive interval, single-row Add uses the retirement schedule described
above. Multi-row Add and MARK_REMOVE still check the shared counter, which includes single-row
additions. Serial insertion checks after each point, parallel insertion after each merged chunk,
and deletion after the whole batch has been repaired. Failed insertions, duplicate or missing
removal IDs and repair seeds do not increment the counter. A full build, load or end-of-batch
FORCE_REMOVE resets it. Flush is internal.

New cliques are immediately searchable in delta storage. Packed filtering scans both the base
and incremental member spans in order. Pending memberships use memory until compaction.

Flush includes new delta cliques and members appended to base cliques, drops retired cliques and
deleted members, and rebuilds the node-to-clique mapping with compact clique IDs. It clears the
delta storage but preserves vector inner IDs and deletion markers. The operation is idempotent
and does not rebuild HGraph or persist data to disk; use `Serialize()` for persistence.

Flush is serialized with Add/Remove. It holds an exclusive clique-storage lock while constructing
and publishing the replacement, so searches may wait. Replacement buffers are allocated before
publication; an allocation failure leaves the old clique representation intact. Automatic
maintenance defers allocation failures without failing a completed Add/MARK_REMOVE and retries
at the next applicable checkpoint. This does not change FORCE_REMOVE's failure semantics. Temporary memory
includes both the old and new CSR. Do not retain clique IDs across a flush.
Loading a validated compact CSR with no delta entries, empty clique rows, or deletion/retirement
markers preserves the clean state, so its first Flush skips rebuilding the CSR. Other snapshots
are conservatively compacted when flushed.

With locking enabled, MCI and hybrid traversal pin CSR, delta, and deletion masks with one
shared lock per query, so clique IDs stay valid across expansions. MCI uses direct distance
calculation for contiguous FP32 vectors after Add/Remove, before or after Flush.
`mci_raw_float_csr` reports this path, including
queries that traverse delta. Other vector layouts use the same traversal and candidate queue with
their normal distance computer. Deletion filtering pins the deletion set once per MCI query,
checks the user filter first, and avoids acquiring the deletion-set lock for every visited node.

Add/MARK_REMOVE may temporarily unpublish the companion, so concurrent queries still fall back to
HGraph under the existing mutation semantics. This does not guarantee complete recall during a
mutation; fallback results can be empty when the graph entry point has been deleted. Automatic
compaction runs within that mutation; queries may wait for the clique storage lock.
Fallback queries recheck candidate IDs against one deletion-set view before packing results.
This removes old candidates deleted during traversal, including an old slot whose label has
been re-added at a new slot. It does not make an entire concurrent search a transactional snapshot.
If candidates are deleted during traversal, KNN fallback may return fewer than `k` results even
when enough live vectors remain. Results are best-effort under concurrent mutations; there is no
secondary fill pass, since another pass could encounter further mutations too.

The clique data is serialized inside the HGraph index. Loading the HGraph index restores the
companion automatically.

`GetStats()` includes MCI quality fields such as:

- `mci_has_index`
- `mci_total_nodes`
- `mci_covered_nodes`
- `mci_total_clique_count`
- `mci_retired_clique_count`
- `mci_inactive_node_count`
- `mci_total_membership_count`
- `mci_avg_membership_per_node`
- `mci_avg_clique_size`
- `mci_max_clique_size`
- `mci_memory_usage`

## Example

See
[`examples/cpp/324_feature_hgraph_mci_companion.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/324_feature_hgraph_mci_companion.cpp)
for a minimal build and filtered-search flow.

## Evaluation Notes

Development benchmark sources, scripts and raw results are not part of this PR; the field
descriptions below document the CSV produced by that harness.

### Reading results and validating

Five-stage runs protect evaluation top-k neighbors and retain the same truth. Random churn does
not protect neighbors; each checkpoint selects live top-k from exact full-pool distance rankings.
Do not mix their recall conclusions.

| CSV fields | Meaning |
| --- | --- |
| `stage`, `active_vectors`, `index_elements` | Stage, live count, public element count; the last is not physical storage accounting |
| `ef_search`, `recall_at_k`, `qps` | Search width, recall, timed throughput; fixed ef is not fixed quality |
| `build_seconds`, `mutation_seconds`, `flush_seconds` | Historical build, mutation, and explicit-flush timings. Configured retirement checkpoints can also compact during single-row Add. |
| `index_memory_bytes`, `vector_memory_bytes`, `graph_memory_bytes`, `mci_memory_bytes` | Index/component accounting, not RSS |
| `mci_route_ratio`, `mci_raw_float_ratio` | Actual MCI/direct FP32 route rates |
| `mci_total_cliques`, `mci_delta_cliques`, `mci_total_memberships` | Clique, delta-clique, and membership counts |
| `avg_dist_cmp`, `avg_hops`, `avg_seed_count` | Search work useful for QPS diagnosis |

MiB = bytes / 1,048,576. Stage memory/timing repeats across ef rows; do not sum it. QPS is
multithreaded throughput: `1000 / QPS` is not per-request latency. CSV has neither latency percentiles
nor per-stage RSS. Raw result files are not included in this PR. These measurements predate adaptation to newer
main and are not a performance rerun of current PR HEAD.

```bash
make debug VSAG_ENABLE_TESTS=ON COMPILE_JOBS=12
build/tests/unittests '[mci],[LabelTable],RaBitQSplitDataCell serialize and methods'
```

Before this documentation update: targeted C++ tests passed 38 cases / 3,294 assertions; Python
suites passed 10+1+3 tests, with the executable integration suites using a Debug benchmark for
correctness. Review follow-up adds reverse-edge restoration and reload-mutation regressions.
Full lint, full tests, and >=90% coverage verification are outstanding. Large-dataset snapshot reuse,
ABI, serialization compatibility, and broader concurrent mutation require separate validation;
targeted passes are not proof of production readiness.

## Packed filtering and bounded clique activation

The routed MCI search supports the following options inside the `hgraph` search object.
They do not change the sparse-graph or `use_hybrid_traversal=true` expansion algorithm.

| Search parameter | Default | Meaning |
| --- | --- | --- |
| `hybrid_filter_cost_ratio` | `1.0` | For `use_hybrid_traversal`: relative cost of one predicate filtering against one distance computation (`O_filter / O_dist`). The virtual-overhead budget early-stops the MCI part once `considered * (hybrid_filter_cost_ratio + local_selectivity)` reaches `hybrid_vob`. |
| `mci_packed_filter` | `true` | Build a query-private one-bit predicate from complete mapped valid IDs, or an identity-mapped byte bitmap. Static CSR members use runtime-dispatched AVX512/AVX2, with a portable scalar fallback. Member order is preserved. When no complete source is available, use the existing predicate checks. |
| `mci_batch_distance` | `true` | Score up to 64 newly visited legal points per datacell call. Submit the final batch before selecting another parent or checking convergence. FP32 kernels can choose different IDs among exactly tied distances. |
| `mci_activation_cap` | `0` | Maximum number of outgoing clique incidences considered for each expanded point. Zero means all incidences. Already visited cliques still consume this prefix. This changes the explored graph and can lower recall. |
| `mci_hops_limit` | `4294967295` | Depth limit independent of the legacy HGraph `hops_limit`. Seeds have depth 1; a child has its parent's depth plus 1. Points at the limit are scored but not expanded. |
| `mci_expansion_idle_window` | `0` | Stop after this many expanded parents insert no new candidates. Zero disables this heuristic. It monitors the bounded candidate queue, not only the final top-k results. |
| `search_no_lock` | `false` | Skip index reader locks for a synchronous query. The caller must exclude ALL index mutation and destruction. Query-internal `parallelism` must be 1; independent concurrent queries are allowed. Shared mutable query pools retain synchronization. Pure MCI requires compact static CSR in this mode. Hybrid traversal can also read pending delta rows and tombstones under the same caller guarantee. |

Setting both packed filtering and batching to `false`, leaving the activation cap at zero,
and leaving the new depth/convergence options at their defaults disables these optimizations.
The coverage seed budget is applied to routed MCI as well as joint Hybrid. When the seed
phase has scored the complete valid set, it skips clique expansion and packed-bitmap construction.

Complete-ID preparation uses direct conversion only after validating identity label mapping;
other labels still use the reverse map. Unknown/deleted labels are excluded, duplicates are
removed, and already sorted input avoids another sort. A worker reuses its temporary buffer
without sharing it with concurrent or nested queries. Traversal epoch marks and packed member
buffers also belong to separate scratch slots at each nesting depth. A worker retains at most
two scratch objects after the outermost query returns; deeper temporary slots are released
only after all active views have expired. During clique traversal, callback-only filters
remember accepted and rejected IDs so overlapping cliques do not repeat their predicate calls.
The packed path can skip the user predicate using the already prepared complete valid set.
This bound excludes predicate calls during seed collection or source preparation and assumes
that the predicate is stable throughout the query. If membership changes mid-query, results
need not match either predicate generation. This preparation remains inside query time.
For a locked query on a mutable index, prepared membership is rechecked against the current
label before a newly visited point is scored; cached membership alone cannot bypass the predicate.
Public distance reads and other index operations also reset the default policy at their boundary.
Nested public synchronous searches first restore default locking at the API boundary;
HGraph then installs its own `search_no_lock` setting (default `false`). Other backends
therefore do not inherit an outer HGraph opt-in. Each continuation-session `Next` also installs
its own call's policy. Return or exception restores the outer policy.
Callbacks remain subject to the outer request's exclusion of mutation and destruction.

For useful activation priorities, build with `"mci_clique_activation_order": true` in
`index_param`. This is off by default. It greedily ranks each point's incident cliques by
new coverage of that point's existing input KNN candidates, then orders the tail by near-edge
density. Rows of at most 32 incidences retain their original order. There are no new distance
calculations. This option reorders the existing point-to-clique CSR in place and serialization
preserves that order using the current MCI format; no external sidecar or extra persistent
incidence array is needed. It is independent of any global clique-ID reordering.

For a fresh build with activation ordering, a cap of at least `max(32, input KNN row width)`
preserves all *already represented input KNN* edges (including the unchanged short rows). This does not preserve every farther edge needed after
filtering, and it is not a filtered-recall guarantee. An old index without ranking still works,
but a cap then uses its existing storage order, rather than a useful activation priority.
Tune nonzero caps with a ranked build and revalidate recall. This is a positional prefix,
not a quota of new cliques: if its entries were already visited, this parent expands no
new clique. The KNN-edge property above describes the stored truncated graph, not a
minimum amount of new work or a recall guarantee for each expanded parent.
Retirement removes whole cliques and preserves the relative order of surviving entrances.
Incremental changes can affect their priorities. Rebuild to restore the full-build greedy order
and revalidate recall.

For example, a small-seed pure MCI query can use:

```json
{
  "hgraph": {
    "ef_search": 80,
    "use_mci": true,
    "use_hybrid_traversal": false,
    "hgraph_valid_ratio_threshold": 1.0,
    "mci_seed_ratio": 0.05,
    "mci_seed_coverage": 0,
    "mci_activation_cap": 128,
    "mci_hops_limit": 9,
    "mci_expansion_idle_window": 0,
    "mci_packed_filter": true,
    "mci_batch_distance": true,
    "search_no_lock": true,
    "parallelism": 1
  }
}
```

These are example effort controls, not dataset-independent recommended recall settings.
Calibrate the cap, seed budget and ef on validation queries. Packed filtering and batching
reduce execution cost; activation, depth and idle limits additionally trade search work for recall.

A routed MCI query is attempted before HGraph navigation under either lock policy. If it succeeds,
no unused route-graph distances or HGraph visited-list acquisition are performed;
an unavailable MCI path still falls back to the normal graph route.
