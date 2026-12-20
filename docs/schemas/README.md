# VSAG JSON Schemas

Machine-readable [JSON Schema Draft 2020-12](https://json-schema.org/draft/2020-12/schema) specifications for VSAG index build and runtime search configurations across C++, Python (`pyvsag`), C, and TypeScript/Node.js (`vsag`).

Published at `https://vsag.io/docs/schemas/`.

## Schema Catalog

| File | `$id` | Purpose |
| --- | --- | --- |
| `index-build.schema.json` | `https://vsag.io/docs/schemas/index-build.schema.json` | Master Build JSON envelope (`CreateIndex` / `pyvsag.Index`). |
| `index-search.schema.json` | `https://vsag.io/docs/schemas/index-search.schema.json` | Master Search JSON envelope (`KnnSearch` / `RangeSearch`). |
| `common.schema.json` | `https://vsag.io/docs/schemas/common.schema.json` | Shared `dtype`, `metric_type`, `repr`, `dim`, IO, and search definitions. |
| `hgraph.schema.json` | `https://vsag.io/docs/schemas/hgraph.schema.json` | Tier 1 `"hgraph"` build (`#/$defs/build`) and search (`#/$defs/search`). |
| `ivf.schema.json` | `https://vsag.io/docs/schemas/ivf.schema.json` | Tier 1 `"ivf"` build (`#/$defs/build`) and search (`#/$defs/search`). |
| `sindi_v2.schema.json` | `https://vsag.io/docs/schemas/sindi_v2.schema.json` | Tier 1 `"sindi_v2"` sparse build and search. |
| `simq.schema.json` | `https://vsag.io/docs/schemas/simq.schema.json` | Tier 1 `"simq"` multi-vector MaxSim build and search. |
| `lazy_hgraph.schema.json` | `https://vsag.io/docs/schemas/lazy_hgraph.schema.json` | Tier 2 `"lazy_hgraph"` build (`lazy_hgraph` or `index_param`) and search (`hgraph`). |
| `pyramid.schema.json` | `https://vsag.io/docs/schemas/pyramid.schema.json` | Tier 2 `"pyramid"` path-partitioned build and search. |
| `brute_force.schema.json` | `https://vsag.io/docs/schemas/brute_force.schema.json` | Tier 2 `"brute_force"` flat build and root/`brute_force` search. |
| `warp.schema.json` | `https://vsag.io/docs/schemas/warp.schema.json` | Tier 2 `"warp"` exact multi-vector MaxSim build and root search. |
| `sindi_tiered.schema.json` | `https://vsag.io/docs/schemas/sindi_tiered.schema.json` | Tier 3 experimental `"sindi_tiered"` sparse build and search. |
| `sindi.schema.json` | `https://vsag.io/docs/schemas/sindi.schema.json` | Tier 3 `[Legacy]` `"sindi"` sparse build and search (`"deprecated": true`). |

## Feature Tier Annotations (`x-vsag-tier`)

Every property and schema definition carries `"x-vsag-tier"` so editors, validators, and AI coding assistants can separate recommended defaults from specialized or experimental options:

- `"x-vsag-tier": 1` — **Recommended default** (`hgraph`, `ivf`, `sindi_v2`, `simq`, `fp32`, `fp16`, `sq8`, `sq8_uniform`, `rabitq` / `x+y` split).
- `"x-vsag-tier": 2` — **Specialized** (`lazy_hgraph`, `pyramid`, `brute_force`, `warp`, `bf16`, `sq4_uniform`, `pq`, `pqfs`, `saq`, `tq`, read caches, custom IO).
- `"x-vsag-tier": 3` — **Experimental or Legacy** (`sindi`, `pipnn_*`, `adaptive_pruning*`, `rabitq_fused_*`, `mci_*`, `use_conjugate_graph`, `use_pathseer`); legacy keys also set `"deprecated": true`.

## Envelope Quick Reference

- **Build JSON** (`index-build.schema.json`): places dataset descriptors (`dtype`, `metric_type`, `dim`, optional `repr` and `extra_info_size`) at the root and index-specific construction/quantization/IO knobs inside `"index_param": {...}` (or top-level `"lazy_hgraph": {"transition_threshold": ..., "hgraph": {...}}` for `"lazy_hgraph"`).
- **Search JSON** (`index-search.schema.json`) nests runtime parameters under the index family key (`"hgraph"`, `"ivf"`, `"sindi_v2"`, `"sindi_tiered"`, `"simq"`, `"pyramid"`, or `"sindi"`), while `"brute_force"` and `"warp"` accept root-level keys such as `{"parallelism": 4}` (or `"brute_force": {...}`). On supported indexes, a root-level `"threshold"` filters `KnnSearch` results by maximum distance. `"sindi_tiered"` does not apply this filter.

## Validation

Run the repository's zero-dependency Draft 2020-12 schema and documentation validator from the repo root:

```bash
node .github/scripts/validate-doc-schemas.mjs
node --test .github/scripts/validate-doc-schemas.test.mjs
```

To validate a configuration for a known index factory name programmatically in Node.js:

```js
import { validateBuildConfig, validateSearchConfig } from '../.github/scripts/validate-doc-schemas.mjs';

const buildErrors = validateBuildConfig(
    {
        dtype: 'float32',
        metric_type: 'l2',
        dim: 128,
        index_param: { base_quantization_type: 'sq8', max_degree: 32, ef_construction: 200 }
    },
    { indexName: 'hgraph' }
);

const searchErrors = validateSearchConfig(
    { hgraph: { ef_search: 100 } },
    { indexName: 'hgraph' }
);
```
