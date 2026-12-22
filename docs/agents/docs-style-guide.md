<!-- agent-hints
canonical: docs/agents/docs-style-guide.md
purpose: Plain technical writing rules, 3+1 feature tiering, metadata contract, and page templates for VSAG user-facing docs
key-facts:
  - Canonical user-facing docs live in docs/docs/{en,zh}/src/ with 1:1 EN/ZH file and metadata parity
  - Every page (except SUMMARY.md) starts at line 1 with a <!-- vsag-doc ... --> metadata block enforced unconditionally by .github/scripts/check-docs.mjs
  - Non-project pages use a caller-only perspective: no src/ paths, *_test.cpp filenames, or PR # history notes
  - Markdown table cells stay <= 45 English prose words and <= 110 Chinese non-whitespace prose characters
  - Every moved or merged page URL requires matching [output.html.redirect] entries in docs/docs/{en,zh}/book.toml
related:
  - docs-map.md
  - contribution-workflow.md
  - ../../.github/scripts/check-docs.mjs
last-reviewed: 2026-12-22
-->

# Documentation Style Guide

This guide defines the writing rules, feature tiering model, metadata contract, and section templates for VSAG user-facing documentation under `docs/docs/{en,zh}/src/` (published at <https://vsag.io/docs/en/> and <https://vsag.io/docs/zh/>). Read it before creating, rewriting, or extending user-facing documentation pages.

## Authoring workflow and bilingual parity

- **English first, idiomatic Chinese second:** draft or update `docs/docs/en/src/<page>.md` in plain technical English first, then write `docs/docs/zh/src/<page>.md` in natural, idiomatic technical Chinese. Never produce stiff, clause-by-clause machine translation.
- **1:1 file and metadata parity:** every file under `docs/docs/en/src/` must have a counterpart at the identical relative path under `docs/docs/zh/src/` with matching `tier`, `category`, and `status` metadata.
- **Redirects on move or merge:** whenever a page path is renamed, moved, or consolidated into another page, delete the old `.md` file in both languages, update both `SUMMARY.md` files, rewrite internal links across the book, and add identical `[output.html.redirect]` source keys in `docs/docs/en/book.toml` and `docs/docs/zh/book.toml`.
- **Automated validation:** run `node .github/scripts/check-docs.mjs` after any documentation edit (and `node --test .github/scripts/check-docs.test.mjs` when modifying `.github/scripts/check-docs.mjs`). Ensure every file ends with a trailing newline.

## Feature tiering model (3+1)

Every index, quantizer, language binding, and horizontal feature belongs to a tier that governs its navigation placement, default code snippets, prose budget, and AI recommendation status:

| Dimension | Tier 1 (`recommended`) | Tier 2 (`specialized`) | Tier 3 (`experimental` / `legacy`) | Prune from user nav |
| --- | --- | --- | --- | --- |
| Indexes | `hgraph`, `ivf`, `sindi_v2`, `simq` | `lazy_hgraph`, `pyramid`, `brute_force`, `warp` | `sindi` (`[Legacy]`), HGraph `pipnn_*` / `MCI` / `RPT` / adaptive pruning / graph enhancement | — |
| Quantizers | `fp32`, `fp16`, `sq8`, `sq8_uniform`, `rabitq` (including `x+y` split) | `bf16`, `sq4_uniform`, `pq`, `pqfs`, `saq`, `tq` | `sq4`, `sq8_local`, `sq4_local`, `rabitq_fused_*` layout knobs | — |
| Languages & editions | C++ (`include/vsag/`), Python (`pyvsag`) | C API (`vsag_c_api.h`), Node.js / TypeScript (`vsag`) | `VSAG Lite` (experimental appendix) | Internal design notes and PR regression matrices |
| Persistence | `SerializeStreaming` + `Index::Load` (C++ single-file), `Serialize` + `BinarySet` / `ReaderSet` | Chunked serialization, parallel deserialization, custom `IO` | — | Retire `"New Serialization"` naming |
| Search & filtering | `KnnSearch`, `RangeSearch`, iterator search, ID filters (`Bitset`, callback, `Filter`), `Attribute Filter` | `Extra Info`, `CalcDistanceById`, lifecycle (`Train` / `Add` / `Remove` / `Merge` / `SetImmutable`) | `HGraph MCI Companion` | — |
| Tuning & operations | `AutoTune`, `eval_performance` | `Index::Tune`, `pyvsag-analyze-index`, search diagnostics and statistics, `Resource` / `Allocator` | Low-level CLI JSON contract subpages | Historical roadmaps |

### How tiering shapes a page

- **Default examples always use Tier 1:** onboarding and scenario guides demonstrate Tier 1 combinations (for example `hgraph` with `sq8` + `fp16`/`fp32` reorder for dense search, `sindi_v2` for sparse search, `simq` for multi-vector MaxSim).
- **Separate Tier 3 from core parameter tables:** never mix experimental research knobs into the main build or search parameter table. Isolate Tier 3 options in a dedicated bottom section titled `## Experimental and advanced parameters (Tier 3)` (or `## 实验性与高阶参数（Tier 3）`), marked explicitly with `[Experimental]` or `[Legacy]`.

## Required top-of-file metadata (`<!-- vsag-doc -->`)

Every page under `docs/docs/{en,zh}/src/` (except `SUMMARY.md`) must begin on line 1 with an HTML metadata comment:

```markdown
<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->
```

### Metadata schema

| Key | Required | Allowed values | Notes |
| --- | --- | --- | --- |
| `tier` | Yes | `1`, `2`, `3` | Must match between `en` and `zh` counterparts. |
| `category` | Yes | `guide`, `index`, `quantizer`, `api`, `project` | Must match between `en` and `zh`. Non-`project` pages enforce caller-only leak bans. |
| `status` | Yes | `recommended`, `specialized`, `experimental`, `legacy` | Must match between `en` and `zh` counterparts. |
| `languages` | No | Comma-separated list from `cpp`, `python`, `c`, `typescript` | Omit on language-agnostic project pages; list primary covered bindings otherwise. |

`.github/scripts/check-docs.mjs` enforces full-tree metadata, EN/ZH parity, table-cell brevity, caller-only leak rules (`category !== 'project'`), `book.toml` redirects, JSON Schema parity (`validate-doc-schemas.mjs`), C++ parameter-truth parity (`check-param-truth.mjs`), C++/Python snippet checks (`check-doc-snippets.mjs`), and `llms.txt` / `llms-core.txt` freshness (`generate-llms-txt.mjs --check`) unconditionally across every page in `docs/docs/{en,zh}/src/`.

## Plain technical language rules

1. **Caller-only perspective (`category !== 'project'`):**
   - Describe behavior exclusively through public headers (`include/vsag/...`), Python/C/TypeScript bindings, JSON configuration keys, observable return values, and runnable `examples/...` files.
   - Outside fenced code blocks and HTML comments (`<!-- ... -->`), **never** mention internal implementation paths (`src/...`), unit-test filenames (`*_test.cpp`), or pull-request history disclaimers (`PR #1234`).
   - Do not paste unit-test coverage logs or internal invariant narration into user pages; state the caller contract directly in one sentence.
2. **Short, active sentences:**
   - Lead with the subject and action (`Pass Owner(false) when the caller retains the buffer.` rather than `It should be noted that buffer ownership can be retained by callers if Owner(false) is configured.`).
   - Prefer concrete verbs, explicit preconditions, and exact units (bytes, elements, threads).
3. **Zero marketing fluff:**
   - Avoid promotional adjectives and filler such as *flagship*, *seamless*, *rich set*, *first-class*, *effortless*, *blazing-fast*, or *powerful*. State measurable properties or selection boundaries instead.
4. **Idiomatic native Chinese (`zh`):**
   - Write natural Chinese technical prose using standard retrieval terminology (例如：召回率、量化、重排、过滤通过率、流式序列化、属性过滤).
   - Avoid awkward calques of English passive voice or nominalizations (avoid phrasing like “拥有对……的一等支持” or “一个丰富的参数集合被提供用于……”); restructure clauses cleanly around conditions and actions.
5. **Markdown table cell brevity:**
   - Keep parameter and comparison table cells scannable (1–2 concise sentences).
   - After stripping HTML tags, Markdown link targets, and inline backtick code spans, each table cell must contain **at most 45 words in `docs/docs/en/src/`** and **at most 110 non-whitespace characters in `docs/docs/zh/src/`**.
   - Move multi-step workflows, formulas, or edge-case caveats into short subsections or bullet lists beneath the table.
6. **3–5 sentence algorithm intuition:**
   - On index and quantizer pages, explain how the structure works in 3–5 concrete sentences (paired with an SVG diagram where available) covering data layout, query traversal, and the recall/memory/latency tradeoff.
   - Defer mathematical derivations and benchmark deep dives to `docs/blog/` articles or cited papers.
7. **Link, anchor, and code-truth hygiene:**
   - Verify every public signature, JSON parameter key, type, and default value against `include/vsag/`, `python/pyvsag/`, and `src/algorithm/*/*_param_mapping.cpp`.
   - Never link inline to `README.md` (mdBook renders `README.md` as `index.html`, so link to the directory `../quantization/` instead).
   - Preserve incoming `#anchor` slugs referenced by other pages (either by keeping the matching heading text or by adding an explicit `<a id="old-slug"></a>` anchor).

## Standard page templates

### 1. Scenario Guide template (`category: guide`)

Use this structure for onboarding and task-oriented guides (Parts 1–3):

```markdown
<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# <Task-Oriented Title>

<2-sentence plain summary stating what problem this guide solves and the recommended default approach.>

| Item | Details |
| --- | --- |
| Recommended approach | <Tier 1 index / API summary> |
| Languages | C++17+ and Python 3.10+ (`pyvsag`) |
| Related | <1-3 links to prerequisite or reference pages> |

## When to use which approach

<Optional decision table + index support matrix when callers choose among multiple APIs or modes.>

## Minimal working example

<Self-contained Python (`pyvsag`) and C++ snippets using Tier 1 defaults, or task-specific implementation sections.>

## Key concepts

<Concise subsections covering parameter envelopes, buffer ownership, polarity, or tuning thresholds.>

## Common pitfalls

- <3-5 short bullets calling out frequent caller mistakes and exact fixes.>

## Next steps

- <Curated links to relevant index/quantizer references and adjacent scenario guides.>
```

### 2. Index / Quantizer Reference Page template (`category: index` or `category: quantizer`)

Use this structure for Part 4 reference pages:

```markdown
<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python
-->

# <Index or Quantizer Name>

<2-sentence plain summary stating what data/workload it serves and its tier role.>

| Capability | Value |
| --- | --- |
| Factory name | `"<name>"` |
| Tier / Status | Tier 1 — Recommended default |
| Supported `dtype` | `float32`, `float16`, ... |
| Supported `metric_type` | `l2`, `ip`, `cosine` |
| Base quantizers | `sq8`, `fp16`, `fp32`, ... |
| Operations | `Build`, `Add`, `KnnSearch`, ... |
| Persistence | `SerializeStreaming` / `Index::Load`, `Serialize` / `Deserialize` |

## When to choose

- <3-5 bullets comparing selection boundaries against peer indexes or quantizers.>

## Quick start

<Self-contained C++ and Python snippets with recommended production defaults and links to `examples/...`.>

## Build parameters

<Core Tier 1/2 build parameters grouped into logical sub-tables (`Parameter | Type | Default | Description`), <= 45 EN words / <= 110 ZH chars per cell.>

## Search parameters

<Runtime search keys table plus short subsections for key runtime features.>

## How it works

<Optional diagram + 3-5 sentences of plain architectural intuition.>

## Constraints and pitfalls

- <Hard constraints, parameter invariants (e.g., `ef_search >= k`), and serialization caveats.>

## Experimental and advanced parameters (Tier 3)

<Isolated subsections and short-cell tables explicitly marked `[Experimental]` or `[Legacy]`.>
```
