<!-- agent-hints
canonical: docs/agents/docs-map.md
purpose: Map of VSAG markdown docs and where to look for what
key-facts:
  - Canonical user-facing docs live in docs/docs/{en,zh}/src/
  - docs/README.md links local docs/docs sources to published vsag.io pages
  - Tool-level READMEs are lightweight pointers to docs/docs and vsag.io
related:
  - https://vsag.io/docs/en/
  - https://vsag.io/docs/zh/
  - ../../README.md
  - ../README.md
last-reviewed: 2026-12-22
-->

# Documentation Map

This page is a navigation aid for agents. Before making non-trivial changes,
locate the right document below first.

## Repository structure (high level)

- `include/`: public headers (canonical for public APIs)
- `src/`: core implementation and unit tests
- `tests/`: functional tests
- `examples/cpp/`, `examples/python/`, `examples/typescript/`: example programs
- `python/`: `pyvsag`, the pure-Python cffi layer and wheel packaging
- `node_bindings/` & `typescript/`: Node.js N-API native addon and TypeScript package (`vsag`)
- `lite/`: standalone experimental `VSAG Lite` library and tests
- `skills/`: reusable AI coding-agent skills (such as `skills/vsag-usage/`)
- `docs/`: user-facing documentation, schemas, landing assets, blog, and agent operating docs (see below)
- `tools/`: utility, evaluation, tuning, and analysis tools

## Where docs live

### Agent-facing rules

- [`AGENTS.md`](../../AGENTS.md) — index + hard constraints (entry point).
- [`docs/agents/`](.) — detailed agent operating docs (this directory).
- [`docs/agents/docs-style-guide.md`](docs-style-guide.md) — plain technical writing style, 3+1 feature tiering, `<!-- vsag-doc -->` metadata contract, and page templates for `docs/docs/{en,zh}/src/`.
- [`.github/agent-prompts/`](../../.github/agent-prompts/) — shared agent
  workflows (e.g. `/create-issue`).

### User-facing project docs

- [`README.md`](../../README.md) — landing page, performance highlights,
  multi-language Quickstart.
- [`DEVELOPMENT.md`](../../DEVELOPMENT.md) — developer onboarding.
- [`CONTRIBUTING.md`](../../CONTRIBUTING.md) — contribution policy.
- [`CODE_OF_CONDUCT.md`](../../CODE_OF_CONDUCT.md).

### Documentation source of truth

The canonical user-facing documentation is `docs/docs/{en,zh}/src/`; the public website at
<https://vsag.io/docs/en/> (English) and <https://vsag.io/docs/zh/> (Chinese) is generated from that
tree. Keep user-facing guide, scenario, tuning, index, quantizer, API, and contributor documentation
there first.

[`docs/README.md`](../README.md) is the local documentation index for developers and AI coding
agents (and the only top-level `docs/*.md` file). Do not add new top-level `docs/*.md` design notes;
place user-facing and contributor pages under `docs/docs/{en,zh}/src/` and agent operating rules
under `docs/agents/`.

Supporting documentation and AI-context surfaces:

- [`docs/schemas/README.md`](../schemas/README.md) — Draft 2020-12 build/search JSON Schemas
  published under `https://vsag.io/docs/schemas/`.
- [`docs/landing/README.md`](../landing/README.md) — `https://vsag.io/` landing page assets plus
  generated `llms.txt` and `llms-core.txt` bundles.
- [`skills/vsag-usage/SKILL.md`](../../skills/vsag-usage/SKILL.md) — bundled coding-agent skill for
  VSAG callers (`pyvsag skill --path`).
- [`lite/README.md`](../../lite/README.md) — standalone experimental `VSAG Lite` local entry point
  (canonical page: `docs/docs/{en,zh}/src/development/lite_first.md`).

### Tool READMEs

Tool-level READMEs stay next to the executable source as lightweight entry points. For tools that
have user-facing docs, the README should link to both the local `docs/docs/{en,zh}/src/...` source
and the published `https://vsag.io/docs/{en,zh}/...` page rather than duplicating the full content.

- [`tools/README.md`](../../tools/README.md)
- [`tools/autotune/README.md`](../../tools/autotune/README.md) /
  [`tools/autotune/README_zh.md`](../../tools/autotune/README_zh.md) and
  [`tools/autotune/examples/README.md`](../../tools/autotune/examples/README.md)
- [`tools/eval/README.md`](../../tools/eval/README.md) /
  [`tools/eval/README_zh.md`](../../tools/eval/README_zh.md)
- [`tools/analyze_index/README.md`](../../tools/analyze_index/README.md) /
  [`tools/analyze_index/README_zh.md`](../../tools/analyze_index/README_zh.md) — deprecation
  pointers (`analyze_index` is superseded by the HGraph-only `pyvsag-analyze-index` pip CLI and
  remains available, deprecated, for other index types)
- [`tools/check_compatibility/README.md`](../../tools/check_compatibility/README.md) /
  [`tools/check_compatibility/README_zh.md`](../../tools/check_compatibility/README_zh.md)
- [`tools/rpt_bench/README.md`](../../tools/rpt_bench/README.md)
- [`tools/visualize_index/README.md`](../../tools/visualize_index/README.md)
- [`tools/issue-helper/README.md`](../../tools/issue-helper/README.md)
- [`benchs/README.md`](../../benchs/README.md)
- [`scripts/csv_extract/README.md`](../../scripts/csv_extract/README.md)

Chinese versions use the `_zh.md` suffix convention here (kept as-is to
preserve published URLs and user expectations).

### Blog

- `docs/blog/{en,zh}/src/` — long-form articles.

## When to update which doc

| Change | Update |
| --- | --- |
| New user-facing feature | `README.md`, relevant page under `docs/docs/{en,zh}/src/`. |
| New build flag or dependency | `DEVELOPMENT.md`, `docs/agents/build-and-test.md`. |
| Workflow / policy change | `CONTRIBUTING.md`, the matching file under `docs/agents/`. |
| New index parameter | `docs/docs/{en,zh}/src/resources/index_parameters.md` and the per-index page. |
| Behavior change in `eval_performance` | `docs/docs/{en,zh}/src/tuning/autotune_and_eval.md`; keep `tools/eval/README{,_zh}.md` as link-only entry points. |
