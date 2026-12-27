# AGENTS.md

> **Read me first.** This file is the entry point for AI coding agents
> working on VSAG. It is intentionally short. The bullets under
> *Hard Constraints* must hold for every change; the *Documentation Index*
> points at the detailed rules for each topic.

## Project Overview

VSAG is a high-performance vector indexing library for similarity search,
written primarily in C++ with Python bindings provided by `pyvsag` and
Node.js/TypeScript bindings provided by `vsag`.

## Hard Constraints (must hold every change)

- **Tool versions are fixed:** `clang-format` and `clang-tidy` **must be
  version 20 exactly**. Newer versions are not acceptable; CI enforces this.
- **Formatting:** C++ source and header files use 4-space indentation and a
  100-character line limit; Markdown and other non-C++ text files have no line
  width limit. Use the `.cpp` (not `.cc`) suffix, and ensure every committed
  text file ends with a trailing newline.
- **Layout:** public APIs live in `include/vsag/`; implementation lives in
  `src/`; keep code in the `vsag` namespace unless the file clearly requires
  otherwise.
- **Prefer `uint64_t` over `size_t`** in code changes to avoid macOS compile
  issues.
- **Do not modify `extern/`** unless the task explicitly requires third-party
  dependency changes.
- **Tests:** new features need tests; bug fixes need regression coverage; the
  C++ library (`src/` + `include/`) must maintain **≥ 90 % unit-test
  coverage**.
- **Before submitting a PR:** run the applicable checks removed from PR CI locally
  (or in an authorized remote development environment), record results, and follow
  the [pre-submission validation requirements](docs/agents/contribution-workflow.md#required-validation-before-opening-or-updating-a-pr).
- **Commits:** use Conventional Commits (`feat:`, `fix:`, `docs:`,
  `chore:`, …) and DCO sign-off. **AI agents must NOT add their own
  `Signed-off-by:`** — only humans can certify the DCO. **AI agents must
  also NOT invoke `git commit -s`**, because `-s` appends `Signed-off-by:`
  at the end of the message (with a blank line separating it from earlier
  trailers) and breaks the required ordering. Instead, write both trailers
  directly in the commit message body: derive the human identity from
  `git config user.name` / `user.email`, place `Signed-off-by:` first, and
  follow it immediately (no blank line) with
  `Assisted-by: <AgentName>:<ModelVersion>` (e.g.
  `Assisted-by: OpenCode:claude-opus-4.7`). For `[skip ci]`, place it at
  the **start** of the subject line.
- **PR pushes:** when preparing a pull request, prefer pushing the working
  branch to the contributor's fork rather than directly to the main
  `antgroup/vsag` repository. Push to the main repository only when explicitly
  required or authorized.
- **PR progress table:** pull requests targeting `main` start with a
  bot-managed HTML progress table delimited by
  `<!-- vsag-pr-progress:start -->` and `<!-- vsag-pr-progress:end -->`
  (defined in `.github/pull_request_template.md` and maintained exclusively by
  `@vsag-bot`). Keep the initialized block verbatim when opening a PR (do not
  prefill runtime results); when updating an existing PR description (e.g., via
  `gh pr edit`), fetch the live PR body first and preserve the managed block
  intact, editing only content outside the markers. See
  [PR description progress table](docs/agents/contribution-workflow.md#pr-description-progress-table).
- **PR labels:** let `vsag-bot` apply `kind/*` and `version/*` automatically;
  do not require manual labels when creating a PR. Verify them after automation
  runs and correct missing or inaccurate labels. Mergify requires both on `main`.
  See the [label guidance](docs/agents/contribution-workflow.md#pull-request-labels).
- **Milestones:** milestones are for **issues only** (never set a milestone on a
  PR) and track only future, unreleased versions (including bugs that should be
  fixed before release) to distinguish release scheduling. Do not proactively
  set a milestone when creating an issue; milestone assignment is handled during
  triage or by `vsag-bot`. See
  [`.github/ISSUE_TEMPLATE/ISSUE_GUIDE.md`](.github/ISSUE_TEMPLATE/ISSUE_GUIDE.md#milestones).
- **`kind/bug` / `kind/feature` PRs must link an issue** in the
  description using a GitHub auto-closing keyword (`Fixes: #N`,
  `Closes: #N`, `Resolves: #N`; cross-repo or full issue URL also OK).
  `kind/improvement` and `kind/documentation` PRs are exempt. Enforced
  by the `Issue Link` job in `PR Metadata` and a Mergify protection.
- **Issues do NOT carry `Signed-off-by:`** — DCO only applies to commits.

## Quick Command Reference

```bash
make debug        # debug build
make test         # build and run unit + functional tests (no coverage instrumentation)
make fmt          # run clang-format
make lint         # run clang-tidy
make fix-lint     # apply clang-tidy fixes where safe
make cov          # build with coverage instrumentation; run the test binaries and
                  # scripts/coverage/collect_cpp_coverage.sh to produce a report
make release      # optimized build
make pyvsag       # build the Python wheel
```

Full build and environment details: [`docs/agents/build-and-test.md`](docs/agents/build-and-test.md).

## Documentation Index (read the relevant file before non-trivial work)

| Topic | Document |
| --- | --- |
| Build / test / dev environment / tool versions | [`docs/agents/build-and-test.md`](docs/agents/build-and-test.md) |
| C++ style, layout, common patterns, testing | [`docs/agents/coding-standards.md`](docs/agents/coding-standards.md) |
| Branching, fork-first PR pushes, commits, DCO, `Assisted-by`, PR labels, doc sync | [`docs/agents/contribution-workflow.md`](docs/agents/contribution-workflow.md) |
| Drafting & submitting GitHub issues (`/create-issue`) | [`docs/agents/filing-issues.md`](docs/agents/filing-issues.md) |
| Community/team CI routing, activation, rollback | [`docs/agents/ci-routing.md`](docs/agents/ci-routing.md) |
| Nightly regression budget, weekly rotation, installed-wheel matrix | [`docs/agents/daily-regression.md`](docs/agents/daily-regression.md) |
| Repository / docs map | [`docs/agents/docs-map.md`](docs/agents/docs-map.md) |
| User-facing docs style, tiering, metadata, page templates | [`docs/agents/docs-style-guide.md`](docs/agents/docs-style-guide.md) |

## How To Research The Project

Before making non-trivial changes, consult the project documentation:

- Official documentation site: <https://vsag.io/docs/en/> (English) and
  <https://vsag.io/docs/zh/> (Chinese) — index parameters, best practices,
  performance references, and the `eval_performance` tool guide all live there.
- In-repo sources mirror the site under `docs/docs/{en,zh}/src/`; this is
  the canonical location for user-facing documentation. Do not add top-level
  `docs/*.md` design notes (`docs/README.md` is only a local index). Consult
  [`docs/agents/docs-map.md`](docs/agents/docs-map.md) for the full layout.

When updating user-facing behavior, update the website docs under
`docs/docs/{en,zh}/src/`. Tool-level READMEs should stay as local pointers to
those canonical pages. See
[`docs/agents/contribution-workflow.md`](docs/agents/contribution-workflow.md#documentation-expectations).

## References

- [`README.md`](README.md)
- [`CONTRIBUTING.md`](CONTRIBUTING.md)
- [`DEVELOPMENT.md`](DEVELOPMENT.md)
- [`.github/ISSUE_TEMPLATE/ISSUE_GUIDE.md`](.github/ISSUE_TEMPLATE/ISSUE_GUIDE.md)
- [`docs/agents/`](docs/agents/) — detailed agent operating docs
