<!-- agent-hints
canonical: docs/agents/contribution-workflow.md
purpose: Branching, fork-first PR pushes, commits, DCO, Assisted-by, PR labels, doc sync rules
key-facts:
  - Prefer pushing PR branches to a contributor fork, not antgroup/vsag
  - Use Conventional Commits with DCO sign-off; AI agents must NOT self-sign
  - AI agents: do NOT use `git commit -s` (it appends Signed-off-by last, with a blank line before it). Write both trailers manually in the commit body, deriving the human Signed-off-by from `git config user.name`/`user.email`
  - Trailer order: Signed-off-by first, Assisted-by immediately after, no blank line between them
  - Let vsag-bot apply PR labels; verify kind/* and version/* after automation runs
  - Never set a milestone on a PR; milestones are for issues scheduled for upcoming unreleased versions only
  - PRs labeled kind/bug or kind/feature must link an issue with Fixes:/Closes:/Resolves: #N (or owner/repo#N / issue URL)
  - Preserve the bot-managed <!-- vsag-pr-progress:start/end --> table block when creating or editing PR descriptions; never prefill or manually alter its cells
related:
  - ../../CONTRIBUTING.md
  - ../../.github/pull_request_template.md
last-reviewed: 2026-12-13
-->

# Contribution Workflow

## Branching

- Before modifying code, create and switch to a working branch from an
  up-to-date `main`.
- When preparing a pull request, inspect the configured remotes and prefer the
  contributor's fork as the push target. Treat `antgroup/vsag` as the upstream
  repository, not the default destination for working branches.
- Push a working branch directly to `antgroup/vsag` only when the task
  explicitly requires it or the contributor has authorized it.
- Keep changes scoped and reviewable.

## Required validation before opening or updating a PR

Reducing main-target PR CI does **not** waive contributor-side testing. Before
opening a PR or pushing a substantive update, agents must run the applicable
checks moved out of PR CI in a local development environment (an authorized
remote development machine/container also counts). Do not use production CI
runner pods as a development environment. Run against the final proposed source;
repeat affected checks after subsequent changes.

| Removed/reduced PR check | Required pre-submission validation |
| --- | --- |
| Python wheel build and tests | For Python/bindings, C++ library/public API, dependencies or packaging/build changes: build a fresh wheel with `make pyvsag`, install that wheel in a clean Python 3.10+ environment, and run `python -m pytest tests/python -v --tb=short`. Use the dependencies/environment from the maintained Python workflow; an already installed wheel is not validation of the changed source. |
| TSan | For C++ library, tests or build/dependency changes: run `make tsan`, then the maintained TSan workflow's `Run TSAN tests` command, including `OPENBLAS_NUM_THREADS=1`, its suppression file and `./build/tests/functests "[concurrent]~[daily]"`. Use a separate checkout/build from ASan. A successful build alone is insufficient. |
| macOS ASan | For C++ or shared build/dependency changes: on macOS arm64 run the maintained workflow's dependency setup and `CMAKE_GENERATOR=Ninja CMAKE_EXPORT_COMPILE_COMMANDS=ON make asan VSAG_ENABLE_EXAMPLES=ON COMPILE_JOBS=3`. Linux compilation does not validate macOS. |
| CircleCI Linux build/tests | For C++ library/tests or build/dependency changes: run `make test_parallel` with the dependency environment and build options of `.circleci/continue_config.yml`'s `pull-request-check`. Do not reproduce disposable CI swap-file or host-cleanup steps on a shared development host. |
| Duplicate Community format | Run `./scripts/format/check_format.sh` before submission when code formatting is applicable, even when Team will check it again. |

Pure documentation changes do not require C++ builds. CI/helper-only changes
require the affected helper regression tests and workflow validation; if they
also change compiler, dependency, test execution or packaging behavior, run the
corresponding checks above. Explain applicability in the PR; do not silently
classify risky changes as unrelated.

Record the tested commit/source revision, platform/toolchain, exact commands and
outcomes in the PR validation section. Keep full logs locally; do not expose
private infrastructure paths or credentials. Missing macOS/Python/toolchain
support is **not** a pass: explicitly report the unvalidated checks and obtain
maintainer confirmation before submitting without them. Likewise report real
failures and obtain confirmation for any exception; do not mask failures or
substitute future main/daily checks for the required pre-submission validation.

Python wheel build and pytest also run automatically on main-target PRs that touch Python, the
C ABI or packaging, but run the contributor-side checks above before submitting. See
[CI routing](ci-routing.md#main-target-pr-check-scope) and [build/test guidance](build-and-test.md).

## Commit messages

- Follow Conventional Commits: `feat:`, `fix:`, `docs:`, `chore:`,
  `refactor:`, etc.
- Commits in this project are expected to carry a DCO `Signed-off-by:`
  trailer.
- **Only humans can legally certify the DCO; AI coding agents must not add
  their own `Signed-off-by` trailer.** The human submitter is responsible for
  reviewing AI-generated changes, ensuring license compliance, and taking
  full responsibility for the contribution.
- **AI agents must NOT invoke `git commit -s`.** `-s` appends a
  `Signed-off-by:` trailer at the very end of the message and inserts a
  blank line before it if other trailers are present, which separates the
  human sign-off from the `Assisted-by:` line and reverses the required
  order. Instead, write both trailers directly in the commit message body.
  Derive the human identity from the active git configuration
  (`git config user.name` and `git config user.email`) and format it as
  `Signed-off-by: <Name> <email>`.
- For changes produced with AI assistance, attribute the agent with an
  `Assisted-by:` trailer in the form `Assisted-by: AgentName:ModelVersion`
  (see the [Linux kernel AI Coding Assistants policy](https://docs.kernel.org/process/coding-assistants.html)).
  Determine `AgentName` and `ModelVersion` at execution time from the active
  agent name and model name (for example
  `Assisted-by: OpenCode:claude-opus-4.7`).
- **Trailer order and spacing**: a single blank line separates the subject
  (and optional body) from the trailer block. Inside the trailer block,
  place the human `Signed-off-by:` first and the `Assisted-by:` line
  immediately after, with **no blank line between them**. Example:

  ```
  docs: reorganize agent guidance

  Signed-off-by: Jane Doe <jane@example.com>
  Assisted-by: OpenCode:claude-opus-4.7
  ```
- When using skip-CI commit messages, follow the repository convention and
  place `[skip ci]` at the **beginning** of the subject line.

## PR description progress table

Pull requests targeting `main` include a bot-managed HTML progress table at the
top of the PR description, delimited by `<!-- vsag-pr-progress:start -->` and
`<!-- vsag-pr-progress:end -->` (initialized in
[`.github/pull_request_template.md`](../../.github/pull_request_template.md)).

- **Single writer:** `@vsag-bot` is the sole writer of this managed region. It
  updates the table automatically from live review, CI (`PR CI Gate` / `Docs
  Gate`), maintainer authorization, risk-check, and merge events. Table text
  and emojis are display-only and never grant authorization or bypass checks.
- **When opening a PR:** keep the initialized `<!-- vsag-pr-progress:start -->`
  … `<!-- vsag-pr-progress:end -->` block at the top of the description
  verbatim. Do **not** prefill runtime states (`✅`, `⏳`, `⚠️`, `❌`), model
  names, approver handles, or `PASS`/`SKIP`/`TOTAL` test counts.
- **When updating an existing PR description:** full-body edits such as
  `gh pr edit --body-file ...` from a stale local draft will wipe out the
  progress table. Before editing an open PR's description, fetch the current
  live body (for example `gh pr view <number> --json body --jq .body`), keep
  the entire `<!-- vsag-pr-progress:start -->` … `<!-- vsag-pr-progress:end -->`
  region verbatim, and modify only the author-owned Markdown outside those
  markers. Do not remove, truncate, or hand-edit the table cells.

## Maintainer approval, hold controls, and automatic squash merge

For pull requests targeting `main`, `@vsag-bot` tracks maintainer merge
authorization separately from the dual-bot reviews (`@vsag-bot` and
`@vsag-lgtm`, configured in `.github/ci-approval.json`) that admit PR CI (see
[`CONTRIBUTING.md`](../../CONTRIBUTING.md#maintainer-approval-and-automatic-squash-merge)
and [Epic #3352](https://github.com/antgroup/vsag/issues/3352)):

- **Maintainer commands:** allowlisted maintainers authorize merging with
  `/approve` (persisting across subsequent commits) and revoke with
  `/approve cancel`.
- **Implicit authorization for maintainer-authored PRs:** non-draft PRs opened
  under an allowlisted maintainer's GitHub account are implicitly authorized
  and are squash-merged directly by `@vsag-bot` once both designated review
  bots, required branch checks (`DCO`, `Mergify Merge Protections`, and
  `PR CI Gate`), and the `@vsag-bot` Risk Check stage pass.
- **Mandatory hold rule for agents:** because a non-draft PR opened under an
  allowlisted maintainer's account can auto-merge as soon as automated checks
  pass, coding agents **must** open the PR as a **Draft** or apply the
  `kind/hold` label whenever the user has not explicitly instructed the agent
  to land the PR automatically (for example, work in progress or PRs requiring
  human inspection before merge).
- **Active `/ignore` findings pause auto-merge:** PRs with any active inline
  `/ignore` finding do not auto-merge and require manual maintainer merge.

## Pull request labels

Every pull request **must** have two labels before it can be merged:

- A `kind/*` label for the type of change: `kind/bug` (bug fix),
  `kind/feature` (new feature), `kind/improvement` (refactor, chore, or minor
  improvement), or `kind/documentation` (documentation change).
- A `version/*` label matching the target release line; do not copy a version
  from an old PR or documentation example.

`kind/epic` is reserved for maintainer-managed epic tracking issues. AI agents
must never apply it to a pull request or issue.

`vsag-bot` automatically applies these labels. Create the PR without requiring
manual `--label` arguments, then inspect the labels after automation runs. If a
label is missing or inaccurate, add or correct it when authorized, or ask a
maintainer when you lack label permissions. Do not treat automation as proof
that the labels are complete or correct. Automatic labeling of both categories
is visible, for example, in [PR #3335](https://github.com/antgroup/vsag/pull/3335).

The label requirement remains: `.github/mergify.yml` enforces `kind/*` and
`version/*` on PRs targeting `main`. Its label-presence rules do not currently
cover release branches. Mergify also adds `area/*` and `module/*` labels from
changed paths; contributors do not need to pre-populate those labels.

Do **not** assign a milestone to a pull request. Milestones are used only for
issues scheduled for future, unreleased versions (including bugs that should be
fixed before release) and are managed during triage or by `vsag-bot`. See
[`.github/ISSUE_TEMPLATE/ISSUE_GUIDE.md`](../../.github/ISSUE_TEMPLATE/ISSUE_GUIDE.md#milestones).

## Linking an issue

PRs labeled `kind/bug` or `kind/feature` **must** reference an existing
issue in the PR description using a GitHub-recognized auto-closing keyword
(`close[sd]?`, `fix(e[sd])?`, `resolve[sd]?`, case-insensitive, optionally
with a colon), followed by `#N`, `owner/repo#N`, or a full issue URL.
Examples:

```text
Fixes: #1234
Closes #1234
Resolves: antgroup/vsag#999
Closes: https://github.com/antgroup/vsag/issues/100
```

`kind/improvement` and `kind/documentation` PRs are exempt — link an issue
only if it helps reviewers. The issue-number placeholder in
`.github/pull_request_template.md` lives inside an HTML comment and does
**not** satisfy the rule on its own; replace it with a real reference.

Enforcement happens in two places:

1. The `PR Metadata` workflow (`.github/workflows/pr-issue-link.yml`) runs
   its `Issue Link` job on opened, edited, reopened, synchronize, labeled and
   unlabeled PR events targeting `main` or `0.*` branches. It reads the current
   PR body and labels, so automatic labeling can trigger validation too.
2. The Mergify `merge_protections` rule `Require linked issue for feature/bug
   PRs` enforces the issue reference on those target branches independently.
   See [CI routing](ci-routing.md) for required-check guidance; do not configure
   a required check using the obsolete name `PR Issue Link Check`.

## Documentation expectations

Update relevant docs when behavior changes:

- `README.md` for user-facing features or examples.
- `DEVELOPMENT.md` for build or environment changes.
- `CONTRIBUTING.md` for workflow or contribution policy changes.
- Website docs under `docs/docs/{en,zh}/src/` together with any related
  in-repo READMEs (`tools/eval/README.md`, `tools/eval/README_zh.md`, etc.).
  Keep English and Chinese versions in sync, follow
  [`docs/agents/docs-style-guide.md`](docs-style-guide.md) (plain writing rules,
  `<!-- vsag-doc -->` metadata headers, and `book.toml` `[output.html.redirect]`
  entries when moving or merging pages).
- Run `node .github/scripts/check-docs.mjs` after documentation or referenced
  source-path changes (and `node --test .github/scripts/check-docs.test.mjs`
  when modifying `.github/scripts/check-docs.mjs`).
