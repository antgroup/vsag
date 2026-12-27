# Contributing to VSAG

First of all, thanks for taking the time to contribute to vsag! It's people like you that help vsag come to fruition. :tada:

The following are a set of guidelines for contributing to vsag. Following these guidelines helps contributing to this project easy and transparent. These are mostly guideline, not rules. Use your best judgment, and feel free to propose changes to this document in a pull request.

As for everything else in the project, the contributions to vsag are governed by our [Code of Conduct](CODE_OF_CONDUCT.md).

## Contribution Checklist

Before you make any contributions, make sure you follow this list.

-   Read [Contributing to vsag](CONTRIBUTING.md).
-   Check if the changes are consistent with the [coding style](CONTRIBUTING.md#coding-style), and format your code accordingly.
-   Run [tests](CONTRIBUTING.md#run-tests-with-code-coverage) and check your code coverage rate.
-   Reduced PR CI does not waive local validation. Follow the [pre-submission checklist](docs/agents/contribution-workflow.md#required-validation-before-opening-or-updating-a-pr) for checks moved out of PR CI and report any unvalidated platforms.

## What contributions can I make?

Contributions to vsag fall into the following categories.

1.  To report a bug or a problem with documentation, please file an [issue](https://github.com/antgroup/vsag/issues/new/choose) providing the details of the problem. If you believe the issue needs priority attention, please comment on the issue to notify the team. You can also let an AI agent draft the issue body for you — see `.github/ISSUE_TEMPLATE/ISSUE_GUIDE.md` and `tools/issue-helper/`.
2.  To propose a new feature, please file a new feature request [issue](https://github.com/antgroup/vsag/issues/new/choose). Describe the intended feature and discuss the design and implementation with the team and community. Once the team agrees that the plan looks good, go ahead and implement it, following the [Contributing code](CONTRIBUTING.md#contributing-code).
3.  To implement a feature or bug-fix for an existing outstanding issue, follow the [Contributing code](CONTRIBUTING.md#contributing-code). If you need more context on a particular issue, comment on the issue to let people know.

## How can I contribute?

### Contributing code

If you have improvements to vsag, send us your pull requests! For those just getting started, see [GitHub workflow](#github-workflow). Make sure to refer to the related issue in your pull request's comment.

### GitHub workflow

Please create a new branch from an up-to-date main on your fork.

1.  Fork the repository on GitHub.
2.  Clone your fork to your local machine with `git clone git@github.com:<yourname>/vsag.git`.
3.  Create a branch with `git checkout -b my-topic-branch`.
4.  Make your changes, commit, then push to to GitHub with `git push --set-upstream origin my-topic-branch`.
5.  Visit GitHub and make your pull request.

If you have an existing local repository, please update it before you start, to minimize the chance of merge conflicts.

```shell
git remote add upstream git@github.com:antgroup/vsag.git
git checkout main
git pull upstream main
git checkout -b my-topic-branch
```

### VSAG Bot slash commands

When opening an Issue or PR, use these commands to set labels you can confidently
identify. Pick the right Issue template first, then post any needed commands in
a comment after filing. PR authors can put `/kind` and `/version` on separate
lines in the PR description when opening or editing it. For example:

```text
/kind feature
/version 1.2
```

Set a version only if you know the target release (or the affected release for
a bug Issue); the example version is not a default. Verify the labels after
the bot runs. Use an Issue comment, not the Issue description. In PR
descriptions, put commands outside code blocks, quotes, and HTML comments.

| Command | What it does | Who can use it |
| --- | --- | --- |
| `/kind <kind>` | Switch to an existing `kind/*` label. | Anyone, including first-time contributors. |
| `/version <x.y>`, `/unversion <x.y>` | Set or remove a version. PRs keep one target version; bug Issues can track multiple affected versions. | Contributors and above. |
| `/module <module>`, `/area <area>` | Add an existing module or area label. | Contributors and above. |
| `/label <label>`, `/unlabel <label>` | Add or remove a label, subject to label-specific restrictions. | Contributors and above. |
| `/assign [@user]`, `/unassign [@user]` | Add or remove an assignee; omit the username to act on yourself. | Contributors and above. |
| `/handover [@user]` | Replace current assignees with one user, or yourself if omitted. | Contributors and above. |
| `/review [#PR]` | Request an AI review of the current or specified PR. | Contributors and above. |
| `/ignore <reason>`, `/unignore` | [Ignore or restore an inline finding](#ignoring-a-review-finding) by replying to the bot in its thread. | PR author (P1/P2) or allowlisted maintainer (P0/P1/P2). |
| `/approve`, `/approve cancel` | [Grant or revoke early maintainer merge authorization](#maintainer-approval-and-automatic-squash-merge) for a `main`-target PR. | Allowlisted maintainers. |
| `/retest`, `/test all` | Rerun failed CI or all CI for the PR's current commit, respectively. | Contributors and above. |
| `/investigate-versions` | Request an affected-version investigation on a `kind/bug` Issue. | Contributors and above. |
| `/ai-fix` | Request an AI fix for an eligible Issue. | Contributors and above. |

“Contributors and above” means GitHub identifies you as a contributor,
collaborator, member, or owner. First-time contributors can use `/kind` but
should leave other label changes to triage. Apart from the two PR description
commands, use comments. Tasks such as AI Review and CI reruns also depend on
the associated feature being available.

### Ignoring a review finding

If a finding from `@vsag-bot` does not apply, **reply directly to that
inline finding**, not in the main PR conversation. Start your reply with
`/ignore` and give a specific reason (at least 10 visible characters):

```text
/ignore The API allows any result order. Sorting would change the performance contract.
```

- **P1 and P2:** the PR author or an allowlisted maintainer can ignore the finding.
- **P0:** only an allowlisted maintainer can ignore the finding.

The bot resolves the thread and updates a single **Ignored findings**
comment. The `@vsag-bot Review` cell links to it as `Ignored: N (Ref)`
while any decisions are active. Resolving a thread manually is not an
ignore decision.

When a complete review of the current commit has no remaining P0/P1
blockers, the bot can submit **APPROVED** with a link to the summary.
This satisfies the bot review requirement for PR CI without bypassing
other checks. You do not need to post `/review` just to apply the decision.

To withdraw, reply `/unignore` directly in the thread or reopen it.
An allowlisted maintainer can withdraw any decision. The PR author can
withdraw P1/P2 decisions or their own. A restored blocker causes the bot
to request changes again. Unrelated pushes can preserve an ignore, but
changed code or a different finding at that location requires fresh review.

### Maintainer approval and automatic squash merge

For PRs targeting `main`, early maintainer authorization is tracked separately
from the automated reviews (`@vsag-bot` and `@vsag-lgtm`, configured in
`.github/ci-approval.json`) that release PR CI (tracked in
[Epic #3352](https://github.com/antgroup/vsag/issues/3352); behavior depends on
bot rollout):

- **Grant or revoke authorization:** an allowlisted maintainer can comment
  `/approve` on a PR to authorize merging once both designated review bots,
  required branch checks (`DCO`, `Mergify Merge Protections`—including
  `kind/*`, `version/*`, and a linked issue for `kind/bug` / `kind/feature`—and
  `PR CI Gate`), and the external `@vsag-bot` **Risk Check** stage (displayed
  in the PR Progress table to verify readiness and change risk before landing)
  all pass on the current commit. Valid authorization persists across
  subsequent pushes until revoked with `/approve cancel`.
- **Maintainer-authored PRs:** a non-draft PR targeting `main` opened by an
  allowlisted maintainer is implicitly authorized and will be squash-merged
  directly by `@vsag-bot` (separate from the opt-in Mergify merge queue) once
  all automated reviews, required checks, and Risk Check pass.
- **How to hold a PR:** if a PR should **not** be automatically merged, keep it
  as a **Draft** or apply the `kind/hold` label (for example via
  `/label kind/hold`). `kind/hold` is enforced by the external `@vsag-bot`
  auto-merge workflow rather than `.github/mergify.yml`; removing `kind/hold`
  or marking the PR ready for review resumes `@vsag-bot` merge evaluation.
- **Active ignored findings pause auto-merge:** if a PR has any active `/ignore`
  decision (`Ignored: N (Ref)` with `N > 0`), `@vsag-bot` will not auto-merge
  it; a human maintainer must review the ignored-findings summary and merge
  manually.

The PR progress table at the top of the description is display-only; editing
table text or emojis never grants authorization or bypasses checks.

### General guidelines

Before sending your pull requests for review, make sure your changes are consistent with the guidelines and follow the vsag coding style.

-   Include unit tests when you contribute new features, as they help to prove that your code works correctly, and also guard against future breaking changes to lower the maintenance cost.
-   Bug fixes also require unit tests, because the presence of bugs usually indicates insufficient test coverage.
-   Keep API compatibility in mind when you change code in vsag. Reviewers of your pull request will comment on any API compatibility issues.
-   When you contribute a new feature to vsag, the maintenance burden is (by default) transferred to the vsag team. This means that the benefit of the contribution must be compared against the cost of maintaining the feature.

### Developer Certificate of Origin (DCO)

All contributions to this project must be accompanied by acknowledgment of, and agreement to, the [Developer Certificate of Origin](https://developercertificate.org/). Acknowledgment of and agreement to the Developer Certificate of Origin _must_ be included in each commit message and _must_ take the form of `Signed-off-by: {{Full Name}} <{{email address}}>` (without the `{}`). Contributions without this acknowledgment will be required to add it before being accepted. If contributors are unable or unwilling to agree to the Developer Certificate of Origin, their contribution will not be included.

Contributors sign-off that they adhere to DCO by adding the following Signed-off-by line to commit messages:

```text
This is my commit message

Signed-off-by: Random J Developer <random@developer.example.org>
```

For human-authored commits, Git has a `-s` command line option to append this automatically to your commit message:

```shell
$ git commit -s -m 'This is my commit message'
```

For AI-assisted changes, follow the [commit-message guidance](docs/agents/contribution-workflow.md#commit-messages): agents must write the human `Signed-off-by:` followed immediately by `Assisted-by: <AgentName>:<ModelVersion>` and must not invoke `git commit -s`. DCO applies to commits, not issue or PR comments.

## Coding Style
The coding style used in vsag generally follow [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html).
And we made the following changes based on the guide:

-   4 spaces for indentation
-   Adopt .cpp file extension instead of .cc extension
-   100-character line length

### Format code

**Important**: VSAG requires **clang-format version 20 EXACTLY**. Do not use higher or lower versions as they may produce different formatting.

Install clang-format-20:
```shell
# Ubuntu/Debian
$ sudo apt-get install clang-format-20
```

To format the code:
```shell
$ make fmt
```

The format script will automatically verify you're using clang-format-20 and will fail if a different version is detected.

### Run clang-tidy

**Important**: VSAG requires **clang-tidy version 20 EXACTLY**. Do not use higher or lower versions as they may produce different diagnostics.

Install clang-tidy-20:
```shell
# Ubuntu/Debian
$ sudo apt-get install clang-tidy-20
```

To run lint checks:

`make lint` reads compile commands from `build-release/`, so run `make release` first.

```shell
$ make release
$ make lint
```

To apply clang-tidy fixes in place:
```shell
$ make fix-lint
```

The lint wrapper will automatically verify you're using clang-tidy-20 and will fail if a different version is detected.

## Run tests with code coverage

Before submitting your PR, make sure you have run unit test, and your code coverage rate is >= 90%.

Install lcov
```shell
$ sudo apt-get install lcov
```
Compile with coverage flags, run tests, and collect the coverage report:
```shell
$ make cov
$ VSAG_TEST_SEED=424242 bash scripts/testing/test_parallel_bg.sh
$ bash scripts/coverage/collect_cpp_coverage.sh
$ bash scripts/coverage/check_cov.sh
```

This matches the CI source population: maintained production code under `src/` and public headers under `include/`, excluding the generated `src/version.h` and vendored `include/vsag/expected.hpp`. The collector retains branch records and writes normalized repository-relative paths to `coverage/coverage.info`.

SIMD pull requests targeting `main` also receive a bounded pre-merge comparison against the PR base: measured
patch lines must reach 80%, and SIMD-scoped line coverage must not regress. This partial-suite
result is separate from full-project coverage; other C++ areas are not yet protected by it.
See the [testing guide](docs/docs/en/src/development/testing.md#pre-merge-simd-stage) for details.

## Pull Request Labels

Every pull request **must** have the following two labels before it can be merged:

-   A **`kind/*`** label indicating the type of change: `kind/bug` (bug fix), `kind/feature` (new feature), `kind/improvement` (refactor, chore, or minor improvement), or `kind/documentation` (documentation change).
-   A **`version/*`** label matching the target release line.

`vsag-bot` applies these labels automatically; you do not need to supply them when creating a PR. Check the result after automation runs and correct missing or inaccurate labels, or ask a maintainer if you lack permissions. Do not copy a version label from an old example. Mergify also adds path-based `area/*` and `module/*` labels.

The current Mergify label-presence protections apply to PRs targeting `main`: merging is blocked until both categories are present. See the [agent label guidance](docs/agents/contribution-workflow.md#pull-request-labels) for details.

Do not assign a milestone to a pull request. Milestones are reserved for issues scheduled for future, unreleased versions (including bugs that should be fixed before release) and are managed during triage or by `vsag-bot`; see [`.github/ISSUE_TEMPLATE/ISSUE_GUIDE.md`](.github/ISSUE_TEMPLATE/ISSUE_GUIDE.md#milestones).

## Linking an Issue

PRs labeled **`kind/bug`** or **`kind/feature`** must reference an existing
issue in the PR description using a GitHub-recognized auto-closing keyword,
so the issue closes automatically when the PR merges:

```text
Fixes: #1234
Closes: #1234
Resolves: #1234
```

Cross-repo references (`owner/repo#1234`) and full issue URLs are also
accepted. PRs labeled `kind/improvement` or `kind/documentation` are
exempt from this requirement.

This rule is enforced by:

1.  The `Issue Link` job in the `PR Metadata` workflow, triggered by PR
    creation, edits, reopening, code updates and label additions/removals
    targeting `main` or `0.*` branches.
2.  A Mergify `merge_protections` rule that independently enforces the issue
    reference on those target branches. See [CI routing](docs/agents/ci-routing.md)
    for required-check guidance.

If the check fails, edit the PR description to add the required keyword
and the check will re-run automatically.

## Commit message and skip CI

-   Follow Conventional Commits in the subject line, such as `feat:`, `fix:`, `docs:`, or `chore:`.
-   If you need to skip CI, put `[skip ci]` at the beginning of the commit subject.

Example:

```text
[skip ci] docs: update contribution examples
```

### Community and team CI

PR CI uses a common routing entry point. GitHub-hosted community checks remain
available to every contributor. An opt-in team Linux path reads its contributor
allowlist exclusively from `.github/maintainers.json` on `main`; personal forks
are supported. Compilation on the team path uses 16 jobs. See [CI routing and rollback](docs/agents/ci-routing.md)
for activation prerequisites, required-check migration, and manual fallback.
