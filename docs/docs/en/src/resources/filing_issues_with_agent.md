<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# Filing Issues with an AI Agent

Use an AI coding agent (Claude Code, OpenCode, or Codex) with VSAG's `/create-issue` slash command to draft and submit a GitHub issue. The agent selects the matching issue template, fills in required fields, and creates the issue through GitHub CLI (`gh`) after you approve the draft.

This page covers the user-facing steps. The canonical prompt that the agent executes lives in [`.github/agent-prompts/create-issue.md`](https://github.com/antgroup/vsag/blob/main/.github/agent-prompts/create-issue.md).

## Prerequisites

- A GitHub account.
- One supported AI coding agent installed locally: [Claude Code](https://docs.claude.com/en/docs/claude-code/overview), [OpenCode](https://opencode.ai/), or Codex.
- `git` installed on your machine.

## 1. Install and sign in to GitHub CLI (`gh`)

Install `gh` using the [GitHub CLI quickstart](https://docs.github.com/en/github-cli/github-cli/quickstart), then sign in from your terminal:

```bash
gh auth login
```

Select **GitHub.com**, choose an authentication protocol (such as HTTPS), and finish the browser sign-in flow.

## 2. Verify your `gh` login

```bash
gh auth status
```

Confirm that GitHub.com authentication is active before continuing.

## 3. Clone the VSAG repository

```bash
git clone https://github.com/antgroup/vsag.git
cd vsag
```

Start your agent inside the `vsag/` directory so it loads `/create-issue` and its prompt files from the repository.

## 4. Launch your agent inside the repo

From `vsag/`, start your agent:

```bash
# Claude Code
claude

# OpenCode
opencode

# Codex CLI
codex
```

## 5. Run `/create-issue`

Invoke `/create-issue` in the agent prompt and describe the problem or request in plain text:

```text
/create-issue HGraph build crashes when dim=0; want a clear error instead.
```

The agent runs five steps:

1. Selects the matching template under [`.github/ISSUE_TEMPLATE/`](https://github.com/antgroup/vsag/tree/main/.github/ISSUE_TEMPLATE).
2. Asks follow-up questions when required fields are missing.
3. Drafts the issue body with code or doc references in `path:line` form.
4. Shows the draft for your review.
5. Submits the issue with `gh issue create` after you confirm.

Ask the agent to revise wording, add reproduction steps, change templates, or attach logs before confirming submission.

## Tips

- Include the index type, JSON parameters, dataset shape, error message, and platform when reporting a bug.
- Describe the workload and expected API or behavior when requesting a feature.
- Do **not** add `Signed-off-by:` to issues; DCO sign-off applies only to commits.
- To create issues from the shell without an interactive agent, run [`tools/issue-helper/new-issue.sh`](https://github.com/antgroup/vsag/blob/main/tools/issue-helper/new-issue.sh).

## See also

- [Community](community.md)
- [Contributing to VSAG](../development/contributing.md)
