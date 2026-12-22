<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# Community

VSAG is an open-source vector indexing library initiated by Ant Group and developed on GitHub. Users, engineers, and researchers are welcome to report issues, review designs, and contribute improvements.

## Channels

- **GitHub Issues** — bug reports, feature requests, and design proposals at <https://github.com/antgroup/vsag/issues> (see also [Filing Issues with an AI Agent](filing_issues_with_agent.md)).
- **GitHub Discussions** — open-ended Q&A and usage discussions when enabled on the repository.
- **Pull Requests** — all code, documentation, and example changes go through pull requests; see [Contributing to VSAG](../development/contributing.md).
- **DingTalk / WeChat groups** — current community chat links, when active, are listed at the top of the repository README.

## Governance

- Maintainers review pull requests, manage releases, and triage issues.
- Every pull request targeting `main` requires maintainer authorization (`/approve`, or implicit on an allowlisted maintainer's own non-draft PR), approval from both review bots (`@vsag-bot` and `@vsag-lgtm`), passing `DCO`, `Mergify Merge Protections`, and `PR CI Gate` checks, and a passing `@vsag-bot` Risk Check before automatic squash merge.
- Mergify requires both a `kind/*` label and a `version/*` label on every pull request targeting `main`; see [Contributing to VSAG](../development/contributing.md).

## Ways to Contribute

- **Documentation** — fix inaccuracies, clarify parameters, or improve bilingual parity under `docs/docs/`.
- **Examples** — add runnable C++ or Python walkthroughs under `examples/cpp/` or `examples/python/`.
- **Benchmarks** — reproduce or extend evaluation results using the [benchmarks guide](../tuning/autotune_and_eval.md#benchmarks).
- **Ecosystem integrations** — build language bindings or database adapters.
- **Technical blog posts** — contribute articles on algorithms or production deployments under `docs/blog/`.

## Code of Conduct

Participation in VSAG follows the [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/). Keep feedback technical, constructive, and respectful.

## See also

- [Contributors](../misc/contributors.md)
- [Related Projects](related_projects.md)
