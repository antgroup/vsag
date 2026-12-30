<!-- vsag-doc
tier: 3
category: project
status: recommended
-->

# Release Notes

The website keeps one release notes page per `MAJOR.MINOR` series. That page covers the first
release of the series and every later patch. For the full per-tag pull request list, release
assets, and contributor credits, see [GitHub Releases](https://github.com/antgroup/vsag/releases).

## Release series

| Series | First release | Latest patch | Branch | Status |
| --- | --- | --- | --- | --- |
| [VSAG 1.1](release_notes/v1.1.md) | [v1.1.0](https://github.com/antgroup/vsag/releases/tag/v1.1.0), October 24, 2026 | `v1.1.0` | `main` | Latest feature release |
| [VSAG 1.0](release_notes/v1.0.md) | [v1.0.0](https://github.com/antgroup/vsag/releases/tag/v1.0.0), July 12, 2026 | [v1.0.4](https://github.com/antgroup/vsag/releases/tag/v1.0.4), December 18, 2026 | `1.0` | Long-term support (LTS) |

Dates are GitHub Release publication dates (UTC). VSAG 1.0 is maintained as an LTS line on the
`1.0` branch, so its patches can ship after `v1.1.0` (as `v1.0.3` and `v1.0.4` did). Most patch changes are
backports from `main`.

## Version and note grouping

- Release tags use the `vMAJOR.MINOR.PATCH` form.
- The website groups tags by `MAJOR.MINOR`, so each page can describe the whole series. Each new
  patch release updates the existing series page instead of adding a new page.
- Future series follow the same layout: `v1.2`, `v2.0`, and so on.

## Getting a specific version

### C++ / source

```bash
git checkout vX.Y.Z
make release
```

Each GitHub Release also attaches prebuilt Linux `x86_64` C++ archives,
`vsag-vX.Y.Z-cxx11-abi.tar.gz` and `vsag-vX.Y.Z-pre-cxx11-abi.tar.gz`. See
[Installation](../guide/installation.md) for the ABI and glibc baseline of each archive.

### Python

`pyvsag` is versioned separately from the core C++ tags, and not every core tag has a matching
`pyvsag` release. Check [PyPI](https://pypi.org/project/pyvsag/) for the published versions, then
pin an exact version:

```bash
pip install pyvsag==X.Y.Z
```

- **Current wheels:** the current release workflow and its `X.Y.0.devN` development releases
  publish three `py3-none` wheels per version, each covering CPython 3.10 and later:
  - `manylinux_2_28_x86_64` and `manylinux_2_28_aarch64` (Linux, glibc 2.28 or later);
  - `macosx_15_0_arm64` (macOS 15 or later on Apple Silicon).
- **Older wheels:** earlier stable releases such as `0.18.5` shipped one
  `manylinux2014` wheel per CPython version, as old as CPython 3.6. Pin one of those releases if
  you need an older interpreter or glibc.
- **Development builds:** `pip install --pre pyvsag` installs the newest development build.

The repository also contains C and Node.js/TypeScript bindings, each with its own release cadence.
Check the release series page and the repository examples for their support and packaging state.

## Upgrade guidance

- Read the compatibility section of the target series before upgrading. VSAG 1.1, for example,
  removes the `hnsw` and `diskann` indexes. See
  [VSAG 1.1 compatibility notes](release_notes/v1.1.md#compatibility-and-upgrade-notes-from-v10).
- When the serialization format changes, check old artifacts in a staging environment first. Use
  [binary compatibility verification](../tuning/runtime_integration.md#binary-compatibility-verification).
- For [RaBitQ Split](../quantization/rabitq_split.md) and standard
  [RaBitQ](../quantization/rabitq.md) with PCA reduction and `ip` or `cosine`,
  upgrade all readers before writing snapshots with newly trained models.
  Older readers cannot load the new model header. Existing indexes keep their
  original scoring convention until rebuilt.
- Roll out to production gradually. Use the
  [performance evaluation tool](../tuning/autotune_and_eval.md#evaluation-tool) to compare recall,
  latency, and resource use.

For the complete patch-level history, see
[all VSAG releases on GitHub](https://github.com/antgroup/vsag/releases).
