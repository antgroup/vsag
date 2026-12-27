#!/usr/bin/env bash
# Tag the checked-out pinned release commit so that git describe, CMake and setuptools_scm all
# derive exactly the release version. Usage: tag_source.sh TAG SHA
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 TAG SHA" >&2
    exit 2
fi
tag=$1
sha=$2

if ! [[ "$tag" =~ ^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
    echo "::error::Release tag must be vX.Y.Z, got '$tag'." >&2
    exit 1
fi
if ! [[ "$sha" =~ ^[0-9a-f]{40}$ ]]; then
    echo "::error::Release SHA must be a full lowercase 40-character SHA, got '$sha'." >&2
    exit 1
fi

head=$(git rev-parse HEAD)
if [[ "$head" != "$sha" ]]; then
    echo "::error::Checked out commit '$head' does not match the pinned release SHA '$sha'." >&2
    exit 1
fi
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "::error::The pinned source tree has tracked modifications." >&2
    exit 1
fi

if existing=$(git rev-parse -q --verify "refs/tags/$tag^{commit}"); then
    if [[ "$existing" != "$sha" ]]; then
        echo "::error::Local tag '$tag' points to '$existing', not '$sha'." >&2
        exit 1
    fi
else
    git tag "$tag" "$sha"
fi

described=$(git describe --tags --always --dirty --match 'v*')
if [[ "$described" != "$tag" ]]; then
    echo "::error::git describe returned '$described' instead of '$tag'; another v* tag on" \
        "'$sha' would change the package and embedded version." >&2
    exit 1
fi
echo "Pinned source $sha is tagged $tag"
