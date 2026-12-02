#!/usr/bin/env bash
# Validate an unpacked release C++ archive: layout, build metadata, embedded version and the
# public C++ entry points users link against. The matching-ABI client run performed by
# check_compatibility.sh remains the authoritative ABI check; static libstdc++ contributes
# unrelated cxx11 ABI strings, so no blanket ABI-tag assertion is made here.
# Usage: check_cxx_archive.sh PREFIX TAG
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 PREFIX TAG" >&2
    exit 2
fi
if [[ ! -d "$1" ]]; then
    echo "::error::Install prefix '$1' does not exist." >&2
    exit 1
fi
prefix=$(cd "$1" && pwd)
tag=$2

fail() {
    echo "::error::$1" >&2
    exit 1
}

if ! [[ "$tag" =~ ^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
    fail "Release tag must be vX.Y.Z, got '$tag'."
fi
version=${tag#v}

# 1. Public headers that every supported client includes.
for header in vsag/vsag.h vsag/factory.h; do
    [[ -f "$prefix/include/$header" ]] || fail "Archive is missing the public header include/$header."
done

# 2. Imported CMake package used by find_package(vsag CONFIG).
config="$prefix/lib/cmake/vsag/vsagConfig.cmake"
[[ -f "$config" ]] || fail "Archive is missing the CMake package config lib/cmake/vsag/vsagConfig.cmake."

# 3. The shared library that ships with the archive (libvsag.so is a version symlink chain).
library=
while IFS= read -r candidate; do
    library=$candidate
    break
done < <(find "$prefix/lib" -maxdepth 1 -type f -name 'libvsag.so*' -print | LC_ALL=C sort)
[[ -n "$library" ]] || fail "Archive is missing lib/libvsag.so."

# 4. The version embedded at build time must be exactly the final release version. The marker is
#    delimited so a library built from another revision (for example v9.9.90 or v9.9.9-dirty)
#    cannot satisfy the check by embedding the tag as a substring.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
strings -a "$library" > "$work/strings"
if ! grep -Fxq -- "VSAG_RELEASE_VERSION=$tag" "$work/strings"; then
    fail "libvsag.so does not embed the release version marker 'VSAG_RELEASE_VERSION=$tag'; the archive was not built from the pinned tagged commit."
fi

# 5. Build metadata added to the archive by the release workflow.
build_info="$prefix/BUILD_INFO"
[[ -f "$build_info" ]] || fail "Archive is missing BUILD_INFO."
build_info_value() {
    sed -n "s/^$1=//p" "$build_info" | head -n 1
}
recorded_tag=$(build_info_value tag)
recorded_version=$(build_info_value version)
recorded_commit=$(build_info_value commit)
[[ "$recorded_tag" == "$tag" ]] ||
    fail "BUILD_INFO tag '$recorded_tag' does not match the release tag '$tag'."
[[ "$recorded_version" == "$version" ]] ||
    fail "BUILD_INFO version '$recorded_version' does not match the release version '$version'."
if ! [[ "$recorded_commit" =~ ^[0-9a-f]{40}$ ]]; then
    fail "BUILD_INFO commit '$recorded_commit' is not a full lowercase 40-character SHA."
fi

# 6. Public entry points must be dynamically exported, whatever the libstdc++ ABI.
nm -D --defined-only -C "$library" > "$work/symbols"
exported() {
    grep -Eq " [TtWw] $1\$" "$work/symbols"
}
exported 'vsag::init\(\)' || fail "libvsag.so does not export vsag::init()."
exported 'vsag::version(\[abi:cxx11\])?\(\)' || fail "libvsag.so does not export vsag::version()."
exported 'vsag::Factory::CreateIndex\(.*' || fail "libvsag.so does not export vsag::Factory::CreateIndex(...)."

echo "C++ archive checks passed for $tag ($library, commit $recorded_commit)"
