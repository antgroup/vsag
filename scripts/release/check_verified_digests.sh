#!/usr/bin/env bash
# Cross-check the release archives that are about to be published against the digests recorded by
# the archive-verification jobs.
#
# Every successful verification matrix job (GCC 13 / Clang 20 x both libstdc++ ABIs) records
# `sha256sum <archive file name>` for the archive it verified, i.e. the single line
# "<64 hex>  vsag-<tag>-<suffix>.tar.gz", into $RUNNER_TEMP/verified/<compiler>-abi<abi>.sha256.
# Publication is only allowed when all four records are present, each published archive has one
# record per verification job, and every record equals the digest of the uploaded file. The
# build job's SHA256SUMS is an internal consistency check and is not used here.
#
# Usage: check_verified_digests.sh VERIFIED_DIR DIST_DIR TAG
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "usage: $0 VERIFIED_DIR DIST_DIR TAG" >&2
    exit 2
fi
verified=$1
dist=$2
tag=$3

fail() {
    echo "::error::$1" >&2
    exit 1
}

if ! [[ "$tag" =~ ^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
    fail "Release tag must be vX.Y.Z, got '$tag'."
fi
if [[ ! -d "$verified" ]]; then
    fail "Verified digest directory '$verified' does not exist."
fi
if [[ ! -d "$dist" ]]; then
    fail "Archive directory '$dist' does not exist."
fi

expected=( "vsag-$tag-pre-cxx11-abi.tar.gz" "vsag-$tag-cxx11-abi.tar.gz" )
expected_list="${expected[*]}"
# One `sha256sum` record: 64 lowercase hex digits, two spaces, then the bare archive file name.
record_regex='^([0-9a-f]{64})  ([^/[:space:]]+)$'

# 1. One record per verification matrix job.
records=()
while IFS= read -r record; do
    records+=("$record")
done < <(find "$verified" -maxdepth 1 -type f -name '*.sha256' -print | LC_ALL=C sort)
if [[ ${#records[@]} -ne 4 ]]; then
    fail "Expected exactly 4 verified archive digest records (one per verification job); found ${#records[@]}."
fi

# 2. Parse the records: "<64 hex>  <archive file name>" only.
declare -A digests=()
declare -A counts=()
for record in "${records[@]}"; do
    lines=()
    while IFS= read -r line || [[ -n "$line" ]]; do
        [[ -n "$line" ]] && lines+=("$line")
    done < "$record"
    if [[ ${#lines[@]} -ne 1 ]]; then
        fail "Verified digest record '$(basename "$record")' must contain exactly one '<sha256>  <archive>' line; found ${#lines[@]}."
    fi
    line=${lines[0]}
    if ! [[ "$line" =~ $record_regex ]]; then
        fail "Verified digest record '$(basename "$record")' must contain exactly one '<sha256>  <archive>' line; got '$line'."
    fi
    digest=${BASH_REMATCH[1]}
    name=${BASH_REMATCH[2]}
    case " $expected_list " in
        *" $name "*) ;;
        *) fail "Unexpected verified digest record for '$name'; the release publishes only: $expected_list." ;;
    esac
    digests[$name]+="$digest "
    counts[$name]=$(( ${counts[$name]:-0} + 1 ))
done

# 3. Both verification jobs must have digested each archive.
for name in "${expected[@]}"; do
    total=${counts[$name]:-0}
    if [[ "$total" -ne 2 ]]; then
        fail "Expected exactly 2 verified digest records for '$name' (one per verification job); found $total."
    fi
done

# 4. Every recorded digest must describe the file that will be uploaded.
for name in "${expected[@]}"; do
    archive="$dist/$name"
    if [[ ! -f "$archive" ]]; then
        fail "Published archive '$name' is missing from '$dist'."
    fi
    actual=$(sha256sum "$archive" | awk '{print $1}')
    for recorded in ${digests[$name]}; do
        if [[ "$recorded" != "$actual" ]]; then
            fail "Verification jobs recorded digest '$recorded' for '$name' but the published archive digest is '$actual'."
        fi
    done
done

echo "Verified digest records match the published archives: $expected_list"
