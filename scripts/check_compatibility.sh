#!/usr/bin/env bash

set -euo pipefail

compatibility_index_dir="${COMPATIBILITY_INDEX_DIR:-/tmp}"
build_dir="${BUILD_DIR:-./build-release}"
compatibility_tool="${build_dir}/tools/check_compatibility/check_compatibility"

if [[ ! -x "${compatibility_tool}" ]]; then
    echo "Error: Compatibility tool not found or not executable at ${compatibility_tool}" >&2
    exit 1
fi

# Validate the complete input set before executing any compatibility checks.
# Release inventory/digest verification belongs to the caller's trusted manifest.
python3 - "$compatibility_index_dir" <<'PY_VALIDATE'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
try:
    if not root.is_dir():
        raise ValueError(f"Compatibility input directory does not exist: {root}")
    # Published index files define the cases, as in the Community workflow.
    # A release may also contain parameter files whose index is absent from that release.
    removed = ("_hnsw", "_fresh_hnsw", "_diskann")
    index_identifiers = {path.name[:-len(".index")] for path in root.glob("v*_*.index")}
    sidecar_identifiers = set()
    for suffix in ("_build.json", "_search.json"):
        sidecar_identifiers.update(path.name[:-len(suffix)]
                                   for path in root.glob(f"v*_*{suffix}"))
    for name in sorted(sidecar_identifiers - index_identifiers):
        if not name.lower().endswith(removed):
            print(f"Warning: Orphan compatibility parameters without a published index: {name}",
                  file=sys.stderr)
    identifiers = sorted(name for name in index_identifiers
                         if not name.lower().endswith(removed))
    if not identifiers:
        raise ValueError("No maintained-index compatibility artifacts were found")
    vectors = root / "random_512d_10K.bin"
    if not vectors.is_file() or vectors.stat().st_size != 10000 * 512 * 4:
        raise ValueError(f"Expected complete 20480000-byte vector fixture: {vectors}")
    for name in identifiers:
        for suffix in (".index", "_build.json", "_search.json"):
            path = root / (name + suffix)
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Missing or empty compatibility input: {path}")
            if suffix.endswith(".json"):
                with path.open() as stream:
                    if not isinstance(json.load(stream), dict):
                        raise ValueError(f"Expected JSON object: {path}")
except (OSError, ValueError) as error:
    print(f"Error: {error}", file=sys.stderr)
    sys.exit(1)
PY_VALIDATE

old_version_indexes=()
shopt -s nullglob
for index_file in "${compatibility_index_dir}"/v*_*.index; do
    if [[ -f "$index_file" ]]; then
        name=$(basename "$index_file" .index)
        old_version_indexes+=("$name")
    fi
done
shopt -u nullglob

if [[ ${#old_version_indexes[@]} -eq 0 ]]; then
    echo "Error: No compatibility index files (v*_*.index) found in ${compatibility_index_dir}"
    exit 1
fi

all_success=true
checked_count=0
passed_count=0
skipped_count=0
failed_count=0
aborted_early=false
failed_version=""
total_discovered=${#old_version_indexes[@]}

write_compat_counts() {
    local status_str="$1"
    local note_str="$2"
    if [[ -z "${VSAG_COMPAT_COUNTS_JSON:-}" ]]; then
        return 0
    fi
    python3 - "${VSAG_COMPAT_COUNTS_JSON}" \
        "${VSAG_CI_HEAD_SHA:-}" "${GITHUB_RUN_ID:-1}" "${GITHUB_RUN_ATTEMPT:-1}" \
        "${VSAG_COMPAT_SUITE:-compatibility}" "${VSAG_COMPAT_JOB:-Index Compatibility}" \
        "${VSAG_COMPAT_ROUTE:-community}" "$status_str" \
        "$passed_count" "$skipped_count" "$failed_count" "$total_discovered" \
        "$aborted_early" "$failed_version" "$note_str" <<'PY_COUNTS'
import json
import pathlib
import sys

(
    out_path, head_sha, run_id, run_attempt, suite, job, route, status_str,
    passed_s, skipped_s, failed_s, total_s, aborted_s, failed_ver, note,
) = sys.argv[1:16]
passed = int(passed_s)
skipped = int(skipped_s)
failed = int(failed_s)
total = int(total_s)
available = (aborted_s != "true") and (passed + skipped + failed == total) and total > 0
payload = {
    "schema_version": 1,
    "kind": "suite",
    "head_sha": head_sha,
    "run_id": str(run_id),
    "run_attempt": str(run_attempt),
    "suite": suite,
    "job": job,
    "route": route,
    "status": status_str,
    "counts_available": available,
    "passed": passed if available else None,
    "skipped": skipped if available else None,
    "failed": failed if available else None,
    "total": total if available else None,
    "failed_cases": [failed_ver] if failed_ver else [],
    "note": note,
}
target = pathlib.Path(out_path)
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY_COUNTS
}

for version in "${old_version_indexes[@]}"; do
    case "$(printf '%s' "$version" | tr '[:upper:]' '[:lower:]')" in
        *_hnsw|*_fresh_hnsw|*_diskann)
            echo "Skipping intentionally removed index: $version"
            ((skipped_count += 1))
            continue
            ;;
    esac

    ((checked_count += 1))
    echo "Checking compatibility for: $version"
    if ! "${compatibility_tool}" "$version" "$compatibility_index_dir"; then
        echo "Error: Compatibility check failed for $version"
        ((failed_count += 1))
        failed_version="$version"
        all_success=false
        if (( passed_count + skipped_count + failed_count < total_discovered )); then
            aborted_early=true
        fi
        break
    fi
    ((passed_count += 1))
done

if [[ $checked_count -eq 0 ]]; then
    echo "Error: No maintained-index compatibility artifacts were found" >&2
    write_compat_counts "failed" "No maintained-index compatibility artifacts were found."
    exit 1
elif [ "$all_success" = true ]; then
    echo "All compatibility checks passed"
    write_compat_counts "passed" ""
    exit 0
else
    if [ "$aborted_early" = true ]; then
        write_compat_counts "failed" "Stopped early on first compatibility failure; remaining indexes were not executed."
    else
        write_compat_counts "failed" ""
    fi
    exit 1
fi
