#!/usr/bin/env bash
# Validate a standalone VSAG C archive, never a build tree: a C client compiles against the
# packaged headers, links without libstdc++ and runs on the caller's glibc baseline.
# Usage: check_c_archive.sh ARCHIVE TAG [REPORT_DIR]
set -euo pipefail

archive=${1:?usage: check_c_archive.sh ARCHIVE TAG [REPORT_DIR]}
tag=${2:?TAG is required}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../.." && pwd)
client_source=${VSAG_C_CLIENT_SOURCE:-$repo_root/tests/c_client/vsag_c_client.c}
max_glibc=${VSAG_MAX_GLIBC:-2.28}
cc=${CC:-cc}

fail() {
    echo "error: $*" >&2
    exit 1
}

[[ -f "$archive" ]] || fail "archive '$archive' does not exist"
[[ -f "$client_source" ]] || fail "C client '$client_source' does not exist"
tag_re='^v?[0-9]+\.[0-9]+\.[0-9]+'
[[ "$tag" =~ $tag_re ]] || fail "TAG must look like vX.Y.Z, got '$tag'"

# Do not let developer include/search paths mask a broken package.
unset CPATH C_INCLUDE_PATH LIBRARY_PATH LD_LIBRARY_PATH

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/unpack" "$work/client"
tar -xzf "$archive" -C "$work/unpack"
prefix=$work/unpack/vsag-c
[[ -d "$prefix" ]] || fail "archive must contain a top-level 'vsag-c/' directory"

report_dir=${3:-$work/reports}
mkdir -p "$report_dir"
report_dir=$(cd "$report_dir" && pwd)

# Exact layout: nothing but the documented payload, and every required entry present.
for required in README.txt include/vsag/vsag_c_api.h include/vsag/vsag_eval_c_api.h \
    lib/libvsag_c.so; do
    [[ -f "$prefix/$required" ]] || fail "archive is missing 'vsag-c/$required'"
done
while IFS= read -r entry; do
    case "$entry" in
        vsag-c | vsag-c/) ;;
        vsag-c/README.txt | vsag-c/LICENSE | vsag-c/NOTICE) ;;
        vsag-c/include | vsag-c/include/ | vsag-c/lib | vsag-c/lib/) ;;
        vsag-c/include/vsag | vsag-c/include/vsag/) ;;
        vsag-c/include/vsag/*.h) ;;
        vsag-c/lib/libvsag_c.so) ;;
        *) fail "unexpected archive entry '$entry'" ;;
    esac
done < <(tar -tzf "$archive" | LC_ALL=C sort)

library=$prefix/lib/libvsag_c.so

# glibc symbol versions: the highest required version must not exceed the baseline.
readelf --version-info "$library" > "$report_dir/symbol-versions.txt"
while read -r required; do
    highest=$(printf '%s\n%s\n' "$max_glibc" "$required" | sort -V | tail -1)
    if [[ "$highest" != "$max_glibc" ]]; then
        fail "GLIBC_$required exceeds release baseline $max_glibc"
    fi
done < <(grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' "$report_dir/symbol-versions.txt" |
    sed 's/GLIBC_//' | sort -Vu)

# Dynamic dependencies: a fixed allowlist, no C++/Fortran/AIO runtime and no absolute paths.
readelf -d "$library" > "$report_dir/dynamic.txt"
rpath_pattern='\((RPATH|RUNPATH)\).*\[([^]]*:)?/'
if grep -E "$rpath_pattern" "$report_dir/dynamic.txt"; then
    fail "build-machine path leaked into ELF RUNPATH/RPATH"
fi
needed=()
while IFS= read -r dependency; do
    needed+=("$dependency")
done < <(sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' "$report_dir/dynamic.txt" | LC_ALL=C sort -u)
[[ ${#needed[@]} -gt 0 ]] || fail "libvsag_c.so has no DT_NEEDED entries"
for dependency in "${needed[@]}"; do
    case "$dependency" in
        libc.so.6 | libm.so.6 | libpthread.so.0 | libdl.so.2 | librt.so.1 | libgomp.so.1 | \
            ld-linux-x86-64.so.2) ;;
        libstdc++* | libgcc_s* | libgfortran* | libaio* | liburing*)
            fail "libvsag_c.so must not depend on $dependency (link it statically)" ;;
        *) fail "libvsag_c.so depends on $dependency, which is not in the runtime allowlist" ;;
    esac
done

# Exported symbols: only vsag_* is public ABI.
nm -D --defined-only "$library" > "$report_dir/exported-symbols.txt"
mapfile -t exported < <(awk 'NF > 0 { print $NF }' "$report_dir/exported-symbols.txt" |
    LC_ALL=C sort)
[[ ${#exported[@]} -gt 0 ]] || fail "libvsag_c.so exports no dynamic symbols"
declare -A exported_set=()
for symbol in "${exported[@]}"; do
    [[ "$symbol" == vsag_* ]] || fail "libvsag_c.so exports non-vsag symbol '$symbol'"
    exported_set[$symbol]=1
done

# Every function declared by a shipped header must be exported. Each header is preprocessed into a
# temp file first: a process substitution would hide a compiler failure from `set -e`, so the exit
# status is checked explicitly before the declarations are parsed.
declare -A declared=()
preprocessed=$work/preprocessed.h
preprocess_error=$work/preprocessed.err
for header in "$prefix"/include/vsag/*.h; do
    if ! "$cc" -E -P -w -x c -I"$prefix/include" "$header" \
        >"$preprocessed" 2>"$preprocess_error"; then
        echo "::error::failed to preprocess shipped header '${header#"$prefix"/}':" \
            "$(tr '\n' ' ' <"$preprocess_error")" >&2
        exit 1
    fi
    while IFS= read -r function; do
        declared[$function]=1
    done < <(grep -oE '\bvsag_[A-Za-z0-9_]+[[:space:]]*\(' "$preprocessed" |
        sed 's/[[:space:](]//g' | LC_ALL=C sort -u)
done
[[ ${#declared[@]} -gt 0 ]] || fail "shipped headers declare no vsag_* functions"
missing=()
for function in "${!declared[@]}"; do
    if [[ -z ${exported_set[$function]+x} ]]; then
        missing+=("$function")
    fi
done
if [[ ${#missing[@]} -gt 0 ]]; then
    printf 'error: header functions missing from libvsag_c.so: %s\n' "${missing[*]}" >&2
    exit 1
fi

# The embedded marker proves the archive was built from the pinned source tree: an optimizing
# build materializes a short literal such as "v1.2.3" as an immediate instead of .rodata, so
# src/vsag.cpp emits kVersionMarker as the delimited string "VSAG_RELEASE_VERSION=<version>".
# Match the whole line: a substring test would accept v1.2.3-dirty or v1.2.30 for v1.2.3.
strings -a "$library" >"$work/library-strings.txt"
if ! grep -Fxq -- "VSAG_RELEASE_VERSION=$tag" "$work/library-strings.txt"; then
    fail "libvsag_c.so does not embed the release version '$tag'"
fi

# A pure C client: no C++ includes, no -lstdc++.
"$cc" -std=c11 -Wall -Wextra -Werror -pedantic -I"$prefix/include" \
    "$client_source" -L"$prefix/lib" -Wl,-rpath-link,"$prefix/lib" -lvsag_c -lm \
    -o "$work/client/vsag_c_client"

ldd "$library" > "$report_dir/dependencies.txt"
LD_LIBRARY_PATH="$prefix/lib" ldd "$work/client/vsag_c_client" \
    > "$report_dir/client-dependencies.txt"
if grep -q 'not found' "$report_dir"/*dependencies.txt; then
    fail "unresolved dynamic dependency"
fi

VSAG_CLIENT_OUTPUT=$(LD_LIBRARY_PATH="$prefix/lib" "$work/client/vsag_c_client")
echo "$VSAG_CLIENT_OUTPUT"

echo "C archive $tag passed: ${#exported[@]} exported symbols, NEEDED: ${needed[*]};" \
    "ELF reports: $report_dir"
