#!/usr/bin/env bash
# Stage the standalone C archive layout and write the tarball. It runs both inside the
# manylinux_2_28 container (from dist_c.sh) and in local dry runs, so it never needs docker.
# Usage: package_c_archive.sh BUILD_DIR TAG OUTDIR
set -euo pipefail

usage="usage: package_c_archive.sh BUILD_DIR TAG OUTDIR"
build_dir=${1:?$usage}
tag=${2:?$usage}
out_dir=${3:?$usage}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../.." && pwd)

[[ -d "$build_dir" ]] || { echo "build dir '$build_dir' does not exist" >&2; exit 1; }
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+ ]] || {
    echo "unexpected release version '$tag'; expected a vX.Y.Z tag from git describe" >&2
    exit 1
}

# setup.py requires exactly one libvsag_c in the build tree; mirror that so an archive never
# mixes objects from two builds that happen to share a directory.
libraries=()
while IFS= read -r library; do
    libraries+=("$library")
done < <(find "$build_dir" -name libvsag_c.so -type f)
if [[ ${#libraries[@]} -ne 1 ]]; then
    echo "expected exactly one libvsag_c.so under '$build_dir', found ${#libraries[@]}" >&2
    exit 1
fi
library=${libraries[0]}

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
root=$stage/vsag-c
mkdir -p "$root/include/vsag" "$root/lib"

install -m 0644 "$repo_root/include/vsag/vsag_c_api.h" "$root/include/vsag/vsag_c_api.h"
install -m 0644 "$repo_root/include/vsag/vsag_eval_c_api.h" "$root/include/vsag/vsag_eval_c_api.h"
install -m 0755 "$library" "$root/lib/libvsag_c.so"
for file in LICENSE NOTICE; do
    if [[ -f "$repo_root/$file" ]]; then
        install -m 0644 "$repo_root/$file" "$root/$file"
    fi
done

needed=$(readelf -d "$root/lib/libvsag_c.so" |
    sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | LC_ALL=C sort -u)
[[ -n "$needed" ]] || { echo 'libvsag_c.so has no DT_NEEDED entries' >&2; exit 1; }

{
    echo "VSAG standalone C archive ($tag)"
    echo
    echo "Contents"
    echo "  include/vsag/vsag_c_api.h       public C ABI; opaque handles and vsag_* functions"
    echo "  include/vsag/vsag_eval_c_api.h  evaluation extension of the C ABI (vsag_eval_*)"
    echo "  lib/libvsag_c.so                shared library exporting only vsag_* symbols"
    echo "  README.txt                      this file"
    echo "  LICENSE, NOTICE                 project licenses (when included in the archive)"
    echo
    echo "Runtime requirements"
    echo "  Platform  Linux x86_64"
    echo "  glibc     >= 2.28 (built and verified on manylinux_2_28)"
    echo "  libstdc++ and libgcc are linked statically, so no C++ runtime package is needed."
    echo "  Compile with a C compiler: cc -std=c11 -I<prefix>/include ... -L<prefix>/lib -lvsag_c"
    echo "  DT_NEEDED of lib/libvsag_c.so (every entry below must be present at run time):"
    while IFS= read -r dependency; do
        case "$dependency" in
            libgomp.so.1) note='GCC OpenMP runtime' ;;
            libc.so.6) note='C library' ;;
            libm.so.6) note='C math library' ;;
            libpthread.so.0) note='POSIX threads' ;;
            libdl.so.2) note='dynamic loader interface' ;;
            librt.so.1) note='POSIX realtime extensions' ;;
            ld-linux-x86-64.so.2) note='dynamic loader' ;;
            *) note='' ;;
        esac
        if [[ -n "$note" ]]; then
            printf '    %-24s %s\n' "$dependency" "$note"
        else
            printf '    %s\n' "$dependency"
        fi
    done <<<"$needed"
} > "$root/README.txt"

mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)
archive=$out_dir/vsag-c-$tag-linux-x86_64.tar.gz
rm -f "$archive"
tar --owner=0 --group=0 --numeric-owner -czf "$archive" -C "$stage" vsag-c
echo "Packaged $archive"
