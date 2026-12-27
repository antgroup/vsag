#!/usr/bin/env bash
# Build the standalone Linux x86_64 C archive: the public C headers plus libvsag_c.so, compiled
# inside the manylinux_2_28 image so the glibc 2.28 runtime baseline is real. The C++ ABI
# libraries are linked statically, so C clients do not need libstdc++.
#
# The archive is built but not published here; verification runs on a clean glibc 2.28 host.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../.." && pwd)
cd "$repo_root"

# Optional Docker env-file: one unquoted VSAG_THIRDPARTY_<NAME>=URL per line.
# Pinned names are supported; blank lines and full-line comments are ignored.
# Values are literal (including =, &, # and $); no shell expansion or inline comments.
# File values override image defaults; duplicate keys are rejected. Host
# variables are not forwarded. CMake prefers pinned names over legacy names.
thirdparty_env_args=()
if [[ ${VSAG_THIRDPARTY_ENV_FILE+x} ]]; then
    if [[ ! -f "$VSAG_THIRDPARTY_ENV_FILE" || ! -r "$VSAG_THIRDPARTY_ENV_FILE" ]]; then
        echo "VSAG_THIRDPARTY_ENV_FILE must name a readable regular file" >&2
        exit 1
    fi
    # Validate a strict subset of Docker's env-file format before any image build.
    # Reject bare keys (host inheritance), export prefixes, non-ASCII/control bytes,
    # and lines exceeding Docker's scanner limit. Never print file contents.
    LC_ALL=C awk '
        function invalid() {
            printf "Invalid VSAG_THIRDPARTY_ENV_FILE entry at line %d: expected a unique VSAG_THIRDPARTY_<NAME>=URL\n", NR > "/dev/stderr"
            exit 1
        }
        {
            sub(/\r$/, "")
            if (length($0) > 65534 || $0 ~ /[^\t -~]/) invalid()
        }
        /^[[:blank:]]*(#|$)/ { next }
        {
            if ($0 !~ /^VSAG_THIRDPARTY_[A-Z0-9_]+=([A-Za-z][A-Za-z0-9+.-]*):\/\/[!-~]+$/) {
                invalid()
            }
            key = substr($0, 1, index($0, "=") - 1)
            if (seen[key]++) invalid()
        }
    ' "$VSAG_THIRDPARTY_ENV_FILE"
    thirdparty_env_args=(--env-file "$VSAG_THIRDPARTY_ENV_FILE")
fi

CURRENT_UID=$(id -u)
CURRENT_GID=$(id -g)
compile_jobs=${COMPILE_JOBS:-6}
if ! [[ "$compile_jobs" =~ ^[0-9]+$ ]]; then
    compile_jobs=6
fi

version=$(git describe --tags --always --dirty --match "v*")
image_name=vsag-builder-c

docker build -t "$image_name" -f docker/Dockerfile.dist_cxx11_x86 .

# OpenBLAS otherwise compiles kernels for the build machine's CPU and can SIGILL on older x86_64
# hosts; pin GENERIC exactly as the x86 wheel does through CIBW_ENVIRONMENT.
docker run -u "$CURRENT_UID:$CURRENT_GID" --rm -i -w /work -v "$(pwd):/work" \
       -e COMPILE_JOBS="$compile_jobs" -e TAG="$version" \
       -e VSAG_OPENBLAS_TARGET=GENERIC \
       "${thirdparty_env_args[@]+"${thirdparty_env_args[@]}"}" "$image_name" \
       bash -s <<'CONTAINER'
set -euo pipefail

# CMake regenerates src/version.h through `git describe`, and the bind mount can look like a
# foreign-owned repository to git inside the container.
git config --global --add safe.directory /work 2>/dev/null || true

# Same options python/setup.py passes for target vsag_c, so the C archive and the pyvsag wheel
# ship the same library.
cmake -S . -B build-release-c \
    -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -s" \
    -DVSAG_USE_SYSTEM_DEPS:STRING=OFF \
    -DENABLE_PYBINDS=ON \
    -DENABLE_TESTS=OFF \
    -DENABLE_LIBAIO=OFF \
    -DENABLE_CXX11_ABI=ON \
    -DENABLE_LIBURING=OFF \
    -DENABLE_INTEL_MKL=OFF \
    -DNUM_BUILDING_JOBS="$COMPILE_JOBS"
cmake --build build-release-c --target vsag_c --parallel "$COMPILE_JOBS"

bash scripts/release/package_c_archive.sh build-release-c "$TAG" dist
CONTAINER

archive="dist/vsag-c-$version-linux-x86_64.tar.gz"
if [[ ! -f "$archive" ]]; then
    echo "expected archive '$archive' was not produced" >&2
    exit 1
fi
echo "Built $archive"
