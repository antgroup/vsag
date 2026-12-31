#!/usr/bin/env bash
# Run from a source checkout on Linux with the VSAG build dependencies installed.
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd .. && pwd)"
build="${VSAG_GO_BUILD_DIR:-$root/build-go}"
export CGO_ENABLED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CC="${CC:-gcc}"
cmake -S "$root" -B "$build" -DENABLE_PYBINDS=ON -DCMAKE_BUILD_TYPE=Release \
    -DVSAG_USE_SYSTEM_OPENBLAS=ON
cmake --build "$build" --target vsag_c --parallel "${JOBS:-3}"
export CGO_LDFLAGS="-L$build/src ${CGO_LDFLAGS:-}"
export LD_LIBRARY_PATH="$build/src${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unformatted="$(gofmt -l .)"
if [[ -n "$unformatted" ]]; then
    printf 'Run gofmt on:\n%s\n' "$unformatted" >&2
    exit 1
fi
go vet ./...
go test -count=1 ./...
go test -count=1 -race ./...
GOEXPERIMENT=cgocheck2 go test -count=1 ./...
# Also exercise the ABI outside the Go runtime with native leak detection.
"$CC" -fsanitize=address -I"$root/include" "$root/tests/c_client/vsag_c_client.c" \
    -L"$build/src" -lvsag_c -lm -o "$build/go-native-check"
ASAN_OPTIONS=detect_leaks=1 "$build/go-native-check"
# LSan can fault scanning Go runtime mappings on WSL. Keep leak detection
# enabled but do not count registered Go heap regions as native owners.
LSAN_OPTIONS="${LSAN_OPTIONS:-use_root_regions=0}" ASAN_OPTIONS=detect_leaks=1 \
    go test -count=1 -asan ./...
go run ./example
