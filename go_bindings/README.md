# VSAG for Go

[中文](README.zh.md)

Use the VSAG C ABI from Go on Linux amd64. This module requires Go 1.22+, cgo, a C/C++ toolchain, CMake and the native VSAG dependencies. Installing the Go module alone cannot supply the C header or shared library. Run these commands from a VSAG source checkout with the [Ubuntu build dependencies](../scripts/deps/install_deps_ubuntu.sh) installed.

```sh
sudo apt-get install gfortran libopenblas-dev liblapacke-dev
bash go_bindings/check.sh
```

The script builds the existing `vsag_c` target (enabled by `ENABLE_PYBINDS`, no Python runtime required), runs vet, tests, the race detector, strict cgo checks, AddressSanitizer and the [example](example/main.go). Use a path without spaces. To reuse a build in a new shell:

```sh
export CGO_ENABLED=1
export CGO_LDFLAGS="-L$PWD/build-go/src"
export LD_LIBRARY_PATH="$PWD/build-go/src${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd go_bindings
go run ./example
go test -run '^$' -bench BenchmarkSearch -benchmem -count 3
```

For a separate Go application, require `github.com/antgroup/vsag/go_bindings` and replace it with the local module directory during development. When using an installed SDK, add the matching header root to `CGO_CFLAGS` and the directory containing `libvsag_c.so` to the linker and loader paths above.

## API and ownership

Linux amd64 CI runs the full checks with Go 1.26.x and repeats the functional tests with Go 1.22.12 using the same native library.

Each KNN or BatchKNN call defaults to a 64 MiB budget for Go result buffers. On amd64 the estimate is rows × (64 + 12 × k) bytes for row headers, counts, IDs and distances. An oversized request returns an error matching `errors.Is(err, vsag.ErrResultTooLarge)` before allocating results. Reduce k, split the batch, or explicitly set a positive byte limit with `index.SetResultLimit(16 << 20)` for 16 MiB. Aliases share the setting. Load creates a new index with the default limit. This is not a process memory cap. Account separately for inputs, filters, allocator overhead, concurrent requests and native memory.

- The native FP32 row size must fit in 32 bits. The binding caps `dim` at 1,073,741,823 for L2/IP and 1,073,741,822 for cosine (one extra float for the optional norm). Actual capacity depends on the backend and available memory.
- New and Load accept only `hgraph`, `ivf` and `brute_force`. Omit `repr` or set it to `dense`. Use positive `dim`, `dtype: float32` and contiguous row-major vectors with one int64 ID per row. Build and Add return the backend's rejected IDs. Check both the error and the rejected list.
- Supply the exact key `metric_type` in the build configuration for New and Load. The optional `extra_info_size` defaults to zero. If positive, Build and Add return `ErrUnsupported` before calling VSAG because they cannot supply per-row payloads. You can still load and search compatible snapshots.
- KNN accepts one vector. BatchKNN processes all rows in one C call, sequentially inside VSAG. A nil filter accepts all IDs. Use a nonempty ID list (optionally Deny) or an inclusive range. IVF routing can return Count greater than k. Only the first k entries are materialized.
- New and Load check the loaded C API version against the build header once per process. If `errors.Is(err, vsag.ErrABI)`, check the library search path.
- New and Load support in-memory storage only. Both reject backing paths and non-memory IO settings with `ErrUnsupported` before native construction. This prevents Save from truncating a live backing file of the index. Save still overwrites its destination, so use a dedicated snapshot path. Load takes the original index name and configuration.
- HGraph and BruteForce still filter by vector ID when there are no payloads. With positive `extra_info_size`, combining an ID filter with `use_extra_info_filter: true` returns `ErrUnsupported`.
- IVF routing with `disable_bucket_scan: true` returns bucket IDs without evaluating vector filters. Pass a nil filter for routing or the binding returns `ErrUnsupported`. Native IVF search validates the required `ivf.scan_buckets_count` option.
- Load requires Linux `/proc/self/fd` and a readable footer. To publish updates, save to a different file and atomically rename it into place. Inspection and deserialization use the same open file even if the path is replaced. Never overwrite a snapshot in place while loading it. Opening failures return Go file errors. Inspection failures wrap the native error and stop loading.
- Load only trusted, immutable, nonempty regular files. The inspector must report complete metadata with a matching index name, dimension, metric, data type and extra information size (including zero). Incomplete or mismatched metadata returns `ErrInvalid` before deserialization. Rebuild older snapshots that lack these fields from the original data. These checks do not validate the entire binary payload.
- Remove marks IDs in memory. After any actual removal or native removal error (possible partial changes), Save returns `ErrUnsupported` without touching the destination. Empty input or a successful zero-count removal does not change this state. Existing snapshots still contain the original rows. To persist deletions, build a new index from the remaining rows and save it.
- Check errors with `errors.Is(err, vsag.ErrUnsupported)` or inspect `*vsag.NativeError`. Add, filtering, removal and persistence depend on the selected backend.
- Always defer Close after opening. Concurrent searches share a read lock. Writes, Save and Close are exclusive. Close waits for active calls and is idempotent. Subsequent calls return ErrClosed.
- The dataset borrow ends inside the cgo call. Never mutate inputs during a call. Search output is Go-owned and survives Close. A retained row keeps its batch allocation alive.

## Validation

The tests load the same saved HGraph, IVF and BruteForce files through C and Go and compare counts, IDs and FP32 distances on seeded queries. The benchmark uses 1,024 vectors of dimension 32, L2, k=5 and batches of 1 and 32. Compare ns/op for equal batch sizes and queries/s for throughput. The native loop reuses output buffers. Go includes validation, locking, cgo and result allocations. Report relative overhead as (Go time / C time − 1) × 100%.

The Go race detector covers Go synchronization. The default ASan check instruments the Go/cgo build, not every instruction in a separately compiled VSAG library. Use an instrumented native build for deeper native analysis.

The script runs the standalone C client with leak detection first. For Go only, it defaults to `LSAN_OPTIONS=use_root_regions=0` because scanning registered Go heap regions can crash LeakSanitizer on WSL. This leaves leak detection on and excludes these regions from the reachability roots. Set `LSAN_OPTIONS=use_root_regions=1` to run with the default root scan on other hosts.
