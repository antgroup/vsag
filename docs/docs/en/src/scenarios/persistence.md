<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# Persistence and Loading

VSAG persists built indexes in two distinct binary formats: a header-first **streaming TLV format** (`SerializeStreaming`, `DeserializeStreaming`, and static `Index::Load`) for single-file serving and load-time IO placement overrides, and a footer-based **segment and stream format** (`Serialize`, `Deserialize`, and `ParallelDeserialize`) for key-value stores, on-demand `ReaderSet` backends, Python `pyvsag`, and multi-threaded chunked loading. Choose the format that matches your storage medium, index type, and serving workflow; **the two binary formats are not interchangeable**.

| At a glance | Summary |
| --- | --- |
| Recommended default | C++ single-file serving: `SerializeStreaming` + `Index::Load`; KV / sharded / Python: `Serialize` + `Deserialize` (`pyvsag` `save` / `load`) |
| Tier 2 extensions | Chunked serialization (`SerializeWriter`, optional per-frame compression) and `ParallelDeserialize` (`DeserializeReader`) on [HGraph](../indexes/hgraph.md) |
| Languages | C++17+ (all formats and loaders); Python 3.10+ `pyvsag` (`save`, `load`, `Index.from_file`); [C API](../guide/c_api.md) |
| Public headers | `include/vsag/index.h`, `include/vsag/load_parameters.h`, `include/vsag/binaryset.h`, `include/vsag/readerset.h`, `include/vsag/serialize_writer.h`, `include/vsag/deserialize_reader.h` |
| Related | [Disk-Backed and Low-Memory Search](disk_search.md), [Index Lifecycle and Updates](index_lifecycle.md), [Serialization Types](../api/serialization.md) |

## Format selection and index support

| Format family | Wire layout | Write & read entry points | Best when |
| --- | --- | --- | --- |
| **Streaming serialization** (Tier 1) | Header-first (`"vsagstm0"` magic, JSON metadata + `block_manifest`, typed TLV blocks, `section_end`) | `SerializeStreaming(ostream)` -> `Index::Load(istream, LoadParameters)` or `DeserializeStreaming(istream)` | Single-file C++ serving where the loader creates the index from file metadata and overrides memory/disk IO placement at load time. |
| **Segment & stream serialization** (Tier 1) | Footer-based (component payloads written sequentially, metadata and offsets in a trailing footer) | `Serialize()` / `Serialize(ostream)` / `Serialize(WriteFuncType)` -> `Deserialize(BinarySet)` / `Deserialize(ReaderSet)` / `Deserialize(istream)`; `pyvsag` `save` / `load` | Key-value or object storage, sharded transfers, Python `pyvsag` workflows, or indexes that require the footer format (`simq`, `lazy_hgraph`, HGraph MCI). |
| **Chunked & parallel loading** (Tier 2) | Footer-based variant recording per-frame offsets and optional codec in `"chunked_layout"` | `Serialize(SerializeWriter&, chunk_size)` -> `ParallelDeserialize(DeserializeReader&)` | Multi-gigabyte [HGraph](../indexes/hgraph.md) artifacts that benefit from per-frame compression (such as `zstd`) and multi-threaded `pread` restoration. |

> **Format boundary**: Never mix readers and writers across formats. Files written by `SerializeStreaming` must be opened with `Index::Load` or `DeserializeStreaming`. Outputs produced by `Serialize` (or `pyvsag` `save`) must be opened with `Deserialize`, `ParallelDeserialize`, or `pyvsag` `load` / `Index.from_file`.

### Index support matrix

| Index | Streaming (`SerializeStreaming` / `Index::Load`) | Segment & Stream (`Serialize` / `Deserialize`) | Chunked & `ParallelDeserialize` (Tier 2) | Python `pyvsag` (`save` / `load`) |
| --- | :---: | :---: | :---: | :---: |
| [HGraph](../indexes/hgraph.md) (`"hgraph"`) | Yes (1) | Yes | Yes | Yes (+ `Index.from_file`) |
| [IVF](../indexes/ivf.md) (`"ivf"`) | Yes | Yes | No | Yes |
| [SINDI_V2](../indexes/sindi_v2.md) (`"sindi_v2"`) | Yes (2) | Yes (2) | No | Yes |
| [SIMQ](../indexes/simq.md) (`"simq"`) | No | Yes | No | C++ only (4) |
| [LazyHGraph](../indexes/lazy_hgraph.md) (`"lazy_hgraph"`) | No (3) | Yes | No | Yes |
| [Pyramid](../indexes/pyramid.md) (`"pyramid"`) | Yes (1) | Yes | No | Yes (4) |
| [BruteForce](../indexes/brute_force.md) (`"brute_force"`) | Yes | Yes | No | Yes |
| [WARP](../indexes/warp.md) (`"warp"`) | Yes | Yes | No | C++ only (4) |
| [SINDI](../indexes/sindi.md) (`"sindi"`) `[Legacy]` | Yes (2) | Yes (2) | No | Yes |

1. HGraph and Pyramid support streaming serialization unless HGraph MCI (`use_mci` or MCI build keys) or incremental PiPNN state (`pipnn_incremental_add: true`) is active; those configurations require `Serialize` / `Deserialize`.
2. Both mutable and immutable `sindi_v2` and `sindi` indexes round-trip through streaming and footer serialization. A restored mutable time-aware sparse index serves queries normally but rejects incremental `Add()`.
3. Neither `"lazy_hgraph"` nor generic lazy wrappers (`"lazy": {"enabled": true}`) support streaming serialization; persist them with `Serialize` / `Deserialize`.
4. While `pyvsag` `save()` and `load()` wrap the generic file-stream C ABI, multi-vector datasets (`Dataset::MultiVectors` on `simq` and `warp`) are C++-only, and `Dataset::Paths` for hierarchical `pyramid` partitioning is not yet exposed in `pyvsag`.

<a id="streaming-serialization"></a>

## Streaming serialization and Index::Load

`SerializeStreaming` writes a forward-only artifact whose header declares the `"vsagstm0"` magic, `format_version`, checksummed JSON metadata (including index name, `basic_info["index_param"]`, and `block_manifest`), followed by typed TLV blocks (`block_header` + `block_payload`) and a `section_end` marker. Readers can inspect block tags, versions, and byte offsets up front via `Index::GetStreamingMetadata(in_stream)` without seeking to the end of the file, and compatible readers skip unknown non-critical TLV blocks automatically.

![Streaming serialization usage](../figures/advanced/streaming-serialization-usage.svg)

Use **`Index::Load(in_stream, load_params, allocator)`** as the default serving entry point: unlike `Deserialize` or `DeserializeStreaming`, callers do **not** pre-create an empty index. `Index::Load` parses the header metadata, constructs the matching index internally, applies `LoadParameters` placement overrides, and returns a ready-to-query `IndexPtr`. Use `DeserializeStreaming(in_stream)` only when you have already constructed an empty index instance and want a full in-memory restore without placement overrides.

### `LoadParameters` placement overrides

`vsag::LoadParameters` (`include/vsag/load_parameters.h`) decouples build-time quantization from serving-time memory/disk placement. Construct it from a JSON object string or chain `.Set(key, value)` and `.SetReader(key, reader)`:

| Target index | `LoadParameters` keys | Serving behavior |
| --- | --- | --- |
| `hgraph` | `base_io_type`, `base_file_path`, `base_direct_read`, `precise_io_type`, `precise_file_path`, `precise_direct_read`, `precise_enable_prefetch_hint`, `raw_vector_io_type`, `raw_vector_file_path`, plus `.SetReader("precise_reader", reader)` | Overrides component IO backends (`memory_io`, `block_memory_io`, `mmap_io`, `buffer_io`, `async_io`, `uring_io`, `reader_io`). When `precise_reader` is supplied, its `Size()` must match the `high_precision_codes` payload size and checksum. |
| `ivf` | `"precise_io_type": "reader_io"` + `.SetReader("precise_reader", reader)`, `precise_enable_read_cache`, `precise_cache_total_size`, `precise_enable_prefetch_hint` | Binds `high_precision_codes` (`"flat"` layout) or `ivf_precise_bucket` (`"bucket"` layout) to an external `Reader` (requires `use_reorder: true`) with optional read caching. |
| `brute_force`, `warp` | `base_io_type`, `precise_io_type`, `raw_vector_io_type`, `use_attribute_filter` | Loads `base_codes` into memory; setting `"use_attribute_filter": false` skips loading an optional `attribute_filter` block. |
| `sindi_v2`, `sindi`, `pyramid` | Default `{}` | Creates the index from metadata and restores all emitted TLV blocks into memory. |

### C++ streaming save and load example

The following C++17 example writes an HGraph index with `SerializeStreaming`, loads it via `Index::Load` while binding `high_precision_codes` to an on-demand local file `Reader` (`examples/cpp/403_persistent_streaming_load.cpp`, `examples/cpp/404_persistent_streaming_load_hybrid.cpp`), and demonstrates `DeserializeStreaming`:

```cpp
#include <vsag/vsag.h>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kRows = 200, kDim = 32;
    const char* kPath = "/tmp/vsag_doc_hgraph.streaming";
    std::vector<int64_t> ids(kRows);
    std::vector<float> vecs(kRows * kDim, 0.1F);
    for (int64_t i = 0; i < kRows; ++i) {
        ids[i] = i;
        vecs[i * kDim] = static_cast<float>(i) * 0.01F;
    }

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"base_quantization_type": "sq8", "use_reorder": true,
                        "precise_quantization_type": "fp32",
                        "max_degree": 16, "ef_construction": 100}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    index->Build(base).value();

    // 1. Write self-describing streaming file (returns tl::expected<void, Error>).
    {
        std::ofstream out(kPath, std::ios::binary);
        if (!index->SerializeStreaming(out)) return 1;
    }

    // 2. Inspect block offsets and serve via Index::Load (no pre-created empty index needed).
    uint64_t precise_offset = 0, precise_size = 0;
    {
        std::ifstream meta_in(kPath, std::ios::binary);
        auto metadata_result = vsag::Index::GetStreamingMetadata(meta_in);
        if (!metadata_result) return 1;
        for (const auto& block : metadata_result.value().blocks) {
            if (block.name == "high_precision_codes") {
                precise_offset = block.payload_offset;
                precise_size = block.payload_size;
            }
        }
    }
    auto precise_reader = vsag::Factory::CreateLocalFileReader(
        kPath, static_cast<int64_t>(precise_offset), static_cast<int64_t>(precise_size));
    vsag::LoadParameters load_params;
    load_params.Set("base_io_type", "block_memory_io")
        .Set("precise_io_type", "reader_io")
        .SetReader("precise_reader", precise_reader);

    std::ifstream load_in(kPath, std::ios::binary);
    vsag::IndexPtr served = vsag::Index::Load(load_in, load_params).value();

    // 3. Alternative: full in-memory restore into a pre-created empty index.
    auto restored = vsag::Factory::CreateIndex("hgraph", build_params).value();
    {
        std::ifstream restore_in(kPath, std::ios::binary);
        if (!restored->DeserializeStreaming(restore_in)) return 1;
    }

    std::vector<float> qvec(kDim, 0.1F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(qvec.data())->Owner(false);
    auto hits = served->KnnSearch(query, /*k=*/5, R"({"hgraph": {"ef_search": 64}})").value();
    std::cout << "Loaded=" << served->GetNumElements() << ", top=" << hits->GetIds()[0] << "\n";
    served.reset();
    precise_reader.reset();
    std::remove(kPath);
    return 0;
}
```

To inspect segment proportions and TLV headers of a saved streaming artifact as terminal output or HTML, build and run `visualize_index` (`cmake --build build --target visualize_index`, then `visualize_index --index_path <file> --html <out.html>`).

## Segment and stream serialization

The footer-based `Serialize` and `Deserialize` methods work across every VSAG index type. Except for `pyvsag.Index.from_file` on HGraph, all `Deserialize` overloads require an **empty** target index (`GetNumElements() == 0`) created with matching `dtype`, `metric_type`, `dim`, and structural parameters.

| Overload / binding | Header or module | Storage pattern |
| --- | --- | --- |
| `save(path)` / `load(path)` (+ `Index.from_file(path)`) | Python `pyvsag` | Single-file persistence for `pyvsag`-supported indexes (`Index.from_file` reopens HGraph files without pre-creating an empty instance). |
| `Serialize(std::ostream&)` / `Deserialize(std::istream&)` | `include/vsag/index.h` | Single file or in-memory stream (`examples/cpp/402_persistent_streaming.cpp`). |
| `Serialize()` -> `BinarySet` / `Deserialize(const BinarySet&)` | `include/vsag/binaryset.h` | Named byte segments stored in KV engines, object stores, or RPC payloads (`examples/cpp/401_persistent_kv.cpp`). |
| `Deserialize(const ReaderSet&)` | `include/vsag/readerset.h` | Lazy on-demand segment reading through `Factory::CreateLocalFileReader` or custom `vsag::Reader` subclasses ([Serialization Types](../api/serialization.md)). |
| `Serialize(WriteFuncType)` | `include/vsag/index.h` | Positioned sink callback `(uint64_t offset, uint64_t size, const void* data)` for custom buffered or network writers. |

### Python save and load

```python
import json, os, tempfile
import numpy as np
import pyvsag

dim = 32
params = json.dumps({
    "dtype": "float32", "metric_type": "l2", "dim": dim,
    "index_param": {"base_quantization_type": "sq8", "max_degree": 16, "ef_construction": 100},
})
vectors = np.random.default_rng(7).random((300, dim), dtype=np.float32)
ids = np.arange(300, dtype=np.int64)

index = pyvsag.Index("hgraph", params)
index.build(vectors=vectors, ids=ids, num_elements=300, dim=dim)

with tempfile.TemporaryDirectory() as tmpdir:
    path = os.path.join(tmpdir, "hgraph.index")
    index.save(path)

    # Works for every pyvsag-supported index: create a matching empty Index, then call load().
    restored = pyvsag.Index("hgraph", params)
    restored.load(path)
    hit_ids, _ = restored.knn_search(vectors[0], k=5, parameters=json.dumps({"hgraph": {"ef_search": 64}}))

    # HGraph-only shortcut: reopen directly from file metadata without pre-creating an empty Index.
    reopened = pyvsag.Index.from_file(path)
    assert reopened.get_num_elements() == 300 and int(hit_ids[0]) == 0
```

### C++ streams, `BinarySet`, `ReaderSet`, and `WriteFuncType`

```cpp
#include <vsag/vsag.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kRows = 128, kDim = 16;
    const char* kStreamPath = "/tmp/vsag_doc_stream.index";
    std::vector<int64_t> ids(kRows);
    std::vector<float> vecs(kRows * kDim, 0.2F);
    for (int64_t i = 0; i < kRows; ++i) {
        ids[i] = i;
        vecs[i * kDim] = static_cast<float>(i) * 0.02F;
    }

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 16,
        "index_param": {"base_quantization_type": "sq8", "max_degree": 16, "ef_construction": 64}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    index->Build(base).value();

    // 1. std::ostream / std::istream single-file persistence.
    {
        std::ofstream out(kStreamPath, std::ios::binary);
        if (!index->Serialize(out)) return 1;
    }
    auto from_stream = vsag::Factory::CreateIndex("hgraph", build_params).value();
    {
        std::ifstream in(kStreamPath, std::ios::binary);
        if (!from_stream->Deserialize(in)) return 1;
    }

    // 2. BinarySet (KV / sharded segments) + 3. ReaderSet (on-demand LocalFileReader).
    vsag::BinarySet saved_bs = index->Serialize().value();
    vsag::BinarySet loaded_bs;
    vsag::ReaderSet reader_set;
    std::vector<std::string> segment_files;
    for (const auto& key : saved_bs.GetKeys()) {
        vsag::Binary part = saved_bs.Get(key);
        vsag::Binary copy{std::shared_ptr<int8_t[]>(new int8_t[part.size]), part.size};
        std::memcpy(copy.data.get(), part.data.get(), part.size);
        loaded_bs.Set(key, copy);

        std::string seg_path = "/tmp/vsag_doc_seg_" + key + ".bin";
        std::ofstream(seg_path, std::ios::binary)
            .write(reinterpret_cast<const char*>(part.data.get()),
                   static_cast<std::streamsize>(part.size));
        reader_set.Set(key, vsag::Factory::CreateLocalFileReader(
                                seg_path, /*base_offset=*/0, static_cast<int64_t>(part.size)));
        segment_files.push_back(seg_path);
    }
    auto from_bs = vsag::Factory::CreateIndex("hgraph", build_params).value();
    auto from_readers = vsag::Factory::CreateIndex("hgraph", build_params).value();
    if (!from_bs->Deserialize(loaded_bs) || !from_readers->Deserialize(reader_set)) return 1;

    // 4. WriteFuncType callback: (uint64_t offset, uint64_t size, const void* data).
    uint64_t total_bytes = 0;
    if (!index->Serialize([&](uint64_t offset, uint64_t size, const void* data) {
            if (data != nullptr && offset + size > total_bytes) total_bytes = offset + size;
        })) {
        return 1;
    }

    std::cout << "Restored: " << from_stream->GetNumElements() << ", " << from_bs->GetNumElements()
              << ", " << from_readers->GetNumElements() << " (bytes=" << total_bytes << ")\n";
    from_readers.reset();
    reader_set = vsag::ReaderSet{};
    std::remove(kStreamPath);
    for (const auto& p : segment_files) std::remove(p.c_str());
    return 0;
}
```

<a id="chunked-and-parallel-loading"></a>

## Chunked and parallel deserialization (Tier 2)

Sequential `Deserialize(std::istream&)` reads and decodes on a single thread, underutilizing multi-core CPUs and high-IOPS NVMe or object storage on multi-gigabyte [HGraph](../indexes/hgraph.md) indexes. HGraph provides a Tier 2 chunked writer and concurrent loader (other index types return `ErrorType::UNSUPPORTED_INDEX_OPERATION`):

- **`Index::Serialize(SerializeWriter& writer, uint64_t chunk_size = DEFAULT_SERIALIZE_CHUNK_SIZE)`** (`include/vsag/serialize_writer.h`): splits large component IO extents into independent frames of at most `chunk_size` logical bytes (`DEFAULT_SERIALIZE_CHUNK_SIZE` is **128 MiB**) while keeping small `"whole"` components and component headers/tails self-contained, recording physical offsets and codec name under `"chunked_layout"` in the footer. A plain writer leaves `GetCompressorName()` at `"none"`; a compressing writer (such as `"zstd"`) overrides `GetCompressorName()`, `BeginCompressedFrame()`, and `EndCompressedFrame()` to emit independently decompressible frames.
- **`Index::ParallelDeserialize(DeserializeReader& reader)`** (`include/vsag/deserialize_reader.h`): validates the footer layout on the calling thread, pre-allocates component extents so workers write to disjoint byte ranges without locks, dispatches one task per frame across the `ThreadPool` bound to `vsag::Resource` / `vsag::Engine` (or an internal default pool), and finalizes metadata on the main thread.

| Persisted HGraph file form | `Deserialize(std::istream&)` | `ParallelDeserialize(DeserializeReader&)` |
| --- | --- | --- |
| Standard `Serialize(std::ostream&)`, uncompressed | Supported | Supported (probe path) |
| Chunked (`SerializeWriter`), uncompressed (`"none"`) | Supported (identical body order) | Supported (`"chunked_layout"` path) |
| Chunked (`SerializeWriter`), compressed (for example `"zstd"`) | Rejected (requires frame decompressor) | Supported (requires `ReadDecompressed` override) |

<a id="loading-files-without-a-layout"></a>

**Loading files without a layout**: Uncompressed HGraph files written by `Serialize(std::ostream&)` carry no `"chunked_layout"` footer entry, yet `ParallelDeserialize` still loads them concurrently via an automatic probe path. The main thread scans component headers, reserves IO extents, and records byte offsets, then dispatches `128 MiB` fill tasks across the thread pool without requiring re-serialization. Compressed bodies cannot be probed without a recorded layout.

Keep two thread-safety rules in mind when implementing `DeserializeReader`:

1. **Lock-free positioned reads**: Worker threads call `Read(offset, len, dest)` and `ReadDecompressed(offset, compressed_size, consume)` concurrently on non-overlapping byte ranges. Use `pread`-style positioned I/O or independent handles rather than a shared cursor under one mutex, and guard against `offset + len` overflow by throwing an `std::exception` on short or out-of-bounds reads.
2. **Thread-safe `Allocator` and thread count**: Worker threads allocate through the index `Allocator`, so custom allocators must be thread-safe. Size the bound `ThreadPool` (typically 4–16 threads; 1 thread is slower than sequential `Deserialize`) to match storage concurrency and frame count.

```cpp
#include <vsag/vsag.h>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

// Minimal plain SerializeWriter + thread-safe positioned DeserializeReader.
// For zstd frames, override GetCompressorName() / BeginCompressedFrame() /
// EndCompressedFrame() on the writer and ReadDecompressed() on the reader.
class BufferChunkStore : public vsag::SerializeWriter, public vsag::DeserializeReader {
public:
    void Write(const char* data, uint64_t size) override {
        bytes_.insert(bytes_.end(), data, data + size);
    }
    uint64_t Size() const override { return static_cast<uint64_t>(bytes_.size()); }
    void Read(uint64_t offset, uint64_t len, void* dest) override {
        if (len > Size() || offset > Size() - len) {
            throw std::out_of_range("positioned read out of bounds");
        }
        if (len > 0) std::memcpy(dest, bytes_.data() + offset, len);
    }

private:
    std::vector<char> bytes_;
};

int main() {
    vsag::init();
    constexpr int64_t kRows = 256, kDim = 32;
    std::vector<int64_t> ids(kRows);
    std::vector<float> vecs(kRows * kDim, 0.3F);
    for (int64_t i = 0; i < kRows; ++i) {
        ids[i] = i;
        vecs[i * kDim] = static_cast<float>(i) * 0.01F;
    }

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"base_quantization_type": "sq8", "max_degree": 16, "ef_construction": 100}
    })";
    auto allocator = vsag::Engine::CreateDefaultAllocator();
    auto pool = vsag::Engine::CreateThreadPool(4).value();
    vsag::Resource resource(allocator, pool);
    vsag::Engine engine(&resource);

    auto index = engine.CreateIndex("hgraph", build_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    index->Build(base).value();

    BufferChunkStore store;
    if (!index->Serialize(store, /*chunk_size=*/1ULL * 1024 * 1024)) return 1;
    auto restored = engine.CreateIndex("hgraph", build_params).value();
    if (!restored->ParallelDeserialize(store)) return 1;
    std::cout << "Parallel restored elements: " << restored->GetNumElements() << "\n";
    return 0;
}
```

## Constraints and compatibility

Upgrade readers before writing non-MCI HGraph snapshots with marked deletions. This also applies to the graph phase of LazyHGraph. Older readers may expose deleted rows in ordinary snapshots or reject the critical `hgraph_deleted_ids` streaming block. If an old snapshot omitted deletion marks, replay the deletions or rebuild from live rows. The v0.14 writer rejects indexes with marked deletions.

- **Empty target index required (`ErrorType::INDEX_NOT_EMPTY`)**: `Deserialize`, `DeserializeStreaming`, and `ParallelDeserialize` fail with `INDEX_NOT_EMPTY` if the target index already holds vectors, and require build parameters (`dtype`, `metric_type`, `dim`, quantizer layout) compatible with the serialized artifact. Use static `Index::Load` (streaming C++) or `pyvsag.Index.from_file` (footer HGraph Python) when you want the loader to construct the index from stored metadata.
- **Check `.has_value()` on void persistence results**: `Serialize(ostream)`, `Serialize(WriteFuncType)`, `Serialize(SerializeWriter&)`, `SerializeStreaming`, `Deserialize`, `DeserializeStreaming`, and `ParallelDeserialize` return `tl::expected<void, Error>` (which provides `.has_value()` and `operator bool()`, not `.value()`).
- **No concurrent mutation during `Serialize*` or `Deserialize*`**: Ensure no `Build`, `Add`, `Remove`, or `Update*` call runs concurrently while serializing or restoring an index (see [Index Lifecycle and Updates](index_lifecycle.md) for concurrency contracts and `SetImmutable()`).
- **`WriteFuncType` parameter order and external `Reader` lifetime**: `WriteFuncType` takes `(uint64_t offset, uint64_t size, const void* data)`. When binding `precise_reader` via `LoadParameters` or `ReaderSet` via `Deserialize(const ReaderSet&)`, keep backing storage handles alive for the lifetime of the index and ensure `precise_reader->Size()` matches the exact `high_precision_codes` (or `ivf_precise_bucket`) payload byte length.
- **Cross-version artifact compatibility**: Streaming TLV blocks carry per-block `block_version` numbers and criticality flags so readers reject incompatible critical blocks explicitly rather than misparsing bytes. Before upgrading VSAG across releases, verify persisted artifacts with [Binary compatibility verification](../tuning/runtime_integration.md#binary-compatibility-verification) and review the [Release Notes](../resources/release_notes.md).

## Next steps

- Configure memory-plus-disk serving layouts and read caches in [Disk-Backed and Low-Memory Search](disk_search.md).
- Manage training, incremental mutations, shard merging, and read-only freezing in [Index Lifecycle and Updates](index_lifecycle.md).
- Inspect full class definitions for `BinarySet`, `Reader`, `ReaderSet`, and `ReaderPrefetcher` in [Serialization Types](../api/serialization.md).
- Validate backward compatibility across VSAG releases with [Binary compatibility verification](../tuning/runtime_integration.md#binary-compatibility-verification).
