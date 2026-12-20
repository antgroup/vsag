<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# Serialization Types

VSAG supports single-file streaming snapshots ([`LoadParameters`](#loadparameters) with [`Index::SerializeStreaming` / `Index::Load`](index_class.md#serialization)), in-memory segment maps ([`BinarySet`](#binaryset)), on-demand reader maps ([`ReaderSet`](#readerset) / [`Reader`](#reader)), externally backed read/write storage ([`UserDefinedIOSet`](#userdefinedioset)), and chunked parallel persistence ([`SerializeWriter` and `DeserializeReader`](#serializewriter-and-deserializereader)).

For end-to-end workflows and format selection, see [Persistence and Loading](../scenarios/persistence.md) and runnable samples `examples/cpp/401_persistent_kv.cpp`, `examples/cpp/402_persistent_streaming.cpp`, and `examples/cpp/403_persistent_streaming_load.cpp`.

## `LoadParameters`

Declared in `include/vsag/load_parameters.h`. Configures placement overrides (such as disk/memory IO types, file paths, read caches, and custom `ReaderPtr` handles) passed to [`Index::Load`](index_class.md#serialization) when loading a streaming snapshot.

```cpp
class LoadParameters {
public:
    LoadParameters();
    LoadParameters(const char* json_string);
    LoadParameters(const std::string& json_string);

    LoadParameters& Set(const std::string& key, const std::string& value);
    LoadParameters& Set(const std::string& key, const char* value);
    LoadParameters& Set(const std::string& key, bool value);
    LoadParameters& Set(const std::string& key, int64_t value);
    LoadParameters& Set(const std::string& key, uint64_t value);
    LoadParameters& Set(const std::string& key, double value);
    LoadParameters& Set(const std::string& key, const LoadParameters& value);

    LoadParameters& SetReader(const std::string& key, ReaderPtr reader);
    bool HasReader(const std::string& key) const;
    ReaderPtr GetReader(const std::string& key) const;
    std::string Dump() const;
};
```

See [LoadParameters placement overrides](../scenarios/persistence.md#streaming-serialization) and `examples/cpp/404_persistent_streaming_load_hybrid.cpp`.

## `Binary`

Declared in `include/vsag/binaryset.h`. Holds one serialized byte buffer and its byte length:

```cpp
struct Binary {
    std::shared_ptr<int8_t[]> data;  // shared ownership of the byte buffer
    uint64_t size;                   // buffer size in bytes
};
```

## `BinarySet`

Declared in `include/vsag/binaryset.h`. String-keyed map of `Binary` buffers produced by `Index::Serialize()` and consumed by `Index::Deserialize(const BinarySet&)`.

```cpp
class BinarySet {
public:
    void Set(const std::string& name, Binary binary);
    Binary Get(const std::string& name) const;  // returns {nullptr, 0} if absent
    std::vector<std::string> GetKeys() const;
    bool Contains(const std::string& key) const;
};
```

| Method | Description |
| --- | --- |
| `Set(name, binary)` | Stores `binary` under `name`, replacing any existing entry. |
| `Get(name)` | Returns the stored `Binary`, or `{nullptr, 0}` when `name` is absent. |
| `GetKeys()` | Returns all stored component names. |
| `Contains(key)` | Returns `true` when `key` exists in the set. |

```cpp
#include <vsag/vsag.h>

void
export_segments(const vsag::IndexPtr& index) {
    auto serialized = index->Serialize();
    if (serialized.has_value()) {
        const vsag::BinarySet& bs = serialized.value();
        for (const auto& key : bs.GetKeys()) {
            vsag::Binary part = bs.Get(key);
            (void)part;  // persist part.data[0 .. part.size) under `key`
        }
    }
}
```

Restore by populating a `BinarySet` and calling [`Index::Deserialize(const BinarySet&)`](index_class.md#serialization) on an empty index.

## `Reader`

Declared in `include/vsag/readerset.h` and held via `ReaderPtr` (`std::shared_ptr<Reader>`). Abstract random-access byte source used to serve disk-backed or remote index segments on demand without loading every byte upfront. Create file or callback readers with [`Factory::CreateLocalFileReader`](factory_engine.md#createlocalfilereader) / `Factory::CreateReadFuncReader`, or subclass `Reader` directly.

```cpp
class Reader {
public:
    virtual ~Reader() = default;
    virtual void Read(uint64_t offset, uint64_t len, void* dest) = 0;
    virtual void AsyncRead(uint64_t offset, uint64_t len, void* dest, CallBack callback) = 0;
    virtual bool MultiRead(uint8_t* dests,
                           const uint64_t* lens,
                           const uint64_t* offsets,
                           uint64_t count);
    virtual uint64_t Size() const = 0;
};
```

| Method | Description |
| --- | --- |
| `Read(offset, len, dest)` | Thread-safe synchronous copy of `len` bytes starting at `offset` into `dest`. |
| `AsyncRead(offset, len, dest, callback)` | Asynchronous read invoking `callback` with [`IOErrorCode`](#ioerrorcode) upon completion. |
| `MultiRead(dests, lens, offsets, count)` | Packs `count` synchronous reads contiguously into `dests`; returns `false` on error. |
| `Size()` | Total logical size of the underlying byte source. |

### `IOErrorCode`

```cpp
enum class IOErrorCode {
    IO_SUCCESS = 0,  // read completed without error
    IO_ERROR = 1,    // general I/O failure
    IO_TIMEOUT = 2,  // I/O request timed out
};
```

### `CallBack`

```cpp
using CallBack = std::function<void(IOErrorCode code, const std::string& message)>;
```

Completion callback signature passed to `Reader::AsyncRead`.

## `ReaderSet`

Declared in `include/vsag/readerset.h`. String-keyed map of `ReaderPtr` handles passed to [`Index::Deserialize(const ReaderSet&)`](index_class.md#serialization), mirroring [`BinarySet`](#binaryset) with lazy readers instead of in-memory buffers.

```cpp
class ReaderSet {
public:
    void Set(const std::string& name, ReaderPtr reader);
    ReaderPtr Get(const std::string& name) const;  // nullptr if absent
    std::vector<std::string> GetKeys() const;
    bool Contains(const std::string& key) const;
};
```

```cpp
#include <cstdint>
#include <string>
#include <vsag/vsag.h>

void
restore_from_files(const std::string& params, int64_t graph_size, int64_t vec_size) {
    vsag::ReaderSet readers;
    readers.Set("graph", vsag::Factory::CreateLocalFileReader("index.graph", 0, graph_size));
    readers.Set("vectors", vsag::Factory::CreateLocalFileReader("index.vectors", 0, vec_size));

    auto fresh = vsag::Factory::CreateIndex("hgraph", params).value();
    auto status = fresh->Deserialize(readers);
    (void)status;
}
```

### Optional prefetch hints for custom readers

Custom readers can additionally inherit `ReaderPrefetcher` (`include/vsag/readerset.h`) so `"reader_io"` forwards best-effort search-time prefetch hints without changing the `Reader` vtable:

```cpp
#include <cstdint>
#include <memory>
#include <vsag/vsag.h>

class CustomPrefetchReader : public vsag::Reader, public vsag::ReaderPrefetcher {
public:
    void
    Read(uint64_t /*offset*/, uint64_t /*len*/, void* /*dest*/) override {
    }
    void
    AsyncRead(uint64_t /*offset*/,
              uint64_t /*len*/,
              void* /*dest*/,
              vsag::CallBack callback) override {
        callback(vsag::IOErrorCode::IO_SUCCESS, "");
    }
    uint64_t
    Size() const override {
        return 0;
    }
    void
    Prefetch(uint64_t /*offset*/, uint64_t /*len*/) override {
        // Enqueue non-blocking range prefetch; suppress hint failures.
    }
};

inline vsag::LoadParameters
make_prefetch_load_params() {
    vsag::LoadParameters load_parameters;
    load_parameters.Set("precise_io_type", "reader_io")
        .Set("precise_enable_prefetch_hint", true)
        .SetReader("precise_reader", std::make_shared<CustomPrefetchReader>());
    return load_parameters;
}
```

Readers that implement only `Reader` remain compatible (`reader_io` safely treats prefetch hints as no-ops). See `examples/cpp/408_feature_reader_prefetch.cpp`.

<a id="userdefinedioset"></a>

## `Writer` and `UserDefinedIOSet`

Declared in `include/vsag/readerset.h`. Back indexes configured with `"user_defined_io"` using caller-managed random-access storage:

```cpp
using WriterPtr = std::shared_ptr<Writer>;

class Writer {
public:
    virtual ~Writer() = default;
    virtual void Write(uint64_t offset, uint64_t len, const void* source) = 0;
    virtual void Resize(uint64_t size) = 0;
};

struct UserDefinedIOPair {
    ReaderPtr reader;
    WriterPtr writer;
};

class UserDefinedIOSet {
public:
    void Set(const std::string& name, ReaderPtr reader, WriterPtr writer);
    std::optional<UserDefinedIOPair> Get(const std::string& name) const;
    bool Contains(const std::string& name) const;
};
```

Create synchronized pairs from callbacks with [`Factory::CreateUserDefinedIO`](factory_engine.md#createreadfuncreader-and-createuserdefinedio) (or subclass `Reader` and `Writer`), register each named stream in `UserDefinedIOSet`, and pass the set to `Factory::CreateIndex` or `Engine::CreateIndex`. See `examples/cpp/200_user_defined_io.cpp`.

## `SerializeWriter` and `DeserializeReader`

Declared in `include/vsag/serialize_writer.h` and `include/vsag/deserialize_reader.h`. Power Tier 2 chunked serialization (`Index::Serialize(SerializeWriter&, chunk_size)`) and multi-threaded loading (`Index::ParallelDeserialize(DeserializeReader&)`):

```cpp
constexpr uint64_t DEFAULT_SERIALIZE_CHUNK_SIZE = 128ULL * 1024 * 1024;

class SerializeWriter {
public:
    virtual ~SerializeWriter() = default;
    virtual void Write(const char* data, uint64_t size) = 0;
    virtual std::string GetCompressorName() const;  // default "none"
    virtual void BeginCompressedFrame();
    virtual uint64_t EndCompressedFrame();          // returns compressed byte size
};

class DeserializeReader {
public:
    virtual ~DeserializeReader() = default;
    virtual uint64_t Size() const = 0;
    virtual void Read(uint64_t offset, uint64_t len, void* dest) = 0;
    virtual void ReadDecompressed(uint64_t offset,
                                  uint64_t compressed_size,
                                  const std::function<void(std::istream&)>& consume);
};
```

- Plain writers implement `Write` and keep `GetCompressorName() == "none"`; compressing writers override `GetCompressorName()`, `BeginCompressedFrame()`, and `EndCompressedFrame()` (returning the exact compressed frame byte length).
- `DeserializeReader::Read` and `ReadDecompressed` are invoked concurrently across non-overlapping byte ranges and must throw `std::exception` on out-of-bounds or corrupt reads (guarding `offset + len` against integer overflow). See [Chunked and parallel deserialization](../scenarios/persistence.md#chunked-and-parallel-loading).

## See also

- [Index](index_class.md#serialization) — `SerializeStreaming`, `Index::Load`, `Serialize`, `Deserialize`, and `ParallelDeserialize`.
- [Factory & Engine](factory_engine.md#createlocalfilereader) — `CreateLocalFileReader`, `CreateReadFuncReader`, and `CreateUserDefinedIO`.
- [Persistence and Loading](../scenarios/persistence.md) — format selection and deployment patterns.
