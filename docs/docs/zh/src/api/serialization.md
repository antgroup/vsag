<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# 序列化类型

VSAG 提供单文件流式快照（[`LoadParameters`](#loadparameters) 配合 [`Index::SerializeStreaming` / `Index::Load`](index_class.md#序列化)）、内存分段映射（[`BinarySet`](#binaryset)）、按需读取映射（[`ReaderSet`](#readerset) / [`Reader`](#reader)）、外部托管读写存储（[`UserDefinedIOSet`](#userdefinedioset)），以及分块并行持久化（[`SerializeWriter` 与 `DeserializeReader`](#serializewriter-与-deserializereader)）。

完整的格式选型与持久化工作流请参见[持久化与加载](../scenarios/persistence.md)及可运行示例 `examples/cpp/401_persistent_kv.cpp`、`examples/cpp/402_persistent_streaming.cpp` 与 `examples/cpp/403_persistent_streaming_load.cpp`。

## `LoadParameters`

声明于 `include/vsag/load_parameters.h`。用于在调用 [`Index::Load`](index_class.md#序列化) 加载流式快照时覆盖组件的内存/磁盘放置策略（如 `*_io_type`、文件路径、读缓存开关及自定义 `ReaderPtr` 句柄）。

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

见[流式序列化与 `Index::Load`](../scenarios/persistence.md#流式序列化)与 `examples/cpp/404_persistent_streaming_load_hybrid.cpp`。

## `Binary`

声明于 `include/vsag/binaryset.h`。表示一段带长度信息的二进制字节缓冲区：

```cpp
struct Binary {
    std::shared_ptr<int8_t[]> data;  // 共享所有权的字节数组
    uint64_t size;                   // 缓冲区字节数
};
```

## `BinarySet`

声明于 `include/vsag/binaryset.h`。以组件名为键的 `Binary` 映射表，由 `Index::Serialize()` 生成并传给 `Index::Deserialize(const BinarySet&)` 恢复。

```cpp
class BinarySet {
public:
    void Set(const std::string& name, Binary binary);
    Binary Get(const std::string& name) const;  // 不存在时返回 {nullptr, 0}
    std::vector<std::string> GetKeys() const;
    bool Contains(const std::string& key) const;
};
```

| 方法 | 说明 |
| --- | --- |
| `Set(name, binary)` | 将 `binary` 存入键 `name` 下，覆盖同名旧条目。 |
| `Get(name)` | 返回 `name` 对应的 `Binary`；不存在时返回 `{nullptr, 0}`。 |
| `GetKeys()` | 返回所有已存组件名列表。 |
| `Contains(key)` | 判断集合中是否存在键 `key`。 |

```cpp
#include <vsag/vsag.h>

void
export_segments(const vsag::IndexPtr& index) {
    auto serialized = index->Serialize();
    if (serialized.has_value()) {
        const vsag::BinarySet& bs = serialized.value();
        for (const auto& key : bs.GetKeys()) {
            vsag::Binary part = bs.Get(key);
            (void)part;  // 以 `key` 为键将 part.data[0 .. part.size) 写入外部存储
        }
    }
}
```

恢复时，从外部存储重新组装 `BinarySet`，并在空索引实例上调用 [`Index::Deserialize(const BinarySet&)`](index_class.md#序列化)。

## `Reader`

声明于 `include/vsag/readerset.h`，通过 `ReaderPtr`（`std::shared_ptr<Reader>`）持有。抽象随机访问字节源，支持在不预先把整份索引读入内存的情况下按需读取磁盘或远端存储分段。可通过 [`Factory::CreateLocalFileReader`](factory_engine.md#createlocalfilereader) / `Factory::CreateReadFuncReader` 创建，也可直接继承实现自定义存储后端。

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

| 方法 | 说明 |
| --- | --- |
| `Read(offset, len, dest)` | 线程安全地从 `offset` 同步读取 `len` 字节至 `dest`。 |
| `AsyncRead(offset, len, dest, callback)` | 发起异步读取，完成后以 [`IOErrorCode`](#ioerrorcode) 与消息调用 `callback`。 |
| `MultiRead(dests, lens, offsets, count)` | 一次调用批量完成 `count` 段同步读取并紧凑拼接到 `dests`；任一失败返回 `false`。 |
| `Size()` | 返回底层字节源的逻辑总字节数。 |

### `IOErrorCode`

```cpp
enum class IOErrorCode {
    IO_SUCCESS = 0,  // I/O 操作成功
    IO_ERROR = 1,    // 常规 I/O 错误
    IO_TIMEOUT = 2,  // I/O 操作超时
};
```

### `CallBack`

```cpp
using CallBack = std::function<void(IOErrorCode code, const std::string& message)>;
```

传给 `Reader::AsyncRead` 的异步完成回调类型。

## `ReaderSet`

声明于 `include/vsag/readerset.h`。以组件名为键的 `ReaderPtr` 映射表，供 [`Index::Deserialize(const ReaderSet&)`](index_class.md#序列化) 使用，方法语义与 [`BinarySet`](#binaryset) 一致，但以按需读取的 `ReaderPtr` 替代内存缓冲区。

```cpp
class ReaderSet {
public:
    void Set(const std::string& name, ReaderPtr reader);
    ReaderPtr Get(const std::string& name) const;  // 不存在时返回 nullptr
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

### 自定义 Reader 的可选预取提示

自定义 `Reader` 可同时继承 `ReaderPrefetcher`（`include/vsag/readerset.h`），在不改动 `Reader` 虚表 ABI 的前提下接收 `"reader_io"` 转发的搜索期尽力而为预取提示：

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
        // 发起非阻塞范围预取；内部吞掉预取失败，不影响后续正常读取。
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

仅继承 `Reader` 的实现仍保持完全兼容（开启预取提示时自动降级为空操作）。见 `examples/cpp/408_feature_reader_prefetch.cpp`。

<a id="userdefinedioset"></a>

## `Writer` 与 `UserDefinedIOSet`

声明于 `include/vsag/readerset.h`。为配置了 `"user_defined_io"` 的索引提供外部托管的同步随机读写存储：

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

可通过 [`Factory::CreateUserDefinedIO`](factory_engine.md#createreadfuncreader-与-createuserdefinedio) 将读写回调封装为同步配对句柄（或自行继承 `Reader` 与 `Writer`），按流名称注册进 `UserDefinedIOSet` 后传给 `Factory::CreateIndex` 或 `Engine::CreateIndex`。见 `examples/cpp/200_user_defined_io.cpp`。

## `SerializeWriter` 与 `DeserializeReader`

声明于 `include/vsag/serialize_writer.h` 与 `include/vsag/deserialize_reader.h`。用于 Tier 2 分块序列化（`Index::Serialize(SerializeWriter&, chunk_size)`）与多线程并行反序列化（`Index::ParallelDeserialize(DeserializeReader&)`）：

```cpp
constexpr uint64_t DEFAULT_SERIALIZE_CHUNK_SIZE = 128ULL * 1024 * 1024;

class SerializeWriter {
public:
    virtual ~SerializeWriter() = default;
    virtual void Write(const char* data, uint64_t size) = 0;
    virtual std::string GetCompressorName() const;  // 默认返回 "none"
    virtual void BeginCompressedFrame();
    virtual uint64_t EndCompressedFrame();          // 返回该帧压缩后的实际字节数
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

- 不压缩的输出只需实现 `Write` 并保持 `GetCompressorName() == "none"`；启用按帧压缩时需同时覆盖 `GetCompressorName()`、`BeginCompressedFrame()` 与 `EndCompressedFrame()`（返回值必须等于该帧落盘的真实压缩字节数）。
- `DeserializeReader::Read` 与 `ReadDecompressed` 会被多个工作线程在互不重叠的区间上并发调用；遇到越界或损坏数据时必须抛出 `std::exception`（边界检查需防范 `offset + len` 整数溢出）。详见[分块与并行反序列化](../scenarios/persistence.md#分块与并行反序列化)。

## 参见

- [Index](index_class.md#序列化) —— `SerializeStreaming`、`Index::Load`、`Serialize`、`Deserialize` 与 `ParallelDeserialize`。
- [Factory 与 Engine](factory_engine.md#createlocalfilereader) —— `CreateLocalFileReader`、`CreateReadFuncReader` 与 `CreateUserDefinedIO`。
- [持久化与加载](../scenarios/persistence.md) —— 序列化格式选型与部署实践。
