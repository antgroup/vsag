<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 持久化与加载

VSAG 提供两套独立的索引二进制持久化格式：面向单文件上线与加载期 IO 布局覆盖的头部前置**流式 TLV 格式**（`SerializeStreaming`、`DeserializeStreaming` 与静态方法 `Index::Load`），以及面向键值/对象存储、按需 `ReaderSet` 读取、Python `pyvsag` 与多线程分块加载的尾部元数据**分段与流格式**（`Serialize`、`Deserialize` 与 `ParallelDeserialize`）。请根据存储介质、索引类型与服务部署形态选型；**两种二进制格式互不兼容，切勿混用**。

| 速览项 | 说明 |
| --- | --- |
| 推荐默认路径 | C++ 单文件加载服务：`SerializeStreaming` + `Index::Load`；KV / 分片存储 / Python：`Serialize` + `Deserialize`（`pyvsag` `save` / `load`） |
| Tier 2 进阶能力 | [HGraph](../indexes/hgraph.md) 分块序列化（`SerializeWriter`，支持逐帧压缩）与并发反序列化（`ParallelDeserialize` + `DeserializeReader`） |
| 语言支持 | C++17+（全部格式与加载器）；Python 3.10+ `pyvsag`（`save`、`load`、`Index.from_file`）；[C API](../guide/c_api.md) |
| 公开头文件 | `include/vsag/index.h`、`include/vsag/load_parameters.h`、`include/vsag/binaryset.h`、`include/vsag/readerset.h`、`include/vsag/serialize_writer.h`、`include/vsag/deserialize_reader.h` |
| 相关文档 | [磁盘与低内存检索](disk_search.md)、[索引生命周期与增量更新](index_lifecycle.md)、[序列化类型](../api/serialization.md) |

## 格式选型与索引支持矩阵

| 格式族 | 二进制布局 | 写出与加载入口 | 适用场景 |
| --- | --- | --- | --- |
| **流式序列化**（Tier 1） | 头部前置（`"vsagstm0"` 魔数、带校验 JSON 元数据与 `block_manifest`、带类型 TLV 块、`section_end`） | `SerializeStreaming(ostream)` -> `Index::Load(istream, LoadParameters)` 或 `DeserializeStreaming(istream)` | C++ 单文件服务部署：无需预先构造空索引，直接从文件头元数据创建索引并在加载期覆盖内存/磁盘 IO 策略。 |
| **分段与流序列化**（Tier 1） | 尾部元数据（按序写出各组件数据，文件尾部 footer 记录元数据与偏移） | `Serialize()` / `Serialize(ostream)` / `Serialize(WriteFuncType)` -> `Deserialize(BinarySet)` / `Deserialize(ReaderSet)` / `Deserialize(istream)`；`pyvsag` `save` / `load` | KV 或对象存储分片托管、Python `pyvsag` 工作流，以及仅支持 footer 格式的索引（`simq`、`lazy_hgraph`、HGraph MCI）。 |
| **分块与并行加载**（Tier 2） | footer 格式变体，在 `"chunked_layout"` 中记录各帧物理偏移与可选压缩算法 | `Serialize(SerializeWriter&, chunk_size)` -> `ParallelDeserialize(DeserializeReader&)` | 多 GiB 级 [HGraph](../indexes/hgraph.md) 索引，需要逐帧独立压缩（如 `zstd`）与多线程 `pread` 并发加载。 |

> **格式边界**：严禁跨格式混用读写接口。`SerializeStreaming` 写出的文件必须通过 `Index::Load` 或 `DeserializeStreaming` 读取；`Serialize`（或 `pyvsag` `save`）生成的产物必须通过 `Deserialize`、`ParallelDeserialize` 或 `pyvsag` `load` / `Index.from_file` 读取。

### 索引能力支持矩阵

| 索引 | 流式格式（`SerializeStreaming` / `Index::Load`） | 分段与流格式（`Serialize` / `Deserialize`） | 分块与 `ParallelDeserialize`（Tier 2） | Python `pyvsag`（`save` / `load`） |
| --- | :---: | :---: | :---: | :---: |
| [HGraph](../indexes/hgraph.md)（`"hgraph"`） | 支持 (1) | 支持 | 支持 | 支持（含 `Index.from_file`） |
| [IVF](../indexes/ivf.md)（`"ivf"`） | 支持 | 支持 | 不支持 | 支持 |
| [SINDI_V2](../indexes/sindi_v2.md)（`"sindi_v2"`） | 支持 (2) | 支持 (2) | 不支持 | 支持 |
| [SIMQ](../indexes/simq.md)（`"simq"`） | 不支持 | 支持 | 不支持 | 仅 C++ (4) |
| [LazyHGraph](../indexes/lazy_hgraph.md)（`"lazy_hgraph"`） | 不支持 (3) | 支持 | 不支持 | 支持 |
| [Pyramid](../indexes/pyramid.md)（`"pyramid"`） | 支持 (1) | 支持 | 不支持 | 支持 (4) |
| [BruteForce](../indexes/brute_force.md)（`"brute_force"`） | 支持 | 支持 | 不支持 | 支持 |
| [WARP](../indexes/warp.md)（`"warp"`） | 支持 | 支持 | 不支持 | 仅 C++ (4) |
| [SINDI](../indexes/sindi.md)（`"sindi"`）`[Legacy]` | 支持 (2) | 支持 (2) | 不支持 | 支持 |

1. HGraph 与 Pyramid 默认支持流式序列化；若 HGraph 开启 MCI（`use_mci` 或 MCI 构建参数），或 HGraph / Pyramid 处于增量 PiPNN 状态（`pipnn_incremental_add: true`），则必须改用 `Serialize` / `Deserialize`。
2. 可变（mutable）与只读（immutable）`sindi_v2`、`sindi` 均支持流式与 footer 两种格式；开启时间路由的可变稀疏索引在反序列化恢复后可正常查询，但拒绝继续增量 `Add()`。
3. `"lazy_hgraph"` 及通用懒加载包装（`"lazy": {"enabled": true}`）不支持流式序列化，请使用 `Serialize` / `Deserialize`。
4. 虽然 `pyvsag` 的 `save()` 与 `load()` 封装了通用文件流 C ABI，但多向量数据集（`simq` 与 `warp` 使用的 `Dataset::MultiVectors`）仅提供 C++ 接口，且 `pyramid` 层级分区依赖的 `Dataset::Paths` 尚未在 `pyvsag` 中暴露。

<a id="流式序列化"></a>

## 流式序列化与 Index::Load

`SerializeStreaming` 写出单向前进的自描述文件：起始固定头包含 `"vsagstm0"` 魔数、`format_version`、带校验和的 JSON 元数据（记录索引名称、`basic_info["index_param"]` 与 `block_manifest`），随后依次排列带类型的 TLV 数据块（`block_header` + `block_payload`），并以 `section_end` 结尾。读取端无需先定位到文件末尾，直接调用 `Index::GetStreamingMetadata(in_stream)` 即可获取各 TLV 块的版本与字节偏移；兼容读取端在遇到未知的非关键（non-critical）TLV 块时会自动跳过。

![流式序列化使用模型](../figures/advanced/streaming-serialization-usage.svg)

上线检索服务时优先使用 **`Index::Load(in_stream, load_params, allocator)`**：与 `Deserialize` 和 `DeserializeStreaming` 不同，调用方**无需预先创建空索引**。`Index::Load` 会读取头部元数据、在内部创建匹配的索引实例、按 `LoadParameters` 应用存储布局覆盖，并直接返回可查询的 `IndexPtr`。仅当调用方已手动构造好兼容的空索引且希望按原样全量恢复至内存时，才使用 `DeserializeStreaming(in_stream)`。

### `LoadParameters` 加载策略覆盖

`vsag::LoadParameters`（`include/vsag/load_parameters.h`）将离线构建参数与线上服务的内存/磁盘布局解耦，既可从 JSON 字符串构造，也可链式调用 `.Set(key, value)` 与 `.SetReader(key, reader)`：

| 目标索引 | `LoadParameters` 配置键 | 加载期行为 |
| --- | --- | --- |
| `hgraph` | `base_io_type`、`base_file_path`、`base_direct_read`、`precise_io_type`、`precise_file_path`、`precise_direct_read`、`precise_enable_prefetch_hint`、`raw_vector_io_type`、`raw_vector_file_path`，以及 `.SetReader("precise_reader", reader)` | 覆盖各组件 IO 后端（`memory_io`、`block_memory_io`、`mmap_io`、`buffer_io`、`async_io`、`uring_io`、`reader_io`）。传入 `precise_reader` 时会校验其 `Size()` 与 `high_precision_codes` 载荷长度及校验和一致。 |
| `ivf` | `"precise_io_type": "reader_io"` + `.SetReader("precise_reader", reader)`、`precise_enable_read_cache`、`precise_cache_total_size`、`precise_enable_prefetch_hint` | 将 `high_precision_codes`（`"flat"` 布局）或 `ivf_precise_bucket`（`"bucket"` 布局）绑定到外部 `Reader`（要求 `use_reorder: true`），并可开启读缓存。 |
| `brute_force`、`warp` | `base_io_type`、`precise_io_type`、`raw_vector_io_type`、`use_attribute_filter` | `base_codes` 必须驻留内存；设 `"use_attribute_filter": false` 可跳过可选属性过滤块。 |
| `sindi_v2`、`sindi`、`pyramid` | 默认 `{}` | 从头部元数据创建索引，并将全部 TLV 数据块恢复到内存。 |

### C++ 流式保存与加载示例

以下 C++17 示例通过 `SerializeStreaming` 保存 HGraph 索引，使用 `Index::Load` 将 `high_precision_codes` 精排层按需绑定到本地文件 `Reader`（无需预先构造空索引，完整工程示例见 `examples/cpp/403_persistent_streaming_load.cpp` 与 `examples/cpp/404_persistent_streaming_load_hybrid.cpp`），同时演示 `DeserializeStreaming`：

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

    // 1. 写出自描述流式文件（返回 tl::expected<void, Error>）
    {
        std::ofstream out(kPath, std::ios::binary);
        if (!index->SerializeStreaming(out)) return 1;
    }

    // 2. 读取 TLV 块偏移并通过 Index::Load 直接加载（无需预先创建空索引）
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

    // 3. 备选方式：向预先创建好的空索引执行全内存恢复
    auto restored = vsag::Factory::CreateIndex("hgraph", build_params).value();
    {
        std::ifstream restore_in(kPath, std::ios::binary);
        if (!restored->DeserializeStreaming(restore_in)) return 1;
    }

    std::vector<float> qvec(kDim, 0.1F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(qvec.data())->Owner(false);
    auto hits = served->KnnSearch(query, /*k=*/5, R"({"hgraph": {"ef_search": 64}})").value();
    std::cout << "加载向量数=" << served->GetNumElements() << ", 首条命中=" << hits->GetIds()[0] << "\n";
    served.reset();
    precise_reader.reset();
    std::remove(kPath);
    return 0;
}
```

如需在终端或通过 HTML 可视化检查流式索引文件的字节占比与 TLV 块明细，可编译并运行 `visualize_index` 工具（`cmake --build build --target visualize_index`，执行 `visualize_index --index_path <file> --html <out.html>`）。

## 分段与流序列化

基于尾部 footer 的 `Serialize` 与 `Deserialize` 接口覆盖全部九种 VSAG 索引。除 Python HGraph 专用的 `pyvsag.Index.from_file` 外，所有 `Deserialize` 重载都要求目标实例是**空索引**（`GetNumElements() == 0`），且创建参数（`dtype`、`metric_type`、`dim` 与量化结构）与序列化时一致。

| 接口重载 / 绑定 | 头文件或模块 | 存储模式 |
| --- | --- | --- |
| `save(path)` / `load(path)`（及 `Index.from_file(path)`） | Python `pyvsag` | 面向 `pyvsag` 所支持索引的单文件持久化（`Index.from_file` 支持直接从 HGraph 文件元数据重开索引，无需预建空实例）。 |
| `Serialize(std::ostream&)` / `Deserialize(std::istream&)` | `include/vsag/index.h` | 单文件流或内存流读写（`examples/cpp/402_persistent_streaming.cpp`）。 |
| `Serialize()` -> `BinarySet` / `Deserialize(const BinarySet&)` | `include/vsag/binaryset.h` | 按命名二进制段存取，适合 KV 引擎、对象存储或网络传输（`examples/cpp/401_persistent_kv.cpp`）。 |
| `Deserialize(const ReaderSet&)` | `include/vsag/readerset.h` | 配合 `Factory::CreateLocalFileReader` 或自定义 `vsag::Reader` 按需懒读取（详见[序列化类型](../api/serialization.md)）。 |
| `Serialize(WriteFuncType)` | `include/vsag/index.h` | 定位写回调 `(uint64_t offset, uint64_t size, const void* data)`，适合自定义缓冲或远端存储写入器。 |

### Python 保存与加载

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

    # 通用方式（适用于 pyvsag 支持的各索引类型）：先用相同参数构造空 Index，再调用 load()
    restored = pyvsag.Index("hgraph", params)
    restored.load(path)
    hit_ids, _ = restored.knn_search(vectors[0], k=5, parameters=json.dumps({"hgraph": {"ef_search": 64}}))

    # HGraph 快捷方式：直接从文件 footer 元数据打开，无需预先构造空 Index
    reopened = pyvsag.Index.from_file(path)
    assert reopened.get_num_elements() == 300 and int(hit_ids[0]) == 0
```

### C++ 文件流、`BinarySet`、`ReaderSet` 与 `WriteFuncType`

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

    // 1. std::ostream / std::istream 单文件流持久化
    {
        std::ofstream out(kStreamPath, std::ios::binary);
        if (!index->Serialize(out)) return 1;
    }
    auto from_stream = vsag::Factory::CreateIndex("hgraph", build_params).value();
    {
        std::ifstream in(kStreamPath, std::ios::binary);
        if (!from_stream->Deserialize(in)) return 1;
    }

    // 2. BinarySet（KV / 对象存储分段）+ 3. ReaderSet（LocalFileReader 按需读取）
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

    // 4. WriteFuncType 写回调：参数顺序固定为 (uint64_t offset, uint64_t size, const void* data)
    uint64_t total_bytes = 0;
    if (!index->Serialize([&](uint64_t offset, uint64_t size, const void* data) {
            if (data != nullptr && offset + size > total_bytes) total_bytes = offset + size;
        })) {
        return 1;
    }

    std::cout << "恢复向量数: " << from_stream->GetNumElements() << ", " << from_bs->GetNumElements()
              << ", " << from_readers->GetNumElements() << " (写出字节=" << total_bytes << ")\n";
    from_readers.reset();
    reader_set = vsag::ReaderSet{};
    std::remove(kStreamPath);
    for (const auto& p : segment_files) std::remove(p.c_str());
    return 0;
}
```

<a id="分块与并行反序列化"></a>

## 分块与并行反序列化（Tier 2）

顺序 `Deserialize(std::istream&)` 在单线程上串行读取和解码，加载多 GiB 级 [HGraph](../indexes/hgraph.md) 索引时难以发挥多核 CPU 与高带宽 NVMe/对象存储的并发吞吐。HGraph 为此提供 Tier 2 分块写出与并行加载入口（其他索引类型调用返回 `ErrorType::UNSUPPORTED_INDEX_OPERATION`）：

- **`Index::Serialize(SerializeWriter& writer, uint64_t chunk_size = DEFAULT_SERIALIZE_CHUNK_SIZE)`**（`include/vsag/serialize_writer.h`）：将大组件的 IO 数据切分为逻辑大小不超过 `chunk_size`（默认 `DEFAULT_SERIALIZE_CHUNK_SIZE` 为 **128 MiB**）的独立帧，小组件（`"whole"`）与组件头尾保持自包含，并在 footer 的 `"chunked_layout"` 中记录物理帧偏移与压缩器名称。不压缩时保留默认 `GetCompressorName() == "none"`；启用帧压缩（如 `"zstd"`）时需重写 `GetCompressorName()`、`BeginCompressedFrame()` 与 `EndCompressedFrame()`，保证每帧可独立解压。
- **`Index::ParallelDeserialize(DeserializeReader& reader)`**（`include/vsag/deserialize_reader.h`）：主线程先校验 footer 布局并预分配各组件存储区间，随后按每帧一个任务投递到绑定在 `vsag::Resource` / `vsag::Engine` 上的 `ThreadPool`（未绑定时使用内部默认线程池），各工作线程无锁并发写入互不重叠的字节区间，最后由主线程完成收尾校验。

| HGraph 持久化文件形态 | `Deserialize(std::istream&)` | `ParallelDeserialize(DeserializeReader&)` |
| --- | --- | --- |
| 常规 `Serialize(std::ostream&)` 未压缩文件 | 支持 | 支持（自动走探测路径） |
| 分块（`SerializeWriter`）未压缩文件（`"none"`） | 支持（body 字节顺序与常规格式一致） | 支持（按 `"chunked_layout"` 并发加载） |
| 分块（`SerializeWriter`）压缩文件（如 `"zstd"`） | 明确报错拒绝（需逐帧解压） | 支持（需重写 `ReadDecompressed`） |

<a id="加载不带布局的文件"></a>
<a id="loading-files-without-a-layout"></a>

**加载不带布局的文件**：由常规 `Serialize(std::ostream&)` 写出的未压缩 HGraph 文件虽然不含 `"chunked_layout"`，仍可直接交给 `ParallelDeserialize` 并发加载。主线程会自动切换到探测路径，顺序扫描组件头部、预分配 IO 区间并记录字节偏移，再按 `128 MiB` 粒度切分填充任务交由线程池并发读取，无需重新序列化既有文件（压缩文件因无法探测帧边界，必须携带 `"chunked_layout"`）。

实现 `DeserializeReader` 时需遵守两条并发约定：

1. **无锁线程安全定位读**：工作线程会在互不重叠的区间上并发调用 `Read(offset, len, dest)` 与 `ReadDecompressed(offset, compressed_size, consume)`。请使用 `pread` 语义的独立定位读或文件句柄池，避免多个线程共用单把互斥锁串行化游标；遇到短读或越界（注意防范 `offset + len` 无符号溢出）时必须抛出 `std::exception`。
2. **线程安全 `Allocator` 与线程数配置**：工作线程会通过索引绑定的 `Allocator` 分配内存，自定义分配器必须保证线程安全。建议按存储并发带宽配置 4–16 线程的 `ThreadPool`（单线程因帧调度开销反而慢于顺序 `Deserialize`）。

```cpp
#include <vsag/vsag.h>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

// 最小化内存版未压缩 SerializeWriter + 线程安全定位读 DeserializeReader。
// 若需 zstd 帧压缩，请在 writer 上重写 GetCompressorName / BeginCompressedFrame /
// EndCompressedFrame，并在 reader 上重写 ReadDecompressed。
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
    std::cout << "并行恢复向量数: " << restored->GetNumElements() << "\n";
    return 0;
}
```

## 约束与版本兼容性

保存带标记删除的非 MCI HGraph 快照前，请先升级读取端。LazyHGraph 的图阶段同样适用。旧版读取端加载普通快照后可能重新返回已删除的记录，或因无法识别关键块 `hgraph_deleted_ids` 而拒绝流式快照。若旧快照缺少删除标记，请重放删除记录或用有效数据重建。v0.14 格式不支持保存带标记删除的索引。

- **`Deserialize*` 要求目标为空索引（`ErrorType::INDEX_NOT_EMPTY`）**：`Deserialize`、`DeserializeStreaming` 与 `ParallelDeserialize` 在目标索引非空时直接返回 `INDEX_NOT_EMPTY`，且要求创建空索引时的 `dtype`、`metric_type`、`dim` 与量化配置同序列化文件一致。若希望由加载器根据文件元数据自动构造索引，请使用静态方法 `Index::Load`（C++ 流式格式）或 `pyvsag.Index.from_file`（Python HGraph footer 格式）。
- **`tl::expected<void, Error>` 返回值判空**：`Serialize(ostream)`、`Serialize(WriteFuncType)`、`Serialize(SerializeWriter&)`、`SerializeStreaming`、`Deserialize`、`DeserializeStreaming` 与 `ParallelDeserialize` 返回 `tl::expected<void, Error>`，请通过 `.has_value()` 或布尔转换检查错误，切勿对其调用 `.value()`。
- **持久化与加载期间禁止并发写操作**：执行序列化或反序列化期间不得并发调用 `Build`、`Add`、`Remove` 或 `Update*`（并发读写契约与 `SetImmutable()` 只读冻结见[索引生命周期与增量更新](index_lifecycle.md)）。
- **`WriteFuncType` 参数顺序与外部 `Reader` 生命周期**：`WriteFuncType` 签名为 `(uint64_t offset, uint64_t size, const void* data)`。通过 `LoadParameters` 绑定 `precise_reader` 或通过 `ReaderSet` 按需读取时，底层文件或存储句柄必须在索引存活期内保持有效，且 `precise_reader->Size()` 必须与对应精排块载荷字节长度精确一致。
- **跨版本产物兼容性校验**：流式 TLV 数据块各自携带独立的 `block_version` 与关键标志（critical），遇到不兼容的关键块版本会立即报错而非误读字节。跨版本升级 VSAG 前，请参见[二进制兼容性校验](../tuning/runtime_integration.md#二进制兼容性校验)验证线上持久化产物，并查阅[版本发布说明](../resources/release_notes.md)。

## 下一步

- 配置内存粗排 + 磁盘精排检索架构与读缓存：[磁盘与低内存检索](disk_search.md)。
- 了解离线训练、增量更新删除、分片合并与只读冻结：[索引生命周期与增量更新](index_lifecycle.md)。
- 查阅 `BinarySet`、`Reader`、`ReaderSet` 与 `ReaderPrefetcher` 完整类型定义：[序列化类型](../api/serialization.md)。
- 在版本升级前批量回归旧版索引文件：[二进制兼容性校验](../tuning/runtime_integration.md#二进制兼容性校验)。
