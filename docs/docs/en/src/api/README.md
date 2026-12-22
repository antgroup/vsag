<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

<a id="api-reference"></a>

# C++ API Reference

This chapter documents VSAG's public C++17 API installed under `include/vsag/`. It organizes the classes, structs, enums, and free functions by responsibility and explains ownership, lifetimes, and calling contracts alongside the authoritative headers.

| Item | Details |
| --- | --- |
| Umbrella header | `#include <vsag/vsag.h>` (`include/vsag/vsag.h`) |
| Namespace & standard | `vsag` namespace, C++17 or newer |
| Related | [5-Minute Quickstart](../guide/quickstart.md), [Core Concepts](../guide/core_concepts.md), [Indexes](../indexes/), [Index Parameters](../resources/index_parameters.md) |

> To configure index build and search JSON keys (`index_param`, quantizers, and runtime options), see [Indexes](../indexes/), [Quantization](../quantization/), and [Index Parameters](../resources/index_parameters.md). For other language bindings, see [Python (`pyvsag`)](../guide/pyvsag.md), [C API](../guide/c_api.md), and [Node.js / TypeScript (vsag)](typescript.md).

## Include and namespace

Include `<vsag/vsag.h>` to pull in the entire public C++ surface. Every public symbol lives in the `vsag` namespace:

```cpp
#include <string>
#include <vsag/vsag.h>

int
main() {
    vsag::init();                       // one-time process initialization
    std::string ver = vsag::version();  // git-derived version string
    return ver.empty() ? 1 : 0;
}
```

| Free function | Header | Description |
| --- | --- | --- |
| `bool vsag::init()` | `include/vsag/vsag.h` | Initializes the library once per process before other API calls. Always returns `true`. |
| `std::string vsag::version()` | `include/vsag/vsag.h` | Returns the build version string derived from the git revision. |

## Error-handling model

Most fallible operations return `tl::expected<T, Error>` (declared in `include/vsag/expected.hpp`) rather than throwing C++ exceptions. A small set of legacy statistics accessors throw `std::runtime_error` when an index does not implement them; those methods are marked explicitly on the [Index](index_class.md) page.

```cpp
#include <iostream>
#include <memory>
#include <string>
#include <vsag/vsag.h>

void
create_example(const std::string& params) {
    auto result = vsag::Factory::CreateIndex("hgraph", params);
    if (not result.has_value()) {
        const vsag::Error& err = result.error();
        std::cerr << "create failed (" << static_cast<int>(err.type) << "): " << err.message
                  << '\n';
        return;
    }
    std::shared_ptr<vsag::Index> index = result.value();
    (void)index;
}
```

`Error` pairs a machine-readable `ErrorType` code with a diagnostic `message`:

```cpp
struct Error {
    ErrorType type;
    std::string message;
};
```

### `ErrorType`

Declared in `include/vsag/errors.h`. Enumerator values start at `1` (`0` is reserved).

| Category | Value | Meaning |
| --- | --- | --- |
| Common | `UNKNOWN_ERROR` | Unclassified failure. |
| Common | `INTERNAL_ERROR` | Internal algorithm or invariant failure. |
| Common | `INVALID_ARGUMENT` | Caller supplied an invalid parameter or missing ID. |
| Behavior | `WRONG_STATUS` | Index is in an invalid state for the requested call. |
| Behavior | `BUILD_TWICE` | Index was already built and cannot run `Build` again. |
| Behavior | `INDEX_NOT_EMPTY` | `Deserialize` or `DeserializeStreaming` targeted a non-empty index. |
| Behavior | `UNSUPPORTED_INDEX` | Requested index factory name does not exist. |
| Behavior | `UNSUPPORTED_INDEX_OPERATION` | Concrete index does not implement this optional method. |
| Behavior | `DIMENSION_NOT_EQUAL` | Input vector dimension does not match the index dimension. |
| Behavior | `INDEX_EMPTY` | Index is empty and cannot execute search or serialization. |
| Runtime | `NO_ENOUGH_MEMORY` | Memory allocation failed. |
| Runtime | `READ_ERROR` | Failed to read from a serialized binary or reader. |
| Runtime | `MISSING_FILE` | Required external file was missing during deserialization. |
| Runtime | `INVALID_BINARY` | Serialized binary header, layout, or payload is corrupted. |

Most `Index` virtual methods default to returning `UNSUPPORTED_INDEX_OPERATION` when an algorithm does not implement an optional capability. Call [`Index::CheckFeature`](index_class.md#checkfeature) ahead of time to test feature availability cleanly.

## Header map

| Public headers | Primary symbols | Reference page |
| --- | --- | --- |
| `include/vsag/factory.h`, `include/vsag/engine.h`, `include/vsag/vsag.h` | `Factory`, `Engine`, `init`, `version` | [Factory & Engine](factory_engine.md) |
| `include/vsag/index.h` | `Index`, `IndexType`, `RemoveMode`, `MergeUnit`, `StreamingIndexMetadata` | [Index](index_class.md) |
| `include/vsag/dataset.h`, `include/vsag/search_metrics.h` | `Dataset`, `SparseVector`, `MultiVector`, `MultiVector16`, `SearchResultMetrics` | [Dataset](dataset.md) |
| `include/vsag/search_request.h`, `include/vsag/search_session.h`, `include/vsag/search_profile.h`, `include/vsag/filter.h`, `include/vsag/concurrent_filter.h`, `include/vsag/bitset.h`, `include/vsag/iterator_context.h`, `include/vsag/search_param.h` | `SearchRequest`, `SearchSession`, `SearchProfile`, `Filter`, `ConcurrentFilterProvider`, `Bitset`, `IteratorContext` | [Search Request & Filters](search.md) |
| `include/vsag/binaryset.h`, `include/vsag/readerset.h`, `include/vsag/load_parameters.h`, `include/vsag/serialize_writer.h`, `include/vsag/deserialize_reader.h` | `BinarySet`, `Binary`, `Reader`, `Writer`, `ReaderSet`, `UserDefinedIOSet`, `LoadParameters`, `SerializeWriter`, `DeserializeReader` | [Serialization Types](serialization.md) |
| `include/vsag/resource.h`, `include/vsag/search_resource.h`, `include/vsag/allocator.h`, `include/vsag/thread_pool.h`, `include/vsag/options.h`, `include/vsag/logger.h` | `Resource`, `SearchResource`, `Allocator`, `AllocatorWrapper`, `ThreadPool`, `Options`, `Logger` | [Resource Management](resource.md) |
| `include/vsag/attribute.h`, `include/vsag/index_features.h`, `include/vsag/index_detail_info.h`, `include/vsag/utils.h`, `include/vsag/constants.h` | `Attribute`, `AttributeSet`, `IndexFeature`, `IndexDetailInfo`, `RPTPartitionParams` | [Auxiliary Types](types.md) |

## In this chapter

- [Factory & Engine](factory_engine.md) — create indexes, file/callback readers, and user-defined IO handles, or bind shared resources with `Engine`.
- [Index](index_class.md) — build, train, search, update, merge, serialize, load, and inspect indexes.
- [Dataset](dataset.md) — construct dense, sparse, and multi-vector inputs and read search results or per-query metrics.
- [Search Request & Filters](search.md) — configure `SearchRequest`, `SearchSession`, `Filter`, `Bitset`, and custom distance callbacks.
- [Serialization Types](serialization.md) — manage `LoadParameters`, `BinarySet`, `ReaderSet`, `UserDefinedIOSet`, and chunked writers/readers.
- [Resource Management](resource.md) — customize `Allocator`, `ThreadPool`, `Resource`, `SearchResource`, `Options`, and `Logger`.
- [Auxiliary Types](types.md) — work with `AttributeSet`, `IndexFeature`, `IndexDetailInfo`, `utils.h` helpers, and `constants.h` keys.
