<!-- vsag-doc
tier: 2
category: api
status: specialized
languages: typescript
-->

# Node.js / TypeScript（vsag）

npm 包 `vsag` 基于 C++17 Node-API v8 原生扩展（`vsag_node.node`）封装 VSAG，并内置完整的 TypeScript 类型声明（`dist/index.d.ts`）。它面向 Node.js 16+ 应用提供稠密 `float32` 向量建库、k-NN 与范围检索、按 ID 计算距离、二进制快照持久化以及日志级别控制能力。

| 项目 | 说明 |
| --- | --- |
| 安装命令 | `npm install vsag` |
| 层级 / 状态 | Tier 2 — 专用 Node.js / TypeScript 语言绑定 |
| 运行时与 ABI | Node.js `>= 16.0.0`，Node-API v8（`node-addon-api` `^7.0.0`） |
| 模块与类型声明 | CommonJS（`dist/index.js`），附带 ES2020 TypeScript 声明文件（`dist/index.d.ts`，TypeScript `^5.0.0`） |
| 向量与 ID 输入 | 稠密 `float32` 向量（`Float32Array`）与有符号 64 位整数 ID（`BigInt64Array`） |
| 持久化兼容 | 通过 `save(filename)` 与 `load(filename)` 读写原生二进制流格式（可与 C++ 及 `pyvsag` 互读） |
| 相关文档 | [安装](../guide/installation.md)、[C++ API 参考](./)、[Python（`pyvsag`）](../guide/pyvsag.md) |

## 安装与源码编译

### 从 npm 安装

```bash
npm install vsag
```

### 从 VSAG 仓库源码构建

在本地编译原生扩展需要安装 Node.js 16+、npm、CMake 3.18+，并预先准备好 VSAG 的 C++ 编译工具链与系统依赖库（详见[安装](../guide/installation.md)）。

1. 安装 `typescript/package.json` 声明的开发依赖（`cmake-js`、`node-addon-api`、`typescript`）：

   ```bash
   npm --prefix typescript install
   ```

2. 在仓库根目录开启 `ENABLE_NODE_BINDS=ON` 构建 `vsag_node` CMake 目标，将生成的 `vsag_node.node` 放入 `typescript/build/Release/`（即 `typescript/dist/index.js` 加载 `../build/Release/vsag_node.node` 的位置），随后编译 TypeScript 封装层：

   ```bash
   cmake -S . -B build-node -DCMAKE_BUILD_TYPE=Release -DENABLE_NODE_BINDS=ON
   cmake --build build-node --target vsag_node --parallel 6
   mkdir -p typescript/build/Release
   cp build-node/vsag_node.node typescript/build/Release/vsag_node.node
   npm --prefix typescript run build:ts
   ```

   也可以直接将 `cmake-js` 指向仓库根目录下的 `CMakeLists.txt` 完成编译：

   ```bash
   npx --prefix typescript cmake-js compile --directory . --out typescript/build --CDENABLE_NODE_BINDS=ON
   npm --prefix typescript run build:ts
   ```

`typescript/package.json` 定义的脚本命令：

| 脚本名 | 执行命令 | 用途 |
| --- | --- | --- |
| `build:native` | `cmake-js compile --CDENABLE_NODE_BINDS=ON` | 通过 `cmake-js` 编译 `vsag_node.node` 原生扩展。 |
| `build:ts` | `tsc` | 将 TypeScript 封装代码编译至 `typescript/dist/`（生成 `index.js` 与 `index.d.ts`）。 |
| `build` | `npm run build:native && npm run build:ts` | 依次执行原生扩展编译与 TypeScript 编译。 |
| `clean` | `cmake-js clean && rm -rf dist` | 清理原生编译目录与 `typescript/dist/` 产物。 |

### 运行 TypeScript 示例

可使用 `ts-node` 直接运行 `examples/typescript/103_index_hgraph.ts`，或先编译为 CommonJS JavaScript 再用 `node` 执行：

```bash
npx ts-node examples/typescript/103_index_hgraph.ts

# 或先用 tsc 编译为 JavaScript 再运行：
npx tsc examples/typescript/103_index_hgraph.ts \
    --target es2020 --module commonjs --esModuleInterop
node examples/typescript/103_index_hgraph.js
```

## 最小可运行示例

下面的完整独立程序在 [`examples/typescript/103_index_hgraph.ts`](https://github.com/antgroup/vsag/blob/main/examples/typescript/103_index_hgraph.ts)（包含 `build`、`knnSearch`、`save`、`load` 与 `getNumElements`）的基础上扩展，额外演示了 `setLoggerInfo` 日志控制与 `calcDistancesById` 按 ID 计算距离：

```typescript
import { Index, SearchResult, setLoggerInfo } from "vsag";

function main(): void {
    setLoggerInfo();

    const numVectors = 1000;
    const dim = 128;
    const ids = new BigInt64Array(numVectors);
    const vectors = new Float32Array(numVectors * dim);

    for (let i = 0; i < numVectors; i++) {
        ids[i] = BigInt(i);
    }
    for (let i = 0; i < numVectors * dim; i++) {
        vectors[i] = Math.random();
    }

    const indexParams = JSON.stringify({
        dtype: "float32",
        metric_type: "l2",
        dim,
        index_param: {
            base_quantization_type: "fp32",
            max_degree: 16,
            ef_construction: 100,
            alpha: 1.2,
        },
    });

    const index = new Index("hgraph", indexParams);
    index.build(vectors, ids, numVectors, dim);

    const queryVector = new Float32Array(dim);
    for (let i = 0; i < dim; i++) {
        queryVector[i] = Math.random();
    }

    const searchParams = JSON.stringify({ hgraph: { ef_search: 100 } });
    const topk = 10;
    const result: SearchResult = index.knnSearch(queryVector, topk, searchParams);

    for (let i = 0; i < result.ids.length; i++) {
        console.log(`${result.ids[i]}: ${result.distances[i]}`);
    }

    const candidateIds = new BigInt64Array([0n, 1n, 99999n]);
    const exactOrQuantDists = index.calcDistancesById(queryVector, candidateIds);
    console.log("Missing ID is NaN:", Number.isNaN(exactOrQuantDists[2]));

    const filename = "/tmp/103_index_hgraph_ts.index";
    index.save(filename);

    const reloaded = new Index("hgraph", indexParams);
    reloaded.load(filename);
    console.log(`After load, index contains: ${reloaded.getNumElements()} elements`);
}

main();
```

## API 参考

### 导出的类型接口

```typescript
export interface SearchResult {
    ids: BigInt64Array;
    distances: Float32Array;
}

export interface MinMaxId {
    minId: number;
    maxId: number;
}
```

| 接口名 | 字段 | 说明 |
| --- | --- | --- |
| `SearchResult` | `ids: BigInt64Array`、`distances: Float32Array` | 按距离由近到远排列的命中 ID 与距离，数组长度等于实际命中条数（`knnSearch` 中 `<= k`）。 |
| `MinMaxId` | `minId: number`、`maxId: number` | 当前索引中的最小与最大有效 ID；空索引或不支持时返回 `{ minId: -1, maxId: -1 }`。 |

### `Index` 类方法

| 方法签名 | 返回值 | 说明 |
| --- | --- | --- |
| `new Index(name: string, parameters: string)` | `Index` | 调用 `vsag::Factory::CreateIndex(name, parameters)` 创建索引，两个参数均必须为字符串。 |
| `build(vectors: Float32Array, ids: BigInt64Array, numElements: number, dim: number)` | `void` | 从行优先一维 `Float32Array`（长度 `numElements * dim`）与 `numElements` 个 ID 构建索引。 |
| `add(vectors: Float32Array, ids: BigInt64Array, numElements: number, dim: number)` | `void` | 向索引动态增量写入 `numElements` 条稠密 `float32` 向量及对应 64 位 ID。 |
| `remove(ids: BigInt64Array)` | `number` | 按 ID 批量删除向量，返回实际删除条数（未删除或底层不支持时返回 `0`）。 |
| `knnSearch(vector: Float32Array, k: number, parameters: string)` | `SearchResult` | 对单条稠密 `float32` 查询向量（长度为 `vector.length`）执行 `k` 近邻检索。 |
| `rangeSearch(vector: Float32Array, threshold: number, parameters: string)` | `SearchResult` | 对单条稠密 `float32` 查询向量执行范围检索，返回距离不超过 `threshold` 的近邻。 |
| `calcDistancesById(query: Float32Array, ids: BigInt64Array)` | `Float32Array` | 计算单条稠密 `float32` 查询到 `ids` 中各候选向量的距离（缺失或已删 ID 返回 `NaN`）。 |
| `calDistanceById(query: Float32Array, ids: BigInt64Array)` | `Float32Array` | `calcDistancesById(query, ids)` 的兼容旧别名。 |
| `save(filename: string)` | `void` | 将索引按 VSAG 原生二进制流格式序列化写入 `filename`。 |
| `load(filename: string)` | `void` | 将 `filename` 反序列化加载至以相同 `name` 与 `parameters` 构造的 `Index` 实例中。 |
| `getNumElements()` | `number` | 返回索引当前存储的向量总条数。 |
| `getMemoryUsage()` | `number` | 返回索引当前占用的内存字节数。 |
| `checkIdExist(id: number)` | `boolean` | 判断指定 `id` 当前是否存在于索引中。 |
| `getMinMaxId()` | `MinMaxId` | 返回 `{ minId, maxId }`；空索引或不支持时返回 `{ minId: -1, maxId: -1 }`。 |

### 模块级日志函数

| 函数签名 | 返回值 | 说明 |
| --- | --- | --- |
| `setLoggerOff()` | `void` | 关闭原生 VSAG 日志输出（`Logger::Level::kOFF`）。 |
| `setLoggerInfo()` | `void` | 将原生 VSAG 日志级别设为 `INFO`。 |
| `setLoggerDebug()` | `void` | 将原生 VSAG 日志级别设为 `DEBUG`。 |

### 输入数组、ID 精度与错误处理契约

- **JSON 字符串参数：** 与 `pyvsag` 不同，`new Index`、`knnSearch` 和 `rangeSearch` 要求 `parameters` 必须是序列化后的 JSON `string`（`JSON.stringify(...)`）；直接传入 JavaScript 普通对象会抛出 `TypeError`。
- **严格的 TypedArray 类型与视图偏移：** `calcDistancesById`（及 `calDistanceById`）严格要求 `query` 为 `Float32Array`、`ids` 为 `BigInt64Array`（传入 `Float64Array`、`Int32Array`、`BigUint64Array` 或普通数组均抛出 `TypeError`），并正确支持带非零字节偏移的 `.subarray(...)` 切片视图。
- **64 位 ID 与 JavaScript `number` 安全整数范围：** `build`、`add`、`remove`、`knnSearch`、`rangeSearch` 与 `calcDistancesById` 通过 `BigInt64Array` 完整传递有符号 64 位整数 ID；但 `checkIdExist(id: number)` 与 `getMinMaxId()` 使用 JavaScript IEEE-754 `number`，仅在 `±Number.MAX_SAFE_INTEGER`（`±(2^53 - 1)`）范围内保证整数精确无损。
- **异常与边界行为：**
  - `new Index(...)` 遇到未知索引名或非法参数时抛出 `Error`，消息为 `"error type: UNSUPPORTED_INDEX"`、`"error type: INVALID_ARGUMENT"` 或 `"error type: unexpectedError"`。
  - `build`、`add`、`knnSearch`、`save`、`load` 与 `calcDistancesById` 在底层 C++ 操作失败（如空查询向量或查询维度不匹配）时抛出 `Error`。
  - `calcDistancesById` 遇到缺失或已删除的候选 ID 不会抛错，对应距离槽位写入 `NaN`（请用 `Number.isNaN` 判断）。
  - `rangeSearch` 在无命中结果以及底层 C++ `RangeSearch` 返回错误时，当前均返回空的 `{ ids: BigInt64Array(0), distances: Float32Array(0) }`。

## 与 C++ 及 Python 绑定的能力差异

Node.js 绑定聚焦于稠密 `float32` 检索链路，接口覆盖范围小于 [C++ API](./) 与 [Python（`pyvsag`）](../guide/pyvsag.md)：

| 能力维度 | C++ API | Python（`pyvsag`） | Node.js / TypeScript（`vsag`） |
| --- | --- | --- | --- |
| 稠密 `float32` 建库、增删、检索与保存/加载 | 支持 | 支持 | 支持 |
| `float16`、`bfloat16` 与 `int8` 向量输入 | 支持 | 支持 `float16`、`bfloat16`（`uint16` 位模式） | 未暴露（仅支持 `Float32Array`） |
| 按位打包的 `binary` 向量输入 | 支持 | 支持 `binary`（`uint8`） | 未暴露（仅支持 `Float32Array`） |
| 稀疏 CSR 向量（`sindi_v2` / `sindi`） | 支持 | 支持 | 未暴露 |
| 多向量数据集（`simq` / `warp`） | 支持 | 未暴露 | 未暴露 |
| ID 过滤、属性过滤、附加信息与迭代器搜索 | 支持 | 未暴露 | 未暴露 |
| 独立 `Train`、原地 `Update*`、`Merge` 与 `Tune` | 支持 | 未暴露 | 未暴露 |
| `build` / `add` 返回失败 ID 列表 | 支持 | 支持（`list[int]`） | 未暴露（返回 `void`，整体失败抛异常） |
| 查询统计信息、`get_stats`、`analyze`、`from_file` | 支持 | 支持 | 未暴露 |

Node.js 服务运行注意事项：

- **事件循环同步调用：** `Index` 的所有方法均在调用所在的 Node.js 主线程同步执行（底层支持的索引在建库或批处理时仍会动用内部 OpenMP 线程池）。在延迟敏感的 HTTP 服务中，建议将大规模 `build`、`load` 或高并发检索放入 Node.js `worker_threads` 工作线程中执行，避免阻塞主事件循环。

## 下一步

- [5 分钟快速上手](../guide/quickstart.md) 与[稠密向量检索](../scenarios/dense_search.md) — 为 `hgraph` 与 `ivf` 选择 Tier 1 推荐 JSON 参数。
- [HGraph](../indexes/hgraph.md) 与[索引总览](../indexes/) — 查阅 `new Index` 与 `knnSearch` 支持的构建及检索 JSON 字段。
- [持久化与序列化](../scenarios/persistence.md) — 在 C++、Python 与 Node.js 进程之间共享二进制索引快照。
- [C++ API 参考](./)、[Python（`pyvsag`）](../guide/pyvsag.md) 与 [C API](../guide/c_api.md) — 获取稀疏检索、属性过滤、多向量检索或自定义宿主存储能力。
