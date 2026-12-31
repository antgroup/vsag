<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp, python
-->

# 用 OSS 持久化个人 Agent 记忆

配置阿里云 OSS 后，可以用 `pyvsag.agent.PersonAgent` 直接写入和检索已有向量。需要处理文本时，再提供嵌入函数或 HTTP 嵌入服务。VSAG 自动管理 ID、时间戳、向量、索引和重启恢复，适合小规模个人记忆，无需部署本地数据库或手动保存。

Python 接口、HTTP 服务和原生 C++ 客户端共用 `vsag::PersonAgent`。原生 OSS 客户端直接签名并读写对象，只有文本嵌入和告警会回调 Python。C++ 负责写入确认、日志分段、快照发布、增量恢复和索引维护。批量写入时，连续的 FP32 向量矩阵和对应的各列数据通过一次调用传给 C++。

## 快速开始

直接使用 Python 接口只需安装 `pyvsag`。运行下方 HTTP 服务时，请安装 `pyvsag[agent]`。两者都无需安装阿里云 OSS Python SDK。

macOS 使用系统提供的 libcurl 和 CommonCrypto。Linux 在打开 OSS 时会加载支持 TLS 的 libcurl 7.55 及以上版本（`libcurl.so.4`）和 OpenSSL（`libcrypto.so.3` 或 `libcrypto.so.1.1`）。如果使用精简镜像，请补齐运行库和 CA 证书。[源码构建](../guide/pyvsag.md#从源码构建)还需要相应的开发头文件。运行 `make pyvsag` 后，安装 `wheelhouse/` 中的 wheel。

wheel 的 `libvsag_c` 已包含 C++ 实现。只有单独构建原生 C++ 客户端才需要开启 `ENABLE_PERSON_AGENT`。升级时请一起更新 wheel 和其中的动态库。如果设置了 `PYVSAG_LIBRARY`，请指向配套构建。原有 Python 调用方式不变，沿用相同的集合配置即可读取已有的 OSS 快照和分段日志，无需迁移。使用 `fork` 时，请在子进程中重新创建 `PersonAgent`。

```bash
python -m pip install "pyvsag[agent]"
export OSS_BUCKET=my-private-bucket
export OSS_REGION=cn-hangzhou
export EMBEDDING_URL=http://127.0.0.1:8080/v1/embeddings
export EMBEDDING_MODEL=my-embedding-model
pyvsag agent --port 8000
```

在进程环境中设置 `OSS_ACCESS_KEY_ID` 和 `OSS_ACCESS_KEY_SECRET`。使用 STS 临时凭证时还要设置 `OSS_SESSION_TOKEN`。选择支持 [AppendObject](https://help.aliyun.com/zh/oss/developer-reference/appendobject) 的私有存储空间，给专用前缀授予 `oss:GetObject` 和 `oss:PutObject` 权限。原生客户端根据地域选择访问地址，也可以通过 Python 的 `OSSConfig.endpoint` 或命令行的 `OSS_ENDPOINT` 指定。远程访问使用 HTTPS，明文 HTTP 仅限 `localhost` 和 `127.0.0.1`。清理已合并的旧段和旧快照还需要该前缀的 `oss:DeleteObject` 权限。

Python 和 C++ 默认使用 OSS V4 签名。只有旧端点明确要求 [V1](https://www.alibabacloud.com/help/en/oss/developer-reference/include-signatures-in-the-authorization-header) 时，才需要在创建实例前设置 `OSS_SIGNATURE_VERSION=v1`。实例创建后保持该签名版本，认证失败时不会自动降级。

服务向 `EMBEDDING_URL` 发送 `{"model":"my-embedding-model","input":"文本"}`，从 JSON 响应的 `data[0].embedding` 读取向量。若嵌入服务需要 Bearer 令牌，设置 `EMBEDDING_API_KEY`。写入的原文和检索词会发送给该服务。凭证不会写入记忆数据。

打开另一个终端，先写入一条记忆。用相同配置重启服务后再检索，即可验证恢复效果。

```bash
curl -fsS http://127.0.0.1:8000/memories \
  -H 'Content-Type: application/json' \
  -d '{"id":"drink","text":"我喜欢喝无糖绿茶。","metadata":{"kind":"preference"}}'

curl -fsS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"点什么饮料好？","k":3,"where":{"kind":"preference"}}'
```

命令行服务仅监听 `127.0.0.1`，默认允许本机进程访问。设置 `VSAG_AGENT_TOKEN` 后，每个请求都需要携带 `Authorization: Bearer <token>`。每个进程绑定一组 `VSAG_USER_ID` 和 `VSAG_AGENT_ID`，两项默认值均为 `default`。`OSS_PREFIX` 默认为 `vsag-person-agent`。不同身份组合使用不同的记忆集合，Bucket 访问权限需单独控制。

## 直接写入向量

应用已有向量时，只需配置 OSS。下面的示例写入两条记录，第一条附带原文和元数据，第二条只指定 ID 和向量。即使第一个实例还在后台建索引，第二个实例也能立即检索这两条记录。

```python
import os
from pyvsag.agent import OSSConfig, PersonAgent

oss = OSSConfig(bucket=os.environ["OSS_BUCKET"], region=os.environ["OSS_REGION"])
agent = PersonAgent(oss=oss, agent_id="vectors", model="example-v1")
agent.add([1.0, 0.0], id="tea", text="绿茶", metadata={"kind": "drink"})
agent.add([0.0, 1.0], id="rice")

restored = PersonAgent(oss=oss, agent_id="vectors", model="example-v1")
print(restored.search_vector([0.9, 0.1], k=1)[0]["text"])  # 绿茶
```

HTTP 服务不设置 `EMBEDDING_URL` 即可启用纯向量模式。可以通过 `EMBEDDING_MODEL` 标识产生向量的模型，默认值为 `default`。重启时保持模型名和集合身份一致。要访问上述 Python 示例的集合，在启动服务前设置 `VSAG_AGENT_ID=vectors` 和 `EMBEDDING_MODEL=example-v1`。

```bash
curl -fsS http://127.0.0.1:8000/memories \
  -H 'Content-Type: application/json' \
  -d '{"id":"tea","vector":[1,0],"text":"绿茶","metadata":{"kind":"drink"}}'

curl -fsS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"vector":[0.9,0.1],"k":1,"where":{"kind":"drink"}}'
```

- 每个向量都应是非空的一维数值数组，转换成 FP32 后范数须有限且非零。首次写入确定维度。混用文本和向量时，须保证它们来自同一向量空间。
- 提供向量时，即使附带原文也不会调用嵌入服务。相同 ID 会覆盖原记录，仅向量变化也会生效。省略原文时，Python 返回 `None`，JSON 返回 `null`。结果不返回原始向量。检索请求的 `query` 和 `vector` 二选一。仅提供文本时需配置嵌入服务。
- `add` 确认 OSS 日志写入后就会自动安排后台建索引和持久化，无需先检索。同实例连续新增 ID 时可增量添加，覆盖、删除或其他实例写入后可能需要重建。缓存就绪前的查询可以直接用已提交的向量建索引。只有需要等待缓存完成时才调用 `wait_for_background()`。

### 批量写入向量

向 `add` 传入二维列表或 NumPy 矩阵即可批量写入。也可以显式调用 `add_batch(vectors, ids=..., texts=..., metadatas=...)`。每行向量对应相同位置的 ID、原文和元数据。返回列表保持输入顺序。

```python
rows = agent.add(
    [[1.0, 0.0], [0.0, 1.0]],
    ids=["drink-1", "food-1"],
    texts=["绿茶", "米饭"],
    metadatas=[{"kind": "drink"}, {"kind": "food"}],
)
print([row["id"] for row in rows])  # ["drink-1", "food-1"]
```

```bash
curl -fsS http://127.0.0.1:8000/memories/batch \
  -H 'Content-Type: application/json' \
  -d '{"vectors":[[1,0],[0,1]],"ids":["drink-1","food-1"],"texts":["绿茶","米饭"],"metadatas":[{"kind":"drink"},{"kind":"food"}]}'
```

- 只有 `vectors` 必填。批次不能为空，向量维度须一致。提供的每一列长度都要等于向量行数，同一批内 ID 不得重复。任何一行无效，整批都不会写入。
- 省略 `ids` 会逐行生成 ID。省略 `texts`、`metadatas` 或在列中使用 `None`（JSON 中为 `null`），相应记录的原文和元数据分别重置为空值和 `{}`。需要重试时请使用固定 ID。相同 ID 和内容再次提交不会重复追加，已存在且内容变化的记录会被覆盖。
- 每批只同步一次 OSS 状态，把所有变化行合在一次校验位置的日志追加中。只有确认全部字节写入后才返回成功并安排后台索引任务。回执丢失时会回读原位置核对完整批次。若仍无法确认，请按 ID 检查再重试。分段、快照和索引上传会产生额外请求。
- 每批必须能在内存中完成编码，并符合 OSS 单次追加限制。大批量导入可分多次调用，每次调用独立提交。
- `POST /memories/batch` 默认每批最多 1024 行。可在服务启动前将 `VSAG_BATCH_MAX_ROWS` 设为正整数。任意一列超限时，服务会在调用 Agent 前返回 HTTP 422。请在网关限制请求体大小，以控制单条向量、文本和元数据的体积。行数限制仅适用于 HTTP 接口。

## 使用原生 C++

从 VSAG 源码目录启用 `ENABLE_PERSON_AGENT`，安装 libcurl 7.55 及以上版本的开发文件。Linux 还需要 OpenSSL 开发文件。该选项默认关闭。原生程序直接访问 OSS，运行时无需 Python 或本地 HTTP 服务。

```bash
cmake -S . -B build-agent -DENABLE_PERSON_AGENT=ON -DENABLE_EXAMPLES=ON
cmake --build build-agent --target 409_person_agent --parallel 4
```

按上文配置 OSS 凭证。可运行 `build-agent/examples/cpp/409_person_agent my-private-bucket cn-hangzhou my-prefix`，示例写入两条记录，重新打开集合并按元数据过滤检索。安装带此选项的 VSAG 后，在下游项目用 `find_package(vsag CONFIG REQUIRED)` 和 `target_link_libraries(my_app PRIVATE vsag::agent)` 链接。

```cpp
#include <vsag/person_agent.h>

int main() {
    vsag::OSSConfig oss{"my-private-bucket", "cn-hangzhou", "vsag-person-agent", {}};
    vsag::PersonAgent agent(oss);
    auto rows = agent.AddBatch({{1.0F, 0.0F}, {0.0F, 1.0F}},
                               {"tea", "rice"},
                               {"绿茶", "米饭"},
                               {R"({"kind":"drink"})", R"({"kind":"food"})"});
    auto hits = agent.SearchVector({1.0F, 0.0F}, 1, R"({"kind":"drink"})");
    return hits.empty() || hits.front().memory.id != rows.front().id;
}
```

- `Add(vector, id, text, metadata)` 接收单条向量。批量可用 `AddBatch` 或 `Add(vectors, ids, texts, metadatas)`。元数据列使用 JSON 对象字符串。空列表示整列省略。传入的列需逐行对齐，重试时保持相同 ID 和内容。连续的行优先 FP32 矩阵可以使用 `AddBatch(values, count, dim, ids, texts, metadatas)`，文本列每行可传 `std::nullopt`。元数据中的大整数在快照恢复和精确过滤时会保留原值。
- 通过 `vsag::PersonAgentOptions options` 配置 `user_id`、`agent_id`、`model` 和下文的三个分段参数，作为第二个参数传给构造函数。设置 `options.embed` 为接收 `const std::string&`、返回 `std::vector<float>` 的回调后，即可使用 `Remember` 和 `Search`。回调不要重入同一实例。
- `Get`、`List`、`Delete` 分别用于读取、分页和删除。`Compact()` 主动生成快照，`WaitForBackground()` 等待后台任务并报告错误。析构时会等待任务完成。写入返回成功时，恢复数据已经持久化，无需调用以上方法。发生异常后，先按 ID 核对实际结果再重试。
- C++ 和 Python 使用相同的日志和数据快照格式。跨语言访问时保持存储桶、前缀、用户、Agent、模型和维度一致。原生索引是可重建的缓存，切换运行时后可能需要重建。

## 接入 Python 嵌入函数

自定义同步函数 `embed(text)` 返回一维数值向量，各分量须有限且向量范数非零。下面用两个固定向量演示重启恢复。使用自己的模型时，请替换 `embed` 并指定对应的模型名。

```python
import os
from pyvsag.agent import OSSConfig, PersonAgent

def embed(text):
    return [1.0, 0.0] if "茶" in text else [0.0, 1.0]

oss = OSSConfig(bucket=os.environ["OSS_BUCKET"], region=os.environ["OSS_REGION"])
agent = PersonAgent(embed, oss, user_id="alice", agent_id="demo", model="example-v1")
agent.upsert("无糖绿茶", id="drink", metadata={"kind": "preference"})
restored = PersonAgent(embed, oss, user_id="alice", agent_id="demo", model="example-v1")
print(restored.search("茶", k=1)[0]["text"])
```

| Python | HTTP | 行为 |
| --- | --- | --- |
| `upsert(text, id=None, metadata=None)` | `POST /memories` | 新增或覆盖。返回 `id`、`text`、`metadata` 和 UTC 时间戳 `created_at`、`updated_at`。省略元数据将其重置为 `{}`。 |
| `add(vector, id=None, text=None, metadata=None)` | `POST /memories` | 直接写入向量，可附带原文和元数据。 |
| `add_batch(vectors, ids=None, texts=None, metadatas=None)` | `POST /memories/batch` | 一次追加整批变化，按输入顺序返回所有记录。 |
| `get(id)` | `GET /memories/{id}` | 记录不存在时返回 `None` 或 HTTP 404。 |
| `list(offset=0, limit=100)` | `GET /memories?offset=0&limit=100` | 分页列出有效记忆，最近写入的排在前面。 |
| `search(query, k=5, where=None)` | `POST /search` | 按余弦相似度 `score` 降序返回最多 `k` 条结果。`where` 指定的顶层元数据字段必须全部匹配。 |
| `search_vector(vector, k=5, where=None)` | `POST /search` | 按向量检索，评分和过滤规则同文本检索。 |
| `delete(id)` | `DELETE /memories/{id}` | 逻辑删除成功时返回 `True` 或 HTTP 204，记录不存在时返回 `False` 或 HTTP 404。 |

省略 ID 时服务自动生成。需要重试的写入建议传入固定 ID，长度为 1 至 128 个字符，可用英文字母、数字、连字符和下划线。元数据须为 JSON 对象。只改元数据会复用原向量。要把自定义嵌入函数接入 HTTP 服务，可调用 `pyvsag.agent.create_app(agent, token=...)` 创建应用。

## 日志分段与自动合并

每组用户 ID 和 Agent ID 在 OSS 前缀下拥有独立的存储目录。默认无需额外配置。每次写入后，记录数或字节数任一达到阈值，服务就会封存当前段并切换到新段。每累计 4 个已封存段，服务会将有效记忆合并为一份新数据快照。批量写入按变化行数计数，整批提交后才检查分段阈值，因此单个日志段可能超过阈值。

| Python 构造参数 | 命令行环境变量 | 默认值 |
| --- | --- | --- |
| `segment_events` | `VSAG_LOG_SEGMENT_EVENTS` | 每段 1,024 次写入或删除 |
| `segment_bytes` | `VSAG_LOG_SEGMENT_BYTES` | 4,194,304 字节（4 MiB） |
| `compact_after_segments` | `VSAG_COMPACT_AFTER_SEGMENTS` | 每 4 个已封存段合并一次 |

三个参数都接受正整数。调低阈值可以减少重放量，也会增加快照读写。后台合并默认开启，无需额外配置。

### 写入确认与后台快照

1. 新增、修改和删除先按预期位置追加到 OSS。服务确认追加成功后才返回成功。写入包含恢复所需的原文、元数据和向量，删除会写入删除记录。进程被强制终止时，已确认的变更仍可从 OSS 恢复。
2. 达到分段阈值时，前台创建后继段、封存当前段。需要合并时，锁内只复制有效记录的引用和恢复位置。后台线程负责序列化、上传和回读校验，随后按预期位置向 `manifest` 追加快照指针。此时前台可继续读写后续段。
3. 后台确认指针发布成功后，只清理该快照覆盖的旧段和上一份数据快照。发布结果不确定时先核对清单，无法确认则保留原有恢复数据。合并期间产生的新记录会在重启时按顺序重放。

每个实例用一个后台线程串行处理数据快照和索引缓存。两类任务各自最多保留一个待执行版本，后续请求会更新到最新版本。正常关闭 HTTP 服务会等待已提交的后台任务结束。写入成功后无需手动刷新。

| Python 方法 | 行为 |
| --- | --- |
| `agent.wait_for_background(timeout=30)` | 等待后台空闲，不封存当前段。超时抛出 `TimeoutError`，任务继续执行。发生自动快照或索引保存错误时，等待结束会报告一次 `RuntimeError`。省略超时时间则一直等待。 |
| `agent.compact()` | 提前封存未满的日志段，等待本次合并完成。等待期间其他调用可以继续读写。已无需发布时返回 `False`，手动合并发生发布竞争时抛出 `WriteConflict`。 |

### 升级已有集合

先停止旧版写入进程。新版将原来的 `events` 对象作为首段读取。可直接调用一次 `agent.compact()` 完成迁移，也可以等待首次自动合并。首次合并后，`events` 会变成一个很短的占位标记，防止延迟到达的写入重新创建旧日志。旧版客户端无法读取新分段。

## 增量恢复

1. 首次访问时只读 `manifest` 末尾 65 字节，找到最新已发布的数据快照，无需列举 Bucket 或扫描历史清单。
2. 校验并加载 `snapshots/<hash>`。快照保存有效记录的原文、元数据、时间戳、按写入顺序排列的 ID、FP32 向量、模型、维度以及增量日志起点。已被覆盖的版本和已删除记录不进入新快照。
3. 从该起点沿 `segments/<id>` 的链接顺序重放后续变更。尚未产生首份快照时，从 `events` 开始读取。运行中的实例检查活动段长度，只下载新增字节。如果旧段已经回收，落后的实例会从新快照追赶。
4. 检索时再按需加载独立的 [BruteForce](../indexes/brute_force.md) FP32 索引缓存 `index.vsag`。缓存缺失、过期或损坏时，本次查询使用已恢复的向量重建索引，只需对查询文本做嵌入。索引的序列化和上传在后台进行。服务按日志摘要和索引格式校验缓存，忽略迟到的旧版本。原生索引在内存中完成序列化。

## 故障处理和使用限制

- 同一实例会串行调用嵌入服务。等待回调期间，向量读写、按 ID 查询和日志合并都可继续执行。文本检索使用查询开始时可见的记录。若嵌入服务返回无效向量，服务端会记录不含输入和模型响应的告警，并返回 HTTP 502。
- 每次变更通过一次校验位置的追加写入提交。遇到 `WriteConflict` 或 HTTP 409 时先读取最新值再重试。网络超时后可按 ID 核实结果。即使删除了所有记忆，同一集合仍需保持模型和向量维度不变。
- 阿里云 OSS 的[对象操作具有原子性](https://help.aliyun.com/zh/oss/terms-2)。只读回部分数据时，服务不会确认整批写入成功。若日志末尾是完整记录，请核对已写入的 ID，再用相同的 ID 和内容重试。若恢复时报 `Incomplete journal data`，请暂停写入并核查当前日志段。确认损坏后，使用已验证且包含所有已确认写入的备份恢复该段。服务不会自动截断日志。
- 自动合并失败会发出告警。可调用 `compact()` 重试或等待下一次分段。多个实例同时合并时，先提交清单的实例胜出，其他实例会跟随新的清单。后台积压时，重启需重放更多增量段。
- 清单、最新数据快照和后续增量段是恢复所需的持久化数据。必要对象缺失或损坏会阻止恢复，请勿手动改写、删除或设置自动过期。合并时需为有效记忆、后台仍在引用的旧版本、序列化快照及索引预留内存。
- 新快照发布后才会清理旧对象。清理失败、上传中断、Bucket 版本控制或旧索引缓存都可能保留历史数据。逻辑删除不保证立即物理擦除。
