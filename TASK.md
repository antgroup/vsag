# VSAG 参数体系重构目标

> 基线：`0c23dd76`（2026-11-23）
> 状态：目标定义（尚未进入实施）

## 背景

当前参数体系有 129 个文件（quantization 38、algorithm 32、io 24、datacell 23 等），
继承树方向正确（`Parameter` → `InnerIndexParameter`/`IndexSearchParameter` → 各索引子类），
但存在两个结构性问题：

1. 通用参数（语义适用于所有索引）被放在各索引子类里独立定义，类型和默认值不同
2. 没有编译期或自动化检查能保证参数定义的一致性

这些对 AI 编码代理的影响是：加或改一个通用参数时，AI 无法确定要改几处、
改完无法验证是否遗漏。

## 目标状态

### 1. 每一个参数概念只有一个权威定义（Single Source of Truth）

- 参数的定义（名称、类型、JSON key、校验规则）只在一处声明
- 如果不同索引需要不同默认值，子类只覆盖默认值，不重复声明类型和 key
- 没有"同一个参数在索引 A 是 `int64_t`、在索引 B 是 `uint64_t`"这类类型分歧

### 2. 加一个新参数的成本可预测

- **通用参数**：改基类 1 处 → 所有索引自动继承 → 完成
- **索引特有参数**：改对应子类 1 处 → 完成
- 不需要追踪手工映射链（如 `hgraph_param_mapping.cpp` 的 71 段 `else if`），
  不需要发现平行拷贝（如 `pyramid.cpp:2383` 的另一份映射）

### 3. 遗漏会被立即发现

- 参数名拼错 → JSON 解析时拒绝未知 key → 立即报错
- 忘了覆盖某索引的默认值 → 继承基类的通用默认值，行为可预测
- 读写不对称（`FromJson` 读但 `ToJson` 没写回）→ 自动化测试捕获

### 4. 通用参数与索引特有参数的边界是显式的

- 不需要靠名字猜测"这个参数是不是所有索引都用"
- 每个参数要么在通用基类里，要么在特定子类里，
  不存在"在通用内层和特化外层各存一半"的双轨

## 边界：什么不算目标

以下**不是**本次重构的目标，不要混入：

- ❌ 减少 Parameter 子类数量 —— 子类数量本身不是问题，各自独立定义同一参数才是
- ❌ 合并 `InnerIndexParameter` 和 `IndexSearchParameter` —— 构建参数和搜索参数生命周期不同，分开是对的
- ❌ 统一所有索引的默认值 —— `ef_search` 在 HGraph=30、Pyramid=100 是有意设计
- ❌ 消除 129 个参数文件 —— 量化参数（16 个子类）、IO 参数（7 个子类）是合法多态
- ❌ 改变公共 API —— `include/vsag/constants.h` 的 257 个常量是已文档化的公共 API，不动
- ❌ 给 88 个 `InnerIndexInterface` 方法加纯虚 —— 那是接口层问题
- ❌ 以减行数或拆文件为验收标准

## 关键原则

**默认值可覆盖，定义只一处。** 基类声明参数的类型和 JSON key，
子类在构造时可以覆盖默认值，但不重复定义类型和 key。

```cpp
// 基类：定义类型、key、通用默认值
class IndexSearchParameter {
    int64_t ef_search{100};
};

// 子类：只覆盖默认值
class HGraphSearchParameters : public IndexSearchParameter {
    HGraphSearchParameters() { ef_search = 30; }
};
```

**默认值有分歧不是问题；类型不一致和定义重复才是问题。**

## 执行现场

SSH 别名：lht.dev.f83
远端目录：/home/tianlan/workdir/2026-11-24-parameter-refactor/vsag
VSAG 分支：parameter-system-refactor（基于 github/main）
当前进度：环境准备完成，开始分批重构
下次动作：SINDI/SINDIv2 参数中间基类抽取
