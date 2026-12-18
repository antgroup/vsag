# 开源社区

VSAG 是一个由蚂蚁集团开源并持续在 GitHub 上维护的项目，欢迎开发者、研究者和使用者加入社区。

## 交流渠道

- **GitHub Issues**：报告缺陷、提交特性请求、讨论设计方案。
  <https://github.com/antgroup/vsag/issues>
- **GitHub Discussions**（若开启）：长期话题、用法问答、最佳实践。
- **Pull Request**：任何代码、文档、示例改动都通过 PR 提交，详见 [贡献到 VSAG](../development/contributing.md)。
- **钉钉 / 微信群**：如社区公告给出入口，可在 README 顶部找到最新链接。

## 项目治理

- 维护者团队负责代码评审、发版与路线图；
- 所有 PR 需经过至少一次代码评审 + 必需的 CI 检查；
- 每个 PR 必须附带 `kind/*` 与 `version/*` 两类标签，由 Mergify 强制检查（见 [贡献者指南](../development/contributing.md)）。

## 贡献方式

不止于写代码，以下都是欢迎的贡献形式：

- **文档**：修正错别字、补充示例、翻译页面；
- **示例**：在 `examples/cpp/` 或 `examples/python/` 新增端到端 demo；
- **Benchmark**：提交新的测试机型 / 数据集结果，丰富 [标准环境性能参考](../tuning/autotune_and_eval.md#标准环境性能参考)；
- **生态集成**：为 VSAG 编写其他语言 / 数据库的绑定或适配层；
- **科普文章**：欢迎投稿到 `docs/blog/`（详见仓库 README）。

## 行为准则

社区遵循 [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/)。
请以建设性、尊重的方式参与讨论。

## 相关项目

参见 [关联项目](related_projects.md)。
