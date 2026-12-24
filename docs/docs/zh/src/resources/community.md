<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# 开源社区

VSAG 是由蚂蚁集团发起并在 GitHub 上持续维护的开源向量索引库，欢迎用户、工程师与研究者反馈问题、参与设计讨论并贡献改进。

## 交流渠道

- **GitHub Issues**：缺陷报告、功能需求与方案讨论，地址为 <https://github.com/antgroup/vsag/issues>（也可参考[使用 AI Agent 创建 Issue](filing_issues_with_agent.md)）。
- **GitHub Discussions**：仓库开启该板块时，用于开放式问答与经验交流。
- **Pull Request**：所有代码、文档与示例改动均通过 PR 合入，流程详见[贡献到 VSAG](../development/contributing.md)。
- **钉钉 / 微信交流群**：最新入群方式以仓库根目录 README 顶部公告为准。

## 项目治理

- 维护者团队负责代码评审、版本发布与 Issue 分流。
- 合入 `main` 分支的每个 PR 需获得维护者授权（`/approve`，白名单维护者本人提交的非 Draft PR 默认隐式授权），并在当前提交同时通过双审查 Bot（`@vsag-bot` 与 `@vsag-lgtm`）、必需分支检查（`DCO`、`Mergify Merge Protections`、`PR CI Gate`）以及 `@vsag-bot` Risk Check 后自动 Squash Merge。
- 合入 `main` 分支的每个 PR 必须同时具备 `kind/*` 与 `version/*` 标签（由 Mergify 强制校验），详见[贡献到 VSAG](../development/contributing.md)。

## 贡献方式

- **文档**：修正参数说明、补充示例或完善 `docs/docs/` 下的中英文内容。
- **示例代码**：在 `examples/cpp/` 或 `examples/python/` 下新增可运行的端到端示例。
- **基准测试**：参考[标准环境性能参考](../tuning/autotune_and_eval.md#标准环境性能参考)，复现或补充不同硬件与数据集上的评测结果。
- **生态集成**：为其他编程语言或数据库编写绑定与适配层。
- **技术博客**：在 `docs/blog/` 下投稿算法解析或生产实践文章。

## 行为准则

社区遵循 [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/)，请保持理性、尊重且聚焦技术的讨论氛围。

## 参见

- [贡献者列表](../misc/contributors.md)
- [关联项目](related_projects.md)
