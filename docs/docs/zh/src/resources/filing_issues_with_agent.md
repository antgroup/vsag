<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# 使用 AI Agent 创建 Issue

你可以配合 AI 编码 Agent（Claude Code、OpenCode 或 Codex）运行 VSAG 仓库内置的 `/create-issue` 斜杠命令，起草并提交 GitHub Issue。Agent 会匹配对应的 Issue 模板、补齐必填字段，并在你确认草稿后通过 GitHub CLI（`gh`）完成提交。

本页介绍用户侧的操作步骤。Agent 实际执行的标准工作流定义见 [`.github/agent-prompts/create-issue.md`](https://github.com/antgroup/vsag/blob/main/.github/agent-prompts/create-issue.md)。

## 前置条件

- 一个 GitHub 账号。
- 本地已安装以下任一受支持的 AI 编码 Agent：[Claude Code](https://docs.claude.com/en/docs/claude-code/overview)、[OpenCode](https://opencode.ai/) 或 Codex。
- 本机已安装 `git`。

## 1. 安装并登录 GitHub CLI（`gh`）

按 [GitHub CLI 快速入门](https://docs.github.com/en/github-cli/github-cli/quickstart)安装 `gh`，随后在终端执行登录：

```bash
gh auth login
```

选择 **GitHub.com** 与认证协议（如 HTTPS），并按浏览器提示完成授权。

## 2. 验证 `gh` 登录状态

```bash
gh auth status
```

确认 GitHub.com 处于已登录状态后再继续。

## 3. 克隆 VSAG 仓库

```bash
git clone https://github.com/antgroup/vsag.git
cd vsag
```

`/create-issue` 命令与配套提示词存放在仓库内，因此必须在 `vsag/` 工作目录下启动 Agent 才能加载该命令。

## 4. 在仓库目录中启动 Agent

在 `vsag/` 目录下启动任一 Agent：

```bash
# Claude Code
claude

# OpenCode
opencode

# Codex CLI
codex
```

## 5. 运行 `/create-issue`

在对话中输入 `/create-issue` 并直接描述缺陷或需求：

```text
/create-issue HGraph 在 dim=0 时构建崩溃，希望返回明确的错误。
```

Agent 会按以下步骤执行：

1. 从 [`.github/ISSUE_TEMPLATE/`](https://github.com/antgroup/vsag/tree/main/.github/ISSUE_TEMPLATE) 中选择最匹配的模板。
2. 当必填信息缺失时向你追问补充。
3. 以 `path:line` 形式附上代码或文档位置，起草 Issue 正文。
4. 展示完整草稿供你审阅。
5. 在你确认后调用 `gh issue create` 提交 Issue。

提交前你可以随时让 Agent 修改措辞、补充复现步骤、切换模板或附加日志。

## 注意事项

- 报告缺陷时，请写明索引类型、JSON 参数、数据集规模与维度、错误信息以及运行平台。
- 提交功能需求时，请说明业务场景以及期望的接口或行为。
- Issue **不需要**添加 `Signed-off-by:`；DCO 签名仅适用于 Git 提交。
- 若希望直接在终端通过脚本交互而不用 AI Agent，可使用 [`tools/issue-helper/new-issue.sh`](https://github.com/antgroup/vsag/blob/main/tools/issue-helper/new-issue.sh)。

## 参见

- [开源社区](community.md)
- [贡献到 VSAG](../development/contributing.md)
