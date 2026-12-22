<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# 贡献到 VSAG

感谢参与 VSAG 贡献——本指南介绍如何报告问题、发起 Pull Request，以及通过自动化代码审查与合并门禁。如果你是第一次参与开源贡献，可以先跟随 [First Contributions 中文教程](https://github.com/firstcontributions/first-contributions/blob/main/docs/translations/README.zh-cn.md) 熟悉基本流程。

## 我可以做哪些贡献

1. **报告错误。** 创建 bug Issue 并附上复现细节；如问题紧急，可在评论中 @ VSAG 开发组。
2. **提议新功能。** 创建 feature request Issue 说明预期行为，先与 VSAG 开发组和社区达成设计共识，再按[贡献流程](#贡献流程)实现。
3. **开发功能或修复错误。** 认领一个开放 Issue 并按[贡献流程](#贡献流程)开发；有疑问直接在 Issue 下评论并 @ VSAG 开发组。

## 审查与合并命令

`@vsag-bot` 支持斜杠命令，完整列表见 [VSAG Bot 命令](https://github.com/antgroup/vsag/blob/main/CONTRIBUTING.md#vsag-bot-slash-commands)。

- **标签：** 对已确认的标签，可在 Issue 评论中或在 PR 描述里单独成行写 `/kind` 与 `/version`；不确定的目标版本留给维护者分诊。
- **忽略审查意见：** 直接在 Bot 的行内评论下回复 `/ignore <理由>`。PR 作者或白名单维护者可忽略 P1/P2，仅白名单维护者可忽略 P0。Bot 会自动解决该讨论，并在 `@vsag-bot Review` 栏汇总为 `Ignored: N (Ref)`；回复 `/unignore` 或重新打开讨论可撤回。详见[忽略审查意见](https://github.com/antgroup/vsag/blob/main/CONTRIBUTING.md#ignoring-a-review-finding)。
- **维护者授权：** 对目标分支为 `main` 的 PR，白名单维护者可使用 `/approve` 与 `/approve cancel`。有效授权跨新提交保持；白名单维护者本人提交的非 Draft PR 默认具备隐式授权。详见[维护者授权与自动 Squash Merge](https://github.com/antgroup/vsag/blob/main/CONTRIBUTING.md#maintainer-approval-and-automatic-squash-merge)。

已获授权的 PR 在当前提交同时满足以下条件后，由 `@vsag-bot` 自动 Squash Merge：

- 双 Bot（`@vsag-bot` 与 `@vsag-lgtm`）均已通过审查；
- 必需分支检查（`DCO`、`Mergify Merge Protections`、`PR CI Gate`）通过；
- `@vsag-bot` Risk Check 阶段通过。

保持 PR 为 **Draft** 或添加 `kind/hold` 标签可阻止自动合并。存在未撤回 `/ignore` 的 PR 会暂停并等待人工合并。推送新提交会重置审查、CI 和 Risk Check，但保留有效的 `/approve`。

### 交互式 PR 流转示意图

切换下方场景，查看合入 `main` 的 PR 在双 Bot 审查、行内 `/ignore`、维护者 `/approve`、`PR CI Gate`、Risk Check 与自动 Squash Merge 之间的流转：

<style>
.vsag-wf { --wf-bg: var(--bg, #ffffff); --wf-card: #f6f8fa; --wf-fg: var(--fg, #1f2328); --wf-muted: #57606a; --wf-border: #cbd5e1; --wf-primary: #1d4ed8; --wf-ok: #1a7f37; --wf-warn: #bf8700; margin: 1rem 0 1.5rem; padding: 0.75rem 0.9rem; border: 1px solid var(--wf-border); border-radius: 10px; background: var(--wf-bg); color: var(--wf-fg); }
html.rust .vsag-wf { --wf-card: #ecebe4; --wf-muted: #4b5563; --wf-border: #b8b2a6; --wf-primary: #1d4ed8; }
html.coal .vsag-wf, html.navy .vsag-wf, html.ayu .vsag-wf { --wf-card: #1e2430; --wf-muted: #9aa5b1; --wf-border: #3b4454; --wf-primary: #2563eb; --wf-ok: #3fb950; --wf-warn: #d29922; }
.vsag-wf-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.5rem; padding-bottom: 0.6rem; border-bottom: 1px solid var(--wf-border); font-size: 13px; }
.vsag-wf-group { display: flex; flex-wrap: wrap; gap: 0.35rem; }
.vsag-wf-btn { padding: 0.3rem 0.6rem; border: 1px solid var(--wf-border); border-radius: 6px; background: var(--wf-card); color: var(--wf-fg); font: inherit; font-size: 12px; line-height: 1.3; cursor: pointer; }
.vsag-wf-btn[aria-pressed="true"] { background: var(--wf-primary); border-color: var(--wf-primary); color: #ffffff; }
.vsag-wf-canvas { width: 100%; overflow-x: auto; padding: 0.5rem 0; }
.vsag-wf-svg { width: 100%; min-width: 680px; height: auto; display: block; user-select: none; }
.vsag-wf-foot { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.5rem; padding-top: 0.6rem; border-top: 1px solid var(--wf-border); font-size: 13px; line-height: 1.5; }
.vsag-wf-pill { display: inline-block; padding: 0.1rem 0.45rem; margin-right: 0.35rem; border: 1px solid var(--wf-border); border-radius: 5px; background: var(--wf-card); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
.vsag-wf-dots { display: flex; align-items: center; gap: 0.35rem; }
.vsag-wf-dot { width: 10px; height: 10px; padding: 0; border-radius: 50%; border: 1px solid var(--wf-border); background: var(--wf-card); cursor: pointer; }
.vsag-wf-dot[aria-current="step"] { background: var(--wf-primary); border-color: var(--wf-primary); }
@keyframes vsagWfDash {
  to { stroke-dashoffset: -24; }
}
@keyframes vsagWfPulse {
  0%, 100% { opacity: 0.95; }
  50% { opacity: 0.4; }
}
.vsag-wf-edge-active { stroke-dasharray: 6 6; animation: vsagWfDash 0.8s linear infinite; }
.vsag-wf-node-run { animation: vsagWfPulse 1.2s ease-in-out infinite; }
@media (prefers-reduced-motion: reduce) {
  .vsag-wf-edge-active, .vsag-wf-node-run { animation: none; }
}
</style>

<div class="vsag-wf" id="vsag-pr-workflow-zh">
  <div class="vsag-wf-bar">
    <div class="vsag-wf-group" role="group" aria-label="PR 流转场景">
      <button type="button" class="vsag-wf-btn" data-scenario="happy" aria-pressed="true">正常自动合入</button>
      <button type="button" class="vsag-wf-btn" data-scenario="ignore" aria-pressed="false">行内 /ignore 暂停</button>
      <button type="button" class="vsag-wf-btn" data-scenario="hold" aria-pressed="false">kind/hold 暂缓</button>
      <button type="button" class="vsag-wf-btn" data-scenario="push" aria-pressed="false">新 Push 重置与保持</button>
    </div>
    <div class="vsag-wf-group">
      <button type="button" class="vsag-wf-btn" data-role="toggle">暂停</button>
      <button type="button" class="vsag-wf-btn" data-role="next">下一步</button>
    </div>
  </div>
  <div class="vsag-wf-canvas">
    <svg class="vsag-wf-svg" viewBox="0 0 840 278" role="img" aria-label="VSAG PR 进度与自动合入流程图">
      <defs>
        <marker id="wf-zh-arr-idle" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="var(--wf-muted)" /></marker>
        <marker id="wf-zh-arr-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="var(--wf-ok)" /></marker>
        <marker id="wf-zh-arr-run" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="var(--wf-primary)" /></marker>
        <marker id="wf-zh-arr-warn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="var(--wf-warn)" /></marker>
      </defs>
      <text x="96" y="16" text-anchor="middle" font-size="12" fill="var(--wf-muted)">Stage 1 · 双 Bot 审查</text>
      <text x="294" y="16" text-anchor="middle" font-size="12" fill="var(--wf-muted)">Stage 1/3b · PR CI 门控</text>
      <text x="498" y="16" text-anchor="middle" font-size="12" fill="var(--wf-muted)">Stage 4 · Risk Check</text>
      <text x="728" y="16" text-anchor="middle" font-size="12" fill="var(--wf-muted)">Stage 5 · 自动合入 / 兜底</text>
      <g fill="none" stroke-width="2.2">
        <path data-edge="bot1-ci" d="M 182 62 C 204 62, 200 98, 220 98" stroke="var(--wf-border)" marker-end="url(#wf-zh-arr-idle)" />
        <path data-edge="bot2-ci" d="M 182 134 C 204 134, 200 98, 220 98" stroke="var(--wf-border)" marker-end="url(#wf-zh-arr-idle)" />
        <path data-edge="ci-risk" d="M 368 98 C 394 98, 400 126, 420 126" stroke="var(--wf-border)" marker-end="url(#wf-zh-arr-idle)" />
        <path data-edge="auth-risk" d="M 368 218 C 402 218, 396 148, 420 148" stroke="var(--wf-border)" marker-end="url(#wf-zh-arr-idle)" />
        <path data-edge="risk-merge" d="M 576 124 C 604 124, 606 82, 626 82" stroke="var(--wf-border)" marker-end="url(#wf-zh-arr-idle)" />
        <path data-edge="risk-human" d="M 576 152 C 604 152, 606 196, 626 196" stroke="var(--wf-border)" marker-end="url(#wf-zh-arr-idle)" />
      </g>
      <circle data-dot="0" r="4.5" fill="var(--wf-primary)" opacity="0"></circle>
      <circle data-dot="1" r="4.5" fill="var(--wf-primary)" opacity="0"></circle>
      <g data-node="bot1" transform="translate(10, 30)">
        <rect width="172" height="64" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="23" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ @vsag-bot Review</text>
        <text x="12" y="41" font-size="12" fill="var(--wf-muted)" data-field="sub">展示模型 · 当前 SHA</text>
        <text x="12" y="56" font-size="12" fill="var(--wf-muted)" data-field="ex">支持行内 /ignore</text>
      </g>
      <g data-node="bot2" transform="translate(10, 104)">
        <rect width="172" height="60" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="23" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ @vsag-lgtm Review</text>
        <text x="12" y="43" font-size="12" fill="var(--wf-muted)" data-field="sub">展示模型 · 当前 SHA</text>
      </g>
      <g data-node="ci" transform="translate(220, 62)">
        <rect width="148" height="72" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="24" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ PR CI Gate</text>
        <text x="12" y="43" font-size="12" fill="var(--wf-muted)" data-field="sub">等待双 Bot 放行</text>
        <text x="12" y="60" font-size="12" fill="var(--wf-muted)" data-field="ex">PASS / SKIP / TOTAL</text>
      </g>
      <g data-node="auth" transform="translate(10, 184)">
        <rect width="358" height="66" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="23" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ Stage 2 · Maintainer Approval</text>
        <text x="12" y="42" font-size="12" fill="var(--wf-muted)" data-field="sub">/approve 跨 Commit 保持 · 维护者 PR 隐式授权</text>
        <text x="12" y="58" font-size="12" fill="var(--wf-muted)" data-field="ex">可随时 /approve cancel 撤回</text>
      </g>
      <g data-node="risk" transform="translate(420, 96)">
        <rect width="156" height="82" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="24" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ Risk Check</text>
        <text x="12" y="43" font-size="12" fill="var(--wf-muted)" data-field="sub">就绪与风险终审</text>
        <text x="12" y="60" font-size="12" fill="var(--wf-muted)" data-field="ex">审查与 CI 后触发</text>
        <text x="12" y="75" font-size="12" fill="var(--wf-muted)" data-field="tag">Ready-to-Merge 门</text>
      </g>
      <g data-node="merge" transform="translate(626, 42)">
        <rect width="204" height="80" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="24" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ Auto Squash Merge</text>
        <text x="12" y="43" font-size="12" fill="var(--wf-muted)" data-field="sub">@vsag-bot (PR bypass)</text>
        <text x="12" y="60" font-size="12" fill="var(--wf-muted)" data-field="ex">合入前 live 复核 + 回写</text>
      </g>
      <g data-node="human" transform="translate(626, 156)">
        <rect width="204" height="80" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="24" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ 暂停 · 等待人工</text>
        <text x="12" y="43" font-size="12" fill="var(--wf-muted)" data-field="sub">Draft / kind/hold</text>
        <text x="12" y="60" font-size="12" fill="var(--wf-muted)" data-field="ex">有 /ignore 或风险检出</text>
      </g>
    </svg>
  </div>
  <div class="vsag-wf-foot">
    <div><span class="vsag-wf-pill" data-role="badge">Step 1/4</span><span class="vsag-wf-pill" data-role="sha">SHA: a1b2c3d</span><span data-role="desc"></span></div>
    <div class="vsag-wf-dots" data-role="dots"></div>
  </div>
</div>

<script>
(function () {
  var root = document.getElementById('vsag-pr-workflow-zh');
  if (!root) return;
  var SCENARIOS = {
    happy: [
      {
        sha: 'a1b2c3d',
        desc: 'PR 打开：顶部初始化进度表；双 Bot 审查当前 SHA，维护者可提前 /approve（维护者自提非 Draft PR 隐式授权）。',
        nodes: {
          bot1: { s: 'run', t: '⏳ @vsag-bot Review', sub: '审查 a1b2c3d 中...', ex: '进度表记录模型名' },
          bot2: { s: 'run', t: '⏳ @vsag-lgtm Review', sub: '审查 a1b2c3d 中...' },
          ci:   { s: 'idle', t: '☑️ PR CI Gate', sub: '等待双 Bot 放行', ex: 'PASS / SKIP / TOTAL' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '@maintainer 已授权（跨 SHA）', ex: '与 CI 准入解耦' },
          risk: { s: 'idle', t: '☑️ Risk Check', sub: '等待 Review + CI', ex: 'Ready-to-Merge 门', tag: '等待中' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: '@vsag-bot (PR bypass)', ex: '合入前 live 复核' },
          human:{ s: 'idle', t: '☑️ 暂停 · 等待人工', sub: 'Draft / kind/hold', ex: '有 /ignore 或风险检出' }
        },
        edges: { 'bot1-ci': 'idle', 'bot2-ci': 'idle', 'ci-risk': 'idle', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: []
      },
      {
        sha: 'a1b2c3d',
        desc: 'Stage 1 放行：双 Bot 在当前 SHA 均 APPROVED，自动触发 PR CI 并采集真实用例计数。',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 0 findings', ex: '当前 SHA 已核验' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · 当前 SHA' },
          ci:   { s: 'run', t: '⏳ PR CI Gate', sub: 'Team/Community 运行中', ex: '采集真实计数...' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '授权有效', ex: '并行就绪' },
          risk: { s: 'idle', t: '☑️ Risk Check', sub: '等待 CI 绿灯', ex: 'Ready-to-Merge 门', tag: '等待中' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: '等待 Risk Check', ex: '合入前 live 复核' },
          human:{ s: 'idle', t: '☑️ 暂停 · 等待人工', sub: 'Draft / kind/hold', ex: '有 /ignore 或风险检出' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'run', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: ['bot1-ci', 'bot2-ci']
      },
      {
        sha: 'a1b2c3d',
        desc: 'Stage 3b + Stage 4：PR CI 通过并展示 PASS / SKIP / TOTAL；三路齐备，触发 Risk Check。',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 0 findings', ex: '当前 SHA 已核验' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · 当前 SHA' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 4057 / SKIP: 41', ex: 'TOTAL: 4098' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '授权有效', ex: '并行就绪' },
          risk: { s: 'run', t: '⏳ Risk Check', sub: '评估 a1b2c3d 中...', ex: '就绪与风险检查', tag: '运行中' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: '待命', ex: '合入前 live 复核' },
          human:{ s: 'idle', t: '☑️ 暂停 · 等待人工', sub: 'Draft / kind/hold', ex: '有 /ignore 或风险检出' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'run', 'risk-human': 'idle' },
        anim: ['ci-risk', 'auth-risk']
      },
      {
        sha: 'a1b2c3d',
        desc: 'Stage 5 完成：Risk Check 通过且无 hold / active /ignore，@vsag-bot 实时复核后自动 Squash Merge。',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 0 findings', ex: '当前 SHA 已核验' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · 当前 SHA' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 4057 / SKIP: 41', ex: 'TOTAL: 4098' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '授权有效', ex: '已审计' },
          risk: { s: 'ok', t: '✅ Risk Check', sub: '无风险检出', ex: '允许自动合入', tag: '已通过' },
          merge:{ s: 'ok', t: '✅ Auto Squash Merge', sub: '已合入 main', ex: '进度表与审计已回写' },
          human:{ s: 'idle', t: '☑️ 暂停 · 等待人工', sub: '未触发', ex: '自动闭环完成' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'ok', 'risk-human': 'idle' },
        anim: ['risk-merge']
      }
    ],
    ignore: [
      {
        sha: '6db1515',
        desc: '遇到过防审查：@vsag-bot 提出 1 条 P1 行内意见，阻塞 PR CI 准入。',
        nodes: {
          bot1: { s: 'warn', t: '⚠️ @vsag-bot Review', sub: '1 条阻塞 P1 意见', ex: 'CI 准入阻塞' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · 当前 SHA' },
          ci:   { s: 'idle', t: '☑️ PR CI Gate', sub: '等待 @vsag-bot', ex: '未准入' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '授权有效', ex: '已就绪' },
          risk: { s: 'idle', t: '☑️ Risk Check', sub: '等待 Review + CI', ex: '未触发', tag: '等待中' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: '有 /ignore 禁自动合', ex: '安全护栏' },
          human:{ s: 'idle', t: '☑️ 暂停 · 等待人工', sub: 'Draft / kind/hold', ex: '有 /ignore 或风险检出' }
        },
        edges: { 'bot1-ci': 'warn', 'bot2-ci': 'ok', 'ci-risk': 'idle', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: []
      },
      {
        sha: '6db1515',
        desc: '行内回复 /ignore <理由>：Bot 自动解决讨论、更新唯一汇总评论、显示 Ignored: 1 (Ref) 并提交 APPROVED 放行 CI。',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED 放行 CI', ex: 'Ignored: 1 (Ref)' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · 当前 SHA' },
          ci:   { s: 'run', t: '⏳ PR CI Gate', sub: '已准入运行中', ex: '由 /ignore 解锁' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '授权有效', ex: '已就绪' },
          risk: { s: 'idle', t: '☑️ Risk Check', sub: '等待 CI 绿灯', ex: '已关联汇总评论', tag: '等待中' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: '禁用（Ignored > 0）', ex: '需人工确认合入' },
          human:{ s: 'idle', t: '☑️ 暂停 · 等待人工', sub: 'CI 后将暂停', ex: '查看 Ignored (Ref)' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'run', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: ['bot1-ci']
      },
      {
        sha: '6db1515',
        desc: '安全暂停：CI 全部通过，但存在未撤回的 /ignore 意见，Stage 5 暂停自动合入，等待维护者查看 Ref 汇总后手动合并。',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED 放行 CI', ex: 'Ignored: 1 (Ref)' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · 当前 SHA' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 4057 / SKIP: 41', ex: 'TOTAL: 4098' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '授权有效', ex: '已审计' },
          risk: { s: 'warn', t: '⚠️ Risk Check', sub: 'Active Ignored: 1', ex: '不自动合入', tag: '转人工确认' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: '已跳过（Ignored > 0）', ex: '禁止自动执行' },
          human:{ s: 'warn', t: '⚠️ 暂停 · 等待人工', sub: '查看 Ignored (Ref)', ex: '维护者手动合入兜底' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'warn' },
        anim: ['risk-human']
      }
    ],
    hold: [
      {
        sha: '8c4d901',
        desc: '维护者 PR 挂了 kind/hold（或保持 Draft）：即使双 Bot 和 CI 全绿且具备隐式授权，Stage 5 也会暂停合入。',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 0 findings', ex: '当前 SHA 已核验' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · 当前 SHA' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 3630 / SKIP: 34', ex: 'TOTAL: 3664' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '隐式授权（维护者 PR）', ex: '已贴 kind/hold' },
          risk: { s: 'ok', t: '✅ Risk Check', sub: '无风险检出', ex: '受 hold 控制暂停', tag: '已挂起' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: '已暂停（kind/hold）', ex: '等待摘除标签' },
          human:{ s: 'warn', t: '⚠️ 暂停 · 等待人工', sub: '标签: kind/hold', ex: '或 Draft 状态' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'warn' },
        anim: ['risk-human']
      },
      {
        sha: '8c4d901',
        desc: '摘除 kind/hold 标签（或取消 Draft）：@vsag-bot 自动重新评估并直接完成 Squash Merge。',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 0 findings', ex: '当前 SHA 已核验' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · 当前 SHA' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 3630 / SKIP: 34', ex: 'TOTAL: 3664' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '隐式授权（维护者 PR）', ex: 'kind/hold 已摘除' },
          risk: { s: 'ok', t: '✅ Risk Check', sub: '无风险检出', ex: '允许自动合入', tag: '就绪' },
          merge:{ s: 'ok', t: '✅ Auto Squash Merge', sub: '已合入 main', ex: '实时复核通过' },
          human:{ s: 'idle', t: '☑️ 暂停 · 等待人工', sub: 'hold 已解除', ex: '交回自动合入' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'ok', 'risk-human': 'idle' },
        anim: ['risk-merge']
      }
    ],
    push: [
      {
        sha: '959d1b0',
        desc: '旧 SHA 959d1b0 上已完成维护者 /approve 与 CI；作者随后推送新提交 905c802。',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: '旧 SHA 959d1b0', ex: '即将失效' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: '旧 SHA 959d1b0' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: '旧 SHA 959d1b0', ex: '即将失效' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '@maintainer 已授权', ex: '将跨 Commit 保持！' },
          risk: { s: 'ok', t: '✅ Risk Check', sub: '旧 SHA 959d1b0', ex: '即将重置', tag: '已过期' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: 'SHA 不匹配禁合入', ex: '防止过期合入' },
          human:{ s: 'idle', t: '☑️ 暂停 · 等待人工', sub: 'Draft / kind/hold', ex: '有 /ignore 或风险检出' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: []
      },
      {
        sha: '905c802',
        desc: '推送 905c802 后：Review、CI、Risk Check 全部重置绝不复用旧结果，但维护者 /approve 保持有效，无需重复人工介入。',
        nodes: {
          bot1: { s: 'run', t: '⏳ @vsag-bot Review', sub: '重审 905c802 中...', ex: '不复用旧结果' },
          bot2: { s: 'run', t: '⏳ @vsag-lgtm Review', sub: '重审 905c802 中...' },
          ci:   { s: 'idle', t: '☑️ PR CI Gate', sub: '已重置 · 等新 SHA', ex: '等待双 Bot 审批' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '跨 Push 持续有效', ex: '无需重复打扰维护者' },
          risk: { s: 'idle', t: '☑️ Risk Check', sub: '已失效并重置', ex: '等待 905c802', tag: '已重置' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: '待命', ex: '必须匹配 905c802' },
          human:{ s: 'idle', t: '☑️ 暂停 · 等待人工', sub: '可随时撤回授权', ex: '/approve cancel' }
        },
        edges: { 'bot1-ci': 'run', 'bot2-ci': 'run', 'ci-risk': 'idle', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: ['auth-risk']
      },
      {
        sha: '905c802',
        desc: '新提交 905c802 通过双 Bot 审查与 CI 后，直接衔接已保持的维护者授权完成自动 Squash Merge。',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 905c802', ex: '当前 SHA 已核验' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · 905c802' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 3630 / SKIP: 34', ex: 'TOTAL: 3664' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '授权持续有效', ex: '一次授权直达合入' },
          risk: { s: 'ok', t: '✅ Risk Check', sub: '无风险 · 905c802', ex: '新 SHA 验证通过', tag: '已通过' },
          merge:{ s: 'ok', t: '✅ Auto Squash Merge', sub: '已合入 905c802', ex: '零重复人工干预' },
          human:{ s: 'idle', t: '☑️ 暂停 · 等待人工', sub: '未触发', ex: '自动闭环完成' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'ok', 'risk-human': 'idle' },
        anim: ['risk-merge']
      }
    ]
  };
  var COLORS = {
    idle: { s: 'var(--wf-border)', m: 'url(#wf-zh-arr-idle)' },
    run:  { s: 'var(--wf-primary)', m: 'url(#wf-zh-arr-run)' },
    ok:   { s: 'var(--wf-ok)', m: 'url(#wf-zh-arr-ok)' },
    warn: { s: 'var(--wf-warn)', m: 'url(#wf-zh-arr-warn)' }
  };
  var reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var scenario = 'happy';
  var idx = 0;
  var playing = !reducedMotion;
  var timer = null;
  var rafId = null;
  var animStart = performance.now();
  var toggleBtn = root.querySelector('[data-role="toggle"]');
  var nextBtn = root.querySelector('[data-role="next"]');
  var badgeEl = root.querySelector('[data-role="badge"]');
  var shaEl = root.querySelector('[data-role="sha"]');
  var descEl = root.querySelector('[data-role="desc"]');
  var dotsEl = root.querySelector('[data-role="dots"]');
  toggleBtn.textContent = playing ? '暂停' : '播放';

  function hideDots() {
    for (var d = 0; d < 2; d++) {
      var dot = root.querySelector('[data-dot="' + d + '"]');
      if (dot) dot.setAttribute('opacity', '0');
    }
  }

  function render() {
    var steps = SCENARIOS[scenario];
    var st = steps[idx];
    badgeEl.textContent = 'Step ' + (idx + 1) + '/' + steps.length;
    shaEl.textContent = 'SHA: ' + st.sha;
    descEl.textContent = st.desc;
    dotsEl.innerHTML = '';
    for (var i = 0; i < steps.length; i++) {
      (function (k) {
        var b = document.createElement('button');
        b.type = 'button';
        b.className = 'vsag-wf-dot';
        b.title = 'Step ' + (k + 1);
        if (k === idx) b.setAttribute('aria-current', 'step');
        b.addEventListener('click', function () { idx = k; render(); resetTimer(); });
        dotsEl.appendChild(b);
      })(i);
    }
    Object.keys(st.nodes).forEach(function (key) {
      var cfg = st.nodes[key];
      var g = root.querySelector('[data-node="' + key + '"]');
      if (!g) return;
      var rect = g.querySelector('rect');
      var c = COLORS[cfg.s] || COLORS.idle;
      rect.setAttribute('stroke', c.s);
      rect.setAttribute('stroke-width', cfg.s === 'idle' ? '1.6' : '2.4');
      rect.classList.toggle('vsag-wf-node-run', cfg.s === 'run');
      ['t', 'sub', 'ex', 'tag'].forEach(function (f) {
        var el = g.querySelector('[data-field="' + f + '"]');
        if (el && cfg[f] !== undefined) el.textContent = cfg[f];
      });
    });
    Object.keys(st.edges).forEach(function (eid) {
      var state = st.edges[eid];
      var p = root.querySelector('[data-edge="' + eid + '"]');
      if (!p) return;
      var c = COLORS[state] || COLORS.idle;
      p.setAttribute('stroke', c.s);
      p.setAttribute('marker-end', c.m);
      p.classList.toggle('vsag-wf-edge-active', state === 'run' || st.anim.indexOf(eid) !== -1);
    });
    animStart = performance.now();
  }

  function tick(now) {
    if (!playing || reducedMotion) {
      rafId = null;
      hideDots();
      return;
    }
    var st = SCENARIOS[scenario][idx];
    var ratio = ((now - animStart) % 1400) / 1400;
    for (var d = 0; d < 2; d++) {
      var dot = root.querySelector('[data-dot="' + d + '"]');
      var eid = st.anim[d];
      if (!eid) {
        dot.setAttribute('opacity', '0');
        continue;
      }
      var path = root.querySelector('[data-edge="' + eid + '"]');
      if (!path || typeof path.getTotalLength !== 'function') {
        dot.setAttribute('opacity', '0');
        continue;
      }
      var pt = path.getPointAtLength(path.getTotalLength() * ratio);
      var edgeState = st.edges[eid] || 'run';
      dot.setAttribute('cx', pt.x);
      dot.setAttribute('cy', pt.y);
      dot.setAttribute('fill', (COLORS[edgeState] || COLORS.run).s);
      dot.setAttribute('opacity', '1');
    }
    rafId = window.requestAnimationFrame(tick);
  }

  function syncAnimation() {
    if (playing && !reducedMotion && rafId === null) {
      rafId = window.requestAnimationFrame(tick);
    } else if (!playing || reducedMotion) {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
      hideDots();
    }
  }

  function resetTimer() {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
    if (playing) {
      timer = setInterval(function () {
        idx = (idx + 1) % SCENARIOS[scenario].length;
        render();
      }, 3400);
    }
    syncAnimation();
  }

  root.querySelectorAll('[data-scenario]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      scenario = btn.getAttribute('data-scenario');
      idx = 0;
      root.querySelectorAll('[data-scenario]').forEach(function (b) {
        b.setAttribute('aria-pressed', b === btn ? 'true' : 'false');
      });
      render();
      resetTimer();
    });
  });

  toggleBtn.addEventListener('click', function () {
    playing = !playing;
    toggleBtn.textContent = playing ? '暂停' : '播放';
    resetTimer();
  });

  nextBtn.addEventListener('click', function () {
    idx = (idx + 1) % SCENARIOS[scenario].length;
    render();
    resetTimer();
  });

  render();
  resetTimer();
})();
</script>

## 贡献流程

VSAG 采用 [GitHub Flow](https://docs.github.com/en/get-started/using-github/github-flow) 协作开发。

1. 在 GitHub 上 fork VSAG 仓库。
2. 克隆你的 fork：`git clone git@github.com:<yourname>/vsag.git`。
3. 创建工作分支：`git checkout -b my-topic-branch`。
4. 修改代码、通过本地检查、提交并用 `git push --set-upstream origin my-topic-branch` 推送。
5. 在 GitHub 上创建 Pull Request。

如果本地已有克隆，动手前先同步上游 `main` 以减少合并冲突：

```bash
git remote add upstream git@github.com:antgroup/vsag.git
git checkout main
git pull upstream main
git checkout -b my-topic-branch
```

## 贡献准则

- 新功能必须附带验证正确性并防止回归的测试。
- Bug 修复必须补充覆盖触发场景的回归测试。
- 修改 `include/` 下的代码时保持公开 API 兼容。
- 公开头文件（`include/`）不得包含内部头文件（`src/`）。
- 新功能的长期维护成本默认由 VSAG 开发组承担，评审时会权衡收益与维护成本。

## 签署 DCO（Developer Certificate of Origin）

所有提交都必须包含 [Developer Certificate of Origin (DCO)](https://developercertificate.org/) 签名，格式为 `Signed-off-by: Full Name <email address>`；缺少 DCO 签名的提交无法合入。

```text
This is my commit message

Signed-off-by: Random J Developer <random@developer.example.org>
```

使用 `git commit -s` 可自动附加该 trailer：

```bash
git commit -s -m "This is my commit message"
```

只有自然人可以签署 DCO。借助 AI 编程助手贡献时，AI Agent **不得**添加自己的 `Signed-off-by`；由每位人类贡献者添加自己的 `Signed-off-by:`，并按 [Linux 内核 AI Coding Assistants 规范](https://docs.kernel.org/process/coding-assistants.html)紧跟一行 `Assisted-by: AgentName:ModelVersion`：

```text
Signed-off-by: Random J Developer <random@developer.example.org>
Assisted-by: OpenCode:claude-opus-4.7
```

人类提交者需审阅 AI 生成的修改、确保许可证合规，并对该贡献承担全部责任。

## Commit 信息与 PR 标签

- Commit 信息遵循 [Conventional Commits](https://www.conventionalcommits.org/)，常用前缀包括 `feat:`、`fix:`、`docs:`、`chore:`、`refactor:`、`test:`、`ci:`。
- 如需跳过 CI，将 `[skip ci]` 放在提交标题**开头**，例如 `[skip ci] docs: fix typo in README`。
- 每个 PR **必须**包含 `kind/*`（`kind/bug`、`kind/feature`、`kind/improvement` 或 `kind/documentation`）和 `version/*`（如 `version/1.0`）两类标签，由 Mergify 强制校验。通常由 `@vsag-bot` 自动添加，请核对并修正。
- `kind/bug` 和 `kind/feature` 类 PR 必须使用 `Fixes: #N` 等自动关闭关键字关联 Issue。

## 编码风格

修改 C++ 代码前请阅读 [C++ 编码指南](coding_style.md)，了解 clang-format 20 和 clang-tidy 20 规范、命名约定、诊断抑制方式与本地检查命令。

## 本地测试

提交前运行完整测试套件并确认全部通过：

```bash
make test
```

单模块测试与覆盖率流程见[运行测试](testing.md)。
