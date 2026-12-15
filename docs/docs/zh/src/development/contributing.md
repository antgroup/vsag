# 贡献到 VSAG

首先，感谢你愿意花时间为 VSAG 做贡献！正是像你一样的贡献者帮助 VSAG 项目变得更好。🎉

> 如果你是第一次参与开源项目，我们非常推荐你跟着 [这个项目](https://github.com/firstcontributions/first-contributions/blob/main/docs/translations/README.zh-cn.md) 了解开源贡献的基本流程。

以下是为 VSAG 做贡献你可能需要知道的，了解这些有助于你更加轻松地为此项目做出贡献。

## 我可以做哪些贡献

1. 【报告错误】要报告 bug 或者文档问题，请创建 bug issue 并提供问题的详细信息。如果你认为该问题需要被优先关注，请在问题评论中 @ VSAG开发组。

2. 【提议新功能】要提议新功能，请创建 feature request issue。描述预期的功能，并与 VSAG 开发组和社区讨论设计和实现。一旦 VSAG 开发组同意该计划，就可以按照 [贡献流程](#贡献流程) 来实施它。

3. 【开发功能或者修复错误】要开发未实现的功能或者修复错误，请遵循 [贡献流程](#贡献流程) 。如果你需要关于这个问题的更多背景信息，可以在该问题上发表评论并 @VSAG开发组。

创建 Issue 或 PR 时，建议用 [VSAG Bot 命令](https://github.com/antgroup/vsag/blob/main/CONTRIBUTING.md#vsag-bot-slash-commands) 设置能确认的标签。Issue 创建后在评论里发命令；PR 作者可以直接在正文中各写一行 `/kind` 和 `/version`。不确定版本时留给维护者分诊。

如需[忽略一条审查意见](https://github.com/antgroup/vsag/blob/main/CONTRIBUTING.md#ignoring-a-review-finding)，请直接在 Bot 的行内评论下回复 `/ignore <理由>`，不要发在 PR 主讨论区。PR 作者或白名单维护者可以忽略 P1/P2，只有白名单维护者可以忽略 P0。Bot 会自动解决该讨论，并更新同一条汇总评论，链接见 `@vsag-bot Review` 栏的 `Ignored: N (Ref)`。当前提交的审查完整且不再有阻塞项时，Bot 可提交 **APPROVED**，满足 PR CI 对它的审批要求。回复 `/unignore` 或重新打开讨论即可撤回。

对于合入 `main` 分支的 PR，白名单维护者可通过 `/approve` 和 `/approve cancel` 管理[维护者授权与自动 Squash Merge](https://github.com/antgroup/vsag/blob/main/CONTRIBUTING.md#maintainer-approval-and-automatic-squash-merge)。有效的 `/approve` 授权可跨新提交保持；白名单维护者本人提交的非 Draft PR 默认具备隐式授权，在双 Bot 审查（`@vsag-bot` 和 `@vsag-lgtm`）、必需分支检查（`DCO`、`Mergify Merge Protections`、`PR CI Gate`）和 `@vsag-bot` Risk Check 通过后，由 `@vsag-bot` 直接自动 Squash Merge。如暂不希望自动合入，请保持 PR 为 **Draft** 状态或添加 `kind/hold` 标签。存在未撤回 `/ignore` 意见的 PR 不会自动合入，将暂停等待维护者人工确认后合并。

### 交互式 PR 流转示意图

点击下方场景，可查看合入 `main` 的 PR 在双 Bot 审查、行内 `/ignore`、维护者 `/approve`、`PR CI Gate`、Risk Check 与自动 Squash Merge 之间的完整流转：

<style>
.vsag-wf {
  --wf-bg: var(--bg, #ffffff);
  --wf-card: var(--sidebar-bg, #f6f8fa);
  --wf-fg: var(--fg, #1f2328);
  --wf-muted: #57606a;
  --wf-border: var(--table-border-color, #d0d7de);
  --wf-primary: var(--links, #2563eb);
  --wf-ok: #1a7f37;
  --wf-warn: #bf8700;
  margin: 1rem 0 1.5rem;
  padding: 0.75rem 0.9rem;
  border: 1px solid var(--wf-border);
  border-radius: 10px;
  background: var(--wf-bg);
  color: var(--wf-fg);
}
html.coal .vsag-wf, html.navy .vsag-wf, html.ayu .vsag-wf {
  --wf-muted: #9aa5b1;
  --wf-ok: #3fb950;
  --wf-warn: #d29922;
}
.vsag-wf-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding-bottom: 0.6rem;
  border-bottom: 1px solid var(--wf-border);
  font-size: 13px;
}
.vsag-wf-group {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
}
.vsag-wf-btn {
  padding: 0.3rem 0.6rem;
  border: 1px solid var(--wf-border);
  border-radius: 6px;
  background: var(--wf-card);
  color: var(--wf-fg);
  font: inherit;
  font-size: 12px;
  line-height: 1.3;
  cursor: pointer;
}
.vsag-wf-btn[aria-pressed="true"] {
  background: var(--wf-primary);
  border-color: var(--wf-primary);
  color: #ffffff;
}
.vsag-wf-canvas {
  width: 100%;
  overflow-x: auto;
  padding: 0.5rem 0;
}
.vsag-wf-svg {
  width: 100%;
  min-width: 680px;
  height: auto;
  display: block;
  user-select: none;
}
.vsag-wf-foot {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding-top: 0.6rem;
  border-top: 1px solid var(--wf-border);
  font-size: 13px;
  line-height: 1.5;
}
.vsag-wf-pill {
  display: inline-block;
  padding: 0.1rem 0.45rem;
  margin-right: 0.35rem;
  border: 1px solid var(--wf-border);
  border-radius: 5px;
  background: var(--wf-card);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
}
.vsag-wf-dots {
  display: flex;
  align-items: center;
  gap: 0.35rem;
}
.vsag-wf-dot {
  width: 10px;
  height: 10px;
  padding: 0;
  border-radius: 50%;
  border: 1px solid var(--wf-border);
  background: var(--wf-card);
  cursor: pointer;
}
.vsag-wf-dot[aria-current="step"] {
  background: var(--wf-primary);
  border-color: var(--wf-primary);
}
@keyframes vsagWfDash {
  to { stroke-dashoffset: -24; }
}
@keyframes vsagWfPulse {
  0%, 100% { opacity: 0.95; }
  50% { opacity: 0.4; }
}
.vsag-wf-edge-active {
  stroke-dasharray: 6 6;
  animation: vsagWfDash 0.8s linear infinite;
}
.vsag-wf-node-run {
  animation: vsagWfPulse 1.2s ease-in-out infinite;
}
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

## 我该如何贡献

### 贡献代码

如果你有任何改进 VSAG 项目的地方，请创建你的 pull request！记得在你的 pull request 中引用相关 issue，如果有的话。

### 贡献流程

>  我们使用 [GitHub Flow](https://docs.github.com/en/get-started/using-github/github-flow) 来协作开发 VSAG 项目。了解 GitHub Flow 可以帮助你更快地参与到 VSAG 的社区开发中。

1. 在 GitHub 上 fork 一个 VSAG 仓库。
1. 使用 `git clone git@github.com:<yourname>/vsag.git` 命令将你的 fork 仓库下载到本地计算机。
1. 使用 `git checkout -b my-topic-branch` 创建分支。
1. 在本地进行修改，通过本地检查，创建提交并使用 `git push --set-upstream origin my-topic-branch` 推送到 GitHub。
1. 访问 GitHub 网站并创建 pull request。

如果你已有本地仓库，请在开始之前对其进行更新，以最大程度减少产生合并冲突的可能性。

```bash
git remote add upstream git@github.com:antgroup/vsag.git
git checkout main
git pull upstream main
git checkout -b my-topic-branch
```

### 一些准则

在创建 pull request 前，请确保你的修改通过了本地测试，并且符合 VSAG 编码风格。

- 在提交新功能时，pull request 需要包含功能测试，以证明你的代码是正常工作的，还可以避免未来的修改意外地破坏了这个功能。
- 在修复 bug 时，需要添加触发 bug 的测试用例，因为 bug 的存在通常表明测试覆盖不足。
- 在 VSAG 中修改代码时，要保持 API 的兼容性。
- 不要在 VSAG 的公开头文件（`include/` 目录）中引用内部头文件（`src/` 目录）。
- 当你向 VSAG 项目贡献新功能时，维护成本（默认情况下）会转移给 VSAG 开发组。这意味着我们要考虑贡献的好处和维护的成本。

### 签署 DCO（Developer Certificate of Origin）

对于本项目的所有贡献必须同意并附带 [Developer Certificate of Origin（后简称 DCO）](https://developercertificate.org/) 的确认。对 DCO 的确认和同意**必须**包含在每一个 Commit Message 中，并采用 `Signed-off-by: {{Full Name}} <{{email address}}>`（不带 `{}`）的形式。如果贡献者不能或不愿意同意 DCO，其贡献将不会被接收。

贡献者可以通过在 Commit Message 中添加如下 Signed-off-by 行来签署 DCO：

```text
This is my commit message

Signed-off-by: Random J Developer <random@developer.example.org>
```

Git 还有一个 `-s` 命令行选项，可以在提交时自动附加 Signed-off-by 行：

```bash
git commit -s -m "This is my commit message"
```

对于借助 AI Coding Agent（如 OpenCode、Claude Code、Codex 等）完成的贡献，**仅由人类贡献者**
签署 DCO；AI Agent **不得**添加自己的 `Signed-off-by` trailer，因为只有人类才能合法地证明
DCO。每一位人类贡献者仍按常规各自添加自己的 `Signed-off-by:` trailer。除签名外，请按
[Linux 内核 AI Coding Assistants 规范](https://docs.kernel.org/process/coding-assistants.html)
使用 `Assisted-by:` trailer 标注 AI 协助，格式为 `Assisted-by: AgentName:ModelVersion`。
在 trailer 顺序上，请将人类的 `Signed-off-by:` 放在前面，`Assisted-by:` 放在其后，例如：

```text
Signed-off-by: Random J Developer <random@developer.example.org>
Assisted-by: OpenCode:claude-opus-4.7
```

人类提交者需对 AI 生成的修改进行审阅、确保许可证合规，并对该贡献承担全部责任。

### Commit 信息与 PR 标签

- Commit 信息请遵循 [Conventional Commits](https://www.conventionalcommits.org/)，常用前缀包括 `feat:`、`fix:`、`docs:`、`chore:`、`refactor:`、`test:`、`ci:` 等；
- 如果该 commit 无需触发 CI，请将 `[skip ci]` 放在 commit subject 的**开头**，例如 `[skip ci] docs: fix typo in README`；
- 每一个 PR 都**必须**至少包含以下两类 label（由 Mergify 强制校验，否则无法合并）：
  - `kind/*`：变更类型，可选值为 `kind/bug`、`kind/feature`、`kind/improvement`、`kind/documentation`；
  - `version/*`：目标版本，例如 `version/1.0`、`version/0.18`。

### 编码风格

修改 C++ 代码前，请阅读 [C++ 编码指南](coding_style.md)。其中说明了 VSAG 要求的
clang-format 20 和 clang-tidy 20 规则、命名约定、诊断抑制方式以及本地检查命令。

### 本地测试

VSAG 项目使用 Makefile 提供了方便运行所有测试的命令，请执行并确认所有测试通过：

```bash
make test
```
