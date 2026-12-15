# Contributing to VSAG

First of all, thank you for taking the time to contribute to VSAG! Contributors like you are what keep the project alive and growing. 🎉

> If this is your first open-source contribution, we recommend walking through the
> [First Contributions](https://github.com/firstcontributions/first-contributions) tutorial to get
> familiar with the basic workflow.

The sections below cover what you may want to know before contributing.

## Ways to Contribute

1. **Report bugs.** File a bug issue with enough detail to reproduce the problem. If you consider
   the issue urgent, mention the VSAG team in a comment.
2. **Propose features.** File a feature request issue describing the expected behavior. Discuss the
   design with the VSAG team and the community before implementation. Once the plan is agreed,
   follow the [contribution flow](#contribution-flow).
3. **Implement features or fix bugs.** Pick up an open issue and follow the
   [contribution flow](#contribution-flow). Feel free to ask for clarifications by commenting on
   the issue and @-mentioning the VSAG team.

When opening an Issue or PR, use the
[VSAG Bot slash commands](https://github.com/antgroup/vsag/blob/main/CONTRIBUTING.md#vsag-bot-slash-commands)
to set labels you know are correct. Use an Issue comment after filing, or put
`/kind` and `/version` on separate lines in your own PR description. Leave an
unknown release to triage.

To [ignore a review finding](https://github.com/antgroup/vsag/blob/main/CONTRIBUTING.md#ignoring-a-review-finding),
reply directly to the bot's inline comment with `/ignore <reason>`.
The PR author or an allowlisted maintainer may ignore P1/P2; only an
allowlisted maintainer may ignore P0. The bot resolves the thread and
updates one summary linked as `Ignored: N (Ref)` in `@vsag-bot Review`.
After a complete review with no remaining blockers, the bot can submit
**APPROVED** for PR CI. Reply `/unignore` or reopen the thread to withdraw.

For `main`-target PRs, allowlisted maintainers can use `/approve` and
`/approve cancel` for [early merge authorization and automatic squash
merge](https://github.com/antgroup/vsag/blob/main/CONTRIBUTING.md#maintainer-approval-and-automatic-squash-merge).
Valid `/approve` authorization persists across pushes, and non-draft PRs opened
by allowlisted maintainers are implicitly authorized for direct squash merge by
`@vsag-bot` once both designated review bots (`@vsag-bot` and `@vsag-lgtm`),
required branch checks (`DCO`, `Mergify Merge Protections`, and `PR CI Gate`),
and the `@vsag-bot` Risk Check stage pass. Keep a PR in **Draft** or add the
`kind/hold` label to prevent automatic merging. PRs with active `/ignore`
findings pause for manual merge instead of auto-merging.

### Interactive PR Workflow

Switch scenarios below to see how automated reviews, `/ignore`, maintainer
`/approve`, `PR CI Gate`, Risk Check, and automatic squash merge interact on
`main`-target pull requests:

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

<div class="vsag-wf" id="vsag-pr-workflow-en">
  <div class="vsag-wf-bar">
    <div class="vsag-wf-group" role="group" aria-label="PR workflow scenarios">
      <button type="button" class="vsag-wf-btn" data-scenario="happy" aria-pressed="true">Happy Path</button>
      <button type="button" class="vsag-wf-btn" data-scenario="ignore" aria-pressed="false">Inline /ignore Pause</button>
      <button type="button" class="vsag-wf-btn" data-scenario="hold" aria-pressed="false">kind/hold Pause</button>
      <button type="button" class="vsag-wf-btn" data-scenario="push" aria-pressed="false">New Push Reset</button>
    </div>
    <div class="vsag-wf-group">
      <button type="button" class="vsag-wf-btn" data-role="toggle">Pause</button>
      <button type="button" class="vsag-wf-btn" data-role="next">Next</button>
    </div>
  </div>
  <div class="vsag-wf-canvas">
    <svg class="vsag-wf-svg" viewBox="0 0 840 278" role="img" aria-label="VSAG PR progression workflow diagram">
      <defs>
        <marker id="wf-en-arr-idle" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="var(--wf-muted)" /></marker>
        <marker id="wf-en-arr-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="var(--wf-ok)" /></marker>
        <marker id="wf-en-arr-run" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="var(--wf-primary)" /></marker>
        <marker id="wf-en-arr-warn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="var(--wf-warn)" /></marker>
      </defs>
      <text x="96" y="16" text-anchor="middle" font-size="12" fill="var(--wf-muted)">Stage 1 · Dual-Bot Review</text>
      <text x="294" y="16" text-anchor="middle" font-size="12" fill="var(--wf-muted)">Stage 1/3b · PR CI Gate</text>
      <text x="498" y="16" text-anchor="middle" font-size="12" fill="var(--wf-muted)">Stage 4 · Risk Check</text>
      <text x="728" y="16" text-anchor="middle" font-size="12" fill="var(--wf-muted)">Stage 5 · Merge / Human</text>
      <g fill="none" stroke-width="2.2">
        <path data-edge="bot1-ci" d="M 182 62 C 204 62, 200 98, 220 98" stroke="var(--wf-border)" marker-end="url(#wf-en-arr-idle)" />
        <path data-edge="bot2-ci" d="M 182 134 C 204 134, 200 98, 220 98" stroke="var(--wf-border)" marker-end="url(#wf-en-arr-idle)" />
        <path data-edge="ci-risk" d="M 368 98 C 394 98, 400 126, 420 126" stroke="var(--wf-border)" marker-end="url(#wf-en-arr-idle)" />
        <path data-edge="auth-risk" d="M 368 218 C 402 218, 396 148, 420 148" stroke="var(--wf-border)" marker-end="url(#wf-en-arr-idle)" />
        <path data-edge="risk-merge" d="M 576 124 C 604 124, 606 82, 626 82" stroke="var(--wf-border)" marker-end="url(#wf-en-arr-idle)" />
        <path data-edge="risk-human" d="M 576 152 C 604 152, 606 196, 626 196" stroke="var(--wf-border)" marker-end="url(#wf-en-arr-idle)" />
      </g>
      <circle data-dot="0" r="4.5" fill="var(--wf-primary)" opacity="0"></circle>
      <circle data-dot="1" r="4.5" fill="var(--wf-primary)" opacity="0"></circle>
      <g data-node="bot1" transform="translate(10, 30)">
        <rect width="172" height="64" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="23" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ @vsag-bot Review</text>
        <text x="12" y="41" font-size="12" fill="var(--wf-muted)" data-field="sub">Model · current SHA</text>
        <text x="12" y="56" font-size="12" fill="var(--wf-muted)" data-field="ex">Inline /ignore support</text>
      </g>
      <g data-node="bot2" transform="translate(10, 104)">
        <rect width="172" height="60" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="23" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ @vsag-lgtm Review</text>
        <text x="12" y="43" font-size="12" fill="var(--wf-muted)" data-field="sub">Model · current SHA</text>
      </g>
      <g data-node="ci" transform="translate(220, 62)">
        <rect width="148" height="72" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="24" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ PR CI Gate</text>
        <text x="12" y="43" font-size="12" fill="var(--wf-muted)" data-field="sub">Awaiting bot reviews</text>
        <text x="12" y="60" font-size="12" fill="var(--wf-muted)" data-field="ex">PASS / SKIP / TOTAL</text>
      </g>
      <g data-node="auth" transform="translate(10, 184)">
        <rect width="358" height="66" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="23" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ Stage 2 · Maintainer Approval</text>
        <text x="12" y="42" font-size="12" fill="var(--wf-muted)" data-field="sub">/approve persists across commits · implicit on own PRs</text>
        <text x="12" y="58" font-size="12" fill="var(--wf-muted)" data-field="ex">Revocable via /approve cancel</text>
      </g>
      <g data-node="risk" transform="translate(420, 96)">
        <rect width="156" height="82" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="24" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ Risk Check</text>
        <text x="12" y="43" font-size="12" fill="var(--wf-muted)" data-field="sub">Readiness + risk gate</text>
        <text x="12" y="60" font-size="12" fill="var(--wf-muted)" data-field="ex">Runs after review + CI</text>
        <text x="12" y="75" font-size="12" fill="var(--wf-muted)" data-field="tag">Ready-to-Merge gate</text>
      </g>
      <g data-node="merge" transform="translate(626, 42)">
        <rect width="204" height="80" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="24" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ Auto Squash Merge</text>
        <text x="12" y="43" font-size="12" fill="var(--wf-muted)" data-field="sub">@vsag-bot (PR bypass)</text>
        <text x="12" y="60" font-size="12" fill="var(--wf-muted)" data-field="ex">Live recheck + audit update</text>
      </g>
      <g data-node="human" transform="translate(626, 156)">
        <rect width="204" height="80" rx="10" fill="var(--wf-card)" stroke="var(--wf-border)" stroke-width="1.8" />
        <text x="12" y="24" font-size="12" font-weight="600" fill="var(--wf-fg)" data-field="t">☑️ Pause · Human Merge</text>
        <text x="12" y="43" font-size="12" fill="var(--wf-muted)" data-field="sub">Draft or kind/hold</text>
        <text x="12" y="60" font-size="12" fill="var(--wf-muted)" data-field="ex">Active /ignore or risk flag</text>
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
  var root = document.getElementById('vsag-pr-workflow-en');
  if (!root) return;
  var SCENARIOS = {
    happy: [
      {
        sha: 'a1b2c3d',
        desc: 'PR opened: both bots review the head SHA while a maintainer grants /approve early (or implicitly on their own non-draft PR).',
        nodes: {
          bot1: { s: 'run', t: '⏳ @vsag-bot Review', sub: 'Reviewing a1b2c3d...', ex: 'Model recorded on table' },
          bot2: { s: 'run', t: '⏳ @vsag-lgtm Review', sub: 'Reviewing a1b2c3d...' },
          ci:   { s: 'idle', t: '☑️ PR CI Gate', sub: 'Waiting for 2/2 bots', ex: 'PASS / SKIP / TOTAL' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '@maintainer authorized (persists)', ex: 'Independent from CI gate' },
          risk: { s: 'idle', t: '☑️ Risk Check', sub: 'Waiting for review + CI', ex: 'Ready-to-Merge gate', tag: 'Pending' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: '@vsag-bot (PR bypass)', ex: 'Live pre-merge recheck' },
          human:{ s: 'idle', t: '☑️ Pause · Human Merge', sub: 'Draft or kind/hold', ex: 'Active /ignore or risk flag' }
        },
        edges: { 'bot1-ci': 'idle', 'bot2-ci': 'idle', 'ci-risk': 'idle', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: []
      },
      {
        sha: 'a1b2c3d',
        desc: 'Stage 1 admitted: both designated bots approved a1b2c3d, admitting PR CI and collecting real test counts.',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 0 findings', ex: 'Current SHA verified' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · current SHA' },
          ci:   { s: 'run', t: '⏳ PR CI Gate', sub: 'Running Team/Community', ex: 'Collecting real counts...' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: 'Authorization valid', ex: 'Ready in parallel' },
          risk: { s: 'idle', t: '☑️ Risk Check', sub: 'Waiting for CI pass', ex: 'Ready-to-Merge gate', tag: 'Pending' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: 'Waiting for Risk Check', ex: 'Live pre-merge recheck' },
          human:{ s: 'idle', t: '☑️ Pause · Human Merge', sub: 'Draft or kind/hold', ex: 'Active /ignore or risk flag' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'run', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: ['bot1-ci', 'bot2-ci']
      },
      {
        sha: 'a1b2c3d',
        desc: 'Stage 3b + Stage 4: PR CI passed with real PASS / SKIP / TOTAL counts; all prerequisites met, entering Risk Check.',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 0 findings', ex: 'Current SHA verified' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · current SHA' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 4057 / SKIP: 41', ex: 'TOTAL: 4098' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: 'Authorization valid', ex: 'Ready in parallel' },
          risk: { s: 'run', t: '⏳ Risk Check', sub: 'Evaluating a1b2c3d...', ex: 'Checks readiness + risk', tag: 'Running' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: 'Standing by', ex: 'Live pre-merge recheck' },
          human:{ s: 'idle', t: '☑️ Pause · Human Merge', sub: 'Draft or kind/hold', ex: 'Active /ignore or risk flag' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'run', 'risk-human': 'idle' },
        anim: ['ci-risk', 'auth-risk']
      },
      {
        sha: 'a1b2c3d',
        desc: 'Stage 5 complete: Risk Check passed with no holds or active /ignore; @vsag-bot rechecks live state and squash-merges to main.',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 0 findings', ex: 'Current SHA verified' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · current SHA' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 4057 / SKIP: 41', ex: 'TOTAL: 4098' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: 'Authorization valid', ex: 'Audited' },
          risk: { s: 'ok', t: '✅ Risk Check', sub: 'No risk detected', ex: 'Permits auto-merge', tag: 'Passed' },
          merge:{ s: 'ok', t: '✅ Auto Squash Merge', sub: 'Merged to main', ex: 'Table + audit updated' },
          human:{ s: 'idle', t: '☑️ Pause · Human Merge', sub: 'Not triggered', ex: 'Merged automatically' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'ok', 'risk-human': 'idle' },
        anim: ['risk-merge']
      }
    ],
    ignore: [
      {
        sha: '6db1515',
        desc: 'Over-defensive P1 finding: @vsag-bot blocks PR CI admission until the finding is fixed or explicitly ignored inline.',
        nodes: {
          bot1: { s: 'warn', t: '⚠️ @vsag-bot Review', sub: '1 blocking P1 finding', ex: 'CI admission blocked' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · current SHA' },
          ci:   { s: 'idle', t: '☑️ PR CI Gate', sub: 'Waiting for @vsag-bot', ex: 'Not admitted yet' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: 'Authorization valid', ex: 'Ready' },
          risk: { s: 'idle', t: '☑️ Risk Check', sub: 'Waiting for review + CI', ex: 'Not triggered', tag: 'Pending' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: 'Paused if /ignore active', ex: 'Safety guard' },
          human:{ s: 'idle', t: '☑️ Pause · Human Merge', sub: 'Draft or kind/hold', ex: 'Active /ignore or risk flag' }
        },
        edges: { 'bot1-ci': 'warn', 'bot2-ci': 'ok', 'ci-risk': 'idle', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: []
      },
      {
        sha: '6db1515',
        desc: 'Inline /ignore <reason>: bot auto-resolves the thread, updates the single summary comment, displays Ignored: 1 (Ref), and submits APPROVED to unblock CI.',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED for CI', ex: 'Ignored: 1 (Ref)' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · current SHA' },
          ci:   { s: 'run', t: '⏳ PR CI Gate', sub: 'Admitted & running', ex: 'Unblocked by /ignore' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: 'Authorization valid', ex: 'Ready' },
          risk: { s: 'idle', t: '☑️ Risk Check', sub: 'Waiting for CI pass', ex: 'Links ignored summary', tag: 'Pending' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: 'Disabled (Ignored > 0)', ex: 'Requires human merge' },
          human:{ s: 'idle', t: '☑️ Pause · Human Merge', sub: 'Will pause after CI', ex: 'Check Ignored (Ref)' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'run', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: ['bot1-ci']
      },
      {
        sha: '6db1515',
        desc: 'Safety pause: CI passed, but because active /ignore > 0, Stage 5 pauses auto-merge so a maintainer inspects the Ref summary and merges manually.',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED for CI', ex: 'Ignored: 1 (Ref)' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · current SHA' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 4057 / SKIP: 41', ex: 'TOTAL: 4098' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: 'Authorization valid', ex: 'Audited' },
          risk: { s: 'warn', t: '⚠️ Risk Check', sub: 'Active Ignored: 1', ex: 'Auto-merge paused', tag: 'Human check' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: 'Skipped (Ignored > 0)', ex: 'Manual merge required' },
          human:{ s: 'warn', t: '⚠️ Pause · Human Merge', sub: 'Review Ignored (Ref)', ex: 'Maintainer merges manually' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'warn' },
        anim: ['risk-human']
      }
    ],
    hold: [
      {
        sha: '8c4d901',
        desc: 'Maintainer PR with kind/hold (or Draft): even with 2/2 bot reviews and green CI, Stage 5 holds merging.',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 0 findings', ex: 'Current SHA verified' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · current SHA' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 3630 / SKIP: 34', ex: 'TOTAL: 3664' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: 'Implicit (maintainer PR)', ex: 'Labeled kind/hold' },
          risk: { s: 'ok', t: '✅ Risk Check', sub: 'No risk detected', ex: 'Blocked by hold control', tag: 'On hold' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: 'Paused (kind/hold)', ex: 'Waiting for unhold' },
          human:{ s: 'warn', t: '⚠️ Pause · Human Merge', sub: 'Label: kind/hold', ex: 'Or Draft state' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'warn' },
        anim: ['risk-human']
      },
      {
        sha: '8c4d901',
        desc: 'Hold removed (unlabel kind/hold or mark Ready): @vsag-bot re-evaluates immediately and squash-merges automatically.',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 0 findings', ex: 'Current SHA verified' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · current SHA' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 3630 / SKIP: 34', ex: 'TOTAL: 3664' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: 'Implicit (maintainer PR)', ex: 'Hold removed' },
          risk: { s: 'ok', t: '✅ Risk Check', sub: 'No risk detected', ex: 'Permits auto-merge', tag: 'Ready' },
          merge:{ s: 'ok', t: '✅ Auto Squash Merge', sub: 'Merged to main', ex: 'Live recheck passed' },
          human:{ s: 'idle', t: '☑️ Pause · Human Merge', sub: 'Hold cleared', ex: 'Handed back to bot' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'ok', 'risk-human': 'idle' },
        anim: ['risk-merge']
      }
    ],
    push: [
      {
        sha: '959d1b0',
        desc: 'Prior SHA 959d1b0 had maintainer /approve and green checks; the author pushes a follow-up commit 905c802.',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'Old SHA 959d1b0', ex: 'Will reset on push' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'Old SHA 959d1b0' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'Old SHA 959d1b0', ex: 'Will reset on push' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: '@maintainer authorized', ex: 'Persists across pushes!' },
          risk: { s: 'ok', t: '✅ Risk Check', sub: 'Old SHA 959d1b0', ex: 'Will invalidate', tag: 'Stale' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: 'SHA mismatch blocked', ex: 'No stale merges' },
          human:{ s: 'idle', t: '☑️ Pause · Human Merge', sub: 'Draft or kind/hold', ex: 'Active /ignore or risk flag' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: []
      },
      {
        sha: '905c802',
        desc: 'On new commit 905c802: review, CI, and Risk Check reset strictly without reusing stale results, while maintainer /approve stays valid.',
        nodes: {
          bot1: { s: 'run', t: '⏳ @vsag-bot Review', sub: 'Re-reviewing 905c802', ex: 'No stale reuse' },
          bot2: { s: 'run', t: '⏳ @vsag-lgtm Review', sub: 'Re-reviewing 905c802' },
          ci:   { s: 'idle', t: '☑️ PR CI Gate', sub: 'Reset for new SHA', ex: 'Waiting for 2/2 bots' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: 'Still valid across push', ex: 'No repeated ping needed' },
          risk: { s: 'idle', t: '☑️ Risk Check', sub: 'Invalidated & reset', ex: 'Waits for 905c802', tag: 'Reset' },
          merge:{ s: 'idle', t: '☑️ Auto Squash Merge', sub: 'Standing by', ex: 'Must match 905c802' },
          human:{ s: 'idle', t: '☑️ Pause · Human Merge', sub: 'Revocable anytime', ex: '/approve cancel' }
        },
        edges: { 'bot1-ci': 'run', 'bot2-ci': 'run', 'ci-risk': 'idle', 'auth-risk': 'ok', 'risk-merge': 'idle', 'risk-human': 'idle' },
        anim: ['auth-risk']
      },
      {
        sha: '905c802',
        desc: 'Once 905c802 clears both review bots and CI, the persisted maintainer authorization carries it straight through to squash merge.',
        nodes: {
          bot1: { s: 'ok', t: '✅ @vsag-bot Review', sub: 'APPROVED · 905c802', ex: 'Current SHA verified' },
          bot2: { s: 'ok', t: '✅ @vsag-lgtm Review', sub: 'APPROVED · 905c802' },
          ci:   { s: 'ok', t: '✅ PR CI Gate', sub: 'PASS: 3630 / SKIP: 34', ex: 'TOTAL: 3664' },
          auth: { s: 'ok', t: '✅ Stage 2 · Maintainer Approval', sub: 'Still valid across push', ex: 'Single approval suffices' },
          risk: { s: 'ok', t: '✅ Risk Check', sub: 'No risk · 905c802', ex: 'Verified on new SHA', tag: 'Passed' },
          merge:{ s: 'ok', t: '✅ Auto Squash Merge', sub: 'Merged 905c802', ex: 'Zero repeat human toil' },
          human:{ s: 'idle', t: '☑️ Pause · Human Merge', sub: 'Not triggered', ex: 'Merged automatically' }
        },
        edges: { 'bot1-ci': 'ok', 'bot2-ci': 'ok', 'ci-risk': 'ok', 'auth-risk': 'ok', 'risk-merge': 'ok', 'risk-human': 'idle' },
        anim: ['risk-merge']
      }
    ]
  };
  var COLORS = {
    idle: { s: 'var(--wf-border)', m: 'url(#wf-en-arr-idle)' },
    run:  { s: 'var(--wf-primary)', m: 'url(#wf-en-arr-run)' },
    ok:   { s: 'var(--wf-ok)', m: 'url(#wf-en-arr-ok)' },
    warn: { s: 'var(--wf-warn)', m: 'url(#wf-en-arr-warn)' }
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
  toggleBtn.textContent = playing ? 'Pause' : 'Play';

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
    toggleBtn.textContent = playing ? 'Pause' : 'Play';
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

## Contribution Flow

> We use [GitHub Flow](https://docs.github.com/en/get-started/using-github/github-flow) to
> collaborate on VSAG.

1. Fork the VSAG repository on GitHub.
2. Clone your fork locally: `git clone git@github.com:<yourname>/vsag.git`.
3. Create a working branch: `git checkout -b my-topic-branch`.
4. Make changes, run local checks, commit, and push with
   `git push --set-upstream origin my-topic-branch`.
5. Open a pull request on GitHub.

If you already have a local clone, update it before starting so that merge conflicts are less
likely:

```bash
git remote add upstream git@github.com:antgroup/vsag.git
git checkout main
git pull upstream main
git checkout -b my-topic-branch
```

## Guidelines

Before opening a pull request, make sure your changes pass local checks and follow the VSAG
coding style.

- New features must ship with tests that demonstrate correct behavior and guard against
  regressions.
- Bug fixes should add a regression test covering the triggering case; a missing test is usually
  what allowed the bug in the first place.
- Preserve API compatibility when editing code under `include/`.
- Do not include internal headers (from `src/`) in public headers (under `include/`).
- When contributing a new feature, remember that the maintenance cost shifts to the VSAG team by
  default — we evaluate contributions by weighing benefit against long-term maintenance.

## Signing Off (DCO)

All contributions to this project must include a
[Developer Certificate of Origin (DCO)](https://developercertificate.org/) sign-off. The sign-off
**must** be included in every commit message in the form
`Signed-off-by: {{Full Name}} <{{email address}}>` (without the `{}`). Contributions without a DCO
sign-off cannot be accepted.

```text
This is my commit message

Signed-off-by: Random J Developer <random@developer.example.org>
```

Git provides a `-s` flag that appends the trailer automatically:

```bash
git commit -s -m "This is my commit message"
```

For contributions made with the help of an AI coding agent (OpenCode, Claude Code, Codex,
etc.), only human contributors sign off on the DCO; the AI agent **must not** add its
own `Signed-off-by` trailer, because only a human can legally certify the DCO. Each human
contributor still adds their own `Signed-off-by:` trailer as usual. Instead of signing off,
attribute the AI agent with an `Assisted-by:` trailer that follows the
[Linux kernel AI Coding Assistants policy](https://docs.kernel.org/process/coding-assistants.html),
in the form `Assisted-by: AgentName:ModelVersion`. Place the human `Signed-off-by:` line(s) first,
followed by the `Assisted-by:` line, for example:

```text
Signed-off-by: Random J Developer <random@developer.example.org>
Assisted-by: OpenCode:claude-opus-4.7
```

The human submitter is responsible for reviewing AI-generated changes, ensuring license
compliance, and taking full responsibility for the contribution.

## Commit Messages and PR Labels

- Follow [Conventional Commits](https://www.conventionalcommits.org/); common prefixes include
  `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`, `ci:`.
- If a commit must skip CI, put `[skip ci]` at the **beginning** of the subject line, e.g.
  `[skip ci] docs: fix typo in README`.
- Every PR **must** carry two labels (enforced by Mergify, required to merge):
  - `kind/*`: `kind/bug`, `kind/feature`, `kind/improvement`, or `kind/documentation`.
  - `version/*`: the target release, e.g. `version/1.0`, `version/0.18`.

## Coding Style

Read the [C++ Coding Guide](coding_style.md) before changing C++ code. It documents the exact
clang-format 20 and clang-tidy 20 rules, naming conventions, diagnostic suppressions, and local
commands required by VSAG.

## Local Testing

Run the full test suite and make sure it passes:

```bash
make test
```
