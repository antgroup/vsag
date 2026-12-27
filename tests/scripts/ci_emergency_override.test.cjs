'use strict';

const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const root = path.resolve(__dirname, '../..');
const workflow = fs.readFileSync(path.join(root, '.github/workflows/pr-ci-emergency.yml'), 'utf8');
const code = workflow
  .split('// BEGIN EMERGENCY OVERRIDE\n')[1]
  .split('            // END EMERGENCY OVERRIDE')[0]
  .split('\n')
  .map(line => line.replace(/^ {12}/, ''))
  .join('\n');

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const runOverrideFn = new AsyncFunction('github', 'context', 'core', 'process', code);

const HEAD_A = 'a'.repeat(40);
const HEAD_B = 'b'.repeat(40);

async function runOverride(options = {}) {
  const outputs = {};
  const failures = [];
  const warnings = [];
  const comments = [];
  const checkRuns = [];
  const summaries = [];

  const context = {
    repo: {owner: 'antgroup', repo: 'vsag'},
    eventName: 'issue_comment',
    actor: 'wxyucs',
    runId: 888,
    serverUrl: 'https://github.com',
    payload: {
      action: 'created',
      repository: {id: 999},
      issue: {number: 42, pull_request: {url: 'https://api.github.com/repos/antgroup/vsag/pulls/42'}},
      comment: {
        id: 777,
        body: `/ci emergency-run ${HEAD_A} bot service outage`,
        created_at: '2026-12-07T02:00:00Z',
        html_url: 'https://github.com/antgroup/vsag/pull/42#issuecomment-777',
        user: {id: 12345, login: 'wxyucs', type: 'User'},
      },
      ...options.payload,
    },
    ...options.context,
  };
  const pr = {
    number: 42,
    state: 'open',
    draft: false,
    head: {sha: HEAD_A},
    base: {ref: 'main', repo: {full_name: 'antgroup/vsag'}},
    ...options.pr,
  };
  const permission = options.permission ?? 'admin';
  const workflowRuns = options.workflowRuns ?? [
    {
      id: 1002,
      event: 'pull_request_review',
      head_sha: HEAD_A,
      pull_requests: [{number: 42}],
      html_url: 'https://github.com/antgroup/vsag/actions/runs/1002',
    },
    {
      id: 1001,
      event: 'pull_request',
      head_sha: HEAD_A,
      pull_requests: [{number: 42}],
      html_url: 'https://github.com/antgroup/vsag/actions/runs/1001',
    },
  ];
  const assocPrs = options.assocPrs ?? [
    {number: 42, head: {sha: HEAD_A}},
  ];

  const github = {
    rest: {
      repos: {
        getCollaboratorPermissionLevel: async () => {
          if (options.fail === 'permission') throw Object.assign(new Error('perm error'), {status: 500});
          return {data: {permission}};
        },
        listPullRequestsAssociatedWithCommit: async () => ({data: assocPrs}),
      },
      pulls: {
        get: async () => ({data: pr}),
      },
      checks: {
        create: async (args) => {
          checkRuns.push(args);
          return {data: {html_url: 'https://github.com/antgroup/vsag/runs/500'}};
        },
      },
      actions: {
        listWorkflowRuns: async () => ({
          data: {
            workflow_runs: workflowRuns,
          },
        }),
      },
      issues: {
        createComment: async (args) => {
          if (options.fail === 'comment') throw Object.assign(new Error('comment forbidden'), {status: 403});
          comments.push(args.body);
          return {data: {id: 900}};
        },
      },
    },
  };

  const core = {
    info() {},
    warning: (m) => { warnings.push(m); },
    setOutput: (k, v) => { outputs[k] = v; },
    setFailed: (m) => { failures.push(m); },
    summary: {
      parts: [],
      addHeading(t) { this.parts.push(t); return this; },
      addRaw(t) { this.parts.push(t); return this; },
      async write() { summaries.push(this.parts.join('\n')); },
    },
  };
  const env = {
    GITHUB_RUN_ATTEMPT: String(options.runAttempt ?? 1),
    GITHUB_TRIGGERING_ACTOR: options.triggeringActor ?? context.payload.comment?.user?.login ?? context.actor,
    ...options.env,
  };

  await runOverrideFn(github, context, core, {env});
  return {outputs, failures, warnings, comments, checkRuns, summaries};
}

test('emergency workflow never checks out PR code and runs only on issue_comment created', () => {
  assert.ok(!workflow.includes('actions/checkout'));
  assert.ok(!workflow.includes('pull_request_target'));
  assert.match(workflow, /issue_comment:\n\s+types: \[created\]/);
  assert.match(workflow, /permissions:\n(?:  [a-z-]+: (?:read|write)\n)*  pull-requests: write\n/);
  assert.match(workflow, /permissions:\n(?:  [a-z-]+: (?:read|write)\n)*  checks: write\n/);
});

test('mentioning /ci emergency-run mid-sentence is ignored silently', async () => {
  const res = await runOverride({
    payload: {
      comment: {
        id: 777,
        body: 'In an outage an admin can comment `/ci emergency-run <sha> <reason>`.',
        user: {id: 1, login: 'contributor', type: 'User'},
      },
    },
  });
  assert.equal(res.failures.length, 0);
  assert.equal(res.comments.length, 0);
  assert.equal(res.checkRuns.length, 0);
});

test('non-administrators and bot accounts cannot record an emergency override', async () => {
  for (const permission of ['write', 'maintain', 'read', 'none']) {
    const res = await runOverride({permission});
    assert.equal(res.failures.length, 1, permission);
    assert.equal(res.checkRuns.length, 0, permission);
    assert.match(res.comments[0], /repository administrator/, permission);
  }
  const botRes = await runOverride({
    payload: {
      comment: {
        id: 777,
        body: `/ci emergency-run ${HEAD_A} reason`,
        user: {id: 2, login: 'some-bot', type: 'Bot'},
      },
    },
  });
  assert.equal(botRes.failures.length, 1);
  assert.equal(botRes.checkRuns.length, 0);
});

test('malformed commands, closed/draft/non-main PRs, and mismatched SHAs are rejected', async () => {
  const badCommands = [
    `/ci emergency-run ${HEAD_A}`,
    `/ci emergency-run ${HEAD_A.slice(0, 12)} short sha`,
    `/ci emergency-run ${'A'.repeat(40)} uppercase sha`,
    `/ci emergency-run ${HEAD_A} line1\nline2`,
    `/ci emergency-run ${HEAD_A} ${'x'.repeat(501)}`,
  ];
  for (const body of badCommands) {
    const res = await runOverride({
      payload: {comment: {id: 777, body, created_at: '2026-12-07T02:00:00Z', user: {id: 12345, login: 'wxyucs', type: 'User'}}},
    });
    assert.equal(res.failures.length, 1, body);
    assert.equal(res.checkRuns.length, 0, body);
  }

  for (const [label, pr] of [
    ['closed', {state: 'closed'}],
    ['draft', {draft: true}],
    ['non-main', {base: {ref: '0.18', repo: {full_name: 'antgroup/vsag'}}}],
    ['stale sha', {head: {sha: HEAD_B}}],
  ]) {
    const res = await runOverride({pr});
    assert.equal(res.failures.length, 1, label);
    assert.equal(res.checkRuns.length, 0, label);
    assert.equal(res.comments.length, 1, label);
  }
});

test('reruns and mismatched triggering actors cannot renew an emergency override', async () => {
  const rerunRes = await runOverride({runAttempt: 2, triggeringActor: 'non-admin-writer'});
  assert.equal(rerunRes.failures.length, 1);
  assert.equal(rerunRes.checkRuns.length, 0);
  assert.match(rerunRes.failures[0], /reruns cannot renew/);

  const mismatchedActor = await runOverride({triggeringActor: 'non-admin-writer'});
  assert.equal(mismatchedActor.failures.length, 1);
  assert.equal(mismatchedActor.checkRuns.length, 0);
  assert.match(mismatchedActor.comments[0], /triggering actor/);
});

test('valid repository administrator command records pinned Check Run and links override-capable pull_request run', async () => {
  const res = await runOverride();
  assert.equal(res.failures.length, 0);
  assert.equal(res.checkRuns.length, 1);
  const cr = res.checkRuns[0];
  assert.equal(cr.name, 'PR CI Emergency Override');
  assert.equal(cr.head_sha, HEAD_A);
  assert.equal(cr.status, 'completed');
  assert.equal(cr.conclusion, 'neutral');
  assert.equal(cr.external_id, `override/pr/999/42/${HEAD_A}/777`);
  const payload = JSON.parse(cr.output.text);
  assert.equal(payload.schemaVersion, 1);
  assert.equal(payload.pullRequest, '42');
  assert.equal(payload.headSha, HEAD_A);
  assert.equal(payload.actor, 'wxyucs');
  assert.equal(payload.reason, 'bot service outage');
  assert.equal(payload.workflowRunId, '888');
  assert.equal(payload.commentId, '777');
  assert.equal(payload.grantedAt, '2026-12-07T02:00:00Z');
  assert.match(res.comments[0], /Re-run all jobs/);
  assert.match(res.comments[0], /actions\/runs\/1001/);
  assert.ok(!res.comments[0].includes('actions/runs/1002'));
  assert.equal(res.outputs.head_sha, HEAD_A);
});

test('emergency confirmation matches rerun link to prNumber and omits ambiguous multi-PR links', async () => {
  // Multi-PR SHA with explicit pull_requests metadata picks PR #42 even when PR #99 is newer.
  const multiExplicit = await runOverride({
    workflowRuns: [
      {id: 2002, event: 'pull_request', head_sha: HEAD_A, pull_requests: [{number: 99}], html_url: 'https://github.com/antgroup/vsag/actions/runs/2002'},
      {id: 2001, event: 'pull_request', head_sha: HEAD_A, pull_requests: [{number: 42}], html_url: 'https://github.com/antgroup/vsag/actions/runs/2001'},
    ],
    assocPrs: [{number: 42, head: {sha: HEAD_A}}, {number: 99, head: {sha: HEAD_A}}],
  });
  assert.match(multiExplicit.comments[0], /actions\/runs\/2001/);
  assert.ok(!multiExplicit.comments[0].includes('actions/runs/2002'));

  // Only another PR's run exists -> omit link completely.
  const otherPrOnly = await runOverride({
    workflowRuns: [
      {id: 2003, event: 'pull_request', head_sha: HEAD_A, pull_requests: [{number: 99}], html_url: 'https://github.com/antgroup/vsag/actions/runs/2003'},
    ],
    assocPrs: [{number: 42, head: {sha: HEAD_A}}],
  });
  assert.ok(!otherPrOnly.comments[0].includes('actions/runs/2003'));
  assert.ok(!otherPrOnly.comments[0].includes('Override-capable PR CI Run'));

  // Fork PR run with empty pull_requests matches when prNumber is the unique PR at HEAD_A.
  const uniqueFork = await runOverride({
    workflowRuns: [
      {id: 2004, event: 'pull_request', head_sha: HEAD_A, pull_requests: [], html_url: 'https://github.com/antgroup/vsag/actions/runs/2004'},
    ],
    assocPrs: [{number: 42, head: {sha: HEAD_A}}],
  });
  assert.match(uniqueFork.comments[0], /actions\/runs\/2004/);

  // Fork PR run with empty pull_requests and multiple PRs sharing HEAD_A refuses to guess.
  const ambiguousFork = await runOverride({
    workflowRuns: [
      {id: 2005, event: 'pull_request', head_sha: HEAD_A, pull_requests: [], html_url: 'https://github.com/antgroup/vsag/actions/runs/2005'},
    ],
    assocPrs: [{number: 42, head: {sha: HEAD_A}}, {number: 99, head: {sha: HEAD_A}}],
  });
  assert.ok(!ambiguousFork.comments[0].includes('actions/runs/2005'));
  assert.ok(!ambiguousFork.comments[0].includes('Override-capable PR CI Run'));
});

test('confirmation comment failure warns without invalidating an already-recorded override Check Run', async () => {
  const res = await runOverride({fail: 'comment'});
  assert.equal(res.failures.length, 0);
  assert.equal(res.checkRuns.length, 1);
  assert.equal(res.comments.length, 0);
  assert.equal(res.warnings.length, 1);
  assert.match(res.warnings[0], /confirmation comment \(HTTP 403\)/);
  assert.equal(res.summaries.length, 1);
  assert.equal(res.outputs.head_sha, HEAD_A);
  assert.equal(res.outputs.actor, 'wxyucs');
  assert.equal(res.outputs.external_id, `override/pr/999/42/${HEAD_A}/777`);
});
