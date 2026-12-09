'use strict';

const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const root = path.resolve(__dirname, '../..');
const workflow = fs.readFileSync(path.join(root, '.github/workflows/pr-ci.yml'), 'utf8');
const admitCode = workflow
  .split('// BEGIN ADMISSION POLICY\n')[1]
  .split('            // END ADMISSION POLICY')[0]
  .split('\n')
  .map(line => line.replace(/^ {12}/, ''))
  .join('\n');
const gateRecheckCode = workflow
  .split('// BEGIN GATE APPROVAL RECHECK\n')[1]
  .split('            // END GATE APPROVAL RECHECK')[0]
  .split('\n')
  .map(line => line.replace(/^ {12}/, ''))
  .join('\n');

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const runAdmitFn = new AsyncFunction('github', 'context', 'core', 'Buffer', 'process', admitCode);
const runGateRecheckFn = new AsyncFunction('github', 'context', 'core', 'Buffer', 'process', gateRecheckCode);

const HEAD_A = 'a'.repeat(40);
const HEAD_B = 'b'.repeat(40);
const HEAD_C = 'c'.repeat(40);
const HEAD_D = 'd'.repeat(40);
const BASE_A = '1'.repeat(40);
const BASE_B = '2'.repeat(40);
const BOT_1 = {id: 276218163, login: 'vsag-bot'};
const BOT_2 = {id: 39795306, login: 'vsag-lgtm'};

const DEFAULT_POLICY = {
  enabled: true,
  pilot_prs: null,
  required_reviewers: [BOT_1, BOT_2],
};

function makeOverrideFixture(overrides = {}) {
  const payload = {
    schemaVersion: 1,
    repository: 'antgroup/vsag',
    repositoryId: '999',
    pullRequest: '42',
    headSha: HEAD_A,
    actor: 'wxyucs',
    actorId: '12345',
    reason: 'vsag-bot outage emergency fix',
    commentId: '777',
    workflowRunId: '888',
    grantedAt: '2026-12-07T02:00:00.000Z',
    ...overrides.payload,
  };
  const check = {
    id: 500,
    name: 'PR CI Emergency Override',
    app: {id: 15368},
    head_sha: payload.headSha,
    status: 'completed',
    conclusion: 'neutral',
    external_id: `override/pr/${payload.repositoryId}/${payload.pullRequest}/${payload.headSha}/${payload.commentId}`,
    output: {text: JSON.stringify(payload)},
    ...overrides.check,
  };
  const run = {
    id: Number(payload.workflowRunId),
    event: 'issue_comment',
    head_branch: 'main',
    head_repository: {full_name: 'antgroup/vsag'},
    path: '.github/workflows/pr-ci-emergency.yml',
    status: 'completed',
    conclusion: 'success',
    run_attempt: 1,
    actor: {login: payload.actor},
    ...overrides.run,
  };
  const comment = {
    id: Number(payload.commentId),
    created_at: payload.grantedAt,
    issue_url: `https://api.github.com/repos/antgroup/vsag/issues/${payload.pullRequest}`,
    user: {id: Number(payload.actorId), login: payload.actor},
    body: `/ci emergency-run ${payload.headSha} ${payload.reason}`,
    ...overrides.comment,
  };
  return {payload, check, run, comment};
}

async function runAdmit(options = {}) {
  const outputs = {};
  const infos = [];
  const failures = [];
  const summaries = [];

  const eventPR = {
    number: 42,
    head: {sha: HEAD_A},
    base: {ref: 'main', sha: BASE_A},
    ...options.eventPR,
  };
  const context = {
    repo: {owner: 'antgroup', repo: 'vsag'},
    eventName: 'pull_request_review',
    runId: 1001,
    payload: {
      action: 'submitted',
      repository: {id: 999},
      pull_request: eventPR,
      review: {user: {id: BOT_2.id, login: BOT_2.login}, state: 'approved', submitted_at: '2026-12-07T02:05:00Z'},
      ...options.payload,
    },
    ...options.context,
  };
  const pr = {
    number: 42,
    state: 'open',
    draft: false,
    head: {sha: HEAD_A},
    base: {ref: 'main', sha: BASE_A, repo: {full_name: 'antgroup/vsag'}},
    ...options.pr,
  };
  const reviews = options.reviews ?? [];
  const timelineEvents = options.timelineEvents ?? [];
  const gateChecks = options.gateChecks ?? [];
  const overrideChecks = options.overrideChecks ?? [];
  const workflowRuns = options.workflowRuns ?? [];
  const policyObj = options.policy === undefined ? DEFAULT_POLICY : options.policy;

  const github = {
    paginate: async (fn, params) => {
      if (fn === github.rest.pulls.listReviews) {
        if (options.fail === 'reviews') throw (options.error || Object.assign(new Error('reviews boom'), {status: 502}));
        return reviews;
      }
      if (fn === github.rest.issues.listEventsForTimeline) {
        if (options.fail === 'timeline') throw (options.error || Object.assign(new Error('timeline boom'), {status: 503}));
        return timelineEvents;
      }
      if (fn === github.rest.checks.listForRef) {
        if (options.fail === 'checks') throw (options.error || Object.assign(new Error('checks boom'), {status: 503}));
        if (params.check_name === 'PR CI Emergency Override') return overrideChecks;
        if (params.check_name === 'PR CI Gate') {
          return typeof options.gateChecks === 'function' ? options.gateChecks() : gateChecks;
        }
        return [];
      }
      if (fn === github.rest.pulls.list) {
        return options.branchPrs ?? [];
      }
      if (fn === github.rest.pulls.listCommits) {
        if (options.fail === 'commits') throw (options.error || Object.assign(new Error('commits boom'), {status: 503}));
        return options.prCommits ?? [];
      }
      if (fn === github.rest.actions.listWorkflowRuns) {
        if (options.fail === 'runs') throw (options.error || Object.assign(new Error('runs boom'), {status: 503}));
        return typeof options.workflowRuns === 'function' ? options.workflowRuns(params) : workflowRuns;
      }
      if (fn === github.rest.actions.listJobsForWorkflowRun) {
        if (options.fail === 'runJobs') throw (options.error || Object.assign(new Error('jobs boom'), {status: 503}));
        const jobsMap = typeof options.runJobs === 'function' ? options.runJobs(params.run_id) : (options.runJobs || {});
        return Array.isArray(jobsMap) ? jobsMap : (jobsMap[params.run_id] || []);
      }
      throw new Error('Unexpected paginate target');
    },
    rest: {
      repos: {
        getCommit: async () => {
          if (options.fail === 'main') throw (options.error || Object.assign(new Error('main boom'), {status: 500}));
          return {data: {sha: 'trusted-main-sha'}};
        },
        getContent: async (args) => {
          assert.equal(args.path, '.github/ci-approval.json');
          assert.equal(args.ref, 'trusted-main-sha');
          if (options.fail === 'policy') throw (options.error || Object.assign(new Error('missing policy'), {status: 404}));
          const raw = options.policyRaw ?? JSON.stringify(policyObj);
          return {
            data: {
              type: 'file',
              encoding: 'base64',
              size: Buffer.byteLength(raw, 'utf8'),
              content: Buffer.from(raw, 'utf8').toString('base64'),
              ...options.policyFile,
            },
          };
        },
      },
      pulls: {
        get: async () => {
          if (options.fail === 'pr') throw (options.error || Object.assign(new Error('pr boom'), {status: 500}));
          return {data: pr};
        },
        list: async () => { throw new Error('pulls.list must use github.paginate'); },
        listCommits: async () => ({data: options.prCommits ?? []}),
        listReviews: async () => ({data: reviews}),
      },
      checks: {
        listForRef: async () => ({data: []}),
      },
      actions: {
        listWorkflowRuns: async () => { throw new Error('actions.listWorkflowRuns must use github.paginate'); },
        listJobsForWorkflowRun: async () => ({data: {jobs: []}}),
        getWorkflowRun: async ({run_id}) => {
          if (options.fail === 'overrideRun') throw (options.error || Object.assign(new Error('run boom'), {status: 404}));
          if (options.workflowRunsById && options.workflowRunsById[run_id]) {
            return {data: options.workflowRunsById[run_id]};
          }
          return {data: options.overrideRun || {}};
        },
      },
      issues: {
        getComment: async () => {
          if (options.fail === 'overrideComment') throw (options.error || Object.assign(new Error('comment boom'), {status: 404}));
          return {data: options.overrideComment || {}};
        },
        listEventsForTimeline: async () => ({data: timelineEvents}),
      },
    },
  };

  const summaryBuilder = {
    parts: [],
    addHeading(text) { this.parts.push(text); return this; },
    addRaw(text) { this.parts.push(text); return this; },
    async write() { summaries.push(this.parts.join('\n')); },
  };
  const core = {
    setOutput: (k, v) => { outputs[k] = v; },
    info: (m) => { infos.push(m); },
    setFailed: (m) => { failures.push(m); },
    summary: summaryBuilder,
  };
  const env = {
    GITHUB_RUN_ATTEMPT: String(options.runAttempt ?? 1),
    GITHUB_RUN_ID: String(options.runId ?? 1001),
    ...options.env,
  };

  await runAdmitFn(github, context, core, Buffer, {env});
  return {outputs, infos, failures, summaries};
}

function evalConcurrency(eventName, payload = {}, extras = {}) {
  const groupExpr = workflow.match(/^  group: \$\{\{ (.+) \}\}$/m)[1];
  const cancelExpr = workflow.match(/^  cancel-in-progress: \$\{\{ (.+) \}\}$/m)[1];
  const github = {
    event_name: eventName,
    ref: extras.ref || 'refs/pull/42/merge',
    run_id: extras.run_id || '9001',
    event: payload,
  };
  const format = (tpl, ...args) => tpl.replace(/\{(\d+)\}/g, (_, i) => String(args[Number(i)]));
  const fromJSON = JSON.parse;
  const contains = (a, b) => a.includes(b);
  const fn = (expr) => new Function('github', 'format', 'fromJSON', 'contains', `return (${expr});`)(
    github, format, fromJSON, contains
  );
  return {group: fn(groupExpr), cancelInProgress: Boolean(fn(cancelExpr))};
}

function evalAdmitConcurrency(eventName, payload = {}, extras = {}) {
  const admitBlock = workflow.split('  admit:\n')[1].split('\n  route:\n')[0];
  const groupExpr = admitBlock.match(/^      group: \$\{\{ (.+) \}\}$/m)[1];
  const cancelLine = admitBlock.match(/^      cancel-in-progress: (.+)$/m)[1];
  const queueLine = admitBlock.match(/^      queue: (.+)$/m)[1];
  const github = {
    event_name: eventName,
    ref: extras.ref || 'refs/pull/42/merge',
    run_id: extras.run_id || '9001',
    event: payload,
  };
  const format = (tpl, ...args) => tpl.replace(/\{(\d+)\}/g, (_, i) => String(args[Number(i)]));
  const fromJSON = JSON.parse;
  const contains = (a, b) => a.includes(b);
  const fn = (expr) => new Function('github', 'format', 'fromJSON', 'contains', `return (${expr});`)(
    github, format, fromJSON, contains
  );
  return {group: fn(groupExpr), queue: queueLine.trim(), cancelInProgress: cancelLine.trim() === 'true'};
}

test('repository .github/ci-approval.json matches schema, rollout settings, and pr-ci.yml concurrency IDs', () => {
  const cfg = JSON.parse(fs.readFileSync(path.join(root, '.github/ci-approval.json'), 'utf8'));
  assert.deepEqual(Object.keys(cfg).sort(), ['enabled', 'pilot_prs', 'required_reviewers']);
  assert.equal(typeof cfg.enabled, 'boolean');
  assert.ok(
    cfg.pilot_prs === null ||
      (Array.isArray(cfg.pilot_prs) &&
        cfg.pilot_prs.every(n => Number.isSafeInteger(n) && n > 0)),
    'pilot_prs must be null or an array of positive PR numbers',
  );
  assert.ok(Array.isArray(cfg.required_reviewers) && cfg.required_reviewers.length >= 1);
  const configIds = cfg.required_reviewers.map(r => r.id).sort((a, b) => a - b);
  const admitBlock = workflow.split('  admit:\n')[1].split('\n  route:\n')[0];
  const admitGroupExpr = admitBlock.match(/^      group: \$\{\{ (.+) \}\}$/m)[1];
  const extractIds = (expr) => [...expr.matchAll(/github\.event\.review\.user\.id [=!]= (\d+)/g)]
    .map(m => Number(m[1]))
    .sort((a, b) => a - b);
  const admitIdsMatch = admitCode.match(/const CONCURRENCY_REVIEWER_IDS = new Set\(\[([0-9,\s]+)\]\);/);
  assert.ok(admitIdsMatch, 'CONCURRENCY_REVIEWER_IDS must be defined in admit');
  const admitIds = admitIdsMatch[1].split(',').map(s => Number(s.trim())).sort((a, b) => a - b);
  assert.deepEqual(extractIds(admitGroupExpr), configIds, 'admit.concurrency.group reviewer IDs must match .github/ci-approval.json');
  assert.deepEqual(admitIds, configIds, 'admit CONCURRENCY_REVIEWER_IDS must match .github/ci-approval.json');
});

test('admit job never checks out PR code or uses pull_request_target', () => {
  const admitJob = workflow.split('  admit:\n')[1].split('\n  route:\n')[0];
  assert.ok(!admitJob.includes('actions/checkout'));
  assert.ok(!admitCode.includes('require('));
  assert.ok(!admitCode.includes('eval('));
  assert.ok(!workflow.includes('pull_request_target'));
});

test('policy disabled or non-pilot PR preserves legacy PR CI behavior without cancelling running CI on reviews/draft toggles', async () => {
  const disabledPR = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize', before: HEAD_B},
    policy: {...DEFAULT_POLICY, enabled: false},
  });
  assert.equal(disabledPR.outputs.admitted, 'true');
  assert.equal(disabledPR.outputs.policy_enforced, 'false');
  assert.equal(disabledPR.outputs.cancel_community_shas, JSON.stringify([HEAD_B]));
  assert.equal(disabledPR.outputs.cancel_team_shas, JSON.stringify([HEAD_B]));
  assert.equal(disabledPR.outputs.gate_check, 'PR CI Gate');

  const disabledOpened = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'opened'},
    policy: {...DEFAULT_POLICY, enabled: false},
  });
  assert.equal(disabledOpened.outputs.admitted, 'true');
  assert.equal(disabledOpened.outputs.cancel_community_shas, '[]');
  assert.equal(disabledOpened.outputs.cancel_team_shas, '[]');

  // Reviews and draft transitions stay isolated from pr-ci-<PR> and never cancel active CI under inactive policy.
  for (const [label, opts] of [
    ['bot approval', {}],
    ['ready_for_review', {context: {eventName: 'pull_request'}, payload: {action: 'ready_for_review'}}],
    ['converted_to_draft', {context: {eventName: 'pull_request'}, payload: {action: 'converted_to_draft'}}],
    ['bot dismissal', {payload: {action: 'dismissed', review: {user: BOT_1, state: 'dismissed'}}}],
    ['non-pilot ready_for_review', {
      context: {eventName: 'pull_request'}, payload: {action: 'ready_for_review'},
      policy: {...DEFAULT_POLICY, pilot_prs: [999]},
    }],
  ]) {
    const res = await runAdmit({
      policy: {...DEFAULT_POLICY, enabled: false},
      ...opts,
    });
    assert.equal(res.outputs.admitted, 'false', label);
    assert.equal(res.outputs.cancel_community_shas, '[]', label);
    assert.equal(res.outputs.cancel_team_shas, '[]', label);
    assert.equal(res.outputs.gate_check, 'PR CI Admission', label);
  }

  const nonPilot = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'opened'},
    policy: {...DEFAULT_POLICY, pilot_prs: [999]},
  });
  assert.equal(nonPilot.outputs.admitted, 'true');
  assert.equal(nonPilot.outputs.gate_check, 'PR CI Gate');
});

test('version branches, other branches, and manual dispatches retain existing behavior', async () => {
  const manual = await runAdmit({context: {eventName: 'workflow_dispatch'}, payload: {}});
  assert.equal(manual.outputs.admitted, 'true');
  assert.equal(manual.outputs.core, 'true');
  assert.equal(manual.outputs.gate_check, 'PR CI Gate');

  const vBranch = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize'},
    eventPR: {number: 42, head: {sha: HEAD_A}, base: {ref: '0.18', sha: BASE_A}},
  });
  assert.equal(vBranch.outputs.admitted, 'true');
  assert.equal(vBranch.outputs.core, 'true');
  assert.equal(vBranch.outputs.gate_check, 'PR CI Gate');

  const vBranchReview = await runAdmit({
    eventPR: {number: 42, head: {sha: HEAD_A}, base: {ref: '0.18', sha: BASE_A}},
  });
  assert.equal(vBranchReview.outputs.admitted, 'false');
  assert.equal(vBranchReview.outputs.gate_check, 'PR CI Admission');

  const otherBranch = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'opened'},
    eventPR: {number: 42, head: {sha: HEAD_A}, base: {ref: 'feature/x', sha: BASE_A}},
  });
  assert.equal(otherBranch.outputs.admitted, 'true');
  assert.equal(otherBranch.outputs.core, 'false');
  assert.equal(otherBranch.outputs.gate_check, 'Docs Gate');
});

test('zero, single, arbitrary-user, or duplicate-bot approvals do not admit or pass PR CI Gate', async () => {
  const cases = [
    ['zero approvals', []],
    ['only vsag-bot', [{id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}]],
    ['only vsag-lgtm', [{id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}]],
    ['two human users', [
      {id: 3, user: {id: 100, login: 'alice'}, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 4, user: {id: 101, login: 'bob'}, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ]],
    ['repeated approvals by same bot', [
      {id: 5, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 6, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ]],
    ['spoofed login with wrong numeric ID', [
      {id: 7, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 8, user: {id: 999999, login: BOT_2.login}, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ]],
  ];
  for (const [label, reviews] of cases) {
    const res = await runAdmit({
      context: {eventName: 'pull_request'},
      payload: {action: 'synchronize'},
      reviews,
    });
    assert.equal(res.outputs.admitted, 'false', label);
    assert.equal(res.outputs.gate_check, 'PR CI Admission', label);
    assert.equal(res.outputs.revoke_gate, 'false', label);
    assert.equal(res.failures.length, 0, label);
    assert.match(res.summaries[0], new RegExp(`/ci emergency-run ${HEAD_A}`));
  }
});

test('both designated bots approving current SHA admits exactly once; commented replies do not revoke', async () => {
  const reviews = [
    {id: 10, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
    {id: 11, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    {id: 12, user: BOT_1, state: 'COMMENTED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:02:00Z'},
    {id: 13, user: BOT_2, state: 'PENDING', commit_id: HEAD_A, submitted_at: null},
  ];
  const res = await runAdmit({reviews});
  assert.equal(res.outputs.admitted, 'true');
  assert.equal(res.outputs.core, 'true');
  assert.equal(res.outputs.policy_enforced, 'true');
  assert.equal(res.outputs.head_sha, HEAD_A);
  assert.equal(res.outputs.gate_check, 'PR CI Gate');
  assert.equal(res.outputs.status, 'admitted');
});

test('old-SHA, dismissed, and superseded approvals do not qualify; later approval recovers', async () => {
  const oldSha = await runAdmit({
    reviews: [
      {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_B, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
  });
  assert.equal(oldSha.outputs.admitted, 'false');

  const dismissed = await runAdmit({
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
  });
  assert.equal(dismissed.outputs.admitted, 'false');

  const superseded = await runAdmit({
    reviews: [
      {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_1, state: 'CHANGES_REQUESTED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:02:00Z'},
      {id: 3, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
  });
  assert.equal(superseded.outputs.admitted, 'false');

  const recovered = await runAdmit({
    reviews: [
      {id: 1, user: BOT_1, state: 'CHANGES_REQUESTED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:03:00Z'},
      {id: 3, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
  });
  assert.equal(recovered.outputs.admitted, 'true');
});

test('deduplicates active, succeeded, and stale-failed runs while allowing manual Re-run all jobs and fresh re-approval', async () => {
  const dualReviews = [
    {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
    {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
  ];

  const dupSuccess = await runAdmit({
    reviews: dualReviews,
    gateChecks: [{id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success'}],
  });
  assert.equal(dupSuccess.outputs.admitted, 'false');
  assert.equal(dupSuccess.outputs.status, 'duplicate_run');
  assert.equal(dupSuccess.outputs.gate_check, 'PR CI Admission');

  const dupActive = await runAdmit({
    reviews: dualReviews,
    workflowRuns: [{id: 999, head_sha: HEAD_A, status: 'in_progress'}],
    runJobs: {
      999: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select CI route', status: 'in_progress', conclusion: null},
      ],
    },
  });
  assert.equal(dupActive.outputs.admitted, 'false');
  assert.equal(dupActive.outputs.status, 'duplicate_run');

  // Admission-only runs must NOT block full CI admission.
  const concurrentNoopRun = await runAdmit({
    reviews: dualReviews,
    workflowRuns: [{id: 998, head_sha: HEAD_A, status: 'in_progress'}],
    runJobs: {
      998: [
        {name: 'Check PR CI admission', status: 'in_progress', conclusion: null},
        {name: 'Select CI route', status: 'completed', conclusion: 'skipped'},
      ],
    },
  });
  assert.equal(concurrentNoopRun.outputs.admitted, 'true');
  assert.equal(concurrentNoopRun.outputs.gate_check, 'PR CI Gate');

  // Re-approval arriving while a revocation run's failing PR CI Gate is still in progress must
  // wait for the revocation transition to complete and then admit replacement CI (ignoring the
  // revocation-only failed Gate and pre-revocation passing Gate).
  let revocationPoll = 0;
  const reapprovalDuringRevocation = await runAdmit({
    payload: {
      action: 'submitted',
      review: {user: BOT_1, state: 'approved', submitted_at: '2026-12-07T02:01:00Z'},
    },
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
      {id: 3, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T02:01:00Z'},
    ],
    timelineEvents: [
      {event: 'review_dismissed', created_at: '2026-12-07T02:00:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
    ],
    workflowRuns: () => {
      revocationPoll += 1;
      return [{id: 700, head_sha: HEAD_A, status: revocationPoll === 1 ? 'in_progress' : 'completed'}];
    },
    runJobs: (runId) => {
      if (runId !== 700) return [];
      return revocationPoll === 1
        ? [
            {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
            {name: 'Select checks', status: 'completed', conclusion: 'skipped'},
            {name: 'PR CI Gate', status: 'in_progress', conclusion: null},
          ]
        : [
            {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
            {name: 'Select checks', status: 'completed', conclusion: 'skipped'},
            {name: 'PR CI Gate', status: 'completed', conclusion: 'failure'},
          ];
    },
    gateChecks: () => [
      {
        id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
        completed_at: '2026-12-07T01:30:00Z',
        details_url: 'https://github.com/antgroup/vsag/actions/runs/600/job/20',
      },
      {
        id: 21, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'failure',
        started_at: '2026-12-07T02:01:05Z',
        details_url: 'https://github.com/antgroup/vsag/actions/runs/700/job/21',
      },
    ],
    env: {ADMIT_REVOCATION_WAIT_MS: '0', ADMIT_REVOCATION_MAX_POLLS: '3'},
  });
  assert.equal(reapprovalDuringRevocation.outputs.admitted, 'true');
  assert.equal(reapprovalDuringRevocation.outputs.gate_check, 'PR CI Gate');
  assert.ok(revocationPoll >= 2, 'must wait for revocation run completion');

  // If a revocation transition never completes before the bounded timeout, fail closed instead of duplicate_run.
  const stalledRevocation = await runAdmit({
    reviews: dualReviews,
    workflowRuns: [{id: 701, head_sha: HEAD_A, status: 'in_progress'}],
    runJobs: {
      701: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'completed', conclusion: 'skipped'},
        {name: 'PR CI Gate', status: 'in_progress', conclusion: null},
      ],
    },
    env: {ADMIT_REVOCATION_WAIT_MS: '0', ADMIT_REVOCATION_MAX_POLLS: '1'},
  });
  assert.equal(stalledRevocation.outputs.admitted, 'false');
  assert.equal(stalledRevocation.outputs.status, 'error');
  assert.equal(stalledRevocation.failures.length, 1);

  // Pre-revocation passing Gate (completed before dismissal) must not suppress post-revocation re-approval.
  const reapprovalWithStalePassingGate = await runAdmit({
    payload: {
      action: 'submitted',
      review: {user: BOT_1, state: 'approved', submitted_at: '2026-12-07T02:01:00Z'},
    },
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
      {id: 3, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T02:01:00Z'},
    ],
    timelineEvents: [
      {event: 'review_dismissed', created_at: '2026-12-07T02:00:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
    ],
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(reapprovalWithStalePassingGate.outputs.admitted, 'true');

  // Cancelled or pre-revocation admitted run still finishing CI Routing Tests / cleanup must NOT
  // block a fresh post-revocation re-approval as duplicate_run, and should target current HEAD_A for cleanup.
  const reapprovalWhileCancelledRunFinishing = await runAdmit({
    payload: {
      action: 'submitted',
      review: {user: BOT_1, state: 'approved', submitted_at: '2026-12-07T02:01:00Z'},
    },
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
      {id: 3, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T02:01:00Z'},
    ],
    timelineEvents: [
      {event: 'review_dismissed', created_at: '2026-12-07T02:00:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
    ],
    workflowRuns: [{
      id: 650, head_sha: HEAD_A, status: 'in_progress', created_at: '2026-12-07T01:05:00Z',
    }],
    runJobs: {
      650: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'completed', conclusion: 'success'},
        {name: 'CI Routing Tests', status: 'in_progress', conclusion: null},
        {name: 'Community / Docs', status: 'completed', conclusion: 'cancelled'},
      ],
    },
    gateChecks: [{
      id: 30, name: 'PR CI Gate', head_sha: HEAD_A, status: 'in_progress', conclusion: null,
      details_url: 'https://github.com/antgroup/vsag/actions/runs/650/job/30',
    }],
  });
  assert.equal(reapprovalWhileCancelledRunFinishing.outputs.admitted, 'true');
  assert.equal(reapprovalWhileCancelledRunFinishing.outputs.cancel_community_shas, '[]');
  assert.equal(reapprovalWhileCancelledRunFinishing.outputs.cancel_team_shas, JSON.stringify([HEAD_A]));
  assert.equal(reapprovalWhileCancelledRunFinishing.outputs.gate_check, 'PR CI Gate');

  // An older PR run legitimately rerun AFTER a revocation preserves its original created_at,
  // so dedup must date it by the current attempt (admit completed_at / run_started_at) and
  // deduplicate cleanly without cancelling the healthy active execution.
  const healthyRerunAfterRevocation = await runAdmit({
    payload: {
      action: 'submitted',
      review: {user: BOT_2, state: 'approved', submitted_at: '2026-12-07T03:02:00Z'},
    },
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T03:02:00Z'},
      {id: 3, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T03:00:00Z'},
    ],
    timelineEvents: [
      {event: 'review_dismissed', created_at: '2026-12-07T02:00:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
    ],
    workflowRuns: [{
      id: 651, head_sha: HEAD_A, status: 'in_progress',
      created_at: '2026-12-07T01:00:00Z',
      run_started_at: '2026-12-07T03:01:00Z',
    }],
    runJobs: {
      651: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success', completed_at: '2026-12-07T03:01:05Z'},
        {name: 'Select checks', status: 'in_progress', conclusion: null},
      ],
    },
  });
  assert.equal(healthyRerunAfterRevocation.outputs.admitted, 'false');
  assert.equal(healthyRerunAfterRevocation.outputs.status, 'duplicate_run');
  assert.equal(healthyRerunAfterRevocation.outputs.cancel_community_shas, '[]');
  assert.equal(healthyRerunAfterRevocation.outputs.cancel_team_shas, '[]');

  const delayedAfterFail = await runAdmit({
    reviews: dualReviews,
    payload: {
      action: 'submitted',
      review: {user: BOT_2, state: 'approved', submitted_at: '2026-12-07T01:01:00Z'},
    },
    gateChecks: [{
      id: 21, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'failure',
      started_at: '2026-12-07T01:05:00Z',
    }],
  });
  assert.equal(delayedAfterFail.outputs.admitted, 'false');
  assert.equal(delayedAfterFail.outputs.status, 'duplicate_run');

  const freshApprovalAfterFail = await runAdmit({
    reviews: dualReviews,
    payload: {
      action: 'submitted',
      review: {user: BOT_2, state: 'approved', submitted_at: '2026-12-07T01:10:00Z'},
    },
    gateChecks: [{
      id: 21, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'failure',
      started_at: '2026-12-07T01:05:00Z',
    }],
  });
  assert.equal(freshApprovalAfterFail.outputs.admitted, 'true');

  const manualRerun = await runAdmit({
    reviews: dualReviews,
    runAttempt: 2,
    gateChecks: [{
      id: 21, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'failure',
      started_at: '2026-12-07T01:05:00Z',
    }],
  });
  assert.equal(manualRerun.outputs.admitted, 'true');
});

test('revocation after passing PR CI Gate emits failing PR CI Gate; revocation without prior pass stays Admission', async () => {
  const revokedWithPriorPass = await runAdmit({
    payload: {
      action: 'dismissed',
      review: {user: BOT_1, state: 'dismissed'},
    },
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    gateChecks: [{id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success'}],
  });
  assert.equal(revokedWithPriorPass.outputs.admitted, 'false');
  assert.equal(revokedWithPriorPass.outputs.revoke_gate, 'true');
  assert.equal(revokedWithPriorPass.outputs.cancel_community_shas, JSON.stringify([HEAD_A]));
  assert.equal(revokedWithPriorPass.outputs.cancel_team_shas, JSON.stringify([HEAD_A]));
  assert.equal(revokedWithPriorPass.outputs.gate_check, 'PR CI Gate');

  const revokedWithoutPriorPass = await runAdmit({
    payload: {
      action: 'submitted',
      review: {user: BOT_1, state: 'changes_requested'},
    },
    reviews: [
      {id: 1, user: BOT_1, state: 'CHANGES_REQUESTED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:02:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    gateChecks: [],
  });
  assert.equal(revokedWithoutPriorPass.outputs.admitted, 'false');
  assert.equal(revokedWithoutPriorPass.outputs.revoke_gate, 'false');
  assert.equal(revokedWithoutPriorPass.outputs.cancel_community_shas, JSON.stringify([HEAD_A]));
  assert.equal(revokedWithoutPriorPass.outputs.cancel_team_shas, JSON.stringify([HEAD_A]));
  assert.equal(revokedWithoutPriorPass.outputs.gate_check, 'PR CI Admission');

  // Stale revocation for old head A while head B is current must NOT cancel head B execution.
  const staleRevocation = await runAdmit({
    pr: {head: {sha: HEAD_B}},
    payload: {
      action: 'dismissed',
      review: {user: BOT_1, state: 'dismissed'},
    },
    reviews: [],
  });
  assert.equal(staleRevocation.outputs.admitted, 'false');
  assert.equal(staleRevocation.outputs.status, 'stale_event');
  assert.equal(staleRevocation.outputs.cancel_community_shas, '[]');
  assert.equal(staleRevocation.outputs.cancel_team_shas, '[]');
  assert.equal(staleRevocation.outputs.revoke_gate, 'false');

  // Waiting synchronize push targets event.before (old head B) and never cancels the newer head.
  const waitingSync = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize', before: HEAD_B},
    reviews: [],
  });
  assert.equal(waitingSync.outputs.admitted, 'false');
  assert.equal(waitingSync.outputs.cancel_community_shas, JSON.stringify([HEAD_B]));
  assert.equal(waitingSync.outputs.cancel_team_shas, JSON.stringify([HEAD_B]));

  // Revocation while PR is a draft must still revoke an existing passing PR CI Gate.
  const revokedWhileDraft = await runAdmit({
    pr: {draft: true},
    payload: {
      action: 'dismissed',
      review: {user: BOT_1, state: 'dismissed'},
    },
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    gateChecks: [{id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success'}],
  });
  assert.equal(revokedWhileDraft.outputs.admitted, 'false');
  assert.equal(revokedWhileDraft.outputs.revoke_gate, 'true');
  assert.equal(revokedWhileDraft.outputs.cancel_community_shas, JSON.stringify([HEAD_A]));
  assert.equal(revokedWhileDraft.outputs.cancel_team_shas, JSON.stringify([HEAD_A]));
  assert.equal(revokedWhileDraft.outputs.gate_check, 'PR CI Gate');

  // ready_for_review on a head with a stale passing Gate and missing approval must also revoke PR CI Gate.
  const readyWithStaleGate = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'ready_for_review'},
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    gateChecks: [{id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success'}],
  });
  assert.equal(readyWithStaleGate.outputs.admitted, 'false');
  assert.equal(readyWithStaleGate.outputs.revoke_gate, 'true');
  assert.equal(readyWithStaleGate.outputs.cancel_community_shas, JSON.stringify([HEAD_A]));
  assert.equal(readyWithStaleGate.outputs.cancel_team_shas, JSON.stringify([HEAD_A]));
  assert.equal(readyWithStaleGate.outputs.gate_check, 'PR CI Gate');

  // Revocation verification API error must fail PR CI Gate (never leave a prior green Gate intact),
  // and only target eventPR.head.sha for cancellation when head was already verified current.
  for (const [failStage, expectCancelJson] of [['pr', '[]'], ['reviews', JSON.stringify([HEAD_A])], ['checks', JSON.stringify([HEAD_A])]]) {
    const revokedError = await runAdmit({
      payload: {
        action: 'dismissed',
        review: {user: BOT_1, state: 'dismissed'},
      },
      reviews: [
        {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      ],
      fail: failStage,
    });
    assert.equal(revokedError.outputs.admitted, 'false', failStage);
    assert.equal(revokedError.outputs.revoke_gate, 'true', failStage);
    assert.equal(revokedError.outputs.cancel_community_shas, expectCancelJson, failStage);
    assert.equal(revokedError.outputs.cancel_team_shas, expectCancelJson, failStage);
    assert.equal(revokedError.outputs.gate_check, 'PR CI Gate', failStage);
    assert.equal(revokedError.failures.length, 1, failStage);
  }
});

test('draft, closed, retargeted, stale-head, and advancing-main lifecycle cases are handled explicitly', async () => {
  const dualReviews = [
    {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
    {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
  ];

  const draft = await runAdmit({reviews: dualReviews, pr: {draft: true}});
  assert.equal(draft.outputs.admitted, 'false');
  assert.equal(draft.outputs.status, 'draft');
  assert.equal(draft.outputs.gate_check, 'PR CI Admission');

  // Delayed or rerun converted_to_draft after the PR is already marked ready (live pr.draft=false)
  // must exit as stale_event without cancelling active CI for the current head SHA.
  const obsoleteDraftEvent = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'converted_to_draft'},
    pr: {draft: false},
    reviews: dualReviews,
  });
  assert.equal(obsoleteDraftEvent.outputs.admitted, 'false');
  assert.equal(obsoleteDraftEvent.outputs.status, 'stale_event');
  assert.equal(obsoleteDraftEvent.outputs.cancel_community_shas, '[]');
  assert.equal(obsoleteDraftEvent.outputs.cancel_team_shas, '[]');
  assert.equal(obsoleteDraftEvent.outputs.revoke_gate, 'false');

  // Live converted_to_draft (pr.draft=true) cancels only the drafted current head SHA.
  const liveDraftEvent = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'converted_to_draft'},
    pr: {draft: true},
    reviews: dualReviews,
  });
  assert.equal(liveDraftEvent.outputs.admitted, 'false');
  assert.equal(liveDraftEvent.outputs.status, 'draft');
  assert.equal(liveDraftEvent.outputs.cancel_community_shas, JSON.stringify([HEAD_A]));
  assert.equal(liveDraftEvent.outputs.cancel_team_shas, JSON.stringify([HEAD_A]));

  const ready = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'ready_for_review'},
    reviews: dualReviews,
  });
  assert.equal(ready.outputs.admitted, 'true');

  const closed = await runAdmit({reviews: dualReviews, pr: {state: 'closed'}});
  assert.equal(closed.outputs.admitted, 'false');
  assert.equal(closed.outputs.status, 'closed');

  const retargeted = await runAdmit({
    reviews: dualReviews,
    pr: {base: {ref: '0.18', sha: BASE_A, repo: {full_name: 'antgroup/vsag'}}},
  });
  assert.equal(retargeted.outputs.admitted, 'false');
  assert.equal(retargeted.outputs.status, 'retargeted');

  const staleHead = await runAdmit({reviews: dualReviews, pr: {head: {sha: HEAD_B}}});
  assert.equal(staleHead.outputs.admitted, 'false');
  assert.equal(staleHead.outputs.status, 'stale_event');

  // Advancing main (base.sha changed) while head.sha matches must NOT block Re-run all jobs.
  const mainAdvanced = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize'},
    reviews: dualReviews,
    runAttempt: 2,
    pr: {base: {ref: 'main', sha: BASE_B, repo: {full_name: 'antgroup/vsag'}}},
  });
  assert.equal(mainAdvanced.outputs.admitted, 'true');
});

test('verified administrator emergency override admits; tampered or superseded overrides are rejected', async () => {
  const fixture = makeOverrideFixture();
  const admitted = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize'},
    runAttempt: 2,
    reviews: [],
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: fixture.comment,
  });
  assert.equal(admitted.outputs.admitted, 'true');
  assert.equal(admitted.outputs.override, 'true');
  assert.equal(admitted.outputs.override_actor, 'wxyucs');
  assert.equal(admitted.outputs.override_reason, 'vsag-bot outage emergency fix');
  assert.equal(admitted.outputs.gate_check, 'PR CI Gate');

  // Tampered workflow path (e.g. non-admin branch workflow spoofing Check Run) is rejected.
  const spoofedRun = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize'},
    runAttempt: 2,
    reviews: [],
    overrideChecks: [fixture.check],
    overrideRun: {...fixture.run, head_branch: 'feature/evil', event: 'pull_request'},
    overrideComment: fixture.comment,
  });
  assert.equal(spoofedRun.outputs.admitted, 'false');

  // Rerun of pr-ci-emergency.yml (run_attempt > 1) or mutated grantedAt is rejected.
  const rerunOverride = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize'},
    runAttempt: 2,
    reviews: [],
    overrideChecks: [fixture.check],
    overrideRun: {...fixture.run, run_attempt: 2},
    overrideComment: fixture.comment,
  });
  assert.equal(rerunOverride.outputs.admitted, 'false');

  const shiftedGrantedAt = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize'},
    runAttempt: 2,
    reviews: [],
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: {...fixture.comment, created_at: '2026-12-07T01:00:00Z'},
  });
  assert.equal(shiftedGrantedAt.outputs.admitted, 'false');

  // Rerunning a revocation event admits a newer verified override, but still rejects an older one.
  const dismissalTimeline = [
    {event: 'review_dismissed', created_at: '2026-12-07T02:30:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
  ];
  const newerOverride = makeOverrideFixture({
    payload: {grantedAt: '2026-12-07T03:00:00.000Z'},
  });
  const rerunRevocationWithNewerOverride = await runAdmit({
    payload: {
      action: 'dismissed',
      review: {user: BOT_1, state: 'dismissed', submitted_at: '2026-12-07T01:00:00Z'},
    },
    runAttempt: 2,
    runId: 1001,
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: dismissalTimeline,
    overrideChecks: [newerOverride.check],
    workflowRunsById: {
      1001: {id: 1001, created_at: '2026-12-07T02:30:00Z'},
      888: newerOverride.run,
    },
    overrideComment: newerOverride.comment,
  });
  assert.equal(rerunRevocationWithNewerOverride.outputs.admitted, 'true');
  assert.equal(rerunRevocationWithNewerOverride.outputs.override, 'true');

  const rerunRevocationWithOlderOverride = await runAdmit({
    payload: {
      action: 'dismissed',
      review: {id: 1, user: BOT_1, state: 'dismissed', submitted_at: '2026-12-07T01:00:00Z'},
    },
    runAttempt: 2,
    runId: 1001,
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: dismissalTimeline,
    overrideChecks: [fixture.check],
    workflowRunsById: {
      1001: {id: 1001, created_at: '2026-12-07T02:30:00Z'},
      888: fixture.run,
    },
    overrideComment: fixture.comment,
  });
  assert.equal(rerunRevocationWithOlderOverride.outputs.admitted, 'false');

  // Delayed first-attempt revocation event arriving AFTER a newer valid T3 override and active/passed T3 CI
  // must honor the T3 override and exit as duplicate_run without cancelling CI or failing PR CI Gate.
  const delayedRevocationAfterNewerOverride = await runAdmit({
    payload: {
      action: 'dismissed',
      review: {id: 1, user: BOT_1, state: 'dismissed', submitted_at: '2026-12-07T01:00:00Z'},
    },
    runAttempt: 1,
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: dismissalTimeline,
    overrideChecks: [newerOverride.check],
    overrideRun: newerOverride.run,
    overrideComment: newerOverride.comment,
    gateChecks: [{
      id: 40, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T03:15:00Z',
    }],
  });
  assert.equal(delayedRevocationAfterNewerOverride.outputs.admitted, 'false');
  assert.equal(delayedRevocationAfterNewerOverride.outputs.status, 'duplicate_run');
  assert.equal(delayedRevocationAfterNewerOverride.outputs.revoke_gate, 'false');
  assert.equal(delayedRevocationAfterNewerOverride.outputs.cancel_community_shas, '[]');
  assert.equal(delayedRevocationAfterNewerOverride.outputs.cancel_team_shas, '[]');
  assert.equal(delayedRevocationAfterNewerOverride.outputs.gate_check, 'PR CI Admission');

  // First-attempt revocation event with an OLDER T1 override still rejects T1, cancels CI, and revokes Gate.
  const firstAttemptRevocationWithOlderOverride = await runAdmit({
    payload: {
      action: 'dismissed',
      review: {id: 1, user: BOT_1, state: 'dismissed', submitted_at: '2026-12-07T01:00:00Z'},
    },
    runAttempt: 1,
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: dismissalTimeline,
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: fixture.comment,
    gateChecks: [{
      id: 41, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T02:15:00Z',
    }],
  });
  assert.equal(firstAttemptRevocationWithOlderOverride.outputs.admitted, 'false');
  assert.equal(firstAttemptRevocationWithOlderOverride.outputs.revoke_gate, 'true');
  assert.equal(firstAttemptRevocationWithOlderOverride.outputs.cancel_community_shas, JSON.stringify([HEAD_A]));
  assert.equal(firstAttemptRevocationWithOlderOverride.outputs.cancel_team_shas, JSON.stringify([HEAD_A]));
  assert.equal(firstAttemptRevocationWithOlderOverride.outputs.gate_check, 'PR CI Gate');

  // Rerunning the ORIGINAL pull_request run (isRevocationEvent=false) must STILL enforce the
  // T2 dismissal cutoff from PR timeline and reject the T1 override, while accepting a T3 override.
  const rerunPullRequestAfterDismissal = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize'},
    runAttempt: 2,
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: dismissalTimeline,
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: fixture.comment,
  });
  assert.equal(rerunPullRequestAfterDismissal.outputs.admitted, 'false');

  const rerunPullRequestWithNewerOverride = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize'},
    runAttempt: 2,
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: dismissalTimeline,
    overrideChecks: [newerOverride.check],
    overrideRun: newerOverride.run,
    overrideComment: newerOverride.comment,
  });
  assert.equal(rerunPullRequestWithNewerOverride.outputs.admitted, 'true');

  // Missing timeline event for a dismissed current-head bot review fails closed when an override exists.
  const missingDismissalTimeline = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize'},
    runAttempt: 2,
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: [],
    overrideChecks: [newerOverride.check],
    overrideRun: newerOverride.run,
    overrideComment: newerOverride.comment,
  });
  assert.equal(missingDismissalTimeline.outputs.admitted, 'false');
  assert.equal(missingDismissalTimeline.outputs.status, 'error');
  assert.equal(missingDismissalTimeline.failures.length, 1);

  // Bot CHANGES_REQUESTED submitted after override invalidates it.
  const blockedAfterOverride = await runAdmit({
    context: {eventName: 'pull_request'},
    payload: {action: 'synchronize'},
    runAttempt: 2,
    reviews: [{id: 99, user: BOT_1, state: 'CHANGES_REQUESTED', commit_id: HEAD_A, submitted_at: '2026-12-07T02:05:00Z'}],
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: fixture.comment,
  });
  assert.equal(blockedAfterOverride.outputs.admitted, 'false');
});

test('API and schema failures fail closed without granting admission or PR CI Gate', async () => {
  for (const [label, opts] of [
    ['main API error', {fail: 'main'}],
    ['missing policy', {fail: 'policy'}],
    ['malformed JSON policy', {policyRaw: '{'}],
    ['unknown policy field', {policy: {...DEFAULT_POLICY, extra: true}}],
    ['duplicate reviewer id', {policy: {...DEFAULT_POLICY, required_reviewers: [BOT_1, {...BOT_2, id: BOT_1.id}]}}],
    ['reviews API error', {fail: 'reviews'}],
  ]) {
    const res = await runAdmit(opts);
    assert.equal(res.outputs.admitted, 'false', label);
    assert.equal(res.outputs.gate_check, 'PR CI Admission', label);
    assert.equal(res.outputs.status, 'error', label);
    assert.equal(res.failures.length, 1, label);
    assert.match(res.failures[0], /Re-run all jobs/, label);
  }
});

test('workflow concurrency isolates reviews and draft toggles from pull_request pushes; admit serializes same-head events FIFO', () => {
  assert.deepEqual(
    evalConcurrency('pull_request', {action: 'synchronize', pull_request: {number: 42, base: {ref: 'main'}}}),
    {group: 'pr-ci-42', cancelInProgress: true}
  );
  assert.deepEqual(
    evalConcurrency('pull_request', {action: 'ready_for_review', pull_request: {number: 42, base: {ref: 'main'}}}, {run_id: '7770'}),
    {group: 'pr-ci-event-7770', cancelInProgress: false}
  );
  assert.deepEqual(
    evalConcurrency('pull_request', {action: 'converted_to_draft', pull_request: {number: 42, base: {ref: 'main'}}}, {run_id: '7771'}),
    {group: 'pr-ci-event-7771', cancelInProgress: false}
  );
  assert.deepEqual(
    evalConcurrency('pull_request_review', {
      action: 'submitted', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}},
      review: {user: {id: BOT_1.id}, state: 'approved'},
    }, {run_id: '7772'}),
    {group: 'pr-ci-event-7772', cancelInProgress: false}
  );
  assert.deepEqual(
    evalConcurrency('pull_request_review', {
      action: 'submitted', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}},
      review: {user: {id: BOT_2.id}, state: 'changes_requested'},
    }, {run_id: '7773'}),
    {group: 'pr-ci-event-7773', cancelInProgress: false}
  );
  assert.deepEqual(
    evalConcurrency('pull_request_review', {
      action: 'dismissed', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}},
      review: {user: {id: BOT_1.id}, state: 'dismissed'},
    }, {run_id: '7774'}),
    {group: 'pr-ci-event-7774', cancelInProgress: false}
  );
  assert.deepEqual(
    evalConcurrency('workflow_dispatch', {}, {ref: 'refs/heads/main'}),
    {group: 'pr-ci-refs/heads/main-workflow_dispatch', cancelInProgress: true}
  );

  // admit job-level concurrency serializes same-head main events with queue: max (no eviction),
  // separates distinct head SHAs, and isolates unrelated reviews.
  assert.deepEqual(
    evalAdmitConcurrency('pull_request', {
      action: 'synchronize', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}},
    }),
    {group: `pr-ci-admit-42-${HEAD_A}`, queue: 'max', cancelInProgress: false}
  );
  assert.deepEqual(
    evalAdmitConcurrency('pull_request_review', {
      action: 'submitted', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}},
      review: {user: {id: BOT_1.id}, state: 'approved'},
    }),
    {group: `pr-ci-admit-42-${HEAD_A}`, queue: 'max', cancelInProgress: false}
  );
  assert.deepEqual(
    evalAdmitConcurrency('pull_request_review', {
      action: 'dismissed', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_B}},
      review: {user: {id: BOT_1.id}, state: 'dismissed'},
    }),
    {group: `pr-ci-admit-42-${HEAD_B}`, queue: 'max', cancelInProgress: false}
  );
  assert.deepEqual(
    evalAdmitConcurrency('pull_request_review', {
      action: 'submitted', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}},
      review: {user: {id: 12345}, state: 'approved'},
    }, {run_id: '7777'}),
    {group: 'pr-ci-admit-noop-7777', queue: 'max', cancelInProgress: false}
  );
  assert.deepEqual(
    evalAdmitConcurrency('pull_request_review', {
      action: 'submitted', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}},
      review: {user: {id: BOT_1.id}, state: 'commented'},
    }, {run_id: '7778'}),
    {group: 'pr-ci-admit-noop-7778', queue: 'max', cancelInProgress: false}
  );
  assert.deepEqual(
    evalAdmitConcurrency('pull_request_review', {
      action: 'submitted', pull_request: {number: 42, base: {ref: '0.18'}, head: {sha: HEAD_A}},
      review: {user: {id: BOT_1.id}, state: 'approved'},
    }, {run_id: '7779'}),
    {group: 'pr-ci-admit-noop-7779', queue: 'max', cancelInProgress: false}
  );

  // Per-head execution concurrency ensures old-head cancellation can never cancel newer-head CI,
  // and team overrides GitHub's implicit success() guard so skipped cancel-team never skips Team.
  const cancelCommunityJob = workflow.split('  cancel-community:\n')[1].split('\n  cancel-team:\n')[0];
  const cancelTeamJob = workflow.split('  cancel-team:\n')[1].split('\n  community:\n')[0];
  const communityJob = workflow.split('  community:\n')[1].split('\n  team:\n')[0];
  const teamJob = workflow.split('  team:\n')[1].split('\n  select-checks:\n')[0];
  const selectChecksJob = workflow.split('  select-checks:\n')[1].split('\n  gate:\n')[0];
  const communityWorkflow = fs.readFileSync(path.join(root, '.github/workflows/pr-ci-community.yml'), 'utf8');
  assert.match(cancelCommunityJob, /cancel_community_shas/);
  assert.match(cancelCommunityJob, /pr-ci-exec-community-\{0\}-\{1\}.*matrix\.target_sha/);
  assert.match(communityJob, /pr-ci-exec-community-\{0\}-\{1\}.*head_sha/);
  assert.match(selectChecksJob, /pr-ci-exec-community-\{0\}-\{1\}.*head_sha/);
  assert.match(selectChecksJob, /Recheck live approval before Community CI/);
  assert.match(communityWorkflow, /Recheck live approval before hosted builds/);
  assert.match(cancelTeamJob, /cancel_team_shas/);
  assert.match(cancelTeamJob, /vsag-team-pr-\{0\}-\{1\}.*matrix\.target_sha/);
  assert.match(teamJob, /vsag-team-pr-\{0\}-\{1\}.*head_sha/);
  assert.match(teamJob, /needs\.admit\.outputs\.policy_enforced != 'true' \|\| needs\.route\.outputs\.slot_app_id != ''/);
  assert.match(communityJob, /team-linux: \$\{\{ needs\.route\.outputs\.team == 'true' && \(needs\.admit\.outputs\.policy_enforced != 'true' \|\| needs\.route\.outputs\.slot_app_id != ''\) \}\}/);
  assert.match(cancelCommunityJob, /run: \|/);
  assert.match(cancelTeamJob, /run: \|/);
  assert.match(teamJob, /if: \$\{\{ !cancelled\(\) && .*needs\.route\.result == 'success'.*needs\.cancel-team\.result == 'skipped'.*!contains\(needs\.admit\.outputs\.cancel_team_shas, needs\.admit\.outputs\.head_sha\)/);
});

test('approval policy validator is strictly identical across all five workflow verifier sites', () => {
  const extractValidators = (filePath) => {
    const text = fs.readFileSync(path.join(root, filePath), 'utf8');
    const matches = [...text.matchAll(/\/\/ BEGIN APPROVAL POLICY VALIDATOR\n([\s\S]*?)\/\/ END APPROVAL POLICY VALIDATOR/g)];
    return matches.map(m =>
      m[1]
        .split('\n')
        .map(line => line.trim())
        .filter(Boolean)
        .join('\n')
    );
  };
  const prValidators = extractValidators('.github/workflows/pr-ci.yml');
  const communityValidators = extractValidators('.github/workflows/pr-ci-community.yml');
  const teamValidators = extractValidators('.github/workflows/pr-ci-team.yml');
  assert.equal(prValidators.length, 3, 'pr-ci.yml must have 3 validator sites (admit, select-checks, gate)');
  assert.equal(communityValidators.length, 1, 'pr-ci-community.yml must have 1 validator site (changes)');
  assert.equal(teamValidators.length, 1, 'pr-ci-team.yml must have 1 validator site (slot)');
  const allValidators = [...prValidators, ...communityValidators, ...teamValidators];
  for (let i = 1; i < allValidators.length; i++) {
    assert.equal(allValidators[i], allValidators[0], `validator site #${i + 1} drifted from admit validator`);
  }
  const validate = new Function('LOGIN_RE', `${allValidators[0]}\nreturn validateApprovalPolicy;`)(
    /^[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?$/i
  );
  assert.deepEqual(validate(JSON.stringify(DEFAULT_POLICY)), DEFAULT_POLICY);
  for (const [label, raw] of [
    ['non-object', '[]'],
    ['extra key', JSON.stringify({...DEFAULT_POLICY, extra: 1})],
    ['non-boolean enabled', JSON.stringify({...DEFAULT_POLICY, enabled: 'true'})],
    ['negative pilot PR', JSON.stringify({...DEFAULT_POLICY, pilot_prs: [-1]})],
    ['empty reviewers', JSON.stringify({...DEFAULT_POLICY, required_reviewers: []})],
    ['extra reviewer key', JSON.stringify({...DEFAULT_POLICY, required_reviewers: [{...BOT_1, extra: 1}]})],
    ['duplicate reviewer id', JSON.stringify({...DEFAULT_POLICY, required_reviewers: [BOT_1, {...BOT_2, id: BOT_1.id}]})],
    ['duplicate reviewer login', JSON.stringify({...DEFAULT_POLICY, required_reviewers: [BOT_1, {id: 999, login: BOT_1.login.toUpperCase()}]})],
  ]) {
    assert.throws(() => validate(raw), label);
  }
});

test('synchronize after skipped intermediate pushes cancels all superseded active PR heads without touching other PRs', async () => {
  // Normal pushes A -> B -> C where B was cancelled before admission finished:
  // C sees before=HEAD_B and discovers active run on HEAD_A via pulls.listCommits even when run.pull_requests is empty.
  const multiPushNormal = await runAdmit({
    context: {eventName: 'pull_request'},
    eventPR: {number: 42, head: {sha: HEAD_C}, base: {ref: 'main', sha: BASE_A}},
    payload: {action: 'synchronize', before: HEAD_B},
    pr: {
      number: 42,
      head: {sha: HEAD_C, ref: 'feat/x', repo: {full_name: 'wxyucs/vsag', owner: {login: 'wxyucs'}}},
    },
    reviews: [],
    workflowRuns: [
      {id: 501, head_sha: HEAD_A, status: 'in_progress', pull_requests: []},
      {id: 502, head_sha: HEAD_D, status: 'in_progress', pull_requests: [{number: 99}]},
    ],
    prCommits: [{sha: HEAD_A}, {sha: HEAD_B}, {sha: HEAD_C}],
  });
  assert.equal(multiPushNormal.outputs.admitted, 'false');
  assert.deepEqual(JSON.parse(multiPushNormal.outputs.cancel_community_shas), [HEAD_B, HEAD_A]);
  assert.deepEqual(JSON.parse(multiPushNormal.outputs.cancel_team_shas), [HEAD_B, HEAD_A]);

  // Rapid force-pushes A -> B -> C where HEAD_A is no longer in pulls.listCommits:
  // C discovers HEAD_A via (head_repository, head_branch) while excluding another open PR's current head on the same branch.
  const multiPushForce = await runAdmit({
    context: {eventName: 'pull_request'},
    eventPR: {number: 42, head: {sha: HEAD_C}, base: {ref: 'main', sha: BASE_A}},
    payload: {action: 'synchronize', before: HEAD_B},
    pr: {
      number: 42,
      head: {sha: HEAD_C, ref: 'feat/x', repo: {full_name: 'wxyucs/vsag', owner: {login: 'wxyucs'}}},
    },
    reviews: [],
    workflowRuns: [
      {
        id: 601, head_sha: HEAD_A, status: 'in_progress', pull_requests: [],
        head_repository: {full_name: 'wxyucs/vsag'}, head_branch: 'feat/x',
      },
      {
        id: 602, head_sha: HEAD_D, status: 'in_progress', pull_requests: [],
        head_repository: {full_name: 'wxyucs/vsag'}, head_branch: 'feat/x',
      },
    ],
    prCommits: [{sha: HEAD_C}],
    branchPrs: [
      {number: 42, head: {sha: HEAD_C}},
      {number: 99, head: {sha: HEAD_D}},
    ],
  });
  assert.equal(multiPushForce.outputs.admitted, 'false');
  assert.deepEqual(JSON.parse(multiPushForce.outputs.cancel_community_shas), [HEAD_B, HEAD_A]);
  assert.deepEqual(JSON.parse(multiPushForce.outputs.cancel_team_shas), [HEAD_B, HEAD_A]);
});

test('pre-Community live recheck in select-checks aborts on revocation, head drift, or draft before Community starts', async () => {
  const preCommunityCode = workflow
    .split('// BEGIN PRE-COMMUNITY APPROVAL RECHECK\n')[1]
    .split('            // END PRE-COMMUNITY APPROVAL RECHECK')[0]
    .split('\n')
    .map(line => line.replace(/^ {12}/, ''))
    .join('\n');
  const runPreCommunity = new AsyncFunction('github', 'context', 'core', 'Buffer', 'process', preCommunityCode);

  async function execPre(options = {}) {
    const failures = [];
    const pr = {
      number: 42, state: 'open', draft: false,
      head: {sha: HEAD_A}, base: {ref: 'main', repo: {full_name: 'antgroup/vsag'}},
      ...options.pr,
    };
    const reviews = options.reviews ?? [
      {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ];
    const github = {
      paginate: async (fn) => {
        if (fn === github.rest.pulls.listReviews) return reviews;
        if (fn === github.rest.issues.listEventsForTimeline) return options.timelineEvents || [];
        return options.overrideChecks || [];
      },
      rest: {
        pulls: {get: async () => ({data: pr}), listReviews: async () => ({data: reviews})},
        repos: {
          getCommit: async () => ({data: {sha: 'trusted-main-sha'}}),
          getContent: async () => ({
            data: {
              type: 'file', encoding: 'base64', size: 100,
              content: Buffer.from(JSON.stringify(DEFAULT_POLICY)).toString('base64'),
            },
          }),
        },
        checks: {listForRef: async () => ({data: []})},
        actions: {getWorkflowRun: async () => ({data: options.overrideRun || {}})},
        issues: {
          getComment: async () => ({data: options.overrideComment || {}}),
          listEventsForTimeline: async () => ({data: options.timelineEvents || []}),
        },
      },
    };
    await runPreCommunity(
      github,
      {repo: {owner: 'antgroup', repo: 'vsag'}, payload: {repository: {id: 999}, pull_request: {number: 42}}},
      {info() {}, setFailed: (m) => failures.push(m)},
      Buffer,
      {env: {FROZEN_HEAD_SHA: HEAD_A}},
    );
    return failures;
  }

  assert.equal((await execPre()).length, 0);
  assert.equal((await execPre({pr: {head: {sha: HEAD_B}}})).length, 1);
  assert.equal((await execPre({pr: {draft: true}})).length, 1);
  assert.equal((await execPre({
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
  })).length, 1);

  const fixture = makeOverrideFixture();
  assert.equal((await execPre({
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: [{event: 'review_dismissed', created_at: '2026-12-07T02:30:00Z', dismissed_review: {review_id: 1, state: 'approved'}}],
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: fixture.comment,
  })).length, 1);
});

test('final PR CI Gate live recheck fails on dismissal, head drift, draft, or API error and passes on valid approval/override', async () => {
  async function runRecheck(options = {}) {
    const failures = [];
    const summaries = [];
    const pr = {
      number: 42, state: 'open', draft: false,
      head: {sha: HEAD_A}, base: {ref: 'main', repo: {full_name: 'antgroup/vsag'}},
      ...options.pr,
    };
    const reviews = options.reviews ?? [
      {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ];
    const timelineEvents = options.timelineEvents ?? [];
    const github = {
      paginate: async (fn, params) => {
        if (fn === github.rest.pulls.listReviews) {
          return typeof options.reviews === 'function' ? options.reviews() : reviews;
        }
        if (fn === github.rest.issues.listEventsForTimeline) return timelineEvents;
        if (fn === github.rest.actions.listWorkflowRuns) {
          return typeof options.workflowRuns === 'function' ? options.workflowRuns(params) : (options.workflowRuns || []);
        }
        if (fn === github.rest.actions.listJobsForWorkflowRun) {
          const jobsMap = typeof options.runJobs === 'function' ? options.runJobs(params.run_id) : (options.runJobs || {});
          return Array.isArray(jobsMap) ? jobsMap : (jobsMap[params.run_id] || []);
        }
        return options.overrideChecks || [];
      },
      rest: {
        pulls: {get: async () => ({data: pr}), listReviews: async () => ({data: reviews})},
        repos: {
          getCommit: async () => ({data: {sha: 'trusted-main-sha'}}),
          getContent: async () => ({
            data: {
              type: 'file', encoding: 'base64', size: 100,
              content: Buffer.from(JSON.stringify(DEFAULT_POLICY)).toString('base64'),
            },
          }),
        },
        checks: {listForRef: async () => ({data: []})},
        actions: {
          getWorkflowRun: async () => ({data: options.overrideRun || {}}),
          listWorkflowRuns: async () => { throw new Error('actions.listWorkflowRuns must use github.paginate'); },
          listJobsForWorkflowRun: async () => ({data: {jobs: []}}),
        },
        issues: {
          getComment: async () => ({data: options.overrideComment || {}}),
          listEventsForTimeline: async () => ({data: timelineEvents}),
        },
      },
    };
    const core = {
      info() {},
      setFailed: (m) => failures.push(m),
      summary: {
        parts: [],
        addHeading(t) { this.parts.push(t); return this; },
        addRaw(t) { this.parts.push(t); return this; },
        async write() { summaries.push(this.parts.join('\n')); },
      },
    };
    const env = {
      FROZEN_HEAD_SHA: HEAD_A,
      ADMIT_OVERRIDE: 'false',
      GITHUB_RUN_ID: String(options.runId ?? 2000),
      ...options.env,
    };
    await runGateRecheckFn(
      github,
      {repo: {owner: 'antgroup', repo: 'vsag'}, runId: options.runId ?? 2000, payload: {repository: {id: 999}, pull_request: {number: 42}}},
      core,
      Buffer,
      {env},
    );
    return {failures, summaries};
  }

  assert.equal((await runRecheck()).failures.length, 0);
  assert.equal((await runRecheck({pr: {head: {sha: HEAD_B}}})).failures.length, 1);
  assert.equal((await runRecheck({pr: {draft: true}})).failures.length, 1);
  assert.equal((await runRecheck({
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
  })).failures.length, 1);

  const fixture = makeOverrideFixture();
  const overrideOk = await runRecheck({
    reviews: [],
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: fixture.comment,
    env: {
      ADMIT_OVERRIDE: 'true',
      OVERRIDE_ACTOR: fixture.payload.actor,
      OVERRIDE_REASON: fixture.payload.reason,
      OVERRIDE_COMMENT_ID: fixture.payload.commentId,
      OVERRIDE_RUN_ID: fixture.payload.workflowRunId,
    },
  });
  assert.equal(overrideOk.failures.length, 0);
  assert.match(overrideOk.summaries[0], /Emergency Override Audit/);

  // A bot dismissal at T2 after the T1 override must fail PR CI Gate live recheck.
  const dismissedAfterOverride = await runRecheck({
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: [
      {event: 'review_dismissed', created_at: '2026-12-07T02:30:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
    ],
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: fixture.comment,
    env: {
      ADMIT_OVERRIDE: 'true',
      OVERRIDE_ACTOR: fixture.payload.actor,
      OVERRIDE_REASON: fixture.payload.reason,
      OVERRIDE_COMMENT_ID: fixture.payload.commentId,
      OVERRIDE_RUN_ID: fixture.payload.workflowRunId,
    },
  });
  assert.equal(dismissedAfterOverride.failures.length, 1);

  // A newer T3 override after the T2 dismissal passes PR CI Gate live recheck.
  const newerFixture = makeOverrideFixture({payload: {grantedAt: '2026-12-07T03:00:00.000Z'}});
  const newerOverrideOk = await runRecheck({
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: [
      {event: 'review_dismissed', created_at: '2026-12-07T02:30:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
    ],
    overrideChecks: [newerFixture.check],
    overrideRun: newerFixture.run,
    overrideComment: newerFixture.comment,
    env: {
      ADMIT_OVERRIDE: 'true',
      OVERRIDE_ACTOR: newerFixture.payload.actor,
      OVERRIDE_REASON: newerFixture.payload.reason,
      OVERRIDE_COMMENT_ID: newerFixture.payload.commentId,
      OVERRIDE_RUN_ID: newerFixture.payload.workflowRunId,
    },
  });
  assert.equal(newerOverrideOk.failures.length, 0);

  // Replacement PR CI Gate waits for an older invalidated run (e.g. cancelled Community with
  // CI Routing Tests still finishing) to settle before succeeding, so the older run's failing
  // PR CI Gate cannot supersede the replacement success.
  let settlePolls = 0;
  const settledOldRun = await runRecheck({
    workflowRuns: () => {
      settlePolls += 1;
      return [{
        id: 1500, head_sha: HEAD_A, status: settlePolls === 1 ? 'in_progress' : 'completed',
        created_at: '2026-12-07T01:00:00Z',
      }];
    },
    runJobs: (runId) => {
      if (runId === 2000) {
        return [{name: 'Check PR CI admission', status: 'completed', completed_at: '2026-12-07T02:05:00Z'}];
      }
      if (runId === 1500) {
        return [
          {name: 'Check PR CI admission', status: 'completed', completed_at: '2026-12-07T01:05:00Z'},
          {name: 'CI Routing Tests', status: settlePolls === 1 ? 'in_progress' : 'completed', conclusion: settlePolls === 1 ? null : 'success'},
          {name: 'Community / Docs', status: 'completed', conclusion: 'cancelled'},
        ];
      }
      return [];
    },
    env: {GATE_SETTLE_WAIT_MS: '0', GATE_SETTLE_MAX_POLLS: '3'},
  });
  assert.equal(settledOldRun.failures.length, 0);
  assert.ok(settlePolls >= 2, 'replacement Gate must wait for older invalidated run to complete');

  // Replacement Gate also waits for a revocation run with a matrix cancel job still in progress,
  // and fails closed with an explicit settle-timeout diagnostic distinguishing intact approvals.
  const unsettledOldRun = await runRecheck({
    workflowRuns: [{id: 1501, head_sha: HEAD_A, status: 'in_progress'}],
    runJobs: {
      1501: [
        {name: 'Check PR CI admission', status: 'completed', completed_at: '2026-12-07T02:00:00Z'},
        {name: `Cancel superseded Community CI (${HEAD_A})`, status: 'in_progress', conclusion: null},
      ],
    },
    env: {GATE_SETTLE_WAIT_MS: '0', GATE_SETTLE_MAX_POLLS: '1'},
  });
  assert.equal(unsettledOldRun.failures.length, 1);
  assert.match(unsettledOldRun.failures[0], /Live approvals remain valid.*run 1501 did not settle/);

  // A healthy, non-invalidated, post-revocation older admitted run (e.g. queued in non-evicting
  // Team concurrency) must NOT block or falsely fail replacement PR CI Gate.
  let healthyPolls = 0;
  const healthyOlderRun = await runRecheck({
    workflowRuns: () => {
      healthyPolls += 1;
      return [{id: 1502, head_sha: HEAD_A, status: 'in_progress', created_at: '2026-12-07T01:00:00Z'}];
    },
    runJobs: {
      1502: [
        {name: 'Check PR CI admission', status: 'completed', completed_at: '2026-12-07T01:05:00Z'},
        {name: 'Team / Acquire Team CI slot', status: 'queued', conclusion: null},
      ],
    },
    env: {GATE_SETTLE_WAIT_MS: '0', GATE_SETTLE_MAX_POLLS: '1'},
  });
  assert.equal(healthyOlderRun.failures.length, 0);
  assert.equal(healthyPolls, 1, 'healthy older admitted run must not stall Gate publication');

  // An older admitted run predating a bot dismissal IS waited on even before its jobs mark cancelled,
  // and a revocation arriving during the settle wait still fails the post-settle live recheck.
  let preRevPolls = 0;
  const revokedDuringSettle = await runRecheck({
    reviews: () => (preRevPolls < 2
      ? [
          {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
          {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
          {id: 3, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T02:01:00Z'},
        ]
      : [
          {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
          {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
          {id: 3, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T02:01:00Z'},
        ]),
    timelineEvents: [
      {event: 'review_dismissed', created_at: '2026-12-07T02:00:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
    ],
    workflowRuns: () => {
      preRevPolls += 1;
      return [{id: 1503, head_sha: HEAD_A, status: preRevPolls === 1 ? 'in_progress' : 'completed', created_at: '2026-12-07T01:05:00Z'}];
    },
    runJobs: {
      1503: [
        {name: 'Check PR CI admission', status: 'completed', completed_at: '2026-12-07T01:05:00Z'},
        {name: 'CI Routing Tests', status: 'in_progress', conclusion: null},
      ],
    },
    env: {GATE_SETTLE_WAIT_MS: '0', GATE_SETTLE_MAX_POLLS: '3'},
  });
  assert.ok(preRevPolls >= 2, 'pre-revocation admitted run must be waited on');
  assert.equal(revokedDuringSettle.failures.length, 1);
  assert.match(revokedDuringSettle.failures[0], /Required bot approval no longer holds/);
});
