'use strict';

const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawnSync} = require('node:child_process');

const root = path.resolve(__dirname, '../..');
const workflow = fs.readFileSync(path.join(root, '.github/workflows/pr-ci.yml'), 'utf8');
const intakeWorkflow = fs.readFileSync(path.join(root, '.github/workflows/pr-ci-review-intake.yml'), 'utf8');
const dispatchWorkflow = fs.readFileSync(path.join(root, '.github/workflows/pr-ci-review-dispatch.yml'), 'utf8');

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
const dispatchCode = dispatchWorkflow
  .split('// BEGIN REVIEW DISPATCH POLICY\n')[1]
  .split('            // END REVIEW DISPATCH POLICY')[0]
  .split('\n')
  .map(line => line.replace(/^ {12}/, ''))
  .join('\n');

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const runAdmitFn = new AsyncFunction('github', 'context', 'core', 'Buffer', 'process', admitCode);
const runGateRecheckFn = new AsyncFunction('github', 'context', 'core', 'Buffer', 'process', gateRecheckCode);
const runDispatchFn = new AsyncFunction('github', 'context', 'core', 'Buffer', 'process', dispatchCode);

const HEAD_A = 'a'.repeat(40);
const HEAD_B = 'b'.repeat(40);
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
    eventName: 'pull_request',
    runId: 1001,
    payload: {
      action: 'synchronize',
      repository: {id: 999},
      pull_request: eventPR,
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
        listReviews: async () => ({data: reviews}),
      },
      checks: {
        listForRef: async () => ({data: []}),
        create: async (args) => {
          createdChecks.push(args);
          return {data: {id: 9999}};
        },
      },
      actions: {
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

async function runDispatch(options = {}) {
  const outputs = {};
  const infos = [];
  const failures = [];
  const reruns = [];
  const cancels = [];
  const createdChecks = [];

  const triggerRun = {
    id: 5001,
    event: 'pull_request_review',
    head_sha: HEAD_A,
    conclusion: 'success',
    created_at: '2026-12-07T02:10:00Z',
    ...options.triggerRun,
  };
  const context = {
    repo: {owner: 'antgroup', repo: 'vsag'},
    eventName: 'workflow_run',
    payload: {
      repository: {id: 999},
      workflow_run: triggerRun,
      ...options.payload,
    },
    ...options.context,
  };
  const defaultPr = {
    number: 42,
    state: 'open',
    draft: false,
    head: {sha: HEAD_A, ref: 'feat/test', repo: {full_name: 'wxyucs/vsag'}},
    base: {ref: 'main', sha: BASE_A, repo: {full_name: 'antgroup/vsag'}},
    ...options.pr,
  };
  const openPrs = options.openPrs ?? [defaultPr];
  const policyObj = options.policy === undefined ? DEFAULT_POLICY : options.policy;
  const intakeJobs = options.intakeJobs ?? [
    {name: 'Record review or draft signal', status: 'completed', conclusion: 'success'},
  ];
  const defaultPrCiRun = {
    id: 8001,
    event: 'pull_request',
    head_sha: HEAD_A,
    head_branch: 'feat/test',
    head_repository: {full_name: 'wxyucs/vsag'},
    status: 'completed',
    conclusion: 'success',
    run_attempt: 1,
    created_at: '2026-12-07T01:00:00Z',
    run_started_at: '2026-12-07T01:00:05Z',
    pull_requests: [{number: 42}],
  };
  const prCiRuns = options.prCiRuns === undefined ? [defaultPrCiRun] : options.prCiRuns;

  const github = {
    paginate: async (fn, params) => {
      if (fn === github.rest.actions.listJobsForWorkflowRun) {
        if (params.run_id === triggerRun.id) {
          if (options.fail === 'intakeJobs' || options.failIntakeJobs) {
            throw (options.error || Object.assign(new Error('intake jobs boom'), {status: 502}));
          }
          return intakeJobs;
        }
        const map = typeof options.runJobs === 'function' ? options.runJobs(params.run_id) : (options.runJobs || {});
        return Array.isArray(map) ? map : (map[params.run_id] || []);
      }
      if (fn === github.rest.repos.listPullRequestsAssociatedWithCommit) {
        if (options.fail === 'associatedPrs') throw (options.error || Object.assign(new Error('assoc boom'), {status: 500}));
        return options.associatedPrs ?? openPrs;
      }
      if (fn === github.rest.pulls.list) {
        if (options.fail === 'pullsList') throw (options.error || Object.assign(new Error('pulls list boom'), {status: 500}));
        if (params.head && options.branchPrs !== undefined) {
          return typeof options.branchPrs === 'function' ? options.branchPrs(params.head) : options.branchPrs;
        }
        return openPrs;
      }
      if (fn === github.rest.pulls.listCommits) {
        return typeof options.prCommits === 'function' ? options.prCommits(params.pull_number) : (options.prCommits ?? []);
      }
      if (fn === github.rest.actions.listWorkflowRuns) {
        if (params.workflow_id === 'pr-ci-review-intake.yml') {
          return options.intakeRuns ?? [];
        }
        return typeof prCiRuns === 'function' ? prCiRuns(params) : prCiRuns;
      }
      if (fn === github.rest.pulls.listReviews) {
        if (options.fail === 'reviews') throw (options.error || Object.assign(new Error('reviews boom'), {status: 502}));
        return typeof options.reviews === 'function' ? options.reviews(params.pull_number) : (options.reviews ?? []);
      }
      if (fn === github.rest.issues.listEventsForTimeline) {
        if (options.fail === 'timeline') throw (options.error || Object.assign(new Error('timeline boom'), {status: 503}));
        return options.timelineEvents ?? [];
      }
      if (fn === github.rest.checks.listForRef) {
        if (options.fail === 'checks') throw (options.error || Object.assign(new Error('checks boom'), {status: 503}));
        if (params.check_name === 'PR CI Emergency Override') return options.overrideChecks ?? [];
        if (params.check_name === 'PR CI Gate') {
          return typeof options.gateChecks === 'function' ? options.gateChecks() : (options.gateChecks ?? []);
        }
        return [];
      }
      throw new Error('Unexpected paginate target');
    },
    rest: {
      repos: {
        listPullRequestsAssociatedWithCommit: async () => ({data: options.associatedPrs ?? openPrs}),
        getCommit: async () => {
          if (options.fail === 'main') throw (options.error || Object.assign(new Error('main boom'), {status: 500}));
          return {data: {sha: 'trusted-main-sha'}};
        },
        getContent: async (args) => {
          assert.equal(args.path, '.github/ci-approval.json');
          assert.equal(args.ref, 'trusted-main-sha');
          if (options.fail === 'policy') throw (options.error || Object.assign(new Error('policy boom'), {status: 404}));
          const raw = options.policyRaw ?? JSON.stringify(policyObj);
          return {
            data: {
              type: 'file',
              encoding: 'base64',
              size: Buffer.byteLength(raw, 'utf8'),
              content: Buffer.from(raw, 'utf8').toString('base64'),
            },
          };
        },
      },
      pulls: {
        list: async () => { throw new Error('pulls.list must use github.paginate'); },
        listCommits: async () => ({data: []}),
        get: async ({pull_number}) => {
          if (typeof options.livePr === 'function') return {data: options.livePr(pull_number)};
          const matched = openPrs.find(p => p.number === pull_number) || defaultPr;
          return {data: {...matched, ...(options.livePr || {})}};
        },
        listReviews: async () => ({data: []}),
      },
      checks: {
        listForRef: async () => ({data: []}),
        create: async (args) => {
          createdChecks.push(args);
          return {data: {id: 9999}};
        },
      },
      issues: {
        listEventsForTimeline: async () => ({data: []}),
        getComment: async () => ({data: options.overrideComment || {}}),
      },
      actions: {
        listWorkflowRuns: async () => { throw new Error('actions.listWorkflowRuns must use github.paginate'); },
        listJobsForWorkflowRun: async () => ({data: {jobs: []}}),
        getWorkflowRun: async ({run_id}) => {
          if (typeof options.getWorkflowRun === 'function') return {data: options.getWorkflowRun(run_id)};
          if (options.workflowRunsById && options.workflowRunsById[run_id]) {
            return {data: options.workflowRunsById[run_id]};
          }
          if (options.overrideRun && Number(options.overrideRun.id) === Number(run_id)) {
            return {data: options.overrideRun};
          }
          return {data: {...defaultPrCiRun, id: run_id, status: 'completed'}};
        },
        reRunWorkflow: async (args) => {
          if (options.failRerun) {
            throw (options.rerunError || Object.assign(new Error('rerun window expired'), {status: 403}));
          }
          reruns.push(args);
          return {};
        },
        cancelWorkflowRun: async (args) => {
          if (options.failCancel) {
            throw (options.cancelError || Object.assign(new Error('cannot cancel completed run'), {status: 409}));
          }
          cancels.push(args);
          return {};
        },
      },
    },
  };

  const core = {
    setOutput: (k, v) => { outputs[k] = v; },
    info: (m) => { infos.push(m); },
    setFailed: (m) => { failures.push(m); },
  };
  const env = {
    DISPATCH_WAIT_MS: '0',
    DISPATCH_MAX_POLLS: '3',
    DISPATCH_RETRY_MS: '0',
    ...options.env,
  };

  await runDispatchFn(github, context, core, Buffer, {env});
  return {outputs, infos, failures, reruns, cancels, createdChecks};
}

function evalConcurrency(eventName, payload = {}, extras = {}) {
  const groupExpr = workflow.match(/^  group: \$\{\{ (.+) \}\}$/m)[1];
  const cancelExpr = workflow.match(/^  cancel-in-progress: \$\{\{ (.+) \}\}$/m)[1];
  const github = {
    repository: extras.repository || 'antgroup/vsag',
    event_name: eventName,
    ref: extras.ref || 'refs/pull/42/merge',
    sha: extras.sha || HEAD_A,
    run_id: extras.run_id || '9001',
    run_attempt: String(extras.run_attempt ?? '1'),
    event: payload,
  };
  const format = (tpl, ...args) => tpl.replace(/\{(\d+)\}/g, (_, i) => String(args[Number(i)]));
  const group = new Function('github', 'format', `return (${groupExpr});`)(github, format);
  const cancelInProgress = Boolean(new Function('github', `return (${cancelExpr});`)(github));
  return {group, cancelInProgress};
}

function evalIntakeJobIf(jobKey, eventName, payload = {}, extras = {}) {
  const jobBlock = intakeWorkflow.split(`  ${jobKey}:\n`)[1].split(/\n  [a-z_-]+:\n/)[0];
  const ifBlock = jobBlock.match(/^    if: >-\n((?:      .*\n)+)/m)[1]
    .split('\n')
    .map(l => l.trim())
    .filter(Boolean)
    .join(' ');
  const github = {
    repository: extras.repository || 'antgroup/vsag',
    event_name: eventName,
    event: payload,
  };
  return Boolean(new Function('github', `return (${ifBlock});`)(github));
}

test('repository .github/ci-approval.json matches schema, rollout settings, and review-intake reviewer IDs', () => {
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
  const intakeIds = [...intakeWorkflow.matchAll(/github\.event\.review\.user\.id == (\d+)/g)]
    .map(m => Number(m[1]))
    .sort((a, b) => a - b);
  for (const id of configIds) {
    assert.ok(
      intakeIds.includes(id),
      `pr-ci-review-intake.yml must include configured required_reviewers ID ${id}`,
    );
  }

  // Enforce mechanical name coupling between pr-ci-review-intake.yml / pr-ci.yml and pr-ci-review-dispatch.yml.
  const intakeWorkflowName = intakeWorkflow.match(/^name:\s*(.+)$/m)[1].trim();
  const prWorkflowName = workflow.match(/^name:\s*(.+)$/m)[1].trim();
  const intakeJobName = intakeWorkflow.split('  intake:\n')[1].match(/^    name:\s*(.+)$/m)[1].trim();
  const supersededJobName = intakeWorkflow.split('  cancel-superseded:\n')[1].match(/^    name:\s*(.+)$/m)[1].trim();
  assert.ok(
    dispatchWorkflow.includes(`workflows: ["${intakeWorkflowName}", "${prWorkflowName}"]`),
    'pr-ci-review-dispatch.yml workflow_run.workflows must match pr-ci-review-intake.yml and pr-ci.yml names',
  );
  assert.ok(
    dispatchCode.includes(`triggerRun.name === '${prWorkflowName}'`),
    'pr-ci-review-dispatch.yml must match pr-ci.yml name verbatim for admission completion reconciliation',
  );
  assert.ok(
    dispatchCode.includes(`j?.name === '${intakeJobName}'`),
    'pr-ci-review-dispatch.yml must match pr-ci-review-intake.yml jobs.intake.name verbatim',
  );
  assert.ok(
    dispatchCode.includes(`j?.name === '${supersededJobName}'`),
    'pr-ci-review-dispatch.yml must match pr-ci-review-intake.yml jobs.cancel-superseded.name verbatim',
  );
});

test('admit, review intake, and review dispatch never check out PR code or use pull_request_target', () => {
  const admitJob = workflow.split('  admit:\n')[1].split('\n  route:\n')[0];
  assert.ok(!admitJob.includes('actions/checkout'));
  assert.ok(!admitCode.includes('require('));
  assert.ok(!admitCode.includes('eval('));
  assert.ok(!workflow.includes('pull_request_target'));

  assert.ok(!intakeWorkflow.includes('actions/checkout'));
  assert.ok(!intakeWorkflow.includes('pull_request_target'));
  assert.match(intakeWorkflow, /^permissions: \{\}$/m);

  assert.ok(!dispatchWorkflow.includes('actions/checkout'));
  assert.ok(!dispatchWorkflow.includes('pull_request_target'));
  assert.ok(!dispatchCode.includes('require('));
  assert.ok(!dispatchCode.includes('eval('));
  assert.match(dispatchWorkflow, /queue: max/);
  assert.match(dispatchWorkflow, /cancel-in-progress: false/);
  assert.match(dispatchWorkflow, /^  checks: write$/m);
  assert.ok(!/checks\.create\([\s\S]*?conclusion:\s*['"]success['"]/.test(dispatchCode),
    'pr-ci-review-dispatch.yml must never create a passing PR CI Gate check run');
});

test('pr-ci.yml triggers only on code-revision pull_request events and uses native per-PR concurrency', () => {
  const header = workflow.split('\npermissions:', 1)[0];
  assert.ok(!header.includes('pull_request_review'), 'pr-ci.yml must not subscribe to pull_request_review');
  assert.ok(!header.includes('ready_for_review'), 'pr-ci.yml must not subscribe to ready_for_review');
  assert.ok(!header.includes('converted_to_draft'), 'pr-ci.yml must not subscribe to converted_to_draft');
  assert.deepEqual(
    evalConcurrency('pull_request', {action: 'synchronize', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_B}}}, {run_attempt: '1'}),
    {group: 'pr-ci-42', cancelInProgress: true},
  );
  assert.deepEqual(
    evalConcurrency('pull_request', {action: 'opened', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}}}, {run_attempt: '1'}),
    {group: 'pr-ci-42', cancelInProgress: true},
  );
  // Reruns (attempt >= 2) on canonical antgroup/vsag:main are scoped per (PR, head_sha)
  // so a stale-head rerun on HEAD_A can never enter pr-ci-42 and cancel a newer push on HEAD_B.
  assert.deepEqual(
    evalConcurrency('pull_request', {action: 'synchronize', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}}}, {run_attempt: '2'}),
    {group: `pr-ci-42-${HEAD_A}`, cancelInProgress: true},
  );
  // Version branches and non-canonical repos retain legacy pr-ci-<PR> cancellation across all attempts.
  assert.deepEqual(
    evalConcurrency('pull_request', {action: 'synchronize', pull_request: {number: 42, base: {ref: '0.18'}, head: {sha: HEAD_A}}}, {run_attempt: '2'}),
    {group: 'pr-ci-42', cancelInProgress: true},
  );
  assert.deepEqual(
    evalConcurrency('pull_request', {action: 'synchronize', pull_request: {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}}}, {repository: 'wxyucs/vsag', run_attempt: '2'}),
    {group: 'pr-ci-42', cancelInProgress: true},
  );
  assert.deepEqual(
    evalConcurrency('workflow_dispatch', {}, {ref: 'refs/heads/main', run_attempt: '1'}),
    {group: 'pr-ci-refs/heads/main-workflow_dispatch', cancelInProgress: true},
  );
  // Non-PR, non-workflow_dispatch workflow_call callers stay isolated without cross-cancellation.
  assert.deepEqual(
    evalConcurrency('workflow_call', {}, {run_id: '7788', run_attempt: '1'}),
    {group: 'pr-ci-call-7788', cancelInProgress: false},
  );

  const communityJob = workflow.split('  community:\n')[1].split('\n  team:\n')[0];
  const teamJob = workflow.split('  team:\n')[1].split('\n  select-checks:\n')[0];
  const selectChecksJob = workflow.split('  select-checks:\n')[1].split('\n  gate:\n')[0];
  const communityWorkflow = fs.readFileSync(path.join(root, '.github/workflows/pr-ci-community.yml'), 'utf8');
  assert.match(communityJob, /pr-ci-exec-community-\{0\}-\{1\}.*head_sha/);
  assert.match(communityJob, /team-linux: \$\{\{ needs\.route\.outputs\.team == 'true' && \(needs\.admit\.outputs\.policy_enforced != 'true' \|\| needs\.route\.outputs\.slot_app_id != ''\) \}\}/);
  assert.match(teamJob, /vsag-team-pr-\{0\}-\{1\}.*head_sha/);
  assert.match(teamJob, /needs\.admit\.outputs\.policy_enforced != 'true' \|\| needs\.route\.outputs\.slot_app_id != ''/);
  assert.match(selectChecksJob, /Recheck live approval before Community CI/);
  assert.match(communityWorkflow, /Recheck live approval before hosted builds/);
});

test('pr-ci-review-intake.yml filters out human reviews, bot comments, and non-main PRs before dispatch', () => {
  const mainPr = {number: 42, base: {ref: 'main'}, head: {sha: HEAD_A}};
  const vBranchPr = {number: 42, base: {ref: '0.18'}, head: {sha: HEAD_A}};

  assert.equal(evalIntakeJobIf('intake', 'pull_request_review', {
    action: 'submitted', pull_request: mainPr, review: {user: {id: BOT_1.id}, state: 'approved'},
  }), true);
  assert.equal(evalIntakeJobIf('intake', 'pull_request_review', {
    action: 'submitted', pull_request: mainPr, review: {user: {id: BOT_2.id}, state: 'changes_requested'},
  }), true);
  assert.equal(evalIntakeJobIf('intake', 'pull_request_review', {
    action: 'dismissed', pull_request: mainPr, review: {user: {id: BOT_1.id}, state: 'dismissed'},
  }), true);
  assert.equal(evalIntakeJobIf('intake', 'pull_request', {action: 'ready_for_review', pull_request: mainPr}), true);
  assert.equal(evalIntakeJobIf('intake', 'pull_request', {action: 'converted_to_draft', pull_request: mainPr}), true);
  assert.equal(evalIntakeJobIf('intake', 'pull_request', {action: 'synchronize', pull_request: mainPr}), false);

  // synchronize pushes run ONLY cancel-superseded (never intake) on canonical main PRs.
  assert.equal(evalIntakeJobIf('cancel-superseded', 'pull_request', {action: 'synchronize', pull_request: mainPr}), true);
  assert.equal(evalIntakeJobIf('cancel-superseded', 'pull_request', {action: 'ready_for_review', pull_request: mainPr}), false);
  assert.equal(evalIntakeJobIf('cancel-superseded', 'pull_request_review', {
    action: 'submitted', pull_request: mainPr, review: {user: {id: BOT_1.id}, state: 'approved'},
  }), false);
  assert.equal(evalIntakeJobIf('cancel-superseded', 'pull_request', {action: 'synchronize', pull_request: vBranchPr}), false);

  // Human Code Owner approval (required to merge) must NOT run either job!
  assert.equal(evalIntakeJobIf('intake', 'pull_request_review', {
    action: 'submitted', pull_request: mainPr, review: {user: {id: 12345}, state: 'approved'},
  }), false);
  assert.equal(evalIntakeJobIf('cancel-superseded', 'pull_request_review', {
    action: 'submitted', pull_request: mainPr, review: {user: {id: 12345}, state: 'approved'},
  }), false);
  // Bot comment-only review must NOT run intake.
  assert.equal(evalIntakeJobIf('intake', 'pull_request_review', {
    action: 'submitted', pull_request: mainPr, review: {user: {id: BOT_1.id}, state: 'commented'},
  }), false);
  // Non-main PR or non-canonical fork must NOT run intake.
  assert.equal(evalIntakeJobIf('intake', 'pull_request_review', {
    action: 'submitted', pull_request: vBranchPr, review: {user: {id: BOT_1.id}, state: 'approved'},
  }), false);
  assert.equal(evalIntakeJobIf('intake', 'pull_request_review', {
    action: 'submitted', pull_request: mainPr, review: {user: {id: BOT_1.id}, state: 'approved'},
  }, {repository: 'wxyucs/vsag'}), false);
});

test('policy disabled or non-pilot PR preserves legacy PR CI behavior', async () => {
  const disabledPR = await runAdmit({
    payload: {action: 'synchronize', before: HEAD_B},
    policy: {...DEFAULT_POLICY, enabled: false},
  });
  assert.equal(disabledPR.outputs.admitted, 'true');
  assert.equal(disabledPR.outputs.policy_enforced, 'false');
  assert.equal(disabledPR.outputs.gate_check, 'PR CI Gate');

  const nonPilot = await runAdmit({
    payload: {action: 'opened'},
    policy: {...DEFAULT_POLICY, pilot_prs: [999]},
  });
  assert.equal(nonPilot.outputs.admitted, 'true');
  assert.equal(nonPilot.outputs.policy_enforced, 'false');
  assert.equal(nonPilot.outputs.gate_check, 'PR CI Gate');
});

test('version branches, other branches, manual dispatches, and unsupported events in admit', async () => {
  const manual = await runAdmit({context: {eventName: 'workflow_dispatch'}, payload: {}});
  assert.equal(manual.outputs.admitted, 'true');
  assert.equal(manual.outputs.core, 'true');
  assert.equal(manual.outputs.gate_check, 'PR CI Gate');

  const vBranch = await runAdmit({
    payload: {action: 'synchronize'},
    eventPR: {number: 42, head: {sha: HEAD_A}, base: {ref: '0.18', sha: BASE_A}},
  });
  assert.equal(vBranch.outputs.admitted, 'true');
  assert.equal(vBranch.outputs.core, 'true');
  assert.equal(vBranch.outputs.gate_check, 'PR CI Gate');

  const otherBranch = await runAdmit({
    payload: {action: 'opened'},
    eventPR: {number: 42, head: {sha: HEAD_A}, base: {ref: 'feature/x', sha: BASE_A}},
  });
  assert.equal(otherBranch.outputs.admitted, 'true');
  assert.equal(otherBranch.outputs.core, 'false');
  assert.equal(otherBranch.outputs.gate_check, 'Docs Gate');

  // Review and draft events are no longer handled directly by pr-ci.yml admit.
  for (const [label, opts] of [
    ['pull_request_review', {context: {eventName: 'pull_request_review'}, payload: {action: 'submitted'}}],
    ['ready_for_review', {payload: {action: 'ready_for_review'}}],
    ['converted_to_draft', {payload: {action: 'converted_to_draft'}}],
  ]) {
    const res = await runAdmit(opts);
    assert.equal(res.outputs.admitted, 'false', label);
    assert.equal(res.outputs.status, 'unsupported_event', label);
    assert.equal(res.outputs.gate_check, 'PR CI Admission', label);
  }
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
    const res = await runAdmit({reviews});
    assert.equal(res.outputs.admitted, 'false', label);
    assert.equal(res.outputs.gate_check, 'PR CI Admission', label);
    assert.equal(res.outputs.revoke_gate, 'false', label);
    assert.equal(res.failures.length, 0, label);
    assert.match(res.summaries[0], new RegExp(`/ci emergency-run ${HEAD_A}`));
  }
});

test('both designated bots approving current SHA admits; old-SHA, dismissed, or changes_requested block until recovered', async () => {
  const dual = await runAdmit({
    reviews: [
      {id: 10, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 11, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
      {id: 12, user: BOT_1, state: 'COMMENTED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:02:00Z'},
      {id: 13, user: BOT_2, state: 'PENDING', commit_id: HEAD_A, submitted_at: null},
    ],
  });
  assert.equal(dual.outputs.admitted, 'true');
  assert.equal(dual.outputs.core, 'true');
  assert.equal(dual.outputs.policy_enforced, 'true');
  assert.equal(dual.outputs.head_sha, HEAD_A);
  assert.equal(dual.outputs.gate_check, 'PR CI Gate');
  assert.equal(dual.outputs.status, 'admitted');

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

test('admit revokes prior passing PR CI Gate when approvals no longer hold (including draft and rerun API error)', async () => {
  const revokedWithPriorPass = await runAdmit({
    runAttempt: 2,
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    gateChecks: [{id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success'}],
  });
  assert.equal(revokedWithPriorPass.outputs.admitted, 'false');
  assert.equal(revokedWithPriorPass.outputs.revoke_gate, 'true');
  assert.equal(revokedWithPriorPass.outputs.gate_check, 'PR CI Gate');
  assert.equal(revokedWithPriorPass.outputs.status, 'revoked');

  // Revocation while PR is a draft must still revoke an existing passing PR CI Gate.
  const revokedWhileDraft = await runAdmit({
    runAttempt: 2,
    pr: {draft: true},
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    gateChecks: [{id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success'}],
  });
  assert.equal(revokedWhileDraft.outputs.admitted, 'false');
  assert.equal(revokedWhileDraft.outputs.revoke_gate, 'true');
  assert.equal(revokedWhileDraft.outputs.gate_check, 'PR CI Gate');

  // Re-run hitting an API or policy error at ANY stage (including early main/policy/PR reads
  // before headVerifiedCurrent, or checks API outage) when a prior passing Gate exists must
  // fail PR CI Gate closed rather than emitting PR CI Admission and leaving the stale green Gate.
  for (const [label, opts] of [
    ['early main API error', {fail: 'main'}],
    ['early policy read error', {fail: 'policy'}],
    ['early malformed policy JSON', {policyRaw: '{'}],
    ['early live PR read error', {fail: 'pr'}],
    ['reviews API error', {fail: 'reviews'}],
    ['checks API error on rerun', {fail: 'checks'}],
  ]) {
    const rerunErrorWithPriorPass = await runAdmit({
      runAttempt: 2,
      gateChecks: [{id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success'}],
      ...opts,
    });
    assert.equal(rerunErrorWithPriorPass.outputs.admitted, 'false', label);
    assert.equal(rerunErrorWithPriorPass.outputs.revoke_gate, 'true', label);
    assert.equal(rerunErrorWithPriorPass.outputs.gate_check, 'PR CI Gate', label);
    assert.equal(rerunErrorWithPriorPass.failures.length, 1, label);
  }

  // Re-run hitting an API error when no prior passing Gate exists fails PR CI Admission (leaving Gate Expected).
  const rerunErrorWithoutPriorPass = await runAdmit({
    runAttempt: 2,
    fail: 'reviews',
    gateChecks: [],
  });
  assert.equal(rerunErrorWithoutPriorPass.outputs.admitted, 'false');
  assert.equal(rerunErrorWithoutPriorPass.outputs.revoke_gate, 'false');
  assert.equal(rerunErrorWithoutPriorPass.outputs.gate_check, 'PR CI Admission');
  assert.equal(rerunErrorWithoutPriorPass.failures.length, 1);
});

test('draft, closed, retargeted, stale-head, and advancing-main lifecycle cases in admit', async () => {
  const dualReviews = [
    {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
    {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
  ];

  const draft = await runAdmit({reviews: dualReviews, pr: {draft: true}});
  assert.equal(draft.outputs.admitted, 'false');
  assert.equal(draft.outputs.status, 'draft');
  assert.equal(draft.outputs.gate_check, 'PR CI Admission');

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

  const mainAdvanced = await runAdmit({
    reviews: dualReviews,
    runAttempt: 2,
    pr: {base: {ref: 'main', sha: BASE_B, repo: {full_name: 'antgroup/vsag'}}},
  });
  assert.equal(mainAdvanced.outputs.admitted, 'true');
});

test('verified administrator emergency override admits; tampered or superseded overrides are rejected', async () => {
  const fixture = makeOverrideFixture();
  const admitted = await runAdmit({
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

  const spoofedRun = await runAdmit({
    runAttempt: 2,
    reviews: [],
    overrideChecks: [fixture.check],
    overrideRun: {...fixture.run, head_branch: 'feature/evil', event: 'pull_request'},
    overrideComment: fixture.comment,
  });
  assert.equal(spoofedRun.outputs.admitted, 'false');

  const rerunOverride = await runAdmit({
    runAttempt: 2,
    reviews: [],
    overrideChecks: [fixture.check],
    overrideRun: {...fixture.run, run_attempt: 2},
    overrideComment: fixture.comment,
  });
  assert.equal(rerunOverride.outputs.admitted, 'false');

  const shiftedGrantedAt = await runAdmit({
    runAttempt: 2,
    reviews: [],
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: {...fixture.comment, created_at: '2026-12-07T01:00:00Z'},
  });
  assert.equal(shiftedGrantedAt.outputs.admitted, 'false');

  const dismissalTimeline = [
    {event: 'review_dismissed', created_at: '2026-12-07T02:30:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
  ];
  const newerOverride = makeOverrideFixture({
    payload: {grantedAt: '2026-12-07T03:00:00.000Z'},
  });

  const rerunAfterDismissalOldOverride = await runAdmit({
    runAttempt: 2,
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: dismissalTimeline,
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: fixture.comment,
  });
  assert.equal(rerunAfterDismissalOldOverride.outputs.admitted, 'false');

  const rerunAfterDismissalNewOverride = await runAdmit({
    runAttempt: 2,
    reviews: [{id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'}],
    timelineEvents: dismissalTimeline,
    overrideChecks: [newerOverride.check],
    overrideRun: newerOverride.run,
    overrideComment: newerOverride.comment,
  });
  assert.equal(rerunAfterDismissalNewOverride.outputs.admitted, 'true');

  const missingDismissalTimeline = await runAdmit({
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

  const blockedAfterOverride = await runAdmit({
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

test('review dispatcher leaves non-pilot, disabled, skipped-intake, and action_required PRs untouched', async () => {
  // Skipped intake job (e.g. human Code Owner approval or bot COMMENTED) must not touch PR CI.
  const skipped = await runDispatch({
    intakeJobs: [{name: 'Record review or draft signal', status: 'completed', conclusion: 'skipped'}],
  });
  assert.equal(skipped.outputs.status, 'skipped_intake');
  assert.equal(skipped.reruns.length, 0);
  assert.equal(skipped.cancels.length, 0);

  // Policy disabled leaves PR CI untouched.
  const disabled = await runDispatch({
    policy: {...DEFAULT_POLICY, enabled: false},
  });
  assert.equal(disabled.outputs.status, 'policy_disabled');
  assert.equal(disabled.reruns.length, 0);
  assert.equal(disabled.cancels.length, 0);

  // Non-pilot PR (regression test for #3642 merge-box reset) leaves PR CI untouched.
  const nonPilot = await runDispatch({
    policy: {...DEFAULT_POLICY, pilot_prs: [999]},
  });
  assert.equal(nonPilot.outputs.status, 'non_pilot');
  assert.equal(nonPilot.reruns.length, 0);
  assert.equal(nonPilot.cancels.length, 0);

  // Outside-collaborator fork PR awaiting maintainer workflow approval (action_required) is never re-run.
  const actionRequired = await runDispatch({
    reviews: [
      {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    prCiRuns: [{
      id: 8002, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'outsider/vsag'},
      status: 'completed', conclusion: 'action_required', run_attempt: 1, pull_requests: [],
    }],
    pr: {head: {sha: HEAD_A, ref: 'feat/test', repo: {full_name: 'outsider/vsag'}}},
  });
  assert.equal(actionRequired.outputs.status, 'action_required');
  assert.equal(actionRequired.reruns.length, 0);
  assert.equal(actionRequired.cancels.length, 0);
});

test('review dispatcher re-runs existing pull_request PR CI run upon dual approval and deduplicates active/passed runs', async () => {
  const dualReviews = [
    {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
    {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
  ];

  // 1 of 2 approvals does nothing.
  const waiting = await runDispatch({
    reviews: [dualReviews[0]],
  });
  assert.equal(waiting.outputs.status, 'waiting_approval');
  assert.equal(waiting.reruns.length, 0);
  assert.equal(waiting.cancels.length, 0);

  // 2 of 2 approvals re-runs the completed attempt-1 pull_request PR CI run.
  const admitted = await runDispatch({
    reviews: dualReviews,
  });
  assert.equal(admitted.outputs.status, 'dispatched_rerun');
  assert.equal(admitted.outputs.action_taken, 'rerun');
  assert.equal(admitted.reruns.length, 1);
  assert.equal(admitted.reruns[0].run_id, 8001);

  // Candidate selection prefers an explicit pull_requests match over a newer empty-pull_requests run.
  const explicitBeatsEmpty = await runDispatch({
    reviews: dualReviews,
    prCiRuns: [
      {
        id: 8009, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
        head_repository: {full_name: 'wxyucs/vsag'},
        status: 'completed', conclusion: 'success', run_attempt: 1, pull_requests: [{number: 42}],
      },
      {
        id: 8015, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
        head_repository: {full_name: 'wxyucs/vsag'},
        status: 'completed', conclusion: 'success', run_attempt: 1, pull_requests: [],
      },
    ],
  });
  assert.equal(explicitBeatsEmpty.outputs.status, 'dispatched_rerun');
  assert.equal(explicitBeatsEmpty.reruns.length, 1);
  assert.equal(explicitBeatsEmpty.reruns[0].run_id, 8009);

  // Fork PR with pull_requests: [] matches by head_branch + head_repository and ignores mismatched forks.
  const forkMatched = await runDispatch({
    reviews: dualReviews,
    prCiRuns: [
      {
        id: 8010, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
        head_repository: {full_name: 'other-fork/vsag'},
        status: 'completed', conclusion: 'success', run_attempt: 1, pull_requests: [],
      },
      {
        id: 8011, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
        head_repository: {full_name: 'wxyucs/vsag'},
        status: 'completed', conclusion: 'success', run_attempt: 1, pull_requests: [],
      },
    ],
  });
  assert.equal(forkMatched.outputs.status, 'dispatched_rerun');
  assert.equal(forkMatched.reruns.length, 1);
  assert.equal(forkMatched.reruns[0].run_id, 8011);

  // Ambiguous fork-run fallback (same fork repo+branch+SHA shared by another open PR targeting
  // e.g. 0.18, or another PR associated with the commit) MUST NOT re-run the ambiguous run:
  // on revocation it falls back directly to publishRevokedGateCheck (conclusion: 'failure'),
  // and on dual approval it refuses to re-run the ambiguous run.
  const ambiguousForkRevocation = await runDispatch({
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    branchPrs: [
      {number: 42, state: 'open', head: {sha: HEAD_A}, base: {ref: 'main'}},
      {number: 43, state: 'open', head: {sha: HEAD_A}, base: {ref: '0.18'}},
    ],
    prCiRuns: [{
      id: 8012, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'completed', conclusion: 'success', run_attempt: 1, pull_requests: [],
    }],
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(ambiguousForkRevocation.outputs.status, 'revoked_gate_check');
  assert.equal(ambiguousForkRevocation.reruns.length, 0);
  assert.equal(ambiguousForkRevocation.createdChecks.length, 1);
  assert.equal(ambiguousForkRevocation.createdChecks[0].name, 'PR CI Gate');
  assert.equal(ambiguousForkRevocation.createdChecks[0].conclusion, 'failure');

  const ambiguousForkApproval = await runDispatch({
    reviews: dualReviews,
    branchPrs: [
      {number: 42, state: 'open', head: {sha: HEAD_A}, base: {ref: 'main'}},
      {number: 43, state: 'open', head: {sha: HEAD_A}, base: {ref: '0.18'}},
    ],
    prCiRuns: [{
      id: 8013, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'completed', conclusion: 'success', run_attempt: 1, pull_requests: [],
    }],
  });
  assert.equal(ambiguousForkApproval.outputs.status, 'no_pr_ci_run');
  assert.equal(ambiguousForkApproval.reruns.length, 0);

  const ambiguousCommitAssocRevocation = await runDispatch({
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    associatedPrs: [
      {number: 42, state: 'open', head: {sha: HEAD_A}, base: {ref: 'main'}},
      {number: 44, state: 'closed', head: {sha: HEAD_A}, base: {ref: '0.18'}},
    ],
    prCiRuns: [{
      id: 8014, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'completed', conclusion: 'success', run_attempt: 1, pull_requests: [],
    }],
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(ambiguousCommitAssocRevocation.outputs.status, 'revoked_gate_check');
  assert.equal(ambiguousCommitAssocRevocation.reruns.length, 0);
  assert.equal(ambiguousCommitAssocRevocation.createdChecks.length, 1);
  assert.equal(ambiguousCommitAssocRevocation.createdChecks[0].conclusion, 'failure');

  // If a push advances PR head from HEAD_A to HEAD_B between evaluatePrState and reRunWorkflow,
  // the pre-rerun freshness check aborts instead of launching a stale rerun.
  let prReadCount = 0;
  const staleBeforeRerun = await runDispatch({
    reviews: dualReviews,
    livePr: () => {
      prReadCount += 1;
      return {
        number: 42, state: 'open', draft: false,
        head: {sha: prReadCount === 1 ? HEAD_A : HEAD_B, ref: 'feat/test', repo: {full_name: 'wxyucs/vsag'}},
        base: {ref: 'main', sha: BASE_A, repo: {full_name: 'antgroup/vsag'}},
      };
    },
  });
  assert.equal(staleBeforeRerun.outputs.status, 'stale_or_closed');
  assert.equal(staleBeforeRerun.reruns.length, 0);
  assert.ok(prReadCount >= 2);

  // If attempt 1 admit-only run is still in_progress when 2nd bot approves, wait for it to finish then re-run.
  let waitPoll = 0;
  const waitedAttempt1 = await runDispatch({
    reviews: dualReviews,
    prCiRuns: [{
      id: 8012, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', conclusion: null, run_attempt: 1, pull_requests: [{number: 42}],
    }],
    runJobs: {
      8012: [{name: 'Check PR CI admission', status: 'in_progress', conclusion: null}],
    },
    getWorkflowRun: () => {
      waitPoll += 1;
      return {id: 8012, status: waitPoll === 1 ? 'in_progress' : 'completed', run_attempt: 1};
    },
  });
  assert.equal(waitedAttempt1.outputs.status, 'dispatched_rerun');
  assert.equal(waitedAttempt1.reruns.length, 1);
  assert.equal(waitedAttempt1.reruns[0].run_id, 8012);
  assert.ok(waitPoll >= 2);

  // If attempt 1 starts in admission and then becomes admitted (Select checks starts) while
  // waiting, stop waiting and return already_running without timing out or cancelling healthy CI.
  let admitPoll = 0;
  const attempt1BecameAdmitted = await runDispatch({
    reviews: dualReviews,
    prCiRuns: [{
      id: 8014, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', conclusion: null, run_attempt: 1, pull_requests: [{number: 42}],
    }],
    runJobs: () => {
      admitPoll += 1;
      return admitPoll === 1
        ? [{name: 'Check PR CI admission', status: 'in_progress', conclusion: null}]
        : [
            {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
            {name: 'Select checks', status: 'in_progress', conclusion: null},
          ];
    },
    getWorkflowRun: () => ({id: 8014, status: 'in_progress', run_attempt: 1}),
  });
  assert.equal(attempt1BecameAdmitted.outputs.status, 'already_running');
  assert.equal(attempt1BecameAdmitted.reruns.length, 0);
  assert.equal(attempt1BecameAdmitted.cancels.length, 0);
  assert.ok(admitPoll >= 2);

  // Manual rerun (attempt >= 2) still in admission with NO admitted downstream jobs yet is NOT
  // blindly deduplicated: if it finishes as PR CI Admission-only, dispatcher re-runs it so the
  // approval signal is never dropped.
  let manualRerunPoll = 0;
  const manualRerunUnadmitted = await runDispatch({
    reviews: dualReviews,
    prCiRuns: [{
      id: 8013, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', conclusion: null, run_attempt: 2, pull_requests: [{number: 42}],
    }],
    runJobs: {
      8013: [{name: 'Check PR CI admission', status: 'in_progress', conclusion: null}],
    },
    getWorkflowRun: () => {
      manualRerunPoll += 1;
      return {id: 8013, status: manualRerunPoll === 1 ? 'in_progress' : 'completed', run_attempt: 2};
    },
  });
  assert.equal(manualRerunUnadmitted.outputs.status, 'dispatched_rerun');
  assert.equal(manualRerunUnadmitted.reruns.length, 1);
  assert.equal(manualRerunUnadmitted.reruns[0].run_id, 8013);
  assert.equal(manualRerunUnadmitted.cancels.length, 0);

  // Duplicate review while an admitted attempt >= 2 already has downstream CI jobs does not cancel or re-run.
  const alreadyRunning = await runDispatch({
    reviews: dualReviews,
    prCiRuns: [{
      id: 8013, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', conclusion: null, run_attempt: 2, pull_requests: [{number: 42}],
    }],
    runJobs: {
      8013: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'in_progress', conclusion: null},
      ],
    },
  });
  assert.equal(alreadyRunning.outputs.status, 'already_running');
  assert.equal(alreadyRunning.reruns.length, 0);
  assert.equal(alreadyRunning.cancels.length, 0);

  // Duplicate review after PR CI Gate already succeeded does not touch PR CI.
  const alreadyPassed = await runDispatch({
    reviews: dualReviews,
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(alreadyPassed.outputs.status, 'already_passed');
  assert.equal(alreadyPassed.reruns.length, 0);
  assert.equal(alreadyPassed.cancels.length, 0);

  // Stale review predating an existing real CI test failure does not auto-rerun.
  const staleAfterFailure = await runDispatch({
    reviews: dualReviews,
    triggerRun: {created_at: '2026-12-07T01:02:00Z'},
    gateChecks: [{
      id: 21, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'failure',
      started_at: '2026-12-07T01:20:00Z',
    }],
    runJobs: {
      8001: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'completed', conclusion: 'success'},
        {name: 'PR CI Gate', status: 'completed', conclusion: 'failure'},
      ],
    },
  });
  assert.equal(staleAfterFailure.outputs.status, 'stale_review_after_failure');
  assert.equal(staleAfterFailure.reruns.length, 0);
});

test('review dispatcher cancels active CI on revocation/draft, revokes passing Gate, and recovers on re-approval', async () => {
  // Revocation while admitted CI is running cancels the active PR CI run.
  const cancelActive = await runDispatch({
    reviews: [
      {id: 1, user: BOT_1, state: 'CHANGES_REQUESTED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:10:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    prCiRuns: [{
      id: 8020, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', conclusion: null, run_attempt: 2, pull_requests: [{number: 42}],
    }],
    runJobs: {
      8020: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'in_progress', conclusion: null},
      ],
    },
  });
  assert.equal(cancelActive.outputs.status, 'cancelled_run');
  assert.equal(cancelActive.cancels.length, 1);
  assert.equal(cancelActive.cancels[0].run_id, 8020);
  assert.equal(cancelActive.reruns.length, 0);

  // Converted to draft while admitted CI is running cancels the active PR CI run.
  const cancelDraft = await runDispatch({
    triggerRun: {event: 'pull_request'},
    livePr: {draft: true},
    reviews: [
      {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    prCiRuns: [{
      id: 8021, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', conclusion: null, run_attempt: 2, pull_requests: [{number: 42}],
    }],
    runJobs: {
      8021: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Team / Acquire Team CI slot', status: 'in_progress', conclusion: null},
      ],
    },
  });
  assert.equal(cancelDraft.outputs.status, 'cancelled_run');
  assert.equal(cancelDraft.cancels.length, 1);
  assert.equal(cancelDraft.cancels[0].run_id, 8021);

  // Revocation after PR CI Gate already passed re-runs PR CI so admit fails PR CI Gate.
  const revokePassed = await runDispatch({
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    timelineEvents: [
      {event: 'review_dismissed', created_at: '2026-12-07T02:00:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
    ],
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(revokePassed.outputs.status, 'revoked_gate');
  assert.equal(revokePassed.reruns.length, 1);
  assert.equal(revokePassed.reruns[0].run_id, 8001);

  // Post-revocation re-approval recovers even after a revocation-only failed PR CI Gate.
  const recoverAfterRevocation = await runDispatch({
    triggerRun: {created_at: '2026-12-07T02:01:00Z'},
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
      {id: 3, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T02:01:00Z'},
    ],
    timelineEvents: [
      {event: 'review_dismissed', created_at: '2026-12-07T02:00:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
    ],
    gateChecks: [
      {
        id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
        completed_at: '2026-12-07T01:30:00Z',
      },
      {
        id: 21, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'failure',
        started_at: '2026-12-07T02:01:05Z',
      },
    ],
    runJobs: {
      8001: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'completed', conclusion: 'skipped'},
        {name: 'PR CI Gate', status: 'completed', conclusion: 'failure'},
      ],
    },
  });
  assert.equal(recoverAfterRevocation.outputs.status, 'dispatched_rerun');
  assert.equal(recoverAfterRevocation.reruns.length, 1);
  assert.equal(recoverAfterRevocation.reruns[0].run_id, 8001);

  // ready_for_review with a verified emergency override dispatches re-run cleanly.
  const fixture = makeOverrideFixture();
  const readyWithOverride = await runDispatch({
    triggerRun: {event: 'pull_request'},
    reviews: [],
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: fixture.comment,
  });
  assert.equal(readyWithOverride.outputs.status, 'dispatched_rerun');
  assert.equal(readyWithOverride.reruns.length, 1);

  // API error during dispatch fails closed without false reruns when no prior Gate passed.
  const apiError = await runDispatch({fail: 'reviews'});
  assert.equal(apiError.outputs.status, 'error');
  assert.equal(apiError.failures.length, 1);
  assert.equal(apiError.reruns.length, 0);

  // Dismissal revocation when no override exists MUST still revoke a passing Gate even if the
  // PR timeline API fails or has not yet recorded the review_dismissed event.
  for (const [label, extra] of [
    ['missing timeline event', {timelineEvents: []}],
    ['timeline API error', {fail: 'timeline'}],
  ]) {
    const revokeNoTimeline = await runDispatch({
      reviews: [
        {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
        {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
      ],
      gateChecks: [{
        id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
        completed_at: '2026-12-07T01:30:00Z',
      }],
      ...extra,
    });
    assert.equal(revokeNoTimeline.outputs.status, 'revoked_gate', label);
    assert.equal(revokeNoTimeline.failures.length, 0, label);
    assert.equal(revokeNoTimeline.reruns.length, 1, label);
    assert.equal(revokeNoTimeline.reruns[0].run_id, 8001, label);
  }

  // Dismissal revocation when an override check DOES exist and timeline fails must STILL
  // invalidate the passing Gate (fail closed) rather than aborting revocation.
  const revokeOverrideTimelineFail = await runDispatch({
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    fail: 'timeline',
    overrideChecks: [fixture.check],
    overrideRun: fixture.run,
    overrideComment: fixture.comment,
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(revokeOverrideTimelineFail.outputs.status, 'revoked_gate');
  assert.equal(revokeOverrideTimelineFail.reruns.length, 1);
  assert.equal(revokeOverrideTimelineFail.reruns[0].run_id, 8001);

  // Early dispatcher failures (before the per-PR loop: pulls.list, resolve main, read/parse policy)
  // MUST still invalidate an existing passing PR CI Gate by re-running PR CI, while avoiding false
  // reruns when no prior PR CI Gate passed.
  for (const [label, opts] of [
    ['early pulls.list error', {fail: 'pullsList'}],
    ['early main API error', {fail: 'main'}],
    ['early policy read error', {fail: 'policy'}],
    ['early malformed policy JSON', {policyRaw: '{'}],
  ]) {
    const withPriorGate = await runDispatch({
      gateChecks: [{
        id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
        completed_at: '2026-12-07T01:30:00Z',
      }],
      ...opts,
    });
    assert.equal(withPriorGate.outputs.status, 'error', label);
    assert.equal(withPriorGate.failures.length, 1, label);
    assert.equal(withPriorGate.reruns.length, 1, `${label} must re-run PR CI to invalidate passing Gate`);
    assert.equal(withPriorGate.reruns[0].run_id, 8001, label);

    const withoutPriorGate = await runDispatch({
      gateChecks: [],
      ...opts,
    });
    assert.equal(withoutPriorGate.outputs.status, 'error', label);
    assert.equal(withoutPriorGate.failures.length, 1, label);
    assert.equal(withoutPriorGate.reruns.length, 0, `${label} must not blindly rerun without prior Gate`);
  }

  // Early pulls.list error when multiple PR CI runs exist at HEAD_A (e.g. main + 0.18 fork PRs)
  // must fail PR CI Gate closed via checks.create rather than blindly re-running an arbitrary run.
  const earlyPullsListAmbiguous = await runDispatch({
    fail: 'pullsList',
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
    prCiRuns: [
      {
        id: 8020, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
        head_repository: {full_name: 'wxyucs/vsag'},
        status: 'completed', conclusion: 'success', run_attempt: 1, pull_requests: [],
      },
      {
        id: 8021, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
        head_repository: {full_name: 'wxyucs/vsag'},
        status: 'completed', conclusion: 'success', run_attempt: 1, pull_requests: [],
      },
    ],
  });
  assert.equal(earlyPullsListAmbiguous.outputs.status, 'error');
  assert.equal(earlyPullsListAmbiguous.reruns.length, 0);
  assert.equal(earlyPullsListAmbiguous.createdChecks.length, 1);
  assert.equal(earlyPullsListAmbiguous.createdChecks[0].name, 'PR CI Gate');
  assert.equal(earlyPullsListAmbiguous.createdChecks[0].conclusion, 'failure');

  // Expired (>30-day) workflow run where GitHub rejects actions.reRunWorkflow MUST still
  // revoke a previously passing PR CI Gate by publishing a failing PR CI Gate Check Run directly.
  const revokeExpiredRerun = await runDispatch({
    failRerun: true,
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(revokeExpiredRerun.outputs.status, 'revoked_gate_check');
  assert.equal(revokeExpiredRerun.outputs.action_taken, 'create_failed_gate');
  assert.equal(revokeExpiredRerun.failures.length, 0);
  assert.equal(revokeExpiredRerun.reruns.length, 0);
  assert.equal(revokeExpiredRerun.createdChecks.length, 1);
  assert.equal(revokeExpiredRerun.createdChecks[0].name, 'PR CI Gate');
  assert.equal(revokeExpiredRerun.createdChecks[0].head_sha, HEAD_A);
  assert.equal(revokeExpiredRerun.createdChecks[0].status, 'completed');
  assert.equal(revokeExpiredRerun.createdChecks[0].conclusion, 'failure');

  // Missing/deleted pull_request PR CI run with an existing passing PR CI Gate also falls back
  // to publishing a failing PR CI Gate Check Run on dismissal.
  const revokeMissingRun = await runDispatch({
    prCiRuns: [],
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(revokeMissingRun.outputs.status, 'revoked_gate_check');
  assert.equal(revokeMissingRun.createdChecks.length, 1);
  assert.equal(revokeMissingRun.createdChecks[0].conclusion, 'failure');

  // Early dispatcher failure on an expired (>30-day) PR where reRunWorkflow is rejected falls
  // back to publishing a failing PR CI Gate Check Run before failing Dispatch.
  const earlyFailExpiredRerun = await runDispatch({
    fail: 'policy',
    failRerun: true,
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(earlyFailExpiredRerun.outputs.status, 'error');
  assert.equal(earlyFailExpiredRerun.failures.length, 1);
  assert.equal(earlyFailExpiredRerun.reruns.length, 0);
  assert.equal(earlyFailExpiredRerun.createdChecks.length, 1);
  assert.equal(earlyFailExpiredRerun.createdChecks[0].name, 'PR CI Gate');
  assert.equal(earlyFailExpiredRerun.createdChecks[0].conclusion, 'failure');

  // Reviews API outage while a prior passing PR CI Gate exists still re-runs PR CI to fail Gate closed.
  const reviewsFailWithPriorGate = await runDispatch({
    fail: 'reviews',
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(reviewsFailWithPriorGate.outputs.status, 'error');
  assert.equal(reviewsFailWithPriorGate.failures.length, 1);
  assert.equal(reviewsFailWithPriorGate.reruns.length, 1);
  assert.equal(reviewsFailWithPriorGate.reruns[0].run_id, 8001);

  // Intake job-inspection outage (listJobsForWorkflowRun fails after retries) reconciles live
  // PR state directly: revokes Gate when approval was dismissed, leaves Gate untouched when both
  // bots still hold approvals (e.g. human approval during outage), and fails closed if API stays down.
  const intakeJobsFailRevoked = await runDispatch({
    failIntakeJobs: true,
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(intakeJobsFailRevoked.outputs.status, 'revoked_gate');
  assert.equal(intakeJobsFailRevoked.reruns.length, 1);
  assert.equal(intakeJobsFailRevoked.reruns[0].run_id, 8001);

  const intakeJobsFailStillApproved = await runDispatch({
    failIntakeJobs: true,
    reviews: [
      {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(intakeJobsFailStillApproved.outputs.status, 'already_passed');
  assert.equal(intakeJobsFailStillApproved.reruns.length, 0);
  assert.equal(intakeJobsFailStillApproved.createdChecks.length, 0);

  const intakeJobsAndPolicyFail = await runDispatch({
    failIntakeJobs: true,
    fail: 'policy',
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(intakeJobsAndPolicyFail.outputs.status, 'error');
  assert.equal(intakeJobsAndPolicyFail.reruns.length, 1);

  // If attempt 1 stays queued/unadmitted past the polling window (no prior passing Gate),
  // review dispatch defers cleanly without throwing/cancelling; when attempt 1 later finishes
  // with PR CI Admission, PR CI workflow_run completion automatically re-dispatches full CI.
  const dualApproved = [
    {id: 1, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
    {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
  ];
  const deferredToCompletion = await runDispatch({
    reviews: dualApproved,
    prCiRuns: [{
      id: 8030, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', conclusion: null, run_attempt: 1, pull_requests: [{number: 42}],
    }],
    runJobs: {
      8030: [{name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
             {name: 'PR CI Admission', status: 'queued', conclusion: null}],
    },
    getWorkflowRun: () => ({id: 8030, status: 'in_progress', run_attempt: 1}),
    env: {DISPATCH_WAIT_MS: '0', DISPATCH_MAX_POLLS: '1'},
  });
  assert.equal(deferredToCompletion.outputs.status, 'deferred_to_run_completion');
  assert.equal(deferredToCompletion.failures.length, 0);
  assert.equal(deferredToCompletion.cancels.length, 0);
  assert.equal(deferredToCompletion.reruns.length, 0);

  const prCiAdmissionCompleted = await runDispatch({
    triggerRun: {id: 8030, name: 'PR CI', event: 'pull_request', head_sha: HEAD_A, conclusion: 'success'},
    intakeJobs: [
      {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
      {name: 'Select checks', status: 'completed', conclusion: 'skipped'},
      {name: 'PR CI Admission', status: 'completed', conclusion: 'success'},
    ],
    reviews: dualApproved,
    prCiRuns: [{
      id: 8030, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'completed', conclusion: 'success', run_attempt: 1, pull_requests: [{number: 42}],
    }],
  });
  assert.equal(prCiAdmissionCompleted.outputs.status, 'dispatched_rerun');
  assert.equal(prCiAdmissionCompleted.reruns.length, 1);
  assert.equal(prCiAdmissionCompleted.reruns[0].run_id, 8030);

  // Completed full PR CI runs (passing OR normal test failure) are ignored by PR CI workflow_run completion.
  for (const [label, conclusion] of [['full passing CI', 'success'], ['normal test failure', 'failure']]) {
    const prCiFullCompleted = await runDispatch({
      triggerRun: {id: 8031, name: 'PR CI', event: 'pull_request', head_sha: HEAD_A, conclusion},
      intakeJobs: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'completed', conclusion: 'success'},
        {name: 'PR CI Gate', status: 'completed', conclusion},
      ],
      reviews: dualApproved,
    });
    assert.equal(prCiFullCompleted.outputs.status, 'skipped_non_admission_pr_ci', label);
    assert.equal(prCiFullCompleted.reruns.length, 0, label);
    assert.equal(prCiFullCompleted.cancels.length, 0, label);
  }

  // Deferred cancelled PR CI run (e.g. cancelled by revocation, then re-approved while teardown
  // exceeded 90s) resumes automatically upon completion with conclusion=cancelled or failure+cancelled job.
  for (const [label, conclusion, extraJobs] of [
    ['cancelled run conclusion', 'cancelled', [{name: 'Community / Docs', status: 'completed', conclusion: 'cancelled'}]],
    ['failure conclusion with cancelled job', 'failure', [
      {name: 'Community / Docs', status: 'completed', conclusion: 'cancelled'},
      {name: 'PR CI Gate', status: 'completed', conclusion: 'failure'},
    ]],
  ]) {
    const recoveredCancelled = await runDispatch({
      triggerRun: {
        id: 8032, name: 'PR CI', event: 'pull_request', head_sha: HEAD_A, conclusion,
        created_at: '2026-12-07T01:05:00Z', run_started_at: '2026-12-07T01:05:05Z',
      },
      intakeJobs: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success', completed_at: '2026-12-07T01:05:10Z'},
        {name: 'Select checks', status: 'completed', conclusion: 'success'},
        ...extraJobs,
      ],
      reviews: [
        {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
        {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
        {id: 3, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T02:01:00Z'},
      ],
      timelineEvents: [
        {event: 'review_dismissed', created_at: '2026-12-07T02:00:00Z', dismissed_review: {review_id: 1, state: 'approved'}},
      ],
      prCiRuns: [{
        id: 8032, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
        head_repository: {full_name: 'wxyucs/vsag'},
        status: 'completed', conclusion, run_attempt: 2, pull_requests: [{number: 42}],
      }],
    });
    assert.equal(recoveredCancelled.outputs.status, 'dispatched_rerun', label);
    assert.equal(recoveredCancelled.reruns.length, 1, label);
    assert.equal(recoveredCancelled.reruns[0].run_id, 8032, label);
  }

  // Manual human cancel with NO PR-bound recovery signal (no revocation predating the run,
  // no newer designated-bot approval, override, or ready_for_review on PR #42) does NOT
  // auto-restart, even if unrelated PRs/pushes produced newer pr-ci-review-intake.yml runs at HEAD_A.
  const manualCancelIgnored = await runDispatch({
    triggerRun: {
      id: 8033, name: 'PR CI', event: 'pull_request', head_sha: HEAD_A, conclusion: 'cancelled',
      created_at: '2026-12-07T03:00:00Z', run_started_at: '2026-12-07T03:00:05Z',
    },
    intakeJobs: [
      {name: 'Check PR CI admission', status: 'completed', conclusion: 'success', completed_at: '2026-12-07T03:00:10Z'},
      {name: 'Community / Docs', status: 'completed', conclusion: 'cancelled'},
    ],
    reviews: dualApproved,
    intakeRuns: [{id: 5009, conclusion: 'success', created_at: '2026-12-07T03:05:00Z'}],
    prCiRuns: [{
      id: 8033, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'completed', conclusion: 'cancelled', run_attempt: 2, pull_requests: [{number: 42}],
    }],
  });
  assert.equal(manualCancelIgnored.outputs.status, 'skipped_manual_cancel');
  assert.equal(manualCancelIgnored.reruns.length, 0);

  // Cancelled PR CI run DOES auto-recover when PR #42 itself has a newer ready_for_review
  // timeline event after the cancelled run started (e.g. converted_to_draft then ready_for_review
  // while teardown exceeded 90s).
  const recoveredViaReadyForReview = await runDispatch({
    triggerRun: {
      id: 8034, name: 'PR CI', event: 'pull_request', head_sha: HEAD_A, conclusion: 'cancelled',
      created_at: '2026-12-07T03:00:00Z', run_started_at: '2026-12-07T03:00:05Z',
    },
    intakeJobs: [
      {name: 'Check PR CI admission', status: 'completed', conclusion: 'success', completed_at: '2026-12-07T03:00:10Z'},
      {name: 'Community / Docs', status: 'completed', conclusion: 'cancelled'},
    ],
    reviews: dualApproved,
    timelineEvents: [
      {event: 'converted_to_draft', created_at: '2026-12-07T03:01:00Z'},
      {event: 'ready_for_review', created_at: '2026-12-07T03:02:00Z'},
    ],
    prCiRuns: [{
      id: 8034, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'completed', conclusion: 'cancelled', run_attempt: 2, pull_requests: [{number: 42}],
    }],
  });
  assert.equal(recoveredViaReadyForReview.outputs.status, 'dispatched_rerun');
  assert.equal(recoveredViaReadyForReview.reruns.length, 1);
  assert.equal(recoveredViaReadyForReview.reruns[0].run_id, 8034);

  // Cancelled during admission (admitJob.conclusion === 'cancelled') must use started_at /
  // run_started_at rather than admitJob.completed_at (the cancellation end time) so a
  // revocation-then-reapproval sequence during cancellation/teardown still auto-recovers.
  const cancelledDuringAdmission = await runDispatch({
    triggerRun: {
      id: 8037, name: 'PR CI', event: 'pull_request', head_sha: HEAD_A, conclusion: 'cancelled',
      created_at: '2026-12-07T02:00:00Z', run_started_at: '2026-12-07T02:00:02Z',
    },
    intakeJobs: [{
      name: 'Check PR CI admission', status: 'completed', conclusion: 'cancelled',
      started_at: '2026-12-07T02:00:02Z', completed_at: '2026-12-07T02:00:20Z',
    }],
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
      {id: 3, user: BOT_1, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T02:00:10Z'},
    ],
    timelineEvents: [
      {event: 'review_dismissed', created_at: '2026-12-07T02:00:05Z', dismissed_review: {review_id: 1, state: 'approved'}},
    ],
    prCiRuns: [{
      id: 8037, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'completed', conclusion: 'cancelled', run_attempt: 2, pull_requests: [{number: 42}],
    }],
  });
  assert.equal(cancelledDuringAdmission.outputs.status, 'dispatched_rerun');
  assert.equal(cancelledDuringAdmission.reruns.length, 1);
  assert.equal(cancelledDuringAdmission.reruns[0].run_id, 8037);

  // Completed PR CI run for one PR must NOT touch a different PR's run at the same HEAD_A.
  const otherPrRunUntouched = await runDispatch({
    triggerRun: {
      id: 8035, name: 'PR CI', event: 'pull_request', head_sha: HEAD_A, conclusion: 'cancelled',
      created_at: '2026-12-07T03:00:00Z', run_started_at: '2026-12-07T03:00:05Z',
    },
    intakeJobs: [
      {name: 'Check PR CI admission', status: 'completed', conclusion: 'success', completed_at: '2026-12-07T03:00:10Z'},
      {name: 'Community / Docs', status: 'completed', conclusion: 'cancelled'},
    ],
    reviews: dualApproved,
    timelineEvents: [{event: 'ready_for_review', created_at: '2026-12-07T03:02:00Z'}],
    prCiRuns: [{
      id: 8036, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'completed', conclusion: 'cancelled', run_attempt: 2, pull_requests: [{number: 42}],
    }],
  });
  assert.equal(otherPrRunUntouched.outputs.status, 'skipped_other_pr_ci_run');
  assert.equal(otherPrRunUntouched.reruns.length, 0);

  // HTTP 409 on cancelWorkflowRun (run completed right before cancel) MUST refresh liveRun and
  // still revoke the passing PR CI Gate (both in normal revocation and in error-recovery fallback).
  const cancel409RevokesGate = await runDispatch({
    failCancel: true,
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    prCiRuns: [{
      id: 8040, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', conclusion: null, run_attempt: 2, pull_requests: [{number: 42}],
    }],
    runJobs: {
      8040: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'completed', conclusion: 'success'},
      ],
    },
    getWorkflowRun: () => ({id: 8040, status: 'completed', conclusion: 'success', run_attempt: 2}),
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(cancel409RevokesGate.outputs.status, 'revoked_gate');
  assert.equal(cancel409RevokesGate.reruns.length, 1);
  assert.equal(cancel409RevokesGate.reruns[0].run_id, 8040);

  // If getWorkflowRun throws transiently during cancel-409 refresh, revocation still proceeds
  // in-place (wait/rerun or fallback check) rather than aborting to error.
  let refreshCalls = 0;
  const cancel409RefreshFlake = await runDispatch({
    failCancel: true,
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    prCiRuns: [{
      id: 8042, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', conclusion: null, run_attempt: 2, pull_requests: [{number: 42}],
    }],
    runJobs: {
      8042: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'completed', conclusion: 'success'},
      ],
    },
    getWorkflowRun: () => {
      refreshCalls += 1;
      if (refreshCalls === 1) throw Object.assign(new Error('transient refresh error'), {status: 502});
      return {id: 8042, status: 'completed', conclusion: 'success', run_attempt: 2};
    },
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(cancel409RefreshFlake.outputs.status, 'revoked_gate');
  assert.equal(cancel409RefreshFlake.reruns.length, 1);
  assert.equal(cancel409RefreshFlake.reruns[0].run_id, 8042);

  // Reopening an enforced PR at HEAD_A while an older rerun is still building leaves two active
  // matching runs (newer attempt-1 admission-only/queued + older attempt-2 building). On approval
  // revocation or conversion to draft, the dispatcher MUST inspect and cancel ALL verified active
  // admitted runs for that PR/head, not just the newest run.
  const cancelAllOverlappingActive = await runDispatch({
    reviews: [
      {id: 1, user: BOT_1, state: 'DISMISSED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:00:00Z'},
      {id: 2, user: BOT_2, state: 'APPROVED', commit_id: HEAD_A, submitted_at: '2026-12-07T01:01:00Z'},
    ],
    prCiRuns: [
      {
        id: 8050, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
        head_repository: {full_name: 'wxyucs/vsag'},
        status: 'in_progress', conclusion: null, run_attempt: 2, pull_requests: [{number: 42}],
      },
      {
        id: 8051, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
        head_repository: {full_name: 'wxyucs/vsag'},
        status: 'queued', conclusion: null, run_attempt: 1, pull_requests: [{number: 42}],
      },
    ],
    runJobs: {
      8051: [{name: 'Check PR CI admission', status: 'queued', conclusion: null}],
      8050: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'completed', conclusion: 'success'},
        {name: 'Community / ASan Build X86', status: 'in_progress', conclusion: null},
      ],
    },
  });
  assert.equal(cancelAllOverlappingActive.outputs.status, 'cancelled_run');
  assert.equal(cancelAllOverlappingActive.outputs.action_taken, 'cancel');
  assert.equal(cancelAllOverlappingActive.cancels.length, 1);
  assert.equal(cancelAllOverlappingActive.cancels[0].run_id, 8050);
  assert.equal(cancelAllOverlappingActive.reruns.length, 0);

  const cancel409InErrorFallback = await runDispatch({
    fail: 'reviews',
    failCancel: true,
    prCiRuns: [{
      id: 8041, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', conclusion: null, run_attempt: 2, pull_requests: [{number: 42}],
    }],
    runJobs: {
      8041: [
        {name: 'Check PR CI admission', status: 'completed', conclusion: 'success'},
        {name: 'Select checks', status: 'completed', conclusion: 'success'},
      ],
    },
    getWorkflowRun: () => ({id: 8041, status: 'completed', conclusion: 'success', run_attempt: 2}),
    gateChecks: [{
      id: 20, name: 'PR CI Gate', head_sha: HEAD_A, status: 'completed', conclusion: 'success',
      completed_at: '2026-12-07T01:30:00Z',
    }],
  });
  assert.equal(cancel409InErrorFallback.outputs.status, 'error');
  assert.equal(cancel409InErrorFallback.reruns.length, 1);
  assert.equal(cancel409InErrorFallback.reruns[0].run_id, 8041);

  // Superseded push signal cancels ONLY verified PR-owned older-head runs (exact fork repo+branch,
  // excluding any other open PR across all base branches like 0.18, and never cancelling unrelated
  // branches that merely share an ancestor commit), and aborts if live PR head already advanced.
  const supersededStalePush = await runDispatch({
    triggerRun: {event: 'pull_request', head_sha: HEAD_A, created_at: '2026-12-07T02:00:00Z'},
    intakeJobs: [
      {name: 'Record review or draft signal', status: 'completed', conclusion: 'skipped'},
      {name: 'Record superseded push signal', status: 'completed', conclusion: 'success'},
    ],
    openPrs: [{
      number: 42, state: 'open', draft: false,
      head: {sha: HEAD_A, ref: 'feat/test', repo: {full_name: 'wxyucs/vsag', owner: {login: 'wxyucs'}}},
      base: {ref: 'main', sha: BASE_A, repo: {full_name: 'antgroup/vsag'}},
    }],
    // Live PR already advanced to HEAD_B while A's dispatcher was listing active runs.
    livePr: {
      number: 42, state: 'open', draft: false,
      head: {sha: HEAD_B, ref: 'feat/test', repo: {full_name: 'wxyucs/vsag', owner: {login: 'wxyucs'}}},
      base: {ref: 'main', sha: BASE_A, repo: {full_name: 'antgroup/vsag'}},
    },
    prCiRuns: [{
      id: 9010, event: 'pull_request', head_sha: HEAD_B, head_branch: 'feat/test',
      head_repository: {full_name: 'wxyucs/vsag'},
      status: 'in_progress', run_attempt: 1, pull_requests: [{number: 42}],
      created_at: '2026-12-07T02:00:00Z',
    }],
  });
  assert.equal(supersededStalePush.outputs.status, 'no_superseded_runs');
  assert.equal(supersededStalePush.cancels.length, 0);

  const supersededCancel = await runDispatch({
    triggerRun: {event: 'pull_request', head_sha: HEAD_B, created_at: '2026-12-07T02:10:00Z'},
    intakeJobs: [
      {name: 'Record review or draft signal', status: 'completed', conclusion: 'skipped'},
      {name: 'Record superseded push signal', status: 'completed', conclusion: 'success'},
    ],
    openPrs: [
      {
        number: 42, state: 'open', draft: false,
        head: {sha: HEAD_B, ref: 'feat/test', repo: {full_name: 'wxyucs/vsag', owner: {login: 'wxyucs'}}},
        base: {ref: 'main', sha: BASE_A, repo: {full_name: 'antgroup/vsag'}},
      },
      {
        number: 99, state: 'open', draft: false,
        head: {sha: 'c'.repeat(40), ref: 'feat/other', repo: {full_name: 'other/vsag', owner: {login: 'other'}}},
        base: {ref: 'main', sha: BASE_A, repo: {full_name: 'antgroup/vsag'}},
      },
    ],
    branchPrs: [
      {number: 42, head: {sha: HEAD_B}, base: {ref: 'main'}},
      // Another open PR targeting 0.18 on the same fork branch at HEAD_D must NOT be cancelled.
      {number: 108, head: {sha: 'd'.repeat(40)}, base: {ref: '0.18'}},
    ],
    prCiRuns: [
      {
        id: 9001, event: 'pull_request', head_sha: HEAD_A, head_branch: 'feat/test',
        head_repository: {full_name: 'wxyucs/vsag'},
        status: 'in_progress', run_attempt: 2, pull_requests: [],
      },
      {
        id: 9002, event: 'pull_request', head_sha: 'c'.repeat(40), head_branch: 'feat/other',
        head_repository: {full_name: 'other/vsag'},
        status: 'in_progress', run_attempt: 2, pull_requests: [{number: 99}],
      },
      // Unrelated 0.18 PR on another fork branch sharing ancestor commit HEAD_A must NOT be cancelled.
      {
        id: 9003, event: 'pull_request', head_sha: HEAD_A, head_branch: 'release/0.18-backport',
        head_repository: {full_name: 'someone/vsag'},
        status: 'in_progress', run_attempt: 2, pull_requests: [],
      },
      // Another open 0.18 PR currently at HEAD_D on the same fork branch must NOT be cancelled.
      {
        id: 9004, event: 'pull_request', head_sha: 'd'.repeat(40), head_branch: 'feat/test',
        head_repository: {full_name: 'wxyucs/vsag'},
        status: 'in_progress', run_attempt: 2, pull_requests: [],
      },
    ],
  });
  assert.equal(supersededCancel.outputs.status, 'cancelled_superseded');
  assert.equal(supersededCancel.cancels.length, 1);
  assert.equal(supersededCancel.cancels[0].run_id, 9001);
  assert.equal(supersededCancel.reruns.length, 0);
});

test('approval policy validator is strictly identical across all six workflow verifier sites', () => {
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
  const dispatchValidators = extractValidators('.github/workflows/pr-ci-review-dispatch.yml');
  assert.equal(prValidators.length, 3, 'pr-ci.yml must have 3 validator sites (admit, select-checks, gate)');
  assert.equal(communityValidators.length, 1, 'pr-ci-community.yml must have 1 validator site (changes)');
  assert.equal(teamValidators.length, 1, 'pr-ci-team.yml must have 1 validator site (slot)');
  assert.equal(dispatchValidators.length, 1, 'pr-ci-review-dispatch.yml must have 1 validator site (dispatch)');
  const allValidators = [...prValidators, ...communityValidators, ...teamValidators, ...dispatchValidators];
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

  const unsettledOldRun = await runRecheck({
    workflowRuns: [{id: 1501, head_sha: HEAD_A, status: 'in_progress'}],
    runJobs: {
      1501: [
        {name: 'Check PR CI admission', status: 'completed', completed_at: '2026-12-07T02:00:00Z'},
        {name: 'PR CI Gate', status: 'in_progress', conclusion: null},
      ],
    },
    env: {GATE_SETTLE_WAIT_MS: '0', GATE_SETTLE_MAX_POLLS: '1'},
  });
  assert.equal(unsettledOldRun.failures.length, 1);
  assert.match(unsettledOldRun.failures[0], /Live approvals remain valid.*run 1501 did not settle/);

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

test('PR template starts with initialized bot-managed progress table matching required reviewers', () => {
  const template = fs.readFileSync(path.join(root, '.github/pull_request_template.md'), 'utf8');
  const startMarker = '<!-- vsag-pr-progress:start -->';
  const endMarker = '<!-- vsag-pr-progress:end -->';

  assert.ok(template.startsWith(`${startMarker}\n`), 'PR template must start directly with the progress table marker');
  assert.equal(template.split(startMarker).length - 1, 1, 'PR template must contain exactly one start marker');
  assert.equal(template.split(endMarker).length - 1, 1, 'PR template must contain exactly one end marker');

  const managedRegion = template.slice(
    template.indexOf(startMarker) + startMarker.length,
    template.indexOf(endMarker),
  );
  assert.ok(managedRegion.includes('<td rowspan="5" align="center" width="32">'), 'merged ASCII-arrow column must span 5 rows');
  assert.ok(managedRegion.includes('<pre>|\n|\n|\n|\nv</pre>'), 'ASCII downward arrow must be preserved');
  assert.ok(managedRegion.includes('<th colspan="3" align="center">PR Progress · <code>HEAD_SHA</code></th>'));

  const cfg = JSON.parse(fs.readFileSync(path.join(root, '.github/ci-approval.json'), 'utf8'));
  const requiredLogins = cfg.required_reviewers.map(r => r.login);
  const expectedCells = [
    ...requiredLogins.map(login => `☑️ @${login} Review`),
    '☑️ Maintainer Approval',
    '☑️ CI Checks',
    '☑️ Risk Check',
    '☑️ Squash Merge',
  ];
  for (const cell of expectedCells) {
    assert.ok(managedRegion.includes(`>${cell}</td>`), `initial stage cell must contain only gray checkbox and stage name: ${cell}`);
  }
  for (const forbidden of ['✅', '⏳', '⚠️', '❌', 'Model:', 'PASS:', 'SKIP:', 'TOTAL:']) {
    assert.ok(!managedRegion.includes(forbidden), `initialized PR template must not prefill runtime value: ${forbidden}`);
  }

  // Execute the actual Python issue-link validator from .github/workflows/pr-issue-link.yml
  // directly (no duplicated regex) to confirm the unfilled template does not satisfy the check,
  // while adding a real issue reference below the progress table passes.
  const issueLinkWorkflow = fs.readFileSync(path.join(root, '.github/workflows/pr-issue-link.yml'), 'utf8');
  const pyMatch = issueLinkWorkflow.match(/python3 - <<'PY'\n([\s\S]*?)\n {10}PY/);
  assert.ok(pyMatch, 'pr-issue-link.yml must contain inline Python issue-link validator');
  const pyScript = pyMatch[1].split('\n').map(line => line.replace(/^ {10}/, '')).join('\n');
  const runIssueLinkCheck = (body) => spawnSync('python3', ['-c', pyScript], {
    env: {...process.env, PR_BODY: body, PR_LABELS: JSON.stringify(['kind/feature']), PR_NUMBER: '3672'},
    encoding: 'utf8',
  });
  const unfilledRes = runIssueLinkCheck(template);
  assert.equal(unfilledRes.status, 1, 'unfilled PR template must not satisfy pr-issue-link.yml');
  const filledRes = runIssueLinkCheck(template.replace('- Fixes: <!-- #<number> -->', '- Fixes: #3352'));
  assert.equal(filledRes.status, 0, 'filled PR template with progress table must pass pr-issue-link.yml');
});

test('PR CI Gate test-count aggregator emits honest PASS/SKIP/FAIL/TOTAL and fails closed on missing/stale reports', async () => {
  const os = require('node:os');
  const gateSummaryCode = workflow
    .split('// BEGIN GATE TEST COUNT SUMMARY\n')[1]
    .split('            // END GATE TEST COUNT SUMMARY')[0]
    .split('\n')
    .map(line => line.replace(/^ {12}/, ''))
    .join('\n');
  const runSummary = new AsyncFunction('github', 'context', 'core', 'require', 'process', gateSummaryCode);

  async function execSummary(files, envOverrides = {}) {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'vsag-gate-counts-'));
    try {
      for (const [rel, obj] of Object.entries(files)) {
        const full = path.join(tmpDir, rel);
        fs.mkdirSync(path.dirname(full), {recursive: true});
        fs.writeFileSync(full, typeof obj === 'string' ? obj : JSON.stringify(obj), 'utf8');
      }
      let written = '';
      const core = {
        summary: {
          parts: [],
          addHeading(h) { this.parts.push(`## ${h}`); return this; },
          addRaw(r) { this.parts.push(r); return this; },
          async write() { written = this.parts.join('\n'); },
        },
        info() {},
        warning() {},
        setFailed(m) { throw new Error(`unexpected setFailed: ${m}`); },
      };
      const context = {
        repo: {owner: 'antgroup', repo: 'vsag'},
        sha: BASE_A,
        payload: {pull_request: {head: {sha: HEAD_A}}},
      };
      const summaryOutFile = path.join(tmpDir, 'out', 'pr-ci-gate-test-counts.json');
      const env = {
        COUNTS_DIR: tmpDir,
        SUMMARY_OUTPUT_FILE: summaryOutFile,
        DOWNLOAD_OUTCOME: 'success',
        REQUIRE_PATH_OUTCOME: 'success',
        RECHECK_OUTCOME: 'success',
        FROZEN_HEAD_SHA: HEAD_A,
        GITHUB_RUN_ID: '7777',
        GITHUB_RUN_ATTEMPT: '2',
        CHECK_CONTEXT: 'PR CI Gate',
        CORE_SELECTED: 'true',
        TEAM_SELECTED: 'true',
        SELECTION_RESULT: 'success',
        ROUTE_RESULT: 'success',
        POLICY_TEST_RESULT: 'success',
        COMMUNITY_RESULT: 'success',
        TEAM_RESULT: 'success',
        ...envOverrides,
      };
      await runSummary({}, context, core, require, {env});
      const m = written.match(/<!-- vsag-ci-test-counts:v1 (\{[\s\S]*?\}) -->/);
      assert.ok(m, `missing vsag-ci-test-counts:v1 marker in:\n${written}`);
      const payload = JSON.parse(m[1]);
      assert.ok(fs.existsSync(summaryOutFile), 'PR CI Gate must write machine-readable JSON artifact');
      assert.deepEqual(JSON.parse(fs.readFileSync(summaryOutFile, 'utf8')), payload);
      return {written, payload};
    } finally {
      fs.rmSync(tmpDir, {recursive: true, force: true});
    }
  }

  const baseId = {schema_version: 1, head_sha: HEAD_A, run_id: '7777', run_attempt: '2'};
  const teamPass = await execSummary({
    'm-team/manifest.json': {
      ...baseId, kind: 'manifest', scope: 'team', manifest_complete: true,
      expected_suites: ['team-checks', 'team-shards', 'team-compatibility'], failed_jobs: [],
    },
    'm-comm/manifest.json': {
      ...baseId, kind: 'manifest', scope: 'community', manifest_complete: true,
      expected_suites: [], failed_jobs: [],
    },
    's-route/c.json': {
      ...baseId, kind: 'suite', suite: 'routing-tests', job: 'CI Routing Tests',
      route: 'shared', status: 'passed', counts_available: true,
      passed: 120, skipped: 0, failed: 0, total: 120, failed_cases: [],
    },
    's-checks/c.json': {
      ...baseId, kind: 'suite', suite: 'team-checks', job: 'Team / Team Format and Helper Checks',
      route: 'team', status: 'passed', counts_available: true,
      passed: 80, skipped: 2, failed: 0, total: 82, failed_cases: [],
    },
    's-shards/c.json': {
      ...baseId, kind: 'suite', suite: 'team-shards', job: 'Team / Team Test shards',
      route: 'team', status: 'passed', counts_available: true,
      passed: 1000, skipped: 5, failed: 0, total: 1005, failed_cases: [],
    },
    's-compat/c.json': {
      ...baseId, kind: 'suite', suite: 'team-compatibility', job: 'Team / Team Index Compatibility',
      route: 'team', status: 'passed', counts_available: true,
      passed: 10, skipped: 3, failed: 0, total: 13, failed_cases: [],
    },
  });
  assert.equal(teamPass.payload.counts_available, true);
  assert.equal(teamPass.payload.conclusion, 'success');
  assert.equal(teamPass.payload.route, 'team');
  assert.equal(teamPass.payload.passed, 1210);
  assert.equal(teamPass.payload.skipped, 10);
  assert.equal(teamPass.payload.failed, 0);
  assert.equal(teamPass.payload.total, 1220);
  assert.deepEqual(teamPass.payload.failed_jobs, []);
  assert.deepEqual(teamPass.payload.failed_cases, []);

  // Missing expected suite (e.g. build failed before shards ran) -> counts_available: false (never 0).
  const missingSuite = await execSummary({
    'm-team/manifest.json': {
      ...baseId, kind: 'manifest', scope: 'team', manifest_complete: true,
      expected_suites: ['team-checks', 'team-shards', 'team-compatibility'],
      failed_jobs: ['Team / Team ASan Build'],
    },
    'm-comm/manifest.json': {
      ...baseId, kind: 'manifest', scope: 'community', manifest_complete: true,
      expected_suites: [], failed_jobs: [],
    },
    's-route/c.json': {
      ...baseId, kind: 'suite', suite: 'routing-tests', job: 'CI Routing Tests',
      route: 'shared', status: 'passed', counts_available: true,
      passed: 120, skipped: 0, failed: 0, total: 120, failed_cases: [],
    },
  }, {REQUIRE_PATH_OUTCOME: 'failure', TEAM_RESULT: 'failure'});
  assert.equal(missingSuite.payload.counts_available, false);
  assert.equal(missingSuite.payload.conclusion, 'failure');
  assert.equal(missingSuite.payload.passed, null);
  assert.equal(missingSuite.payload.total, null);
  assert.ok(missingSuite.payload.failed_jobs.includes('Team / Team ASan Build'));
  assert.ok(missingSuite.payload.unavailable_reasons.includes('missing_suite:team-shards'));

  // Stale head_sha or comment-closing characters in failed_cases are safely handled.
  const staleAndSanitized = await execSummary({
    'm-team/manifest.json': {
      ...baseId, kind: 'manifest', scope: 'team', manifest_complete: true,
      expected_suites: ['team-checks'], failed_jobs: [],
    },
    'm-comm/manifest.json': {
      ...baseId, kind: 'manifest', scope: 'community', manifest_complete: true,
      expected_suites: [], failed_jobs: [],
    },
    's-route/c.json': {
      ...baseId, head_sha: HEAD_B, kind: 'suite', suite: 'routing-tests', job: 'CI Routing Tests',
      route: 'shared', status: 'passed', counts_available: true,
      passed: 10, skipped: 0, failed: 0, total: 10, failed_cases: [],
    },
    's-checks/c.json': {
      ...baseId, kind: 'suite', suite: 'team-checks', job: 'Team / Team Format and Helper Checks',
      route: 'team', status: 'failed', counts_available: true,
      passed: 1, skipped: 0, failed: 1, total: 2, failed_cases: ['evil --> case'],
    },
  }, {REQUIRE_PATH_OUTCOME: 'failure', TEAM_RESULT: 'failure'});
  assert.equal(staleAndSanitized.payload.counts_available, false);
  assert.ok(staleAndSanitized.payload.unavailable_reasons.includes('identity_mismatch:c.json'));
  assert.deepEqual(staleAndSanitized.payload.failed_cases, ['evil --> case']);

  // Unexpectedly skipped Community (e.g. select-checks failed while routing-tests passed)
  // MUST NOT drop the Community manifest requirement or claim counts_available: true.
  const skippedCommunity = await execSummary({
    's-route/c.json': {
      ...baseId, kind: 'suite', suite: 'routing-tests', job: 'CI Routing Tests',
      route: 'shared', status: 'passed', counts_available: true,
      passed: 120, skipped: 0, failed: 0, total: 120, failed_cases: [],
    },
  }, {
    REQUIRE_PATH_OUTCOME: 'failure',
    SELECTION_RESULT: 'failure',
    COMMUNITY_RESULT: 'skipped',
    TEAM_SELECTED: 'false',
    TEAM_RESULT: 'skipped',
  });
  assert.equal(skippedCommunity.payload.counts_available, false);
  assert.equal(skippedCommunity.payload.passed, null);
  assert.equal(skippedCommunity.payload.total, null);
  assert.ok(skippedCommunity.payload.unavailable_reasons.includes('missing_manifest:community'));
  assert.ok(skippedCommunity.payload.unavailable_reasons.includes('upstream_failed:select-checks'));

  // Docs-only PR (Docs Gate) reports counts_available: false (never 0/0/0).
  const docsOnly = await execSummary({
    'm-comm/manifest.json': {
      ...baseId, kind: 'manifest', scope: 'community', manifest_complete: true,
      expected_suites: [], failed_jobs: [],
    },
  }, {
    CHECK_CONTEXT: 'Docs Gate',
    CORE_SELECTED: 'false',
    TEAM_SELECTED: 'false',
    ROUTE_RESULT: 'skipped',
    POLICY_TEST_RESULT: 'skipped',
    TEAM_RESULT: 'skipped',
  });
  assert.equal(docsOnly.payload.counts_available, false);
  assert.equal(docsOnly.payload.total, null);
  assert.equal(docsOnly.payload.route, 'docs');
  assert.ok(docsOnly.payload.unavailable_reasons.includes('no_test_suites_selected'));

  // Unexpected/mislabeled suite not declared in any manifest -> counts_available: false.
  const unexpectedSuite = await execSummary({
    'm-comm/manifest.json': {
      ...baseId, kind: 'manifest', scope: 'community', manifest_complete: true,
      expected_suites: [], failed_jobs: [],
    },
    's-route/c.json': {
      ...baseId, kind: 'suite', suite: 'routing-tests', job: 'CI Routing Tests',
      route: 'shared', status: 'passed', counts_available: true,
      passed: 10, skipped: 0, failed: 0, total: 10, failed_cases: [],
    },
    's-rogue/c.json': {
      ...baseId, kind: 'suite', suite: 'mislabeled-suite', job: 'Community / Rogue',
      route: 'community', status: 'passed', counts_available: true,
      passed: 5, skipped: 0, failed: 0, total: 5, failed_cases: [],
    },
  }, {TEAM_SELECTED: 'false', TEAM_RESULT: 'skipped'});
  assert.equal(unexpectedSuite.payload.counts_available, false);
  assert.equal(unexpectedSuite.payload.total, null);
  assert.ok(unexpectedSuite.payload.unavailable_reasons.includes('unexpected_suite:mislabeled-suite'));

  // Duplicate manifest for the same scope must be rejected (cannot overwrite expected_suites).
  const dupManifest = await execSummary({
    'm-comm-1/manifest.json': {
      ...baseId, kind: 'manifest', scope: 'community', manifest_complete: true,
      expected_suites: ['community-unittests'], failed_jobs: [],
    },
    'm-comm-2/manifest.json': {
      ...baseId, kind: 'manifest', scope: 'community', manifest_complete: true,
      expected_suites: [], failed_jobs: [],
    },
    's-route/c.json': {
      ...baseId, kind: 'suite', suite: 'routing-tests', job: 'CI Routing Tests',
      route: 'shared', status: 'passed', counts_available: true,
      passed: 10, skipped: 0, failed: 0, total: 10, failed_cases: [],
    },
  }, {TEAM_SELECTED: 'false', TEAM_RESULT: 'skipped'});
  assert.equal(dupManifest.payload.counts_available, false);
  assert.equal(dupManifest.payload.total, null);
  assert.ok(dupManifest.payload.unavailable_reasons.includes('duplicate_manifest:community'));

  // Missing, null, or non-boolean manifest_complete must fail closed (requires === true).
  for (const [label, extra] of [
    ['omitted', {}],
    ['null', {manifest_complete: null}],
    ['string', {manifest_complete: 'true'}],
  ]) {
    const res = await execSummary({
      'm-comm/manifest.json': {
        ...baseId, kind: 'manifest', scope: 'community', ...extra,
        expected_suites: [], failed_jobs: [],
      },
      's-route/c.json': {
        ...baseId, kind: 'suite', suite: 'routing-tests', job: 'CI Routing Tests',
        route: 'shared', status: 'passed', counts_available: true,
        passed: 10, skipped: 0, failed: 0, total: 10, failed_cases: [],
      },
    }, {TEAM_SELECTED: 'false', TEAM_RESULT: 'skipped'});
    assert.equal(res.payload.counts_available, false, label);
    assert.equal(res.payload.total, null, label);
    assert.ok(res.payload.unavailable_reasons.includes('incomplete_manifest:community'), label);
  }

  // Malformed expected_suites or failed_jobs entries (e.g. null, empty string) must fail closed.
  for (const [label, fields] of [
    ['null expected_suite', {expected_suites: [null], failed_jobs: []}],
    ['blank expected_suite', {expected_suites: ['   '], failed_jobs: []}],
    ['non-string failed_job', {expected_suites: [], failed_jobs: [123]}],
  ]) {
    const res = await execSummary({
      'm-comm/manifest.json': {
        ...baseId, kind: 'manifest', scope: 'community', manifest_complete: true,
        ...fields,
      },
      's-route/c.json': {
        ...baseId, kind: 'suite', suite: 'routing-tests', job: 'CI Routing Tests',
        route: 'shared', status: 'passed', counts_available: true,
        passed: 10, skipped: 0, failed: 0, total: 10, failed_cases: [],
      },
    }, {TEAM_SELECTED: 'false', TEAM_RESULT: 'skipped'});
    assert.equal(res.payload.counts_available, false, label);
    assert.equal(res.payload.total, null, label);
    assert.ok(res.payload.unavailable_reasons.includes('invalid_manifest:manifest.json'), label);
  }
});
