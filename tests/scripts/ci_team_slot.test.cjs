"use strict";
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {resolve} = require("node:path");
const test = require("node:test");

const workflow = readFileSync(resolve(__dirname, "../../.github/workflows/pr-ci-team.yml"), "utf8");
const code = workflow.split("// BEGIN SLOT RECEIPT\n")[1].split("// END SLOT RECEIPT")[0];
const {readAllocation: read, readReviewRejection: readRejection} =
  new Function(code + "\nreturn {readAllocation, readReviewRejection};")();
const expected = {
  appId: "82", repository: "antgroup/vsag", repositoryId: "11", pullRequest: "7",
  runId: "13", attempt: "2", headSha: "a".repeat(40), testSha: "b".repeat(40),
};
const {appId, ...identity} = expected;
const value = {
  schemaVersion: 1, ...identity, slot: "b", runner: "vsag-linux-b", allocationId: "c".repeat(32),
  observedAtMs: 100, expiresAtMs: 200,
};
const check = {
  name: "Team CI slot allocation", app: {id: 82}, external_id: "pr/11/13/2",
  head_sha: expected.testSha, status: "completed", conclusion: "neutral",
  output: {text: JSON.stringify(value)},
};

test("only the approved issuer and exact attempt can select a runner", () => {
  assert.equal(read([check], expected, 151).runner, "vsag-linux-b");
  assert.equal(read([check], {...expected, appId: "9"}, 151), null);
  assert.equal(read([check], {...expected, attempt: "3"}, 151), null);
  assert.equal(read([check], expected, 200), null);
  assert.throws(() => read([check], {...expected, headSha: "d".repeat(40)}, 151));
  assert.throws(() => read([check, check], expected, 151), /Duplicate/);
});

const rejection = {
  ...check, external_id: "review/pr/11/13/2",
  output: {text: JSON.stringify({schemaVersion: 1, ...identity, reason: "workflow-review-required"})},
};

test("a review rejection belongs to the configured App and exact attempt", () => {
  assert.equal(readRejection([rejection], expected), true);
  assert.equal(readRejection([{...rejection, app: {id: 9}}], expected), false);
  assert.equal(readRejection([rejection], {...expected, attempt: "3"}), false);
  assert.equal(readRejection([check], expected), false);
  assert.equal(read([rejection], expected, 151), null);
  assert.throws(() => readRejection([rejection], {...expected, testSha: "d".repeat(40)}), /identity/);
  assert.throws(() => readRejection([rejection], {...expected, headSha: "d".repeat(40)}), /attempt/);
  assert.throws(() => readRejection([rejection, rejection], expected), /Duplicate/);
});

async function runWaiter(paginate, options = {}) {
  const slot = workflow.split("\n  slot:\n")[1].split("\n  build:\n")[0];
  const script = slot.split("\n          script: |\n")[1];
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const run = new AsyncFunction("github", "context", "core", "process", "Date", "setTimeout", "Buffer", script);
  const failures = [];
  const outputs = {};
  let now = 151;
  const rest = {
    checks: {listForRef() {}},
    ...(options.rest || {}),
  };
  await run(
    {paginate, rest},
    {
      eventName: options.eventName || "pull_request",
      repo: {owner: "antgroup", repo: "vsag"},
      payload: {repository: {id: 11}, pull_request: {number: 7, base: {ref: "main"}}},
    },
    {info() {}, setOutput(key, value) { outputs[key] = value; }, setFailed(message) { failures.push(message); }},
    {env: {
      SLOT_APP_ID: appId, GITHUB_RUN_ID: expected.runId, GITHUB_RUN_ATTEMPT: expected.attempt,
      TEAM_HEAD_SHA: expected.headSha, TEAM_TEST_SHA: expected.testSha,
      ...(options.env || {}),
    }},
    {now: () => now, parse: Date.parse},
    (callback, milliseconds) => { now += milliseconds; callback(); },
    Buffer,
  );
  return {failures, outputs};
}

test("the hosted waiter retries a temporary API error and names the workflow reviewer on rejection", async () => {
  let polls = 0;
  const result = await runWaiter(async () => {
    if (++polls === 1) throw Object.assign(new Error("unavailable"), {status: 503});
    return [rejection];
  });
  assert.equal(polls, 2);
  assert.deepEqual(result, {
    failures: ["Team CI blocked because the workflow digest has not been approved. @wxyucs must review the workflow changes and append the trusted digest for this PR, then select Re-run all jobs."],
    outputs: {},
  });
});

test("the hosted waiter identifies persistent Checks API errors", async () => {
  await assert.rejects(
    runWaiter(async () => { throw Object.assign(new Error("unavailable"), {status: 503}); }),
    /GitHub Checks API was unavailable \(HTTP 503\)/,
  );
});

test("the hosted waiter still accepts a normal slot allocation", async () => {
  assert.deepEqual(await runWaiter(async () => [check]), {
    failures: [], outputs: {runner: "vsag-linux-b"},
  });
  assert.deepEqual(await runWaiter(async () => [check], {eventName: "pull_request_review"}), {
    failures: [], outputs: {runner: "vsag-linux-b"},
  });
});

test("queued Team slot rechecks live PR state and dual-bot approval before assigning runner", async () => {
  const policy = {
    enabled: true,
    pilot_prs: null,
    required_reviewers: [{id: 276218163, login: "vsag-bot"}, {id: 39795306, login: "vsag-lgtm"}],
  };
  const makeOpts = (prOverrides = {}, reviews = [
    {id: 1, user: {id: 276218163}, state: "APPROVED", commit_id: expected.headSha, submitted_at: "2026-12-07T01:00:00Z"},
    {id: 2, user: {id: 39795306}, state: "APPROVED", commit_id: expected.headSha, submitted_at: "2026-12-07T01:01:00Z"},
  ], extra = {}) => {
    const rest = {
      pulls: {
        get: async () => ({data: {
          number: 7, state: "open", draft: false,
          head: {sha: expected.headSha},
          base: {ref: "main", repo: {full_name: "antgroup/vsag"}},
          ...prOverrides,
        }}),
        listReviews() {},
      },
      repos: {
        getCommit: async () => ({data: {sha: "main-sha"}}),
        getContent: async () => ({data: {
          type: "file", encoding: "base64", size: 120,
          content: Buffer.from(JSON.stringify(policy)).toString("base64"),
        }}),
      },
      checks: {listForRef() {}},
      actions: {
        getWorkflowRun: async () => ({data: extra.overrideRun || {}}),
      },
      issues: {
        getComment: async () => ({data: extra.overrideComment || {}}),
        listEventsForTimeline() {},
      },
    };
    const paginate = async (fn, params) => {
      if (fn === rest.pulls.listReviews) return reviews;
      if (fn === rest.issues.listEventsForTimeline) return extra.timelineEvents || [];
      if (params.check_name === "PR CI Emergency Override") return extra.overrideChecks || [];
      return [check];
    };
    return {
      paginate,
      options: {
        eventName: extra.eventName || "pull_request_review",
        env: {APPROVAL_ENFORCED: "true", ADMITTED_HEAD_SHA: expected.headSha},
        rest,
      },
    };
  };

  const ok = makeOpts();
  assert.deepEqual(await runWaiter(ok.paginate, ok.options), {
    failures: [], outputs: {runner: "vsag-linux-b"},
  });

  const headChanged = makeOpts({head: {sha: "d".repeat(40)}});
  const headRes = await runWaiter(headChanged.paginate, headChanged.options);
  assert.equal(headRes.failures.length, 1);
  assert.deepEqual(headRes.outputs, {});

  const revoked = makeOpts({}, [
    {id: 1, user: {id: 276218163}, state: "DISMISSED", commit_id: expected.headSha, submitted_at: "2026-12-07T01:00:00Z"},
    {id: 2, user: {id: 39795306}, state: "APPROVED", commit_id: expected.headSha, submitted_at: "2026-12-07T01:01:00Z"},
  ]);
  const revokedRes = await runWaiter(revoked.paginate, revoked.options);
  assert.equal(revokedRes.failures.length, 1);
  assert.deepEqual(revokedRes.outputs, {});

  // Event-independent dismissal cutoff: T1 override rejected after T2 dismissal; T3 override accepted.
  const makeOverride = (grantedAt) => {
    const payload = {
      schemaVersion: 1,
      repository: "antgroup/vsag",
      repositoryId: expected.repositoryId,
      pullRequest: expected.pullRequest,
      headSha: expected.headSha,
      actor: "wxyucs",
      reason: "bot outage",
      commentId: "777",
      workflowRunId: "888",
      grantedAt,
    };
    return {
      overrideChecks: [{
        id: 500,
        name: "PR CI Emergency Override",
        app: {id: 15368},
        head_sha: expected.headSha,
        status: "completed",
        conclusion: "neutral",
        external_id: `override/pr/${expected.repositoryId}/${expected.pullRequest}/${expected.headSha}/777`,
        output: {text: JSON.stringify(payload)},
      }],
      overrideRun: {
        id: 888,
        event: "issue_comment",
        head_branch: "main",
        head_repository: {full_name: "antgroup/vsag"},
        path: ".github/workflows/pr-ci-emergency.yml",
        status: "completed",
        conclusion: "success",
        run_attempt: 1,
        actor: {login: "wxyucs"},
      },
      overrideComment: {
        id: 777,
        created_at: grantedAt,
        issue_url: `https://api.github.com/repos/antgroup/vsag/issues/${expected.pullRequest}`,
        user: {login: "wxyucs"},
        body: `/ci emergency-run ${expected.headSha} bot outage`,
      },
    };
  };
  const dismissedReviews = [
    {id: 1, user: {id: 276218163}, state: "DISMISSED", commit_id: expected.headSha, submitted_at: "2026-12-07T01:00:00Z"},
    {id: 2, user: {id: 39795306}, state: "APPROVED", commit_id: expected.headSha, submitted_at: "2026-12-07T01:01:00Z"},
  ];
  const dismissalTimeline = [
    {event: "review_dismissed", created_at: "2026-12-07T02:30:00Z", dismissed_review: {review_id: 1, state: "approved"}},
  ];
  const oldOverride = makeOpts({}, dismissedReviews, {
    eventName: "pull_request",
    timelineEvents: dismissalTimeline,
    ...makeOverride("2026-12-07T02:00:00Z"),
  });
  const oldOverrideRes = await runWaiter(oldOverride.paginate, oldOverride.options);
  assert.equal(oldOverrideRes.failures.length, 1);
  assert.deepEqual(oldOverrideRes.outputs, {});

  const newOverride = makeOpts({}, dismissedReviews, {
    eventName: "pull_request",
    timelineEvents: dismissalTimeline,
    ...makeOverride("2026-12-07T03:00:00Z"),
  });
  assert.deepEqual(await runWaiter(newOverride.paginate, newOverride.options), {
    failures: [], outputs: {runner: "vsag-linux-b"},
  });

  // Legacy vsag-team-vm mode (SLOT_APP_ID="") with approval enforcement still runs live PR/approval
  // recheck on the hosted job before build starts, without polling a slot dispatcher.
  const legacyOk = makeOpts();
  legacyOk.options.env.SLOT_APP_ID = "";
  assert.deepEqual(await runWaiter(legacyOk.paginate, legacyOk.options), {
    failures: [], outputs: {},
  });

  const legacyRevoked = makeOpts({}, dismissedReviews);
  legacyRevoked.options.env.SLOT_APP_ID = "";
  const legacyRevokedRes = await runWaiter(legacyRevoked.paginate, legacyRevoked.options);
  assert.equal(legacyRevokedRes.failures.length, 1);
  assert.deepEqual(legacyRevokedRes.outputs, {});

  const legacyDraft = makeOpts({draft: true});
  legacyDraft.options.env.SLOT_APP_ID = "";
  const legacyDraftRes = await runWaiter(legacyDraft.paginate, legacyDraft.options);
  assert.equal(legacyDraftRes.failures.length, 1);
  assert.deepEqual(legacyDraftRes.outputs, {});

  // Slotted approval-enforced mode also blocks draft and closed PRs before assigning a runner.
  for (const prOverride of [{draft: true}, {state: "closed"}]) {
    const blocked = makeOpts(prOverride);
    const blockedRes = await runWaiter(blocked.paginate, blocked.options);
    assert.equal(blockedRes.failures.length, 1);
    assert.deepEqual(blockedRes.outputs, {});
  }

  // Mismatched admitted head SHA or unsupported event fails context validation immediately.
  const mismatchedHead = makeOpts();
  mismatchedHead.options.env.ADMITTED_HEAD_SHA = "d".repeat(40);
  await assert.rejects(
    runWaiter(mismatchedHead.paginate, mismatchedHead.options),
    /Invalid Team CI slot context/,
  );
  await assert.rejects(
    runWaiter(async () => [check], {eventName: "workflow_dispatch"}),
    /Invalid Team CI slot context/,
  );

  // Slotted approval-enforced mode also rejects PRs retargeted away from main.
  const retargeted = makeOpts({base: {ref: "0.18", repo: {full_name: "antgroup/vsag"}}});
  const retargetedRes = await runWaiter(retargeted.paginate, retargeted.options);
  assert.equal(retargetedRes.failures.length, 1);
  assert.deepEqual(retargetedRes.outputs, {});
});

test("the waiter runs hosted and all six internal jobs share its output", () => {
  const slot = workflow.split("\n  slot:\n")[1].split("\n  build:\n")[0];
  assert.match(slot, /runs-on: ubuntu-24\.04/);
  assert.match(slot, /checks: read/);
  assert.match(slot, /if: \(inputs\.slot-app-id != '' \|\| inputs\.approval-enforced\) && needs\.changes\.outputs\.cpp == 'true'/);
  assert.doesNotMatch(slot, /actions\/checkout/);
  const selectedRunner = "runs-on: ${{ inputs.slot-app-id != '' && needs.slot.outputs.runner || inputs.runner }}";
  assert.equal(workflow.split(selectedRunner).length - 1, 3);
  assert.match(workflow, /shard: \[0, 1, 2, 3\]/);
  const build = workflow.split("\n  build:\n")[1].split("\n  tests:\n")[0];
  assert.match(build, /inputs\.slot-app-id == '' && \(\(!inputs\.approval-enforced && needs\.slot\.result == 'skipped'\) \|\| \(inputs\.approval-enforced && needs\.slot\.result == 'success'\)\)/);
  assert.match(build, /needs\.slot\.result == 'success' && needs\.slot\.outputs\.runner != ''/);
});
