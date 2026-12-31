import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { resolveAttemptStart } from './daily-execution-window.mjs';

const context = { repo: { owner: 'antgroup', repo: 'vsag' }, runId: 7 };
const run = { run_started_at: '2026-12-17T15:55:00Z', head_sha: 'a'.repeat(40), run_attempt: 2 };
const job = { id: 42, runner_name: 'ci', status: 'in_progress', started_at: '2026-12-17T16:02:06Z' };

function fixture(lookup) {
    const clock = { ms: 0, calls: 0 };
    const actions = {
        getWorkflowRun: async () => ({ data: run }),
        listJobsForWorkflowRun: { defaults: ({ request }) => request }
    };
    const github = {
        rest: { actions },
        paginate: async (request, params) => {
            assert.deepEqual(params, { ...context.repo, run_id: 7, filter: 'latest', per_page: 100 });
            assert.equal(request.retries, 0);
            assert.equal(request.signal.aborted, false);
            clock.signal = request.signal;
            clock.calls++;
            return lookup(clock);
        }
    };
    const options = {
        github, context, runnerName: 'ci',
        now: () => clock.ms,
        sleep: async (ms) => { clock.ms += ms; }
    };
    return { github, clock, resolve: (extra) => resolveAttemptStart({ ...options, ...extra }) };
}

test('the composite action writes the original run and unique job clocks', async () => {
    const action = new URL('../actions/daily-execution-window/action.yml', import.meta.url);
    const script = readFileSync(action, 'utf8').split('script: |')[1].split('    - id: clock')[0];
    const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
    const execute = new AsyncFunction('github', 'context', 'process', 'require', script);
    const env = { GITHUB_WORKSPACE: fileURLToPath(new URL('../../', import.meta.url)), RUNNER_NAME: 'ci' };
    const { github, clock } = fixture(() => [job, { ...job, runner_name: 'other' }, { ...job, status: 'queued' }]);
    const require = createRequire(import.meta.url);
    const writes = [];
    const fs = { writeFileSync: (path, body) => writes.push([path, JSON.parse(body)]) };
    await execute(github, context, { env }, (name) => name === 'fs' ? fs : require(name));
    assert.equal(clock.calls, 1);
    assert.deepEqual(writes, [['daily-context/attempt-start.json', {
        started_at: run.run_started_at, source_sha: run.head_sha, attempt: 2,
        job_started_at: job.started_at, job_id: 42
    }]]);
});

for (const [name, first] of [
    ['empty', []],
    ['queued', [{ ...job, status: 'queued' }]],
    ['missing start', [{ ...job, started_at: null }]],
    ['ambiguous', [job, { ...job, id: 43, started_at: null }]]
]) {
    test(`rechecks a transient snapshot (${name})`, async () => {
        const { resolve, clock } = fixture(({ calls }) => calls === 1 ? first : [job]);
        assert.equal((await resolve()).job_id, 42);
        assert.equal(clock.ms, 5000);
        assert.equal(clock.calls, 2);
    });
}

test('rejects an empty runner before polling', async () => {
    const { resolve, clock } = fixture(() => []);
    await assert.rejects(resolve({ runnerName: '' }), /RUNNER_NAME is empty/);
    assert.equal(clock.calls, 0);
});

test('reports persistent ambiguity and missing timestamps without guessing', async () => {
    const { resolve, clock } = fixture(() => [job, { ...job, id: 43, started_at: null }]);
    await assert.rejects(resolve(), /2 in-progress jobs.*1 without started_at.*6 lookup.*30000ms/);
    assert.equal(clock.ms, 30_000);
});

test('does not start another request when only a partial interval remains', async () => {
    const { resolve, clock } = fixture((time) => { time.ms += 28_000; return []; });
    await assert.rejects(resolve(), /0 in-progress jobs.*1 lookup.*30000ms/);
    assert.equal(clock.ms, 30_000);
});

for (const delay of [25_000, 40_000]) {
    test(`rejects a valid result at ${5000 + delay}ms even before the timer fires`, async () => {
        const { resolve } = fixture((clock) => {
            if (clock.calls === 1) return [];
            clock.ms += delay;
            return [job];
        });
        await assert.rejects(resolve(), new RegExp(`2 lookup.*${5000 + delay}ms`));
    });
}

test('aborts a hung retry and stops waiting even if the client ignores the signal', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { resolve, clock } = fixture(({ calls }) => {
        if (calls === 1) throw Object.assign(new Error('unavailable'), { status: 503 });
        return new Promise(() => {});
    });
    const pending = resolve();
    await new Promise(setImmediate);
    assert.equal(clock.calls, 2);
    clock.ms = 30_000;
    t.mock.timers.tick(30_000);
    await assert.rejects(pending, /HTTP 503.*2 lookup.*30000ms/);
    assert.equal(clock.signal.aborted, true);
});

for (const [status, attempts] of [[403, 1], [502, 4]]) {
    test(`bounds retries for HTTP ${status}`, async () => {
        const error = Object.assign(new Error('request failed'), { status });
        const { resolve, clock } = fixture(() => { throw error; });
        await assert.rejects(resolve(), error);
        assert.equal(clock.calls, attempts);
    });
}
