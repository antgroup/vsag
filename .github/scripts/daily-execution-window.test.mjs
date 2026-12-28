import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import {
    DEFAULT_POLL_INTERVAL_MS,
    DEFAULT_POLL_TIMEOUT_MS,
    describeJobs,
    resolveAttemptStart,
    resolveCurrentJob,
    selectCurrentJob
} from './daily-execution-window.mjs';

const RUNNER = 'dummy';

function job(overrides = {}) {
    return {
        id: 42,
        runner_name: RUNNER,
        status: 'in_progress',
        started_at: '2026-12-17T16:02:06Z',
        ...overrides
    };
}

function virtualClock() {
    let elapsed = 0;
    const sleeps = [];
    return {
        now: () => elapsed,
        sleep: async (ms) => {
            sleeps.push(ms);
            elapsed += ms;
        },
        sleeps,
        elapsed: () => elapsed
    };
}

function sequenceLookup(snapshots) {
    const calls = [];
    return {
        calls,
        listJobs: async () => {
            const snapshot = snapshots[Math.min(calls.length, snapshots.length - 1)];
            calls.push(snapshot);
            return snapshot;
        }
    };
}

describe('describeJobs', () => {
    it('summarizes every row instead of only the matching runner', () => {
        const detail = describeJobs(
            [
                job(),
                job({ id: 7, status: 'queued', started_at: null }),
                job({ id: 8, runner_name: 'other', status: 'completed' })
            ],
            RUNNER
        );
        assert.deepEqual(detail, {
            jobs: 3,
            rows: 2,
            inProgress: 1,
            missingStart: 0,
            statuses: 'in_progress/queued'
        });
    });

    it('reports an empty snapshot as a runner with no rows', () => {
        assert.deepEqual(describeJobs([], RUNNER), {
            jobs: 0,
            rows: 0,
            inProgress: 0,
            missingStart: 0,
            statuses: 'none'
        });
    });
});

describe('selectCurrentJob', () => {
    it('accepts the single in-progress row that carries a start time', () => {
        const { job: selected, detail } = selectCurrentJob([job()], RUNNER);
        assert.equal(selected.id, 42);
        assert.equal(detail.inProgress, 1);
    });

    it('ignores queued rows and rows of other runners', () => {
        const selected = selectCurrentJob(
            [
                job({ id: 1, status: 'queued', started_at: null }),
                job({ id: 2, runner_name: 'someone-else' }),
                job({ id: 3 })
            ],
            RUNNER
        );
        assert.equal(selected.job.id, 3);
    });

    it('never guesses a start time when no row is in progress yet', () => {
        const selected = selectCurrentJob([job({ status: 'queued', started_at: null })], RUNNER);
        assert.equal(selected.job, null);
        assert.match(selected.reason, /no in-progress job/);
    });

    it('refuses to pick one of two in-progress rows', () => {
        const selected = selectCurrentJob([job({ id: 1 }), job({ id: 2 })], RUNNER);
        assert.equal(selected.job, null);
        assert.match(selected.reason, /ambiguous start/);
        assert.equal(selected.detail.inProgress, 2);
    });

    it('refuses the single row when its start time is missing', () => {
        const selected = selectCurrentJob([job({ started_at: null })], RUNNER);
        assert.equal(selected.job, null);
        assert.match(selected.reason, /no started_at/);
        assert.equal(selected.detail.missingStart, 1);
    });
});

describe('resolveCurrentJob', () => {
    it('retries once when the first response has no matching row', async () => {
        const clock = virtualClock();
        const lookup = sequenceLookup([[], [job()]]);

        const result = await resolveCurrentJob({
            listJobs: lookup.listJobs,
            runnerName: RUNNER,
            now: clock.now,
            sleep: clock.sleep
        });

        assert.equal(result.job.id, 42);
        assert.equal(result.attempts, 2);
        assert.equal(lookup.calls.length, 2);
        assert.deepEqual(clock.sleeps, [DEFAULT_POLL_INTERVAL_MS]);
    });

    it('retries when the row appears before its start time is known', async () => {
        const clock = virtualClock();
        const lookup = sequenceLookup([[job({ started_at: null })], [job()]]);

        const result = await resolveCurrentJob({
            listJobs: lookup.listJobs,
            runnerName: RUNNER,
            now: clock.now,
            sleep: clock.sleep
        });

        assert.equal(result.attempts, 2);
        assert.equal(result.job.started_at, '2026-12-17T16:02:06Z');
    });

    it('returns immediately when the first response is already complete', async () => {
        const clock = virtualClock();
        const lookup = sequenceLookup([[job()]]);

        const result = await resolveCurrentJob({
            listJobs: lookup.listJobs,
            runnerName: RUNNER,
            now: clock.now,
            sleep: clock.sleep
        });

        assert.equal(result.attempts, 1);
        assert.deepEqual(clock.sleeps, []);
    });

    it('fails with the observed counts when the ambiguity never resolves', async () => {
        const clock = virtualClock();
        const lookup = sequenceLookup([[job({ id: 1 }), job({ id: 2 })]]);

        await assert.rejects(
            resolveCurrentJob({
                listJobs: lookup.listJobs,
                runnerName: RUNNER,
                intervalMs: 4000,
                timeoutMs: 8000,
                now: clock.now,
                sleep: clock.sleep
            }),
            (error) => {
                assert.match(error.message, /Cannot identify the current job start/);
                assert.match(error.message, /2 in-progress jobs/);
                assert.match(error.message, /gave up after 2 lookup\(s\) in 8000ms/);
                return true;
            }
        );
        assert.equal(lookup.calls.length, 2);
    });

    it('never sleeps past the poll deadline', async () => {
        const clock = virtualClock();
        const lookup = sequenceLookup([[]]);

        await assert.rejects(
            resolveCurrentJob({
                listJobs: lookup.listJobs,
                runnerName: RUNNER,
                intervalMs: 4000,
                timeoutMs: 10000,
                now: clock.now,
                sleep: clock.sleep
            }),
            /no in-progress job for runner "dummy"/
        );

        assert.deepEqual(clock.sleeps, [4000, 4000, 2000]);
        assert.equal(clock.elapsed(), 10000);
        assert.equal(lookup.calls.length, 3);
    });

    it('rejects a missing runner name without querying jobs', async () => {
        const clock = virtualClock();
        const lookup = sequenceLookup([[job()]]);

        await assert.rejects(
            resolveCurrentJob({
                listJobs: lookup.listJobs,
                runnerName: undefined,
                now: clock.now,
                sleep: clock.sleep
            }),
            /RUNNER_NAME is empty/
        );
        assert.equal(lookup.calls.length, 0);
    });

    it('keeps the default poll budget short relative to the job deadline', () => {
        assert.equal(DEFAULT_POLL_INTERVAL_MS, 5000);
        assert.equal(DEFAULT_POLL_TIMEOUT_MS, 30000);
    });
});

describe('resolveAttemptStart', () => {
    it('pairs the run metadata with the resolved job row', async () => {
        const clock = virtualClock();
        const listCalls = [];
        const github = {
            rest: {
                actions: {
                    getWorkflowRun: async () => ({
                        data: {
                            run_started_at: '2026-12-17T15:55:00Z',
                            head_sha: '1095b5b70068ef9d8010cb90faa6e3b8f36c5792',
                            run_attempt: 2
                        }
                    })
                }
            },
            paginate: async (endpoint, params) => {
                listCalls.push(params);
                return [job()];
            }
        };

        const payload = await resolveAttemptStart({
            github,
            context: { repo: { owner: 'antgroup', repo: 'vsag' }, runId: 50089280023 },
            runnerName: RUNNER,
            now: clock.now,
            sleep: clock.sleep
        });

        assert.deepEqual(payload, {
            started_at: '2026-12-17T15:55:00Z',
            source_sha: '1095b5b70068ef9d8010cb90faa6e3b8f36c5792',
            attempt: 2,
            job_started_at: '2026-12-17T16:02:06Z',
            job_id: 42
        });
        assert.deepEqual(listCalls, [
            {
                owner: 'antgroup',
                repo: 'vsag',
                run_id: 50089280023,
                filter: 'latest',
                per_page: 100
            }
        ]);
    });
});
