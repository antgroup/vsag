#!/usr/bin/env node

/**
 * Resolve the workflow-run job row that owns the currently executing attempt.
 *
 * GitHub does not publish a job row the instant its runner starts, so the first
 * `listJobsForWorkflowRun` response may be empty, may still report the row as
 * queued, or may briefly carry a duplicate row for the same runner while a
 * previous attempt unwinds. The clock used by the Nightly execution window must
 * come from this attempt, so a single lookup is not enough: poll for a bounded
 * period, accept only an unambiguous match, and fail with the observed counts
 * instead of guessing a start time.
 *
 * Polling spends real wall-clock time from the same job/attempt deadline that
 * `scripts/testing/daily_window.py` later re-derives, so it never extends a
 * deadline; it only consumes it. Keep the default budget small.
 */

export const DEFAULT_POLL_INTERVAL_MS = 5000;
export const DEFAULT_POLL_TIMEOUT_MS = 30000;

function sleepMs(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Describe the job rows that matter for one runner, for diagnostics.
 */
export function describeJobs(jobs, runnerName) {
    const rows = jobs.filter((job) => job && job.runner_name === runnerName);
    const inProgress = rows.filter((job) => job.status === 'in_progress');
    const statuses = new Set(rows.map((job) => job.status ?? 'unknown'));
    return {
        jobs: jobs.length,
        rows: rows.length,
        inProgress: inProgress.length,
        missingStart: inProgress.filter((job) => !job.started_at).length,
        statuses: [...statuses].join('/') || 'none'
    };
}

/**
 * Classify one job-list snapshot.
 *
 * Returns `{ job, detail }` when exactly one in-progress row for the runner has
 * a start time, otherwise `{ job: null, detail, reason }`.
 */
export function selectCurrentJob(jobs, runnerName) {
    const detail = describeJobs(jobs, runnerName);
    const inProgress = jobs.filter(
        (job) => job && job.runner_name === runnerName && job.status === 'in_progress'
    );

    if (inProgress.length === 1 && inProgress[0].started_at) {
        return { job: inProgress[0], detail };
    }

    let reason;
    if (inProgress.length === 0) {
        reason = `no in-progress job for runner "${runnerName}"`;
    } else if (inProgress.length > 1) {
        reason = `${inProgress.length} in-progress jobs for runner "${runnerName}" (ambiguous start)`;
    } else {
        reason = `the only in-progress job for runner "${runnerName}" has no started_at`;
    }
    return { job: null, detail, reason };
}

function describeDetail(detail) {
    return (
        `${detail.jobs} job row(s), ${detail.rows} for this runner ` +
        `[status: ${detail.statuses}], ${detail.inProgress} in progress, ` +
        `${detail.missingStart} without started_at`
    );
}

/**
 * Poll `listJobs` until one unambiguous in-progress row with a start time is
 * visible, or until the bounded window is exhausted.
 *
 * `now` and `sleep` are injectable so tests can advance a virtual clock.
 */
export async function resolveCurrentJob({
    listJobs,
    runnerName,
    intervalMs = DEFAULT_POLL_INTERVAL_MS,
    timeoutMs = DEFAULT_POLL_TIMEOUT_MS,
    now = () => Date.now(),
    sleep = sleepMs
}) {
    if (!runnerName) {
        throw new Error(
            'Cannot identify the current job start: RUNNER_NAME is empty, ' +
                'so the current job cannot be matched'
        );
    }

    const deadline = now() + timeoutMs;
    const interval = Math.max(1, intervalMs);
    let attempt = 0;
    let last;

    for (;;) {
        if (attempt > 0 && now() >= deadline) {
            throw new Error(
                `Cannot identify the current job start: ${last.reason}; ` +
                    `${describeDetail(last.detail)}; gave up after ${attempt} lookup(s) ` +
                    `in ${timeoutMs}ms`
            );
        }

        attempt += 1;
        const jobs = await listJobs();
        const snapshot = selectCurrentJob(jobs, runnerName);
        if (snapshot.job) {
            return { job: snapshot.job, detail: snapshot.detail, attempts: attempt };
        }
        last = snapshot;

        await sleep(Math.min(interval, deadline - now()));
    }
}

/**
 * github-script entry point: read the run, resolve this attempt's job row, and
 * return the payload written to `daily-context/attempt-start.json`.
 */
export async function resolveAttemptStart({ github, context, runnerName, ...options }) {
    const run = await github.rest.actions.getWorkflowRun({
        ...context.repo,
        run_id: context.runId
    });
    const { job } = await resolveCurrentJob({
        listJobs: () =>
            github.paginate(github.rest.actions.listJobsForWorkflowRun, {
                ...context.repo,
                run_id: context.runId,
                filter: 'latest',
                per_page: 100
            }),
        runnerName,
        ...options
    });

    return {
        started_at: run.data.run_started_at,
        source_sha: run.data.head_sha,
        attempt: run.data.run_attempt,
        job_started_at: job.started_at,
        job_id: job.id
    };
}
