// Refresh only the job clock. The Python guard still owns the job/attempt cutoff.
export async function resolveAttemptStart({
    github, context, runnerName,
    now = () => performance.now(),
    sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
}) {
    if (!runnerName) throw new Error('Cannot identify the current job start: RUNNER_NAME is empty');

    const params = { ...context.repo, run_id: context.runId };
    const { data: run } = await github.rest.actions.getWorkflowRun(params);
    const controller = new AbortController();
    // github-script v8's paginator forwards only method, URL and headers to each page.
    // Bind the signal to the endpoint and keep retry delays inside our own budget.
    const listJobs = github.rest.actions.listJobsForWorkflowRun.defaults({
        request: { signal: controller.signal, retries: 0 }
    });
    const timeoutMs = 30_000;
    const start = now();
    const remaining = () => timeoutMs - (now() - start);
    let timer;
    const expired = new Promise((resolve) => {
        timer = setTimeout(resolve, timeoutMs);
    });

    let attempts = 0;
    let failures = 0;
    let detail = 'no completed lookup';
    try {
        while (remaining() > 0) {
            if (attempts) await sleep(Math.min(5_000, remaining()));
            if (remaining() <= 0) break;
            attempts++;
            let jobs;
            try {
                // Also stop waiting if a client ignores cancellation.
                jobs = await Promise.race([
                    github.paginate(listJobs, { ...params, filter: 'latest', per_page: 100 }),
                    expired
                ]);
            } catch (error) {
                if (remaining() <= 0) break;
                const retryable = error.status === 429 || error.status >= 500;
                if (!retryable || ++failures > 3) throw error;
                detail = `job lookup returned HTTP ${error.status}`;
                continue;
            }
            if (!jobs || remaining() <= 0) break;

            failures = 0;
            const matches = jobs.filter((job) =>
                job.runner_name === runnerName && job.status === 'in_progress'
            );
            if (matches.length === 1 && matches[0].started_at) {
                return {
                    started_at: run.run_started_at,
                    source_sha: run.head_sha,
                    attempt: run.run_attempt,
                    job_started_at: matches[0].started_at,
                    job_id: matches[0].id
                };
            }
            const missing = matches.filter((job) => !job.started_at).length;
            detail = `${matches.length} in-progress jobs for runner "${runnerName}" ` +
                `(${missing} without started_at, ${jobs.length} total job rows)`;
        }
        throw new Error(
            `Cannot identify the current job start: ${detail}; ` +
            `gave up after ${attempts} lookup(s) in ${Math.round(now() - start)}ms`
        );
    } finally {
        clearTimeout(timer);
        controller.abort();
    }
}
