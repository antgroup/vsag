'use strict';

const MAIN_REF = 'refs/heads/main';
const CACHE_KEY = /^vsag-ccache-v2-(arm64-asan|x86-tsan-system|x86-tsan-nightly|x86-asan-(?:mkl|openblas-source|simd-(?:avx|sse|generic)))-[0-9a-f]{64}-[0-9]{4}-W(?:0[1-9]|[1-4][0-9]|5[0-3])(?:-([0-9a-f]{40}))?$/;
const MACOS_COMMIT_KEY = /^ccache-build-macos-[0-9a-f]{64}-[0-9a-f]{64}-week-[0-9]{4}-W(?:0[1-9]|[1-4][0-9]|5[0-3])-[0-9a-f]{40}$/;
const SHA_LANES = new Set(['arm64-asan', 'x86-asan-openblas-source', 'x86-tsan-nightly']);
const MAX_PER_LANE = 2;
const MAX_BYTES = 8 * 1024 ** 3;

function managedLane(key) {
  if (MACOS_COMMIT_KEY.test(key)) return 'macos-asan';
  const match = CACHE_KEY.exec(key);
  if (!match || (match[2] && !SHA_LANES.has(match[1]))) return null;
  return match[1];
}

function retentionPlan(caches, maxBytes = MAX_BYTES) {
  const managed = [];
  const ids = new Set();
  for (const entry of caches) {
    const lane = entry.ref === MAIN_REF && managedLane(entry.key);
    if (!lane) continue;
    if (!Number.isSafeInteger(entry.id) || entry.id <= 0 || ids.has(entry.id) ||
        !Number.isSafeInteger(entry.size_in_bytes) || entry.size_in_bytes < 0 ||
        !Number.isFinite(Date.parse(entry.created_at))) {
      throw new Error('Invalid hosted compiler cache inventory');
    }
    ids.add(entry.id);
    managed.push({ ...entry, lane, created: Date.parse(entry.created_at) });
  }
  managed.sort((a, b) => b.created - a.created || b.id - a.id);
  const laneCounts = new Map();
  const kept = [];
  const removed = [];
  for (const cache of managed) {
    const count = laneCounts.get(cache.lane) ?? 0;
    const limit = ['arm64-asan', 'macos-asan'].includes(cache.lane) ? 1 : MAX_PER_LANE;
    if (count < limit) {
      laneCounts.set(cache.lane, count + 1);
      kept.push(cache);
    } else {
      removed.push(cache);
    }
  }

  let retainedBytes = kept.reduce((bytes, cache) => bytes + cache.size_in_bytes, 0);
  // Prefer keeping each lane's newest cache before keeping any rollback generation.
  for (const olderOnly of [true, false]) {
    const newestIds = new Set();
    const seenLanes = new Set();
    for (const cache of kept) {
      if (!seenLanes.has(cache.lane)) newestIds.add(cache.id);
      seenLanes.add(cache.lane);
    }
    for (let i = kept.length - 1; i >= 0 && retainedBytes > maxBytes; i--) {
      const cache = kept[i];
      if (olderOnly && newestIds.has(cache.id)) continue;
      retainedBytes -= cache.size_in_bytes;
      removed.push(cache);
      kept.splice(i, 1);
    }
  }
  return { kept, removed, retainedBytes };
}

async function prune(github, core, context) {
  const run = context.payload.workflow_run;
  const eligible = (context.eventName === 'push' && context.payload.deleted === false) ||
    (context.eventName === 'workflow_run' && context.payload.action === 'completed' &&
      run?.name === 'Branch CI' && run.event === 'push' && run.head_branch === 'main' &&
      run.head_repository?.full_name === 'antgroup/vsag');
  if (!eligible || process.env.GITHUB_WORKFLOW_REF !== 'antgroup/vsag/.github/workflows/maintenance.yml@refs/heads/main' ||
      context.repo.owner !== 'antgroup' || context.repo.repo !== 'vsag' || context.ref !== MAIN_REF) {
    throw new Error('Compiler cache pruning is restricted to the canonical main push maintenance');
  }
  const params = { ...context.repo, ref: MAIN_REF, per_page: 100 };
  const entries = await github.paginate(github.rest.actions.getActionsCacheList, params);
  const { kept, removed, retainedBytes } = retentionPlan(entries);
  for (const cache of removed) {
    core.info(`Removing compiler cache ${cache.id} ${cache.key} (${cache.size_in_bytes} bytes)`);
    try {
      await github.rest.actions.deleteActionsCacheById({ ...context.repo, cache_id: cache.id });
    } catch (error) {
      if (error.status !== 404) throw error;
    }
  }
  core.info(`Managed compiler caches: ${kept.length} retained (${retainedBytes} bytes), ${removed.length} retired`);
}

module.exports = { managedLane, retentionPlan, prune };
