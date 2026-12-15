const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const { managedLane, retentionPlan, prune } = require('../../scripts/ci/hosted_cache_policy.cjs');

const main = 'refs/heads/main';
const entry = (id, lane, size, ref = main, week = '49') => ({
  id, ref, size_in_bytes: size, created_at: new Date(id * 1000).toISOString(),
  key: `vsag-ccache-v2-${lane}-${'a'.repeat(64)}-2026-W${week}`,
});

test('restricts deletion to canonical managed keys and keeps only the newest ARM64 snapshot', () => {
  const items = [
    entry(1, 'arm64-asan', 4, main, '47'), entry(2, 'arm64-asan', 4, main, '48'),
    entry(3, 'arm64-asan', 4), entry(4, 'x86-tsan-nightly', 4),
    entry(5, 'x86-tsan-system', 4), entry(6, 'x86-asan-simd-sse', 4),
    entry(7, 'arm64-asan', 4, 'refs/pull/20/merge'), entry(8, 'unmanaged', 4),
    { ...entry(9, 'arm64-asan', 4), key: 'ccache-build-aarch-legacy' },
  ];
  const { kept, removed, retainedBytes } = retentionPlan(items);
  assert.deepEqual(removed.map(x => x.id), [2, 1]);
  assert.deepEqual(kept.map(x => x.id), [6, 5, 4, 3]);
  assert.equal(retainedBytes, 16);
});

test('rotates weekly and commit snapshots together only for per-commit publishers', () => {
  const snapshot = (id, lane) => {
    const cache = entry(id, lane, 4);
    return { ...cache, key: cache.key + '-' + String(id).padStart(40, '0') };
  };
  for (const lane of ['arm64-asan', 'x86-asan-openblas-source', 'x86-tsan-nightly']) {
    const caches = [entry(1, lane, 4), snapshot(2, lane), snapshot(3, lane),
      snapshot(4, 'x86-tsan-system')];
    const plan = retentionPlan(caches);
    assert.deepEqual(plan.kept.map(x => x.id), lane === 'arm64-asan' ? [3] : [3, 2]);
    assert.deepEqual(plan.removed.map(x => x.id), lane === 'arm64-asan' ? [2, 1] : [1]);
  }
});

test('every per-commit Linux writer has a matching pruning rule', () => {
  const action = readFileSync(resolve(__dirname, '../../.github/actions/setup-hosted-compiler-cache/action.yml'), 'utf8');
  const publishers = action.match(/^ +([a-z0-9|-]+)\) key="\$key-\$GITHUB_SHA" ;;/m)[1].split('|');
  const supported = [...action.matchAll(/^ +([a-z0-9|-]+)\) max_size=/gm)].flatMap(m => m[1].split('|'));
  assert.ok(supported.length > 0);
  for (const lane of new Set([...supported, ...publishers])) {
    const key = entry(1, lane, 1).key + '-' + 'a'.repeat(40);
    assert.equal(managedLane(key), publishers.includes(lane) ? lane : null);
  }
});

test('bounds main macOS commit snapshots by count and shared bytes', () => {
  const prefix = 'ccache-build-macos-' + 'a'.repeat(64) + '-' + 'b'.repeat(64) + '-week-2026-W50';
  const mac = id => ({ ...entry(id, '', 3), key: prefix + '-' + String(id).padStart(40, '0') });
  const items = [mac(1), mac(2), mac(3), { ...mac(4), ref: 'refs/heads/1.0' },
    { ...mac(5), key: prefix }, { ...mac(6), key: prefix + '-invalid' }, entry(7, 'arm64-asan', 5)];
  assert.deepEqual(retentionPlan(items).removed.map(x => x.id), [2, 1]);
  assert.deepEqual(retentionPlan(items, 8).removed.map(x => x.id), [2, 1]);
  assert.deepEqual(retentionPlan(items, 8).kept.map(x => x.id), [7, 3]);
});

test('keeps two independent generations of each x86 ASan cache', () => {
  const items = [
    entry(1, 'x86-asan-mkl', 4, main, '47'),
    entry(2, 'x86-asan-openblas-source', 4, main, '48'),
    entry(3, 'x86-asan-mkl', 4, main, '48'),
    entry(4, 'x86-asan-mkl', 4),
    entry(5, 'x86-asan-openblas-source', 4),
    { ...entry(6, 'x86-asan-openblas-source', 4), key: 'ccache-build-x86-asan-openblas-source-legacy' },
    entry(7, 'x86-asan-generic', 4),
  ];
  const { kept, removed, retainedBytes } = retentionPlan(items);
  assert.deepEqual(removed.map(x => x.id), [1]);
  assert.deepEqual(kept.map(x => x.id), [5, 4, 3, 2]);
  assert.equal(retainedBytes, 16);
});

test('drops rollback generations before the latest snapshot of any lane', () => {
  const items = [entry(1, 'x86-tsan-system', 3), entry(2, 'x86-asan-mkl', 4), entry(3, 'x86-asan-mkl', 5)];
  assert.deepEqual(retentionPlan(items, 8).kept.map(x => x.id), [3, 1]);
  assert.deepEqual(retentionPlan(items, 5).kept.map(x => x.id), [3]);
  assert.throws(() => retentionPlan([items[0], items[0]]), /Invalid/);
});

test('prune cannot list or delete caches outside trusted main push maintenance', async () => {
  const repo = { owner: 'antgroup', repo: 'vsag' };
  const trusted = { repo, eventName: 'push', payload: { deleted: false }, ref: main };
  const workflowRef = process.env.GITHUB_WORKFLOW_REF;
  process.env.GITHUB_WORKFLOW_REF = 'antgroup/vsag/.github/workflows/maintenance.yml@refs/heads/main';
  const deleted = [];
  const github = {
    rest: { actions: {
      getActionsCacheList() {},
      async deleteActionsCacheById(request) { deleted.push(request); },
    } },
    async paginate(_method, params) {
      assert.deepEqual(params, { ...repo, ref: main, per_page: 100 });
      return [entry(1, 'arm64-asan', 3), entry(2, 'arm64-asan', 3), entry(3, 'arm64-asan', 3)];
    },
  };
  const core = { info() {} };
  try {
    await assert.rejects(prune(github, core, { ...trusted, eventName: 'workflow_dispatch' }), /restricted/);
    await assert.rejects(prune(github, core, { ...trusted, ref: 'refs/heads/1.1' }), /restricted/);
    await assert.rejects(prune(github, core, { ...trusted, payload: { schedule: '23 3 * * 1' } }), /restricted/);
    const run = { name: 'Branch CI', event: 'push', head_branch: 'main', head_repository: { full_name: 'antgroup/vsag' } };
    const completion = r => ({ ...trusted, eventName: 'workflow_run', payload: { action: 'completed', workflow_run: r } });
    for (const invalid of [{ event: 'pull_request' }, { head_branch: 'other' }, { head_repository: {} }, { name: 'other' }]) {
      await assert.rejects(prune(github, core, completion({ ...run, ...invalid })), /restricted/);
    }
    await assert.rejects(prune(github, core, { ...trusted, payload: { deleted: true } }), /restricted/);
    assert.deepEqual(deleted, []);
    await prune(github, core, completion(run));
    assert.deepEqual(deleted.splice(0), [{ ...repo, cache_id: 2 }, { ...repo, cache_id: 1 }]);
    await prune(github, core, trusted);
    assert.deepEqual(deleted, [{ ...repo, cache_id: 2 }, { ...repo, cache_id: 1 }]);
  } finally {
    if (workflowRef === undefined) delete process.env.GITHUB_WORKFLOW_REF;
    else process.env.GITHUB_WORKFLOW_REF = workflowRef;
  }
});
