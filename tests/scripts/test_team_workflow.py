"""Run Team workflow identity and result gates without GitHub or Kubernetes."""
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

from tests.scripts.test_build_benchmark_workflow import job, python_step, step

ROOT = Path(__file__).resolve().parents[2]
TEAM = (ROOT / '.github/workflows/pr-ci-team.yml').read_text()
CALLER = (ROOT / '.github/workflows/pr-ci.yml').read_text()
SPEC = importlib.util.spec_from_file_location('team_test_shards', ROOT / 'scripts/testing/team_test_shards.py')
SHARDS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SHARDS)


class TeamWorkflowTest(unittest.TestCase):
    def environment(self, root):
        return dict(os.environ, TEAM_ARTIFACTS=str(root / 'artifacts'), TEAM_REPOSITORY_ID='123',
                    GITHUB_RUN_ID='456', GITHUB_RUN_ATTEMPT='1', TEAM_HEAD_SHA='a' * 40,
                    TEAM_TEST_SHA='b' * 40, TEAM_IMAGE='example.invalid/image@sha256:' + 'c' * 64,
                    GITHUB_STEP_SUMMARY=str(root / 'step-summary.md'))

    def context(self, env):
        return {key: env[name] for key, name in (
            ('repository_id', 'TEAM_REPOSITORY_ID'), ('run_id', 'GITHUB_RUN_ID'),
            ('run_attempt', 'GITHUB_RUN_ATTEMPT'), ('head_sha', 'TEAM_HEAD_SHA'),
            ('test_sha', 'TEAM_TEST_SHA'), ('image', 'TEAM_IMAGE'))}

    def run_identity_step(self, name, cwd, env, mode):
        if name == 'Verify compatibility artifacts and execution identity':
            self.assertIn('run: *team_consumer_bootstrap', step(TEAM, name))
            name = 'Verify read-only artifacts and execution identity'
        source = python_step(name, TEAM)
        env = dict(env, GITHUB_WORKSPACE=str(cwd.resolve()))
        wrapper = textwrap.dedent('''\
            import os, pathlib, subprocess
            from unittest.mock import patch
            original = pathlib.Path.read_text
            def read_text(path, *args, **kwargs):
                if str(path) == '/proc/self/mountinfo':
                    return '1 2 3 / ' + os.environ['TEAM_ARTIFACTS'] + ' MOUNT_MODE - ext4 /dev/disk MOUNT_MODE\\n'
                return original(path, *args, **kwargs)
            with patch('os.path.ismount', return_value=True), patch.object(pathlib.Path, 'read_text', read_text), patch.object(subprocess, 'check_output', return_value=os.environ['TEAM_TEST_SHA'] + '\\n'):
                exec(SOURCE)
        ''').replace('MOUNT_MODE', mode).replace('SOURCE', repr(source))
        return subprocess.run([sys.executable, '-c', wrapper], cwd=cwd, env=env,
                              capture_output=True, text=True)

    def artifact_metadata(self, root, env):
        meta = root / 'artifacts/meta'
        meta.mkdir(parents=True)
        (root / 'artifacts/build').mkdir()
        source = root / 'artifacts/source'
        source.mkdir()
        (source / 'fixture.txt').write_bytes(b'tracked fixture')
        (source / 'fixture.txt').chmod(0o644)
        context = self.context(env)
        inventory = {'context': context}
        source_manifest = {'schema': 1, 'context': context, 'files': {'fixture.txt': {
            'mode': 0o644, 'size': 15, 'sha256': hashlib.sha256(b'tracked fixture').hexdigest()}}}
        values = {'context.json': context, 'inventory.json': inventory, 'plan.json': {'inventory': inventory},
                  'source.json': source_manifest}
        for name, value in values.items():
            (meta / name).write_text(json.dumps(value))
        self.complete(meta)
        return meta

    def complete(self, meta):
        values = {name: hashlib.sha256((meta / name).read_bytes()).hexdigest()
                  for name in ('context.json', 'inventory.json', 'plan.json', 'source.json')}
        (meta / 'complete.json').write_text(json.dumps(values))

    @unittest.skipUnless(shutil.which('cmake') and shutil.which('ninja'), 'CMake and Ninja required')
    def test_team_lint_runs_after_archive_and_gates_build(self):
        body = step(TEAM, 'Build ASan with 24 compile jobs')
        self.assertIn('LINT_PATTERN: ${{ steps.changed-srcs.outputs.pattern }}', body)
        script = textwrap.dedent(body.split('run: |\n', 1)[1])
        script = script.replace('/usr/bin/time -p ', '').replace('ccache --zero-stats', ':')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'ci-logs').mkdir()
            (root / 'scripts/ci').mkdir(parents=True)
            for name in ('team_lint.sh', 'team_lint.cmake'):
                shutil.copy(ROOT / 'scripts/ci' / name, root / 'scripts/ci')
            (root / 'scripts/linters').mkdir()
            runner = root / 'scripts/linters/run-clang-tidy-20.sh'
            runner.write_text('#!/bin/bash\nset -eu\ntest -f build/archive.a\n'
                              'printf "%s" "${!#}" > trace\nexit "$LINT_EXIT"\n')
            runner.chmod(0o755)
            (root / 'CMakeLists.txt').write_text(textwrap.dedent("""\
                cmake_minimum_required(VERSION 3.18)
                project(VSAG NONE)
                add_library(vsag_static STATIC IMPORTED)
                set_target_properties(vsag_static PROPERTIES IMPORTED_LOCATION "${CMAKE_BINARY_DIR}/archive.a")
                add_custom_command(OUTPUT archive.a COMMAND "${CMAKE_COMMAND}" -E touch archive.a)
            """))
            (root / 'Makefile').write_text(
                'asan:\n\tcmake -G Ninja -B build $(EXTRA_DEFINED)\n'
                '\tif [ -n "$$LINT_PATTERN" ]; then cmake --build build --target team_lint; fi\n')
            missing = subprocess.run(['bash', '-c', script.replace('make asan ', 'true ')],
                                     cwd=root, env=dict(os.environ, TEAM_ARTIFACTS=tmp, COMPILE_JOBS='2',
                                                        EXTRA_DEFINED='', LINT_PATTERN='probe'),
                                     text=True, capture_output=True, timeout=10)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn('Missing Team lint result', missing.stdout)
            pattern = "src/it's $(touch injected).cpp$"
            for changed, code in [('', 0), (pattern, 1), (pattern, 0)]:
                with self.subTest(changed=changed, code=code):
                    env = dict(os.environ, TEAM_ARTIFACTS=tmp, COMPILE_JOBS='2', EXTRA_DEFINED='',
                               LINT_PATTERN=changed, LINT_EXIT=str(code))
                    result = subprocess.run(['bash', '-c', script], cwd=root, env=env,
                                            text=True, capture_output=True, timeout=30)
                    self.assertEqual(result.returncode == 0, code == 0, result.stdout + result.stderr)
                    self.assertEqual((root / 'build/team-lint.ok').exists(), bool(changed and not code))
                    if changed:
                        self.assertEqual((root / 'trace').read_text(), pattern)
                    else:
                        self.assertFalse((root / 'trace').exists())
                    self.assertFalse((root / 'injected').exists())

    def test_lint_base_precedes_build_and_uses_event_sha(self):
        build = job(TEAM, 'build')
        body = step(TEAM, 'Find changed source files')
        self.assertIn('LINT_BASE_SHA: ${{ github.event.pull_request.base.sha }}', body)
        self.assertIn('python3 scripts/linters/prepare_lint_base.py', body)
        self.assertLess(build.index('Find changed source files'), build.index('make asan'))
        self.assertNotIn('git fetch', build)

    def inventory_preflight_fixture(self, root, between_listings=False):
        helper = root / 'scripts/testing/team_test_shards.py'
        helper.parent.mkdir(parents=True)
        shutil.copy(ROOT / 'scripts/testing/team_test_shards.py', helper)
        fixture = textwrap.dedent('''\
            import json, os, sys, time
            from pathlib import Path
            with open(os.environ['LISTING_EVENTS'], 'a') as output:
                output.write(json.dumps({'pid': os.getpid(), 'filter': sys.argv[1]}) + '\\n')
            if os.environ.get('LISTING_SLEEP'):
                time.sleep(30)
            report = Path(sys.argv[sys.argv.index('--out') + 1])
            report.write_text('<MatchingTests><TestCase><Name>fixture</Name><Tags>[ut]</Tags>'
                              '<SourceInfo><File>fixture.cpp</File><Line>1</Line></SourceInfo>'
                              '</TestCase></MatchingTests>')
        ''')
        for relative in ('tools/eval/eval_dataset_test', 'tools/autotune/autotune_test',
                         'tests/eval_monitor_test'):
            binary = root / 'build' / relative
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.write_text('#!' + sys.executable + '\n' + fixture)
            binary.chmod(0o755)
        source = python_step('Publish test inventory and shard plan', TEAM)
        trace_line = next(index for index, line in enumerate(source.splitlines(), 1)
                          if 'filtered = module.listing(' in line)
        wrapper = textwrap.dedent('''\
            import os, signal, sys
            previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
            def trace(frame, event, _arg):
                if (event == 'line' and frame.f_code.co_filename == 'tool-inventory-preflight'
                        and frame.f_lineno == TRACE_LINE):
                    sys.settrace(None)
                    os.kill(os.getpid(), signal.SIGTERM)
                return trace
            if BETWEEN_LISTINGS:
                sys.settrace(trace)
            try:
                exec(compile(SOURCE, 'tool-inventory-preflight', 'exec'))
            finally:
                assert all(signal.getsignal(sig) == handler for sig, handler in previous.items()), 'Signal handlers not restored'
        ''').replace('TRACE_LINE', repr(trace_line)).replace(
            'BETWEEN_LISTINGS', repr(between_listings)).replace('SOURCE', repr(source))
        return wrapper, dict(os.environ, LISTING_EVENTS=str(root / 'listing-events.jsonl'))

    def test_tool_inventory_preflight_preserves_both_listings_for_every_tool(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            wrapper, env = self.inventory_preflight_fixture(root)
            result = subprocess.run([sys.executable, '-c', wrapper], cwd=root, env=env,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            events = [json.loads(line) for line in (root / 'listing-events.jsonl').read_text().splitlines()]
            self.assertEqual([event['filter'] for event in events],
                         ['', '~[daily]~[nightly_matrix]'] * 3)

    def test_tool_inventory_preflight_signal_reaps_running_listing(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=sig), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                wrapper, env = self.inventory_preflight_fixture(root)
                process = subprocess.Popen([sys.executable, '-c', wrapper], cwd=root,
                                           env=dict(env, LISTING_SLEEP='1'),
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                child_pid = None
                try:
                    events = root / 'listing-events.jsonl'
                    deadline = time.monotonic() + 5
                    while (not events.exists() or not events.read_text().strip()) and time.monotonic() < deadline:
                        time.sleep(0.025)
                    self.assertTrue(events.exists(), 'Listing did not start')
                    child_pid = json.loads(events.read_text().splitlines()[0])['pid']
                    process.send_signal(sig)
                    stdout, stderr = process.communicate(timeout=5)
                    self.assertEqual(process.returncode, 128 + sig, stdout + stderr)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(child_pid, 0)
                    self.assertEqual(len(events.read_text().splitlines()), 1)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
                    if child_pid is not None:
                        try:
                            os.killpg(child_pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_tool_inventory_preflight_sigterm_between_listings_stops_next_spawn(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            wrapper, env = self.inventory_preflight_fixture(root, between_listings=True)
            result = subprocess.run([sys.executable, '-c', wrapper], cwd=root, env=env,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 143, result.stdout + result.stderr)
            events = [json.loads(line) for line in (root / 'listing-events.jsonl').read_text().splitlines()]
            self.assertEqual([event['filter'] for event in events], [''])
            self.assertFalse((root / 'ci-logs/tool-inventory/tools/eval/eval_dataset_test/filtered/inventory.xml').exists())

    def test_history_validation_fallback_keeps_workflow_running(self):
        cache_spec = importlib.util.spec_from_file_location('team_cache_hints', ROOT / 'scripts/ci/team_cache.py')
        cache = importlib.util.module_from_spec(cache_spec)
        cache_spec.loader.exec_module(cache)
        start = TEAM.index('          duration_args=()')
        end = TEAM.index('          python3 scripts/testing/team_test_shards.py plan', start)
        source = textwrap.dedent(TEAM[start:end])
        for mode, count in (('valid', 2), ('missing', 0), ('corrupt', 0), ('bad-schema', 0)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                (root / 'scripts/ci').mkdir(parents=True)
                shutil.copy(ROOT / 'scripts/ci/team_cache.py', root / 'scripts/ci/team_cache.py')
                (root / 'ci-logs').mkdir()
                (root / 'cache/snapshot').mkdir(parents=True)
                (root / 'cache/snapshot/object').write_bytes(b'cache entry')
                namespace = dict(image='example.invalid/image@sha256:' + 'a' * 64,
                                 compiler='gcc', arch='x86_64', sanitizer='asan',
                                 build_options='no-pch', path_scheme='canonical')
                (root / 'ci-logs/cache-namespace.json').write_text(json.dumps(namespace))
                history = root / 'cache/history.json'
                history.write_text(json.dumps(dict(schema=1, source_main_sha='1' * 40,
                    inventory_digest='2' * 64, duration_history={'a' * 64: 5.0})))
                cache.generate(root / 'cache/snapshot', root / 'cache/manifest.json', namespace,
                               '1' * 40, history)
                if mode == 'missing':
                    history.unlink()
                elif mode == 'corrupt':
                    history.write_text('{}')
                elif mode == 'bad-schema':
                    history.write_text('{"schema":true}')
                script = source.replace('/__ci/cache', str(root / 'cache'))
                script += '\nprintf "HINT_COUNT=%s\\n" "${#duration_args[@]}"\n'
                result = subprocess.run(['bash', '-e', '-o', 'pipefail', '-c', script], cwd=root,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f'HINT_COUNT={count}', result.stdout)
                if mode != 'valid':
                    self.assertIn('complete inventory without hints', result.stdout)

    def test_every_inline_python_block_compiles(self):
        blocks = list(re.finditer(r"^([ ]+)python3 (?:-I )?- <<'PY'\n(.*?)^\1PY$", TEAM, re.MULTILINE | re.DOTALL))
        self.assertGreaterEqual(len(blocks), 7)  # The removed serial examples block is now in the helper.
        for index, block in enumerate(blocks):
            with self.subTest(index=index):
                compile(textwrap.dedent(block[2]), f'pr-ci-team-inline-{index}', 'exec')

    def test_caller_queue_wraps_whole_workflow_and_does_not_cancel_other_prs(self):
        team = job(CALLER, 'team')
        self.assertIn('queue: max', team)
        self.assertIn('cancel-in-progress: false', team)
        self.assertIn('uses: ./.github/workflows/pr-ci-team.yml', team)
        self.assertNotIn('concurrency:', TEAM)
        self.assertIn("format('pr-ci-{0}', github.event.pull_request.number || github.ref)", CALLER)
        self.assertIn('      runner:\n        type: string\n        default: vsag-linux-x64', TEAM)

    def test_build_publishes_fresh_identity_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / 'artifacts').mkdir()
            cwd = root / 'checkout'
            cwd.mkdir()
            env = self.environment(root)
            result = self.run_identity_step('Prepare shared build and execution identity', cwd, env, 'rw')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((root / 'artifacts/meta/context.json').read_text()), self.context(env))
            self.assertEqual((cwd / 'build').resolve(), (root / 'artifacts/build').resolve())
            repeated = self.run_identity_step('Prepare shared build and execution identity', cwd, env, 'rw')
            self.assertNotEqual(repeated.returncode, 0)

    def test_read_only_mount_and_exact_run_identity_are_required(self):
        for changed in (None, 'TEAM_REPOSITORY_ID', 'GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT', 'TEAM_TEST_SHA', 'TEAM_HEAD_SHA', 'TEAM_IMAGE'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                env = self.environment(root)
                self.artifact_metadata(root, env)
                cwd = root / 'checkout'
                cwd.mkdir()
                if changed:
                    env[changed] += 'different'
                result = self.run_identity_step('Verify read-only artifacts and execution identity', cwd, env, 'ro')
                self.assertEqual(result.returncode == 0, changed is None, result.stderr)
                if changed:
                    self.assertIn('mismatch', result.stderr)
                else:
                    self.assertTrue((cwd / 'build').is_symlink())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            env = self.environment(root)
            self.artifact_metadata(root, env)
            result = self.run_identity_step('Verify read-only artifacts and execution identity', root, env, 'rw')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('read-only', result.stderr)

    def test_missing_and_modified_completion_metadata_fail(self):
        for changed in ('complete.json', 'context.json', 'inventory.json', 'source.json'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                env = self.environment(root)
                meta = self.artifact_metadata(root, env)
                if changed == 'complete.json':
                    (meta / changed).unlink()
                else:
                    (meta / changed).write_text('{}')
                result = self.run_identity_step('Verify read-only artifacts and execution identity', root, env, 'ro')
                self.assertNotEqual(result.returncode, 0)

    def test_single_build_and_four_bounded_test_jobs_keep_diagnostics(self):
        self.assertEqual(TEAM.count('make asan DEBUG_BUILD_DIR="$TEAM_ARTIFACTS/build" COMPILE_JOBS="$COMPILE_JOBS"'), 1)
        self.assertIn("COMPILE_JOBS: '24'", job(TEAM, 'build'))
        tests = job(TEAM, 'tests')
        self.assertIn('shard: [0, 1, 2, 3]', tests)
        self.assertIn('max-parallel: 4', tests)
        self.assertIn('fail-fast: false', tests)
        self.assertIn('--workers 5 --batch-size 32 --batch-target-seconds 25', tests)
        advisory = ('Download build timing diagnostics', 'Report Team execution budget')
        gate_source = TEAM
        for name in advisory:
            gate_source = gate_source.replace(step(TEAM, name), '')
        self.assertNotIn('continue-on-error', gate_source)
        for name in ('Upload build diagnostics', 'Upload test diagnostics', 'Upload small test results'):
            self.assertIn('if: always()', step(TEAM, name))
        self.assertNotIn('Format and helper checks', job(TEAM, 'build'))
        self.assertIn('needs.changes.outputs.cpp == \'true\'', job(TEAM, 'build'))

    def test_diagnostics_keep_logs_and_results_but_exclude_example_working_files(self):
        upload = step(TEAM, 'Upload test diagnostics')
        patterns = re.search(r"          path: \|\n((?:            [^\n]+\n)+)", upload)[1]
        patterns = [line.strip() for line in patterns.splitlines()]
        self.assertEqual(patterns, ['ci-logs/', '!ci-logs/shard-*/example-*/cwd/**',
                                    '!ci-logs/shard-*/example-*/tmp/**'])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kept = {'ci-logs/shard-1/result.json', 'ci-logs/shard-1/example-abc/output.log',
                    'ci-logs/shard-0/batch-0/output.log', 'ci-logs/extras.json'}
            excluded = {'ci-logs/shard-1/example-abc/cwd/index.bin',
                        'ci-logs/shard-1/example-abc/cwd/nested/database/file',
                        'ci-logs/shard-1/example-abc/tmp/scratch.bin',
                        'ci-logs/shard-1/example-abc/tmp/nested/huge-data',
                        'ci-logs/shard-3/example-def/cwd/other-index'}
            for relative in kept | excluded:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('fixture')
            selected = set()
            for pattern in patterns:
                subtract = pattern.startswith('!')
                pattern = pattern.lstrip('!')
                if pattern.endswith('/'):
                    pattern += '**/*'
                found = {str(Path(path).relative_to(root))
                         for path in glob.glob(str(root / pattern), recursive=True)
                         if Path(path).is_file()}
                selected = selected - found if subtract else selected | found
            self.assertEqual(selected, kept)

    def test_consumers_bootstrap_exact_run_source_without_checkout_or_importing_it_first(self):
        build, tests = job(TEAM, 'build'), job(TEAM, 'tests')
        self.assertIn('actions/checkout@v5', build)
        self.assertIn('persist-credentials: false', build)
        self.assertIn('python3 scripts/ci/team_source.py', build)
        self.assertIn('--destination "$TEAM_ARTIFACTS/source"', build)
        self.assertNotIn('actions/checkout', tests)
        bootstrap = step(TEAM, 'Verify read-only artifacts and execution identity')
        self.assertIn("python3 -I - <<'PY'", bootstrap)
        self.assertNotIn('importlib', bootstrap)
        self.assertNotIn('subprocess', bootstrap)
        self.assertNotIn('configure-git-safe-directory', tests)
        self.assertIn("'source.json'", bootstrap)
        self.assertIn('The controller authenticates the run/PVC', bootstrap)
        self.assertIn('/__ci/artifacts/meta/source.json', step(TEAM, 'Upload small test plan'))

    def test_no_pch_build_flag_reaches_cmake_without_changing_sanitizer_scope(self):
        build = job(TEAM, 'build')
        extra = re.search(r"EXTRA_DEFINED: '([^']+)'", build)[1]
        env = dict(os.environ, EXTRA_DEFINED=extra, CMAKE_GENERATOR='Ninja', COMPILE_JOBS='24',
                   VSAG_ENABLE_TOOLS='ON', VSAG_ENABLE_EXAMPLES='ON')
        result = subprocess.run(['make', '--no-print-directory', '-n', 'configure-asan', 'UNAME_S=Linux'],
                                cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ('-DCMAKE_DISABLE_PRECOMPILE_HEADERS=ON', '-DVSAG_USE_SYSTEM_OPENBLAS=ON',
                       '-DCMAKE_BUILD_TYPE=Sanitize', '-DENABLE_ASAN=ON', '-DENABLE_TSAN=OFF',
                       '-DENABLE_CCACHE=ON', '-DENABLE_TESTS=ON', '-DENABLE_TOOLS=ON',
                       '-DENABLE_EXAMPLES=ON', '-DNUM_BUILDING_JOBS=24'):
            self.assertIn(option, result.stdout)

    def test_no_pch_namespace_rejects_the_previous_pch_snapshot(self):
        source = python_step('Restore a private compiler cache', TEAM)
        cache_spec = importlib.util.spec_from_file_location('team_cache', ROOT / 'scripts/ci/team_cache.py')
        cache = importlib.util.module_from_spec(cache_spec)
        cache_spec.loader.exec_module(cache)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / 'ci-logs').mkdir()
            script = "from unittest.mock import patch\nwith patch('subprocess.check_output', return_value='g++ trusted-test\\n'):\n    exec(" + repr(source) + ")"
            result = subprocess.run([sys.executable, '-c', script], cwd=root, env=self.environment(root),
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            namespace = json.loads((root / 'ci-logs/cache-namespace.json').read_text())
            self.assertIn(';CMAKE_DISABLE_PRECOMPILE_HEADERS=ON;', namespace['build_options'])
            old = dict(namespace, build_options=namespace['build_options'].replace(';CMAKE_DISABLE_PRECOMPILE_HEADERS=ON', ''))
            self.assertNotEqual(cache.namespace_id(namespace), cache.namespace_id(old))
            snapshot = root / 'snapshot'
            snapshot.mkdir()
            (snapshot / 'entry').write_bytes(b'trusted compiler cache')
            manifest = root / 'manifest.json'
            cache.generate(snapshot, manifest, old, '1' * 40)
            destination = root / 'private-cache'
            with self.assertRaisesRegex(ValueError, 'namespace mismatch'):
                cache.restore(snapshot, manifest, destination, namespace)
            self.assertFalse(destination.exists())

    @unittest.skipUnless(shutil.which('cmake') and shutil.which('ninja'), 'CMake and Ninja required')
    def test_real_cmake_ninja_build_uses_physical_shared_directory(self):
        command = re.search(r'make asan [^\n]*?(?= 2>&1|\n|$)', step(TEAM, 'Build ASan with 24 compile jobs'))[0]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            checkout = root / 'checkout'
            artifacts = root / 'artifacts'
            physical = artifacts / 'build'
            checkout.mkdir()
            physical.mkdir(parents=True)
            (checkout / 'build').symlink_to(physical, target_is_directory=True)
            # Exercise the actual repository's configure-asan/build-asan recipes.
            (checkout / 'Makefile').write_text((ROOT / 'Makefile').read_text())
            (checkout / 'CMakeLists.txt').write_text(textwrap.dedent("""\
                cmake_minimum_required(VERSION 3.20)
                project(SharedBuildPath NONE)
                add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/smoke.txt"
                    COMMAND "${CMAKE_COMMAND}" -E touch "${CMAKE_CURRENT_BINARY_DIR}/smoke.txt"
                    DEPENDS "${CMAKE_SOURCE_DIR}/input.txt")
                add_custom_target(smoke ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/smoke.txt")
            """))
            (checkout / 'input.txt').write_text('source dependency\n')
            env = dict(os.environ, TEAM_ARTIFACTS=str(artifacts), COMPILE_JOBS='2', CMAKE_GENERATOR='Ninja')
            for _ in range(2):
                result = subprocess.run(['bash', '-eu', '-c', command], cwd=checkout, env=env,
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue((physical / 'smoke.txt').is_file())
                self.assertTrue((checkout / 'build/smoke.txt').is_file())
                # Reconfiguration must also resolve the source from the physical build cwd.
                with (checkout / 'CMakeLists.txt').open('a') as output:
                    output.write('# reconfigure\n')

    def test_all_original_catch2_binaries_and_extra_checks_are_required(self):
        inventory = step(TEAM, 'Publish test inventory and shard plan')
        for binary in ('tests/unittests', 'tests/functests', 'tools/eval/eval_dataset_test',
                       'tools/autotune/autotune_test', 'tests/eval_monitor_test'):
            self.assertIn('--binary ' + binary, inventory)
        self.assertIn("assert default == filtered", inventory)
        self.assertIn('--context "$TEAM_ARTIFACTS/meta/context.json"', inventory)
        self.assertIn('--diagnostics-dir "$PWD/ci-logs/inventory"', inventory)
        self.assertIn("pathlib.Path('ci-logs/tool-inventory')", inventory)
        self.assertNotIn('TemporaryDirectory', inventory)
        compatibility = step(TEAM, 'Check index compatibility')
        self.assertNotIn('matrix.shard', compatibility)
        self.assertLess(compatibility.index('verify_compatibility_cache.py'), compatibility.index('check_compatibility.sh'))
        self.assertNotIn('||', compatibility)
        self.assertIn('--examples-directory examples/cpp', inventory)
        mixed = step(TEAM, 'Run Catch2 shard and assigned examples')
        self.assertIn('--workers 5', mixed)
        self.assertIn('--example-timeout 1800', mixed)
        self.assertNotIn('- name: Run examples', TEAM)
        self.assertIn("EXAMPLES_OUTCOME: ${{ steps.catch2.outcome }}", TEAM)
        self.assertNotIn("matrix.shard == 1 && steps.catch2.outcome", TEAM)
        self.assertIn("module.validate_plan(plan)", step(TEAM, "Verify complete test results"))
        self.assertNotIn("example_shard", TEAM)
        self.assertIn('team_lint.cmake', step(TEAM, 'Build ASan with 24 compile jobs'))
        self.assertIn('clang-tidy-20', (ROOT / 'scripts/ci/team_lint.sh').read_text())

    def test_pr_test_routes_exclude_only_daily_and_nightly_matrices(self):
        selection = "~[daily]~[nightly_matrix]"
        inventory = step(TEAM, "Publish test inventory and shard plan")
        self.assertIn(f"--filter '{selection}'", inventory)
        self.assertIn(f"module.listing(binary, '{selection}'", inventory)
        community = (ROOT / ".github/workflows/pr-ci-community.yml").read_text()
        for suite in ("unittests", "functests"):
            self.assertIn(f"./scripts/testing/test_parallel_by_name.sh {suite} '{selection}'",
                          community)

    def test_summary_downloads_only_small_result_artifacts(self):
        summary = job(TEAM, 'summary')
        self.assertIn('runs-on: ubuntu-24.04', summary)
        self.assertIn('team-plan-', summary)
        self.assertIn('pattern: team-results-', summary)
        self.assertNotIn('team-test-diagnostics-', summary)
        self.assertNotIn('/__ci/artifacts/build', summary)
        uploads = (step(TEAM, 'Upload small test plan') + step(TEAM, 'Upload small test results'))
        self.assertNotIn('build/', uploads)
        self.assertNotIn('publish', uploads)
        merged = step(TEAM, 'Upload merged test summary')
        self.assertIn("!cancelled() && hashFiles('ci-summary/summary.json') != ''", merged)
        self.assertIn('name: team-summary-${{ github.run_id }}-${{ github.run_attempt }}', merged)
        self.assertIn('path: ci-summary/summary.json', merged)
        self.assertIn('if-no-files-found: error', merged)

    def test_hosted_checks_run_parallel_to_build_with_the_same_image_and_commit(self):
        checks = job(TEAM, 'checks')
        self.assertIn('runs-on: ubuntu-24.04', checks)
        self.assertIn('needs: changes', checks)
        self.assertNotIn('needs: build', checks)
        self.assertIn("if: needs.changes.outputs.cpp == 'true'", checks)
        self.assertIn('image: ${{ inputs.image }}', checks)
        self.assertIn('ref: ${{ github.sha }}', checks)
        self.assertIn('persist-credentials: false', checks)
        self.assertIn('permissions:\n      contents: read\n', checks)
        self.assertNotIn('secrets.', checks)
        self.assertNotIn('apt-get', checks)
        self.assertIn('clang-format-20 --version', checks)
        self.assertIn('= "$TEAM_TEST_SHA"', checks)
        body = step(TEAM, 'Format and helper checks')
        self.assertIn('./scripts/format/check_format.sh', body)
        for script in ('configure_git_safe_directory_test.py', 'test_build_benchmark_workflow.py',
                       'test_collect_build_metrics.py', 'test_dependency_workflows.py',
                       'test_team_test_shards.py', 'test_team_mixed.py', 'test_team_workflow.py',
                       'test_team_cache.py', 'test_team_source.py', 'test_compatibility_inputs.py',
                       'test_compatibility_cache.py'):
            self.assertIn('python3 -m unittest tests/scripts/' + script, body)
        self.assertIn("unittest discover -s scripts/linters -p 'test_*.py'", body)
        self.assertIn('needs: [changes, slot]', job(TEAM, 'build'))
        self.assertNotIn('needs: [changes, checks]', job(TEAM, 'build'))
        self.assertIn('needs: [changes, checks, build, tests, compatibility]', job(TEAM, 'summary'))
        self.assertIn('CHECK_RESULT: ${{ needs.checks.result }}', job(TEAM, 'summary'))

    def test_team_gate_fails_closed_and_allows_only_intentional_skip(self):
        body = step(TEAM, 'Require all Team jobs to pass or be intentionally skipped')
        script = textwrap.dedent(body.split('run: |\n', 1)[1])
        for change_result, changed, checks, build, tests, expected in (
            ('success', 'false', 'skipped', 'skipped', 'skipped', True),
            ('success', 'true', 'success', 'success', 'success', True),
            ('success', 'false', 'success', 'skipped', 'skipped', False),
            ('success', 'false', 'skipped', 'success', 'skipped', False),
            ('failure', 'false', 'skipped', 'skipped', 'skipped', False),
            ('success', '', 'skipped', 'skipped', 'skipped', False),
            ('success', 'true', 'failure', 'success', 'success', False),
            ('success', 'true', 'cancelled', 'success', 'success', False),
            ('success', 'true', 'skipped', 'success', 'success', False),
            ('success', 'true', 'success', 'failure', 'skipped', False),
            ('success', 'true', 'success', 'success', 'failure', False),
            ('success', 'true', 'success', 'success', 'cancelled', False),
        ):
            with self.subTest(changed=changed, checks=checks, build=build, tests=tests):
                result = subprocess.run(['bash', '-e', '-c', script], env=dict(os.environ,
                    CHANGE_RESULT=change_result, CPP_CHANGED=changed, CHECK_RESULT=checks,
                    BUILD_RESULT=build, TEST_RESULT=tests,
                    COMPATIBILITY_RESULT='success' if changed == 'true' else 'skipped'))
                self.assertEqual(result.returncode == 0, expected)

    def test_compatibility_is_an_independent_consumer_with_shared_trusted_bootstrap(self):
        compatibility = job(TEAM, 'compatibility')
        tests = job(TEAM, 'tests')
        self.assertIn('name: Team Index Compatibility', compatibility)
        self.assertIn('needs: [build, slot]', compatibility)
        self.assertNotIn('needs: tests', compatibility)
        self.assertNotIn('Check index compatibility', tests)
        self.assertNotIn('COMPATIBILITY_OUTCOME', tests)
        self.assertNotIn('actions/checkout', compatibility)
        self.assertIn('run: &team_consumer_bootstrap |', tests)
        self.assertIn('run: &team_consumer_runtime |', tests)
        self.assertIn('run: *team_consumer_bootstrap', compatibility)
        self.assertIn('run: *team_consumer_runtime', compatibility)
        self.assertEqual(TEAM.count('assert actual_files == set(files)'), 1)
        self.assertNotIn('GH_TOKEN', compatibility)
        for name in ('Upload small compatibility result', 'Upload compatibility diagnostics'):
            self.assertIn('if: always()', step(TEAM, name))
        self.assertIn('team-compatibility-result-', step(TEAM, 'Download small compatibility result'))
        self.assertNotIn('team-compatibility-diagnostics-', job(TEAM, 'summary'))
        for mode, changed in (('ro', False), ('ro', True), ('rw', False)):
            with self.subTest(mode=mode, changed=changed), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                env = self.environment(root)
                self.artifact_metadata(root, env)
                cwd = root / 'checkout'
                cwd.mkdir()
                if changed:
                    env['GITHUB_RUN_ATTEMPT'] = '2'
                result = self.run_identity_step('Verify compatibility artifacts and execution identity', cwd, env, mode)
                self.assertEqual(result.returncode == 0, mode == 'ro' and not changed, result.stderr)

    def test_compatibility_verifier_and_product_failures_propagate(self):
        body = step(TEAM, 'Check index compatibility')
        script = textwrap.dedent(body.split('        run: |\n', 1)[1])
        for verifier_exit, product_exit in ((17, 0), (0, 23), (0, 0)):
            with self.subTest(verifier=verifier_exit, product=product_exit), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / 'scripts/ci').mkdir(parents=True)
                (root / 'ci-logs').mkdir()
                (root / 'scripts/ci/verify_compatibility_cache.py').write_text(
                    f'raise SystemExit({verifier_exit})\n')
                (root / 'scripts/check_compatibility.sh').write_text(
                    f'printf product-ran\nprintf compatibility-log\nexit {product_exit}\n')
                result = subprocess.run(['bash', '-e', '-o', 'pipefail', '-c', script], cwd=root,
                                        env=self.environment(root), capture_output=True, text=True)
                self.assertEqual(result.returncode, verifier_exit or product_exit, result.stderr)
                self.assertEqual('product-ran' in result.stdout, verifier_exit == 0)
                if verifier_exit == 0:
                    self.assertIn('compatibility-log', (root / 'ci-logs/compatibility.log').read_text())

    def test_compatibility_gate_and_record_reject_failure_skip_and_cancel(self):
        body = step(TEAM, 'Require all Team jobs to pass or be intentionally skipped')
        script = textwrap.dedent(body.split('run: |\n', 1)[1])
        for changed, outcome, expected in (('true', 'success', True), ('true', 'failure', False),
                                            ('true', 'cancelled', False), ('true', 'skipped', False),
                                            ('true', '', False), ('false', 'skipped', True),
                                            ('false', 'success', False)):
            with self.subTest(changed=changed, outcome=outcome):
                other = 'success' if changed == 'true' else 'skipped'
                result = subprocess.run(['bash', '-e', '-c', script], env=dict(os.environ,
                    CHANGE_RESULT='success', CPP_CHANGED=changed, CHECK_RESULT=other,
                    BUILD_RESULT=other, TEST_RESULT=other, COMPATIBILITY_RESULT=outcome))
                self.assertEqual(result.returncode == 0, expected)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env = dict(self.environment(root), ARTIFACTS_OUTCOME='failure', COMPATIBILITY_OUTCOME='skipped')
            (root / 'ci-logs').mkdir()
            result = subprocess.run([sys.executable, '-c', python_step('Record compatibility outcome', TEAM)],
                                    cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            record = json.loads((root / 'ci-logs/compatibility-result.json').read_text())
            self.assertEqual(record['context'], self.context(env))
            self.assertEqual((record['artifacts'], record['compatibility']), ('failure', 'skipped'))

    def summary_fixture(self, root, env):
        binary = 'tests/mock'
        cases = [{'binary': binary, 'name': str(index), 'tags': '',
                  'source_file': 'fixture.cpp', 'source_line': index + 1} for index in range(4)]
        for case in cases:
            case['id'] = SHARDS.stable_id(binary, case)
        inventory = SHARDS.sealed({'schema_version': SHARDS.SCHEMA, 'kind': 'inventory', 'seed': 424242,
            'filter': '~[daily]', 'context': self.context(env), 'binaries': {binary: 'd' * 64}, 'tests': cases})
        example = {'sha256': 'e' * 64, 'size': 10}
        example['id'] = SHARDS.example_id('examples/cpp/123_mock', example)
        inventory = SHARDS.sealed({key: item for key, item in inventory.items() if key != 'digest'} |
            {'example_directory': 'examples/cpp', 'examples': {'examples/cpp/123_mock': example}})
        plan = SHARDS.make_plan(inventory, 4)
        SHARDS.write_json(root / 'ci-summary/plan/plan.json', plan)
        script_dir = root / 'scripts/testing'
        script_dir.mkdir(parents=True)
        (script_dir / 'team_test_shards.py').symlink_to(ROOT / 'scripts/testing/team_test_shards.py')
        for shard in plan['shards']:
            index = shard['index']
            directory = root / f'ci-summary/results/team-results-{index}-{env["GITHUB_RUN_ID"]}-{env["GITHUB_RUN_ATTEMPT"]}'
            result = SHARDS.sealed({'schema_version': SHARDS.SCHEMA, 'kind': 'result', 'plan_digest': plan['digest'],
                'context': self.context(env), 'shard': index, 'test_ids': shard['test_ids'], 'seed': 424242,
                'success': True, 'batches': [{'index': 0, 'status': 'passed', 'exit_code': 0, 'binary': binary,
                    'test_ids': shard['test_ids'],
                    'tests': [dict(next(case for case in cases if case['id'] == shard['test_ids'][0]), seconds=1, success=True, skips=0)]}]})
            result = SHARDS.sealed({key: item for key, item in result.items() if key != 'digest'} |
                {'example_binaries': shard['example_binaries'],
                 'examples': [{'binary': name, **example, 'status': 'passed',
                               'exit_code': 0, 'seconds': 1.0} for name in shard['example_binaries']]})
            SHARDS.write_json(directory / f'shard-{index}/result.json', result)
            extras = {'shard': index, 'run_id': env['GITHUB_RUN_ID'], 'run_attempt': env['GITHUB_RUN_ATTEMPT'],
                      'test_sha': env['TEAM_TEST_SHA'], 'catch2': 'success',
                      'examples': 'success'}
            SHARDS.write_json(directory / 'extras.json', extras)
        SHARDS.write_json(root / 'ci-summary/compatibility/compatibility-result.json',
                          {'schema': 1, 'kind': 'compatibility-result', 'context': self.context(env),
                           'artifacts': 'success', 'compatibility': 'success'})

    def test_summary_executes_real_merge_and_rejects_extra_check_failure(self):
        for failure in (None, 'examples', 'case', 'compatibility', 'artifacts', 'missing-compatibility',
                        'compatibility-schema', 'compatibility-extra', 'repository_id', 'run_id',
                        'run_attempt', 'head_sha', 'test_sha', 'image'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                env = self.environment(root)
                self.summary_fixture(root, env)
                if failure == 'examples':
                    path = root / 'ci-summary/results/team-results-1-456-1/extras.json'
                    value = json.loads(path.read_text())
                    value['examples'] = 'failure'
                    path.write_text(json.dumps(value))
                elif failure == 'case':
                    path = root / 'ci-summary/results/team-results-0-456-1/shard-0/result.json'
                    value = json.loads(path.read_text())
                    value['batches'][0]['tests'][0]['success'] = False
                    SHARDS.write_json(path, SHARDS.sealed({key: item for key, item in value.items() if key != 'digest'}))
                elif failure is not None:
                    path = root / 'ci-summary/compatibility/compatibility-result.json'
                    value = json.loads(path.read_text())
                    if failure == 'missing-compatibility':
                        path.unlink()
                    else:
                        if failure in ('compatibility', 'artifacts'):
                            value[failure] = 'failure'
                        elif failure == 'compatibility-schema':
                            value['schema'] = True
                        elif failure == 'compatibility-extra':
                            value['unexpected'] = 'field'
                        else:
                            value['context'][failure] += 'different'
                        path.write_text(json.dumps(value))
                process = subprocess.run([sys.executable, '-c', python_step('Verify complete test results', TEAM)],
                                         cwd=root, env=env, text=True, capture_output=True)
                self.assertEqual(process.returncode == 0, failure is None, process.stderr)
                if failure is None:
                    self.assertTrue(json.loads((root / 'ci-summary/summary.json').read_text())['success'])


if __name__ == '__main__':
    unittest.main()
