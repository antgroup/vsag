"""Package-index publication: resolve, plan, verify, download and the report contract."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.release import make_release_manifest as mrm
from scripts.release import publish_index as pub

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/release/publish_index.py'
SMOKE = ROOT / 'scripts/release/smoke_pyvsag.py'
VERSION = '1.2.3'
TAG = 'v1.2.3'
SOURCE_SHA = 'a' * 40
NAMES = tuple(name for name, _ in mrm.expected_files(VERSION, TAG))
WHEELS = tuple(name for name, kind in mrm.expected_files(VERSION, TAG) if kind == 'wheel')
X86_64 = WHEELS[0]
AARCH64 = WHEELS[1]
MACOS = WHEELS[2]
UNEXPECTED = 'pyvsag-1.2.3-py3-none-win_amd64.whl'

EXPECTED_INDEXES = {
    'testpypi': {
        'base': 'https://test.pypi.org',
        'upload': 'https://test.pypi.org/legacy/',
        'simple': 'https://test.pypi.org/simple/',
    },
    'pypi': {
        'base': 'https://pypi.org',
        'upload': 'https://upload.pypi.org/legacy/',
        'simple': 'https://pypi.org/simple/',
    },
}


class FakeResult:
    def __init__(self, returncode, stderr=''):
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = ''


def release_body(entries):
    return 200, json.dumps({'urls': entries}).encode('utf-8')


def remote_file(name, digest='c' * 64, size=1):
    return {
        'filename': name,
        'digests': {'sha256': digest},
        'url': 'https://example.invalid/' + name,
        'size': size,
    }


def fetch_sequence(*responses):
    """A fake fetch returning each response in turn and repeating the final one."""
    state = {'responses': list(responses), 'calls': []}

    def fetch(url):
        state['calls'].append(url)
        index = min(len(state['calls']) - 1, len(state['responses']) - 1)
        response = state['responses'][index]
        if isinstance(response, Exception):
            raise response
        return response

    return fetch, state


class PublishIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.files = self.root / 'files'
        self.files.mkdir()
        for index, name in enumerate(NAMES):
            (self.files / name).write_bytes(f'payload-{index}-'.encode() * 3)
        self.manifest = mrm.create_manifest(
            repository='antgroup/vsag', version=VERSION, tag=TAG, source_sha=SOURCE_SHA,
            run_id=123, run_attempt=1, files_dir=self.files)
        self.emitted = []
        self.emit = self.emitted.append

    def invoke(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                              text=True, cwd=str(ROOT))

    def remote_entries(self, names=None, digest=None):
        entries = []
        for name in WHEELS if names is None else names:
            path = self.files / name
            entries.append(remote_file(name, digest or mrm.sha256_of(path),
                                       path.stat().st_size))
        return entries

    def make_runner(self, files_to_write, failures=0):
        calls = []

        def runner(command):
            calls.append(list(command))
            if len(calls) <= failures:
                return FakeResult(1, 'boom')
            dest = Path(command[command.index('--dest') + 1])
            for name, payload in files_to_write.items():
                (dest / name).write_bytes(payload)
            return FakeResult(0)

        return runner, calls

    # resolve

    def test_indexes_are_pinned(self):
        self.assertEqual(pub.INDEXES, EXPECTED_INDEXES)

    def test_scripts_are_executable_entry_points(self):
        for path in (SCRIPT, SMOKE):
            self.assertTrue(path.is_file())
            self.assertTrue(path.stat().st_mode & 0o111, f'{path} is not executable')
            first = path.read_bytes().splitlines()[0]
            self.assertEqual(first, b'#!/usr/bin/env python3')

    def test_resolve_default_and_explicit(self):
        self.assertEqual(pub.resolve_index(''), 'testpypi')
        self.assertEqual(pub.resolve_index('testpypi'), 'testpypi')
        self.assertEqual(pub.resolve_index('pypi'), 'pypi')

    def test_resolve_rejects_unknown_index(self):
        with self.assertRaises(pub.PublishError):
            pub.resolve_index('pypi2')
        result = self.invoke('resolve', '--index-var', 'pypi2')
        self.assertEqual(result.returncode, 1)
        self.assertIn('::error::', result.stderr)

    def test_resolve_intent_overrides_variable(self):
        intent = self.root / 'intent.json'
        intent.write_text(json.dumps({'tag': TAG, 'index': 'pypi', 'run_id': 7}),
                          encoding='utf-8')
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(pub.resolve_index('testpypi', intent), 'pypi')
        self.assertIn('::warning::', stderr.getvalue())

    def test_resolve_intent_matches_variable(self):
        intent = self.root / 'intent.json'
        intent.write_text(json.dumps({'tag': TAG, 'index': 'testpypi', 'run_id': 7}),
                          encoding='utf-8')
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(pub.resolve_index('testpypi', intent), 'testpypi')
        self.assertEqual(stderr.getvalue(), '')

    def test_resolve_rejects_absent_intent(self):
        with self.assertRaises(pub.PublishError) as raised:
            pub.resolve_index('testpypi', self.root / 'absent.json')
        self.assertIn('does not exist', str(raised.exception))

    def test_resolve_rejects_mismatched_expectations(self):
        intent = self.root / 'intent.json'
        intent.write_text(json.dumps({'tag': TAG, 'index': 'pypi', 'run_id': 7}),
                          encoding='utf-8')
        with self.assertRaises(pub.PublishError) as raised:
            pub.resolve_index('testpypi', intent, expect_tag='v1.2.4')
        message = str(raised.exception)
        self.assertIn(TAG, message)
        self.assertIn('v1.2.4', message)
        with self.assertRaises(pub.PublishError) as raised:
            pub.resolve_index('testpypi', intent, expect_run_id=8)
        message = str(raised.exception)
        self.assertIn('7', message)
        self.assertIn('8', message)

    def test_resolve_accepts_matching_expectations(self):
        intent = self.root / 'intent.json'
        intent.write_text(json.dumps({'tag': TAG, 'index': 'pypi', 'run_id': 7}),
                          encoding='utf-8')
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            index = pub.resolve_index('testpypi', intent, expect_tag=TAG, expect_run_id='7')
        self.assertEqual(index, 'pypi')
        self.assertIn('::warning::', stderr.getvalue())

    def test_resolve_rejects_bad_intent(self):
        intent = self.root / 'intent.json'
        intent.write_text('not json', encoding='utf-8')
        with self.assertRaises(pub.PublishError):
            pub.resolve_index('testpypi', intent)
        intent.write_text(json.dumps({'tag': TAG, 'index': 'pypi'}), encoding='utf-8')
        with self.assertRaises(pub.PublishError):
            pub.resolve_index('testpypi', intent)
        intent.write_text(json.dumps({'tag': TAG, 'index': 'other', 'run_id': 1}),
                          encoding='utf-8')
        with self.assertRaises(pub.PublishError):
            pub.resolve_index('testpypi', intent)

    def test_cli_resolve_outputs_and_appends(self):
        output = self.root / 'output.txt'
        first = self.invoke('resolve', '--index-var', 'pypi', '--output', str(output))
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout.strip(), 'pypi')
        self.assertEqual(first.stderr, '')
        self.assertEqual(output.read_text(encoding='utf-8').splitlines(), [
            'index=pypi',
            'repository-url=https://upload.pypi.org/legacy/',
            'simple-url=https://pypi.org/simple/',
        ])
        second = self.invoke('resolve', '--index-var', '', '--output', str(output))
        self.assertEqual(second.returncode, 0, second.stderr)
        lines = output.read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[3:], [
            'index=testpypi',
            'repository-url=https://test.pypi.org/legacy/',
            'simple-url=https://test.pypi.org/simple/',
        ])

    def test_cli_resolve_intent_wins(self):
        intent = self.root / 'intent.json'
        intent.write_text(json.dumps({'tag': TAG, 'index': 'pypi', 'run_id': 7}),
                          encoding='utf-8')
        output = self.root / 'output.txt'
        result = self.invoke('resolve', '--index-var', 'testpypi', '--intent', str(intent),
                             '--output', str(output))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), 'pypi')
        self.assertIn('::warning::', result.stderr)
        self.assertEqual(output.read_text(encoding='utf-8').splitlines()[0], 'index=pypi')

    def test_cli_resolve_passes_expectations(self):
        intent = self.root / 'intent.json'
        intent.write_text(json.dumps({'tag': TAG, 'index': 'pypi', 'run_id': 7}),
                          encoding='utf-8')
        matching = self.invoke('resolve', '--index-var', 'testpypi', '--intent', str(intent),
                               '--expect-tag', TAG, '--expect-run-id', '7')
        self.assertEqual(matching.returncode, 0, matching.stderr)
        self.assertEqual(matching.stdout.strip(), 'pypi')
        mismatched = self.invoke('resolve', '--index-var', 'testpypi', '--intent', str(intent),
                                 '--expect-tag', TAG, '--expect-run-id', '8')
        self.assertEqual(mismatched.returncode, 1)
        self.assertIn('::error::', mismatched.stderr)
        self.assertIn('8', mismatched.stderr)

    # plan

    def test_plan_uploads_everything_missing(self):
        fetch, state = fetch_sequence((404, b''))
        upload = self.root / 'upload'
        pending = pub.plan('pypi', self.manifest, self.files, upload, fetch=fetch, emit=self.emit)
        self.assertEqual(pending, 3)
        self.assertEqual(sorted(path.name for path in upload.iterdir()), sorted(WHEELS))
        self.assertEqual(self.emitted, [f'upload {name}' for name in WHEELS])
        self.assertIn('https://pypi.org/pypi/pyvsag/1.2.3/json', state['calls'][0])

    def test_plan_skips_matching_wheels(self):
        fetch, _ = fetch_sequence(release_body(self.remote_entries([X86_64])))
        upload = self.root / 'upload'
        pending = pub.plan('testpypi', self.manifest, self.files, upload, fetch=fetch,
                           emit=self.emit)
        self.assertEqual(pending, 2)
        self.assertEqual(self.emitted, [f'skip {X86_64}', f'upload {AARCH64}',
                                        f'upload {MACOS}'])
        self.assertEqual(sorted(path.name for path in upload.iterdir()), sorted(WHEELS[1:]))

    def test_plan_rejects_conflicting_digest(self):
        fetch, _ = fetch_sequence(release_body([remote_file(WHEELS[1], digest='b' * 64)]))
        upload = self.root / 'upload'
        with self.assertRaises(pub.PublishError) as raised:
            pub.plan('pypi', self.manifest, self.files, upload, fetch=fetch, emit=self.emit)
        self.assertIn('conflict', str(raised.exception))
        self.assertIn(WHEELS[1], str(raised.exception))
        # The first wheel was copied before the conflict stopped the plan.
        self.assertEqual(sorted(path.name for path in upload.iterdir()), [X86_64])

    def test_plan_rejects_unexpected_remote_file(self):
        entries = self.remote_entries() + [remote_file(UNEXPECTED)]
        fetch, _ = fetch_sequence(release_body(entries))
        upload = self.root / 'upload'
        with self.assertRaises(pub.PublishError) as raised:
            pub.plan('pypi', self.manifest, self.files, upload, fetch=fetch, emit=self.emit)
        self.assertIn('unexpected', str(raised.exception))
        self.assertIn(UNEXPECTED, str(raised.exception))
        self.assertFalse(upload.exists())

    def test_plan_treats_404_as_no_files(self):
        fetch, _ = fetch_sequence((404, b''))
        upload = self.root / 'upload'
        self.assertEqual(
            pub.plan('testpypi', self.manifest, self.files, upload, fetch=fetch,
                     emit=self.emit),
            3)

    def test_plan_rejects_tampered_source(self):
        (self.files / MACOS).write_bytes(b'tampered payload')
        fetch, _ = fetch_sequence((404, b''))
        with self.assertRaises(pub.PublishError) as raised:
            pub.plan('pypi', self.manifest, self.files, self.root / 'upload', fetch=fetch,
                     emit=self.emit)
        self.assertIn(MACOS, str(raised.exception))
        self.assertIn('does not match', str(raised.exception))

    def test_write_outputs_appends(self):
        output = self.root / 'output.txt'
        pub.write_outputs(output, {'pending': '3'})
        pub.write_outputs(output, {'pending': '0'})
        self.assertEqual(output.read_text(encoding='utf-8').splitlines(),
                         ['pending=3', 'pending=0'])

    # verify

    def test_verify_succeeds_after_polls(self):
        fetch, state = fetch_sequence((404, b''), (404, b''),
                                      release_body(self.remote_entries()))
        sleeps = []
        pub.verify('testpypi', self.manifest, attempts=5, interval=0, fetch=fetch,
                   sleep=sleeps.append, emit=self.emit)
        self.assertEqual(len(state['calls']), 3)
        self.assertEqual(sleeps, [0, 0])
        self.assertEqual(self.emitted, [f'match {name}' for name in WHEELS])

    def test_verify_times_out_listing_missing_wheels(self):
        fetch, state = fetch_sequence((404, b''))
        sleeps = []
        with self.assertRaises(pub.PublishError) as raised:
            pub.verify('pypi', self.manifest, attempts=3, interval=0, fetch=fetch,
                       sleep=sleeps.append, emit=self.emit)
        message = str(raised.exception)
        self.assertIn('timed out', message)
        for name in WHEELS:
            self.assertIn(name, message)
        self.assertEqual(len(state['calls']), 3)
        self.assertEqual(sleeps, [0, 0])

    def test_verify_fails_fast_on_conflict(self):
        entries = self.remote_entries([WHEELS[0], WHEELS[1]]) + [
            remote_file(MACOS, digest='d' * 64, size=1)]
        fetch, state = fetch_sequence(release_body(entries))
        sleeps = []
        with self.assertRaises(pub.PublishError) as raised:
            pub.verify('pypi', self.manifest, attempts=5, interval=0, fetch=fetch,
                       sleep=sleeps.append, emit=self.emit)
        self.assertIn('conflict', str(raised.exception))
        self.assertIn(MACOS, str(raised.exception))
        self.assertEqual(len(state['calls']), 1)
        self.assertEqual(sleeps, [])

    def test_verify_fails_fast_on_unexpected_file(self):
        entries = self.remote_entries() + [remote_file(UNEXPECTED)]
        fetch, state = fetch_sequence(release_body(entries))
        with self.assertRaises(pub.PublishError) as raised:
            pub.verify('pypi', self.manifest, attempts=5, interval=0, fetch=fetch,
                       sleep=lambda seconds: None, emit=self.emit)
        self.assertIn('unexpected', str(raised.exception))
        self.assertIn(UNEXPECTED, str(raised.exception))
        self.assertEqual(len(state['calls']), 1)

    def test_verify_retries_transient_fetch_errors(self):
        fetch, state = fetch_sequence(pub.PublishError('connection reset'),
                                      release_body(self.remote_entries()))
        sleeps = []
        pub.verify('pypi', self.manifest, attempts=2, interval=0, fetch=fetch,
                   sleep=sleeps.append, emit=self.emit)
        self.assertEqual(len(state['calls']), 2)
        self.assertEqual(sleeps, [0])

    # download

    def download(self, platform_tag, files_to_write, failures=0, **kwargs):
        dest = self.root / 'download'
        runner, calls = self.make_runner(files_to_write, failures=failures)
        sleeps = []
        options = {
            'attempts': 5,
            'interval': 0,
            'runner': runner,
            'sleep': sleeps.append,
            'emit': self.emit,
        }
        options.update(kwargs)
        path = pub.download('testpypi', self.manifest, platform_tag, dest, **options)
        return path, calls, sleeps

    def test_download_success(self):
        payload = (self.files / AARCH64).read_bytes()
        path, calls, sleeps = self.download('manylinux_2_28_aarch64', {AARCH64: payload},
                                            python='python3.11')
        self.assertEqual(path, self.root / 'download' / AARCH64)
        self.assertEqual(self.emitted, [str(path)])
        self.assertEqual(sleeps, [])
        self.assertEqual(len(calls), 1)
        command = calls[0]
        self.assertEqual(command[0], 'python3.11')
        self.assertEqual(command[1:3], ['-m', 'pip'])
        for flag in ('--no-deps', '--only-binary', ':all:', '--no-cache-dir'):
            self.assertIn(flag, command)
        self.assertEqual(command[command.index('--index-url') + 1],
                         EXPECTED_INDEXES['testpypi']['simple'])
        self.assertEqual(command[command.index('--dest') + 1],
                         str(self.root / 'download'))
        self.assertEqual(command[-1], f'pyvsag=={VERSION}')

    def test_download_rejects_wrong_wheel(self):
        payload = (self.files / X86_64).read_bytes()
        with self.assertRaises(pub.PublishError) as raised:
            self.download('manylinux_2_28_aarch64', {X86_64: payload})
        self.assertIn('pip did not download', str(raised.exception))
        self.assertIn(AARCH64, str(raised.exception))

    def test_download_rejects_extra_pyvsag_wheel(self):
        payload = (self.files / AARCH64).read_bytes()
        with self.assertRaises(pub.PublishError) as raised:
            self.download('manylinux_2_28_aarch64',
                          {AARCH64: payload, X86_64: payload})
        self.assertIn('unexpected wheel', str(raised.exception))
        self.assertIn(X86_64, str(raised.exception))

    def test_download_rejects_hash_mismatch(self):
        with self.assertRaises(pub.PublishError) as raised:
            self.download('manylinux_2_28_aarch64', {AARCH64: b'corrupt payload'})
        self.assertIn('does not match', str(raised.exception))

    def test_download_retries_then_succeeds(self):
        payload = (self.files / AARCH64).read_bytes()
        path, calls, sleeps = self.download('manylinux_2_28_aarch64', {AARCH64: payload},
                                            failures=2)
        self.assertEqual(path, self.root / 'download' / AARCH64)
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [0, 0])

    def test_download_gives_up_after_attempts(self):
        dest = self.root / 'download'
        runner, calls = self.make_runner({}, failures=5)
        sleeps = []
        with self.assertRaises(pub.PublishError) as raised:
            pub.download('pypi', self.manifest, 'manylinux_2_28_aarch64', dest, attempts=3,
                         interval=0, runner=runner, sleep=sleeps.append, emit=self.emit)
        self.assertIn('after 3 attempts', str(raised.exception))
        self.assertIn('boom', str(raised.exception))
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [0, 0])

    def test_download_rejects_unknown_platform_tag(self):
        with self.assertRaises(pub.PublishError) as raised:
            pub.download('pypi', self.manifest, 'win_amd64', self.root / 'download',
                         runner=lambda command: FakeResult(0), sleep=lambda seconds: None,
                         emit=self.emit)
        self.assertIn('win_amd64', str(raised.exception))

    # report

    def test_report_renders_every_status(self):
        entries = self.remote_entries([X86_64]) + [remote_file(AARCH64, digest='e' * 64)]
        entries.append(remote_file(UNEXPECTED))
        fetch, _ = fetch_sequence(release_body(entries))
        summary = self.root / 'summary.md'
        pub.report('pypi', self.manifest, summary=summary, fetch=fetch, emit=self.emit)
        text = '\n'.join(self.emitted)
        self.assertIn(f'| `{X86_64}` | match |', text)
        self.assertIn(f'| `{AARCH64}` | conflict |', text)
        self.assertIn(f'| `{MACOS}` | missing |', text)
        self.assertIn('Unexpected files:', text)
        self.assertIn(UNEXPECTED, text)
        self.assertIn('### Package index report', summary.read_text(encoding='utf-8'))

    def test_report_never_fails_on_network_errors(self):
        fetch, _ = fetch_sequence(RuntimeError('network down'))
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertIsNone(pub.report('pypi', self.manifest, fetch=fetch,
                                         emit=self.emit))
        self.assertIn('::warning::', stderr.getvalue())
        self.assertIn('network down', stderr.getvalue())
        self.assertEqual(self.emitted, [])

    def test_fetch_release_files_projects_metadata(self):
        entries = self.remote_entries([X86_64])
        fetch, state = fetch_sequence(release_body(entries))
        files = pub.fetch_release_files('testpypi', VERSION, fetch=fetch)
        self.assertEqual(files[X86_64]['sha256'], mrm.sha256_of(self.files / X86_64))
        self.assertEqual(files[X86_64]['size'], (self.files / X86_64).stat().st_size)
        self.assertIn('test.pypi.org/pypi/pyvsag/1.2.3/json', state['calls'][0])
        empty, _ = fetch_sequence((404, b''))
        self.assertEqual(pub.fetch_release_files('pypi', VERSION, fetch=empty), {})

    # absent

    def test_require_absent_passes_when_version_is_missing(self):
        fetch, state = fetch_sequence((404, b''))
        self.assertIsNone(pub.require_absent('testpypi', VERSION, fetch=fetch))
        self.assertIn('test.pypi.org/pypi/pyvsag/1.2.3/json', state['calls'][0])

    def test_require_absent_rejects_published_version(self):
        fetch, _ = fetch_sequence(release_body(self.remote_entries([X86_64, AARCH64])))
        with self.assertRaises(pub.PublishError) as raised:
            pub.require_absent('pypi', VERSION, fetch=fetch)
        self.assertEqual(str(raised.exception),
                         f'pyvsag {VERSION} already exists on pypi (2 files)')

    def test_require_absent_rejects_unknown_index(self):
        with self.assertRaises(pub.PublishError):
            pub.require_absent('pypi2', VERSION, fetch=lambda url: (404, b''))

    def test_cli_absent_prints_when_missing(self):
        buffer = io.StringIO()
        with patch.object(pub, 'fetch_release_files', return_value={}):
            with contextlib.redirect_stdout(buffer):
                code = pub.main(['absent', '--index', 'testpypi', '--version', VERSION])
        self.assertEqual(code, 0)
        self.assertEqual(buffer.getvalue().strip(),
                         f'pyvsag {VERSION} is not on testpypi')

    def test_cli_absent_fails_when_published(self):
        stderr = io.StringIO()
        with patch.object(pub, 'fetch_release_files', return_value={X86_64: {}}):
            with contextlib.redirect_stderr(stderr):
                code = pub.main(['absent', '--index', 'pypi', '--version', VERSION])
        self.assertEqual(code, 1)
        self.assertIn('::error::', stderr.getvalue())
        self.assertIn(f'pyvsag {VERSION} already exists on pypi (1 files)',
                      stderr.getvalue())

    def test_cli_absent_rejects_unknown_index_without_network(self):
        result = self.invoke('absent', '--index', 'pypi2', '--version', VERSION)
        self.assertEqual(result.returncode, 1)
        self.assertIn('::error::', result.stderr)
        self.assertIn('index must be one of', result.stderr)


if __name__ == '__main__':
    unittest.main()
