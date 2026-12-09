#!/usr/bin/env python3
"""Release-candidate gate regressions: ref, role, version, SHA, ancestry, tag, dev and
scheduled checks."""
import importlib.util
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'release_candidate', ROOT / 'scripts/release/release_candidate.py')
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)

# Drop inherited GIT_CONFIG_* overrides (e.g. safe.bareRepository) so the fixtures behave
# like a plain CI checkout.
GIT_ENV = {key: value for key, value in os.environ.items() if not key.startswith('GIT_CONFIG_')}
GIT_ENV.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
               GIT_TERMINAL_PROMPT='0')


def git(cwd, *args, env=None):
    done = subprocess.run(['git', '-C', str(cwd), *args], capture_output=True, text=True,
                          env=env or GIT_ENV)
    if done.returncode:
        raise AssertionError('%s failed: %s' % (args, done.stderr))
    return done.stdout.strip()


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.origin = self.root / 'origin.git'
        self.clone = self.root / 'clone'
        self.output = self.root / 'output.txt'
        self.summary = self.root / 'summary.md'
        git(self.root, 'init', '-q', '--bare', '--initial-branch=main', str(self.origin))
        git(self.root, 'clone', '-q', str(self.origin), str(self.clone))
        git(self.clone, 'config', 'user.name', 'Release Test')
        git(self.clone, 'config', 'user.email', 'release@example.com')
        (self.clone / 'main.txt').write_text('a\n')
        git(self.clone, 'add', 'main.txt')
        git(self.clone, 'commit', '-q', '-m', 'a')
        git(self.clone, 'push', '-q', '-u', 'origin', 'main')
        git(self.clone, 'fetch', '-q', 'origin')
        self.a = git(self.clone, 'rev-parse', 'HEAD')
        self.tree = git(self.clone, 'rev-parse', 'HEAD^{tree}')

        git(self.clone, 'checkout', '-q', '-b', 'side')
        (self.clone / 'side.txt').write_text('b\n')
        git(self.clone, 'add', 'side.txt')
        git(self.clone, 'commit', '-q', '-m', 'b')
        self.side = git(self.clone, 'rev-parse', 'HEAD')
        git(self.clone, 'checkout', '-q', 'main')

        git(self.clone, 'tag', 'v1.0.0', self.a)
        git(self.clone, 'push', '-q', 'origin', 'refs/tags/v1.0.0')

    def commit(self, name):
        (self.clone / name).write_text(name + '\n')
        git(self.clone, 'add', name)
        git(self.clone, 'commit', '-q', '-m', name)
        return git(self.clone, 'rev-parse', 'HEAD')

    def invoke(self, repository='antgroup/vsag', ref='refs/heads/main', roles=('maintain',),
               version='2.3.4', sha=None, extra=(), dev=False, index=None,
               scheduled=False):
        args = ['--repository', repository, '--ref', ref]
        for role in roles:
            args += ['--role', role]
        args += ['--version', version, '--sha', self.a if sha is None else sha,
                 '--git-dir', str(self.clone)]
        if dev:
            args.append('--dev')
        if scheduled:
            args.append('--scheduled')
        if index is not None:
            args += ['--index', index]
        args += list(extra)
        environment = dict(GIT_ENV, GITHUB_OUTPUT=str(self.output),
                           GITHUB_STEP_SUMMARY=str(self.summary))
        with patch.dict(os.environ, environment, clear=True):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = candidate.main(args)
        return code, buffer.getvalue()

    def assert_rejected(self, needle, **kwargs):
        code, out = self.invoke(**kwargs)
        self.assertEqual(code, 1, out)
        self.assertIn('::error::', out)
        self.assertIn(needle.lower(), out.lower())
        self.assertFalse(self.output.exists())
        self.assertFalse(self.summary.exists())
        return out


class Success(Base):
    def test_outputs_and_summary(self):
        code, out = self.invoke()
        self.assertEqual(code, 0, out)
        self.assertEqual(out, 'version=2.3.4\ntag=v2.3.4\nsha=%s\npublish=true\n' % self.a)
        self.assertEqual(self.output.read_text(), out)
        summary = self.summary.read_text()
        self.assertTrue(summary.startswith('## Release candidate\n'))
        for value in ('2.3.4', 'v2.3.4', self.a):
            self.assertIn('`%s`' % value, summary)

    def test_uppercase_sha_normalized(self):
        code, out = self.invoke(sha=self.a.upper())
        self.assertEqual(code, 0, out)
        self.assertEqual('sha=%s' % self.a, out.splitlines()[2])

    def test_pinned_sha_survives_main_advancing(self):
        (self.clone / 'later.txt').write_text('c\n')
        git(self.clone, 'add', 'later.txt')
        git(self.clone, 'commit', '-q', '-m', 'c')
        git(self.clone, 'push', '-q', 'origin', 'main')
        git(self.clone, 'fetch', '-q', 'origin')
        self.assertNotEqual(self.a, git(self.clone, 'rev-parse', 'main'))
        code, out = self.invoke()
        self.assertEqual(code, 0, out)
        self.assertIn('sha=%s' % self.a, out)
        self.assertNotIn(git(self.clone, 'rev-parse', 'main'), out)


class Rejections(Base):
    def test_repository(self):
        for repository in ('antgroup/other', 'other/vsag', 'antgroup/vsag '):
            with self.subTest(repository=repository):
                self.assert_rejected('antgroup/vsag', repository=repository)

    def test_ref(self):
        for ref in ('refs/heads/dev', 'refs/tags/v1.0.0', 'main', 'refs/heads/main\n'):
            with self.subTest(ref=ref):
                self.assert_rejected('refs/heads/main', ref=ref)

    def test_roles(self):
        for roles in (('write',), ('triage',), ('read',), ('',), ('admin', 'write')):
            with self.subTest(roles=roles):
                out = self.assert_rejected('Maintain or Admin', roles=roles)
                if roles[-1]:
                    self.assertIn(roles[-1], out)

    def test_allowed_roles(self):
        for roles in (('admin',), ('maintain',), ('Admin',), (' maintain ',),
                      ('MAINTAIN', 'admin')):
            with self.subTest(roles=roles):
                code, out = self.invoke(roles=roles)
                self.assertEqual(code, 0, out)

    def test_versions(self):
        for version in ('1.2', 'v1.2.3', '1.2.3\n', ' 1.2.3', '1.2.3-rc1', '01.2.3',
                        '1.02.3', '1.2.3.4', '1٢.3.4', '1.2.3 '):
            with self.subTest(version=version):
                self.assert_rejected('MAJOR.MINOR.PATCH', version=version)

    def test_shas(self):
        for sha in (self.a[:7], self.a + '\n', 'z' * 40, self.a[:-1] + 'g', ''):
            with self.subTest(sha=sha):
                self.assert_rejected('40 character hex commit id', sha=sha)

    def test_unknown_commit(self):
        self.assert_rejected('not a known commit', sha='0' * 40)

    def test_tree_object_is_not_a_commit(self):
        self.assert_rejected('not a known commit', sha=self.tree)

    def test_side_branch_not_reachable(self):
        self.assert_rejected('not reachable from', sha=self.side)

    def test_existing_tag(self):
        self.assert_rejected('v1.0.0 already exists', version='1.0.0')

    def test_remote_unreachable(self):
        missing = self.root / 'missing.git'
        self.assert_rejected('cannot query tags', version='2.3.4',
                             extra=('--remote', str(missing)))


class DevVersion(Base):
    def test_nearest_tag_and_distance(self):
        nearer = self.commit('b.txt')
        git(self.clone, 'tag', 'v1.1.0', nearer)
        self.commit('c.txt')
        head = self.commit('d.txt')
        # v1.0.0 is three commits back, v1.1.0 only two.
        self.assertEqual(candidate.dev_version(self.clone, head), ('1.2.0.dev2', 'v1.1.0', 2))

    def test_tie_goes_to_highest_base_version(self):
        git(self.clone, 'tag', 'v1.2.0', self.a)
        head = self.commit('b.txt')
        self.assertEqual(candidate.dev_version(self.clone, head), ('1.3.0.dev1', 'v1.2.0', 1))

    def test_ignores_non_strict_tags(self):
        head = self.commit('b.txt')
        for tag in ('v1.2.0-rc1', 'v1.2.3rc1', 'v1.2.3.4'):
            git(self.clone, 'tag', tag, head)
        self.assertEqual(candidate.dev_version(self.clone, head), ('1.1.0.dev1', 'v1.0.0', 1))

    def test_rejects_tagged_commit(self):
        with self.assertRaises(candidate.CandidateError) as raised:
            candidate.dev_version(self.clone, self.a)
        message = str(raised.exception)
        self.assertIn('%s is tagged v1.0.0' % self.a, message)
        self.assertIn('operation=release', message)

    def test_rejects_no_strict_tag(self):
        other = self.root / 'other'
        git(self.root, 'init', '-q', '--initial-branch=main', str(other))
        git(other, 'config', 'user.name', 'Release Test')
        git(other, 'config', 'user.email', 'release@example.com')
        (other / 'only.txt').write_text('only\n')
        git(other, 'add', 'only.txt')
        git(other, 'commit', '-q', '-m', 'only')
        head = git(other, 'rev-parse', 'HEAD')
        git(other, 'tag', 'v1.2.0-rc1', head)
        with self.assertRaises(candidate.CandidateError) as raised:
            candidate.dev_version(other, head)
        self.assertIn('no vX.Y.Z tag is reachable from %s' % head, str(raised.exception))


class DevMode(Base):
    def advance(self, name):
        head = self.commit(name)
        git(self.clone, 'push', '-q', 'origin', 'main')
        git(self.clone, 'fetch', '-q', 'origin')
        return head

    def test_empty_sha_resolves_main_head(self):
        head = self.advance('b.txt')
        code, out = self.invoke(dev=True, version='', sha='')
        self.assertEqual(code, 0, out)
        self.assertEqual(out, 'version=1.1.0.dev1\ntag=\nsha=%s\nindex=\npublish=true\n' % head)
        self.assertEqual(self.output.read_text(), out)
        summary = self.summary.read_text()
        self.assertTrue(summary.startswith('## Dev release candidate\n'))
        for line in ('| Version | `1.1.0.dev1` |', '| Base tag | `v1.0.0` |',
                     '| Distance | `1` |', '| Source SHA | `%s` |' % head,
                     '| Index | `` |'):
            self.assertIn(line, summary)

    def test_ignores_remote_tags(self):
        self.advance('b.txt')
        missing = self.root / 'missing.git'
        code, out = self.invoke(dev=True, version='', sha='',
                                extra=('--remote', str(missing)))
        self.assertEqual(code, 0, out)
        self.assertIn('version=1.1.0.dev1\n', out)

    def test_rejects_non_empty_version(self):
        self.assert_rejected('leave release_version empty', dev=True, version='1.2.3')

    def test_rejects_tagged_commit(self):
        self.assert_rejected('operation=release', dev=True, version='', sha=self.a)

    def test_rejects_bad_sha(self):
        self.assert_rejected('40 character hex commit id', dev=True, version='', sha='abc')

    def test_index_check_passes_when_absent(self):
        self.advance('b.txt')
        with patch.object(candidate, 'FETCH', lambda url: (404, b'')):
            code, out = self.invoke(dev=True, version='', sha='', index='testpypi')
        self.assertEqual(code, 0, out)
        self.assertIn('index=testpypi', out)
        self.assertIn('| Index | `testpypi` |', self.summary.read_text())

    def test_index_check_rejects_existing_version(self):
        self.advance('b.txt')
        payload = json.dumps({'urls': [{
            'filename': 'pyvsag-1.1.0.dev1-cp311-cp311-manylinux_2_28_x86_64.whl',
            'digests': {'sha256': 'c' * 64},
            'url': 'https://example.invalid/wheel',
            'size': 1,
        }]}).encode('utf-8')
        with patch.object(candidate, 'FETCH', lambda url: (200, payload)):
            code, out = self.invoke(dev=True, version='', sha='', index='testpypi')
        self.assertEqual(code, 1, out)
        self.assertIn('::error::', out)
        self.assertIn('pyvsag 1.1.0.dev1 already exists on testpypi; dev versions are '
                      'immutable — publish a newer main commit', out)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.summary.exists())

    def test_index_check_reports_network_errors(self):
        self.advance('b.txt')

        def broken(url):
            raise candidate.PublishError('cannot fetch %s: boom' % url)

        with patch.object(candidate, 'FETCH', broken):
            code, out = self.invoke(dev=True, version='', sha='', index='pypi')
        self.assertEqual(code, 1, out)
        self.assertIn('cannot fetch', out)


class Scheduled(Base):
    """The weekly run reports a skip, not an error, when a dev release has nothing to publish."""

    def advance(self, name):
        head = self.commit(name)
        git(self.clone, 'push', '-q', 'origin', 'main')
        git(self.clone, 'fetch', '-q', 'origin')
        return head

    def payload(self, filename):
        return json.dumps({'urls': [{
            'filename': filename,
            'digests': {'sha256': 'c' * 64},
            'url': 'https://example.invalid/wheel',
            'size': 1,
        }]}).encode('utf-8')

    def test_tagged_head_skips(self):
        code, out = self.invoke(dev=True, version='', sha='', roles=(), scheduled=True)
        self.assertEqual(code, 0, out)
        reason = '%s is tagged v1.0.0' % self.a
        self.assertIn('::notice::Skipping the scheduled dev release: ' + reason, out)
        expected = 'version=\ntag=\nsha=%s\nindex=\npublish=false\n' % self.a
        self.assertEqual(self.output.read_text(), expected)
        self.assertTrue(out.endswith(expected))
        summary = self.summary.read_text()
        self.assertTrue(summary.startswith('## Dev release skipped\n\n'))
        self.assertIn(reason, summary)

    def test_existing_version_skips(self):
        head = self.advance('b.txt')
        payload = self.payload('pyvsag-1.1.0.dev1-cp311-cp311-manylinux_2_28_x86_64.whl')
        with patch.object(candidate, 'FETCH', lambda url: (200, payload)):
            code, out = self.invoke(dev=True, version='', sha='', roles=(),
                                    index='testpypi', scheduled=True)
        self.assertEqual(code, 0, out)
        reason = ('pyvsag 1.1.0.dev1 already exists on testpypi '
                  '(no new main commits since the last dev release)')
        self.assertIn('::notice::Skipping the scheduled dev release: ' + reason, out)
        self.assertEqual(self.output.read_text(),
                         'version=1.1.0.dev1\ntag=\nsha=%s\nindex=testpypi\npublish=false\n'
                         % head)
        self.assertIn(reason, self.summary.read_text())

    def test_fresh_version_publishes(self):
        head = self.advance('b.txt')
        with patch.object(candidate, 'FETCH', lambda url: (404, b'')):
            code, out = self.invoke(dev=True, version='', sha='', roles=(),
                                    index='testpypi', scheduled=True)
        self.assertEqual(code, 0, out)
        self.assertNotIn('::notice::', out)
        self.assertEqual(self.output.read_text(),
                         'version=1.1.0.dev1\ntag=\nsha=%s\nindex=testpypi\npublish=true\n'
                         % head)
        self.assertIn('## Dev release candidate', self.summary.read_text())

    def test_index_network_error_still_fails(self):
        self.advance('b.txt')

        def broken(url):
            raise candidate.PublishError('cannot fetch %s: boom' % url)

        with patch.object(candidate, 'FETCH', broken):
            code, out = self.invoke(dev=True, version='', sha='', roles=(), index='pypi',
                                    scheduled=True)
        self.assertEqual(code, 1, out)
        self.assertIn('::error::', out)
        self.assertIn('cannot fetch', out)
        self.assertFalse(self.output.exists())

    def test_rejects_scheduled_without_dev(self):
        self.assert_rejected('--scheduled is only valid with --dev', roles=(), scheduled=True)

    def test_rejects_scheduled_with_role(self):
        self.assert_rejected('a scheduled run has no initiator role to check', dev=True,
                             version='', sha='', scheduled=True)

    def test_rejects_scheduled_with_sha(self):
        self.assert_rejected('a scheduled dev release always builds the main head', dev=True,
                             version='', sha=self.a, roles=(), scheduled=True)

    def test_rejects_missing_role(self):
        self.assert_rejected('no role was given', roles=())


if __name__ == '__main__':
    unittest.main()
