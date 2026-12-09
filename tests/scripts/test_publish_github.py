"""GitHub publication of the sealed release bundle, exercised against an in-memory API."""
import hashlib
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts.release import make_release_manifest as mrm
from scripts.release import publish_github as pg

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/release/publish_github.py'
REPOSITORY = pg.REPOSITORY
VERSION = '1.2.3'
TAG = 'v1.2.3'
SOURCE_SHA = 'a' * 40
OTHER_SHA = 'b' * 40
NAMES = [name for name, _ in mrm.expected_files(VERSION, TAG)]
API = 'https://api.github.com'


class FakeNotFound(Exception):
    """The fake API has no such resource."""


class FakeGitHub:
    """In-memory GitHub API: refs, releases, assets, runs, jobs and artifacts."""

    api_url = API

    def __init__(self, repository=REPOSITORY):
        self.repository = repository
        self.runs = {}
        self.jobs = {}
        self.artifacts = {}
        self.refs = {}
        self.tag_objects = {}
        self.releases = []
        self.release_assets = {}
        self.asset_bytes = {}
        self.updates = []
        self.calls = []
        self._release_id = 7
        self._asset_id = 100

    # -- seeding helpers -------------------------------------------------------------------
    def new_release(self, tag, draft=True, prerelease=False):
        release_id = self._release_id
        self._release_id += 1
        assets = []
        release = {'id': release_id, 'tag_name': tag, 'draft': draft,
                   'prerelease': prerelease, 'name': tag, 'assets': assets,
                   'upload_url': f'{self.api_url}/repos/{self.repository}'
                                 f'/releases/{release_id}/assets{{?name,label}}'}
        self.release_assets[release_id] = assets
        self.releases.append(release)
        return release

    def add_asset(self, release_id, name, data, state='uploaded', digest=True):
        asset_id = self._asset_id
        self._asset_id += 1
        asset = {'id': asset_id, 'name': name, 'size': len(data), 'state': state,
                 'created_at': '2026-01-01T00:00:00Z'}
        if digest:
            asset['digest'] = 'sha256:' + hashlib.sha256(data).hexdigest()
        self.release_assets[release_id].append(asset)
        self.asset_bytes[asset_id] = bytes(data)
        return asset

    def upload(self, url, source, name):
        """Post a local file to an upload URL; the fake equivalent of a real upload."""
        data = Path(source).read_bytes()
        return self.request('POST', f'{url}?name={urllib.parse.quote(name)}', data=data,
                            headers={'Content-Type': 'application/octet-stream'})

    # -- client surface used by publish_github ---------------------------------------------
    def request(self, method, url_or_path, data=None, headers=None,
                accept='application/vnd.github+json', allow_404=False, raw=False):
        path, params, body = self._split(url_or_path, data)
        self.calls.append((method, path, body))
        try:
            return self._route(method, path, params, body, headers or {})
        except FakeNotFound:
            if allow_404:
                return None
            raise AssertionError(f'unexpected 404: {method} {path}')

    def paginate(self, path, key=None):
        self.calls.append(('PAGINATE', path, None))
        payload = self.request('GET', path)
        if key is None:
            return list(payload or [])
        return list((payload or {}).get(key) or [])

    def download(self, url, dest_path, accept='application/octet-stream'):
        self.calls.append(('DOWNLOAD', url, None))
        path = url
        if path.startswith(self.api_url):
            path = path[len(self.api_url):]
        path = path.split('?', 1)[0].lstrip('/')
        match = re.fullmatch(rf'repos/{re.escape(self.repository)}/releases/assets/(\d+)', path)
        if not match or int(match.group(1)) not in self.asset_bytes:
            raise AssertionError(f'unexpected download: {url}')
        Path(dest_path).write_bytes(self.asset_bytes[int(match.group(1))])
        return Path(dest_path)

    # -- internals --------------------------------------------------------------------------
    @classmethod
    def _split(cls, url_or_path, data):
        url = url_or_path
        if url.startswith(cls.api_url):
            url = url[len(cls.api_url):]
        url = url.lstrip('/')
        path, _, query = url.partition('?')
        return path, dict(urllib.parse.parse_qsl(query)), data

    def _release(self, release_id):
        for release in self.releases:
            if release['id'] == release_id:
                return release
        raise FakeNotFound(release_id)

    def _route(self, method, path, params, body, headers):
        prefix = 'repos/' + self.repository
        base = re.escape(prefix)
        match = re.fullmatch(rf'{base}/actions/runs/(\d+)', path)
        if match and method == 'GET':
            run_id = int(match.group(1))
            if run_id not in self.runs:
                raise FakeNotFound(path)
            return self.runs[run_id]
        match = re.fullmatch(rf'{base}/actions/runs/(\d+)/(jobs|artifacts)', path)
        if match and method == 'GET':
            run_id, kind = int(match.group(1)), match.group(2)
            items = (self.jobs if kind == 'jobs' else self.artifacts).get(run_id, [])
            return {'total_count': len(items), kind: items}
        match = re.fullmatch(rf'{base}/git/ref/tags/(.+)', path)
        if match and method == 'GET':
            name = urllib.parse.unquote(match.group(1))
            if name not in self.refs:
                raise FakeNotFound(path)
            return self.refs[name]
        if path == f'{prefix}/git/refs' and method == 'POST':
            name = body['ref'].split('refs/tags/', 1)[-1]
            ref = {'ref': body['ref'], 'object': {'type': 'commit', 'sha': body['sha']}}
            self.refs[name] = ref
            return ref
        match = re.fullmatch(rf'{base}/git/tags/([0-9a-f]+)', path)
        if match and method == 'GET':
            if match.group(1) not in self.tag_objects:
                raise FakeNotFound(path)
            return self.tag_objects[match.group(1)]
        match = re.fullmatch(rf'{base}/releases/tags/(.+)', path)
        if match and method == 'GET':
            tag = urllib.parse.unquote(match.group(1))
            for release in self.releases:
                if release['tag_name'] == tag:
                    return release
            raise FakeNotFound(path)
        if path == f'{prefix}/releases' and method == 'GET':
            return list(self.releases)
        if path == f'{prefix}/releases' and method == 'POST':
            release = self.new_release(body['tag_name'], draft=bool(body.get('draft')),
                                       prerelease=bool(body.get('prerelease')))
            release['target_commitish'] = body.get('target_commitish')
            return release
        match = re.fullmatch(rf'{base}/releases/(\d+)/assets', path)
        if match:
            release_id = int(match.group(1))
            self._release(release_id)
            if method == 'GET':
                return list(self.release_assets[release_id])
            if method == 'POST':
                name = params.get('name')
                if not name:
                    raise AssertionError('upload without a name')
                if headers.get('Content-Type') != 'application/octet-stream':
                    raise AssertionError('upload without octet-stream content type')
                return self.add_asset(release_id, name, bytes(body))
        match = re.fullmatch(rf'{base}/releases/assets/(\d+)', path)
        if match and method == 'DELETE':
            asset_id = int(match.group(1))
            for assets in self.release_assets.values():
                for asset in list(assets):
                    if asset['id'] == asset_id:
                        assets.remove(asset)
                        self.asset_bytes.pop(asset_id, None)
                        return None
            raise FakeNotFound(path)
        match = re.fullmatch(rf'{base}/releases/(\d+)', path)
        if match:
            release = self._release(int(match.group(1)))
            if method == 'GET':
                return release
            if method == 'PATCH':
                self.updates.append((release['id'], dict(body)))
                release.update(body)
                return release
        raise AssertionError(f'unexpected request: {method} {path}')


class BrokenClient:
    """A client whose every call explodes, for the never-fail report contract."""

    def request(self, *args, **kwargs):
        raise RuntimeError('boom')

    def paginate(self, *args, **kwargs):
        raise RuntimeError('boom')

    def download(self, *args, **kwargs):
        raise RuntimeError('boom')


class PublishGitHubTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.files = self.root / 'files'
        self.files.mkdir()
        for index, name in enumerate(NAMES):
            (self.files / name).write_bytes(f'payload-{index}-'.encode() * 4)
        self.manifest_path = self.root / 'release-manifest.json'
        self.manifest = mrm.create_manifest(REPOSITORY, VERSION, TAG, SOURCE_SHA, 42, 1,
                                            self.files, output=self.manifest_path)
        self.client = FakeGitHub()
        self.outputs = self.root / 'outputs.txt'
        self.summary = self.root / 'summary.md'

    # -- helpers ----------------------------------------------------------------------------
    def asset_items(self):
        items = {name: (self.files / name).read_bytes() for name in NAMES}
        items[pg.MANIFEST_NAME] = self.manifest_path.read_bytes()
        return items

    def expected_map(self):
        expected = {entry['name']: entry for entry in self.manifest['files']}
        expected[pg.MANIFEST_NAME] = {'name': pg.MANIFEST_NAME,
                                      'size': self.manifest_path.stat().st_size,
                                      'sha256': mrm.sha256_of(self.manifest_path)}
        return expected

    def staged_release(self, draft=True, digest=True, prerelease=False):
        release = self.client.new_release(TAG, draft=draft, prerelease=prerelease)
        for name, data in self.asset_items().items():
            self.client.add_asset(release['id'], name, data, digest=digest)
        return release

    def add_run(self, **overrides):
        run = {'id': 42, 'repository': {'full_name': REPOSITORY},
               'path': pg.RELEASE_WORKFLOW, 'event': 'workflow_dispatch',
               'head_branch': 'main', 'status': 'completed'}
        run.update(overrides)
        self.client.runs[42] = run
        self.client.jobs[42] = [{'name': pg.SEAL_JOB, 'conclusion': 'success'}]
        return run

    def add_bundle(self, artifact_id=9, tag=TAG, expired=False, expires_at='2027-01-01T00:00:00Z'):
        self.client.artifacts.setdefault(42, []).append(
            {'id': artifact_id, 'name': 'release-bundle-' + tag, 'expired': expired,
             'expires_at': expires_at})

    def add_intent(self, artifact_id=20, tag=TAG, expired=False,
                   created_at='2026-01-01T00:00:00Z'):
        self.client.artifacts.setdefault(42, []).append(
            {'id': artifact_id, 'name': pg.INTENT_PREFIX + tag, 'expired': expired,
             'created_at': created_at})

    def locate(self, repository=REPOSITORY, ref=pg.REF, roles=('Maintain',), run_id='42'):
        return pg.locate(self.client, repository, ref, list(roles), run_id,
                         output=self.outputs, summary=self.summary)

    def stage(self, sha=SOURCE_SHA):
        return pg.stage(self.client, REPOSITORY, TAG, sha, self.manifest_path, self.files,
                        output=self.outputs)

    def publish(self, allow_public='true', sha=SOURCE_SHA, tag_commit=SOURCE_SHA, **kwargs):
        if tag_commit is not None:
            self.client.refs[TAG] = {'object': {'type': 'commit', 'sha': tag_commit}}
        return pg.publish(self.client, REPOSITORY, TAG, sha, self.manifest_path, self.files,
                          allow_public, **kwargs)

    def upload_calls(self):
        return [call for call in self.client.calls
                if call[0] == 'POST' and call[1].endswith('/assets')]

    # -- locate -----------------------------------------------------------------------------
    def test_locate_success(self):
        self.add_run()
        self.add_bundle()
        self.add_intent()
        with redirect_stdout(io.StringIO()):
            outputs = self.locate(roles=('Maintain', 'admin'))
        self.assertEqual(outputs, {'bundle-artifact-id': '9', 'run-id': '42', 'tag': TAG,
                                   'intent-artifact-id': '20',
                                   'expires-at': '2027-01-01T00:00:00Z'})
        text = self.outputs.read_text(encoding='utf-8')
        self.assertIn('bundle-artifact-id=9\n', text)
        self.assertIn('tag=v1.2.3\n', text)
        self.assertIn('intent-artifact-id=20\n', text)
        summary = self.summary.read_text(encoding='utf-8')
        self.assertIn('Sealed release bundle', summary)
        self.assertIn('release-bundle-v1.2.3', summary)

    def test_locate_requires_a_publication_intent(self):
        self.add_run()
        self.add_bundle()
        with self.assertRaises(pg.PublishError) as raised:
            self.locate()
        self.assertEqual(
            str(raised.exception),
            f'run 42 has no publication intent for {TAG}; the run was not sealed by this '
            'workflow version, start a new release run')
        self.assertFalse(self.outputs.exists())

    def test_locate_rejects_an_expired_intent(self):
        self.add_run()
        self.add_bundle()
        self.add_intent(expired=True)
        with self.assertRaises(pg.PublishError) as raised:
            self.locate()
        self.assertIn('has no publication intent', str(raised.exception))

    def test_locate_accepts_workflow_path_with_ref_suffix(self):
        self.add_run(path=pg.RELEASE_WORKFLOW + '@refs/heads/main')
        self.add_bundle()
        self.add_intent()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(self.locate()['tag'], TAG)

    def test_locate_picks_newest_unexpired_intent(self):
        self.add_run()
        self.add_bundle()
        self.add_intent(artifact_id=10, created_at='2026-01-01T00:00:00Z')
        self.add_intent(artifact_id=11, created_at='2026-02-01T00:00:00Z')
        self.add_intent(artifact_id=12, expired=True, created_at='2026-03-01T00:00:00Z')
        with redirect_stdout(io.StringIO()):
            self.assertEqual(self.locate()['intent-artifact-id'], '11')

    def test_locate_rejects_bad_inputs(self):
        self.add_run()
        self.add_bundle()
        cases = (
            ('must run in', {'repository': 'someone/else'}),
            ('must start from', {'ref': 'refs/heads/dev'}),
            ('may not', {'roles': ('triage',)}),
            ('positive decimal integer', {'run_id': '0'}),
            ('positive decimal integer', {'run_id': 'abc'}),
        )
        for needle, kwargs in cases:
            with self.subTest(needle=needle, kwargs=kwargs):
                with self.assertRaises(pg.PublishError) as raised:
                    self.locate(**kwargs)
                self.assertIn(needle, str(raised.exception))

    def test_locate_rejects_wrong_run_shape(self):
        cases = (
            ('not .github/workflows/release.yml', {'path': '.github/workflows/pr-ci.yml'}),
            ('workflow_dispatch', {'event': 'push'}),
            ('not main', {'head_branch': 'dev'}),
            ('not completed', {'status': 'in_progress'}),
            ('belongs to', {'repository': {'full_name': 'someone/else'}}),
        )
        for needle, overrides in cases:
            with self.subTest(needle=needle):
                self.client.runs.clear()
                self.client.artifacts.clear()
                self.add_run(**overrides)
                self.add_bundle()
                with self.assertRaises(pg.PublishError) as raised:
                    self.locate()
                self.assertIn(needle, str(raised.exception))

    def test_locate_follows_the_configured_release_branch(self):
        self.add_run(head_branch='rehearsal/x')
        self.add_bundle()
        self.add_intent()
        with mock.patch.object(pg, 'REF', 'refs/heads/rehearsal/x'):
            with redirect_stdout(io.StringIO()):
                self.locate(ref='refs/heads/rehearsal/x')
            self.client.runs[42]['head_branch'] = 'main'
            with self.assertRaises(pg.PublishError) as raised:
                self.locate(ref='refs/heads/rehearsal/x')
        self.assertIn('not rehearsal/x', str(raised.exception))

    def test_locate_requires_a_successful_seal_job(self):
        self.add_run()
        self.add_bundle()
        self.client.jobs[42] = [{'name': pg.SEAL_JOB, 'conclusion': 'failure'}]
        with self.assertRaises(pg.PublishError) as raised:
            self.locate()
        self.assertIn('no successful', str(raised.exception))

    def test_locate_requires_exactly_one_bundle(self):
        self.add_run()
        with self.assertRaises(pg.PublishError) as raised:
            self.locate()
        self.assertIn('no sealed release bundle', str(raised.exception))

        self.add_bundle()
        self.add_bundle(artifact_id=10, tag='v1.2.4')
        with self.assertRaises(pg.PublishError) as raised:
            self.locate()
        self.assertIn('2 sealed release bundles', str(raised.exception))

    def test_locate_rejects_expired_bundle(self):
        self.add_run()
        self.add_bundle(expired=True)
        with self.assertRaises(pg.PublishError) as raised:
            self.locate()
        self.assertIn('expired', str(raised.exception))
        self.assertIn('release workflow again', str(raised.exception))

    # -- tag --------------------------------------------------------------------------------
    def test_tag_creates_missing_tag(self):
        outputs = pg.tag(self.client, REPOSITORY, TAG, SOURCE_SHA.upper(), output=self.outputs)
        self.assertEqual(outputs, {'state': 'created', 'tag': TAG, 'sha': SOURCE_SHA})
        self.assertEqual(self.client.refs[TAG],
                         {'ref': 'refs/tags/' + TAG, 'object': {'type': 'commit',
                                                                'sha': SOURCE_SHA}})
        self.assertIn('state=created\n', self.outputs.read_text(encoding='utf-8'))

    def test_tag_accepts_existing_tag(self):
        self.client.refs[TAG] = {'object': {'type': 'commit', 'sha': SOURCE_SHA}}
        outputs = pg.tag(self.client, REPOSITORY, TAG, SOURCE_SHA, output=self.outputs)
        self.assertEqual(outputs['state'], 'existing')
        self.assertFalse([call for call in self.client.calls if call[0] == 'POST'])

    def test_tag_rejects_mismatch(self):
        self.client.refs[TAG] = {'object': {'type': 'commit', 'sha': OTHER_SHA}}
        with self.assertRaises(pg.PublishError) as raised:
            pg.tag(self.client, REPOSITORY, TAG, SOURCE_SHA)
        self.assertEqual(str(raised.exception),
                         f'tag {TAG} points to {OTHER_SHA}, not {SOURCE_SHA}')

    def test_tag_resolves_annotated_tag(self):
        annotated = 'c' * 40
        self.client.refs[TAG] = {'object': {'type': 'tag', 'sha': annotated}}
        self.client.tag_objects[annotated] = {'object': {'type': 'commit', 'sha': SOURCE_SHA}}
        self.assertEqual(pg.tag(self.client, REPOSITORY, TAG, SOURCE_SHA)['state'], 'existing')

    def test_tag_rejects_annotated_tag_to_tree(self):
        annotated = 'c' * 40
        self.client.refs[TAG] = {'object': {'type': 'tag', 'sha': annotated}}
        self.client.tag_objects[annotated] = {'object': {'type': 'tree', 'sha': 'd' * 40}}
        with self.assertRaises(pg.PublishError) as raised:
            pg.tag(self.client, REPOSITORY, TAG, SOURCE_SHA)
        self.assertIn('not a commit', str(raised.exception))

    # -- stage ------------------------------------------------------------------------------
    def test_stage_creates_draft_and_uploads_seven(self):
        with redirect_stdout(io.StringIO()):
            outputs = self.stage()
        self.assertEqual(len(self.client.releases), 1)
        release = self.client.releases[0]
        self.assertTrue(release['draft'])
        self.assertEqual(outputs, {'release-id': str(release['id']), 'draft': 'true'})
        created = [call for call in self.client.calls
                   if call[0] == 'POST' and call[1] == f'repos/{REPOSITORY}/releases']
        self.assertEqual(created[0][2], {'tag_name': TAG, 'target_commitish': SOURCE_SHA,
                                         'name': TAG, 'draft': True, 'prerelease': False,
                                         'generate_release_notes': True})
        assets = {asset['name']: asset for asset in self.client.release_assets[release['id']]}
        self.assertEqual(sorted(assets), sorted(self.asset_items()))
        for name, data in self.asset_items().items():
            self.assertEqual(assets[name]['size'], len(data))
            self.assertEqual(assets[name]['digest'], 'sha256:' + hashlib.sha256(data).hexdigest())
        self.assertIn(f'release-id={release["id"]}\n', self.outputs.read_text(encoding='utf-8'))

    def test_stage_skips_matching_assets(self):
        release = self.staged_release()
        before = [asset['id'] for asset in self.client.release_assets[release['id']]]
        with redirect_stdout(io.StringIO()):
            outputs = self.stage()
        self.assertEqual(outputs['draft'], 'true')
        self.assertEqual(self.upload_calls(), [])
        self.assertEqual([asset['id'] for asset in self.client.release_assets[release['id']]],
                         before)

    def test_stage_replaces_incomplete_upload(self):
        release = self.staged_release()
        old = next(asset for asset in self.client.release_assets[release['id']]
                   if asset['name'] == NAMES[0])
        old['state'] = 'starter'
        with redirect_stdout(io.StringIO()):
            self.stage()
        assets = {asset['name']: asset for asset in self.client.release_assets[release['id']]}
        self.assertEqual(len(assets), len(self.asset_items()))
        self.assertNotEqual(assets[NAMES[0]]['id'], old['id'])
        self.assertEqual(assets[NAMES[0]]['state'], 'uploaded')
        self.assertIn(('DELETE', f'repos/{REPOSITORY}/releases/assets/{old["id"]}', None),
                      self.client.calls)

    def test_stage_conflict_never_deletes(self):
        release = self.staged_release()
        target = next(asset for asset in self.client.release_assets[release['id']]
                      if asset['name'] == NAMES[2])
        self.client.asset_bytes[target['id']] = b'corrupted payload'
        target['size'] = len(b'corrupted payload')
        with self.assertRaises(pg.PublishError) as raised:
            self.stage()
        self.assertIn(NAMES[2], str(raised.exception))
        self.assertIn('does not match manifest', str(raised.exception))
        self.assertFalse([call for call in self.client.calls if call[0] == 'DELETE'])
        self.assertIn(target, self.client.release_assets[release['id']])

    def test_stage_conflict_on_digest_only(self):
        release = self.staged_release()
        target = next(asset for asset in self.client.release_assets[release['id']]
                      if asset['name'] == NAMES[4])
        target['digest'] = 'sha256:' + 'f' * 64
        with self.assertRaises(pg.PublishError) as raised:
            self.stage()
        self.assertIn('does not match manifest', str(raised.exception))
        self.assertFalse([call for call in self.client.calls if call[0] == 'DELETE'])

    def test_stage_rejects_unexpected_asset(self):
        release = self.staged_release()
        self.client.add_asset(release['id'], 'notes.txt', b'extra')
        with self.assertRaises(pg.PublishError) as raised:
            self.stage()
        self.assertIn('unexpected assets', str(raised.exception))
        self.assertIn('notes.txt', str(raised.exception))
        self.assertEqual(self.upload_calls(), [])

    def test_stage_rejects_ambiguous_releases(self):
        self.client.new_release(TAG)
        self.client.new_release(TAG)
        with self.assertRaises(pg.PublishError) as raised:
            self.stage()
        self.assertIn('2 releases use tag', str(raised.exception))

    def test_stage_falls_back_to_download_without_digest(self):
        release = self.client.new_release(TAG)
        for name, data in self.asset_items().items():
            self.client.add_asset(release['id'], name, data, digest=False)
        with redirect_stdout(io.StringIO()):
            outputs = self.stage()
        self.assertEqual(outputs['draft'], 'true')
        self.assertEqual(self.upload_calls(), [])
        downloads = [call for call in self.client.calls if call[0] == 'DOWNLOAD']
        self.assertEqual(len(downloads), len(self.asset_items()))

    def test_stage_verifies_a_complete_public_release(self):
        self.staged_release(draft=False)
        with redirect_stdout(io.StringIO()):
            outputs = self.stage()
        self.assertEqual(outputs['draft'], 'false')
        self.assertEqual(self.upload_calls(), [])

    def test_stage_clears_the_prerelease_flag_on_a_draft(self):
        release = self.staged_release(prerelease=True)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            outputs = self.stage()
        self.assertEqual(outputs['draft'], 'true')
        self.assertFalse(release['prerelease'])
        self.assertEqual(self.client.updates, [(release['id'], {'prerelease': False})])
        self.assertEqual(self.upload_calls(), [])
        self.assertIn('cleared the prerelease flag on the draft', stdout.getvalue())

    def test_stage_rejects_a_public_prerelease(self):
        self.staged_release(draft=False, prerelease=True)
        with self.assertRaises(pg.PublishError) as raised:
            self.stage()
        self.assertEqual(str(raised.exception),
                         f'public release {TAG} is marked as a prerelease; repair it manually')
        self.assertEqual(self.client.updates, [])
        self.assertEqual(self.upload_calls(), [])
        self.assertFalse([call for call in self.client.calls if call[0] == 'DELETE'])

    def test_stage_never_changes_an_incomplete_public_release(self):
        release = self.staged_release(draft=False)
        assets = self.client.release_assets[release['id']]
        assets[0]['state'] = 'starter'
        del assets[1]
        with self.assertRaises(pg.PublishError) as raised:
            self.stage()
        self.assertIn('public release', str(raised.exception))
        self.assertEqual(self.upload_calls(), [])
        self.assertFalse([call for call in self.client.calls if call[0] == 'DELETE'])

    def test_stage_rejects_manifest_for_other_commit(self):
        with self.assertRaises(pg.PublishError) as raised:
            self.stage(sha=OTHER_SHA)
        self.assertIn('manifest was sealed from', str(raised.exception))

    def test_stage_rejects_missing_local_file(self):
        self.client.new_release(TAG)
        (self.files / NAMES[0]).unlink()
        with self.assertRaises(pg.PublishError) as raised:
            self.stage()
        self.assertIn('missing local release file', str(raised.exception))

    # -- publish ----------------------------------------------------------------------------
    def test_publish_keeps_draft_when_not_allowed(self):
        release = self.staged_release()
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            outputs = self.publish('false', output=self.outputs, summary=self.summary)
        self.assertEqual(outputs['public'], 'false')
        self.assertTrue(release['draft'])
        self.assertEqual(self.client.updates, [])
        self.assertIn('::notice::', stdout.getvalue())
        self.assertIn('kept as draft', stdout.getvalue())
        self.assertIn('public=false\n', self.outputs.read_text(encoding='utf-8'))
        self.assertIn('Release publication', self.summary.read_text(encoding='utf-8'))

    def test_publish_makes_release_public(self):
        release = self.staged_release()
        with redirect_stdout(io.StringIO()):
            outputs = self.publish('true')
        self.assertEqual(outputs['public'], 'true')
        self.assertFalse(release['draft'])
        self.assertEqual(self.client.updates, [(release['id'], {'draft': False})])

    def test_publish_accepts_already_public_release(self):
        self.staged_release(draft=False)
        with redirect_stdout(io.StringIO()):
            outputs = self.publish('true')
        self.assertEqual(outputs['public'], 'true')
        self.assertEqual(self.client.updates, [])

    def test_publish_rejects_missing_asset(self):
        release = self.staged_release()
        assets = self.client.release_assets[release['id']]
        assets.remove(next(asset for asset in assets if asset['name'] == NAMES[1]))
        with self.assertRaises(pg.PublishError) as raised:
            self.publish('true')
        self.assertIn('missing release asset', str(raised.exception))
        self.assertTrue(release['draft'])

    def test_publish_rejects_conflict_and_unexpected(self):
        release = self.staged_release()
        target = next(asset for asset in self.client.release_assets[release['id']]
                      if asset['name'] == NAMES[3])
        target['digest'] = 'sha256:' + 'f' * 64
        self.client.add_asset(release['id'], 'stray.bin', b'stray')
        with self.assertRaises(pg.PublishError) as raised:
            self.publish('true')
        message = str(raised.exception)
        self.assertIn('does not match manifest', message)
        self.assertIn('unexpected asset', message)
        self.assertTrue(release['draft'])

    def test_publish_rejects_a_draft_marked_prerelease(self):
        release = self.staged_release(prerelease=True)
        with self.assertRaises(pg.PublishError) as raised:
            self.publish('true')
        self.assertIn('marked as a prerelease', str(raised.exception))
        self.assertTrue(release['draft'])
        self.assertEqual(self.client.updates, [])

    def test_publish_requires_release(self):
        with self.assertRaises(pg.PublishError) as raised:
            self.publish('true')
        self.assertIn('no release exists', str(raised.exception))

    def test_publish_rejects_manifest_for_other_commit(self):
        self.staged_release()
        other_path = self.root / 'other-manifest.json'
        mrm.create_manifest(REPOSITORY, VERSION, TAG, OTHER_SHA, 42, 1, self.files,
                            output=other_path)
        with self.assertRaises(pg.PublishError) as raised:
            pg.publish(self.client, REPOSITORY, TAG, SOURCE_SHA, other_path, self.files, 'true')
        self.assertIn('manifest was sealed from', str(raised.exception))

    def test_publish_rejects_tag_pointing_elsewhere(self):
        release = self.staged_release()
        with self.assertRaises(pg.PublishError) as raised:
            self.publish('true', tag_commit=OTHER_SHA)
        self.assertEqual(str(raised.exception),
                         f'tag {TAG} points to {OTHER_SHA}, not {SOURCE_SHA}')
        self.assertTrue(release['draft'])
        self.assertEqual(self.client.updates, [])

    def test_publish_rejects_missing_tag_without_touching_the_release(self):
        release = self.staged_release()
        with self.assertRaises(pg.PublishError) as raised:
            self.publish('false', tag_commit=None)
        self.assertEqual(str(raised.exception),
                         f'tag {TAG} does not exist; run the tag step first')
        self.assertTrue(release['draft'])
        self.assertEqual(self.client.updates, [])

    # -- verify-public ----------------------------------------------------------------------
    def published(self):
        release = self.staged_release(draft=False)
        self.client.refs[TAG] = {'object': {'type': 'commit', 'sha': SOURCE_SHA}}
        return release

    def verify(self, download_dir=None, **kwargs):
        options = {'manifest_sha256': mrm.sha256_of(self.manifest_path), 'manifest_only': False}
        options.update(kwargs)
        return pg.verify_public(self.client, REPOSITORY, TAG, options.pop('sha', SOURCE_SHA),
                                options.pop('manifest_sha256'),
                                download_dir or (self.root / 'download'),
                                manifest_only=options.pop('manifest_only'))

    def test_verify_public_success(self):
        self.published()
        download = self.root / 'download'
        with redirect_stdout(io.StringIO()) as stdout:
            outputs = self.verify(download)
        self.assertEqual(outputs['assets'], len(self.asset_items()))
        self.assertIn('OK release', stdout.getvalue())
        self.assertEqual(sorted(path.name for path in download.iterdir()),
                         sorted(self.asset_items()))
        for name, data in self.asset_items().items():
            self.assertEqual((download / name).read_bytes(), data)

    def test_verify_public_manifest_only(self):
        self.published()
        download = self.root / 'download'
        with redirect_stdout(io.StringIO()):
            outputs = self.verify(download, manifest_only=True)
        self.assertEqual(outputs['assets'], 1)
        self.assertEqual([path.name for path in download.iterdir()], [pg.MANIFEST_NAME])

    def test_verify_public_rejects_manifest_hash(self):
        self.published()
        with self.assertRaises(pg.PublishError) as raised:
            self.verify(manifest_sha256='f' * 64)
        self.assertIn(pg.MANIFEST_NAME, str(raised.exception))
        self.assertIn('sha256 is', str(raised.exception))

    def test_verify_public_rejects_file_hash(self):
        release = self.published()
        target = next(asset for asset in self.client.release_assets[release['id']]
                      if asset['name'] == NAMES[1])
        original = self.client.asset_bytes[target['id']]
        self.client.asset_bytes[target['id']] = b'x' * len(original)
        with self.assertRaises(pg.PublishError) as raised:
            self.verify()
        self.assertIn(NAMES[1], str(raised.exception))
        self.assertIn('downloaded sha256', str(raised.exception))

    def test_verify_public_rejects_draft_release(self):
        self.staged_release(draft=True)
        self.client.refs[TAG] = {'object': {'type': 'commit', 'sha': SOURCE_SHA}}
        with self.assertRaises(pg.PublishError) as raised:
            self.verify()
        self.assertIn('still a draft', str(raised.exception))

    def test_verify_public_rejects_missing_release(self):
        with self.assertRaises(pg.PublishError) as raised:
            self.verify()
        self.assertIn('not published', str(raised.exception))

    def test_verify_public_rejects_tag_mismatch(self):
        self.published()
        self.client.refs[TAG] = {'object': {'type': 'commit', 'sha': OTHER_SHA}}
        with self.assertRaises(pg.PublishError) as raised:
            self.verify()
        self.assertIn('not ' + SOURCE_SHA, str(raised.exception))

    def test_verify_public_rejects_asset_set_mismatch(self):
        release = self.published()
        assets = self.client.release_assets[release['id']]
        assets.remove(next(asset for asset in assets if asset['name'] == NAMES[-1]))
        with self.assertRaises(pg.PublishError) as raised:
            self.verify()
        self.assertIn('asset set does not match', str(raised.exception))
        self.assertIn(NAMES[-1], str(raised.exception))

    # -- report -----------------------------------------------------------------------------
    def test_report_never_raises(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            state = pg.report(BrokenClient(), REPOSITORY, TAG, manifest_path=self.manifest_path,
                              summary=self.summary)
        self.assertEqual(state['release'], 'unknown')
        self.assertIn('::warning::', stdout.getvalue())
        self.assertIn('Release state', self.summary.read_text(encoding='utf-8'))

    def test_report_states(self):
        release = self.staged_release(draft=False)
        self.client.refs[TAG] = {'object': {'type': 'commit', 'sha': SOURCE_SHA}}
        assets = self.client.release_assets[release['id']]
        assets.remove(next(asset for asset in assets if asset['name'] == NAMES[0]))
        target = next(asset for asset in assets if asset['name'] == NAMES[2])
        target['digest'] = 'sha256:' + 'f' * 64
        self.client.add_asset(release['id'], 'stray.bin', b'stray')
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            state = pg.report(self.client, REPOSITORY, TAG, manifest_path=self.manifest_path,
                              summary=self.summary)
        text = stdout.getvalue()
        self.assertEqual(state['release'], 'public')
        self.assertEqual(state['tag-commit'], SOURCE_SHA)
        self.assertIn(f'asset {NAMES[0]}: missing', text)
        self.assertIn(f'asset {NAMES[2]}: conflict', text)
        self.assertIn(f'asset {NAMES[1]}: match', text)
        self.assertIn('unexpected asset: stray.bin', text)
        summary = self.summary.read_text(encoding='utf-8')
        self.assertIn(f'`{NAMES[0]}` | missing', summary)

    def test_report_without_manifest(self):
        self.staged_release(draft=True)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            state = pg.report(self.client, REPOSITORY, TAG, summary=self.summary)
        text = stdout.getvalue()
        self.assertEqual(state['release'], 'draft')
        self.assertIn(f'asset {NAMES[0]}: present', text)
        self.assertIn(f'asset {pg.MANIFEST_NAME}: present', text)

    def test_report_handles_missing_release(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            state = pg.report(self.client, REPOSITORY, TAG, manifest_path=self.manifest_path)
        self.assertEqual(state['release'], 'missing')
        self.assertEqual(state['tag-commit'], 'missing')
        self.assertIn(f'asset {NAMES[0]}: missing', stdout.getvalue())

    # -- CLI --------------------------------------------------------------------------------
    def test_cli_help(self):
        commands = ('locate', 'tag', 'stage', 'publish', 'verify-public', 'report')
        result = self.run_cli('--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('usage:', result.stdout)
        for command in commands:
            with self.subTest(command=command):
                result = self.run_cli(command, '--help')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--repository', result.stdout)

    def run_cli(self, *args, env=None):
        environment = {'PATH': os.environ.get('PATH', '')}
        if env:
            environment.update(env)
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                              text=True, env=environment)

    def test_cli_requires_a_token(self):
        result = self.run_cli('tag', '--repository', REPOSITORY, '--tag', TAG,
                              '--sha', SOURCE_SHA)
        self.assertEqual(result.returncode, 1)
        self.assertIn('::error::', result.stderr)
        self.assertIn('GH_TOKEN', result.stderr)

    def test_cli_requires_a_sha_to_publish(self):
        result = self.run_cli('publish', '--repository', REPOSITORY, '--tag', TAG)
        self.assertEqual(result.returncode, 2)
        self.assertIn('--sha', result.stderr)

    def test_main_wires_commands_and_errors(self):
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            code = pg.main(['tag', '--repository', REPOSITORY, '--tag', TAG, '--sha',
                            SOURCE_SHA, '--output', str(self.outputs)], client=self.client)
        self.assertEqual(code, 0)
        self.assertIn('state=created', self.outputs.read_text(encoding='utf-8'))

        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            code = pg.main(['tag', '--repository', 'someone/else', '--tag', TAG, '--sha',
                            SOURCE_SHA], client=self.client)
        self.assertEqual(code, 1)
        self.assertIn('::error::releases must run in', stderr.getvalue())

    def test_environment_helpers(self):
        self.assertEqual(pg.token_from_env({'GH_TOKEN': 'a', 'GITHUB_TOKEN': 'b'}), 'a')
        self.assertEqual(pg.token_from_env({'GITHUB_TOKEN': 'b'}), 'b')
        self.assertRaises(pg.PublishError, pg.token_from_env, {})
        self.assertEqual(pg.api_url_from_env({}), pg.API_URL)
        self.assertEqual(pg.api_url_from_env({'GITHUB_API_URL': 'https://ghe/api/'}),
                         'https://ghe/api')

    def test_next_link(self):
        header = ('<https://api.github.com/x?page=2>; rel="next", '
                  '<https://api.github.com/x?page=5>; rel="last"')
        self.assertEqual(pg.next_link(header), 'https://api.github.com/x?page=2')
        self.assertIsNone(pg.next_link('<https://api.github.com/x?page=1>; rel="prev"'))
        self.assertIsNone(pg.next_link(None))


if __name__ == '__main__':
    unittest.main()
