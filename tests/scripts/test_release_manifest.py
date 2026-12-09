"""Release manifest sealing: exact file set, digests, summary and the CLI contract."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.release import make_release_manifest as mrm

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/release/make_release_manifest.py'
VERSION = '1.2.3'
TAG = 'v1.2.3'
SOURCE_SHA = 'a' * 40
REPOSITORY = 'antgroup/vsag'
NAMES = (
    'vsag-v1.2.3-pre-cxx11-abi.tar.gz',
    'vsag-v1.2.3-cxx11-abi.tar.gz',
    'vsag-c-v1.2.3-linux-x86_64.tar.gz',
    'pyvsag-1.2.3-py3-none-manylinux_2_28_x86_64.whl',
    'pyvsag-1.2.3-py3-none-manylinux_2_28_aarch64.whl',
    'pyvsag-1.2.3-py3-none-macosx_15_0_arm64.whl',
)
KINDS = ('cxx-archive', 'cxx-archive', 'c-archive', 'wheel', 'wheel', 'wheel')
MANIFEST_KEYS = ['schema_version', 'repository', 'version', 'tag', 'source_sha', 'run_id',
                 'run_attempt', 'files']


class ReleaseManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.files = self.root / 'files'
        self.files.mkdir()
        for index, name in enumerate(NAMES):
            (self.files / name).write_bytes(f'payload-{index}-'.encode() * 3)

    def seal(self, **overrides):
        options = {
            'repository': REPOSITORY,
            'version': VERSION,
            'tag': TAG,
            'source_sha': SOURCE_SHA,
            'run_id': 123,
            'run_attempt': 1,
            'files_dir': self.files,
            'output': self.root / 'release-manifest.json',
            'summary': None,
        }
        options.update(overrides)
        return mrm.create_manifest(**options)

    def create_command(self, output=None, summary=None, **overrides):
        values = {'repository': REPOSITORY, 'version': VERSION, 'tag': TAG,
                  'source_sha': SOURCE_SHA, 'run_id': '123', 'run_attempt': '1'}
        values.update(overrides)
        command = ['create', '--repository', values['repository'], '--version', values['version'],
                   '--tag', values['tag'], '--source-sha', values['source_sha'],
                   '--run-id', str(values['run_id']), '--run-attempt', str(values['run_attempt']),
                   '--files-dir', str(self.files),
                   '--output', str(output or self.root / 'release-manifest.json')]
        if summary is not None:
            command += ['--summary', str(summary)]
        return command

    def invoke(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                              text=True)

    def assert_create_rejected(self, needle, **overrides):
        with self.assertRaises(mrm.ManifestError) as raised:
            self.seal(**overrides)
        self.assertIn(needle, str(raised.exception))
        return str(raised.exception)

    def assert_verify_rejected(self, manifest, *needles, **kwargs):
        errors = mrm.verify_manifest(manifest, self.files, **kwargs)
        self.assertTrue(errors)
        text = '\n'.join(errors)
        for needle in needles:
            self.assertIn(needle, text)
        return text

    def test_expected_files_canonical_order(self):
        self.assertEqual(mrm.expected_files(VERSION, TAG), list(zip(NAMES, KINDS)))
        self.assertEqual(mrm.expected_files('9.9.9', 'v9.9.9')[0],
                         ('vsag-v9.9.9-pre-cxx11-abi.tar.gz', 'cxx-archive'))
        for version, tag in (('1.2', TAG), ('1.2.3', 'v1.2.4')):
            with self.subTest(version=version, tag=tag):
                with self.assertRaises(mrm.ManifestError):
                    mrm.expected_files(version, tag)

    def test_create_happy_path(self):
        output = self.root / 'out' / 'release-manifest.json'
        output.parent.mkdir()
        summary = self.root / 'summary.md'
        summary.write_text('prior step\n', encoding='utf-8')
        manifest = self.seal(output=output, summary=summary)

        self.assertEqual(list(manifest), MANIFEST_KEYS)
        self.assertEqual([entry['name'] for entry in manifest['files']], list(NAMES))
        self.assertEqual([entry['kind'] for entry in manifest['files']], list(KINDS))
        self.assertEqual([list(entry) for entry in manifest['files']],
                         [['name', 'kind', 'size', 'sha256']] * len(NAMES))

        raw = output.read_text(encoding='utf-8')
        self.assertTrue(raw.endswith('\n'))
        loaded = json.loads(raw)
        self.assertEqual(list(loaded), MANIFEST_KEYS)
        for entry in loaded['files']:
            data = (self.files / entry['name']).read_bytes()
            self.assertTrue(data)
            self.assertEqual(entry['size'], len(data))
            self.assertEqual(entry['sha256'], hashlib.sha256(data).hexdigest())

        text = summary.read_text(encoding='utf-8')
        self.assertTrue(text.startswith('prior step\n'))
        self.assertIn('### Release manifest', text)
        self.assertIn('| File | Kind | Size (bytes) | SHA-256 |', text)
        for name in NAMES:
            self.assertIn(name, text)
        for entry in loaded['files']:
            self.assertIn(entry['sha256'], text)

    def test_create_rejects_missing_file(self):
        (self.files / NAMES[0]).unlink()
        message = self.assert_create_rejected('missing release file')
        self.assertIn(NAMES[0], message)

    def test_create_rejects_extra_entry(self):
        (self.files / 'stray.txt').write_bytes(b'extra')
        message = self.assert_create_rejected('unexpected entry')
        self.assertIn('stray.txt', message)

    def test_create_rejects_empty_file(self):
        (self.files / NAMES[1]).write_bytes(b'')
        message = self.assert_create_rejected('empty release file')
        self.assertIn(NAMES[1], message)

    def test_create_rejects_directory_in_place_of_file(self):
        (self.files / NAMES[2]).unlink()
        (self.files / NAMES[2]).mkdir()
        message = self.assert_create_rejected('not a regular file')
        self.assertIn(NAMES[2], message)

    def test_create_rejects_tag_version_mismatch(self):
        self.assert_create_rejected('tag must be v1.2.3', tag='v1.2.4')

    def test_create_rejects_bad_source_sha(self):
        for sha in ('A' * 40, 'a' * 39, 'a' * 41, 'g' * 40):
            with self.subTest(sha=sha):
                self.assert_create_rejected('source sha', source_sha=sha)

    def test_create_rejects_output_inside_files_dir(self):
        target = self.files / 'release-manifest.json'
        message = self.assert_create_rejected('inside files dir', output=target)
        self.assertIn('release-manifest.json', message)
        self.assertFalse(target.exists())

    def test_create_rejects_bad_run_numbers(self):
        for field, value in (('run_id', 0), ('run_attempt', -1)):
            with self.subTest(field=field):
                self.assert_create_rejected('positive integer', **{field: value})

    def test_verify_round_trip(self):
        manifest = self.seal()
        self.assertEqual(mrm.verify_manifest(manifest, self.files), [])
        self.assertEqual(mrm.verify_manifest(manifest, self.files, version=VERSION, tag=TAG,
                                             source_sha=SOURCE_SHA), [])

    def test_verify_rejects_tampered_byte(self):
        manifest = self.seal()
        path = self.files / NAMES[2]
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 0xff]) + data[1:])
        text = self.assert_verify_rejected(manifest, 'sha256 is')
        self.assertIn(NAMES[2], text)

    def test_verify_rejects_size_mismatch(self):
        manifest = self.seal()
        with open(self.files / NAMES[4], 'ab') as handle:
            handle.write(b'x')
        text = self.assert_verify_rejected(manifest, 'size is')
        self.assertIn(NAMES[4], text)

    def test_verify_rejects_extra_file(self):
        manifest = self.seal()
        (self.files / 'leftover.bin').write_bytes(b'x')
        text = self.assert_verify_rejected(manifest, 'unexpected entry')
        self.assertIn('leftover.bin', text)

    def test_verify_rejects_missing_file(self):
        manifest = self.seal()
        (self.files / NAMES[-1]).unlink()
        text = self.assert_verify_rejected(manifest, 'missing release file')
        self.assertIn(NAMES[-1], text)

    def test_verify_rejects_seventh_entry(self):
        manifest = self.seal()
        manifest['files'].append(dict(manifest['files'][-1]))
        self.assert_verify_rejected(manifest, 'canonical order')

    def test_verify_rejects_renamed_entry(self):
        manifest = self.seal()
        manifest['files'][0]['name'] = 'renamed-v1.2.3.tar.gz'
        self.assert_verify_rejected(manifest, 'canonical order')

    def test_verify_rejects_source_sha_mismatch(self):
        manifest = self.seal()
        self.assert_verify_rejected(manifest, 'source sha mismatch', source_sha='b' * 40)

    def test_verify_rejects_wrong_schema_version(self):
        manifest = self.seal()
        manifest['schema_version'] = 2
        self.assert_verify_rejected(manifest, 'schema_version')

    def test_verify_rejects_wrong_kind_and_digest_shape(self):
        manifest = self.seal()
        manifest['files'][3]['kind'] = 'binary'
        manifest['files'][5]['sha256'] = 'A' * 64
        self.assert_verify_rejected(manifest, 'kind must be wheel', '64 lowercase hex')

    def test_cli_create_and_verify(self):
        output = self.root / 'cli-manifest.json'
        summary = self.root / 'summary.md'
        created = self.invoke(*self.create_command(output=output, summary=summary))
        self.assertEqual(created.returncode, 0, created.stderr)
        self.assertEqual(created.stdout.strip(), str(output))
        self.assertEqual(created.stderr, '')

        loaded = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual([entry['name'] for entry in loaded['files']], list(NAMES))
        self.assertIn('### Release manifest', summary.read_text(encoding='utf-8'))

        verified = self.invoke('verify', '--manifest', str(output), '--files-dir',
                               str(self.files), '--version', VERSION, '--tag', TAG,
                               '--source-sha', SOURCE_SHA)
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertEqual(verified.stdout.splitlines(), [f'OK {name}' for name in NAMES])

    def test_cli_create_failure_exit_code(self):
        (self.files / NAMES[0]).unlink()
        result = self.invoke(*self.create_command())
        self.assertEqual(result.returncode, 1)
        self.assertIn('::error::', result.stderr)
        self.assertIn(NAMES[0], result.stderr)

    def test_cli_verify_failure_exit_code(self):
        output = self.root / 'cli-manifest.json'
        self.assertEqual(self.invoke(*self.create_command(output=output)).returncode, 0)
        (self.files / NAMES[3]).write_bytes(b'tampered payload')
        result = self.invoke('verify', '--manifest', str(output), '--files-dir',
                             str(self.files))
        self.assertEqual(result.returncode, 1)
        self.assertIn('::error::', result.stderr)
        self.assertIn(NAMES[3], result.stderr)


if __name__ == '__main__':
    unittest.main()
