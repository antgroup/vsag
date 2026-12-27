"""Release wheel verification: exact file set, metadata, embedded tag and workflow wiring."""
import hashlib
import os
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile

from scripts.release import check_release_wheels as crw
from scripts.release import publish_index as publish_index
from tests.scripts.test_workflow_entries import condition, job

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/release/check_release_wheels.py'
VERSION = '1.2.3'
TAG = 'v1.2.3'
DEV_VERSION = '1.2.0.dev240'
DEV_TAG = 'v1.1.0-240-gd87d101ea0'
SOURCE_SHA = 'd87d101ea00123456789abcdef0123456789abcd'
DEV_MARKER = crw.VERSION_MARKER_PREFIX + DEV_TAG.encode() + b'\x00'
PLATFORMS = ('manylinux_2_28_x86_64', 'manylinux_2_28_aarch64', 'macosx_15_0_arm64')
NATIVE_LIBRARY = {'manylinux_2_28_x86_64': 'pyvsag/libvsag_c.so',
                  'manylinux_2_28_aarch64': 'pyvsag/libvsag_c.so',
                  'macosx_15_0_arm64': 'pyvsag/libvsag_c.dylib'}


def wheel_name(platform, version=VERSION):
    return f'pyvsag-{version}-py3-none-{platform}.whl'


def write_wheel(directory, platform, version=VERSION, metadata_version=None, wheel_tag=None,
                version_file=VERSION, embedded=True, bundle_library=True, marker=None):
    """Write a synthetic release wheel with one deliberate deviation per keyword argument."""
    wheel = Path(directory) / wheel_name(platform, version)
    metadata_version = metadata_version or version
    wheel_tag = wheel_tag or f'py3-none-{platform}'
    dist_info = f'pyvsag-{version}.dist-info'
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr(f'{dist_info}/METADATA',
                         'Metadata-Version: 2.1\nName: pyvsag\n'
                         f'Version: {metadata_version}\n\npyvsag\n')
        archive.writestr(f'{dist_info}/WHEEL',
                         'Wheel-Version: 1.0\nGenerator: synthetic\nRoot-Is-Purelib: false\n'
                         f'Tag: {wheel_tag}\n')
        if version_file is not None:
            archive.writestr('pyvsag/_version.py', f'__version__ = "{version_file}"\n')
        library = NATIVE_LIBRARY[platform]
        if bundle_library:
            if marker is None:
                marker = crw.VERSION_MARKER_PREFIX + f'v{version}'.encode() + b'\x00'
                marker = marker if embedded else b' v0.0.0-unknown\x00'
            payload = b'\x7fELF synthetic vsag libvsag_c\x00' + marker
            archive.writestr(library, payload)
    return wheel


def write_wheels(directory):
    for platform in PLATFORMS:
        write_wheel(directory, platform)


def write_dev_wheels(directory, marker=DEV_MARKER):
    for platform in PLATFORMS:
        write_wheel(directory, platform, version=DEV_VERSION, version_file=DEV_VERSION,
                    marker=marker)


def run_cli(*args, env=None):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True,
                          env=env)


class ReleaseWheelCheckTests(unittest.TestCase):
    def test_exact_three_release_wheel_names(self):
        self.assertEqual(crw.expected_wheels(VERSION),
                         [wheel_name(platform) for platform in PLATFORMS])
        self.assertEqual(crw.expected_wheels('9.9.9'), [
            'pyvsag-9.9.9-py3-none-manylinux_2_28_x86_64.whl',
            'pyvsag-9.9.9-py3-none-manylinux_2_28_aarch64.whl',
            'pyvsag-9.9.9-py3-none-macosx_15_0_arm64.whl',
        ])

    def test_accepts_the_release_wheel_set_and_reports_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wheels = root / 'wheelhouse'
            wheels.mkdir()
            write_wheels(wheels)
            report = crw.check_directory(wheels, VERSION, TAG)
            self.assertTrue(report['ok'])
            self.assertEqual((report['version'], report['tag']), (VERSION, TAG))
            self.assertEqual([entry['filename'] for entry in report['wheels']],
                             [wheel_name(platform) for platform in PLATFORMS])
            for entry in report['wheels']:
                data = (wheels / entry['filename']).read_bytes()
                self.assertEqual(entry['sha256'], hashlib.sha256(data).hexdigest())
                self.assertEqual(entry['size'], len(data))
            self.assertEqual([entry['architecture'] for entry in report['wheels']],
                             ['x86_64', 'aarch64', 'arm64'])

            report_path = root / 'report' / 'release-wheels-report.json'
            summary_path = root / 'summary.md'
            done = run_cli('--version', VERSION, '--tag', TAG, '--directory', str(wheels),
                           '--report', str(report_path), '--summary', str(summary_path))
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(report_path.read_text()), report)
            for platform in PLATFORMS:
                self.assertIn(wheel_name(platform), done.stdout)
            summary = summary_path.read_text()
            self.assertIn('| Wheel | SHA-256 | MiB |', summary)
            self.assertIn(wheel_name('macosx_15_0_arm64'), summary)

    def test_rejects_missing_and_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_wheel(root, PLATFORMS[0])
            write_wheel(root, PLATFORMS[1])
            with self.assertRaises(crw.CheckError):
                crw.check_directory(root, VERSION)
            self.assertEqual(run_cli('--version', VERSION, '--directory', str(root)).returncode, 1)

            write_wheel(root, PLATFORMS[2])
            crw.check_directory(root, VERSION)  # complete set is accepted again
            (root / 'provenance-release-wheel-x86_64.json').write_text('{}\n')
            with self.assertRaises(crw.CheckError):
                crw.check_directory(root, VERSION)
            (root / 'provenance-release-wheel-x86_64.json').unlink()
            (root / wheel_name('manylinux_2_28_x86_64', '1.2.4')).write_text('stale\n')
            with self.assertRaises(crw.CheckError):
                crw.check_directory(root, VERSION)
            self.assertEqual(run_cli('--version', VERSION, '--directory', str(root)).returncode, 1)

    def test_rejects_wrong_metadata_version_and_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_wheels(root)
            wheel = write_wheel(root, PLATFORMS[0], metadata_version='1.2.4')
            with self.assertRaisesRegex(crw.CheckError, 'METADATA Version'):
                crw.check_wheel(wheel, VERSION)
            wheel = write_wheel(root, PLATFORMS[0])
            with zipfile.ZipFile(wheel, 'a') as archive:
                archive.writestr('other-1.2.3.dist-info/METADATA',
                                 'Metadata-Version: 2.1\nName: vsag\nVersion: 1.2.3\n\n')
            with self.assertRaisesRegex(crw.CheckError, 'more than one|exactly one'):
                crw.check_wheel(wheel, VERSION)

    def test_rejects_unexpected_platform_tag(self):
        for filename in ('pyvsag-1.2.3-py3-none-macosx_14_0_arm64.whl',
                         'pyvsag-1.2.3-py3-none-linux_x86_64.whl',
                         'pyvsag-1.2.4-py3-none-manylinux_2_28_x86_64.whl',
                         'pyvsag-1.2.3-py3-none-any.whl'):
            with self.subTest(filename=filename):
                with self.assertRaises(crw.CheckError):
                    crw.platform_tag_for(filename, VERSION)
        self.assertEqual(crw.platform_tag_for(wheel_name(PLATFORMS[2]), VERSION), PLATFORMS[2])

    def test_rejects_mismatched_wheel_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = write_wheel(tmp, PLATFORMS[0], wheel_tag='py3-none-manylinux_2_17_x86_64')
            with self.assertRaisesRegex(crw.CheckError, 'WHEEL Tag'):
                crw.check_wheel(wheel, VERSION)

    def test_rejects_missing_or_wrong_embedded_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = write_wheel(tmp, PLATFORMS[0], embedded=False)
            with self.assertRaisesRegex(crw.CheckError, 'does not embed'):
                crw.check_wheel(wheel, VERSION)
            wheel = write_wheel(tmp, PLATFORMS[2], embedded=False)
            with self.assertRaisesRegex(crw.CheckError, 'does not embed'):
                crw.check_wheel(wheel, VERSION)
            wheel = write_wheel(tmp, PLATFORMS[0], bundle_library=False)
            with self.assertRaisesRegex(crw.CheckError, 'does not bundle'):
                crw.check_wheel(wheel, VERSION)

    def test_rejects_near_miss_release_markers(self):
        # The marker is delimited, so a tag that merely starts with the release tag (v9.9.90),
        # carries a git-describe suffix (v9.9.9-dirty) or lacks the prefix is not accepted.
        near_misses = (b'VSAG_RELEASE_VERSION=v9.9.90\x00',
                       b'VSAG_RELEASE_VERSION=v9.9.9-dirty\x00',
                       b'v9.9.9\x00')
        with tempfile.TemporaryDirectory() as tmp:
            for platform in PLATFORMS[0], PLATFORMS[2]:
                for marker in near_misses:
                    with self.subTest(platform=platform, marker=marker):
                        wheel = write_wheel(tmp, platform, version='9.9.9',
                                            version_file='9.9.9', marker=marker)
                        with self.assertRaisesRegex(crw.CheckError, 'does not embed'):
                            crw.check_wheel(wheel, '9.9.9')
                marker = b'VSAG_RELEASE_VERSION=v9.9.9\x00'
                wheel = write_wheel(tmp, platform, version='9.9.9',
                                    version_file='9.9.9', marker=marker)
                self.assertEqual(crw.check_wheel(wheel, '9.9.9')['filename'],
                                 wheel_name(platform, '9.9.9'))

    def test_rejects_wrong_version_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = write_wheel(tmp, PLATFORMS[1], version_file='1.2.3.post1')
            with self.assertRaisesRegex(crw.CheckError, '_version.py'):
                crw.check_wheel(wheel, VERSION)

    def test_rejects_missing_version_file(self):
        # pyvsag/__init__.py imports ._version unconditionally, so a wheel without the member
        # cannot be imported; the check must reject it rather than skip the value comparison.
        with tempfile.TemporaryDirectory() as tmp:
            wheel = write_wheel(tmp, PLATFORMS[1], version_file=None)
            with self.assertRaises(crw.CheckError) as raised:
                crw.check_wheel(wheel, VERSION)
            message = str(raised.exception)
            self.assertIn(wheel.name, message)
            self.assertIn('pyvsag/_version.py', message)

    def test_version_and_tag_validation(self):
        for version in ('1.2', 'v1.2.3', '1.2.3.4', '01.2.3', '1.2.3-rc1', ''):
            with self.subTest(version=version):
                with self.assertRaises(crw.CheckError):
                    crw.expect_version(version)
                self.assertEqual(run_cli('--version', version, '--directory', '.').returncode, 1)
        self.assertEqual(crw.expect_tag(VERSION, None), TAG)
        self.assertEqual(crw.expect_tag(VERSION, TAG), TAG)
        for tag in ('1.2.3', 'v1.2', 'V1.2.3'):
            with self.subTest(tag=tag):
                with self.assertRaises(crw.CheckError):
                    crw.expect_tag(VERSION, tag)
        used = run_cli('--installed', '--version', VERSION, '--directory', '.')
        self.assertEqual(used.returncode, 2)
        self.assertEqual(run_cli('--version', VERSION).returncode, 2)

    def test_installed_mode_accepts_and_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            (site / 'pyvsag-1.2.3.dist-info').mkdir()
            (site / 'pyvsag-1.2.3.dist-info' / 'METADATA').write_text(
                'Metadata-Version: 2.1\nName: pyvsag\nVersion: 1.2.3\n\n')
            (site / 'pyvsag.py').write_text('__version__ = "1.2.3"\n')
            env = dict(os.environ, PYTHONPATH=str(site))
            done = run_cli('--installed', '--version', VERSION, env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn('installed pyvsag 1.2.3', done.stdout)
            done = run_cli('--installed', '--version', '1.2.4', env=env)
            self.assertEqual(done.returncode, 1)
            self.assertIn('::error::', done.stderr)
        with self.assertRaisesRegex(crw.CheckError, 'Cannot run the selected interpreter'):
            crw.check_installed(VERSION, '/nonexistent/python3')

    def test_source_tree_import_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            # A package that looks like a repository checkout rather than an installed wheel.
            checkout = Path(tmp, 'python', 'pyvsag')
            checkout.mkdir(parents=True)
            (checkout.parent / 'pyvsag-1.2.3.dist-info').mkdir()
            (checkout.parent / 'pyvsag-1.2.3.dist-info' / 'METADATA').write_text(
                'Metadata-Version: 2.1\nName: pyvsag\nVersion: 1.2.3\n\n')
            (checkout / '__init__.py').write_text('__version__ = "1.2.3"\n')
            env = dict(os.environ, PYTHONPATH=str(checkout.parent))
            done = run_cli('--installed', '--version', VERSION, env=env)
            self.assertEqual(done.returncode, 1)
            self.assertIn('source tree', done.stderr)

    def test_dev_directory_accepts_a_git_describe_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wheels = root / 'wheelhouse'
            wheels.mkdir()
            write_dev_wheels(wheels)
            report = crw.check_directory(wheels, DEV_VERSION, source_sha=SOURCE_SHA)
            self.assertTrue(report['ok'])
            self.assertEqual(report['version'], DEV_VERSION)
            self.assertIsNone(report['tag'])
            self.assertEqual(report['source_sha'], SOURCE_SHA)
            self.assertEqual([entry['filename'] for entry in report['wheels']],
                             [wheel_name(platform, DEV_VERSION) for platform in PLATFORMS])
            for entry in report['wheels']:
                self.assertEqual(entry['marker'], DEV_TAG)
                self.assertEqual(
                    entry['sha256'], hashlib.sha256(
                        (wheels / entry['filename']).read_bytes()).hexdigest())

            report_path = root / 'report' / 'dev-wheels-report.json'
            summary_path = root / 'summary.md'
            done = run_cli('--version', DEV_VERSION, '--source-sha', SOURCE_SHA,
                           '--directory', str(wheels), '--report', str(report_path),
                           '--summary', str(summary_path))
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(report_path.read_text()), report)
            summary = summary_path.read_text()
            self.assertIn('| Wheel | SHA-256 | MiB |', summary)
            self.assertIn('development wheels', summary)
            self.assertIn(f'git-describe marker for {SOURCE_SHA}', summary)
            self.assertIn(wheel_name(PLATFORMS[2], DEV_VERSION), summary)

    def test_dev_marker_commit_must_be_a_prefix_of_the_source_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = crw.VERSION_MARKER_PREFIX + b'v1.1.0-240-g0123456789\x00'
            wheel = write_wheel(tmp, PLATFORMS[0], version=DEV_VERSION,
                                version_file=DEV_VERSION, marker=marker)
            with self.assertRaisesRegex(crw.CheckError, 'not a prefix of the source SHA'):
                crw.check_wheel(wheel, DEV_VERSION, SOURCE_SHA)
            # A short git-describe abbreviation is enough, as long as it prefixes the source.
            marker = crw.VERSION_MARKER_PREFIX + b'v1.1.0-240-gd87d101\x00'
            wheel = write_wheel(tmp, PLATFORMS[0], version=DEV_VERSION,
                                version_file=DEV_VERSION, marker=marker)
            self.assertEqual(crw.check_wheel(wheel, DEV_VERSION, SOURCE_SHA)['marker'],
                             'v1.1.0-240-gd87d101')
            # A tag that differs from the one behind the Python version is still accepted.
            marker = crw.VERSION_MARKER_PREFIX + b'v0.0.9-7-gd87d101ea0\x00'
            wheel = write_wheel(tmp, PLATFORMS[2], version=DEV_VERSION,
                                version_file=DEV_VERSION, marker=marker)
            self.assertEqual(crw.check_wheel(wheel, DEV_VERSION, SOURCE_SHA)['marker'],
                             'v0.0.9-7-gd87d101ea0')

    def test_dev_marker_rejects_a_dirty_git_describe(self):
        # `git describe --dirty` appends -dirty after the hash, so the NUL terminator no longer
        # follows the hash and the marker must be rejected.
        with tempfile.TemporaryDirectory() as tmp:
            marker = crw.VERSION_MARKER_PREFIX + b'v1.1.0-240-gd87d101ea0-dirty\x00'
            wheel = write_wheel(tmp, PLATFORMS[0], version=DEV_VERSION,
                                version_file=DEV_VERSION, marker=marker)
            with self.assertRaisesRegex(crw.CheckError, 'does not embed'):
                crw.check_wheel(wheel, DEV_VERSION, SOURCE_SHA)
            wheel = write_wheel(tmp, PLATFORMS[1], version=DEV_VERSION,
                                version_file=DEV_VERSION, bundle_library=False)
            with self.assertRaisesRegex(crw.CheckError, 'does not bundle'):
                crw.check_wheel(wheel, DEV_VERSION, SOURCE_SHA)

    def test_dev_mode_rejects_a_stable_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_wheels(root)
            with self.assertRaisesRegex(crw.CheckError, 'X.Y.Z.devN'):
                crw.check_directory(root, VERSION, source_sha=SOURCE_SHA)
            done = run_cli('--version', VERSION, '--source-sha', SOURCE_SHA,
                           '--directory', str(root))
            self.assertEqual(done.returncode, 1)
            self.assertIn('::error::', done.stderr)

    def test_dev_version_requires_a_source_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_dev_wheels(root)
            with self.assertRaisesRegex(crw.CheckError, 'stable X.Y.Z'):
                crw.check_directory(root, DEV_VERSION)
            self.assertEqual(
                run_cli('--version', DEV_VERSION, '--directory', str(root)).returncode, 1)

    def test_source_sha_and_tag_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_dev_wheels(root)
            done = run_cli('--version', DEV_VERSION, '--source-sha', SOURCE_SHA,
                           '--tag', 'v1.2.0', '--directory', str(root))
            self.assertEqual(done.returncode, 2)
            self.assertIn('usage error', done.stderr)
            with self.assertRaises(crw.UsageError):
                crw.check_directory(root, DEV_VERSION, 'v1.2.0', SOURCE_SHA)
        # --source-sha and --manifest are directory-mode only.
        self.assertEqual(run_cli('--installed', '--version', VERSION,
                                 '--source-sha', SOURCE_SHA).returncode, 2)
        self.assertEqual(run_cli('--installed', '--version', VERSION,
                                 '--manifest', 'manifest.json').returncode, 2)

    def test_manifest_matches_the_publish_index_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wheels = root / 'wheelhouse'
            wheels.mkdir()
            write_dev_wheels(wheels)
            report_path = root / 'report.json'
            manifest_path = root / 'nested' / 'dev-wheels-manifest.json'
            done = run_cli('--version', DEV_VERSION, '--source-sha', SOURCE_SHA,
                           '--directory', str(wheels), '--report', str(report_path),
                           '--manifest', str(manifest_path))
            self.assertEqual(done.returncode, 0, done.stderr)
            text = manifest_path.read_text()
            document = json.loads(text)
            self.assertEqual(text, json.dumps(document, indent=2) + '\n')
            self.assertEqual(document['version'], DEV_VERSION)
            self.assertEqual(document['source_sha'], SOURCE_SHA)
            report = json.loads(report_path.read_text())
            self.assertEqual(
                [(entry['kind'], entry['name'], entry['sha256'], entry['size'])
                 for entry in document['files']],
                [('wheel', wheel['filename'], wheel['sha256'], wheel['size'])
                 for wheel in report['wheels']])
            # publish_index.py consumes the manifest in manifest order.
            self.assertEqual(publish_index.manifest_version(document), DEV_VERSION)
            self.assertEqual([entry['name'] for entry in publish_index.wheel_entries(document)],
                             [wheel_name(platform, DEV_VERSION) for platform in PLATFORMS])

            stable = root / 'stable'
            stable.mkdir()
            write_wheels(stable)
            done = run_cli('--version', VERSION, '--directory', str(stable),
                           '--manifest', str(manifest_path))
            self.assertEqual(done.returncode, 0, done.stderr)
            document = json.loads(manifest_path.read_text())
            self.assertIsNone(document['source_sha'])
            self.assertEqual([entry['name'] for entry in publish_index.wheel_entries(document)],
                             [wheel_name(platform) for platform in PLATFORMS])

    def test_installed_mode_accepts_a_dev_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            (site / f'pyvsag-{DEV_VERSION}.dist-info').mkdir()
            (site / f'pyvsag-{DEV_VERSION}.dist-info' / 'METADATA').write_text(
                f'Metadata-Version: 2.1\nName: pyvsag\nVersion: {DEV_VERSION}\n\n')
            (site / 'pyvsag.py').write_text(f'__version__ = "{DEV_VERSION}"\n')
            env = dict(os.environ, PYTHONPATH=str(site))
            done = run_cli('--installed', '--version', DEV_VERSION, env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(f'installed pyvsag {DEV_VERSION}', done.stdout)
            done = run_cli('--installed', '--version', '1.2.0.dev241', env=env)
            self.assertEqual(done.returncode, 1)
            self.assertIn('::error::', done.stderr)
        for version in ('1.2', '1.2.3.4', 'v1.2.3', '1.2.3.dev', ''):
            with self.subTest(version=version):
                with self.assertRaises(crw.CheckError):
                    crw.expect_installed_version(version)
        self.assertEqual(crw.expect_version(DEV_VERSION, dev=True), DEV_VERSION)
        self.assertEqual(crw.expect_version(VERSION), VERSION)


class ReleaseWheelWorkflowTests(unittest.TestCase):
    JOBS = ('release-wheels-linux', 'release-wheel-macos',
            'release-wheels-test-linux', 'release-wheel-test-macos')
    TAG = 'bash "$RUNNER_TEMP/release-tooling/scripts/release/tag_source.sh"'

    def test_release_wheel_jobs_pin_and_tag_the_candidate(self):
        # The candidate decides whether a run publishes; the wheel jobs only consume that decision.
        release = {'needs.candidate.outputs.publish': 'true'}
        dispatch = {'github.event_name': 'workflow_dispatch', 'inputs.operation': 'release'}
        self.assertTrue(condition('release.yml', 'candidate', dispatch))
        self.assertTrue(condition('release.yml', 'candidate',
                                  dict(dispatch, **{'inputs.operation': 'dev'})))
        for name in self.JOBS:
            body = job('release.yml', name)
            with self.subTest(job=name):
                self.assertIn('candidate', re.search(r'(?m)^    needs: (.+)$', body)[1])
                self.assertIn('needs.candidate.outputs.sha', body)
                self.assertNotIn('github.sha', body)
                self.assertIn('persist-credentials: false', body)
                self.assertIn(self.TAG, body)
                self.assertIn('Extract release tooling from the workflow commit', body)
                self.assertTrue(condition('release.yml', name, release))
                self.assertFalse(condition('release.yml', name,
                                           {'needs.candidate.outputs.publish': 'false'}))
                self.assertFalse(condition('release.yml', name, {}))
                tag = body.index(self.TAG)
                extraction = body.index('Extract release tooling from the workflow commit')
                self.assertGreater(extraction, body.index('- uses: actions/checkout'))
                self.assertLess(extraction, tag)
                markers = [marker for marker in (
                    'uses: ./.github/actions/python-wheel-build',
                    'uses: ./.github/actions/python-wheel-test',
                    'scripts/ci/macos_wheel_ci.py',
                    'scripts/release/check_release_wheels.py') if marker in body]
                self.assertTrue(markers, name)
                for marker in markers:
                    self.assertLess(tag, body.index(marker), marker)
                self.assertIn('permissions:\n      contents: read', body)

    def test_wheel_name_check_runs_the_verifier_from_the_workflow_commit(self):
        # The wheel-name check only inspects built artifacts, so it must not pin the candidate
        # source: verifier fixes ship with the workflow, not with a new release source.
        body = job('release.yml', 'release-wheels-check')
        checkout = re.search(r'(?m)^      - uses: actions/checkout@v5\n((?:        .*\n)+)', body)
        self.assertIsNotNone(checkout)
        self.assertIn('ref: ${{ github.workflow_sha }}', checkout[1])
        self.assertIn('persist-credentials: false', checkout[1])
        self.assertNotIn('ref: ${{ needs.candidate.outputs.sha }}', body)
        self.assertNotIn('tag_source.sh', body)
        self.assertNotIn('$RUNNER_TEMP/release-tooling', body)
        self.assertIn('python3 scripts/release/check_release_wheels.py', body)

    def test_release_wheel_build_matrix_and_test_wiring(self):
        linux = job('release.yml', 'release-wheels-linux')
        self.assertIn('{arch: x86_64, runner: ubuntu-latest}', linux)
        self.assertIn('{arch: aarch64, runner: ubuntu-24.04-arm}', linux)
        self.assertIn('uses: ./.github/actions/python-wheel-build\n', linux)
        self.assertIn('artifact: release-wheel-${{ matrix.arch }}', linux)
        self.assertIn('source-sha: ${{ needs.candidate.outputs.sha }}', linux)

        macos = job('release.yml', 'release-wheel-macos')
        self.assertIn('runs-on: macos-15', macos)
        self.assertIn('timeout-minutes: 45', macos)
        self.assertIn('uses: ./.github/actions/python-wheel-build-macos', macos)
        self.assertIn('artifact: release-wheel-macos-arm64', macos)

        check = job('release.yml', 'release-wheels-check')
        for arch in ('x86_64', 'aarch64', 'macos-arm64'):
            self.assertIn(f'name: release-wheel-{arch}', check)
        self.assertNotIn('merge-multiple', check)
        self.assertIn('scripts/release/check_release_wheels.py', check)
        self.assertIn('name: release-wheels-report', check)
        self.assertNotIn('${{', re.search(r'(?m)^        run: \|\n(?:          .*\n)+', check)[0])

        linux_test = job('release.yml', 'release-wheels-test-linux')
        self.assertIn('needs: [candidate, release-wheels-check]', linux_test)
        self.assertIn('uses: ./.github/actions/python-wheel-test', linux_test)
        self.assertIn('source-sha: ${{ needs.candidate.outputs.sha }}', linux_test)
        self.assertIn('artifact: release-wheel-${{ matrix.arch }}', linux_test)
        self.assertIn('check_release_wheels.py" --installed', linux_test)
        self.assertIn('{arch: aarch64, runner: ubuntu-24.04-arm}', linux_test)

        macos_test = job('release.yml', 'release-wheel-test-macos')
        self.assertIn('needs: [candidate, release-wheels-check]', macos_test)
        self.assertIn('runs-on: macos-15', macos_test)
        self.assertIn('SOURCE_SHA: ${{ needs.candidate.outputs.sha }}', macos_test)
        self.assertIn('scripts/ci/macos_wheel_ci.py test', macos_test)
        self.assertIn('check_release_wheels.py" --installed', macos_test)

    def test_linux_repair_command_pins_the_requested_platform_tag(self):
        # Newer auditwheel tags a repaired wheel with every policy it qualifies for, so a
        # manylinux_2_28 wheel that also satisfies the older policy would ship as
        # manylinux_2_27_<arch>.manylinux_2_28_<arch> and break the release wheel-name contract.
        # --only-plat keeps the single manylinux_2_28_<arch> tag the release verifier expects.
        config = tomllib.loads((ROOT / 'python/pyproject.toml').read_text())['tool']['cibuildwheel']
        linux = config['linux']
        self.assertEqual(linux['manylinux-x86_64-image'], 'manylinux_2_28')
        self.assertEqual(linux['manylinux-aarch64-image'], 'manylinux_2_28')
        self.assertIn('auditwheel repair --only-plat -w {dest_dir} {wheel}',
                      linux['repair-wheel-command'])

    def test_macos_wheel_test_report_upload_and_numpy_pin(self):
        macos_test = job('release.yml', 'release-wheel-test-macos')
        # The workflow passes no --output to macos_wheel_ci.py, so the uploaded directory is the
        # script's own default rather than an independently chosen path.
        report_dir = re.search(r"--output',\s*default='([^']+)'",
                               (ROOT / 'scripts/ci/macos_wheel_ci.py').read_text())[1]
        self.assertEqual(report_dir, 'python-test-report')
        upload = ('      - name: Upload wheel test report\n'
                  '        if: always()\n'
                  '        uses: actions/upload-artifact@v6\n'
                  '        with:\n'
                  '          name: release-wheel-test-report-macos-arm64-${{ github.run_id }}\n'
                  f'          path: {report_dir}\n'
                  '          if-no-files-found: ignore\n'
                  '          retention-days: 30\n'
                  '          overwrite: true\n')
        self.assertIn(upload, macos_test)
        # The report exists even when the gate fails, so it is uploaded after the assertions.
        self.assertGreater(macos_test.index(upload),
                           macos_test.index('check_release_wheels.py" --installed'))
        # The NumPy line is declared once at job level and read by every consumer.
        self.assertRegex(macos_test,
                         r"(?m)^    env:\n(?:      #.*\n)*      RELEASE_TEST_NUMPY: '2\.\*'\n    steps:\n")
        install = 'release-venv/bin/python -m pip install --quiet wheelhouse/*.whl'
        self.assertEqual(macos_test.count(install), 1)
        # The venv must install the same NumPy line that the wheel itself was tested against.
        self.assertIn(install + ' "numpy==$RELEASE_TEST_NUMPY"\n', macos_test)
        self.assertIn('--numpy "$RELEASE_TEST_NUMPY" --mode ordinary', macos_test)
        # No literal pin survives outside that single definition.
        self.assertEqual(macos_test.count('2.*'), 1)

    def test_release_wheel_install_tests_gate_the_github_release(self):
        # The install tests gate the sealed bundle, and publication only ships that bundle.
        body = job('release.yml', 'release-manifest')
        needs = re.findall(r'(?m)^      - (\S+)$', body)
        for name in ('candidate', 'release-wheels-test-linux', 'release-wheel-test-macos'):
            self.assertIn(name, needs)
        self.assertIn('release-manifest',
                      re.findall(r'(?m)^      - (\S+)$', job('release.yml', 'publish')))

    def test_release_wheel_jobs_sit_before_index_generate(self):
        text = (ROOT / '.github/workflows/release.yml').read_text()
        order = [text.index(f'\n  {name}:\n') for name in (*self.JOBS, 'index-generate')]
        self.assertEqual(order, sorted(order))
        for retired in ('wheels-build', 'wheels-publish'):
            self.assertNotIn(f'\n  {retired}:\n', text)

    def test_native_library_keeps_the_release_tag_marker(self):
        # The optimized build turns a bare version accessor into immediates, so the embedded C++
        # version is only observable while this used marker stays in src/vsag.cpp. The marker is
        # delimited because check_release_wheels.py matches "VSAG_RELEASE_VERSION=<tag>\0" exactly.
        source = (ROOT / 'src/vsag.cpp').read_text()
        self.assertIn('namespace {\n'
                      '// Release verification reads this delimited marker from the shipped '
                      'libraries. version() is not\n'
                      '// reachable through the C ABI, and an optimizing build may materialize a '
                      'short literal as an\n'
                      '// immediate, so the plain version string is not reliably present in '
                      '.rodata.\n'
                      '__attribute__((used)) const char K_VERSION_MARKER[] = '
                      '"VSAG_RELEASE_VERSION=" VSAG_VERSION;\n'
                      '}  // namespace\n', source)
        cmake = (ROOT / 'cmake/VSAGVersion.cmake').read_text()
        self.assertIn('git describe', cmake)

    def test_wheel_test_action_accepts_an_optional_source_sha(self):
        text = (ROOT / '.github/actions/python-wheel-test/action.yml').read_text()
        self.assertRegex(text, r"  source-sha:\n(?:.*\n)*?\s+default: ''")
        self.assertIn('SOURCE_SHA: ${{ inputs.source-sha || github.sha }}', text)
        self.assertNotIn('SOURCE_SHA: ${{ github.sha }}', text)
        callers = [path for path in (ROOT / '.github').rglob('*.y*ml')
                   if 'uses: ./.github/actions/python-wheel-test' in path.read_text()]
        self.assertTrue(callers)


if __name__ == '__main__':
    unittest.main()
