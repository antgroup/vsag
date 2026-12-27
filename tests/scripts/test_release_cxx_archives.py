#!/usr/bin/env python3
"""Contracts for the dual-ABI release C++ archives: source tagging, archive checks and wiring."""
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAG_SCRIPT = ROOT / 'scripts/release/tag_source.sh'
CHECK_SCRIPT = ROOT / 'scripts/release/check_cxx_archive.sh'
VERIFIED_SCRIPT = ROOT / 'scripts/release/check_verified_digests.sh'
WORKFLOW = ROOT / '.github/workflows/release.yml'
TAG = 'v9.9.9'
COMMIT = 'a' * 40


def git_env():
    """Isolate repository fixtures from the developer's global Git configuration."""
    return {
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'HOME': os.environ.get('HOME', '/tmp'),
        'GIT_AUTHOR_NAME': 'VSAG Test',
        'GIT_AUTHOR_EMAIL': 'test@example.com',
        'GIT_COMMITTER_NAME': 'VSAG Test',
        'GIT_COMMITTER_EMAIL': 'test@example.com',
        'GIT_CONFIG_GLOBAL': os.devnull,
        'GIT_CONFIG_SYSTEM': os.devnull,
        'GIT_CONFIG_NOSYSTEM': '1',
    }


def run_git(repository, *args):
    return subprocess.run(['git', *args], cwd=repository, env=git_env(),
                          capture_output=True, text=True, check=True)


def make_repository(path, commits=1):
    path.mkdir(parents=True, exist_ok=True)
    run_git(path, 'init', '-q', '-b', 'main')
    for index in range(commits):
        (path / 'tracked.txt').write_text(f'revision {index}\n')
        run_git(path, 'add', 'tracked.txt')
        run_git(path, 'commit', '-q', '-m', f'commit {index}')
    return run_git(path, 'rev-parse', 'HEAD').stdout.strip()


def run_tag_script(repository, *args):
    return subprocess.run(['bash', str(TAG_SCRIPT), *args], cwd=repository, env=git_env(),
                          capture_output=True, text=True)


def describe(repository):
    return run_git(repository, 'describe', '--tags', '--always', '--dirty', '--match', 'v*') \
        .stdout.strip()


class TagSourceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.repository = Path(directory.name) / 'repo'

    def test_tags_the_pinned_commit_with_the_final_version(self):
        sha = make_repository(self.repository)
        result = run_tag_script(self.repository, TAG, sha)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(describe(self.repository), TAG)

    def test_rejects_a_commit_other_than_head(self):
        make_repository(self.repository, commits=2)
        older = run_git(self.repository, 'rev-parse', 'HEAD~1').stdout.strip()
        result = run_tag_script(self.repository, TAG, older)
        self.assertEqual(result.returncode, 1)
        self.assertIn('does not match the pinned release SHA', result.stderr)
        self.assertNotIn(TAG, run_git(self.repository, 'tag', '--list').stdout)

    def test_rejects_a_dirty_tracked_tree(self):
        sha = make_repository(self.repository)
        (self.repository / 'tracked.txt').write_text('local edit\n')
        result = run_tag_script(self.repository, TAG, sha)
        self.assertEqual(result.returncode, 1)
        self.assertIn('tracked modifications', result.stderr)
        self.assertNotIn(TAG, run_git(self.repository, 'tag', '--list').stdout)

    def test_rejects_a_version_tag_that_points_at_another_commit(self):
        make_repository(self.repository, commits=2)
        sha = run_git(self.repository, 'rev-parse', 'HEAD').stdout.strip()
        run_git(self.repository, 'tag', TAG, 'HEAD~1')
        result = run_tag_script(self.repository, TAG, sha)
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"Local tag '{TAG}' points to", result.stderr)

    def test_rejects_another_version_tag_on_the_same_commit(self):
        sha = make_repository(self.repository)
        # An annotated tag always wins git describe over a lightweight tag on the same commit.
        run_git(self.repository, 'tag', '-a', 'v2.0.0', '-m', 'earlier release', sha)
        result = run_tag_script(self.repository, TAG, sha)
        self.assertEqual(result.returncode, 1)
        self.assertIn('git describe returned', result.stderr)

    def test_rejects_malformed_tags_and_shas(self):
        sha = make_repository(self.repository)
        for tag in ('1.2.3', 'v1.2', 'v1.2.3-rc1', 'v01.2.3', 'v1.2.3 '):
            with self.subTest(tag=tag):
                result = run_tag_script(self.repository, tag, sha)
                self.assertEqual(result.returncode, 1)
                self.assertIn('must be vX.Y.Z', result.stderr)
        for malformed in (sha.upper(), sha[:12], 'z' * 40):
            with self.subTest(sha=malformed):
                result = run_tag_script(self.repository, TAG, malformed)
                self.assertEqual(result.returncode, 1)
                self.assertIn('40-character SHA', result.stderr)

    def test_requires_two_arguments(self):
        make_repository(self.repository)
        result = run_tag_script(self.repository, TAG)
        self.assertEqual(result.returncode, 2)
        self.assertIn('usage:', result.stderr)


STUB_TEMPLATE = """#include <vsag/vsag.h>

#include <cstdlib>
#include <string>

namespace vsag {

// Always embedded, so the release-version and exported-symbol checks stay independent. The marker
// mirrors src/vsag.cpp and is NUL-terminated, which is what `strings -a` reports line by line.
__attribute__((used)) const char vsag_test_release_version[] = "%(marker)s";
%(functions)s
}  // namespace vsag
"""

STUB_VERSION = """
std::string
version() {
    return "%s";
}
"""

STUB_INIT = """
bool
init() {
    return true;
}
"""

STUB_CREATE_INDEX = """
tl::expected<std::shared_ptr<Index>, Error>
Factory::CreateIndex(const std::string& name, const std::string& parameters, Allocator* allocator) {
    (void)name;
    (void)parameters;
    (void)allocator;
    std::abort();
}
"""


class CxxArchiveCheckTest(unittest.TestCase):
    """Exercise check_cxx_archive.sh against a prefix that mimics a release archive."""

    @classmethod
    def setUpClass(cls):
        if shutil.which('c++') is None:
            raise unittest.SkipTest('no C++ compiler available')
        cls.cxx = shutil.which('c++')

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name)
        self.prefix = self.workspace / 'vsag'

    def build_prefix(self, *, version=TAG, marker_prefix=True,
                     symbols=('init', 'version', 'create_index'),
                     build_info=True, build_info_tag=TAG, build_info_version=TAG[1:],
                     build_info_commit=COMMIT, headers=True, cmake_config=True):
        functions = []
        if 'init' in symbols:
            functions.append(STUB_INIT)
        if 'version' in symbols:
            functions.append(STUB_VERSION % version)
        if 'create_index' in symbols:
            functions.append(STUB_CREATE_INDEX)

        source = self.workspace / 'stub.cpp'
        marker = f'VSAG_RELEASE_VERSION={version}' if marker_prefix else version
        source.write_text(STUB_TEMPLATE % {'functions': '\n'.join(functions), 'marker': marker})
        self.prefix.mkdir(parents=True, exist_ok=True)
        (self.prefix / 'lib').mkdir()
        library = self.prefix / 'lib/libvsag.so.1.2.3'
        subprocess.run([self.cxx, '-std=c++17', '-fPIC', '-shared',
                        '-I', str(ROOT / 'include'), str(source), '-o', str(library)],
                       check=True, capture_output=True)
        (self.prefix / 'lib/libvsag.so').symlink_to(library.name)

        if headers:
            shutil.copytree(ROOT / 'include/vsag', self.prefix / 'include/vsag')
        if cmake_config:
            config = self.prefix / 'lib/cmake/vsag'
            config.mkdir(parents=True)
            (config / 'vsagConfig.cmake').write_text('placeholder\n')
        if build_info:
            (self.prefix / 'BUILD_INFO').write_text(
                f'tag={build_info_tag}\nversion={build_info_version}\n'
                f'commit={build_info_commit}\nsource_ref=main\n')
        return self.prefix

    def check(self, prefix, tag=TAG):
        return subprocess.run(['bash', str(CHECK_SCRIPT), str(prefix), tag],
                              capture_output=True, text=True)

    def reset_prefix(self):
        shutil.rmtree(self.prefix, ignore_errors=True)

    def test_accepts_a_well_formed_archive(self):
        result = self.check(self.build_prefix())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('checks passed', result.stdout)

    def test_rejects_a_missing_public_symbol(self):
        result = self.check(self.build_prefix(symbols=('init', 'create_index')))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not export vsag::version()', result.stderr)

    def test_rejects_a_missing_create_index_symbol(self):
        result = self.check(self.build_prefix(symbols=('init', 'version')))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('vsag::Factory::CreateIndex', result.stderr)

    def test_rejects_a_library_without_the_final_version(self):
        result = self.check(self.build_prefix(version='v9.9.8'))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not embed the release version marker', result.stderr)

    def test_rejects_a_library_that_only_embeds_the_tag_as_a_substring(self):
        for forged in ('v9.9.90', 'v9.9.9-dirty'):
            with self.subTest(version=forged):
                self.reset_prefix()
                result = self.check(self.build_prefix(version=forged))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('does not embed the release version marker', result.stderr)

    def test_rejects_a_library_with_a_bare_unprefixed_version(self):
        result = self.check(self.build_prefix(marker_prefix=False))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not embed the release version marker', result.stderr)

    def test_rejects_a_missing_build_info(self):
        result = self.check(self.build_prefix(build_info=False))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing BUILD_INFO', result.stderr)

    def test_rejects_mismatched_build_info_values(self):
        for kwargs, message in (
            ({'build_info_tag': 'v9.9.8'}, 'BUILD_INFO tag'),
            ({'build_info_version': '9.9.8'}, 'BUILD_INFO version'),
            ({'build_info_commit': 'abc123'}, 'full lowercase 40-character SHA'),
        ):
            with self.subTest(**kwargs):
                self.reset_prefix()
                result = self.check(self.build_prefix(**kwargs))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_rejects_an_incomplete_layout(self):
        for kwargs, message in (
            ({'headers': False}, 'missing the public header'),
            ({'cmake_config': False}, 'CMake package config'),
        ):
            with self.subTest(**kwargs):
                self.reset_prefix()
                result = self.check(self.build_prefix(**kwargs))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_rejects_a_malformed_tag_argument(self):
        result = self.check(self.build_prefix(), tag='1.2.3')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('must be vX.Y.Z', result.stderr)


class ReleaseWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml
        cls.text = WORKFLOW.read_text()
        cls.jobs = yaml.safe_load(cls.text)['jobs']

    def body(self, name):
        match = re.search(r'(?ms)^  ' + re.escape(name) + r':\n(.*?)(?=^  [\w-]+:\n|\Z)', self.text)
        self.assertIsNotNone(match, f'Missing job {name} in release.yml')
        return match[1]

    def run_commands(self, name):
        return '\n'.join(step['run'] for step in self.jobs[name]['steps'] if 'run' in step)

    def test_archives_job_builds_both_abis_from_the_pinned_tag(self):
        job = self.jobs['cxx-archives']
        body = self.body('cxx-archives')
        self.assertEqual(job['needs'], ['candidate'])
        self.assertEqual(job['timeout-minutes'], 300)
        # The last in-job dist.sh run took about 155 minutes; the timeout must keep headroom.
        self.assertIn('took about 155 minutes', body)
        self.assertEqual(job['permissions'], {'contents': 'read'})

        checkout = next(step for step in job['steps']
                        if step.get('uses', '').startswith('actions/checkout'))
        self.assertEqual(checkout['with']['ref'], '${{ needs.candidate.outputs.sha }}')
        self.assertEqual(checkout['with']['fetch-depth'], 0)
        self.assertIs(checkout['with']['persist-credentials'], False)

        runs = self.run_commands('cxx-archives')
        self.assertIn('bash "$RUNNER_TEMP/release-tooling/scripts/release/tag_source.sh" '
                      '"$TAG_NAME" "$RELEASE_SHA"', runs)
        self.assertIn('./scripts/release/dist.sh', runs)
        self.assertIn('vsag-$TAG_NAME-pre-cxx11-abi.tar.gz', runs)
        self.assertIn('vsag-$TAG_NAME-cxx11-abi.tar.gz', runs)
        self.assertIn('grep -Fxq -- "VSAG_RELEASE_VERSION=$TAG_NAME"', runs)
        self.assertIn('sha256sum', runs)
        self.assertIn('> SHA256SUMS', runs)
        self.assertIn('$GITHUB_STEP_SUMMARY', runs)
        self.assertIn('Free Disk Space', body)

        upload = job['steps'][-1]
        self.assertTrue(upload['uses'].startswith('actions/upload-artifact'))
        self.assertEqual(upload['with']['name'], 'release-cxx-archives')
        self.assertEqual(upload['with']['if-no-files-found'], 'error')
        self.assertEqual(upload['with']['path'], 'dist/*.tar.gz\ndist/SHA256SUMS\n')

    def test_verify_job_matrix_covers_both_compilers_and_abis(self):
        job = self.jobs['cxx-archive-verify']
        self.assertEqual(job['needs'], ['candidate', 'cxx-archives'])
        self.assertEqual(job['runs-on'], 'ubuntu-24.04')
        self.assertEqual(job['permissions'], {'contents': 'read'})
        strategy = job['strategy']
        self.assertIs(strategy['fail-fast'], False)
        self.assertEqual(strategy['matrix']['compiler'], ['gcc13', 'clang20'])
        self.assertEqual(strategy['matrix']['abi'], [0, 1])
        self.assertEqual(len(strategy['matrix']['compiler']) * len(strategy['matrix']['abi']), 4)

        download = next(step for step in job['steps']
                        if step.get('uses', '').startswith('actions/download-artifact'))
        self.assertEqual(download['with']['name'], 'release-cxx-archives')

        runs = self.run_commands('cxx-archive-verify')
        self.assertIn('scripts/release/check_cxx_archive.sh', runs)
        self.assertIn('scripts/release/check_compatibility.sh', runs)
        self.assertIn('baseline=2.17', runs)
        self.assertIn('baseline=2.28', runs)
        self.assertIn('libaio1t64', runs)
        self.assertIn('libgomp1', runs)
        self.assertIn('CC=gcc-13 CXX=g++-13', runs)
        self.assertIn('CC=clang-20 CXX=clang++-20', runs)

        steps = job['steps']
        evidence = steps[-1]
        self.assertTrue(evidence['uses'].startswith('actions/upload-artifact'))
        self.assertEqual(evidence['if'], 'always()')
        self.assertEqual(evidence['with']['name'],
                         'release-cxx-verify-${{ matrix.compiler }}-abi${{ matrix.abi }}')

        names = [step.get('name') for step in steps]
        record_index = names.index('Record the verified archive digest')
        upload_index = names.index('Upload the verified archive digest')
        self.assertLess(names.index('Compile, link and run the installed C++17 client'), record_index)
        self.assertEqual(upload_index, record_index + 1)
        self.assertLess(upload_index, len(steps) - 1)

        record = steps[record_index]
        self.assertIn('cd "$RUNNER_TEMP/dist"', record['run'])
        self.assertIn('sha256sum "vsag-$TAG_NAME-$suffix.tar.gz"', record['run'])
        self.assertIn('"$RUNNER_TEMP/verified/${{ matrix.compiler }}-abi${{ matrix.abi }}.sha256"',
                      record['run'])

        digest_upload = steps[upload_index]
        self.assertEqual(digest_upload['with'],
                         {'name': 'release-cxx-verified-${{ matrix.compiler }}-abi${{ matrix.abi }}',
                          'path': '${{ runner.temp }}/verified/*.sha256',
                          'if-no-files-found': 'error'})

    def test_publication_only_reuploads_the_validated_archives(self):
        job = self.jobs['publish']
        # Publication consumes the sealed bundle, which waits for the source-build gate and for
        # every archive verifier; publish itself never rebuilds or repackages an archive.
        self.assertIn('release-manifest', job['needs'])
        seal = self.jobs['release-manifest']
        self.assertLessEqual({'candidate', 'toolchain-installed-client',
                              'toolchain-source-baseline', 'c-archive-verify',
                              'cxx-archive-verify'}, set(seal['needs']))
        runs = self.run_commands('publish')
        self.assertNotIn('dist.sh', runs)
        self.assertNotIn('install -m 0644', runs)
        self.assertIn('make_release_manifest.py verify', runs)
        self.assertIn('publish_github.py stage', runs)
        self.assertIn('publish_github.py publish', runs)

        steps = job['steps']
        download = next(step for step in steps
                        if step.get('uses', '').startswith('actions/download-artifact'))
        self.assertEqual(download['with']['artifact-ids'], '${{ env.BUNDLE_ARTIFACT_ID }}')
        self.assertEqual(download['with']['path'], '${{ env.PUBLISH_DIR }}/bundle')

        publish = next(step for step in steps
                       if 'publish_github.py publish' in step.get('run', ''))
        self.assertIn('--allow-public "$allow_public"', publish['run'])

    def test_publication_requires_the_digests_recorded_by_the_verification_jobs(self):
        steps = self.jobs['release-manifest']['steps']
        names = [step.get('name') for step in steps]
        download_index = names.index('Download verified archive digests')
        assert_index = names.index('Assert archives match every verification digest')
        c_assert_index = names.index('Assert the C archive matches its verification digest')
        seal_index = names.index('Seal the six verified files into a manifest')
        upload_index = names.index('Upload the sealed release bundle')
        self.assertLess(download_index, assert_index)
        self.assertLess(assert_index, seal_index)
        self.assertLess(c_assert_index, seal_index)
        # The digest assertions run before the bundle is sealed and uploaded, and publish only
        # downloads that bundle, so an archive never reaches publication unverified.
        self.assertLess(seal_index, upload_index)

        download = steps[download_index]
        self.assertTrue(download['uses'].startswith('actions/download-artifact'))
        self.assertEqual(download['with'], {'pattern': 'release-cxx-verified-*',
                                            'merge-multiple': True,
                                            'path': '${{ runner.temp }}/seal/download/'
                                                    'release-cxx-verified'})

        assertion = steps[assert_index]
        self.assertIn('check_verified_digests.sh', assertion['run'])
        self.assertIn('release-cxx-verified', assertion['run'])
        self.assertIn('release-cxx-archives', assertion['run'])
        self.assertEqual(assertion['env']['TAG_NAME'], '${{ needs.candidate.outputs.tag }}')

        publish = self.jobs['publish']
        self.assertIn('release-manifest', publish['needs'])
        self.assertIn('needs.release-manifest.outputs.bundle-artifact-id',
                      publish['env']['BUNDLE_ARTIFACT_ID'])

    def test_release_jobs_share_the_candidate_condition(self):
        # The candidate also runs operation=dev; these archive jobs stay release-only.
        expected = ("${{ github.event_name == 'workflow_dispatch' "
                    "&& inputs.operation == 'release' }}")
        for name in ('cxx-archives', 'cxx-archive-verify', 'toolchain-installed-client'):
            with self.subTest(job=name):
                self.assertEqual(self.jobs[name]['if'], expected)
        # publish can also resume an earlier run, so it accepts either sealed bundle instead of
        # the plain candidate condition.
        publish_if = self.jobs['publish']['if']
        self.assertNotEqual(publish_if, expected)
        self.assertIn("needs.release-manifest.result == 'success'", publish_if)
        self.assertIn("needs.recover-locate.result == 'success'", publish_if)

    def test_source_build_gate_and_archive_gate_both_block_publication(self):
        job = self.jobs['toolchain-installed-client']
        self.assertEqual(job['needs'], ['candidate'])
        self.assertEqual(job['runs-on'], 'ubuntu-24.04')
        self.assertEqual(job['permissions'], {'contents': 'read'})
        self.assertIs(job['strategy']['fail-fast'], False)
        self.assertEqual(job['strategy']['matrix']['compiler'], ['gcc13', 'clang20'])
        self.assertEqual(job['strategy']['matrix']['abi'], [0, 1])

        checkout, action = job['steps']
        self.assertTrue(checkout['uses'].startswith('actions/checkout'))
        self.assertEqual(checkout['with']['ref'], '${{ github.workflow_sha }}')
        self.assertEqual(action['uses'], './.github/actions/toolchain-compatibility-installed-client')
        self.assertEqual(action['with'], {'matrix-compiler': '${{ matrix.compiler }}',
                                          'matrix-abi': '${{ matrix.abi }}',
                                          'target-ref': '${{ needs.candidate.outputs.sha }}'})

        self.assertLess(self.text.index('\n  cxx-archive-verify:\n'),
                        self.text.index('\n  toolchain-installed-client:\n'))
        self.assertLess(self.text.index('\n  toolchain-installed-client:\n'),
                        self.text.index('\n  toolchain-source-baseline:\n'))
        self.assertLess(self.text.index('\n  cxx-archives:\n'),
                        self.text.index('\n  cxx-archive-verify:\n'))
        for name in ('toolchain-installed-client', 'cxx-archive-verify'):
            self.assertIn(name, self.jobs['release-manifest']['needs'])


class VerifiedDigestCheckTest(unittest.TestCase):
    """Exercise check_verified_digests.sh, which gates publication on the verification digests."""

    compilers = ('gcc13', 'clang20')
    abis = (0, 1)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name)
        self.verified = self.workspace / 'verified'
        self.dist = self.workspace / 'dist'
        self.verified.mkdir()
        self.dist.mkdir()
        self.archives = {
            0: f'vsag-{TAG}-pre-cxx11-abi.tar.gz',
            1: f'vsag-{TAG}-cxx11-abi.tar.gz',
        }
        for abi, name in self.archives.items():
            (self.dist / name).write_bytes(f'archive for abi {abi}\n'.encode())

    def digest(self, name):
        return hashlib.sha256((self.dist / name).read_bytes()).hexdigest()

    def record(self, compiler, abi, digest=None, name=None):
        name = name or self.archives[abi]
        digest = digest or self.digest(name)
        (self.verified / f'{compiler}-abi{abi}.sha256').write_text(f'{digest}  {name}\n')

    def record_all(self):
        for compiler in self.compilers:
            for abi in self.abis:
                self.record(compiler, abi)

    def check(self, *args):
        return subprocess.run(['bash', str(VERIFIED_SCRIPT), *args],
                              capture_output=True, text=True)

    def assert_rejected(self, needle):
        result = self.check(str(self.verified), str(self.dist), TAG)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('::error::', result.stderr)
        self.assertIn(needle, result.stderr)

    def test_accepts_the_four_matching_records(self):
        self.record_all()
        result = self.check(str(self.verified), str(self.dist), TAG)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Verified digest records match the published archives', result.stdout)

    def test_rejects_a_recorded_digest_that_differs_from_the_archive(self):
        self.record_all()
        self.record('clang20', 1, digest='0' * 64)
        self.assert_rejected('but the published archive digest is')

    def test_rejects_a_missing_verification_record(self):
        self.record_all()
        (self.verified / 'clang20-abi1.sha256').unlink()
        self.assert_rejected('Expected exactly 4 verified archive digest records')

    def test_rejects_an_extra_verification_record(self):
        self.record_all()
        (self.verified / 'extra.sha256').write_text(f'{"a" * 64}  {self.archives[0]}\n')
        self.assert_rejected('Expected exactly 4 verified archive digest records')

    def test_rejects_a_record_for_an_unexpected_archive(self):
        self.record_all()
        (self.verified / 'clang20-abi1.sha256').write_text(f'{"a" * 64}  other.tar.gz\n')
        self.assert_rejected('Unexpected verified digest record')

    def test_rejects_more_than_two_records_for_one_archive(self):
        self.record_all()
        self.record('clang20', 1, name=self.archives[0])
        self.assert_rejected('Expected exactly 2 verified digest records')

    def test_rejects_malformed_records(self):
        for record in (f'{"a" * 64} {self.archives[0]}\n',
                       f'{"a" * 64}  dist/{self.archives[0]}\n',
                       f'not-a-digest  {self.archives[0]}\n',
                       f'{"a" * 64}  {self.archives[0]}\n{"b" * 64}  {self.archives[1]}\n'):
            with self.subTest(record=record):
                for existing in self.verified.iterdir():
                    existing.unlink()
                self.record_all()
                (self.verified / 'gcc13-abi0.sha256').write_text(record)
                self.assert_rejected("must contain exactly one '<sha256>  <archive>' line")

    def test_rejects_a_missing_published_archive(self):
        self.record_all()
        (self.dist / self.archives[1]).unlink()
        self.assert_rejected('is missing from')

    def test_rejects_invalid_arguments(self):
        self.assertEqual(self.check(str(self.verified), str(self.dist)).returncode, 2)
        self.assertEqual(self.check(str(self.verified / 'missing'), str(self.dist), TAG).returncode, 1)
        result = self.check(str(self.verified), str(self.dist), '1.2.3')
        self.assertEqual(result.returncode, 1)
        self.assertIn('must be vX.Y.Z', result.stderr)


if __name__ == '__main__':
    unittest.main()
