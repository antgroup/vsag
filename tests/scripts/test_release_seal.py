"""Release sealing: the workflow-side tooling split, the candidate gate and the bundle contracts.

Verifiers that only inspect finished artifacts run from the workflow commit, so a verifier fix
never requires a new release source. Everything that compiles the candidate's own sources stays
at the candidate checkout, and the candidate gate keeps that split from drifting.
"""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / '.github/workflows/release.yml'
TOOLING = '$RUNNER_TEMP/release-tooling'
EXTRACT = 'Extract release tooling from the workflow commit'
GATE = 'Require release entry points in the candidate'
# Helpers that only inspect finished artifacts. Each one is extracted from the workflow commit.
WORKFLOW_SIDE = {
    'scripts/release/tag_source.sh',
    'scripts/release/check_release_wheels.py',
    'scripts/release/check_verified_digests.sh',
    'scripts/release/check_concurrency_report.py',
    'scripts/release/fetch_compatibility_fixtures.py',
    'scripts/release/compatibility_fixtures.json',
    'scripts/release/check_cxx_archive.sh',
    'scripts/release/check_c_archive.sh',
    'scripts/release/make_release_manifest.py',
    'scripts/release/publish_github.py',
    'scripts/release/publish_index.py',
    'scripts/release/release_candidate.py',
    'scripts/release/smoke_pyvsag.py',
    'scripts/ci/verify_compatibility_cache.py',
}
TOKEN = re.compile(r'(?<![\w.-])(\./(?:scripts|tests)/[\w./-]+|(?:scripts|tests)/[\w./-]+)')


def tokens(text):
    """Candidate-side path tokens referenced by a shell snippet or an env value."""
    return {match.group(1).removeprefix('./') for match in TOKEN.finditer(str(text))}


class ReleaseSealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = yaml.safe_load(WORKFLOW.read_text())['jobs']

    def steps(self, name):
        return self.jobs[name]['steps']

    def extraction_paths(self):
        """Paths listed by the workflow-commit extraction step."""
        step = next(step for step in self.steps('cxx-archives') if step.get('name') == EXTRACT)
        line = next(line for line in step['run'].splitlines()
                    if line.startswith('git archive "$WORKFLOW_SHA"'))
        return [token for token in line.split()[3:] if token != '\\']

    def candidate_gate_paths(self):
        gate = next(step for step in self.steps('candidate') if step.get('name') == GATE)
        block = re.search(r'entry_points=\(\n(.*?)\n\s*\)', gate['run'], re.S)[1]
        return set(re.findall(r'(?m)^\s+(\S+)$', block))

    def expanded_entry_points(self, paths):
        """A referenced directory stands for the files it ships, so the gate must list each one."""
        expanded = set()
        for path in paths:
            target = ROOT / path
            if target.is_dir():
                expanded |= {str(child.relative_to(ROOT))
                             for child in target.rglob('*') if child.is_file()}
            else:
                expanded.add(path)
        return expanded

    def test_workflow_side_scripts_run_from_the_workflow_commit(self):
        prefix = TOOLING + '/'
        for name, body in self.jobs.items():
            steps = body.get('steps', [])
            extraction = next((index for index, step in enumerate(steps)
                               if step.get('name') == EXTRACT), None)
            from_workflow_commit = any(
                str(step.get('uses', '')).startswith('actions/checkout')
                and step.get('with', {}).get('ref') == '${{ github.workflow_sha }}'
                for step in steps)
            for index, step in enumerate(steps):
                if index == extraction or from_workflow_commit:
                    continue
                text = step.get('run') or ''
                for path in sorted(WORKFLOW_SIDE):
                    start = text.find(path)
                    while start != -1:
                        self.assertTrue(text[start - len(prefix):start] == prefix,
                                        f'{name}: {path} must run from {TOOLING}')
                        start = text.find(path, start + 1)
            uses = [index for index, step in enumerate(steps)
                    if index != extraction and TOOLING in (step.get('run') or '')]
            if uses:
                self.assertIsNotNone(extraction, f'{name}: uses {TOOLING} without extracting it')
                self.assertLess(extraction, uses[0], name)

    def test_candidate_gate_covers_every_candidate_side_path(self):
        declared = self.candidate_gate_paths()
        referenced = set()
        for body in self.jobs.values():
            steps = body.get('steps', [])
            extraction = next((index for index, step in enumerate(steps)
                               if step.get('name') == EXTRACT), None)
            from_workflow_commit = any(
                str(step.get('uses', '')).startswith('actions/checkout')
                and step.get('with', {}).get('ref') == '${{ github.workflow_sha }}'
                for step in steps)
            for index, step in enumerate(steps):
                if index == extraction:
                    continue
                referenced |= tokens((step.get('run') or '').replace(TOOLING + '/', ''))
                for value in (step.get('env') or {}).values():
                    referenced |= tokens(value)
                uses = step.get('uses') or ''
                if uses.startswith('./') and not from_workflow_commit:
                    referenced.add(uses.removeprefix('./'))
        referenced = self.expanded_entry_points(referenced)
        # Only source paths that exist in the repository are candidate-side; build outputs such
        # as ./build-release/tests/functests are produced by the candidate, not shipped by it.
        referenced = {path for path in referenced
                      if path not in WORKFLOW_SIDE and (ROOT / path).exists()}
        self.assertEqual(sorted(referenced - declared), [],
                         'the candidate gate would let a missing entry point through')

    def test_candidate_gate_entry_points_are_real_files(self):
        for path in sorted(self.candidate_gate_paths()):
            self.assertTrue((ROOT / path).is_file(),
                            f'{path} is listed as a release entry point but HEAD has no such file')

    def test_extraction_covers_every_workflow_side_script(self):
        listed = self.extraction_paths()
        self.assertEqual(listed,
                         ['scripts/release', 'scripts/ci/verify_compatibility_cache.py'])
        for path in sorted(WORKFLOW_SIDE):
            self.assertTrue(any(path == entry or path.startswith(entry + '/') for entry in listed),
                            f'{path} is used but not extracted')
        for step in [step for body in self.jobs.values() for step in body.get('steps', [])
                     if step.get('name') == EXTRACT]:
            self.assertEqual(step['env'], {'WORKFLOW_SHA': '${{ github.workflow_sha }}'})
            # A shallow fetch is only allowed when the commit is missing, so a full candidate clone
            # never gets a shallow graft that would change git describe.
            self.assertIn('if ! git cat-file -e "$WORKFLOW_SHA^{commit}"', step['run'])
            self.assertIn('git fetch --no-tags --depth=1 origin "$WORKFLOW_SHA"', step['run'])

    def test_c_archive_verifier_compiles_the_candidate_client(self):
        run = next(step['run'] for step in self.jobs['c-archive-verify']['steps']
                   if 'check_c_archive.sh' in step.get('run', ''))
        # github.workspace is the host path inside container jobs; the shell variable is not.
        self.assertIn('VSAG_C_CLIENT_SOURCE="$GITHUB_WORKSPACE/tests/c_client/vsag_c_client.c"',
                      run)

    def test_seal_job_blocks_publication_and_records_the_recovery_window(self):
        seal = self.jobs['release-manifest']
        publish = self.jobs['publish']
        self.assertIn('release-manifest', publish['needs'])
        # Publication reads nothing but the sealed bundle and the recovery locator.
        self.assertLessEqual(set(publish['needs']) - {'release-manifest', 'recover-locate'},
                             set(seal['needs']))
        self.assertNotIn('release-manifest', seal['needs'])
        self.assertIn("needs.release-manifest.result == 'success'", publish['if'])
        self.assertEqual(seal['permissions'], {'contents': 'read', 'actions': 'read'})
        checkout = next(step for step in seal['steps']
                        if str(step.get('uses', '')).startswith('actions/checkout'))
        self.assertEqual(checkout['with'], {'ref': '${{ github.workflow_sha }}',
                                            'persist-credentials': False})

        uploads = {step.get('id'): step for step in seal['steps']
                   if str(step.get('uses', '')).startswith('actions/upload-artifact')}
        self.assertEqual(set(uploads), {'bundle', 'reports', 'intent'})
        for step in uploads.values():
            self.assertEqual(step['with']['retention-days'], 30)
            self.assertEqual(step['with']['if-no-files-found'], 'error')
        self.assertEqual(uploads['bundle']['with']['compression-level'], 0)
        self.assertTrue(uploads['bundle']['with']['path'].endswith('/seal/bundle'))
        self.assertTrue(uploads['reports']['with']['path'].endswith('/seal/reports'))
        # The publication intent travels with the bundle, so a sealed run always has one.
        self.assertEqual(uploads['intent']['with']['name'],
                         'release-publish-intent-${{ needs.candidate.outputs.tag }}')
        self.assertTrue(uploads['intent']['with']['path'].endswith('/publish-intent'))
        self.assertEqual(seal['outputs']['intent-artifact-id'],
                         '${{ steps.intent.outputs.artifact-id }}')

        downloads = [step['with'] for step in seal['steps']
                     if str(step.get('uses', '')).startswith('actions/download-artifact')
                     and 'name' in step['with'] and step['with']['name'].startswith('release-')]
        self.assertEqual(len({item['path'] for item in downloads}), len(downloads))
        self.assertEqual(len(downloads), 11)

        runs = '\n'.join(step.get('run') or '' for step in seal['steps'])
        self.assertIn('files="$bundle/files"', runs)
        self.assertIn('--files-dir "$files"', runs)
        self.assertIn('--output "$bundle/release-manifest.json"', runs)
        self.assertIn('make_release_manifest.py verify', runs)
        self.assertIn('check_verified_digests.sh', runs)
        self.assertIn('repos/$GITHUB_REPOSITORY/actions/artifacts/', runs)
        self.assertIn('expires_at', runs)
        self.assertIn('29 * 24 * 60 * 60', runs)
        self.assertIn('::error::', runs)
        self.assertIn('recovery-deadline', seal['outputs'])
        self.assertIn({'NEEDS_JSON': '${{ toJSON(needs) }}'},
                      [step.get('env') for step in seal['steps']])
        # The old-index compatibility gate must leave evidence behind for the seal job.
        compatibility = self.jobs['release-compatibility']
        evidence = next(step for step in compatibility['steps']
                        if str(step.get('uses', '')).startswith('actions/upload-artifact'))
        self.assertEqual(evidence['with']['name'], 'release-compatibility-report')
        self.assertEqual(evidence['if'], '${{ always() }}')
        self.assertEqual(evidence['with']['retention-days'], 30)
        self.assertIn('release-compatibility-report',
                      [step['with'].get('name') for step in seal['steps']
                       if str(step.get('uses', '')).startswith('actions/download-artifact')])

    def step(self, job, name):
        return next(step for step in self.jobs[job]['steps'] if step.get('name') == name)

    def test_release_uploads_are_retry_safe(self):
        seal = {step.get('id'): step for step in self.jobs['release-manifest']['steps']
                if str(step.get('uses', '')).startswith('actions/upload-artifact')}
        uploads = [
            self.step('release-compatibility', 'Upload compatibility evidence'),
            seal['bundle'],
            seal['reports'],
            seal['intent'],
            self.step('c-archive-verify', 'Upload verified C archive digest'),
        ]
        for step in uploads:
            # A re-run of the same attempt must replace the artifact, not collide with it.
            self.assertIs(step['with'].get('overwrite'), True, step['with']['name'])

    def test_seal_job_bundles_every_gate_report(self):
        downloads = {step['with'].get('pattern') or step['with'].get('name'): step['with']
                     for step in self.jobs['release-manifest']['steps']
                     if str(step.get('uses', '')).startswith('actions/download-artifact')}
        wheel_tests = downloads['python-report-release-wheels-test-linux-*-${{ github.run_id }}']
        toolchain = downloads['compatibility-*-abi*']
        for item in (wheel_tests, toolchain):
            self.assertEqual(item['path'], '${{ runner.temp }}/seal/reports')
            # One directory per source artifact, so a report never overwrites another.
            self.assertNotIn('merge-multiple', item)
        self.assertEqual(downloads['release-c-verified']['path'],
                         '${{ runner.temp }}/seal/download/release-c-verified')

    def test_c_archive_digest_is_recorded_and_rechecked(self):
        names = [step.get('name') for step in self.jobs['c-archive-verify']['steps']]
        record = names.index('Record the verified C archive digest')
        self.assertLess(names.index('Verify archive on glibc 2.28'), record)
        self.assertLess(record, names.index('Upload verification report'))
        run = self.jobs['c-archive-verify']['steps'][record]['run']
        self.assertIn('mkdir -p dist/release-c-verified', run)
        self.assertIn('dist/release-c-verified/c-archive.sha256', run)
        upload = self.step('c-archive-verify', 'Upload verified C archive digest')
        self.assertEqual(upload['uses'], 'actions/upload-artifact@v6')
        self.assertEqual(upload['with'], {'name': 'release-c-verified',
                                          'path': 'dist/release-c-verified',
                                          'if-no-files-found': 'error',
                                          'overwrite': True})
        # Only a successful verification records a digest, so the upload never runs early.
        self.assertNotIn('if', upload)

        seal = self.jobs['release-manifest']
        seal_names = [step.get('name') for step in seal['steps']]
        check = seal_names.index('Assert the C archive matches its verification digest')
        self.assertLess(seal_names.index('Assert archives match every verification digest'), check)
        self.assertLess(check, seal_names.index('Seal the six verified files into a manifest'))
        self.assertLess(seal_names.index('Download verified C archive digest'), check)
        script = seal['steps'][check]['run']
        self.assertIn('name="vsag-c-$TAG_NAME-linux-x86_64.tar.gz"', script)
        self.assertIn('seal/download/release-c-archive', script)
        self.assertIn('::error::', script)
        self.assertIn('exit 1', script)

    def test_the_extracted_tooling_is_runnable(self):
        with tempfile.TemporaryDirectory() as tmp:
            archived = subprocess.run(['git', '-C', str(ROOT), 'archive', 'HEAD',
                                       *self.extraction_paths()],
                                      capture_output=True, check=True)
            subprocess.run(['tar', '-x', '-C', tmp], input=archived.stdout, check=True)
            for path in sorted(WORKFLOW_SIDE):
                extracted = Path(tmp) / path
                if not extracted.exists():
                    # Untracked tooling is absent from `git archive HEAD`; the workflow commit
                    # ships it, so only the tracked verifiers are exercised here.
                    self.assertTrue((ROOT / path).exists(), path)
                    continue
                if extracted.suffix == '.py':
                    done = subprocess.run([sys.executable, str(extracted), '--help'],
                                          capture_output=True, text=True, timeout=60)
                    self.assertEqual(done.returncode, 0, f'{path}: {done.stderr}')
                elif extracted.suffix == '.sh':
                    done = subprocess.run(['bash', '-n', str(extracted)],
                                          capture_output=True, text=True, timeout=60)
                    self.assertEqual(done.returncode, 0, f'{path}: {done.stderr}')
            # The fixtures file is data, not a program: it must travel with the verifier.
            fixtures = Path(tmp) / 'scripts/release/compatibility_fixtures.json'
            self.assertTrue(fixtures.is_file())


if __name__ == '__main__':
    unittest.main()
