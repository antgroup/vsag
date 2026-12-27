"""Release publication: the approval-gated publish job, its recovery mode and post-publish checks.

Publication replaced the former `build-and-release` job, which created a public GitHub Release
with only the C++ archives. It now runs behind the `release` environment, ships all six sealed
files plus their manifest, uploads the wheels to the package index and only then makes the GitHub
Release public. Recovery resumes that path from the sealed bundle of an earlier run instead of
rebuilding anything.
"""
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.release.make_release_manifest import expected_files  # noqa: E402
from scripts.release import publish_github, publish_index  # noqa: E402

WORKFLOW = ROOT / '.github/workflows/release.yml'
VERSION = '1.2.3'
TAG = 'v1.2.3'
NEW_JOBS = ('recover-locate', 'publish', 'publish-verify', 'publish-report')
# The publish job in execution order; every entry must exist as a step name, once.
PUBLISH_ORDER = (
    'Download the sealed release bundle',
    'Download the publication intent',
    'Verify the sealed bundle',
    'Resolve the package index',
    'Create the release tag at the pinned commit',
    'Stage the draft GitHub Release',
    'Plan the wheel upload',
    'Upload the wheels to the package index',
    'Verify the wheels on the package index',
    'Make the GitHub Release public',
)


class ReleasePublishTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = yaml.safe_load(WORKFLOW.read_text())
        cls.jobs = cls.workflow['jobs']
        cls.publish = cls.jobs['publish']
        cls.steps = cls.publish['steps']
        cls.seal = cls.jobs['release-manifest']
        cls.seal_steps = cls.seal['steps']

    def step(self, name):
        return next(step for step in self.steps if step.get('name') == name)

    def seal_step(self, name):
        return next(step for step in self.seal_steps if step.get('name') == name)

    def test_build_and_release_is_gone(self):
        self.assertNotIn('build-and-release', self.jobs)
        self.assertNotIn('build-and-release', WORKFLOW.read_text())
        uses = [str(step.get('uses', '')) for step in self.steps]
        # The release is created by publish_github.py behind the environment approval, never by a
        # release action that would also upload an incomplete file set.
        self.assertFalse(any('action-gh-release' in use for use in uses))

    def test_legacy_token_publishing_path_is_retired(self):
        text = WORKFLOW.read_text()
        # A hand-published GitHub Release must no longer build or upload anything.
        self.assertNotIn('release', self.workflow[True])
        for retired in ('wheels-build', 'wheels-publish'):
            self.assertNotIn(retired, self.jobs)
        self.assertNotIn('PYPI_API_TOKEN', text)
        self.assertNotIn('password:', text)
        # Trusted Publishing is the only upload path, and it needs the approval environment.
        uploaders = [name for name, job in self.jobs.items()
                     if any('pypa/gh-action-pypi-publish' in str(step.get('uses', ''))
                            for step in job.get('steps', []))]
        self.assertEqual(uploaders, ['publish', 'dev-publish'])
        self.assertEqual(self.publish['environment']['name'], 'release')
        self.assertEqual(self.publish['permissions']['id-token'], 'write')
        # A development publication is approved by the same environment and Trusted Publisher,
        # except for the weekly schedule, which has no reviewer and uses the dev-only environment.
        dev_publish = self.jobs['dev-publish']
        self.assertEqual(dev_publish['environment']['name'],
                         "${{ github.event_name == 'schedule' && 'dev-release' || 'release' }}")
        self.assertEqual(dev_publish['permissions']['id-token'], 'write')

    def test_workflow_dispatch_offers_recovery(self):
        dispatch = self.workflow[True]['workflow_dispatch']['inputs']
        self.assertEqual(dispatch['operation']['options'],
                         ['release', 'dev', 'recover', 'index'])
        original = dispatch['original_run_id']
        self.assertEqual(original['type'], 'string')
        self.assertIs(original['required'], False)
        self.assertIn('operation=recover only', original['description'])

    def test_recover_locate_mirrors_the_candidate_gate(self):
        job = self.jobs['recover-locate']
        candidate = self.jobs['candidate']
        self.assertEqual(job['runs-on'], 'ubuntu-24.04')
        self.assertEqual(job['permissions'], {'contents': 'read', 'actions': 'read'})
        # The candidate also runs operation=dev; the recovery gate itself stays release-shaped.
        self.assertEqual(job['if'], "${{ github.event_name == 'workflow_dispatch' "
                                    "&& inputs.operation == 'recover' }}")
        # Recovery is approved by the same role check as a new release. Only the candidate skips
        # the lookup for a scheduled run, where there is no initiator to authorize.
        self.assertEqual(job['steps'][0], {key: value for key, value in candidate['steps'][0].items()
                                           if key != 'if'})
        self.assertNotIn('if', job['steps'][0])
        self.assertEqual(job['steps'][0]['id'], 'role')

        checkout = next(step for step in job['steps']
                        if str(step.get('uses', '')).startswith('actions/checkout'))
        self.assertEqual(checkout['with'], {'ref': '${{ github.workflow_sha }}',
                                            'persist-credentials': False})

        locate = next(step for step in job['steps'] if step.get('id') == 'locate')
        self.assertIn('python3 scripts/release/publish_github.py locate', locate['run'])
        self.assertEqual(locate['env']['GH_TOKEN'], '${{ github.token }}')
        self.assertEqual(locate['env']['ORIGINAL_RUN_ID'], '${{ inputs.original_run_id }}')
        self.assertIn('--role "$ACTOR_ROLE"', locate['run'])
        self.assertIn('--role "$TRIGGERING_ACTOR_ROLE"', locate['run'])
        self.assertIn('--repository "$GITHUB_REPOSITORY"', locate['run'])
        self.assertEqual(set(job['outputs']),
                         {'bundle-artifact-id', 'run-id', 'tag', 'intent-artifact-id'})

    def test_publish_is_approval_gated_and_concurrency_safe(self):
        self.assertEqual(self.publish['environment'],
                         {'name': 'release',
                          'url': '${{ github.server_url }}/${{ github.repository }}/releases'})
        self.assertEqual(self.publish['permissions'],
                         {'contents': 'write', 'actions': 'read', 'id-token': 'write'})
        self.assertEqual(self.publish['runs-on'], 'ubuntu-24.04')
        concurrency = self.publish['concurrency']
        self.assertIn('release-publish', concurrency['group'])
        self.assertIn('github.repository', concurrency['group'])
        self.assertIs(concurrency['cancel-in-progress'], False)

    def test_publish_runs_for_a_release_or_a_recovery(self):
        condition = self.publish['if']
        self.assertIn('always()', condition)
        self.assertIn("inputs.operation == 'release'", condition)
        self.assertIn("needs.release-manifest.result == 'success'", condition)
        self.assertIn("inputs.operation == 'recover'", condition)
        self.assertIn("needs.recover-locate.result == 'success'", condition)
        self.assertEqual(set(self.publish['needs']),
                         {'candidate', 'release-manifest', 'recover-locate'})
        self.assertEqual(set(self.publish['outputs']),
                         {'version', 'tag', 'sha', 'manifest-sha256', 'index', 'public'})

    def test_publish_reads_the_bundle_of_the_selected_path(self):
        env = self.publish['env']
        self.assertEqual(env['PUBLISH_DIR'], '${{ github.workspace }}/publish')
        self.assertIn('needs.recover-locate.outputs.bundle-artifact-id',
                      env['BUNDLE_ARTIFACT_ID'])
        self.assertIn('needs.release-manifest.outputs.bundle-artifact-id',
                      env['BUNDLE_ARTIFACT_ID'])
        self.assertIn("inputs.operation == 'recover'", env['BUNDLE_ARTIFACT_ID'])
        self.assertIn('needs.recover-locate.outputs.run-id', env['BUNDLE_RUN_ID'])
        self.assertIn('github.run_id', env['BUNDLE_RUN_ID'])
        self.assertIn('needs.recover-locate.outputs.tag', env['RELEASE_TAG'])
        self.assertIn('needs.candidate.outputs.tag', env['RELEASE_TAG'])
        self.assertEqual(env['INTENT_ARTIFACT_ID'],
                         "${{ inputs.operation == 'recover' && "
                         "needs.recover-locate.outputs.intent-artifact-id || "
                         "needs.release-manifest.outputs.intent-artifact-id }}")

        download = self.step('Download the sealed release bundle')
        self.assertEqual(download['with'],
                         {'artifact-ids': '${{ env.BUNDLE_ARTIFACT_ID }}',
                          'run-id': '${{ env.BUNDLE_RUN_ID }}',
                          'github-token': '${{ github.token }}',
                          'merge-multiple': True,
                          'path': '${{ env.PUBLISH_DIR }}/bundle'})

    def test_publish_step_order(self):
        names = [step.get('name') for step in self.steps]
        positions = [names.index(name) for name in PUBLISH_ORDER]
        self.assertEqual(positions, sorted(positions))
        # Nothing may publish before the sealed files are re-verified.
        self.assertLess(names.index('Download the sealed release bundle'),
                        names.index('Verify the sealed bundle'))
        self.assertLess(names.index('Verify the sealed bundle'),
                        names.index('Create the release tag at the pinned commit'))
        self.assertLess(names.index('Verify the wheels on the package index'),
                        names.index('Make the GitHub Release public'))

    def test_verify_step_pins_the_bundle_to_its_run_and_repository(self):
        verify = self.step('Verify the sealed bundle')
        self.assertEqual(verify['id'], 'manifest')
        run = verify['run']
        self.assertIn('make_release_manifest.py verify', run)
        self.assertIn('--manifest "$PUBLISH_DIR/bundle/release-manifest.json"', run)
        self.assertIn('--files-dir "$PUBLISH_DIR/bundle/files"', run)
        self.assertIn('--tag "$RELEASE_TAG"', run)
        # A release re-verifies the candidate identity; recovery trusts the sealed manifest.
        self.assertIn('--version "$CANDIDATE_VERSION"', run)
        self.assertIn('--source-sha "$CANDIDATE_SHA"', run)
        self.assertEqual(verify['env']['OPERATION'], '${{ inputs.operation }}')
        self.assertEqual(verify['env']['CANDIDATE_VERSION'],
                         '${{ needs.candidate.outputs.version }}')
        self.assertEqual(verify['env']['CANDIDATE_SHA'], '${{ needs.candidate.outputs.sha }}')
        # The manifest must belong to this repository and to the run it was downloaded from.
        self.assertIn("manifest.get('repository') != repository", run)
        self.assertIn("str(manifest.get('run_id')) != run_id", run)
        for key in ('version', 'tag', 'sha', 'manifest-sha256'):
            self.assertIn(f'{key}=', run)
        self.assertIn('hashlib.sha256', run)

    def test_seal_job_records_the_publication_intent(self):
        names = [step.get('name') for step in self.seal_steps]
        resolve = self.seal_step('Resolve the package index')
        self.assertEqual(resolve['id'], 'index')
        self.assertEqual(resolve['env']['INDEX_VAR'], '${{ vars.VSAG_RELEASE_PYPI }}')
        self.assertIn('python3 scripts/release/publish_index.py resolve', resolve['run'])
        self.assertIn('--index-var "$INDEX_VAR"', resolve['run'])
        self.assertIn('--output "$GITHUB_OUTPUT"', resolve['run'])
        # The index is sealed with the bundle, so it is resolved without an existing intent.
        self.assertNotIn('--intent', resolve['run'])

        record = self.seal_step('Record the publication intent')
        self.assertNotIn('if', record)
        self.assertEqual(record['env']['TAG'], '${{ needs.candidate.outputs.tag }}')
        self.assertEqual(record['env']['INDEX'], '${{ steps.index.outputs.index }}')
        self.assertEqual(record['env']['RUN_ID'], '${{ github.run_id }}')
        for key in ("'tag'", "'index'", "'run_id'"):
            self.assertIn(key, record['run'])
        self.assertIn("'publish-intent'", record['run'])
        self.assertIn('publish-intent.json', record['run'])
        self.assertIn('indent=2, sort_keys=True', record['run'])

        upload = self.seal_step('Upload the publication intent')
        self.assertEqual(upload['id'], 'intent')
        self.assertEqual(upload['uses'], 'actions/upload-artifact@v6')
        self.assertNotIn('if', upload)
        self.assertEqual(upload['with'],
                         {'name': 'release-publish-intent-${{ needs.candidate.outputs.tag }}',
                          'path': '${{ runner.temp }}/publish-intent',
                          'retention-days': 30,
                          'overwrite': True,
                          'if-no-files-found': 'error'})
        self.assertEqual(self.seal['outputs']['intent-artifact-id'],
                         '${{ steps.intent.outputs.artifact-id }}')
        # A run counts as sealed only once its intent exists, so the upload precedes the deadline.
        self.assertLess(names.index('Upload the verification reports'),
                        names.index('Resolve the package index'))
        self.assertLess(names.index('Upload the verification reports'),
                        names.index('Record the publication intent'))
        self.assertLess(names.index('Upload the publication intent'),
                        names.index('Record the recovery deadline'))

    def test_publish_only_downloads_the_sealed_intent(self):
        names = [step.get('name') for step in self.steps]
        # Publication never records an intent of its own: the seal job already did.
        self.assertNotIn('Record the publication intent', names)
        self.assertNotIn('Upload the publication intent', names)
        self.assertFalse(any(str(step.get('uses', '')).startswith('actions/upload-artifact')
                             for step in self.steps))

        intent = self.step('Download the publication intent')
        self.assertNotIn('if', intent)
        self.assertEqual(intent['uses'], 'actions/download-artifact@v7')
        self.assertEqual(intent['with'],
                         {'artifact-ids': '${{ env.INTENT_ARTIFACT_ID }}',
                          'run-id': '${{ env.BUNDLE_RUN_ID }}',
                          'github-token': '${{ github.token }}',
                          'merge-multiple': True,
                          'path': '${{ env.PUBLISH_DIR }}/intent'})

    def test_resolve_always_pins_the_recorded_intent(self):
        resolve = self.step('Resolve the package index')
        self.assertEqual(resolve['id'], 'index')
        self.assertEqual(resolve['env']['INDEX_VAR'], '${{ vars.VSAG_RELEASE_PYPI }}')
        self.assertIn('publish_index.py resolve', resolve['run'])
        self.assertIn('--index-var "$INDEX_VAR"', resolve['run'])
        # The intent is mandatory, whichever path selected it, and it must match the bundle.
        self.assertNotIn('if [ -f', resolve['run'])
        self.assertIn('--intent "$PUBLISH_DIR/intent/publish-intent.json"', resolve['run'])
        self.assertIn('--expect-tag "$RELEASE_TAG"', resolve['run'])
        self.assertIn('--expect-run-id "$BUNDLE_RUN_ID"', resolve['run'])

    def test_tag_and_stage_use_the_manifest_identity(self):
        for name in ('Create the release tag at the pinned commit',
                     'Stage the draft GitHub Release'):
            with self.subTest(step=name):
                step = self.step(name)
                self.assertEqual(step['env']['GH_TOKEN'], '${{ github.token }}')
                self.assertEqual(step['env']['TAG'], '${{ steps.manifest.outputs.tag }}')
                self.assertEqual(step['env']['SHA'], '${{ steps.manifest.outputs.sha }}')
        stage = self.step('Stage the draft GitHub Release')
        self.assertIn('publish_github.py stage', stage['run'])
        self.assertIn('--files-dir "$PUBLISH_DIR/bundle/files"', stage['run'])

    def test_wheel_upload_uses_trusted_publishing_inside_the_workspace(self):
        upload = self.step('Upload the wheels to the package index')
        self.assertEqual(upload['uses'], 'pypa/gh-action-pypi-publish@release/v1')
        self.assertEqual(upload['if'], "${{ steps.plan.outputs.pending != '0' }}")
        # Trusted Publishing relies on the job's id-token, never on a repository secret.
        for key in ('password', 'user'):
            self.assertNotIn(key, upload['with'])
        self.assertEqual(upload['with']['repository-url'],
                         '${{ steps.index.outputs.repository-url }}')
        self.assertIn('--upload-dir "$PUBLISH_DIR/upload"',
                      self.step('Plan the wheel upload')['run'])
        # The publishing action is a Docker action, so packages-dir must be inside the workspace.
        packages = Path(upload['with']['packages-dir'].rstrip('/'))
        self.assertFalse(packages.is_absolute())
        self.assertEqual(packages.parts[0], 'publish')

    def test_release_stays_a_draft_until_the_product_index_has_the_wheels(self):
        run = self.step('Make the GitHub Release public')['run']
        # A release backed only by TestPyPI stays a draft on antgroup/vsag; only a production
        # release published to PyPI becomes public.
        self.assertIn("'pypi'", run)
        self.assertIn("'antgroup/vsag'", run)
        self.assertIn('--allow-public "$allow_public"', run)
        self.assertIn('publish_github.py publish', run)
        self.assertEqual(self.step('Make the GitHub Release public')['id'], 'release')

    def test_post_publish_verification_covers_every_manifest_wheel(self):
        job = self.jobs['publish-verify']
        # always() keeps the job alive: publish has an always-skipped ancestor (recover-locate, or
        # candidate/release-manifest), which would otherwise skip the implicit success() gate.
        self.assertTrue(job['if'].startswith('${{ always() && '))
        self.assertIn("needs.publish.result == 'success'", job['if'])
        self.assertIn("needs.publish.outputs.public == 'true'", job['if'])
        self.assertEqual(job['permissions'], {'contents': 'read'})
        self.assertIs(job['strategy']['fail-fast'], False)

        prefix = f'pyvsag-{VERSION}-py3-none-'
        platforms = {name[len(prefix):-len('.whl')]
                     for name, kind in expected_files(VERSION, TAG) if kind == 'wheel'}
        matrix = job['strategy']['matrix']['include']
        self.assertEqual({entry['wheel-tag'] for entry in matrix}, platforms)
        self.assertEqual(len(matrix), len(platforms))
        # Exactly one platform downloads every asset; the others only re-check the digest.
        self.assertEqual([entry['full'] for entry in matrix].count(True), 1)
        self.assertEqual(job['env']['RELEASE_TEST_NUMPY'],
                         self.jobs['release-wheel-test-macos']['env']['RELEASE_TEST_NUMPY'])

        checkout = next(step for step in job['steps']
                        if str(step.get('uses', '')).startswith('actions/checkout'))
        self.assertEqual(checkout['with'], {'ref': '${{ github.workflow_sha }}',
                                            'persist-credentials': False})

        verify = next(step for step in job['steps']
                      if step.get('name') == 'Verify the public release assets')
        self.assertIn('publish_github.py verify-public', verify['run'])
        self.assertIn('--manifest-sha256 "$MANIFEST_SHA256"', verify['run'])
        self.assertIn('args+=(--manifest-only)', verify['run'])
        self.assertEqual(verify['env']['MANIFEST_SHA256'],
                         '${{ needs.publish.outputs.manifest-sha256 }}')

        download = next(step for step in job['steps'] if step.get('id') == 'wheel')
        self.assertIn('publish_index.py download', download['run'])
        self.assertIn('--platform-tag "${{ matrix.wheel-tag }}"', download['run'])
        self.assertIn('--python "$RUNNER_TEMP/venv/bin/python"', download['run'])

        install = next(step for step in job['steps']
                       if step.get('name') == 'Install and smoke-test the pinned wheel')
        self.assertIn('"numpy==$RELEASE_TEST_NUMPY"', install['run'])
        self.assertIn('check_release_wheels.py --installed', install['run'])
        self.assertIn('smoke_pyvsag.py --version "$VERSION"', install['run'])
        self.assertEqual(install['env']['VERSION'], '${{ needs.publish.outputs.version }}')

    def test_report_job_always_reports_the_publication_state(self):
        job = self.jobs['publish-report']
        self.assertIn('always()', job['if'])
        self.assertIn("needs.publish.result != 'skipped'", job['if'])
        self.assertEqual(set(job['needs']),
                         {'candidate', 'recover-locate', 'release-manifest', 'publish',
                          'publish-verify'})
        self.assertEqual(job['permissions'], {'contents': 'read', 'actions': 'read'})

        download = next(step for step in job['steps']
                        if str(step.get('uses', '')).startswith('actions/download-artifact'))
        self.assertIs(download['continue-on-error'], True)
        self.assertEqual(download['with']['run-id'],
                         "${{ inputs.operation == 'recover' && "
                         "needs.recover-locate.outputs.run-id || github.run_id }}")

        run = next(step['run'] for step in job['steps'] if 'run' in step)
        self.assertIn('publish_github.py report', run)
        self.assertIn('publish_index.py report', run)
        self.assertIn('--summary "$GITHUB_STEP_SUMMARY"', run)

    def test_new_jobs_only_call_the_release_tooling(self):
        runs = {name: '\n'.join(step.get('run') or '' for step in self.jobs[name]['steps'])
                for name in NEW_JOBS}
        expected = {
            'recover-locate': ('scripts/release/publish_github.py',),
            'publish': ('scripts/release/make_release_manifest.py',
                        'scripts/release/publish_index.py',
                        'scripts/release/publish_github.py'),
            'publish-verify': ('scripts/release/publish_github.py',
                               'scripts/release/publish_index.py',
                               'scripts/release/check_release_wheels.py',
                               'scripts/release/smoke_pyvsag.py'),
            'publish-report': ('scripts/release/publish_github.py',
                               'scripts/release/publish_index.py'),
        }
        referenced = set()
        for name, body in runs.items():
            referenced.update(re.findall(r'scripts/release/[\w.]+\.py', body))
            for path in expected[name]:
                self.assertIn(path, body, name)
        self.assertEqual(referenced, set().union(*expected.values()))


class IndexGenerateDispatchTests(unittest.TestCase):
    """operation=index must name the released tag; a stale default would target the wrong tag."""

    @classmethod
    def setUpClass(cls):
        workflow = yaml.safe_load(WORKFLOW.read_text())
        cls.dispatch = workflow[True]['workflow_dispatch']['inputs']
        steps = workflow['jobs']['index-generate']['steps']
        cls.step = next(step for step in steps if step.get('id') == 'set-version')

    def test_version_input_has_no_default(self):
        version = self.dispatch['version']
        # A default would silently build the compatibility index for an old tag on operation=index.
        self.assertNotIn('default', version)
        self.assertIs(version['required'], False)
        self.assertEqual(version['type'], 'string')
        self.assertIn('operation=index', version['description'])

    def test_index_dispatch_reads_the_input_through_env(self):
        run = self.step['run']
        # The dispatch input reaches the script through env, never through expression interpolation.
        self.assertEqual(self.step['env'], {'EVENT_NAME': '${{ github.event_name }}',
                                            'INPUT_VERSION': '${{ inputs.version }}'})
        self.assertNotIn('${{', run)
        self.assertIn('"$INPUT_VERSION"', run)
        # The job checks out with fetch-depth 0, so the released tag must resolve to a commit.
        self.assertIn('git rev-parse -q --verify "refs/tags/${VERSION}^{commit}"', run)
        self.assertIn('::error::', run)

    def test_index_dispatch_validates_the_released_tag(self):
        run = self.step['run']
        expected = publish_github.TAG_RE.pattern.replace('\\d', '[0-9]')
        self.assertIn(f'=~ {expected}', run)
        match = re.search(r'=~ (\^\S+\$)', run)
        self.assertIsNotNone(match)
        self.assertEqual(match[1], expected)
        if not shutil.which('bash'):
            self.skipTest('bash is required to exercise the validation pattern')
        for tag in ('v1.2.3', 'v0.0.1', 'v10.20.30'):
            self.assertTrue(self.matches(match[1], tag), tag)
            self.assertIsNotNone(publish_github.TAG_RE.fullmatch(tag), tag)
        for tag in ('', 'v0.14', 'v1.2', 'v1.2.3.4', '1.2.3', 'v01.2.3', 'v1.02.3', 'v1.2.03',
                    'latest'):
            self.assertFalse(self.matches(match[1], tag), tag)
            self.assertIsNone(publish_github.TAG_RE.fullmatch(tag), tag)

    @staticmethod
    def matches(pattern, tag):
        return subprocess.run(['bash', '-c', '[[ "$1" =~ $2 ]]', '_', tag, pattern],
                              capture_output=True).returncode == 0


def _subcommand_options(parser, command):
    choices = next(action for action in parser._actions if action.dest == 'command').choices
    return {option for action in choices[command]._actions for option in action.option_strings}


class PublishScriptInvocationTests(unittest.TestCase):
    """Every flag the workflow passes to the publish scripts must be accepted by their parsers."""

    PARSERS = {
        'publish_github.py': publish_github.build_parser(),
        'publish_index.py': publish_index._build_parser(),
    }
    CALL = re.compile(r'scripts/release/(publish_\w+\.py) ([\w-]+)([^\n]*)')

    def test_workflow_flags_are_registered(self):
        jobs = yaml.safe_load(WORKFLOW.read_text())['jobs']
        calls = 0
        for job_name, job in jobs.items():
            for step in job.get('steps', []):
                run = step.get('run', '')
                if 'scripts/release/publish_' not in run:
                    continue
                joined = run.replace('\\\n', ' ')
                # Flags collected through args=(...) / args+=(...) arrays in the same step.
                array_flags = set()
                for body in re.findall(r'args\+?=\(([^)]*)\)', joined):
                    array_flags |= set(re.findall(r'(--[a-z][\w-]*)', body))
                for script, command, rest in self.CALL.findall(joined):
                    calls += 1
                    flags = set(re.findall(r'(--[a-z][\w-]*)', rest))
                    if '${args[@]}' in rest:
                        flags |= array_flags
                    known = _subcommand_options(self.PARSERS[script], command)
                    with self.subTest(job=job_name, script=script, command=command):
                        self.assertEqual(flags - known, set())
        self.assertGreaterEqual(calls, 10)


if __name__ == '__main__':
    unittest.main()
