"""operation=dev: development wheels from main, published only after the release approval.

A development run reuses the release wheel jobs with a computed X.Y.Z.devN version. It creates no
tag, no GitHub Release and no archives: once the `release` environment approves dev-publish, only
the three wheels reach the package index the candidate pinned. The weekly schedule runs the same
path, but publishes through the `dev-release` environment, which no other job may use.
"""
import re
import unittest
from pathlib import Path

import yaml

from tests.scripts.test_workflow_entries import condition, job

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / '.github/workflows/release.yml'
WORKFLOWS = ROOT / '.github/workflows'
WHEEL_JOBS = ('release-wheels-linux', 'release-wheel-macos', 'release-wheels-check',
              'release-wheels-test-linux', 'release-wheel-test-macos')
# Only the jobs that tag the candidate also pin the development version; the check job builds
# nothing and runs its verifier from the workflow commit.
PINNED_JOBS = {'release-wheels-linux': 'uses: ./.github/actions/python-wheel-build',
               'release-wheel-macos': 'uses: ./.github/actions/python-wheel-build-macos',
               'release-wheels-test-linux': 'uses: ./.github/actions/python-wheel-test',
               'release-wheel-test-macos': 'scripts/ci/macos_wheel_ci.py'}
PIN = 'Pin the development version'
TAG_STEP = 'Tag the pinned release commit'
DEV = {'github.event_name': 'workflow_dispatch', 'inputs.operation': 'dev'}
SCHEDULE = {'github.event_name': 'schedule', 'github.repository': 'antgroup/vsag'}
# The candidate decides whether a run publishes at all; every downstream job reads that decision
# instead of re-deriving it from the event, so a skipped scheduled run builds nothing.
PUBLISHED = {'needs.candidate.outputs.publish': 'true'}
DEV_RUN = {'needs.candidate.outputs.operation': 'dev', 'needs.candidate.outputs.publish': 'true'}
WHEEL_GATE = "${{ needs.candidate.outputs.publish == 'true' }}"
DEV_GATE = ("${{ needs.candidate.outputs.operation == 'dev' && "
            "needs.candidate.outputs.publish == 'true' }}")


def job_if(body):
    return re.search(r'(?m)^    if: (.+)$', body)[1].strip()


class DevReleaseWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = yaml.safe_load(WORKFLOW.read_text())
        cls.jobs = cls.workflow['jobs']
        cls.dispatch = cls.workflow[True]['workflow_dispatch']['inputs']

    def step(self, job_name, name):
        return next(item for item in self.jobs[job_name]['steps'] if item.get('name') == name)

    def test_operation_offers_dev(self):
        operation = self.dispatch['operation']
        self.assertEqual(operation['options'][0], 'release')
        self.assertIn('dev', operation['options'])
        self.assertIn('operation=dev', self.dispatch['source_sha']['description'])
        self.assertIn('operation=dev', self.dispatch['release_version']['description'])

    def test_candidate_runs_for_dev_and_pins_the_index(self):
        self.assertTrue(condition('release.yml', 'candidate', DEV))
        self.assertTrue(condition('release.yml', 'candidate',
                                  dict(DEV, **{'inputs.operation': 'release'})))
        self.assertFalse(condition('release.yml', 'candidate',
                                   dict(DEV, **{'inputs.operation': 'index'})))
        self.assertFalse(condition('release.yml', 'candidate', {'github.event_name': 'push'}))
        self.assertEqual(self.jobs['candidate']['outputs']['index'],
                         '${{ steps.candidate.outputs.index }}')

        validate = self.step('candidate', 'Validate release candidate')
        self.assertEqual(validate['id'], 'candidate')
        self.assertEqual(validate['env']['INDEX_VAR'], '${{ vars.VSAG_RELEASE_PYPI }}')
        self.assertIn('scripts/release/publish_index.py resolve --index-var "$INDEX_VAR"',
                      validate['run'])
        self.assertIn('--dev --index "$index"', validate['run'])
        self.assertIn('scripts/release/release_candidate.py', validate['run'])
        # A release still validates the explicit version and SHA instead of computing one.
        self.assertIn('--version "$RELEASE_VERSION"', validate['run'])
        self.assertIn('--sha "$SOURCE_SHA"', validate['run'])

    def test_schedule_runs_weekly_and_only_in_this_repository(self):
        self.assertEqual([entry['cron'] for entry in self.workflow[True]['schedule']],
                         ['0 2 * * 1'])
        self.assertIn("  schedule:\n    - cron: '0 2 * * 1'\n", WORKFLOW.read_text())
        self.assertTrue(condition('release.yml', 'candidate', SCHEDULE))
        # A fork cannot publish the upstream project, so its schedule is ignored.
        self.assertFalse(condition('release.yml', 'candidate',
                                   dict(SCHEDULE, **{'github.repository': 'someone/vsag'})))
        # Scheduled runs have no dispatch inputs; the operation comes from the event alone.
        self.assertTrue(condition('release.yml', 'candidate',
                                  dict(SCHEDULE, **{'inputs.operation': 'index'})))

    def test_candidate_authorizes_scheduled_runs_without_a_role(self):
        candidate = self.jobs['candidate']
        self.assertEqual(candidate['outputs'],
                         {key: f'${{{{ steps.candidate.outputs.{key} }}}}' for key in
                          ('version', 'tag', 'sha', 'index', 'operation', 'publish')})
        # There is no initiator to authorize on a schedule, so the role lookup is skipped.
        self.assertEqual(self.step('candidate', 'Check initiator role')['if'],
                         "${{ github.event_name != 'schedule' }}")

        validate = self.step('candidate', 'Validate release candidate')
        self.assertEqual(validate['env']['OPERATION'],
                         "${{ github.event_name == 'schedule' && 'dev' || inputs.operation }}")
        self.assertEqual(validate['env']['EVENT_NAME'], '${{ github.event_name }}')
        run = validate['run']
        self.assertIn('--scheduled', run)
        self.assertIn("[ \"$EVENT_NAME\" != 'schedule' ]", run)
        self.assertLess(run.index("[ \"$EVENT_NAME\" != 'schedule' ]"),
                        run.index('--role "$ACTOR_ROLE"'))
        # The scheduled run still pins the index before asking for a dev version.
        self.assertLess(run.index('--dev --index "$index"'), run.index('--scheduled'))
        self.assertIn('echo "operation=$OPERATION" >> "$GITHUB_OUTPUT"', run)
        self.assertLess(run.index('echo "operation=$OPERATION"'),
                        run.index('release_candidate.py'))

    def test_wheel_jobs_run_for_dev_and_pin_the_computed_version(self):
        for name in WHEEL_JOBS:
            with self.subTest(job=name):
                body = job('release.yml', name)
                # The scheduled path is decided once, by the candidate, not by every wheel job.
                self.assertEqual(job_if(body), WHEEL_GATE)
                self.assertTrue(condition('release.yml', name, PUBLISHED))
                self.assertFalse(condition('release.yml', name,
                                           {'needs.candidate.outputs.publish': 'false'}))
                self.assertFalse(condition('release.yml', name, {}))
                self.assertNotIn('inputs.operation', body)
        self.assertNotIn(PIN, job('release.yml', 'release-wheels-check'))
        for name, marker in PINNED_JOBS.items():
            with self.subTest(job=name):
                body = job('release.yml', name)
                tag = self.step(name, TAG_STEP)
                self.assertEqual(tag['if'], "${{ needs.candidate.outputs.operation == 'release' }}")
                pin = self.step(name, PIN)
                self.assertEqual(pin['if'], "${{ needs.candidate.outputs.operation == 'dev' }}")
                self.assertEqual(pin['env']['DEV_VERSION'],
                                 '${{ needs.candidate.outputs.version }}')
                self.assertIn('^[0-9]+\\.[0-9]+\\.[0-9]+\\.dev[0-9]+$', pin['run'])
                self.assertIn('echo "SETUPTOOLS_SCM_PRETEND_VERSION=$DEV_VERSION" '
                              '>> "$GITHUB_ENV"', pin['run'])
                self.assertLess(body.index(TAG_STEP), body.index(PIN))
                self.assertLess(body.index(PIN), body.index(marker))

    def test_wheel_check_verifies_dev_wheels_and_uploads_the_manifest(self):
        verify = self.step('release-wheels-check', 'Check the three release wheels')
        self.assertIn('--source-sha "$SOURCE_SHA"', verify['run'])
        self.assertIn('--manifest dev-wheels-manifest.json', verify['run'])
        self.assertIn('--report release-wheels-report.json', verify['run'])
        self.assertIn('--tag "$TAG_NAME"', verify['run'])
        self.assertIn("[ \"$OPERATION\" = 'dev' ]", verify['run'])
        self.assertEqual(verify['env']['OPERATION'], '${{ needs.candidate.outputs.operation }}')
        self.assertEqual(verify['env']['SOURCE_SHA'], '${{ needs.candidate.outputs.sha }}')
        # Expression interpolation in the shell body would make the branch selection implicit.
        self.assertNotIn('${{', verify['run'])

        upload = self.step('release-wheels-check', 'Upload the development wheel manifest')
        self.assertEqual(upload['if'], "${{ needs.candidate.outputs.operation == 'dev' }}")
        self.assertEqual(upload['uses'], 'actions/upload-artifact@v6')
        self.assertEqual(upload['with']['name'], 'dev-wheels-manifest')
        self.assertEqual(upload['with']['path'], 'dev-wheels-manifest.json')
        self.assertEqual(upload['with']['if-no-files-found'], 'error')

    def test_dev_publish_is_approval_gated_and_uses_the_candidate_index(self):
        publish = self.jobs['dev-publish']
        self.assertEqual(publish['environment']['name'],
                         "${{ github.event_name == 'schedule' && 'dev-release' || 'release' }}")
        self.assertIn("needs.candidate.outputs.index == 'pypi'", publish['environment']['url'])
        self.assertIn('test.pypi.org', publish['environment']['url'])
        self.assertIn('needs.candidate.outputs.version', publish['environment']['url'])
        self.assertEqual(publish['permissions'], {'contents': 'read', 'id-token': 'write'})
        self.assertEqual(publish['runs-on'], 'ubuntu-24.04')
        self.assertEqual(publish['env']['PUBLISH_DIR'], '${{ github.workspace }}/publish')
        self.assertEqual(set(publish['needs']),
                         {'candidate', 'release-wheels-check', 'release-wheels-test-linux',
                          'release-wheel-test-macos'})
        self.assertEqual(publish['concurrency'],
                         {'group': 'release-publish-${{ github.repository }}-dev',
                          'cancel-in-progress': False})
        self.assertEqual(set(publish['outputs']), {'version', 'sha', 'index'})
        self.assertTrue(condition('release.yml', 'dev-publish', DEV_RUN))
        self.assertFalse(condition('release.yml', 'dev-publish',
                                   dict(DEV_RUN, **{'needs.candidate.outputs.operation': 'release'})))
        self.assertFalse(condition('release.yml', 'dev-publish',
                                   dict(DEV_RUN, **{'needs.candidate.outputs.publish': 'false'})))
        self.assertFalse(condition('release.yml', 'dev-publish', {'github.event_name': 'push'}))
        self.assertNotIn('always()', publish['if'])

        resolve = self.step('dev-publish', 'Resolve the package index')
        self.assertEqual(resolve['id'], 'index')
        self.assertEqual(resolve['env']['CANDIDATE_INDEX'],
                         '${{ needs.candidate.outputs.index }}')
        self.assertIn('publish_index.py resolve --index-var "$CANDIDATE_INDEX"', resolve['run'])
        self.assertIn('--output "$GITHUB_OUTPUT"', resolve['run'])
        self.assertIn('[ "$index" != "$CANDIDATE_INDEX" ]', resolve['run'])

        plan = self.step('dev-publish', 'Plan the wheel upload')
        self.assertEqual(plan['id'], 'plan')
        self.assertIn('--manifest "$PUBLISH_DIR/dev-wheels-manifest.json"', plan['run'])
        self.assertIn('--files-dir "$PUBLISH_DIR/files"', plan['run'])
        self.assertIn('--upload-dir "$PUBLISH_DIR/upload"', plan['run'])
        self.assertIn('must stay inside the workspace', plan['run'])

        upload = self.step('dev-publish', 'Upload the wheels to the package index')
        self.assertEqual(upload['uses'], 'pypa/gh-action-pypi-publish@release/v1')
        self.assertEqual(upload['if'], "${{ steps.plan.outputs.pending != '0' }}")
        self.assertEqual(upload['with'],
                         {'packages-dir': 'publish/upload/',
                          'repository-url': '${{ steps.index.outputs.repository-url }}',
                          'skip-existing': True,
                          'verbose': True})

        verify = self.step('dev-publish', 'Verify the wheels on the package index')
        self.assertIn('publish_index.py verify', verify['run'])
        self.assertIn('--manifest "$PUBLISH_DIR/dev-wheels-manifest.json"', verify['run'])

        summary = self.step('dev-publish', 'Summarize the development publication')
        self.assertEqual(summary['env']['INDEX_URL'], '${{ steps.index.outputs.simple-url }}')
        self.assertEqual(summary['env']['VERSION'], '${{ needs.candidate.outputs.version }}')
        self.assertIn('pip install pyvsag==$VERSION', summary['run'])
        self.assertIn('--index-url $INDEX_URL', summary['run'])
        self.assertEqual(summary['env']['INDEX'], '${{ steps.index.outputs.index }}')
        self.assertIn('$GITHUB_STEP_SUMMARY', summary['run'])

    def test_publish_refuses_anything_but_development_wheels(self):
        names = [item.get('name') for item in self.jobs['dev-publish']['steps']]
        refuse = self.step('dev-publish', 'Refuse anything but development wheels')
        # No condition: the guard must run even when the plan has nothing to upload.
        self.assertNotIn('if', refuse)
        self.assertEqual(refuse['env'], {'VERSION': '${{ needs.candidate.outputs.version }}'})
        self.assertIn('set -euo pipefail', refuse['run'])
        self.assertIn('shopt -s nullglob', refuse['run'])
        self.assertIn('^[0-9]+\\.[0-9]+\\.0\\.dev[1-9][0-9]*$', refuse['run'])
        self.assertIn('"pyvsag-$VERSION-"*.whl', refuse['run'])
        self.assertLess(names.index('Plan the wheel upload'), names.index(refuse['name']))
        self.assertLess(names.index(refuse['name']),
                        names.index('Upload the wheels to the package index'))

    def test_only_the_dev_publish_job_may_use_the_dev_release_environment(self):
        self.assertEqual(self.jobs['dev-publish']['environment']['name'],
                         "${{ github.event_name == 'schedule' && 'dev-release' || 'release' }}")
        # `dev-release` has no required reviewers, so no other job (in any workflow) may enter it.
        for path in sorted(WORKFLOWS.glob('*.y*ml')):
            for block in re.split(r'(?m)^  (?=[\w-]+:\n)', path.read_text()):
                name = block.split(':', 1)[0]
                references = [line for line in block.splitlines()
                              if 'dev-release' in line and not line.lstrip().startswith('#')]
                with self.subTest(file=path.name, job=name):
                    self.assertEqual(bool(references),
                                     path.name == 'release.yml' and name == 'dev-publish')

    def test_dev_jobs_never_read_dispatch_inputs(self):
        for name in ('dev-publish', 'dev-publish-verify'):
            with self.subTest(job=name):
                body = job('release.yml', name)
                self.assertEqual(job_if(body), DEV_GATE)
                self.assertNotIn('inputs.operation', body)

    def test_dev_publish_verify_covers_every_platform(self):
        verify = self.jobs['dev-publish-verify']
        self.assertEqual(set(verify['needs']), {'candidate', 'dev-publish'})
        self.assertEqual(verify['permissions'], {'contents': 'read'})
        self.assertIs(verify['strategy']['fail-fast'], False)
        self.assertEqual(verify['env']['RELEASE_TEST_NUMPY'], '2.*')
        self.assertTrue(condition('release.yml', 'dev-publish-verify', DEV_RUN))
        self.assertFalse(condition('release.yml', 'dev-publish-verify',
                                   dict(DEV_RUN, **{'needs.candidate.outputs.operation': 'release'})))
        self.assertFalse(condition('release.yml', 'dev-publish-verify',
                                   dict(DEV_RUN, **{'needs.candidate.outputs.publish': 'false'})))
        matrix = verify['strategy']['matrix']['include']
        self.assertEqual({entry['platform']: entry['wheel-tag'] for entry in matrix},
                         {'linux-x86_64': 'manylinux_2_28_x86_64',
                          'linux-aarch64': 'manylinux_2_28_aarch64',
                          'macos-arm64': 'macosx_15_0_arm64'})

        checkout = self.step('dev-publish-verify', 'Checkout workflow revision')
        self.assertEqual(checkout['with'], {'ref': '${{ github.workflow_sha }}',
                                            'persist-credentials': False})
        download = self.step('dev-publish-verify',
                             'Download the published wheel from the package index')
        self.assertIn('publish_index.py download', download['run'])
        self.assertIn('needs.dev-publish.outputs.index', download['run'])
        self.assertIn('--platform-tag "${{ matrix.wheel-tag }}"', download['run'])
        self.assertIn('--python "$RUNNER_TEMP/venv/bin/python"', download['run'])
        install = self.step('dev-publish-verify', 'Install and smoke-test the published wheel')
        self.assertIn('"numpy==$RELEASE_TEST_NUMPY"', install['run'])
        self.assertIn('check_release_wheels.py --installed', install['run'])
        self.assertIn('smoke_pyvsag.py --version "$VERSION"', install['run'])
        self.assertEqual(install['env']['VERSION'], '${{ needs.dev-publish.outputs.version }}')

    def test_release_only_jobs_never_run_for_dev(self):
        # Even when every need reports success, these jobs stay gated on the release operation.
        cases = {
            'publish': {'needs.release-manifest.result': 'skipped',
                        'needs.recover-locate.result': 'skipped'},
            'release-manifest': {},
            'publish-verify': {'needs.publish.result': 'skipped'},
            'publish-report': {'needs.publish.result': 'skipped'},
            'c-archive': {},
            'release-compatibility': {},
        }
        for name, needs in cases.items():
            with self.subTest(job=name):
                self.assertNotIn("'dev'", job('release.yml', name))
                values = dict(DEV, **needs)
                self.assertFalse(condition('release.yml', name, values))

    def test_push_and_index_paths_are_untouched(self):
        text = WORKFLOW.read_text()
        self.assertIn('  push:\n    tags:\n      - v*.*.*\n', text)
        self.assertTrue(condition('release.yml', 'index-generate',
                                  {'github.event_name': 'push'}))
        self.assertTrue(condition('release.yml', 'index-generate',
                                  {'github.event_name': 'workflow_dispatch',
                                   'inputs.operation': 'index'}))
        self.assertFalse(condition('release.yml', 'index-generate',
                                   {'github.event_name': 'workflow_dispatch',
                                    'inputs.operation': 'dev'}))


if __name__ == '__main__':
    unittest.main()
