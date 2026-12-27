"""Contracts for the standalone C archive: packaging checks, verifier and release jobs."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / 'scripts/release/check_c_archive.sh'
DIST_SCRIPT = ROOT / 'scripts/release/dist_c.sh'
RELEASE_WORKFLOW = ROOT / '.github/workflows/release.yml'
REAL_CLIENT = ROOT / 'tests/c_client/vsag_c_client.c'

STUB_HEADER = """\
#pragma once
#include <stdint.h>
{preamble}uint32_t vsag_stub_version(void);
void vsag_stub_reset(void);
{extra}
"""

STUB_EVAL_HEADER = """\
#pragma once
#include "vsag/vsag_c_api.h"
"""

STUB_LIBRARY = """\
#include <stdint.h>
#include <stdio.h>

static const char vsag_stub_marker[] = "{marker}";

uint32_t vsag_stub_version(void)
{{
    return (uint32_t)(sizeof(vsag_stub_marker) - 1U);
}}

void vsag_stub_reset(void)
{{
    /* Touch libc so the stub library carries a DT_NEEDED entry, like the real one. */
    (void)printf("%s", vsag_stub_marker);
}}

{extra}
"""

STUB_CLIENT = """\
#include <vsag/vsag_c_api.h>

int main(void)
{{
    return vsag_stub_version() > 0U ? 0 : 1;
}}
"""

VERSION_SCRIPT = '{ global: *; local: *; };\n'


def have_cc():
    return shutil.which(os.environ.get('CC', 'cc')) is not None


def can_link_library(name):
    """True when a plain C program can be linked against -l<name> on this machine."""
    if not have_cc():
        return False
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        (directory / 'probe.c').write_text('int main(void) { return 0; }\n')
        result = subprocess.run(
            [os.environ.get('CC', 'cc'), str(directory / 'probe.c'),
             '-Wl,--no-as-needed', f'-l{name}', '-o', str(directory / 'probe')],
            capture_output=True, check=False)
        return result.returncode == 0


def build_stub_archive(directory, *, tag='v9.9.9', marker=None, broken_header=None,
                       extra_export=False, extra_declaration=False, link_libstdcpp=False,
                       with_readme=True, nested_library=False, extra_link_args=()):
    """Builds a self-consistent fake archive and returns (archive, client source)."""
    directory = Path(directory)
    prefix = directory / 'vsag-c'
    (prefix / 'include/vsag').mkdir(parents=True)
    libdir = prefix / 'lib' if not nested_library else prefix / 'lib64'
    libdir.mkdir(parents=True)

    broken_include = '#include "does_not_exist.h"\n'
    preamble = broken_include if broken_header == 'vsag_c_api.h' else ''
    extra_header = 'void vsag_stub_missing(void);\n' if extra_declaration else ''
    (prefix / 'include/vsag/vsag_c_api.h').write_text(
        STUB_HEADER.format(preamble=preamble, extra=extra_header))
    eval_prefix = broken_include if broken_header == 'vsag_eval_c_api.h' else ''
    (prefix / 'include/vsag/vsag_eval_c_api.h').write_text(eval_prefix + STUB_EVAL_HEADER)
    if with_readme:
        (prefix / 'README.txt').write_text('stub archive\n')

    extra_library = 'void not_a_vsag_symbol(void) {}\n' if extra_export else ''
    if marker is None:
        marker = f'VSAG_RELEASE_VERSION={tag}'
    source = directory / 'stub.c'
    source.write_text(STUB_LIBRARY.format(marker=marker, extra=extra_library))
    script = directory / 'stub.map'
    script.write_text(VERSION_SCRIPT)
    command = [os.environ.get('CC', 'cc'), '-shared', '-fPIC', '-o',
               str(libdir / 'libvsag_c.so'), str(source), f'-Wl,--version-script={script}']
    if link_libstdcpp:
        command += ['-Wl,--no-as-needed', '-lstdc++']
    command += list(extra_link_args)
    subprocess.run(command, check=True, capture_output=True)

    client = directory / 'client.c'
    client.write_text(STUB_CLIENT)
    archive = directory / 'stub.tar.gz'
    subprocess.run(['tar', 'czf', str(archive), '-C', str(directory), 'vsag-c'], check=True)
    return archive, client


def run_checker(archive, client, tag='v9.9.9', max_glibc='999', report=None):
    environment = dict(os.environ)
    environment['VSAG_C_CLIENT_SOURCE'] = str(client)
    environment['VSAG_MAX_GLIBC'] = max_glibc
    report = report or Path(archive).parent / 'report'
    return subprocess.run(
        ['bash', str(CHECKER), str(archive), tag, str(report)],
        capture_output=True, text=True, env=environment, check=False)


def docker_run_command(text):
    """Joins the backslash continuations of the `docker run` command found in a script."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith('docker run'):
            parts = []
            while index < len(lines):
                current = lines[index].rstrip()
                continued = current.endswith('\\')
                parts.append(current[:-1] if continued else current)
                if not continued:
                    break
                index += 1
            return ' '.join(parts)
    return ''


@unittest.skipUnless(have_cc(), 'a C compiler is required to build stub archives')
class CheckCArchiveTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)

    def test_good_archive_passes_and_writes_elf_reports(self):
        archive, client = build_stub_archive(self.path)
        result = run_checker(archive, client)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('passed', result.stdout)
        report = self.path / 'report'
        for name in ('symbol-versions.txt', 'dynamic.txt', 'exported-symbols.txt',
                     'dependencies.txt', 'client-dependencies.txt'):
            self.assertTrue((report / name).is_file(), name)
        symbols = (report / 'exported-symbols.txt').read_text()
        self.assertIn('vsag_stub_version', symbols)

    def test_non_vsag_export_is_rejected(self):
        archive, client = build_stub_archive(self.path, extra_export=True)
        result = run_checker(archive, client)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('non-vsag symbol', result.stderr)
        self.assertIn('not_a_vsag_symbol', result.stderr)

    def test_header_function_missing_from_library_is_rejected(self):
        archive, client = build_stub_archive(self.path, extra_declaration=True)
        result = run_checker(archive, client)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing from libvsag_c.so', result.stderr)
        self.assertIn('vsag_stub_missing', result.stderr)

    def test_dynamic_libstdcxx_dependency_is_rejected(self):
        archive, client = build_stub_archive(self.path, link_libstdcpp=True)
        result = run_checker(archive, client)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('libstdc++', result.stderr)

    def test_absolute_rpath_is_rejected(self):
        archive, client = build_stub_archive(
            self.path, extra_link_args=['-Wl,-rpath,/opt/leak'])
        result = run_checker(archive, client)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('build-machine path leaked into ELF RUNPATH/RPATH', result.stderr)

    @unittest.skipUnless(can_link_library('z'),
                         'libz is required to add an unlisted DT_NEEDED entry')
    def test_unlisted_dynamic_dependency_is_rejected(self):
        archive, client = build_stub_archive(
            self.path, extra_link_args=['-Wl,--no-as-needed', '-lz'])
        result = run_checker(archive, client)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('not in the runtime allowlist', result.stderr)
        self.assertIn('libz.so', result.stderr)

    @unittest.skipUnless(can_link_library('gcc_s'),
                         'libgcc_s is required to add a forbidden DT_NEEDED entry')
    def test_forbidden_runtime_dependency_is_rejected(self):
        archive, client = build_stub_archive(
            self.path, extra_link_args=['-Wl,--no-as-needed', '-lgcc_s'])
        result = run_checker(archive, client)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('must not depend on libgcc_s', result.stderr)

    def test_library_without_the_embedded_marker_is_rejected(self):
        archive, client = build_stub_archive(self.path, marker='VSAG_RELEASE_VERSION=v8.8.8')
        result = run_checker(archive, client, tag='v9.9.9')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not embed the release version', result.stderr)

    def test_superset_version_markers_are_rejected(self):
        # A substring match would accept both of these for v9.9.9.
        for marker in ('VSAG_RELEASE_VERSION=v9.9.90', 'VSAG_RELEASE_VERSION=v9.9.9-dirty'):
            with self.subTest(marker=marker):
                directory = self.path / marker.replace('=', '-')
                directory.mkdir()
                archive, client = build_stub_archive(directory, marker=marker)
                result = run_checker(archive, client, tag='v9.9.9')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('does not embed the release version', result.stderr)

    def test_unprefixed_version_string_is_rejected(self):
        archive, client = build_stub_archive(self.path, marker='v9.9.9')
        result = run_checker(archive, client, tag='v9.9.9')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not embed the release version', result.stderr)

    def test_broken_shipped_header_fails_the_check(self):
        # Only one header is broken; the other still declares functions, so a preprocessor failure
        # swallowed by a process substitution would let the check pass.
        for header in ('vsag_c_api.h', 'vsag_eval_c_api.h'):
            with self.subTest(header=header):
                directory = self.path / header
                directory.mkdir()
                archive, client = build_stub_archive(directory, broken_header=header)
                result = run_checker(archive, client)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('::error::', result.stderr)
                self.assertIn(header, result.stderr)
                self.assertIn('does_not_exist.h', result.stderr)

    def test_wrong_layout_is_rejected(self):
        archive, client = build_stub_archive(self.path, with_readme=False)
        result = run_checker(archive, client)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing', result.stderr)

        nested = self.path / 'nested'
        nested.mkdir()
        archive, client = build_stub_archive(nested, nested_library=True)
        result = run_checker(archive, client)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing 'vsag-c/lib/libvsag_c.so'", result.stderr)

    def test_glibc_ceiling_override_is_enforced(self):
        archive, client = build_stub_archive(self.path)
        result = run_checker(archive, client, max_glibc='2.0')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('release baseline 2.0', result.stderr)

    def test_real_client_compiles_against_the_public_header(self):
        result = subprocess.run(
            [os.environ.get('CC', 'cc'), '-std=c11', '-Wall', '-Wextra', '-Werror', '-pedantic',
             '-I', str(ROOT / 'include'), '-fsyntax-only', str(REAL_CLIENT)],
            capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_real_client_passes_struct_name_lint(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / 'scripts/linters/check-struct-names.py'),
             '--root', str(ROOT), str(REAL_CLIENT)],
            capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class CArchiveBuildScriptTests(unittest.TestCase):
    def test_archive_build_pins_the_generic_openblas_target(self):
        # Unlike the x86 wheel, a plain docker run forwards no build environment, so OpenBLAS
        # would compile kernels for the build CPU and SIGILL on older x86_64 hosts.
        run_command = docker_run_command(DIST_SCRIPT.read_text())
        self.assertTrue(run_command, 'dist_c.sh must build inside docker')
        self.assertIn('-e VSAG_OPENBLAS_TARGET=GENERIC', run_command)


class ReleaseCArchiveWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = RELEASE_WORKFLOW.read_text()
        cls.workflow = yaml.safe_load(cls.text)
        cls.jobs = cls.workflow['jobs']

    def test_jobs_exist_between_publish_and_toolchain_client(self):
        order = list(self.jobs)
        self.assertLess(order.index('publish'), order.index('c-archive'))
        self.assertLess(order.index('c-archive'), order.index('c-archive-verify'))
        self.assertLess(order.index('c-archive-verify'), order.index('toolchain-installed-client'))

    def test_c_archive_job_builds_the_pinned_source(self):
        job = self.jobs['c-archive']
        self.assertEqual(job['needs'], ['candidate'])
        self.assertEqual(job['runs-on'], 'ubuntu-24.04')
        self.assertEqual(job['permissions'], {'contents': 'read'})
        self.assertEqual(job['timeout-minutes'], 120)
        self.assertEqual(job['if'],
                         "${{ github.event_name == 'workflow_dispatch' && "
                         "inputs.operation == 'release' }}")

        checkout = next(step for step in job['steps'] if 'checkout' in step.get('uses', ''))
        self.assertEqual(checkout['with']['ref'], '${{ needs.candidate.outputs.sha }}')
        self.assertEqual(checkout['with']['fetch-depth'], 0)
        self.assertFalse(checkout['with']['persist-credentials'])

        tag_step = next(step for step in job['steps']
                        if 'tag_source.sh' in step.get('run', ''))
        self.assertEqual(tag_step['env']['TAG_NAME'], '${{ needs.candidate.outputs.tag }}')
        self.assertEqual(tag_step['env']['PINNED_SHA'], '${{ needs.candidate.outputs.sha }}')

        self.assertTrue(any('scripts/release/dist_c.sh' in step.get('run', '')
                            for step in job['steps']))

        upload = next(step for step in job['steps'] if 'upload-artifact' in step.get('uses', ''))
        self.assertEqual(upload['with']['name'], 'release-c-archive')
        self.assertEqual(upload['with']['if-no-files-found'], 'error')
        self.assertIn('sha256sum', self.text)

    def test_verifier_runs_in_a_glibc_228_container(self):
        job = self.jobs['c-archive-verify']
        self.assertEqual(job['needs'], ['candidate', 'c-archive'])
        self.assertEqual(job['container'], 'almalinux:8')
        self.assertEqual(job['runs-on'], 'ubuntu-24.04')
        self.assertEqual(job['permissions'], {'contents': 'read'})

        install = job['steps'][0]
        self.assertIn('dnf', install['run'])
        for package in ('gcc', 'binutils', 'libgomp', 'git'):
            self.assertIn(package, install['run'])

        checkout = next(step for step in job['steps'] if 'checkout' in step.get('uses', ''))
        self.assertEqual(checkout['with']['ref'], '${{ needs.candidate.outputs.sha }}')

        download = next(step for step in job['steps']
                        if 'download-artifact' in step.get('uses', ''))
        self.assertEqual(download['with']['name'], 'release-c-archive')

        verify = next(step for step in job['steps']
                      if 'check_c_archive.sh' in step.get('run', ''))
        self.assertEqual(verify['env']['VSAG_MAX_GLIBC'], '2.28')
        self.assertIn('dist/vsag-c-$TAG_NAME-linux-x86_64.tar.gz', verify['run'])

        report = next(step for step in job['steps']
                      if step.get('with', {}).get('name') == 'release-c-archive-report')
        self.assertEqual(report['if'], 'always()')

    def test_publish_ships_the_sealed_c_archive_without_rebuilding_it(self):
        # The C archive is one of the six files sealed into the bundle: its verifier gates the seal
        # and the seal gates publication, so publish only hands out the verified files.
        self.assertIn('c-archive-verify', self.jobs['release-manifest']['needs'])
        self.assertIn('release-manifest', self.jobs['publish']['needs'])
        runs = [step.get('run', '') for step in self.jobs['publish']['steps']]
        self.assertFalse(any('vsag-c-' in run for run in runs))
        self.assertFalse(any('dist_c.sh' in run or 'package_c_archive.sh' in run
                             for run in runs))


if __name__ == '__main__':
    unittest.main()
