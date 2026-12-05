#!/usr/bin/env python3
"""Verify the three pyvsag release wheels built for a pinned release version.

The release workflow builds exactly three wheels from the pinned release commit: Linux x86_64,
Linux aarch64 and macOS arm64. This script rejects any other file set, checks that every wheel
declares the release version in its metadata and that the bundled native library embeds the
delimited release marker, records SHA-256 and size, and prints a markdown summary. The --installed
mode asserts that an interpreter that installed one of the wheels reports the release version.

Passing --source-sha switches to development mode: the version must be X.Y.Z.devN, --tag is
rejected, and each bundled native library must embed the git-describe marker of that source commit
instead of the stable release tag. --manifest writes a JSON manifest that publish_index.py
consumes, in directory mode only.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

PY3_TAG = 'py3-none'
# Platform tag of the wheel filename, per architecture, as produced by auditwheel and by the
# macOS PlatformWheel hook in python/setup.py (MACOSX_DEPLOYMENT_TARGET=15.0).
PLATFORM_TAGS = {
    'x86_64': 'manylinux_2_28_x86_64',
    'aarch64': 'manylinux_2_28_aarch64',
    'arm64': 'macosx_15_0_arm64',
}
NATIVE_LIBRARIES = {
    'x86_64': 'pyvsag/libvsag_c.so',
    'aarch64': 'pyvsag/libvsag_c.so',
    'arm64': 'pyvsag/libvsag_c.dylib',
}
VERSION_RE = re.compile(r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$')
DEV_VERSION_RE = re.compile(
    r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.dev(0|[1-9][0-9]*)$')
SOURCE_SHA_RE = re.compile(r'^[0-9a-f]{40}$')
VERSION_FILE_RE = re.compile(r"""(?m)^__version__\s*=\s*['"]([^'"]+)['"]\s*$""")
# Delimited marker embedded by src/vsag.cpp into the native library. The prefix gives the match a
# left boundary, the NUL terminator a right one, so vX.Y.Z0 or vX.Y.Z-dirty cannot satisfy vX.Y.Z.
VERSION_MARKER_PREFIX = b'VSAG_RELEASE_VERSION='
# Delimited development marker, the verbatim `git describe --tags --always --dirty --match 'v*'`
# output, e.g. v1.1.0-240-gd87d101ea0. The base tag may differ from the one behind the Python
# version, so only the commit hash is checked; -dirty cannot match because '-' is not a hash
# character and the NUL byte must follow the hash immediately.
DEV_MARKER_RE = re.compile(
    rb'VSAG_RELEASE_VERSION=(v[0-9A-Za-z.\-]*?-[0-9]+-g([0-9a-f]{7,40}))\0')

# Runs inside the inspected interpreter: never trust the caller's environment for the version.
INSTALLED_PROGRAM = """
import importlib.metadata
import pathlib
import sys

expected = sys.argv[1]
recorded = importlib.metadata.version('pyvsag')
import pyvsag

module_version = pyvsag.__version__
location = pathlib.Path(pyvsag.__file__).resolve()
if recorded != expected:
    sys.exit(f'importlib.metadata reports pyvsag {recorded}, expected {expected}')
if module_version != expected:
    sys.exit(f'pyvsag.__version__ is {module_version}, expected {expected}')
parts = location.parts
if 'python' in parts[:-1] and parts[parts.index('python') + 1] == 'pyvsag':
    sys.exit(f'pyvsag resolved to the source tree at {location}')
print(f'installed pyvsag {recorded} from {location}')
"""


class CheckError(Exception):
    """A verification failure; reported as a GitHub error annotation and exit code 1."""


class UsageError(Exception):
    """Invalid command line; reported on stderr with exit code 2."""


def expect_version(version, dev=False):
    """Validate a stable X.Y.Z release version, or an X.Y.Z.devN one in development mode."""
    pattern = DEV_VERSION_RE if dev else VERSION_RE
    if not isinstance(version, str) or not pattern.fullmatch(version):
        expected = 'development X.Y.Z.devN' if dev else 'stable X.Y.Z'
        raise CheckError(f'Release version must be a {expected}, got {version!r}')
    return version


def expect_source_sha(source_sha):
    """Validate the full commit hash of a development build."""
    if not isinstance(source_sha, str) or not SOURCE_SHA_RE.fullmatch(source_sha):
        raise CheckError(f'Source SHA must be 40 lowercase hex characters, got {source_sha!r}')
    return source_sha


def expect_tag(version, tag):
    expected = 'v' + version
    if tag is not None and tag != expected:
        raise CheckError(f'Release tag must be {expected}, got {tag!r}')
    return expected


def expected_wheels(version):
    """Filenames of the three release wheels, in a fixed order."""
    return [f'pyvsag-{version}-{PY3_TAG}-{PLATFORM_TAGS[arch]}.whl' for arch in PLATFORM_TAGS]


def platform_tag_for(filename, version):
    """Platform tag encoded in a release wheel filename; rejects unexpected names."""
    match = re.fullmatch(rf'pyvsag-{re.escape(version)}-{PY3_TAG}-(.+)\.whl', filename)
    if not match:
        raise CheckError(f'{filename} is not a pyvsag {version} {PY3_TAG} wheel')
    platform = match.group(1)
    if platform not in PLATFORM_TAGS.values():
        raise CheckError(f'{filename} has platform tag {platform!r}; expected one of '
                         f'{", ".join(PLATFORM_TAGS.values())}')
    return platform


def _metadata_fields(data):
    fields = {}
    for line in data.decode('utf-8', 'replace').splitlines():
        if not line.strip():
            break
        key, separator, value = line.partition(':')
        if separator:
            fields.setdefault(key.strip().lower(), value.strip())
    return fields


def _members(names, filename, suffix):
    found = [name for name in names if name.endswith(suffix) and name.count('/') == 1]
    if len(found) != 1:
        raise CheckError(f'{filename} must contain exactly one {suffix} member, found {found}')
    return found[0]


def check_dev_marker(path, library, data, source_sha):
    """Return the git-describe marker embedded in a development wheel's native library."""
    match = DEV_MARKER_RE.search(data)
    if not match:
        raise CheckError(f'{path.name} {library} does not embed a delimited git-describe marker '
                         '(VSAG_RELEASE_VERSION=v<tag>-<count>-g<sha> followed by a NUL byte)')
    describe, commit = match.group(1).decode(), match.group(2).decode()
    if not source_sha.startswith(commit):
        raise CheckError(f'{path.name} {library} embeds the marker {describe!r}, whose commit '
                         f'{commit} is not a prefix of the source SHA {source_sha}')
    return describe


def check_wheel(path, version, source_sha=None):
    """Validate one release wheel and return its report entry."""
    path = Path(path)
    dev = source_sha is not None
    version = expect_version(version, dev)
    if dev:
        source_sha = expect_source_sha(source_sha)
    platform = platform_tag_for(path.name, version)
    architecture = next(arch for arch, tag in PLATFORM_TAGS.items() if tag == platform)
    data = path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        metadata = _metadata_fields(archive.read(_members(names, path.name, '.dist-info/METADATA')))
        if metadata.get('name') != 'pyvsag':
            raise CheckError(f"{path.name} METADATA Name is {metadata.get('name')!r}, expected "
                             "'pyvsag'")
        if metadata.get('version') != version:
            raise CheckError(f"{path.name} METADATA Version is {metadata.get('version')!r}, "
                             f'expected {version}')
        wheel_headers = archive.read(_members(names, path.name, '.dist-info/WHEEL'))
        tags = [line.partition(':')[2].strip()
                for line in wheel_headers.decode('utf-8', 'replace').splitlines()
                if line.partition(':')[0].strip().lower() == 'tag']
        if f'{PY3_TAG}-{platform}' not in tags:
            raise CheckError(f'{path.name} WHEEL Tag is {tags}, expected {PY3_TAG}-{platform}')
        version_member = 'pyvsag/_version.py'
        # pyvsag/__init__.py imports ._version unconditionally, so a wheel without it cannot be
        # imported at all; absence is a failure, not a reason to skip the value check.
        if version_member not in names:
            raise CheckError(f'{path.name} is missing {version_member}, which pyvsag imports '
                             'unconditionally')
        match = VERSION_FILE_RE.search(archive.read(version_member).decode('utf-8', 'replace'))
        declared = match.group(1) if match else None
        if declared != version:
            raise CheckError(f'{path.name} {version_member} declares {declared!r}, expected '
                             f'{version}')
        library = NATIVE_LIBRARIES[architecture]
        if library not in names:
            raise CheckError(f'{path.name} does not bundle {library}')
        bundled = archive.read(library)
        marker = None
        if dev:
            marker = check_dev_marker(path, library, bundled, source_sha)
        else:
            tag = expect_tag(version, None)
            expected_marker = VERSION_MARKER_PREFIX + tag.encode() + b'\0'
            if expected_marker not in bundled:
                raise CheckError(f'{path.name} {library} does not embed the delimited release '
                                 f'marker {expected_marker[:-1].decode()!r} followed by a NUL byte')
    entry = dict(filename=path.name, platform=platform, architecture=architecture,
                 sha256=hashlib.sha256(data).hexdigest(), size=len(data))
    if dev:
        entry['marker'] = marker
    return entry


def check_directory(directory, version, tag=None, source_sha=None):
    """Validate the exact three-wheel set inside a directory and return the report."""
    dev = source_sha is not None
    version = expect_version(version, dev)
    if dev:
        source_sha = expect_source_sha(source_sha)
        if tag is not None:
            raise UsageError('--tag cannot be combined with --source-sha')
        expected_tag = None
    else:
        expected_tag = expect_tag(version, tag)
    directory = Path(directory)
    if not directory.is_dir():
        raise CheckError(f'{directory} is not a directory')
    expected = expected_wheels(version)
    actual = sorted(entry.name for entry in directory.iterdir())
    if actual != sorted(expected):
        raise CheckError(f'{directory} must contain exactly {expected}, found {actual}')
    wheels = [check_wheel(directory / name, version, source_sha) for name in expected]
    report = dict(ok=True, version=version, tag=expected_tag)
    if dev:
        report['source_sha'] = source_sha
    report['wheels'] = wheels
    return report


def manifest(report):
    """Return the publish_index.py manifest for a verified directory report."""
    return {
        'version': report['version'],
        'source_sha': report.get('source_sha'),
        'files': [dict(kind='wheel', name=wheel['filename'], sha256=wheel['sha256'],
                       size=wheel['size']) for wheel in report['wheels']],
    }


def wheel_set_kind(report):
    """Human-readable description of a report's wheel set."""
    return 'development wheels' if report.get('source_sha') is not None else 'release wheels'


def markdown(report):
    dev = report.get('source_sha') is not None
    lines = [f"### pyvsag {wheel_set_kind(report)} {report['version']}", '',
             '| Wheel | SHA-256 | MiB |', '| --- | --- | ---: |']
    for wheel in report['wheels']:
        lines.append(f"| {wheel['filename']} | {wheel['sha256']} | "
                     f"{wheel['size'] / (1 << 20):.2f} |")
    if dev:
        closing = (f"All three development wheels declare version {report['version']} in their "
                   f"metadata and each native library embeds a git-describe marker for "
                   f"{report['source_sha']}.")
    else:
        closing = (f"All three wheels declare version {report['version']} in their metadata and "
                   f"embed the delimited release marker {report['tag']} in the bundled libvsag_c.")
    lines += ['', closing, '']
    return '\n'.join(lines)


def expect_installed_version(version):
    """Accept the stable release version or a development version reported by an interpreter."""
    if isinstance(version, str) and (VERSION_RE.fullmatch(version)
                                     or DEV_VERSION_RE.fullmatch(version)):
        return version
    raise CheckError(f'Installed pyvsag version must be X.Y.Z or X.Y.Z.devN, got {version!r}')


def check_installed(version, python=None):
    """Assert that the selected interpreter installed pyvsag at the expected version."""
    version = expect_installed_version(version)
    try:
        done = subprocess.run([python or sys.executable, '-c', INSTALLED_PROGRAM, version],
                              capture_output=True, text=True)
    except OSError as error:
        raise CheckError(f'Cannot run the selected interpreter: {error}') from None
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip()
        raise CheckError(f'Installed pyvsag does not report version {version}: {detail}')
    lines = [line for line in done.stdout.splitlines() if line.startswith('installed pyvsag')]
    print(lines[-1] if lines else done.stdout.strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--version', required=True,
                        help='Release version X.Y.Z, or X.Y.Z.devN with --source-sha')
    parser.add_argument('--tag', help='Release tag vX.Y.Z (default: v<version>)')
    parser.add_argument('--source-sha',
                        help='Full source commit of a development build (enables dev mode)')
    parser.add_argument('--directory', help='Directory holding exactly the three release wheels')
    parser.add_argument('--report', help='Write the JSON verification report to this path')
    parser.add_argument('--manifest',
                        help='Write the publish_index.py JSON manifest to this path')
    parser.add_argument('--summary', help='Append the markdown table to this file')
    parser.add_argument('--installed', action='store_true',
                        help='Assert the installed pyvsag version instead of checking a directory')
    parser.add_argument('--python', help='Interpreter to inspect in --installed mode')
    args = parser.parse_args(argv)
    try:
        if args.installed:
            if (args.directory or args.tag or args.report or args.summary or args.manifest
                    or args.source_sha is not None):
                raise UsageError('--installed accepts only --version and --python')
            check_installed(args.version, args.python)
            return 0
        if args.python:
            raise UsageError('--python requires --installed')
        if args.source_sha is not None and args.tag is not None:
            raise UsageError('--tag cannot be combined with --source-sha')
        if not args.directory:
            raise UsageError('--directory is required unless --installed is given')
        report = check_directory(args.directory, args.version, args.tag, args.source_sha)
        if args.report:
            report_path = Path(args.report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + '\n')
        if args.manifest:
            manifest_path = Path(args.manifest)
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(manifest(report), indent=2) + '\n')
        table = markdown(report)
        print(table)
        if args.summary:
            with open(args.summary, 'a', encoding='utf-8') as summary:
                summary.write(table + '\n')
        print(f"verified three {wheel_set_kind(report)} for pyvsag {report['version']}")
        return 0
    except UsageError as error:
        print(f'usage error: {error}', file=sys.stderr)
        return 2
    except CheckError as error:
        print(f'::error::{error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
