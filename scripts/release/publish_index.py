#!/usr/bin/env python3
# Copyright 2024-present the vsag project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Publish the pyvsag release wheels to the test PyPI index and later to PyPI.

`resolve` picks the package index (recovering the original one from an intent file), `plan`
compares the sealed manifest against the files already on the index and copies only the missing
wheels into the upload directory, `verify` polls until every wheel is visible with the sealed
digest, `download` proves the index serves the platform wheel and returns it, `absent` proves a
version is not yet published (dev versions are immutable), and `report` renders a best-effort
status table that never fails the job.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_release_manifest import load_manifest, sha256_of  # noqa: E402

PROJECT = 'pyvsag'
USER_AGENT = 'vsag-release-publish'
INDEXES = {
    'testpypi': {
        'base': 'https://test.pypi.org',
        'upload': 'https://test.pypi.org/legacy/',
        'simple': 'https://test.pypi.org/simple/',
    },
    'pypi': {
        'base': 'https://pypi.org',
        'upload': 'https://upload.pypi.org/legacy/',
        'simple': 'https://pypi.org/simple/',
    },
}


class PublishError(Exception):
    """A publication failure; reported as a GitHub error annotation and exit code 1."""


def _http_fetch(url):
    """Return `(status, body)` for `url`, mapping transport failures to PublishError."""
    request = urllib.request.Request(
        url, headers={'Cache-Control': 'no-cache', 'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.getcode(), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read() or b''
    except (urllib.error.URLError, OSError) as error:
        raise PublishError(f'cannot fetch {url}: {error}')


def _check_index(index):
    if index not in INDEXES:
        raise PublishError(f'index must be one of {sorted(INDEXES)}, got {index!r}')
    return index


def manifest_version(manifest):
    """Return the version recorded in a loaded release manifest."""
    if not isinstance(manifest, dict):
        raise PublishError('manifest must be a JSON object')
    version = manifest.get('version')
    if not isinstance(version, str) or not version:
        raise PublishError(f'manifest version must be a non-empty string, got {version!r}')
    return version


def wheel_entries(manifest):
    """Return the wheel entries of a loaded release manifest in manifest order."""
    manifest_version(manifest)
    files = manifest.get('files')
    if not isinstance(files, list):
        raise PublishError('manifest files must be a list')
    wheels = []
    for entry in files:
        if not isinstance(entry, dict):
            raise PublishError('manifest file entries must be JSON objects')
        if entry.get('kind') != 'wheel':
            continue
        name = entry.get('name')
        digest = entry.get('sha256')
        size = entry.get('size')
        if not isinstance(name, str) or not name:
            raise PublishError('manifest wheel is missing its name')
        if not isinstance(digest, str) or not digest:
            raise PublishError(f'{name}: manifest wheel is missing its sha256')
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise PublishError(f'{name}: manifest wheel size must be a positive integer')
        wheels.append(entry)
    if not wheels:
        raise PublishError('manifest lists no wheels')
    return wheels


def fetch_release_files(index, version, fetch=None):
    """Return `filename -> {sha256, size, url}` for a project version on `index`."""
    _check_index(index)
    if not isinstance(version, str) or not version:
        raise PublishError(f'version must be a non-empty string, got {version!r}')
    fetch = fetch or _http_fetch
    url = f"{INDEXES[index]['base']}/pypi/{PROJECT}/{version}/json"
    status, body = fetch(url)
    if status == 404:
        return {}
    if status != 200:
        raise PublishError(f'cannot read {url}: HTTP {status}')
    try:
        document = json.loads(body.decode('utf-8'))
    except (AttributeError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PublishError(f'cannot parse release metadata from {url}: {error}')
    if not isinstance(document, dict) or not isinstance(document.get('urls'), list):
        raise PublishError(f'release metadata from {url} has no urls list')
    files = {}
    for item in document['urls']:
        if not isinstance(item, dict) or not isinstance(item.get('digests'), dict):
            raise PublishError(f'release metadata from {url} has an incomplete file entry')
        name = item.get('filename')
        digest = item['digests'].get('sha256')
        size = item.get('size')
        link = item.get('url')
        if not isinstance(name, str) or not name:
            raise PublishError(f'release metadata from {url} has a file without a name')
        if not isinstance(digest, str) or not digest:
            raise PublishError(f'{name}: release metadata has no sha256 digest')
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise PublishError(f'{name}: release metadata has no valid size')
        if not isinstance(link, str) or not link:
            raise PublishError(f'{name}: release metadata has no download url')
        files[name] = {'sha256': digest, 'size': size, 'url': link}
    return files


def require_absent(index, version, fetch=None):
    """Return nothing after confirming `version` is absent from `index`; raise when present."""
    files = fetch_release_files(index, version, fetch=fetch)
    if files:
        raise PublishError(f'pyvsag {version} already exists on {index} ({len(files)} files)')


def _positive_int(value, label):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise PublishError(f'{label} must be a positive integer, got {value!r}')
    return value


def write_outputs(path, values):
    """Append `key=value` lines to a GITHUB_OUTPUT file, creating it when absent."""
    if path is None:
        return
    with open(path, 'a', encoding='utf-8') as handle:
        for key, value in values.items():
            handle.write(f'{key}={value}\n')


def write_summary(path, lines):
    """Append a markdown block to a GitHub step summary file."""
    if path is None:
        return
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def resolve_index(index_var, intent_path=None, expect_tag=None, expect_run_id=None):
    """Return the index to publish to; a recovery intent file wins over the variable."""
    chosen = index_var or 'testpypi'
    _check_index(chosen)
    if intent_path is None:
        return chosen
    intent_path = Path(intent_path)
    if not intent_path.exists():
        raise PublishError(f'intent file {intent_path} does not exist')
    try:
        with open(intent_path, encoding='utf-8') as handle:
            intent = json.load(handle)
    except OSError as error:
        raise PublishError(f'cannot read intent file {intent_path}: {error}')
    except json.JSONDecodeError as error:
        raise PublishError(f'intent file {intent_path} is not valid JSON: {error}')
    if not isinstance(intent, dict):
        raise PublishError(f'intent file {intent_path} must be a JSON object')
    missing = [key for key in ('tag', 'index', 'run_id') if key not in intent]
    if missing:
        raise PublishError(f'intent file {intent_path} is missing keys: ' + ', '.join(missing))
    if expect_tag is not None and str(intent['tag']) != str(expect_tag):
        raise PublishError(f'intent file {intent_path} records tag {intent["tag"]!r}, '
                           f'not the expected {expect_tag!r}')
    if expect_run_id is not None and str(intent['run_id']) != str(expect_run_id):
        raise PublishError(f'intent file {intent_path} records run id {intent["run_id"]!r}, '
                           f'not the expected {expect_run_id!r}')
    index = intent['index']
    _check_index(index)
    if index != chosen:
        print(f'::warning::intent index {index} overrides {chosen} '
              '(recovery keeps the original index)', file=sys.stderr)
    return index


def plan(index, manifest, files_dir, upload_dir, fetch=None, emit=print):
    """Copy the wheels missing from `index` into `upload_dir` and return the pending count."""
    version = manifest_version(manifest)
    wheels = wheel_entries(manifest)
    remote = fetch_release_files(index, version, fetch=fetch)
    wheel_names = {entry['name'] for entry in wheels}
    unexpected = sorted(name for name in remote if name not in wheel_names)
    if unexpected:
        raise PublishError(f'unexpected file on {index}: ' + ', '.join(unexpected))
    files_dir = Path(files_dir)
    upload_dir = Path(upload_dir)
    pending = 0
    for entry in wheels:
        name = entry['name']
        observed = remote.get(name)
        if observed is not None:
            if observed['sha256'] == entry['sha256']:
                emit(f'skip {name}')
                continue
            raise PublishError(f'conflict: {name} differs on {index} '
                               f'(remote {observed["sha256"]}, manifest {entry["sha256"]})')
        source = files_dir / name
        if source.is_symlink() or not source.is_file():
            raise PublishError(f'missing upload file: {source}')
        if source.stat().st_size != entry['size'] or sha256_of(source) != entry['sha256']:
            raise PublishError(f'{name} does not match the manifest')
        upload_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, upload_dir / name)
        emit(f'upload {name}')
        pending += 1
    return pending


def verify(index, manifest, attempts=30, interval=20, fetch=None, sleep=None, emit=print):
    """Poll `index` until every manifest wheel is visible with its sealed digest."""
    version = manifest_version(manifest)
    wheels = wheel_entries(manifest)
    _check_index(index)
    _positive_int(attempts, 'attempts')
    sleep = sleep or time.sleep
    names = {entry['name'] for entry in wheels}
    missing = []
    for attempt in range(1, attempts + 1):
        try:
            remote = fetch_release_files(index, version, fetch=fetch)
        except PublishError as error:
            if attempt >= attempts:
                raise PublishError(f'timed out waiting for {index}: missing '
                                   f'{", ".join(sorted(names))} ({error})')
            sleep(interval)
            continue
        unexpected = sorted(name for name in remote if name not in names)
        if unexpected:
            raise PublishError(f'unexpected file on {index}: ' + ', '.join(unexpected))
        missing = []
        matched = []
        for entry in wheels:
            observed = remote.get(entry['name'])
            if observed is None:
                missing.append(entry['name'])
            elif observed['sha256'] != entry['sha256']:
                raise PublishError(f'conflict: {entry["name"]} differs on {index} '
                                   f'(remote {observed["sha256"]}, '
                                   f'manifest {entry["sha256"]})')
            else:
                matched.append(entry['name'])
        if not missing:
            for name in matched:
                emit(f'match {name}')
            return
        if attempt < attempts:
            sleep(interval)
    raise PublishError(f'timed out waiting for {index}: missing ' + ', '.join(missing))


def _command_detail(result):
    for attribute in ('stderr', 'stdout'):
        text = getattr(result, attribute, None)
        if isinstance(text, str) and text.strip():
            return ': ' + text.strip().splitlines()[-1][:300]
    return ''


def download(index, manifest, platform_tag, dest, python=None, attempts=20, interval=30,
             runner=None, sleep=None, emit=print):
    """Download the platform wheel from `index` into `dest` and return its path."""
    version = manifest_version(manifest)
    wheels = wheel_entries(manifest)
    _check_index(index)
    _positive_int(attempts, 'attempts')
    suffix = f'-{platform_tag}.whl'
    matches = [entry for entry in wheels if entry['name'].endswith(suffix)]
    if len(matches) != 1:
        raise PublishError(f'manifest must list exactly one wheel for platform {platform_tag}, '
                           f'got {[entry["name"] for entry in matches] or "none"}')
    entry = matches[0]
    expected = entry['name']
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    command = [
        python or sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary', ':all:',
        '--no-cache-dir', '--index-url', INDEXES[index]['simple'], '--dest', str(dest),
        f'{PROJECT}=={version}',
    ]
    run = runner or (lambda argv: subprocess.run(argv, capture_output=True, text=True))
    sleep = sleep or time.sleep
    succeeded = False
    detail = ''
    for attempt in range(1, attempts + 1):
        result = run(command)
        if getattr(result, 'returncode', 1) == 0:
            succeeded = True
            break
        detail = _command_detail(result)
        if attempt < attempts:
            sleep(interval)
    if not succeeded:
        raise PublishError(f'pip download failed for {PROJECT}=={version} '
                           f'after {attempts} attempts{detail}')
    downloaded = sorted(
        path.name for path in dest.iterdir()
        if path.is_file() and not path.is_symlink()
        and path.name.startswith(PROJECT + '-') and path.name.endswith('.whl'))
    if expected not in downloaded:
        raise PublishError(f'pip did not download {expected}')
    others = [name for name in downloaded if name != expected]
    if others:
        raise PublishError('unexpected wheel in download dir: ' + ', '.join(others))
    path = dest / expected
    if path.stat().st_size != entry['size'] or sha256_of(path) != entry['sha256']:
        raise PublishError(f'{expected} does not match the manifest')
    emit(str(path))
    return path


def report(index, manifest, summary=None, fetch=None, emit=print):
    """Render a status table for `index`; never fails the job."""
    try:
        version = manifest_version(manifest)
        wheels = wheel_entries(manifest)
        remote = fetch_release_files(index, version, fetch=fetch)
    except Exception as error:  # report is diagnostic only and must not fail publication
        print(f'::warning::cannot inspect {index}: {error}', file=sys.stderr)
        if summary is not None:
            write_summary(summary, ['### Package index report', '',
                                    f'Could not inspect `{index}`: {error}'])
        return
    names = {entry['name'] for entry in wheels}
    lines = [
        '### Package index report',
        '',
        f'- Index: `{index}`',
        f'- Version: `{version}`',
        '',
        '| Wheel | Status |',
        '| --- | --- |',
    ]
    for entry in wheels:
        observed = remote.get(entry['name'])
        if observed is None:
            status = 'missing'
        elif observed['sha256'] == entry['sha256']:
            status = 'match'
        else:
            status = 'conflict'
        lines.append(f'| `{entry["name"]}` | {status} |')
    unexpected = sorted(name for name in remote if name not in names)
    lines.append('')
    if unexpected:
        lines.append('Unexpected files: ' + ', '.join(f'`{name}`' for name in unexpected))
    else:
        lines.append('No unexpected files.')
    for line in lines:
        emit(line)
    write_summary(summary, lines)


def _fail(error):
    for line in str(error).splitlines():
        print(f'::error::{line}', file=sys.stderr)
    return 1


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    resolve = commands.add_parser('resolve', help='choose the package index to publish to')
    resolve.add_argument('--index-var', default='')
    resolve.add_argument('--intent')
    resolve.add_argument('--expect-tag')
    resolve.add_argument('--expect-run-id')
    resolve.add_argument('--output')

    plan_cmd = commands.add_parser('plan', help='copy the wheels missing from the index')
    plan_cmd.add_argument('--index', required=True)
    plan_cmd.add_argument('--manifest', required=True)
    plan_cmd.add_argument('--files-dir', required=True)
    plan_cmd.add_argument('--upload-dir', required=True)
    plan_cmd.add_argument('--output')

    verify_cmd = commands.add_parser('verify', help='poll the index until the wheels appear')
    verify_cmd.add_argument('--index', required=True)
    verify_cmd.add_argument('--manifest', required=True)
    verify_cmd.add_argument('--attempts', type=int, default=30)
    verify_cmd.add_argument('--interval', type=int, default=20)

    download_cmd = commands.add_parser('download', help='download the platform wheel')
    download_cmd.add_argument('--index', required=True)
    download_cmd.add_argument('--manifest', required=True)
    download_cmd.add_argument('--platform-tag', required=True)
    download_cmd.add_argument('--dest', required=True)
    download_cmd.add_argument('--python')
    download_cmd.add_argument('--attempts', type=int, default=20)
    download_cmd.add_argument('--interval', type=int, default=30)
    download_cmd.add_argument('--output')

    report_cmd = commands.add_parser('report', help='render a best-effort status table')
    report_cmd.add_argument('--index', required=True)
    report_cmd.add_argument('--manifest', required=True)
    report_cmd.add_argument('--summary')

    absent_cmd = commands.add_parser('absent', help='fail when the version already exists')
    absent_cmd.add_argument('--index', required=True)
    absent_cmd.add_argument('--version', required=True)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    try:
        if args.command == 'resolve':
            index = resolve_index(args.index_var, args.intent, args.expect_tag,
                                  args.expect_run_id)
            print(index)
            write_outputs(args.output, {
                'index': index,
                'repository-url': INDEXES[index]['upload'],
                'simple-url': INDEXES[index]['simple'],
            })
            return 0
        if args.command == 'absent':
            require_absent(args.index, args.version)
            print(f'pyvsag {args.version} is not on {args.index}')
            return 0
        manifest = load_manifest(args.manifest)
        if args.command == 'plan':
            pending = plan(args.index, manifest, args.files_dir, args.upload_dir)
            write_outputs(args.output, {'pending': str(pending)})
            return 0
        if args.command == 'verify':
            verify(args.index, manifest, attempts=args.attempts, interval=args.interval)
            return 0
        if args.command == 'download':
            path = download(args.index, manifest, args.platform_tag, args.dest,
                            python=args.python, attempts=args.attempts, interval=args.interval)
            write_outputs(args.output, {'wheel': str(path)})
            return 0
        report(args.index, manifest, summary=args.summary)
        return 0
    except PublishError as error:
        return _fail(error)
    except OSError as error:
        return _fail(error)


if __name__ == '__main__':
    sys.exit(main())
