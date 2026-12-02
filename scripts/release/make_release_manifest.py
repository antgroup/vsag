#!/usr/bin/env python3
"""Seal the six verified release files into release-manifest.json and re-verify them.

`create` validates the exact file set produced for a release tag, records the size and SHA-256 of
every file in canonical order, and can append a markdown summary. `verify` checks a directory of
downloaded files against a previously sealed manifest so publish and recovery jobs can trust the
artifact set they are about to hand out.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SCHEMA_VERSION = 1
CHUNK_SIZE = 1 << 20
VERSION_RE = re.compile(r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$')
SHA_RE = re.compile(r'^[0-9a-f]{40}$')
DIGEST_RE = re.compile(r'^[0-9a-f]{64}$')
REPOSITORY_RE = re.compile(r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$')
MANIFEST_KEYS = ('schema_version', 'repository', 'version', 'tag', 'source_sha', 'run_id',
                 'run_attempt', 'files')


class ManifestError(Exception):
    """A validation failure; reported as a GitHub error annotation and exit code 1."""


def expected_files(version, tag):
    """Return the canonical (file name, kind) pairs for a release version and tag."""
    if not isinstance(version, str) or not VERSION_RE.fullmatch(version):
        raise ManifestError(f'version must be MAJOR.MINOR.PATCH, got {version!r}')
    expected_tag = 'v' + version
    if tag != expected_tag:
        raise ManifestError(f'tag must be {expected_tag}, got {tag!r}')
    return [
        (f'vsag-{tag}-pre-cxx11-abi.tar.gz', 'cxx-archive'),
        (f'vsag-{tag}-cxx11-abi.tar.gz', 'cxx-archive'),
        (f'vsag-c-{tag}-linux-x86_64.tar.gz', 'c-archive'),
        (f'pyvsag-{version}-py3-none-manylinux_2_28_x86_64.whl', 'wheel'),
        (f'pyvsag-{version}-py3-none-manylinux_2_28_aarch64.whl', 'wheel'),
        (f'pyvsag-{version}-py3-none-macosx_15_0_arm64.whl', 'wheel'),
    ]


def sha256_of(path):
    """Return the lowercase hex SHA-256 of a file, hashing it in bounded chunks."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_file_set(files_dir, names):
    """Return errors unless `files_dir` holds exactly the regular files listed in `names`."""
    files_dir = Path(files_dir)
    if not files_dir.is_dir():
        return [f'files directory is missing or not a directory: {files_dir}']
    entries = {entry.name: entry for entry in files_dir.iterdir()}
    errors = []
    for name in names:
        entry = entries.get(name)
        if entry is None:
            errors.append(f'missing release file: {name}')
        elif entry.is_symlink() or not entry.is_file():
            errors.append(f'not a regular file: {name}')
    for name in sorted(entries):
        if name not in names:
            errors.append(f'unexpected entry in files directory: {name}')
    return errors


def _is_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def create_manifest(repository, version, tag, source_sha, run_id, run_attempt, files_dir,
                    output=None, summary=None):
    """Validate the release file set and return the sealed manifest, writing it when asked."""
    if not isinstance(repository, str) or not REPOSITORY_RE.fullmatch(repository):
        raise ManifestError(f'repository must be OWNER/REPO, got {repository!r}')
    expected = expected_files(version, tag)
    if not isinstance(source_sha, str) or not SHA_RE.fullmatch(source_sha):
        raise ManifestError(f'source sha must be 40 lowercase hex characters, got {source_sha!r}')
    for label, value in (('run id', run_id), ('run attempt', run_attempt)):
        if not _is_positive_int(value):
            raise ManifestError(f'{label} must be a positive integer, got {value!r}')
    files_dir = Path(files_dir)
    if output is not None:
        output = Path(output)
        # resolve() keeps a relative output under the files dir from slipping past this check.
        try:
            output.resolve().relative_to(files_dir.resolve())
        except ValueError:
            pass
        else:
            raise ManifestError(f'output must not be inside files dir: {output}')
    names = [name for name, _ in expected]
    errors = check_file_set(files_dir, names)
    if errors:
        raise ManifestError('; '.join(errors))
    entries = []
    for name, kind in expected:
        path = files_dir / name
        size = path.stat().st_size
        if size == 0:
            raise ManifestError(f'empty release file: {name}')
        entries.append({'name': name, 'kind': kind, 'size': size, 'sha256': sha256_of(path)})
    manifest = {
        'schema_version': SCHEMA_VERSION,
        'repository': repository,
        'version': version,
        'tag': tag,
        'source_sha': source_sha,
        'run_id': run_id,
        'run_attempt': run_attempt,
        'files': entries,
    }
    if output is not None:
        output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
                          encoding='utf-8')
    if summary is not None:
        append_summary(summary, manifest)
    return manifest


def append_summary(path, manifest):
    """Append a GitHub-flavoured markdown section describing the sealed file set."""
    lines = [
        '### Release manifest',
        '',
        f'- Repository: `{manifest["repository"]}`',
        f'- Version: `{manifest["version"]}`',
        f'- Tag: `{manifest["tag"]}`',
        f'- Source SHA: `{manifest["source_sha"]}`',
        f'- Run: {manifest["run_id"]} (attempt {manifest["run_attempt"]})',
        '',
        '| File | Kind | Size (bytes) | SHA-256 |',
        '| --- | --- | --- | --- |',
    ]
    for entry in manifest['files']:
        lines.append(f'| `{entry["name"]}` | {entry["kind"]} | {entry["size"]} | '
                     f'`{entry["sha256"]}` |')
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def _validate_entries(entries, expected):
    errors = []
    names = [entry.get('name') if isinstance(entry, dict) else None for entry in entries]
    expected_names = [name for name, _ in expected]
    if names != expected_names:
        return [f'files must list exactly {expected_names} in canonical order, got {names}']
    for entry, (name, kind) in zip(entries, expected):
        if entry.get('kind') != kind:
            errors.append(f'{name}: kind must be {kind}, got {entry.get("kind")!r}')
        if not _is_positive_int(entry.get('size')):
            errors.append(f'{name}: size must be a positive integer, got {entry.get("size")!r}')
        digest = entry.get('sha256')
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            errors.append(f'{name}: sha256 must be 64 lowercase hex characters')
    return errors


def validate_manifest(manifest):
    """Return structural errors for a loaded manifest object."""
    if not isinstance(manifest, dict):
        return ['manifest must be a JSON object']
    missing = [key for key in MANIFEST_KEYS if key not in manifest]
    if missing:
        return ['manifest is missing keys: ' + ', '.join(missing)]
    errors = []
    if type(manifest['schema_version']) is not int or manifest['schema_version'] != SCHEMA_VERSION:
        errors.append(f'schema_version must be {SCHEMA_VERSION}, '
                      f'got {manifest["schema_version"]!r}')
    repository = manifest['repository']
    if not isinstance(repository, str) or not REPOSITORY_RE.fullmatch(repository):
        errors.append(f'repository must be OWNER/REPO, got {repository!r}')
    version = manifest['version']
    tag = manifest['tag']
    version_ok = isinstance(version, str) and bool(VERSION_RE.fullmatch(version))
    if not version_ok:
        errors.append(f'version must be MAJOR.MINOR.PATCH, got {version!r}')
    if not isinstance(tag, str) or not version_ok or tag != 'v' + version:
        errors.append(f'tag must be v<version>, got {tag!r}')
    source_sha = manifest['source_sha']
    if not isinstance(source_sha, str) or not SHA_RE.fullmatch(source_sha):
        errors.append('source_sha must be 40 lowercase hex characters')
    if not _is_positive_int(manifest['run_id']):
        errors.append(f'run_id must be a positive integer, got {manifest["run_id"]!r}')
    if not _is_positive_int(manifest['run_attempt']):
        errors.append(f'run_attempt must be a positive integer, '
                      f'got {manifest["run_attempt"]!r}')
    expected = expected_files(version, tag) if version_ok and tag == 'v' + version else None
    entries = manifest['files']
    if not isinstance(entries, list):
        errors.append('files must be a list')
    elif expected is not None:
        errors.extend(_validate_entries(entries, expected))
    elif not all(isinstance(entry, dict) for entry in entries):
        errors.append('files entries must be JSON objects')
    return errors


def verify_manifest(manifest, files_dir, version=None, tag=None, source_sha=None):
    """Return the errors that keep `files_dir` (and any optional pins) from matching `manifest`."""
    errors = validate_manifest(manifest)
    if not isinstance(manifest, dict):
        return errors
    for label, pinned, actual in (
            ('version', version, manifest.get('version')),
            ('tag', tag, manifest.get('tag')),
            ('source sha', source_sha, manifest.get('source_sha'))):
        if pinned is not None and actual != pinned:
            errors.append(f'{label} mismatch: manifest has {actual!r}, expected {pinned!r}')
    version = manifest.get('version')
    tag = manifest.get('tag')
    if not isinstance(version, str) or not isinstance(tag, str) \
            or not VERSION_RE.fullmatch(version) or tag != 'v' + version:
        return errors
    expected = expected_files(version, tag)
    names = [name for name, _ in expected]
    errors.extend(check_file_set(files_dir, names))
    entries = manifest.get('files')
    by_name = {}
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get('name'), str):
                by_name[entry['name']] = entry
    for name in names:
        entry = by_name.get(name)
        path = Path(files_dir) / name
        if entry is None or not path.is_file() or path.is_symlink():
            continue
        size = path.stat().st_size
        if size != entry.get('size'):
            errors.append(f'{name}: size is {size}, manifest says {entry.get("size")}')
        digest = sha256_of(path)
        if digest != entry.get('sha256'):
            errors.append(f'{name}: sha256 is {digest}, manifest says {entry.get("sha256")}')
    return errors


def load_manifest(path):
    try:
        with open(path, encoding='utf-8') as handle:
            return json.load(handle)
    except OSError as error:
        raise ManifestError(f'cannot read manifest {path}: {error}')
    except json.JSONDecodeError as error:
        raise ManifestError(f'manifest {path} is not valid JSON: {error}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    create = commands.add_parser('create', help='seal the six release files into a manifest')
    create.add_argument('--repository', required=True)
    create.add_argument('--version', required=True)
    create.add_argument('--tag', required=True)
    create.add_argument('--source-sha', required=True)
    create.add_argument('--run-id', required=True, type=int)
    create.add_argument('--run-attempt', required=True, type=int)
    create.add_argument('--files-dir', required=True)
    create.add_argument('--output', required=True)
    create.add_argument('--summary')

    verify = commands.add_parser('verify', help='re-verify downloaded files against a manifest')
    verify.add_argument('--manifest', required=True)
    verify.add_argument('--files-dir', required=True)
    verify.add_argument('--version')
    verify.add_argument('--tag')
    verify.add_argument('--source-sha')

    args = parser.parse_args(argv)
    try:
        if args.command == 'create':
            create_manifest(args.repository, args.version, args.tag, args.source_sha,
                            args.run_id, args.run_attempt, args.files_dir,
                            output=args.output, summary=args.summary)
            print(args.output)
            return 0
        manifest = load_manifest(args.manifest)
        errors = verify_manifest(manifest, args.files_dir, version=args.version, tag=args.tag,
                                 source_sha=args.source_sha)
        if errors:
            raise ManifestError('\n'.join(errors))
        for entry in manifest['files']:
            print(f'OK {entry["name"]}')
        return 0
    except ManifestError as error:
        for line in str(error).splitlines():
            print(f'::error::{line}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
