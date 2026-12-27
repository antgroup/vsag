#!/usr/bin/env python3
"""Validate a manual release candidate and expose version, tag and SHA to later jobs.

With `--dev` the gate computes the next dev version (`X.Y+1.0.devN`) from the main branch
instead of validating a release version, and optionally proves that version is still absent
from a package index: dev versions are immutable once published.

With `--scheduled --dev` (the weekly run) a tagged main head or a version that already exists
on the index is not an error but a skip: the run publishes nothing and reports `publish=false`.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from publish_index import PublishError, fetch_release_files  # noqa: E402

REPOSITORY = 'antgroup/vsag'
REF = 'refs/heads/main'
ALLOWED_ROLES = {'admin', 'maintain'}
VERSION = re.compile(r'(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)')
SHA = re.compile(r'[0-9a-fA-F]{40}')
STRICT_TAG = re.compile(r'v((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))')

# Module-level hook: tests replace it so the dev index check never touches the network.
FETCH = None


class CandidateError(Exception):
    """An input the candidate gate rejects; reported as a GitHub error annotation."""


class TaggedCommitError(CandidateError):
    """The dev source commit already carries a release tag, so it cannot be a dev release."""


def git(args):
    return subprocess.run(['git', *args], capture_output=True, text=True)


def fail(message):
    print('::error::' + message)
    return 1


def append(path, text):
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(text)


def dev_version(git_dir, sha):
    """Return `(version, base_tag, distance)` for the dev release built from `sha`."""
    merged = git(['-C', git_dir, 'tag', '--merged', sha, '--list', 'v*'])
    if merged.returncode != 0:
        raise CandidateError('cannot list tags merged into %s: %s'
                             % (sha, merged.stderr.strip()))
    candidates = []
    for tag in merged.stdout.split():
        match = STRICT_TAG.fullmatch(tag)
        if match is None:
            continue
        count = git(['-C', git_dir, 'rev-list', '--count', '%s..%s' % (tag, sha)])
        if count.returncode != 0:
            raise CandidateError('cannot count commits from %s to %s: %s'
                                 % (tag, sha, count.stderr.strip()))
        numbers = tuple(int(part) for part in match.group(1).split('.'))
        candidates.append((int(count.stdout), numbers, tag))
    if not candidates:
        raise CandidateError('no vX.Y.Z tag is reachable from %s' % sha)
    # The nearest tag wins; a tie goes to the highest base version.
    distance, numbers, tag = min(candidates,
                                 key=lambda item: (item[0], tuple(-part for part in item[1])))
    if distance == 0:
        raise TaggedCommitError('%s is tagged %s; publish it with operation=release'
                                % (sha, tag))
    return '%d.%d.0.dev%d' % (numbers[0], numbers[1] + 1, distance), tag, distance


def dev_skip(args, sha, version, reason):
    """Report a scheduled dev release with nothing new to publish."""
    print('::notice::Skipping the scheduled dev release: ' + reason)
    outputs = ['version=' + version, 'tag=', 'sha=' + sha, 'index=' + args.index,
               'publish=false']
    if os.environ.get('GITHUB_OUTPUT'):
        append(os.environ['GITHUB_OUTPUT'], ''.join(line + '\n' for line in outputs))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        append(os.environ['GITHUB_STEP_SUMMARY'], '## Dev release skipped\n\n%s\n\n' % reason)
    for line in outputs:
        print(line)
    return 0


def dev_outputs(args, sha):
    """Compute the dev version, optionally check the index, and write the job outputs."""
    try:
        version, base_tag, distance = dev_version(args.git_dir, sha)
    except TaggedCommitError as error:
        if args.scheduled:
            return dev_skip(args, sha, '', str(error))
        return fail(str(error))
    except CandidateError as error:
        return fail(str(error))
    if args.index:
        try:
            files = fetch_release_files(args.index, version, fetch=FETCH)
        except PublishError as error:
            return fail(str(error))
        if files:
            if args.scheduled:
                return dev_skip(args, sha, version,
                                'pyvsag %s already exists on %s (no new main commits since the '
                                'last dev release)' % (version, args.index))
            return fail('pyvsag %s already exists on %s; dev versions are immutable — '
                        'publish a newer main commit' % (version, args.index))
    outputs = ['version=' + version, 'tag=', 'sha=' + sha, 'index=' + args.index, 'publish=true']
    if os.environ.get('GITHUB_OUTPUT'):
        append(os.environ['GITHUB_OUTPUT'], ''.join(line + '\n' for line in outputs))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        append(os.environ['GITHUB_STEP_SUMMARY'],
               '## Dev release candidate\n\n| Field | Value |\n| --- | --- |\n'
               '| Version | `%s` |\n| Base tag | `%s` |\n| Distance | `%s` |\n'
               '| Source SHA | `%s` |\n| Index | `%s` |\n\n'
               % (version, base_tag, distance, sha, args.index))
    for line in outputs:
        print(line)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', required=True)
    parser.add_argument('--ref', required=True)
    parser.add_argument('--role', action='append', default=[])
    parser.add_argument('--version', default='')
    parser.add_argument('--sha', default='')
    parser.add_argument('--dev', action='store_true')
    parser.add_argument('--scheduled', action='store_true')
    parser.add_argument('--index', default='')
    parser.add_argument('--main-ref', default='refs/remotes/origin/main')
    parser.add_argument('--remote', default='origin')
    parser.add_argument('--git-dir', default='.')
    args = parser.parse_args(argv)

    if args.repository != REPOSITORY:
        return fail('releases must run in %s, got %r' % (REPOSITORY, args.repository))
    if args.ref != REF:
        return fail('releases must start from %s, got %r' % (REF, args.ref))
    if args.scheduled:
        if not args.dev:
            return fail('--scheduled is only valid with --dev')
        if args.role:
            return fail('a scheduled run has no initiator role to check')
        if args.sha:
            return fail('a scheduled dev release always builds the main head')
    elif not args.role:
        return fail('only Maintain or Admin may start a release, no role was given')
    for role in args.role:
        if role.strip().lower() not in ALLOWED_ROLES:
            return fail('only Maintain or Admin may start a release, %r may not' % role)
    if args.dev:
        if args.version:
            return fail('operation=dev computes the version; leave release_version empty')
    elif not VERSION.fullmatch(args.version):
        return fail('version must be MAJOR.MINOR.PATCH, got %r' % args.version)
    if args.sha:
        if not SHA.fullmatch(args.sha):
            return fail('sha must be a 40 character hex commit id, got %r' % args.sha)
        sha = args.sha.lower()
    elif args.dev:
        head = git(['-C', args.git_dir, 'rev-parse', '--verify', args.main_ref + '^{commit}'])
        if head.returncode != 0:
            return fail('cannot resolve %s: %s' % (args.main_ref, head.stderr.strip()))
        sha = head.stdout.strip().lower()
    else:
        return fail('sha must be a 40 character hex commit id, got %r' % args.sha)

    kind = git(['-C', args.git_dir, 'cat-file', '-t', sha])
    if kind.returncode != 0 or kind.stdout.strip() != 'commit':
        return fail('%s is not a known commit' % sha)

    reachable = git(['-C', args.git_dir, 'merge-base', '--is-ancestor', sha, args.main_ref])
    if reachable.returncode == 1:
        return fail('%s is not reachable from %s' % (sha, args.main_ref))
    if reachable.returncode != 0:
        return fail('cannot test reachability of %s against %s: %s'
                    % (sha, args.main_ref, reachable.stderr.strip()))

    if args.dev:
        return dev_outputs(args, sha)

    tag = 'v' + args.version
    found = git(['-C', args.git_dir, 'ls-remote', '--exit-code', '--tags', args.remote,
                 'refs/tags/' + tag])
    if found.returncode == 0:
        return fail('tag %s already exists on %s' % (tag, args.remote))
    if found.returncode != 2:
        return fail('cannot query tags on %s: %s'
                    % (args.remote, found.stderr.strip() or found.returncode))

    outputs = ['version=' + args.version, 'tag=' + tag, 'sha=' + sha, 'publish=true']
    if os.environ.get('GITHUB_OUTPUT'):
        append(os.environ['GITHUB_OUTPUT'], ''.join(line + '\n' for line in outputs))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        append(os.environ['GITHUB_STEP_SUMMARY'],
               '## Release candidate\n\n| Field | Value |\n| --- | --- |\n'
               '| Version | `%s` |\n| Tag | `%s` |\n| Source SHA | `%s` |\n\n'
               % (args.version, tag, sha))
    for line in outputs:
        print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
