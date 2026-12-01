#!/usr/bin/env python3
"""Validate a manual release candidate and expose version, tag and SHA to later jobs."""
import argparse
import os
import re
import subprocess
import sys

REPOSITORY = 'antgroup/vsag'
REF = 'refs/heads/main'
ALLOWED_ROLES = {'admin', 'maintain'}
VERSION = re.compile(r'(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)')
SHA = re.compile(r'[0-9a-fA-F]{40}')


def git(args):
    return subprocess.run(['git', *args], capture_output=True, text=True)


def fail(message):
    print('::error::' + message)
    return 1


def append(path, text):
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', required=True)
    parser.add_argument('--ref', required=True)
    parser.add_argument('--role', required=True, action='append')
    parser.add_argument('--version', required=True)
    parser.add_argument('--sha', required=True)
    parser.add_argument('--main-ref', default='refs/remotes/origin/main')
    parser.add_argument('--remote', default='origin')
    parser.add_argument('--git-dir', default='.')
    args = parser.parse_args(argv)

    if args.repository != REPOSITORY:
        return fail('releases must run in %s, got %r' % (REPOSITORY, args.repository))
    if args.ref != REF:
        return fail('releases must start from %s, got %r' % (REF, args.ref))
    for role in args.role:
        if role.strip().lower() not in ALLOWED_ROLES:
            return fail('only Maintain or Admin may start a release, %r may not' % role)
    if not VERSION.fullmatch(args.version):
        return fail('version must be MAJOR.MINOR.PATCH, got %r' % args.version)
    if not SHA.fullmatch(args.sha):
        return fail('sha must be a 40 character hex commit id, got %r' % args.sha)
    sha = args.sha.lower()

    kind = git(['-C', args.git_dir, 'cat-file', '-t', sha])
    if kind.returncode != 0 or kind.stdout.strip() != 'commit':
        return fail('%s is not a known commit' % sha)

    reachable = git(['-C', args.git_dir, 'merge-base', '--is-ancestor', sha, args.main_ref])
    if reachable.returncode == 1:
        return fail('%s is not reachable from %s' % (sha, args.main_ref))
    if reachable.returncode != 0:
        return fail('cannot test reachability of %s against %s: %s'
                    % (sha, args.main_ref, reachable.stderr.strip()))

    tag = 'v' + args.version
    found = git(['-C', args.git_dir, 'ls-remote', '--exit-code', '--tags', args.remote,
                 'refs/tags/' + tag])
    if found.returncode == 0:
        return fail('tag %s already exists on %s' % (tag, args.remote))
    if found.returncode != 2:
        return fail('cannot query tags on %s: %s'
                    % (args.remote, found.stderr.strip() or found.returncode))

    outputs = ['version=' + args.version, 'tag=' + tag, 'sha=' + sha]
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
