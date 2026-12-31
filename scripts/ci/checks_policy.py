#!/usr/bin/env python3
"""Select check scopes without running PR code with write tokens."""
import json
import os
from pathlib import Path
import re
import subprocess

PATHS = json.loads(Path(__file__).with_name('checks_paths.json').read_text())
DEFAULT_ACTIONS = {'opened', 'synchronize', 'reopened', 'ready_for_review'}


def matches(path, pattern):
    expression = re.escape(pattern).replace(r'\*\*/', '(?:.*/)?')
    expression = expression.replace(r'\*\*', '.*').replace(r'\*', '[^/]*')
    return re.fullmatch(expression, path) is not None


def code_event(event, event_name='pull_request'):
    if event_name == 'pull_request_review':
        return event.get('action') in {'submitted', 'dismissed'}
    return event.get('action') in (DEFAULT_ACTIONS | {'converted_to_draft'}) or (
        event.get('action') == 'edited' and 'base' in event.get('changes', {}))


def select(event_name, event, paths, action_revision_paths=()):
    selected = dict.fromkeys(('format', 'docs', 'issue', 'simd', 'lite', 'node'), False)
    if event_name == 'push' and event.get('deleted') is True:
        return selected
    if event_name == 'workflow_dispatch':
        choice = event.get('inputs', {}).get('check', 'full')
        if choice in ('full', 'full-pr', 'full-branch'):
            return selected
        if choice not in ('format', 'docs', 'lite'):
            raise ValueError('Unknown manual check')
        for key in ('format', 'docs', 'lite'):
            selected[key] = choice == key
        return selected
    if event_name in ('pull_request', 'pull_request_review'):
        branch = event['pull_request']['base']['ref']
        maintained = branch == 'main' or bool(re.fullmatch(r'0\.[^/]*', branch))
        action = event.get('action')
        selected['issue'] = (
            event_name == 'pull_request'
            and maintained
            and action in DEFAULT_ACTIONS | {'edited', 'labeled', 'unlabeled'}
        )
        if code_event(event, event_name):
            for key in ('docs', 'simd', 'lite', 'node'):
                eligible = key == 'docs' or (key in ('simd', 'node') and branch == 'main') or (key == 'lite' and maintained)
                selected[key] = eligible and any(
                    matches(p, pat) for p in paths for pat in PATHS[key]
                    if key != 'simd' or p not in action_revision_paths)
    elif event_name == 'push':
        branch = event['ref'].removeprefix('refs/heads/')
        maintained = branch == 'main' or bool(re.fullmatch(r'0\.[^/]*', branch))
        selected['format'] = maintained and any(not p.startswith('docs/') for p in paths)
        selected['docs'] = branch == 'main' and any(matches(p, pat) for p in paths for pat in PATHS['docs'])
    return selected


def git(*args):
    return subprocess.check_output(['git', *args])


def _commit_parents(rev):
    try:
        tokens = git('rev-list', '--parents', '-n', '1', rev).decode().split()
    except subprocess.CalledProcessError:
        return []
    return tokens[1:]


def _resolve_remote_branch(base_ref):
    if not isinstance(base_ref, str) or not base_ref or base_ref.startswith('/'):
        return None
    remote_ref = f'refs/remotes/origin/{base_ref}'
    try:
        git('check-ref-format', remote_ref)
        sha = git('rev-parse', '--verify', '--quiet', f'{remote_ref}^{{commit}}').decode().strip()
    except subprocess.CalledProcessError:
        return None
    return sha.lower() if re.fullmatch('[0-9a-fA-F]{40}', sha) else None


def _is_ancestor(ancestor, descendant):
    try:
        git('merge-base', '--is-ancestor', ancestor, descendant)
        return True
    except subprocess.CalledProcessError:
        return False


def pr_merge_base(event):
    pr = event['pull_request']
    event_base, head = pr['base']['sha'], pr['head']['sha']
    for sha in (event_base, head):
        if not re.fullmatch('[0-9a-fA-F]{40}', sha):
            raise ValueError('Invalid PR SHA')
    base, head = event_base.lower(), head.lower()

    # GitHub pull_request/pull_request_review payloads can retain a stale base.sha
    # after a rebase/force-push or workflow rerun. Prefer the actual merge parent
    # when HEAD is the synthetic merge of head (unless strictly older than event_base),
    # and advance to origin/<base.ref> when it descends from base without already
    # absorbing head.
    head_parents = _commit_parents('HEAD')
    if len(head_parents) == 2 and head_parents[1] == head:
        merge_parent = head_parents[0]
        if merge_parent != base and not _is_ancestor(merge_parent, base):
            base = merge_parent

    remote_base = _resolve_remote_branch(pr['base'].get('ref'))
    if (
        remote_base
        and remote_base != base
        and _is_ancestor(base, remote_base)
        and not _is_ancestor(head, remote_base)
    ):
        base = remote_base

    return git('merge-base', base, head).decode().strip(), head


def changed_paths(event_name, event):
    if event_name == 'push' and event.get('deleted') is True:
        return []
    if event_name == 'workflow_dispatch' or (event_name in ('pull_request', 'pull_request_review') and not code_event(event, event_name)):
        return []
    if event_name in ('pull_request', 'pull_request_review'):
        base, head = pr_merge_base(event)
    else:
        base, head = event['before'], event['after']
        for sha in (base, head):
            if not re.fullmatch('[0-9a-fA-F]{40}', sha):
                raise ValueError('Invalid push SHA')
        if base == '0' * 40:
            # GitHub new-branch path filtering compares against the parent of
            # the oldest pushed commit. Without that payload, fail visibly.
            commits = event.get('commits', [])
            if not commits or len(commits) >= 2048:
                raise ValueError('New branch commit range unavailable')
            oldest = commits[0]['id']
            if not re.fullmatch('[0-9a-fA-F]{40}', oldest):
                raise ValueError('Invalid oldest push SHA')
            parents = git('rev-list', '--parents', '-n', '1', oldest).decode().split()
            base = parents[1] if len(parents) > 1 else git('hash-object', '-t', 'tree', '/dev/null').decode().strip()
    # No rename detection: both old and new paths must participate in selection.
    return [p.decode('utf-8', errors='surrogateescape') for p in git('diff', '--name-only', '--no-renames', '-z', base, head, '--').split(b'\0') if p]


def action_revision_paths(event_name, event, paths):
    """Narrow only SIMD selection; other checks retain their original paths."""
    if event_name not in ('pull_request', 'pull_request_review') or not code_event(event, event_name):
        return set()
    candidates = [p for p in paths if p.endswith(('.yml', '.yaml'))
                  and p.startswith(('.github/workflows/', '.github/actions/'))
                  and any(matches(p, pattern) for pattern in PATHS['simd'])]
    if not candidates:
        return set()
    # Import works both as a CLI and when helpers are loaded by unittest.
    try:
        from scripts.ci.action_revision_diff import action_revision_only
    except ModuleNotFoundError:
        from action_revision_diff import action_revision_only
    base, head = pr_merge_base(event)
    ignored = set()
    for path in candidates:
        try:
            before = git('show', f'{base}:{path}').decode('utf-8')
            after = git('show', f'{head}:{path}').decode('utf-8')
        except (subprocess.CalledProcessError, UnicodeError):
            continue  # Added/deleted/unreadable files keep coverage selected.
        if action_revision_only(before, after):
            ignored.add(path)
    return ignored


def main():
    event = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_text())
    name = os.environ['GITHUB_EVENT_NAME']
    paths = changed_paths(name, event)
    revisions = (set() if os.environ.get('SIMD_ACTION_REVISION_FILTER') == 'disabled'
                 else action_revision_paths(name, event, paths))
    result = select(name, event, paths, revisions)
    if revisions:
        print('SIMD: external Action revisions only: ' + ', '.join(sorted(revisions)))
    with open(os.environ['GITHUB_OUTPUT'], 'a') as output:
        for key, value in result.items():
            output.write(f'{key}={str(value).lower()}\n')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
