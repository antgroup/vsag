#!/usr/bin/env python3
#  Copyright 2024-present the vsag project
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
"""Publish the sealed VSAG release bundle to GitHub and verify the public release.

`locate` recovers the sealed bundle of a finished release run, `tag` creates or confirms the
release tag, `stage` reconciles the assets of the draft release against the sealed manifest,
`publish` makes that release public, `verify-public` re-downloads what users receive and checks
it against the manifest, and `report` prints the publication state without ever failing a job.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_release_manifest import (  # noqa: E402
    ManifestError, expected_files, load_manifest, sha256_of, validate_manifest)
from release_candidate import ALLOWED_ROLES, REF, REPOSITORY  # noqa: E402

API_URL = 'https://api.github.com'
API_MEDIA = 'application/vnd.github+json'
MANIFEST_NAME = 'release-manifest.json'
RELEASE_WORKFLOW = '.github/workflows/release.yml'
SEAL_JOB = 'Seal the verified release files'
INTENT_PREFIX = 'release-publish-intent-'
BUNDLE_RE = re.compile(r'^release-bundle-(v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*))$')
TAG_RE = re.compile(r'^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$')
SHA_RE = re.compile(r'^[0-9a-f]{40}$')
DIGEST_RE = re.compile(r'^sha256:([0-9a-f]{64})$')
HEX256_RE = re.compile(r'^[0-9a-f]{64}$')
RUN_ID_RE = re.compile(r'^[1-9][0-9]*$')
CHUNK_SIZE = 1 << 20


class PublishError(Exception):
    """A publication failure; reported as a GitHub error annotation and exit code 1."""


class NotFound(PublishError):
    """A 404 from the GitHub API; callers may turn it into an absent resource."""


def token_from_env(environ=None):
    """Return the API token from GH_TOKEN, falling back to GITHUB_TOKEN."""
    environ = os.environ if environ is None else environ
    token = environ.get('GH_TOKEN') or environ.get('GITHUB_TOKEN')
    if not token:
        raise PublishError('a GitHub token is required in GH_TOKEN or GITHUB_TOKEN')
    return token


def api_url_from_env(environ=None):
    """Return the API base URL from GITHUB_API_URL, defaulting to the public API."""
    environ = os.environ if environ is None else environ
    return (environ.get('GITHUB_API_URL') or API_URL).rstrip('/')


def next_link(header):
    """Return the rel="next" target of a Link header, or None when it is the last page."""
    if not header:
        return None
    for part in str(header).split(','):
        match = re.search(r'<([^>]*)>(.*)', part)
        if match and 'rel="next"' in match.group(2):
            return match.group(1)
    return None


class GitHub:
    """Minimal GitHub REST client over urllib so tests can inject their own client."""

    def __init__(self, token, api_url=API_URL):
        self.token = token
        self.api_url = api_url.rstrip('/')

    def _url(self, url_or_path):
        if url_or_path.startswith(('http://', 'https://')):
            return url_or_path
        return self.api_url + '/' + url_or_path.lstrip('/')

    def _headers(self, accept, headers):
        values = {
            'Accept': accept,
            'Authorization': 'Bearer ' + self.token,
            'User-Agent': 'vsag-release',
            'X-GitHub-Api-Version': '2022-11-28',
        }
        if headers:
            values.update(headers)
        return values

    def _send(self, method, url_or_path, data=None, headers=None, accept=API_MEDIA):
        url = self._url(url_or_path)
        values = self._headers(accept, headers)
        body = None
        if isinstance(data, (bytes, bytearray)):
            body = bytes(data)
        elif data is not None:
            body = json.dumps(data).encode('utf-8')
            values['Content-Type'] = 'application/json'
        request = urllib.request.Request(url, data=body, headers=values, method=method)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read(), response.headers
        except urllib.error.HTTPError as error:
            detail = error.read().decode('utf-8', 'replace').strip()
            error.close()
            if error.code == 404:
                raise NotFound(f'{method} {url} returned 404') from error
            raise PublishError(f'{method} {url} failed with HTTP {error.code}: {detail}') from error
        except (urllib.error.URLError, OSError) as error:
            raise PublishError(f'{method} {url} failed: {error}') from error

    def request(self, method, url_or_path, data=None, headers=None, accept=API_MEDIA,
                allow_404=False, raw=False):
        """Perform one API request and return parsed JSON, raw bytes, or None on a 404."""
        try:
            payload, _ = self._send(method, url_or_path, data, headers, accept)
        except NotFound:
            if allow_404:
                return None
            raise
        if raw:
            return payload
        if not payload:
            return None
        try:
            return json.loads(payload.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise PublishError(f'{method} {url_or_path} returned invalid JSON: {error}') from error

    def paginate(self, path, key=None):
        """Return every item of a paginated endpoint, following the Link rel="next" chain."""
        separator = '&' if '?' in path else '?'
        url = f'{path}{separator}per_page=100'
        items = []
        while url:
            payload, headers = self._send('GET', url)
            try:
                page = json.loads(payload.decode('utf-8')) if payload else None
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise PublishError(f'GET {url} returned invalid JSON: {error}') from error
            if key is None:
                items.extend(page or [])
            else:
                items.extend((page or {}).get(key) or [])
            url = next_link(headers.get('Link'))
        return items

    def download(self, url, dest_path, accept='application/octet-stream'):
        """Stream a URL into dest_path and return the written path."""
        request = urllib.request.Request(
            self._url(url),
            headers={'Accept': accept, 'Authorization': 'Bearer ' + self.token,
                     'User-Agent': 'vsag-release'},
            method='GET')
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                with open(dest_path, 'wb') as handle:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        handle.write(chunk)
        except urllib.error.HTTPError as error:
            detail = error.read().decode('utf-8', 'replace').strip()
            error.close()
            raise PublishError(f'GET {url} failed with HTTP {error.code}: {detail}') from error
        except (urllib.error.URLError, OSError) as error:
            raise PublishError(f'GET {url} failed: {error}') from error
        return Path(dest_path)


def append_text(path, text):
    """Append text to a file, creating it when needed."""
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(text)


def append_markdown(path, lines):
    """Append a markdown section to a file."""
    text = '\n'.join(lines)
    if not text.endswith('\n'):
        text += '\n'
    append_text(path, text)


def emit(outputs, output=None):
    """Print key=value lines and append them to a GITHUB_OUTPUT-style file."""
    lines = [f'{key}={value}' for key, value in outputs.items()]
    if output is not None:
        append_text(output, ''.join(line + '\n' for line in lines))
    for line in lines:
        print(line)


def check_repository(repository):
    if repository != REPOSITORY:
        raise PublishError(f'releases must run in {REPOSITORY}, got {repository!r}')


def check_tag(tag):
    if not isinstance(tag, str) or not TAG_RE.fullmatch(tag):
        raise PublishError(f'tag must be vMAJOR.MINOR.PATCH, got {tag!r}')
    return tag


def check_sha(sha):
    if not isinstance(sha, str):
        raise PublishError(f'sha must be a 40 character hex commit id, got {sha!r}')
    sha = sha.lower()
    if not SHA_RE.fullmatch(sha):
        raise PublishError(f'sha must be a 40 character hex commit id, got {sha!r}')
    return sha


def load_release_manifest(path):
    """Load and validate a sealed manifest that belongs to this repository."""
    manifest = load_manifest(path)
    errors = validate_manifest(manifest)
    if errors:
        raise PublishError('invalid release manifest: ' + '; '.join(errors))
    if manifest['repository'] != REPOSITORY:
        raise PublishError(f"manifest is for {manifest['repository']}, not {REPOSITORY}")
    return manifest


def check_manifest_target(manifest, tag, sha=None):
    """Require the manifest to describe the tag (and commit) being published."""
    if manifest['tag'] != tag:
        raise PublishError(f"manifest is for {manifest['tag']}, not {tag}")
    if sha is not None and manifest['source_sha'] != sha:
        raise PublishError(f"manifest was sealed from {manifest['source_sha']}, not {sha}")


def expected_assets(manifest, manifest_path, files_dir=None):
    """Return name -> expected size, digest, kind and local source for the seven assets."""
    manifest_path = Path(manifest_path)
    entries = {}
    for entry in manifest['files']:
        source = Path(files_dir) / entry['name'] if files_dir is not None else None
        entries[entry['name']] = {'size': entry['size'], 'sha256': entry['sha256'],
                                  'kind': entry['kind'], 'source': source}
    entries[MANIFEST_NAME] = {'size': manifest_path.stat().st_size,
                              'sha256': sha256_of(manifest_path),
                              'kind': 'manifest', 'source': manifest_path}
    return entries


def resolve_tag_commit(client, repository, tag):
    """Return the commit a tag resolves to, or None when the tag does not exist."""
    quoted = urllib.parse.quote(tag, safe='')
    ref = client.request('GET', f'repos/{repository}/git/ref/tags/{quoted}', allow_404=True)
    if ref is None:
        return None
    target = ref.get('object') or {}
    if target.get('type') == 'commit':
        return target.get('sha')
    if target.get('type') == 'tag':
        annotated = client.request('GET', f"repos/{repository}/git/tags/{target.get('sha')}")
        inner = (annotated or {}).get('object') or {}
        if inner.get('type') != 'commit':
            raise PublishError(
                f"tag {tag} points to a {inner.get('type')}, not a commit")
        return inner.get('sha')
    raise PublishError(f"tag {tag} points to a {target.get('type')}, not a commit")


def find_release(client, repository, tag):
    """Return the single release for tag, None when absent, and refuse to guess on duplicates."""
    releases = client.paginate(f'repos/{repository}/releases')
    matched = [release for release in releases if release.get('tag_name') == tag]
    if len(matched) > 1:
        raise PublishError(f'{len(matched)} releases use tag {tag}; remove the duplicates first')
    return matched[0] if matched else None


def release_assets(client, repository, release_id):
    """Return the authoritative asset list of a release."""
    return client.paginate(f'repos/{repository}/releases/{release_id}/assets') or []


def asset_url(repository, asset):
    return f"repos/{repository}/releases/assets/{asset.get('id')}"


def asset_digest(client, repository, asset):
    """Return the SHA-256 of a release asset, downloading it only when GitHub omits it."""
    digest = asset.get('digest')
    if digest is not None:
        match = DIGEST_RE.fullmatch(str(digest))
        if not match:
            raise PublishError(f"unsupported digest {digest!r} on asset {asset.get('name')}")
        return match.group(1)
    with tempfile.TemporaryDirectory(prefix='vsag-release-asset-') as tmp:
        path = Path(tmp) / 'asset'
        client.download(asset_url(repository, asset), path, 'application/octet-stream')
        return sha256_of(path)


def asset_conflict(client, repository, name, asset, want):
    """Return why a completed asset does not match the manifest entry, or None when it does."""
    if asset.get('state') == 'starter':
        return f'{name}: upload is incomplete'
    size = asset.get('size')
    if size != want['size']:
        return f'{name}: release size {size!r} does not match manifest {want["size"]!r}'
    digest = asset_digest(client, repository, asset)
    if digest != want['sha256']:
        return f'{name}: release digest {digest} does not match manifest {want["sha256"]}'
    return None


def upload_asset(client, repository, release, name, want):
    """Upload one local file to the release upload URL and check the returned asset."""
    source = want['source']
    if source is None or not Path(source).is_file():
        raise PublishError(f'missing local release file for {name}')
    path = Path(source)
    size = path.stat().st_size
    if size != want['size']:
        raise PublishError(f'{name}: local file is {size} bytes, manifest says {want["size"]}')
    digest = sha256_of(path)
    if digest != want['sha256']:
        raise PublishError(f'{name}: local file digest {digest} does not match the manifest')
    upload_url = release.get('upload_url') or ''
    upload_url = upload_url.split('{', 1)[0]
    if not upload_url:
        raise PublishError(f"release {release.get('id')} has no upload url")
    quoted = urllib.parse.quote(name, safe='')
    response = client.request('POST', f'{upload_url}?name={quoted}', data=path.read_bytes(),
                              headers={'Content-Type': 'application/octet-stream'})
    if not isinstance(response, dict) or response.get('name') != name:
        raise PublishError(f'upload of {name} did not return the uploaded asset')
    if response.get('size') != want['size']:
        raise PublishError(
            f"{name}: uploaded size {response.get('size')!r} does not match the manifest")
    remote = response.get('digest')
    if remote is not None:
        match = DIGEST_RE.fullmatch(str(remote))
        if not match:
            raise PublishError(f'{name}: unsupported digest {remote!r} on the upload response')
        if match.group(1) != want['sha256']:
            raise PublishError(f'{name}: uploaded digest {match.group(1)} does not match')
    return response


def download_asset(client, repository, asset, dest_path):
    """Download one release asset through the API asset URL."""
    if asset.get('id') is not None:
        url = asset_url(repository, asset)
    else:
        url = asset.get('browser_download_url') or ''
    if not url:
        raise PublishError(f"asset {asset.get('name')} has no download location")
    return client.download(url, dest_path, 'application/octet-stream')


def locate(client, repository, ref, roles, run_id, output=None, summary=None):
    """Recovery mode: find the sealed bundle and the publish intent of a finished release run."""
    check_repository(repository)
    if ref != REF:
        raise PublishError(f'releases must start from {REF}, got {ref!r}')
    roles = list(roles or [])
    if not roles:
        raise PublishError('at least one --role is required')
    for role in roles:
        if role.strip().lower() not in ALLOWED_ROLES:
            raise PublishError(f'only Maintain or Admin may publish a release, {role!r} may not')
    run_id = str(run_id)
    if not RUN_ID_RE.fullmatch(run_id):
        raise PublishError(f'run id must be a positive decimal integer, got {run_id!r}')

    run = client.request('GET', f'repos/{repository}/actions/runs/{run_id}', allow_404=True)
    if not run:
        raise PublishError(f'run {run_id} not found in {repository}')
    owner = (run.get('repository') or {}).get('full_name')
    if owner != repository:
        raise PublishError(f'run {run_id} belongs to {owner!r}, not {repository!r}')
    path = run.get('path') or ''
    if path != RELEASE_WORKFLOW and not path.startswith(RELEASE_WORKFLOW + '@'):
        raise PublishError(f'run {run_id} ran {path!r}, not {RELEASE_WORKFLOW}')
    if run.get('event') != 'workflow_dispatch':
        raise PublishError(
            f"run {run_id} was triggered by {run.get('event')!r}, not workflow_dispatch")
    branch = REF.removeprefix('refs/heads/')
    if run.get('head_branch') != branch:
        raise PublishError(f"run {run_id} ran on {run.get('head_branch')!r}, not {branch}")
    if run.get('status') != 'completed':
        raise PublishError(f"run {run_id} is {run.get('status')!r}, not completed")

    jobs = client.paginate(f'repos/{repository}/actions/runs/{run_id}/jobs?filter=all', key='jobs')
    sealed = [job for job in jobs
              if job.get('name') == SEAL_JOB and job.get('conclusion') == 'success']
    if not sealed:
        raise PublishError(f"run {run_id} has no successful '{SEAL_JOB}' job")

    artifacts = client.paginate(f'repos/{repository}/actions/runs/{run_id}/artifacts',
                                key='artifacts')
    bundles = []
    for artifact in artifacts:
        match = BUNDLE_RE.fullmatch(artifact.get('name') or '')
        if match:
            bundles.append((match.group(1), artifact))
    if not bundles:
        raise PublishError(f'no sealed release bundle in run {run_id}')
    if len(bundles) > 1:
        names = ', '.join(sorted(artifact['name'] for _, artifact in bundles))
        raise PublishError(f'run {run_id} has {len(bundles)} sealed release bundles '
                           f'({names}); exactly one is required')
    tag, bundle = bundles[0]
    if bundle.get('expired'):
        raise PublishError(f'the sealed bundle for {tag} expired on '
                           f"{bundle.get('expires_at')}; run the release workflow again")

    intents = [artifact for artifact in artifacts
               if artifact.get('name') == INTENT_PREFIX + tag and not artifact.get('expired')]
    if not intents:
        raise PublishError(f'run {run_id} has no publication intent for {tag}; the run was not '
                           'sealed by this workflow version, start a new release run')
    intents.sort(key=lambda artifact: (artifact.get('created_at') or '', artifact.get('id') or 0))
    intent = intents[-1]

    outputs = {
        'bundle-artifact-id': str(bundle.get('id')),
        'run-id': run_id,
        'tag': tag,
        'intent-artifact-id': str(intent.get('id')),
        'expires-at': bundle.get('expires_at') or '',
    }
    emit(outputs, output)
    if summary is not None:
        intent_text = '`' + intent['name'] + '`'
        expires = bundle.get('expires_at') or '(unknown)'
        append_markdown(summary, [
            '## Sealed release bundle',
            '',
            '| Field | Value |',
            '| --- | --- |',
            f'| Tag | `{tag}` |',
            f'| Run | {run_id} |',
            f"| Bundle artifact | `{bundle['name']}` ({bundle.get('id')}) |",
            f'| Publish intent artifact | {intent_text} |',
            f'| Expires at | {expires} |',
            '',
        ])
    return outputs


def tag(client, repository, tag, sha, output=None):
    """Create the release tag at sha, or confirm that it already points there."""
    check_repository(repository)
    check_tag(tag)
    sha = check_sha(sha)
    existing = resolve_tag_commit(client, repository, tag)
    if existing is None:
        client.request('POST', f'repos/{repository}/git/refs',
                       data={'ref': 'refs/tags/' + tag, 'sha': sha})
        state = 'created'
    elif existing.lower() == sha:
        state = 'existing'
    else:
        raise PublishError(f'tag {tag} points to {existing}, not {sha}')
    print(state)
    outputs = {'state': state, 'tag': tag, 'sha': sha}
    emit(outputs, output)
    return outputs


def stage(client, repository, tag, sha, manifest_path, files_dir, output=None):
    """Create the draft release when needed and reconcile its assets with the sealed manifest."""
    check_repository(repository)
    check_tag(tag)
    sha = check_sha(sha)
    manifest = load_release_manifest(manifest_path)
    check_manifest_target(manifest, tag, sha)
    expected = expected_assets(manifest, manifest_path, files_dir)

    release = find_release(client, repository, tag)
    if release is None:
        release = client.request(
            'POST', f'repos/{repository}/releases',
            data={'tag_name': tag, 'target_commitish': sha, 'name': tag, 'draft': True,
                  'prerelease': False, 'generate_release_notes': True})
        print(f'created draft release {tag}')
    # A public release can only be verified: recovery never changes what users already see.
    public = not release.get('draft')
    if public:
        if release.get('prerelease'):
            raise PublishError(f'public release {tag} is marked as a prerelease; '
                               'repair it manually')
        print(f'release {tag} is already public; verifying its assets only')
    elif release.get('prerelease'):
        updated = client.request('PATCH', f'repos/{repository}/releases/{release["id"]}',
                                 data={'prerelease': False})
        release = updated or release
        print(f'release {tag}: cleared the prerelease flag on the draft')
    release_id = release['id']

    assets = {asset.get('name'): asset
              for asset in release_assets(client, repository, release_id)}
    unexpected = sorted(name for name in assets if name not in expected)
    if unexpected:
        raise PublishError(f'release {tag} has unexpected assets: ' + ', '.join(unexpected))

    for name, want in expected.items():
        asset = assets.get(name)
        if public and (asset is None or asset.get('state') == 'starter'):
            raise PublishError(f'public release {tag} is missing a complete {name}; '
                               'repair it manually')
        if asset is None:
            upload_asset(client, repository, release, name, want)
            print(f'{name}: uploaded')
        elif asset.get('state') == 'starter':
            client.request('DELETE', f'repos/{repository}/releases/assets/{asset["id"]}')
            upload_asset(client, repository, release, name, want)
            print(f'{name}: replaced-incomplete')
        else:
            conflict = asset_conflict(client, repository, name, asset, want)
            if conflict:
                raise PublishError(conflict + '; refusing to delete a completed asset')
            print(f'{name}: skipped')

    outputs = {'release-id': str(release_id),
               'draft': 'true' if release.get('draft') else 'false'}
    emit(outputs, output)
    return outputs


def publish(client, repository, tag, sha, manifest_path, files_dir, allow_public, output=None,
            summary=None):
    """Check the draft release against the manifest and make it public when allowed."""
    check_repository(repository)
    check_tag(tag)
    sha = check_sha(sha)
    if allow_public not in ('true', 'false'):
        raise PublishError(f'--allow-public must be true or false, got {allow_public!r}')
    manifest = load_release_manifest(manifest_path)
    check_manifest_target(manifest, tag, sha)
    expected = expected_assets(manifest, manifest_path, files_dir)

    release = find_release(client, repository, tag)
    if release is None:
        raise PublishError(f'no release exists for tag {tag}')
    release_id = release['id']
    if release.get('draft'):
        # Pin the sealed commit before touching the draft: never publish a tag that moved.
        existing = resolve_tag_commit(client, repository, tag)
        if existing is None:
            raise PublishError(f'tag {tag} does not exist; run the tag step first')
        if existing.lower() != sha:
            raise PublishError(f'tag {tag} points to {existing}, not {sha}')
    assets = {asset.get('name'): asset
              for asset in release_assets(client, repository, release_id)}

    problems = []
    for name in sorted(name for name in assets if name not in expected):
        problems.append(f'{name}: unexpected asset on the release')
    for name, want in expected.items():
        asset = assets.get(name)
        if asset is None:
            problems.append(f'{name}: missing release asset')
            continue
        conflict = asset_conflict(client, repository, name, asset, want)
        if conflict:
            problems.append(conflict)
    if problems:
        raise PublishError(f'release {tag} does not match the sealed manifest:\n'
                           + '\n'.join(problems))

    if not release.get('draft'):
        print(f'release {tag} is already public')
        public = 'true'
    elif allow_public == 'true':
        if release.get('prerelease'):
            raise PublishError(f'release {tag} is marked as a prerelease; stage must clear it '
                               'before publication')
        updated = client.request('PATCH', f'repos/{repository}/releases/{release_id}',
                                 data={'draft': False})
        public = 'false' if (updated or {}).get('draft') else 'true'
        print(f'published release {tag}')
    else:
        public = 'false'
        print(f'::notice::release {tag} kept as draft; rerun with --allow-public true '
              'when it may go public')

    outputs = {'public': public, 'release-id': str(release_id)}
    emit(outputs, output)
    if summary is not None:
        append_markdown(summary, [
            '## Release publication',
            '',
            '| Field | Value |',
            '| --- | --- |',
            f'| Tag | `{tag}` |',
            f'| Release | {release_id} |',
            f'| Public | {public} |',
            '',
        ])
    return outputs


def verify_public(client, repository, tag, sha, manifest_sha256, download_dir,
                  manifest_only=False):
    """Download the published release and check it against the sealed manifest."""
    check_repository(repository)
    check_tag(tag)
    sha = check_sha(sha)
    manifest_sha256 = (manifest_sha256 or '').lower()
    if not HEX256_RE.fullmatch(manifest_sha256):
        raise PublishError(
            f'manifest sha256 must be 64 hex characters, got {manifest_sha256!r}')

    release = client.request('GET', f'repos/{repository}/releases/tags/{tag}', allow_404=True)
    if release is None:
        raise PublishError(f'release {tag} is not published')
    if release.get('draft'):
        raise PublishError(f'release {tag} is still a draft')
    if release.get('prerelease'):
        raise PublishError(f'release {tag} is marked as a prerelease')

    commit = resolve_tag_commit(client, repository, tag)
    if commit is None:
        raise PublishError(f'tag {tag} does not exist')
    if commit.lower() != sha:
        raise PublishError(f'tag {tag} points to {commit}, not {sha}')

    directory = Path(download_dir)
    directory.mkdir(parents=True, exist_ok=True)
    assets = {asset.get('name'): asset
              for asset in release_assets(client, repository, release['id'])}
    manifest_asset = assets.get(MANIFEST_NAME)
    if manifest_asset is None:
        raise PublishError(f'release {tag} does not publish {MANIFEST_NAME}')
    manifest_path = directory / MANIFEST_NAME
    download_asset(client, repository, manifest_asset, manifest_path)
    digest = sha256_of(manifest_path)
    if digest != manifest_sha256:
        raise PublishError(
            f'{MANIFEST_NAME}: sha256 is {digest}, expected {manifest_sha256}')
    manifest = load_release_manifest(manifest_path)
    check_manifest_target(manifest, tag, sha)

    expected = expected_assets(manifest, manifest_path)
    if not manifest_only:
        names = set(assets)
        missing = sorted(set(expected) - names)
        unexpected = sorted(names - set(expected))
        if missing or unexpected:
            details = []
            if missing:
                details.append('missing: ' + ', '.join(missing))
            if unexpected:
                details.append('unexpected: ' + ', '.join(unexpected))
            raise PublishError(
                f'release {tag} asset set does not match the manifest ({"; ".join(details)})')
        for name, want in expected.items():
            if name == MANIFEST_NAME:
                continue
            path = directory / name
            download_asset(client, repository, assets[name], path)
            size = path.stat().st_size
            if size != want['size']:
                raise PublishError(
                    f'{name}: downloaded size {size} does not match manifest {want["size"]}')
            digest = sha256_of(path)
            if digest != want['sha256']:
                raise PublishError(
                    f'{name}: downloaded sha256 {digest} does not match manifest '
                    f'{want["sha256"]}')

    count = 1 if manifest_only else len(expected)
    print(f'OK release {tag}: {count} assets verified')
    return {'tag': tag, 'assets': count}


def report(client, repository, tag, manifest_path=None, summary=None):
    """Report the publication state; never raises so a reporting job cannot fail a release."""
    try:
        return _report(client, repository, tag, manifest_path, summary)
    except Exception as error:  # noqa: BLE001 - diagnostics must never fail the job
        print(f'::warning::cannot report the state of {tag}: {error}')
        return {'tag': tag, 'state': 'unknown'}


def _report(client, repository, tag, manifest_path, summary):
    warnings = []
    tag_state = 'unknown'
    try:
        tag_state = resolve_tag_commit(client, repository, tag) or 'missing'
    except Exception as error:  # noqa: BLE001 - reported, not raised
        warnings.append(f'tag {tag}: {error}')

    release = None
    release_state = 'unknown'
    try:
        release = find_release(client, repository, tag)
        if release is None:
            release_state = 'missing'
        elif release.get('draft'):
            release_state = 'draft'
        else:
            release_state = 'public'
    except Exception as error:  # noqa: BLE001 - reported, not raised
        warnings.append(f'release {tag}: {error}')

    expected = {}
    if manifest_path is not None:
        try:
            manifest = load_release_manifest(manifest_path)
            expected = expected_assets(manifest, manifest_path)
        except Exception as error:  # noqa: BLE001 - reported, not raised
            warnings.append(f'manifest {manifest_path}: {error}')
    if not expected:
        try:
            names = [name for name, _ in expected_files(tag[1:], tag)] + [MANIFEST_NAME]
            expected = {name: None for name in names}
        except ManifestError as error:
            warnings.append(f'tag {tag}: {error}')

    states = []
    unexpected = []
    if release is not None:
        assets = {}
        try:
            assets = {asset.get('name'): asset
                      for asset in release_assets(client, repository, release['id'])}
        except Exception as error:  # noqa: BLE001 - reported, not raised
            warnings.append(f'assets of {tag}: {error}')
        unexpected = sorted(name for name in assets if name not in expected)
        for name in expected:
            want = expected[name]
            asset = assets.get(name)
            if asset is None:
                states.append((name, 'missing', ''))
            elif asset.get('state') == 'starter':
                states.append((name, 'incomplete', ''))
            elif want is None:
                states.append((name, 'present', ''))
            else:
                try:
                    conflict = asset_conflict(client, repository, name, asset, want)
                except Exception as error:  # noqa: BLE001 - reported, not raised
                    conflict = str(error)
                states.append((name, 'conflict' if conflict else 'match', conflict or ''))
    else:
        states = [(name, 'missing', '') for name in expected]

    release_text = release_state
    if release is not None:
        release_text = f"{release_state} (id {release.get('id')})"
    print(f'release {tag}')
    print(f'tag: {tag_state}')
    print(f'release: {release_text}')
    for name, state, detail in states:
        line = f'asset {name}: {state}'
        print(line + (f' ({detail})' if detail else ''))
    for name in unexpected:
        print(f'unexpected asset: {name}')
    for warning in warnings:
        print(f'::warning::{warning}')

    if summary is not None:
        lines = ['## Release state', '', '| Field | Value |', '| --- | --- |',
                 f'| Tag | `{tag}` |', f'| Tag commit | {tag_state} |',
                 f'| Release | {release_text} |', '', '| Asset | State | Detail |',
                 '| --- | --- | --- |']
        for name, state, detail in states:
            lines.append(f'| `{name}` | {state} | {detail or ""} |')
        for name in unexpected:
            lines.append(f'| `{name}` | unexpected | |')
        for warning in warnings:
            lines.append(f'| warning | | {warning} |')
        lines.append('')
        append_markdown(summary, lines)
    return {'tag': tag, 'tag-commit': tag_state, 'release': release_state}


def build_parser():
    parser = argparse.ArgumentParser(
        description='Publish the sealed VSAG release bundle to GitHub.')
    commands = parser.add_subparsers(dest='command', required=True)

    locate_parser = commands.add_parser(
        'locate', help='find the sealed bundle and publish intent of a release run')
    locate_parser.add_argument('--repository', required=True, metavar='OWNER/REPO')
    locate_parser.add_argument('--ref', required=True)
    locate_parser.add_argument('--role', required=True, action='append')
    locate_parser.add_argument('--run-id', required=True)
    locate_parser.add_argument('--output')
    locate_parser.add_argument('--summary')

    tag_parser = commands.add_parser('tag', help='create the release tag or confirm it')
    tag_parser.add_argument('--repository', required=True, metavar='OWNER/REPO')
    tag_parser.add_argument('--tag', required=True)
    tag_parser.add_argument('--sha', required=True)
    tag_parser.add_argument('--output')

    stage_parser = commands.add_parser(
        'stage', help='create the draft release and reconcile its assets')
    stage_parser.add_argument('--repository', required=True, metavar='OWNER/REPO')
    stage_parser.add_argument('--tag', required=True)
    stage_parser.add_argument('--sha', required=True)
    stage_parser.add_argument('--manifest', required=True)
    stage_parser.add_argument('--files-dir', required=True)
    stage_parser.add_argument('--output')

    publish_parser = commands.add_parser(
        'publish', help='check the draft release and make it public when allowed')
    publish_parser.add_argument('--repository', required=True, metavar='OWNER/REPO')
    publish_parser.add_argument('--tag', required=True)
    publish_parser.add_argument('--sha', required=True)
    publish_parser.add_argument('--manifest', required=True)
    publish_parser.add_argument('--files-dir', required=True)
    publish_parser.add_argument('--allow-public', required=True, choices=['true', 'false'])
    publish_parser.add_argument('--output')
    publish_parser.add_argument('--summary')

    verify_parser = commands.add_parser(
        'verify-public', help='verify the published release against the sealed manifest')
    verify_parser.add_argument('--repository', required=True, metavar='OWNER/REPO')
    verify_parser.add_argument('--tag', required=True)
    verify_parser.add_argument('--sha', required=True)
    verify_parser.add_argument('--manifest-sha256', required=True)
    verify_parser.add_argument('--download-dir', required=True)
    verify_parser.add_argument('--manifest-only', action='store_true')

    report_parser = commands.add_parser(
        'report', help='report the publication state without failing')
    report_parser.add_argument('--repository', required=True, metavar='OWNER/REPO')
    report_parser.add_argument('--tag', required=True)
    report_parser.add_argument('--manifest')
    report_parser.add_argument('--summary')
    return parser


def main(argv=None, client=None, environ=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if client is None:
            client = GitHub(token_from_env(environ), api_url_from_env(environ))
        if args.command == 'locate':
            locate(client, args.repository, args.ref, args.role, args.run_id,
                   output=args.output, summary=args.summary)
        elif args.command == 'tag':
            tag(client, args.repository, args.tag, args.sha, output=args.output)
        elif args.command == 'stage':
            stage(client, args.repository, args.tag, args.sha, args.manifest, args.files_dir,
                  output=args.output)
        elif args.command == 'publish':
            publish(client, args.repository, args.tag, args.sha, args.manifest, args.files_dir,
                    args.allow_public, output=args.output, summary=args.summary)
        elif args.command == 'verify-public':
            verify_public(client, args.repository, args.tag, args.sha, args.manifest_sha256,
                          args.download_dir, manifest_only=args.manifest_only)
        else:
            report(client, args.repository, args.tag, manifest_path=args.manifest,
                   summary=args.summary)
        return 0
    except (PublishError, ManifestError, OSError) as error:
        for line in str(error).splitlines():
            print('::error::' + line, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
