# Copyright 2024-present the vsag project
# Licensed under the Apache License, Version 2.0
"""Install the real npm tarballs by name from an ephemeral, read-only registry."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
from urllib.parse import unquote


packages = {}
archives = {}
for filename in sys.argv[1:]:
    path = Path(filename).resolve()
    with tarfile.open(path) as archive:
        meta = json.load(archive.extractfile('package/package.json'))
    packages[meta['name']] = (meta, path)
    archives[path.name] = path


class Registry(BaseHTTPRequestHandler):
    def do_GET(self):
        key = unquote(self.path[1:])
        if key in packages:
            manifest, path = packages[key]
            version = manifest['version']
            dist = {'tarball': f'{url}/{path.name}',
                    'shasum': hashlib.sha1(path.read_bytes()).hexdigest()}
            data = json.dumps({'name': key, 'dist-tags': {'latest': version},
                               'versions': {version: dict(manifest, dist=dist)}}).encode()
        elif key in archives:
            data = archives[key].read_bytes()
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type', 'application/json' if key in packages else 'application/octet-stream')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


here = Path(__file__).resolve().parent
with ThreadingHTTPServer(('127.0.0.1', 0), Registry) as server, tempfile.TemporaryDirectory() as tmp:
    url = f'http://127.0.0.1:{server.server_port}'
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.chdir(tmp)
    for var in ('LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH', 'NODE_PATH', 'VSAG_NODE_PACKAGE'):
        os.environ.pop(var, None)
    Path('package.json').write_text('{"private":true}')
    subprocess.run(['npm', 'install', 'vsag', '--registry', url, '--cache', './cache',
                    '--no-fund', '--no-audit', '--ignore-scripts'], check=True)
    server.shutdown()
    subprocess.run(['npm', 'ls'], check=True)
    subprocess.run(['node', here / 'test_package.js'], check=True)
    shutil.copy(here / '103_index_hgraph.ts', '.')
    subprocess.run(['node', here / 'typescript/bin/tsc', '--strict', '--target', 'ES2020',
                    '--module', 'commonjs', '103_index_hgraph.ts'], check=True)
    subprocess.run(['node', '103_index_hgraph.js'], check=True)
    # Exercise the installed loader in fresh processes without a cached addon.
    native, = Path('node_modules/@vsag').glob('*/vsag_node.node')
    native.write_bytes(b'not a native addon')
    broken = subprocess.run(['node', '-e', 'require("vsag")'], text=True, capture_output=True)
    if not broken.returncode or 'ERR_DLOPEN_FAILED' not in broken.stderr or '--include=optional' in broken.stderr:
        raise RuntimeError(f'Unexpected native load diagnostic: {broken.stderr}')
    manifest = native.with_name('package.json')
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), version='0.0.0-test')))
    mismatch = subprocess.run(['node', '-e', 'require("vsag")'], text=True, capture_output=True)
    if not mismatch.returncode or 'version mismatch' not in mismatch.stderr or '--include=optional' in mismatch.stderr:
        raise RuntimeError(f'Unexpected version diagnostic: {mismatch.stderr}')
    Path('node_modules/@vsag').rename('unavailable')
    missing = subprocess.run(['node', '-e', 'require("vsag")'], text=True, capture_output=True)
    if not missing.returncode or '--include=optional' not in missing.stderr:
        raise RuntimeError('Missing platform dependency did not produce installation guidance')
