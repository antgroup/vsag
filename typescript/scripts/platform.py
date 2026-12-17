# Copyright 2024-present the vsag project
# Licensed under the Apache License, Version 2.0
"""Stage npm tarballs without mutating the development manifest or publishing."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TARGETS = ('linux-x64-gnu', 'linux-arm64-gnu', 'darwin-arm64')


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def run(*args):
    subprocess.run(args, check=True)


def linux(addon):
    # ldd returns the transitive closure. Leave only the base OS runtime external.
    system = ('libc.', 'libm.', 'libdl.', 'libpthread.', 'librt.', 'libgcc_s.', 'libstdc++.')
    for line in output('ldd', addon).splitlines():
        if '=>' not in line:
            continue
        name, _, path, *_ = line.split()
        if not path.startswith('/'):
            raise RuntimeError(line)
        if not name.startswith(system):
            dest = addon.parent / name
            shutil.copy2(path, dest)
            run('patchelf', '--set-rpath', '$ORIGIN', dest)
    run('patchelf', '--set-rpath', '$ORIGIN', addon)
    run('ldd', addon)


def macos(addon):
    # Resolve Homebrew's absolute and @rpath dependencies before relocation.
    prefixes = [Path(output('brew', '--prefix', pkg)) / 'lib'
                for pkg in ('libomp', 'openblas', 'gcc')]
    pending = [addon]
    while pending:
        binary = pending.pop()
        for line in output('otool', '-L', binary).splitlines()[1:]:
            ref = line.strip().split(' (')[0]
            name = Path(ref).name
            if ref.startswith(('/usr/lib/', '/System/')) or name == binary.name:
                continue
            dest = addon.parent / name
            if not dest.exists():
                source = Path(ref) if ref.startswith('/') else next(
                    path for prefix in prefixes for path in prefix.rglob(name))
                shutil.copyfile(source, dest)
                run('install_name_tool', '-id', '@loader_path/' + name, dest)
                pending.append(dest)
            run('install_name_tool', '-change', ref, '@loader_path/' + name, binary)
        run('codesign', '--force', '--sign', '-', binary)
        run('otool', '-L', binary)


def pack(folder, manifest):
    (folder / 'package.json').write_text(json.dumps(manifest, indent=2) + '\n')
    shutil.copy(ROOT.parent / 'LICENSE', folder)
    run('npm', 'pack', str(folder), '--pack-destination', ROOT / 'build')


def main():
    os.chdir(ROOT)
    meta = json.loads(Path('package.json').read_text())
    version = meta['version']
    system, arch = output('node', '-p', 'process.platform+" "+process.arch').split()
    target = f'{system}-{arch}' + ('-gnu' if system == 'linux' else '')
    if target not in TARGETS or (system == 'linux' and output(
            'node', '-p', 'process.report.getReport().header.glibcVersionRuntime') == 'undefined'):
        raise RuntimeError(f'Unsupported platform: {target}')
    with tempfile.TemporaryDirectory(dir='build') as tmp:
        native = Path(tmp).resolve() / 'native'
        native.mkdir()
        addon = native / 'vsag_node.node'
        shutil.copy('build/Release/vsag_node.node', addon)
        if system == 'linux':
            run('strip', '--strip-unneeded', addon)
            linux(addon)
        else:
            run('strip', '-x', addon)
            macos(addon)
        info = dict(name='@vsag/' + target, version=version, os=[system], cpu=[arch],
                    main=addon.name, license=meta['license'])
        if system == 'linux':
            info['libc'] = ['glibc']
        pack(native, info)
        package = native.parent / 'main'
        shutil.copytree('dist', package / 'dist')
        for key in ('scripts', 'devDependencies'):
            del meta[key]
        meta['optionalDependencies'] = {'@vsag/' + key: version for key in TARGETS}
        pack(package, meta)


if __name__ == '__main__':
    main()
