# Copyright 2024-present the vsag project
# Licensed under the Apache License, Version 2.0
"""Exercise platform staging without requiring native binaries."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


script = Path(__file__).resolve().parents[2] / 'typescript/scripts/platform.py'
spec = importlib.util.spec_from_file_location('node_platform', script)
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


class PackageStaging(unittest.TestCase):
    def test_optional_manifest_fields(self):
        for fields in ({}, {'scripts': {}}, {'devDependencies': {}},
                       {'scripts': {}, 'devDependencies': {}}):
            result = stage.package_manifest(dict(version='1.0.0', **fields))
            self.assertEqual(set(result), {'version', 'optionalDependencies'})
            self.assertEqual(result['optionalDependencies']['@vsag/linux-x64-gnu'], '1.0.0')

    def test_runtime_symbols(self):
        with patch.object(stage, 'output', side_effect=[
                '*UND* (GLIBC_2.9) a\n*UND* (GLIBCXX_3.4.32) b',
                '*UND* (GLIBC_2.39) c\n.text GLIBC_2.40 d\n*UND* (CXXABI_1.3.9) e']):
            self.assertEqual(stage.runtime_versions(['addon', 'dependency']),
                             {'GLIBC': '2.39', 'GLIBCXX': '3.4.32', 'CXXABI': '1.3.9'})

    def test_dependency_exceeds_baseline(self):
        with patch.object(stage, 'output', side_effect=['', '*UND* (GLIBC_2.40) f']):
            with self.assertRaisesRegex(RuntimeError, 'libbad.so requires GLIBC_2.40'):
                stage.runtime_versions([Path('addon'), Path('libbad.so')])


class MacOSStaging(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addon = self.root / 'vsag_node.node'
        self.addon.touch()

    def output(self, tool, option, arg):
        if tool == 'brew':
            if arg == 'gcc':
                raise subprocess.CalledProcessError(1, [tool, option, arg])
            return str(self.root / arg)
        self.assertEqual((tool, option), ('otool', '-L'))
        return f'{arg}:\n\t@rpath/libomp.dylib (compatibility version 1.0.0)'

    def test_optional_kegs(self):
        lib = self.root / 'libomp/lib/libomp.dylib'
        lib.parent.mkdir(parents=True)
        lib.write_bytes(b'library')
        with patch.object(stage, 'output', self.output), patch.object(stage, 'run') as run:
            stage.macos(self.addon)
        self.assertEqual((self.root / lib.name).read_bytes(), lib.read_bytes())
        run.assert_any_call('install_name_tool', '-change', '@rpath/libomp.dylib',
                            '@loader_path/libomp.dylib', self.addon)

    def test_missing_dependency(self):
        with patch.object(stage, 'output', self.output), self.assertRaises(RuntimeError) as error:
            stage.macos(self.addon)
        self.assertEqual(str(error.exception),
                         f'cannot resolve @rpath/libomp.dylib while staging {self.addon}')


if __name__ == '__main__':
    unittest.main()
