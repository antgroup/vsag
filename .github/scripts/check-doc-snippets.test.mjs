import assert from 'node:assert/strict';
import { chmodSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

import {
    DEFAULT_REPOSITORY_ROOT,
    checkCppStructure,
    checkDocSnippets,
    checkDocSnippetsSync,
    collectDocSnippets,
    detectCxxCompiler,
    detectPython,
    extractFencedBlocks,
    isPyvsagPythonSnippet,
    isStandaloneCppProgram
} from './check-doc-snippets.mjs';

const REAL_INCLUDE_DIR = path.join(DEFAULT_REPOSITORY_ROOT, 'include');

async function withTempDir(fn) {
    const tempDir = mkdtempSync(path.join(os.tmpdir(), 'vsag-doc-snippets-test-'));
    try {
        return await fn(tempDir);
    } finally {
        rmSync(tempDir, { recursive: true, force: true });
    }
}

function writeFile(rootDir, relPath, content) {
    const absPath = path.join(rootDir, relPath);
    mkdirSync(path.dirname(absPath), { recursive: true });
    writeFileSync(absPath, content, 'utf8');
}

describe('check-doc-snippets live repository validation', () => {
    it('parses every Python snippet and compiles every standalone C++17 main() snippet in guide/ and scenarios/', async () => {
        const compiler = detectCxxCompiler();
        const python = detectPython();

        const result = await checkDocSnippets();
        assert.deepEqual(result.errors, []);
        if (compiler && python) {
            assert.deepEqual(result.notices, []);
        }
        assert.ok(result.stats.python >= 20, `expected >=20 python blocks, got ${result.stats.python}`);
        assert.ok(
            result.stats.pyvsagPython >= 16,
            `expected >=16 pyvsag python blocks, got ${result.stats.pyvsagPython}`
        );
        assert.ok(
            result.stats.cppPrograms >= 20,
            `expected >=20 standalone C++ programs, got ${result.stats.cppPrograms}`
        );
        assert.equal(result.stats.compiler, compiler);
        assert.equal(result.stats.python3, python);
    });

    it('discovers both English and Chinese guide/scenarios snippets symmetrically', () => {
        const snippets = collectDocSnippets();
        const enPrograms = snippets.filter(s => s.kind === 'cpp-program' && s.file.includes('/en/'));
        const zhPrograms = snippets.filter(s => s.kind === 'cpp-program' && s.file.includes('/zh/'));
        assert.ok(enPrograms.length > 0);
        assert.equal(enPrograms.length, zhPrograms.length);
    });
});

describe('check-doc-snippets error and fallback handling', () => {
    it('flags Python syntax errors with exact Markdown line numbers', async () => {
        await withTempDir(async root => {
            writeFile(
                root,
                'docs/docs/en/src/guide/quickstart.md',
                [
                    '# Quickstart',
                    '',
                    '```python',
                    'import pyvsag',
                    'def broken(:',
                    '    pass',
                    '```',
                    ''
                ].join('\n')
            );
            const result = await checkDocSnippets({ repositoryRoot: root });
            assert.equal(result.errors.length, 1, result.errors.join('\n'));
            assert.match(result.errors[0], /docs\/docs\/en\/src\/guide\/quickstart\.md:5: Python snippet/);
        });
    });

    it(
        'compiles valid C++17 programs against include/vsag/vsag.h and rejects broken APIs or warnings',
        { skip: !detectCxxCompiler() && 'no C++17 compiler available in environment' },
        async () => {

        await withTempDir(async root => {
            writeFile(
                root,
                'docs/docs/en/src/guide/quickstart.md',
                [
                    '# Quickstart',
                    '',
                    '```cpp',
                    '#include <vsag/vsag.h>',
                    '',
                    'int main() {',
                    '    auto v = vsag::version();',
                    '    return v.empty() ? 1 : 0;',
                    '}',
                    '```',
                    '',
                    '```cpp',
                    '// Fragment without main(): skipped, not compiled standalone',
                    '#include <vsag/vsag.h>',
                    'auto partial = vsag::version();',
                    '```',
                    ''
                ].join('\n')
            );

            const okResult = await checkDocSnippets({
                repositoryRoot: root,
                includeDir: REAL_INCLUDE_DIR
            });
            assert.deepEqual(okResult.errors, []);
            assert.equal(okResult.stats.cppPrograms, 1);
            assert.equal(okResult.stats.cppFragments, 1);

            writeFile(
                root,
                'docs/docs/en/src/scenarios/dense_search.md',
                [
                    '# Dense Search',
                    '',
                    '```cpp',
                    '#include <vsag/vsag.h>',
                    '',
                    'int main() {',
                    '    int unused_var = vsag::NonExistentApiCall();',
                    '    return 0;',
                    '}',
                    '```',
                    ''
                ].join('\n')
            );

            const beforeTmp = new Set(
                readdirSync(os.tmpdir()).filter(name => name.startsWith('vsag-doc-snippets-'))
            );
            const badResult = await checkDocSnippets({
                repositoryRoot: root,
                includeDir: REAL_INCLUDE_DIR
            });
            const afterTmp = readdirSync(os.tmpdir()).filter(
                name => name.startsWith('vsag-doc-snippets-') && !beforeTmp.has(name)
            );
            assert.deepEqual(afterTmp, [], 'temporary C++ snippet directory must be cleaned up in finally');
            assert.equal(badResult.errors.length, 1, badResult.errors.join('\n'));
            assert.match(
                badResult.errors[0],
                /docs\/docs\/en\/src\/scenarios\/dense_search\.md:3: C\+\+ snippet failed/
            );
            assert.match(
                badResult.errors[0],
                /docs\/docs\/en\/src\/scenarios\/dense_search\.md:7:/
            );

            const syncResult = checkDocSnippetsSync({
                repositoryRoot: root,
                includeDir: REAL_INCLUDE_DIR
            });
            assert.equal(syncResult.errors.length, 1);
        });
    });

    it('falls back to structural validation and logs a notice when no C++ compiler is available', async () => {
        await withTempDir(async root => {
            writeFile(root, 'include/vsag/vsag.h', '#pragma once\n');
            writeFile(
                root,
                'docs/docs/en/src/guide/quickstart.md',
                [
                    '# Quickstart',
                    '',
                    '```cpp',
                    '#include <vsag/vsag.h>',
                    'int main() {',
                    '    const char* raw = R"({\"unbalanced_in_raw_string\": \"{\"})";',
                    '    (void)raw;',
                    '    return 0;',
                    '}',
                    '```',
                    ''
                ].join('\n')
            );

            const okFallback = await checkDocSnippets({
                repositoryRoot: root,
                compiler: null
            });
            assert.deepEqual(okFallback.errors, []);
            assert.equal(okFallback.notices.length, 1);
            assert.match(okFallback.notices[0], /No C\+\+17 compiler/);

            writeFile(
                root,
                'docs/docs/en/src/guide/broken.md',
                [
                    '# Broken',
                    '',
                    '```cpp',
                    '#include <vsag/vsag.h>',
                    'int main() {',
                    '    if (true) {',
                    '    return 0;',
                    '}',
                    '```',
                    ''
                ].join('\n')
            );
            const badFallback = await checkDocSnippets({
                repositoryRoot: root,
                compiler: null
            });
            assert.equal(badFallback.errors.length, 1);
            assert.match(badFallback.errors[0], /unclosed '\{'/);
        });
    });

    it('terminates hung compiler and Python subprocesses and reports timeouts', async () => {
        await withTempDir(async root => {
            writeFile(root, 'include/vsag/vsag.h', '#pragma once\n');
            writeFile(
                root,
                'docs/docs/en/src/guide/quickstart.md',
                [
                    '# Quickstart',
                    '',
                    '```cpp',
                    '#include <vsag/vsag.h>',
                    'int main() { return 0; }',
                    '```',
                    '',
                    '```python',
                    'import pyvsag',
                    'print(1)',
                    '```',
                    ''
                ].join('\n')
            );
            const slowScript = path.join(root, 'slow-ignore-term.sh');
            writeFileSync(
                slowScript,
                `#!/bin/sh\nexec ${JSON.stringify(process.execPath)} -e "process.on('SIGTERM', () => {}); setTimeout(() => {}, 10000);"\n`,
                'utf8'
            );
            chmodSync(slowScript, 0o755);

            const asyncStart = Date.now();
            const asyncResult = await checkDocSnippets({
                repositoryRoot: root,
                compiler: slowScript,
                python: null,
                timeoutMs: 120
            });
            assert.equal(asyncResult.errors.length, 1);
            assert.match(asyncResult.errors[0], /C\+\+ snippet timed out after 120ms/);
            assert.ok(Date.now() - asyncStart < 2000);

            const syncStart = Date.now();
            const syncResult = checkDocSnippetsSync({
                repositoryRoot: root,
                compiler: slowScript,
                python: null,
                timeoutMs: 120
            });
            assert.equal(syncResult.errors.length, 1);
            assert.match(syncResult.errors[0], /C\+\+ snippet timed out after 120ms/);
            assert.ok(Date.now() - syncStart < 2000);

            const pyStart = Date.now();
            const pyTimeoutResult = checkDocSnippetsSync({
                repositoryRoot: root,
                compile: false,
                python: slowScript,
                timeoutMs: 120
            });
            assert.equal(pyTimeoutResult.errors.length, 1);
            assert.match(pyTimeoutResult.errors[0], /python syntax check timed out after 120ms/);
            assert.ok(Date.now() - pyStart < 2000);
        });
    });
});

describe('check-doc-snippets fence and classifier helpers', () => {
    it('extracts indented and tilde fences and classifies standalone C++ and pyvsag blocks', () => {
        const md = [
            '1. Indented:',
            '   ```python',
            '   import pyvsag',
            '   print(1)',
            '   ```',
            '~~~cpp',
            '#include <vsag/vsag.h>',
            'int main() { return 0; }',
            '~~~'
        ].join('\n');
        const blocks = extractFencedBlocks(md);
        assert.equal(blocks.length, 2);
        assert.equal(blocks[0].language, 'python');
        assert.equal(isPyvsagPythonSnippet(blocks[0].code), true);
        assert.equal(blocks[1].language, 'cpp');
        assert.equal(isStandaloneCppProgram(blocks[1].code), true);
        assert.deepEqual(checkCppStructure(blocks[1].code), []);
    });
});
