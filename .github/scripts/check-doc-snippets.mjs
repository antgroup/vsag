// Zero-dependency documentation snippet smoke checker.
//
// Scans the canonical user guides (`docs/docs/{en,zh}/src/{guide,scenarios}/*.md`) for fenced
// code blocks and verifies that:
//   - every ```python block parses with the local Python 3 `ast` module, and
//   - every standalone ```cpp program (contains `#include <vsag/vsag.h>` and `int main`) compiles
//     with a C++17 compiler: `-std=c++17 -fsyntax-only -Wall -Wextra -Werror -isystem include`.
//
// C++ fragments without `main()` are reported as skipped. When no C++ compiler (or no Python
// interpreter) is available, the checker prints a clear notice and falls back to structural
// validation (balanced delimiters, required include and entry point) instead of failing.

import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const SCRIPT_PATH = fileURLToPath(import.meta.url);
export const DEFAULT_REPOSITORY_ROOT = path.resolve(path.dirname(SCRIPT_PATH), '../..');

export const SNIPPET_DOC_ROOTS = ['docs/docs/en/src', 'docs/docs/zh/src'];
export const SNIPPET_DOC_DIRS = ['guide', 'scenarios'];
export const CPP_FLAGS = ['-std=c++17', '-fsyntax-only', '-Wall', '-Wextra', '-Werror'];
export const CPP_LANGUAGES = new Set(['cpp', 'c++', 'cc', 'cxx']);
export const PYTHON_LANGUAGES = new Set(['python', 'py', 'python3']);
export const VSAG_INCLUDE_PATTERN = /^\s*#\s*include\s*<vsag\/vsag\.h>/m;
export const MAIN_PATTERN = /\bint\s+main\s*\(/;
export const PYVSAG_IMPORT_PATTERN = /^\s*(?:import\s+pyvsag\b|from\s+pyvsag\s+import\b)/m;
export const DIAGNOSTIC_LINE_LIMIT = 20;
export const SUBPROCESS_TIMEOUT_MS = 120_000;

const PYTHON_AST_SCRIPT = [
    'import ast, json, sys',
    'blocks = json.load(sys.stdin)',
    'errors = []',
    'for block in blocks:',
    '    try:',
    '        ast.parse(block["code"], filename=block["label"])',
    '    except SyntaxError as exc:',
    '        errors.append({"id": block["id"], "line": exc.lineno or 0, "message": exc.msg})',
    'print(json.dumps(errors))'
].join('\n');

function toPosix(relPath) {
    return relPath.split(path.sep).join('/');
}

// Line-based fenced-code parser that honours indentation (fences inside list items) and the
// CommonMark rule that a closing fence uses the same character and at least the same length.
export function extractFencedBlocks(content) {
    const lines = content.split('\n');
    const blocks = [];
    let open = null;
    for (let index = 0; index < lines.length; index += 1) {
        const line = lines[index];
        if (!open) {
            const match = line.match(/^(\s*)(`{3,}|~{3,})\s*([^\s`]*)/);
            if (match) {
                open = {
                    indent: match[1].length,
                    fence: match[2],
                    language: match[3].replace(/^\{|\}$/g, '').split(',')[0].toLowerCase(),
                    startLine: index + 1,
                    body: []
                };
            }
            continue;
        }
        const close = line.match(/^(\s*)(`{3,}|~{3,})\s*$/);
        if (close && close[2][0] === open.fence[0] && close[2].length >= open.fence.length) {
            blocks.push({
                language: open.language,
                startLine: open.startLine,
                // First body line number in the Markdown file.
                bodyLine: open.startLine + 1,
                code: `${open.body.join('\n')}\n`
            });
            open = null;
            continue;
        }
        const stripped = line.slice(0, open.indent).trim() === '' ? line.slice(open.indent) : line;
        open.body.push(stripped);
    }
    return blocks;
}

export function isStandaloneCppProgram(code) {
    return VSAG_INCLUDE_PATTERN.test(code) && MAIN_PATTERN.test(code);
}

export function isPyvsagPythonSnippet(code) {
    return PYVSAG_IMPORT_PATTERN.test(code);
}

// Returns { language, file, startLine, bodyLine, code, kind, importsPyvsag } for every snippet worth checking.
export function collectDocSnippets({ repositoryRoot = DEFAULT_REPOSITORY_ROOT } = {}) {
    const snippets = [];
    for (const root of SNIPPET_DOC_ROOTS) {
        for (const dir of SNIPPET_DOC_DIRS) {
            const absDir = path.join(repositoryRoot, root, dir);
            if (!existsSync(absDir)) {
                continue;
            }
            for (const name of readdirSync(absDir).sort()) {
                if (!name.endsWith('.md')) {
                    continue;
                }
                const relFile = toPosix(path.join(root, dir, name));
                const content = readFileSync(path.join(absDir, name), 'utf8');
                for (const block of extractFencedBlocks(content)) {
                    if (PYTHON_LANGUAGES.has(block.language)) {
                        snippets.push({
                            ...block,
                            file: relFile,
                            kind: 'python',
                            importsPyvsag: isPyvsagPythonSnippet(block.code)
                        });
                    } else if (CPP_LANGUAGES.has(block.language)) {
                        snippets.push({
                            ...block,
                            file: relFile,
                            kind: isStandaloneCppProgram(block.code) ? 'cpp-program' : 'cpp-fragment',
                            importsPyvsag: false
                        });
                    }
                }
            }
        }
    }
    return snippets;
}

// Structural validation used for every C++ program and as the compiler-less fallback: balanced
// (), [], {} outside comments/strings/char literals plus the required include and entry point.
export function checkCppStructure(code) {
    const problems = [];
    if (!VSAG_INCLUDE_PATTERN.test(code)) {
        problems.push('missing #include <vsag/vsag.h>');
    }
    if (!MAIN_PATTERN.test(code)) {
        problems.push('missing int main(...)');
    }
    const pairs = { ')': '(', ']': '[', '}': '{' };
    const stack = [];
    let line = 1;
    for (let i = 0; i < code.length; i += 1) {
        const ch = code[i];
        const next = code[i + 1];
        if (ch === '\n') {
            line += 1;
            continue;
        }
        if (ch === '/' && next === '/') {
            while (i < code.length && code[i] !== '\n') i += 1;
            i -= 1;
            continue;
        }
        if (ch === '/' && next === '*') {
            const end = code.indexOf('*/', i + 2);
            const stop = end === -1 ? code.length : end + 2;
            line += (code.slice(i, stop).match(/\n/g) ?? []).length;
            i = stop - 1;
            continue;
        }
        if (ch === 'R' && next === '"') {
            const open = code.indexOf('(', i);
            const delim = code.slice(i + 2, open);
            const close = code.indexOf(`)${delim}"`, open);
            const stop = close === -1 ? code.length : close + delim.length + 2;
            line += (code.slice(i, stop).match(/\n/g) ?? []).length;
            i = stop - 1;
            continue;
        }
        if (ch === '"' || ch === "'") {
            let j = i + 1;
            while (j < code.length && code[j] !== ch && code[j] !== '\n') {
                j += code[j] === '\\' ? 2 : 1;
            }
            if (code[j] !== ch) {
                problems.push(`unterminated literal at snippet line ${line}`);
            }
            i = j;
            continue;
        }
        if ('([{'.includes(ch)) {
            stack.push({ ch, line });
        } else if (')]}'.includes(ch)) {
            const top = stack.pop();
            if (!top || top.ch !== pairs[ch]) {
                problems.push(`unbalanced '${ch}' at snippet line ${line}`);
                return problems;
            }
        }
    }
    for (const left of stack) {
        problems.push(`unclosed '${left.ch}' opened at snippet line ${left.line}`);
    }
    return problems;
}

function commandWorks(command, args = ['--version']) {
    try {
        const result = spawnSync(command, args, { encoding: 'utf8', timeout: 15000 });
        return result.status === 0;
    } catch {
        return false;
    }
}

// Picks $VSAG_DOC_SNIPPETS_CXX, then $CXX, then clang++, then g++.
export function detectCxxCompiler(env = process.env) {
    const candidates = [env.VSAG_DOC_SNIPPETS_CXX, env.CXX, 'clang++', 'g++'].filter(Boolean);
    for (const candidate of candidates) {
        if (commandWorks(candidate)) {
            return candidate;
        }
    }
    return null;
}

export function detectPython(env = process.env) {
    const candidates = [env.VSAG_DOC_SNIPPETS_PYTHON, 'python3', 'python'].filter(Boolean);
    for (const candidate of candidates) {
        const result = spawnSync(candidate, ['-c', 'import sys; print(sys.version_info[0])'], {
            encoding: 'utf8',
            timeout: 15000
        });
        if (result.status === 0 && result.stdout.trim() === '3') {
            return candidate;
        }
    }
    return null;
}

function snippetLabel(snippet) {
    return `${snippet.file}:${snippet.startLine}`;
}

export function checkPythonSnippets(
    snippets,
    python,
    { timeoutMs = SUBPROCESS_TIMEOUT_MS } = {}
) {
    if (snippets.length === 0) {
        return [];
    }
    const payload = snippets.map((snippet, id) => ({ id, label: snippetLabel(snippet), code: snippet.code }));
    const result = spawnSync(python, ['-c', PYTHON_AST_SCRIPT], {
        input: JSON.stringify(payload),
        encoding: 'utf8',
        maxBuffer: 16 * 1024 * 1024,
        timeout: timeoutMs,
        killSignal: 'SIGKILL'
    });
    if (result.error?.code === 'ETIMEDOUT') {
        return [`python syntax check timed out after ${timeoutMs}ms with ${python}`];
    }
    if (result.status !== 0) {
        return [`python syntax check could not run with ${python}: ${(result.stderr || result.error?.message || '').trim()}`];
    }
    return JSON.parse(result.stdout).map(({ id, line, message }) => {
        const snippet = snippets[id];
        return `${snippet.file}:${snippet.bodyLine + Math.max(line, 1) - 1}: Python snippet (fence at line ${snippet.startLine}) has a syntax error: ${message}`;
    });
}

function rewriteDiagnostics(output, tempFile, snippet) {
    const pattern = new RegExp(`${tempFile.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}:(\\d+)`, 'g');
    const rewritten = output.replace(pattern, (_match, line) => `${snippet.file}:${snippet.bodyLine + Number(line) - 1}`);
    const lines = rewritten.trimEnd().split('\n');
    const head = lines.slice(0, DIAGNOSTIC_LINE_LIMIT);
    if (lines.length > DIAGNOSTIC_LINE_LIMIT) {
        head.push(`... (${lines.length - DIAGNOSTIC_LINE_LIMIT} more diagnostic lines)`);
    }
    return head.map(line => `    ${line}`).join('\n');
}

function compileArgs(includeDir, file) {
    return [...CPP_FLAGS, '-isystem', includeDir, file];
}

function runAsync(command, args, { timeoutMs = SUBPROCESS_TIMEOUT_MS, killGraceMs = 250 } = {}) {
    return new Promise(resolve => {
        const child = spawn(command, args, { stdio: ['ignore', 'pipe', 'pipe'] });
        let output = '';
        let timedOut = false;
        let killTimer = null;
        const timer =
            timeoutMs > 0
                ? setTimeout(() => {
                      timedOut = true;
                      child.kill('SIGTERM');
                      killTimer = setTimeout(() => {
                          child.kill('SIGKILL');
                      }, killGraceMs);
                      killTimer.unref?.();
                  }, timeoutMs)
                : null;
        timer?.unref?.();
        const finish = payload => {
            if (timer !== null) {
                clearTimeout(timer);
            }
            if (killTimer !== null) {
                clearTimeout(killTimer);
            }
            resolve(payload);
        };
        child.stdout.on('data', chunk => {
            output += chunk;
        });
        child.stderr.on('data', chunk => {
            output += chunk;
        });
        child.on('error', error => finish({ status: -1, timedOut, output: error.message }));
        child.on('close', status => finish({ status, timedOut, output }));
    });
}

async function mapWithConcurrency(items, limit, fn) {
    const results = new Array(items.length);
    let next = 0;
    const workers = Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, async () => {
        while (next < items.length) {
            const index = next;
            next += 1;
            results[index] = await fn(items[index], index);
        }
    });
    await Promise.all(workers);
    return results;
}

// Compiles every standalone C++ program in parallel (bounded by CPU count). Temporary files live
// in a private temp directory removed in `finally`.
export async function compileCppSnippets(
    snippets,
    {
        compiler,
        repositoryRoot = DEFAULT_REPOSITORY_ROOT,
        includeDir,
        concurrency,
        timeoutMs = SUBPROCESS_TIMEOUT_MS
    } = {}
) {
    if (snippets.length === 0) {
        return [];
    }
    const resolvedIncludeDir = includeDir ?? path.join(repositoryRoot, 'include');
    const tempDir = mkdtempSync(path.join(os.tmpdir(), 'vsag-doc-snippets-'));
    try {
        const jobs = snippets.map((snippet, index) => {
            const file = path.join(tempDir, `snippet_${String(index).padStart(3, '0')}.cpp`);
            writeFileSync(file, snippet.code, 'utf8');
            return { snippet, file };
        });
        const limit = concurrency ?? Math.max(1, Math.min(8, os.cpus().length));
        const results = await mapWithConcurrency(jobs, limit, ({ file }) =>
            runAsync(compiler, compileArgs(resolvedIncludeDir, file), { timeoutMs })
        );
        const errors = [];
        results.forEach(({ status, timedOut, output }, index) => {
            if (timedOut) {
                const { snippet } = jobs[index];
                errors.push(
                    `${snippetLabel(snippet)}: C++ snippet timed out after ${timeoutMs}ms running \`${compiler} ${CPP_FLAGS.join(' ')} -isystem include\``
                );
            } else if (status !== 0) {
                const { snippet, file } = jobs[index];
                errors.push(
                    `${snippetLabel(snippet)}: C++ snippet failed \`${compiler} ${CPP_FLAGS.join(' ')} -isystem include\`:\n${rewriteDiagnostics(output, file, snippet)}`
                );
            }
        });
        return errors;
    } finally {
        rmSync(tempDir, { recursive: true, force: true });
    }
}

export function compileCppSnippetsSync(
    snippets,
    {
        compiler,
        repositoryRoot = DEFAULT_REPOSITORY_ROOT,
        includeDir,
        timeoutMs = SUBPROCESS_TIMEOUT_MS
    } = {}
) {
    if (snippets.length === 0) {
        return [];
    }
    const resolvedIncludeDir = includeDir ?? path.join(repositoryRoot, 'include');
    const tempDir = mkdtempSync(path.join(os.tmpdir(), 'vsag-doc-snippets-'));
    try {
        const errors = [];
        snippets.forEach((snippet, index) => {
            const file = path.join(tempDir, `snippet_${String(index).padStart(3, '0')}.cpp`);
            writeFileSync(file, snippet.code, 'utf8');
            const res = spawnSync(compiler, compileArgs(resolvedIncludeDir, file), {
                encoding: 'utf8',
                maxBuffer: 16 * 1024 * 1024,
                timeout: timeoutMs,
                killSignal: 'SIGKILL'
            });
            if (res.error?.code === 'ETIMEDOUT') {
                errors.push(
                    `${snippetLabel(snippet)}: C++ snippet timed out after ${timeoutMs}ms running \`${compiler} ${CPP_FLAGS.join(' ')} -isystem include\``
                );
            } else if (res.status !== 0) {
                const output = `${res.stdout ?? ''}${res.stderr ?? ''}${res.error?.message ?? ''}`;
                errors.push(
                    `${snippetLabel(snippet)}: C++ snippet failed \`${compiler} ${CPP_FLAGS.join(' ')} -isystem include\`:\n${rewriteDiagnostics(output, file, snippet)}`
                );
            }
        });
        return errors;
    } finally {
        rmSync(tempDir, { recursive: true, force: true });
    }
}

function prepareDocSnippetCheck(options = {}) {
    const repositoryRoot = options.repositoryRoot ?? DEFAULT_REPOSITORY_ROOT;
    const includeDir = options.includeDir ?? path.join(repositoryRoot, 'include');
    const snippets = collectDocSnippets({ repositoryRoot });
    const python = snippets.filter(snippet => snippet.kind === 'python');
    const pyvsagPython = python.filter(snippet => snippet.importsPyvsag);
    const programs = snippets.filter(snippet => snippet.kind === 'cpp-program');
    const fragments = snippets.filter(snippet => snippet.kind === 'cpp-fragment');
    const errors = [];
    const notices = [];
    const stats = {
        python: python.length,
        pyvsagPython: pyvsagPython.length,
        cppPrograms: programs.length,
        cppFragments: fragments.length,
        compiler: null,
        python3: null
    };

    for (const snippet of programs) {
        for (const problem of checkCppStructure(snippet.code)) {
            errors.push(`${snippetLabel(snippet)}: C++ snippet structure: ${problem}`);
        }
    }

    if (python.length > 0) {
        const interpreter = options.python === undefined ? detectPython() : options.python;
        stats.python3 = interpreter;
        if (interpreter) {
            errors.push(
                ...checkPythonSnippets(python, interpreter, {
                    timeoutMs: options.timeoutMs ?? SUBPROCESS_TIMEOUT_MS
                })
            );
        } else {
            notices.push(
                `No Python 3 interpreter found; skipped syntax validation of ${python.length} Python snippet(s).`
            );
        }
    }

    let compilerToRun = null;
    if (programs.length > 0) {
        const compileEnabled = options.compile ?? true;
        const headerExists = existsSync(path.join(includeDir, 'vsag/vsag.h'));
        const compiler =
            compileEnabled && headerExists
                ? options.compiler === undefined
                    ? detectCxxCompiler()
                    : options.compiler
                : null;
        stats.compiler = compiler;
        if (!compileEnabled) {
            notices.push(
                `C++ compilation disabled; validated structure of ${programs.length} C++ program(s) only.`
            );
        } else if (!headerExists) {
            notices.push(
                `include/vsag/vsag.h not found; validated structure of ${programs.length} C++ program(s) only.`
            );
        } else if (!compiler) {
            notices.push(
                `No C++17 compiler (clang++ or g++) found; validated structure of ${programs.length} C++ program(s) only. Install clang++ or g++ to compile them.`
            );
        } else {
            compilerToRun = compiler;
        }
    }

    return { repositoryRoot, includeDir, programs, compilerToRun, errors, notices, stats };
}

// Runs the full snippet check asynchronously (parallel C++ compiles). Returns { errors, notices, stats }.
export async function checkDocSnippets(options = {}) {
    const state = prepareDocSnippetCheck(options);
    if (state.compilerToRun) {
        state.errors.push(
            ...(await compileCppSnippets(state.programs, {
                compiler: state.compilerToRun,
                repositoryRoot: state.repositoryRoot,
                includeDir: state.includeDir,
                concurrency: options.concurrency,
                timeoutMs: options.timeoutMs ?? SUBPROCESS_TIMEOUT_MS
            }))
        );
    }
    return { errors: state.errors, notices: state.notices, stats: state.stats };
}

// Synchronous variant returning { errors, notices, stats } for callers that cannot await.
export function checkDocSnippetsSync(options = {}) {
    const state = prepareDocSnippetCheck(options);
    if (state.compilerToRun) {
        state.errors.push(
            ...compileCppSnippetsSync(state.programs, {
                compiler: state.compilerToRun,
                repositoryRoot: state.repositoryRoot,
                includeDir: state.includeDir,
                timeoutMs: options.timeoutMs ?? SUBPROCESS_TIMEOUT_MS
            })
        );
    }
    return { errors: state.errors, notices: state.notices, stats: state.stats };
}

function isDirectCliInvocation() {
    if (!process.argv[1] || !existsSync(process.argv[1])) {
        return false;
    }
    try {
        return realpathSync(process.argv[1]) === realpathSync(SCRIPT_PATH);
    } catch {
        return path.resolve(process.argv[1]) === path.resolve(SCRIPT_PATH);
    }
}

export async function main(options = {}) {
    const argv = options.argv ?? process.argv.slice(2);
    const { errors, notices, stats } = await checkDocSnippets({
        compile: !argv.includes('--no-compile'),
        ...options
    });
    for (const notice of notices) {
        console.log(`Notice: ${notice}`);
    }
    if (errors.length > 0) {
        console.error(`Documentation snippet check failed with ${errors.length} error(s):`);
        for (const error of errors) {
            console.error(`- ${error}`);
        }
        process.exitCode = 1;
        return false;
    }
    const compiled = stats.compiler ? `compiled with ${stats.compiler}` : 'structure-checked';
    console.log(
        `Documentation snippets are valid: ${stats.python} Python block(s) parsed${stats.python3 ? ` with ${stats.python3}` : ''}, ${stats.cppPrograms} C++ program(s) ${compiled}, ${stats.cppFragments} C++ fragment(s) skipped.`
    );
    return true;
}

if (isDirectCliInvocation()) {
    await main();
}
