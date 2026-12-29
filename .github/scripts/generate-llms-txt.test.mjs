import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import {
    DEFAULT_REPOSITORY_ROOT,
    LLMS_CORE_TXT_REL_PATH,
    LLMS_CORE_TXT_URL,
    LLMS_TXT_REL_PATH,
    LLMS_TXT_URL,
    checkLlmsBundles,
    extractFirstSentence,
    extractTier2Excerpt,
    formatTierTag,
    generateLlmsBundles,
    parseSummaryParts,
    stripDocMetadataComment,
    stripTier3Sections,
    writeLlmsBundles
} from './generate-llms-txt.mjs';

const TEST_DIR = path.dirname(fileURLToPath(import.meta.url));
const GENERATOR_SCRIPT = path.join(TEST_DIR, 'generate-llms-txt.mjs');

function withTempRepo(fn) {
    const repoRoot = mkdtempSync(path.join(os.tmpdir(), 'vsag-llms-txt-test-'));
    try {
        return fn(repoRoot);
    } finally {
        rmSync(repoRoot, { recursive: true, force: true });
    }
}

function writeRepoFile(repoRoot, relativePath, content) {
    const fullPath = path.join(repoRoot, relativePath);
    mkdirSync(path.dirname(fullPath), { recursive: true });
    writeFileSync(fullPath, content, 'utf8');
}

function docHeader({ tier = '1', category = 'guide', status = 'recommended', languages = 'cpp, python' } = {}) {
    const lines = [
        '<!-- vsag-doc',
        `tier: ${tier}`,
        `category: ${category}`,
        `status: ${status}`
    ];
    if (languages) {
        lines.push(`languages: ${languages}`);
    }
    lines.push('-->');
    return lines.join('\n');
}

describe('parseSummaryParts', () => {
    it('parses 5 parts and tracks nested parent entries', () => {
        const summary = [
            '# Summary',
            '',
            '# Start Here',
            '',
            '- [Overview](README.md)',
            '- [Quickstart](guide/quickstart.md)',
            '',
            '# Reference Manual',
            '',
            '- [Indexes](indexes/README.md)',
            '  - [HGraph](indexes/hgraph.md)',
            '  - [SINDI (Legacy)](indexes/sindi.md)',
            '',
            '# Contributing and Project',
            '',
            '- [Building](development/building.md)'
        ].join('\n');

        const parts = parseSummaryParts(summary);
        assert.equal(parts.length, 3);
        assert.equal(parts[0].title, 'Start Here');
        assert.equal(parts[0].entries.length, 2);
        assert.equal(parts[1].title, 'Reference Manual');
        assert.equal(parts[1].entries[1].relPath, 'indexes/hgraph.md');
        assert.equal(parts[1].entries[1].parentRelPath, 'indexes/README.md');
        assert.equal(parts[2].title, 'Contributing and Project');
    });
});

describe('stripDocMetadataComment and stripTier3Sections', () => {
    it('removes top-of-file vsag-doc comment and trailing Tier 3 H2/H3 sections without touching later H2s', () => {
        const page = [
            docHeader({ tier: '1', category: 'quantizer', status: 'recommended' }),
            '',
            '# Scalar Quantization (SQ8)',
            '',
            '`sq8` maps coordinates to 8-bit integers.',
            '',
            '## Parameters',
            '',
            '| Parameter | Default |',
            '| --- | --- |',
            '| `sq8` | enabled |',
            '',
            '## Experimental and legacy variants (Tier 3)',
            '',
            '### Per-dimension SQ4 (`sq4`) `[Experimental]`',
            '',
            '```json',
            '{"base_quantization_type": "sq4"}',
            '```',
            '',
            '## Related pages',
            '',
            '- [FP16](fp16_bf16.md)'
        ].join('\n');

        const stripped = stripTier3Sections(stripDocMetadataComment(page));
        assert.doesNotMatch(stripped, /vsag-doc/);
        assert.doesNotMatch(stripped, /Experimental and legacy variants/);
        assert.doesNotMatch(stripped, /"sq4"/);
        assert.match(stripped, /## Parameters/);
        assert.match(stripped, /## Related pages/);
    });

    it('ignores headings inside fenced code blocks when stripping Tier 3 sections', () => {
        const page = [
            '# Quickstart',
            '',
            '```python',
            '## Experimental comment inside code',
            'print("keep me")',
            '```',
            '',
            '## Experimental and advanced parameters (Tier 3)',
            '',
            'Drop this trailing section.'
        ].join('\n');

        const stripped = stripTier3Sections(page);
        assert.match(stripped, /print\("keep me"\)/);
        assert.doesNotMatch(stripped, /Drop this trailing section/);
    });
});

describe('extractFirstSentence and extractTier2Excerpt', () => {
    it('extracts clean first sentence across HTML anchors, decimals, and Markdown links', () => {
        const page = [
            docHeader({ tier: '1', category: 'api', status: 'recommended', languages: 'cpp' }),
            '',
            '<a id="api-reference"></a>',
            '',
            '# C++ API Reference',
            '',
            'VSAG v1.0.0 supports Node.js 16+ and [Python (`pyvsag`)](../guide/pyvsag.md) bindings. Second sentence here.'
        ].join('\n');

        assert.equal(
            extractFirstSentence(page),
            'VSAG v1.0.0 supports Node.js 16+ and Python (`pyvsag`) bindings.'
        );
    });

    it('keeps Capability Card, When to choose, and Quick start while omitting deep Tier 2 sections', () => {
        const tier2Page = [
            docHeader({ tier: '2', category: 'index', status: 'specialized' }),
            '',
            '# LazyHGraph',
            '',
            'LazyHGraph starts flat and promotes to HGraph.',
            '',
            '| Capability | Value |',
            '| --- | --- |',
            '| Factory name | `"lazy_hgraph"` |',
            '',
            '## When to choose',
            '',
            '- Choose LazyHGraph for small growing tables.',
            '',
            '## Quick start',
            '',
            '```json',
            '{"dtype": "float32"}',
            '```',
            '',
            '## Build parameters',
            '',
            'Detailed build table omitted from Tier 2 core excerpt.',
            '',
            '## Experimental and advanced parameters (Tier 3)',
            '',
            'Experimental knob omitted.'
        ].join('\n');

        const excerpt = extractTier2Excerpt(tier2Page, 'indexes/lazy_hgraph.md');
        assert.match(excerpt, /\| Factory name \| `"lazy_hgraph"` \|/);
        assert.match(excerpt, /## When to choose/);
        assert.match(excerpt, /## Quick start/);
        assert.doesNotMatch(excerpt, /## Build parameters/);
        assert.doesNotMatch(excerpt, /Experimental knob omitted/);
        assert.match(excerpt, /https:\/\/vsag\.io\/docs\/en\/indexes\/lazy_hgraph\.md/);
    });
});

describe('formatTierTag', () => {
    it('maps project pages to [Part 5 - Project] and specialized Tier 3 guides to [Tier 3 - Specialized]', () => {
        assert.equal(
            formatTierTag({
                tier: '3',
                category: 'project',
                status: 'specialized',
                isContributingPart: true
            }),
            '[Part 5 - Project]'
        );
        assert.equal(
            formatTierTag({
                tier: '3',
                category: 'guide',
                status: 'specialized',
                isContributingPart: false
            }),
            '[Tier 3 - Specialized]'
        );
        assert.equal(
            formatTierTag({
                tier: '3',
                category: 'index',
                status: 'legacy',
                isContributingPart: false
            }),
            '[Tier 3 - Legacy]'
        );
        assert.equal(
            formatTierTag({
                tier: '3',
                category: 'index',
                status: 'experimental',
                isContributingPart: false
            }),
            '[Tier 3 - Experimental]'
        );
    });
});

describe('synthetic repository generation and --check mode', () => {
    it('formats llms.txt and llms-core.txt deterministically and enforces --check freshness', () => {
        withTempRepo(repoRoot => {
            writeRepoFile(
                repoRoot,
                'docs/docs/en/src/SUMMARY.md',
                [
                    '# Summary',
                    '',
                    '# Start Here',
                    '',
                    '- [Overview](README.md)',
                    '',
                    '# Reference Manual',
                    '',
                    '- [HGraph](indexes/hgraph.md)',
                    '- [LazyHGraph](indexes/lazy_hgraph.md)',
                    '- [SINDI (Legacy)](indexes/sindi.md)',
                    '',
                    '# Contributing and Project',
                    '',
                    '- [Building](development/building.md)'
                ].join('\n')
            );

            writeRepoFile(
                repoRoot,
                'docs/docs/en/src/README.md',
                `${docHeader({ tier: '1', category: 'guide', status: 'recommended' })}\n\n# Overview\n\nVSAG overview summary.\n`
            );
            writeRepoFile(
                repoRoot,
                'docs/docs/en/src/indexes/hgraph.md',
                [
                    docHeader({ tier: '1', category: 'index', status: 'recommended' }),
                    '',
                    '# HGraph',
                    '',
                    'HGraph is the default dense graph index.',
                    '',
                    '## Build parameters',
                    '',
                    'Core HGraph parameters.',
                    '',
                    '## Experimental and advanced parameters (Tier 3)',
                    '',
                    'Secret pipnn experimental section.'
                ].join('\n')
            );
            writeRepoFile(
                repoRoot,
                'docs/docs/en/src/indexes/lazy_hgraph.md',
                [
                    docHeader({ tier: '2', category: 'index', status: 'specialized' }),
                    '',
                    '# LazyHGraph',
                    '',
                    'LazyHGraph adapts from flat scan to HGraph.',
                    '',
                    '| Capability | Value |',
                    '| --- | --- |',
                    '| Factory | `"lazy_hgraph"` |',
                    '',
                    '## When to choose',
                    '',
                    '- Small collections.',
                    '',
                    '## Quick start',
                    '',
                    'Quick start snippet.',
                    '',
                    '## How it works',
                    '',
                    'Internal architecture prose.'
                ].join('\n')
            );
            writeRepoFile(
                repoRoot,
                'docs/docs/en/src/indexes/sindi.md',
                `${docHeader({ tier: '3', category: 'index', status: 'legacy' })}\n\n# SINDI (Legacy)\n\nLegacy sparse index.\n`
            );
            writeRepoFile(
                repoRoot,
                'docs/docs/en/src/development/building.md',
                '# Building\n\nCompile VSAG from source with CMake.\n'
            );

            // Missing files initially fail checkLlmsBundles.
            const missingErrors = checkLlmsBundles({ repositoryRoot: repoRoot });
            assert.equal(missingErrors.length, 2);

            const written = writeLlmsBundles({ repositoryRoot: repoRoot });
            assert.deepEqual(written.errors, []);

            // llms.txt checks
            assert.match(written.llmsTxt, /^# VSAG\n\n> /);
            assert.match(written.llmsTxt, /https:\/\/vsag\.io\/llms-core\.txt/);
            assert.match(written.llmsTxt, /https:\/\/vsag\.io\/docs\/schemas\//);
            assert.match(
                written.llmsTxt,
                /- \[Overview\]\(https:\/\/vsag\.io\/docs\/en\/README\.md\): \[Tier 1 - Recommended\] VSAG overview summary\./
            );
            assert.match(
                written.llmsTxt,
                /- \[LazyHGraph\]\(https:\/\/vsag\.io\/docs\/en\/indexes\/lazy_hgraph\.md\): \[Tier 2 - Specialized\] LazyHGraph adapts from flat scan to HGraph\./
            );
            assert.match(written.llmsTxt, /## Optional/);
            assert.match(
                written.llmsTxt,
                /- \[SINDI \(Legacy\)\]\(https:\/\/vsag\.io\/docs\/en\/indexes\/sindi\.md\): \[Tier 3 - Legacy\] Legacy sparse index\./
            );
            assert.match(
                written.llmsTxt,
                /- \[Building\]\(https:\/\/vsag\.io\/docs\/en\/development\/building\.md\): \[Part 5 - Project\] Compile VSAG from source with CMake\./
            );

            // llms-core.txt checks
            assert.doesNotMatch(written.llmsCoreTxt, /<!--\s*vsag-doc/);
            assert.match(written.llmsCoreTxt, /Core HGraph parameters\./);
            assert.doesNotMatch(written.llmsCoreTxt, /Secret pipnn experimental section\./);
            assert.match(written.llmsCoreTxt, /Quick start snippet\./);
            assert.doesNotMatch(written.llmsCoreTxt, /Internal architecture prose\./);
            assert.doesNotMatch(written.llmsCoreTxt, /Legacy sparse index\./);
            assert.doesNotMatch(written.llmsCoreTxt, /Compile VSAG from source with CMake\./);

            // Freshness check passes right after write.
            assert.deepEqual(checkLlmsBundles({ repositoryRoot: repoRoot }), []);

            // CLI --check exits 0 when up-to-date and non-zero when drifted.
            execFileSync(process.execPath, [GENERATOR_SCRIPT, '--check', '--root', repoRoot], {
                stdio: 'pipe'
            });
            writeRepoFile(repoRoot, LLMS_TXT_REL_PATH, `${written.llmsTxt}\nextra drift\n`);
            const driftErrors = checkLlmsBundles({ repositoryRoot: repoRoot });
            assert.equal(driftErrors.length, 1);
            assert.match(driftErrors[0], /docs\/landing\/llms\.txt: out of sync/);
            assert.throws(
                () =>
                    execFileSync(
                        process.execPath,
                        [GENERATOR_SCRIPT, '--check', '--root', repoRoot],
                        { stdio: 'pipe' }
                    ),
                /Command failed/
            );
        });
    });
});

describe('live repository SUMMARY.md contract', () => {
    it('covers all 5 SUMMARY.md parts in llms.txt and excludes all Tier 3 and Part 5 pages from llms-core.txt', () => {
        const result = generateLlmsBundles({ repositoryRoot: DEFAULT_REPOSITORY_ROOT });
        assert.deepEqual(result.errors, []);
        assert.ok(result.entries.length >= 60);

        for (const section of [
            '## Start Here',
            '## Scenario Guides',
            '## Selection, Tuning, and Production',
            '## Reference Manual',
            '## Optional'
        ]) {
            assert.ok(result.llmsTxt.includes(section), `Expected ${section} in llms.txt`);
        }

        const excludedPages = [
            'indexes/sindi.md',
            'indexes/adaptive_pruning.md',
            'indexes/hgraph_mci_companion.md',
            'indexes/enhance_graph.md',
            'indexes/rpt_partition.md',
            'development/lite_first.md',
            'resources/autotune_api_v1.md',
            'resources/release_notes/v1.1.md',
            'development/building.md',
            'development/contributing.md',
            'misc/contributors.md'
        ];

        for (const excluded of excludedPages) {
            const rawUrl = `https://vsag.io/docs/en/${excluded}`;
            assert.ok(result.llmsTxt.includes(rawUrl), `Expected ${rawUrl} in llms.txt ## Optional`);
            assert.ok(
                !result.llmsCoreTxt.includes(`Source: ${rawUrl}`),
                `Expected ${excluded} to be excluded from llms-core.txt`
            );
        }

        for (const pruned of ['development/lite_rabitq_design.md', 'resources/roadmap_2025.md']) {
            assert.ok(!result.llmsTxt.includes(pruned), `Expected pruned ${pruned} out of llms.txt`);
            assert.ok(
                !result.llmsCoreTxt.includes(pruned),
                `Expected pruned ${pruned} out of llms-core.txt`
            );
        }

        assert.doesNotMatch(result.llmsCoreTxt, /<!--\s*vsag-doc/);
        assert.doesNotMatch(result.llmsCoreTxt, /^## Experimental .*\(Tier 3\)/m);
        assert.match(result.llmsCoreTxt, /^## Using VSAG with AI assistants$/m);

        for (const projectPage of [
            'development/building.md',
            'development/contributing.md',
            'resources/release_notes/v1.1.md',
            'misc/contributors.md'
        ]) {
            assert.match(
                result.llmsTxt,
                new RegExp(
                    `\\(https://vsag\\.io/docs/en/${projectPage.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\): \\[Part 5 - Project\\]`
                ),
                `Expected ${projectPage} to carry [Part 5 - Project] in llms.txt`
            );
        }
        assert.match(
            result.llmsTxt,
            /\(https:\/\/vsag\.io\/docs\/en\/resources\/autotune_api_v1\.md\): \[Tier 3 - Specialized\]/
        );
        assert.match(
            result.llmsTxt,
            /\(https:\/\/vsag\.io\/docs\/en\/resources\/faq\.md\): \[Tier 2 - Specialized\]/
        );
        assert.match(
            result.llmsTxt,
            /\(https:\/\/vsag\.io\/docs\/en\/development\/contributing\.md\): \[Part 5 - Project\] Thank you for contributing to VSAG — this guide covers how to report issues/
        );
    });
});

describe('synced theme/head.hbs Copy Markdown toolbar button', () => {
    const HEAD_HBS_REL_PATHS = [
        'docs/docs/en/theme/head.hbs',
        'docs/docs/zh/theme/head.hbs',
        'docs/blog/en/theme/head.hbs',
        'docs/blog/zh/theme/head.hbs'
    ];

    it('keeps all 4 head.hbs files byte-for-byte identical with valid inline script syntax', () => {
        const contents = HEAD_HBS_REL_PATHS.map(relPath =>
            readFileSync(path.join(DEFAULT_REPOSITORY_ROOT, relPath), 'utf8')
        );
        for (let i = 1; i < contents.length; i += 1) {
            assert.equal(
                contents[i],
                contents[0],
                `Expected ${HEAD_HBS_REL_PATHS[i]} to match ${HEAD_HBS_REL_PATHS[0]} byte-for-byte`
            );
        }

        const inlineScripts = [...contents[0].matchAll(/<script>([\s\S]*?)<\/script>/g)].map(
            match => match[1]
        );
        assert.equal(inlineScripts.length, 2);
        for (const scriptBody of inlineScripts) {
            assert.doesNotThrow(() => new vm.Script(scriptBody));
        }
    });

    it('declares rel="alternate" type="text/plain" LLM discovery links in all 4 head.hbs files and docs/landing/index.html', () => {
        function parseLinkTags(htmlFragment) {
            return [...htmlFragment.matchAll(/<link\b([^>]*?)\/?>/gi)].map(match => {
                const attrs = {};
                for (const attr of match[1].matchAll(/([A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*"([^"]*)"/g)) {
                    attrs[attr[1].toLowerCase()] = attr[2];
                }
                return { raw: match[0], attrs };
            });
        }

        const expectedAlternateLinks = [
            { title: 'LLM Context', href: LLMS_TXT_URL },
            { title: 'LLM Core Context', href: LLMS_CORE_TXT_URL }
        ];

        for (const relPath of HEAD_HBS_REL_PATHS) {
            const content = readFileSync(path.join(DEFAULT_REPOSITORY_ROOT, relPath), 'utf8');
            const links = parseLinkTags(content);
            for (const expected of expectedAlternateLinks) {
                const matched = links.find(
                    link =>
                        link.attrs.rel === 'alternate' &&
                        link.attrs.type === 'text/plain' &&
                        link.attrs.title === expected.title &&
                        link.attrs.href === expected.href
                );
                assert.ok(
                    matched,
                    `Expected ${relPath} to declare <link rel="alternate" type="text/plain" title="${expected.title}" href="${expected.href}">`
                );
            }
        }

        const landingHtml = readFileSync(
            path.join(DEFAULT_REPOSITORY_ROOT, 'docs/landing/index.html'),
            'utf8'
        );
        const headMatch = landingHtml.match(/<head>([\s\S]*?)<\/head>/i);
        assert.ok(headMatch, 'Expected <head>...</head> in docs/landing/index.html');
        const headContent = headMatch[1];
        assert.match(headContent, /https:\/\/www\.googletagmanager\.com\/gtag\/js\?id=G-2VKGDGDEQV/);
        assert.match(headContent, /location\.hostname\s*===\s*'vsag\.io'/);

        const landingLinks = parseLinkTags(headContent);
        for (const expected of expectedAlternateLinks) {
            const matched = landingLinks.find(
                link =>
                    link.attrs.rel === 'alternate' &&
                    link.attrs.type === 'text/plain' &&
                    link.attrs.title === expected.title &&
                    link.attrs.href === expected.href
            );
            assert.ok(
                matched,
                `Expected docs/landing/index.html <head> to declare <link rel="alternate" type="text/plain" title="${expected.title}" href="${expected.href}" />`
            );
            assert.match(
                matched.raw,
                /\/>$/,
                `Expected XHTML-style self-closing <link ... /> in docs/landing/index.html: ${matched.raw}`
            );
        }
    });

    it('maps pathname variants to raw .md URLs and copies Markdown with localized feedback', async () => {
        const headHbs = readFileSync(
            path.join(DEFAULT_REPOSITORY_ROOT, HEAD_HBS_REL_PATHS[0]),
            'utf8'
        );
        const toolbarScript = [...headHbs.matchAll(/<script>([\s\S]*?)<\/script>/g)][1][1];

        async function runToolbarScenario({
            pathname,
            docLang = 'en',
            failClipboardApi = false,
            notFoundUrls = []
        }) {
            const elementsById = new Map();
            const fetchedCalls = [];
            const notFoundSet = new Set(notFoundUrls);
            let clipboardWritten = null;
            let execCommandCopied = null;

            function makeEl(tag) {
                const attrs = new Map();
                const listeners = new Map();
                const el = {
                    tagName: tag.toUpperCase(),
                    id: '',
                    type: '',
                    lang: '',
                    title: '',
                    className: '',
                    textContent: '',
                    value: '',
                    style: {},
                    children: [],
                    get firstChild() {
                        return this.children[0] ?? null;
                    },
                    setAttribute(k, v) {
                        attrs.set(k, String(v));
                        if (k === 'id') this.id = String(v);
                    },
                    getAttribute(k) {
                        return attrs.has(k) ? attrs.get(k) : null;
                    },
                    removeAttribute(k) {
                        attrs.delete(k);
                    },
                    appendChild(child) {
                        this.children.push(child);
                        if (child.id) elementsById.set(child.id, child);
                        return child;
                    },
                    removeChild(child) {
                        const idx = this.children.indexOf(child);
                        if (idx !== -1) this.children.splice(idx, 1);
                        return child;
                    },
                    insertBefore(child, ref) {
                        const idx = ref ? this.children.indexOf(ref) : -1;
                        if (idx === -1) this.children.push(child);
                        else this.children.splice(idx, 0, child);
                        if (child.id) elementsById.set(child.id, child);
                        return child;
                    },
                    addEventListener(type, fn) {
                        listeners.set(type, fn);
                    },
                    click() {
                        const fn = listeners.get('click');
                        if (fn) fn();
                    },
                    focus() {},
                    select() {
                        execCommandCopied = this.value;
                    },
                    setSelectionRange() {}
                };
                return el;
            }

            const bar = makeEl('div');
            const body = makeEl('body');
            const context = {
                window: {
                    location: { pathname, hash: '' }
                },
                location: { hostname: 'localhost', pathname, hash: '' },
                document: {
                    readyState: 'complete',
                    documentElement: { lang: docLang },
                    body,
                    querySelector(sel) {
                        return sel === '.right-buttons' ? bar : null;
                    },
                    getElementById(id) {
                        return elementsById.get(id) ?? null;
                    },
                    createElement(tag) {
                        return makeEl(tag);
                    },
                    createElementNS(_ns, tag) {
                        return makeEl(tag);
                    },
                    execCommand(cmd) {
                        return cmd === 'copy' && execCommandCopied !== null;
                    },
                    addEventListener() {}
                },
                navigator: {
                    clipboard: failClipboardApi
                        ? {
                              writeText() {
                                  return Promise.reject(new Error('Clipboard denied'));
                              }
                          }
                        : {
                              writeText(text) {
                                  clipboardWritten = text;
                                  return Promise.resolve();
                              }
                          }
                },
                AbortController,
                setTimeout(fn) {
                    return { fn };
                },
                clearTimeout() {},
                fetch(url, opts) {
                    fetchedCalls.push({ url, opts });
                    if (notFoundSet.has(url)) {
                        return Promise.resolve({
                            ok: false,
                            status: 404,
                            headers: {
                                get() {
                                    return 'text/html; charset=utf-8';
                                }
                            },
                            text() {
                                return Promise.resolve('Not Found');
                            }
                        });
                    }
                    return Promise.resolve({
                        ok: true,
                        status: 200,
                        headers: {
                            get(h) {
                                return h.toLowerCase() === 'content-type'
                                    ? 'text/markdown; charset=utf-8'
                                    : null;
                            }
                        },
                        text() {
                            return Promise.resolve(`# Raw Markdown for ${url}\n`);
                        }
                    });
                }
            };

            vm.runInNewContext(toolbarScript, context);
            const copyBtn = elementsById.get('copy-md') ?? null;
            const langBtn = elementsById.get('lang-toggle') ?? null;
            if (copyBtn) {
                copyBtn.click();
                for (let i = 0; i < 4; i += 1) {
                    await new Promise(resolve => setImmediate(resolve));
                }
            }
            return { copyBtn, langBtn, bar, fetchedCalls, clipboardWritten, execCommandCopied };
        }

        // 1. /docs/en/ -> /docs/en/README.md (English)
        const rootEn = await runToolbarScenario({ pathname: '/docs/en/' });
        assert.ok(rootEn.copyBtn);
        assert.ok(rootEn.langBtn);
        assert.equal(rootEn.fetchedCalls[0].url, '/docs/en/README.md');
        assert.equal(rootEn.clipboardWritten, '# Raw Markdown for /docs/en/README.md\n');
        assert.equal(rootEn.copyBtn.children[1].textContent, 'Copied');
        assert.equal(rootEn.copyBtn.getAttribute('aria-busy'), null);

        // 2. /docs/zh/indexes/index.html -> /docs/zh/indexes/README.md (Chinese + textarea fallback)
        const indexZh = await runToolbarScenario({
            pathname: '/docs/zh/indexes/index.html',
            docLang: 'zh',
            failClipboardApi: true
        });
        assert.equal(indexZh.fetchedCalls[0].url, '/docs/zh/indexes/README.md');
        assert.equal(indexZh.execCommandCopied, '# Raw Markdown for /docs/zh/indexes/README.md\n');
        assert.equal(indexZh.copyBtn.children[1].textContent, '已复制');

        // 3. /docs/en/indexes/hgraph.html -> /docs/en/indexes/hgraph.md
        const pageEn = await runToolbarScenario({ pathname: '/docs/en/indexes/hgraph.html' });
        assert.equal(pageEn.fetchedCalls[0].url, '/docs/en/indexes/hgraph.md');

        // 4. Extensionless GitHub Pages URLs: try pathname + '.md' first, falling back to pathname + '/README.md' on 404
        const extensionlessPage = await runToolbarScenario({
            pathname: '/docs/en/guide/quickstart'
        });
        assert.equal(extensionlessPage.fetchedCalls.length, 1);
        assert.equal(extensionlessPage.fetchedCalls[0].url, '/docs/en/guide/quickstart.md');
        assert.equal(
            extensionlessPage.clipboardWritten,
            '# Raw Markdown for /docs/en/guide/quickstart.md\n'
        );

        const extensionlessDir = await runToolbarScenario({
            pathname: '/docs/en/indexes',
            notFoundUrls: ['/docs/en/indexes.md']
        });
        assert.equal(extensionlessDir.fetchedCalls.length, 2);
        assert.equal(extensionlessDir.fetchedCalls[0].url, '/docs/en/indexes.md');
        assert.equal(extensionlessDir.fetchedCalls[1].url, '/docs/en/indexes/README.md');
        assert.equal(
            extensionlessDir.clipboardWritten,
            '# Raw Markdown for /docs/en/indexes/README.md\n'
        );

        // 5. Local mdBook preview (/guide/quickstart.html) hides both #lang-toggle and #copy-md
        // because mdbook serve does not stage raw .md sources into its HTML output directory.
        const localBook = await runToolbarScenario({ pathname: '/guide/quickstart.html' });
        assert.equal(localBook.langBtn, null);
        assert.equal(localBook.copyBtn, null);

        // 6. Deployed blog path (/blogs/en/...) renders <a id="lang-toggle"> with _en <-> _zh swap and skips #copy-md
        const blogEn = await runToolbarScenario({
            pathname: '/blogs/en/2025-07-16-rabitq-intro/rabitq_intro_en.html'
        });
        assert.ok(blogEn.langBtn);
        assert.equal(blogEn.langBtn.tagName, 'A');
        assert.equal(
            blogEn.langBtn.getAttribute('href'),
            '/blogs/zh/2025-07-16-rabitq-intro/rabitq_intro_zh.html'
        );
        assert.equal(blogEn.copyBtn, null);

        // 7. Synthetic mdBook print.html omits #copy-md
        const printPage = await runToolbarScenario({ pathname: '/docs/en/print.html' });
        assert.equal(printPage.copyBtn, null);
    });
});
