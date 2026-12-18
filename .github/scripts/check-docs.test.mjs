import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

import {
    EN_TABLE_CELL_WORD_LIMIT,
    STRICT_MIGRATED_PAGES,
    ZH_TABLE_CELL_CHAR_LIMIT,
    checkBookRedirects,
    checkCallerOnlyLeaksInContent,
    checkStrictMigratedDocs,
    checkTableCellBrevityInContent,
    computeCellProse,
    parseBookTomlRedirects,
    parseDocMetadata,
    splitMarkdownTableRow,
    validateDocumentation
} from './check-docs.mjs';

function withTempRepo(fn) {
    const repoRoot = mkdtempSync(path.join(os.tmpdir(), 'vsag-check-docs-test-'));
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

const VALID_GUIDE_HEADER = [
    '<!-- vsag-doc',
    'tier: 1',
    'category: guide',
    'status: recommended',
    'languages: cpp, python',
    '-->'
].join('\n');

describe('STRICT_MIGRATED_PAGES contract', () => {
    it('lists the Phase 0, Part 1, Part 2, Part 3, and Part 4 strict migrated page paths', () => {
        assert.deepEqual(STRICT_MIGRATED_PAGES, [
            'README.md',
            'guide/installation.md',
            'guide/quickstart.md',
            'guide/core_concepts.md',
            'indexes/README.md',
            'indexes/hgraph.md',
            'indexes/ivf.md',
            'indexes/sindi_v2.md',
            'indexes/simq.md',
            'indexes/lazy_hgraph.md',
            'indexes/pyramid.md',
            'indexes/brute_force.md',
            'indexes/warp.md',
            'indexes/sindi.md',
            'indexes/adaptive_pruning.md',
            'indexes/hgraph_mci_companion.md',
            'indexes/enhance_graph.md',
            'indexes/rpt_partition.md',
            'advanced/filtered_search.md',
            'scenarios/dense_search.md',
            'scenarios/sparse_search.md',
            'scenarios/multi_vector_search.md',
            'scenarios/multi_tenant_search.md',
            'scenarios/query_modes.md',
            'scenarios/disk_search.md',
            'scenarios/persistence.md',
            'scenarios/index_lifecycle.md',
            'tuning/selection_guide.md',
            'tuning/autotune_and_eval.md',
            'resources/autotune_api_v1.md',
            'tuning/diagnostics.md',
            'tuning/runtime_integration.md',
            'quantization/README.md',
            'quantization/fp32.md',
            'quantization/fp16_bf16.md',
            'quantization/sq.md',
            'quantization/sq_uniform.md',
            'quantization/rabitq.md',
            'quantization/rabitq_split.md',
            'quantization/pq.md',
            'quantization/pqfs.md',
            'quantization/saq.md',
            'quantization/quantization_transform.md',
            'api/README.md',
            'api/factory_engine.md',
            'api/index_class.md',
            'api/dataset.md',
            'api/search.md',
            'api/serialization.md',
            'api/resource.md',
            'api/types.md',
            'api/typescript.md',
            'guide/pyvsag.md',
            'guide/c_api.md',
            'resources/index_parameters.md',
            'development/lite_first.md'
        ]);
    });
});

describe('parseDocMetadata', () => {
    it('parses a complete top-of-file vsag-doc metadata block', () => {
        const markdown = `${VALID_GUIDE_HEADER}\n\n# Quickstart\n`;
        const { metadata, errors } = parseDocMetadata(markdown, 'guide/quickstart.md');
        assert.deepEqual(errors, []);
        assert.deepEqual(metadata, {
            tier: '1',
            category: 'guide',
            status: 'recommended',
            languages: ['cpp', 'python']
        });
    });

    it('allows omitting optional languages field', () => {
        const markdown = [
            '<!-- vsag-doc',
            'tier: 2',
            'category: project',
            'status: specialized',
            '-->',
            '',
            '# Architecture',
            ''
        ].join('\n');
        const { metadata, errors } = parseDocMetadata(markdown, 'development/arch.md');
        assert.deepEqual(errors, []);
        assert.deepEqual(metadata, {
            tier: '2',
            category: 'project',
            status: 'specialized',
            languages: []
        });
    });

    it('rejects missing, misplaced, unclosed, or malformed metadata blocks', () => {
        const missing = parseDocMetadata('# No Header\n', 'page.md');
        assert.equal(missing.metadata, null);
        assert.match(missing.errors[0], /missing required <!-- vsag-doc -->/);

        const misplaced = parseDocMetadata(`# Title First\n\n${VALID_GUIDE_HEADER}\n`, 'page.md');
        assert.equal(misplaced.metadata, null);
        assert.match(misplaced.errors[0], /must appear on line 1/);

        const unclosed = parseDocMetadata('<!-- vsag-doc\ntier: 1\ncategory: guide\n', 'page.md');
        assert.equal(unclosed.metadata, null);
        assert.match(unclosed.errors[0], /unclosed <!-- vsag-doc -->/);
    });

    it('rejects invalid enum values, unknown keys, and bad languages lists', () => {
        const invalidValues = [
            '<!-- vsag-doc',
            'tier: 4',
            'category: tutorial',
            'status: beta',
            'languages: cpp, rust',
            'owner: team',
            '-->'
        ].join('\n');
        const { metadata, errors } = parseDocMetadata(invalidValues, 'bad.md');
        assert.equal(metadata, null);
        assert.ok(errors.some(err => err.includes('invalid vsag-doc tier "4"')));
        assert.ok(errors.some(err => err.includes('invalid vsag-doc category "tutorial"')));
        assert.ok(errors.some(err => err.includes('invalid vsag-doc status "beta"')));
        assert.ok(errors.some(err => err.includes('invalid vsag-doc language "rust"')));
        assert.ok(errors.some(err => err.includes('unknown vsag-doc metadata key "owner"')));

        const trailingComma = [
            '<!-- vsag-doc',
            'tier: 1',
            'category: api',
            'status: recommended',
            'languages: cpp, ',
            '-->'
        ].join('\n');
        assert.ok(
            parseDocMetadata(trailingComma, 'api.md').errors.some(err =>
                err.includes('invalid vsag-doc languages')
            )
        );
    });
});

describe('checkCallerOnlyLeaksInContent', () => {
    it('flags src/ paths, *_test.cpp filenames, and PR # history notes in prose', () => {
        const content = [
            VALID_GUIDE_HEADER,
            '',
            '# HGraph',
            '',
            '- Source: `src/algorithm/hgraph.cpp` and (src/impl/filter/black_list_filter.cpp).',
            '- Verified by `hgraph_test.cpp` after PR #3335 and PR#128.'
        ].join('\n');

        const errors = checkCallerOnlyLeaksInContent(content, 'docs/docs/en/src/indexes/hgraph.md');
        assert.equal(errors.length, 5);
        assert.ok(errors.some(err => err.includes('src/algorithm/hgraph.cpp')));
        assert.ok(errors.some(err => err.includes('src/impl/filter/black_list_filter.cpp')));
        assert.ok(errors.some(err => err.includes('hgraph_test.cpp')));
        assert.ok(errors.some(err => err.includes('PR #3335')));
        assert.ok(errors.some(err => err.includes('PR#128')));
    });

    it('allows public headers, examples, fenced code blocks, and HTML comments', () => {
        const content = [
            VALID_GUIDE_HEADER,
            '',
            '# Quickstart',
            '',
            'Include `include/vsag/vsag.h` and inspect `examples/cpp/103_index_hgraph.cpp`.',
            '<!-- Internal note: src/algorithm/hgraph.cpp covered in hgraph_test.cpp from PR #99 -->',
            '<!--',
            'Multi-line comment mentioning src/index.cpp, index_test.cpp, and PR #100',
            '-->',
            '',
            '```cpp',
            '// Code comment referencing src/algorithm/hgraph.cpp, foo_test.cpp, PR #42',
            '```',
            ''
        ].join('\n');

        assert.deepEqual(checkCallerOnlyLeaksInContent(content, 'guide/quickstart.md'), []);
    });
});

describe('table cell brevity checks', () => {
    it('splits cells cleanly across inline backtick pipes and escaped pipes', () => {
        const cells = splitMarkdownTableRow(
            '| `multi_in(f, "a|b", "|")` | Supports `a \\| b` and \\| escaped delimiters |'
        );
        assert.deepEqual(cells, [
            ' `multi_in(f, "a|b", "|")` ',
            ' Supports `a \\| b` and \\| escaped delimiters '
        ]);

        const prose = computeCellProse(
            'Returns `tl::expected<DatasetPtr, Error>` when `<` or `>` fails.<br>See [Quickstart](../guide/quickstart.md) and [`HGraph`](../indexes/hgraph.md).'
        );
        assert.equal(prose.replace(/\s+/g, ' ').trim(), 'Returns when or fails. See Quickstart and .');
    });

    it('enforces the 45-word English limit per table cell', () => {
        const fortyFiveWords = Array.from({ length: EN_TABLE_CELL_WORD_LIMIT }, (_, idx) => `word${idx}`).join(' ');
        const fortySixWords = `${fortyFiveWords} overflow`;

        const passingTable = [
            '| Parameter | Description |',
            '| --- | --- |',
            `| \`ef_search\` | ${fortyFiveWords} \`ignored_code_span_with | pipe\` [link](../indexes/hgraph.md) |`
        ].join('\n');
        // Note: [link](...) contributes 1 word ("link"), so use 44 words + link = 45 words
        const fortyFourWords = Array.from(
            { length: EN_TABLE_CELL_WORD_LIMIT - 1 },
            (_, idx) => `word${idx}`
        ).join(' ');
        const exactLimitMd = [
            '| Parameter | Description |',
            '| --- | --- |',
            `| \`ef_search\` | ${fortyFourWords} [guide](../guide/quickstart.md) \`code_ignored\` |`
        ].join('\n');
        assert.deepEqual(checkTableCellBrevityInContent(exactLimitMd, 'en', 'en.md'), []);

        const failingMd = [
            '| Parameter | Description |',
            '| :---: | ---: |',
            `| \`ef_search\` | ${fortySixWords} |`
        ].join('\n');
        const errors = checkTableCellBrevityInContent(failingMd, 'en', 'en.md');
        assert.equal(errors.length, 1);
        assert.match(errors[0], /exceeds 45 English prose words \(46 words\)/);
        assert.ok(passingTable.length > 0);
    });

    it('enforces the 110-character Chinese non-whitespace limit per table cell', () => {
        const exactZh = '字'.repeat(ZH_TABLE_CELL_CHAR_LIMIT);
        const overZh = '字'.repeat(ZH_TABLE_CELL_CHAR_LIMIT + 1);

        const passingZhMd = [
            '| 参数 | 说明 |',
            '| --- | --- |',
            `| \`ef_search\` | ${exactZh} \`long_inline_code_identifier_ignored\` |`
        ].join('\n');
        assert.deepEqual(checkTableCellBrevityInContent(passingZhMd, 'zh', 'zh.md'), []);

        const failingZhMd = [
            '| 参数 | 说明 |',
            '| --- | --- |',
            `| \`ef_search\` | ${overZh} |`
        ].join('\n');
        const errors = checkTableCellBrevityInContent(failingZhMd, 'zh', 'zh.md');
        assert.equal(errors.length, 1);
        assert.match(errors[0], /exceeds 110 Chinese non-whitespace characters \(111 chars\)/);
    });

    it('ignores tables inside fenced code blocks', () => {
        const overWords = Array.from({ length: 60 }, (_, idx) => `w${idx}`).join(' ');
        const md = ['```markdown', '| Col | Desc |', '| --- | --- |', `| a | ${overWords} |`, '```'].join(
            '\n'
        );
        assert.deepEqual(checkTableCellBrevityInContent(md, 'en', 'en.md'), []);
    });
});

describe('checkStrictMigratedDocs progressive discovery and EN/ZH parity', () => {
    it('enforces metadata parity, auto-enrolls pages carrying vsag-doc, and skips unmigrated pages', () => {
        withTempRepo(repoRoot => {
            // Listed strict page: valid and matching
            writeRepoFile(
                repoRoot,
                'docs/docs/en/src/guide/quickstart.md',
                `${VALID_GUIDE_HEADER}\n\n# 5-Minute Quickstart\n`
            );
            writeRepoFile(
                repoRoot,
                'docs/docs/zh/src/guide/quickstart.md',
                `${VALID_GUIDE_HEADER}\n\n# 5 分钟快速上手\n`
            );

            // Unlisted page carrying <!-- vsag-doc --> with mismatched status in zh
            writeRepoFile(
                repoRoot,
                'docs/docs/en/src/indexes/sindi_v2.md',
                '<!-- vsag-doc\ntier: 1\ncategory: index\nstatus: recommended\n-->\n\n# SINDI_V2\n'
            );
            writeRepoFile(
                repoRoot,
                'docs/docs/zh/src/indexes/sindi_v2.md',
                '<!-- vsag-doc\ntier: 1\ncategory: index\nstatus: experimental\n-->\n\n# SINDI_V2\n'
            );

            // Project-category migrated page allowed to mention src/ and *_test.cpp
            writeRepoFile(
                repoRoot,
                'docs/docs/en/src/development/testing.md',
                '<!-- vsag-doc\ntier: 2\ncategory: project\nstatus: specialized\n-->\n\nSee `src/index_test.cpp` from PR #10.\n'
            );
            writeRepoFile(
                repoRoot,
                'docs/docs/zh/src/development/testing.md',
                '<!-- vsag-doc\ntier: 2\ncategory: project\nstatus: specialized\n-->\n\n参见 `src/index_test.cpp` 与 PR #10。\n'
            );

            // Legacy unmigrated page without vsag-doc: not strictly linted yet
            writeRepoFile(
                repoRoot,
                'docs/docs/en/src/advanced/legacy_note.md',
                '# Legacy\n\nMentions `src/foo.cpp` and `foo_test.cpp` and PR #1.\n'
            );
            writeRepoFile(
                repoRoot,
                'docs/docs/zh/src/advanced/legacy_note.md',
                '# 旧文档\n\n提及 `src/foo.cpp`、`foo_test.cpp` 与 PR #1。\n'
            );

            const errors = checkStrictMigratedDocs({
                repositoryRoot: repoRoot,
                strictMigratedPages: ['guide/quickstart.md']
            });
            assert.equal(errors.length, 1);
            assert.match(errors[0], /sindi_v2\.md:1: vsag-doc "status" mismatch/);
        });
    });
});

describe('book.toml [output.html.redirect] validation', () => {
    it('parses redirects with anchor fragments and trailing TOML comments', () => {
        const toml = [
            '[book]',
            'title = "VSAG"',
            '',
            '[output.html.redirect]',
            '"/guide/create_index.html" = "quickstart.html" # merged page',
            '"/guide/knn_search.html" = "quickstart.html#minimal-working-example"',
            "'/quantization/old.html' = '../quantization/'"
        ].join('\n');

        const { redirects, errors } = parseBookTomlRedirects(toml, 'docs/docs/en/book.toml');
        assert.deepEqual(errors, []);
        assert.equal(redirects.size, 3);
        assert.equal(
            redirects.get('/guide/knn_search.html')?.target,
            'quickstart.html#minimal-working-example'
        );
    });

    it('validates EN/ZH redirect parity, source collisions, SUMMARY.md membership, and anchors', () => {
        withTempRepo(repoRoot => {
            const summary = [
                '# Summary',
                '',
                '- [Quickstart](guide/quickstart.md)',
                '- [Quantization](quantization/README.md)'
            ].join('\n');
            const quickstartEn = `${VALID_GUIDE_HEADER}\n\n# Quickstart\n\n## Minimal working example\n`;
            const quickstartZh = `${VALID_GUIDE_HEADER}\n\n# 快速上手\n\n## 最小可运行示例\n`;

            writeRepoFile(repoRoot, 'docs/docs/en/src/SUMMARY.md', summary);
            writeRepoFile(repoRoot, 'docs/docs/zh/src/SUMMARY.md', summary);
            writeRepoFile(repoRoot, 'docs/docs/en/src/guide/quickstart.md', quickstartEn);
            writeRepoFile(repoRoot, 'docs/docs/zh/src/guide/quickstart.md', quickstartZh);
            writeRepoFile(repoRoot, 'docs/docs/en/src/quantization/README.md', '# Quantization\n');
            writeRepoFile(repoRoot, 'docs/docs/zh/src/quantization/README.md', '# 量化\n');

            writeRepoFile(
                repoRoot,
                'docs/docs/en/book.toml',
                [
                    '[book]',
                    'src = "src"',
                    '',
                    '[output.html.redirect]',
                    '"/guide/create_index.html" = "quickstart.html#minimal-working-example"',
                    '"/guide/old_quant.html" = "../quantization/index.html"'
                ].join('\n')
            );
            writeRepoFile(
                repoRoot,
                'docs/docs/zh/book.toml',
                [
                    '[book]',
                    'src = "src"',
                    '',
                    '[output.html.redirect]',
                    '"/guide/create_index.html" = "quickstart.html#最小可运行示例"',
                    '"/guide/old_quant.html" = "../quantization/"'
                ].join('\n')
            );

            assert.deepEqual(checkBookRedirects({ repositoryRoot: repoRoot }), []);
            assert.deepEqual(
                validateDocumentation({
                    repositoryRoot: repoRoot,
                    includeBlogs: false,
                    strictMigratedPages: ['guide/quickstart.md']
                }),
                []
            );

            // Introduce failures: collision, unlisted target, missing anchor, invalid source key, parity mismatch
            writeRepoFile(repoRoot, 'docs/docs/en/src/guide/create_index.md', '# Still exists\n');
            writeRepoFile(repoRoot, 'docs/docs/en/src/guide/orphan.md', '# Orphan\n');
            writeRepoFile(
                repoRoot,
                'docs/docs/en/book.toml',
                [
                    '[book]',
                    'src = "src"',
                    '',
                    '[output.html.redirect]',
                    '"/guide/create_index.html" = "quickstart.html#nonexistent-anchor"',
                    '"/guide/unlisted.html" = "orphan.html"',
                    '"guide/no_leading_slash.md" = "quickstart.html"',
                    '"/guide/only_in_en.html" = "quickstart.html"'
                ].join('\n')
            );

            const redirectErrors = checkBookRedirects({ repositoryRoot: repoRoot });
            assert.ok(
                redirectErrors.some(err => err.includes('missing redirect source key "/guide/only_in_en.html"'))
            );
            assert.ok(redirectErrors.some(err => err.includes('collides with existing source file')));
            assert.ok(redirectErrors.some(err => err.includes('is missing anchor "#nonexistent-anchor"')));
            assert.ok(redirectErrors.some(err => err.includes('(guide/orphan.md) is not listed in SUMMARY.md')));
            assert.ok(
                redirectErrors.some(err => err.includes('must start with "/" and end with ".html"'))
            );
        });
    });
});

describe('validateDocumentation schema and llms.txt integration', () => {
    it('flags invalid doc JSON blocks and stale llms.txt bundles through validateDocumentation', () => {
        withTempRepo(repoRoot => {
            const summary = ['# Summary', '', '# Start Here', '', '- [Quickstart](guide/quickstart.md)'].join(
                '\n'
            );
            const badJsonQuickstart = [
                VALID_GUIDE_HEADER,
                '',
                '# Quickstart',
                '',
                'Default fast search path.',
                '',
                '```json',
                '{"dtype": "float32", "metric_type": "l2", "dim": 4, "max_degree": 32}',
                '```',
                ''
            ].join('\n');

            writeRepoFile(repoRoot, 'docs/docs/en/src/SUMMARY.md', summary);
            writeRepoFile(repoRoot, 'docs/docs/zh/src/SUMMARY.md', summary);
            writeRepoFile(repoRoot, 'docs/docs/en/src/guide/quickstart.md', badJsonQuickstart);
            writeRepoFile(repoRoot, 'docs/docs/zh/src/guide/quickstart.md', badJsonQuickstart);
            writeRepoFile(repoRoot, 'docs/docs/en/book.toml', '[book]\nsrc = "src"\n');
            writeRepoFile(repoRoot, 'docs/docs/zh/book.toml', '[book]\nsrc = "src"\n');
            writeRepoFile(repoRoot, 'docs/landing/llms.txt', 'stale\n');
            writeRepoFile(repoRoot, 'docs/landing/llms-core.txt', 'stale\n');

            const errors = validateDocumentation({
                repositoryRoot: repoRoot,
                includeBlogs: false,
                strictMigratedPages: ['guide/quickstart.md']
            });
            assert.ok(errors.some(err => err.includes('max_degree')));
            assert.ok(errors.some(err => err.includes('docs/landing/llms.txt: out of sync')));
            assert.ok(errors.some(err => err.includes('docs/landing/llms-core.txt: out of sync')));
        });
    });
});
