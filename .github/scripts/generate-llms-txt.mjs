import { existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { parseDocMetadata } from './check-docs.mjs';

const SCRIPT_PATH = fileURLToPath(import.meta.url);
export const DEFAULT_REPOSITORY_ROOT = path.resolve(path.dirname(SCRIPT_PATH), '../..');

export const EN_DOCS_SRC_REL_DIR = 'docs/docs/en/src';
export const SUMMARY_REL_PATH = 'docs/docs/en/src/SUMMARY.md';
export const LLMS_TXT_REL_PATH = 'docs/landing/llms.txt';
export const LLMS_CORE_TXT_REL_PATH = 'docs/landing/llms-core.txt';

export const DOCS_BASE_URL = 'https://vsag.io/docs/en';
export const SCHEMAS_BASE_URL = 'https://vsag.io/docs/schemas/';
export const BUILD_SCHEMA_URL = 'https://vsag.io/docs/schemas/index-build.schema.json';
export const SEARCH_SCHEMA_URL = 'https://vsag.io/docs/schemas/index-search.schema.json';
export const LLMS_TXT_URL = 'https://vsag.io/llms.txt';
export const LLMS_CORE_TXT_URL = 'https://vsag.io/llms-core.txt';

export const PRIMARY_PART_TITLES = [
    'Start Here',
    'Scenario Guides',
    'Selection, Tuning, and Production',
    'Reference Manual'
];
export const CONTRIBUTING_PART_TITLE = 'Contributing and Project';

const UNMIGRATED_METADATA_FALLBACKS = new Map([
    ['resources/index_parameters.md', { tier: '1', category: 'api', status: 'recommended' }],
    ['advanced/extra_info.md', { tier: '2', category: 'guide', status: 'specialized' }],
    ['development/lite_rabitq_design.md', { tier: '3', category: 'api', status: 'experimental' }]
]);

const TIER2_CORE_H2_PATTERN =
    /^(?:when to (?:choose|use)\b|diagnostic tool selection\b|index support\b|quick\s*start\b|minimal working example\b|canonical json\b|enabling\b)/i;

function toPosixPath(filePath) {
    return filePath.split(path.sep).join('/');
}

function matchFenceLine(line) {
    return line.match(/^\s*(`{3,}|~{3,})/);
}

function isClosingFence(line, activeFence) {
    const match = line.match(/^\s*(`{3,}|~{3,})\s*$/);
    return (
        match !== null &&
        match[1][0] === activeFence[0] &&
        match[1].length >= activeFence.length
    );
}

export function parseSummaryParts(summaryContent) {
    const parts = [];
    let currentPart = null;
    const indentStack = [];

    for (const rawLine of summaryContent.split(/\r?\n/)) {
        const partHeading = rawLine.match(/^#\s+(.+?)\s*$/);
        if (partHeading !== null) {
            const title = partHeading[1].trim();
            if (title.toLowerCase() === 'summary') {
                continue;
            }
            currentPart = {
                title,
                partIndex: parts.length + 1,
                entries: []
            };
            parts.push(currentPart);
            indentStack.length = 0;
            continue;
        }

        const itemMatch = rawLine.match(/^(\s*)-\s+\[([^\]]+)\]\(([^)#]+\.md)(?:#[^)]+)?\)/);
        if (itemMatch === null) {
            continue;
        }

        if (currentPart === null) {
            currentPart = {
                title: 'Start Here',
                partIndex: 1,
                entries: []
            };
            parts.push(currentPart);
        }

        const indent = itemMatch[1].replace(/\t/g, '  ').length;
        const title = itemMatch[2].trim();
        const relPath = toPosixPath(path.normalize(itemMatch[3].trim()));

        while (indentStack.length > 0 && indentStack[indentStack.length - 1].indent >= indent) {
            indentStack.pop();
        }
        const parentRelPath =
            indentStack.length > 0 ? indentStack[indentStack.length - 1].relPath : null;

        const entry = {
            title,
            relPath,
            indent,
            parentRelPath,
            partTitle: currentPart.title,
            partIndex: currentPart.partIndex
        };
        currentPart.entries.push(entry);
        indentStack.push({ indent, relPath });
    }

    return parts;
}

export function stripDocMetadataComment(content) {
    const withoutBom = content.startsWith('\uFEFF') ? content.slice(1) : content;
    const strippedTop = withoutBom.replace(/^<!--\s*vsag-doc(?=[ \t]*\r?\n|[ \t]|-->)[\s\S]*?-->[ \t]*\r?\n*/, '');
    return strippedTop.replace(/\r\n/g, '\n').trim();
}

export function stripTier3Sections(content) {
    const lines = content.replace(/\r\n/g, '\n').split('\n');
    const kept = [];
    let activeFence = null;
    let skipUntilLevel = null;

    for (const line of lines) {
        const fence = matchFenceLine(line);
        if (fence !== null) {
            if (activeFence === null) {
                activeFence = fence[1];
            } else if (isClosingFence(line, activeFence)) {
                activeFence = null;
            }
            if (skipUntilLevel === null) {
                kept.push(line);
            }
            continue;
        }

        if (activeFence === null) {
            const heading = line.match(/^(#{1,6})\s+(.+?)\s*#*\s*$/);
            if (heading !== null) {
                const level = heading[1].length;
                const title = heading[2];

                if (skipUntilLevel !== null && level <= skipUntilLevel) {
                    skipUntilLevel = null;
                }

                if (skipUntilLevel === null) {
                    const isTier3H2 =
                        level === 2 &&
                        (/\bTier\s*3\b/i.test(title) || /^Experimental\b/i.test(title));
                    const isTier3ExperimentalH3 =
                        level === 3 &&
                        /\bTier\s*3\b/i.test(title) &&
                        /Experimental/i.test(title);

                    if (isTier3H2 || isTier3ExperimentalH3) {
                        skipUntilLevel = level;
                        continue;
                    }
                }
            }
        }

        if (skipUntilLevel === null) {
            kept.push(line);
        }
    }

    return kept
        .join('\n')
        .replace(/\n{3,}/g, '\n\n')
        .trim();
}

function cleanInlineMarkdown(text) {
    return text
        .replace(/<!--[\s\S]*?-->/g, ' ')
        .replace(/!?\[([^\]]+)\]\([^)]+\)/g, '$1')
        .replace(/<[^>]+>/g, ' ')
        .replace(/\*\*([^*]+)\*\*/g, '$1')
        .replace(/(^|[\s(])\*([^*]+)\*(?=[\s).,;:!?]|$)/g, '$1$2')
        .replace(/\s+/g, ' ')
        .trim();
}

function pickDescriptiveSentence(paragraphText) {
    const cleaned = cleanInlineMarkdown(paragraphText);
    if (cleaned === '') {
        return '';
    }

    const sentences = [];
    const boundaryPattern = /(?<!\b(?:e\.g|i\.e|vs|etc|cf))(?<!\b[A-Z])[.!?](?=\s|$)/g;
    let start = 0;
    for (const match of cleaned.matchAll(boundaryPattern)) {
        const end = match.index + 1;
        const candidate = cleaned.slice(start, end).trim();
        if (candidate !== '') {
            sentences.push(candidate);
        }
        start = end;
    }
    const remainder = cleaned.slice(start).trim();
    if (remainder !== '') {
        sentences.push(remainder);
    }

    let chosen = sentences[0] ?? cleaned;
    if (/^Updated\s+\d{4}-\d{2}-\d{2}\.$/i.test(chosen) && sentences.length > 1) {
        chosen = sentences[1];
    }

    if (chosen.endsWith(':')) {
        chosen = `${chosen.slice(0, -1)}.`;
    } else if (!/[.!?]$/.test(chosen)) {
        chosen = `${chosen}.`;
    }

    return chosen;
}

export function extractFirstSentence(content) {
    const body = stripDocMetadataComment(content).replace(/^<!--[\s\S]*?-->\s*/g, '');
    const lines = body.split(/\r?\n/);
    const paragraphLines = [];
    let activeFence = null;
    let inHtmlComment = false;

    for (const rawLine of lines) {
        if (inHtmlComment) {
            const closeIdx = rawLine.indexOf('-->');
            if (closeIdx !== -1) {
                inHtmlComment = false;
            }
            continue;
        }

        const fence = matchFenceLine(rawLine);
        if (fence !== null) {
            if (activeFence === null) {
                activeFence = fence[1];
            } else if (isClosingFence(rawLine, activeFence)) {
                activeFence = null;
            }
            if (paragraphLines.length > 0) {
                break;
            }
            continue;
        }
        if (activeFence !== null) {
            continue;
        }

        const trimmed = rawLine.trim();
        if (trimmed.startsWith('<!--')) {
            if (!trimmed.includes('-->')) {
                inHtmlComment = true;
            }
            continue;
        }

        const isHtmlOnlyLine =
            trimmed.startsWith('<') && trimmed.replace(/<[^>]+>/g, '').trim() === '';

        if (paragraphLines.length === 0) {
            if (
                trimmed === '' ||
                trimmed.startsWith('#') ||
                trimmed.startsWith('|') ||
                trimmed.startsWith('>') ||
                trimmed.startsWith('![') ||
                isHtmlOnlyLine ||
                /^[-*+]\s+/.test(trimmed) ||
                /^\d+\.\s+/.test(trimmed)
            ) {
                continue;
            }
            paragraphLines.push(trimmed);
        } else {
            if (
                trimmed === '' ||
                trimmed.startsWith('#') ||
                trimmed.startsWith('|') ||
                trimmed.startsWith('>') ||
                trimmed.startsWith('![') ||
                isHtmlOnlyLine ||
                /^[-*+]\s+/.test(trimmed) ||
                /^\d+\.\s+/.test(trimmed)
            ) {
                break;
            }
            paragraphLines.push(trimmed);
        }
    }

    return pickDescriptiveSentence(paragraphLines.join(' '));
}

function splitPreambleAndH2Sections(markdown) {
    const lines = markdown.split('\n');
    const preambleLines = [];
    const sections = [];
    let currentSection = null;
    let activeFence = null;

    for (const line of lines) {
        const fence = matchFenceLine(line);
        if (fence !== null) {
            if (activeFence === null) {
                activeFence = fence[1];
            } else if (isClosingFence(line, activeFence)) {
                activeFence = null;
            }
            if (currentSection === null) {
                preambleLines.push(line);
            } else {
                currentSection.lines.push(line);
            }
            continue;
        }

        if (activeFence === null) {
            const h2Match = line.match(/^##\s+(.+?)\s*#*\s*$/);
            if (h2Match !== null) {
                currentSection = {
                    title: h2Match[1].trim(),
                    lines: [line]
                };
                sections.push(currentSection);
                continue;
            }
        }

        if (currentSection === null) {
            preambleLines.push(line);
        } else {
            currentSection.lines.push(line);
        }
    }

    return {
        preamble: preambleLines.join('\n').trim(),
        sections: sections.map(section => ({
            title: section.title,
            body: section.lines.join('\n').trim()
        }))
    };
}

function trimH2BeforeSubsectionsOrFences(sectionBody) {
    const lines = sectionBody.split('\n');
    const kept = [];
    for (const [index, line] of lines.entries()) {
        if (index > 0 && (/^###\s+/.test(line) || matchFenceLine(line) !== null)) {
            break;
        }
        kept.push(line);
    }
    return kept.join('\n').trim();
}

export function extractTier2Excerpt(content, relPath) {
    const cleaned = stripTier3Sections(stripDocMetadataComment(content));
    const { preamble, sections } = splitPreambleAndH2Sections(cleaned);
    const selectedBlocks = [preamble];

    const matchedSections = sections.filter(section => TIER2_CORE_H2_PATTERN.test(section.title));
    if (matchedSections.length > 0) {
        for (const section of matchedSections) {
            selectedBlocks.push(section.body);
        }
    } else if (sections.length > 0) {
        selectedBlocks.push(trimH2BeforeSubsectionsOrFences(sections[0].body));
    }

    selectedBlocks.push(`> Full reference: ${DOCS_BASE_URL}/${relPath}`);
    return selectedBlocks
        .filter(Boolean)
        .join('\n\n')
        .replace(/\n{3,}/g, '\n\n')
        .trim();
}

export function formatTierTag({ tier, status, isContributingPart }) {
    if (isContributingPart && tier !== '1' && tier !== '2' && tier !== '3') {
        return '[Part 5 - Project]';
    }
    if (tier === '1') {
        return '[Tier 1 - Recommended]';
    }
    if (tier === '2') {
        return '[Tier 2 - Specialized]';
    }
    if (status === 'legacy') {
        return '[Tier 3 - Legacy]';
    }
    if (status === 'experimental') {
        return '[Tier 3 - Experimental]';
    }
    return '[Tier 3 - Experimental/Legacy]';
}

function resolvePageMetadata(entry, rawContent, fileLabel, resolvedByPath) {
    const isContributingPart =
        entry.partTitle === CONTRIBUTING_PART_TITLE || entry.partIndex >= 5;
    const hasMetadata = /^\uFEFF?<!--\s*vsag-doc\b/.test(rawContent);

    if (hasMetadata) {
        const { metadata, errors } = parseDocMetadata(rawContent, fileLabel);
        if (errors.length > 0) {
            return { metadata: null, errors };
        }
        return {
            metadata: {
                ...metadata,
                isContributingPart
            },
            errors: []
        };
    }

    if (isContributingPart) {
        return {
            metadata: {
                tier: 'project',
                category: 'project',
                status: 'project',
                languages: [],
                isContributingPart: true
            },
            errors: []
        };
    }

    if (UNMIGRATED_METADATA_FALLBACKS.has(entry.relPath)) {
        const fallback = UNMIGRATED_METADATA_FALLBACKS.get(entry.relPath);
        return {
            metadata: {
                ...fallback,
                languages: [],
                isContributingPart: false
            },
            errors: []
        };
    }

    const parentMeta =
        entry.parentRelPath !== null ? resolvedByPath.get(entry.parentRelPath) : null;
    if (parentMeta && parentMeta.tier === '3') {
        return {
            metadata: {
                tier: '3',
                category: parentMeta.category ?? 'guide',
                status: parentMeta.status ?? 'experimental',
                languages: [],
                isContributingPart: false
            },
            errors: []
        };
    }

    if (/\(Experimental\)/i.test(entry.title)) {
        return {
            metadata: {
                tier: '3',
                category: 'guide',
                status: 'experimental',
                languages: [],
                isContributingPart: false
            },
            errors: []
        };
    }

    if (/\(Legacy\)/i.test(entry.title)) {
        return {
            metadata: {
                tier: '3',
                category: 'guide',
                status: 'legacy',
                languages: [],
                isContributingPart: false
            },
            errors: []
        };
    }

    return {
        metadata: {
            tier: '2',
            category: 'guide',
            status: 'specialized',
            languages: [],
            isContributingPart: false
        },
        errors: []
    };
}

function renderLlmsTxt(entries) {
    const lines = [
        '# VSAG',
        '',
        '> VSAG is an Apache-2.0 C++17 vector indexing library for dense, sparse, and multi-vector similarity search, with Python (`pyvsag`), C, and Node.js / TypeScript (`vsag`) bindings.',
        '',
        `For single-file AI context ingestion, fetch [llms-core.txt](${LLMS_CORE_TXT_URL}) (complete Tier 1 documentation and concise Tier 2 quick-starts, excluding Tier 3 experimental/legacy features and contributor internals).`,
        `Validate Build and Search JSON configuration payloads against the Draft 2020-12 JSON Schemas at [VSAG JSON Schemas](${SCHEMAS_BASE_URL}) ([index-build.schema.json](${BUILD_SCHEMA_URL}) and [index-search.schema.json](${SEARCH_SCHEMA_URL})).`,
        'Default to `[Tier 1 - Recommended]` components (`hgraph` or `ivf` for dense search, `sindi_v2` for sparse search, `simq` for multi-vector MaxSim, `fp16` / `sq8` / `sq8_uniform` / `rabitq` quantization, and C++ or `pyvsag`) unless a workload specifically requires a `[Tier 2 - Specialized]` option.'
    ];

    const sectionBuckets = new Map();
    for (const partTitle of PRIMARY_PART_TITLES) {
        sectionBuckets.set(partTitle, []);
    }
    const optionalEntries = [];

    for (const entry of entries) {
        const isOptional =
            entry.metadata.isContributingPart ||
            entry.metadata.tier === '3' ||
            !sectionBuckets.has(entry.partTitle);

        if (isOptional) {
            optionalEntries.push(entry);
        } else {
            sectionBuckets.get(entry.partTitle).push(entry);
        }
    }

    const formatEntryBullet = entry => {
        const summarySuffix = entry.summary ? ` ${entry.summary}` : '';
        return `- [${entry.title}](${entry.rawUrl}): ${entry.tierTag}${summarySuffix}`;
    };

    for (const partTitle of PRIMARY_PART_TITLES) {
        const bucket = sectionBuckets.get(partTitle);
        if (!bucket || bucket.length === 0) {
            continue;
        }
        lines.push('', `## ${partTitle}`, '');
        for (const entry of bucket) {
            lines.push(formatEntryBullet(entry));
        }
    }

    if (optionalEntries.length > 0) {
        lines.push('', '## Optional', '');
        for (const entry of optionalEntries) {
            lines.push(formatEntryBullet(entry));
        }
    }

    return `${lines.join('\n')}\n`;
}

function renderLlmsCoreTxt(entries) {
    const headerLines = [
        '# VSAG Core Documentation Bundle (llms-core.txt)',
        '',
        '> Single-file AI context bundle for VSAG similarity search integration. Includes full Tier 1 pages and concise Tier 2 summaries from Parts 1-4; excludes Tier 3 experimental/legacy features and Part 5 contributor pages.',
        '',
        '## AI Quick Reference and Tier 1 Defaults',
        '',
        '- **Dense vector indexes (Tier 1)**: `"hgraph"` (default hierarchical proximity graph for low-latency search and online updates) and `"ivf"` (centroid-partitioned inverted file for batch or SSD-backed scans).',
        '- **Sparse vector index (Tier 1)**: `"sindi_v2"` (`"dtype": "sparse"`, `"metric_type": "ip"` for BM25 and learned sparse vectors; never default to legacy `"sindi"`).',
        '- **Multi-vector index (Tier 1)**: `"simq"` (ColBERT-style late-interaction token sets scored with MaxSim).',
        '- **Quantizers (Tier 1)**: `"fp32"` and `"fp16"` (training-free), `"sq8"` and `"sq8_uniform"` (4x compression, pair with `"use_reorder": true` and `"precise_quantization_type": "fp16"` or `"fp32"`), and `"rabitq"` including `x+y` split (`"rabitq_bits_per_dim_base": 3`, `"rabitq_bits_per_dim_precise": 5`, `"use_reorder": true`).',
        '- **Primary bindings (Tier 1)**: C++17 (`#include <vsag/vsag.h>`, `vsag` namespace) and Python 3.10+ (`pyvsag`). Specialized Tier 2 bindings: C ABI (`include/vsag/vsag_c_api.h`) and Node.js / TypeScript (`vsag`).',
        `- **JSON Schemas (Draft 2020-12)**: ${SCHEMAS_BASE_URL} (Build: ${BUILD_SCHEMA_URL}, Search: ${SEARCH_SCHEMA_URL}).`,
        `- **Full documentation index**: ${LLMS_TXT_URL}.`
    ];

    const blocks = [headerLines.join('\n')];

    for (const entry of entries) {
        if (entry.metadata.isContributingPart || entry.metadata.tier === '3') {
            continue;
        }
        if (entry.metadata.tier !== '1' && entry.metadata.tier !== '2') {
            continue;
        }

        const body =
            entry.metadata.tier === '1'
                ? stripTier3Sections(stripDocMetadataComment(entry.rawContent))
                : extractTier2Excerpt(entry.rawContent, entry.relPath);

        blocks.push(
            [
                '---',
                '',
                `Source: ${entry.rawUrl} | ${entry.tierTag} | Part: ${entry.partTitle}`,
                '',
                body
            ].join('\n')
        );
    }

    return `${blocks.join('\n\n')}\n`;
}

export function generateLlmsBundles({ repositoryRoot = DEFAULT_REPOSITORY_ROOT } = {}) {
    const errors = [];
    const summaryAbsPath = path.join(repositoryRoot, SUMMARY_REL_PATH);
    if (!existsSync(summaryAbsPath)) {
        return {
            llmsTxt: '',
            llmsCoreTxt: '',
            entries: [],
            errors: [`${SUMMARY_REL_PATH}: missing English SUMMARY.md`]
        };
    }

    const summaryContent = readFileSync(summaryAbsPath, 'utf8');
    const parts = parseSummaryParts(summaryContent);
    const docsSrcAbsDir = path.join(repositoryRoot, EN_DOCS_SRC_REL_DIR);
    const entries = [];
    const resolvedByPath = new Map();

    for (const part of parts) {
        for (const entry of part.entries) {
            const pageAbsPath = path.join(docsSrcAbsDir, entry.relPath);
            const fileLabel = `${EN_DOCS_SRC_REL_DIR}/${entry.relPath}`;
            if (!existsSync(pageAbsPath)) {
                errors.push(`${SUMMARY_REL_PATH}: listed page does not exist: ${entry.relPath}`);
                continue;
            }

            const rawContent = readFileSync(pageAbsPath, 'utf8');
            const { metadata, errors: metaErrors } = resolvePageMetadata(
                entry,
                rawContent,
                fileLabel,
                resolvedByPath
            );
            if (metaErrors.length > 0) {
                errors.push(...metaErrors);
                continue;
            }

            resolvedByPath.set(entry.relPath, metadata);
            const tierTag = formatTierTag(metadata);
            const summary = extractFirstSentence(rawContent);
            const rawUrl = `${DOCS_BASE_URL}/${entry.relPath}`;

            entries.push({
                ...entry,
                rawUrl,
                rawContent,
                metadata,
                tierTag,
                summary
            });
        }
    }

    if (errors.length > 0) {
        return { llmsTxt: '', llmsCoreTxt: '', entries, errors };
    }

    return {
        llmsTxt: renderLlmsTxt(entries),
        llmsCoreTxt: renderLlmsCoreTxt(entries),
        entries,
        errors: []
    };
}

export function writeLlmsBundles({ repositoryRoot = DEFAULT_REPOSITORY_ROOT } = {}) {
    const generated = generateLlmsBundles({ repositoryRoot });
    if (generated.errors.length > 0) {
        return generated;
    }

    const llmsTxtAbsPath = path.join(repositoryRoot, LLMS_TXT_REL_PATH);
    const llmsCoreTxtAbsPath = path.join(repositoryRoot, LLMS_CORE_TXT_REL_PATH);
    mkdirSync(path.dirname(llmsTxtAbsPath), { recursive: true });
    writeFileSync(llmsTxtAbsPath, generated.llmsTxt, 'utf8');
    writeFileSync(llmsCoreTxtAbsPath, generated.llmsCoreTxt, 'utf8');
    return generated;
}

export function checkLlmsBundles({ repositoryRoot = DEFAULT_REPOSITORY_ROOT } = {}) {
    const generated = generateLlmsBundles({ repositoryRoot });
    if (generated.errors.length > 0) {
        return generated.errors;
    }

    const errors = [];
    const targets = [
        { relPath: LLMS_TXT_REL_PATH, expected: generated.llmsTxt },
        { relPath: LLMS_CORE_TXT_REL_PATH, expected: generated.llmsCoreTxt }
    ];

    for (const { relPath, expected } of targets) {
        const absPath = path.join(repositoryRoot, relPath);
        if (!existsSync(absPath)) {
            errors.push(
                `${relPath}: missing generated file (run "node .github/scripts/generate-llms-txt.mjs")`
            );
            continue;
        }
        const actual = readFileSync(absPath, 'utf8');
        if (actual !== expected) {
            errors.push(
                `${relPath}: out of sync with ${SUMMARY_REL_PATH} and English docs ` +
                    '(run "node .github/scripts/generate-llms-txt.mjs")'
            );
        }
    }

    return errors;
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

export function main(argv = process.argv.slice(2), options = {}) {
    const checkOnly = argv.includes('--check');
    const rootFlagIndex = argv.indexOf('--root');
    const cliRoot =
        rootFlagIndex !== -1 && argv[rootFlagIndex + 1]
            ? path.resolve(argv[rootFlagIndex + 1])
            : undefined;
    const effectiveOptions = cliRoot ? { ...options, repositoryRoot: cliRoot } : options;

    if (checkOnly) {
        const errors = checkLlmsBundles(effectiveOptions);
        if (errors.length > 0) {
            console.error(`llms.txt validation failed with ${errors.length} error(s):`);
            for (const error of errors) {
                console.error(`- ${error}`);
            }
            process.exitCode = 1;
            return false;
        }
        console.log(`${LLMS_TXT_REL_PATH} and ${LLMS_CORE_TXT_REL_PATH} are up to date.`);
        return true;
    }

    const result = writeLlmsBundles(effectiveOptions);
    if (result.errors.length > 0) {
        console.error(`llms.txt generation failed with ${result.errors.length} error(s):`);
        for (const error of result.errors) {
            console.error(`- ${error}`);
        }
        process.exitCode = 1;
        return false;
    }

    console.log(
        `Generated ${LLMS_TXT_REL_PATH} (${result.llmsTxt.length} bytes) and ` +
            `${LLMS_CORE_TXT_REL_PATH} (${result.llmsCoreTxt.length} bytes) from ${result.entries.length} pages.`
    );
    return true;
}

if (isDirectCliInvocation()) {
    main();
}
