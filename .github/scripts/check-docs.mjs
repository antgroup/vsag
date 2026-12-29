import { existsSync, readdirSync, readFileSync, realpathSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { checkDocSnippets, checkDocSnippetsSync } from './check-doc-snippets.mjs';
import { checkParamTruth } from './check-param-truth.mjs';
import { checkLlmsBundles } from './generate-llms-txt.mjs';
import { validateDocSchemas } from './validate-doc-schemas.mjs';

const SCRIPT_PATH = fileURLToPath(import.meta.url);
export const DEFAULT_REPOSITORY_ROOT = path.resolve(path.dirname(SCRIPT_PATH), '../..');

export const DOCS_ROOTS = ['docs/docs/en/src', 'docs/docs/zh/src'];
export const BLOG_ROOTS = ['docs/blog/en/src', 'docs/blog/zh/src'];
export const BOOK_ROOTS = [...DOCS_ROOTS, ...BLOG_ROOTS];
export const REPO_MARKDOWN_SINGLE_FILES = [
    'README.md',
    'DEVELOPMENT.md',
    'CONTRIBUTING.md',
    'AGENTS.md',
    'docs/README.md',
    'docs/landing/README.md',
    'docs/schemas/README.md',
    'lite/README.md',
    'benchs/README.md'
];
const REPO_README_SCAN_DIRS = ['tools', 'examples', 'scripts'];
const VALID_VSAG_DOCS_URL_PATTERN = /^https:\/\/vsag\.io\/docs\/(?:en|zh|schemas)\//;
const VSAG_DOCS_URL_CANDIDATE_PATTERN =
    /https?:\/\/vsag\.io\/docs(?=$|[\s)>\]"'`.,;:!?]|[/?#])(?:[/?#][^\s)>\]"'`]*)?/g;

export const VALID_DOC_TIERS = new Set(['1', '2', '3']);
export const VALID_DOC_CATEGORIES = new Set(['guide', 'index', 'quantizer', 'api', 'project']);
export const VALID_DOC_STATUSES = new Set([
    'recommended',
    'specialized',
    'experimental',
    'legacy'
]);
export const VALID_DOC_LANGUAGES = new Set(['cpp', 'python', 'c', 'typescript']);
const ALLOWED_METADATA_KEYS = new Set(['tier', 'category', 'status', 'languages']);
const REQUIRED_METADATA_KEYS = ['tier', 'category', 'status'];

export const EN_TABLE_CELL_WORD_LIMIT = 45;
export const ZH_TABLE_CELL_CHAR_LIMIT = 110;

const INTERNAL_SRC_PATH_PATTERN = /(?:^|[\s(`])(src\/[A-Za-z0-9_./+-]+)/g;
const UNIT_TEST_FILE_PATTERN = /\b([A-Za-z0-9_]+_test\.cpp)\b/g;
const PR_HISTORY_NOTE_PATTERN = /\b(PR\s*#\d+)\b/g;

export const TABLE_DELIMITER_PATTERN = /^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$/;
const SINGLE_COLUMN_TABLE_DELIMITER_PATTERN = /^\s*\|\s*:?-+:?\s*\|\s*$/;

function toPosixPath(filePath) {
    return filePath.split(path.sep).join('/');
}

function toRepoRelative(repositoryRoot, absolutePath) {
    return toPosixPath(path.relative(repositoryRoot, absolutePath));
}

function walk(directory) {
    return readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
        const entryPath = path.join(directory, entry.name);
        return entry.isDirectory() ? walk(entryPath) : [entryPath];
    });
}

function markdownFiles(directory) {
    return walk(directory).filter(file => file.endsWith('.md'));
}

function readmeMarkdownFiles(directory) {
    if (!existsSync(directory) || !statSync(directory).isDirectory()) {
        return [];
    }
    return walk(directory).filter(file => /^README.*\.md$/.test(path.basename(file)));
}

export function collectRepoMarkdownFiles(repositoryRoot = DEFAULT_REPOSITORY_ROOT) {
    const files = new Set();

    for (const relPath of REPO_MARKDOWN_SINGLE_FILES) {
        const absPath = path.join(repositoryRoot, relPath);
        if (existsSync(absPath) && statSync(absPath).isFile()) {
            files.add(absPath);
        }
    }

    const agentsDir = path.join(repositoryRoot, 'docs/agents');
    if (existsSync(agentsDir) && statSync(agentsDir).isDirectory()) {
        for (const entry of readdirSync(agentsDir, { withFileTypes: true })) {
            if (entry.isFile() && entry.name.endsWith('.md')) {
                files.add(path.join(agentsDir, entry.name));
            }
        }
    }

    for (const relDir of REPO_README_SCAN_DIRS) {
        for (const file of readmeMarkdownFiles(path.join(repositoryRoot, relDir))) {
            files.add(file);
        }
    }

    return [...files].sort();
}

export function checkVsagDocsUrlsInContent(content, fileLabel = '<markdown>') {
    const errors = [];

    for (const { line, lineNumber } of markdownLinesOutsideFencesContent(content)) {
        const withoutInlineCode = line
            .replace(/(`+)[\s\S]*?\1/g, ' ')
            .replace(/`[^`]*`/g, ' ');
        const reportedOnLine = new Set();
        for (const match of withoutInlineCode.matchAll(VSAG_DOCS_URL_CANDIDATE_PATTERN)) {
            const url = match[0].replace(/[.,;:!?]+$/, '');
            if (!VALID_VSAG_DOCS_URL_PATTERN.test(url) && !reportedOnLine.has(url)) {
                reportedOnLine.add(url);
                errors.push(
                    `${fileLabel}:${lineNumber}: vsag.io/docs URL "${url}" must start with ` +
                        '"https://vsag.io/docs/en/", "https://vsag.io/docs/zh/", or ' +
                        '"https://vsag.io/docs/schemas/"'
                );
            }
        }
    }

    return errors;
}

function findClosingBackticks(text, startIndex, tickLength) {
    let cursor = startIndex;
    while (cursor < text.length) {
        if (text[cursor] !== '`') {
            cursor += 1;
            continue;
        }
        let runLength = 1;
        while (cursor + runLength < text.length && text[cursor + runLength] === '`') {
            runLength += 1;
        }
        if (runLength === tickLength) {
            return cursor;
        }
        cursor += runLength;
    }
    return -1;
}

export function markdownLinesOutsideFencesContent(content) {
    const lines = content.split(/\r?\n/);
    let fenceMarker = null;

    return lines.map((line, index) => {
        const fence = line.match(/^\s*(`{3,}|~{3,})/);
        if (fence !== null) {
            if (fenceMarker === null) {
                fenceMarker = fence[1];
            } else if (
                fence[1][0] === fenceMarker[0] &&
                fence[1].length >= fenceMarker.length &&
                /^\s*(`{3,}|~{3,})\s*$/.test(line)
            ) {
                fenceMarker = null;
            }
            return { line: '', lineNumber: index + 1 };
        }
        return { line: fenceMarker === null ? line : '', lineNumber: index + 1 };
    });
}

export function markdownLinesOutsideFences(file) {
    return markdownLinesOutsideFencesContent(readFileSync(file, 'utf8'));
}

export function markdownLinesOutsideFencesAndCommentsContent(content) {
    const lines = content.split(/\r?\n/);
    let fenceMarker = null;
    let inHtmlComment = false;

    return lines.map((rawLine, index) => {
        const lineNumber = index + 1;
        if (!inHtmlComment) {
            const fence = rawLine.match(/^\s*(`{3,}|~{3,})/);
            if (fence !== null) {
                if (fenceMarker === null) {
                    fenceMarker = fence[1];
                } else if (
                    fence[1][0] === fenceMarker[0] &&
                    fence[1].length >= fenceMarker.length &&
                    /^\s*(`{3,}|~{3,})\s*$/.test(rawLine)
                ) {
                    fenceMarker = null;
                }
                return { line: '', lineNumber };
            }
        }

        if (fenceMarker !== null) {
            return { line: '', lineNumber };
        }

        let output = '';
        let cursor = 0;
        while (cursor < rawLine.length) {
            if (inHtmlComment) {
                const closeIndex = rawLine.indexOf('-->', cursor);
                if (closeIndex === -1) {
                    cursor = rawLine.length;
                } else {
                    inHtmlComment = false;
                    output += ' ';
                    cursor = closeIndex + 3;
                }
                continue;
            }

            if (rawLine[cursor] === '`') {
                let tickLength = 1;
                while (
                    cursor + tickLength < rawLine.length &&
                    rawLine[cursor + tickLength] === '`'
                ) {
                    tickLength += 1;
                }
                const closeIndex = findClosingBackticks(
                    rawLine,
                    cursor + tickLength,
                    tickLength
                );
                if (closeIndex !== -1) {
                    output += rawLine.slice(cursor, closeIndex + tickLength);
                    cursor = closeIndex + tickLength;
                    continue;
                }
                output += rawLine.slice(cursor, cursor + tickLength);
                cursor += tickLength;
                continue;
            }

            if (rawLine.startsWith('<!--', cursor)) {
                inHtmlComment = true;
                cursor += 4;
                continue;
            }

            output += rawLine[cursor];
            cursor += 1;
        }

        return { line: output, lineNumber };
    });
}

export function headingSlug(text) {
    return text
        .replace(/<[^>]+>/g, '')
        .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
        .replace(/`([^`]*)`/g, '$1')
        .trim()
        .toLowerCase()
        .replace(/\s/g, '-')
        .replace(/[^\p{Letter}\p{Number}_-]/gu, '');
}

export function anchorsForContent(content) {
    const anchors = new Set();
    const occurrences = new Map();

    for (const { line } of markdownLinesOutsideFencesContent(content)) {
        const explicitAnchors = line.matchAll(
            /<(?:a\s+[^>]*id|[^>]+\s+id)=["']([^"']+)["'][^>]*>/g
        );
        for (const match of explicitAnchors) {
            anchors.add(match[1]);
        }

        const heading = line.match(/^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$/);
        if (heading === null) {
            continue;
        }
        const base = headingSlug(heading[1]);
        const occurrence = occurrences.get(base) ?? 0;
        occurrences.set(base, occurrence + 1);
        anchors.add(occurrence === 0 ? base : `${base}-${occurrence}`);
    }
    return anchors;
}

export function anchorsFor(file) {
    return anchorsForContent(readFileSync(file, 'utf8'));
}

function splitLinkTarget(rawTarget) {
    let target = rawTarget.trim();
    if (target.startsWith('<') && target.includes('>')) {
        target = target.slice(1, target.indexOf('>'));
    } else {
        target = target.split(/\s+["']/)[0];
    }
    const hashIndex = target.indexOf('#');
    const filePart = hashIndex === -1 ? target : target.slice(0, hashIndex);
    const anchor = hashIndex === -1 ? '' : decodeURIComponent(target.slice(hashIndex + 1));
    return { filePart: decodeURIComponent(filePart.split('?')[0]), anchor };
}

function resolveMarkdownTarget(sourceFile, filePart) {
    let target = filePart === '' ? sourceFile : path.resolve(path.dirname(sourceFile), filePart);
    if (existsSync(target) && statSync(target).isDirectory()) {
        target = path.join(target, 'README.md');
    }
    return target;
}

function parseSummaryListedPages(summaryPath) {
    const summary = readFileSync(summaryPath, 'utf8');
    return new Set(
        [...summary.matchAll(/\]\(([^)#]+\.md)(?:#[^)]+)?\)/g)].map(match =>
            toPosixPath(path.normalize(match[1]))
        )
    );
}

export function hasDocMetadataComment(content) {
    const normalized = content.startsWith('\uFEFF') ? content.slice(1) : content;
    if (/^\s*<!--\s*vsag-doc\b/.test(normalized)) {
        return true;
    }
    for (const { line } of markdownLinesOutsideFencesContent(normalized)) {
        const withoutInlineCode = line.replace(/(`+)[\s\S]*?\1/g, '');
        if (/<!--\s*vsag-doc\b/.test(withoutInlineCode)) {
            return true;
        }
    }
    return false;
}

export function parseDocMetadata(content, fileLabel = '<markdown>') {
    const normalized = content.startsWith('\uFEFF') ? content.slice(1) : content;
    if (!/^<!--\s*vsag-doc(?=[ \t]*\r?\n|[ \t]|-->)/.test(normalized)) {
        if (hasDocMetadataComment(normalized)) {
            return {
                metadata: null,
                errors: [
                    `${fileLabel}:1: <!-- vsag-doc --> metadata comment must appear on line 1`
                ]
            };
        }
        return {
            metadata: null,
            errors: [`${fileLabel}:1: missing required <!-- vsag-doc --> metadata comment`]
        };
    }

    const topBlock = normalized.match(/^<!--\s*vsag-doc(?=[ \t]*\r?\n|[ \t]|-->)([\s\S]*?)-->/);
    if (topBlock === null) {
        return {
            metadata: null,
            errors: [`${fileLabel}:1: unclosed <!-- vsag-doc --> metadata comment`]
        };
    }

    const bodyLines = topBlock[1].split(/\r?\n/);
    const fields = new Map();
    const parseErrors = [];

    for (const [index, rawLine] of bodyLines.entries()) {
        const lineNumber = index + 1;
        const trimmed = rawLine.trim();
        if (trimmed === '') {
            continue;
        }
        const entry = trimmed.match(/^([A-Za-z0-9_-]+)\s*:\s*(.*)$/);
        if (entry === null) {
            parseErrors.push(`${fileLabel}:${lineNumber}: invalid vsag-doc line "${trimmed}"`);
            continue;
        }
        const [, key, rawValue] = entry;
        const value = rawValue.trim();
        if (!ALLOWED_METADATA_KEYS.has(key)) {
            parseErrors.push(
                `${fileLabel}:${lineNumber}: unknown vsag-doc metadata key "${key}"`
            );
            continue;
        }
        if (fields.has(key)) {
            parseErrors.push(
                `${fileLabel}:${lineNumber}: duplicate vsag-doc metadata key "${key}"`
            );
            continue;
        }
        fields.set(key, { value, lineNumber });
    }

    for (const requiredKey of REQUIRED_METADATA_KEYS) {
        if (!fields.has(requiredKey)) {
            parseErrors.push(
                `${fileLabel}:1: missing required vsag-doc metadata key "${requiredKey}"`
            );
        }
    }

    if (fields.has('tier') && !VALID_DOC_TIERS.has(fields.get('tier').value)) {
        const { value, lineNumber } = fields.get('tier');
        parseErrors.push(
            `${fileLabel}:${lineNumber}: invalid vsag-doc tier "${value}" (expected 1, 2, or 3)`
        );
    }

    if (fields.has('category') && !VALID_DOC_CATEGORIES.has(fields.get('category').value)) {
        const { value, lineNumber } = fields.get('category');
        parseErrors.push(
            `${fileLabel}:${lineNumber}: invalid vsag-doc category "${value}" ` +
                '(expected guide, index, quantizer, api, or project)'
        );
    }

    if (fields.has('status') && !VALID_DOC_STATUSES.has(fields.get('status').value)) {
        const { value, lineNumber } = fields.get('status');
        parseErrors.push(
            `${fileLabel}:${lineNumber}: invalid vsag-doc status "${value}" ` +
                '(expected recommended, specialized, experimental, or legacy)'
        );
    }

    const languages = [];
    if (fields.has('languages')) {
        const { value: rawLanguages, lineNumber } = fields.get('languages');
        const tokens = rawLanguages.split(',').map(token => token.trim());
        if (rawLanguages === '' || tokens.some(token => token === '')) {
            parseErrors.push(
                `${fileLabel}:${lineNumber}: invalid vsag-doc languages "${rawLanguages}"`
            );
        } else {
            for (const language of tokens) {
                if (!VALID_DOC_LANGUAGES.has(language)) {
                    parseErrors.push(
                        `${fileLabel}:${lineNumber}: invalid vsag-doc language "${language}" ` +
                            '(expected cpp, python, c, or typescript)'
                    );
                } else if (languages.includes(language)) {
                    parseErrors.push(
                        `${fileLabel}:${lineNumber}: duplicate vsag-doc language "${language}"`
                    );
                } else {
                    languages.push(language);
                }
            }
        }
    }

    if (parseErrors.length > 0) {
        return { metadata: null, errors: parseErrors };
    }

    return {
        metadata: {
            tier: fields.get('tier').value,
            category: fields.get('category').value,
            status: fields.get('status').value,
            languages
        },
        errors: []
    };
}

export function checkCallerOnlyLeaksInContent(content, fileLabel = '<markdown>') {
    const leakErrors = [];

    for (const { line, lineNumber } of markdownLinesOutsideFencesAndCommentsContent(content)) {
        for (const srcMatch of line.matchAll(INTERNAL_SRC_PATH_PATTERN)) {
            leakErrors.push(
                `${fileLabel}:${lineNumber}: internal implementation path "${srcMatch[1]}" ` +
                    'is not allowed in caller-facing docs'
            );
        }

        for (const testMatch of line.matchAll(UNIT_TEST_FILE_PATTERN)) {
            leakErrors.push(
                `${fileLabel}:${lineNumber}: unit-test filename "${testMatch[1]}" ` +
                    'is not allowed in caller-facing docs'
            );
        }

        for (const prMatch of line.matchAll(PR_HISTORY_NOTE_PATTERN)) {
            leakErrors.push(
                `${fileLabel}:${lineNumber}: pull-request history note "${prMatch[1]}" ` +
                    'is not allowed in caller-facing docs'
            );
        }
    }

    return leakErrors;
}

export function isTableDelimiterRow(line) {
    return TABLE_DELIMITER_PATTERN.test(line) || SINGLE_COLUMN_TABLE_DELIMITER_PATTERN.test(line);
}

export function splitMarkdownTableRow(line) {
    const trimmed = line.trim();
    if (trimmed === '') {
        return null;
    }

    const cells = [];
    let current = '';
    let cursor = 0;
    let sawUnescapedPipe = false;
    let endedWithDelimiterPipe = false;

    while (cursor < trimmed.length) {
        if (trimmed[cursor] === '\\' && cursor + 1 < trimmed.length) {
            current += trimmed.slice(cursor, cursor + 2);
            cursor += 2;
            endedWithDelimiterPipe = false;
            continue;
        }

        if (trimmed[cursor] === '`') {
            let tickLength = 1;
            while (cursor + tickLength < trimmed.length && trimmed[cursor + tickLength] === '`') {
                tickLength += 1;
            }
            const closeIndex = findClosingBackticks(trimmed, cursor + tickLength, tickLength);
            if (closeIndex !== -1) {
                current += trimmed.slice(cursor, closeIndex + tickLength);
                cursor = closeIndex + tickLength;
                endedWithDelimiterPipe = false;
                continue;
            }
            current += trimmed.slice(cursor, cursor + tickLength);
            cursor += tickLength;
            endedWithDelimiterPipe = false;
            continue;
        }

        if (trimmed[cursor] === '|') {
            sawUnescapedPipe = true;
            cells.push(current);
            current = '';
            cursor += 1;
            endedWithDelimiterPipe = true;
            continue;
        }

        current += trimmed[cursor];
        cursor += 1;
        endedWithDelimiterPipe = false;
    }

    if (!sawUnescapedPipe) {
        return null;
    }

    cells.push(current);
    if (trimmed.startsWith('|')) {
        cells.shift();
    }
    if (endedWithDelimiterPipe && cells.length > 0) {
        cells.pop();
    }
    return cells;
}

export function computeCellProse(cell) {
    return cell
        .replace(/\\\|/g, '|')
        .replace(/(`+)[\s\S]*?\1/g, '')
        .replace(/`[^`]*`/g, '')
        .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
        .replace(/<[^>]+>/g, ' ');
}

export function countEnglishWords(prose) {
    return prose.trim().split(/\s+/).filter(Boolean).length;
}

export function countChineseNonWhitespaceChars(prose) {
    return prose.replace(/\s+/g, '').length;
}

export function checkTableCellBrevityInContent(content, language, fileLabel = '<markdown>') {
    const tableErrors = [];
    const lines = markdownLinesOutsideFencesAndCommentsContent(content);

    const validateCells = (cells, lineNumber) => {
        for (const [cellIndex, cell] of cells.entries()) {
            const prose = computeCellProse(cell);
            if (language === 'en') {
                const wordCount = countEnglishWords(prose);
                if (wordCount > EN_TABLE_CELL_WORD_LIMIT) {
                    tableErrors.push(
                        `${fileLabel}:${lineNumber}: table cell ${cellIndex + 1} exceeds ` +
                            `${EN_TABLE_CELL_WORD_LIMIT} English prose words (${wordCount} words)`
                    );
                }
            } else if (language === 'zh') {
                const charCount = countChineseNonWhitespaceChars(prose);
                if (charCount > ZH_TABLE_CELL_CHAR_LIMIT) {
                    tableErrors.push(
                        `${fileLabel}:${lineNumber}: table cell ${cellIndex + 1} exceeds ` +
                            `${ZH_TABLE_CELL_CHAR_LIMIT} Chinese non-whitespace characters ` +
                            `(${charCount} chars)`
                    );
                }
            }
        }
    };

    let index = 0;
    while (index < lines.length) {
        const headerCells = splitMarkdownTableRow(lines[index].line);
        if (
            headerCells !== null &&
            index + 1 < lines.length &&
            isTableDelimiterRow(lines[index + 1].line)
        ) {
            validateCells(headerCells, lines[index].lineNumber);
            index += 2;
            while (index < lines.length) {
                if (isTableDelimiterRow(lines[index].line)) {
                    index += 1;
                    continue;
                }
                const dataCells = splitMarkdownTableRow(lines[index].line);
                if (dataCells === null) {
                    break;
                }
                validateCells(dataCells, lines[index].lineNumber);
                index += 1;
            }
            continue;
        }
        index += 1;
    }

    return tableErrors;
}

function stripTomlComment(line) {
    let quote = null;
    let escaped = false;

    for (let index = 0; index < line.length; index += 1) {
        const ch = line[index];
        if (quote === '"') {
            if (escaped) {
                escaped = false;
            } else if (ch === '\\') {
                escaped = true;
            } else if (ch === '"') {
                quote = null;
            }
            continue;
        }
        if (quote === "'") {
            if (ch === "'") {
                quote = null;
            }
            continue;
        }
        if (ch === '"' || ch === "'") {
            quote = ch;
            continue;
        }
        if (ch === '#') {
            return line.slice(0, index);
        }
    }
    return line;
}

export function parseBookTomlRedirects(tomlContent, fileLabel = 'book.toml') {
    const redirects = new Map();
    const parseErrors = [];
    let currentSection = '';

    for (const [index, rawLine] of tomlContent.split(/\r?\n/).entries()) {
        const lineNumber = index + 1;
        const cleaned = stripTomlComment(rawLine).trim();
        if (cleaned === '') {
            continue;
        }

        const arrayTable = cleaned.match(/^\[\[([^\]]+)\]\]$/);
        if (arrayTable !== null) {
            currentSection = arrayTable[1].trim();
            continue;
        }

        const sectionHeader = cleaned.match(/^\[([^\]]+)\]$/);
        if (sectionHeader !== null) {
            currentSection = sectionHeader[1].trim();
            continue;
        }

        if (currentSection !== 'output.html.redirect') {
            continue;
        }

        const entry = cleaned.match(
            /^(?:"((?:\\.|[^"\\])*)"|'([^']*)'|([A-Za-z0-9_.-]+))\s*=\s*(?:"((?:\\.|[^"\\])*)"|'([^']*)')$/
        );
        if (entry === null) {
            parseErrors.push(
                `${fileLabel}:${lineNumber}: invalid [output.html.redirect] entry "${cleaned}"`
            );
            continue;
        }

        const sourceKey =
            entry[1] !== undefined
                ? entry[1].replace(/\\(["\\])/g, '$1')
                : (entry[2] ?? entry[3]);
        const targetValue =
            entry[4] !== undefined ? entry[4].replace(/\\(["\\])/g, '$1') : entry[5];

        if (redirects.has(sourceKey)) {
            parseErrors.push(
                `${fileLabel}:${lineNumber}: duplicate redirect source key "${sourceKey}"`
            );
            continue;
        }
        redirects.set(sourceKey, { target: targetValue, lineNumber });
    }

    return { redirects, errors: parseErrors };
}

function activeBookRoots(repositoryRoot, includeBlogs) {
    const roots = [...DOCS_ROOTS];
    if (includeBlogs) {
        roots.push(...BLOG_ROOTS);
    }
    return roots.map(relRoot => ({
        relRoot,
        absRoot: path.join(repositoryRoot, relRoot)
    }));
}

export function checkMarkdownLinks({
    repositoryRoot = DEFAULT_REPOSITORY_ROOT,
    includeBlogs = true
} = {}) {
    const errors = [];
    const anchorCache = new Map();

    for (const { absRoot } of activeBookRoots(repositoryRoot, includeBlogs)) {
        for (const file of markdownFiles(absRoot)) {
            const relFile = toRepoRelative(repositoryRoot, file);
            const content = readFileSync(file, 'utf8');
            errors.push(...checkVsagDocsUrlsInContent(content, relFile));
            for (const { line, lineNumber } of markdownLinesOutsideFencesContent(content)) {
                const withoutInlineCode = line
                    .replace(/(`+)[\s\S]*?\1/g, '')
                    .replace(/`[^`]*`/g, '');
                for (const match of withoutInlineCode.matchAll(/!?\[[^\]]*\]\(([^)]+)\)/g)) {
                    const rawTarget = match[1];
                    if (
                        /^(?:https?:|mailto:|data:)/.test(rawTarget) ||
                        rawTarget.startsWith('/')
                    ) {
                        continue;
                    }
                    const { filePart, anchor } = splitLinkTarget(rawTarget);
                    if (path.basename(file) !== 'SUMMARY.md' && filePart.endsWith('README.md')) {
                        errors.push(
                            `${relFile}:${lineNumber}: inline README.md link renders as missing ` +
                                'README.html; link to the directory instead'
                        );
                    }
                    const target = resolveMarkdownTarget(file, filePart);
                    if (!existsSync(target)) {
                        errors.push(
                            `${relFile}:${lineNumber}: missing local link target ${rawTarget}`
                        );
                        continue;
                    }
                    if (anchor === '' || !target.endsWith('.md')) {
                        continue;
                    }
                    if (!anchorCache.has(target)) {
                        anchorCache.set(target, anchorsFor(target));
                    }
                    if (!anchorCache.get(target).has(anchor)) {
                        errors.push(`${relFile}:${lineNumber}: missing anchor ${rawTarget}`);
                    }
                }
            }
        }
    }

    return errors;
}

export function checkRepoMarkdownLinks({ repositoryRoot = DEFAULT_REPOSITORY_ROOT } = {}) {
    const errors = [];
    const anchorCache = new Map();

    const validateRepoRelativeTarget = (file, relFile, lineNumber, rawTarget) => {
        const trimmed = rawTarget.trim();
        if (
            trimmed === '' ||
            /^(?:https?:|mailto:|data:|tel:)/.test(trimmed) ||
            trimmed.startsWith('/')
        ) {
            return;
        }

        const { filePart, anchor } = splitLinkTarget(trimmed);
        if (filePart === '' && anchor === '') {
            return;
        }

        let target = filePart === '' ? file : path.resolve(path.dirname(file), filePart);
        if (!existsSync(target)) {
            errors.push(`${relFile}:${lineNumber}: missing local link target ${rawTarget}`);
            return;
        }

        if (statSync(target).isDirectory()) {
            if (anchor === '') {
                return;
            }
            target = path.join(target, 'README.md');
            if (!existsSync(target)) {
                errors.push(`${relFile}:${lineNumber}: missing local link target ${rawTarget}`);
                return;
            }
        }

        if (anchor === '' || !target.endsWith('.md')) {
            return;
        }
        if (!anchorCache.has(target)) {
            anchorCache.set(target, anchorsFor(target));
        }
        if (!anchorCache.get(target).has(anchor)) {
            errors.push(`${relFile}:${lineNumber}: missing anchor ${rawTarget}`);
        }
    };

    for (const file of collectRepoMarkdownFiles(repositoryRoot)) {
        const relFile = toRepoRelative(repositoryRoot, file);
        const content = readFileSync(file, 'utf8');
        errors.push(...checkVsagDocsUrlsInContent(content, relFile));

        for (const { line, lineNumber } of markdownLinesOutsideFencesAndCommentsContent(content)) {
            const withoutInlineCode = line
                .replace(/(`+)[\s\S]*?\1/g, '')
                .replace(/`[^`]*`/g, '');
            if (/^\s*\[\/\/\]:\s*#/.test(withoutInlineCode)) {
                continue;
            }
            for (const match of withoutInlineCode.matchAll(/!?\[[^\]]*\]\(([^)]+)\)/g)) {
                validateRepoRelativeTarget(file, relFile, lineNumber, match[1]);
            }
            const refDef = withoutInlineCode.match(/^\s{0,3}\[[^\]]+\]:\s*(\S+)/);
            if (refDef !== null) {
                validateRepoRelativeTarget(file, relFile, lineNumber, refDef[1]);
            }
        }
    }

    return errors;
}

export function checkBookNavigation({
    repositoryRoot = DEFAULT_REPOSITORY_ROOT,
    includeBlogs = true
} = {}) {
    const errors = [];

    for (const { absRoot } of activeBookRoots(repositoryRoot, includeBlogs)) {
        const summaryPath = path.join(absRoot, 'SUMMARY.md');
        const relSummary = toRepoRelative(repositoryRoot, summaryPath);
        const listedPages = parseSummaryListedPages(summaryPath);
        const pages = markdownFiles(absRoot)
            .map(file => toPosixPath(path.relative(absRoot, file)))
            .filter(file => file !== 'SUMMARY.md');

        for (const page of pages) {
            if (!listedPages.has(page)) {
                errors.push(`${relSummary}: page is missing from navigation: ${page}`);
            }
        }
        for (const page of listedPages) {
            if (!existsSync(path.join(absRoot, page))) {
                errors.push(`${relSummary}: navigation target does not exist: ${page}`);
            }
        }
    }

    return errors;
}

export function checkLanguageParity({ repositoryRoot = DEFAULT_REPOSITORY_ROOT } = {}) {
    const errors = [];
    const [englishRelRoot, chineseRelRoot] = DOCS_ROOTS;
    const englishAbsRoot = path.join(repositoryRoot, englishRelRoot);
    const chineseAbsRoot = path.join(repositoryRoot, chineseRelRoot);

    const englishFiles = new Set(
        walk(englishAbsRoot).map(file => toPosixPath(path.relative(englishAbsRoot, file)))
    );
    const chineseFiles = new Set(
        walk(chineseAbsRoot).map(file => toPosixPath(path.relative(chineseAbsRoot, file)))
    );

    for (const file of englishFiles) {
        if (!chineseFiles.has(file)) {
            errors.push(`${englishRelRoot}: missing Chinese counterpart: ${file}`);
        }
    }
    for (const file of chineseFiles) {
        if (!englishFiles.has(file)) {
            errors.push(`${chineseRelRoot}: missing English counterpart: ${file}`);
        }
    }

    return errors;
}

export function checkReferencedRepositoryPaths({
    repositoryRoot = DEFAULT_REPOSITORY_ROOT,
    includeBlogs = true
} = {}) {
    const errors = [];
    const pathPattern =
        /`((?:examples|include|src|tools|python|python_bindings|tests|scripts|docs)\/[A-Za-z0-9_./+-]+\.(?:h|hpp|cpp|c|py|ts|js|mjs|md|yml|yaml|json|toml|sh|cmake))`/g;

    for (const { absRoot } of activeBookRoots(repositoryRoot, includeBlogs)) {
        for (const file of markdownFiles(absRoot)) {
            const relFile = toRepoRelative(repositoryRoot, file);
            const lines = readFileSync(file, 'utf8').split(/\r?\n/);
            for (const [index, line] of lines.entries()) {
                for (const match of line.matchAll(pathPattern)) {
                    if (!existsSync(path.join(repositoryRoot, match[1]))) {
                        errors.push(
                            `${relFile}:${index + 1}: missing repository path ${match[1]}`
                        );
                    }
                }
            }
        }
    }

    return errors;
}

export function checkDocsStyleAndMetadata({ repositoryRoot = DEFAULT_REPOSITORY_ROOT } = {}) {
    const errors = [];
    const [englishRelRoot, chineseRelRoot] = DOCS_ROOTS;
    const englishAbsRoot = path.join(repositoryRoot, englishRelRoot);
    const chineseAbsRoot = path.join(repositoryRoot, chineseRelRoot);

    const allDocPages = new Set();

    for (const absRoot of [englishAbsRoot, chineseAbsRoot]) {
        if (!existsSync(absRoot)) {
            continue;
        }
        for (const file of markdownFiles(absRoot)) {
            const relPage = toPosixPath(path.relative(absRoot, file));
            if (relPage === 'SUMMARY.md') {
                continue;
            }
            allDocPages.add(relPage);
        }
    }

    for (const relPage of [...allDocPages].sort()) {
        const enAbsPath = path.join(englishAbsRoot, relPage);
        const zhAbsPath = path.join(chineseAbsRoot, relPage);
        const enLabel = `${englishRelRoot}/${relPage}`;
        const zhLabel = `${chineseRelRoot}/${relPage}`;

        let enMetadata = null;
        let zhMetadata = null;

        if (existsSync(enAbsPath)) {
            const enContent = readFileSync(enAbsPath, 'utf8');
            const parsedEn = parseDocMetadata(enContent, enLabel);
            errors.push(...parsedEn.errors);
            enMetadata = parsedEn.metadata;
            if (enMetadata?.category !== 'project') {
                errors.push(...checkCallerOnlyLeaksInContent(enContent, enLabel));
            }
            errors.push(...checkTableCellBrevityInContent(enContent, 'en', enLabel));
        }

        if (existsSync(zhAbsPath)) {
            const zhContent = readFileSync(zhAbsPath, 'utf8');
            const parsedZh = parseDocMetadata(zhContent, zhLabel);
            errors.push(...parsedZh.errors);
            zhMetadata = parsedZh.metadata;
            if (zhMetadata?.category !== 'project') {
                errors.push(...checkCallerOnlyLeaksInContent(zhContent, zhLabel));
            }
            errors.push(...checkTableCellBrevityInContent(zhContent, 'zh', zhLabel));
        }

        if (enMetadata !== null && zhMetadata !== null) {
            for (const key of ['tier', 'category', 'status']) {
                if (enMetadata[key] !== zhMetadata[key]) {
                    errors.push(
                        `${zhLabel}:1: vsag-doc "${key}" mismatch with English counterpart ` +
                            `("${zhMetadata[key]}" vs "${enMetadata[key]}")`
                    );
                }
            }
        }
    }

    return errors;
}

export const checkStrictMigratedDocs = checkDocsStyleAndMetadata;

function resolveRedirectTarget(srcDir, sourceKey, rawTarget) {
    const trimmedTarget = rawTarget.trim();
    if (trimmedTarget === '' || /^[A-Za-z][A-Za-z0-9+.-]*:/.test(trimmedTarget)) {
        return {
            error: `redirect "${sourceKey}" target "${rawTarget}" must be a relative local HTML path`
        };
    }

    const hashIndex = trimmedTarget.indexOf('#');
    const rawPathPart = (
        hashIndex === -1 ? trimmedTarget : trimmedTarget.slice(0, hashIndex)
    ).split('?')[0];
    const anchor =
        hashIndex === -1 ? '' : decodeURIComponent(trimmedTarget.slice(hashIndex + 1));

    if (rawPathPart === '') {
        return {
            error: `redirect "${sourceKey}" target "${rawTarget}" is missing a target page path`
        };
    }

    const sourceRel = sourceKey.replace(/^\/+/, '');
    const sourceDir = path.dirname(path.join(srcDir, sourceRel));
    const baseDir = rawPathPart.startsWith('/') ? srcDir : sourceDir;
    const relativeTarget = rawPathPart.startsWith('/')
        ? rawPathPart.replace(/^\/+/, '')
        : rawPathPart;

    let targetMdPath;
    if (rawPathPart.endsWith('/')) {
        targetMdPath = path.resolve(baseDir, relativeTarget, 'README.md');
    } else if (relativeTarget === 'index.html' || relativeTarget.endsWith('/index.html')) {
        const resolvedIndex = path.resolve(baseDir, relativeTarget);
        targetMdPath = path.join(path.dirname(resolvedIndex), 'README.md');
    } else if (relativeTarget.endsWith('.html')) {
        targetMdPath = path.resolve(baseDir, `${relativeTarget.slice(0, -5)}.md`);
    } else {
        return {
            error: `redirect "${sourceKey}" target "${rawTarget}" must end with ".html" or "/"`
        };
    }

    const relToSrc = path.relative(srcDir, targetMdPath);
    if (relToSrc.startsWith('..') || path.isAbsolute(relToSrc)) {
        return {
            error: `redirect "${sourceKey}" target "${rawTarget}" resolves outside book src directory`
        };
    }

    return {
        targetMdPath,
        targetRelMd: toPosixPath(relToSrc),
        anchor
    };
}

export function checkBookRedirects({ repositoryRoot = DEFAULT_REPOSITORY_ROOT } = {}) {
    const errors = [];
    const enBookTomlLabel = 'docs/docs/en/book.toml';
    const zhBookTomlLabel = 'docs/docs/zh/book.toml';
    const enBookTomlPath = path.join(repositoryRoot, enBookTomlLabel);
    const zhBookTomlPath = path.join(repositoryRoot, zhBookTomlLabel);

    if (!existsSync(enBookTomlPath)) {
        errors.push(`${enBookTomlLabel}: missing book.toml`);
    }
    if (!existsSync(zhBookTomlPath)) {
        errors.push(`${zhBookTomlLabel}: missing book.toml`);
    }
    if (errors.length > 0) {
        return errors;
    }

    const parsedEn = parseBookTomlRedirects(readFileSync(enBookTomlPath, 'utf8'), enBookTomlLabel);
    const parsedZh = parseBookTomlRedirects(readFileSync(zhBookTomlPath, 'utf8'), zhBookTomlLabel);
    errors.push(...parsedEn.errors, ...parsedZh.errors);

    for (const [sourceKey, { lineNumber }] of parsedEn.redirects.entries()) {
        if (!parsedZh.redirects.has(sourceKey)) {
            errors.push(
                `${zhBookTomlLabel}: missing redirect source key "${sourceKey}" ` +
                    `(declared at ${enBookTomlLabel}:${lineNumber})`
            );
        }
    }
    for (const [sourceKey, { lineNumber }] of parsedZh.redirects.entries()) {
        if (!parsedEn.redirects.has(sourceKey)) {
            errors.push(
                `${enBookTomlLabel}: missing redirect source key "${sourceKey}" ` +
                    `(declared at ${zhBookTomlLabel}:${lineNumber})`
            );
        }
    }

    const anchorCache = new Map();
    const books = [
        {
            bookTomlLabel: enBookTomlLabel,
            srcDir: path.join(repositoryRoot, 'docs/docs/en/src'),
            redirects: parsedEn.redirects
        },
        {
            bookTomlLabel: zhBookTomlLabel,
            srcDir: path.join(repositoryRoot, 'docs/docs/zh/src'),
            redirects: parsedZh.redirects
        }
    ];

    for (const { bookTomlLabel, srcDir, redirects } of books) {
        const summaryPath = path.join(srcDir, 'SUMMARY.md');
        const listedPages = existsSync(summaryPath)
            ? parseSummaryListedPages(summaryPath)
            : new Set();

        for (const [sourceKey, { target, lineNumber }] of redirects.entries()) {
            const hasValidHtmlShape =
                sourceKey.startsWith('/') &&
                sourceKey.endsWith('.html') &&
                path.posix.basename(sourceKey) !== '.html';

            if (!hasValidHtmlShape) {
                errors.push(
                    `${bookTomlLabel}:${lineNumber}: redirect source "${sourceKey}" ` +
                        'must start with "/" and end with ".html"'
                );
                continue;
            }

            const sourceRelHtml = sourceKey.slice(1);
            const collidingCandidates = [
                path.join(srcDir, `${sourceRelHtml.slice(0, -5)}.md`)
            ];
            if (path.posix.basename(sourceRelHtml) === 'index.html') {
                collidingCandidates.push(
                    path.join(srcDir, path.dirname(sourceRelHtml), 'README.md')
                );
            }
            for (const candidate of collidingCandidates) {
                if (existsSync(candidate)) {
                    errors.push(
                        `${bookTomlLabel}:${lineNumber}: redirect source "${sourceKey}" ` +
                            `collides with existing source file ${toRepoRelative(repositoryRoot, candidate)}`
                    );
                }
            }

            const resolved = resolveRedirectTarget(srcDir, sourceKey, target);
            if (resolved.error !== undefined) {
                errors.push(`${bookTomlLabel}:${lineNumber}: ${resolved.error}`);
                continue;
            }

            const { targetMdPath, targetRelMd, anchor } = resolved;
            if (!existsSync(targetMdPath)) {
                errors.push(
                    `${bookTomlLabel}:${lineNumber}: redirect "${sourceKey}" target "${target}" ` +
                        `does not exist (${toRepoRelative(repositoryRoot, targetMdPath)})`
                );
                continue;
            }

            if (!listedPages.has(targetRelMd)) {
                errors.push(
                    `${bookTomlLabel}:${lineNumber}: redirect "${sourceKey}" target "${target}" ` +
                        `(${targetRelMd}) is not listed in SUMMARY.md`
                );
            }

            if (anchor !== '') {
                if (!anchorCache.has(targetMdPath)) {
                    anchorCache.set(targetMdPath, anchorsFor(targetMdPath));
                }
                if (!anchorCache.get(targetMdPath).has(anchor)) {
                    errors.push(
                        `${bookTomlLabel}:${lineNumber}: redirect "${sourceKey}" target "${target}" ` +
                            `is missing anchor "#${anchor}" in ${toRepoRelative(repositoryRoot, targetMdPath)}`
                    );
                }
            }
        }
    }

    return errors;
}

export function validateDocumentation(options = {}) {
    const repositoryRoot = options.repositoryRoot ?? DEFAULT_REPOSITORY_ROOT;
    const includeRepoLinks = options.includeRepoLinks ?? true;
    const includeSchemas = options.includeSchemas ?? true;
    const includeParamTruth = options.includeParamTruth ?? true;
    const includeDocSnippets = options.includeDocSnippets ?? true;
    const includeLlmsBundles =
        options.includeLlmsBundles ??
        (repositoryRoot === DEFAULT_REPOSITORY_ROOT ||
            existsSync(path.join(repositoryRoot, 'docs/landing')));

    return [
        ...checkLanguageParity(options),
        ...checkBookNavigation(options),
        ...checkMarkdownLinks(options),
        ...(includeRepoLinks ? checkRepoMarkdownLinks(options) : []),
        ...checkReferencedRepositoryPaths(options),
        ...checkDocsStyleAndMetadata(options),
        ...checkBookRedirects(options),
        ...(includeSchemas ? validateDocSchemas(options) : []),
        ...(includeParamTruth ? checkParamTruth(options) : []),
        ...(includeDocSnippets ? checkDocSnippetsSync(options).errors : []),
        ...(includeLlmsBundles ? checkLlmsBundles(options) : [])
    ];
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
    const includeDocSnippets = options.includeDocSnippets ?? true;
    const errors = validateDocumentation({ ...options, includeDocSnippets: false });
    if (includeDocSnippets) {
        const snippetResult = await checkDocSnippets(options);
        for (const notice of snippetResult.notices) {
            console.log(`Notice: ${notice}`);
        }
        errors.push(...snippetResult.errors);
    }
    if (errors.length > 0) {
        console.error(`Documentation validation failed with ${errors.length} error(s):`);
        for (const error of errors) {
            console.error(`- ${error}`);
        }
        process.exitCode = 1;
        return false;
    }
    console.log(
        'Documentation structure, full-tree metadata and style rules, local links, anchors, repository paths, redirects, JSON Schemas, C++ parameter-truth parity, doc snippets, and llms.txt bundles are valid.'
    );
    return true;
}

if (isDirectCliInvocation()) {
    await main();
}
