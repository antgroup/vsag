// Zero-dependency C++ parameter-truth parity checker.
//
// Extracts the public Build (`CreateIndex` / `index_param`) and Search (`KnnSearch` /
// `RangeSearch`) JSON keys that each index family's C++ parser accepts, then verifies two-way
// parity with `docs/schemas/*.schema.json` and the English index reference pages:
//
//   1. Every public key accepted by a C++ parser exists in the matching schema definition and is
//      documented in `docs/docs/en/src/indexes/<index>.md` (or an allowed companion page).
//   2. Every property in `$defs/index_param` and `$defs/search_params` is accepted by that index's
//      C++ parser (strict per-parser parity), while nested helper object properties (IO blocks,
//      hierarchy items, early_stop, envelopes) match real C++ constants or string tokens.
//
// When the repository lacks `src/algorithm/` (for example the synthetic fixtures created by
// `check-docs.test.mjs`), the checker skips cleanly instead of failing.

import { existsSync, readdirSync, readFileSync, realpathSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const SCRIPT_PATH = fileURLToPath(import.meta.url);
export const DEFAULT_REPOSITORY_ROOT = path.resolve(path.dirname(SCRIPT_PATH), '../..');

export const SCHEMAS_REL_DIR = 'docs/schemas';
export const EN_DOCS_REL_DIR = 'docs/docs/en/src';

// Files whose string constants form the shared key vocabulary. Every other non-test C++ source
// under `src/` is also scanned, but these files win when names collide.
export const CONSTANT_SOURCE_FILES = [
    'include/vsag/constants.h',
    'src/constants.cpp',
    'src/inner_string_params.h'
];

// The common search knobs parsed by `IndexSearchParameter::FromJson` and inherited by every
// index search parser that calls it.
export const COMMON_SEARCH_PARSER = {
    file: 'src/algorithm/index_search_parameter.h',
    fn: 'FromJson',
    mode: 'reader',
    vars: ['json']
};

// Keys that a C++ external-parameter mapper touches but that are NOT part of the public JSON
// contract, so they must stay out of the schemas and the reference pages. Keep every entry
// documented with the reason it is internal.
export const INTERNAL_ONLY_KEYS = new Map([
    // Hidden marker injected by the WARP factory so BruteForce::CheckAndMappingExternalParam can
    // detect multi-vector mode; erased before mapping and rejected if a user passes it.
    ['_warp_mode', 'WARP factory marker erased before mapping'],
    // MCI build keys flagged `user_facing = false` in kHGraphMCIFields are only accepted from
    // serialized JSON; the extractor already drops them, this entry documents the policy.
]);

// Keys that an external mapper forwards verbatim ONLY so a downstream parser can reject them with
// a precise error message. They are not accepted parameters, so they must not appear in the
// schemas. Each entry names the file whose rejection logic must still mention the key; the
// checker fails if that evidence disappears, forcing this list to be revisited.
export const REJECTED_PASSTHROUGH_KEYS = new Map([
    [
        'fill_rejected',
        { file: 'src/impl/adaptive_pruning.cpp', reason: 'removed adaptive pruning knob' }
    ],
    [
        'adaptive_pruning_fill_rejected',
        { file: 'src/impl/adaptive_pruning.cpp', reason: 'removed adaptive pruning knob' }
    ]
]);

// Index families, their schema files, C++ parser sources, and the English pages that may
// document their keys. `build` sources yield `$defs/index_param` keys; `search` sources yield
// `$defs/search_params` keys.
export const INDEX_SPECS = [
    {
        name: 'hgraph',
        schema: 'hgraph.schema.json',
        docs: [
            'indexes/hgraph.md',
            'indexes/hgraph_mci_companion.md',
            'indexes/adaptive_pruning.md',
            'indexes/enhance_graph.md'
        ],
        build: [
            {
                file: 'src/algorithm/hgraph/hgraph_param_mapping.cpp',
                fn: 'HGraph::map_hgraph_param',
                mode: 'dispatch'
            },
            {
                file: 'src/algorithm/hgraph/hgraph_mci_parameter_table.h',
                mode: 'mciTable'
            }
        ],
        search: [
            {
                file: 'src/algorithm/hgraph/hgraph_parameter.cpp',
                fn: 'HGraphSearchParameters::FromParsedJson',
                mode: 'reader',
                vars: ['hgraph', 'params[INDEX_TYPE_HGRAPH]']
            }
        ]
    },
    {
        name: 'ivf',
        schema: 'ivf.schema.json',
        docs: ['indexes/ivf.md', 'indexes/rpt_partition.md'],
        build: [
            {
                file: 'src/algorithm/ivf/ivf.cpp',
                fn: 'IVF::CheckAndMappingExternalParam',
                mode: 'dispatch'
            }
        ],
        search: [
            {
                file: 'src/algorithm/ivf/ivf_parameter.cpp',
                fn: 'IVFSearchParameters::FromParsedJson',
                mode: 'reader',
                vars: ['params[INDEX_TYPE_IVF]']
            }
        ]
    },
    {
        name: 'sindi_v2',
        schema: 'sindi_v2.schema.json',
        docs: ['indexes/sindi_v2.md'],
        build: [
            {
                file: 'src/algorithm/sindi_v2/sindi_v2.cpp',
                fn: 'SINDIV2::CheckAndMappingExternalParam',
                mode: 'keySet'
            }
        ],
        search: [
            {
                file: 'src/algorithm/sindi_v2/sindi_v2_parameter.cpp',
                fn: 'SINDIV2SearchParameter::FromJson',
                mode: 'reader',
                vars: ['search_json']
            }
        ]
    },
    {
        name: 'sindi',
        schema: 'sindi.schema.json',
        docs: ['indexes/sindi.md'],
        build: [
            {
                file: 'src/algorithm/sindi/sindi.cpp',
                fn: 'SINDI::CheckAndMappingExternalParam',
                mode: 'keySet'
            }
        ],
        search: [
            {
                file: 'src/algorithm/sindi/sindi_parameter.cpp',
                fn: 'SINDISearchParameter::FromJson',
                mode: 'reader',
                vars: ['search_json']
            }
        ]
    },
    {
        name: 'simq',
        schema: 'simq.schema.json',
        docs: ['indexes/simq.md'],
        build: [
            {
                file: 'src/algorithm/simq/simq.cpp',
                fn: 'SIMQ::CheckAndMappingExternalParam',
                mode: 'dispatch'
            }
        ],
        search: [
            {
                file: 'src/algorithm/simq/simq_parameter.cpp',
                fn: 'SIMQSearchParameters::FromJson',
                mode: 'reader',
                vars: ['simq_params']
            }
        ]
    },
    {
        name: 'pyramid',
        schema: 'pyramid.schema.json',
        docs: ['indexes/pyramid.md', 'indexes/adaptive_pruning.md'],
        build: [
            {
                file: 'src/algorithm/pyramid/pyramid.cpp',
                fn: 'Pyramid::CheckAndMappingExternalParam',
                mode: 'dispatch'
            }
        ],
        search: [
            {
                file: 'src/algorithm/pyramid/pyramid_zparameters.cpp',
                fn: 'PyramidSearchParameters::FromJson',
                mode: 'reader',
                vars: ['params[INDEX_PYRAMID]']
            }
        ]
    },
    {
        name: 'lazy_hgraph',
        schema: 'lazy_hgraph.schema.json',
        docs: ['indexes/lazy_hgraph.md'],
        build: [
            {
                file: 'src/algorithm/lazy_hgraph/lazy_hgraph.cpp',
                fn: 'LazyHGraph::CheckAndMappingExternalParam',
                // The trailing block only inspects `precise_io_type` to reject user_defined_io;
                // it is not an accepted lazy_hgraph key.
                before: 'std::string pt;',
                mode: 'reader',
                vars: ['external_param']
            }
        ],
        // LazyHGraph forwards KnnSearch to the HGraph search parser (`{"hgraph": {...}}`).
        search: []
    },
    {
        name: 'brute_force',
        schema: 'brute_force.schema.json',
        docs: ['indexes/brute_force.md'],
        build: [
            {
                file: 'src/algorithm/bruteforce/bruteforce.cpp',
                fn: 'BruteForce::CheckAndMappingExternalParam',
                after: 'build_default_brute_force_param(external_param, false, is_sparse)',
                mode: 'dispatch'
            }
        ],
        search: [
            {
                file: 'src/algorithm/bruteforce/bruteforce_parameter.h',
                fn: 'FromJson',
                mode: 'reader',
                vars: ['params', 'params[INDEX_TYPE_HGRAPH]', 'params[INDEX_TYPE_BRUTE_FORCE]'],
                // Wrapper object names, not search knobs.
                excludeTokens: ['INDEX_TYPE_HGRAPH', 'INDEX_TYPE_BRUTE_FORCE']
            }
        ]
    },
    {
        name: 'warp',
        schema: 'warp.schema.json',
        docs: ['indexes/warp.md'],
        build: [
            {
                file: 'src/algorithm/bruteforce/bruteforce.cpp',
                fn: 'BruteForce::CheckAndMappingExternalParam',
                after: 'if (is_warp)',
                before: 'build_default_brute_force_param(external_param, false, is_sparse)',
                mode: 'dispatch'
            }
        ],
        // WARP reuses the brute-force search schema (`brute_force.schema.json#/$defs/search`).
        search: []
    }
];

// Root Build envelope keys parsed by IndexCommonParam (dtype, metric_type, dim, ...).
export const ENVELOPE_PARSER = {
    file: 'src/index_common_param.cpp',
    mode: 'reader',
    vars: ['params']
};

// Pages that may document keys for every index family (quantizer pages are shared).
export const SHARED_DOC_DIRS = ['quantization'];
// Pages that may document the common IndexSearchParameter knobs for every index family.
export const COMMON_SEARCH_DOC_PAGES = [
    'resources/index_parameters.md',
    'scenarios/query_modes.md',
    'tuning/runtime_integration.md'
];

const TOKEN_SOURCE = String.raw`([A-Za-z_]\w*|"(?:[^"\\]|\\.)*")`;

function escapeRegExp(text) {
    return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function readText(file) {
    return readFileSync(file, 'utf8');
}

// Strip `//` and `/* */` comments while keeping string literals (and line numbers) intact.
export function stripCppComments(source) {
    let out = '';
    let i = 0;
    while (i < source.length) {
        const ch = source[i];
        const next = source[i + 1];
        if (ch === '"' || ch === "'") {
            // Raw string literal R"delim( ... )delim"
            if (ch === '"' && source[i - 1] === 'R') {
                const open = source.indexOf('(', i);
                const delim = source.slice(i + 1, open);
                const close = source.indexOf(`)${delim}"`, open);
                const end = close === -1 ? source.length : close + delim.length + 2;
                out += source.slice(i, end);
                i = end;
                continue;
            }
            let j = i + 1;
            while (j < source.length && source[j] !== ch) {
                j += source[j] === '\\' ? 2 : 1;
            }
            out += source.slice(i, j + 1);
            i = j + 1;
            continue;
        }
        if (ch === '/' && next === '/') {
            while (i < source.length && source[i] !== '\n') {
                i += 1;
            }
            continue;
        }
        if (ch === '/' && next === '*') {
            const end = source.indexOf('*/', i + 2);
            const block = source.slice(i, end === -1 ? source.length : end + 2);
            out += block.replace(/[^\n]/g, ' ');
            i = end === -1 ? source.length : end + 2;
            continue;
        }
        out += ch;
        i += 1;
    }
    return out;
}

function decodeCppStringLiterals(literals) {
    const parts = literals.match(/"(?:[^"\\]|\\.)*"/g) ?? [];
    return parts.map(part => part.slice(1, -1).replace(/\\(.)/g, '$1')).join('');
}

const CONSTANT_DEFINITION_PATTERN = new RegExp(
    String.raw`(?:const\s+char\s*\*\s*const|constexpr\s+const\s+char\s*\*(?:\s*const)?|constexpr\s+char|constexpr\s+std::string_view|const\s+std::string)` +
        String.raw`\s+([A-Za-z_]\w*)\s*(?:\[\s*\])?\s*=\s*((?:"(?:[^"\\]|\\.)*"\s*)+)[;,]`,
    'g'
);

// `const char* const HGRAPH_USE_REORDER = USE_REORDER_KEY;` style aliases.
const CONSTANT_ALIAS_PATTERN = new RegExp(
    String.raw`(?:const\s+char\s*\*\s*const|constexpr\s+const\s+char\s*\*(?:\s*const)?)` +
        String.raw`\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*;`,
    'g'
);

// Map NAME -> "value" for every string constant defined in a C++ source text.
export function parseStringConstants(source) {
    const constants = new Map();
    const text = stripCppComments(source);
    for (const match of text.matchAll(CONSTANT_DEFINITION_PATTERN)) {
        constants.set(match[1], decodeCppStringLiterals(match[2]));
    }
    return constants;
}

// Map NAME -> OTHER_NAME for constants defined as aliases of other constants.
export function parseConstantAliases(source) {
    const aliases = new Map();
    const text = stripCppComments(source);
    for (const match of text.matchAll(CONSTANT_ALIAS_PATTERN)) {
        aliases.set(match[1], match[2]);
    }
    return aliases;
}

function walkCppFiles(dir, files = []) {
    if (!existsSync(dir)) {
        return files;
    }
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
            walkCppFiles(full, files);
        } else if (/\.(?:h|hpp|cpp)$/.test(entry.name) && !/_test\.cpp$/.test(entry.name)) {
            files.push(full);
        }
    }
    return files;
}

// Builds the constant registry: per-file local constants plus a global map. Constants defined in
// CONSTANT_SOURCE_FILES take precedence; conflicting values elsewhere are tracked so lookups can
// report ambiguity instead of guessing.
export function loadConstantRegistry(repositoryRoot) {
    const localByFile = new Map();
    const global = new Map();
    const conflicts = new Map();
    const preferred = new Set(CONSTANT_SOURCE_FILES.map(file => path.join(repositoryRoot, file)));
    const files = [
        ...walkCppFiles(path.join(repositoryRoot, 'include')),
        ...walkCppFiles(path.join(repositoryRoot, 'src'))
    ];
    const sources = new Map();
    const aliases = new Map();

    for (const file of files) {
        const source = readText(file);
        sources.set(file, source);
        localByFile.set(file, parseStringConstants(source));
        for (const [name, target] of parseConstantAliases(source)) {
            aliases.set(name, target);
        }
    }
    const ordered = [...files].sort((a, b) => Number(preferred.has(b)) - Number(preferred.has(a)));
    for (const file of ordered) {
        for (const [name, value] of localByFile.get(file)) {
            if (!global.has(name)) {
                global.set(name, value);
            } else if (global.get(name) !== value && !preferred.has(file)) {
                if (!conflicts.has(name)) {
                    conflicts.set(name, new Set([global.get(name)]));
                }
                conflicts.get(name).add(value);
            }
        }
    }
    // Resolve alias chains (bounded to avoid cycles).
    for (let pass = 0; pass < 8; pass += 1) {
        let changed = false;
        for (const [name, target] of aliases) {
            if (!global.has(name) && global.has(target)) {
                global.set(name, global.get(target));
                changed = true;
            }
        }
        if (!changed) {
            break;
        }
    }
    return { localByFile, global, conflicts, sources, files };
}

function resolveToken(token, file, registry) {
    if (token.startsWith('"')) {
        return { value: decodeCppStringLiterals(token) };
    }
    const local = registry.localByFile.get(file);
    if (local?.has(token)) {
        return { value: local.get(token) };
    }
    if (registry.global.has(token)) {
        if (registry.conflicts.has(token)) {
            return {
                error: `constant ${token} has conflicting definitions (${[...registry.conflicts.get(token)].join(', ')})`
            };
        }
        return { value: registry.global.get(token) };
    }
    return { error: `cannot resolve constant ${token}` };
}

// Returns the brace-balanced body of the first function definition named `fn` (e.g.
// `HGraph::map_hgraph_param` or a bare `FromJson`). Returns null when the function is missing.
export function extractFunctionBody(source, fn) {
    const pattern = new RegExp(`(?:^|[^\\w:])${escapeRegExp(fn)}\\s*\\(`, 'g');
    for (const match of source.matchAll(pattern)) {
        let index = match.index + match[0].length;
        let depth = 1;
        while (index < source.length && depth > 0) {
            if (source[index] === '(') depth += 1;
            if (source[index] === ')') depth -= 1;
            index += 1;
        }
        const rest = source.slice(index);
        const head = rest.match(/^\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?(?::[^{;]*)?\{/);
        if (!head) {
            continue;
        }
        let bodyStart = index + head[0].length;
        depth = 1;
        let cursor = bodyStart;
        while (cursor < source.length && depth > 0) {
            const ch = source[cursor];
            if (ch === '"') {
                cursor += 1;
                while (cursor < source.length && source[cursor] !== '"') {
                    cursor += source[cursor] === '\\' ? 2 : 1;
                }
            } else if (ch === '{') {
                depth += 1;
            } else if (ch === '}') {
                depth -= 1;
            }
            cursor += 1;
        }
        return source.slice(bodyStart, cursor - 1);
    }
    return null;
}

function sliceRegion(body, { after, before }) {
    let region = body;
    if (after) {
        const start = region.indexOf(after);
        if (start === -1) {
            return null;
        }
        region = region.slice(start + after.length);
    }
    if (before) {
        const end = region.indexOf(before);
        if (end === -1) {
            return null;
        }
        region = region.slice(0, end);
    }
    return region;
}

function collectTokens(region, pattern) {
    const tokens = [];
    for (const match of region.matchAll(pattern)) {
        tokens.push(match[1]);
    }
    return tokens;
}

function readerPatterns(variable) {
    const v = escapeRegExp(variable).replace(/\\\[/g, '\\s*\\[\\s*').replace(/\\\]/g, '\\s*\\]');
    return {
        negated: [
            new RegExp(`(?:\\bnot\\s+|!\\s*)${v}\\s*\\.\\s*Contains\\(\\s*${TOKEN_SOURCE}\\s*\\)`, 'g'),
            new RegExp(`\\breject_\\w+\\(\\s*${v}\\s*,\\s*${TOKEN_SOURCE}\\s*\\)`, 'g')
        ],
        positive: [
            new RegExp(`(?<![\\w.\\]])${v}\\s*\\.\\s*Contains\\(\\s*${TOKEN_SOURCE}\\s*\\)`, 'g'),
            new RegExp(`(?<![\\w.\\]])${v}\\s*\\[\\s*${TOKEN_SOURCE}\\s*\\]`, 'g'),
            new RegExp(`\\bread_\\w+\\(\\s*${v}\\s*,\\s*${TOKEN_SOURCE}`, 'g')
        ]
    };
}

// Extracts the raw key tokens for one parser source spec. Returns { tokens, rejected, region }.
export function extractSpecTokens(source, spec) {
    const text = stripCppComments(source);
    let region = spec.fn ? extractFunctionBody(text, spec.fn) : text;
    if (region === null) {
        return { error: `function ${spec.fn} not found` };
    }
    region = sliceRegion(region, spec);
    if (region === null) {
        return { error: `region markers not found in ${spec.fn ?? 'file'}` };
    }

    const rejected = [];
    let tokens = [];
    if (spec.mode === 'dispatch') {
        tokens = collectTokens(region, new RegExp(`\\bkey(?:\\(\\))?\\s*==\\s*${TOKEN_SOURCE}`, 'g'));
    } else if (spec.mode === 'keySet') {
        const set = region.match(/supported_keys\s*=\s*\{([\s\S]*?)\};/);
        if (!set) {
            return { error: `supported_keys initializer not found in ${spec.fn}` };
        }
        tokens = set[1]
            .split(',')
            .map(token => token.trim())
            .filter(Boolean);
    } else if (spec.mode === 'reader') {
        let working = region;
        for (const variable of spec.vars) {
            for (const pattern of readerPatterns(variable).negated) {
                rejected.push(...collectTokens(working, pattern));
                working = working.replace(pattern, ' ');
            }
        }
        for (const variable of spec.vars) {
            for (const pattern of readerPatterns(variable).positive) {
                tokens.push(...collectTokens(working, pattern));
            }
        }
    } else if (spec.mode === 'mciTable') {
        const table = region.match(/kHGraphMCIFields\s*=\s*std::to_array<[^>]+>\(\{([\s\S]*?)\}\);/);
        if (!table) {
            return { error: 'kHGraphMCIFields table not found' };
        }
        const entries = table[1].split(/\{\s*\.key\s*=/).slice(1);
        for (const entry of entries) {
            const key = entry.match(/^\s*([A-Za-z_]\w*|"(?:[^"\\]|\\.)*")/);
            if (!key) {
                continue;
            }
            if (/\.user_facing\s*=\s*false/.test(entry)) {
                rejected.push(key[1]);
            } else {
                tokens.push(key[1]);
            }
        }
    } else {
        return { error: `unknown extraction mode ${spec.mode}` };
    }
    const excluded = new Set(spec.excludeTokens ?? []);
    tokens = tokens.filter(token => !excluded.has(token));
    return { tokens, rejected, region };
}

// Resolves one spec into { keys: Set, rejected: Set, errors: [] }.
export function extractSpecKeys(repositoryRoot, spec, registry) {
    const errors = [];
    const keys = new Set();
    const rejected = new Set();
    const file = path.join(repositoryRoot, spec.file);
    if (!existsSync(file)) {
        return { keys, rejected, errors: [`${spec.file}: parser source file is missing`] };
    }
    const source = registry.sources.get(file) ?? readText(file);
    const result = extractSpecTokens(source, spec);
    if (result.error) {
        return { keys, rejected, errors: [`${spec.file}: ${result.error}`] };
    }
    for (const token of result.tokens) {
        const resolved = resolveToken(token, file, registry);
        if (resolved.error) {
            errors.push(`${spec.file}: ${resolved.error}`);
        } else {
            keys.add(resolved.value);
        }
    }
    for (const token of result.rejected) {
        const resolved = resolveToken(token, file, registry);
        if (!resolved.error) {
            rejected.add(resolved.value);
        }
    }
    if (spec.mode === 'reader' && /IndexSearchParameter::FromJson\s*\(/.test(result.region)) {
        const common = extractSpecKeys(repositoryRoot, COMMON_SEARCH_PARSER, registry);
        errors.push(...common.errors);
        common.keys.forEach(key => keys.add(key));
    }
    if (keys.size === 0 && errors.length === 0) {
        errors.push(`${spec.file}: no parameter keys extracted from ${spec.fn ?? spec.mode}`);
    }
    for (const key of rejected) {
        if (keys.has(key)) {
            rejected.delete(key);
        }
    }
    return { keys, rejected, errors };
}

// Every string a C++ parser could plausibly accept: resolved constants that are referenced in
// non-test sources plus snake_case string literals. Used for nested schema objects (IO blocks,
// hierarchy items, early_stop, lazy wrappers) where per-key extraction would be brittle.
export function collectCppKeyUniverse(registry) {
    const universe = new Set();
    const referenced = new Set();
    for (const source of registry.sources.values()) {
        const text = stripCppComments(source);
        for (const match of text.matchAll(/"([a-z_][a-z0-9_]*)"/g)) {
            universe.add(match[1]);
        }
        for (const match of text.matchAll(/\b([A-Z][A-Z0-9_]*[A-Z0-9])\b/g)) {
            referenced.add(match[1]);
        }
    }
    for (const [name, value] of registry.global) {
        if (referenced.has(name)) {
            universe.add(value);
        }
    }
    for (const local of registry.localByFile.values()) {
        for (const value of local.values()) {
            universe.add(value);
        }
    }
    return universe;
}

export function collectCppParamTruth({
    repositoryRoot = DEFAULT_REPOSITORY_ROOT,
    specs = INDEX_SPECS,
    envelopeParser = ENVELOPE_PARSER,
    rejectedPassthroughKeys = REJECTED_PASSTHROUGH_KEYS
} = {}) {
    const registry = loadConstantRegistry(repositoryRoot);
    const errors = [];
    const indexes = new Map();
    for (const spec of specs) {
        const entry = { build: new Set(), search: new Set(), rejected: new Set() };
        for (const kind of ['build', 'search']) {
            for (const source of spec[kind] ?? []) {
                const result = extractSpecKeys(repositoryRoot, source, registry);
                errors.push(...result.errors.map(error => `[${spec.name} ${kind}] ${error}`));
                result.keys.forEach(key => entry[kind].add(key));
                result.rejected.forEach(key => entry.rejected.add(key));
            }
        }
        for (const key of INTERNAL_ONLY_KEYS.keys()) {
            entry.build.delete(key);
            entry.search.delete(key);
        }
        for (const key of rejectedPassthroughKeys.keys()) {
            for (const kind of ['build', 'search']) {
                if (entry[kind].delete(key)) {
                    entry.rejected.add(key);
                }
            }
        }
        indexes.set(spec.name, entry);
    }
    for (const [key, { file }] of rejectedPassthroughKeys) {
        const full = path.join(repositoryRoot, file);
        if (!existsSync(full) || !readText(full).includes(`"${key}"`)) {
            errors.push(
                `[rejected-passthrough] ${file} no longer rejects "${key}"; update REJECTED_PASSTHROUGH_KEYS`
            );
        }
    }
    let envelope = new Set();
    if (envelopeParser && existsSync(path.join(repositoryRoot, envelopeParser.file))) {
        const result = extractSpecKeys(repositoryRoot, envelopeParser, registry);
        errors.push(...result.errors.map(error => `[envelope] ${error}`));
        envelope = result.keys;
    }
    let commonSearch = new Set();
    if (existsSync(path.join(repositoryRoot, COMMON_SEARCH_PARSER.file))) {
        commonSearch = extractSpecKeys(repositoryRoot, COMMON_SEARCH_PARSER, registry).keys;
    }
    return {
        indexes,
        envelope,
        commonSearch,
        universe: collectCppKeyUniverse(registry),
        errors
    };
}

function loadSchema(repositoryRoot, fileName) {
    const file = path.join(repositoryRoot, SCHEMAS_REL_DIR, fileName);
    if (!existsSync(file)) {
        return null;
    }
    return JSON.parse(readText(file));
}

function propertyKeys(definition) {
    if (!definition || typeof definition !== 'object' || !definition.properties) {
        return new Set();
    }
    return new Set(Object.keys(definition.properties));
}

// Walks every `properties` map in a schema, yielding { pointer, key }.
export function* schemaPropertyEntries(node, pointer = '#') {
    if (!node || typeof node !== 'object') {
        return;
    }
    if (Array.isArray(node)) {
        for (let i = 0; i < node.length; i += 1) {
            yield* schemaPropertyEntries(node[i], `${pointer}/${i}`);
        }
        return;
    }
    for (const [key, value] of Object.entries(node)) {
        if (key === 'properties' && value && typeof value === 'object' && !Array.isArray(value)) {
            for (const [property, child] of Object.entries(value)) {
                yield { pointer: `${pointer}/properties`, key: property };
                yield* schemaPropertyEntries(child, `${pointer}/properties/${property}`);
            }
        } else if (value && typeof value === 'object') {
            yield* schemaPropertyEntries(value, `${pointer}/${key}`);
        }
    }
}

function loadDocCorpus(repositoryRoot, pages) {
    const docsRoot = path.join(repositoryRoot, EN_DOCS_REL_DIR);
    const texts = [];
    for (const page of pages) {
        const file = path.join(docsRoot, page);
        if (existsSync(file)) {
            texts.push(readText(file));
        }
    }
    return texts.join('\n');
}

function sharedDocPages(repositoryRoot) {
    const pages = [];
    for (const dir of SHARED_DOC_DIRS) {
        const full = path.join(repositoryRoot, EN_DOCS_REL_DIR, dir);
        if (!existsSync(full)) {
            continue;
        }
        for (const name of readdirSync(full).sort()) {
            if (name.endsWith('.md')) {
                pages.push(`${dir}/${name}`);
            }
        }
    }
    return pages;
}

export function isKeyDocumented(corpus, key) {
    const pattern = new RegExp(`[\`"]${escapeRegExp(key)}[\`"]`);
    return pattern.test(corpus);
}

export function hasCppSources(repositoryRoot) {
    const dir = path.join(repositoryRoot, 'src/algorithm');
    return existsSync(dir) && statSync(dir).isDirectory();
}

// Runs the full two-way parity check. Returns { errors, skipped, summary }.
export function validateParamTruth(options = {}) {
    const repositoryRoot = options.repositoryRoot ?? DEFAULT_REPOSITORY_ROOT;
    const specs = options.specs ?? INDEX_SPECS;
    if (!hasCppSources(repositoryRoot)) {
        return { errors: [], skipped: true, summary: [] };
    }
    if (!existsSync(path.join(repositoryRoot, SCHEMAS_REL_DIR))) {
        return { errors: [`${SCHEMAS_REL_DIR}: directory is missing`], skipped: false, summary: [] };
    }

    const truth = collectCppParamTruth({
        repositoryRoot,
        specs,
        envelopeParser: options.envelopeParser ?? ENVELOPE_PARSER,
        rejectedPassthroughKeys: options.rejectedPassthroughKeys ?? REJECTED_PASSTHROUGH_KEYS
    });
    const errors = [...truth.errors];
    const summary = [];
    const shared = sharedDocPages(repositoryRoot);
    const commonSearchCorpus = loadDocCorpus(repositoryRoot, COMMON_SEARCH_DOC_PAGES);
    const commonSearchKeys = truth.commonSearch;

    for (const spec of specs) {
        const schemaRel = `${SCHEMAS_REL_DIR}/${spec.schema}`;
        let schema;
        try {
            schema = loadSchema(repositoryRoot, spec.schema);
        } catch (error) {
            errors.push(`${schemaRel}: invalid JSON (${error.message})`);
            continue;
        }
        if (!schema) {
            errors.push(`${schemaRel}: schema file is missing for index "${spec.name}"`);
            continue;
        }
        const cpp = truth.indexes.get(spec.name);
        const corpus = loadDocCorpus(repositoryRoot, [...spec.docs, ...shared]);
        const missingDocs = spec.docs.filter(
            page => !existsSync(path.join(repositoryRoot, EN_DOCS_REL_DIR, page))
        );
        for (const page of missingDocs) {
            errors.push(`[${spec.name}] ${EN_DOCS_REL_DIR}/${page}: reference page is missing`);
        }

        const sections = [
            { kind: 'build', pointer: '#/$defs/index_param', definition: schema.$defs?.index_param },
            { kind: 'search', pointer: '#/$defs/search_params', definition: schema.$defs?.search_params }
        ];
        for (const { kind, pointer, definition } of sections) {
            const cppKeys = cpp[kind];
            const schemaKeys = propertyKeys(definition);
            if ((spec[kind] ?? []).length === 0) {
                continue;
            }
            if (!definition) {
                errors.push(`${schemaRel}: missing ${pointer} for ${spec.name} ${kind} parameters`);
                continue;
            }
            // Direction 1: C++ -> schema and docs.
            for (const key of [...cppKeys].sort()) {
                if (!schemaKeys.has(key)) {
                    errors.push(
                        `${schemaRel}: ${spec.name} ${kind} key "${key}" is accepted by the C++ parser but missing from ${pointer}/properties`
                    );
                }
                const documented =
                    isKeyDocumented(corpus, key) ||
                    (kind === 'search' &&
                        commonSearchKeys.has(key) &&
                        isKeyDocumented(commonSearchCorpus, key));
                if (!documented) {
                    errors.push(
                        `${EN_DOCS_REL_DIR}/${spec.docs[0]}: ${spec.name} ${kind} key "${key}" is accepted by the C++ parser but not documented (expected \`${key}\` in ${spec.docs.join(', ')} or quantization/*.md)`
                    );
                }
            }
            // Direction 2: schema -> C++.
            for (const key of [...schemaKeys].sort()) {
                if (!cppKeys.has(key)) {
                    const hint = cpp.rejected.has(key) ? ' (the C++ parser explicitly rejects it)' : '';
                    errors.push(
                        `${schemaRel}: ${pointer}/properties/${key} is not accepted by the ${spec.name} C++ ${kind} parser${hint} (stale or hallucinated schema key)`
                    );
                }
            }
            summary.push(`${spec.name} ${kind}: ${cppKeys.size} C++ keys, ${schemaKeys.size} schema keys`);
        }
    }

    // Envelope: IndexCommonParam keys must exist in the master Build envelope.
    const buildEnvelope = (() => {
        try {
            return loadSchema(repositoryRoot, 'index-build.schema.json');
        } catch {
            return null;
        }
    })();
    if (buildEnvelope && truth.envelope.size > 0) {
        const rootKeys = propertyKeys(buildEnvelope);
        for (const key of [...truth.envelope].sort()) {
            if (!rootKeys.has(key)) {
                errors.push(
                    `${SCHEMAS_REL_DIR}/index-build.schema.json: envelope key "${key}" parsed by ${ENVELOPE_PARSER.file} is missing from root properties`
                );
            }
        }
        summary.push(`envelope: ${truth.envelope.size} C++ keys`);
    }

    // Every remaining schema property (nested IO blocks, envelopes, wrappers) must be a real
    // C++ key somewhere in the non-test sources.
    const schemaDir = path.join(repositoryRoot, SCHEMAS_REL_DIR);
    for (const fileName of readdirSync(schemaDir).filter(name => name.endsWith('.schema.json')).sort()) {
        let schema;
        try {
            schema = JSON.parse(readText(path.join(schemaDir, fileName)));
        } catch (error) {
            errors.push(`${SCHEMAS_REL_DIR}/${fileName}: invalid JSON (${error.message})`);
            continue;
        }
        const seen = new Set();
        for (const { pointer, key } of schemaPropertyEntries(schema)) {
            const id = `${pointer}/${key}`;
            if (seen.has(id) || truth.universe.has(key)) {
                continue;
            }
            seen.add(id);
            errors.push(
                `${SCHEMAS_REL_DIR}/${fileName}: ${pointer}/${key} does not match any C++ parameter key or string constant`
            );
        }
    }

    return { errors, skipped: false, summary };
}

// Convenience wrapper returning `string[]` errors directly (matching `check-docs.mjs` sub-checkers).
export function checkParamTruth(options = {}) {
    return validateParamTruth(options).errors;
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

export function main(options = {}) {
    const { errors, skipped, summary } = validateParamTruth(options);
    if (skipped) {
        console.log('Parameter-truth check skipped: no src/algorithm/ directory in this repository root.');
        return true;
    }
    if (errors.length > 0) {
        console.error(`C++ parameter-truth parity failed with ${errors.length} error(s):`);
        for (const error of errors) {
            console.error(`- ${error}`);
        }
        process.exitCode = 1;
        return false;
    }
    if (options.verbose ?? process.argv.includes('--verbose')) {
        for (const line of summary) {
            console.log(`  ${line}`);
        }
    }
    console.log(
        `C++ parameter-truth parity passed: ${summary.length} parser/schema sections match docs/schemas and the index reference pages.`
    );
    return true;
}

if (isDirectCliInvocation()) {
    main();
}
