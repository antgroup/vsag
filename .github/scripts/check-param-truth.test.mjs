import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

import {
    INDEX_SPECS,
    REJECTED_PASSTHROUGH_KEYS,
    collectCppParamTruth,
    extractFunctionBody,
    extractSpecTokens,
    isKeyDocumented,
    main,
    parseConstantAliases,
    parseStringConstants,
    stripCppComments,
    validateParamTruth
} from './check-param-truth.mjs';

function withTempDir(fn) {
    const tempDir = mkdtempSync(path.join(os.tmpdir(), 'vsag-param-truth-test-'));
    try {
        return fn(tempDir);
    } finally {
        rmSync(tempDir, { recursive: true, force: true });
    }
}

function writeFile(rootDir, relPath, content) {
    const absPath = path.join(rootDir, relPath);
    mkdirSync(path.dirname(absPath), { recursive: true });
    writeFileSync(absPath, content, 'utf8');
}

function readFile(rootDir, relPath) {
    return readFileSync(path.join(rootDir, relPath), 'utf8');
}

const TOY_SPECS = [
    {
        name: 'toy',
        schema: 'toy.schema.json',
        docs: ['indexes/toy.md'],
        build: [
            {
                file: 'src/algorithm/toy/toy.cpp',
                fn: 'Toy::CheckAndMappingExternalParam',
                mode: 'dispatch'
            }
        ],
        search: [
            {
                file: 'src/algorithm/toy/toy_parameter.cpp',
                fn: 'ToySearchParameters::FromJson',
                mode: 'reader',
                vars: ['toy']
            }
        ]
    }
];

const TOY_MAPPER = `#include "vsag/constants.h"

namespace vsag {

ParamPtr
Toy::CheckAndMappingExternalParam(const JsonType& external_param,
                                  const IndexCommonParam& common_param) {
    auto inner_json = build_default(external_param);
    for (const auto& [key, ignored] : external_param.GetInnerJson()->items()) {
        auto value = external_param[key];
        if (key == TOY_MAX_DEGREE) {
            inner_json[GRAPH_KEY][TOY_MAX_DEGREE].SetJson(value);
        } else if (key == TOY_EF_CONSTRUCTION) {
            inner_json[TOY_EF_CONSTRUCTION].SetJson(value);
        } else if (key == "use_reorder") {
            inner_json["use_reorder"].SetJson(value);
        // } else if (key == "ghost_knob") {
        } else {
            throw VsagException(ErrorType::INVALID_ARGUMENT, "invalid config param");
        }
    }
    return nullptr;
}

}  // namespace vsag
`;

const TOY_SEARCH = `namespace vsag {

ToySearchParameters
ToySearchParameters::FromJson(const std::string& json_string) {
    auto params = JsonType::Parse(json_string);
    const auto& toy = params["toy"];
    ToySearchParameters obj;
    obj.IndexSearchParameter::FromJson(toy);
    CHECK_ARGUMENT(not toy.Contains("legacy_knob"), "legacy_knob is not supported");
    if (toy.Contains(TOY_EF_SEARCH)) {
        obj.ef_search = toy[TOY_EF_SEARCH].GetInt();
    }
    return obj;
}

}  // namespace vsag
`;

const TOY_COMMON_SEARCH = `#pragma once
namespace vsag {
class IndexSearchParameter {
public:
    inline void
    FromJson(const JsonType& json) {
        if (json.Contains(SEARCH_PARALLELISM)) {
            parallel_search_thread_count = json[SEARCH_PARALLELISM].GetInt();
        }
    }
};
}  // namespace vsag
`;

function toySchema({ indexParam, searchParams, extraDefs = {} }) {
    const props = keys => Object.fromEntries(keys.map(key => [key, { type: 'integer' }]));
    return `${JSON.stringify(
        {
            $schema: 'https://json-schema.org/draft/2020-12/schema',
            $id: 'https://vsag.io/docs/schemas/toy.schema.json',
            $defs: {
                index_param: { type: 'object', properties: props(indexParam) },
                search_params: { type: 'object', properties: props(searchParams) },
                ...extraDefs
            }
        },
        null,
        2
    )}\n`;
}

const TOY_DOC = `# Toy

| Key | Meaning |
| --- | --- |
| \`max_degree\` | Graph degree. |
| \`ef_construction\` | Build beam. |
| \`use_reorder\` | Precise rerank. |
| \`ef_search\` | Search beam. |
| \`parallelism\` | Search threads. |
`;

function writeToyRepo(root) {
    writeFile(
        root,
        'include/vsag/constants.h',
        'namespace vsag {\nextern const char* const TOY_MAX_DEGREE;\n}\n'
    );
    writeFile(
        root,
        'src/constants.cpp',
        [
            '#include "vsag/constants.h"',
            'namespace vsag {',
            'const char* const TOY_MAX_DEGREE = "max_degree";',
            'const char* const TOY_EF_CONSTRUCTION = EF_CONSTRUCTION_KEY;',
            'const char* const TOY_EF_SEARCH =',
            '    "ef_"',
            '    "search";',
            'const char* const SEARCH_PARALLELISM = "parallelism";',
            '}  // namespace vsag',
            ''
        ].join('\n')
    );
    writeFile(
        root,
        'src/inner_string_params.h',
        'namespace vsag {\nconst char* const EF_CONSTRUCTION_KEY = "ef_construction";\nconst char* const GRAPH_KEY = "graph";\n}\n'
    );
    writeFile(root, 'src/algorithm/toy/toy.cpp', TOY_MAPPER);
    writeFile(root, 'src/algorithm/toy/toy_parameter.cpp', TOY_SEARCH);
    writeFile(root, 'src/algorithm/index_search_parameter.h', TOY_COMMON_SEARCH);
    writeFile(
        root,
        'docs/schemas/toy.schema.json',
        toySchema({
            indexParam: ['max_degree', 'ef_construction', 'use_reorder'],
            searchParams: ['ef_search', 'parallelism']
        })
    );
    writeFile(root, 'docs/docs/en/src/indexes/toy.md', TOY_DOC);
}

function runToy(root) {
    return validateParamTruth({
        repositoryRoot: root,
        specs: TOY_SPECS,
        rejectedPassthroughKeys: new Map()
    });
}

describe('check-param-truth live repository parity', () => {
    it('finds zero drift between C++ parsers, docs/schemas, and the index reference pages', () => {
        const result = validateParamTruth();
        assert.equal(result.skipped, false);
        assert.deepEqual(result.errors, []);
        assert.ok(result.summary.length >= 14, result.summary.join('\n'));
    });

    it('extracts the expected public build and search keys from every index family', () => {
        const truth = collectCppParamTruth();
        assert.deepEqual(truth.errors, []);
        const expectations = {
            hgraph: {
                build: ['max_degree', 'ef_construction', 'base_quantization_type', 'use_reorder', 'mci_mcs'],
                search: ['ef_search', 'early_stop', 'parallelism', 'timeout_ms', 'skip_ratio']
            },
            ivf: {
                build: ['buckets_count', 'partition_strategy_type', 'base_quantization_type'],
                search: ['scan_buckets_count', 'first_order_scan_ratio', 'factor']
            },
            sindi_v2: {
                build: ['term_id_limit', 'term_io', 'rerank_io', 'rerank_layout'],
                search: ['n_candidate', 'query_prune_ratio', 'window_parallelism']
            },
            sindi: { build: ['term_id_limit', 'deserialize_without_footer'], search: ['n_candidate'] },
            simq: { build: ['coarse_k', 'quantization_type'], search: ['coarse_k', 'adaptive_rerank'] },
            pyramid: { build: ['hierarchies', 'no_build_levels'], search: ['subindex_ef_search'] },
            lazy_hgraph: { build: ['transition_threshold', 'hgraph'], search: [] },
            brute_force: { build: ['base_quantization_type', 'store_raw_vector'], search: ['parallelism'] },
            warp: { build: ['base_quantization_type', 'resize_increase_count_bit'], search: [] }
        };
        assert.deepEqual(
            [...truth.indexes.keys()].sort(),
            INDEX_SPECS.map(spec => spec.name).sort()
        );
        for (const [name, { build, search }] of Object.entries(expectations)) {
            const entry = truth.indexes.get(name);
            for (const key of build) {
                assert.ok(entry.build.has(key), `${name} build should accept ${key}`);
            }
            for (const key of search) {
                assert.ok(entry.search.has(key), `${name} search should accept ${key}`);
            }
        }
        // Keys the parsers explicitly reject or keep internal never leak into the public sets.
        const hgraph = truth.indexes.get('hgraph');
        for (const key of ['mci_seed_count', 'mci_knng_path', ...REJECTED_PASSTHROUGH_KEYS.keys()]) {
            assert.equal(hgraph.build.has(key) || hgraph.search.has(key), false, key);
            assert.ok(hgraph.rejected.has(key), `hgraph should record ${key} as rejected`);
        }
        assert.equal(truth.indexes.get('hgraph').search.has('type'), false);
        assert.equal(truth.indexes.get('brute_force').search.has('hgraph'), false);
        assert.equal(truth.indexes.get('lazy_hgraph').build.has('precise_io_type'), false);
        assert.equal(truth.indexes.get('warp').build.has('_warp_mode'), false);
        assert.ok(truth.indexes.get('sindi').rejected.has('worker_n_candidate'));
        for (const key of ['dtype', 'metric_type', 'dim', 'repr', 'extra_info_size']) {
            assert.ok(truth.envelope.has(key), `envelope should parse ${key}`);
        }
    });
});

describe('check-param-truth synthetic drift detection', () => {
    it('accepts a synthetic repository whose parser, schema, and docs agree', () => {
        withTempDir(root => {
            writeToyRepo(root);
            const result = runToy(root);
            assert.deepEqual(result.errors, []);
            assert.deepEqual(result.summary, [
                'toy build: 3 C++ keys, 3 schema keys',
                'toy search: 2 C++ keys, 2 schema keys'
            ]);
        });
    });

    it('flags a new C++ key that is missing from the schema and undocumented', () => {
        withTempDir(root => {
            writeToyRepo(root);
            const mapper = readFile(root, 'src/algorithm/toy/toy.cpp').replace(
                '} else {',
                '} else if (key == "brand_new_knob") {\n            inner_json["brand_new_knob"].SetJson(value);\n        } else {'
            );
            writeFile(root, 'src/algorithm/toy/toy.cpp', mapper);
            const { errors } = runToy(root);
            assert.equal(errors.length, 2, errors.join('\n'));
            assert.match(errors[0], /toy build key "brand_new_knob" is accepted by the C\+\+ parser but missing from #\/\$defs\/index_param\/properties/);
            assert.match(errors[1], /indexes\/toy\.md: toy build key "brand_new_knob" .* not documented/);
        });
    });

    it('flags a stale schema key after the C++ parser stops accepting it', () => {
        withTempDir(root => {
            writeToyRepo(root);
            const mapper = readFile(root, 'src/algorithm/toy/toy.cpp').replace(
                /\} else if \(key == TOY_EF_CONSTRUCTION\) \{\n.*\n/,
                ''
            );
            writeFile(root, 'src/algorithm/toy/toy.cpp', mapper);
            const { errors } = runToy(root);
            assert.deepEqual(errors, [
                'docs/schemas/toy.schema.json: #/$defs/index_param/properties/ef_construction is not accepted by the toy C++ build parser (stale or hallucinated schema key)'
            ]);
        });
    });

    it('flags schema keys the C++ parser explicitly rejects', () => {
        withTempDir(root => {
            writeToyRepo(root);
            writeFile(
                root,
                'docs/schemas/toy.schema.json',
                toySchema({
                    indexParam: ['max_degree', 'ef_construction', 'use_reorder'],
                    searchParams: ['ef_search', 'parallelism', 'legacy_knob']
                })
            );
            const { errors } = runToy(root);
            assert.equal(errors.length, 1, errors.join('\n'));
            assert.match(errors[0], /search_params\/properties\/legacy_knob .*explicitly rejects it/);
        });
    });

    it('flags a C++ key that is in the schema but missing from the reference page', () => {
        withTempDir(root => {
            writeToyRepo(root);
            writeFile(
                root,
                'docs/docs/en/src/indexes/toy.md',
                TOY_DOC.replace('| `ef_search` | Search beam. |\n', '')
            );
            const { errors } = runToy(root);
            assert.equal(errors.length, 1, errors.join('\n'));
            assert.match(errors[0], /toy search key "ef_search" .* not documented/);
        });
    });

    it('flags hallucinated nested schema keys that match no C++ key or constant', () => {
        withTempDir(root => {
            writeToyRepo(root);
            writeFile(
                root,
                'docs/schemas/toy.schema.json',
                toySchema({
                    indexParam: ['max_degree', 'ef_construction', 'use_reorder'],
                    searchParams: ['ef_search', 'parallelism'],
                    extraDefs: {
                        io: { type: 'object', properties: { graph: {}, imaginary_io_knob: {} } }
                    }
                })
            );
            const { errors } = runToy(root);
            assert.deepEqual(errors, [
                'docs/schemas/toy.schema.json: #/$defs/io/properties/imaginary_io_knob does not match any C++ parameter key or string constant'
            ]);
        });
    });

    it('reports unresolved constants and missing parser functions instead of guessing', () => {
        withTempDir(root => {
            writeToyRepo(root);
            writeFile(
                root,
                'src/algorithm/toy/toy.cpp',
                readFile(root, 'src/algorithm/toy/toy.cpp').replace(
                    'key == "use_reorder"',
                    'key == TOY_UNDEFINED_CONSTANT'
                )
            );
            writeFile(
                root,
                'src/algorithm/toy/toy_parameter.cpp',
                readFile(root, 'src/algorithm/toy/toy_parameter.cpp').replace(
                    'ToySearchParameters::FromJson(',
                    'ToySearchParameters::FromRenamedJson('
                )
            );
            const { errors } = runToy(root);
            assert.ok(
                errors.includes(
                    '[toy build] src/algorithm/toy/toy.cpp: cannot resolve constant TOY_UNDEFINED_CONSTANT'
                ),
                errors.join('\n')
            );
            assert.ok(
                errors.includes(
                    '[toy search] src/algorithm/toy/toy_parameter.cpp: function ToySearchParameters::FromJson not found'
                ),
                errors.join('\n')
            );
        });
    });

    it('fails when rejected-passthrough evidence disappears from the C++ sources', () => {
        withTempDir(root => {
            writeToyRepo(root);
            const result = validateParamTruth({
                repositoryRoot: root,
                specs: TOY_SPECS,
                rejectedPassthroughKeys: new Map([
                    ['old_knob', { file: 'src/impl/old_knob.cpp', reason: 'removed' }]
                ])
            });
            assert.deepEqual(result.errors, [
                '[rejected-passthrough] src/impl/old_knob.cpp no longer rejects "old_knob"; update REJECTED_PASSTHROUGH_KEYS'
            ]);
        });
    });

    it('skips cleanly in synthetic repositories without src/algorithm', () => {
        withTempDir(root => {
            writeFile(root, 'docs/docs/en/src/README.md', '# Docs\n');
            const result = validateParamTruth({ repositoryRoot: root });
            assert.deepEqual(result, { errors: [], skipped: true, summary: [] });
            const logs = [];
            const originalLog = console.log;
            console.log = message => logs.push(message);
            try {
                assert.equal(main({ repositoryRoot: root }), true);
            } finally {
                console.log = originalLog;
            }
            assert.match(logs.join('\n'), /skipped: no src\/algorithm/);
        });
    });
});

describe('check-param-truth C++ parsing helpers', () => {
    it('parses literal, concatenated, char-array, and alias string constants', () => {
        const source = [
            'const char* const A = "alpha";',
            'inline constexpr char B[] = "beta";',
            'static constexpr const char* C = "ga"',
            '    "mma";',
            'const char* const D = A;',
            '// const char* const E = "commented";'
        ].join('\n');
        assert.deepEqual(
            [...parseStringConstants(source)],
            [
                ['A', 'alpha'],
                ['B', 'beta'],
                ['C', 'gamma']
            ]
        );
        assert.deepEqual([...parseConstantAliases(source)], [['D', 'A']]);
    });

    it('strips comments but keeps string literals that contain comment markers', () => {
        const stripped = stripCppComments('auto a = "x//y"; // drop\n/* block\n */ auto b = 1;');
        assert.match(stripped, /"x\/\/y"/);
        assert.doesNotMatch(stripped, /drop|block/);
        assert.equal(stripped.split('\n').length, 3);
    });

    it('extracts brace-balanced function bodies and ignores commented-out dispatch branches', () => {
        const body = extractFunctionBody(stripCppComments(TOY_MAPPER), 'Toy::CheckAndMappingExternalParam');
        assert.ok(body.includes('TOY_EF_CONSTRUCTION'));
        assert.equal(extractFunctionBody(TOY_MAPPER, 'Missing::Function'), null);
        const { tokens } = extractSpecTokens(TOY_MAPPER, TOY_SPECS[0].build[0]);
        assert.deepEqual(tokens, ['TOY_MAX_DEGREE', 'TOY_EF_CONSTRUCTION', '"use_reorder"']);
    });

    it('separates accepted reader keys from negated (rejected) lookups', () => {
        const result = extractSpecTokens(TOY_SEARCH, TOY_SPECS[0].search[0]);
        assert.deepEqual(result.tokens, ['TOY_EF_SEARCH', 'TOY_EF_SEARCH']);
        assert.deepEqual(result.rejected, ['"legacy_knob"']);
    });

    it('recognizes documented keys only in code spans or JSON strings', () => {
        assert.equal(isKeyDocumented('Set `ef_search` to 100.', 'ef_search'), true);
        assert.equal(isKeyDocumented('{"ef_search": 100}', 'ef_search'), true);
        assert.equal(isKeyDocumented('Tune ef_search carefully.', 'ef_search'), false);
        assert.equal(isKeyDocumented('`ef_search_max`', 'ef_search'), false);
    });
});
