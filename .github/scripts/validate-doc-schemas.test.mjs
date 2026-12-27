import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

import {
    DRAFT_2020_12_META_SCHEMA,
    INDEX_SCHEMA_NAMES,
    SCHEMA_BASE_URI,
    classifyDocJsonBlock,
    loadSchemas,
    validateAgainstSchema,
    validateBuildConfig,
    validateDocJsonBlocks,
    validateDocSchemas,
    validateSchemaFiles,
    validateSearchConfig
} from './validate-doc-schemas.mjs';

function withTempDir(fn) {
    const tempDir = mkdtempSync(path.join(os.tmpdir(), 'vsag-doc-schemas-test-'));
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

describe('docs/schemas/*.schema.json meta-validation', () => {
    it('validates all committed Draft 2020-12 schema files without errors', () => {
        assert.deepEqual(validateSchemaFiles(), []);
        const registry = loadSchemas();
        assert.deepEqual(registry.errors, []);
        for (const indexName of INDEX_SCHEMA_NAMES) {
            assert.ok(
                registry.byFile.has(`${indexName}.schema.json`),
                `expected ${indexName}.schema.json`
            );
        }
    });

    it('flags broken $ref targets, invalid x-vsag-tier annotations, and invalid defaults', () => {
        withTempDir(tempDir => {
            const schemasDir = path.join(tempDir, 'docs/schemas');
            writeFile(
                tempDir,
                'docs/schemas/bad.schema.json',
                JSON.stringify(
                    {
                        $schema: DRAFT_2020_12_META_SCHEMA,
                        $id: `${SCHEMA_BASE_URI}bad.schema.json`,
                        title: 'Broken Schema',
                        description: 'Synthetic broken schema fixture.',
                        type: 'object',
                        properties: {
                            missing_tier_and_desc: {
                                type: 'integer',
                                minimum: 10,
                                default: 2
                            },
                            bad_tier: {
                                type: 'string',
                                description: 'Invalid tier number.',
                                'x-vsag-tier': 4
                            },
                            broken_ref: {
                                $ref: '#/$defs/does_not_exist'
                            },
                            unimplemented_keywords: {
                                type: 'array',
                                description: 'Uses unimplemented Draft 2020-12 array keywords.',
                                'x-vsag-tier': 2,
                                prefixItems: [],
                                contains: { type: 'string' }
                            }
                        }
                    },
                    null,
                    2
                )
            );

            const errors = validateSchemaFiles({
                repositoryRoot: tempDir,
                schemasDir,
                requireSchemasDir: true
            });
            assert.ok(errors.some(err => err.includes('missing a non-empty "description"')));
            assert.ok(errors.some(err => err.includes('missing a valid "x-vsag-tier"')));
            assert.ok(errors.some(err => err.includes('"x-vsag-tier" must be 1, 2, or 3')));
            assert.ok(errors.some(err => err.includes('unresolved "$ref" target')));
            assert.ok(errors.some(err => err.includes('"prefixItems" must be a non-empty array')));
            assert.ok(errors.some(err => err.includes('keyword "contains"')));
        });
    });
});

describe('Boolean sparse query tuples', () => {
    const registry = loadSchemas();

    it('checks positional entries before applying items to the tail', () => {
        const schema = { prefixItems: [{ type: 'integer' }], items: { type: 'string' } };
        assert.deepEqual(validateAgainstSchema([1, 'ok'], schema, registry), []);
        assert.equal(validateAgainstSchema(['bad', 1], schema, registry).length, 2);
    });

    it('limits Boolean ranking to sindi_v2', () => {
        const params = {
            n_candidate: 3,
            boolean_query: { slots: [{ match_terms: [1], entities: [[[1, 1]]] }] }
        };
        assert.deepEqual(validateSearchConfig({ sindi_v2: params }, { registry }), []);
        const errors = validateSearchConfig({ sindi: params }, { registry });
        assert.ok(errors.some(err => err.includes('boolean_query')));
        assert.deepEqual(validateSearchConfig({ sindi: { n_candidate: 3 } }, { registry }), []);
    });

    it('accepts optional RANK only after Hard AND', () => {
        const validate = sindi_v2 => validateSearchConfig({ sindi_v2 }, { registry });
        const rank = { entities: [[[4, 1]], [[5, 1]]], weight: 2 };
        const slots = [{ entities: [[[1, 1]]] }];
        assert.deepEqual(validate({ must_terms: [1, 2, 3], rank }), []);
        assert.deepEqual(validate({ must_terms: [[1, 2], 3], rank, n_candidate: 10 }), []);
        for (const invalid of [
            { rank },
            { must_terms: [1, []] },
            { must_terms: [1, [2, -1]] },
            { must_terms: [1], rank: { ...rank, weight: -2 } },
            { must_terms: [1], rank: { entities: [] } },
            { must_terms: [1], rank, n_candidate: 0 },
            { andor_query: { slots }, rank },
            { boolean_query: { slots, rank } },
            { boolean_query: { slots: [{ ...slots[0], match_terms: [1] }] }, rank }
        ]) {
            assert.ok(validate(invalid).length > 0, JSON.stringify(invalid));
        }
    });

    it('separates hard membership from ANDOR ranking', () => {
        const validate = sindi_v2 => validateSearchConfig({ sindi_v2 }, { registry });
        const slots = [{ entities: [[[1, 1]]], weight: 2 }];
        const branch = { slots, aux: [[2, -1]] };
        assert.deepEqual(validate({ must_terms: [1, 2] }), []);
        assert.deepEqual(validate({ andor_query: branch }), []);
        assert.deepEqual(validate({ andor_query: { branches: [branch, { slots }] } }), []);
        for (const invalid of [
            { must_terms: [] },
            { must_terms: [1], andor_query: branch },
            { andor_query: { branches: [branch], slots } },
            { andor_query: { branches: [branch], ...branch } },
            { andor_query: { branches: [branch], aux: [[2, -1]] } },
            { andor_query: { slots: [{ ...slots[0], match_terms: [1] }] } },
            { andor_query: branch, n_candidate: 0 },
            { andor_query: branch, window_parallelism: 2 }
        ]) {
            assert.ok(validate(invalid).length > 0, JSON.stringify(invalid));
        }
    });

    it('validates sindi_v2 entity IDs, signed AUX and candidate depth', () => {
        const slot = { match_terms: [1, 2], entities: [[[1, 1]], [[2, 1]]] };
        const query = { slots: [slot], aux: [[3, -0.5]] };
        const params = { n_candidate: 200, boolean_query: query };
        const validate = () => validateSearchConfig({ sindi_v2: params }, { registry });
        assert.deepEqual(validate(), []);
        params.n_candidate = 0;
        assert.ok(validate().length > 0);
        params.n_candidate = 200;
        for (const pair of [[-1, 1], [1.5, 1], [1, -1], [1], [1, 2, 3]]) {
            slot.entities = [[pair]];
            assert.ok(validate().length > 0);
        }
    });
});

describe('valid Build JSON configurations across all VSAG indexes', () => {
    const registry = loadSchemas();

    it('accepts canonical Tier 1 Build configs (hgraph, ivf, sindi_v2, simq, RaBitQ split)', () => {
        const hgraphConfig = {
            dtype: 'float32',
            metric_type: 'l2',
            dim: 128,
            extra_info_size: 16,
            index_param: {
                base_quantization_type: 'sq8',
                use_reorder: true,
                precise_quantization_type: 'fp16',
                max_degree: 32,
                ef_construction: 400,
                use_attribute_filter: true
            }
        };
        assert.deepEqual(validateBuildConfig(hgraphConfig, { registry }), []);
        assert.deepEqual(validateBuildConfig(hgraphConfig, { indexName: 'hgraph', registry }), []);

        const rabitqSplitHGraph = {
            dtype: 'float32',
            metric_type: 'l2',
            dim: 768,
            index_param: {
                base_quantization_type: 'rabitq',
                precise_quantization_type: 'rabitq',
                use_reorder: true,
                rabitq_bits_per_dim_base: 3,
                rabitq_bits_per_dim_precise: 5,
                rabitq_bits_per_dim_query: 32,
                rabitq_use_fht: true,
                base_io_type: 'block_memory_io',
                base_supplement_io_type: 'async_io',
                base_file_path: '/tmp/hgraph_split',
                max_degree: 32,
                ef_construction: 300
            }
        };
        assert.deepEqual(validateBuildConfig(rabitqSplitHGraph, { indexName: 'hgraph', registry }), []);

        const ivfConfig = {
            dtype: 'float32',
            metric_type: 'cosine',
            dim: 256,
            lazy: { enabled: true, transition_threshold: 2000 },
            index_param: {
                partition_strategy_type: 'ivf',
                ivf_train_type: 'kmeans',
                buckets_count: 128,
                base_quantization_type: 'pqfs',
                base_pq_dim: 64,
                use_residual: true,
                use_reorder: true,
                precise_quantization_type: 'fp16',
                precise_codes_layout: 'bucket'
            }
        };
        assert.deepEqual(validateBuildConfig(ivfConfig, { registry }), []);
        assert.deepEqual(validateBuildConfig(ivfConfig, { indexName: 'ivf', registry }), []);

        const sindiV2Config = {
            dtype: 'sparse',
            metric_type: 'ip',
            index_param: {
                term_id_limit: 50000,
                window_size: 50000,
                doc_prune_ratio: 0.1,
                use_quantization: 'fp16',
                use_reorder: true,
                rerank_type: 'fp32',
                remap_term_ids: true,
                term_io: { type: 'async_io', file_path: '/tmp/sindi_v2.terms' },
                rerank_io: { type: 'block_memory_io' }
            }
        };
        assert.deepEqual(validateBuildConfig(sindiV2Config, { registry }), []);
        assert.deepEqual(validateBuildConfig(sindiV2Config, { indexName: 'sindi_v2', registry }), []);

        const simqConfig = {
            dtype: 'float32',
            metric_type: 'ip',
            dim: 128,
            repr: 'multi_vector',
            index_param: {
                base_io_type: 'memory_io',
                quantization_type: 'fp16',
                init_cluster_ratio: 0.2,
                max_cluster_size: 64,
                split_start_idx: 32,
                coarse_k: 8,
                rerank_k: 100
            }
        };
        assert.deepEqual(validateBuildConfig(simqConfig, { registry }), []);
        assert.deepEqual(validateBuildConfig(simqConfig, { indexName: 'simq', registry }), []);
    });

    it('accepts Tier 2 & Tier 3 Build configs (lazy_hgraph, pyramid, brute_force, warp, sindi)', () => {
        const lazyTopLevel = {
            dtype: 'float32',
            metric_type: 'l2',
            dim: 128,
            lazy_hgraph: {
                transition_threshold: 1000,
                hgraph: {
                    base_quantization_type: 'sq8',
                    max_degree: 32,
                    ef_construction: 200
                }
            }
        };
        assert.deepEqual(validateBuildConfig(lazyTopLevel, { registry }), []);
        assert.deepEqual(
            validateBuildConfig(lazyTopLevel, { indexName: 'lazy_hgraph', registry }),
            []
        );

        const lazyViaIndexParam = {
            dtype: 'float16',
            metric_type: 'cosine',
            dim: 64,
            index_param: {
                transition_threshold: 500,
                hgraph: { base_quantization_type: 'fp16' }
            }
        };
        assert.deepEqual(
            validateBuildConfig(lazyViaIndexParam, { indexName: 'lazy_hgraph', registry }),
            []
        );

        const pyramidConfig = {
            dtype: 'float32',
            metric_type: 'l2',
            dim: 128,
            index_param: {
                base_quantization_type: 'tq',
                tq_chain: 'pca, rom, sq8_uniform',
                rabitq_pca_dim: 64,
                use_reorder: true,
                precise_quantization_type: 'fp16',
                max_degree: 32,
                ef_construction: 200,
                no_build_levels: [0],
                index_min_size: 32,
                store_paths: true,
                hierarchies: [
                    'tenant',
                    { name: 'catalog', max_degree: 24, no_build_levels: [0, 1] }
                ]
            }
        };
        assert.deepEqual(validateBuildConfig(pyramidConfig, { registry }), []);
        assert.deepEqual(validateBuildConfig(pyramidConfig, { indexName: 'pyramid', registry }), []);

        const bruteForceMinimal = {
            dtype: 'float32',
            metric_type: 'l2',
            dim: 64
        };
        assert.deepEqual(validateBuildConfig(bruteForceMinimal, { registry }), []);
        assert.deepEqual(
            validateBuildConfig(bruteForceMinimal, { indexName: 'brute_force', registry }),
            []
        );

        const warpConfig = {
            dtype: 'float16',
            metric_type: 'l2',
            dim: 32,
            index_param: {
                base_quantization_type: 'sq8_uniform',
                base_io_type: 'block_memory_io',
                resize_increase_count_bit: 10
            }
        };
        assert.deepEqual(validateBuildConfig(warpConfig, { indexName: 'warp', registry }), []);

        const legacySindiConfig = {
            dtype: 'sparse',
            metric_type: 'ip',
            dim: 1024,
            index_param: {
                term_id_limit: 30000,
                window_size: 50000,
                use_quantization: true,
                use_reorder: true,
                rerank_type: 'dmq8'
            }
        };
        assert.deepEqual(
            validateBuildConfig(legacySindiConfig, { indexName: 'sindi', registry }),
            []
        );
    });
});

describe('rejection of invalid or hallucinated Build JSON configurations', () => {
    const registry = loadSchemas();

    it('rejects misplaced index parameters at root and search-style index keys at build time', () => {
        const misplacedRootKnob = {
            dtype: 'float32',
            metric_type: 'l2',
            dim: 128,
            max_degree: 32
        };
        assert.ok(
            validateBuildConfig(misplacedRootKnob, { registry }).some(err =>
                err.includes('unknown property "max_degree"')
            )
        );

        const wrongEnvelopeKey = {
            dtype: 'float32',
            metric_type: 'l2',
            dim: 128,
            ivf: { buckets_count: 256 }
        };
        assert.ok(
            validateBuildConfig(wrongEnvelopeKey, { registry }).some(err =>
                err.includes('unknown property "ivf"')
            )
        );
    });

    it('rejects hallucinated parameter names, wrong dtype literals, and cross-index key mixes', () => {
        const hallucinatedKey = {
            dtype: 'float32',
            metric_type: 'l2',
            dim: 128,
            index_param: {
                M: 32,
                efConstruction: 200
            }
        };
        assert.ok(validateBuildConfig(hallucinatedKey, { registry }).length > 0);

        const wrongDtypeLiteral = {
            dtype: 'fp16',
            metric_type: 'l2',
            dim: 128
        };
        assert.ok(validateBuildConfig(wrongDtypeLiteral, { registry }).length > 0);

        const missingDenseDim = {
            dtype: 'float32',
            metric_type: 'l2',
            index_param: { max_degree: 32 }
        };
        assert.ok(
            validateBuildConfig(missingDenseDim, { registry }).some(err =>
                err.includes('missing required property "dim"')
            )
        );

        const mixedHGraphAndIvf = {
            dtype: 'float32',
            metric_type: 'l2',
            dim: 128,
            index_param: {
                max_degree: 32,
                buckets_count: 256
            }
        };
        assert.ok(validateBuildConfig(mixedHGraphAndIvf, { registry }).length > 0);
    });

    it('enforces conditional and index-specific build invariants', () => {
        // Pyramid requires index_param
        assert.ok(
            validateBuildConfig(
                { dtype: 'float32', metric_type: 'l2', dim: 64 },
                { indexName: 'pyramid', registry }
            ).some(err => err.includes('missing required property "index_param"'))
        );

        // WARP rejects BruteForce-only keys like thread_count or use_attribute_filter
        assert.ok(
            validateBuildConfig(
                {
                    dtype: 'float32',
                    metric_type: 'ip',
                    dim: 32,
                    index_param: { thread_count: 4 }
                },
                { indexName: 'warp', registry }
            ).some(err => err.includes('unknown property "thread_count"'))
        );

        // tq_chain requires base_quantization_type === "tq"
        assert.ok(
            validateBuildConfig(
                {
                    dtype: 'float32',
                    metric_type: 'l2',
                    dim: 128,
                    index_param: {
                        base_quantization_type: 'sq8_uniform',
                        tq_chain: 'rom, sq8_uniform'
                    }
                },
                { indexName: 'hgraph', registry }
            ).length > 0
        );

        // RaBitQ split requires use_reorder: true
        assert.ok(
            validateBuildConfig(
                {
                    dtype: 'float32',
                    metric_type: 'l2',
                    dim: 128,
                    index_param: {
                        base_quantization_type: 'rabitq',
                        precise_quantization_type: 'rabitq',
                        use_reorder: false,
                        rabitq_bits_per_dim_base: 3,
                        rabitq_bits_per_dim_precise: 5
                    }
                },
                { indexName: 'hgraph', registry }
            ).length > 0
        );

        // SINDI_V2 file-backed term_io requires file_path
        assert.ok(
            validateBuildConfig(
                {
                    dtype: 'sparse',
                    metric_type: 'ip',
                    index_param: {
                        term_io: { type: 'async_io' }
                    }
                },
                { indexName: 'sindi_v2', registry }
            ).some(err => err.includes('missing required property "file_path"'))
        );
    });
});

describe('valid and invalid Search JSON configurations', () => {
    const registry = loadSchemas();

    it('accepts valid Search JSON configs across all index families', () => {
        assert.deepEqual(
            validateSearchConfig(
                {
                    threshold: 4.0,
                    hgraph: {
                        ef_search: 200,
                        brute_force_threshold: 0.02,
                        early_stop: { type: 'distance', alpha: 1.15 }
                    }
                },
                { registry }
            ),
            []
        );

        assert.deepEqual(
            validateSearchConfig(
                { ivf: { scan_buckets_count: 16, factor: 2.0, parallelism: 4 } },
                { registry }
            ),
            []
        );

        assert.deepEqual(
            validateSearchConfig(
                { sindi_v2: { n_candidate: 100, query_prune_ratio: 0.05 } },
                { registry }
            ),
            []
        );

        assert.deepEqual(
            validateSearchConfig(
                { simq: { coarse_k: 16, rerank_k: 120, rabitq_pruning: true } },
                { registry }
            ),
            []
        );

        assert.deepEqual(
            validateSearchConfig(
                {
                    pyramid: {
                        ef_search: 100,
                        subindex_ef_search: 50,
                        hierarchies: ['site', 'category'],
                        hierarchy_op: 'union'
                    }
                },
                { registry }
            ),
            []
        );

        assert.deepEqual(validateSearchConfig({}, { registry }), []);
        assert.deepEqual(
            validateSearchConfig({ parallelism: 4, threshold: 2.5 }, { registry }),
            []
        );
        assert.deepEqual(
            validateSearchConfig({ brute_force: { parallelism: 8 } }, { registry }),
            []
        );
        assert.deepEqual(
            validateSearchConfig({ sindi: { n_candidate: 50 } }, { registry }),
            []
        );
    });

    it('rejects misplaced root search keys, missing required search keys, and invalid wrappers', () => {
        // ef_search placed at root instead of inside {"hgraph": ...} or {"pyramid": ...}
        assert.ok(
            validateSearchConfig({ ef_search: 100 }, { registry }).some(err =>
                err.includes('unknown property "ef_search"')
            )
        );

        // Hallucinated nprobe inside ivf
        assert.ok(validateSearchConfig({ ivf: { nprobe: 16 } }, { registry }).length > 0);

        // Missing mandatory ef_search / scan_buckets_count
        assert.ok(validateSearchConfig({ hgraph: {} }, { registry }).length > 0);
        assert.ok(validateSearchConfig({ ivf: {} }, { registry }).length > 0);
        assert.ok(validateSearchConfig({ pyramid: {} }, { registry }).length > 0);

        // Non-existent "warp" or "lazy_hgraph" search wrappers
        assert.ok(
            validateSearchConfig({ warp: { parallelism: 4 } }, { registry }).some(err =>
                err.includes('unknown property "warp"')
            )
        );
        assert.ok(
            validateSearchConfig({ lazy_hgraph: { ef_search: 100 } }, { registry }).some(err =>
                err.includes('unknown property "lazy_hgraph"')
            )
        );

        // Multiple Pyramid hierarchies without hierarchy_op
        assert.ok(
            validateSearchConfig(
                { pyramid: { ef_search: 100, hierarchies: ['a', 'b'] } },
                { indexName: 'pyramid', registry }
            ).some(err => err.includes('missing required property "hierarchy_op"'))
        );
    });
});

describe('Markdown fenced JSON block classification and scanning', () => {
    it('classifies Build, Search, index_param, and non-config AutoTune payloads accurately', () => {
        const registry = loadSchemas();
        const opts = { knownIndexParamKeys: registry.knownIndexParamKeys };

        assert.equal(
            classifyDocJsonBlock({ dtype: 'float32', metric_type: 'l2', dim: 128 }, opts).kind,
            'build'
        );
        assert.equal(classifyDocJsonBlock({ hgraph: { ef_search: 100 } }, opts).kind, 'search');
        assert.equal(
            classifyDocJsonBlock({ base_io_type: 'async_io', base_file_path: '/tmp/a' }, opts).kind,
            'index_param'
        );
        assert.equal(
            classifyDocJsonBlock(
                {
                    version: 1,
                    workload: { top_k: 10, concurrency: 16 },
                    objective: { metric: 'latency_avg_ms' }
                },
                opts
            ).kind,
            'skip'
        );
    });

    it('catches drifted Build/Search JSON blocks in Markdown docs while skipping AutoTune JSON', () => {
        withTempDir(tempDir => {
            const header = '<!-- vsag-doc\ntier: 1\ncategory: guide\nstatus: recommended\n-->\n\n';
            writeFile(
                tempDir,
                'docs/docs/en/src/guide/good.md',
                [
                    header,
                    '# Good Guide',
                    '',
                    '```json',
                    '{"dtype": "float32", "metric_type": "l2", "dim": 128, "index_param": {"max_degree": 32}}',
                    '```',
                    '',
                    '```json',
                    '{"version": 1, "workload": {"top_k": 10}}',
                    '```',
                    ''
                ].join('\n')
            );
            assert.deepEqual(validateDocJsonBlocks({ repositoryRoot: tempDir }), []);

            writeFile(
                tempDir,
                'docs/docs/en/src/guide/drifted.md',
                [
                    header,
                    '# Drifted Guide',
                    '',
                    '```json',
                    '{"ef_search": 100}',
                    '```',
                    ''
                ].join('\n')
            );
            const errors = validateDocJsonBlocks({ repositoryRoot: tempDir });
            assert.ok(errors.length >= 1);
            assert.ok(
                errors.some(err =>
                    /drifted\.md:10 \[search\]: .*unknown property "ef_search"/.test(err)
                )
            );
        });
    });

    it('validates all real repository schema files and migrated doc JSON blocks cleanly', () => {
        assert.deepEqual(validateDocSchemas(), []);
    });
});
