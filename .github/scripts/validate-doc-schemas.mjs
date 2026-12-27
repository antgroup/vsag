import { existsSync, readdirSync, readFileSync, realpathSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const SCRIPT_PATH = fileURLToPath(import.meta.url);
export const DEFAULT_REPOSITORY_ROOT = path.resolve(path.dirname(SCRIPT_PATH), '../..');

export const SCHEMA_BASE_URI = 'https://vsag.io/docs/schemas/';
export const DRAFT_2020_12_META_SCHEMA = 'https://json-schema.org/draft/2020-12/schema';

export const INDEX_SCHEMA_NAMES = [
    'hgraph',
    'ivf',
    'sindi_v2',
    'simq',
    'lazy_hgraph',
    'pyramid',
    'brute_force',
    'warp',
    'sindi'
];

export const REQUIRED_SCHEMA_FILES = [
    'common.schema.json',
    'index-build.schema.json',
    'index-search.schema.json',
    ...INDEX_SCHEMA_NAMES.map(name => `${name}.schema.json`)
];

export const DOCS_LANGUAGE_ROOTS = ['docs/docs/en/src', 'docs/docs/zh/src'];

const UNCONDITIONAL_SCAN_DIRS = new Set([
    'guide',
    'scenarios',
    'tuning',
    'indexes',
    'quantization'
]);

const MIGRATED_SCAN_DIRS = new Set(['advanced', 'resources']);

const ALLOWED_SCHEMA_KEYWORDS = new Set([
    '$schema',
    '$id',
    '$ref',
    '$defs',
    '$comment',
    'title',
    'description',
    'default',
    'deprecated',
    'examples',
    'readOnly',
    'writeOnly',
    'type',
    'enum',
    'const',
    'minimum',
    'maximum',
    'exclusiveMinimum',
    'exclusiveMaximum',
    'multipleOf',
    'minLength',
    'maxLength',
    'pattern',
    'items',
    'prefixItems',
    'minItems',
    'maxItems',
    'uniqueItems',
    'properties',
    'patternProperties',
    'additionalProperties',
    'required',
    'dependentRequired',
    'propertyNames',
    'minProperties',
    'maxProperties',
    'allOf',
    'anyOf',
    'oneOf',
    'not',
    'if',
    'then',
    'else',
    'x-vsag-tier'
]);

const VALID_JSON_TYPES = new Set([
    'object',
    'array',
    'string',
    'number',
    'integer',
    'boolean',
    'null'
]);

const BUILD_ENVELOPE_KEYS = new Set([
    'dtype',
    'metric_type',
    'index_param',
    'lazy_hgraph',
    'lazy'
]);

const SEARCH_ENVELOPE_KEYS = new Set([
    'hgraph',
    'ivf',
    'sindi_v2',
    'sindi',
    'simq',
    'pyramid',
    'brute_force',
    'warp',
    'threshold',
    'parallelism',
    'timeout_ms',
    'factor',
    'enable_reorder',
    'use_extra_info_filter',
    'ef_search',
    'scan_buckets_count',
    'n_candidate',
    'nprobe',
    'subindex_ef_search'
]);

const NON_CONFIG_PAYLOAD_KEYS = new Set([
    'version',
    'data_path',
    'indexes',
    'workload',
    'constraints',
    'objective',
    'tuning_config',
    'output',
    'create_params',
    'search_params',
    '$range',
    'fixed',
    'choices',
    'integer_range',
    'float_range',
    'recommendation',
    'best_effort',
    'builds',
    'trials',
    'request',
    'elapsed_seconds',
    'report_path',
    'index_name',
    'metrics',
    'artifacts',
    'evidence',
    'stage',
    'code',
    'message',
    'distance_evaluations',
    'distance_evaluations_by_phase',
    'distance_evaluations_by_backend',
    '_analysis',
    'final_graph_build_count',
    'doc_vector_count_distribution'
]);

function toPosixPath(filePath) {
    return filePath.split(path.sep).join('/');
}

function isPlainObject(value) {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function deepEqual(left, right) {
    if (Object.is(left, right)) {
        return true;
    }
    if (typeof left !== typeof right || left === null || right === null) {
        return false;
    }
    if (Array.isArray(left)) {
        if (!Array.isArray(right) || left.length !== right.length) {
            return false;
        }
        return left.every((item, idx) => deepEqual(item, right[idx]));
    }
    if (isPlainObject(left) && isPlainObject(right)) {
        const leftKeys = Object.keys(left);
        const rightKeys = Object.keys(right);
        if (leftKeys.length !== rightKeys.length) {
            return false;
        }
        return leftKeys.every(
            key => Object.prototype.hasOwnProperty.call(right, key) && deepEqual(left[key], right[key])
        );
    }
    return false;
}

function matchesJsonType(value, expectedType) {
    switch (expectedType) {
        case 'null':
            return value === null;
        case 'boolean':
            return typeof value === 'boolean';
        case 'string':
            return typeof value === 'string';
        case 'number':
            return typeof value === 'number' && Number.isFinite(value);
        case 'integer':
            return typeof value === 'number' && Number.isInteger(value);
        case 'array':
            return Array.isArray(value);
        case 'object':
            return isPlainObject(value);
        default:
            return false;
    }
}

function describeValueType(value) {
    if (value === null) {
        return 'null';
    }
    if (Array.isArray(value)) {
        return 'array';
    }
    if (typeof value === 'number') {
        return Number.isInteger(value) ? 'integer' : 'number';
    }
    return typeof value;
}

function decodePointerToken(token) {
    return decodeURIComponent(token).replace(/~1/g, '/').replace(/~0/g, '~');
}

function resolveJsonPointer(documentRoot, pointer) {
    if (pointer === '' || pointer === '#') {
        return documentRoot;
    }
    const clean = pointer.startsWith('#') ? pointer.slice(1) : pointer;
    if (!clean.startsWith('/')) {
        return undefined;
    }
    const segments = clean.slice(1).split('/').map(decodePointerToken);
    let current = documentRoot;
    for (const segment of segments) {
        if (Array.isArray(current)) {
            const idx = Number(segment);
            if (!Number.isInteger(idx) || idx < 0 || idx >= current.length) {
                return undefined;
            }
            current = current[idx];
        } else if (isPlainObject(current) && Object.prototype.hasOwnProperty.call(current, segment)) {
            current = current[segment];
        } else {
            return undefined;
        }
    }
    return current;
}

export function resolveRefTarget(refString, currentBaseId, registry) {
    let resolvedUrl;
    try {
        resolvedUrl = new URL(refString, currentBaseId);
    } catch {
        return null;
    }
    const docId = `${resolvedUrl.origin}${resolvedUrl.pathname}`;
    const targetDoc = registry.byId.get(docId);
    if (!targetDoc) {
        return null;
    }
    const pointer = resolvedUrl.hash || '#';
    const subschema = resolveJsonPointer(targetDoc.schema, pointer);
    if (subschema === undefined) {
        return null;
    }
    return {
        schema: subschema,
        baseId: docId
    };
}

export function loadSchemas({
    repositoryRoot = DEFAULT_REPOSITORY_ROOT,
    schemasDir
} = {}) {
    const resolvedSchemasDir =
        schemasDir ??
        (existsSync(path.join(repositoryRoot, 'docs/schemas'))
            ? path.join(repositoryRoot, 'docs/schemas')
            : path.join(DEFAULT_REPOSITORY_ROOT, 'docs/schemas'));

    const byId = new Map();
    const byFile = new Map();
    const parseErrors = [];

    if (!existsSync(resolvedSchemasDir)) {
        return {
            schemasDir: resolvedSchemasDir,
            byId,
            byFile,
            knownIndexParamKeys: new Set(),
            errors: [`${toPosixPath(path.relative(repositoryRoot, resolvedSchemasDir)) || 'docs/schemas'}: directory does not exist`]
        };
    }

    const files = readdirSync(resolvedSchemasDir)
        .filter(name => name.endsWith('.schema.json'))
        .sort();

    for (const fileName of files) {
        const absPath = path.join(resolvedSchemasDir, fileName);
        const relLabel = toPosixPath(path.relative(repositoryRoot, absPath));
        let parsed;
        try {
            parsed = JSON.parse(readFileSync(absPath, 'utf8'));
        } catch (error) {
            parseErrors.push(`${relLabel}: invalid JSON (${error.message})`);
            continue;
        }
        if (!isPlainObject(parsed)) {
            parseErrors.push(`${relLabel}: top-level schema must be a JSON object`);
            continue;
        }
        const entry = { fileName, absPath, relLabel, schema: parsed };
        byFile.set(fileName, entry);
        if (typeof parsed.$id === 'string' && parsed.$id.length > 0) {
            if (byId.has(parsed.$id)) {
                parseErrors.push(`${relLabel}: duplicate $id "${parsed.$id}"`);
            } else {
                byId.set(parsed.$id, entry);
            }
        }
    }

    const knownIndexParamKeys = new Set();
    for (const indexName of INDEX_SCHEMA_NAMES) {
        const entry = byFile.get(`${indexName}.schema.json`);
        const props = entry?.schema?.$defs?.index_param?.properties;
        if (isPlainObject(props)) {
            for (const key of Object.keys(props)) {
                knownIndexParamKeys.add(key);
            }
        }
    }

    return {
        schemasDir: resolvedSchemasDir,
        byId,
        byFile,
        knownIndexParamKeys,
        errors: parseErrors
    };
}

export function validateAgainstSchema(
    value,
    schema,
    registry,
    {
        baseId = `${SCHEMA_BASE_URI}index-build.schema.json`,
        instancePath = '$',
        refStack = new Set()
    } = {}
) {
    if (typeof schema === 'boolean') {
        return schema ? [] : [`${instancePath}: disallowed by boolean false schema`];
    }
    if (!isPlainObject(schema)) {
        return [`${instancePath}: invalid schema node`];
    }

    const activeBaseId = typeof schema.$id === 'string' ? schema.$id : baseId;
    const errors = [];

    if (typeof schema.$ref === 'string') {
        const refKey = `${activeBaseId}::${schema.$ref}::${instancePath}`;
        if (refStack.has(refKey)) {
            return [`${instancePath}: cyclic $ref "${schema.$ref}"`];
        }
        const resolved = resolveRefTarget(schema.$ref, activeBaseId, registry);
        if (!resolved) {
            return [`${instancePath}: unresolved $ref "${schema.$ref}"`];
        }
        const nextStack = new Set(refStack);
        nextStack.add(refKey);
        errors.push(
            ...validateAgainstSchema(value, resolved.schema, registry, {
                baseId: resolved.baseId,
                instancePath,
                refStack: nextStack
            })
        );
    }

    if (schema.type !== undefined) {
        const allowedTypes = Array.isArray(schema.type) ? schema.type : [schema.type];
        if (!allowedTypes.some(expected => matchesJsonType(value, expected))) {
            errors.push(
                `${instancePath}: expected type ${allowedTypes.join('|')}, got ${describeValueType(value)}`
            );
            return errors;
        }
    }

    if (Object.prototype.hasOwnProperty.call(schema, 'const')) {
        if (!deepEqual(value, schema.const)) {
            errors.push(
                `${instancePath}: expected constant ${JSON.stringify(schema.const)}, got ${JSON.stringify(value)}`
            );
        }
    }

    if (Array.isArray(schema.enum)) {
        if (!schema.enum.some(candidate => deepEqual(value, candidate))) {
            errors.push(
                `${instancePath}: value ${JSON.stringify(value)} must be one of [${schema.enum
                    .map(item => JSON.stringify(item))
                    .join(', ')}]`
            );
        }
    }

    if (typeof value === 'number' && Number.isFinite(value)) {
        if (typeof schema.minimum === 'number' && value < schema.minimum) {
            errors.push(`${instancePath}: ${value} must be >= ${schema.minimum}`);
        }
        if (typeof schema.maximum === 'number' && value > schema.maximum) {
            errors.push(`${instancePath}: ${value} must be <= ${schema.maximum}`);
        }
        if (typeof schema.exclusiveMinimum === 'number' && value <= schema.exclusiveMinimum) {
            errors.push(`${instancePath}: ${value} must be > ${schema.exclusiveMinimum}`);
        }
        if (typeof schema.exclusiveMaximum === 'number' && value >= schema.exclusiveMaximum) {
            errors.push(`${instancePath}: ${value} must be < ${schema.exclusiveMaximum}`);
        }
        if (typeof schema.multipleOf === 'number' && schema.multipleOf > 0) {
            const quotient = value / schema.multipleOf;
            if (Math.abs(quotient - Math.round(quotient)) > 1e-9) {
                errors.push(`${instancePath}: ${value} must be a multiple of ${schema.multipleOf}`);
            }
        }
    }

    if (typeof value === 'string') {
        const codePointLength = [...value].length;
        if (typeof schema.minLength === 'number' && codePointLength < schema.minLength) {
            errors.push(
                `${instancePath}: string length ${codePointLength} must be >= ${schema.minLength}`
            );
        }
        if (typeof schema.maxLength === 'number' && codePointLength > schema.maxLength) {
            errors.push(
                `${instancePath}: string length ${codePointLength} must be <= ${schema.maxLength}`
            );
        }
        if (typeof schema.pattern === 'string') {
            const regex = new RegExp(schema.pattern, 'u');
            if (!regex.test(value)) {
                errors.push(`${instancePath}: "${value}" does not match pattern /${schema.pattern}/`);
            }
        }
    }

    if (Array.isArray(value)) {
        if (typeof schema.minItems === 'number' && value.length < schema.minItems) {
            errors.push(`${instancePath}: array length ${value.length} must be >= ${schema.minItems}`);
        }
        if (typeof schema.maxItems === 'number' && value.length > schema.maxItems) {
            errors.push(`${instancePath}: array length ${value.length} must be <= ${schema.maxItems}`);
        }
        if (schema.uniqueItems === true) {
            for (let i = 0; i < value.length; i += 1) {
                for (let j = i + 1; j < value.length; j += 1) {
                    if (deepEqual(value[i], value[j])) {
                        errors.push(`${instancePath}: duplicate array item at index ${j}`);
                        break;
                    }
                }
            }
        }
        const prefix = Array.isArray(schema.prefixItems) ? schema.prefixItems : [];
        for (let idx = 0; idx < value.length; idx += 1) {
            const item = idx < prefix.length ? prefix[idx] : schema.items;
            if (item !== undefined) {
                errors.push(
                    ...validateAgainstSchema(value[idx], item, registry, {
                        baseId: activeBaseId,
                        instancePath: `${instancePath}[${idx}]`,
                        refStack
                    })
                );
            }
        }
    }

    if (isPlainObject(value)) {
        const keys = Object.keys(value);
        if (typeof schema.minProperties === 'number' && keys.length < schema.minProperties) {
            errors.push(
                `${instancePath}: object property count ${keys.length} must be >= ${schema.minProperties}`
            );
        }
        if (typeof schema.maxProperties === 'number' && keys.length > schema.maxProperties) {
            errors.push(
                `${instancePath}: object property count ${keys.length} must be <= ${schema.maxProperties}`
            );
        }

        if (Array.isArray(schema.required)) {
            for (const requiredKey of schema.required) {
                if (!Object.prototype.hasOwnProperty.call(value, requiredKey)) {
                    errors.push(`${instancePath}: missing required property "${requiredKey}"`);
                }
            }
        }

        if (isPlainObject(schema.dependentRequired)) {
            for (const [triggerKey, dependentKeys] of Object.entries(schema.dependentRequired)) {
                if (Object.prototype.hasOwnProperty.call(value, triggerKey)) {
                    for (const depKey of dependentKeys) {
                        if (!Object.prototype.hasOwnProperty.call(value, depKey)) {
                            errors.push(
                                `${instancePath}: property "${triggerKey}" requires "${depKey}"`
                            );
                        }
                    }
                }
            }
        }

        const declaredProps = isPlainObject(schema.properties) ? schema.properties : {};
        const patternEntries = isPlainObject(schema.patternProperties)
            ? Object.entries(schema.patternProperties).map(([pattern, sub]) => [
                  new RegExp(pattern, 'u'),
                  sub
              ])
            : [];

        for (const key of keys) {
            let matched = false;
            const childPath = `${instancePath}.${key}`;

            if (Object.prototype.hasOwnProperty.call(declaredProps, key)) {
                matched = true;
                errors.push(
                    ...validateAgainstSchema(value[key], declaredProps[key], registry, {
                        baseId: activeBaseId,
                        instancePath: childPath,
                        refStack
                    })
                );
            }

            for (const [regex, patternSubschema] of patternEntries) {
                if (regex.test(key)) {
                    matched = true;
                    errors.push(
                        ...validateAgainstSchema(value[key], patternSubschema, registry, {
                            baseId: activeBaseId,
                            instancePath: childPath,
                            refStack
                        })
                    );
                }
            }

            if (!matched && schema.additionalProperties !== undefined) {
                if (schema.additionalProperties === false) {
                    errors.push(`${instancePath}: unknown property "${key}" is not allowed`);
                } else if (isPlainObject(schema.additionalProperties)) {
                    errors.push(
                        ...validateAgainstSchema(
                            value[key],
                            schema.additionalProperties,
                            registry,
                            {
                                baseId: activeBaseId,
                                instancePath: childPath,
                                refStack
                            }
                        )
                    );
                }
            }

            if (schema.propertyNames !== undefined) {
                errors.push(
                    ...validateAgainstSchema(key, schema.propertyNames, registry, {
                        baseId: activeBaseId,
                        instancePath: `${instancePath}[propertyName:${JSON.stringify(key)}]`,
                        refStack
                    })
                );
            }
        }
    }

    if (Array.isArray(schema.allOf)) {
        for (const subschema of schema.allOf) {
            errors.push(
                ...validateAgainstSchema(value, subschema, registry, {
                    baseId: activeBaseId,
                    instancePath,
                    refStack
                })
            );
        }
    }

    if (Array.isArray(schema.anyOf)) {
        const branchResults = schema.anyOf.map(subschema =>
            validateAgainstSchema(value, subschema, registry, {
                baseId: activeBaseId,
                instancePath,
                refStack
            })
        );
        if (!branchResults.some(branchErrors => branchErrors.length === 0)) {
            const bestBranch = branchResults.reduce((best, current) =>
                current.length < best.length ? current : best
            );
            errors.push(
                `${instancePath}: did not match any allowed schema variant (closest mismatch: ${bestBranch.join('; ')})`
            );
        }
    }

    if (Array.isArray(schema.oneOf)) {
        const branchResults = schema.oneOf.map(subschema =>
            validateAgainstSchema(value, subschema, registry, {
                baseId: activeBaseId,
                instancePath,
                refStack
            })
        );
        const passingCount = branchResults.filter(branchErrors => branchErrors.length === 0).length;
        if (passingCount === 0) {
            const bestBranch = branchResults.reduce((best, current) =>
                current.length < best.length ? current : best
            );
            errors.push(
                `${instancePath}: did not match any valid schema option (closest mismatch: ${bestBranch.join('; ')})`
            );
        } else if (passingCount > 1) {
            errors.push(
                `${instancePath}: matched ${passingCount} mutually exclusive oneOf branches (expected 1)`
            );
        }
    }

    if (schema.not !== undefined) {
        const negatedErrors = validateAgainstSchema(value, schema.not, registry, {
            baseId: activeBaseId,
            instancePath,
            refStack
        });
        if (negatedErrors.length === 0) {
            errors.push(`${instancePath}: matched prohibited schema condition ("not")`);
        }
    }

    if (schema.if !== undefined) {
        const conditionErrors = validateAgainstSchema(value, schema.if, registry, {
            baseId: activeBaseId,
            instancePath,
            refStack
        });
        if (conditionErrors.length === 0) {
            if (schema.then !== undefined) {
                errors.push(
                    ...validateAgainstSchema(value, schema.then, registry, {
                        baseId: activeBaseId,
                        instancePath,
                        refStack
                    })
                );
            }
        } else if (schema.else !== undefined) {
            errors.push(
                ...validateAgainstSchema(value, schema.else, registry, {
                    baseId: activeBaseId,
                    instancePath,
                    refStack
                })
            );
        }
    }

    return errors;
}

function resolveEffectiveAnnotation(node, annotationKey, baseId, registry, seen = new Set()) {
    if (!isPlainObject(node)) {
        return undefined;
    }
    if (Object.prototype.hasOwnProperty.call(node, annotationKey)) {
        return node[annotationKey];
    }
    if (typeof node.$ref === 'string') {
        const refKey = `${baseId}::${node.$ref}`;
        if (seen.has(refKey)) {
            return undefined;
        }
        const resolved = resolveRefTarget(node.$ref, baseId, registry);
        if (resolved) {
            const nextSeen = new Set(seen);
            nextSeen.add(refKey);
            return resolveEffectiveAnnotation(
                resolved.schema,
                annotationKey,
                resolved.baseId,
                registry,
                nextSeen
            );
        }
    }
    return undefined;
}

function inspectSchemaNode(
    node,
    baseId,
    registry,
    nodeLabel,
    isPropertyDefinition = false,
    inCondition = false
) {
    const errors = [];
    if (typeof node === 'boolean') {
        return errors;
    }
    if (!isPlainObject(node)) {
        errors.push(`${nodeLabel}: schema node must be an object or boolean`);
        return errors;
    }

    const currentBaseId = typeof node.$id === 'string' ? node.$id : baseId;

    for (const key of Object.keys(node)) {
        if (!ALLOWED_SCHEMA_KEYWORDS.has(key)) {
            errors.push(`${nodeLabel}: unsupported or unknown JSON Schema Draft 2020-12 keyword "${key}"`);
        }
    }

    if (Object.prototype.hasOwnProperty.call(node, 'x-vsag-tier')) {
        if (![1, 2, 3].includes(node['x-vsag-tier'])) {
            errors.push(
                `${nodeLabel}: "x-vsag-tier" must be 1, 2, or 3 (got ${JSON.stringify(node['x-vsag-tier'])})`
            );
        }
    }

    if (node.type !== undefined) {
        const types = Array.isArray(node.type) ? node.type : [node.type];
        if (types.length === 0 || types.some(item => !VALID_JSON_TYPES.has(item))) {
            errors.push(`${nodeLabel}: invalid "type" declaration ${JSON.stringify(node.type)}`);
        }
    }

    if (node.$ref !== undefined) {
        if (typeof node.$ref !== 'string' || node.$ref.trim() === '') {
            errors.push(`${nodeLabel}: "$ref" must be a non-empty string`);
        } else if (!resolveRefTarget(node.$ref, currentBaseId, registry)) {
            errors.push(`${nodeLabel}: unresolved "$ref" target "${node.$ref}"`);
        }
    }

    if (node.enum !== undefined && (!Array.isArray(node.enum) || node.enum.length === 0)) {
        errors.push(`${nodeLabel}: "enum" must be a non-empty array`);
    }

    if (node.required !== undefined) {
        if (
            !Array.isArray(node.required) ||
            node.required.some(item => typeof item !== 'string' || item === '')
        ) {
            errors.push(`${nodeLabel}: "required" must be an array of non-empty strings`);
        }
    }

    for (const numericKey of [
        'minimum',
        'maximum',
        'exclusiveMinimum',
        'exclusiveMaximum',
        'multipleOf',
        'minLength',
        'maxLength',
        'minItems',
        'maxItems',
        'minProperties',
        'maxProperties'
    ]) {
        if (
            node[numericKey] !== undefined &&
            (typeof node[numericKey] !== 'number' || !Number.isFinite(node[numericKey]))
        ) {
            errors.push(`${nodeLabel}: "${numericKey}" must be a finite number`);
        }
    }

    if (isPropertyDefinition && !inCondition) {
        const description = resolveEffectiveAnnotation(
            node,
            'description',
            currentBaseId,
            registry
        );
        if (typeof description !== 'string' || description.trim() === '') {
            errors.push(`${nodeLabel}: property schema is missing a non-empty "description"`);
        }

        const tier = resolveEffectiveAnnotation(node, 'x-vsag-tier', currentBaseId, registry);
        if (![1, 2, 3].includes(tier)) {
            errors.push(`${nodeLabel}: property schema is missing a valid "x-vsag-tier" (1, 2, or 3)`);
        }

        if (Object.prototype.hasOwnProperty.call(node, 'default') && errors.length === 0) {
            const defaultErrors = validateAgainstSchema(node.default, node, registry, {
                baseId: currentBaseId,
                instancePath: `${nodeLabel}.default`
            });
            errors.push(...defaultErrors);
        }
    }

    if (isPlainObject(node.$defs)) {
        for (const [defName, defNode] of Object.entries(node.$defs)) {
            errors.push(
                ...inspectSchemaNode(
                    defNode,
                    currentBaseId,
                    registry,
                    `${nodeLabel}/$defs/${defName}`,
                    false,
                    inCondition
                )
            );
        }
    }

    if (isPlainObject(node.properties)) {
        for (const [propName, propNode] of Object.entries(node.properties)) {
            errors.push(
                ...inspectSchemaNode(
                    propNode,
                    currentBaseId,
                    registry,
                    `${nodeLabel}/properties/${propName}`,
                    true,
                    inCondition
                )
            );
        }
    }

    if (isPlainObject(node.patternProperties)) {
        for (const [pattern, propNode] of Object.entries(node.patternProperties)) {
            errors.push(
                ...inspectSchemaNode(
                    propNode,
                    currentBaseId,
                    registry,
                    `${nodeLabel}/patternProperties/${pattern}`,
                    false,
                    inCondition
                )
            );
        }
    }

    if (isPlainObject(node.additionalProperties)) {
        errors.push(
            ...inspectSchemaNode(
                node.additionalProperties,
                currentBaseId,
                registry,
                `${nodeLabel}/additionalProperties`,
                false,
                inCondition
            )
        );
    }

    if (node.items !== undefined) {
        errors.push(
            ...inspectSchemaNode(
                node.items,
                currentBaseId,
                registry,
                `${nodeLabel}/items`,
                false,
                inCondition
            )
        );
    }

    for (const arrayKey of ['allOf', 'anyOf', 'oneOf', 'prefixItems']) {
        if (node[arrayKey] !== undefined) {
            if (!Array.isArray(node[arrayKey]) || node[arrayKey].length === 0) {
                errors.push(`${nodeLabel}: "${arrayKey}" must be a non-empty array`);
            } else {
                node[arrayKey].forEach((sub, idx) => {
                    errors.push(
                        ...inspectSchemaNode(
                            sub,
                            currentBaseId,
                            registry,
                            `${nodeLabel}/${arrayKey}[${idx}]`,
                            false,
                            inCondition
                        )
                    );
                });
            }
        }
    }

    for (const singleKey of ['not', 'if', 'then', 'else', 'propertyNames']) {
        if (node[singleKey] !== undefined) {
            const childInCondition =
                inCondition ||
                singleKey === 'not' ||
                singleKey === 'if' ||
                singleKey === 'then' ||
                singleKey === 'else';
            errors.push(
                ...inspectSchemaNode(
                    node[singleKey],
                    currentBaseId,
                    registry,
                    `${nodeLabel}/${singleKey}`,
                    false,
                    childInCondition
                )
            );
        }
    }

    return errors;
}

export function validateSchemaFiles({
    repositoryRoot = DEFAULT_REPOSITORY_ROOT,
    schemasDir,
    requireSchemasDir = repositoryRoot === DEFAULT_REPOSITORY_ROOT || schemasDir !== undefined
} = {}) {
    const repoSchemasDir = schemasDir ?? path.join(repositoryRoot, 'docs/schemas');
    if (!existsSync(repoSchemasDir)) {
        return requireSchemasDir
            ? [`${toPosixPath(path.relative(repositoryRoot, repoSchemasDir)) || 'docs/schemas'}: directory does not exist`]
            : [];
    }

    const registry = loadSchemas({ repositoryRoot, schemasDir: repoSchemasDir });
    const errors = [...registry.errors];

    for (const requiredFile of REQUIRED_SCHEMA_FILES) {
        if (!registry.byFile.has(requiredFile)) {
            errors.push(`docs/schemas/${requiredFile}: missing required schema file`);
        }
    }

    for (const [fileName, entry] of registry.byFile.entries()) {
        const { relLabel, schema } = entry;
        if (schema.$schema !== DRAFT_2020_12_META_SCHEMA) {
            errors.push(
                `${relLabel}: "$schema" must equal "${DRAFT_2020_12_META_SCHEMA}" (got ${JSON.stringify(schema.$schema)})`
            );
        }
        const expectedId = `${SCHEMA_BASE_URI}${fileName}`;
        if (schema.$id !== expectedId) {
            errors.push(
                `${relLabel}: "$id" must equal "${expectedId}" (got ${JSON.stringify(schema.$id)})`
            );
        }
        if (typeof schema.title !== 'string' || schema.title.trim() === '') {
            errors.push(`${relLabel}: top-level schema must declare a non-empty "title"`);
        }
        if (typeof schema.description !== 'string' || schema.description.trim() === '') {
            errors.push(`${relLabel}: top-level schema must declare a non-empty "description"`);
        }

        errors.push(
            ...inspectSchemaNode(
                schema,
                schema.$id ?? expectedId,
                registry,
                `${relLabel}#`,
                false
            )
        );
    }

    return errors;
}

export function validateBuildConfig(
    config,
    { indexName, repositoryRoot = DEFAULT_REPOSITORY_ROOT, registry } = {}
) {
    const activeRegistry = registry ?? loadSchemas({ repositoryRoot });
    if (activeRegistry.errors.length > 0) {
        return [...activeRegistry.errors];
    }

    if (indexName !== undefined) {
        const normalized = String(indexName).toLowerCase();
        const indexEntry = activeRegistry.byFile.get(`${normalized}.schema.json`);
        if (!indexEntry || !indexEntry.schema?.$defs?.build) {
            return [`Unknown index schema "${indexName}"`];
        }
        return validateAgainstSchema(config, indexEntry.schema.$defs.build, activeRegistry, {
            baseId: indexEntry.schema.$id
        });
    }

    const buildEntry = activeRegistry.byFile.get('index-build.schema.json');
    if (!buildEntry) {
        return ['Missing index-build.schema.json'];
    }
    return validateAgainstSchema(config, buildEntry.schema, activeRegistry, {
        baseId: buildEntry.schema.$id
    });
}

export function validateSearchConfig(
    config,
    { indexName, repositoryRoot = DEFAULT_REPOSITORY_ROOT, registry } = {}
) {
    const activeRegistry = registry ?? loadSchemas({ repositoryRoot });
    if (activeRegistry.errors.length > 0) {
        return [...activeRegistry.errors];
    }

    if (indexName !== undefined) {
        const normalized = String(indexName).toLowerCase();
        const indexEntry = activeRegistry.byFile.get(`${normalized}.schema.json`);
        if (!indexEntry || !indexEntry.schema?.$defs?.search) {
            return [`Unknown index schema "${indexName}"`];
        }
        return validateAgainstSchema(config, indexEntry.schema.$defs.search, activeRegistry, {
            baseId: indexEntry.schema.$id
        });
    }

    const searchEntry = activeRegistry.byFile.get('index-search.schema.json');
    if (!searchEntry) {
        return ['Missing index-search.schema.json'];
    }
    return validateAgainstSchema(config, searchEntry.schema, activeRegistry, {
        baseId: searchEntry.schema.$id
    });
}

export function validateIndexParamFragment(
    fragment,
    { indexName, repositoryRoot = DEFAULT_REPOSITORY_ROOT, registry } = {}
) {
    const activeRegistry = registry ?? loadSchemas({ repositoryRoot });
    if (activeRegistry.errors.length > 0) {
        return [...activeRegistry.errors];
    }

    if (indexName !== undefined) {
        const normalized = String(indexName).toLowerCase();
        const indexEntry = activeRegistry.byFile.get(`${normalized}.schema.json`);
        if (!indexEntry || !indexEntry.schema?.$defs?.index_param) {
            return [`Unknown index schema "${indexName}"`];
        }
        return validateAgainstSchema(fragment, indexEntry.schema.$defs.index_param, activeRegistry, {
            baseId: indexEntry.schema.$id
        });
    }

    const buildEntry = activeRegistry.byFile.get('index-build.schema.json');
    if (!buildEntry?.schema?.$defs?.any_index_param) {
        return ['Missing index-build.schema.json#/$defs/any_index_param'];
    }
    return validateAgainstSchema(
        fragment,
        buildEntry.schema.$defs.any_index_param,
        activeRegistry,
        {
            baseId: buildEntry.schema.$id
        }
    );
}

export function classifyDocJsonBlock(value, { knownIndexParamKeys = new Set() } = {}) {
    if (!isPlainObject(value)) {
        return { kind: 'skip', reason: 'non-object JSON payload' };
    }

    const keys = Object.keys(value);
    if (keys.length === 0) {
        return { kind: 'search' };
    }

    if (keys.some(key => NON_CONFIG_PAYLOAD_KEYS.has(key))) {
        return { kind: 'skip', reason: 'non-config payload (AutoTune / diagnostics / statistics)' };
    }

    if (keys.some(key => BUILD_ENVELOPE_KEYS.has(key))) {
        return { kind: 'build' };
    }

    if (keys.includes('dim') || keys.includes('repr') || keys.includes('extra_info_size')) {
        return { kind: 'build' };
    }

    if (keys.some(key => SEARCH_ENVELOPE_KEYS.has(key))) {
        return { kind: 'search' };
    }

    if (keys.some(key => knownIndexParamKeys.has(key))) {
        return { kind: 'index_param' };
    }

    return { kind: 'skip', reason: 'unrecognized non-VSAG JSON block' };
}

export function extractJsonCodeBlocksFromMarkdown(content) {
    const lines = content.split(/\r?\n/);
    const blocks = [];
    let fenceTick = null;
    let captureJson = false;
    let startLine = 0;
    let buffer = [];

    for (let idx = 0; idx < lines.length; idx += 1) {
        const line = lines[idx];
        if (fenceTick === null) {
            const openMatch = line.match(/^\s*(`{3,}|~{3,})\s*([^\s`~]*)\s*$/);
            if (openMatch !== null) {
                fenceTick = openMatch[1];
                const infoString = openMatch[2].toLowerCase();
                captureJson = infoString === 'json';
                startLine = idx + 1;
                buffer = [];
            }
            continue;
        }

        const closePattern = new RegExp(`^\\s*${fenceTick[0]}{${fenceTick.length},}\\s*$`);
        if (closePattern.test(line)) {
            if (captureJson) {
                blocks.push({
                    lineNumber: startLine,
                    raw: buffer.join('\n')
                });
            }
            fenceTick = null;
            captureJson = false;
            buffer = [];
            continue;
        }

        if (captureJson) {
            buffer.push(line);
        }
    }

    return blocks;
}

function walkMarkdownFiles(dirPath) {
    if (!existsSync(dirPath)) {
        return [];
    }
    return readdirSync(dirPath, { withFileTypes: true }).flatMap(entry => {
        const fullPath = path.join(dirPath, entry.name);
        if (entry.isDirectory()) {
            return walkMarkdownFiles(fullPath);
        }
        return entry.name.endsWith('.md') ? [fullPath] : [];
    });
}

function hasVsagDocMetadata(content) {
    const normalized = content.startsWith('\uFEFF') ? content.slice(1) : content;
    return /^\s*<!--\s*vsag-doc\b/.test(normalized);
}

function inferPageIndexContext(relativePagePath) {
    const match = relativePagePath.match(/^indexes\/([a-z0-9_]+)\.md$/);
    if (!match) {
        return undefined;
    }
    return INDEX_SCHEMA_NAMES.includes(match[1]) ? match[1] : undefined;
}

export function validateDocJsonBlocks({
    repositoryRoot = DEFAULT_REPOSITORY_ROOT,
    schemasDir
} = {}) {
    const registry = loadSchemas({ repositoryRoot, schemasDir });
    if (registry.errors.length > 0) {
        return [...registry.errors];
    }

    const errors = [];

    for (const docsRelRoot of DOCS_LANGUAGE_ROOTS) {
        const docsAbsRoot = path.join(repositoryRoot, docsRelRoot);
        if (!existsSync(docsAbsRoot)) {
            continue;
        }

        for (const mdFile of walkMarkdownFiles(docsAbsRoot).sort()) {
            const relPage = toPosixPath(path.relative(docsAbsRoot, mdFile));
            const topDir = relPage.split('/')[0];
            const content = readFileSync(mdFile, 'utf8');

            const shouldScan =
                UNCONDITIONAL_SCAN_DIRS.has(topDir) ||
                (MIGRATED_SCAN_DIRS.has(topDir) && hasVsagDocMetadata(content));

            if (!shouldScan) {
                continue;
            }

            const relFileLabel = toPosixPath(path.relative(repositoryRoot, mdFile));
            const pageIndexName = inferPageIndexContext(relPage);
            const blocks = extractJsonCodeBlocksFromMarkdown(content);

            for (const block of blocks) {
                let parsed;
                try {
                    parsed = JSON.parse(block.raw);
                } catch (parseError) {
                    errors.push(
                        `${relFileLabel}:${block.lineNumber}: invalid JSON in fenced \`\`\`json block (${parseError.message})`
                    );
                    continue;
                }

                const classification = classifyDocJsonBlock(parsed, {
                    knownIndexParamKeys: registry.knownIndexParamKeys
                });

                if (classification.kind === 'skip') {
                    continue;
                }

                let blockErrors = [];
                if (classification.kind === 'build') {
                    blockErrors = validateBuildConfig(parsed, {
                        indexName: pageIndexName,
                        repositoryRoot,
                        registry
                    });
                } else if (classification.kind === 'search') {
                    blockErrors = validateSearchConfig(parsed, {
                        indexName: pageIndexName,
                        repositoryRoot,
                        registry
                    });
                } else if (classification.kind === 'index_param') {
                    blockErrors = validateIndexParamFragment(parsed, {
                        indexName: pageIndexName,
                        repositoryRoot,
                        registry
                    });
                }

                for (const err of blockErrors) {
                    errors.push(
                        `${relFileLabel}:${block.lineNumber} [${classification.kind}]: ${err}`
                    );
                }
            }
        }
    }

    const skillsAbsRoot = path.join(repositoryRoot, 'skills');
    if (existsSync(skillsAbsRoot)) {
        for (const mdFile of walkMarkdownFiles(skillsAbsRoot).sort()) {
            const relFileLabel = toPosixPath(path.relative(repositoryRoot, mdFile));
            const blocks = extractJsonCodeBlocksFromMarkdown(readFileSync(mdFile, 'utf8'));

            for (const block of blocks) {
                let parsed;
                try {
                    parsed = JSON.parse(block.raw);
                } catch (parseError) {
                    errors.push(
                        `${relFileLabel}:${block.lineNumber}: invalid JSON in fenced \`\`\`json block (${parseError.message})`
                    );
                    continue;
                }

                const classification = classifyDocJsonBlock(parsed, {
                    knownIndexParamKeys: registry.knownIndexParamKeys
                });
                if (classification.kind === 'skip') {
                    continue;
                }

                let blockErrors = [];
                if (classification.kind === 'build') {
                    blockErrors = validateBuildConfig(parsed, { repositoryRoot, registry });
                } else if (classification.kind === 'search') {
                    blockErrors = validateSearchConfig(parsed, { repositoryRoot, registry });
                } else if (classification.kind === 'index_param') {
                    blockErrors = validateIndexParamFragment(parsed, { repositoryRoot, registry });
                }

                for (const err of blockErrors) {
                    errors.push(
                        `${relFileLabel}:${block.lineNumber} [${classification.kind}]: ${err}`
                    );
                }
            }
        }
    }

    return errors;
}

export function validateDocSchemas(options = {}) {
    return [...validateSchemaFiles(options), ...validateDocJsonBlocks(options)];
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
    const errors = validateDocSchemas({
        requireSchemasDir: true,
        ...options
    });
    if (errors.length > 0) {
        console.error(`Schema and documentation JSON validation failed with ${errors.length} error(s):`);
        for (const error of errors) {
            console.error(`- ${error}`);
        }
        process.exitCode = 1;
        return false;
    }
    console.log('All docs/schemas/*.schema.json files and documentation JSON blocks are valid.');
    return true;
}

if (isDirectCliInvocation()) {
    main();
}
