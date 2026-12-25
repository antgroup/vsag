// Copyright 2024-present the vsag project
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

// Run from a consumer project with `node /path/to/tests/node/test_package.js`.
// VSAG_NODE_PACKAGE can name an absolute package directory for source builds.
// Set VSAG_NODE_INTEROP to the compiled persistence.cpp executable to test both directions.
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const fs = require("node:fs");
const {createRequire} = require("node:module");
const os = require("node:os");
const path = require("node:path");
const consumer = createRequire(path.resolve("package.json"));
const {Index} = consumer(process.env.VSAG_NODE_PACKAGE || "vsag");

const config = JSON.stringify({
    dtype: "float32", metric_type: "l2", dim: 4,
    index_param: {base_quantization_type: "fp32", max_degree: 16, ef_construction: 50},
});
const search = JSON.stringify({hgraph: {ef_search: 50}});
const large = 2n ** 53n + 1n;
// Nonzero offsets ensure the addon consumes the view, not the entire ArrayBuffer.
const vectors = new Float32Array([99, 1, 2, 3, 4, 4, 3, 2, 1, 99]).subarray(1, 9);
const ids = new BigInt64Array([99n, large, 10n, 99n]).subarray(1, 3);
const query = vectors.subarray(0, 4);

function builtIndex() {
    const index = new Index("hgraph", config);
    assert.deepEqual(index.build(vectors, ids, 2, 4), new BigInt64Array());
    return index;
}

function checkSearch(index, expectedIds) {
    assert.equal(index.getNumElements(), 2);
    const result = index.knnSearch(query, 2, search);
    assert.deepEqual(result.ids, new BigInt64Array(expectedIds));
    assert.deepEqual(result.distances, new Float32Array([0, 20]));
}

function checkReentrantClose(method, field) {
    const index = builtIndex();
    let result;
    Object.defineProperty(Object.prototype, field, {
        configurable: true,
        set(value) {
            index.close();
            Object.defineProperty(this, field, {value, enumerable: true});
        },
    });
    try {
        result = index[method](query, 1, search);
    } finally {
        delete Object.prototype[field];
    }
    assert.deepEqual(result.ids, new BigInt64Array([large]));
    assert.deepEqual(result.distances, new Float32Array([0]));
    assert.throws(() => index.getNumElements(), {code: "WRONG_STATUS"});
}

function checkRepresentationAndLoadDimensions(dir) {
    // Dense-only operations must inspect the created backend, not only the requested dtype.
    for (const name of ["sindi", "sindi_v2"]) {
        const sparseOnly = new Index(name, JSON.stringify({
            dtype: "float32", metric_type: "ip", dim: 16,
            index_param: {use_reorder: false},
        }));
        for (const method of ["build", "add"]) {
            assert.throws(() => sparseOnly[method](new Float32Array(16), new BigInt64Array([1n]), 1, 16),
                {code: "INVALID_ARGUMENT"});
        }
        for (const method of ["calcDistancesById", "calDistanceById"]) {
            for (const ids of [new BigInt64Array(), new BigInt64Array([999n])]) {
                assert.throws(() => sparseOnly[method](new Float32Array(16), ids),
                    {code: "INVALID_ARGUMENT"});
            }
        }
        sparseOnly.close();
    }

    const configs = {
        hgraph: dim => JSON.stringify({
            dtype: "float32", metric_type: "l2", dim,
            index_param: {base_quantization_type: "fp32", max_degree: 16, ef_construction: 50},
        }),
        brute_force: dim => JSON.stringify({
            dtype: "float32", metric_type: "l2", dim,
            index_param: {base_quantization_type: "fp32"},
        }),
    };
    for (const [name, makeConfig] of Object.entries(configs)) {
        const source = new Index(name, makeConfig(5));
        source.build(new Float32Array([1, 2, 3, 4, 5]), new BigInt64Array([1n]), 1, 5);
        const snapshot = path.join(dir, `${name}-dim5.bin`);
        source.save(snapshot);
        source.close();

        const mismatched = new Index(name, makeConfig(4));
        assert.throws(() => mismatched.load(snapshot), {code: "INVALID_BINARY"});
        // The rejected snapshot must not poison the target's configured dimension or data.
        mismatched.build(new Float32Array([0, 0, 0, 0]), new BigInt64Array([7n]), 1, 4);
        assert.deepEqual(mismatched.knnSearch(new Float32Array(4), 1,
            name === "hgraph" ? search : "{}").ids, new BigInt64Array([7n]));
        mismatched.close();

        const restored = new Index(name, makeConfig(5));
        restored.load(snapshot);
        assert.deepEqual(restored.knnSearch(new Float32Array([1, 2, 3, 4, 5]), 1,
            name === "hgraph" ? search : "{}").ids, new BigInt64Array([1n]));
        assert.throws(() => restored.calcDistancesById(new Float32Array(4), new BigInt64Array([1n])),
            {code: "INVALID_ARGUMENT"});
        restored.close();
    }
}

function checkErrors(dir) {
    checkRepresentationAndLoadDimensions(dir);
    checkReentrantClose("knnSearch", "ids");
    checkReentrantClose("rangeSearch", "distances");
    assert.throws(() => new Index("hgraph", "{"), {code: "INVALID_ARGUMENT"});
    const empty = new Index("hgraph", config);
    assert.throws(() => empty.load(path.join(dir, "missing")), {code: "READ_ERROR"});
    for (const method of ["build", "add"]) {
        for (const args of [
            [vectors.subarray(1), ids, 2, 4], [vectors, ids.subarray(1), 2, 4],
            [new Float64Array(8), ids, 2, 4], [vectors, new Int32Array(2), 2, 4],
            [vectors, ids, 2, 0], [vectors, ids, 2.5, 4], [vectors, ids, -2, 4],
            [vectors, ids, Number.MAX_SAFE_INTEGER, 4], [query, ids, 2, 2],
        ]) {
            assert.throws(() => empty[method](...args), {code: "INVALID_ARGUMENT"});
        }
    }
    empty.close();
    const index = builtIndex();
    const detached = new Float32Array(4);
    structuredClone(detached.buffer, {transfer: [detached.buffer]});
    for (const bad of [detached, new Float32Array(new SharedArrayBuffer(16))]) {
        assert.throws(() => index.knnSearch(bad, 1, search), {code: "INVALID_ARGUMENT"});
    }
    for (const threshold of [-1, Infinity, NaN, 1e100]) {
        assert.throws(() => index.rangeSearch(query, threshold, search), {code: "INVALID_ARGUMENT"});
    }
    for (const k of [0, -1, 1.5, NaN, Infinity]) {
        assert.throws(() => index.knnSearch(query, k, search), Error);
    }
    for (const id of [Number(large), 1.5, 2n ** 63n, -(2n ** 63n) - 1n]) {
        assert.throws(() => index.checkIdExist(id), Error);
    }
    assert.throws(() => index.remove(new Int32Array(2)), Error);
    for (const method of ["knnSearch", "rangeSearch"]) {
        assert.throws(() => index[method](query, 1, "{"), Error);
        assert.throws(() => index[method](new Float64Array(4), 1, search), Error);
        assert.throws(() => index[method](query.subarray(1), 1, search), Error);
    }
    checkSearch(index, ids);
    index.close();
    index.close();
    assert.throws(() => index.knnSearch(query, 1, search), {code: "WRONG_STATUS"});
}

function checkPackage(dir) {
    const duplicate = new Index("hgraph", config);
    assert.deepEqual(duplicate.build(vectors, new BigInt64Array([large, large]), 2, 4),
        new BigInt64Array([large]));
    duplicate.close();

    const index = builtIndex();
    checkSearch(index, ids);
    assert.equal(index.checkIdExist(large), true);
    assert.equal(index.checkIdExist(large - 1n), false);
    assert.equal(index.checkIdExist(10), true);
    assert.deepEqual(index.getMinMaxId(), {minId: 10n, maxId: large});
    for (const name of ["calcDistancesById", "calDistanceById"]) {
        assert.deepEqual(index[name](query, ids), new Float32Array([0, 20]));
    }
    const hit = index.rangeSearch(query, 1, search);
    assert.deepEqual(hit.ids, new BigInt64Array([large]));
    assert.deepEqual(hit.distances, new Float32Array([0]));
    const miss = index.rangeSearch(new Float32Array(4), 1, search);
    assert.deepEqual(miss.ids, new BigInt64Array());
    assert.deepEqual(miss.distances, new Float32Array());

    const fromNode = path.join(dir, "node.bin");
    assert.throws(() => index.save(path.dirname(fromNode)), {code: "WRITE_ERROR"});
    index.save(fromNode);
    index.close();
    const restored = new Index("hgraph", config);
    restored.load(fromNode);
    checkSearch(restored, ids);
    assert.deepEqual(restored.add(query, new BigInt64Array([large]), 1, 4), new BigInt64Array([large]));
    const added = new BigInt64Array([42n]);
    assert.deepEqual(restored.add(new Float32Array(4), added, 1, 4), new BigInt64Array());
    assert.equal(restored.checkIdExist(42n), true);
    assert.equal(restored.remove(added), 1);
    assert.equal(restored.checkIdExist(42n), false);
    restored.close();

    if (process.env.VSAG_NODE_INTEROP) {
        const fromCpp = path.join(dir, "cpp.bin");
        execFileSync(process.env.VSAG_NODE_INTEROP, [fromNode, fromCpp], {stdio: "inherit"});
        const imported = new Index("hgraph", config);
        imported.load(fromCpp);
        checkSearch(imported, [10n, large]); // C++ built a new index with reversed labels.
        imported.close();
        console.log("Node -> C++ and C++ -> Node persistence passed");
    }
}

if (process.argv[2] === "--errors") {
    checkErrors(process.argv[3]);
} else {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vsag-node-"));
    try {
        execFileSync(process.execPath, [__filename, "--errors", dir], {stdio: "inherit"});
        checkPackage(dir);
        console.log("Public package regression passed");
    } finally {
        fs.rmSync(dir, {recursive: true, force: true});
    }
}
