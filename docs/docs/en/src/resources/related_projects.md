<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# Related Projects

This page lists databases, upstream libraries, benchmark tools, and language bindings connected to VSAG.

## Projects Using VSAG

- **[OceanBase](https://github.com/oceanbase/oceanbase)** — open-source distributed relational database from Ant Group that uses VSAG for vector indexing and search.
- **Other integrations** — if your database or service integrates VSAG, open a pull request or [GitHub issue](https://github.com/antgroup/vsag/issues) to add it here.

## Upstream Inspirations

- **[Faiss](https://github.com/facebookresearch/faiss)** — vector similarity search library from Meta Research that informed VSAG's IVF and quantization designs.
- **[SPANN / SPTAG](https://github.com/microsoft/SPTAG)** — large-scale approximate nearest-neighbor search library from Microsoft that informed VSAG's partitioned search design.

## Ecosystem Tooling

- **[ann-benchmarks](https://github.com/erikbern/ann-benchmarks)** — standard ANN benchmark suite; VSAG's [evaluation tool](../tuning/autotune_and_eval.md#evaluation-tool) reads its HDF5 dataset format directly.
- **[cffi](https://cffi.readthedocs.io/)** — C Foreign Function Interface library used by the `pyvsag` Python package.
- **[node-addon-api](https://github.com/nodejs/node-addon-api)** and **[cmake-js](https://github.com/cmake-js/cmake-js)** — C++17 Node-API wrapper and CMake build tool used by the Node.js / TypeScript binding under `node_bindings/` and `typescript/`.

## Language Bindings

- **C++17** — primary native API under `include/vsag/`.
- **Python** — [`pyvsag`](../guide/pyvsag.md), maintained under `python/`.
- **C** — stable C ABI in [`include/vsag/vsag_c_api.h`](../guide/c_api.md).
- **Node.js / TypeScript** — npm package [`vsag`](../api/typescript.md), maintained under `node_bindings/` and `typescript/`.
