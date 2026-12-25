# Use Ginger's graph partitioner with VSAG

This optional Linux library lets VSAG call [Ginger's recursive graph partitioner](https://github.com/google/ginger/tree/a340425ac62c85ddcef6d0e0cf329e8a69c7a4ea/ginger/reordering) to assign nearby internal IDs to connected vertices. Shorter ID gaps can reduce the size of compressed graph rows. The adapter reads the current VSAG graph and computes the permutation in memory.

VSAG uses its built-in partitioner when `VSAG_GINGER_RGP_LIBRARY` is unset. Both implementations require `rabitq_fused_graph_reorder` to be enabled on the index.

## Build on Linux

Use Git, CMake 3.24 or newer, and a C++20 compiler such as GCC 13 or newer. Use the same toolchain for both builds so that the application and the adapter can load the same C++ runtime. Ginger downloads its dependencies on the first build.

Run the following commands from the VSAG repository root. If you already have a Ginger checkout, skip the Git commands and point `GINGER_SOURCE_DIR` at that checkout.

```sh
git clone https://github.com/google/ginger.git ../ginger
git -C ../ginger checkout --detach a340425ac62c85ddcef6d0e0cf329e8a69c7a4ea

cmake -S tools/ginger_reorder -B build/ginger-rgp \
  -DCMAKE_BUILD_TYPE=Release \
  -DGINGER_SOURCE_DIR="$PWD/../ginger"
cmake --build build/ginger-rgp --target rgp -j 4

cmake -S . -B build/vsag-rgp \
  -DCMAKE_BUILD_TYPE=Release \
  -DVSAG_GINGER_RGP_LIBRARY="$PWD/build/ginger-rgp/librgp.so"
cmake --build build/vsag-rgp --target vsag -j 4
ldd build/vsag-rgp/src/libvsag.so | grep librgp
```

The last command should resolve `librgp.so` to a file. If you move or install VSAG, ship `librgp.so` with it and add its directory to the runtime library search path. To use the local build in the current shell, run

```sh
export LD_LIBRARY_PATH="$PWD/build/ginger-rgp${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The adapter builds Ginger and its static dependencies with position-independent code. A C interface and hidden symbols keep the bundled Abseil, protobuf and oneTBB implementations private to `librgp.so`.

## Enable reordering

For an HGraph index already configured for fused split storage, Ginger PCA and an in-memory external supplement, set the following fields in its index parameters.

```json
{
  "rabitq_fused_graph_storage": "ginger_csr",
  "rabitq_fused_pca_type": "ginger",
  "rabitq_fused_graph_reorder": true
}
```

Reordering uses temporary memory for a decoded CSR graph and Ginger's symmetric copy. Allow extra memory when building or loading an index. Ginger uses signed 32-bit vertex IDs. The adapter drops self-links and repeated neighbors from the partitioner's input and checks that the returned IDs form a permutation.

Parallel partitioning can produce different ID assignments across runs. For repeatable comparisons, set `PARLAY_NUM_THREADS=1` before launching the process and keep the graph, toolchain and Ginger revision fixed.
