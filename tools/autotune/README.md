# VSAG AutoTune Tool

The canonical documentation for `autotune` lives in the website source tree.
The typed C++ API is experimental, build-tree-only, and is not installed with VSAG.

- Local English docs:
  [docs/docs/en/src/tuning/autotune_and_eval.md](../../docs/docs/en/src/tuning/autotune_and_eval.md#autotune)
- Local Chinese docs:
  [docs/docs/zh/src/tuning/autotune_and_eval.md](../../docs/docs/zh/src/tuning/autotune_and_eval.md#autotune)
- V1 CLI JSON input/output contract:
  [AutoTune V1 API](../../docs/docs/en/src/resources/autotune_api_v1.md)
- English website: <https://vsag.io/docs/en/tuning/autotune_and_eval.html#autotune>
- Chinese website: <https://vsag.io/docs/zh/tuning/autotune_and_eval.html#autotune>
- Example request:
  [examples/sift_hgraph_autotune_request.json](examples/sift_hgraph_autotune_request.json)
- Build-and-search tuning example:
  [examples/cpp/326_feature_create_index_with_constraints.cpp][factory-example]
- Existing-index search tuning example:
  [examples/cpp/327_feature_autotune_existing_index.cpp][existing-index-example]
- Existing-Pyramid path tuning example:
  [examples/cpp/328_feature_autotune_existing_pyramid.cpp][pyramid-example]

[factory-example]: ../../examples/cpp/326_feature_create_index_with_constraints.cpp
[existing-index-example]: ../../examples/cpp/327_feature_autotune_existing_index.cpp
[pyramid-example]: ../../examples/cpp/328_feature_autotune_existing_pyramid.cpp
