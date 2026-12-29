# VSAG AutoTune 工具

`autotune` 的规范文档位于网站源码目录。
typed C++ API 是实验性接口，只在构建目录中提供，不会随 VSAG 安装。

- 本地英文文档：
  [docs/docs/en/src/tuning/autotune_and_eval.md](../../docs/docs/en/src/tuning/autotune_and_eval.md#autotune)
- 本地中文文档：
  [docs/docs/zh/src/tuning/autotune_and_eval.md](../../docs/docs/zh/src/tuning/autotune_and_eval.md#autotune)
- V1 CLI JSON 输入输出契约：
  [AutoTune V1 API](../../docs/docs/zh/src/resources/autotune_api_v1.md)
- 英文网站：<https://vsag.io/docs/en/tuning/autotune_and_eval.html#autotune>
- 中文网站：<https://vsag.io/docs/zh/tuning/autotune_and_eval.html#autotune>
- 示例请求：
  [examples/sift_hgraph_autotune_request.json](examples/sift_hgraph_autotune_request.json)
- 构建和查询联合调优示例：
  [examples/cpp/326_feature_create_index_with_constraints.cpp][factory-example]
- 已有索引 search 调优示例：
  [examples/cpp/327_feature_autotune_existing_index.cpp][existing-index-example]
- 已有 Pyramid path 调优示例：
  [examples/cpp/328_feature_autotune_existing_pyramid.cpp][pyramid-example]

[factory-example]: ../../examples/cpp/326_feature_create_index_with_constraints.cpp
[existing-index-example]: ../../examples/cpp/327_feature_autotune_existing_index.cpp
[pyramid-example]: ../../examples/cpp/328_feature_autotune_existing_pyramid.cpp
