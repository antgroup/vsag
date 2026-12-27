set(HGRAPH_SRCS
    d2_graph.cpp
    hgraph.cpp
    hgraph_build.cpp
    hgraph_pipnn_add.cpp
    hgraph_fgim.cpp
    hgraph_fast_build.cpp
    hgraph_modify.cpp
    hgraph_mci.cpp
    hgraph_parameter.cpp
    hgraph_param_mapping.cpp
    hgraph_search.cpp
    hgraph_continue_session.cpp
    hgraph_serialize.cpp
    hgraph_enhance.cpp
    hgraph_parallel_deserialize.cpp
)

add_library(hgraph OBJECT ${HGRAPH_SRCS})
target_link_libraries(hgraph PRIVATE coverage_config vsag_src_common)

if (ENABLE_TESTS)
    target_compile_definitions(hgraph PRIVATE VSAG_HGRAPH_TEST_TOPK)
endif()
