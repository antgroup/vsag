set(LAZY_HGRAPH_SRCS
    lazy_hgraph.cpp
    lazy_hgraph_parameter.cpp
)

add_library(lazy_hgraph OBJECT ${LAZY_HGRAPH_SRCS})
target_link_libraries(lazy_hgraph PRIVATE coverage_config vsag_src_common)

target_sources(lazy_hgraph PRIVATE
    ../lazy_index/lazy_index.cpp
    ../lazy_index/generic.cpp
    ../lazy_index/lazy_transition_controller.cpp
)
