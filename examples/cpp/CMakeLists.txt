
# Copyright 2024-present the vsag project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


add_executable (103_index_hgraph 103_index_hgraph.cpp)
target_link_libraries (103_index_hgraph vsag)

add_executable (105_index_brute_force 105_index_brute_force.cpp)
target_link_libraries (105_index_brute_force vsag)

add_executable (106_index_ivf 106_index_ivf.cpp)
target_link_libraries (106_index_ivf vsag)

add_executable (107_index_pyramid 107_index_pyramid.cpp)
target_link_libraries (107_index_pyramid vsag)

add_executable(115_index_pyramid_fused_split 115_index_pyramid_fused_split.cpp)
target_link_libraries(115_index_pyramid_fused_split PRIVATE vsag nlohmann_json::nlohmann_json)

add_executable (108_index_gno_imi 108_index_gno_imi.cpp)
target_link_libraries (108_index_gno_imi vsag)

add_executable (109_index_sindi 109_index_sindi.cpp)
target_link_libraries (109_index_sindi vsag)

add_executable (110_index_warp 110_index_warp.cpp)
target_link_libraries (110_index_warp vsag)

add_executable (111_index_lazy_hgraph 111_index_lazy_hgraph.cpp)
target_link_libraries (111_index_lazy_hgraph vsag)

add_executable (112_index_pyramid_multi_hierarchy 112_index_pyramid_multi_hierarchy.cpp)
target_link_libraries (112_index_pyramid_multi_hierarchy vsag)

add_executable (113_index_ivf_graph_bucket 113_index_ivf_graph_bucket.cpp)
target_link_libraries (113_index_ivf_graph_bucket vsag)

add_executable (201_custom_allocator 201_custom_allocator.cpp)
target_link_libraries (201_custom_allocator vsag)

add_executable (202_custom_logger 202_custom_logger.cpp)
target_link_libraries (202_custom_logger vsag)

add_executable (203_custom_thread_pool 203_custom_thread_pool.cpp)
target_link_libraries (203_custom_thread_pool vsag)

add_executable (301_feature_filter 301_feature_filter.cpp)
target_link_libraries (301_feature_filter vsag)

add_executable(302_feature_range_search 302_feature_range_search.cpp)
target_link_libraries(302_feature_range_search vsag)

add_executable (303_feature_remove 303_feature_remove.cpp)
target_link_libraries (303_feature_remove vsag)

add_executable(304_feature_enhance_graph 304_feature_enhance_graph.cpp)
target_link_libraries(304_feature_enhance_graph vsag)

# add_executable(305_feature_update 305_feature_update.cpp)
# target_link_libraries(305_feature_update vsag)

add_executable(306_feature_calculate_distance_by_id 306_feature_calculate_distance_by_id.cpp)
target_link_libraries(306_feature_calculate_distance_by_id vsag)

add_executable(307_feature_check_features 307_feature_check_features.cpp)
target_link_libraries(307_feature_check_features vsag)

add_executable(308_feature_estimate_memory 308_feature_estimate_memory.cpp)
target_link_libraries(308_feature_estimate_memory vsag)

add_executable(309_feature_clone 309_feature_clone.cpp)
target_link_libraries(309_feature_clone vsag)

add_executable(310_feature_export_model 310_feature_export_model.cpp)
target_link_libraries(310_feature_export_model vsag)

add_executable(311_feature_train 311_feature_train.cpp)
target_link_libraries(311_feature_train vsag)

add_executable(312_feature_odescent 312_feature_odescent.cpp)
target_link_libraries(312_feature_odescent vsag)

 add_executable(313_feature_search_allocator 313_feature_search_allocator.cpp)
 target_link_libraries(313_feature_search_allocator vsag)

add_executable(314_feature_hgraph_search_allocator 314_feature_hgraph_search_allocator.cpp)
target_link_libraries(314_feature_hgraph_search_allocator vsag)

add_executable(315_feature_hgraph_merge 315_feature_hgraph_merge.cpp)
target_link_libraries(315_feature_hgraph_merge vsag)

add_executable (316_index_int8_hgraph 316_index_int8_hgraph.cpp)
target_link_libraries (316_index_int8_hgraph vsag)

add_executable(317_feature_get_detail_data 317_feature_get_detail_data.cpp)
target_link_libraries(317_feature_get_detail_data vsag)

add_executable(318_feature_tune 318_feature_tune.cpp)
target_link_libraries(318_feature_tune vsag)

add_executable(319_feature_get_memory_usage 319_feature_get_memory_usage.cpp)
target_link_libraries(319_feature_get_memory_usage vsag)

add_executable(320_feature_extra_info 320_feature_extra_info.cpp)
target_link_libraries(320_feature_extra_info vsag)

add_executable (401_persistent_kv 401_persistent_kv.cpp)
target_link_libraries (401_persistent_kv vsag)

add_executable (402_persistent_streaming 402_persistent_streaming.cpp)
target_link_libraries (402_persistent_streaming vsag)

add_executable (403_persistent_streaming_load 403_persistent_streaming_load.cpp)
target_link_libraries (403_persistent_streaming_load vsag)

add_executable (404_persistent_streaming_load_hybrid 404_persistent_streaming_load_hybrid.cpp)
target_link_libraries (404_persistent_streaming_load_hybrid vsag)

add_executable (405_persistent_streaming_transfer 405_persistent_streaming_transfer.cpp)
target_link_libraries (405_persistent_streaming_transfer vsag)

add_executable (501_quantization_transform 501_quantization_transform.cpp)
target_link_libraries (501_quantization_transform vsag)

add_executable (502_quantization_saq 502_quantization_saq.cpp)
target_link_libraries (502_quantization_saq vsag)

add_executable (321_index_fp16_hgraph 321_index_fp16_hgraph.cpp)
target_link_libraries (321_index_fp16_hgraph vsag)

add_executable (322_feature_hgraph_brute_force_threshold 322_feature_hgraph_brute_force_threshold.cpp)
target_link_libraries (322_feature_hgraph_brute_force_threshold vsag)

add_executable(323_index_hgraph_rabitq_split 323_index_hgraph_rabitq_split.cpp)
target_link_libraries(323_index_hgraph_rabitq_split vsag)

add_executable(324_feature_lazy_hgraph_extra_info 324_feature_lazy_hgraph_extra_info.cpp)
target_link_libraries(324_feature_lazy_hgraph_extra_info vsag)

add_executable(325_feature_uring_io 325_feature_uring_io.cpp)
target_link_libraries(325_feature_uring_io vsag)
add_executable(324_feature_hgraph_mci_companion 324_feature_hgraph_mci_companion.cpp)
target_link_libraries(324_feature_hgraph_mci_companion vsag)

add_executable(406_feature_read_cache 406_feature_read_cache.cpp)
target_link_libraries(406_feature_read_cache vsag)

add_executable(407_feature_ivf_read_cache 407_feature_ivf_read_cache.cpp)
target_link_libraries(407_feature_ivf_read_cache vsag)

add_executable(408_feature_reader_prefetch 408_feature_reader_prefetch.cpp)
target_link_libraries(408_feature_reader_prefetch vsag)

if (TARGET vsag::autotune)
    add_executable (326_feature_create_index_with_constraints
        326_feature_create_index_with_constraints.cpp)
    target_link_libraries (326_feature_create_index_with_constraints vsag::autotune)

    add_executable (327_feature_autotune_existing_index
        327_feature_autotune_existing_index.cpp)
    target_link_libraries (327_feature_autotune_existing_index vsag::autotune)

    add_executable (328_feature_autotune_existing_pyramid
        328_feature_autotune_existing_pyramid.cpp)
    target_link_libraries (328_feature_autotune_existing_pyramid vsag::autotune)
endif ()

add_executable(329_feature_ivf_precise_bucket 329_feature_ivf_precise_bucket.cpp)
target_link_libraries(329_feature_ivf_precise_bucket vsag)

add_executable(330_feature_search_statistics 330_feature_search_statistics.cpp)
target_link_libraries(330_feature_search_statistics vsag)

add_executable(114_index_simq 114_index_simq.cpp)
target_link_libraries(114_index_simq vsag)

add_executable(330_feature_timeout_search 330_feature_timeout_search.cpp)
target_link_libraries(330_feature_timeout_search vsag)

add_executable(332_feature_search_session 332_feature_search_session.cpp)
target_link_libraries(332_feature_search_session vsag)

add_executable(333_feature_hgraph_mci_clique_retirement 333_feature_hgraph_mci_clique_retirement.cpp)
target_link_libraries(333_feature_hgraph_mci_clique_retirement vsag)

add_executable(327_feature_search_reasoning 327_feature_search_reasoning.cpp)
target_link_libraries(327_feature_search_reasoning vsag)

add_executable(200_user_defined_io 200_user_defined_io.cpp)
target_link_libraries(200_user_defined_io vsag)

add_executable(601_utils_rpt_partition 601_utils_rpt_partition.cpp)
target_link_libraries(601_utils_rpt_partition vsag)

add_executable(emeans_cuda_benchmark emeans_cuda_benchmark.cpp)
target_include_directories(emeans_cuda_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(emeans_cuda_benchmark PRIVATE vsag_static)
if(TARGET vsag_openmp)
    target_link_libraries(emeans_cuda_benchmark PRIVATE vsag_openmp)
else()
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(emeans_cuda_benchmark PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

# Independent expected inventory: consumers must not infer coverage from whichever
# binaries survived artifact transfer. Includes only configured numbered examples.
get_property(VSAG_CI_EXAMPLE_TARGETS DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
list(FILTER VSAG_CI_EXAMPLE_TARGETS INCLUDE REGEX "^[0-9][0-9][0-9]_")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ci-example-targets.txt"
     CONTENT "$<JOIN:${VSAG_CI_EXAMPLE_TARGETS},\n>\n")
