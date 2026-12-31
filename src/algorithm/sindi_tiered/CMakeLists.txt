# Copyright 2024-present the vsag project
# SPDX-License-Identifier: Apache-2.0

add_library(sindi_tiered OBJECT sindi_tiered.cpp)
target_link_libraries(sindi_tiered PRIVATE coverage_config vsag_src_common)
