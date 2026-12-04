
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


set (SEARCHER_SRC
    basic_searcher.cpp
    basic_searcher.h
    hgraph_rabitq_searcher.cpp
    hgraph_rabitq_searcher.h
    hybrid_mci_searcher.cpp
    hybrid_mci_searcher.h
    mci_searcher.cpp
    mci_searcher.h
    parallel_searcher.cpp
    parallel_searcher.h
    sindi_parallel_search.cpp
    sindi_parallel_search.h
    search_execution_demand.cpp
    search_execution_demand.h
    sindi_cpu_timer.h
)

add_library (searcher OBJECT ${SEARCHER_SRC})
target_link_libraries (searcher PRIVATE coverage_config vsag_src_common)
