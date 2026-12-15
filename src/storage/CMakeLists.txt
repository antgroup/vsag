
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


set (STORAGE_SRC
  chunked_manifest.cpp
  chunked_stream_writer.cpp
  footer.cpp
  serialization.cpp
  stream_reader.cpp
  stream_writer.cpp
  tlv_section.cpp
)

add_library (storage OBJECT ${STORAGE_SRC})
target_link_libraries (storage PRIVATE coverage_config vsag_src_common)
# serialization.cpp includes the generated version.h, so the header must exist before it compiles.
add_dependencies (storage version)

if (ENABLE_TESTS)
    file (GLOB_RECURSE STORAGE_TESTS "*_test.cpp")
    add_library (storage_test STATIC ${STORAGE_TESTS})
    target_link_libraries (storage_test PRIVATE Catch2::Catch2 vsag_static unittest_deps)
    add_dependencies (storage_test Catch2)
endif ()
