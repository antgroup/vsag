// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <string>

#include "common.h"
#include "typing.h"
#include "vsag/errors.h"
#include "vsag/index.h"

namespace vsag {

class Resource;

/**
 * @brief Create an empty index whose build parameters come from a serialized index footer.
 *
 * `basic_info` is the `basic_info` JSON stored in an index footer (see
 * `InnerIndexInterface::write_index_footer`). Its `index_param` field holds the index's
 * internal (already mapped) parameter string, so the index can be rebuilt and then restored with
 * `Deserialize` without re-supplying the user-facing build parameters.
 *
 * The user-facing common fields are reconstructed from the footer as well: `data_type`
 * (integer `DataTypes`), `metric` (integer `MetricType`), `dim` and the optional
 * `extra_info_size`. Files written before those fields were persisted cannot be rebuilt this way
 * and yield `ErrorType::INVALID_BINARY`.
 *
 * The caller keeps the ownership of `resource`; the returned index only borrows the allocator and
 * thread pool from it.
 *
 * @param index_name index type name: hgraph / ivf / pyramid / sindi / sindi_v2 / brute_force /
 *        warp
 * @param basic_info footer basic_info JSON
 * @param resource optional resource used for allocator and thread pool discovery; when nullptr a
 *        default resource equivalent to the one used by Factory::CreateIndex is created
 * @return the created empty index ready for Deserialize, or an Error describing why the stored
 *         parameters cannot be used
 */
tl::expected<IndexPtr, Error>
CreateIndexFromStoredParameters(const std::string& index_name,
                                const JsonType& basic_info,
                                Resource* resource = nullptr);

/**
 * @brief Rewrite a user-facing build parameter so that an index created from it keeps every
 * storage in memory.
 *
 * A build parameter that names file-backed storage (for example `base_io_type: buffer_io` with
 * `base_file_path`) would make `Deserialize` write the snapshot into those files, which may be a
 * live producer's backing files. File-backed `*_io_type` keys are set to `block_memory_io` and
 * their `*_file_path` is dropped, so no index falls back to a file-backed default (SIMQ defaults
 * to `async_io`). Nested IO objects (`io_params`, SINDI_V2 `term_io` and `rerank_io`) are
 * restored in memory as for stored parameters. Other keys are kept unchanged. A warning names the
 * rewritten keys, because an explicit file-backed type in the parameter is overridden as well.
 * Stored raw vectors with a file-backed `raw_vector_io_type` next to FP32 base or precise codes are rejected:
 * HGraph keeps them in a separate block, but in memory it aliases them to the FP32 codes, so the
 * file would be misread.
 *
 * @throws VsagException (INVALID_ARGUMENT) for such raw vector storage
 *
 * @param index_name the index type the parameter builds; for SIMQ an omitted `base_io_type` is
 * set to `block_memory_io` as well, because SIMQ's default is file-backed
 * @param build_parameter user-facing build parameter JSON
 * @return the rewritten build parameter JSON
 */
std::string
ReopenBuildParameterInMemory(const std::string& index_name, const std::string& build_parameter);

}  // namespace vsag
