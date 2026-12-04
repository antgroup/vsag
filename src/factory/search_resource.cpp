// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "vsag/search_resource.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <thread>

#include "common.h"
#ifdef __linux__
#include <sched.h>
#endif
#include "impl/searcher/search_execution_context.h"
#include "impl/searcher/search_execution_demand.h"
#include "impl/thread_pool/cpu_resource.h"
#include "vsag/engine.h"
#include "vsag_exception.h"

namespace vsag {
namespace {
uint32_t
visible_cpu_slots() {
    uint32_t count = std::max(1U, std::thread::hardware_concurrency());
#ifdef __linux__
    cpu_set_t affinity;
    if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0) {
        count = static_cast<uint32_t>(std::max(1, CPU_COUNT(&affinity)));
    }
    const auto read = [](const std::string& path) {
        std::ifstream file(path);
        std::ostringstream value;
        value << file.rdbuf();
        return value.str();
    };
    count = CgroupCpuSlots(read("/proc/self/cgroup"), read("/proc/self/mountinfo"), read, count);
#endif
    return count;
}
SearchExecutionRelease
checked_release(const SearchExecutionOptions& execution) {
    const bool valid_policy = execution.helper_policy == SearchHelperPolicy::ONCE or
                              execution.helper_policy == SearchHelperPolicy::ELASTIC;
    CHECK_ARGUMENT(valid_policy, "unknown search helper policy");
    const bool valid_io = not execution.io.has_value() or not execution.io->workers.has_value() or
                          *execution.io->workers <= 512;
    CHECK_ARGUMENT(valid_io, "IO workers must be in [0,512]");
    return execution.helper_policy == SearchHelperPolicy::ELASTIC ? SearchExecutionRelease::TASK
                                                                  : SearchExecutionRelease::PHASE;
}
}  // namespace
SearchExecutionContext::SearchExecutionContext(std::optional<uint32_t> maximum,
                                               SearchExecutionRelease release_policy)
    : slots(visible_cpu_slots()),
      limit(std::min(slots - 1, maximum.value_or(512))),
      release(release_policy) {
    broker = std::make_shared<SearchExecutionBroker>(*this);
    const bool valid_maximum = not maximum.has_value() or *maximum <= 512;
    CHECK_ARGUMENT(valid_maximum, "max_background_workers must be in [0,512]");
    if (limit != 0) {
        auto result = Engine::CreateThreadPool(limit);
        if (not result.has_value()) {
            throw VsagException(result.error());
        }
        pool = std::make_shared<SafeThreadPool>(result.value());
    }
}
uint32_t
DefaultSearchReadWorkers(uint32_t cpu_slots) {
    return 2 * std::min(16U, std::max(2U, cpu_slots));
}
SearchReadResources::SearchReadResources(uint32_t count) : workers(count) {
    CHECK_ARGUMENT(count <= 512, "IO workers must be in [0,512]");
    if (count != 0) {
        auto result = Engine::CreateThreadPool(count);
        if (not result.has_value()) {
            throw VsagException(result.error());
        }
        pool = std::make_shared<SafeThreadPool>(result.value());
    }
}
SearchResource::SearchResource(const Resource& common, const SearchResourceOptions& options)
    : SearchResource(common, options, SearchExecutionOptions{}) {
}
SearchResource::SearchResource(const Resource& common,
                               const SearchResourceOptions& options,
                               const SearchExecutionOptions& execution_options)
    : Resource(common.GetAllocator(), common.GetThreadPool()),
      search_context_(std::make_shared<SearchExecutionContext>(
          options.max_background_workers, checked_release(execution_options))) {
    search_context_->fair_backfill = execution_options.helper_policy == SearchHelperPolicy::ELASTIC;
    if (execution_options.io) {
        const auto workers = execution_options.io->workers.value_or(
            DefaultSearchReadWorkers(search_context_->slots));
        search_context_->reads = std::make_unique<SearchReadResources>(workers);
    }
    const char* const io_mode = not execution_options.io                    ? "shared"
                                : execution_options.io->workers.has_value() ? "explicit"
                                                                            : "auto";
    logger::info("SearchResource: helper_policy=" +
                 std::string(search_context_->fair_backfill ? "elastic" : "once") +
                 ", visible_cpu=" + std::to_string(search_context_->slots) + ", cpu_workers=" +
                 std::to_string(search_context_->limit) + ", io_mode=" + io_mode + ", io_workers=" +
                 std::to_string(search_context_->reads ? search_context_->reads->workers : 0));
}
SearchResource::SearchResource(const Resource& common, const SearchResource& shared_search)
    : Resource(common.GetAllocator(), common.GetThreadPool()),
      search_context_(shared_search.search_context_) {
}
SearchResource::~SearchResource() = default;
}  // namespace vsag
