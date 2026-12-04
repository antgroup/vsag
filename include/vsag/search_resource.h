// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <memory>
#include <optional>

#include "vsag/resource.h"

namespace vsag {
class Engine;
class SearchExecutionContext;

struct SearchResourceOptions {
    // Omitted: visible CPU budget minus the calling thread, bounded by 512.
    // Zero: a ready execution context with no background CPU helpers.
    std::optional<uint32_t> max_background_workers;
};

// Separate blocking-read helpers. Omitted: min(32, max(4, 2 * visible CPU slots)).
// Zero: read on the caller without borrowing CPU helpers. Values above 512 fail.
struct SearchIOResourceOptions {
    std::optional<uint32_t> workers;
};

// Acquisition policy for participants of the sparse search helper executor.
// ELASTIC refills active work as resources return; it does not guarantee width.
enum class SearchHelperPolicy { ONCE, ELASTIC };

struct SearchExecutionOptions {
    SearchHelperPolicy helper_policy{SearchHelperPolicy::ONCE};
    // Omitted: reads share CPU helpers. Present with omitted workers: automatic
    // isolated pool. Present with workers=0: caller-only reads, no CPU borrowing.
    std::optional<SearchIOResourceOptions> io;
};

/** Optional, index-independent query resources. The common Resource ABI is unchanged.
 * Construction confirms worker startup; failure publishes no partially ready context.
 * Keep this object alive while an Engine borrows it. Indices retain the shared query
 * context. Ordinary Resource users do not implicitly acquire query resources.
 * Each independent group has its own synchronous startup cost and worker limit;
 * reuse the sharing constructor to avoid multiplying pools across index groups.
 */
class SearchResource : public Resource {
public:
    explicit SearchResource(const Resource& common_resources,
                            const SearchResourceOptions& options = {});
    // Select helper scheduling and optional isolated blocking-read resources.
    // The original constructor retains ONCE scheduling and shared CPU/read helpers.
    SearchResource(const Resource& common_resources,
                   const SearchResourceOptions& options,
                   const SearchExecutionOptions& execution_options);
    // Reuse query resources while composing a different common allocator/pool.
    SearchResource(const Resource& common_resources, const SearchResource& shared_search);
    ~SearchResource() override;

private:
    friend class Engine;
    std::shared_ptr<SearchExecutionContext> search_context_;
};
}  // namespace vsag
