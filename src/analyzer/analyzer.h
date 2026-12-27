
// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use hgraph_ file except in compliance with the License.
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

#include <memory>

#include "algorithm/inner_index_interface.h"
#include "analyze_options.h"
#include "utils/pointer_define.h"
#include "vsag/allocator.h"
namespace vsag {

DEFINE_POINTER(AnalyzerBase);

class AnalyzerBase {
public:
    AnalyzerBase(Allocator* allocator, uint32_t total_count)
        : allocator_(allocator), total_count_(total_count) {
    }

    virtual JsonType
    GetStats() = 0;

    virtual ~AnalyzerBase() = default;

    virtual JsonType
    AnalyzeIndexBySearch(const SearchRequest& request) = 0;

protected:
    Allocator* allocator_;
    uint32_t total_count_;
    uint32_t dim_;
};

struct AnalyzerParam {
public:
    AnalyzerParam(Allocator* allocator) : allocator(allocator) {
    }

public:
    Allocator* allocator;
    int64_t topk{100};
    uint64_t base_sample_size{10};
    std::string search_params;
};

AnalyzerBasePtr
CreateAnalyzer(const InnerIndexInterface* index, const AnalyzerParam& param);

/// Values of `_analysis.reference`: how the recall reference was obtained.
namespace analysis_reference {
/// The reference was computed from original vectors or supplied by the caller.
constexpr const char* kExact = "exact";
/// The reference was computed from lossy (quantized) vectors stored in the index.
constexpr const char* kApproximate = "approximate";
/// No recall was computed, so there is no reference.
constexpr const char* kNone = "none";
}  // namespace analysis_reference

/// Records the recall reference type under `_analysis.reference`.
void
SetAnalysisReference(JsonType& stats, const std::string& reference);

/// True when `codes` store the index input without quantization loss: fp32 codes, native int8
/// codes, or fp16/bf16 codes holding matching fp16/bf16 input under a non-cosine metric.
bool
CodesAreLossless(const FlattenInterfacePtr& codes, DataTypes data_type, MetricType metric);

void
AddAnalysisMetadata(JsonType& stats,
                    const std::string& index_type,
                    const std::string& analysis_type,
                    const std::string& status,
                    uint64_t sample_count = 0,
                    int64_t topk = 0);

class BasicIndexAnalyzer : public AnalyzerBase {
public:
    BasicIndexAnalyzer(const InnerIndexInterface* index, const AnalyzerParam& param);

    /// `analyze_support` sets the `_analysis.skipped` reasons for analyze input files.
    BasicIndexAnalyzer(const InnerIndexInterface* index,
                       const AnalyzerParam& param,
                       AnalyzeOptionSupport analyze_support);

    JsonType
    GetStats() override;

    JsonType
    AnalyzeIndexBySearch(const SearchRequest& request) override;

private:
    const InnerIndexInterface* index_;
    AnalyzeOptionSupport analyze_support_{
        false, false, false, "generic analyzer does not use analyze input files"};
};

}  // namespace vsag
