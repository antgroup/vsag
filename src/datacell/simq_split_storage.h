// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "algorithm/inner_index_parameter.h"
#include "flatten_interface.h"
#include "token_code_interface.h"

namespace vsag {

// Document rerank storage. TokenCodeInterface retains the FP32 representative codec;
// resident filter and backend supplement records are exclusively split RaBitQ codes.
class SIMQSplitStorage : public FlattenInterface, public TokenCodeInterface {
public:
    virtual void
    QueryLowerBounds(float* bounds,
                     const ComputerInterfacePtr& computer,
                     const InnerIdType* ids,
                     InnerIdType count,
                     QueryContext* ctx = nullptr) = 0;
};

std::shared_ptr<SIMQSplitStorage>
MakeSIMQSplitStorage(const IOParamPtr& io_param,
                     const IndexCommonParam& common_param,
                     const RaBitQSplitConfig& config);

}  // namespace vsag
