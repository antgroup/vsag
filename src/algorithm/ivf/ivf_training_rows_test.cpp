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

#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <cmath>
#include <numeric>
#include <sstream>

#include "datacell/bucket_datacell.h"
#include "datacell/flatten_datacell.h"
#include "impl/allocator/safe_allocator.h"
#include "index/index_impl.h"
#include "io/memory_io/memory_io.h"
#include "io/memory_io/memory_io_parameter.h"
#include "ivf.h"
#include "quantization/fp32_quantizer.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "unittest.h"

namespace {
class TrainingRowsIVF final : public vsag::IVF {
public:
    TrainingRowsIVF(const vsag::IVFParameterPtr& p, const vsag::IndexCommonParam& c)
        : IVF(p, c, PrivateTrainingRowsPilot{}) {
    }
};

float
ExpandHalf(uint16_t bits, bool bf16) {
    // Independent mathematical decoding, not the production half-input helper.
    if (bf16) {
        const int exponent = (bits >> 7) & 255;
        const float mantissa = static_cast<float>(bits & 127);
        const float magnitude = exponent == 0
                                    ? std::ldexp(mantissa, -133)
                                    : std::ldexp(1.0F + mantissa / 128.0F, exponent - 127);
        return bits & 0x8000 ? -magnitude : magnitude;
    }
    const int exponent = (bits >> 10) & 31;
    const float mantissa = static_cast<float>(bits & 1023);
    const float magnitude = exponent == 0 ? std::ldexp(mantissa, -24)
                                          : std::ldexp(1.0F + mantissa / 1024.0F, exponent - 15);
    return bits & 0x8000 ? -magnitude : magnitude;
}
}  // namespace

TEST_CASE("IVF nearest and GNO SQ8 row training match rounded FP32", "[ut][ivf_training_rows]") {
    const bool use_gno = GENERATE(false, true);
    const bool bf16 = GENERATE(false, true);
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    const auto quantizer = std::string("sq8");
    const bool residual = GENERATE(false, true);
    CAPTURE(bf16, metric, quantizer, residual, use_gno);
    const int64_t dim = GENERATE(7, 33);
    constexpr int64_t count = 48;
    std::vector<uint16_t> half(count * dim);
    std::vector<float> rounded(count * dim);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    for (uint64_t i = 0; i < half.size(); ++i) {
        const auto value = std::sin(static_cast<float>(i * 13 + 7)) * 0.75F;
        half[i] = bf16 ? vsag::generic::FloatToBF16(value) : vsag::generic::FloatToFP16(value);
        rounded[i] = ExpandHalf(half[i], bf16);
    }
    auto params = std::make_shared<vsag::IVFParameter>();
    const std::string partition = use_gno ? R"("partition_strategy_type":"gno_imi",
             "gno_imi":{"first_order_buckets_count":1,"second_order_buckets_count":1})"
                                          : R"("partition_strategy_type":"ivf")";
    params->FromString(fmt::format(R"({{
        "type":"ivf", "build_thread_count":1,
        "buckets_params":{{"io_params":{{"type":"block_memory_io"}},
            "quantization_params":{{"type":"{}"}}, "buckets_count":1, "use_residual":{}}},
        "partition_strategy":{{{}, "ivf_train_type":"kmeans",
            "use_route_graph":false}}, "use_reorder":false, "buckets_per_data":1,
        "use_attribute_filter":false
    }})",
                                   quantizer,
                                   residual ? "true" : "false",
                                   partition));
    params->ivf_partition_strategy_parameter->use_route_graph = false;
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.metric_ = metric;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.data_type_ = bf16 ? vsag::DataTypes::DATA_TYPE_BF16 : vsag::DataTypes::DATA_TYPE_FP16;
    TrainingRowsIVF actual(params, common);
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    vsag::IVF reference(params, common);
    auto dataset = [&](bool typed, int64_t first, int64_t rows) {
        auto data = vsag::Dataset::Make()
                        ->Dim(dim)
                        ->NumElements(rows)
                        ->Ids(ids.data() + first)
                        ->Owner(false);
        if (typed) {
            data->Float16Vectors(half.data() + first * dim);
        } else {
            data->Float32Vectors(rounded.data() + first * dim);
        }
        return data;
    };
    REQUIRE(actual.Build(dataset(true, 0, 32)).empty());
    REQUIRE(reference.Build(dataset(false, 0, 32)).empty());
    REQUIRE(actual.Add(dataset(true, 32, 16)).empty());
    REQUIRE(reference.Add(dataset(false, 32, 16)).empty());
    std::vector<uint8_t> ca(4096), cb(4096);
    for (int64_t id = 0; id < count; ++id) {
        std::fill(ca.begin(), ca.end(), 0);
        std::fill(cb.begin(), cb.end(), 0);
        actual.GetCodeByInnerId(id, ca.data());
        reference.GetCodeByInnerId(id, cb.data());
        REQUIRE(ca == cb);
    }

    auto compare = [&](const vsag::DatasetPtr& a, const vsag::DatasetPtr& b) {
        REQUIRE(a->GetNumElements() == b->GetNumElements());
        REQUIRE(a->GetDim() == b->GetDim());
        for (int64_t i = 0; i < a->GetNumElements() * a->GetDim(); ++i) {
            REQUIRE(a->GetIds()[i] == b->GetIds()[i]);
            REQUIRE(a->GetDistances()[i] == Catch::Approx(b->GetDistances()[i]).margin(1e-5));
        }
    };
    const std::string search = R"({"ivf":{"scan_buckets_count":1}})";
    compare(actual.KnnSearch(dataset(true, 5, 1), 10, search, nullptr),
            reference.KnnSearch(dataset(false, 5, 1), 10, search, nullptr));
    compare(actual.KnnSearch(dataset(true, 5, 3), 10, search, nullptr),
            reference.KnnSearch(dataset(false, 5, 3), 10, search, nullptr));
    compare(actual.RangeSearch(dataset(true, 5, 1), 100.0F, search, nullptr, 48),
            reference.RangeSearch(dataset(false, 5, 1), 100.0F, search, nullptr, 48));
    // IVF does not implement vector update. Keep the existing capability rather
    // than silently introducing a different update contract for half inputs.
    REQUIRE_THROWS(actual.UpdateVector(5, dataset(true, 5, 1), false));
    REQUIRE_THROWS(reference.UpdateVector(5, dataset(false, 5, 1), false));
    std::stringstream serialized;
    vsag::IOStreamWriter writer(serialized);
    actual.Serialize(writer);
    common.data_type_ = bf16 ? vsag::DataTypes::DATA_TYPE_BF16 : vsag::DataTypes::DATA_TYPE_FP16;
    TrainingRowsIVF restored(params, common);
    vsag::IOStreamReader reader(serialized);
    restored.Deserialize(reader);
    compare(restored.KnnSearch(dataset(true, 5, 1), 10, search, nullptr),
            reference.KnnSearch(dataset(false, 5, 1), 10, search, nullptr));
}

TEST_CASE("IVF GNO accepts sample count below product but at least each stage K",
          "[ut][ivf_training_rows]") {
    for (bool bf : {false, true}) {
        auto params = std::make_shared<vsag::IVFParameter>();
        params->FromString(
            R"({"type":"ivf","build_thread_count":1,"buckets_params":{"io_params":{"type":"block_memory_io"},"quantization_params":{"type":"sq8"},"buckets_count":4,"use_residual":false},"partition_strategy":{"partition_strategy_type":"gno_imi","ivf_train_type":"kmeans","gno_imi":{"first_order_buckets_count":2,"second_order_buckets_count":2},"use_route_graph":false},"use_reorder":false,"buckets_per_data":1,"use_attribute_filter":false})");
        vsag::IndexCommonParam common;
        common.dim_ = 7;
        common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
        common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
        common.data_type_ = bf ? vsag::DataTypes::DATA_TYPE_BF16 : vsag::DataTypes::DATA_TYPE_FP16;
        std::vector<uint16_t> h(14);
        for (uint64_t i = 0; i < h.size(); ++i)
            h[i] = bf ? vsag::generic::FloatToBF16(float(i) * .0625F)
                      : vsag::generic::FloatToFP16(float(i) * .0625F);
        int64_t ids[2] = {17, 31};
        auto data = vsag::Dataset::Make()
                        ->Dim(7)
                        ->NumElements(2)
                        ->Ids(ids)
                        ->Float16Vectors(h.data())
                        ->Owner(false);
        TrainingRowsIVF actual(params, common);
        REQUIRE(actual.Build(data).empty());
        int64_t added_id = 47;
        auto added = vsag::Dataset::Make()
                         ->Dim(7)
                         ->NumElements(1)
                         ->Ids(&added_id)
                         ->Float16Vectors(h.data())
                         ->Owner(false);
        REQUIRE(actual.Add(added).empty());
        auto q =
            vsag::Dataset::Make()->Dim(7)->NumElements(1)->Float16Vectors(h.data())->Owner(false);
        auto result = actual.KnnSearch(
            q, 1, R"({"ivf":{"scan_buckets_count":4,"first_order_scan_ratio":1.0}})", nullptr);
        REQUIRE(result->GetDim() == 1);
        REQUIRE(
            (result->GetIds()[0] == 17 || result->GetIds()[0] == 31 || result->GetIds()[0] == 47));
        std::stringstream bytes;
        vsag::IOStreamWriter writer(bytes);
        actual.Serialize(writer);
        TrainingRowsIVF restored(params, common);
        vsag::IOStreamReader reader(bytes);
        restored.Deserialize(reader);
        auto again = restored.KnnSearch(
            q, 1, R"({"ivf":{"scan_buckets_count":4,"first_order_scan_ratio":1.0}})", nullptr);
        REQUIRE(again->GetDim() == result->GetDim());
        REQUIRE(again->GetIds()[0] == result->GetIds()[0]);
        REQUIRE(std::memcmp(again->GetDistances(), result->GetDistances(), sizeof(float)) == 0);
    }
}

namespace vsag {
struct IVFMergeTestAccess {
    static void
    SetBucket(IVF& index, const BucketInterfacePtr& bucket) {
        index.bucket_ = bucket;
    }
    static void
    SetReorder(IVF& index, const FlattenInterfacePtr& codes) {
        index.reorder_codes_ = codes;
    }
    static void
    SetPrecise(IVF& index, const BucketInterfacePtr& bucket) {
        index.precise_bucket_ = bucket;
    }
};

namespace {
// Model PQFastScan's post-Unpack dirty state without depending on disk faults.
using MergeBucket = BucketDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, MemoryIO>;
class DeferredMergeBucket final : public MergeBucket {
public:
    using MergeBucket::MergeBucket;

    bool fail_open{false};
    void
    Unpack() override {
        if (fail_open) {
            throw std::runtime_error("unpack failed");
        }
        unpacked = true;
    }

    void
    Package() override {
        unpacked = false;
        ++packages;
    }

    void
    Flush() override {
        if (fail_repack_sync && !unpacked && packages != 0) {
            throw std::runtime_error("deferred sync after package");
        }
        if (fail && unpacked) {
            throw std::runtime_error("deferred sync after unpack");
        }
    }

    std::function<void()>
    PrepareMergeRollback() override {
        return [this, restore = MergeBucket::PrepareMergeRollback()] {
            restore();
            if (fail_undo) {
                ++undo_failures;
                throw std::runtime_error("secondary rollback failure");
            }
        };
    }

    bool fail_undo{false};
    int undo_failures{0};
    bool fail_repack_sync{false};
    bool fail{false};
    bool unpacked{false};
    int packages{0};
};
}  // namespace

TEST_CASE("IVF merge commits reorder codes before each label batch", "[ut][ivf_merge]") {
    using Cell =
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>;
    class DeferredCodes : public Cell {
    public:
        using Cell::Cell;
        void
        Flush() override {
            Cell::Flush();
            if (TotalCount() == fail_at) {
                fail_at = 0;
                throw std::runtime_error("reorder commit failed");
            }
        }
        uint64_t fail_at{96};
    };
    auto params = std::make_shared<IVFParameter>();
    params->FromString(R"({
        "type":"ivf", "build_thread_count":1,
        "buckets_params":{"io_params":{"type":"memory_io"},
            "quantization_params":{"type":"fp32"}, "buckets_count":1, "use_residual":false},
        "partition_strategy":{"partition_strategy_type":"ivf", "ivf_train_type":"kmeans",
            "use_route_graph":false}, "use_reorder":true,
        "precise_codes":{"io_params":{"type":"memory_io"},"quantization_params":{"type":"fp32"}},
        "buckets_per_data":1,
        "use_attribute_filter":false
    })");
    params->ivf_partition_strategy_parameter->use_route_graph = false;
    IndexCommonParam common;
    common.dim_ = 4;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    std::vector<float> data(32 * common.dim_);
    std::iota(data.begin(), data.end(), 0.0F);
    std::vector<int64_t> ids(32);
    std::iota(ids.begin(), ids.end(), 0);
    auto rows = Dataset::Make()
                    ->Dim(common.dim_)
                    ->NumElements(32)
                    ->Ids(ids.data())
                    ->Float32Vectors(data.data())
                    ->Owner(false);
    if (GENERATE(false, true)) {
        params->precise_codes_layout = "bucket";
        auto make_bucket = [&] {
            return std::make_shared<DeferredMergeBucket>(params->bucket_param->quantizer_parameter,
                                                         params->bucket_param->io_parameter,
                                                         common,
                                                         1);
        };
        auto target = std::make_shared<IVF>(params, common);
        auto source = std::make_shared<IVF>(params, common);
        auto basic = make_bucket();
        auto precise = make_bucket();
        IVFMergeTestAccess::SetBucket(*source, basic);
        IVFMergeTestAccess::SetPrecise(*source, precise);
        REQUIRE(target->Build(rows).empty());
        REQUIRE(source->Build(rows).empty());
        basic->packages = precise->packages = 0;
        precise->fail_open = true;
        const MergeUnit unit{std::make_shared<IndexImpl<IVF>>(source, common),
                             [](LabelType id) { return std::make_tuple(true, id + 100); }};
        REQUIRE_THROWS_WITH(target->Merge({unit}), "unpack failed");
        REQUIRE(basic->packages == 1);
        REQUIRE_FALSE(basic->unpacked);
        REQUIRE(precise->packages == 0);
        REQUIRE(target->GetNumElements() == 32);
        REQUIRE_FALSE(target->CheckIdExist(100));
        precise->fail_open = false;
        target->Merge({unit});
        REQUIRE(target->GetNumElements() == 64);
        REQUIRE(basic->packages == 2);
        REQUIRE(precise->packages == 1);
        return;
    }
    auto dst = std::make_shared<IVF>(params, common);
    auto codes = std::make_shared<DeferredCodes>(params->precise_codes_param->quantizer_parameter,
                                                 params->precise_codes_param->io_parameter,
                                                 common);
    IVFMergeTestAccess::SetReorder(*dst, codes);
    auto bucket = std::make_shared<DeferredMergeBucket>(
        params->bucket_param->quantizer_parameter, params->bucket_param->io_parameter, common, 1);
    IVFMergeTestAccess::SetBucket(*dst, bucket);
    REQUIRE(dst->Build(rows).empty());
    auto src = std::make_shared<IVF>(params, common);
    REQUIRE(src->Build(rows).empty());
    auto wrapper = std::make_shared<IndexImpl<IVF>>(src, common);
    int callbacks = 0;
    const std::vector<MergeUnit> units{
        {wrapper, [](LabelType id) { return std::make_tuple(true, id + 100); }},
        {wrapper, [&](LabelType id) {
             ++callbacks;
             return std::make_tuple(true, id + 200);
         }}};
    REQUIRE_THROWS_WITH(dst->Merge(units), "reorder commit failed");
    REQUIRE(callbacks == 0);
    REQUIRE(dst->GetNumElements() == 64);
    REQUIRE(bucket->GetBucketSize(0) == 64);
    REQUIRE(codes->TotalCount() == 64);
    REQUIRE_FALSE(dst->CheckIdExist(200));
    REQUIRE(dst->CalcDistanceById(data.data() + 4, 101) == 0.0F);
    dst->Merge({units.back()});
    REQUIRE(dst->CheckIdExist(200));
    REQUIRE(codes->TotalCount() == 96);
    REQUIRE(dst->CalcDistanceById(data.data() + 4, 201) == 0.0F);
}

TEST_CASE("IVF merge restores packed buckets after post-unpack sync failure", "[ut][ivf_merge]") {
    auto params = std::make_shared<IVFParameter>();
    params->FromString(R"({
        "type":"ivf", "build_thread_count":1,
        "buckets_params":{"io_params":{"type":"memory_io"},
            "quantization_params":{"type":"fp32"}, "buckets_count":1, "use_residual":false},
        "partition_strategy":{"partition_strategy_type":"ivf", "ivf_train_type":"kmeans",
            "use_route_graph":false}, "use_reorder":false, "buckets_per_data":1,
        "use_attribute_filter":false
    })");
    params->ivf_partition_strategy_parameter->use_route_graph = false;
    IndexCommonParam common;
    common.dim_ = 4;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    std::vector<float> data(32 * common.dim_);
    std::iota(data.begin(), data.end(), 0.0F);
    std::vector<int64_t> ids(32);
    std::iota(ids.begin(), ids.end(), 0);
    auto rows = Dataset::Make()
                    ->Dim(common.dim_)
                    ->NumElements(32)
                    ->Ids(ids.data())
                    ->Float32Vectors(data.data())
                    ->Owner(false);
    const auto make_index = [&] {
        auto index = std::make_shared<IVF>(params, common);
        auto bucket =
            std::make_shared<DeferredMergeBucket>(params->bucket_param->quantizer_parameter,
                                                  params->bucket_param->io_parameter,
                                                  common,
                                                  1);
        IVFMergeTestAccess::SetBucket(*index, bucket);
        REQUIRE(index->Build(rows).empty());
        bucket->packages = 0;
        return std::make_pair(index, bucket);
    };
    auto [dst, dst_bucket] = make_index();
    auto [first, first_bucket] = make_index();
    auto [last, last_bucket] = make_index();
    dst->Merge({});
    REQUIRE(dst_bucket->packages == 0);
    const int failure = GENERATE(0, 1, 2);
    if (failure == 0) {
        dst_bucket->fail_open = true;
        REQUIRE_THROWS_WITH(
            dst->Merge({{std::make_shared<IndexImpl<IVF>>(first, common), nullptr}}),
            "unpack failed");
        REQUIRE(dst_bucket->packages == 0);
        REQUIRE(first_bucket->packages == 0);
        return;
    }
    const bool after_package = failure == 2;
    last_bucket->fail = !after_package;
    last_bucket->fail_repack_sync = after_package;
    dst_bucket->fail_undo = true;
    int callbacks = 0;
    const std::vector<MergeUnit> units{
        {std::make_shared<IndexImpl<IVF>>(first, common),
         [](LabelType id) { return std::make_tuple(true, id + 100); }},
        {std::make_shared<IndexImpl<IVF>>(last, common), [&](LabelType id) {
             ++callbacks;
             return std::make_tuple(true, id + 200);
         }}};
    const std::string expected =
        after_package ? "deferred sync after package" : "deferred sync after unpack";
    REQUIRE_THROWS_WITH(dst->Merge(units), expected);
    REQUIRE(dst_bucket->undo_failures == 1);
    dst_bucket->fail_undo = false;
    last_bucket->fail_repack_sync = false;
    REQUIRE(callbacks == 0);
    REQUIRE_FALSE(dst->CheckIdExist(200));
    REQUIRE(dst->GetNumElements() == 64);
    REQUIRE(dst_bucket->GetBucketSize(0) == 64);
    for (const auto& bucket : {dst_bucket, first_bucket, last_bucket}) {
        REQUIRE_FALSE(bucket->unpacked);
        REQUIRE(bucket->packages == 1);
    }
    REQUIRE(dst->CalcDistanceById(data.data() + 4, 101) == 0.0F);
    last_bucket->fail = false;
    auto unit = units.back();
    unit.id_map_func = [](LabelType id) {
        if (id == 1) {
            throw std::runtime_error("mapping failed after bucket copy");
        }
        return std::make_tuple(true, id + 200);
    };
    REQUIRE_THROWS_WITH(dst->Merge({unit}), "mapping failed after bucket copy");
    REQUIRE_FALSE(dst->CheckIdExist(200));
    REQUIRE(dst_bucket->GetBucketSize(0) == 64);
    dst->Merge({units.back()});
    REQUIRE(dst_bucket->GetBucketSize(0) == 96);
    REQUIRE(dst->CalcDistanceById(data.data() + 4, 201) == 0.0F);
}
}  // namespace vsag
