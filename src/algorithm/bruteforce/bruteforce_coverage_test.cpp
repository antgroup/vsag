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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "algorithm/bruteforce/bruteforce.h"
#include "algorithm/bruteforce/bruteforce_parameter.h"
#include "algorithm/bruteforce/half_dense_test_fixture.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/filter/black_list_filter.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "storage/tlv_section.h"
#include "unittest.h"
#include "vsag/attribute.h"
#include "vsag/constants.h"
#include "vsag/factory.h"
#include "vsag/index.h"
#include "vsag/load_parameters.h"

namespace {

std::shared_ptr<vsag::BruteForce>
make_bf(const std::shared_ptr<vsag::Allocator>& allocator,
        const std::string& extra_json = R"({"base_quantization_type":"fp32"})",
        int64_t dim = 4,
        uint64_t extra_info_size = 0,
        vsag::DataTypes dtype = vsag::DataTypes::DATA_TYPE_FLOAT) {
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.data_type_ = dtype;
    common.extra_info_size_ = extra_info_size;
    common.allocator_ = allocator;
    auto param =
        vsag::BruteForce::CheckAndMappingExternalParam(vsag::JsonType::Parse(extra_json), common);
    auto index = std::make_shared<vsag::BruteForce>(param, common);
    index->InitFeatures();
    return index;
}

vsag::DatasetPtr
make_bf_dataset(uint64_t count,
                int64_t dim,
                int64_t id_base = 1,
                uint64_t extra_info_size = 0,
                bool with_attrs = false) {
    auto* ids = new int64_t[count];
    auto* vecs = new float[count * static_cast<uint64_t>(dim)];
    for (uint64_t i = 0; i < count; ++i) {
        ids[i] = id_base + static_cast<int64_t>(i);
        for (int64_t d = 0; d < dim; ++d) {
            vecs[i * static_cast<uint64_t>(dim) + static_cast<uint64_t>(d)] =
                static_cast<float>(i + 1) + static_cast<float>(d) * 0.1F;
        }
    }
    auto ds = vsag::Dataset::Make()
                  ->NumElements(static_cast<int64_t>(count))
                  ->Dim(dim)
                  ->Ids(ids)
                  ->Float32Vectors(vecs)
                  ->Owner(true);
    if (extra_info_size > 0) {
        auto* extra = new char[count * extra_info_size];
        for (uint64_t i = 0; i < count; ++i) {
            std::memset(
                extra + i * extra_info_size, static_cast<int>('A' + (i % 26)), extra_info_size);
        }
        ds->ExtraInfoSize(static_cast<int64_t>(extra_info_size))->ExtraInfos(extra);
    }
    if (with_attrs) {
        auto* attrs = new vsag::AttributeSet[count];
        for (uint64_t i = 0; i < count; ++i) {
            auto* raw = new vsag::AttributeValue<int32_t>();
            raw->name_ = "group";
            raw->GetValue().push_back(static_cast<int32_t>(i % 2));
            attrs[i].attrs_.push_back(raw);
        }
        ds->AttributeSets(attrs);
    }
    return ds;
}

}  // namespace

TEST_CASE("BruteForce FORCE_REMOVE, extra info relocation, UpdateVector, and UpdateAttribute",
          "[ut][BruteForce][coverage]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    SECTION("FORCE_REMOVE relocates last_inner_id and extra_infos and compacts") {
        auto bf = make_bf(allocator, R"({"base_quantization_type":"fp32"})", 4, 8);
        auto ds = make_bf_dataset(6, 4, 10, 8);
        REQUIRE(bf->Build(ds).empty());
        REQUIRE(bf->GetNumElements() == 6);

        // Mark-remove id 11 first, then force-remove id 11 (relocates last slot 15) and id 14.
        REQUIRE(bf->Remove({11}, vsag::RemoveMode::MARK_REMOVE) == 1);
        REQUIRE(bf->GetNumberRemoved() == 1);
        REQUIRE(bf->GetNumElements() == 5);

        // Force-remove marked id 11, non-existent id 999, and last remaining id.
        REQUIRE(bf->Remove({11, 999}, vsag::RemoveMode::FORCE_REMOVE) == 1);
        REQUIRE(bf->GetNumberRemoved() == 0);
        REQUIRE(bf->GetNumElements() == 5);
        REQUIRE_FALSE(bf->CheckIdExist(11));
        REQUIRE(bf->CheckIdExist(15));

        // Verify extra info for relocated id 15 was moved intact ('A' + 5 = 'F').
        char extra_out[8] = {0};
        bf->GetExtraInfoByIds(&ds->GetIds()[5], 1, extra_out);
        REQUIRE(std::string(extra_out, 8) == std::string(8, 'F'));

        // UpdateVector valid and invalid cases.
        float updated_vec[4] = {9.0F, 8.0F, 7.0F, 6.0F};
        auto upd_ds = vsag::Dataset::Make()
                          ->NumElements(1)
                          ->Dim(4)
                          ->Float32Vectors(updated_vec)
                          ->Owner(false);
        REQUIRE(bf->UpdateVector(15, upd_ds, false));
        float dist = bf->CalcDistanceById(updated_vec, 15);
        REQUIRE(dist == Catch::Approx(0.0F).margin(1e-5F));

        REQUIRE_THROWS_AS(bf->UpdateVector(15, nullptr, false), vsag::VsagException);
        auto bad_dim = vsag::Dataset::Make()
                           ->NumElements(1)
                           ->Dim(2)
                           ->Float32Vectors(updated_vec)
                           ->Owner(false);
        REQUIRE_THROWS_AS(bf->UpdateVector(15, bad_dim, false), vsag::VsagException);

        // Serialize + Deserialize with extra_info and verify extra_info_size mismatch checks.
        std::ostringstream oss(std::ios::binary);
        vsag::IOStreamWriter writer(oss);
        bf->Serialize(writer);
        const std::string blob = oss.str();

        auto bf_ok = make_bf(allocator, R"({"base_quantization_type":"fp32"})", 4, 8);
        std::istringstream iss_ok(blob, std::ios::binary);
        vsag::IOStreamReader reader_ok(iss_ok);
        REQUIRE_NOTHROW(bf_ok->Deserialize(reader_ok));
        REQUIRE(bf_ok->GetNumElements() == 5);

        auto bf_mismatch = make_bf(allocator, R"({"base_quantization_type":"fp32"})", 4, 4);
        std::istringstream iss_mm(blob, std::ios::binary);
        vsag::IOStreamReader reader_mm(iss_mm);
        REQUIRE_THROWS_AS(bf_mismatch->Deserialize(reader_mm), vsag::VsagException);

        auto bf_no_extra = make_bf(allocator, R"({"base_quantization_type":"fp32"})", 4, 0);
        std::istringstream iss_ne(blob, std::ios::binary);
        vsag::IOStreamReader reader_ne(iss_ne);
        REQUIRE_THROWS_AS(bf_no_extra->Deserialize(reader_ne), vsag::VsagException);
    }

    SECTION("UpdateAttribute overloads, GetAttributeSetByInnerId, and attribute filter search") {
        auto bf = make_bf(
            allocator, R"({"base_quantization_type":"fp32","use_attribute_filter":true})", 4);
        auto ds = make_bf_dataset(6, 4, 1, 0, true);
        REQUIRE(bf->Build(ds).empty());
        REQUIRE(bf->GetMemoryUsage() > 0);
        REQUIRE(bf->EstimateMemory(10) > 0);

        // Remove is rejected when use_attribute_filter is true.
        REQUIRE_THROWS_AS(bf->Remove({1}, vsag::RemoveMode::MARK_REMOVE), vsag::VsagException);

        // UpdateAttribute 2-arg and 3-arg overloads + GetAttributeSetByInnerId.
        vsag::AttributeValue<int32_t> old_attr;
        old_attr.name_ = "group";
        old_attr.GetValue().push_back(0);
        vsag::AttributeSet old_set;
        old_set.attrs_.push_back(&old_attr);

        vsag::AttributeValue<int32_t> new_attr;
        new_attr.name_ = "group";
        new_attr.GetValue().push_back(7);
        vsag::AttributeSet new_set;
        new_set.attrs_.push_back(&new_attr);

        bf->UpdateAttribute(1, new_set, old_set);
        vsag::AttributeSet fetched;
        bf->GetAttributeSetByInnerId(0, &fetched);
        REQUIRE(fetched.attrs_.size() == 1);
        for (auto* ptr : fetched.attrs_) {
            delete ptr;
        }

        vsag::AttributeValue<int32_t> newer_attr;
        newer_attr.name_ = "group";
        newer_attr.GetValue().push_back(9);
        vsag::AttributeSet newer_set;
        newer_set.attrs_.push_back(&newer_attr);
        bf->UpdateAttribute(1, newer_set);

        // SearchWithRequest with attribute filter string.
        float qvec[4] = {1.0F, 1.1F, 1.2F, 1.3F};
        auto query =
            vsag::Dataset::Make()->NumElements(1)->Dim(4)->Float32Vectors(qvec)->Owner(false);
        vsag::SearchRequest req;
        req.query_ = query;
        req.topk_ = 5;
        req.enable_attribute_filter_ = true;
        req.attribute_filter_str_ = "group = 9";
        req.expected_labels_ = {1, 2};
        auto res = bf->SearchWithRequest(req);
        REQUIRE(res->GetDim() == 1);
        REQUIRE(res->GetIds()[0] == 1);
        REQUIRE_FALSE(res->GetReasoning().empty());
    }
}

TEST_CASE("BruteForce SearchWithRequest covers custom distance, reasoning, and error checks",
          "[ut][BruteForce][coverage]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto bf = make_bf(allocator, R"({"base_quantization_type":"fp32"})", 4);

    // Empty index returns empty result.
    {
        float qvec[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        auto query =
            vsag::Dataset::Make()->NumElements(1)->Dim(4)->Float32Vectors(qvec)->Owner(false);
        vsag::SearchRequest req;
        req.query_ = query;
        req.topk_ = 3;
        auto res = bf->SearchWithRequest(req);
        REQUIRE(res->GetDim() == 0);
    }

    auto ds = make_bf_dataset(8, 4, 100);
    REQUIRE(bf->Build(ds).empty());

    auto score_fn = [](const int64_t* labels, uint64_t count, float* scores) {
        for (uint64_t i = 0; i < count; ++i) {
            scores[i] = static_cast<float>(labels[i] - 100) * 0.5F;
        }
    };

    SECTION("Custom distance KNN and RangeSearch with expected_labels reasoning") {
        vsag::SearchRequest knn_req;
        knn_req.mode_ = vsag::SearchMode::KNN_SEARCH;
        knn_req.topk_ = 3;
        knn_req.distance_batch_func_ = score_fn;
        knn_req.distance_batch_size_ = 3;
        knn_req.expected_labels_ = {100, 101, 107};
        knn_req.filter_ =
            std::make_shared<vsag::BlackListFilter>([](vsag::LabelType id) { return id == 100; });
        auto knn_res = bf->SearchWithRequest(knn_req);
        REQUIRE(knn_res->GetDim() == 3);
        REQUIRE(knn_res->GetIds()[0] == 101);
        REQUIRE_FALSE(knn_res->GetReasoning().empty());

        vsag::SearchRequest range_req;
        range_req.mode_ = vsag::SearchMode::RANGE_SEARCH;
        range_req.radius_ = 1.25F;
        range_req.limited_size_ = -1;
        range_req.distance_batch_func_ = score_fn;
        range_req.distance_batch_size_ = 2;
        auto range_res = bf->SearchWithRequest(range_req);
        REQUIRE(range_res->GetDim() == 3);  // 100 (0.0), 101 (0.5), 102 (1.0)
    }

    SECTION("Custom distance validation errors and non-finite scores") {
        vsag::SearchRequest bad_batch;
        bad_batch.topk_ = 2;
        bad_batch.distance_batch_func_ = score_fn;
        bad_batch.distance_batch_size_ = 0;
        REQUIRE_THROWS_AS(bf->SearchWithRequest(bad_batch), vsag::VsagException);

        vsag::SearchRequest bad_topk;
        bad_topk.topk_ = 0;
        bad_topk.distance_batch_func_ = score_fn;
        bad_topk.distance_batch_size_ = 2;
        REQUIRE_THROWS_AS(bf->SearchWithRequest(bad_topk), vsag::VsagException);

        vsag::SearchRequest bad_radius;
        bad_radius.mode_ = vsag::SearchMode::RANGE_SEARCH;
        bad_radius.radius_ = -1.0F;
        bad_radius.limited_size_ = 2;
        bad_radius.distance_batch_func_ = score_fn;
        bad_radius.distance_batch_size_ = 2;
        REQUIRE_THROWS_AS(bf->SearchWithRequest(bad_radius), vsag::VsagException);

        bad_radius.radius_ = std::numeric_limits<float>::infinity();
        REQUIRE_THROWS_AS(bf->SearchWithRequest(bad_radius), vsag::VsagException);

        bad_radius.radius_ = 1.0F;
        bad_radius.limited_size_ = 0;
        REQUIRE_THROWS_AS(bf->SearchWithRequest(bad_radius), vsag::VsagException);

        vsag::SearchRequest nan_req;
        nan_req.topk_ = 2;
        nan_req.distance_batch_size_ = 2;
        nan_req.distance_batch_func_ = [](const int64_t*, uint64_t count, float* scores) {
            for (uint64_t i = 0; i < count; ++i) {
                scores[i] = std::numeric_limits<float>::quiet_NaN();
            }
        };
        REQUIRE_THROWS_AS(bf->SearchWithRequest(nan_req), vsag::VsagException);

        // Attribute filter requested when index has none
        vsag::SearchRequest no_attr_req;
        no_attr_req.topk_ = 2;
        no_attr_req.distance_batch_func_ = score_fn;
        no_attr_req.distance_batch_size_ = 2;
        no_attr_req.enable_attribute_filter_ = true;
        no_attr_req.attribute_filter_str_ = "group = 0";
        REQUIRE_THROWS_AS(bf->SearchWithRequest(no_attr_req), vsag::VsagException);
    }
}

TEST_CASE("BruteForce FP16/BF16 native replay via LazyHGraph and GetFloat32VectorByInnerId",
          "[ut][BruteForce][half][coverage]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    for (const bool bf16 : {false, true}) {
        const auto dtype = bf16 ? vsag::DataTypes::DATA_TYPE_BF16 : vsag::DataTypes::DATA_TYPE_FP16;
        auto bf = make_bf(
            allocator, R"({"base_quantization_type":"fp32"})", half_dense_test::DIM, 0, dtype);
        half_dense_test::Rows rows(4, 1, bf16);
        REQUIRE(bf->Build(rows.Data(true)).empty());

        std::vector<float> out(half_dense_test::DIM, 0.0F);
        bf->GetFloat32VectorByInnerId(0, out.data());
        for (int64_t d = 0; d < half_dense_test::DIM; ++d) {
            REQUIRE(out[static_cast<uint64_t>(d)] ==
                    Catch::Approx(rows.fp32[static_cast<uint64_t>(d)]).margin(1e-2F));
        }

        // Trigger BruteForce::GetNativeDataByIds through LazyHGraph transition.
        auto lazy = half_dense_test::Make(true, true, bf16, vsag::MetricType::METRIC_TYPE_L2SQR, 3);
        REQUIRE(lazy->Build(rows.Data(true)).empty());
        REQUIRE(lazy->GetNumElements() == 4);
    }
}

TEST_CASE("BruteForce streaming load policies and error paths",
          "[ut][BruteForce][streaming][coverage]") {
    auto create_res = vsag::Factory::CreateIndex("brute_force", R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 4,
        "index_param": {
            "base_quantization_type": "fp32",
            "use_attribute_filter": true
        }
    })");
    REQUIRE(create_res.has_value());
    auto ds = make_bf_dataset(6, 4, 1, 0, true);
    REQUIRE(create_res.value()->Build(ds).has_value());

    std::ostringstream oss(std::ios::binary);
    REQUIRE(create_res.value()->SerializeStreaming(oss).has_value());
    const std::string bytes = oss.str();

    SECTION("Valid streaming load policies for memory and attribute skip") {
        const std::vector<std::string> valid_jsons = {
            R"({"base_io_type":"memory_io","precise_io_type":"reader_io","raw_vector_io_type":"memory_io","use_attribute_filter":false})",
            R"({"load":{"base_codes":"memory","precise_codes":"skip","raw_vector":"reader","use_attribute_filter":false}})",
            R"({"load":{"base_codes":"memory","precise_codes":"memory","raw_vector":"skip","use_attribute_filter":"skip"}})",
            R"({"load":{"base_codes":"memory","use_attribute_filter":true}})",
        };
        for (const auto& j : valid_jsons) {
            std::istringstream iss(bytes, std::ios::binary);
            auto loaded = vsag::Index::Load(iss, vsag::LoadParameters(j));
            INFO(j);
            REQUIRE(loaded.has_value());
            REQUIRE(loaded.value()->GetNumElements() == 6);
        }
    }

    SECTION("Invalid streaming load parameters and unsupported target placements") {
        const std::vector<std::string> bad_jsons = {
            R"({"base_io_type": 123})",
            R"({"base_io_type": "bad_io"})",
            R"({"precise_io_type": 123})",
            R"({"raw_vector_io_type": 123})",
            R"({"use_attribute_filter": "yes"})",
            R"({"load": 123})",
            R"({"load": {"base_codes": 123}})",
            R"({"load": {"base_codes": "unknown"}})",
            R"({"load": {"precise_codes": 123}})",
            R"({"load": {"raw_vector": 123}})",
            R"({"load": {"use_attribute_filter": 123}})",
            R"({"load": {"base_codes": "reader"}})",
            R"({"load": {"use_attribute_filter": "reader"}})",
        };
        for (const auto& j : bad_jsons) {
            std::istringstream iss(bytes, std::ios::binary);
            auto loaded = vsag::Index::Load(iss, vsag::LoadParameters(j));
            INFO(j);
            REQUIRE_FALSE(loaded.has_value());
        }
    }

    SECTION("Corrupt streaming blocks: unknown critical/non-critical, bad version, missing block") {
        // Extract header metadata from valid stream
        std::istringstream header_iss(bytes, std::ios::binary);
        vsag::ForwardStreamReader header_reader(header_iss);
        auto meta = vsag::StreamHeader::Read(header_reader);

        // Missing required blocks
        {
            std::ostringstream bad_oss(std::ios::binary);
            vsag::IOStreamWriter w(bad_oss);
            vsag::StreamHeader::Write(w, meta);
            vsag::StreamBlockHeader::WriteSectionEnd(w);
            std::istringstream iss(bad_oss.str(), std::ios::binary);
            auto loaded = vsag::Index::Load(iss, vsag::LoadParameters());
            REQUIRE_FALSE(loaded.has_value());
            REQUIRE(loaded.error().type == vsag::ErrorType::READ_ERROR);
        }

        // Unknown critical block
        {
            std::ostringstream bad_oss(std::ios::binary);
            vsag::IOStreamWriter w(bad_oss);
            vsag::StreamHeader::Write(w, meta);
            vsag::WriteStreamingBlock(
                w, 9999U, true, [](vsag::StreamWriter& bw) { bw.Write("abcd", 4); });
            vsag::StreamBlockHeader::WriteSectionEnd(w);
            std::istringstream iss(bad_oss.str(), std::ios::binary);
            auto loaded = vsag::Index::Load(iss, vsag::LoadParameters());
            REQUIRE_FALSE(loaded.has_value());
            REQUIRE(loaded.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        }

        // Unsupported critical block version
        {
            std::ostringstream bad_oss(std::ios::binary);
            vsag::IOStreamWriter w(bad_oss);
            vsag::StreamHeader::Write(w, meta);
            vsag::StreamBlockHeader hdr;
            hdr.tag = static_cast<uint32_t>(vsag::StreamSerializationTag::BASE_CODES);
            hdr.block_version = 99U;
            hdr.flags = vsag::StreamBlockHeader::kCriticalFlag;
            hdr.value_len = 4;
            hdr.payload_checksum = vsag::StreamHeader::CalculateChecksum("abcd");
            vsag::StreamBlockHeader::Write(w, hdr);
            w.Write("abcd", 4);
            vsag::StreamBlockHeader::WriteSectionEnd(w);
            std::istringstream iss(bad_oss.str(), std::ios::binary);
            auto loaded = vsag::Index::Load(iss, vsag::LoadParameters());
            REQUIRE_FALSE(loaded.has_value());
            REQUIRE(loaded.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        }

        // Unknown non-critical block + unsupported non-critical version followed by section end
        {
            std::ostringstream bad_oss(std::ios::binary);
            vsag::IOStreamWriter w(bad_oss);
            vsag::StreamHeader::Write(w, meta);
            vsag::WriteStreamingBlock(
                w, 9998U, false, [](vsag::StreamWriter& bw) { bw.Write("abcd", 4); });
            vsag::StreamBlockHeader hdr;
            hdr.tag = static_cast<uint32_t>(vsag::StreamSerializationTag::EXTRA_INFO);
            hdr.block_version = 99U;
            hdr.flags = 0;
            hdr.value_len = 4;
            hdr.payload_checksum = vsag::StreamHeader::CalculateChecksum("abcd");
            vsag::StreamBlockHeader::Write(w, hdr);
            w.Write("abcd", 4);
            vsag::StreamBlockHeader::WriteSectionEnd(w);
            std::istringstream iss(bad_oss.str(), std::ios::binary);
            auto loaded = vsag::Index::Load(iss, vsag::LoadParameters());
            REQUIRE_FALSE(loaded.has_value());
            REQUIRE(loaded.error().type == vsag::ErrorType::READ_ERROR);
        }
    }
}

TEST_CASE("BruteForce WARP multi-vector mode covers EstimateMemory, Remove, and CalcDistanceById",
          "[ut][BruteForce][warp][coverage]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    SECTION("INT8 rejection and invalid config key rejection") {
        vsag::IndexCommonParam common;
        common.dim_ = 4;
        common.metric_ = vsag::MetricType::METRIC_TYPE_IP;
        common.data_type_ = vsag::DataTypes::DATA_TYPE_INT8;
        common.allocator_ = allocator;
        REQUIRE_THROWS_AS(vsag::BruteForce::CheckAndMappingExternalParam(
                              vsag::JsonType::Parse(R"({"_warp_mode":true})"), common),
                          vsag::VsagException);
        REQUIRE_THROWS_AS(
            vsag::BruteForce::CheckAndMappingExternalParam(vsag::JsonType::Parse(R"({})"), common),
            vsag::VsagException);

        common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
        REQUIRE_THROWS_AS(
            vsag::BruteForce::CheckAndMappingExternalParam(
                vsag::JsonType::Parse(R"({"_warp_mode":true,"unknown_key":1})"), common),
            vsag::VsagException);
        REQUIRE_THROWS_AS(vsag::BruteForce::CheckAndMappingExternalParam(
                              vsag::JsonType::Parse(R"({"unknown_key":1})"), common),
                          vsag::VsagException);
    }

    SECTION("WARP Build, EstimateMemory, Remove, CalcDistanceById, and GetVectorByInnerId") {
        vsag::IndexCommonParam common;
        common.dim_ = 4;
        common.metric_ = vsag::MetricType::METRIC_TYPE_IP;
        common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
        common.allocator_ = allocator;
        auto param = vsag::BruteForce::CheckAndMappingExternalParam(
            vsag::JsonType::Parse(R"({"_warp_mode":true,"base_quantization_type":"fp32"})"),
            common);
        auto warp = std::make_shared<vsag::BruteForce>(param, common);
        warp->InitFeatures();
        REQUIRE(warp->GetIndexType() == vsag::IndexType::WARP);
        REQUIRE(warp->GetName() == vsag::INDEX_WARP);
        REQUIRE(warp->EstimateMemory(5) > 0);

        std::vector<float> doc0 = {1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F};
        std::vector<float> doc1 = {0.0F, 0.0F, 1.0F, 0.0F};
        std::vector<vsag::MultiVector> mvs(2);
        mvs[0].len_ = 2;
        mvs[0].vectors_ = doc0.data();
        mvs[1].len_ = 1;
        mvs[1].vectors_ = doc1.data();
        std::vector<int64_t> ids = {10, 20};
        auto ds = vsag::Dataset::Make()
                      ->NumElements(2)
                      ->MultiVectorDim(4)
                      ->Ids(ids.data())
                      ->MultiVectors(mvs.data())
                      ->Owner(false);
        REQUIRE(warp->Build(ds).empty());
        REQUIRE(warp->GetNumElements() == 2);

        // Duplicate add returns failed id
        REQUIRE(warp->Add(ds) == std::vector<int64_t>{10, 20});

        // GetFloat32VectorByInnerId delegates to GetVectorByInnerId in WARP mode.
        float first_token[4] = {0};
        warp->GetFloat32VectorByInnerId(0, first_token);
        REQUIRE(first_token[0] == Catch::Approx(1.0F));

        // Remove only allows MARK_REMOVE.
        REQUIRE_THROWS_AS(warp->Remove({10}, vsag::RemoveMode::FORCE_REMOVE), vsag::VsagException);
        REQUIRE(warp->Remove({10}, vsag::RemoveMode::MARK_REMOVE) == 1);
        REQUIRE(warp->GetNumElements() == 1);

        // CalcDistanceById(DatasetPtr, ...) valid & error cases.
        std::vector<float> qtok = {0.0F, 0.0F, 1.0F, 0.0F};
        vsag::MultiVector qmv;
        qmv.len_ = 1;
        qmv.vectors_ = qtok.data();
        auto qds =
            vsag::Dataset::Make()->NumElements(1)->MultiVectorDim(4)->MultiVectors(&qmv)->Owner(
                false);
        float d = warp->CalcDistanceById(qds, 20);
        REQUIRE(std::isfinite(d));
        REQUIRE_THROWS_AS(warp->CalcDistanceById(qds, 999), vsag::VsagException);
        REQUIRE_THROWS_AS(warp->CalcDistanceById(static_cast<vsag::DatasetPtr>(nullptr), 20),
                          vsag::VsagException);
        REQUIRE_THROWS_AS(warp->CalcDistanceById(qtok.data(), 20), vsag::VsagException);

        auto bad_count = vsag::Dataset::Make()
                             ->NumElements(2)
                             ->MultiVectorDim(4)
                             ->MultiVectors(mvs.data())
                             ->Owner(false);
        REQUIRE_THROWS_AS(warp->CalcDistanceById(bad_count, 20), vsag::VsagException);

        auto bad_dim =
            vsag::Dataset::Make()->NumElements(1)->MultiVectorDim(2)->MultiVectors(&qmv)->Owner(
                false);
        REQUIRE_THROWS_AS(warp->CalcDistanceById(bad_dim, 20), vsag::VsagException);

        vsag::MultiVector empty_mv;
        empty_mv.len_ = 0;
        empty_mv.vectors_ = nullptr;
        auto empty_q = vsag::Dataset::Make()
                           ->NumElements(1)
                           ->MultiVectorDim(4)
                           ->MultiVectors(&empty_mv)
                           ->Owner(false);
        REQUIRE_THROWS_AS(warp->CalcDistanceById(empty_q, 20), vsag::VsagException);
    }
}

TEST_CASE("BruteForce deserialize validates the snapshot dimension",
          "[ut][BruteForce][serialize]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto source = make_bf(allocator, R"({"base_quantization_type":"fp32"})", 5);
    REQUIRE(source->Build(make_bf_dataset(4, 5)).empty());

    std::ostringstream stream(std::ios::binary);
    vsag::IOStreamWriter writer(stream);
    source->Serialize(writer);
    const std::string snapshot = stream.str();

    SECTION("rejects a mismatched constructor dimension before changing the target") {
        auto target = make_bf(allocator, R"({"base_quantization_type":"fp32"})", 4);
        std::istringstream input(snapshot, std::ios::binary);
        vsag::IOStreamReader reader(input);
        REQUIRE_THROWS_AS(target->Deserialize(reader), vsag::VsagException);
        REQUIRE(target->GetNumElements() == 0);

        auto target_data = make_bf_dataset(1, 4);
        REQUIRE(target->Build(target_data).empty());
        REQUIRE(target->CalcDistanceById(target_data->GetFloat32Vectors(), 1) ==
                Catch::Approx(0.0F).margin(1e-5F));

        std::vector<float> query(5, 1.0F);
        auto query_ds = vsag::Dataset::Make()
                            ->NumElements(1)
                            ->Dim(5)
                            ->Float32Vectors(query.data())
                            ->Owner(false);
        REQUIRE_THROWS_AS(target->CalcDistancesById(query_ds, target_data->GetIds(), 1),
                          vsag::VsagException);
    }

    SECTION("accepts a matching constructor dimension") {
        auto target = make_bf(allocator, R"({"base_quantization_type":"fp32"})", 5);
        std::istringstream input(snapshot, std::ios::binary);
        vsag::IOStreamReader reader(input);
        REQUIRE_NOTHROW(target->Deserialize(reader));
        REQUIRE(target->GetNumElements() == 4);
        auto query_data = make_bf_dataset(1, 5);
        REQUIRE(target->CalcDistanceById(query_data->GetFloat32Vectors(), 1) ==
                Catch::Approx(0.0F).margin(1e-5F));
    }
}
