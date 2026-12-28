// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstring>
#include <new>
#include <sstream>

#include "bruteforce_case_matrix.h"
#include "bruteforce_filters.h"
#include "bruteforce_tracking_allocator.h"
#include "storage/streaming_serialization_test_utils.h"

TEST_CASE("BruteForce sparse vectors use exact flat search", "[ft][bruteforce][sparse][pr]") {
    const std::string parameters = GENERATE(
        R"({"dtype":"sparse","metric_type":"ip","dim":4})",
        R"({"dtype":"sparse","metric_type":"ip","dim":4,"index_param":{"base_io_type":"memory_io"}})");
    auto created = vsag::Factory::CreateIndex("brute_force", parameters);
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_ADD_FROM_EMPTY));
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_RANGE_SEARCH));
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER));
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_SEARCH_CONCURRENT));
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID));
    REQUIRE_FALSE(index->CheckFeature(vsag::IndexFeature::NEED_TRAIN));
    REQUIRE_FALSE(index->CheckFeature(vsag::IndexFeature::SUPPORT_UPDATE_VECTOR_CONCURRENT));
    REQUIRE_FALSE(index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS));
    const auto one_vector_memory = index->EstimateMemory(1);
    REQUIRE(one_vector_memory > 0);
    REQUIRE(index->EstimateMemory(2) == one_vector_memory * 2);

    uint32_t ids0[] = {3, 1};
    float vals0[] = {1.0F, 1.0F};
    uint32_t ids1[] = {3};
    float vals1[] = {0.8F};
    uint32_t ids2[] = {1};
    float vals2[] = {0.2F};
    uint32_t ids3[] = {2};
    float vals3[] = {5.0F};
    std::vector<vsag::SparseVector> vectors = {
        {2, ids0, vals0}, {1, ids1, vals1}, {1, ids2, vals2}, {1, ids3, vals3}};
    int64_t labels[] = {10, 11, 12, 13};
    auto base = vsag::Dataset::Make()
                    ->NumElements(4)
                    ->Ids(labels)
                    ->SparseVectors(vectors.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    REQUIRE(index->GetMemoryUsage() > 0);

    vsag::SparseVector empty;
    int64_t empty_label = 14;
    auto appended = vsag::Dataset::Make()
                        ->NumElements(1)
                        ->Ids(&empty_label)
                        ->SparseVectors(&empty)
                        ->Owner(false);
    REQUIRE(index->Add(appended).has_value());

    uint32_t query_ids[] = {1, 3};
    float query_vals[] = {0.5F, 1.0F};
    vsag::SparseVector query_vector{2, query_ids, query_vals};
    auto query = vsag::Dataset::Make()->NumElements(1)->SparseVectors(&query_vector)->Owner(false);

    auto knn = index->KnnSearch(query, 3, R"({"parallelism": 2})");
    REQUIRE(knn.has_value());
    REQUIRE(knn.value()->GetDim() == 3);
    const int64_t expected_ids[] = {10, 11, 12};
    const float expected_distances[] = {-0.5F, 0.2F, 0.9F};
    for (int64_t i = 0; i < 3; ++i) {
        REQUIRE(knn.value()->GetIds()[i] == expected_ids[i]);
        REQUIRE(std::abs(knn.value()->GetDistances()[i] - expected_distances[i]) < 1e-6F);
    }

    auto range = index->RangeSearch(query, 0.9F, R"({"parallelism": 2})");
    REQUIRE(range.has_value());
    REQUIRE(range.value()->GetDim() == 3);

    auto filtered = index->KnnSearch(query, 3, "{}", std::make_shared<fixtures::EvenIdFilter>());
    REQUIRE(filtered.has_value());
    REQUIRE(filtered.value()->GetIds()[0] == 10);
    REQUIRE(filtered.value()->GetIds()[1] == 12);

    auto distance = index->CalcDistanceById(query, 11);
    REQUIRE(distance.has_value());
    REQUIRE(std::abs(distance.value() - 0.2F) < 1e-6F);
    int64_t distance_ids[] = {10, 13, -1};
    auto distances = index->CalcDistancesById(query, distance_ids, 3);
    REQUIRE(distances.has_value());
    REQUIRE(std::abs(distances.value()->GetDistances()[0] + 0.5F) < 1e-6F);
    REQUIRE(std::abs(distances.value()->GetDistances()[1] - 1.0F) < 1e-6F);
    REQUIRE_FALSE(distances.value()->GetValids()[2]);

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto copy = vsag::Factory::CreateIndex("brute_force", parameters);
    REQUIRE(copy.has_value());
    REQUIRE(copy.value()->Deserialize(binary.value()).has_value());
    auto copied = copy.value()->KnnSearch(query, 2, "{}");
    REQUIRE(copied.has_value());
    REQUIRE(copied.value()->GetIds()[0] == 10);
    REQUIRE_FALSE(copy.value()->Remove(10, vsag::RemoveMode::FORCE_REMOVE).has_value());

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    stream.seekg(0, std::ios::beg);
    auto restored = vsag::Index::Load(stream, R"({"load":{"base_codes":"memory"}})");
    REQUIRE(restored.has_value());
    REQUIRE(restored.value()->CheckFeature(vsag::IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER));
    REQUIRE(restored.value()->CheckFeature(vsag::IndexFeature::SUPPORT_SEARCH_CONCURRENT));
    REQUIRE_FALSE(
        restored.value()->CheckFeature(vsag::IndexFeature::SUPPORT_UPDATE_VECTOR_CONCURRENT));
    REQUIRE_FALSE(
        restored.value()->CheckFeature(vsag::IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS));
    auto restored_result = restored.value()->KnnSearch(query, 2, "{}");
    REQUIRE(restored_result.has_value());
    REQUIRE(restored_result.value()->GetIds()[0] == 10);
    REQUIRE(restored_result.value()->GetIds()[1] == 11);
    REQUIRE_FALSE(restored.value()->Remove(10, vsag::RemoveMode::FORCE_REMOVE).has_value());

    REQUIRE(index->Remove(10, vsag::RemoveMode::MARK_REMOVE).has_value());
    auto after_remove = index->KnnSearch(query, 1, "{}");
    REQUIRE(after_remove.has_value());
    REQUIRE(after_remove.value()->GetIds()[0] == 11);
    auto verify_removed = [&](const vsag::IndexPtr& loaded) {
        REQUIRE(loaded->GetNumElements() == index->GetNumElements());
        auto hits = loaded->KnnSearch(query, 1, "{}");
        REQUIRE(hits.has_value());
        REQUIRE(hits.value()->GetDim() == 1);
        REQUIRE(hits.value()->GetIds()[0] == 11);
    };
    auto cloned = index->Clone();
    REQUIRE(cloned.has_value());
    verify_removed(cloned.value());
    auto snapshot = index->Serialize();
    REQUIRE(snapshot.has_value());
    auto from_binary = vsag::Factory::CreateIndex("brute_force", parameters);
    REQUIRE(from_binary.has_value());
    REQUIRE(from_binary.value()->Deserialize(snapshot.value()).has_value());
    verify_removed(from_binary.value());
    std::stringstream removed_stream;
    REQUIRE(index->SerializeStreaming(removed_stream).has_value());
    removed_stream.seekg(0);
    auto from_stream = vsag::Index::Load(removed_stream, R"({"load":{"base_codes":"memory"}})");
    REQUIRE(from_stream.has_value());
    verify_removed(from_stream.value());
    REQUIRE_FALSE(index->Remove(11, vsag::RemoveMode::FORCE_REMOVE).has_value());
    REQUIRE_FALSE(index->UpdateVector(11, query).has_value());
}

TEST_CASE("BruteForce sparse streaming preserves extra info and filtering",
          "[ft][bruteforce][sparse][pr]") {
    class KeepByExtraInfo : public vsag::Filter {
    public:
        bool
        CheckValid(int64_t /*label*/) const override {
            return true;
        }
        bool
        CheckValid(const char* bytes) const override {
            return bytes[0] == 'k';
        }
    };
    const std::string config =
        R"({"dtype":"sparse","metric_type":"ip","dim":4,"extra_info_size":2})";
    auto created = vsag::Factory::CreateIndex("brute_force", config);
    REQUIRE(created.has_value());
    auto index = created.value();
    uint32_t term = 1;
    float weights[] = {2.0F, 1.0F};
    vsag::SparseVector rows[] = {{1, &term, weights}, {1, &term, weights + 1}};
    int64_t ids[] = {10, 20};
    const char payload[] = {'x', '1', 'k', '2'};
    auto base = vsag::Dataset::Make()
                    ->NumElements(2)
                    ->Ids(ids)
                    ->SparseVectors(rows)
                    ->ExtraInfoSize(2)
                    ->ExtraInfos(payload)
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make()->NumElements(1)->SparseVectors(rows)->Owner(false);
    auto verify = [&](const vsag::IndexPtr& target) {
        char bytes[sizeof(payload)]{};
        REQUIRE(target->GetExtraInfoByIds(ids, 2, bytes).has_value());
        REQUIRE(std::memcmp(bytes, payload, sizeof(payload)) == 0);
        // The label predicate accepts both rows. Only the byte predicate excludes the best match.
        auto hits = target->KnnSearch(
            query, 2, R"({"use_extra_info_filter":true})", std::make_shared<KeepByExtraInfo>());
        REQUIRE(hits.has_value());
        REQUIRE(hits.value()->GetDim() == 1);
        REQUIRE(hits.value()->GetIds()[0] == 20);
    };
    verify(index);
    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto loaded = vsag::Index::Load(stream, R"({"load":{"base_codes":"memory"}})");
    REQUIRE(loaded.has_value());
    verify(loaded.value());

    auto restored = vsag::Factory::CreateIndex("brute_force", config).value();
    std::istringstream snapshot(stream.str());
    REQUIRE(restored->DeserializeStreaming(snapshot).has_value());
    verify(restored);

    auto mismatch = vsag::Factory::CreateIndex(
        "brute_force", R"({"dtype":"sparse","metric_type":"ip","dim":4,"extra_info_size":1})");
    REQUIRE(mismatch.has_value());
    std::istringstream wrong_width(stream.str());
    REQUIRE_FALSE(mismatch.value()->DeserializeStreaming(wrong_width).has_value());

    const auto tag = vsag::StreamSerializationTag::EXTRA_INFO;
    auto bytes = stream.str();
    std::istringstream missing(vsag::test::EraseStreamingBlock(bytes, tag));
    REQUIRE_FALSE(vsag::Index::Load(missing, vsag::LoadParameters()).has_value());
    const auto block = vsag::test::FindStreamingBlock(bytes, tag);
    bytes.insert(block.header_offset,
                 bytes.substr(block.header_offset, block.end_offset() - block.header_offset));
    std::istringstream duplicate(bytes);
    REQUIRE_FALSE(vsag::Index::Load(duplicate, vsag::LoadParameters()).has_value());
}

TEST_CASE("BruteForce sparse mark removal works with attribute filtering",
          "[ft][bruteforce][sparse][filter_search][pr]") {
    const std::string parameters = R"({
        "dtype": "sparse",
        "metric_type": "ip",
        "dim": 4,
        "index_param": {
            "use_attribute_filter": true
        }
    })";
    auto created = vsag::Factory::CreateIndex("brute_force", parameters);
    REQUIRE(created.has_value());
    auto index = created.value();

    uint32_t ids0[] = {1, 3};
    float vals0[] = {1.0F, 1.0F};
    uint32_t ids1[] = {3};
    float vals1[] = {0.8F};
    uint32_t ids2[] = {1};
    float vals2[] = {0.2F};
    std::vector<vsag::SparseVector> vectors = {
        {2, ids0, vals0}, {1, ids1, vals1}, {1, ids2, vals2}};
    int64_t labels[] = {10, 11, 12};
    std::vector<vsag::AttributeSet> attribute_sets(3);
    std::vector<vsag::AttributeValue<std::string>> attributes(3);
    for (uint64_t i = 0; i < attributes.size(); ++i) {
        attributes[i].name_ = "group";
        attributes[i].GetValue() = {i < 2 ? "allowed" : "excluded"};
        attribute_sets[i].attrs_.push_back(&attributes[i]);
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(3)
                    ->Ids(labels)
                    ->SparseVectors(vectors.data())
                    ->AttributeSets(attribute_sets.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    uint32_t query_ids[] = {1, 3};
    float query_vals[] = {0.5F, 1.0F};
    vsag::SparseVector query_vector{2, query_ids, query_vals};
    auto query = vsag::Dataset::Make()->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    request.params_str_ = "{}";
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "allowed", "|"))";

    auto before_remove = index->SearchWithRequest(request);
    REQUIRE(before_remove.has_value());
    REQUIRE(before_remove.value()->GetDim() == 2);
    REQUIRE(before_remove.value()->GetIds()[0] == 10);
    REQUIRE(before_remove.value()->GetIds()[1] == 11);

    REQUIRE(index->Remove(10, vsag::RemoveMode::MARK_REMOVE).has_value());
    auto after_remove = index->SearchWithRequest(request);
    REQUIRE(after_remove.has_value());
    REQUIRE(after_remove.value()->GetDim() == 1);
    REQUIRE(after_remove.value()->GetIds()[0] == 11);
    REQUIRE_FALSE(index->Remove(11, vsag::RemoveMode::FORCE_REMOVE).has_value());
}

TEST_CASE("BruteForce sparse failed row can be retried", "[ft][bruteforce][sparse][pr]") {
    class RowAllocator : public TrackingAllocator {
    public:
        void*
        Allocate(uint64_t size) override {
            // Target the encoded four-term row, leaving label and index allocations alone.
            if (reject_row && size == sizeof(uint32_t) + 4 * (sizeof(uint32_t) + sizeof(float))) {
                return nullptr;
            }
            return TrackingAllocator::Allocate(size);
        }
        bool reject_row{false};
    } allocator;
    const std::string config = GENERATE(
        R"({"dtype":"sparse","metric_type":"ip","dim":4})",
        R"({"dtype":"sparse","metric_type":"ip","dim":4,"index_param":{"base_io_type":"memory_io"}})");
    auto created = vsag::Factory::CreateIndex("brute_force", config, &allocator);
    REQUIRE(created.has_value());
    auto index = created.value();
    uint32_t terms[] = {1, 2, 3, 4};
    float weights[] = {1, 1, 1, 1};
    vsag::SparseVector vectors[] = {{1, terms, weights}, {4, terms, weights}};
    int64_t labels[] = {10, 20};
    const auto row = [&](int i) {
        return vsag::Dataset::Make()
            ->NumElements(1)
            ->Ids(labels + i)
            ->SparseVectors(vectors + i)
            ->Owner(false);
    };
    REQUIRE(index->Build(row(0)).has_value());
    allocator.reject_row = true;
    const auto failed = index->Add(row(1));
    allocator.reject_row = false;
    REQUIRE_FALSE(failed.has_value());
    REQUIRE(failed.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
    REQUIRE(index->GetNumElements() == 1);
    REQUIRE_FALSE(index->CheckIdExist(20));
    auto before = index->KnnSearch(row(1), 2, "{}");
    REQUIRE(before.has_value());
    REQUIRE(before.value()->GetDim() == 1);
    REQUIRE(before.value()->GetIds()[0] == 10);
    auto retried = index->Add(row(1));
    REQUIRE(retried.has_value());
    REQUIRE(retried.value().empty());
    REQUIRE(index->GetNumElements() == 2);
    auto after = index->KnnSearch(row(1), 2, "{}");
    REQUIRE(after.has_value());
    REQUIRE(after.value()->GetDim() == 2);
    REQUIRE(after.value()->GetIds()[0] == 20);
}

TEST_CASE("BruteForce sparse failed publication leaves no row metadata",
          "[ft][bruteforce][sparse][pr]") {
    struct PublicationAllocator : TrackingAllocator {
        bool reject_next{false};
        void*
        Allocate(uint64_t size) override {
            if (reject_next) {
                reject_next = false;
                return nullptr;
            }
            return TrackingAllocator::Allocate(size);
        }
    } allocator;
    struct FailingAttribute : vsag::AttributeValue<std::string> {
        PublicationAllocator* allocator{nullptr};
        vsag::AttrValueType
        GetValueType() const override {
            if (allocator == nullptr) {
                throw std::bad_alloc();
            }
            // This existing field has no values. The next allocation publishes label -1.
            allocator->reject_next = true;
            return vsag::AttrValueType::STRING;
        }
    } fail;
    fail.name_ = "group";
    const bool fail_label = GENERATE(false, true);
    if (fail_label) {
        fail.allocator = &allocator;
    }
    const std::string config = R"({"dtype":"sparse","metric_type":"ip","dim":4,
        "extra_info_size":1,"index_param":{"use_attribute_filter":true}})";
    auto index = vsag::Factory::CreateIndex("brute_force", config, &allocator).value();
    uint32_t term = 1;
    float weight = 2;
    vsag::SparseVector vector{1, &term, &weight};
    int64_t ids[] = {10, -1, 30};
    const char payload[] = {'a', 'b', 'c'};
    vsag::AttributeValue<std::string> group;
    group.name_ = "group";
    vsag::AttributeSet attrs;
    attrs.attrs_ = {&group};
    auto row = [&](int i) {
        return vsag::Dataset::Make()
            ->NumElements(1)
            ->SparseVectors(&vector)
            ->Ids(ids + i)
            ->ExtraInfos(payload + i)
            ->ExtraInfoSize(1)
            ->AttributeSets(&attrs)
            ->Owner(false);
    };
    group.GetValue() = {"original"};
    REQUIRE(index->Build(row(0)).has_value());
    group.GetValue() = {"rejected"};
    attrs.attrs_.push_back(&fail);
    const auto result = index->Add(row(1));
    REQUIRE_FALSE(allocator.reject_next);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
    REQUIRE(index->GetNumElements() == 1);
    REQUIRE_FALSE(index->CheckIdExist(-1));
    attrs.attrs_.pop_back();
    SECTION("snapshot before slot reuse") {
        std::stringstream stream;
        REQUIRE(index->SerializeStreaming(stream).has_value());
        auto loaded = vsag::Index::Load(stream, R"({"load":{"base_codes":"memory"}})");
        REQUIRE(loaded.has_value());
        index = loaded.value();
        REQUIRE(index->GetNumElements() == 1);
        REQUIRE_FALSE(index->CheckIdExist(-1));
    }
    SECTION("reuse directly") {
        REQUIRE(index->CheckIdExist(10));
    }
    group.GetValue() = {"replacement"};
    REQUIRE(index->Add(row(2)).value().empty());
    char restored = 0;
    REQUIRE(index->GetExtraInfoByIds(ids + 2, 1, &restored).has_value());
    REQUIRE(restored == 'c');
    vsag::SearchRequest request;
    request.query_ = row(0);
    request.topk_ = 2;
    request.params_str_ = "{}";
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "rejected", "|"))";
    auto rejected = index->SearchWithRequest(request);
    REQUIRE(rejected.has_value());
    REQUIRE(rejected.value()->GetDim() == 0);
    request.attribute_filter_str_ = R"(multi_in(group, "replacement", "|"))";
    auto replacement = index->SearchWithRequest(request);
    REQUIRE(replacement.has_value());
    REQUIRE(replacement.value()->GetDim() == 1);
    REQUIRE(replacement.value()->GetIds()[0] == 30);
}

TEST_CASE("BruteForce sparse parameter and vector validation", "[ft][bruteforce][sparse][pr]") {
    for (const auto* backend : {"reader_io", "buffer_io", "mmap_io", "async_io", "uring_io"}) {
        CAPTURE(backend);
        const auto config =
            std::string(
                R"({"dtype":"sparse","metric_type":"ip","dim":4,"index_param":{"base_io_type":")") +
            backend + R"("}})";
        REQUIRE_FALSE(vsag::Factory::CreateIndex("brute_force", config).has_value());
    }
    auto l2 = vsag::Factory::CreateIndex("brute_force",
                                         R"({"dtype":"sparse","metric_type":"l2","dim":4})");
    REQUIRE_FALSE(l2.has_value());

    auto dense_quantization =
        vsag::Factory::CreateIndex("brute_force",
                                   R"({"dtype":"sparse","metric_type":"ip","dim":4,
             "index_param":{"base_quantization_type":"fp32"}})");
    REQUIRE_FALSE(dense_quantization.has_value());

    auto created = vsag::Factory::CreateIndex("brute_force",
                                              R"({"dtype":"sparse","metric_type":"ip","dim":1})");
    REQUIRE(created.has_value());
    auto index = created.value();
    uint32_t term_ids[] = {0, 1};
    float term_values[] = {1.0F, 1.0F};
    vsag::SparseVector too_long{2, term_ids, term_values};
    int64_t label = 1;
    auto invalid_base =
        vsag::Dataset::Make()->NumElements(1)->Ids(&label)->SparseVectors(&too_long)->Owner(false);
    REQUIRE_FALSE(index->Build(invalid_base).has_value());

    vsag::SparseVector valid{1, term_ids, term_values};
    auto no_ids = vsag::Dataset::Make()->NumElements(1)->SparseVectors(&valid)->Owner(false);
    REQUIRE_FALSE(index->Build(no_ids).has_value());
    REQUIRE_FALSE(index->Add(no_ids).has_value());
    REQUIRE(index->GetNumElements() == 0);
    auto valid_base =
        vsag::Dataset::Make()->NumElements(1)->Ids(&label)->SparseVectors(&valid)->Owner(false);
    REQUIRE(index->Build(valid_base).has_value());

    vsag::SparseVector missing_values{1, term_ids, nullptr};
    auto invalid_query =
        vsag::Dataset::Make()->NumElements(1)->SparseVectors(&missing_values)->Owner(false);
    REQUIRE_FALSE(index->KnnSearch(invalid_query, 1, "{}").has_value());
}
