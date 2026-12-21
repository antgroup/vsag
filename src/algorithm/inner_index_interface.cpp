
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

#include "inner_index_interface.h"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>

#include "algorithm/bruteforce/bruteforce.h"
#include "algorithm/hgraph/hgraph.h"
#include "analyzer/analyzer.h"
#include "impl/filter/filter_headers.h"
#include "impl/label_table/label_table.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "index_common_param.h"
#include "index_detail_data.h"
#include "index_feature_list.h"
#include "inner_string_params.h"
#include "simd/bf16_simd.h"
#include "storage/empty_index_binary_set.h"
#include "storage/serialization.h"
#include "storage/tlv_section.h"
#include "utils/half_input.h"
#include "utils/slow_task_timer.h"
#include "utils/util_functions.h"
#include "vsag/allocator.h"

namespace vsag {

const float*
InnerIndexInterface::fused_float_input(const void* data,
                                       uint64_t count,
                                       Vector<float>& scratch) const {
    if (data_type_ != DataTypes::DATA_TYPE_FP16 and data_type_ != DataTypes::DATA_TYPE_BF16) {
        return static_cast<const float*>(data);
    }
    const auto input_error = [this](const char* reason) {
        const auto index = GetIndexType() == IndexType::HGRAPH ? "HGraph" : GetName();
        return fmt::format("fused {} {}", index, reason);
    };
    CHECK_ARGUMENT(dim_ > 0, input_error("input dimension must be positive"));
    if (data == nullptr and count != 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            input_error("half input must not be null"));
    }
    const auto dim = static_cast<uint64_t>(dim_);
    CHECK_ARGUMENT(count <= std::numeric_limits<uint64_t>::max() / dim,
                   input_error("input element count overflows"));
    const auto size = count * dim;
    CHECK_ARGUMENT(size <= std::numeric_limits<size_t>::max() / sizeof(float),
                   input_error("converted input size overflows"));
    scratch.resize(size);
    const auto* half = static_cast<const uint16_t*>(data);
    for (uint64_t i = 0; i < size; ++i) {
        scratch[i] = data_type_ == DataTypes::DATA_TYPE_FP16 ? half_input::FP16ToFloat(half[i])
                                                             : generic::BF16ToFloat(half[i]);
    }
    return scratch.data();
}

namespace {

void
read_streaming_section_end(StreamReader& reader) {
    auto block_header = StreamBlockHeader::Read(reader);
    if (!block_header.IsSectionEnd()) {
        throw VsagException(ErrorType::INVALID_BINARY,
                            "streaming serialization empty index missing section end");
    }
}

}  // namespace

InnerIndexInterface::InnerIndexInterface(const InnerIndexParameterPtr& index_param,
                                         const IndexCommonParam& common_param)
    : allocator_(common_param.allocator_.get()),
      create_param_ptr_(index_param),
      dim_(common_param.dim_),
      metric_(common_param.metric_),
      data_type_(common_param.data_type_),
      build_thread_count_(index_param->build_thread_count),
      use_attribute_filter_(index_param->use_attribute_filter),
      train_sample_count_(index_param->train_sample_count),
      use_reorder_(index_param->use_reorder) {
    this->label_table_ =
        std::make_shared<LabelTable>(allocator_, true, false, index_param->label_remap_type);
    this->index_feature_list_ = std::make_unique<IndexFeatureList>();
    this->index_feature_list_->SetFeature(SUPPORT_EXPORT_IDS);
    // Every index is analyzable: indexes without a dedicated analyzer fall back to
    // BasicIndexAnalyzer (counts, latency and skipped analyze file options).
    this->index_feature_list_->SetFeature(SUPPORT_GET_STATS);
    this->index_feature_list_->SetFeature(SUPPORT_ANALYZE_INDEX_BY_SEARCH);
    this->extra_info_size_ = common_param.extra_info_size_;
    if (this->extra_info_size_ > 0) {
        this->extra_infos_ =
            ExtraInfoInterface::MakeInstance(index_param->extra_info_param, common_param);
    }

    this->thread_pool_ = common_param.thread_pool_;
    this->search_resources_ = common_param.search_resources_;
    if (this->build_thread_count_ > 1 and this->thread_pool_ == nullptr) {
        this->thread_pool_ = SafeThreadPool::FactoryDefaultThreadPool();
        this->thread_pool_->SetPoolSize(build_thread_count_);
    }

    if (this->use_attribute_filter_) {
        this->attr_filter_index_ = AttributeInvertedInterface::MakeInstance(
            allocator_, index_param->attr_inverted_interface_param);
        this->has_attribute_ = true;
    }
}

InnerIndexInterface::~InnerIndexInterface() = default;

AnalyzerBasePtr
InnerIndexInterface::CreateAnalyzer(const AnalyzerParam& param) const {
    return std::make_shared<BasicIndexAnalyzer>(this, param);
}

std::string
InnerIndexInterface::GetStats() const {
    AnalyzerParam param(allocator_);
    return CreateAnalyzer(param)->GetStats().Dump(4);
}

std::string
InnerIndexInterface::AnalyzeIndexBySearch(const SearchRequest& request) {
    AnalyzerParam param(allocator_);
    param.topk = request.topk_;
    param.search_params = request.params_str_;
    return CreateAnalyzer(param)->AnalyzeIndexBySearch(request).Dump(4);
}

std::vector<int64_t>
InnerIndexInterface::Build(const DatasetPtr& base) {
    return this->Add(base);
}

bool
InnerIndexInterface::UpdateId(int64_t old_id, int64_t new_id) {
    if (old_id == new_id) {
        return true;
    }

    std::scoped_lock label_lock(this->label_lookup_mutex_);
    if (this->label_table_) {
        this->label_table_->UpdateLabel(old_id, new_id);
    } else {
        throw VsagException(ErrorType::INDEX_EMPTY, "label_table is empty");
    }

    return true;
}

DatasetPtr
InnerIndexInterface::KnnSearch(const DatasetPtr& query,
                               int64_t k,
                               const std::string& parameters,
                               const std::function<bool(int64_t)>& filter) const {
    FilterPtr filter_ptr = nullptr;
    if (filter != nullptr) {
        filter_ptr = std::make_shared<BlackListFilter>(filter);
    }

    return this->KnnSearch(query, k, parameters, filter_ptr);
}

DatasetPtr
InnerIndexInterface::KnnSearch(const DatasetPtr& query,
                               int64_t k,
                               const std::string& parameters,
                               const BitsetPtr& invalid) const {
    FilterPtr filter_ptr = nullptr;
    if (invalid != nullptr) {
        filter_ptr = std::make_shared<BlackListFilter>(
            invalid, this->label_table_ == nullptr ? 0 : this->label_table_->GetTotalCount());
    }
    return this->KnnSearch(query, k, parameters, filter_ptr);
}

DatasetPtr
InnerIndexInterface::RangeSearch(const DatasetPtr& query,
                                 float radius,
                                 const std::string& parameters,
                                 const BitsetPtr& invalid,
                                 int64_t limited_size) const {
    FilterPtr filter_ptr = nullptr;
    if (invalid != nullptr) {
        filter_ptr = std::make_shared<BlackListFilter>(invalid);
    }
    return this->RangeSearch(query, radius, parameters, filter_ptr, limited_size);
}

DatasetPtr
InnerIndexInterface::RangeSearch(const DatasetPtr& query,
                                 float radius,
                                 const std::string& parameters,
                                 const std::function<bool(int64_t)>& filter,
                                 int64_t limited_size) const {
    FilterPtr filter_ptr = nullptr;
    if (filter != nullptr) {
        filter_ptr = std::make_shared<BlackListFilter>(filter);
    }
    return this->RangeSearch(query, radius, parameters, filter_ptr, limited_size);
}

BinarySet
InnerIndexInterface::Serialize() const {
    std::string time_record_name = this->GetName() + " Serialize";
    SlowTaskTimer t(time_record_name);

    uint64_t num_bytes = this->CalSerializeSize();
    // TODO(LHT): use try catch

    std::shared_ptr<int8_t[]> bin(new int8_t[num_bytes]);
    auto* buffer = reinterpret_cast<char*>(const_cast<int8_t*>(bin.get()));
    BufferStreamWriter writer(buffer);
    this->Serialize(writer);
    Binary b{
        .data = bin,
        .size = num_bytes,
    };
    BinarySet bs;
    bs.Set(this->GetName(), b);

    return bs;
}

void
InnerIndexInterface::Serialize(const WriteFuncType& write_func) const {
    std::string time_record_name = this->GetName() + " Serialize";
    SlowTaskTimer t(time_record_name);

    WriteFuncStreamWriter writer(write_func, 0);
    this->Serialize(writer);
}

void
InnerIndexInterface::Deserialize(const BinarySet& binary_set) {
    std::string time_record_name = this->GetName() + " Deserialize";
    SlowTaskTimer t(time_record_name);

    // new version serialization will contains the META_KEY
    if (binary_set.Contains(SERIAL_META_KEY)) {
        logger::debug("parse with new version format");
        auto metadata = std::make_shared<Metadata>(binary_set.Get(SERIAL_META_KEY));

        if (metadata->EmptyIndex()) {
            return;
        }
    } else {
        logger::debug("parse with v0.11 version format");

        // check if binary set is an empty index
        if (binary_set.Contains(BLANK_INDEX)) {
            return;
        }
    }

    const auto index_name = this->GetName();
    if (not binary_set.Contains(index_name)) {
        throw VsagException(ErrorType::READ_ERROR, "missing binary data for index: ", index_name);
    }

    Binary b = binary_set.Get(index_name);
    if (b.size > 0 && b.data == nullptr) {
        throw VsagException(ErrorType::READ_ERROR, "null binary data for index: ", index_name);
    }

    const auto* binary_data = b.data.get();
    using PointerDiffLimit = std::make_unsigned_t<std::ptrdiff_t>;
    const auto max_pointer_offset =
        static_cast<PointerDiffLimit>(std::numeric_limits<std::ptrdiff_t>::max());

    auto func = [&](uint64_t offset, uint64_t len, void* dest) -> void {
        // logger::debug("read offset {} len {}", offset, len);
        if (len == 0) {
            return;
        }
        if (dest == nullptr) {
            throw VsagException(
                ErrorType::READ_ERROR, "null read destination for index: ", index_name);
        }
        if (b.data == nullptr || offset > b.size || len > b.size - offset) {
            throw VsagException(
                ErrorType::READ_ERROR, "binary read out of range for index: ", index_name);
        }
        if (len > std::numeric_limits<size_t>::max()) {
            throw VsagException(
                ErrorType::READ_ERROR, "binary read too large for index: ", index_name);
        }
        const auto copy_len = static_cast<size_t>(len);
        // Pointer arithmetic uses ptrdiff_t offsets, so validate representability first.
        if (offset > max_pointer_offset || len > max_pointer_offset ||
            len > max_pointer_offset - offset) {
            throw VsagException(
                ErrorType::READ_ERROR, "binary read offset too large for index: ", index_name);
        }
        const auto copy_offset = static_cast<std::ptrdiff_t>(offset);
        std::memcpy(dest, binary_data + copy_offset, copy_len);
    };

    try {
        uint64_t cursor = 0;
        auto reader = ReadFuncStreamReader(func, cursor, b.size);
        this->Deserialize(reader);
    } catch (const std::runtime_error& e) {
        throw VsagException(ErrorType::READ_ERROR, "failed to Deserialize: ", e.what());
    }
}

void
InnerIndexInterface::Deserialize(const ReaderSet& reader_set) {
    std::string time_record_name = this->GetName() + " Deserialize";
    SlowTaskTimer t(time_record_name);
    if (reader_set.Contains(SERIAL_META_KEY)) {
        logger::debug("parse with new version format");
        const auto& meta_reader = reader_set.Get(SERIAL_META_KEY);
        if (!meta_reader) {
            throw VsagException(
                ErrorType::INVALID_BINARY, "missing or null meta_reader for ", this->GetName());
        }
        uint64_t size = meta_reader->Size();
        Binary binary{.data = std::shared_ptr<int8_t[]>(new int8_t[size]), .size = size};
        meta_reader->Read(0, size, binary.data.get());
        auto metadata = std::make_shared<Metadata>(binary);
        if (metadata->EmptyIndex()) {
            return;
        }
    } else {
        logger::debug("parse with v0.14 version format");
        // check if binary set is an empty index
        if (reader_set.Contains(BLANK_INDEX)) {
            return;
        }
    }

    try {
        auto index_reader = reader_set.Get(this->GetName());
        if (!index_reader) {
            throw VsagException(
                ErrorType::INVALID_BINARY, "missing or null index_reader for ", this->GetName());
        }
        auto func = [&](uint64_t offset, uint64_t len, void* dest) -> void {
            index_reader->Read(offset, len, dest);
        };
        uint64_t cursor = 0;
        auto reader = ReadFuncStreamReader(func, cursor, index_reader->Size());
        this->Deserialize(reader);
        this->SetIO(index_reader);
        return;
    } catch (const std::bad_alloc& e) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "failed to Deserialize: ", e.what());
    }
}

bool
InnerIndexInterface::CheckFeature(IndexFeature feature) const {
    return this->index_feature_list_->CheckFeature(feature);
}

bool
InnerIndexInterface::CheckIdExist(int64_t id) const {
    return this->label_table_->CheckLabel(id);
}

void
InnerIndexInterface::Serialize(std::ostream& out_stream) const {
    std::string time_record_name = this->GetName() + " Serialize";
    SlowTaskTimer t(time_record_name);
    IOStreamWriter writer(out_stream);
    this->Serialize(writer);
}

void
InnerIndexInterface::SerializeStreaming(std::ostream& out_stream) const {
    std::string time_record_name = this->GetName() + " Streaming Serialize";
    SlowTaskTimer t(time_record_name);

    IOStreamWriter writer(out_stream);
    auto metadata = this->collect_streaming_header();
    StreamHeader::Write(writer, metadata);
    if (!metadata->EmptyIndex()) {
        this->serialize_streaming_body(writer);
    }
    StreamBlockHeader::WriteSectionEnd(writer);
}

void
InnerIndexInterface::Deserialize(std::istream& in_stream) {
    std::string time_record_name = this->GetName() + " Deserialize";
    SlowTaskTimer t(time_record_name);
    try {
        IOStreamReader reader(in_stream);

        uint64_t magic = 0;
        if (reader.Length() >= sizeof(magic)) {
            const auto cursor = reader.GetCursor();
            StreamReader::ReadObj(reader, magic);
            reader.Seek(cursor);
            CHECK_ARGUMENT(magic != 0x4C415A59494E4458ULL, "lazy envelope requires a lazy index");
        }
        auto footer = Footer::Parse(reader);
        if (footer != nullptr) {
            auto metadata = footer->GetMetadata();
            if (metadata->EmptyIndex()) {
                return;
            }
        }
        this->Deserialize(reader);
        return;
    } catch (const std::bad_alloc& e) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "failed to Deserialize: ", e.what());
    }
}

void
InnerIndexInterface::DeserializeStreaming(std::istream& in_stream) {
    std::string time_record_name = this->GetName() + " Streaming Deserialize";
    SlowTaskTimer t(time_record_name);
    try {
        ForwardStreamReader reader(in_stream);
        auto metadata = StreamHeader::Read(reader);
        if (metadata->EmptyIndex()) {
            read_streaming_section_end(reader);
            return;
        }
        this->deserialize_streaming_body(reader, metadata);
    } catch (const std::bad_alloc& e) {
        throw VsagException(
            ErrorType::NO_ENOUGH_MEMORY, "failed to streaming deserialize: ", e.what());
    }
}

void
InnerIndexInterface::LoadStreamingBody(StreamReader& reader,
                                       const MetadataPtr& metadata,
                                       const LoadParameters& parameters) {
    std::string time_record_name = this->GetName() + " Streaming Load";
    SlowTaskTimer t(time_record_name);
    try {
        if (metadata->EmptyIndex()) {
            read_streaming_section_end(reader);
            return;
        }
        this->load_streaming_body(reader, metadata, parameters);
    } catch (const std::bad_alloc& e) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "failed to streaming load: ", e.what());
    }
}

MetadataPtr
InnerIndexInterface::collect_streaming_header() const {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        "Index doesn't support collecting streaming serialization header");
}

void
InnerIndexInterface::serialize_streaming_body(StreamWriter& writer) const {
    (void)writer;
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        "Index doesn't support streaming serialization body");
}

void
InnerIndexInterface::deserialize_streaming_body(StreamReader& reader, const MetadataPtr& metadata) {
    (void)reader;
    (void)metadata;
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        "Index doesn't support streaming deserialization body");
}

void
InnerIndexInterface::load_streaming_body(StreamReader& reader,
                                         const MetadataPtr& metadata,
                                         const LoadParameters& parameters) {
    (void)reader;
    (void)metadata;
    (void)parameters;
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        "Index doesn't support streaming load body");
}

uint64_t
InnerIndexInterface::CalSerializeSize() const {
    CountingStreamWriter writer;
    this->Serialize(writer);
    return writer.GetCursor();
}

DatasetPtr
InnerIndexInterface::CalcDistancesById(const float* query,
                                       const int64_t* ids,
                                       int64_t count,
                                       bool calculate_precise_distance,
                                       int64_t topk) const {
    CHECK_ARGUMENT(count >= 0, "CalcDistancesById count must be non-negative");
    const bool invalid_topk = topk != -1 && topk <= 0;
    CHECK_ARGUMENT(not invalid_topk, "CalcDistancesById topk must be -1 or positive");
    if (count > 0) {
        CHECK_ARGUMENT(query != nullptr, "CalcDistancesById query must not be null");
        CHECK_ARGUMENT(ids != nullptr, "CalcDistancesById ids must not be null");
    }
    const int64_t result_count = (topk == -1) ? count : std::min(topk, count);
    auto result = Dataset::Make();
    result->NumElements(1)->Dim(result_count)->Owner(true, allocator_);
    if (count == 0) {
        return result;
    }
    auto release_distance_buffer = [this](float* ptr) { allocator_->Deallocate(ptr); };
    std::unique_ptr<float, decltype(release_distance_buffer)> all_distances_guard(
        static_cast<float*>(allocator_->Allocate(sizeof(float) * count)), release_distance_buffer);
    auto* all_distances = all_distances_guard.get();
    if (all_distances == nullptr) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "failed to allocate distance buffer");
    }
    auto calc_fn = [this, query, calculate_precise_distance](int64_t id) -> float {
        return this->CalcDistanceById(query, id, calculate_precise_distance);
    };
    std::vector<bool> validity;
    this->compute_distances_for_ids(calc_fn, ids, count, all_distances, &validity);
    if (topk == -1) {
        AttachValids(result, validity, allocator_);
        result->Distances(all_distances_guard.release());
        return result;
    }
    return ApplyTopkWithValidity(all_distances, ids, count, 1, topk, validity, allocator_);
}

DatasetPtr
InnerIndexInterface::CalcDistancesById(const DatasetPtr& query,
                                       const int64_t* ids,
                                       int64_t count,
                                       bool calculate_precise_distance,
                                       int64_t topk) const {
    CHECK_ARGUMENT(query != nullptr, "CalcDistancesById query must not be null");
    CHECK_ARGUMENT(count >= 0, "CalcDistancesById count must be non-negative");
    const bool invalid_topk = topk != -1 && topk <= 0;
    CHECK_ARGUMENT(not invalid_topk, "CalcDistancesById topk must be -1 or positive");
    if (count > 0) {
        CHECK_ARGUMENT(ids != nullptr, "CalcDistancesById ids must not be null");
    }
    auto result = Dataset::Make();
    result->Owner(true, allocator_);
    const int64_t num_queries = query->GetNumElements();
    CHECK_ARGUMENT(num_queries > 0, "CalcDistancesById query count must be positive");
    const bool unsupported_multi_query =
        num_queries != 1 and
        not this->CheckFeature(IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID);
    CHECK_ARGUMENT(not unsupported_multi_query,
                   "Index does not support multi-query CalcDistancesById");
    const int64_t result_count = (topk == -1) ? count : std::min(topk, count);
    const auto count_size = static_cast<uint64_t>(count);
    const auto num_queries_size = static_cast<uint64_t>(num_queries);
    const auto max_distance_count = std::numeric_limits<uint64_t>::max() / sizeof(float);
    const bool distance_count_overflows =
        count_size != 0 && num_queries_size > max_distance_count / count_size;
    CHECK_ARGUMENT(not distance_count_overflows,
                   "CalcDistancesById distance buffer size overflows");
    const bool is_sparse = (query->GetSparseVectors() != nullptr);
    const bool is_float_query =
        query->GetFloat32Vectors() != nullptr && !is_sparse &&
        query->GetMultiVectors() == nullptr && query->GetFloat16MultiVectors() == nullptr &&
        query->GetInt8Vectors() == nullptr && query->GetFloat16Vectors() == nullptr &&
        query->GetBinaryVectors() == nullptr;
    if (is_float_query) {
        CHECK_ARGUMENT(query->GetDim() == dim_, "CalcDistancesById query dimension mismatch");
    }
    result->NumElements(num_queries)->Dim(result_count);
    if (count == 0) {
        return result;
    }
    auto release_distance_buffer = [this](float* ptr) { allocator_->Deallocate(ptr); };
    auto release_id_buffer = [this](int64_t* ptr) { allocator_->Deallocate(ptr); };
    if (is_float_query && topk != -1) {
        const auto total_result =
            static_cast<uint64_t>(num_queries) * static_cast<uint64_t>(result_count);
        std::unique_ptr<float, decltype(release_distance_buffer)> out_dists_guard(
            static_cast<float*>(allocator_->Allocate(sizeof(float) * total_result)),
            release_distance_buffer);
        if (not out_dists_guard) {
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "Failed to allocate distance buffer");
        }
        std::unique_ptr<int64_t, decltype(release_id_buffer)> out_ids_guard(
            static_cast<int64_t*>(allocator_->Allocate(sizeof(int64_t) * total_result)),
            release_id_buffer);
        if (not out_ids_guard) {
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "Failed to allocate ID buffer");
        }
        auto* out_dists = out_dists_guard.get();
        auto* out_ids = out_ids_guard.get();
        std::vector<bool> out_validity(total_result, false);
        for (int64_t q = 0; q < num_queries; ++q) {
            const int64_t* row_ids = ids + q * count;
            const float* query_ptr = query->GetFloat32Vectors() + q * query->GetDim();
            auto row_result = this->CalcDistancesById(
                query_ptr, row_ids, count, calculate_precise_distance, topk);
            std::memcpy(out_dists + q * result_count,
                        row_result->GetDistances(),
                        sizeof(float) * result_count);
            std::memcpy(
                out_ids + q * result_count, row_result->GetIds(), sizeof(int64_t) * result_count);
            const auto* row_valids = row_result->GetValids();
            CHECK_ARGUMENT(row_valids != nullptr, "CalcDistancesById row result lacks valids");
            for (int64_t i = 0; i < result_count; ++i) {
                out_validity[static_cast<uint64_t>(q * result_count + i)] = row_valids[i];
            }
        }
        AttachValids(result, out_validity, allocator_);
        result->Ids(out_ids_guard.release())->Distances(out_dists_guard.release());
        return result;
    }
    std::unique_ptr<float, decltype(release_distance_buffer)> all_distances_guard(
        static_cast<float*>(allocator_->Allocate(sizeof(float) * num_queries_size * count_size)),
        release_distance_buffer);
    if (not all_distances_guard) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "Failed to allocate distance buffer");
    }
    auto* all_distances = all_distances_guard.get();
    std::vector<bool> validity(num_queries_size * count_size, false);
    DatasetPtr sub;
    if (!is_float_query) {
        sub = Dataset::Make();
        sub->Owner(false);
    }
    for (int64_t q = 0; q < num_queries; ++q) {
        const int64_t* row_ids = ids + q * count;
        float* row = all_distances + q * count;
        if (is_float_query) {
            const float* query_ptr = query->GetFloat32Vectors() + q * query->GetDim();
            auto row_result =
                this->CalcDistancesById(query_ptr, row_ids, count, calculate_precise_distance, -1);
            std::memcpy(row, row_result->GetDistances(), sizeof(float) * count);
            const auto* row_valids = row_result->GetValids();
            CHECK_ARGUMENT(row_valids != nullptr, "CalcDistancesById row result lacks valids");
            for (int64_t i = 0; i < count; ++i) {
                validity[static_cast<uint64_t>(q) * count_size + static_cast<uint64_t>(i)] =
                    row_valids[i];
            }
        } else {
            sub->NumElements(1)->Dim(query->GetDim())->Owner(false);
            // Keep every supplied representation: the concrete single-ID adapter chooses the
            // field matching its index configuration, not the presence of auxiliary fields.
            if (query->GetFloat32Vectors() != nullptr) {
                sub->Float32Vectors(query->GetFloat32Vectors() + q * query->GetDim());
            }
            if (is_sparse) {
                sub->SparseVectors(query->GetSparseVectors() + q);
            }
            if (query->GetInt8Vectors() != nullptr) {
                sub->Int8Vectors(query->GetInt8Vectors() + q * query->GetDim());
            }
            if (query->GetFloat16Vectors() != nullptr) {
                sub->Float16Vectors(query->GetFloat16Vectors() + q * query->GetDim());
            }
            if (query->GetBinaryVectors() != nullptr) {
                sub->BinaryVectors(query->GetBinaryVectors() +
                                   static_cast<uint64_t>(q) *
                                       BinaryVectorBytes(static_cast<uint64_t>(query->GetDim())));
            }
            if (query->GetMultiVectors() != nullptr) {
                sub->MultiVectors(query->GetMultiVectors() + q)
                    ->MultiVectorDim(query->GetMultiVectorDim());
            }
            if (query->GetFloat16MultiVectors() != nullptr) {
                sub->Float16MultiVectors(query->GetFloat16MultiVectors() + q)
                    ->MultiVectorDim(query->GetMultiVectorDim());
            }
            if (query->GetPaths() != nullptr) {
                sub->Paths(query->GetPaths() + q);
            }
            auto calc_fn = [this, sub, calculate_precise_distance](int64_t id) -> float {
                return this->CalcDistanceById(sub, id, calculate_precise_distance);
            };
            std::vector<bool> row_validity;
            this->compute_distances_for_ids(calc_fn, row_ids, count, row, &row_validity);
            for (int64_t i = 0; i < count; ++i) {
                validity[static_cast<uint64_t>(q) * count_size + static_cast<uint64_t>(i)] =
                    row_validity[i];
            }
        }
    }
    if (topk == -1) {
        AttachValids(result, validity, allocator_);
        result->Distances(all_distances_guard.release());
        return result;
    }
    return ApplyTopkWithValidity(
        all_distances, ids, count, num_queries, topk, validity, allocator_);
}

void
ThrowLabelNotFound(int64_t label) {
    throw VsagException(ErrorType::INVALID_ARGUMENT,
                        fmt::format("label {} does not exist or is removed", label));
}

void
AttachValids(const DatasetPtr& dataset, const std::vector<bool>& validity, Allocator* allocator) {
    if (validity.empty()) {
        return;
    }
    auto* valids = static_cast<bool*>(allocator->Allocate(sizeof(bool) * validity.size()));
    if (valids == nullptr) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                            "CalcDistancesById valids allocation failed");
    }
    for (uint64_t i = 0; i < validity.size(); ++i) {
        valids[i] = validity[i];
    }
    dataset->Valids(valids);
}

DatasetPtr
ApplyTopkWithValidity(const float* distances,
                      const int64_t* ids,
                      int64_t per_row_count,
                      int64_t num_rows,
                      int64_t topk,
                      const std::vector<bool>& validity,
                      Allocator* allocator) {
    const bool invalid_topk = topk != -1 && topk <= 0;
    CHECK_ARGUMENT(not invalid_topk, "CalcDistancesById topk must be -1 or positive");
    const int64_t result_count = (topk == -1) ? per_row_count : std::min(topk, per_row_count);
    auto result = Dataset::Make();
    result->NumElements(num_rows)->Dim(result_count)->Owner(true, allocator);
    if (per_row_count == 0) {
        return result;
    }
    const int64_t total_result = num_rows * result_count;
    auto release_distance_buffer = [allocator](float* ptr) { allocator->Deallocate(ptr); };
    auto release_id_buffer = [allocator](int64_t* ptr) { allocator->Deallocate(ptr); };
    std::unique_ptr<float, decltype(release_distance_buffer)> out_dists_guard(
        static_cast<float*>(allocator->Allocate(sizeof(float) * total_result)),
        release_distance_buffer);
    if (not out_dists_guard) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                            "CalcDistancesById topk output distances allocation failed");
    }
    std::unique_ptr<int64_t, decltype(release_id_buffer)> out_ids_guard(
        static_cast<int64_t*>(allocator->Allocate(sizeof(int64_t) * total_result)),
        release_id_buffer);
    if (not out_ids_guard) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                            "CalcDistancesById topk output IDs allocation failed");
    }
    auto* out_dists = out_dists_guard.get();
    auto* out_ids = out_ids_guard.get();
    std::vector<bool> out_validity(static_cast<uint64_t>(total_result), false);
    std::vector<int64_t> idx(per_row_count);
    for (int64_t q = 0; q < num_rows; ++q) {
        const int64_t* row_ids = ids + q * per_row_count;
        const float* row_dists = distances + q * per_row_count;
        const int64_t row_valid_offset = q * per_row_count;
        float* out_row = out_dists + q * result_count;
        int64_t* id_row = out_ids + q * result_count;
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(
            idx.begin(), idx.begin() + result_count, idx.end(), [&](int64_t a, int64_t b) {
                const bool valid_a = validity[row_valid_offset + a];
                const bool valid_b = validity[row_valid_offset + b];
                if (valid_a != valid_b) {
                    return valid_a;
                }
                const bool nan_a = std::isnan(row_dists[a]);
                const bool nan_b = std::isnan(row_dists[b]);
                if (nan_a != nan_b) {
                    return not nan_a;
                }
                if (nan_a) {
                    return a < b;
                }
                return row_dists[a] < row_dists[b];
            });
        for (int64_t i = 0; i < result_count; ++i) {
            id_row[i] = row_ids[idx[i]];
            const bool valid = validity[row_valid_offset + idx[i]];
            out_validity[static_cast<uint64_t>(q * result_count + i)] = valid;
            out_row[i] = valid ? row_dists[idx[i]] : std::numeric_limits<float>::quiet_NaN();
        }
    }
    AttachValids(result, out_validity, allocator);
    result->Ids(out_ids_guard.release())->Distances(out_dists_guard.release());
    return result;
}

InnerIndexPtr
InnerIndexInterface::Clone(const IndexCommonParam& param) {
    std::stringstream ss;
    IOStreamWriter writer(ss);
    this->Serialize(writer);
    ss.seekg(0, std::ios::beg);
    IOStreamReader reader(ss);
    auto max_size = this->CalSerializeSize();
    BufferStreamReader buffer_reader(&reader, max_size, this->allocator_);
    auto index = this->Fork(param);
    index->Deserialize(buffer_reader);
    return index;
}

InnerIndexPtr
InnerIndexInterface::FastCreateIndex(const std::string& index_fast_str,
                                     const IndexCommonParam& common_param) {
    auto strs = split_string(index_fast_str, fast_string_delimiter);
    if (strs.size() < 2) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "fast str is too short");
    }
    if (strs[0] == INDEX_TYPE_HGRAPH) {
        if (strs.size() < 3) {
            throw VsagException(ErrorType::INVALID_ARGUMENT, "fast str(hgraph) is too short");
        }
        constexpr const char* build_string_temp = R"(
        {{
            "max_degree": {},
            "base_quantization_type": "{}",
            "use_reorder": {},
            "precise_quantization_type": "{}"
        }}
        )";
        auto max_degree = std::stoi(strs[1]);
        auto base_quantization_type = strs[2];
        bool use_reorder = false;
        std::string precise_quantization_type = "fp32";
        if (strs.size() == 4) {
            use_reorder = true;
            precise_quantization_type = strs[3];
        }
        JsonType json = JsonType::Parse(fmt::format(build_string_temp,
                                                    max_degree,
                                                    base_quantization_type,
                                                    use_reorder,
                                                    precise_quantization_type));
        auto param_ptr = HGraph::CheckAndMappingExternalParam(json, common_param);
        auto index = std::make_shared<HGraph>(param_ptr, common_param);
        index->SetInternalCreate(true);
        return index;
    }
    if (strs[0] == INDEX_BRUTE_FORCE) {
        constexpr const char* build_string_temp = R"(
        {{
            "base_quantization_type": "{}"
        }}
        )";
        JsonType json = JsonType::Parse(fmt::format(build_string_temp, strs[1]));
        auto param_ptr = BruteForce::CheckAndMappingExternalParam(json, common_param);
        auto index = std::make_shared<BruteForce>(param_ptr, common_param);
        index->SetInternalCreate(true);
        return index;
    }
    throw VsagException(ErrorType::INVALID_ARGUMENT,
                        fmt::format("not support fast string create type: {},"
                                    " only support bruteforce and hgraph",
                                    strs[0]));
}

DatasetPtr
InnerIndexInterface::GetVectorByIds(const int64_t* ids,
                                    int64_t count,
                                    Allocator* specified_allocator) const {
    bool has_specified_allocator = specified_allocator != nullptr;
    Allocator* allocator = has_specified_allocator ? specified_allocator : allocator_;

    DatasetPtr vectors = Dataset::Make();
    if (GetIndexType() == IndexType::SPARSE || GetIndexType() == IndexType::SINDI ||
        GetIndexType() == IndexType::SINDI_V2) {
        auto* sparse_vectors =
            static_cast<SparseVector*>(allocator->Allocate(sizeof(SparseVector) * count));
        if (sparse_vectors == nullptr) {
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                "failed to allocate memory for vectors");
        }
        std::uninitialized_default_construct_n(sparse_vectors, count);
        vectors->NumElements(count)
            ->SparseVectors(sparse_vectors)
            ->Owner(/*auto release=*/not has_specified_allocator, allocator);
        for (int i = 0; i < count; ++i) {
            InnerIdType inner_id = this->label_table_->GetIdByLabel(ids[i]);
            this->GetSparseVectorByInnerId(inner_id, sparse_vectors + i, allocator);
        }
        return vectors;
    }

    if (data_type_ == DataTypes::DATA_TYPE_BINARY) {
        const uint64_t row_bytes = BinaryVectorBytes(static_cast<uint64_t>(dim_));
        auto* binary_vectors =
            static_cast<uint8_t*>(allocator->Allocate(row_bytes * static_cast<uint64_t>(count)));
        if (binary_vectors == nullptr) {
            throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                                "failed to allocate memory for vectors");
        }
        vectors->NumElements(count)
            ->Dim(dim_)
            ->BinaryVectors(binary_vectors)
            ->Owner(/*auto release=*/not has_specified_allocator, allocator);
        for (int i = 0; i < count; ++i) {
            InnerIdType inner_id = this->label_table_->GetIdByLabel(ids[i]);
            // The binary quantizer decodes into the raw packed bytes of the row.
            this->GetVectorByInnerId(inner_id,
                                     reinterpret_cast<float*>(binary_vectors + i * row_bytes));
        }
        return vectors;
    }

    auto* float_vectors = static_cast<float*>(allocator->Allocate(sizeof(float) * count * dim_));
    if (float_vectors == nullptr) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "failed to allocate memory for vectors");
    }
    vectors->NumElements(count)
        ->Dim(dim_)
        ->Float32Vectors(float_vectors)
        ->Owner(/*auto release=*/not has_specified_allocator, allocator);
    for (int i = 0; i < count; ++i) {
        InnerIdType inner_id = this->label_table_->GetIdByLabel(ids[i]);
        if (data_type_ == DataTypes::DATA_TYPE_FP16 or data_type_ == DataTypes::DATA_TYPE_BF16) {
            this->GetFloat32VectorByInnerId(inner_id, float_vectors + i * dim_);
        } else {
            this->GetVectorByInnerId(inner_id, float_vectors + i * dim_);
        }
    }
    return vectors;
}

DatasetPtr
InnerIndexInterface::ExportIDs() const {
    std::shared_lock lock(this->label_lookup_mutex_);
    DatasetPtr result = Dataset::Make();
    auto num_element = this->label_table_->GetTotalCount();
    auto release_labels = [this](LabelType* ptr) { allocator_->Deallocate(ptr); };
    std::unique_ptr<LabelType, decltype(release_labels)> labels(
        static_cast<LabelType*>(allocator_->Allocate(sizeof(LabelType) * num_element)),
        release_labels);
    this->label_table_->CopyAllLabels(labels.get(), num_element);
    // Complete potentially throwing metadata setup before sharing ownership of the IDs.
    result->NumElements(num_element)->Dim(1)->Owner(true, allocator_);
    result->Ids(labels.get());
    // Ownership has already been transferred to the dataset.
    // NOLINTNEXTLINE(bugprone-unused-return-value)
    static_cast<void>(labels.release());
    return result;
}

DatasetPtr
InnerIndexInterface::GetDataByIds(const int64_t* ids, int64_t count) const {
    uint64_t selected_flag = DATA_FLAG_ID;
    if (this->has_raw_vector_) {
        selected_flag |= DATA_FLAG_FLOAT32_VECTOR;
    }
    if (this->has_attribute_) {
        selected_flag |= DATA_FLAG_ATTRIBUTE;
    }
    if (this->extra_info_size_ > 0) {
        selected_flag |= DATA_FLAG_EXTRA_INFO;
    }
    return this->GetDataByIdsWithFlag(ids, count, selected_flag);
}

DatasetPtr
InnerIndexInterface::GetDataByIdsWithFlag(const int64_t* ids,
                                          int64_t count,
                                          uint64_t selected_data_flag) const {
    Vector<InnerIdType> inner_ids(allocator_);
    return this->get_data_by_ids_with_flag(ids, count, selected_data_flag, inner_ids);
}

void
InnerIndexInterface::GetFloat32VectorByInnerId(InnerIdType inner_id, float* data) const {
    if (data_type_ == DataTypes::DATA_TYPE_BINARY) {
        // Native Decode writes the packed bytes through its float* ABI as well; the public FP32
        // boundary exports each bit as 0.0 or 1.0.
        Vector<uint8_t> packed(BinaryVectorBytes(static_cast<uint64_t>(dim_)), allocator_);
        this->GetVectorByInnerId(inner_id, reinterpret_cast<float*>(packed.data()));
        this->expand_binary_row(packed.data(), data);
        return;
    }
    if (data_type_ != DataTypes::DATA_TYPE_FP16 and data_type_ != DataTypes::DATA_TYPE_BF16) {
        this->GetVectorByInnerId(inner_id, data);
        return;
    }
    // Native Decode writes packed half values through its float* ABI. Keep that
    // internal contract unchanged and expand only at the public FP32 boundary.
    Vector<float> native_row(dim_, allocator_);
    this->GetVectorByInnerId(inner_id, native_row.data());
    this->expand_native_half_row(native_row.data(), data);
}

void
InnerIndexInterface::expand_binary_row(const uint8_t* packed, float* data) const {
    CHECK_ARGUMENT(data_type_ == DataTypes::DATA_TYPE_BINARY, "binary expansion requires binary");
    for (int64_t j = 0; j < dim_; ++j) {
        data[j] = static_cast<float>((packed[j / 8] >> (7 - j % 8)) & 1U);
    }
}

void
InnerIndexInterface::expand_native_half_row(const void* native_data, float* data) const {
    const bool supported_dtype =
        data_type_ == DataTypes::DATA_TYPE_FP16 or data_type_ == DataTypes::DATA_TYPE_BF16;
    CHECK_ARGUMENT(supported_dtype, "native half expansion requires float16 or bfloat16");
    const auto* bytes = static_cast<const uint8_t*>(native_data);
    for (int64_t j = 0; j < dim_; ++j) {
        uint16_t value;
        std::memcpy(&value, bytes + j * sizeof(value), sizeof(value));
        if (data_type_ == DataTypes::DATA_TYPE_FP16) {
            data[j] = half_input::FP16ToFloat(value);
        } else {
            const uint32_t bits = static_cast<uint32_t>(value) << 16;
            std::memcpy(data + j, &bits, sizeof(bits));
        }
    }
}

DatasetPtr
InnerIndexInterface::get_data_by_ids_with_flag(const int64_t* ids,
                                               int64_t count,
                                               uint64_t selected_data_flag,
                                               Vector<InnerIdType>& inner_ids) const {
    CHECK_ARGUMENT(count >= 0, "count must not be negative");
    inner_ids.clear();
    inner_ids.reserve(static_cast<uint64_t>(count));
    {
        std::shared_lock lock(this->label_lookup_mutex_);
        for (int64_t i = 0; i < count; ++i) {
            inner_ids.emplace_back(this->label_table_->GetIdByLabel(ids[i]));
        }
    }
    if ((selected_data_flag & DATA_FLAG_FLOAT32_VECTOR) != 0U) {
        CHECK_ARGUMENT(this->has_raw_vector_, "has_raw_vector_ is false");
    }
    if ((selected_data_flag & DATA_FLAG_ATTRIBUTE) != 0U) {
        CHECK_ARGUMENT(this->has_attribute_, "has_attribute_ is false");
    }
    if ((selected_data_flag & DATA_FLAG_EXTRA_INFO) != 0U) {
        CHECK_ARGUMENT(this->extra_info_size_ > 0, "extra_info_size_ is 0");
    }
    auto dataset = Dataset::Make();
    dataset->NumElements(count)->Dim(dim_)->Owner(true, allocator_);
    if (count == 0) {
        return dataset;
    }

    const auto thread_count = static_cast<int64_t>(std::max<uint64_t>(
        uint64_t{1}, std::min<uint64_t>(this->build_thread_count_, static_cast<uint64_t>(count))));
    const auto item_per_thread =
        count / thread_count + static_cast<int64_t>(count % thread_count != 0);
    if ((selected_data_flag & DATA_FLAG_FLOAT32_VECTOR) != 0U) {
        auto* fp32_data = reinterpret_cast<float*>(
            this->allocator_->Allocate(count * this->dim_ * sizeof(float)));
        dataset->Float32Vectors(fp32_data);
        auto get_vec_func = [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                this->GetFloat32VectorByInnerId(inner_ids[i], fp32_data + i * this->dim_);
            }
        };
        if (this->thread_pool_ != nullptr and thread_count > 1) {
            std::vector<std::future<void>> futures;
            futures.reserve(thread_count);
            for (int64_t i = 0; i < thread_count; ++i) {
                const auto begin = i * item_per_thread;
                const auto end = std::min(begin + item_per_thread, count);
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(get_vec_func, begin, end));
            }
            for (auto& future : futures) {
                future.get();
            }
        } else {
            get_vec_func(0, count);
        }
    }

    if ((selected_data_flag & DATA_FLAG_ATTRIBUTE) != 0U) {
        auto* attribute_data = new AttributeSet[count];
        dataset->AttributeSets(attribute_data);
        auto get_attr_func = [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                this->GetAttributeSetByInnerId(inner_ids[i], attribute_data + i);
            }
        };
        if (this->thread_pool_ != nullptr and thread_count > 1) {
            std::vector<std::future<void>> futures;
            futures.reserve(thread_count);
            for (int64_t i = 0; i < thread_count; ++i) {
                const auto begin = i * item_per_thread;
                const auto end = std::min(begin + item_per_thread, count);
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(get_attr_func, begin, end));
            }
            for (auto& future : futures) {
                future.get();
            }
        } else {
            get_attr_func(0, count);
        }
    }

    if ((selected_data_flag & DATA_FLAG_EXTRA_INFO) != 0U) {
        auto* extra_info =
            reinterpret_cast<char*>(this->allocator_->Allocate(count * extra_info_size_));
        dataset->ExtraInfos(extra_info)->ExtraInfoSize(static_cast<int64_t>(extra_info_size_));
        auto get_extra_info_func = [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                this->extra_infos_->GetExtraInfoById(inner_ids[i],
                                                     extra_info + i * extra_info_size_);
            }
        };
        if (this->thread_pool_ != nullptr and thread_count > 1) {
            std::vector<std::future<void>> futures;
            futures.reserve(thread_count);
            for (int64_t i = 0; i < thread_count; ++i) {
                const auto begin = i * item_per_thread;
                const auto end = std::min(begin + item_per_thread, count);
                futures.emplace_back(
                    this->thread_pool_->GeneralEnqueue(get_extra_info_func, begin, end));
            }
            for (auto& future : futures) {
                future.get();
            }
        } else {
            get_extra_info_func(0, count);
        }
    }
    if ((selected_data_flag & DATA_FLAG_ID) != 0U) {
        auto* new_ids =
            reinterpret_cast<int64_t*>(this->allocator_->Allocate(count * sizeof(int64_t)));
        memcpy(new_ids, ids, count * sizeof(int64_t));
        dataset->Ids(new_ids);
    }
    return dataset;
}

std::vector<IndexDetailInfo>
InnerIndexInterface::GetIndexDetailInfos() const {
    std::vector<IndexDetailInfo> infos;
    infos.emplace_back(INDEX_DETAIL_NAME_NUM_ELEMENTS,
                       "How many elements in current index",
                       IndexDetailDataType::TYPE_SCALAR_INT64);
    infos.emplace_back(INDEX_DETAIL_NAME_LABEL_TABLE,
                       "Label table of current index, label table is a 2D array, "
                       "table[x][0] is label, table[x][1] is inner id",
                       IndexDetailDataType::TYPE_2DArray_INT64);

    infos.emplace_back(INDEX_DETAIL_DATA_TYPE,
                       "Data type of current index (e.g., float32, int8, sparse...)",
                       IndexDetailDataType::TYPE_SCALAR_STRING);
    infos.emplace_back(INDEX_DETAIL_NAME_DIM,
                       "Dimension of the vectors in current index (bits for binary indexes)",
                       IndexDetailDataType::TYPE_SCALAR_INT64);
    return infos;
}

void
InnerIndexInterface::GetExtraInfoByIds(const int64_t* ids, int64_t count, char* extra_infos) const {
    if (this->extra_infos_ == nullptr) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "extra_info is NULL");
    }
    for (int64_t i = 0; i < count; ++i) {
        std::shared_lock<std::shared_mutex> lock(this->label_lookup_mutex_);
        auto inner_id = this->label_table_->GetIdByLabel(ids[i]);
        this->extra_infos_->GetExtraInfoById(inner_id, extra_infos + i * extra_info_size_);
    }
}

bool
InnerIndexInterface::UpdateExtraInfo(const DatasetPtr& new_base) {
    CHECK_ARGUMENT(new_base != nullptr, "new_base is nullptr");
    CHECK_ARGUMENT(new_base->GetExtraInfos() != nullptr, "extra_infos is nullptr");
    CHECK_ARGUMENT(new_base->GetExtraInfoSize() == extra_info_size_, "extra_infos size mismatch");
    CHECK_ARGUMENT(new_base->GetNumElements() == 1, "new_base size must be one");
    auto label = new_base->GetIds()[0];
    if (this->extra_infos_ != nullptr) {
        std::shared_lock label_lock(this->label_lookup_mutex_);
        if (not this->label_table_->CheckLabel(label)) {
            return false;
        }
        const auto inner_id = this->label_table_->GetIdByLabel(label);
        this->extra_infos_->InsertExtraInfo(new_base->GetExtraInfos(), inner_id);
        return true;
    }
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "extra_infos is not initialized");
}

void
InnerIndexInterface::analyze_quantizer(JsonType& stats,
                                       const float* data,
                                       uint64_t sample_data_size,
                                       int64_t topk,
                                       const std::string& search_param) const {
    // record quantized information
    if (this->use_reorder_) {
        logger::info("analyze_quantizer: sample_data_size = {}, topk = {}", sample_data_size, topk);
        float bias_ratio = 0.0F;
        float inversion_count_rate = 0.0F;
        JsonType coarse_param;
        if (not search_param.empty() && search_param != "default") {
            coarse_param = JsonType::Parse(search_param);
            CHECK_ARGUMENT(coarse_param.IsObject(), "search parameters must be a JSON object");
        }
        const auto index_name = this->GetName();
        const bool has_valid_search_param =
            not coarse_param.Contains(index_name) || coarse_param[index_name].IsObject();
        CHECK_ARGUMENT(has_valid_search_param,
                       fmt::format("search parameters for {} must be a JSON object", index_name));
        coarse_param[index_name][SEARCH_PARAM_ENABLE_REORDER].SetBool(false);
        const auto coarse_param_str = coarse_param.Dump();
        for (uint64_t i = 0; i < sample_data_size; ++i) {
            float tmp_bias_ratio = 0.0F;
            float tmp_inversion_count_rate = 0.0F;
            const auto* query_data = data + i * dim_;
            auto query = Dataset::Make();
            FilterPtr filter = nullptr;
            query->Owner(false)->NumElements(1)->Float32Vectors(query_data)->Dim(dim_);
            auto search_result = this->KnnSearch(query, topk, coarse_param_str, filter);
            auto distance_result = this->CalcDistancesById(
                query_data, search_result->GetIds(), search_result->GetDim());
            const auto* ground_distances = distance_result->GetDistances();
            const auto* ground_valids = distance_result->GetValids();
            const auto* approximate_distances = search_result->GetDistances();
            const auto searched_count = search_result->GetDim();
            CHECK_ARGUMENT(searched_count > 0,
                           "analysis search returned no candidates for a non-empty index");
            CHECK_ARGUMENT(ground_valids != nullptr,
                           "analysis distance result must carry validity flags");
            // Skip candidates removed concurrently: their ground distance is NaN.
            std::vector<int64_t> kept;
            kept.reserve(searched_count);
            for (int64_t j = 0; j < searched_count; ++j) {
                if (ground_valids[j]) {
                    kept.push_back(j);
                }
            }
            if (kept.empty()) {
                continue;
            }
            const auto result_count = static_cast<int64_t>(kept.size());
            for (int64_t j = 0; j < result_count; ++j) {
                const auto pos = kept[j];
                if (ground_distances[pos] > 0) {
                    tmp_bias_ratio += std::abs(approximate_distances[pos] - ground_distances[pos]) /
                                      ground_distances[pos];
                }
            }
            tmp_bias_ratio /= static_cast<float>(result_count);
            bias_ratio += tmp_bias_ratio;
            // calculate inversion count rate
            int64_t inversion_count = 0;
            for (int64_t j = 0; j < result_count - 1; ++j) {
                for (int64_t k = j + 1; k < result_count; ++k) {
                    if (ground_distances[kept[j]] > ground_distances[kept[k]]) {
                        inversion_count++;
                    }
                }
            }
            if (result_count > 1) {
                tmp_inversion_count_rate =
                    static_cast<float>(inversion_count) /
                    (static_cast<float>(result_count * (result_count - 1)) / 2.0F);
            }
            inversion_count_rate += tmp_inversion_count_rate;
        }
        stats["quantization_bias_ratio"].SetFloat(bias_ratio /
                                                  static_cast<float>(sample_data_size));
        stats["quantization_inversion_count_rate"].SetFloat(inversion_count_rate /
                                                            static_cast<float>(sample_data_size));
    }
}

DetailDataPtr
InnerIndexInterface::GetDetailDataByName(const std::string& name, IndexDetailInfo& info) const {
    auto infos = this->GetIndexDetailInfos();
    for (const auto& detail_info : infos) {
        if (detail_info.name == name) {
            info = detail_info;
            return this->get_detail_data_by_info(detail_info);
        }
    }
    throw VsagException(ErrorType::INVALID_ARGUMENT,
                        "Index doesn't have detail data name: " + name);
}

DetailDataPtr
InnerIndexInterface::get_detail_data_by_info(const IndexDetailInfo& info) const {
    const std::string& name = info.name;
    auto data = std::make_shared<DetailDataImpl>();
    if (name == INDEX_DETAIL_NAME_NUM_ELEMENTS) {
        data->SetDataScalarInt64(this->GetNumElements());
    } else if (name == INDEX_DETAIL_NAME_LABEL_TABLE) {
        std::vector<std::vector<int64_t>> label_tables;
        this->label_table_->ForEachRemap([&label_tables](LabelType key, InnerIdType value) {
            label_tables.emplace_back(std::vector<int64_t>{key, value});
        });
        data->SetData2DArrayInt64(label_tables);
    } else if (name == INDEX_DETAIL_DATA_TYPE) {
        data->SetDataScalarString(ToString(data_type_));
    } else if (name == INDEX_DETAIL_NAME_DIM) {
        data->SetDataScalarInt64(dim_);
    }
    return data;
}

float
InnerIndexInterface::calc_distance_by_id(const float* query,
                                         int64_t id,
                                         const FlattenInterfacePtr& data) const {
    std::vector<bool> validity;
    auto result = calc_distance_by_id(query, &id, 1, data, &validity);
    if (validity.empty() or not validity[0]) {
        ThrowLabelNotFound(id);
    }
    return result->GetDistances()[0];
}

DatasetPtr
InnerIndexInterface::calc_distance_by_id(const float* query,
                                         const int64_t* ids,
                                         int64_t count,
                                         const FlattenInterfacePtr& data,
                                         std::vector<bool>* validity) const {
    CHECK_ARGUMENT(count >= 0, "distance count must be non-negative");
    CHECK_ARGUMENT(
        static_cast<uint64_t>(count) <= std::numeric_limits<uint64_t>::max() / sizeof(float),
        "distance buffer size overflows");
    if (count > 0) {
        CHECK_ARGUMENT(query != nullptr, "distance query must not be null");
        CHECK_ARGUMENT(ids != nullptr, "distance IDs must not be null");
    }
    auto result = Dataset::Make();
    result->NumElements(1)->Dim(count)->Owner(true, allocator_);
    if (validity != nullptr) {
        validity->assign(count, false);
    }
    if (count == 0) {
        return result;
    }
    std::vector<bool> local_validity(count, false);
    auto* distances = static_cast<float*>(allocator_->Allocate(sizeof(float) * count));
    if (distances == nullptr) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "failed to allocate distance buffer");
    }
    result->Distances(distances);
    std::fill(distances, distances + count, std::numeric_limits<float>::quiet_NaN());
    Vector<InnerIdType> inner_ids(allocator_);
    Vector<int64_t> positions(allocator_);
    {
        std::shared_lock<std::shared_mutex> lock(this->label_lookup_mutex_);
        for (int64_t i = 0; i < count; ++i) {
            auto [success, inner_id] = this->label_table_->TryGetIdByLabel(ids[i]);
            if (success) {
                inner_ids.push_back(inner_id);
                positions.push_back(i);
                local_validity[i] = true;
            }
        }
    }
    // Do not read a placeholder internal ID for missing labels, especially on an empty index.
    if (not inner_ids.empty()) {
        auto computer = data->FactoryComputer(query);
        Vector<float> valid_distances(inner_ids.size(), allocator_);
        data->Query(valid_distances.data(), computer, inner_ids.data(), inner_ids.size());
        for (uint64_t i = 0; i < positions.size(); ++i) {
            distances[positions[i]] = valid_distances[i];
        }
    }
    AttachValids(result, local_validity, allocator_);
    if (validity != nullptr) {
        *validity = std::move(local_validity);
    }
    return result;
}

// ========== Search Helper Methods ==========

FilterPtr
InnerIndexInterface::create_search_filter(const FilterPtr& user_filter,
                                          bool use_extra_info_filter) const {
    auto deleted_filter = this->label_table_->GetDeletedIdsFilter();
    FilterPtr wrapped_user_filter = nullptr;
    if (user_filter != nullptr) {
        if (use_extra_info_filter && this->extra_infos_ != nullptr) {
            wrapped_user_filter =
                std::make_shared<ExtraInfoWrapperFilter>(user_filter, this->extra_infos_);
        } else {
            wrapped_user_filter =
                std::make_shared<InnerIdWrapperFilter>(user_filter, *this->label_table_);
        }
    }

    // Avoid CombinedFilter when only one filter is present to preserve
    // GetValidIds() / FilterDistribution() capabilities of the inner filter.
    if (deleted_filter == nullptr && wrapped_user_filter == nullptr) {
        return nullptr;
    }
    if (deleted_filter == nullptr) {
        return wrapped_user_filter;
    }
    if (wrapped_user_filter == nullptr) {
        return deleted_filter;
    }
    auto combined_filter = std::make_shared<CombinedFilter>();
    combined_filter->AppendFilter(deleted_filter);
    combined_filter->AppendFilter(wrapped_user_filter);
    return combined_filter;
}

DatasetPtr
InnerIndexInterface::pack_knn_result(DistHeapPtr& heap, Allocator* allocator) const {
    if (heap == nullptr || heap->Empty()) {
        return make_empty_result();
    }
    auto* alloc = allocator != nullptr ? allocator : allocator_;
    auto count = static_cast<int64_t>(heap->Size());
    auto [dataset_results, dists, ids] = create_fast_dataset(count, alloc);
    for (auto j = count - 1; j >= 0; --j) {
        dists[j] = heap->Top().first;
        ids[j] = this->label_table_->GetLabelById(heap->Top().second);
        heap->Pop();
    }
    return std::move(dataset_results);
}

void
InnerIndexInterface::filter_search_result_by_threshold(DistHeapPtr& result,
                                                       const std::optional<float>& threshold,
                                                       Allocator* allocator) {
    if (not threshold.has_value() or result == nullptr) {
        return;
    }
    DistanceRecordVector valid_records(allocator);
    valid_records.reserve(result->Size());
    while (not result->Empty()) {
        const auto record = result->Top();
        result->Pop();
        if (std::isfinite(record.first) and record.first <= threshold.value()) {
            valid_records.push_back(record);
        }
    }
    for (const auto& record : valid_records) {
        result->Push(record);
    }
}

DatasetPtr
InnerIndexInterface::pack_knn_result_with_extra_info(DistHeapPtr& heap,
                                                     Allocator* allocator) const {
    if (heap == nullptr || heap->Empty()) {
        return make_empty_result();
    }
    auto* alloc = allocator != nullptr ? allocator : allocator_;
    auto count = static_cast<int64_t>(heap->Size());
    auto [dataset_results, dists, ids] = create_fast_dataset(count, alloc);

    if (this->extra_info_size_ > 0 && this->extra_infos_ != nullptr) {
        auto* extra_infos = static_cast<char*>(alloc->Allocate(this->extra_info_size_ * count));
        for (auto j = count - 1; j >= 0; --j) {
            dists[j] = heap->Top().first;
            auto inner_id = heap->Top().second;
            ids[j] = this->label_table_->GetLabelById(inner_id);
            this->extra_infos_->GetExtraInfoById(inner_id,
                                                 extra_infos + j * this->extra_info_size_);
            heap->Pop();
        }
        dataset_results->ExtraInfos(extra_infos);
        dataset_results->ExtraInfoSize(static_cast<int64_t>(this->extra_info_size_));
    } else {
        for (auto j = count - 1; j >= 0; --j) {
            dists[j] = heap->Top().first;
            ids[j] = this->label_table_->GetLabelById(heap->Top().second);
            heap->Pop();
        }
    }
    return std::move(dataset_results);
}

DatasetPtr
InnerIndexInterface::make_empty_result(const std::string& stats_json) {
    auto dataset_result = DatasetImpl::MakeEmptyDataset();
    if (!stats_json.empty()) {
        dataset_result->Statistics(stats_json);
    }
    return dataset_result;
}

void
InnerIndexInterface::write_index_footer(StreamWriter& writer, const JsonType& basic_info) {
    auto metadata = std::make_shared<Metadata>();
    metadata->Set("basic_info", basic_info);
    auto footer = std::make_shared<Footer>(metadata);
    footer->Write(writer);
}

bool
InnerIndexInterface::read_index_footer(StreamReader& reader, JsonType& basic_info) {
    auto footer = Footer::Parse(reader);
    if (footer == nullptr) {
        // Old format - no footer found
        return false;
    }
    auto metadata = footer->GetMetadata();
    if (metadata == nullptr || metadata->EmptyIndex()) {
        throw VsagException(ErrorType::INDEX_EMPTY, "index is empty");
    }
    basic_info = metadata->Get("basic_info");
    return true;
}

void
InnerIndexInterface::validate_search_query(const DatasetPtr& query) const {
    if (data_type_ != DataTypes::DATA_TYPE_SPARSE) {
        int64_t query_dim = query->GetDim();
        CHECK_ARGUMENT(
            query_dim == dim_,
            fmt::format("query.dim({}) must be equal to index.dim({})", query_dim, dim_));
    }
    CHECK_ARGUMENT(query->GetNumElements() == 1, "query dataset should contain 1 vector only");
    if (data_type_ == DataTypes::DATA_TYPE_BINARY) {
        // Search computers read ceil(dim / 8) bytes from the binary field, so a query that only
        // carries another representation must be rejected here.
        CHECK_ARGUMENT(query->GetBinaryVectors() != nullptr,
                       "binary index requires a query with binary vectors");
    }
}

void
InnerIndexInterface::validate_knn_args(const DatasetPtr& query, int64_t k) const {
    validate_search_query(query);
    CHECK_ARGUMENT(k > 0, fmt::format("k({}) must be greater than 0", k));
}

void
InnerIndexInterface::validate_range_args(const DatasetPtr& query,
                                         float radius,
                                         int64_t limited_size) const {
    validate_search_query(query);
    CHECK_ARGUMENT(radius >= 0.0F, fmt::format("radius({}) must be greater equal than 0", radius));
    CHECK_ARGUMENT(limited_size != 0,
                   fmt::format("limited_size({}) must not be equal to 0", limited_size));
}

const void*
InnerIndexInterface::get_data(const DatasetPtr& dataset, int64_t index) const {
    CHECK_ARGUMENT(index >= 0, "query index must be non-negative");
    const bool is_sparse = data_type_ == DataTypes::DATA_TYPE_SPARSE;
    // Guard the `index * dim_` offset before doing any pointer arithmetic.
    const bool offset_in_range =
        is_sparse || dim_ == 0 || (dim_ > 0 && index <= std::numeric_limits<int64_t>::max() / dim_);
    CHECK_ARGUMENT(offset_in_range, "query offset exceeds int64_t range");

    if (data_type_ == DataTypes::DATA_TYPE_FLOAT) {
        const auto* ptr = dataset->GetFloat32Vectors();
        return ptr != nullptr ? ptr + index * dim_ : nullptr;
    }
    if (data_type_ == DataTypes::DATA_TYPE_INT8) {
        const auto* ptr = dataset->GetInt8Vectors();
        return ptr != nullptr ? ptr + index * dim_ : nullptr;
    }
    if (data_type_ == DataTypes::DATA_TYPE_FP16 || data_type_ == DataTypes::DATA_TYPE_BF16) {
        const auto* ptr = dataset->GetFloat16Vectors();
        return ptr != nullptr ? ptr + index * dim_ : nullptr;
    }
    if (data_type_ == DataTypes::DATA_TYPE_SPARSE) {
        const auto* ptr = dataset->GetSparseVectors();
        return ptr != nullptr ? ptr + index : nullptr;
    }
    if (data_type_ == DataTypes::DATA_TYPE_BINARY) {
        // dim counts bits, so binary rows are ceil(dim / 8) bytes apart.
        const auto* ptr = dataset->GetBinaryVectors();
        return ptr != nullptr ? ptr + static_cast<uint64_t>(index) *
                                          BinaryVectorBytes(static_cast<uint64_t>(dim_))
                              : nullptr;
    }
    throw VsagException(ErrorType::INVALID_ARGUMENT, "invalid data_type in get_data");
}

}  // namespace vsag
