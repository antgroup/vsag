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

#include "sparse_dmq_quantizer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <istream>
#include <limits>
#include <new>
#include <numeric>
#include <tuple>
#include <utility>

#include "common.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "sparse_dmq_fit.h"
#include "storage/parallel_deserialize_utils.h"

namespace vsag {
namespace {

constexpr float K_MIN_DENOMINATOR = 1e-12F;
constexpr uint64_t K_MAX_LOOKUP_VALUES = 1'000'000;
constexpr uint32_t K_INVALID_INDEX = std::numeric_limits<uint32_t>::max();
constexpr uint32_t K_SMALL_QUERY = 64;
constexpr uint32_t K_QUERY_BUCKETS = 4096;
constexpr uint8_t K_BYTE_MISS = std::numeric_limits<uint8_t>::max();

uint32_t
get_bits_for_value_limit(uint32_t value_limit) {
    if (value_limit <= 1) {
        return 1;
    }
    uint32_t max_value = value_limit;
    uint32_t bits = 0;
    do {
        ++bits;
        max_value >>= 1;
    } while (max_value > 0);
    return bits;
}

uint32_t
get_bits_for_value_count(uint64_t value_count) {
    if (value_count <= 1) {
        return 1;
    }
    uint64_t max_value = value_count - 1;
    uint32_t bits = 0;
    do {
        ++bits;
        max_value >>= 1;
    } while (max_value > 0);
    return bits;
}

uint64_t
get_packed_size(uint64_t count, uint32_t bits) {
    return (count * bits + 7) / 8;
}

void
store_packed(uint8_t* bytes, uint64_t index, uint32_t bits, uint32_t value) {
    const uint64_t bit_offset = index * bits;
    for (uint32_t bit = 0; bit < bits; ++bit) {
        const uint64_t target_bit = bit_offset + bit;
        const uint64_t byte_index = target_bit / 8;
        const auto mask = static_cast<uint8_t>(1U << (target_bit % 8));
        if ((value & (1U << bit)) != 0) {
            bytes[byte_index] |= mask;
        } else {
            bytes[byte_index] &= static_cast<uint8_t>(~mask);
        }
    }
}

class PackedReader {
public:
    PackedReader(const uint8_t* bytes, uint32_t bits) : cursor_(bytes), bits_(bits) {
        CHECK_ARGUMENT(bits_ != 0, "packed value width must be in [1, 32]");
        CHECK_ARGUMENT(bits_ <= 32, "packed value width must be in [1, 32]");
        mask_ = bits_ == 32 ? std::numeric_limits<uint32_t>::max() : ((1U << bits_) - 1U);
    }

    uint32_t
    Read() {
        while (available_bits_ < bits_) {
            bit_buffer_ |= static_cast<uint64_t>(*cursor_++) << available_bits_;
            available_bits_ += 8;
        }
        const uint32_t result = static_cast<uint32_t>(bit_buffer_) & mask_;
        bit_buffer_ >>= bits_;
        available_bits_ -= bits_;
        return result;
    }

private:
    const uint8_t* cursor_;
    uint64_t bit_buffer_{0};
    uint32_t available_bits_{0};
    uint32_t bits_;
    uint32_t mask_;
};

std::tuple<Vector<uint32_t>, Vector<float>>
sort_sparse_vector(const SparseVector& vector, Allocator* allocator) {
    Vector<uint32_t> indexes(vector.len_, allocator);
    std::iota(indexes.begin(), indexes.end(), 0);
    std::sort(indexes.begin(), indexes.end(), [&vector](uint32_t left, uint32_t right) {
        return vector.ids_[left] < vector.ids_[right];
    });
    Vector<uint32_t> ids(vector.len_, allocator);
    Vector<float> values(vector.len_, allocator);
    for (uint32_t index = 0; index < vector.len_; ++index) {
        ids[index] = vector.ids_[indexes[index]];
        values[index] = vector.vals_[indexes[index]];
    }
    return {std::move(ids), std::move(values)};
}

}  // namespace

static float
half_to_float(uint16_t val, DataTypes data_type) {
    if (data_type == DataTypes::DATA_TYPE_FP16) {
        return generic::FP16ToFloat(val);
    }
    CHECK_ARGUMENT(data_type == DataTypes::DATA_TYPE_BF16,
                   "half_to_float only supports FP16 and BF16 data types");
    return generic::BF16ToFloat(val);
}

struct SparseDmqQuantizer::QueryData {
    explicit QueryData(Allocator* allocator)
        : ids(allocator),
          values(allocator),
          byte_lookup(allocator),
          term_to_index(allocator),
          code_lut(allocator) {
    }

    Vector<uint32_t> ids;
    Vector<float> values;
    Vector<uint8_t> byte_lookup;
    Vector<uint32_t> term_to_index;
    Vector<float> code_lut;
    std::array<uint8_t, K_SMALL_QUERY> previous;
    bool hashed{false};
};

SparseDmqQuantizer::SparseDmqQuantizer(uint32_t term_id_limit,
                                       Allocator* allocator,
                                       uint32_t shared_codebook_threshold,
                                       DataTypes data_type)
    : Quantizer<SparseDmqQuantizer>(0, allocator),
      term_ids_(allocator),
      codebooks_(allocator),
      codebook_index_by_compact_id_(allocator),
      compact_id_by_term_id_(allocator),
      compact_id_lookup_(allocator),
      id_bits_(get_bits_for_value_limit(term_id_limit)),
      shared_codebook_threshold_(shared_codebook_threshold),
      data_type_(data_type) {
    this->metric_ = MetricType::METRIC_TYPE_IP;
    this->code_size_ = 0;
}

uint64_t
SparseDmqQuantizer::GetEncodedSize(const SparseVector& vector) const {
    return sizeof(EncodedHeader) + get_packed_size(vector.len_, id_bits_) + vector.len_;
}

uint32_t
SparseDmqQuantizer::GetEncodedLength(const uint8_t* codes) {
    EncodedHeader header;
    std::memcpy(&header, codes, sizeof(header));
    return header.len;
}

uint32_t
SparseDmqQuantizer::GetCompactId(uint32_t term_id) const {
    if (term_id < compact_id_lookup_.size() && compact_id_lookup_[term_id] != K_INVALID_INDEX) {
        return compact_id_lookup_[term_id];
    }
    auto iterator = compact_id_by_term_id_.find(term_id);
    CHECK_ARGUMENT(iterator != compact_id_by_term_id_.end(),
                   fmt::format("missing DMQ compact ID for term ID {}", term_id));
    return iterator->second;
}

uint32_t
SparseDmqQuantizer::GetCodebookIndex(uint32_t compact_id) const {
    CHECK_ARGUMENT(compact_id < codebook_index_by_compact_id_.size(),
                   fmt::format("invalid DMQ compact ID {}", compact_id));
    const uint32_t codebook_index = codebook_index_by_compact_id_[compact_id];
    CHECK_ARGUMENT(codebook_index < codebooks_.size(),
                   fmt::format("invalid DMQ codebook index {}", codebook_index));
    return codebook_index;
}

void
SparseDmqQuantizer::RebuildCompactIdLookup() {
    compact_id_by_term_id_.clear();
    compact_id_lookup_.clear();
    const auto high = std::lower_bound(term_ids_.begin(), term_ids_.end(), K_MAX_LOOKUP_VALUES);
    if (high != term_ids_.begin())
        compact_id_lookup_.reserve(static_cast<uint64_t>(*(high - 1)) + 1);
    for (uint32_t compact_id = 0; compact_id < term_ids_.size(); ++compact_id) {
        const auto [iterator, inserted] =
            compact_id_by_term_id_.emplace(term_ids_[compact_id], compact_id);
        (void)iterator;
        CHECK_ARGUMENT(inserted,
                       fmt::format("duplicate serialized DMQ term ID {}", term_ids_[compact_id]));
        AddCompactIdLookup(term_ids_[compact_id], compact_id);
    }
}

void
SparseDmqQuantizer::AddCompactIdLookup(uint32_t term_id, uint32_t compact_id) {
    if (term_id >= K_MAX_LOOKUP_VALUES) {
        return;
    }
    if (term_id >= compact_id_lookup_.size()) {
        compact_id_lookup_.resize(static_cast<uint64_t>(term_id) + 1, K_INVALID_INDEX);
    }
    compact_id_lookup_[term_id] = compact_id;
}

void
SparseDmqQuantizer::BuildCodebook(float* values, uint64_t length, Codebook* codebook) {
    codebook->thresholds.fill(0.0F);
    codebook->values.fill(0.0F);
    if (length == 0) {
        return;
    }
    std::sort(values, values + length);
    double sum = 0.0;
    double square_sum = 0.0;
    for (uint64_t index = 0; index < length; ++index) {
        sum += values[index];
        square_sum += static_cast<double>(values[index]) * values[index];
    }
    double total_weight = 0.0;
    for (uint64_t index = 0; index < length; ++index) {
        const double value = values[index];
        total_weight +=
            value * value * static_cast<double>(length) + square_sum - 2.0 * value * sum;
    }
    if (total_weight <= K_MIN_DENOMINATOR) {
        codebook->thresholds.fill(values[0]);
        codebook->values.fill(values[0]);
        return;
    }
    uint32_t partition = 1;
    double current_weight = 0.0;
    for (uint64_t index = 0; index < length && partition < CODEBOOK_SIZE * 2; ++index) {
        const double value = values[index];
        current_weight +=
            value * value * static_cast<double>(length) + square_sum - 2.0 * value * sum;
        while (current_weight * (CODEBOOK_SIZE * 2) + 1e-7 >= total_weight * partition) {
            if (((partition - 1) & 1U) != 0U) {
                codebook->thresholds[(partition - 1) / 2] = values[index];
            } else {
                codebook->values[(partition - 1) / 2] = values[index];
            }
            if (++partition == CODEBOOK_SIZE * 2) {
                break;
            }
        }
    }
    for (; partition < CODEBOOK_SIZE * 2; ++partition) {
        if (((partition - 1) & 1U) != 0U) {
            codebook->thresholds[(partition - 1) / 2] = values[length - 1];
        } else {
            codebook->values[(partition - 1) / 2] = values[length - 1];
        }
    }
}

uint8_t
SparseDmqQuantizer::EncodeResidual(float residual, const Codebook& codebook) {
    return static_cast<uint8_t>(
        std::lower_bound(codebook.thresholds.begin(), codebook.thresholds.end(), residual) -
        codebook.thresholds.begin());
}

float
SparseDmqQuantizer::DecodeValue(const VectorFactors& factors,
                                const Codebook& codebook,
                                uint8_t code) {
    return factors.mean + factors.alpha * codebook.values[code];
}

bool
SparseDmqQuantizer::TrainImpl(const float* data, uint64_t count) {
    CHECK_ARGUMENT(data != nullptr, "SparseDmqQuantizer training data is null");
    const auto* vectors = reinterpret_cast<const SparseVector*>(data);
    Vector<float> means(count, this->allocator_);
    UnorderedMap<uint32_t, uint32_t> term_indexes(this->allocator_);
    Vector<uint32_t> term_ids(this->allocator_);
    Vector<uint64_t> term_counts(this->allocator_);
    bool need_convert =
        (data_type_ == DataTypes::DATA_TYPE_FP16 || data_type_ == DataTypes::DATA_TYPE_BF16);
    for (uint64_t vector_index = 0; vector_index < count; ++vector_index) {
        const auto& vec = vectors[vector_index];
        double sum = 0.0;
        if (need_convert) {
            const auto* fp16_vals = reinterpret_cast<const uint16_t*>(vec.vals_);
            for (uint32_t index = 0; index < vec.len_; ++index) {
                sum += half_to_float(fp16_vals[index], data_type_);
            }
        } else {
            for (uint32_t index = 0; index < vec.len_; ++index) {
                sum += vec.vals_[index];
            }
        }
        means[vector_index] = vec.len_ == 0 ? 0.0F : static_cast<float>(sum / vec.len_);
        for (uint32_t index = 0; index < vec.len_; ++index) {
            const uint32_t term_id = vec.ids_[index];
            if (compact_id_by_term_id_.find(term_id) != compact_id_by_term_id_.end()) {
                continue;
            }
            auto [iterator, inserted] =
                term_indexes.emplace(term_id, static_cast<uint32_t>(term_ids.size()));
            if (inserted) {
                term_ids.push_back(term_id);
                term_counts.push_back(0);
            }
            ++term_counts[iterator->second];
        }
    }

    CHECK_ARGUMENT(
        term_ids_.empty() or term_ids.empty(),
        "SparseDmqQuantizer does not support adding new terms after compact IDs are assigned");
    Vector<uint32_t> sorted_term_indexes(term_ids.size(), this->allocator_);
    std::iota(sorted_term_indexes.begin(), sorted_term_indexes.end(), 0);
    std::sort(
        sorted_term_indexes.begin(),
        sorted_term_indexes.end(),
        [&term_ids](uint32_t left, uint32_t right) { return term_ids[left] < term_ids[right]; });

    bool has_shared_codebook = false;
    for (const uint32_t term_index : sorted_term_indexes) {
        if (term_counts[term_index] <= shared_codebook_threshold_) {
            has_shared_codebook = true;
            break;
        }
    }
    uint32_t training_bucket_count = has_shared_codebook ? 1 : 0;
    Vector<uint32_t> training_bucket_by_term(term_ids.size(), this->allocator_);
    for (const uint32_t term_index : sorted_term_indexes) {
        if (term_counts[term_index] <= shared_codebook_threshold_) {
            training_bucket_by_term[term_index] = 0;
        } else {
            training_bucket_by_term[term_index] = training_bucket_count++;
        }
    }

    Vector<uint64_t> bucket_counts(training_bucket_count, 0, this->allocator_);
    for (uint32_t term_index = 0; term_index < term_ids.size(); ++term_index) {
        bucket_counts[training_bucket_by_term[term_index]] += term_counts[term_index];
    }
    Vector<uint64_t> offsets(static_cast<uint64_t>(training_bucket_count) + 1, 0, this->allocator_);
    for (uint32_t bucket = 0; bucket < training_bucket_count; ++bucket) {
        offsets[bucket + 1] = offsets[bucket] + bucket_counts[bucket];
    }
    Vector<uint64_t> cursors(offsets.begin(), offsets.end(), this->allocator_);
    Vector<float> residuals(offsets.back(), this->allocator_);
    for (uint64_t vector_index = 0; vector_index < count; ++vector_index) {
        const auto& vec = vectors[vector_index];
        for (uint32_t index = 0; index < vec.len_; ++index) {
            auto iterator = term_indexes.find(vec.ids_[index]);
            if (iterator == term_indexes.end()) {
                continue;
            }
            const uint32_t bucket = training_bucket_by_term[iterator->second];
            float val =
                need_convert
                    ? half_to_float(reinterpret_cast<const uint16_t*>(vec.vals_)[index], data_type_)
                    : vec.vals_[index];
            residuals[cursors[bucket]++] = val - means[vector_index];
        }
    }

    const auto first_codebook_index = static_cast<uint32_t>(codebooks_.size());
    for (uint32_t bucket = 0; bucket < training_bucket_count; ++bucket) {
        codebooks_.emplace_back();
        BuildCodebook(
            residuals.data() + offsets[bucket], bucket_counts[bucket], &codebooks_.back());
    }
    term_ids_.reserve(term_ids.size());
    codebook_index_by_compact_id_.reserve(term_ids.size());
    for (const uint32_t term_index : sorted_term_indexes) {
        const uint32_t codebook_index = first_codebook_index + training_bucket_by_term[term_index];
        term_ids_.push_back(term_ids[term_index]);
        codebook_index_by_compact_id_.push_back(codebook_index);
    }
    if (!term_ids.empty())
        RebuildCompactIdLookup();
    id_bits_ = get_bits_for_value_count(term_ids_.size());
    this->is_trained_ = true;
    return true;
}

bool
SparseDmqQuantizer::EncodeOneImpl(const float* data, uint8_t* codes) const {
    const auto& vector = *reinterpret_cast<const SparseVector*>(data);
    SparseVector converted = vector;
    Vector<float> converted_vals(this->allocator_);
    if (data_type_ == DataTypes::DATA_TYPE_FP16 || data_type_ == DataTypes::DATA_TYPE_BF16) {
        const auto* fp16_vals = reinterpret_cast<const uint16_t*>(vector.vals_);
        converted_vals.resize(vector.len_);
        for (uint32_t i = 0; i < vector.len_; ++i) {
            converted_vals[i] = half_to_float(fp16_vals[i], data_type_);
        }
        converted.vals_ = converted_vals.data();
    }
    auto [ids, values] = sort_sparse_vector(converted, this->allocator_);
    EncodedHeader header;
    header.len = vector.len_;
    double sum = std::accumulate(values.begin(), values.end(), 0.0);
    header.factors.mean = vector.len_ == 0 ? 0.0F : static_cast<float>(sum / vector.len_);
    auto* packed_ids = codes + sizeof(header);
    const uint64_t id_bytes = get_packed_size(vector.len_, id_bits_);
    std::fill_n(packed_ids, id_bytes, 0);
    auto* value_codes = packed_ids + id_bytes;
    double numerator = 0.0;
    double denominator = 0.0;
    for (uint32_t index = 0; index < vector.len_; ++index) {
        const uint32_t compact_id = GetCompactId(ids[index]);
        const uint32_t codebook_index = GetCodebookIndex(compact_id);
        store_packed(packed_ids, index, id_bits_, compact_id);
        const auto& codebook = codebooks_[codebook_index];
        const float residual = values[index] - header.factors.mean;
        value_codes[index] = EncodeResidual(residual, codebook);
        numerator += static_cast<double>(residual) * residual;
        denominator += static_cast<double>(codebook.values[value_codes[index]]) * residual;
    }
    header.factors.alpha = std::abs(denominator) <= K_MIN_DENOMINATOR
                               ? 0.0F
                               : static_cast<float>(numerator / denominator);
    std::memcpy(codes, &header, sizeof(header));
    return true;
}

bool
SparseDmqQuantizer::DecodeOneImpl(const uint8_t* codes, float* data) const {
    auto* vector = reinterpret_cast<SparseVector*>(data);
    EncodedHeader header;
    std::memcpy(&header, codes, sizeof(header));
    vector->len_ = 0;
    vector->ids_ =
        static_cast<uint32_t*>(this->allocator_->Allocate(sizeof(uint32_t) * header.len));
    vector->vals_ = static_cast<float*>(this->allocator_->Allocate(sizeof(float) * header.len));
    const auto* packed_ids = codes + sizeof(header);
    const auto* value_codes = packed_ids + get_packed_size(header.len, id_bits_);
    PackedReader id_reader(packed_ids, id_bits_);
    for (uint32_t index = 0; index < header.len; ++index) {
        const uint32_t compact_id = id_reader.Read();
        CHECK_ARGUMENT(compact_id < term_ids_.size(),
                       fmt::format("invalid DMQ compact ID {}", compact_id));
        const uint32_t codebook_index = GetCodebookIndex(compact_id);
        const auto term = term_ids_[compact_id];
        const auto val =
            DecodeValue(header.factors, codebooks_[codebook_index], value_codes[index]);
        if (vector->len_ && vector->ids_[vector->len_ - 1] == term) {
            vector->vals_[vector->len_ - 1] += val;
        } else {
            vector->ids_[vector->len_] = term;
            vector->vals_[vector->len_++] = val;
        }
    }
    return true;
}

bool
SparseDmqQuantizer::EncodeBatchImpl(const float* /*data*/, uint8_t* /*codes*/, uint64_t /*count*/) {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        "variable-length DMQ codes do not support EncodeBatchImpl");
}

bool
SparseDmqQuantizer::DecodeBatchImpl(const uint8_t* /*codes*/, float* /*data*/, uint64_t /*count*/) {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        "variable-length DMQ codes do not support DecodeBatchImpl");
}

float
SparseDmqQuantizer::ComputeImpl(const uint8_t* codes1, const uint8_t* codes2) const {
    EncodedHeader left;
    EncodedHeader right;
    std::memcpy(&left, codes1, sizeof(left));
    std::memcpy(&right, codes2, sizeof(right));
    const auto* left_ids = codes1 + sizeof(left);
    const auto* right_ids = codes2 + sizeof(right);
    const auto* left_codes = left_ids + get_packed_size(left.len, id_bits_);
    const auto* right_codes = right_ids + get_packed_size(right.len, id_bits_);
    if (left.len == 0 || right.len == 0) {
        return 1.0F;
    }
    PackedReader left_reader(left_ids, id_bits_);
    PackedReader right_reader(right_ids, id_bits_);
    uint32_t left_index = 0;
    uint32_t right_index = 0;
    uint32_t left_id = left_reader.Read();
    uint32_t right_id = right_reader.Read();
    float product = 0.0F;
    while (left_index < left.len && right_index < right.len) {
        if (left_id < right_id) {
            ++left_index;
            if (left_index < left.len) {
                left_id = left_reader.Read();
            }
        } else if (left_id > right_id) {
            ++right_index;
            if (right_index < right.len) {
                right_id = right_reader.Read();
            }
        } else {
            const uint32_t codebook_index = GetCodebookIndex(left_id);
            const auto& codebook = codebooks_[codebook_index];
            const auto id = left_id;
            float lv = 0.f, rv = 0.f;
            do {
                lv += DecodeValue(left.factors, codebook, left_codes[left_index++]);
                if (left_index < left.len)
                    left_id = left_reader.Read();
            } while (left_index < left.len && left_id == id);
            do {
                rv += DecodeValue(right.factors, codebook, right_codes[right_index++]);
                if (right_index < right.len)
                    right_id = right_reader.Read();
            } while (right_index < right.len && right_id == id);
            product += lv * rv;
        }
    }
    return 1.0F - product;
}

void
SparseDmqQuantizer::ProcessQueryImpl(const float* query,
                                     Computer<SparseDmqQuantizer>& computer) const {
    void* memory = this->allocator_->Allocate(sizeof(QueryData));
    auto* query_data = new (memory) QueryData(this->allocator_);
    const auto& sv = *reinterpret_cast<const SparseVector*>(query);
    SparseVector converted = sv;
    Vector<float> converted_vals(this->allocator_);
    if (data_type_ == DataTypes::DATA_TYPE_FP16 || data_type_ == DataTypes::DATA_TYPE_BF16) {
        const auto* fp16_vals = reinterpret_cast<const uint16_t*>(sv.vals_);
        converted_vals.resize(sv.len_);
        for (uint32_t i = 0; i < sv.len_; ++i) {
            converted_vals[i] = half_to_float(fp16_vals[i], data_type_);
        }
        converted.vals_ = converted_vals.data();
    }
    auto [ids, values] = sort_sparse_vector(converted, this->allocator_);
    uint32_t matched = 0;
    for (uint32_t index = 0; index < ids.size(); ++index) {
        const auto term = ids[index];
        uint32_t compact = K_INVALID_INDEX;
        if (term < compact_id_lookup_.size()) {
            compact = compact_id_lookup_[term];
        } else if (term >= K_MAX_LOOKUP_VALUES) {
            const auto it = compact_id_by_term_id_.find(term);
            if (it != compact_id_by_term_id_.end())
                compact = it->second;
        }
        if (compact == K_INVALID_INDEX)
            continue;
        ids[matched] = compact;
        values[matched++] = values[index];
    }
    ids.resize(matched);
    values.resize(matched);
    query_data->ids = std::move(ids);
    query_data->values = std::move(values);
    if (matched != 0 && matched <= K_SMALL_QUERY && query_data->ids.back() >= K_QUERY_BUCKETS) {
        // Keep the lookup cache resident even when a short query touches a large vocabulary.
        // Chain collisions by query position and always compare the full compact ID.
        query_data->hashed = true;
        query_data->byte_lookup.assign(K_QUERY_BUCKETS, K_BYTE_MISS);
        const bool merge_order = query_data->ids.back() >= K_MAX_LOOKUP_VALUES;
        for (uint32_t i = 0; i < matched; ++i) {
            // Preserve duplicate-query semantics of the previous dense and merge paths.
            const auto index = merge_order ? matched - 1 - i : i;
            auto& bucket = query_data->byte_lookup[query_data->ids[index] & (K_QUERY_BUCKETS - 1)];
            query_data->previous[index] = bucket;
            bucket = static_cast<uint8_t>(index);
        }
    } else if (matched != 0 && query_data->ids.back() < K_MAX_LOOKUP_VALUES) {
        // Reserve the largest index as a miss. A byte covers positions 0 through 254.
        auto fill_lookup = [&](auto& lookup, auto missing) {
            lookup.assign(query_data->ids.back() + 1, missing);
            for (uint32_t index = 0; index < query_data->ids.size(); ++index) {
                lookup[query_data->ids[index]] = static_cast<decltype(missing)>(index);
            }
        };
        if (query_data->ids.size() <= std::numeric_limits<uint8_t>::max()) {
            fill_lookup(query_data->byte_lookup, std::numeric_limits<uint8_t>::max());
        } else {
            fill_lookup(query_data->term_to_index, K_INVALID_INDEX);
        }
    }
    // For a single shared codebook, compute products only for actual matches.
    if (codebooks_.size() > 1) {
        query_data->code_lut.resize(static_cast<uint64_t>(query_data->ids.size()) * CODEBOOK_SIZE,
                                    0.0F);
        for (uint32_t index = 0; index < query_data->ids.size(); ++index) {
            const uint32_t codebook_index = GetCodebookIndex(query_data->ids[index]);
            const auto& codebook = codebooks_[codebook_index];
            for (uint32_t code = 0; code < CODEBOOK_SIZE; ++code) {
                query_data->code_lut[static_cast<uint64_t>(index) * CODEBOOK_SIZE + code] =
                    query_data->values[index] * codebook.values[code];
            }
        }
    }
    computer.buf_ = reinterpret_cast<uint8_t*>(query_data);
}

void
SparseDmqQuantizer::ComputeDistImpl(Computer<SparseDmqQuantizer>& computer,
                                    const uint8_t* codes,
                                    float* dists) const {
    const auto& query = *reinterpret_cast<const QueryData*>(computer.buf_);
    EncodedHeader header;
    std::memcpy(&header, codes, sizeof(header));
    const auto* packed_ids = codes + sizeof(header);
    const auto* value_codes = packed_ids + get_packed_size(header.len, id_bits_);
    float query_sum = 0.0F;
    float qualifier_product = 0.0F;
    auto accumulate_match = [&](uint32_t index, uint8_t code) {
        const auto weight = query.values[index];
        query_sum += weight;
        if (query.code_lut.empty()) {
            // Round to float just like a stored LUT entry, even with FMA enabled.
            volatile float product = weight * codebooks_.front().values[code];
            qualifier_product += product;
        } else {
            qualifier_product +=
                query.code_lut[static_cast<uint64_t>(index) * CODEBOOK_SIZE + code];
        }
    };
    // Choose the matching strategy once per row. Large vocabularies use a sorted
    // merge instead of a dense lookup, but can use the same packed-ID decoder.
    auto scan = [&](auto visit) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        // A 32-bit load covers a <=24-bit ID at any bit offset. Even the last
        // load stays within this record because at least four value bytes follow.
        if (id_bits_ > 0 && id_bits_ <= 24 && header.len >= 4) {
            const uint32_t mask = (1U << id_bits_) - 1U;
            uint64_t pos = 0;
            for (uint32_t j = 0; j < header.len; ++j, pos += id_bits_) {
                uint32_t word;
                std::memcpy(&word, packed_ids + (pos >> 3), sizeof(word));
                const auto id = (word >> (pos & 7U)) & mask;
                if (!visit(id, j)) {
                    break;
                }
            }
            return;
        }
#endif
        PackedReader id_reader(packed_ids, id_bits_);
        for (uint32_t j = 0; j < header.len; ++j) {
            if (!visit(id_reader.Read(), j)) {
                break;
            }
        }
    };
    auto scan_lookup = [&](const auto& lookup, auto missing) {
        scan([&](uint32_t id, uint32_t j) {
            if (id < lookup.size() && lookup[id] != missing) {
                accumulate_match(lookup[id], value_codes[j]);
            }
            return true;
        });
    };
    if (query.hashed) {
        scan([&](uint32_t id, uint32_t j) {
            auto index = query.byte_lookup[id & (K_QUERY_BUCKETS - 1)];
            while (index != K_BYTE_MISS) {
                if (query.ids[index] == id) {
                    accumulate_match(index, value_codes[j]);
                    break;
                }
                index = query.previous[index];
            }
            return true;
        });
    } else if (!query.byte_lookup.empty()) {
        scan_lookup(query.byte_lookup, std::numeric_limits<uint8_t>::max());
    } else if (!query.term_to_index.empty()) {
        scan_lookup(query.term_to_index, K_INVALID_INDEX);
    } else {
        uint32_t query_index = 0;
        scan([&](uint32_t id, uint32_t j) {
            while (query_index < query.ids.size() && query.ids[query_index] < id) {
                ++query_index;
            }
            if (query_index == query.ids.size()) {
                return false;
            }
            if (query.ids[query_index] == id) {
                accumulate_match(query_index, value_codes[j]);
            }
            return true;
        });
    }
    dists[0] = 1.0F - (header.factors.mean * query_sum + header.factors.alpha * qualifier_product);
}

void
SparseDmqQuantizer::ReleaseComputerImpl(Computer<SparseDmqQuantizer>& computer) const {
    if (computer.buf_ != nullptr) {
        auto* query = reinterpret_cast<QueryData*>(computer.buf_);
        query->~QueryData();
        this->allocator_->Deallocate(query);
        computer.buf_ = nullptr;
    }
}

void
SparseDmqQuantizer::SerializeImpl(StreamWriter& writer) {
    StreamWriter::WriteObj(writer, shared_codebook_threshold_);
    StreamWriter::WriteObj(writer, id_bits_);
    StreamWriter::WriteVector(writer, term_ids_);
    StreamWriter::WriteVector(writer, codebook_index_by_compact_id_);
    StreamWriter::WriteVector(writer, codebooks_);
}

void
SparseDmqQuantizer::DeserializeImpl(StreamReader& reader) {
    StreamReader::ReadObj(reader, shared_codebook_threshold_);
    StreamReader::ReadObj(reader, id_bits_);
    StreamReader::ReadVector(reader, term_ids_);
    StreamReader::ReadVector(reader, codebook_index_by_compact_id_);
    StreamReader::ReadVector(reader, codebooks_);
    CHECK_ARGUMENT(term_ids_.size() == codebook_index_by_compact_id_.size(),
                   "serialized DMQ term and codebook mappings are inconsistent");
    CHECK_ARGUMENT(id_bits_ != 0, "serialized DMQ compact ID width is out of range");
    CHECK_ARGUMENT(id_bits_ <= 32, "serialized DMQ compact ID width is out of range");
    const bool empty_untrained_model = not this->is_trained_ && term_ids_.empty();
    if (not empty_untrained_model) {
        CHECK_ARGUMENT(id_bits_ == get_bits_for_value_count(term_ids_.size()),
                       "serialized DMQ compact ID width is inconsistent");
    }
    CHECK_ARGUMENT(term_ids_.empty() == codebooks_.empty(),
                   "serialized DMQ term and codebook counts are inconsistent");
    for (uint32_t compact_id = 0; compact_id < term_ids_.size(); ++compact_id) {
        CHECK_ARGUMENT(codebook_index_by_compact_id_[compact_id] < codebooks_.size(),
                       fmt::format("invalid serialized DMQ codebook index {}",
                                   codebook_index_by_compact_id_[compact_id]));
        if (compact_id != 0) {
            CHECK_ARGUMENT(term_ids_[compact_id - 1] < term_ids_[compact_id],
                           "serialized DMQ term IDs are not strictly ordered");
        }
    }
    RebuildCompactIdLookup();
}

std::string
SparseDmqQuantizer::NameImpl() {
    return "dmq8";
}

uint64_t
SparseDmqQuantizer::GetMemoryUsage() const {
    return sizeof(*this) + term_ids_.capacity() * sizeof(uint32_t) +
           codebooks_.capacity() * sizeof(Codebook) +
           codebook_index_by_compact_id_.capacity() * sizeof(uint32_t) +
           compact_id_by_term_id_.size() * sizeof(std::pair<uint32_t, uint32_t>) +
           compact_id_lookup_.capacity() * sizeof(uint32_t);
}

void
SparseDmqQuantizer::ExportModel(const SparseDmqQuantizer& other) {
    id_bits_ = other.id_bits_;
    shared_codebook_threshold_ = other.shared_codebook_threshold_;
    data_type_ = other.data_type_;
    term_ids_ = other.term_ids_;
    codebooks_ = other.codebooks_;
    codebook_index_by_compact_id_ = other.codebook_index_by_compact_id_;
    RebuildCompactIdLookup();
    this->is_trained_ = other.is_trained_;
}

// Build-only calibration. All transient term statistics and fit weights are
// discarded before search. The native serialized representation is unchanged.
void
SparseDmqQuantizer::EncodeRetrievalBatch(const SparseVector* rows,
                                         uint64_t count,
                                         const uint64_t* offsets,
                                         uint8_t* codes,
                                         std::istream& input,
                                         const std::string& mode,
                                         SafeThreadPool* pool,
                                         uint32_t threads) {
    CHECK_ARGUMENT(count > 0 && rows != nullptr && offsets != nullptr && codes != nullptr,
                   "Invalid batch for retrieval-calibrated DMQ");
    CHECK_ARGUMENT(
        (data_type_ == DataTypes::DATA_TYPE_FLOAT || data_type_ == DataTypes::DATA_TYPE_SPARSE) &&
            this->is_trained_ &&
            (term_ids_.empty() ? codebooks_.empty() : codebooks_.size() == 1) &&
            shared_codebook_threshold_ == std::numeric_limits<uint32_t>::max(),
        "Offline model needs a single shared book, FP32 input, and UINT32_MAX threshold");
    hard_dmq::Model model;
    if (mode == "uniform") {
        for (uint32_t i = 0; i < 256; ++i) model.u[i] = static_cast<float>(i) / 255.0F;
    } else {
        input >> model.starts >> model.refine >> model.tail;
        for (auto& v : model.u) input >> v;
        for (auto& v : model.weight) input >> v;
        CHECK_ARGUMENT(input && model.starts >= 1 && model.starts <= 256 && model.refine >= 0 &&
                           model.refine <= 10 && model.tail >= 0 && model.tail <= 16 &&
                           model.u[0] == 0.0F && model.u.back() == 1.0F,
                       "Invalid retrieval DMQ model header");
        for (uint32_t k = 1; k < 256; ++k) {
            CHECK_ARGUMENT(model.u[k] - model.u[k - 1] > 1e-4F, "Invalid retrieval DMQ centers");
        }
        for (auto w : model.weight) {
            CHECK_ARGUMENT(w > 0.0F && w < 1e6F, "Invalid retrieval DMQ weight");
        }
        CHECK_ARGUMENT(mode == "dual" || mode == "strict", "unknown DMQ plan");
    }
    // Training on all-empty documents creates no vocabulary or codebook. Preserve
    // that representation on disk and still validate the calibration file above.
    if (term_ids_.empty()) {
        const EncodedHeader empty{};
        for (uint64_t i = 0; i < count; ++i) {
            CHECK_ARGUMENT(rows[i].len_ == 0 && offsets[i + 1] >= offsets[i] &&
                               offsets[i + 1] - offsets[i] == sizeof(empty),
                           "Invalid empty retrieval DMQ row");
            std::memcpy(codes + offsets[i], &empty, sizeof(empty));
        }
        return;
    }
    model.setup();
    const hard_dmq::Config cfg{
        mode == "dual" ? 12 : (mode == "strict" ? 96 : 0), 1.f, .04f, int(mode == "strict")};
    const hard_dmq::PairTable table(model);
    Vector<uint64_t> freq(term_ids_.size(), 0, allocator_);
    Vector<float> high(term_ids_.size(), 0.0F, allocator_);
    for (uint64_t i = 0; i < count; ++i) {
        const auto& d = rows[i];
        CHECK_ARGUMENT(
            offsets[i + 1] >= offsets[i] && offsets[i + 1] - offsets[i] == GetEncodedSize(d),
            "Invalid retrieval DMQ row length");
        for (uint32_t j = 0; j < d.len_; ++j) {
            CHECK_ARGUMENT(
                std::isfinite(d.vals_[j]) && d.vals_[j] >= 0 &&
                    d.vals_[j] <= std::numeric_limits<float>::max() / 8,
                "Retrieval DMQ expects finite nonnegative sparse input within FP32 range");
            auto k = GetCompactId(d.ids_[j]);
            ++freq[k];
            high[k] = std::max(high[k], d.vals_[j]);
        }
    }
    codebooks_.front().values = model.u;
    codebooks_.front().thresholds = model.cuts;
    // Each worker writes disjoint, pre-sized records. Respect the index build pool
    // and its inline execution policy, including builds invoked from a pool task.
    constexpr uint64_t block = 4096;
    std::atomic<uint64_t> next{0};
    auto encode_rows = [&] {
        for (auto start = next.fetch_add(block); start < count; start = next.fetch_add(block)) {
            const auto end = std::min(count, start + block);
            for (uint64_t i = start; i < end; ++i) {
                const auto& d = rows[i];
                auto* dst = codes + offsets[i];
                if (d.len_ == 0) {
                    EncodedHeader empty{};
                    std::memcpy(dst, &empty, sizeof(empty));
                    continue;
                }
                auto [ids, x] = sort_sparse_vector(d, allocator_);
                CHECK_ARGUMENT(std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
                               "Retrieval DMQ expects distinct IDs");
                auto [lo, hi] = std::minmax_element(x.begin(), x.end());
                const float span = *hi - *lo;
                std::vector<float> weight(d.len_);
                auto* packed = dst + sizeof(EncodedHeader);
                const auto bytes = get_packed_size(d.len_, id_bits_);
                std::fill_n(packed, bytes, 0);
                for (uint32_t j = 0; j < d.len_; ++j) {
                    auto key = GetCompactId(ids[j]);
                    const float z = span > 0 ? (x[j] - *lo) / span : 0;
                    const float rel = high[key] > 0 ? x[j] / high[key] : 0;
                    weight[j] =
                        model.weight[hard_dmq::key(z, static_cast<double>(freq[key]) / count, rel)];
                }
                if (mode == "uniform") {
                    EncodedHeader uniform{};
                    uniform.len = d.len_;
                    uniform.factors.mean = *lo;
                    uniform.factors.alpha = span;
                    std::memcpy(dst, &uniform, sizeof(uniform));
                    for (uint32_t j = 0; j < d.len_; ++j) {
                        store_packed(packed, j, id_bits_, GetCompactId(ids[j]));
                        packed[bytes + j] =
                            EncodeResidual(span > 0 ? (x[j] - *lo) / span : 0, codebooks_.front());
                    }
                    continue;
                }
                auto encoded = hard_dmq::search(x.data(), weight.data(), d.len_, model, table, cfg);
                EncodedHeader header{};
                header.len = d.len_;
                header.factors.mean = encoded.b;
                header.factors.alpha = encoded.a;
                std::memcpy(dst, &header, sizeof(header));
                uint32_t pos = 0;
                for (uint32_t j = 0; j < d.len_; ++j) {
                    for (int code : {encoded.primary[j], encoded.extra[j]})
                        if (code >= 0) {
                            CHECK_ARGUMENT(pos < d.len_, "Too many DMQ codes");
                            store_packed(packed, pos, id_bits_, GetCompactId(ids[j]));
                            packed[bytes + pos++] = uint8_t(code);
                        }
                }
                CHECK_ARGUMENT(pos == d.len_, "Wrong DMQ code count");
            }
        }
    };
    const auto workers = std::min<uint64_t>(threads, (count + block - 1) / block);
    if (workers < 2 || !pool || pool->RequiresInlineExecution()) {
        encode_rows();
        return;
    }
    TaskBatch batch(*pool, workers - 1);
    for (uint64_t i = 1; i < workers; ++i) {
        batch.Submit(encode_rows);
    }
    encode_rows();
    batch.Run();
}

}  // namespace vsag
