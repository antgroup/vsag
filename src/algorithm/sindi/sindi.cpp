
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

#include "sindi.h"

#include <nlohmann/json.hpp>

#include "io/memory_block_io/memory_block_io_parameter.h"
#include "io/memory_io/memory_io_parameter.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/tlv_section.h"
#include "vsag_exception.h"

namespace vsag {
namespace {
SINDIV2ParameterPtr
make_memory_parameters(const SINDIParameterPtr& legacy) {
    CHECK_ARGUMENT(legacy != nullptr, "SINDI parameters are required");
    auto param = std::make_shared<SINDIV2Parameter>();
    static_cast<SindiStorageOptions&>(*param) = *legacy;
    param->use_quantization = legacy->sparse_value_quant_type != SparseValueQuantizationType::FP32;
    param->term_io_parameter = std::make_shared<MemoryIOParameter>();
    param->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    return param;
}
}  // namespace
ParamPtr
SINDI::CheckAndMappingExternalParam(const JsonType& external_param,
                                    const IndexCommonParam& common_param) {
    static const std::unordered_set<std::string> supported_keys = {
        SPARSE_TERM_ID_LIMIT,
        SPARSE_DOC_PRUNE_RATIO,
        SPARSE_TERM_PRUNE_RATIO,
        SPARSE_TERM_RETAIN_THRESHOLD,
        USE_REORDER_KEY,
        USE_QUANTIZATION,
        SPARSE_WINDOW_SIZE,
        SPARSE_AVG_DOC_TERM_LENGTH,
        SINDI_LEGACY_WINDOW_SIZE,
        SPARSE_DESERIALIZE_WITHOUT_FOOTER,
        SPARSE_DESERIALIZE_WITHOUT_BUFFER,
        SPARSE_REMAP_TERM_IDS,
        SPARSE_RERANK_TYPE,
        SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD,
        SPARSE_IMMUTABLE,
    };
    for (const auto& [key, value] : external_param.GetInnerJson()->items()) {
        (void)value;
        CHECK_ARGUMENT(supported_keys.find(key) != supported_keys.end(),
                       fmt::format("invalid config param: {}", key));
    }
    // SINDI does not serialize extra-info records, so accepting them would silently drop them on
    // the next save.
    CHECK_ARGUMENT(common_param.extra_info_size_ == 0,
                   "sindi does not support extra_info_size > 0; use sindi_v2 instead");
    auto ptr = std::make_shared<SINDIParameter>();
    ptr->FromJson(external_param);
    return ptr;
}

SINDI::SINDI(const SINDIParameterPtr& param, const IndexCommonParam& common)
    : SINDIV2(make_memory_parameters(param), common) {
}

InnerIndexPtr
SINDI::Clone(const IndexCommonParam& common) {
    auto clone =
        std::make_shared<SINDI>(std::make_shared<SINDIParameter>(legacy_parameters()), common);
    clone->Deserialize(Serialize());
    return clone;
}

void
SINDI::Serialize(StreamWriter& writer) const {
    std::shared_lock rlock(this->global_mutex_);

    // Old readers cannot represent tombstones. Upgrade the entire image in that case.
    if (GetNumberRemoved() != 0) {
        rlock.unlock();
        SINDIV2::Serialize(writer);
        return;
    }
    if (cur_element_count_ == 0) {
        const auto cur_element_count = cur_element_count_.load();
        StreamWriter::WriteObj(writer, cur_element_count);
        if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
            StreamWriter::WriteObj(writer, quantization_params_->min_val);
            StreamWriter::WriteObj(writer, quantization_params_->max_val);
            StreamWriter::WriteObj(writer, quantization_params_->diff);
        }
        uint32_t window_term_list_size = 0;
        StreamWriter::WriteObj(writer, window_term_list_size);
        label_table_->Serialize(writer);

        auto metadata = std::make_shared<Metadata>();
        metadata->SetEmptyIndex(true);
        auto footer = std::make_shared<Footer>(metadata);
        footer->Write(writer);
        return;
    }

    serialize_windows(writer);
    label_table_->Serialize(writer);

    if (use_reorder_) {
        rerank_flat_->Serialize(writer);
    }

    if (remap_term_ids_ && term_id_mapper_) {
        term_id_mapper_->Serialize(writer);
    }
    if (metadata_filter_.HasHostMetadata()) {
        metadata_filter_.SerializeHostMetadata(writer);
    } else if (metadata_filter_.HasTimeMetadata()) {
        metadata_filter_.SerializeTimeMetadata(writer);
    }

    JsonType jsonify_basic_info;
    jsonify_basic_info[INDEX_PARAM].SetString(legacy_parameters().ToString());
    jsonify_basic_info[EXTRA_INFO_SIZE].SetInt(static_cast<int64_t>(extra_info_size_));
    // Persist the common fields so the index can be rebuilt from the footer alone. Sparse
    // indexes also take float16/bfloat16 values, which change how inputs are read.
    jsonify_basic_info["data_type"].SetInt(static_cast<int64_t>(data_type_));
    jsonify_basic_info[DIM].SetInt(static_cast<int64_t>(dim_));
    jsonify_basic_info["metric"].SetInt(static_cast<int64_t>(metric_));
    jsonify_basic_info[SINDI_POSTING_LIST_FORMAT_VERSION_KEY].SetInt(
        SINDI_SORTED_POSTING_LIST_FORMAT_VERSION);
    if (use_reorder_ && rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
        jsonify_basic_info[SINDI_RERANK_FLAT_FORMAT_KEY].SetInt(SINDI_RERANK_FLAT_FORMAT_DMQ);
    } else if (use_reorder_) {
        jsonify_basic_info[SINDI_RERANK_FLAT_FORMAT_KEY].SetInt(SINDI_RERANK_FLAT_FORMAT_DATACELL);
    }
    if (metadata_filter_.HasHostMetadata()) {
        jsonify_basic_info[SINDI_HAS_HOST_METADATA_KEY].SetBool(true);
    } else if (metadata_filter_.HasTimeMetadata()) {
        jsonify_basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].SetInt(
            SINDI_TIME_METADATA_FORMAT_VERSION);
    }
    write_index_footer(writer, jsonify_basic_info);
}

MetadataPtr
SINDI::collect_streaming_header() const {
    if (GetNumberRemoved() != 0) {
        return SINDIV2::collect_streaming_header();
    }
    auto metadata = std::make_shared<Metadata>();
    metadata->Set("format", "vsag_stream_v1");
    metadata->Set("index_name", this->GetName());

    JsonType basic_info;
    basic_info[INDEX_PARAM].SetString(legacy_parameters().ToString());
    basic_info["dim"].SetInt(dim_);
    basic_info["metric"].SetInt(static_cast<int64_t>(metric_));
    basic_info["data_type"].SetInt(static_cast<int64_t>(data_type_));
    basic_info["extra_info_size"].SetInt(static_cast<int64_t>(extra_info_size_));
    basic_info["cur_element_count"].SetInt(this->cur_element_count_.load());
    basic_info["use_reorder"].SetBool(this->use_reorder_);
    basic_info["remap_term_ids"].SetBool(this->remap_term_ids_);
    basic_info[SINDI_POSTING_LIST_FORMAT_VERSION_KEY].SetInt(
        SINDI_SORTED_POSTING_LIST_FORMAT_VERSION);
    if (use_reorder_) {
        const auto rerank_format = rerank_type_ == SPARSE_RERANK_TYPE_DMQ8
                                       ? SINDI_RERANK_FLAT_FORMAT_DMQ
                                       : SINDI_RERANK_FLAT_FORMAT_DATACELL;
        basic_info[SINDI_RERANK_FLAT_FORMAT_KEY].SetInt(rerank_format);
    }
    if (metadata_filter_.HasHostMetadata()) {
        basic_info[SINDI_HAS_HOST_METADATA_KEY].SetBool(true);
    }
    if (metadata_filter_.HasTimeMetadata()) {
        basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].SetInt(
            SINDI_TIME_METADATA_FORMAT_VERSION);
    }
    metadata->Set(BASIC_INFO, basic_info);

    JsonType manifest;
    auto windows_tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_WINDOWS);
    auto label_tag = static_cast<uint32_t>(StreamSerializationTag::LABEL_TABLE);
    AppendStreamingManifestBlock(manifest,
                                 windows_tag,
                                 StreamSerializationBlockCurrentVersion(windows_tag),
                                 StreamSerializationTagCritical(windows_tag));
    AppendStreamingManifestBlock(manifest,
                                 label_tag,
                                 StreamSerializationBlockCurrentVersion(label_tag),
                                 StreamSerializationTagCritical(label_tag));
    if (this->use_reorder_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_RERANK_INDEX);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    if (this->remap_term_ids_ && this->term_id_mapper_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_TERM_ID_MAPPER);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    if (metadata_filter_.HasHostMetadata()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_HOST_METADATA);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    if (metadata_filter_.HasTimeMetadata()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_TIME_METADATA);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    metadata->Set("block_manifest", manifest);
    metadata->SetEmptyIndex(this->GetNumElements() == 0);
    return metadata;
}

void
SINDI::serialize_windows(StreamWriter& writer) const {
    auto cur_element_count = cur_element_count_.load();
    StreamWriter::WriteObj(writer, cur_element_count);

    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        StreamWriter::WriteObj(writer, quantization_params_->min_val);
        StreamWriter::WriteObj(writer, quantization_params_->max_val);
        StreamWriter::WriteObj(writer, quantization_params_->diff);
    }

    const uint32_t window_term_list_size =
        term_datacell_ == nullptr ? 0 : term_datacell_->GetWindowCount();
    StreamWriter::WriteObj(writer, window_term_list_size);
    if (auto immutable = std::dynamic_pointer_cast<ImmutableSindiTermDataCell>(term_datacell_)) {
        immutable->SerializeWindows(writer);
    } else {
        get_mutable_term_datacell()->SerializeWindows(writer);
    }
}

void
SINDI::serialize_streaming_body(StreamWriter& writer) const {
    if (GetNumberRemoved() != 0) {
        SINDIV2::serialize_streaming_body(writer);
        return;
    }
    std::shared_lock rlock(this->global_mutex_);

    auto windows_tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_WINDOWS);
    auto label_tag = static_cast<uint32_t>(StreamSerializationTag::LABEL_TABLE);
    WriteStreamingBlock(
        writer, windows_tag, StreamSerializationTagCritical(windows_tag), [this](StreamWriter& w) {
            this->serialize_windows(w);
        });
    WriteStreamingBlock(
        writer, label_tag, StreamSerializationTagCritical(label_tag), [this](StreamWriter& w) {
            this->label_table_->Serialize(w);
        });
    if (this->use_reorder_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_RERANK_INDEX);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& w) {
                this->rerank_flat_->Serialize(w);
            });
    }
    if (this->remap_term_ids_ && this->term_id_mapper_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_TERM_ID_MAPPER);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& w) {
                this->term_id_mapper_->Serialize(w);
            });
    }
    if (metadata_filter_.HasHostMetadata()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_HOST_METADATA);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block) {
                metadata_filter_.SerializeHostMetadata(block);
            });
    }
    if (metadata_filter_.HasTimeMetadata()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_TIME_METADATA);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block) {
                metadata_filter_.SerializeTimeMetadata(block);
            });
    }
}

}  // namespace vsag
