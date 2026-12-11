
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

#include <vsag/vsag.h>

#include <argparse/argparse.hpp>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "analyzer/index_inspector.h"
#include "impl/logger/logger.h"

using namespace vsag;

constexpr static const char* DEFAULT_BUILD_PARAM = "default";
constexpr static const char* DEFAULT_SEARCH_PARAM = "default";
constexpr static const char* EMPTY_QUERY_PATH = "empty";
constexpr static const char* EMPTY_OPTIONAL_PATH = "";
constexpr static const char* QUERY_DATA_TYPE_AUTO = "auto";

std::streamsize
to_stream_size(size_t bytes) {
    return static_cast<std::streamsize>(bytes);
}

void
parse_args(argparse::ArgumentParser& parser, int argc, char** argv) {
    parser.add_argument<std::string>("--index_path", "-i")
        .required()
        .help("The index path for load or save");

    parser.add_argument<std::string>("--build_parameter", "-bp")
        .default_value(DEFAULT_BUILD_PARAM)
        .help(
            "The parameter for build index, "
            "if not set, will use default parameter in index file");

    parser.add_argument<std::string>("--query_path", "-qp")
        .default_value(EMPTY_QUERY_PATH)
        .help("The query dataset path, if not set, will not do query analysis");

    parser.add_argument<std::string>("--query_data_type")
        .default_value(std::string(QUERY_DATA_TYPE_AUTO))
        .help("Query dataset type: auto, dense, sparse");

    parser.add_argument<std::string>("--base_path")
        .default_value(std::string(EMPTY_OPTIONAL_PATH))
        .help("Optional sparse base dataset path for SINDI analyze");

    parser.add_argument<std::string>("--groundtruth_path")
        .default_value(std::string(EMPTY_OPTIONAL_PATH))
        .help("Optional ground truth path for analyze");

    parser.add_argument<std::string>("--save_groundtruth_path")
        .default_value(std::string(EMPTY_OPTIONAL_PATH))
        .help("Optional output path for generated ground truth");

    parser.add_argument<std::string>("--search_parameter", "-sp")
        .default_value(DEFAULT_SEARCH_PARAM)
        .help("The parameter for search, if not set, will use default parameter");

    parser.add_argument("--topk", "-k")
        .default_value(100)
        .help("The topk for search")
        .scan<'i', int>();

    try {
        parser.parse_args(argc, argv);
    } catch (const std::runtime_error& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << parser;
    }
}

DatasetPtr
load_dense_query(const std::string& query_path) {
    std::fstream in_stream(query_path, std::ios::binary | std::ios::in);
    if (not in_stream.is_open()) {
        logger::error("Failed to open query file: {}", query_path);
        return nullptr;
    }
    uint32_t rows, cols;
    in_stream.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    in_stream.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    size_t num_elements = static_cast<size_t>(rows) * cols;
    auto dataset = Dataset::Make();
    auto query_data = new float[num_elements];
    dataset->Float32Vectors(query_data)->Owner(true)->NumElements(rows)->Dim(cols);
    in_stream.read(reinterpret_cast<char*>(query_data), num_elements * sizeof(float));
    return dataset;
}

DatasetPtr
load_sparse_query(const std::string& query_path) {
    std::fstream in_stream(query_path, std::ios::binary | std::ios::in);
    if (not in_stream.is_open()) {
        logger::error("Failed to open sparse query file: {}", query_path);
        return nullptr;
    }

    int64_t rows = 0;
    int64_t cols = 0;
    int64_t nnz = 0;
    in_stream.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    in_stream.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    in_stream.read(reinterpret_cast<char*>(&nnz), sizeof(nnz));
    if (rows < 0 || cols < 0 || nnz < 0) {
        logger::error("Invalid sparse query header in file: {}", query_path);
        return nullptr;
    }

    std::vector<int64_t> indptr(static_cast<size_t>(rows) + 1);
    std::vector<int32_t> indices(static_cast<size_t>(nnz));
    std::vector<float> values(static_cast<size_t>(nnz));
    auto* sparse_vectors = new SparseVector[static_cast<size_t>(rows)];

    in_stream.read(reinterpret_cast<char*>(indptr.data()),
                   to_stream_size(sizeof(int64_t) * (static_cast<size_t>(rows) + 1)));
    in_stream.read(reinterpret_cast<char*>(indices.data()),
                   to_stream_size(sizeof(int32_t) * static_cast<size_t>(nnz)));
    in_stream.read(reinterpret_cast<char*>(values.data()),
                   to_stream_size(sizeof(float) * static_cast<size_t>(nnz)));
    if (not in_stream.good()) {
        logger::error("Failed to read sparse query CSR arrays from file: {}", query_path);
        delete[] sparse_vectors;
        return nullptr;
    }

    if (indptr[0] != 0 || indptr[static_cast<size_t>(rows)] != nnz) {
        logger::error("Invalid sparse query indptr bounds in file: {}", query_path);
        delete[] sparse_vectors;
        return nullptr;
    }
    for (int64_t row = 0; row < rows; ++row) {
        if (indptr[static_cast<size_t>(row)] > indptr[static_cast<size_t>(row + 1)] ||
            indptr[static_cast<size_t>(row)] < 0 || indptr[static_cast<size_t>(row + 1)] > nnz) {
            logger::error("Invalid sparse query indptr monotonicity in file: {}", query_path);
            delete[] sparse_vectors;
            return nullptr;
        }
    }
    for (int64_t offset = 0; offset < nnz; ++offset) {
        if (indices[static_cast<size_t>(offset)] < 0 ||
            indices[static_cast<size_t>(offset)] >= cols) {
            logger::error("Invalid sparse query column index in file: {}", query_path);
            delete[] sparse_vectors;
            return nullptr;
        }
    }

    for (int64_t row = 0; row < rows; ++row) {
        auto begin = indptr[static_cast<size_t>(row)];
        auto end = indptr[static_cast<size_t>(row + 1)];
        auto len = end - begin;
        sparse_vectors[row].len_ = static_cast<uint32_t>(len);
        sparse_vectors[row].ids_ = new uint32_t[static_cast<size_t>(len)];
        sparse_vectors[row].vals_ = new float[static_cast<size_t>(len)];
        for (int64_t offset = 0; offset < len; ++offset) {
            auto value_offset = static_cast<size_t>(begin + offset);
            sparse_vectors[row].ids_[offset] = static_cast<uint32_t>(indices[value_offset]);
            sparse_vectors[row].vals_[offset] = values[value_offset];
        }
    }

    auto dataset = Dataset::Make();
    dataset->SparseVectors(sparse_vectors)->Owner(true)->NumElements(rows)->Dim(cols);
    return dataset;
}

DatasetPtr
load_query(const std::string& query_path, bool sparse_vectors, const std::string& query_data_type) {
    if (query_data_type == "dense") {
        return load_dense_query(query_path);
    }
    if (query_data_type == "sparse") {
        return load_sparse_query(query_path);
    }
    if (sparse_vectors) {
        return load_sparse_query(query_path);
    }
    return load_dense_query(query_path);
}

class AnalyzedIndex {
public:
    AnalyzedIndex(const std::string& build_param) : build_param_(build_param) {
    }

    bool
    LoadIndex(const std::string& index_path) {
        index_path_ = index_path;
        auto info_result = IndexInspector::InspectFile(
            index_path_, build_param_ == DEFAULT_BUILD_PARAM ? std::string{} : build_param_);
        if (not info_result.has_value()) {
            logger::error("Failed to inspect index file {}, due to: {}",
                          index_path_,
                          info_result.error().message);
            return false;
        }
        const auto& info = info_result.value();
        if (not info.metadata_complete and build_param_ == DEFAULT_BUILD_PARAM) {
            logger::error(
                "Index file {} does not record the dimension, the metric, the data type or the "
                "extra-info size, so it cannot be reopened safely; pass --build_parameter (-bp) "
                "with the build parameters used to create it",
                index_path_);
            return false;
        }
        index_name_ = info.index_name;
        data_type_ = info.data_type;
        logger::info("index vsag version: {}",
                     info.vsag_version.empty() ? std::string("unknown") : info.vsag_version);

        auto create_result = Factory::CreateIndex(info.index_name, info.build_params);
        if (not create_result.has_value()) {
            logger::error("Failed to create index {} from {}: {}",
                          info.index_name,
                          info.from_override ? "--build_parameter" : "the file metadata",
                          create_result.error().message);
            if (not info.from_override) {
                // HGraph and IVF footers store the internal parameter form.
                logger::error(
                    "The file metadata cannot recreate this index; pass --build_parameter (-bp) "
                    "with the build parameters used to create it");
            }
            return false;
        }
        index_ = create_result.value();

        std::fstream new_stream(index_path_, std::ios::binary | std::ios::in);
        if (not new_stream.is_open()) {
            logger::error("Failed to reopen index file: {}", index_path_);
            index_ = nullptr;
            return false;
        }
        auto deserialize_result = index_->Deserialize(new_stream);
        if (not deserialize_result.has_value()) {
            logger::error("Failed to deserialize index from file, due to: {}",
                          deserialize_result.error().message);
            index_ = nullptr;
            return false;
        }
        return true;
    }

    void
    AnalyzeQuery(const DatasetPtr& query_dataset,
                 int64_t topk,
                 const std::string& search_param,
                 const std::string& base_path,
                 const std::string& groundtruth_path,
                 const std::string& save_groundtruth_path) {
        if (not index_) {
            logger::error("Index not loaded");
            return;
        }
        if (not query_dataset) {
            logger::error("Query dataset is null");
            return;
        }
        if (not index_->CheckFeature(IndexFeature::SUPPORT_ANALYZE_INDEX_BY_SEARCH)) {
            logger::error("Index {} does not support search analysis", index_name_);
            return;
        }
        SearchRequest query_request;
        query_request.query_ = query_dataset;
        query_request.topk_ = topk;
        if (base_path.empty() && groundtruth_path.empty() && save_groundtruth_path.empty()) {
            query_request.params_str_ = search_param;
        } else {
            JsonType params =
                search_param == DEFAULT_SEARCH_PARAM ? JsonType() : JsonType::Parse(search_param);
            params["analyze"].SetJson(JsonType());
            if (not base_path.empty()) {
                params["analyze"]["base_path"].SetString(base_path);
            }
            if (not groundtruth_path.empty()) {
                params["analyze"]["groundtruth_path"].SetString(groundtruth_path);
            }
            if (not save_groundtruth_path.empty()) {
                params["analyze"]["save_groundtruth_path"].SetString(save_groundtruth_path);
            }
            query_request.params_str_ = params.Dump();
        }
        auto search_result = index_->AnalyzeIndexBySearch(query_request);
        logger::info("Search Analyze: {}", search_result);
    }

    void
    ShowIndexProperty(const std::string& search_param, const std::string& base_path) const {
        if (not index_->CheckFeature(IndexFeature::SUPPORT_GET_STATS)) {
            logger::error("Index {} does not support static analysis", index_name_);
            return;
        }
        if (base_path.empty() || index_name_ != INDEX_SINDI) {
            logger::info("index inner property: {}", index_->GetStats());
            return;
        }
        SearchRequest stats_request;
        stats_request.topk_ = 0;
        JsonType params =
            search_param == DEFAULT_SEARCH_PARAM ? JsonType() : JsonType::Parse(search_param);
        params["analyze"].SetJson(JsonType());
        params["analyze"]["base_path"].SetString(base_path);
        stats_request.params_str_ = params.Dump();
        logger::info("index inner property: {}", index_->AnalyzeIndexBySearch(stats_request));
    }

    /// Whether the index stores sparse vectors. SINDI/SINDI_V2 may keep float16/bfloat16 values,
    /// so the vector representation does not follow from the scalar dtype alone.
    [[nodiscard]] DataTypes
    GetDataType() const {
        return data_type_;
    }

    [[nodiscard]] bool
    HasSparseVectors() const {
        return data_type_ == DataTypes::DATA_TYPE_SPARSE or index_name_ == INDEX_SINDI or
               index_name_ == INDEX_SINDI_V2;
    }

private:
    IndexPtr index_{nullptr};
    std::string build_param_;
    std::string index_path_;
    DataTypes data_type_{DataTypes::DATA_TYPE_FLOAT};
    std::string index_name_;
};

int
main(int argc, char** argv) {
    argparse::ArgumentParser parser("analyze_index");
    parse_args(parser, argc, argv);
    std::string index_path = parser.get<std::string>("--index_path");
    std::string build_param = parser.get<std::string>("--build_parameter");
    std::string search_param = parser.get<std::string>("--search_parameter");
    std::string base_path = parser.get<std::string>("--base_path");
    // parse index
    AnalyzedIndex index(build_param);
    if (not index.LoadIndex(index_path)) {
        logger::error("Failed to load index from {}", index_path);
        return -1;
    }
    // get index property
    index.ShowIndexProperty(search_param, base_path);
    // analyze query
    std::string query_path = parser.get<std::string>("--query_path");
    std::string query_data_type = parser.get<std::string>("--query_data_type");
    std::string groundtruth_path = parser.get<std::string>("--groundtruth_path");
    std::string save_groundtruth_path = parser.get<std::string>("--save_groundtruth_path");
    int64_t topk = parser.get<int>("--topk");
    if (query_path != EMPTY_QUERY_PATH) {
        const auto data_type = index.GetDataType();
        if (index.HasSparseVectors() and
            (data_type == DataTypes::DATA_TYPE_FP16 or data_type == DataTypes::DATA_TYPE_BF16)) {
            // SINDI/SINDI_V2 do not read half-precision query values consistently across their
            // search paths yet, so any query encoding would produce wrong scores on some of them.
            logger::error(
                "Query analysis is not supported for sparse indexes over float16/bfloat16 values; "
                "rerun without --query_path to analyze the index itself");
            return -1;
        }
        auto querys = load_query(query_path, index.HasSparseVectors(), query_data_type);
        index.AnalyzeQuery(
            querys, topk, search_param, base_path, groundtruth_path, save_groundtruth_path);
    }
}
