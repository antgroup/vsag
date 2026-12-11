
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

#pragma once

#include <algorithm>
#include <cstring>
#include <vector>

#include "simd/simd.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "typing.h"

namespace vsag {

// Dense scan storage. Graph-backed partitions keep these vectors empty.
struct DenseCentroidModel {
    explicit DenseCentroidModel(Allocator* allocator) : centroids_(allocator), norms_(allocator) {
    }

    Vector<float> centroids_;
    Vector<float> norms_;

    void
    GetCentroid(BucketIdType bucket_id, int64_t dim, float* output) const {
        std::memcpy(output, centroids_.data() + bucket_id * dim, dim * sizeof(float));
    }

    void
    Serialize(StreamWriter& writer) const {
        StreamWriter::WriteVector(writer, centroids_);
        StreamWriter::WriteVector(writer, norms_);
    }

    void
    Deserialize(StreamReader& reader) {
        StreamReader::ReadVector(reader, centroids_);
        StreamReader::ReadVector(reader, norms_);
    }

    uint64_t
    GetMemoryUsage() const {
        return (centroids_.size() + norms_.size()) * sizeof(float);
    }
};

// Own only the two real codebooks and their routing caches, never product centroids.
struct AdditiveCentroidModel {
    explicit AdditiveCentroidModel(Allocator* allocator)
        : data_centroids_s_(allocator),
          data_centroids_t_(allocator),
          norms_s_(allocator),
          norms_t_(allocator),
          precomputed_terms_st_(allocator) {
    }

    Vector<float> data_centroids_s_;
    Vector<float> data_centroids_t_;
    Vector<float> norms_s_;
    Vector<float> norms_t_;
    Vector<float> precomputed_terms_st_;

    void
    GetCentroid(BucketIdType bucket_id, BucketIdType count_t, int64_t dim, float* output) const {
        auto bucket_id_s = bucket_id / count_t;
        auto bucket_id_t = bucket_id % count_t;
        FP32Add(data_centroids_s_.data() + bucket_id_s * dim,
                data_centroids_t_.data() + bucket_id_t * dim,
                output,
                dim);
    }

    void
    Serialize(StreamWriter& writer) const {
        StreamWriter::WriteVector(writer, data_centroids_s_);
        StreamWriter::WriteVector(writer, data_centroids_t_);
        StreamWriter::WriteVector(writer, norms_s_);
        StreamWriter::WriteVector(writer, norms_t_);
        StreamWriter::WriteVector(writer, precomputed_terms_st_);
    }

    void
    Deserialize(StreamReader& reader) {
        StreamReader::ReadVector(reader, data_centroids_s_);
        StreamReader::ReadVector(reader, data_centroids_t_);
        StreamReader::ReadVector(reader, norms_s_);
        StreamReader::ReadVector(reader, norms_t_);
        StreamReader::ReadVector(reader, precomputed_terms_st_);
    }

    uint64_t
    GetMemoryUsage() const {
        return (data_centroids_s_.size() + data_centroids_t_.size() + norms_s_.size() +
                norms_t_.size() + precomputed_terms_st_.size()) *
               sizeof(float);
    }

    template <typename Multiply>
    void
    Finalize(BucketIdType count_s,
             BucketIdType count_t,
             int64_t dim,
             Allocator* allocator,
             Multiply multiply) {
        for (BucketIdType i = 0; i < count_s; ++i) {
            auto norm_sqr = FP32ComputeIP(
                data_centroids_s_.data() + i * dim, data_centroids_s_.data() + i * dim, dim);
            norms_s_[i] = norm_sqr / 2;
        }

        Vector<std::pair<float, BucketIdType>> norms_t(count_t, allocator);
        for (BucketIdType i = 0; i < count_t; ++i) {
            auto norm_sqr = FP32ComputeIP(
                data_centroids_t_.data() + i * dim, data_centroids_t_.data() + i * dim, dim);
            norms_t[i].first = norm_sqr / 2;
            norms_t[i].second = i;
        }

        // Keep the historical descending norm order used by routing pruning.
        std::sort(norms_t.begin(), norms_t.end(), std::greater<>());
        std::vector<float> temp_data(count_t * dim, 0.0);
        for (BucketIdType i = 0; i < count_t; ++i) {
            BucketIdType src_idx = norms_t[i].second;
            uint64_t src_offset = src_idx * dim;
            uint64_t dst_offset = i * dim;
            std::copy(data_centroids_t_.data() + src_offset,
                      data_centroids_t_.data() + src_offset + dim,
                      temp_data.data() + dst_offset);
            norms_t_[i] = norms_t[i].first;
        }
        std::copy(temp_data.begin(), temp_data.end(), data_centroids_t_.data());

        Vector<float> ip_st(static_cast<long>(count_s) * count_t, allocator);
        multiply(data_centroids_s_.data(),
                 data_centroids_t_.data(),
                 ip_st.data(),
                 count_s,
                 count_t,
                 dim);
        for (BucketIdType i = 0; i < count_s * count_t; ++i) {
            BucketIdType cur_bucket_id_t = i % count_t;
            precomputed_terms_st_[i] = norms_t_[cur_bucket_id_t] + ip_st[i];
        }
    }
};

}  // namespace vsag
