//
// Created by root on 12/16/24.
//

#include "test_dataset_pool.h"

#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace fixtures {
TestDatasetPtr
TestDatasetPool::GetDatasetAndCreate(uint64_t dim,
                                     uint64_t count,
                                     const std::string& metric_str,
                                     bool with_path,
                                     float valid_ratio,
                                     uint64_t extra_info_size,
                                     int64_t id_shift,
                                     const std::string& vector_type,
                                     uint64_t query_count) {
    auto key = key_gen(dim,
                       count,
                       metric_str,
                       with_path,
                       valid_ratio,
                       extra_info_size,
                       id_shift,
                       vector_type,
                       query_count);
    if (this->pool_.find(key) == this->pool_.end()) {
        this->pool_[key] = TestDataset::CreateTestDataset(dim,
                                                          count,
                                                          metric_str,
                                                          with_path,
                                                          valid_ratio,
                                                          vector_type,
                                                          extra_info_size,
                                                          false,
                                                          id_shift,
                                                          true,
                                                          query_count);
    }
    return this->pool_.at(key);
}
std::string
TestDatasetPool::key_gen(int64_t dim,
                         uint64_t count,
                         const std::string& metric_str,
                         bool with_path,
                         float filter_ratio,
                         uint64_t extra_info_size,
                         int64_t id_shift,
                         const std::string& vector_type,
                         uint64_t query_count) {
    std::ostringstream key;
    key.imbue(std::locale::classic());
    key << dim << '_' << count << '_' << std::quoted(metric_str) << '_' << with_path << '_'
        << std::setprecision(std::numeric_limits<float>::max_digits10) << filter_ratio << '_'
        << extra_info_size << '_' << id_shift << '_' << std::quoted(vector_type) << '_'
        << query_count;
    return key.str();
}

TestDatasetPtr
TestDatasetPool::GetNanDataset(const std::string& metric_str) {
    auto key = NAN_DATASET + metric_str;
    if (this->pool_.find(key) == this->pool_.end()) {
        this->pool_[key] = TestDataset::CreateNanDataset(metric_str);
    }
    return this->pool_.at(key);
}

TestDatasetPtr
TestDatasetPool::GetSparseDatasetAndCreate(uint64_t count, uint64_t dim, float valid_ratio) {
    auto key = "sparse_" + key_gen(dim, count, "l2", false, valid_ratio, 0, 16, "sparse", 100);
    if (this->pool_.find(key) == this->pool_.end()) {
        this->pool_[key] =
            TestDataset::CreateTestDataset(dim, count, "l2", false, valid_ratio, "sparse");
    }
    return this->pool_.at(key);
}

TestDatasetPtr
TestDatasetPool::GetDuplicateDataset(uint64_t dim,
                                     uint64_t count,
                                     const std::string& metric_str,
                                     bool with_path,
                                     float valid_ratio,
                                     uint64_t extra_info_size,
                                     uint64_t query_count) {
    auto key = key_gen(dim,
                       count,
                       metric_str,
                       with_path,
                       valid_ratio,
                       extra_info_size,
                       16,
                       "dense",
                       query_count) +
               "_duplicate";
    if (this->pool_.find(key) == this->pool_.end()) {
        this->pool_[key] = TestDataset::CreateTestDataset(dim,
                                                          count,
                                                          metric_str,
                                                          with_path,
                                                          valid_ratio,
                                                          "dense",
                                                          extra_info_size,
                                                          true,
                                                          16,
                                                          true,
                                                          query_count);
    }
    return this->pool_.at(key);
}

}  // namespace fixtures
