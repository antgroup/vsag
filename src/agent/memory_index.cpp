// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "memory_index.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <numeric>
#include <sstream>

#include "encoding.h"
#include "vsag/vsag.h"

namespace vsag::agent {

namespace {
using Json = nlohmann::json;

IndexPtr
create(const std::string& params) {
    auto result = Factory::CreateIndex("brute_force", params);
    if (!result) {
        throw std::runtime_error("Failed to create VSAG memory index");
    }
    return result.value();
}

bool
matches(const AgentMemory& memory, const Json& filter) {
    if (filter.empty()) {
        return true;
    }
    const auto fields = Json::parse(memory.metadata);
    for (auto it = filter.begin(); it != filter.end(); ++it) {
        if (!fields.contains(it.key()) || fields.at(it.key()).dump() != it.value().dump()) {
            return false;
        }
    }
    return true;
}
}  // namespace

MemoryIndex::MemoryIndex(std::string hash, View rows)
    : digest(std::move(hash)),
      rows_(std::move(rows)),
      params_(Json{{"dtype", "float32"},
                   {"metric_type", "cosine"},
                   {"dim", rows_.front()->vector.size()},
                   {"index_param", {{"resize_increase_count_bit", 4}}}}
                  .dump()),
      tag_(Sha256(digest + version() + params_)) {
}

bool
MemoryIndex::Load(AgentStore& store, const std::string& key) {
    // The cache may be stale, incomplete or from a different VSAG build.
    // Its loss has no bearing on the journal.
    try {
        const auto blob = store.Get(key);
        if (!blob || blob->size() <= 64 || blob->compare(0, 32, tag_) != 0 ||
            blob->compare(32, 32, Sha256(std::string_view(*blob).substr(64))) != 0) {
            return false;
        }
        std::istringstream data(blob->substr(64));
        auto index = create(params_);
        if (!index->Deserialize(data) ||
            index->GetNumElements() != static_cast<int64_t>(rows_.size())) {
            return false;
        }
        index_ = std::move(index);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

void
MemoryIndex::Build(const std::shared_ptr<MemoryIndex>& prefix) {
    uint64_t start = 0;
    if (prefix && prefix->rows_.size() <= rows_.size() &&
        std::equal(prefix->rows_.begin(), prefix->rows_.end(), rows_.begin())) {
        start = prefix->rows_.size();
        std::lock_guard<std::mutex> lock(prefix->mutex_);
        index_ = std::move(prefix->index_);
        if (start == rows_.size()) {
            return;
        }
    } else {
        index_ = create(params_);
    }

    const auto dim = rows_.front()->vector.size();
    std::vector<float> vectors;
    vectors.reserve((rows_.size() - start) * dim);
    std::vector<int64_t> ids(rows_.size() - start);
    std::iota(ids.begin(), ids.end(), static_cast<int64_t>(start));
    for (auto i = start; i < rows_.size(); ++i) {
        const auto& vector = rows_[i]->vector;
        vectors.insert(vectors.end(), vector.begin(), vector.end());
    }
    auto batch = Dataset::Make();
    batch->NumElements(static_cast<int64_t>(ids.size()))
        ->Dim(static_cast<int64_t>(dim))
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    const auto result = start != 0 ? index_->Add(batch) : index_->Build(batch);
    if (!result || !result.value().empty()) {
        throw std::runtime_error("VSAG rejected memory vectors");
    }
}

void
MemoryIndex::Save(AgentStore& store, const std::string& key) {
    std::ostringstream stream;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!index_->Serialize(stream)) {
            throw std::runtime_error("Failed to serialize VSAG memory index");
        }
    }
    const auto data = stream.str();
    store.Put(key, tag_ + Sha256(data) + data);
}

std::vector<AgentHit>
MemoryIndex::Search(const std::vector<float>& query, uint64_t k, const std::string& where) {
    const auto filter = Json::parse(where);
    const auto count = filter.empty() ? std::min<uint64_t>(rows_.size(), k) : rows_.size();
    auto input = Dataset::Make();
    input->NumElements(1)
        ->Dim(static_cast<int64_t>(query.size()))
        ->Float32Vectors(query.data())
        ->Owner(false);
    DatasetPtr result;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto found = index_->KnnSearch(input, static_cast<int64_t>(count), "{}");
        if (!found) {
            throw std::runtime_error("VSAG memory search failed");
        }
        result = found.value();
    }
    std::vector<AgentHit> hits;
    for (int64_t i = 0; i < result->GetDim() && hits.size() < k; ++i) {
        const auto& info = rows_.at(result->GetIds()[i])->info;
        if (matches(info, filter)) {
            hits.push_back({info, std::clamp(1.0F - result->GetDistances()[i], -1.0F, 1.0F)});
        }
    }
    return hits;
}

}  // namespace vsag::agent
