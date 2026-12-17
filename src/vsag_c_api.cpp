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

#include <vsag/engine.h>
#include <vsag/factory.h>
#include <vsag/filter.h>
#include <vsag/index.h>
#include <vsag/logger.h>
#include <vsag/options.h>
#include <vsag/resource.h>
#include <vsag/thread_pool.h>
#include <vsag/vsag_c_api.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <istream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <utility>
#include <vector>

#include "analyzer/index_inspector.h"
#include "utils/ivf_routing_parameters.h"
#include "utils/search_threshold.h"
#include "vsag_c_api_internal.h"
#include "vsag_exception.h"

using namespace vsag::c_api;

struct vsag_filter {
    vsag::FilterPtr filter;
};

struct vsag_engine_options {
    std::string allocator_name;
    vsag_allocate_fn allocate_fn{nullptr};
    vsag_deallocate_fn deallocate_fn{nullptr};
    vsag_reallocate_fn reallocate_fn{nullptr};
    void* allocator_user_data{nullptr};
    vsag_submit_fn submit_fn{nullptr};
    void* pool_user_data{nullptr};
};

struct vsag_engine {
    std::shared_ptr<void> state;  // EngineState
};

struct VsagIdList {
    std::vector<int64_t> ids;
};

struct vsag_search_result {
    vsag::DatasetPtr dataset;
    int64_t count{0};
    // Rendered on first request: most callers never read the statistics.
    std::once_flag statistics_once;
    std::string statistics;
};

namespace {

class IdListFilter : public vsag::Filter {
public:
    IdListFilter(const int64_t* ids, uint64_t count, bool allow)
        : ids_(ids, ids + count), allow_(allow) {
        std::sort(ids_.begin(), ids_.end());
        ids_.erase(std::unique(ids_.begin(), ids_.end()), ids_.end());
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return std::binary_search(ids_.begin(), ids_.end(), id) == allow_;
    }

private:
    std::vector<int64_t> ids_;
    bool allow_;
};

class BitmapFilter : public vsag::Filter {
public:
    BitmapFilter(const uint8_t* bitmap, uint64_t num_ids) : bitmap_(bitmap), num_ids_(num_ids) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        if (id < 0 or static_cast<uint64_t>(id) >= num_ids_) {
            return false;
        }
        return ((bitmap_[id >> 3] >> (id & 7)) & 1) != 0;
    }

private:
    const uint8_t* bitmap_;
    uint64_t num_ids_;
};

class IdRangeFilter : public vsag::Filter {
public:
    IdRangeFilter(int64_t min_id, int64_t max_id) : min_id_(min_id), max_id_(max_id) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return id >= min_id_ and id <= max_id_;
    }

private:
    int64_t min_id_;
    int64_t max_id_;
};

vsag_error_t*
wrap_filter(vsag::FilterPtr filter, vsag_filter_t** out_filter) {
    auto* handle = new vsag_filter{std::move(filter)};
    *out_filter = handle;
    return nullptr;
}

class CallbackFilter : public vsag::Filter {
public:
    CallbackFilter(vsag_filter_fn filter_fn, void* user_data)
        : filter_fn_(filter_fn), user_data_(user_data) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return filter_fn_(user_data_, id) != 0;
    }

private:
    vsag_filter_fn filter_fn_;
    void* user_data_;
};

class CallbackAllocator : public vsag::Allocator {
public:
    CallbackAllocator(std::string name,
                      vsag_allocate_fn allocate_fn,
                      vsag_deallocate_fn deallocate_fn,
                      vsag_reallocate_fn reallocate_fn,
                      void* user_data)
        : name_(std::move(name)),
          allocate_fn_(allocate_fn),
          deallocate_fn_(deallocate_fn),
          reallocate_fn_(reallocate_fn),
          user_data_(user_data) {
    }

    std::string
    Name() override {
        return name_;
    }

    // The library writes through whatever the allocator returns, so a host failure has to become
    // std::bad_alloc here, where the C API reports it as VSAG_NO_ENOUGH_MEMORY.
    void*
    Allocate(uint64_t size) override {
        void* block = allocate_fn_(user_data_, size);
        if (block == nullptr and size > 0) {
            throw std::bad_alloc();
        }
        return block;
    }

    void
    Deallocate(void* p) override {
        deallocate_fn_(user_data_, p);
    }

    void*
    Reallocate(void* p, uint64_t size) override {
        void* block = reallocate_fn_(user_data_, p, size);
        if (block == nullptr and size > 0) {
            throw std::bad_alloc();
        }
        return block;
    }

private:
    std::string name_;
    vsag_allocate_fn allocate_fn_;
    vsag_deallocate_fn deallocate_fn_;
    vsag_reallocate_fn reallocate_fn_;
    void* user_data_;
};

// Hands tasks to the host pool. The host owns pool sizing, so the size and queue limits are
// ignored; pending tasks are counted so WaitUntilEmpty() and destruction can wait for them.
class CallbackThreadPool : public vsag::ThreadPool {
public:
    CallbackThreadPool(vsag_submit_fn submit_fn, void* user_data)
        : submit_fn_(submit_fn), user_data_(user_data) {
    }

    ~CallbackThreadPool() override {
        wait_idle();
    }

    void
    WaitUntilEmpty() override {
        wait_idle();
    }

    void
    SetQueueSizeLimit(std::uint64_t /*limit*/) override {
    }

    void
    SetPoolSize(std::uint64_t /*limit*/) override {
    }

    std::future<void>
    Enqueue(std::function<void(void)> task) override {
        auto* job = new Job{this, std::packaged_task<void()>(std::move(task))};
        auto future = job->task.get_future();
        {
            std::lock_guard lock(mutex_);
            ++pending_;
        }
        if (submit_fn_(user_data_, &CallbackThreadPool::run, job) != 0) {
            run(job);
        }
        return future;
    }

private:
    void
    wait_idle() {
        std::unique_lock lock(mutex_);
        idle_.wait(lock, [this]() { return pending_ == 0; });
    }

    struct Job {
        CallbackThreadPool* pool;
        std::packaged_task<void()> task;
    };

    static void
    run(void* task_data) {
        std::unique_ptr<Job> job(static_cast<Job*>(task_data));
        job->task();
        auto* pool = job->pool;
        std::lock_guard lock(pool->mutex_);
        if (--pool->pending_ == 0) {
            pool->idle_.notify_all();
        }
    }

    vsag_submit_fn submit_fn_;
    void* user_data_;
    std::mutex mutex_;
    std::condition_variable idle_;
    uint64_t pending_{0};
};

// Host resources and the engine built on them; shared with every index the engine creates.
struct EngineState {
    std::shared_ptr<vsag::Allocator> allocator;
    std::shared_ptr<vsag::ThreadPool> thread_pool;
    std::unique_ptr<vsag::Resource> resource;
    std::unique_ptr<vsag::Engine> engine;
};

struct LogSink {
    vsag_log_fn log_fn;
    void* user_data;
};

// Forwards records to the host callback, or to the logger that was active before it was
// installed when no callback is set. It is installed once and never removed, so replacing the
// callback only swaps `sink_` under a mutex and never touches Options while other threads log.
class CallbackLogger : public vsag::Logger {
public:
    explicit CallbackLogger(vsag::Logger* fallback) : fallback_(fallback) {
    }

    void
    SetSink(vsag_log_fn log_fn, void* user_data) {
        auto sink = std::make_shared<const LogSink>(LogSink{log_fn, user_data});
        std::lock_guard lock(sink_mutex_);
        sink_ = std::move(sink);
    }

    void
    SetLevel(Level log_level) override {
        level_.store(log_level);
        fallback_->SetLevel(log_level);
    }

    void
    Trace(const std::string& msg) override {
        emit(kTRACE, msg);
    }

    void
    Debug(const std::string& msg) override {
        emit(kDEBUG, msg);
    }

    void
    Info(const std::string& msg) override {
        emit(kINFO, msg);
    }

    void
    Warn(const std::string& msg) override {
        emit(kWARN, msg);
    }

    void
    Error(const std::string& msg) override {
        emit(kERR, msg);
    }

    void
    Critical(const std::string& msg) override {
        emit(kCRITICAL, msg);
    }

private:
    void
    emit(int level, const std::string& msg) {
        std::shared_ptr<const LogSink> sink;
        {
            std::lock_guard lock(sink_mutex_);
            sink = sink_;
        }
        if (sink == nullptr or sink->log_fn == nullptr) {
            forward_to_fallback(level, msg);
        } else if (level >= level_.load()) {
            sink->log_fn(sink->user_data, level, msg.c_str());
        }
    }

    void
    forward_to_fallback(int level, const std::string& msg) {
        switch (level) {
            case kTRACE:
                fallback_->Trace(msg);
                break;
            case kDEBUG:
                fallback_->Debug(msg);
                break;
            case kINFO:
                fallback_->Info(msg);
                break;
            case kWARN:
                fallback_->Warn(msg);
                break;
            case kERR:
                fallback_->Error(msg);
                break;
            default:
                fallback_->Critical(msg);
                break;
        }
    }

    vsag::Logger* fallback_;
    std::mutex sink_mutex_;
    std::shared_ptr<const LogSink> sink_;
    std::atomic<int> level_{kINFO};
};

std::mutex logger_mutex;
int32_t log_level = -1;                     // -1: never set through this API
CallbackLogger* callback_logger = nullptr;  // intentionally leaked; see CallbackLogger

// Presents a host reader as a seekable std::istream. A failing callback ends the stream, which
// the index reports as a read error.
class ReaderStreamBuf : public std::streambuf {
public:
    ReaderStreamBuf(vsag_read_fn read_fn, vsag_size_fn size_fn, void* user_data)
        : read_fn_(read_fn), size_fn_(size_fn), user_data_(user_data) {
    }

protected:
    std::streamsize
    xsgetn(char* dest, std::streamsize count) override {
        if (count <= 0) {
            return 0;
        }
        const auto size = static_cast<uint64_t>(count);
        if (read_fn_(user_data_, position_, size, dest) != 0) {
            return 0;
        }
        position_ += size;
        return count;
    }

    pos_type
    seekoff(off_type off, std::ios_base::seekdir way, std::ios_base::openmode which) override {
        if (which != std::ios_base::in) {
            return {-1};
        }
        int64_t base = 0;
        if (way == std::ios_base::cur) {
            base = static_cast<int64_t>(position_);
        } else if (way == std::ios_base::end) {
            if (size_fn_ == nullptr) {
                return {-1};
            }
            base = static_cast<int64_t>(size_fn_(user_data_));
        }
        const int64_t target = base + off;
        if (target < 0) {
            return {-1};
        }
        position_ = static_cast<uint64_t>(target);
        return {static_cast<off_type>(target)};
    }

    pos_type
    seekpos(pos_type pos, std::ios_base::openmode which) override {
        return seekoff(off_type(pos), std::ios_base::beg, which);
    }

private:
    vsag_read_fn read_fn_;
    vsag_size_fn size_fn_;
    void* user_data_;
    uint64_t position_{0};
};

// True only for a real IVF index. Index::GetIndexType() is not pure: implementations that do
// not override it throw, so a plain call would turn unrelated backends into hard failures.
bool
is_ivf_index(const vsag::Index* index) noexcept {
    if (index == nullptr) {
        return false;
    }
    try {
        return index->GetIndexType() == vsag::IndexType::IVF;
    } catch (...) {
        return false;
    }
}

bool
is_multi_vector_index(const vsag::Index* index) noexcept {
    if (index == nullptr) {
        return false;
    }
    try {
        return index->GetIndexType() == vsag::IndexType::SIMQ;
    } catch (...) {
        return false;
    }
}

// IVF bucket routing returns scan_buckets_count bucket IDs instead of k neighbors, so the
// result-size bound has to come from the parameters. Only IVF honours those keys; applying them
// to another backend would reject a legitimate result because an unrelated key happened to be
// present in the parameter string.
int64_t
routing_maximum(const std::string& parameters) {
    return vsag::IvfRoutingMaximum(parameters);
}

vsag_error_t*
validate_search_result(const vsag::DatasetPtr& data,
                       int64_t maximum_count,
                       const std::string& parameters = "",
                       bool ivf_routing = false) {
    if (data == nullptr) {
        return make_error(VSAG_INTERNAL_ERROR, "core returned a NULL search result");
    }
    const auto count = data->GetDim();
    int64_t effective_maximum = maximum_count;
    if (ivf_routing) {
        const auto route_maximum = routing_maximum(parameters);
        if (route_maximum >= 0) {
            effective_maximum = route_maximum;
        }
    }
    if (count < 0 or count > effective_maximum or
        static_cast<uint64_t>(count) >
            static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(int64_t)) {
        return make_error(VSAG_INTERNAL_ERROR, "core returned invalid search result size");
    }
    if (count != 0 and (data->GetIds() == nullptr or data->GetDistances() == nullptr)) {
        return make_error(VSAG_INTERNAL_ERROR, "core returned NULL search result buffers");
    }
    return nullptr;
}

vsag_error_t*
make_result(const tl::expected<vsag::DatasetPtr, vsag::Error>& searched,
            vsag_search_result_t** out_result,
            int64_t maximum_count,
            const std::string& parameters = "",
            bool ivf_routing = false) {
    if (not searched.has_value()) {
        return make_error(searched.error());
    }
    if (auto* error =
            validate_search_result(searched.value(), maximum_count, parameters, ivf_routing)) {
        return error;
    }
    auto result = std::make_unique<vsag_search_result>();
    result->dataset = searched.value();
    result->count = result->dataset->GetDim();
    *out_result = result.release();
    return nullptr;
}

// Validate the search threshold the way IndexImpl::KnnSearch does before its empty-index early
// return. A locally synthesized empty result must not accept parameters that a populated index
// rejects; otherwise whether bad parameters raise would depend on how many vectors are stored.
vsag_error_t*
validate_threshold(const std::string& parameters) {
    try {
        vsag::ParseSearchThreshold(parameters);
    } catch (const vsag::VsagException& e) {
        return make_error(e.error_);
    } catch (const std::exception& e) {
        return make_error(VSAG_INVALID_ARGUMENT, e.what());
    }
    return nullptr;
}

// An empty result built at the ABI layer instead of dispatching to the backend. Used where the
// backend's own empty-index early return is not reachable but the answer is still empty.
vsag_error_t*
make_empty_result(vsag_search_result_t** out_result) {
    auto empty = std::make_unique<vsag_search_result>();
    empty->dataset = vsag::Dataset::Make()->Owner(false)->NumElements(0)->Dim(0);
    empty->count = 0;
    *out_result = empty.release();
    return nullptr;
}

// Strings returned through the C ABI are released by the caller with vsag_string_destroy(), so
// they must come from malloc and never from a C++ allocator.
char*
copy_string(const std::string& value) {
    auto* copy = static_cast<char*>(std::malloc(value.size() + 1));
    if (copy == nullptr) {
        throw std::bad_alloc();
    }
    std::memcpy(copy, value.data(), value.size());
    copy[value.size()] = '\0';
    return copy;
}

struct FeatureNameEntry {
    const char* name;
    vsag::IndexFeature feature;
};

// The names vsag_index_check_feature() accepts: the C++ enumerator without its SUPPORT_ prefix,
// lowercased. The entries follow the enumerator order and the assertion below proves that every
// vsag::IndexFeature value is reachable from the C API.
constexpr FeatureNameEntry FEATURE_NAMES[] = {
    {"need_train", vsag::IndexFeature::NEED_TRAIN},

    {"build", vsag::IndexFeature::SUPPORT_BUILD},
    {"add_after_build", vsag::IndexFeature::SUPPORT_ADD_AFTER_BUILD},
    {"add_from_empty", vsag::IndexFeature::SUPPORT_ADD_FROM_EMPTY},
    {"knn_search", vsag::IndexFeature::SUPPORT_KNN_SEARCH},
    {"knn_search_with_id_filter", vsag::IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER},
    {"range_search", vsag::IndexFeature::SUPPORT_RANGE_SEARCH},
    {"range_search_with_id_filter", vsag::IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER},
    {"knn_iterator_filter_search", vsag::IndexFeature::SUPPORT_KNN_ITERATOR_FILTER_SEARCH},
    {"delete_by_id", vsag::IndexFeature::SUPPORT_DELETE_BY_ID},
    {"batch_search", vsag::IndexFeature::SUPPORT_BATCH_SEARCH},
    {"metric_type_l2", vsag::IndexFeature::SUPPORT_METRIC_TYPE_L2},
    {"metric_type_inner_product", vsag::IndexFeature::SUPPORT_METRIC_TYPE_INNER_PRODUCT},
    {"metric_type_cosine", vsag::IndexFeature::SUPPORT_METRIC_TYPE_COSINE},
    {"serialize_file", vsag::IndexFeature::SUPPORT_SERIALIZE_FILE},
    {"serialize_binary_set", vsag::IndexFeature::SUPPORT_SERIALIZE_BINARY_SET},
    {"serialize_write_func", vsag::IndexFeature::SUPPORT_SERIALIZE_WRITE_FUNC},
    {"deserialize_file", vsag::IndexFeature::SUPPORT_DESERIALIZE_FILE},
    {"deserialize_binary_set", vsag::IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET},
    {"deserialize_reader_set", vsag::IndexFeature::SUPPORT_DESERIALIZE_READER_SET},
    {"reset", vsag::IndexFeature::SUPPORT_RESET},
    {"feedback", vsag::IndexFeature::SUPPORT_FEEDBACK},
    {"cal_distance_by_id", vsag::IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID},

    {"train_with_multi_thread", vsag::IndexFeature::SUPPORT_TRAIN_WITH_MULTI_THREAD},
    {"build_with_multi_thread", vsag::IndexFeature::SUPPORT_BUILD_WITH_MULTI_THREAD},
    {"batch_add_with_multi_thread", vsag::IndexFeature::SUPPORT_BATCH_ADD_WITH_MULTI_THREAD},
    {"search_one_with_multi_thread", vsag::IndexFeature::SUPPORT_SEARCH_ONE_WITH_MULTI_THREAD},
    {"batch_search_with_multi_thread", vsag::IndexFeature::SUPPORT_BATCH_SEARCH_WITH_MULTI_THREAD},

    {"add_concurrent", vsag::IndexFeature::SUPPORT_ADD_CONCURRENT},
    {"update_id_concurrent", vsag::IndexFeature::SUPPORT_UPDATE_ID_CONCURRENT},
    {"update_vector_concurrent", vsag::IndexFeature::SUPPORT_UPDATE_VECTOR_CONCURRENT},
    {"update_extra_info_concurrent", vsag::IndexFeature::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT},
    {"search_concurrent", vsag::IndexFeature::SUPPORT_SEARCH_CONCURRENT},
    {"delete_concurrent", vsag::IndexFeature::SUPPORT_DELETE_CONCURRENT},
    {"add_search_concurrent", vsag::IndexFeature::SUPPORT_ADD_SEARCH_CONCURRENT},
    {"add_delete_concurrent", vsag::IndexFeature::SUPPORT_ADD_DELETE_CONCURRENT},
    {"search_delete_concurrent", vsag::IndexFeature::SUPPORT_SEARCH_DELETE_CONCURRENT},
    {"add_search_delete_concurrent", vsag::IndexFeature::SUPPORT_ADD_SEARCH_DELETE_CONCURRENT},

    {"estimate_memory", vsag::IndexFeature::SUPPORT_ESTIMATE_MEMORY},
    {"get_memory_usage", vsag::IndexFeature::SUPPORT_GET_MEMORY_USAGE},

    {"check_id_exist", vsag::IndexFeature::SUPPORT_CHECK_ID_EXIST},

    {"merge_index", vsag::IndexFeature::SUPPORT_MERGE_INDEX},

    {"get_extra_info_by_id", vsag::IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID},

    {"get_raw_vector_by_ids", vsag::IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS},
    {"get_data_by_ids", vsag::IndexFeature::SUPPORT_GET_DATA_BY_IDS},

    {"export_ids", vsag::IndexFeature::SUPPORT_EXPORT_IDS},

    {"knn_search_with_ex_filter", vsag::IndexFeature::SUPPORT_KNN_SEARCH_WITH_EX_FILTER},

    {"clone", vsag::IndexFeature::SUPPORT_CLONE},

    {"export_model", vsag::IndexFeature::SUPPORT_EXPORT_MODEL},

    {"tune", vsag::IndexFeature::SUPPORT_TUNE},

    {"batch_calc_distance_by_id", vsag::IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID},

    {"continue_search_session", vsag::IndexFeature::SUPPORT_CONTINUE_SEARCH_SESSION},
    {"get_stats", vsag::IndexFeature::SUPPORT_GET_STATS},
    {"analyze_index_by_search", vsag::IndexFeature::SUPPORT_ANALYZE_INDEX_BY_SEARCH},
};

static_assert(sizeof(FEATURE_NAMES) / sizeof(FEATURE_NAMES[0]) ==
                  static_cast<uint64_t>(vsag::IndexFeature::INDEX_FEATURE_COUNT) - 1,
              "every vsag::IndexFeature value needs a name in the C API feature table");

const FeatureNameEntry*
find_feature(const char* name) {
    for (const auto& entry : FEATURE_NAMES) {
        if (std::strcmp(entry.name, name) == 0) {
            return &entry;
        }
    }
    return nullptr;
}

// The analysis entry points of vsag::Index report failures as exceptions instead of error values.
// A VsagException carries the real error type, including UNSUPPORTED_INDEX_OPERATION raised by the
// feature gate of IndexImpl; every other exception is an internal failure.
template <typename Fn>
tl::expected<std::string, vsag_error_t*>
call_analysis(Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const vsag::VsagException& e) {
        return tl::unexpected(make_error(e.error_));
    } catch (const std::bad_alloc&) {
        return tl::unexpected(out_of_memory_error());
    } catch (const std::exception& e) {
        return tl::unexpected(make_error(VSAG_INTERNAL_ERROR, e.what()));
    } catch (...) {
        return tl::unexpected(make_error(VSAG_UNKNOWN_ERROR, "unknown error"));
    }
}

}  // namespace

extern "C" {

uint32_t
vsag_c_api_version(void) {
    return VSAG_C_API_VERSION;
}

int32_t
vsag_error_code(const vsag_error_t* error) {
    return error == nullptr ? VSAG_SUCCESS : error->code;
}

const char*
vsag_error_message(const vsag_error_t* error) {
    return error == nullptr ? "" : error->message.c_str();
}

void
vsag_error_destroy(vsag_error_t* error) {
    if (error != out_of_memory_error()) {
        delete error;
    }
}

void
vsag_string_destroy(char* str) {
    std::free(str);
}

vsag_error_t*
vsag_set_log_level(int32_t level) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(static_cast<uint32_t>(level) <= VSAG_LOG_OFF, "unsupported log level");
        std::lock_guard lock(logger_mutex);
        log_level = level;
        vsag::Options::Instance().logger()->SetLevel(static_cast<vsag::Logger::Level>(level));
        return nullptr;
    });
}

vsag_error_t*
vsag_set_logger(vsag_log_fn log_fn, void* user_data) {
    return guarded([&]() -> vsag_error_t* {
        std::lock_guard lock(logger_mutex);
        if (callback_logger == nullptr) {
            if (log_fn == nullptr) {
                return nullptr;  // still using the built-in logger
            }
            auto& options = vsag::Options::Instance();
            callback_logger = new CallbackLogger(options.logger());
            if (log_level >= 0) {
                callback_logger->SetLevel(static_cast<vsag::Logger::Level>(log_level));
            }
            callback_logger->SetSink(log_fn, user_data);
            options.set_logger(callback_logger);
            return nullptr;
        }
        callback_logger->SetSink(log_fn, user_data);
        return nullptr;
    });
}

vsag_error_t*
vsag_dataset_create(vsag_dataset_t** out_dataset) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_dataset != nullptr, "out_dataset is NULL");
        *out_dataset = new vsag_dataset();
        return nullptr;
    });
}

void
vsag_dataset_destroy(vsag_dataset_t* dataset) {
    delete dataset;
}

vsag_error_t*
vsag_dataset_set_num_elements(vsag_dataset_t* dataset, int64_t num_elements) {
    VSAG_REQUIRE(dataset != nullptr, "dataset is NULL");
    dataset->num_elements = num_elements;
    return nullptr;
}

vsag_error_t*
vsag_dataset_set_dim(vsag_dataset_t* dataset, int64_t dim) {
    VSAG_REQUIRE(dataset != nullptr, "dataset is NULL");
    dataset->dim = dim;
    return nullptr;
}

vsag_error_t*
vsag_dataset_set_ids(vsag_dataset_t* dataset, const int64_t* ids) {
    VSAG_REQUIRE(dataset != nullptr, "dataset is NULL");
    dataset->ids = ids;
    return nullptr;
}

vsag_error_t*
vsag_dataset_set_float32_vectors(vsag_dataset_t* dataset, const float* vectors) {
    VSAG_REQUIRE(dataset != nullptr, "dataset is NULL");
    dataset->float32_vectors = vectors;
    return nullptr;
}

vsag_error_t*
vsag_dataset_set_float16_vectors(vsag_dataset_t* dataset, const uint16_t* vectors) {
    VSAG_REQUIRE(dataset != nullptr, "dataset is NULL");
    dataset->float16_vectors = vectors;
    return nullptr;
}

vsag_error_t*
vsag_dataset_set_int8_vectors(vsag_dataset_t* dataset, const int8_t* vectors) {
    VSAG_REQUIRE(dataset != nullptr, "dataset is NULL");
    dataset->int8_vectors = vectors;
    return nullptr;
}

vsag_error_t*
vsag_dataset_set_sparse_vectors(vsag_dataset_t* dataset,
                                const uint32_t* index_pointers,
                                const uint32_t* indices,
                                const float* values) {
    VSAG_REQUIRE(dataset != nullptr, "dataset is NULL");
    dataset->index_pointers = index_pointers;
    dataset->indices = indices;
    dataset->values = values;
    return nullptr;
}

vsag_error_t*
vsag_dataset_set_float32_multi_vectors(vsag_dataset_t* dataset,
                                       const uint64_t* offsets,
                                       const float* vectors) {
    VSAG_REQUIRE(dataset != nullptr, "dataset is NULL");
    dataset->multi_vector_offsets = offsets;
    dataset->float32_multi_vectors = vectors;
    dataset->float16_multi_vectors = nullptr;
    dataset->multi_vector_kind = (offsets == nullptr and vectors == nullptr) ? 0 : 1;
    return nullptr;
}

vsag_error_t*
vsag_dataset_set_float16_multi_vectors(vsag_dataset_t* dataset,
                                       const uint64_t* offsets,
                                       const uint16_t* vectors) {
    VSAG_REQUIRE(dataset != nullptr, "dataset is NULL");
    dataset->multi_vector_offsets = offsets;
    dataset->float16_multi_vectors = vectors;
    dataset->float32_multi_vectors = nullptr;
    dataset->multi_vector_kind = (offsets == nullptr and vectors == nullptr) ? 0 : 2;
    return nullptr;
}

vsag_error_t*
vsag_filter_create_id_list(const int64_t* ids,
                           uint64_t count,
                           int32_t mode,
                           vsag_filter_t** out_filter) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_filter != nullptr, "out_filter is NULL");
        VSAG_REQUIRE(ids != nullptr or count == 0, "ids is NULL");
        VSAG_REQUIRE(static_cast<uint32_t>(mode) <= VSAG_FILTER_DENY, "unsupported filter mode");
        return wrap_filter(std::make_shared<IdListFilter>(ids, count, mode == VSAG_FILTER_ALLOW),
                           out_filter);
    });
}

vsag_error_t*
vsag_filter_create_bitmap(const uint8_t* bitmap, uint64_t num_ids, vsag_filter_t** out_filter) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_filter != nullptr, "out_filter is NULL");
        VSAG_REQUIRE(bitmap != nullptr or num_ids == 0, "bitmap is NULL");
        return wrap_filter(std::make_shared<BitmapFilter>(bitmap, num_ids), out_filter);
    });
}

vsag_error_t*
vsag_filter_create_id_range(int64_t min_id, int64_t max_id, vsag_filter_t** out_filter) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_filter != nullptr, "out_filter is NULL");
        return wrap_filter(std::make_shared<IdRangeFilter>(min_id, max_id), out_filter);
    });
}

vsag_error_t*
vsag_filter_create_callback(vsag_filter_fn filter_fn, void* user_data, vsag_filter_t** out_filter) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_filter != nullptr, "out_filter is NULL");
        VSAG_REQUIRE(filter_fn != nullptr, "filter_fn is NULL");
        return wrap_filter(std::make_shared<CallbackFilter>(filter_fn, user_data), out_filter);
    });
}

void
vsag_filter_destroy(vsag_filter_t* filter) {
    delete filter;
}

int64_t
vsag_search_result_count(const vsag_search_result_t* result) {
    return result == nullptr ? 0 : result->count;
}

const int64_t*
vsag_search_result_ids(const vsag_search_result_t* result) {
    return result == nullptr ? nullptr : result->dataset->GetIds();
}

const float*
vsag_search_result_distances(const vsag_search_result_t* result) {
    return result == nullptr ? nullptr : result->dataset->GetDistances();
}

const char*
vsag_search_result_statistics(const vsag_search_result_t* result) {
    if (result == nullptr) {
        return "";
    }
    try {
        auto* mutable_result = const_cast<vsag_search_result_t*>(result);
        std::call_once(mutable_result->statistics_once, [&]() {
            mutable_result->statistics = mutable_result->dataset->GetStatistics();
        });
    } catch (...) {  // NOLINT(bugprone-empty-catch)
        // Statistics are optional; report none rather than throw across the C boundary.
    }
    return result->statistics.c_str();
}

void
vsag_search_result_destroy(vsag_search_result_t* result) {
    delete result;
}

vsag_error_t*
vsag_index_create(const char* index_name, const char* index_param, vsag_index_t** out_index) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_index != nullptr, "out_index is NULL");
        *out_index = nullptr;
        VSAG_REQUIRE(index_name != nullptr and index_param != nullptr,
                     "index name and parameters must not be NULL");
        auto created = vsag::Factory::CreateIndex(index_name, index_param);
        if (not created.has_value()) {
            return make_error(created.error());
        }
        *out_index = new vsag_index{created.value()};
        return nullptr;
    });
}

vsag_error_t*
vsag_engine_options_create(vsag_engine_options_t** out_options) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_options != nullptr, "out_options is NULL");
        *out_options = new vsag_engine_options();
        return nullptr;
    });
}

void
vsag_engine_options_destroy(vsag_engine_options_t* options) {
    delete options;
}

vsag_error_t*
vsag_engine_options_set_allocator(vsag_engine_options_t* options,
                                  const char* name,
                                  vsag_allocate_fn allocate_fn,
                                  vsag_deallocate_fn deallocate_fn,
                                  vsag_reallocate_fn reallocate_fn,
                                  void* user_data) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(options != nullptr, "options is NULL");
        VSAG_REQUIRE(
            allocate_fn != nullptr and deallocate_fn != nullptr and reallocate_fn != nullptr,
            "allocator callbacks must not be NULL");
        options->allocator_name = name == nullptr ? "host_allocator" : name;
        options->allocate_fn = allocate_fn;
        options->deallocate_fn = deallocate_fn;
        options->reallocate_fn = reallocate_fn;
        options->allocator_user_data = user_data;
        return nullptr;
    });
}

vsag_error_t*
vsag_engine_options_set_thread_pool(vsag_engine_options_t* options,
                                    vsag_submit_fn submit_fn,
                                    void* user_data) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(options != nullptr, "options is NULL");
        VSAG_REQUIRE(submit_fn != nullptr, "submit_fn is NULL");
        options->submit_fn = submit_fn;
        options->pool_user_data = user_data;
        return nullptr;
    });
}

vsag_error_t*
vsag_engine_create(const vsag_engine_options_t* options, vsag_engine_t** out_engine) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_engine != nullptr, "out_engine is NULL");
        *out_engine = nullptr;
        auto state = std::make_shared<EngineState>();
        if (options != nullptr and options->allocate_fn != nullptr) {
            state->allocator = std::make_shared<CallbackAllocator>(options->allocator_name,
                                                                   options->allocate_fn,
                                                                   options->deallocate_fn,
                                                                   options->reallocate_fn,
                                                                   options->allocator_user_data);
        } else {
            state->allocator = vsag::Engine::CreateDefaultAllocator();
        }
        if (options != nullptr and options->submit_fn != nullptr) {
            state->thread_pool =
                std::make_shared<CallbackThreadPool>(options->submit_fn, options->pool_user_data);
        } else {
            auto pool = vsag::Engine::CreateThreadPool(
                static_cast<uint32_t>(vsag::Options::Instance().num_threads_building()));
            if (not pool.has_value()) {
                return make_error(pool.error());
            }
            state->thread_pool = pool.value();
        }
        state->resource = std::make_unique<vsag::Resource>(state->allocator, state->thread_pool);
        state->engine = std::make_unique<vsag::Engine>(state->resource.get());
        *out_engine = new vsag_engine{std::move(state)};
        return nullptr;
    });
}

void
vsag_engine_destroy(vsag_engine_t* engine) {
    delete engine;
}

vsag_error_t*
vsag_engine_create_index(vsag_engine_t* engine,
                         const char* index_name,
                         const char* index_param,
                         vsag_index_t** out_index) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_index != nullptr, "out_index is NULL");
        *out_index = nullptr;
        VSAG_REQUIRE(engine != nullptr, "engine is NULL");
        VSAG_REQUIRE(index_name != nullptr and index_param != nullptr,
                     "index name and parameters must not be NULL");
        auto* state = static_cast<EngineState*>(engine->state.get());
        auto created = state->engine->CreateIndex(index_name, index_param);
        if (not created.has_value()) {
            return make_error(created.error());
        }
        *out_index = new vsag_index{created.value(), engine->state};
        return nullptr;
    });
}

void
vsag_index_destroy(vsag_index_t* index) {
    delete index;
}

vsag_error_t*
vsag_index_build(vsag_index_t* index, const vsag_dataset_t* base) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        const bool is_simq = is_multi_vector_index(index->index.get());
        auto view = make_view(base, false, false, true, is_simq);
        if (is_simq and base->num_elements > 0 and index->index->GetNumElements() > 0) {
            return invalid_argument(
                "cannot call build on an already populated SIMQ index; use add or create a new "
                "index");
        }
        return to_error(index->index->Build(view.dataset));
    });
}

uint64_t
vsag_id_list_count(const vsag_id_list_t* ids) {
    return ids == nullptr ? 0 : ids->ids.size();
}

const int64_t*
vsag_id_list_data(const vsag_id_list_t* ids) {
    return ids == nullptr or ids->ids.empty() ? nullptr : ids->ids.data();
}

void
vsag_id_list_destroy(vsag_id_list_t* ids) {
    delete ids;
}

vsag_error_t*
vsag_index_build_with_failed_ids(vsag_index_t* index,
                                 const vsag_dataset_t* base,
                                 vsag_id_list_t** out_failed_ids) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_failed_ids != nullptr, "out_failed_ids is NULL");
        *out_failed_ids = nullptr;
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        const bool is_simq = is_multi_vector_index(index->index.get());
        auto view = make_view(base, false, false, true, is_simq);
        if (is_simq and base->num_elements > 0 and index->index->GetNumElements() > 0) {
            return invalid_argument(
                "cannot call build on an already populated SIMQ index; use add or create a new "
                "index");
        }
        auto result = index->index->Build(view.dataset);
        if (not result.has_value()) {
            return make_error(result.error());
        }
        *out_failed_ids = new VsagIdList{std::move(result.value())};
        return nullptr;
    });
}

vsag_error_t*
vsag_index_add_with_failed_ids(vsag_index_t* index,
                               const vsag_dataset_t* base,
                               vsag_id_list_t** out_failed_ids) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_failed_ids != nullptr, "out_failed_ids is NULL");
        *out_failed_ids = nullptr;
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        auto view =
            make_view(base, false, false, true, is_multi_vector_index(index->index.get()));
        auto result = index->index->Add(view.dataset);
        if (not result.has_value()) {
            return make_error(result.error());
        }
        *out_failed_ids = new VsagIdList{std::move(result.value())};
        return nullptr;
    });
}

vsag_error_t*
vsag_index_train(vsag_index_t* index, const vsag_dataset_t* data) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        auto view =
            make_view(data, false, false, false, is_multi_vector_index(index->index.get()));
        return to_error(index->index->Train(view.dataset));
    });
}

vsag_error_t*
vsag_index_add(vsag_index_t* index, const vsag_dataset_t* base, uint64_t* out_failed_count) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        auto view =
            make_view(base, false, false, true, is_multi_vector_index(index->index.get()));
        auto added = index->index->Add(view.dataset);
        if (not added.has_value()) {
            return make_error(added.error());
        }
        if (out_failed_count != nullptr) {
            *out_failed_count = added.value().size();
        }
        return nullptr;
    });
}

vsag_error_t*
vsag_index_remove(vsag_index_t* index,
                  const int64_t* ids,
                  uint64_t count,
                  uint64_t* out_removed_count) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(ids != nullptr or count == 0, "ids is NULL");
        auto removed = index->index->Remove(std::vector<int64_t>(ids, ids + count));
        if (not removed.has_value()) {
            return make_error(removed.error());
        }
        if (out_removed_count != nullptr) {
            *out_removed_count = removed.value();
        }
        return nullptr;
    });
}

vsag_error_t*
vsag_index_update_ids(vsag_index_t* index,
                      const int64_t* old_ids,
                      const int64_t* new_ids,
                      uint64_t count) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE((old_ids != nullptr and new_ids != nullptr) or count == 0, "ids is NULL");
        for (uint64_t i = 0; i < count; ++i) {
            auto updated = index->index->UpdateId(old_ids[i], new_ids[i]);
            if (not updated.has_value()) {
                return make_error(updated.error());
            }
            if (not updated.value()) {
                return make_error(VSAG_INTERNAL_ERROR, "failed to update id");
            }
        }
        return nullptr;
    });
}

vsag_error_t*
vsag_index_update_vector(vsag_index_t* index,
                         int64_t id,
                         const vsag_dataset_t* vector,
                         int32_t force_update) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        auto view =
            make_view(vector, true, false, false, is_multi_vector_index(index->index.get()));
        auto updated = index->index->UpdateVector(id, view.dataset, force_update != 0);
        if (not updated.has_value()) {
            return make_error(updated.error());
        }
        if (not updated.value()) {
            return make_error(VSAG_INTERNAL_ERROR, "failed to update vector");
        }
        return nullptr;
    });
}

vsag_error_t*
vsag_index_knn_search(const vsag_index_t* index,
                      const vsag_dataset_t* query,
                      int64_t k,
                      const char* parameters,
                      const vsag_filter_t* filter,
                      vsag_search_result_t** out_result) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_result != nullptr, "out_result is NULL");
        *out_result = nullptr;
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(parameters != nullptr, "parameters is NULL");
        // The query pointer itself is checked before any other argument, matching the
        // range_search ordering: a NULL query must never be reported as a bad k or limit.
        VSAG_REQUIRE(query != nullptr, "query is NULL");
        // Sparse backends scale k internally, so a negative value would overflow before the
        // result size is clamped. Reject it here for every caller of the C ABI, not just Python.
        VSAG_REQUIRE(k >= 0, "k must not be negative");
        const bool index_is_empty = index->index->GetNumElements() == 0;
        // Zero k is only meaningful on an empty index, where the native layer returns an empty
        // result before touching backend state. A populated SINDI index would instead build an
        // empty result heap and pop from it.
        VSAG_REQUIRE(k > 0 or index_is_empty, "k must be positive for a non-empty index");
        // ShouldSkipEmptyCheck may bypass the native empty-index early return for certain
        // parameters even on an empty index. The view then carries dim==0 into make_search_computer,
        // causing an out-of-bounds read in FP32Quantizer::ProcessQueryImpl.  Short-circuit the
        // zero-dim guard at the ABI layer so it never depends on the native empty-index check.
        //
        // Sparse queries always report dim==0 (the field is meaningless for sparse datasets),
        // so only reject dim==0 for dense-type queries (where at least one dense-vector pointer
        // is non-null, marking the dataset as dense).
        const bool is_dense_query =
            (query->float32_vectors != nullptr or query->float16_vectors != nullptr or
             query->int8_vectors != nullptr);
        const bool query_dim_is_zero = (query->dim == 0);
        if (is_dense_query) {
            VSAG_REQUIRE(not query_dim_is_zero or index_is_empty,
                         "knn_search dim must be positive for a non-empty index");
        }
        if (is_dense_query and query_dim_is_zero and index_is_empty) {
            if (auto* error = validate_threshold(parameters)) {
                return error;
            }
            return make_empty_result(out_result);
        }
        const std::string search_parameters(parameters);
        // Zero k is only meaningful on an empty index, where the answer is empty by definition.
        // Returning it here keeps the call off the backend: the emptiness observed above is not
        // synchronized with a concurrent Add, so a backend that became populated in between would
        // otherwise build an empty result heap and pop from it.
        if (k == 0) {
            if (auto* error = validate_threshold(search_parameters)) {
                return error;
            }
            return make_empty_result(out_result);
        }
        const bool ivf_routing =
            is_ivf_index(index->index.get()) and routing_maximum(search_parameters) >= 0;
        auto view = make_view(
            query, true, index_is_empty, false, is_multi_vector_index(index->index.get()));
        const auto& searched =
            filter == nullptr
                ? index->index->KnnSearch(view.dataset, k, search_parameters)
                : index->index->KnnSearch(view.dataset, k, search_parameters, filter->filter);
        return make_result(searched,
                           out_result,
                           std::numeric_limits<int64_t>::max(),
                           search_parameters,
                           ivf_routing);
    });
}

vsag_error_t*
vsag_index_range_search(const vsag_index_t* index,
                        const vsag_dataset_t* query,
                        float radius,
                        int64_t limit,
                        const char* parameters,
                        const vsag_filter_t* filter,
                        vsag_search_result_t** out_result) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_result != nullptr, "out_result is NULL");
        *out_result = nullptr;
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(parameters != nullptr, "parameters is NULL");
        VSAG_REQUIRE(limit == -1 or limit > 0, "range_search limit must be -1 or positive");
        VSAG_REQUIRE(query != nullptr, "query is NULL");
        const bool index_is_empty = index->index->GetNumElements() == 0;
        // Sparse queries always report dim==0 (the field is meaningless for sparse datasets),
        // so only reject dim==0 for dense-type queries.
        const bool is_dense_query =
            (query->float32_vectors != nullptr or query->float16_vectors != nullptr or
             query->int8_vectors != nullptr);
        const bool query_dim_is_zero = (query->dim == 0);
        if (is_dense_query) {
            VSAG_REQUIRE(not query_dim_is_zero or index_is_empty,
                         "range_search dim must be positive for a non-empty index");
        }
        if (is_dense_query and query_dim_is_zero and index_is_empty) {
            if (auto* error = validate_threshold(parameters)) {
                return error;
            }
            return make_empty_result(out_result);
        }
        auto view = make_view(
            query, true, index_is_empty, false, is_multi_vector_index(index->index.get()));
        const auto& searched =
            filter == nullptr ? index->index->RangeSearch(view.dataset, radius, parameters, limit)
                              : index->index->RangeSearch(
                                    view.dataset, radius, parameters, filter->filter, limit);
        return make_result(searched, out_result, std::numeric_limits<int64_t>::max());
    });
}

vsag_error_t*
vsag_index_knn_search_float32(const vsag_index_t* index,
                              const float* queries,
                              uint64_t num_queries,
                              uint64_t dim,
                              int64_t k,
                              const char* parameters,
                              const vsag_filter_t* filter,
                              int64_t* out_ids,
                              float* out_distances,
                              int64_t* out_counts) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(queries != nullptr and parameters != nullptr, "query or parameters is NULL");
        VSAG_REQUIRE(out_ids != nullptr and out_distances != nullptr, "output buffer is NULL");
        VSAG_REQUIRE(k > 0, "knn_search requires k >= 1");
        VSAG_REQUIRE(dim > 0, "dim must be positive");
        VSAG_REQUIRE(dim <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                     "dim exceeds int64 range");
        VSAG_REQUIRE(
            num_queries <= static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / dim /
                               sizeof(float),
            "query buffer size overflows");
        VSAG_REQUIRE(
            num_queries <= static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
                               static_cast<uint64_t>(k) / sizeof(int64_t),
            "result buffer size overflows");
        const std::string search_parameters(parameters);
        // Resolve the result bound once per batch. Only IVF bucket routing can return
        // more than k entries; the caller still provides exactly k slots per row.
        const auto bucket_limit =
            is_ivf_index(index->index.get()) ? routing_maximum(search_parameters) : -1;
        const auto maximum_count = bucket_limit >= 0 ? bucket_limit : k;
        for (uint64_t i = 0; i < num_queries; ++i) {
            auto query = vsag::Dataset::Make();
            query->Owner(false)
                ->NumElements(1)
                ->Dim(static_cast<int64_t>(dim))
                ->Float32Vectors(queries + i * dim);
            const auto& searched =
                filter == nullptr
                    ? index->index->KnnSearch(query, k, search_parameters)
                    : index->index->KnnSearch(query, k, search_parameters, filter->filter);
            if (not searched.has_value()) {
                return make_error(searched.error());
            }
            if (auto* error = validate_search_result(searched.value(), maximum_count)) {
                return error;
            }
            const auto count = searched.value()->GetDim();
            if (count != 0) {
                auto copy_n = std::min(count, k);
                std::memcpy(out_ids + i * k, searched.value()->GetIds(), copy_n * sizeof(int64_t));
                std::memcpy(out_distances + i * k,
                            searched.value()->GetDistances(),
                            copy_n * sizeof(float));
            }
            if (out_counts != nullptr) {
                // IVF routing counts buckets, not k: report the native count (bounded by
                // scan_buckets_count) so the caller can size a re-query; the copy above already
                // delivered the first k of them.
                out_counts[i] = count;
            }
        }
        return nullptr;
    });
}

vsag_error_t*
vsag_index_calc_distances_by_ids(const vsag_index_t* index,
                                 const vsag_dataset_t* query,
                                 const int64_t* ids,
                                 uint64_t count,
                                 float* out_distances) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE((ids != nullptr and out_distances != nullptr) or count == 0,
                     "ids or out_distances is NULL");
        auto view =
            make_view(query, true, false, false, is_multi_vector_index(index->index.get()));
        auto calculated =
            index->index->CalcDistancesById(view.dataset, ids, static_cast<int64_t>(count));
        if (not calculated.has_value()) {
            return make_error(calculated.error());
        }
        if (count > 0) {
            std::memcpy(out_distances, calculated.value()->GetDistances(), count * sizeof(float));
        }
        return nullptr;
    });
}

vsag_error_t*
vsag_index_get_vectors_by_ids(const vsag_index_t* index,
                              const int64_t* ids,
                              uint64_t count,
                              float* out_vectors) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(ids != nullptr and out_vectors != nullptr and count > 0,
                     "ids or out_vectors is NULL, or count is 0");
        auto fetched = index->index->GetRawVectorByIds(ids, static_cast<int64_t>(count));
        if (not fetched.has_value()) {
            return make_error(fetched.error());
        }
        const auto* vectors = fetched.value()->GetFloat32Vectors();
        if (vectors == nullptr) {
            return make_error(VSAG_INTERNAL_ERROR, "index returned no float32 vectors");
        }
        std::memcpy(out_vectors, vectors, count * fetched.value()->GetDim() * sizeof(float));
        return nullptr;
    });
}

vsag_error_t*
vsag_index_clone(const vsag_index_t* index, vsag_index_t** out_index) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_index != nullptr, "out_index is NULL");
        *out_index = nullptr;
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        auto cloned = index->index->Clone();
        if (not cloned.has_value()) {
            return make_error(cloned.error());
        }
        *out_index = new vsag_index{cloned.value(), index->owner};
        return nullptr;
    });
}

vsag_error_t*
vsag_index_export_model(const vsag_index_t* index, vsag_index_t** out_index) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_index != nullptr, "out_index is NULL");
        *out_index = nullptr;
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        auto exported = index->index->ExportModel();
        if (not exported.has_value()) {
            return make_error(exported.error());
        }
        *out_index = new vsag_index{exported.value(), index->owner};
        return nullptr;
    });
}

vsag_error_t*
vsag_index_serialize_file(const vsag_index_t* index, const char* file_path) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(file_path != nullptr, "file_path is NULL");
        std::ofstream file(file_path, std::ios::binary);
        if (not file.is_open()) {
            return make_error(
                VSAG_INTERNAL_ERROR,
                std::string(VSAG_FILE_IO_PREFIX "failed to open file for writing: ") + file_path);
        }
        auto serialized = index->index->Serialize(file);
        if (not serialized.has_value()) {
            return make_error(serialized.error());
        }
        file.flush();
        if (not file.good()) {
            return make_error(VSAG_INTERNAL_ERROR,
                              VSAG_FILE_IO_PREFIX "failed to flush serialized file");
        }
        file.close();
        if (file.fail()) {
            return make_error(VSAG_INTERNAL_ERROR,
                              VSAG_FILE_IO_PREFIX "failed to close serialized file");
        }
        return nullptr;
    });
}

vsag_error_t*
vsag_index_deserialize_file(vsag_index_t* index, const char* file_path) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(file_path != nullptr, "file_path is NULL");
        std::ifstream file(file_path, std::ios::binary);
        if (not file.is_open()) {
            return make_error(
                VSAG_MISSING_FILE,
                std::string(VSAG_FILE_IO_PREFIX "failed to open file for reading: ") + file_path);
        }
        auto deserialized = index->index->Deserialize(file);
        if (not deserialized.has_value()) {
            return make_error(deserialized.error());
        }
        if (file.bad() or file.fail()) {
            return make_error(VSAG_READ_ERROR,
                              VSAG_FILE_IO_PREFIX "failed to read serialized file");
        }
        file.close();
        if (file.fail()) {
            return make_error(VSAG_READ_ERROR,
                              VSAG_FILE_IO_PREFIX "failed to close serialized file");
        }
        return nullptr;
    });
}

vsag_error_t*
vsag_index_serialize_writer(const vsag_index_t* index, vsag_write_fn write_fn, void* user_data) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(write_fn != nullptr, "write_fn is NULL");
        auto failed = std::make_shared<bool>(false);
        auto serialized =
            index->index->Serialize([=](uint64_t offset, uint64_t size, const void* data) {
                if (*failed) {
                    return;
                }
                if (write_fn(user_data, offset, size, data) != 0) {
                    *failed = true;
                    throw std::runtime_error("write callback failed");
                }
            });
        if (*failed) {
            return make_error(VSAG_INTERNAL_ERROR, "write callback failed");
        }
        return to_error(serialized);
    });
}

vsag_error_t*
vsag_index_deserialize_reader(vsag_index_t* index,
                              vsag_read_fn read_fn,
                              vsag_size_fn size_fn,
                              void* user_data) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(read_fn != nullptr and size_fn != nullptr, "read_fn or size_fn is NULL");
        ReaderStreamBuf buffer(read_fn, size_fn, user_data);
        std::istream stream(&buffer);
        return to_error(index->index->Deserialize(stream));
    });
}

vsag_error_t*
vsag_index_get_num_elements(const vsag_index_t* index, int64_t* out_num_elements) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(out_num_elements != nullptr, "out_num_elements is NULL");
        *out_num_elements = index->index->GetNumElements();
        return nullptr;
    });
}

vsag_error_t*
vsag_index_get_memory_usage(const vsag_index_t* index, int64_t* out_memory_usage) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(out_memory_usage != nullptr, "out_memory_usage is NULL");
        *out_memory_usage = static_cast<int64_t>(index->index->GetMemoryUsage());
        return nullptr;
    });
}

vsag_error_t*
vsag_index_check_id_exist(const vsag_index_t* index, int64_t id, int32_t* out_exist) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(out_exist != nullptr, "out_exist is NULL");
        *out_exist = index->index->CheckIdExist(id) ? 1 : 0;
        return nullptr;
    });
}

vsag_error_t*
vsag_index_get_min_max_id(const vsag_index_t* index, int64_t* out_min_id, int64_t* out_max_id) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(out_min_id != nullptr and out_max_id != nullptr, "out id is NULL");
        auto range = index->index->GetMinAndMaxId();
        if (not range.has_value()) {
            return make_error(range.error());
        }
        *out_min_id = range.value().first;
        *out_max_id = range.value().second;
        return nullptr;
    });
}

vsag_error_t*
vsag_index_get_stats(const vsag_index_t* index, char** out_json) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_json != nullptr, "out_json is NULL");
        *out_json = nullptr;
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        auto stats = call_analysis([&]() { return index->index->GetStats(); });
        if (not stats.has_value()) {
            return stats.error();
        }
        *out_json = copy_string(stats.value());
        return nullptr;
    });
}

vsag_error_t*
vsag_index_analyze_by_search(vsag_index_t* index,
                             const vsag_dataset_t* query,
                             int64_t k,
                             const char* parameters,
                             const vsag_filter_t* filter,
                             char** out_json) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_json != nullptr, "out_json is NULL");
        *out_json = nullptr;
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(parameters != nullptr, "parameters is NULL");
        VSAG_REQUIRE(query != nullptr, "query is NULL");
        VSAG_REQUIRE(k > 0, "analyze_by_search requires k >= 1");
        // The analyzers keep k as a 32-bit count, so a wider value would silently wrap.
        VSAG_REQUIRE(k <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                     "analyze_by_search requires k <= 4294967295");
        if (filter != nullptr) {
            // The analyzers search and compute ground truth without a filter, so a filtered
            // request would report unfiltered results as if they were filtered.
            return make_error(vsag::Error(vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                          "analyze_by_search does not support filters yet; "
                                          "pass a NULL filter"));
        }
        auto view =
            make_view(query, false, false, false, is_multi_vector_index(index->index.get()));
        vsag::SearchRequest request;
        request.query_ = view.dataset;
        request.mode_ = vsag::SearchMode::KNN_SEARCH;
        request.topk_ = k;
        request.params_str_ = parameters;
        auto analysis =
            call_analysis([&]() { return index->index->AnalyzeIndexBySearch(request); });
        if (not analysis.has_value()) {
            return analysis.error();
        }
        *out_json = copy_string(analysis.value());
        return nullptr;
    });
}

vsag_error_t*
vsag_index_check_feature(const vsag_index_t* index,
                         const char* feature_name,
                         int32_t* out_supported) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_supported != nullptr, "out_supported is NULL");
        *out_supported = 0;
        VSAG_REQUIRE(index != nullptr, "index is NULL");
        VSAG_REQUIRE(feature_name != nullptr, "feature_name is NULL");
        const auto* entry = find_feature(feature_name);
        if (entry == nullptr) {
            return invalid_argument(std::string("unknown feature name: ") + feature_name);
        }
        *out_supported = index->index->CheckFeature(entry->feature) ? 1 : 0;
        return nullptr;
    });
}

vsag_error_t*
vsag_inspect_index_file(const char* file_path, char** out_json) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_json != nullptr, "out_json is NULL");
        *out_json = nullptr;
        VSAG_REQUIRE(file_path != nullptr, "file_path is NULL");
        auto inspected = vsag::IndexInspector::InspectFile(file_path);
        if (not inspected.has_value()) {
            return make_error(inspected.error());
        }
        *out_json = copy_string(inspected.value().ToJson());
        return nullptr;
    });
}

vsag_error_t*
vsag_index_load_file(const char* file_path, const char* build_parameter, vsag_index_t** out_index) {
    return guarded([&]() -> vsag_error_t* {
        VSAG_REQUIRE(out_index != nullptr, "out_index is NULL");
        *out_index = nullptr;
        VSAG_REQUIRE(file_path != nullptr, "file_path is NULL");
        const std::string override_parameter =
            build_parameter == nullptr ? std::string() : std::string(build_parameter);
        auto inspected = vsag::IndexInspector::InspectFile(file_path, override_parameter);
        if (inspected.has_value()) {
            std::string index_name = inspected.value().index_name;
            std::transform(
                index_name.begin(), index_name.end(), index_name.begin(), [](unsigned char c) {
                    return static_cast<char>(std::tolower(c));
                });
            if (index_name != vsag::INDEX_HGRAPH) {
                return make_error(vsag::Error(vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                              "only hgraph index files can be loaded; " +
                                                  std::string(file_path) + " is a " + index_name +
                                                  " index"));
            }
        }
        auto loaded = vsag::IndexInspector::LoadFile(file_path, override_parameter);
        if (not loaded.has_value()) {
            return make_error(loaded.error());
        }
        *out_index = new vsag_index{loaded.value()};
        return nullptr;
    });
}

}  // extern "C"
