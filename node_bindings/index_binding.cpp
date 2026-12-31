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

#include <napi.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "binding.h"
#include "vsag/dataset.h"
#include "vsag/vsag.h"

namespace {

const char*
error_code(vsag::ErrorType type) {
    using Type = vsag::ErrorType;
    switch (type) {
        case Type::UNKNOWN_ERROR:
            return "UNKNOWN_ERROR";
        case Type::INTERNAL_ERROR:
            return "INTERNAL_ERROR";
        case Type::INVALID_ARGUMENT:
            return "INVALID_ARGUMENT";
        case Type::WRONG_STATUS:
            return "WRONG_STATUS";
        case Type::BUILD_TWICE:
            return "BUILD_TWICE";
        case Type::INDEX_NOT_EMPTY:
            return "INDEX_NOT_EMPTY";
        case Type::UNSUPPORTED_INDEX:
            return "UNSUPPORTED_INDEX";
        case Type::UNSUPPORTED_INDEX_OPERATION:
            return "UNSUPPORTED_INDEX_OPERATION";
        case Type::DIMENSION_NOT_EQUAL:
            return "DIMENSION_NOT_EQUAL";
        case Type::INDEX_EMPTY:
            return "INDEX_EMPTY";
        case Type::NO_ENOUGH_MEMORY:
            return "NO_ENOUGH_MEMORY";
        case Type::READ_ERROR:
            return "READ_ERROR";
        case Type::MISSING_FILE:
            return "MISSING_FILE";
        case Type::INVALID_BINARY:
            return "INVALID_BINARY";
    }
    return "UNKNOWN_ERROR";
}

[[noreturn]] void
fail(Napi::Env env, const std::string& message, const char* code = "INVALID_ARGUMENT") {
    auto error = Napi::Error::New(env, message);
    error.Value().Set("code", code);
    throw error;
}

[[noreturn]] void
wrong_type(Napi::Env env, const std::string& expected) {
    auto error = Napi::TypeError::New(env, "Expected " + expected);
    error.Value().Set("code", "INVALID_ARGUMENT");
    throw error;
}

template <typename F>
auto
guarded(Napi::Env env, F fn) -> decltype(fn()) {
    try {
        return fn();
    } catch (const Napi::Error&) {
        throw;
    } catch (const nlohmann::json::exception& e) {
        fail(env, e.what());
    } catch (const std::bad_alloc& e) {
        fail(env, e.what(), "NO_ENOUGH_MEMORY");
    } catch (const std::exception& e) {
        fail(env, e.what(), "INTERNAL_ERROR");
    } catch (...) {
        fail(env, "Unknown native exception", "UNKNOWN_ERROR");
    }
}

template <typename Result>
void
check_result(Napi::Env env, const Result& result, const char* operation) {
    if (!result.has_value()) {
        const auto& error = result.error();
        fail(env, std::string(operation) + " failed: " + error.message, error_code(error.type));
    }
}

std::string
text(const Napi::Value& value, const char* name) {
    if (!value.IsString()) {
        wrong_type(value.Env(), std::string(name) + ": string");
    }
    auto str = value.As<Napi::String>().Utf8Value();
    if (str.empty() || str.find('\0') != std::string::npos) {
        fail(value.Env(), std::string(name) + " must not be empty or contain NUL");
    }
    return str;
}

int64_t
integer(const Napi::Value& value, const char* name) {
    if (!value.IsNumber()) {
        wrong_type(value.Env(), std::string(name) + ": number");
    }
    const double n = value.As<Napi::Number>().DoubleValue();
    constexpr double max_safe = 9007199254740991.0;
    if (!std::isfinite(n) || std::trunc(n) != n || std::abs(n) > max_safe) {
        fail(value.Env(), std::string(name) + " must be a safe integer");
    }
    return static_cast<int64_t>(n);
}

int64_t
positive(const Napi::Value& value, const char* name) {
    const auto n = integer(value, name);
    if (n <= 0 || n > std::numeric_limits<int32_t>::max()) {
        fail(value.Env(), std::string(name) + " must be a positive int32");
    }
    return n;
}

template <typename Array>
Array
view(const Napi::Value& value, napi_typedarray_type type, const char* expected) {
    if (!value.IsTypedArray() || value.As<Napi::TypedArray>().TypedArrayType() != type) {
        wrong_type(value.Env(), expected);
    }
    auto array = value.As<Array>();
    // Data() points at the first element of the view, including any subarray offset.
    auto buffer = array.ArrayBuffer();
    if (!buffer.IsArrayBuffer() || buffer.IsDetached() ||
        array.ByteOffset() > buffer.ByteLength() ||
        array.ByteLength() > buffer.ByteLength() - array.ByteOffset()) {
        fail(value.Env(), "Expected a valid view over an attached, non-shared ArrayBuffer");
    }
    return array;
}

Napi::BigInt64Array
ids_view(const Napi::Value& value) {
    return view<Napi::BigInt64Array>(value, napi_bigint64_array, "ids: BigInt64Array");
}

bool
supports_dense_fp32(vsag::IndexType type) {
    switch (type) {
        case vsag::IndexType::HGRAPH:
        case vsag::IndexType::IVF:
        case vsag::IndexType::PYRAMID:
        case vsag::IndexType::BRUTEFORCE:
        case vsag::IndexType::LAZY_HGRAPH:
            return true;
        default:
            return false;
    }
}

template <typename Array, typename T>
Array
copy_array(Napi::Env env, const T* data, uint64_t count) {
    if (count != 0 && data == nullptr) {
        fail(env, "Missing native result buffer", "INTERNAL_ERROR");
    }
    auto out = Array::New(env, count);
    if (count != 0) {
        std::copy_n(data, count, out.Data());
    }
    return out;
}

class VsagIndex : public Napi::ObjectWrap<VsagIndex> {
public:
    static Napi::Function
    GetClass(Napi::Env env) {
        return DefineClass(
            env,
            "Index",
            {
                InstanceMethod("close", &VsagIndex::Close),
                InstanceMethod("build", &VsagIndex::Call<&VsagIndex::Build>),
                InstanceMethod("add", &VsagIndex::Call<&VsagIndex::Add>),
                InstanceMethod("remove", &VsagIndex::Call<&VsagIndex::Remove>),
                InstanceMethod("knnSearch", &VsagIndex::Call<&VsagIndex::KnnSearch>),
                InstanceMethod("rangeSearch", &VsagIndex::Call<&VsagIndex::RangeSearch>),
                InstanceMethod("save", &VsagIndex::Call<&VsagIndex::Save>),
                InstanceMethod("load", &VsagIndex::Call<&VsagIndex::Load>),
                InstanceMethod("getNumElements", &VsagIndex::Call<&VsagIndex::GetNumElements>),
                InstanceMethod("getMemoryUsage", &VsagIndex::Call<&VsagIndex::GetMemoryUsage>),
                InstanceMethod("checkIdExist", &VsagIndex::Call<&VsagIndex::CheckIdExist>),
                InstanceMethod("getMinMaxId", &VsagIndex::Call<&VsagIndex::GetMinMaxId>),
                InstanceMethod("calcDistancesById",
                               &VsagIndex::Call<&VsagIndex::CalcDistancesById>),
                InstanceMethod("calDistanceById", &VsagIndex::Call<&VsagIndex::CalcDistancesById>),
            });
    }

    explicit VsagIndex(const Napi::CallbackInfo& info) : Napi::ObjectWrap<VsagIndex>(info) {
        const auto env = info.Env();
        guarded(env, [&] {
            const auto name = text(info[0], "name");
            const auto parameters = text(info[1], "parameters");
            const auto config = nlohmann::json::parse(parameters);
            if (!config.is_object()) {
                fail(env, "Index parameters must be a JSON object");
            }
            const bool dense_config =
                config.value("dtype", "") == "float32" && config.value("repr", "dense") == "dense";
            int64_t dim = 0;
            if (dense_config) {
                const auto& value = config.at("dim");
                if (!value.is_number_integer() || value <= 0 ||
                    value > std::numeric_limits<int32_t>::max()) {
                    fail(env, "Index dim must be a positive int32");
                }
                dim = value.get<int64_t>();
            }
            auto index = vsag::Factory::CreateIndex(name, parameters);
            check_result(env, index, "createIndex");
            index_ = index.value();
            // Factory names are aliases; only the created backend determines the dataset API.
            dense_fp32_ = dense_config && supports_dense_fp32(index_->GetIndexType());
            if (dense_fp32_) {
                dim_ = dim;
            }
        });
    }

private:
    template <Napi::Value (VsagIndex::*Method)(const Napi::CallbackInfo&)>
    Napi::Value
    Call(const Napi::CallbackInfo& info) {
        return guarded(info.Env(), [&] {
            if (!index_) {
                fail(info.Env(), "Index is closed", "WRONG_STATUS");
            }
            return (this->*Method)(info);
        });
    }

    Napi::Value
    Close(const Napi::CallbackInfo& info) {
        index_.reset();
        return info.Env().Undefined();
    }

    Napi::Float32Array
    Vectors(const Napi::Value& value, const char* operation, int64_t count = 1) const {
        auto vectors = view<Napi::Float32Array>(value, napi_float32_array, "vectors: Float32Array");
        if (!dense_fp32_) {
            fail(
                value.Env(),
                std::string(operation) + " failed: only dense float32 representation is supported");
        }
        // Both inputs are positive int32s; widen before multiplying and check byte capacity.
        const uint64_t elements = static_cast<uint64_t>(count) * dim_;
        if (elements > std::numeric_limits<size_t>::max() / sizeof(float) ||
            vectors.ElementLength() != elements) {
            fail(value.Env(),
                 std::string(operation) + " failed: vector length must match count * dimension");
        }
        return vectors;
    }

    Napi::Value
    Insert(const Napi::CallbackInfo& info, bool build) {
        const auto env = info.Env();
        const char* operation = build ? "build" : "add";
        const auto count = positive(info[2], "numElements");
        const auto dim = positive(info[3], "dim");
        const auto vectors = Vectors(info[0], operation, count);
        const auto ids = ids_view(info[1]);
        if (dim != dim_ || ids.ElementLength() != static_cast<uint64_t>(count)) {
            fail(env, "Expected dim == index dimension and ids.length == numElements");
        }
        auto dataset = vsag::Dataset::Make();
        dataset->Owner(false)
            ->Dim(dim)
            ->NumElements(count)
            ->Ids(ids.Data())
            ->Float32Vectors(vectors.Data());
        const auto result = build ? index_->Build(dataset) : index_->Add(dataset);
        check_result(env, result, operation);
        const auto& failed = result.value();
        return copy_array<Napi::BigInt64Array>(env, failed.data(), failed.size());
    }

    Napi::Value
    Build(const Napi::CallbackInfo& info) {
        return Insert(info, true);
    }

    Napi::Value
    Add(const Napi::CallbackInfo& info) {
        return Insert(info, false);
    }

    Napi::Value
    Remove(const Napi::CallbackInfo& info) {
        auto ids = ids_view(info[0]);
        if (ids.ElementLength() == 0) {
            return Napi::Number::New(info.Env(), 0);
        }
        const std::vector<int64_t> labels(ids.Data(), ids.Data() + ids.ElementLength());
        const auto result = index_->Remove(labels);
        check_result(info.Env(), result, "remove");
        return Napi::Number::New(info.Env(), result.value());
    }

    vsag::DatasetPtr
    Query(const Napi::Value& value, const char* operation) const {
        auto vector = Vectors(value, operation);
        auto query = vsag::Dataset::Make();
        query->Owner(false)->Dim(dim_)->NumElements(1)->Float32Vectors(vector.Data());
        return query;
    }

    Napi::Value
    Search(const Napi::CallbackInfo& info, bool knn) {
        const auto env = info.Env();
        const char* operation = knn ? "knnSearch" : "rangeSearch";
        const auto query = Query(info[0], operation);
        const auto params = text(info[2], "parameters");
        if (!nlohmann::json::parse(params).is_object()) {
            fail(env, "Search parameters must be a JSON object");
        }
        // Inherited JS setters may call close(). Keep the allocator alive until result dies.
        const auto index = index_;
        auto result = [&] {
            if (knn) {
                return index->KnnSearch(query, positive(info[1], "k"), params);
            }
            if (!info[1].IsNumber()) {
                wrong_type(env, "threshold: number");
            }
            const auto threshold = info[1].As<Napi::Number>().DoubleValue();
            if (!std::isfinite(threshold) || threshold < 0 ||
                threshold > std::numeric_limits<float>::max()) {
                fail(env, "threshold must be a finite non-negative float32");
            }
            return index->RangeSearch(query, static_cast<float>(threshold), params);
        }();
        check_result(env, result, operation);
        const auto& data = result.value();
        if (!data || data->GetDim() < 0) {
            fail(env, "Invalid native search result", "INTERNAL_ERROR");
        }
        const auto count = static_cast<uint64_t>(data->GetDim());
        auto obj = Napi::Object::New(env);
        obj.Set("ids", copy_array<Napi::BigInt64Array>(env, data->GetIds(), count));
        obj.Set("distances", copy_array<Napi::Float32Array>(env, data->GetDistances(), count));
        return obj;
    }

    Napi::Value
    KnnSearch(const Napi::CallbackInfo& info) {
        return Search(info, true);
    }

    Napi::Value
    RangeSearch(const Napi::CallbackInfo& info) {
        return Search(info, false);
    }

    Napi::Value
    Save(const Napi::CallbackInfo& info) {
        const auto filename = text(info[0], "filename");
        std::ofstream file(filename, std::ios::binary);
        if (!file) {
            fail(info.Env(), "Cannot open file for writing: " + filename, "WRITE_ERROR");
        }
        const auto result = index_->Serialize(file);
        check_result(info.Env(), result, "save");
        file.close();
        if (!file) {
            fail(info.Env(), "Cannot finish writing: " + filename, "WRITE_ERROR");
        }
        return info.Env().Undefined();
    }

    Napi::Value
    Load(const Napi::CallbackInfo& info) {
        const auto filename = text(info[0], "filename");
        std::ifstream file(filename, std::ios::binary);
        if (!file) {
            fail(info.Env(), "Cannot open file for reading: " + filename, "READ_ERROR");
        }
        const auto result = index_->Deserialize(file);
        check_result(info.Env(), result, "load");
        return info.Env().Undefined();
    }

    Napi::Value
    GetNumElements(const Napi::CallbackInfo& info) {
        return Napi::Number::New(info.Env(), index_->GetNumElements());
    }

    Napi::Value
    GetMemoryUsage(const Napi::CallbackInfo& info) {
        return Napi::Number::New(info.Env(), index_->GetMemoryUsage());
    }

    Napi::Value
    CheckIdExist(const Napi::CallbackInfo& info) {
        int64_t id;
        if (info[0].IsBigInt()) {
            bool lossless = false;
            id = info[0].As<Napi::BigInt>().Int64Value(&lossless);
            if (!lossless) {
                fail(info.Env(), "id must fit in signed int64");
            }
        } else {
            id = integer(info[0], "id");
        }
        return Napi::Boolean::New(info.Env(), index_->CheckIdExist(id));
    }

    Napi::Value
    GetMinMaxId(const Napi::CallbackInfo& info) {
        const auto env = info.Env();
        auto result = index_->GetMinAndMaxId();
        check_result(env, result, "getMinMaxId");
        auto obj = Napi::Object::New(env);
        obj.Set("minId", Napi::BigInt::New(env, result.value().first));
        obj.Set("maxId", Napi::BigInt::New(env, result.value().second));
        return obj;
    }

    Napi::Value
    CalcDistancesById(const Napi::CallbackInfo& info) {
        const auto env = info.Env();
        const auto query = Query(info[0], "calcDistancesById");
        const auto ids = ids_view(info[1]);
        const auto count = static_cast<int64_t>(ids.ElementLength());
        if (count == 0) {
            return Napi::Float32Array::New(env, 0);
        }
        const auto result = index_->CalcDistancesById(query, ids.Data(), count);
        check_result(env, result, "calcDistancesById");
        if (!result.value() || result.value()->GetDim() != count) {
            fail(env, "Invalid native distance count", "INTERNAL_ERROR");
        }
        return copy_array<Napi::Float32Array>(env, result.value()->GetDistances(), count);
    }

    int64_t dim_{0};
    bool dense_fp32_{false};
    std::shared_ptr<vsag::Index> index_;
};

}  // namespace

void
InitIndex(Napi::Env env, Napi::Object exports) {
    exports.Set("Index", VsagIndex::GetClass(env));
}
