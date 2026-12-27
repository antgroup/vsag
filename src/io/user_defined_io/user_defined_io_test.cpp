// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "io/user_defined_io/user_defined_io.h"

#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "index_common_param.h"
#include "unittest.h"
#include "vsag/factory.h"

namespace {

struct ByteStore {
    std::shared_ptr<vsag::Allocator> allocator = vsag::Engine::CreateDefaultAllocator();
    std::mutex mutex;
    std::vector<uint8_t> bytes;
    uint64_t reads{0};
    uint64_t writes{0};
    uint64_t resizes{0};
    bool fail_writes{false};
    bool fail_resizes{false};
};

vsag::UserDefinedIOPair
make_storage(const std::shared_ptr<ByteStore>& store) {
    return vsag::Factory::CreateUserDefinedIO(
        [store](uint64_t offset, uint64_t len, void* destination) {
            std::lock_guard<std::mutex> lock(store->mutex);
            if (offset > store->bytes.size() or len > store->bytes.size() - offset) {
                throw std::runtime_error("read out of bounds");
            }
            if (len > 0) {
                std::memcpy(destination, store->bytes.data() + offset, len);
            }
            ++store->reads;
        },
        [store](uint64_t offset, uint64_t len, const void* source) {
            std::lock_guard<std::mutex> lock(store->mutex);
            if (store->fail_writes) {
                throw std::runtime_error("write failed");
            }
            if (offset > UINT64_MAX - len) {
                throw std::runtime_error("write overflow");
            }
            if (offset + len > store->bytes.size()) {
                store->bytes.resize(offset + len);
            }
            if (len > 0) {
                std::memcpy(store->bytes.data() + offset, source, len);
            }
            ++store->writes;
        },
        [store](uint64_t size) {
            std::lock_guard<std::mutex> lock(store->mutex);
            if (store->fail_resizes) {
                throw std::runtime_error("resize failed");
            }
            store->bytes.resize(size);
            ++store->resizes;
        },
        0);
}

std::unique_ptr<vsag::UserDefinedIO>
make_io(const std::shared_ptr<ByteStore>& store, bool cache = false) {
    auto storage = make_storage(store);
    auto storages = std::make_shared<vsag::UserDefinedIOSet>();
    storages->Set("test", storage.reader, storage.writer);
    auto param = std::make_shared<vsag::UserDefinedIOParameter>();
    param->user_defined_io = "test";
    param->enable_read_cache_ = cache;
    param->read_cache_total_size_ = 1 << 20;
    vsag::IndexCommonParam common;
    common.allocator_ = store->allocator;
    common.user_defined_ios_ = storages;
    return std::make_unique<vsag::UserDefinedIO>(param, common);
}

}  // namespace

TEST_CASE("UserDefinedIO grow overwrite shrink and failures", "[ut][UserDefinedIO]") {
    auto store = std::make_shared<ByteStore>();
    auto io = make_io(store, true);
    const std::vector<uint8_t> initial{1, 2, 3, 4};
    io->WriteAt(0, initial.data(), initial.size());
    REQUIRE(io->Size() == initial.size());

    std::vector<uint8_t> result(initial.size());
    REQUIRE(io->ReadAt(0, result.size(), result.data()));
    REQUIRE(result == initial);
    const auto cached_reads = store->reads;
    REQUIRE(cached_reads > 0);
    REQUIRE(io->ReadAt(0, result.size(), result.data()));
    REQUIRE(store->reads == cached_reads);

    const std::vector<uint8_t> overwrite{9, 8};
    io->WriteAt(1, overwrite.data(), overwrite.size());
    REQUIRE(io->ReadAt(0, result.size(), result.data()));
    REQUIRE(store->reads > cached_reads);
    REQUIRE(result == std::vector<uint8_t>{1, 9, 8, 4});

    io->ResizeForOverwrite(8);
    REQUIRE(io->Size() == 8);
    REQUIRE(store->bytes.size() == 8);
    io->Shrink(2);
    REQUIRE(io->Size() == 2);
    REQUIRE_FALSE(io->ReadAt(0, result.size(), result.data()));
    REQUIRE(store->writes == 2);
    REQUIRE(store->resizes == 2);

    store->fail_writes = true;
    REQUIRE_THROWS(io->WriteAt(0, initial.data(), initial.size()));
    REQUIRE(io->Size() == 2);
}

TEST_CASE("CallbackStorage validates reads, completes once, and grows empty writes",
          "[ut][UserDefinedIO]") {
    auto store = std::make_shared<ByteStore>();
    auto storage = make_storage(store);
    REQUIRE_THROWS(storage.reader->Read(0, 1, nullptr));

    uint64_t completions = 0;
    REQUIRE_THROWS(storage.reader->AsyncRead(
        0, 1, nullptr, [&completions](vsag::IOErrorCode code, const std::string&) {
            ++completions;
            REQUIRE(code == vsag::IOErrorCode::IO_ERROR);
            throw std::runtime_error("completion failed");
        }));
    REQUIRE(completions == 1);

    storage.writer->Write(7, 0, nullptr);
    REQUIRE(storage.reader->Size() == 7);
    REQUIRE(store->bytes.size() == 7);
    REQUIRE(store->writes == 0);
    REQUIRE(store->resizes == 1);

    store->fail_resizes = true;
    REQUIRE_THROWS(storage.writer->Write(9, 0, nullptr));
    REQUIRE(storage.reader->Size() == 7);
    REQUIRE(store->bytes.size() == 7);
    REQUIRE_THROWS(storage.writer->Resize(2));
    REQUIRE(storage.reader->Size() == 7);
    REQUIRE(store->bytes.size() == 7);
    store->fail_resizes = false;
    storage.writer->Resize(2);
    REQUIRE(storage.reader->Size() == 2);
    REQUIRE(store->bytes.size() == 2);
}

TEST_CASE("UserDefinedIO parameter reuse does not leak bound handles", "[ut][UserDefinedIO]") {
    auto first = std::make_shared<ByteStore>();
    auto second = std::make_shared<ByteStore>();
    auto first_storage = make_storage(first);
    auto second_storage = make_storage(second);
    auto parameter = std::make_shared<vsag::UserDefinedIOParameter>();
    parameter->user_defined_io = "shared_name";

    vsag::IndexCommonParam first_common;
    first_common.allocator_ = first->allocator;
    auto first_set = std::make_shared<vsag::UserDefinedIOSet>();
    first_set->Set("shared_name", first_storage.reader, first_storage.writer);
    first_common.user_defined_ios_ = first_set;

    vsag::IndexCommonParam second_common;
    second_common.allocator_ = second->allocator;
    auto second_set = std::make_shared<vsag::UserDefinedIOSet>();
    second_set->Set("shared_name", second_storage.reader, second_storage.writer);
    second_common.user_defined_ios_ = second_set;

    vsag::UserDefinedIO first_io(parameter, first_common);
    vsag::UserDefinedIO second_io(parameter, second_common);
    REQUIRE(parameter->GetReader() == nullptr);
    REQUIRE(parameter->GetWriter() == nullptr);
    auto unnamed = std::make_shared<vsag::UserDefinedIOParameter>();
    REQUIRE_THROWS(vsag::UserDefinedIO(unnamed, first_common));

    const std::vector<uint8_t> first_bytes{1, 2};
    const std::vector<uint8_t> second_bytes{8, 9, 10};
    first_io.WriteAt(0, first_bytes.data(), first_bytes.size());
    second_io.WriteAt(0, second_bytes.data(), second_bytes.size());
    REQUIRE(first->bytes == first_bytes);
    REQUIRE(second->bytes == second_bytes);
}

TEST_CASE("UserDefinedIOSet rejects invalid registrations", "[ut][UserDefinedIO]") {
    auto store = std::make_shared<ByteStore>();
    auto storage = make_storage(store);
    vsag::UserDefinedIOSet storages;

    REQUIRE_THROWS_AS(storages.Set("", storage.reader, storage.writer), std::invalid_argument);
    REQUIRE_THROWS_AS(storages.Set("null_reader", nullptr, storage.writer), std::invalid_argument);
    REQUIRE_THROWS_AS(storages.Set("null_writer", storage.reader, nullptr), std::invalid_argument);
    REQUIRE_NOTHROW(storages.Set("valid", storage.reader, storage.writer));
    REQUIRE_THROWS_AS(storages.Set("valid", storage.reader, storage.writer), std::invalid_argument);
    REQUIRE(storages.Contains("valid"));
    REQUIRE(storage.reader != nullptr);
    REQUIRE(storage.writer != nullptr);
    const auto retained = storages.Get("valid");
    REQUIRE(retained.has_value());
    for (uint64_t i = 0; i < 1024; ++i) {
        storages.Set("other_" + std::to_string(i), storage.reader, storage.writer);
    }
    const auto still_valid = storages.Get("valid");
    REQUIRE(still_valid.has_value());
    REQUIRE(retained->reader == still_valid->reader);
    REQUIRE(retained->writer == still_valid->writer);
    REQUIRE(retained->reader == storage.reader);
    REQUIRE(retained->writer == storage.writer);
    REQUIRE(not storages.Get("missing").has_value());
}

TEST_CASE("CallbackStorage completion can reenter after success and failure",
          "[ut][UserDefinedIO]") {
    auto store = std::make_shared<ByteStore>();
    auto storage = make_storage(store);
    storage.writer->Resize(1);
    uint8_t byte = 0;
    uint64_t completions = 0;
    for (const auto offset : {uint64_t{0}, uint64_t{2}}) {
        storage.reader->AsyncRead(
            offset, 1, &byte, [&](vsag::IOErrorCode code, const std::string&) {
                ++completions;
                REQUIRE(code == (offset == 0 ? vsag::IOErrorCode::IO_SUCCESS
                                             : vsag::IOErrorCode::IO_ERROR));
                REQUIRE(storage.reader->Size() == 1);
                storage.writer->Resize(1);
            });
    }
    REQUIRE(completions == 2);
}

TEST_CASE("UserDefinedBackend preserves read error channels and skips empty reads",
          "[ut][UserDefinedIO]") {
    auto allocator = vsag::Engine::CreateDefaultAllocator();
    uint64_t reads = 0;
    auto storage = vsag::Factory::CreateUserDefinedIO(
        [&](uint64_t, uint64_t, void*) {
            ++reads;
            throw std::runtime_error("read failed");
        },
        [](uint64_t, uint64_t, const void*) {},
        [](uint64_t) {},
        1);
    auto param = std::make_shared<vsag::UserDefinedIOParameter>();
    param = param->WithStorage(storage);
    vsag::UserDefinedBackend backend(allocator.get());
    REQUIRE(backend.Initialize(param, false, 0, 0) == 1);
    auto strict_param = std::make_shared<vsag::UserDefinedIOParameter>(*param);
    auto strict_reader = vsag::Factory::CreateReadFuncReader(
        [](uint64_t, uint64_t, void*) { throw std::runtime_error("unexpected read"); }, 1);
    strict_param = strict_param->WithStorage({strict_reader, storage.writer});
    vsag::UserDefinedBackend strict_backend(allocator.get());
    REQUIRE(strict_backend.Initialize(strict_param, false, 0, 0) == 1);
    REQUIRE(strict_backend.ReadAt(0, 0, nullptr));
    REQUIRE(reads == 0);
    uint8_t byte = 0;
    REQUIRE_THROWS(backend.ReadAt(0, 1, &byte));
    const vsag::ReadRequest request{&byte, 0, 1};
    REQUIRE_THROWS(backend.ReadMany(&request, 1));
    const uint64_t size = 1;
    const uint64_t offset = 0;
    REQUIRE_FALSE(backend.ReadManyContiguous(&byte, &size, &offset, 1));
    REQUIRE(reads == 3);
}

TEST_CASE("UserDefinedIO factory parsing preserves common configuration", "[ut][UserDefinedIO]") {
    auto original = std::make_shared<vsag::UserDefinedIOParameter>();
    original->user_defined_io = "test";
    original->enable_read_cache_ = true;
    original->read_cache_total_size_ = 4096;
    original->enable_prefetch_hint_ = true;
    auto parsed = vsag::IOParameter::GetIOParameterByJson(original->ToJson());
    REQUIRE(parsed != nullptr);
    REQUIRE(parsed->enable_read_cache_);
    REQUIRE(parsed->read_cache_total_size_ == 4096);
    REQUIRE(parsed->enable_prefetch_hint_);
}

TEST_CASE("CallbackStorage rejects empty callbacks as invalid arguments", "[ut][UserDefinedIO]") {
    const auto read = [](uint64_t, uint64_t, void*) {};
    const auto write = [](uint64_t, uint64_t, const void*) {};
    const auto resize = [](uint64_t) {};
    REQUIRE_THROWS_AS(vsag::Factory::CreateUserDefinedIO({}, write, resize, 0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(vsag::Factory::CreateUserDefinedIO(read, {}, resize, 0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(vsag::Factory::CreateUserDefinedIO(read, write, {}, 0),
                      std::invalid_argument);
    auto store = std::make_shared<ByteStore>();
    auto storage = make_storage(store);
    storage.writer->Resize(1);
    uint8_t byte = 0;
    REQUIRE_THROWS_AS(storage.reader->AsyncRead(0, 1, &byte, {}), std::invalid_argument);
    REQUIRE(store->reads == 0);
}

TEST_CASE("UserDefinedBackend submission completes synchronously", "[ut][UserDefinedIO]") {
    REQUIRE_FALSE(vsag::UserDefinedBackendCapabilities::AsyncReadable);
    auto store = std::make_shared<ByteStore>();
    auto storage = make_storage(store);
    storage.writer->Resize(1);
    auto param = std::make_shared<vsag::UserDefinedIOParameter>();
    param = param->WithStorage(storage);
    vsag::UserDefinedBackend backend(store->allocator.get());
    REQUIRE(backend.Initialize(param, false, 0, 0) == 1);
    uint8_t byte = 1;
    const vsag::ReadRequest request{&byte, 0, 1};
    auto operation = backend.SubmitReads(&request, 1);
    REQUIRE(store->reads == 1);
    REQUIRE(byte == 0);
    REQUIRE(operation.Poll());
    REQUIRE(operation.Wait());
}

namespace {

// Reader that also implements ReaderPrefetcher, to prove UserDefinedBackend forwards hints the
// same way the read-only ReaderIO backend does.
class PrefetchingStore : public vsag::Reader, public vsag::ReaderPrefetcher {
public:
    explicit PrefetchingStore(std::vector<uint8_t> bytes) : bytes_(std::move(bytes)) {
    }

    void
    Read(uint64_t offset, uint64_t len, void* dest) override {
        if (offset > bytes_.size() or len > bytes_.size() - offset) {
            throw std::runtime_error("read out of bounds");
        }
        if (len > 0) {
            std::memcpy(dest, bytes_.data() + offset, len);
        }
        ++reads;
    }

    void
    AsyncRead(uint64_t offset, uint64_t len, void* dest, vsag::CallBack callback) override {
        try {
            Read(offset, len, dest);
            callback(vsag::IOErrorCode::IO_SUCCESS, "success");
        } catch (const std::exception& error) {
            callback(vsag::IOErrorCode::IO_ERROR, error.what());
        }
    }

    [[nodiscard]] uint64_t
    Size() const override {
        return bytes_.size();
    }

    void
    Prefetch(uint64_t offset, uint64_t len) override {
        ++prefetches;
        last_offset = offset;
        last_len = len;
    }

    uint64_t reads{0};
    uint64_t prefetches{0};
    uint64_t last_offset{0};
    uint64_t last_len{0};

private:
    std::vector<uint8_t> bytes_;
};

class NoopWriter : public vsag::Writer {
public:
    void
    Write(uint64_t /*offset*/, uint64_t /*len*/, const void* /*source*/) override {
    }

    void
    Resize(uint64_t /*size*/) override {
    }
};

}  // namespace

TEST_CASE("UserDefinedBackend forwards prefetch hints to a prefetching Reader",
          "[ut][UserDefinedIO]") {
    auto reader = std::make_shared<PrefetchingStore>(std::vector<uint8_t>(64, 7));
    auto writer = std::make_shared<NoopWriter>();
    auto param = std::make_shared<vsag::UserDefinedIOParameter>();
    param->user_defined_io = "prefetch";
    param = param->WithStorage(vsag::UserDefinedIOPair{reader, writer});
    auto allocator = vsag::Engine::CreateDefaultAllocator();
    vsag::UserDefinedBackend backend(allocator.get());
    REQUIRE(backend.Initialize(param, false, 0, 0) == 64);

    backend.Prefetch(8, 16);
    REQUIRE(reader->prefetches == 1);
    REQUIRE(reader->last_offset == 8);
    REQUIRE(reader->last_len == 16);

    // Hints beyond the end are clamped to the readable extent.
    backend.Prefetch(60, 100);
    REQUIRE(reader->prefetches == 2);
    REQUIRE(reader->last_offset == 60);
    REQUIRE(reader->last_len == 4);

    // Out-of-range and empty hints are ignored rather than forwarded.
    backend.Prefetch(64, 1);
    backend.Prefetch(0, 0);
    REQUIRE(reader->prefetches == 2);
}

TEST_CASE("UserDefinedBackend filters zero-size entries before MultiRead", "[ut][UserDefinedIO]") {
    auto store = std::make_shared<ByteStore>();
    auto storage = make_storage(store);
    storage.writer->Resize(4);
    const std::vector<uint8_t> payload{9, 8, 7, 6};
    storage.writer->Write(0, payload.size(), payload.data());
    auto param = std::make_shared<vsag::UserDefinedIOParameter>();
    param->user_defined_io = "zeros";
    param = param->WithStorage(storage);
    vsag::UserDefinedBackend backend(store->allocator.get());
    REQUIRE(backend.Initialize(param, false, 0, 0) == 4);

    // MultiRead fills the destination as a packed buffer: the two surviving entries are written
    // back to back, so the buffer must hold the sum of the non-empty sizes.
    std::vector<uint8_t> packed(2, 0);
    const uint64_t sizes[4] = {1, 0, 1, 0};
    const uint64_t offsets[4] = {0, 0, 3, 1};
    REQUIRE(backend.ReadManyContiguous(packed.data(), sizes, offsets, 4));
    REQUIRE(packed[0] == 9);
    REQUIRE(packed[1] == 6);

    // All-empty requests succeed without touching the Reader.
    const auto reads_before = store->reads;
    const uint64_t empty_sizes[2] = {0, 0};
    const uint64_t empty_offsets[2] = {0, 0};
    REQUIRE(backend.ReadManyContiguous(nullptr, empty_sizes, empty_offsets, 2));
    REQUIRE(store->reads == reads_before);
}

TEST_CASE("UserDefinedIO rejects missing pairs", "[ut][UserDefinedIO]") {
    auto param = std::make_shared<vsag::UserDefinedIOParameter>();
    param->user_defined_io = "missing";
    vsag::IndexCommonParam common;
    common.allocator_ = vsag::Engine::CreateDefaultAllocator();
    common.user_defined_ios_ = std::make_shared<vsag::UserDefinedIOSet>();
    REQUIRE_THROWS(vsag::UserDefinedIO(param, common));
}

namespace {

class FailingAllocator : public vsag::Allocator {
public:
    std::string
    Name() override {
        return "FailingAllocator";
    }

    void*
    Allocate(uint64_t size) override {
        if (fail_next) {
            fail_next = false;
            return nullptr;
        }
        return std::malloc(size);
    }

    void
    Deallocate(void* data) override {
        std::free(data);
    }

    void*
    Reallocate(void* data, uint64_t size) override {
        return std::realloc(data, size);
    }

    bool fail_next{false};
};

class ThrowingPrefetchStore : public vsag::Reader, public vsag::ReaderPrefetcher {
public:
    void
    Read(uint64_t /*offset*/, uint64_t /*len*/, void* /*dest*/) override {
        throw std::runtime_error("read error");
    }

    void
    AsyncRead(uint64_t /*offset*/,
              uint64_t /*len*/,
              void* /*dest*/,
              vsag::CallBack callback) override {
        callback(vsag::IOErrorCode::IO_ERROR, "error");
    }

    [[nodiscard]] uint64_t
    Size() const override {
        return 32;
    }

    void
    Prefetch(uint64_t /*offset*/, uint64_t /*len*/) override {
        throw std::runtime_error("prefetch failed");
    }
};

}  // namespace

TEST_CASE("UserDefinedBackend uninitialized, invalid init, and edge cases", "[ut][UserDefinedIO]") {
    FailingAllocator allocator;
    vsag::UserDefinedBackend backend(&allocator);

    REQUIRE(vsag::UserDefinedBackend::InitialLogicalSize() == 0);
    REQUIRE(vsag::UserDefinedBackend::MemoryUsage(1024) == 0);
    REQUIRE(vsag::UserDefinedBackend::Data() == nullptr);
    REQUIRE(backend.AllocatorPtr() == &allocator);

    // BindSerializedRange always throws UNSUPPORTED_INDEX_OPERATION.
    REQUIRE_THROWS_AS(vsag::UserDefinedBackend::BindSerializedRange(0, 16), vsag::VsagException);

    // Uninitialized calls throw INTERNAL_ERROR.
    uint8_t byte = 0;
    const vsag::ReadRequest req{&byte, 0, 1};
    const uint64_t size = 1;
    const uint64_t offset = 0;
    bool need_release = false;
    REQUIRE_THROWS_AS(backend.ReadAt(0, 1, &byte), vsag::VsagException);
    REQUIRE_THROWS_AS(backend.ReadMany(&req, 1), vsag::VsagException);
    REQUIRE_THROWS_AS(backend.ReadManyContiguous(&byte, &size, &offset, 1), vsag::VsagException);
    REQUIRE_THROWS_AS(backend.SubmitReads(&req, 1), vsag::VsagException);
    REQUIRE_THROWS_AS(backend.Acquire(0, 1), vsag::VsagException);
    REQUIRE_THROWS_AS(backend.LegacyRead(0, 1, need_release), vsag::VsagException);
    REQUIRE_THROWS_AS(backend.WriteAt(0, &byte, 1), vsag::VsagException);
    REQUIRE_THROWS_AS(backend.ResizePhysical(4), vsag::VsagException);
    REQUIRE_THROWS_AS(backend.ShrinkPhysical(2), vsag::VsagException);
    REQUIRE_THROWS_AS(backend.Prefetch(0, 1), vsag::VsagException);

    // Invalid Initialize arguments.
    REQUIRE_THROWS_AS(backend.Initialize(nullptr, false, 0, 0), vsag::VsagException);
    auto empty_param = std::make_shared<vsag::UserDefinedIOParameter>();
    REQUIRE_THROWS_AS(backend.Initialize(empty_param, false, 0, 0), vsag::VsagException);

    auto store = std::make_shared<ByteStore>();
    auto storage = make_storage(store);
    auto half_param = std::make_shared<vsag::UserDefinedIOParameter>();
    half_param = half_param->WithStorage(vsag::UserDefinedIOPair{storage.reader, nullptr});
    REQUIRE_THROWS_AS(backend.Initialize(half_param, false, 0, 0), vsag::VsagException);

    // Valid Initialize.
    const std::vector<uint8_t> payload{10, 20, 30, 40};
    storage.writer->Write(0, payload.size(), payload.data());
    auto valid_param = std::make_shared<vsag::UserDefinedIOParameter>();
    valid_param = valid_param->WithStorage(storage);
    REQUIRE(backend.Initialize(valid_param, false, 0, 0) == payload.size());

    // ReadAt null destination rejected.
    REQUIRE_FALSE(backend.ReadAt(0, 1, nullptr));

    // ReadMany edge arguments.
    REQUIRE(backend.ReadMany(nullptr, 0));
    REQUIRE_FALSE(backend.ReadMany(nullptr, 1));
    const std::vector<vsag::ReadRequest> bad_reqs{{nullptr, 0, 1}};
    REQUIRE_FALSE(backend.ReadMany(bad_reqs.data(), bad_reqs.size()));
    std::vector<uint8_t> out(2, 0);
    const std::vector<vsag::ReadRequest> mixed_reqs{
        {nullptr, 0, 0}, {out.data(), 1, 1}, {out.data() + 1, 3, 1}};
    REQUIRE(backend.ReadMany(mixed_reqs.data(), mixed_reqs.size()));
    REQUIRE(out[0] == 20);
    REQUIRE(out[1] == 40);

    // ReadManyContiguous edge arguments.
    REQUIRE(backend.ReadManyContiguous(nullptr, nullptr, nullptr, 0));
    REQUIRE_FALSE(backend.ReadManyContiguous(&byte, nullptr, &offset, 1));
    REQUIRE_FALSE(backend.ReadManyContiguous(&byte, &size, nullptr, 1));
    REQUIRE_FALSE(backend.ReadManyContiguous(nullptr, &size, &offset, 1));
    const uint64_t mixed_sizes[2] = {0, 1};
    const uint64_t mixed_offsets[2] = {0, 2};
    REQUIRE_FALSE(backend.ReadManyContiguous(nullptr, mixed_sizes, mixed_offsets, 2));

    // Acquire / LegacyRead / Release edge cases.
    REQUIRE_FALSE(backend.Acquire(0, 0));
    auto lease = backend.Acquire(1, 2);
    REQUIRE(lease);
    REQUIRE(lease.Size() == 2);
    REQUIRE(lease.Data()[0] == 20);
    REQUIRE(lease.Data()[1] == 30);

    need_release = true;
    REQUIRE(backend.LegacyRead(0, 0, need_release) == nullptr);
    REQUIRE_FALSE(need_release);

    const uint8_t* legacy = backend.LegacyRead(0, 4, need_release);
    REQUIRE(legacy != nullptr);
    REQUIRE(need_release);
    REQUIRE(std::memcmp(legacy, payload.data(), payload.size()) == 0);
    backend.Release(legacy);

    // Allocation failure throws NO_ENOUGH_MEMORY.
    allocator.fail_next = true;
    REQUIRE_THROWS_AS(backend.Acquire(0, 4), vsag::VsagException);
    allocator.fail_next = true;
    REQUIRE_THROWS_AS(backend.LegacyRead(0, 4, need_release), vsag::VsagException);

    // ShrinkPhysical no-op when size >= Size(), shrinks when size < Size().
    const auto resizes_before = store->resizes;
    backend.ShrinkPhysical(payload.size());
    backend.ShrinkPhysical(payload.size() + 10);
    REQUIRE(store->resizes == resizes_before);
    backend.ShrinkPhysical(2);
    REQUIRE(store->resizes == resizes_before + 1);
    REQUIRE(store->bytes.size() == 2);

    // Prefetch when reader does not implement ReaderPrefetcher is a no-op.
    REQUIRE_NOTHROW(backend.Prefetch(0, 2));

    // Prefetch exceptions are suppressed; Acquire/LegacyRead propagate ReadAt throw safely.
    auto throw_reader = std::make_shared<ThrowingPrefetchStore>();
    auto noop_writer = std::make_shared<NoopWriter>();
    auto throw_param = std::make_shared<vsag::UserDefinedIOParameter>();
    throw_param = throw_param->WithStorage(vsag::UserDefinedIOPair{throw_reader, noop_writer});
    vsag::UserDefinedBackend throw_backend(&allocator);
    REQUIRE(throw_backend.Initialize(throw_param, false, 0, 0) == 32);
    REQUIRE_NOTHROW(throw_backend.Prefetch(0, 8));
    REQUIRE_THROWS_AS(throw_backend.Acquire(0, 4), std::runtime_error);
    REQUIRE_THROWS_AS(throw_backend.LegacyRead(0, 4, need_release), std::runtime_error);
}
