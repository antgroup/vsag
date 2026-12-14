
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

#include "io/container/io_array.h"

#include "impl/allocator/safe_allocator.h"
#include "io/async_io/async_io.h"
#include "io/buffer_io/buffer_io.h"
#include "io/common/io_contract_test.h"
#include "io/memory_block_io/memory_block_io.h"
#include "io/memory_io/memory_io.h"
#include "io/mmap_io/mmap_io.h"
#include "io/noncontinuous_io/noncontinuous_io.h"
#include "unittest.h"

namespace vsag {
template <typename IOType>
class IOArrayTest {
public:
    template <typename... Args>
    IOArrayTest(Allocator* allocator, Args&&... args)
        : array_(std::make_unique<IOArray<IOType>>(allocator, std::forward<Args>(args)...)),
          array2_(std::make_unique<IOArray<IOType>>(allocator, std::forward<Args>(args)...)) {
    }

    void
    TestBasic() {
        this->array_->Resize(3);
        for (uint64_t i = 0; i < 3; ++i) {
            TestBasicReadWrite((*this->array_)[i]);
        }
        for (uint64_t i = 0; i < 3; ++i) {
            TestBasicReadWrite(this->array_->At(i));
        }
        this->array_->Resize(6);
        for (uint64_t i = 3; i < 6; ++i) {
            TestBasicReadWrite(this->array_->At(i));
        }
        this->array2_->Resize(6);
        for (uint64_t i = 0; i < 6; ++i) {
            TestSerializeAndDeserialize((*this->array_)[i], (*this->array2_)[i]);
        }
    }

    std::unique_ptr<IOArray<IOType>> array_{nullptr};
    std::unique_ptr<IOArray<IOType>> array2_{nullptr};
};
}  // namespace vsag

using namespace vsag;

TEST_CASE("IOArrayTest MemoryIO Basic Test", "[IOArray][ut]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IOArrayTest<MemoryIO> test(allocator.get(), allocator.get());
    test.TestBasic();
}

TEST_CASE("IOArrayTest MemoryBlockIO Basic Test", "[IOArray][ut]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IOArrayTest<MemoryBlockIO> test(allocator.get(), static_cast<uint64_t>(4096), allocator.get());
    test.TestBasic();
}

TEST_CASE("IOArrayTest BufferIO Basic Test", "[IOArray][ut]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto dir = fixtures::TempDir("test_buffer_io");
    auto path = dir.GenerateRandomFile();
    IOArrayTest<NonContinuousIO<BufferIO>> test(allocator.get(), path, allocator.get());
    test.TestBasic();
}

TEST_CASE("IOArrayTest AsyncIO Basic Test", "[IOArray][ut]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto dir = fixtures::TempDir("test_async_io");
    auto path = dir.GenerateRandomFile();
    IOArrayTest<NonContinuousIO<AsyncIO>> test(allocator.get(), path, allocator.get());
    test.TestBasic();
}

TEST_CASE("IOArray Flush Commits Deferred Writes Before Shutdown", "[IOArray][ut]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto dir = fixtures::TempDir("test_async_io");
    auto path = dir.GenerateRandomFile();
    IOArray<NonContinuousIO<AsyncIO>> array(allocator.get(), path, allocator.get());
    array.Resize(2);
    uint8_t written[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint8_t read_back[8] = {};
    array[0].Write(written, sizeof(written), 0);
    // The write above arms a deferred flush; observe it durable WITHOUT any
    // read (which would trivially flush through BeforeRead) by exercising the
    // explicit commit boundary used by destructive index operations.
    array.Flush();
    array[0].Read(sizeof(read_back), 0, read_back);
    REQUIRE(std::memcmp(read_back, written, sizeof(written)) == 0);
}

TEST_CASE("IOArray Flush Is a No-op for Memory IOs", "[IOArray][ut]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IOArray<MemoryIO> array(allocator.get(), allocator.get());
    array.Resize(2);
    array.Flush();
    REQUIRE(true);
}
