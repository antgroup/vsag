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

#include "io/backend/mmap_region.h"

#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "unittest.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

class TempDirGuard {
public:
    TempDirGuard() {
        static std::atomic<uint64_t> counter{0};
        const auto id = counter.fetch_add(1, std::memory_order_relaxed);
        dir_ = std::filesystem::temp_directory_path() /
               ("vsag_mmap_region_test_" + std::to_string(getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(dir_);
    }

    ~TempDirGuard() {
        std::error_code ignored;
        std::filesystem::permissions(
            dir_, std::filesystem::perms::owner_all, std::filesystem::perm_options::add, ignored);
        std::filesystem::remove_all(dir_, ignored);
    }

    [[nodiscard]] const std::filesystem::path&
    Path() const {
        return dir_;
    }

private:
    std::filesystem::path dir_;
};

}  // namespace

TEST_CASE("MMapRegion construction failure paths", "[ut][MMapRegion]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    TempDirGuard temp_dir;

    SECTION("Passing a directory path throws INTERNAL_ERROR") {
        REQUIRE_THROWS_AS(MMapRegion(temp_dir.Path().string(), allocator.get()), VsagException);
    }

    SECTION("Missing parent directory causes open failure") {
        const auto missing_parent = temp_dir.Path() / "nonexistent_parent" / "region.bin";
        REQUIRE_THROWS_AS(MMapRegion(missing_parent.string(), allocator.get()), VsagException);
        REQUIRE_FALSE(std::filesystem::exists(missing_parent));
    }

    SECTION("Regular file used as parent directory causes filesystem inspect error") {
        const auto regular_file = temp_dir.Path() / "not_a_dir";
        {
            std::ofstream ofs(regular_file, std::ios::binary);
            ofs << "x";
        }
        const auto invalid_child = regular_file / "child.bin";
        REQUIRE_THROWS_AS(MMapRegion(invalid_child.string(), allocator.get()), VsagException);
    }

    SECTION("Read-only existing file causes open failure when non-root") {
        if (geteuid() != 0) {
            const auto ro_file = temp_dir.Path() / "readonly.bin";
            {
                std::ofstream ofs(ro_file, std::ios::binary);
                ofs << "data";
            }
            REQUIRE(::chmod(ro_file.c_str(), 0444) == 0);
            REQUIRE_THROWS_AS(MMapRegion(ro_file.string(), allocator.get()), VsagException);
            REQUIRE(::chmod(ro_file.c_str(), 0644) == 0);
            REQUIRE(std::filesystem::exists(ro_file));
        }
    }
}

TEST_CASE("MMapRegion capacity, remap, shrink, and prefetch operations", "[ut][MMapRegion]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    TempDirGuard temp_dir;
    const auto filepath = temp_dir.Path() / "region_ops.bin";

    {
        MMapRegion region(filepath.string(), allocator.get());
        REQUIRE(region.Data() != nullptr);
        const MMapRegion& const_region = region;
        REQUIRE(const_region.Data() == region.Data());
        REQUIRE(region.InitialLogicalSize() == 0);
        REQUIRE(region.Capacity() == MMapRegion::MINIMUM_MAPPING_SIZE);
        REQUIRE(region.AllocatorPtr() == allocator.get());
        REQUIRE(region.MemoryUsage(512) == 512);

        // Write sentinel bytes to verify preservation across remaps.
        const std::vector<uint8_t> pattern{0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC};
        std::memcpy(region.Data(), pattern.data(), pattern.size());

        // EnsureCapacity within existing capacity is a no-op.
        region.EnsureCapacity(1024);
        REQUIRE(region.Capacity() == MMapRegion::MINIMUM_MAPPING_SIZE);

        // EnsureCapacity beyond current capacity grows the mapping.
        const uint64_t grown_size = MMapRegion::MINIMUM_MAPPING_SIZE * 4;
        region.EnsureCapacity(grown_size);
        REQUIRE(region.Capacity() == grown_size);
        REQUIRE(std::memcmp(region.Data(), pattern.data(), pattern.size()) == 0);

        // ResizePhysical to same size hits Remap no-op branch.
        region.ResizePhysical(grown_size);
        REQUIRE(region.Capacity() == grown_size);

        // ResizePhysicalForOverwrite grows via fallocate + Remap.
        const uint64_t overwrite_size = MMapRegion::MINIMUM_MAPPING_SIZE * 8;
        region.ResizePhysicalForOverwrite(overwrite_size, grown_size);
        REQUIRE(region.Capacity() == overwrite_size);
        REQUIRE(std::memcmp(region.Data(), pattern.data(), pattern.size()) == 0);

        // ResizePhysicalForOverwrite shrinking skips fallocate and remaps down.
        const uint64_t reduced_size = MMapRegion::MINIMUM_MAPPING_SIZE * 2;
        region.ResizePhysicalForOverwrite(reduced_size, overwrite_size);
        REQUIRE(region.Capacity() == reduced_size);

        // ShrinkPhysical clamps below MINIMUM_MAPPING_SIZE.
        region.ShrinkPhysical(128);
        REQUIRE(region.Capacity() == MMapRegion::MINIMUM_MAPPING_SIZE);
        REQUIRE(std::memcmp(region.Data(), pattern.data(), pattern.size()) == 0);

        // ShrinkPhysical to already-minimal size is a no-op.
        region.ShrinkPhysical(MMapRegion::MINIMUM_MAPPING_SIZE);
        REQUIRE(region.Capacity() == MMapRegion::MINIMUM_MAPPING_SIZE);

        // Prefetch edge cases: zero size, offset >= capacity, unaligned range, clamped end.
        region.Prefetch(0, 0);
        region.Prefetch(region.Capacity(), 64);
        region.Prefetch(region.Capacity() + 100, 64);
        region.Prefetch(17, 100);
        region.Prefetch(region.Capacity() - 10, 10000);
    }

    // Non-preexisting file is removed on destruction.
    REQUIRE_FALSE(std::filesystem::exists(filepath));
}

TEST_CASE("MMapRegion preserves pre-existing file larger than minimum mapping",
          "[ut][MMapRegion]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    TempDirGuard temp_dir;
    const auto filepath = temp_dir.Path() / "existing.bin";

    const uint64_t file_size = MMapRegion::MINIMUM_MAPPING_SIZE * 2 + 123;
    std::vector<uint8_t> initial(file_size, 0x5A);
    initial[0] = 0xDE;
    initial[file_size - 1] = 0xAD;
    {
        std::ofstream ofs(filepath, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(initial.data()),
                  static_cast<std::streamsize>(initial.size()));
    }

    {
        MMapRegion region(filepath.string(), allocator.get());
        REQUIRE(region.InitialLogicalSize() == file_size);
        REQUIRE(region.Capacity() == file_size);
        REQUIRE(region.Data()[0] == 0xDE);
        REQUIRE(region.Data()[file_size - 1] == 0xAD);
        region.Prefetch(13, file_size);
    }

    // Pre-existing file must remain on disk after destruction.
    REQUIRE(std::filesystem::exists(filepath));
}

}  // namespace vsag
