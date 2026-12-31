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

#include "label_table.h"

#include <algorithm>
#include <atomic>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <sstream>
#include <thread>
#include <vector>

#include "allocator/memory_record_allocator.h"
#include "datacell/dense_duplicate_tracker.h"
#include "impl/allocator/default_allocator.h"
#include "unittest.h"

using namespace vsag;

TEST_CASE("LabelTable deletion snapshot uses the requested allocator", "[ut][LabelTable]") {
    DefaultAllocator table_allocator;
    DefaultAllocator snapshot_allocator;
    LabelTable table(&table_allocator);
    const auto& const_table = table;
    auto empty = const_table.GetAllDeletedIds(&snapshot_allocator);
    REQUIRE(empty.empty());
    REQUIRE(empty.get_allocator() == AllocatorWrapper<InnerIdType>(&snapshot_allocator));

    table.Insert(0, 100);
    table.Insert(1, 101);
    table.Insert(2, 102);
    REQUIRE(table.MarkRemove(std::vector<LabelType>{100, 102}) == 2);
    auto snapshot = const_table.GetAllDeletedIds(&snapshot_allocator);
    REQUIRE(snapshot.get_allocator() == AllocatorWrapper<InnerIdType>(&snapshot_allocator));
    std::sort(snapshot.begin(), snapshot.end());
    auto legacy_snapshot = table.GetAllDeletedIds();
    std::sort(legacy_snapshot.begin(), legacy_snapshot.end());
    REQUIRE(legacy_snapshot == std::vector<InnerIdType>{0, 2});
    REQUIRE(std::equal(
        snapshot.begin(), snapshot.end(), legacy_snapshot.begin(), legacy_snapshot.end()));

    // The snapshot owns its data and does not keep the deletion read lock alive.
    REQUIRE(table.MarkRemove(101) == 1);
    table.EraseFromDeletedIds(0);
    REQUIRE(snapshot.size() == 2);
    REQUIRE(snapshot[0] == 0);
    REQUIRE(snapshot[1] == 2);
    auto updated = const_table.GetAllDeletedIds(&snapshot_allocator);
    std::sort(updated.begin(), updated.end());
    REQUIRE(updated.size() == 2);
    REQUIRE(updated[0] == 1);
    REQUIRE(updated[1] == 2);
}

TEST_CASE("LabelTable deletion read view pins mutations once per query", "[ut][LabelTable]") {
    DefaultAllocator allocator;
    LabelTable table(&allocator);
    table.Insert(0, 100);
    table.Insert(1, 101);
    REQUIRE(table.GetDeletedIdsReadView() == nullptr);
    table.MarkRemove(100);
    auto view = table.GetDeletedIdsReadView();
    REQUIRE(view != nullptr);
    REQUIRE_FALSE(view->CheckValid(int64_t{0}));
    REQUIRE(view->CheckValid(1));
    std::atomic<bool> started{false};
    auto remove = std::async(std::launch::async, [&]() {
        started.store(true);
        return table.MarkRemove(101);
    });
    while (not started.load()) {
        std::this_thread::yield();
    }
    const auto status = remove.wait_for(std::chrono::milliseconds(20));
    view.reset();
    REQUIRE(remove.get() == 1);
    REQUIRE(status == std::future_status::timeout);
    REQUIRE_FALSE(table.GetDeletedIdsReadView()->CheckValid(1));
}

namespace {

auto
sorted_duplicates(std::vector<InnerIdType> ids) -> std::vector<InnerIdType> {
    std::sort(ids.begin(), ids.end());
    return ids;
}

}  // namespace

TEST_CASE("LabelTable dense reservation and legacy trimming", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();
    const bool reverse_map = GENERATE(false, true);
    const bool real_zero = GENERATE(false, true);
    LabelTable labels(allocator.get(), reverse_map);
    labels.Reserve(10);
    CHECK_FALSE(labels.CheckLabel(0));
    labels.Insert(0, real_zero ? 0 : 118);
    CHECK(labels.GetTotalCount() == 1);
    CHECK(labels.CheckLabel(0) == real_zero);
    CHECK(labels.TryGetIdByLabel(0).first == real_zero);
    CHECK_THROWS_AS(labels.GetLabelById(1), VsagException);

    std::stringstream stream;
    IOStreamWriter writer(stream);
    labels.Serialize(writer);
    IOStreamReader reader(stream);
    LabelTable restored(allocator.get(), reverse_map);
    restored.Deserialize(reader);
    CHECK(restored.GetTotalCount() == 1);
    CHECK(restored.CheckLabel(0) == real_zero);
    CHECK(restored.GetIdByLabel(real_zero ? 0 : 118) == 0);

    // The legacy payload carries the vector length, including reserved slots.
    labels.Resize(10);
    std::stringstream legacy;
    IOStreamWriter legacy_writer(legacy);
    labels.Serialize(legacy_writer);
    IOStreamReader legacy_reader(legacy);
    LabelTable legacy_restored(allocator.get(), reverse_map);
    legacy_restored.Deserialize(legacy_reader);
    legacy_restored.TrimUnusedSlots(1);
    CHECK(legacy_restored.GetTotalCount() == 1);
    CHECK(legacy_restored.CheckLabel(0) == real_zero);
    CHECK(legacy_restored.GetIdByLabel(real_zero ? 0 : 118) == 0);
    CHECK_THROWS_AS(legacy_restored.TrimUnusedSlots(2), VsagException);
    legacy_restored.Reserve(20);
    legacy_restored.Insert(1, -1);
    CHECK(legacy_restored.HasActivePaddingLabel());
    CHECK(legacy_restored.MarkRemove(-1) == 1);
    legacy_restored.TrimUnusedSlots(2);
    CHECK_FALSE(legacy_restored.HasActivePaddingLabel());
    CHECK_FALSE(legacy_restored.CheckLabel(-1));
    CHECK(legacy_restored.GetTotalCount() == 2);
}

TEST_CASE("LabelTable Basic Operations", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();
    LabelTable label_table(allocator.get());

    SECTION("Insert and GetLabelById") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);
        label_table.Insert(2, 300);

        REQUIRE(label_table.GetLabelById(0) == 100);
        REQUIRE(label_table.GetLabelById(1) == 200);
        REQUIRE(label_table.GetLabelById(2) == 300);
    }

    SECTION("GetIdByLabel with reverse map") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);
        label_table.Insert(2, 300);

        REQUIRE(label_table.GetIdByLabel(100) == 0);
        REQUIRE(label_table.GetIdByLabel(200) == 1);
        REQUIRE(label_table.GetIdByLabel(300) == 2);
    }

    SECTION("CheckLabel") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);

        REQUIRE(label_table.CheckLabel(100) == true);
        REQUIRE(label_table.CheckLabel(200) == true);
        REQUIRE(label_table.CheckLabel(300) == false);
    }

    SECTION("MarkRemove and IsRemoved") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);
        label_table.Insert(2, 300);

        REQUIRE(label_table.CheckLabel(100) == true);
        label_table.MarkRemove(100);
        REQUIRE(label_table.IsRemoved(0) == true);
        REQUIRE(label_table.CheckLabel(100) == false);
    }

    SECTION("GetIdByLabel with removed label") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);
        label_table.MarkRemove(100);

        REQUIRE_THROWS_AS(label_table.GetIdByLabel(100), VsagException);
        REQUIRE(label_table.GetIdByLabel(100, true) == 0);  // return even removed
    }

    SECTION("TryGetIdByLabel") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);

        // Test successful lookup
        auto [success1, id1] = label_table.TryGetIdByLabel(100);
        REQUIRE(success1 == true);
        REQUIRE(id1 == 0);

        auto [success2, id2] = label_table.TryGetIdByLabel(200);
        REQUIRE(success2 == true);
        REQUIRE(id2 == 1);

        // Test non-existent label
        auto [success3, id3] = label_table.TryGetIdByLabel(999);
        REQUIRE(success3 == false);

        // Test removed label
        label_table.MarkRemove(100);
        auto [success4, id4] = label_table.TryGetIdByLabel(100);
        REQUIRE(success4 == false);

        // Test removed label with return_even_removed=true
        auto [success5, id5] = label_table.TryGetIdByLabel(100, true);
        REQUIRE(success5 == true);
        REQUIRE(id5 == 0);
    }

    SECTION("SetImmutable disables reverse map") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);

        REQUIRE(label_table.use_reverse_map_ == true);
        label_table.SetImmutable();
        REQUIRE(label_table.use_reverse_map_ == false);

        // Should still work but using linear search
        REQUIRE(label_table.GetIdByLabel(100) == 0);
        REQUIRE(label_table.GetIdByLabel(200) == 1);
    }
}

TEST_CASE("LabelTable Without Reverse Map", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();
    LabelTable label_table(allocator.get(), false);  // disable reverse map

    SECTION("Insert and GetIdByLabel without reverse map") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);
        label_table.Insert(2, 300);

        REQUIRE(label_table.GetIdByLabel(100) == 0);
        REQUIRE(label_table.GetIdByLabel(200) == 1);
        REQUIRE(label_table.GetIdByLabel(300) == 2);
    }

    SECTION("TryGetIdByLabel without reverse map") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);

        // Test successful lookup
        auto [success1, id1] = label_table.TryGetIdByLabel(100);
        REQUIRE(success1 == true);
        REQUIRE(id1 == 0);

        // Test non-existent label
        auto [success2, id2] = label_table.TryGetIdByLabel(999);
        REQUIRE(success2 == false);
    }
}

TEST_CASE("LabelTable Supports Configurable Remap Implementation", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();

    SECTION("robin remap works") {
        LabelTable label_table(allocator.get(), true, false, LabelRemapType::ROBIN);
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);

        REQUIRE(label_table.GetRemapSize() == 2);
        REQUIRE(label_table.GetIdByLabel(100) == 0);
        REQUIRE(label_table.GetIdByLabel(200) == 1);
    }

    SECTION("pg remap remains default") {
        LabelTable label_table(allocator.get(), true, false, LabelRemapType::PG);
        label_table.Insert(0, 100);

        REQUIRE(label_table.GetRemapSize() == 1);
        REQUIRE(label_table.GetIdByLabel(100) == 0);
    }
}

TEST_CASE("Compact label remaps keep only the entries needed by each layout", "[ut][LabelTable]") {
    const auto type = GENERATE(LabelRemapType::PG, LabelRemapType::ROBIN);
    fixtures::MemoryRecordAllocator allocator;
    LabelRemap remap(&allocator, type);
    constexpr InnerIdType count = 128;
    remap.Reserve(count);
    CHECK(remap.GetMemoryUsage() > count * sizeof(InnerIdType));
    CHECK(remap.GetMemoryUsage() == allocator.GetCurrentMemory());
    remap.ResetCompact(count);
    remap.Reserve(count);
    InnerIdType id = 0;
    for (InnerIdType i = 0; i < count; ++i) {
        CHECK_FALSE(remap.Find(i, id));
        remap.Emplace(i, i);
    }
    CHECK(remap.Size() == count);
    CHECK(remap.GetMemoryUsage() == 0);
    remap.Emplace(3, 9);
    REQUIRE(remap.Find(3, id));
    CHECK(id == 3);
    REQUIRE(remap.Erase(3));
    CHECK_FALSE(remap.Erase(3));
    CHECK_FALSE(remap.Find(3, id));
    CHECK(remap.GetMemoryUsage() == count * sizeof(InnerIdType));
    remap.InsertOrAssign(3, 7);
    REQUIRE(remap.Find(3, id));
    CHECK(id == 7);
    remap.InsertOrAssign(3, 3);
    CHECK(remap.GetMemoryUsage() == 0);

    remap.ResetCompact(count);
    for (InnerIdType i = count; i > 0; --i) {
        remap.Emplace(i - 1, i - 1);
    }
    CHECK(remap.GetMemoryUsage() == 0);
    uint64_t visited = 0;
    remap.ForEach([&](LabelType label, InnerIdType value) {
        CHECK(label == value);
        ++visited;
    });
    CHECK(visited == count);

    remap.ResetCompact(count);
    for (InnerIdType i = 0; i < count; ++i) {
        remap.Emplace(i, count - 1 - i);
    }
    CHECK(remap.GetMemoryUsage() == count * sizeof(InnerIdType));
    for (InnerIdType i = 0; i < count; ++i) {
        REQUIRE(remap.Find(i, id));
        CHECK(id == count - 1 - i);
    }
    remap.Emplace(-1, 77);
    remap.Emplace(std::numeric_limits<LabelType>::max(), 23);
    remap.Emplace(std::numeric_limits<LabelType>::min(), 24);
    remap.Emplace(count, 25);
    CHECK(remap.Size() == count + 4);
    const auto allocated = remap.GetMemoryUsage();
    CHECK(allocated > count * sizeof(InnerIdType));
    CHECK(allocated == allocator.GetCurrentMemory());
    std::map<LabelType, InnerIdType> snapshot;
    remap.ForEach([&](LabelType label, InnerIdType value) {
        REQUIRE(snapshot.emplace(label, value).second);
    });
    CHECK(snapshot.size() == remap.Size());
    CHECK(snapshot.at(-1) == 77);
    CHECK(snapshot.at(std::numeric_limits<LabelType>::max()) == 23);
    CHECK(snapshot.at(std::numeric_limits<LabelType>::min()) == 24);
    CHECK(snapshot.at(count) == 25);
    remap.Clear();
    CHECK(remap.Size() == 0);
    CHECK(remap.GetMemoryUsage() == allocated);
    CHECK(remap.GetMemoryUsage() == allocator.GetCurrentMemory());
    CHECK_FALSE(remap.Find(0, id));
    CHECK_FALSE(remap.Find(-1, id));
    remap.Reset();
    CHECK(remap.GetMemoryUsage() == 0);
    CHECK(allocator.GetCurrentMemory() == 0);
}

TEST_CASE("LabelTable compact reverse lookup survives relabel, deletion and remap reload",
          "[ut][LabelTable]") {
    DefaultAllocator allocator;
    LabelTable table(&allocator);
    table.ResetCompactRemap(4);
    table.Insert(0, 2);
    table.Insert(1, 0);
    table.Insert(2, 3);
    table.Insert(3, 1);
    CHECK_FALSE(table.IsIdentityMapping());
    CHECK(table.GetIdByLabel(2) == 0);
    table.UpdateLabel(0, -1);
    CHECK(table.HasActivePaddingLabel());
    CHECK_FALSE(table.TryGetIdByLabel(0).first);
    CHECK(table.GetIdByLabel(-1) == 1);
    REQUIRE(table.MarkRemove(3) == 1);
    CHECK_FALSE(table.TryGetIdByLabel(3).first);
    CHECK(table.GetIdByLabel(3, true) == 2);

    LabelTable restored(&allocator);
    restored.label_table_ = table.label_table_;
    restored.ResetCompactRemap(table.GetRemapSize());
    table.ForEachRemap([&](LabelType label, InnerIdType id) { restored.InsertRemap(label, id); });
    restored.RestoreDeletedIds(table.GetAllDeletedIds(&allocator), 4);
    CHECK(restored.GetRemapSize() == 4);
    CHECK(restored.GetIdByLabel(-1) == 1);
    CHECK(restored.GetLabelById(1) == -1);
    CHECK(restored.HasActivePaddingLabel());
    CHECK_FALSE(restored.TryGetIdByLabel(3).first);
    CHECK(restored.GetIdByLabel(3, true) == 2);
    restored.Insert(4, 3);
    CHECK(restored.GetIdByLabel(3) == 4);
    restored.UpdateLabel(-1, 0);
    CHECK_FALSE(restored.HasActivePaddingLabel());
    CHECK(restored.GetIdByLabel(0) == 1);
    restored.Insert(5, 9000000000LL);
    CHECK(restored.GetIdByLabel(9000000000LL) == 5);
}

TEST_CASE("Compact label remap allocation failures preserve the identity prefix",
          "[ut][LabelTable]") {
    struct FailingAllocator final : DefaultAllocator {
        int remaining{-1};
        void*
        Allocate(uint64_t bytes) override {
            if (remaining == 0) {
                throw std::bad_alloc();
            }
            if (remaining > 0) {
                --remaining;
            }
            return DefaultAllocator::Allocate(bytes);
        }
    } allocator;
    LabelRemap remap(&allocator);
    remap.ResetCompact(3);
    remap.Emplace(0, 0);
    remap.Emplace(1, 1);
    allocator.remaining = 0;
    REQUIRE_THROWS_AS(remap.InsertOrAssign(0, 2), std::bad_alloc);
    REQUIRE_THROWS_AS(remap.Erase(0), std::bad_alloc);
    REQUIRE_THROWS_AS(remap.Emplace(-1, 2), std::bad_alloc);
    allocator.remaining = -1;
    CHECK(remap.Size() == 2);
    InnerIdType id = 0;
    REQUIRE(remap.Find(1, id));
    CHECK(id == 1);
    REQUIRE(remap.Find(0, id));
    CHECK(id == 0);
    remap.Emplace(2, 2);
    CHECK(remap.GetMemoryUsage() == 0);

    LabelTable labels(&allocator);
    labels.ResetCompactRemap(2);
    labels.Insert(0, 0);
    labels.Insert(1, 1);
    for (int allowed : {0, 1}) {
        // Fail either the dense materialization or the first out-of-domain hash insertion.
        allocator.remaining = allowed;
        REQUIRE_THROWS_AS(labels.UpdateLabel(0, 9), std::bad_alloc);
        allocator.remaining = -1;
        REQUIRE(labels.GetLabelById(0) == 0);
        REQUIRE(labels.GetIdByLabel(0) == 0);
        REQUIRE_FALSE(labels.TryGetIdByLabel(9).first);
    }
    labels.UpdateLabel(0, 9);
    CHECK(labels.GetIdByLabel(9) == 0);
}

TEST_CASE("LabelTable Memory Management", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();
    LabelTable label_table(allocator.get());

    SECTION("GetTotalCount") {
        REQUIRE(label_table.GetTotalCount() == 0);

        label_table.Insert(0, 100);
        REQUIRE(label_table.GetTotalCount() == 1);

        label_table.Insert(1, 200);
        REQUIRE(label_table.GetTotalCount() == 2);
    }

    SECTION("Resize") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);

        label_table.Resize(10);
        REQUIRE(label_table.GetTotalCount() == 2);

        // Should be able to insert at new positions
        label_table.Insert(9, 900);
        REQUIRE(label_table.GetLabelById(9) == 900);
    }

    SECTION("GetMemoryUsage") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);

        auto usage = label_table.GetMemoryUsage();
        REQUIRE(usage > 0);
    }

    SECTION("GetMemoryUsage includes retained capacity") {
        label_table.Resize(128);
        auto usage_before_shrink = label_table.GetMemoryUsage();

        label_table.ShrinkToFit(127);

        REQUIRE(label_table.GetMemoryUsage() == usage_before_shrink);
    }
}

TEST_CASE("LabelTable Filter Operations", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();
    LabelTable label_table(allocator.get());

    SECTION("GetDeletedIdsFilter with no deletions") {
        auto filter = label_table.GetDeletedIdsFilter();
        REQUIRE(filter == nullptr);
    }

    SECTION("GetDeletedIdsFilter with deletions") {
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);
        label_table.MarkRemove(100);

        auto filter = label_table.GetDeletedIdsFilter();
        REQUIRE(filter != nullptr);
    }
}

TEST_CASE("LabelTable Edge Cases", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();
    LabelTable label_table(allocator.get());

    SECTION("GetLabelById with invalid id") {
        label_table.Insert(0, 100);

        REQUIRE_THROWS_AS(label_table.GetLabelById(1), VsagException);
        REQUIRE_THROWS_AS(label_table.GetLabelById(1000), VsagException);
    }

    SECTION("GetIdByLabel with non-existent label") {
        REQUIRE_THROWS_AS(label_table.GetIdByLabel(999), VsagException);
    }

    SECTION("Insert at large id") {
        label_table.Insert(1000, 5000);
        REQUIRE(label_table.GetLabelById(1000) == 5000);
        REQUIRE(label_table.GetIdByLabel(5000) == 1000);
    }
}

TEST_CASE("LabelTable Serialize and Deserialize preserves total count", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();

    SECTION("Serialize and Deserialize preserves total count") {
        auto label_table = std::make_shared<LabelTable>(allocator.get(), true, true);
        label_table->Resize(3);
        label_table->Insert(0, 100);
        label_table->Insert(1, 200);
        label_table->Insert(2, 300);

        auto count_before = label_table->GetTotalCount();

        std::stringstream ss;
        vsag::IOStreamWriter writer(ss);
        label_table->Serialize(writer);

        auto new_label_table = std::make_shared<LabelTable>(allocator.get(), true, true);
        vsag::IOStreamReader reader(ss);
        new_label_table->Deserialize(reader);

        REQUIRE(new_label_table->GetTotalCount() == count_before);
    }
}

TEST_CASE("LabelTable deserializes legacy duplicate payload", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();
    auto label_table = std::make_shared<LabelTable>(allocator.get(), true, true);
    auto tracker = std::make_shared<DenseDuplicateTracker>(allocator.get());
    label_table->SetDuplicateTracker(tracker);
    label_table->is_legacy_duplicate_format_ = true;

    std::stringstream ss;
    IOStreamWriter writer(ss);

    std::vector<LabelType> labels{100, 200, 300, 400, 500, 600};
    StreamWriter::WriteVector(writer, labels);

    size_t duplicate_count = 2;
    StreamWriter::WriteObj(writer, duplicate_count);

    InnerIdType head0 = 0;
    std::vector<InnerIdType> group0{1, 2};
    StreamWriter::WriteObj(writer, head0);
    StreamWriter::WriteVector(writer, group0);

    InnerIdType head1 = 4;
    std::vector<InnerIdType> group1{5};
    StreamWriter::WriteObj(writer, head1);
    StreamWriter::WriteVector(writer, group1);

    IOStreamReader reader(ss);
    label_table->Deserialize(reader);

    REQUIRE(label_table->GetTotalCount() == static_cast<int64_t>(labels.size()));
    REQUIRE(label_table->GetIdByLabel(500) == 4);
    REQUIRE(label_table->is_legacy_duplicate_format_ == false);
    REQUIRE(sorted_duplicates(tracker->GetDuplicateIds(0)) == std::vector<InnerIdType>{1, 2});
    REQUIRE(sorted_duplicates(tracker->GetDuplicateIds(2)) == std::vector<InnerIdType>{0, 1});
    REQUIRE(sorted_duplicates(tracker->GetDuplicateIds(4)) == std::vector<InnerIdType>{5});
    REQUIRE(tracker->GetGroupId(0) == 0);
    REQUIRE(tracker->GetGroupId(2) == 0);
    REQUIRE(tracker->GetGroupId(5) == 4);
}

TEST_CASE("LabelTable Move", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();

    SECTION("Moving a tombstone preserves a readded label") {
        LabelTable table(allocator.get());
        table.Insert(0, 100);
        table.Insert(1, 200);
        table.MarkRemove(100);
        table.Insert(2, 100);
        table.Move(0, 1);
        REQUIRE(table.IsRemoved(1));
        REQUIRE_FALSE(table.IsRemoved(2));
        REQUIRE(table.GetIdByLabel(100) == 2);
        REQUIRE_FALSE(table.TryGetIdByLabel(200).first);
    }

    SECTION("Restore tombstones ignores spare label rows and prefers the live incarnation") {
        LabelTable table(allocator.get());
        table.Resize(64);
        table.Insert(0, 0);
        table.Insert(1, 100);
        table.Insert(2, 100);
        Vector<InnerIdType> removed({2}, allocator.get());
        table.RestoreDeletedIds(removed, 3);
        REQUIRE(table.GetIdByLabel(0) == 0);
        REQUIRE(table.GetIdByLabel(100) == 1);
        REQUIRE(table.IsRemoved(2));
        REQUIRE(table.GetTotalCount() == 3);
        removed.push_back(3);
        REQUIRE_THROWS(table.RestoreDeletedIds(removed, 3));
        REQUIRE(table.GetIdByLabel(100) == 1);
    }

    SECTION("Move with reverse map") {
        LabelTable label_table(allocator.get(), true);
        label_table.Resize(5);
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);
        label_table.Insert(2, 300);
        label_table.InsertSourceId(0, "source-100");

        label_table.Move(0, 3);

        REQUIRE(label_table.GetLabelById(3) == 100);
        REQUIRE(label_table.GetIdByLabel(100) == 3);
        REQUIRE(label_table.GetSourceId(3) == "source-100");
        label_table.ShrinkToFit(3);
        REQUIRE(label_table.GetSourceId(3).empty());
    }

    SECTION("Move without reverse map") {
        LabelTable label_table(allocator.get(), false);
        label_table.Resize(5);
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);

        label_table.Move(0, 2);

        REQUIRE(label_table.GetLabelById(2) == 100);
    }

    SECTION("Move updates reverse map correctly") {
        LabelTable label_table(allocator.get(), true);
        label_table.Resize(10);
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);

        label_table.Move(0, 5);

        REQUIRE(label_table.GetIdByLabel(100) == 5);
        REQUIRE(label_table.GetLabelById(5) == 100);
    }

    SECTION("Move to same id is no-op") {
        LabelTable label_table(allocator.get(), true);
        label_table.Resize(5);
        label_table.Insert(0, 100);

        label_table.Move(0, 0);

        REQUIRE(label_table.GetLabelById(0) == 100);
        REQUIRE(label_table.GetIdByLabel(100) == 0);
    }

    SECTION("Move preserves removed state") {
        LabelTable label_table(allocator.get(), true);
        label_table.Resize(5);
        label_table.Insert(0, 100);
        label_table.Insert(4, 500);
        label_table.MarkRemove(500);

        label_table.Move(4, 0);

        REQUIRE(label_table.GetLabelById(0) == 500);
        REQUIRE(label_table.GetIdByLabel(500, true) == 0);
        REQUIRE(label_table.IsRemoved(0) == true);
        REQUIRE(label_table.IsRemoved(4) == false);
    }

    SECTION("ForceRemove clears deleted state and total count") {
        LabelTable label_table(allocator.get(), true);
        label_table.Resize(2);
        label_table.Insert(0, 100);
        label_table.Insert(1, 200);
        label_table.MarkRemove(100);

        label_table.ForceRemove(100, 0);

        REQUIRE(label_table.TryGetIdByLabel(100, true).first == false);
        REQUIRE(label_table.IsRemoved(0) == false);
        REQUIRE(label_table.GetTotalCount() == 1);
    }
}

TEST_CASE("LabelTable Concurrent MarkRemove", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();

    SECTION("concurrent MarkRemove returns accurate count") {
        constexpr int num_labels = 1000;
        constexpr int num_threads = 8;

        LabelTable label_table(allocator.get());
        for (int i = 0; i < num_labels; ++i) {
            label_table.Insert(i, static_cast<LabelType>(i));
        }

        std::atomic<uint32_t> total_removed{0};
        std::vector<std::thread> threads;
        threads.reserve(num_threads);

        // Barrier: all threads prepare their batches, then start MarkRemove simultaneously
        // to maximise concurrency and reduce the chance of sequential scheduling.
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};

        for (int t = 0; t < num_threads; ++t) {
            threads.emplace_back([&label_table, &total_removed, t, &ready, &go]() {
                std::vector<LabelType> batch;
                for (int i = t; i < static_cast<int>(num_labels);
                     i += static_cast<int>(num_threads)) {
                    batch.push_back(static_cast<LabelType>(i));
                }
                ready.fetch_add(1, std::memory_order_release);
                while (not go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                total_removed.fetch_add(label_table.MarkRemove(batch));
            });
        }

        while (ready.load(std::memory_order_acquire) < num_threads) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);

        for (auto& th : threads) {
            th.join();
        }

        REQUIRE(total_removed.load() == num_labels);

        for (int i = 0; i < num_labels; ++i) {
            REQUIRE(label_table.IsRemoved(i));
        }
    }

    SECTION("concurrent MarkRemove with overlapping labels") {
        constexpr int num_labels = 100;
        constexpr int num_threads = 4;

        LabelTable label_table(allocator.get());
        for (int i = 0; i < num_labels; ++i) {
            label_table.Insert(i, static_cast<LabelType>(i));
        }

        std::atomic<uint32_t> total_removed{0};
        std::vector<std::thread> threads;
        threads.reserve(num_threads);

        std::vector<LabelType> all_labels;
        all_labels.reserve(num_labels);
        for (int i = 0; i < num_labels; ++i) {
            all_labels.push_back(static_cast<LabelType>(i));
        }

        // Barrier: all threads signal ready, then call MarkRemove simultaneously
        // to maximise contention on the same label set.
        std::atomic<int> ready2{0};
        std::atomic<bool> go2{false};

        for (int t = 0; t < num_threads; ++t) {
            threads.emplace_back([&label_table, &total_removed, &all_labels, &ready2, &go2]() {
                ready2.fetch_add(1, std::memory_order_release);
                while (not go2.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                total_removed.fetch_add(label_table.MarkRemove(all_labels));
            });
        }

        while (ready2.load(std::memory_order_acquire) < num_threads) {
            std::this_thread::yield();
        }
        go2.store(true, std::memory_order_release);

        for (auto& th : threads) {
            th.join();
        }

        REQUIRE(total_removed.load() == num_labels);

        for (int i = 0; i < num_labels; ++i) {
            REQUIRE(label_table.IsRemoved(i));
        }
    }
}

TEST_CASE("LabelTable restores live padding labels together with tombstones", "[ut][LabelTable]") {
    DefaultAllocator allocator;
    LabelTable labels(&allocator);
    labels.Resize(64);
    labels.Insert(0, -1);
    labels.Insert(1, 100);
    REQUIRE(labels.HasActivePaddingLabel());
    const Vector<InnerIdType> removed(std::initializer_list<InnerIdType>{0}, &allocator);
    labels.RestoreDeletedIds(removed, 2);
    REQUIRE_FALSE(labels.HasActivePaddingLabel());
    labels.RestoreDeletedIds(Vector<InnerIdType>(&allocator), 2);
    REQUIRE(labels.HasActivePaddingLabel());
    // A live re-add remains active even if an older slot with the same label is marked.
    labels.Insert(2, -1);
    labels.RestoreDeletedIds(removed, 3);
    REQUIRE(labels.HasActivePaddingLabel());
    REQUIRE(labels.GetIdByLabel(-1) == 2);
    labels.RestoreDeletedIds(Vector<InnerIdType>({0, 2}, &allocator), 3);
    REQUIRE_FALSE(labels.HasActivePaddingLabel());
}

TEST_CASE("LabelTable padding restore ignores unused capacity", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();
    LabelTable labels(allocator.get());
    labels.Insert(0, 100);
    labels.Insert(1, 200);
    labels.label_table_.resize(128, -1);
    labels.RebuildActivePaddingLabelIdsFromRemap();
    REQUIRE_FALSE(labels.HasActivePaddingLabel());

    labels.Insert(2, -1);
    labels.RebuildActivePaddingLabelIdsFromRemap();
    REQUIRE(labels.HasActivePaddingLabel());
    labels.MarkRemove(-1);
    labels.RebuildActivePaddingLabelIdsFromRemap();
    REQUIRE_FALSE(labels.HasActivePaddingLabel());
    labels.EraseFromDeletedIds(2);
    REQUIRE(labels.HasActivePaddingLabel());

    labels.MarkRemove(-1);
    labels.label_table_.resize(2);
    labels.EraseFromDeletedIds(2);
    REQUIRE_FALSE(labels.IsRemoved(2));
    REQUIRE_FALSE(labels.HasActivePaddingLabel());
}

TEST_CASE("LabelTable lookups under pinned deletion view", "[ut][LabelTable]") {
    DefaultAllocator allocator;
    const bool use_reverse_map = GENERATE(false, true);
    LabelTable table(&allocator, use_reverse_map);
    table.Insert(0, 100);
    table.Insert(1, 101);
    REQUIRE(table.MarkRemove(101) == 1);
    auto view = table.GetDeletedIdsReadView();
    REQUIRE(view != nullptr);
    // A user callback during MCI traversal holds this non-recursive deletion read view.
    // Test both absent and present lookups, including a tombstone, on the SAME thread.
    REQUIRE_FALSE(table.CheckLabel(999));
    REQUIRE(table.CheckLabel(100));
    REQUIRE_FALSE(table.CheckLabel(101));
    REQUIRE_FALSE(table.TryGetIdByLabel(999).first);
    REQUIRE(table.TryGetIdByLabel(100).second == 0);
    REQUIRE_FALSE(table.TryGetIdByLabel(101).first);
    REQUIRE_FALSE(view->CheckValid(1));
    view.reset();
    REQUIRE(table.CheckLabel(100));
    REQUIRE_FALSE(table.CheckLabel(101));
    REQUIRE_FALSE(table.CheckLabel(999));
    table.Resize(4);
    table.Insert(2, 999);
    REQUIRE(table.CheckLabel(999));
}

TEST_CASE("LabelTable relabel under pinned deletion view", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();
    LabelTable labels(allocator.get());
    labels.Insert(0, 10);
    labels.Insert(1, 20);
    REQUIRE(labels.MarkRemove(20) == 1);
    auto deletion_view = labels.GetDeletedIdsReadView();
    REQUIRE(deletion_view != nullptr);
    REQUIRE_FALSE(deletion_view->CheckValid(1));
    // A user callback during MCI traversal retains this read view. Ordinary relabeling
    // must not acquire the same deletion mutex exclusively on this thread.
    labels.UpdateLabel(10, 30);
    REQUIRE(labels.GetLabelById(0) == 30);
    REQUIRE(labels.TryGetIdByLabel(30).first);
    REQUIRE_FALSE(deletion_view->CheckValid(1));
    // The destination is present in the reverse map but belongs to the removed row.
    // A pinned view must not make this ordinary relabel acquire a deletion writer lock.
    labels.UpdateLabel(30, 20);
    REQUIRE(labels.GetLabelById(0) == 20);
    REQUIRE(labels.TryGetIdByLabel(20).second == 0);
    REQUIRE_FALSE(deletion_view->CheckValid(1));
}

TEST_CASE("LabelTable relabel notifies every materialized occurrence", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();
    LabelTable table(allocator.get());
    table.Insert(0, -1);
    table.Insert(1, 42);
    table.Insert(2, -1);
    std::vector<InnerIdType> changed;
    table.UpdateLabel(-1, 7, [&](InnerIdType id) { changed.push_back(id); });
    REQUIRE(changed == std::vector<InnerIdType>{0, 2});
    CHECK(table.GetLabelById(0) == 7);
    CHECK(table.GetLabelById(2) == 7);
}

TEST_CASE("LabelTable reports identity label mappings", "[ut][LabelTable]") {
    auto allocator = std::make_shared<DefaultAllocator>();

    SECTION("identity inserts and relabeling") {
        LabelTable label_table(allocator.get());
        REQUIRE(label_table.IsIdentityMapping());

        label_table.Insert(0, 0);
        label_table.Insert(1, 1);
        REQUIRE(label_table.IsIdentityMapping());

        // A previously cached answer must not survive a relabel.
        label_table.Insert(2, 99);
        REQUIRE_FALSE(label_table.IsIdentityMapping());
        label_table.UpdateLabel(99, 2);
        REQUIRE(label_table.IsIdentityMapping());
    }

    SECTION("identity appends retain the verified mapping") {
        LabelTable label_table(allocator.get());
        REQUIRE(label_table.IsIdentityMapping());
        for (InnerIdType id = 0; id < 512; ++id) {
            label_table.Insert(id, id);
            CHECK(label_table.GetTotalCount() == static_cast<int64_t>(id) + 1);
            CHECK(label_table.GetLabelById(id) == static_cast<int64_t>(id));
            REQUIRE(label_table.IsIdentityMapping());
        }
        label_table.Insert(512, 9000);
        REQUIRE_FALSE(label_table.IsIdentityMapping());
    }

    SECTION("shifted labels") {
        LabelTable label_table(allocator.get());
        label_table.Insert(0, 8000);
        label_table.Insert(1, 8001);
        REQUIRE_FALSE(label_table.IsIdentityMapping());
    }

    SECTION("move breaks the mapping") {
        LabelTable label_table(allocator.get());
        label_table.Insert(0, 0);
        label_table.Insert(1, 1);
        REQUIRE(label_table.IsIdentityMapping());
        label_table.Move(1, 0);
        REQUIRE_FALSE(label_table.IsIdentityMapping());
    }

    SECTION("pre-allocated capacity is not part of the live mapping") {
        LabelTable label_table(allocator.get());
        label_table.Insert(0, 0);
        label_table.Insert(1, 1);
        // Builds pre-size the table well beyond the number of inserted labels.
        label_table.Resize(64);
        REQUIRE(label_table.IsIdentityMapping());
        label_table.Insert(2, 42);
        REQUIRE_FALSE(label_table.IsIdentityMapping());
    }

    SECTION("deserialize refreshes the cached answer") {
        LabelTable source(allocator.get());
        source.Insert(0, 0);
        source.Insert(1, 1);
        std::stringstream stream;
        IOStreamWriter writer(stream);
        source.Serialize(writer);

        LabelTable target(allocator.get());
        target.Insert(0, 5000);
        REQUIRE_FALSE(target.IsIdentityMapping());
        IOStreamReader reader(stream);
        target.Deserialize(reader);
        REQUIRE(target.IsIdentityMapping());
    }
}

TEST_CASE("LabelTable concurrent Insert and Resize are mutually exclusive", "[ut][LabelTable]") {
    // A Resize that reallocates label_table_'s storage must not race with
    // an Insert that writes into that same storage.  With the barrier both
    // operations start as close together as possible; TSan / ASan will flag
    // any data race on label_table_ or label_remap_.
    constexpr int64_t k_iter = 20000;

    auto allocator = std::make_shared<DefaultAllocator>();
    LabelTable label_table(allocator.get());

    // Pre-load slot 0 so the inserter starts at id 1.
    label_table.Insert(0, 0);

    std::atomic<bool> go{false};
    std::atomic<int> ready{0};
    std::atomic<bool> resized{false};

    std::thread inserter([&]() {
        ready.fetch_add(1, std::memory_order_release);
        while (not go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        // The resizer must actually grow storage, not merely observe that Insert
        // has already made every small Resize request a no-op.
        while (not resized.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (int64_t i = 0; i < k_iter; ++i) {
            auto inner_id = static_cast<InnerIdType>(i + 1);
            label_table.Insert(inner_id, static_cast<LabelType>(i));
        }
    });

    std::thread resizer([&]() {
        ready.fetch_add(1, std::memory_order_release);
        while (not go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        label_table.Resize(128);
        resized.store(true, std::memory_order_release);
        for (int64_t s = 129; s < (k_iter + 16); s += 64) {
            label_table.Resize(static_cast<uint64_t>(s));
        }
    });

    // Release both threads once they are ready.
    while (ready.load(std::memory_order_acquire) < 2) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);

    inserter.join();
    resizer.join();

    REQUIRE(resized.load(std::memory_order_acquire));
    REQUIRE(label_table.GetTotalCount() == k_iter + 1);
    for (int64_t i = 0; i < k_iter; ++i) {
        REQUIRE(label_table.GetLabelById(static_cast<InnerIdType>(i + 1)) ==
                static_cast<LabelType>(i));
    }
}

TEST_CASE("LabelTable MergeOther rejects truncated source storage", "[ut][LabelTable]") {
    DefaultAllocator allocator;
    auto source = std::make_shared<LabelTable>(&allocator);
    auto destination = std::make_shared<LabelTable>(&allocator);
    source->Insert(0, 100);
    source->Insert(1, 101);
    source->ShrinkToFit(1);  // Truncation does not decrease GetTotalCount().
    REQUIRE(source->GetTotalCount() == 2);
    auto id_map = [](LabelType label) { return std::make_tuple(true, label); };
    REQUIRE_THROWS_AS(destination->MergeOther(source, id_map), VsagException);
    REQUIRE(destination->GetTotalCount() == 0);
}

TEST_CASE("LabelTable exports live slots in order across reuse and freeze",
          "[ut][LabelTable][export_ids]") {
    DefaultAllocator allocator;
    LabelTable table(&allocator);
    const bool compact = GENERATE(false, true);
    if (compact) {
        table.ResetCompactRemap(4);
    }
    CHECK(table.CopyActiveLabels(nullptr, 0) == 0);
    table.Resize(10);
    table.Insert(0, 2);
    table.Insert(1, 0);
    table.Insert(2, 1);
    table.Insert(3, -1);
    std::vector<LabelType> labels(5);
    const auto copy = [&] {
        auto live = table.CopyActiveLabels(labels.data(), table.GetTotalCount());
        return std::vector<LabelType>(labels.begin(), labels.begin() + live);
    };
    CHECK(copy() == std::vector<LabelType>{2, 0, 1, -1});
    REQUIRE(table.MarkRemove(0) == 1);
    CHECK(copy() == std::vector<LabelType>{2, 1, -1});
    table.Insert(4, 0);
    {
        const auto view = table.GetDeletedIdsReadView();
        REQUIRE(view != nullptr);
        CHECK(copy() == std::vector<LabelType>{2, 1, -1, 0});
    }
    SECTION("all deleted") {
        REQUIRE(table.MarkRemove(std::vector<LabelType>{2, 1, -1, 0}) == 4);
        CHECK(copy().empty());
    }
    SECTION("immutable") {
        table.SetImmutable();
        CHECK(copy() == std::vector<LabelType>{2, 1, -1, 0});
    }
}

TEST_CASE("LabelTable CopyActiveLabels rejects truncated logical count", "[ut][LabelTable]") {
    DefaultAllocator allocator;
    LabelTable table(&allocator);
    table.Insert(0, 100);
    table.Insert(1, 101);
    table.ShrinkToFit(1);
    REQUIRE(table.GetTotalCount() == 2);
    LabelType labels[2] = {-2, -2};
    REQUIRE_THROWS_AS(static_cast<void>(table.CopyActiveLabels(labels, table.GetTotalCount())),
                      VsagException);
    REQUIRE(labels[0] == -2);
    REQUIRE(labels[1] == -2);
}

TEST_CASE("LabelTable identity reads stay within verified storage", "[ut][LabelTable]") {
    DefaultAllocator allocator;
    LabelTable labels(&allocator);
    labels.Insert(0, 0);
    labels.Insert(1, 1);
    labels.Resize(8);
    REQUIRE(labels.IsIdentityMapping());
    CHECK(labels.GetLabelById(7) == 0);
    CHECK_THROWS_AS(labels.GetLabelById(8), VsagException);

    SECTION("trimming removes a previously verified id") {
        labels.TrimUnusedSlots(1);
        CHECK_THROWS_AS(labels.GetLabelById(1), VsagException);
        REQUIRE(labels.IsIdentityMapping());
    }
    SECTION("truncated storage cannot certify a larger logical count") {
        labels.ShrinkToFit(1);
        CHECK_FALSE(labels.IsIdentityMapping());
        CHECK_THROWS_AS(labels.GetLabelById(1), VsagException);
    }
    SECTION("merge callbacks can recache the old live range") {
        auto other = std::make_shared<LabelTable>(&allocator);
        other->Insert(0, 99);
        labels.MergeOther(other, [&](LabelType label) {
            CHECK(labels.IsIdentityMapping());
            return std::make_tuple(true, label);
        });
        CHECK_FALSE(labels.IsIdentityMapping());
        CHECK(labels.GetLabelById(2) == 99);
    }
}
