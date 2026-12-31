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

#include "skeleton_sindi_term_datacell.h"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>

#include "impl/reasoning/reasoning_context.h"
#include "io/async_io/async_io_parameter.h"
#include "io/buffer_io/buffer_io_parameter.h"
#include "io/common/io_type_dispatch.h"
#include "io/reader_io/reader_io_parameter.h"
#include "simd/sq8_simd.h"
#include "vsag_exception.h"

namespace vsag {

namespace {

// Keep WriteVector's count + raw bytes format, but never resize from an unchecked count.
template <typename T>
void
read_skeleton_vector(StreamReader& reader,
                     std::vector<T>& values,
                     uint64_t expected,
                     const char* name) {
    const auto length = reader.Length();
    const auto cursor = reader.GetCursor();
    CHECK_ARGUMENT(cursor <= length && length - cursor >= sizeof(uint64_t),
                   fmt::format("truncated SINDI_V2 skeleton {} count", name));
    uint64_t count = 0;
    StreamReader::ReadObj(reader, count);
    CHECK_ARGUMENT(count == expected, fmt::format("invalid SINDI_V2 skeleton {} count", name));
    CHECK_ARGUMENT(
        count <= values.max_size() && count <= std::numeric_limits<uint64_t>::max() / sizeof(T),
        fmt::format("SINDI_V2 skeleton {} size overflow", name));
    const auto remaining = length - cursor - sizeof(count);
    CHECK_ARGUMENT(count <= remaining / sizeof(T),
                   fmt::format("SINDI_V2 skeleton {} exceeds stream length", name));
    values.resize(count);
    if (count != 0) {
        reader.Read(reinterpret_cast<char*>(values.data()), count * sizeof(T));
    }
}

inline uint64_t
pages_4k(uint64_t bytes) {
    return (bytes + sindi_skeleton_utils::kSkeletonPageSize - 1) /
           sindi_skeleton_utils::kSkeletonPageSize;
}

inline uint64_t
tail_run_payload_bytes(uint16_t count) {
    // 2B local_id + 1B SQ8 value per posting, plus 1B pad when count is odd for 2B alignment.
    return static_cast<uint64_t>(count) * 3ULL + (count & 1U);
}

template <class T>
inline T
decode_le(const uint8_t* p) {
    T val{};
    std::memcpy(&val, p, sizeof(T));
    return val;
}

IOParamPtr
make_buffer_io_param_from_async(const IOParamPtr& io_param) {
    auto async_param = std::dynamic_pointer_cast<AsyncIOParameter>(io_param);
    CHECK_ARGUMENT(async_param != nullptr, "async_io parameter is invalid");
    auto buffer_param = std::make_shared<BufferIOParameter>();
    buffer_param->path_ = async_param->path_;
    return buffer_param;
}

template <typename IOTmpl>
SkeletonDiskSindiTermDataCellInterfacePtr
make_skeleton_datacell(uint32_t term_id_limit,
                       Allocator* allocator,
                       QuantizationParamsPtr quantization_params,
                       uint32_t window_size,
                       const IOParamPtr& io_param,
                       const IndexCommonParam& common_param) {
    return std::make_shared<SkeletonDiskSindiTermDataCell<IOTmpl>>(term_id_limit,
                                                                   allocator,
                                                                   std::move(quantization_params),
                                                                   window_size,
                                                                   io_param,
                                                                   common_param);
}

}  // namespace

namespace sindi_skeleton_utils {

void
BuildAndSerializeSkeletonTailLayout(StreamWriter& writer,
                                    uint32_t term_dict_count,
                                    uint32_t window_count,
                                    uint32_t window_size,
                                    float skeleton_ratio,
                                    uint32_t tail_group_cap_bytes,
                                    std::vector<sindi_datacell_utils::TermPostingRecord> postings) {
    CHECK_ARGUMENT(skeleton_ratio > 0.0F && skeleton_ratio < 1.0F,
                   "SINDI_V2 skeleton_ratio must be in (0, 1)");
    CHECK_ARGUMENT(tail_group_cap_bytes >= kSkeletonPageSize && tail_group_cap_bytes <= 65536 &&
                       (tail_group_cap_bytes % kSkeletonPageSize) == 0,
                   "SINDI_V2 tail_group_cap_bytes must be a 4 KiB multiple in [4096, 65536]");
    (void)window_size;
    // Physical groups may span 64 KiB, but the unpadded length is stored in uint16_t.
    const auto payload_cap =
        std::min<uint32_t>(tail_group_cap_bytes, std::numeric_limits<uint16_t>::max());

    const uint64_t total_cells =
        static_cast<uint64_t>(window_count) * static_cast<uint64_t>(term_dict_count);
    std::vector<uint32_t> skel_head(total_cells + 1, 0);

    // Organize incoming posting views by (term, window)
    std::sort(postings.begin(),
              postings.end(),
              [](const sindi_datacell_utils::TermPostingRecord& a,
                 const sindi_datacell_utils::TermPostingRecord& b) {
                  if (a.term_id != b.term_id) {
                      return a.term_id < b.term_id;
                  }
                  return a.window_id < b.window_id;
              });

    struct RawPosting {
        uint32_t window_id;
        uint16_t local_id;
        uint8_t value;
    };

    // First pass: determine exact skeleton count per (window, term) cell
    uint64_t total_skeleton = 0;
    for (const auto& rec : postings) {
        if (rec.posting.count == 0) {
            continue;
        }
        CHECK_ARGUMENT(rec.term_id < term_dict_count && rec.window_id < window_count,
                       "SINDI_V2 skeleton posting term/window out of range");
        const uint32_t keep = std::min<uint32_t>(
            rec.posting.count,
            std::max<uint32_t>(1U, static_cast<uint32_t>(rec.posting.count * skeleton_ratio)));
        const uint64_t cell = static_cast<uint64_t>(rec.window_id) * term_dict_count + rec.term_id;
        skel_head[cell + 1] = keep;
        total_skeleton += keep;
    }
    CHECK_ARGUMENT(total_skeleton <= std::numeric_limits<uint32_t>::max(),
                   "SINDI_V2 skeleton postings exceed uint32_t");
    for (uint64_t i = 1; i <= total_cells; ++i) {
        skel_head[i] += skel_head[i - 1];
    }

    std::vector<uint16_t> skel_ids(total_skeleton);
    std::vector<uint8_t> skel_values(total_skeleton);
    std::vector<uint32_t> term_first_group(term_dict_count + 1, 0);
    std::vector<TailPageGroup> groups;
    std::vector<uint8_t> tail_payload;

    std::vector<RawPosting> cell_buf;
    std::vector<RawPosting> tail_buf;
    std::vector<uint32_t> win_counts(window_count, 0);
    std::vector<uint32_t> win_list;
    std::vector<uint32_t> win_id_cursor(window_count, 0);
    std::vector<uint32_t> win_val_cursor(window_count, 0);
    std::vector<uint8_t> group_page_buf(tail_group_cap_bytes, 0);

    size_t pos = 0;
    for (uint32_t t = 0; t < term_dict_count; ++t) {
        term_first_group[t] = static_cast<uint32_t>(groups.size());
        tail_buf.clear();
        while (pos < postings.size() && postings[pos].term_id == t) {
            const auto& rec = postings[pos++];
            if (rec.posting.count == 0) {
                continue;
            }
            cell_buf.resize(rec.posting.count);
            for (uint32_t i = 0; i < rec.posting.count; ++i) {
                cell_buf[i] = {rec.window_id, rec.posting.ids[i], rec.posting.values[i]};
            }
            const uint64_t cell = static_cast<uint64_t>(rec.window_id) * term_dict_count + t;
            const uint32_t skel_beg = skel_head[cell];
            const uint32_t keep = skel_head[cell + 1] - skel_beg;
            auto higher = [](const RawPosting& a, const RawPosting& b) {
                if (a.value != b.value) {
                    return a.value > b.value;
                }
                return a.local_id < b.local_id;
            };
            if (keep < cell_buf.size()) {
                std::partial_sort(
                    cell_buf.begin(), cell_buf.begin() + keep, cell_buf.end(), higher);
            } else {
                std::sort(cell_buf.begin(), cell_buf.end(), higher);
            }
            for (uint32_t i = 0; i < keep; ++i) {
                skel_ids[skel_beg + i] = cell_buf[i].local_id;
                skel_values[skel_beg + i] = cell_buf[i].value;
            }
            for (uint32_t i = keep; i < cell_buf.size(); ++i) {
                tail_buf.push_back(cell_buf[i]);
            }
        }

        if (tail_buf.empty()) {
            continue;
        }
        // Global descending SQ8 impact order across all windows for term t
        std::sort(tail_buf.begin(), tail_buf.end(), [](const RawPosting& a, const RawPosting& b) {
            if (a.value != b.value) {
                return a.value > b.value;
            }
            if (a.window_id != b.window_id) {
                return a.window_id < b.window_id;
            }
            return a.local_id < b.local_id;
        });

        for (size_t start = 0; start < tail_buf.size();) {
            uint32_t bytes = 0;
            size_t end = start;
            win_list.clear();
            while (end < tail_buf.size()) {
                const uint32_t w = tail_buf[end].window_id;
                const uint32_t old_cnt = win_counts[w];
                // Packed run is 6 + 3*cnt + (cnt&1): 0->1 adds 10B, odd->even +2B, even->odd +4B
                const uint32_t delta = (old_cnt == 0) ? 10U : ((old_cnt & 1U) != 0U ? 2U : 4U);
                const uint32_t next_bytes = bytes + delta;
                if (end > start && next_bytes > payload_cap) {
                    break;
                }
                // Guard against uint16_t run count overflow (max 65535 per window, always true since cap <= 65536)
                if (old_cnt == 0) {
                    win_list.push_back(w);
                }
                ++win_counts[w];
                bytes = next_bytes;
                ++end;
            }

            const uint64_t physical_pages = pages_4k(bytes);
            const uint64_t physical_bytes = physical_pages * kSkeletonPageSize;
            const uint64_t cur_page = tail_payload.size() / kSkeletonPageSize;
            CHECK_ARGUMENT(cur_page <= std::numeric_limits<uint32_t>::max(),
                           "SINDI_V2 skeleton tail payload exceeds 32-bit page offset");
            CHECK_ARGUMENT(bytes <= std::numeric_limits<uint16_t>::max(),
                           "SINDI_V2 tail group bytes exceeds uint16_t");
            CHECK_ARGUMENT(physical_pages <= std::numeric_limits<uint8_t>::max(),
                           "SINDI_V2 tail group pages exceeds uint8_t");

            groups.push_back({static_cast<uint32_t>(cur_page),
                              static_cast<uint16_t>(bytes),
                              tail_buf[start].value,
                              static_cast<uint8_t>(physical_pages)});

            // Pack 2B-aligned window runs:
            // [4B window_id, 2B count, count*2B local_ids, count*1B values, (count&1)B zero pad]
            // Keeping ids[] 2B-aligned and contiguous enables direct UB-free SIMD accumulation!
            std::sort(win_list.begin(), win_list.end());
            uint32_t off = 0;
            for (uint32_t w : win_list) {
                const auto cnt = static_cast<uint16_t>(win_counts[w]);
                const uint32_t pad = cnt & 1U;
                std::memcpy(group_page_buf.data() + off, &w, sizeof(uint32_t));
                std::memcpy(group_page_buf.data() + off + 4, &cnt, sizeof(uint16_t));
                win_id_cursor[w] = off + 6;
                win_val_cursor[w] = off + 6 + static_cast<uint32_t>(cnt) * 2U;
                if (pad != 0U) {
                    group_page_buf[off + 6U + static_cast<uint32_t>(cnt) * 3U] = 0;
                }
                off += 6U + static_cast<uint32_t>(cnt) * 3U + pad;
                win_counts[w] = 0;
            }
            for (size_t j = start; j < end; ++j) {
                const auto& p = tail_buf[j];
                auto& id_pos = win_id_cursor[p.window_id];
                auto& val_pos = win_val_cursor[p.window_id];
                std::memcpy(group_page_buf.data() + id_pos, &p.local_id, sizeof(uint16_t));
                id_pos += 2;
                group_page_buf[val_pos++] = p.value;
            }
            std::fill(group_page_buf.begin() + bytes,
                      group_page_buf.begin() + static_cast<std::ptrdiff_t>(physical_bytes),
                      static_cast<uint8_t>(0));
            tail_payload.insert(
                tail_payload.end(),
                group_page_buf.begin(),
                group_page_buf.begin() + static_cast<std::ptrdiff_t>(physical_bytes));
            start = end;
        }
    }
    term_first_group[term_dict_count] = static_cast<uint32_t>(groups.size());

    // Write structured skeleton + directory + ByteRangeLayout-compatible tail payload
    StreamWriter::WriteObj(writer, kSkeletonTailFormatVersion);
    StreamWriter::WriteObj(writer, term_dict_count);
    StreamWriter::WriteObj(writer, tail_group_cap_bytes);
    StreamWriter::WriteVector(writer, skel_head);
    StreamWriter::WriteVector(writer, skel_ids);
    StreamWriter::WriteVector(writer, skel_values);
    StreamWriter::WriteVector(writer, term_first_group);
    StreamWriter::WriteVector(writer, groups);
    const uint64_t tail_bytes = tail_payload.size();
    StreamWriter::WriteObj(writer, tail_bytes);
    if (tail_bytes > 0) {
        writer.Write(reinterpret_cast<const char*>(tail_payload.data()), tail_bytes);
    }
}

}  // namespace sindi_skeleton_utils

SkeletonDiskSindiTermDataCellInterfacePtr
SkeletonDiskSindiTermDataCellInterface::MakeInstance(uint32_t term_id_limit,
                                                     Allocator* allocator,
                                                     QuantizationParamsPtr quantization_params,
                                                     uint32_t window_size,
                                                     const IOParamPtr& io_param,
                                                     const IndexCommonParam& common_param) {
    CHECK_ARGUMENT(io_param != nullptr, "invalid term io parameter");
    return VisitIOKind(
        io_param->Kind(), [&](auto tag) -> SkeletonDiskSindiTermDataCellInterfacePtr {
            using IO = typename decltype(tag)::Type;
            if constexpr (std::is_same_v<IO, AsyncIO>) {
#if HAVE_LIBAIO
                return make_skeleton_datacell<AsyncIO>(term_id_limit,
                                                       allocator,
                                                       std::move(quantization_params),
                                                       window_size,
                                                       io_param,
                                                       common_param);
#else
            return make_skeleton_datacell<BufferIO>(term_id_limit,
                                                    allocator,
                                                    std::move(quantization_params),
                                                    window_size,
                                                    make_buffer_io_param_from_async(io_param),
                                                    common_param);
#endif
            } else if constexpr (std::is_same_v<IO, MMapIO> or std::is_same_v<IO, BufferIO> or
                                 std::is_same_v<IO, ReaderIO>) {
                return make_skeleton_datacell<IO>(term_id_limit,
                                                  allocator,
                                                  std::move(quantization_params),
                                                  window_size,
                                                  io_param,
                                                  common_param);
            } else {
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    fmt::format("unsupported SINDIV2 skeleton term io type: {}",
                                                io_param->GetTypeName()));
            }
        });
}

template <typename IOTmpl>
SkeletonDiskSindiTermDataCell<IOTmpl>::SkeletonDiskSindiTermDataCell(
    uint32_t term_id_limit,
    Allocator* allocator,
    QuantizationParamsPtr quantization_params,
    uint32_t window_size,
    IOParamPtr io_param,
    IndexCommonParam common_param)
    : term_id_limit_(term_id_limit),
      allocator_(allocator),
      quantization_params_(std::move(quantization_params)),
      window_size_(window_size),
      io_param_(std::move(io_param)),
      common_param_(std::move(common_param)) {
    CHECK_ARGUMENT(window_size_ > 0 && window_size_ <= 65536, "window_size must be in (0, 65536]");
    CHECK_ARGUMENT(quantization_params_ != nullptr && quantization_params_->diff > 0.0F,
                   "SQ8 quantization params are required for skeleton term datacell");
}

template <typename IOTmpl>
void
SkeletonDiskSindiTermDataCell<IOTmpl>::init_io(const IOParamPtr& io_param) {
    if (io_param != nullptr) {
        io_param_ = io_param;
    }
    if (not payload_layout_.IsBound() && io_param_ != nullptr) {
        auto io = std::make_shared<IOTmpl>(io_param_, common_param_);
        if constexpr (std::is_same_v<IOTmpl, ReaderIO>) {
            const auto reader_param = std::dynamic_pointer_cast<ReaderIOParameter>(io_param_);
            if (reader_param != nullptr && reader_param->reader != nullptr) {
                io->InitIO(io_param_);
            }
        } else {
            io->InitIO(io_param_);
        }
        payload_layout_.SetIO(std::move(io));
        return;
    }
    if constexpr (std::is_same_v<IOTmpl, ReaderIO>) {
        const auto reader_param = std::dynamic_pointer_cast<ReaderIOParameter>(io_param_);
        if (reader_param == nullptr || reader_param->reader == nullptr) {
            return;
        }
    }
    if (payload_layout_.IsBound()) {
        payload_layout_.InitIO(io_param_);
    }
}

template <typename IOTmpl>
void
SkeletonDiskSindiTermDataCell<IOTmpl>::validate_directory(uint64_t payload_size) const {
    const uint64_t expected_cells =
        static_cast<uint64_t>(window_count_) * static_cast<uint64_t>(term_dict_count_);
    CHECK_ARGUMENT(skel_head_.size() == expected_cells + 1, "invalid skeleton head size");
    CHECK_ARGUMENT(skel_head_.front() == 0 && skel_head_.back() == skel_ids_.size() &&
                       skel_ids_.size() == skel_values_.size(),
                   "inconsistent skeleton arrays");
    for (size_t i = 1; i < skel_head_.size(); ++i) {
        CHECK_ARGUMENT(skel_head_[i] >= skel_head_[i - 1],
                       "skeleton head offsets must be monotonic");
    }
    // Validate skeleton posting local IDs are within each window's valid document range and unique per (w, t)
    if (not skel_ids_.empty()) {
        std::vector<uint32_t> seen_gen(window_size_, 0);
        uint32_t cur_gen = 0;
        for (uint32_t w = 0; w < window_count_; ++w) {
            const uint64_t win_base = static_cast<uint64_t>(w) * term_dict_count_;
            if (skel_head_[win_base] == skel_head_[win_base + term_dict_count_]) {
                continue;
            }
            const uint32_t w_docs = this->window_doc_count(w);
            for (uint32_t t = 0; t < term_dict_count_; ++t) {
                const uint32_t kb = skel_head_[win_base + t];
                const uint32_t ke = skel_head_[win_base + t + 1];
                if (kb == ke) {
                    continue;
                }
                if (++cur_gen == 0) {
                    std::fill(seen_gen.begin(), seen_gen.end(), 0);
                    cur_gen = 1;
                }
                for (uint32_t k = kb; k < ke; ++k) {
                    const uint16_t lid = skel_ids_[k];
                    CHECK_ARGUMENT(lid < w_docs, "SINDI_V2 skeleton posting local_id out of range");
                    CHECK_ARGUMENT(seen_gen[lid] != cur_gen,
                                   "SINDI_V2 duplicate posting local_id in skeleton cell");
                    seen_gen[lid] = cur_gen;
                }
            }
        }
    }
    CHECK_ARGUMENT(term_first_group_.size() == static_cast<size_t>(term_dict_count_) + 1 &&
                       term_first_group_.front() == 0 && term_first_group_.back() == groups_.size(),
                   "inconsistent tail group directory");
    CHECK_ARGUMENT(payload_size % sindi_skeleton_utils::kSkeletonPageSize == 0,
                   "tail payload size must be 4 KiB aligned");
    const uint64_t total_pages = payload_size / sindi_skeleton_utils::kSkeletonPageSize;
    for (uint32_t t = 0; t < term_dict_count_; ++t) {
        const uint32_t gb = term_first_group_[t];
        const uint32_t ge = term_first_group_[t + 1];
        CHECK_ARGUMENT(gb <= ge && ge <= groups_.size(), "invalid term_first_group range");
        for (uint32_t g = gb; g < ge; ++g) {
            const auto& grp = groups_[g];
            CHECK_ARGUMENT(grp.bytes > 0 && grp.bytes <= tail_group_cap_bytes_,
                           "invalid tail group byte size");
            CHECK_ARGUMENT(grp.pages_4k == pages_4k(grp.bytes), "invalid tail group page count");
            CHECK_ARGUMENT(static_cast<uint64_t>(grp.page) + grp.pages_4k <= total_pages,
                           "tail group exceeds payload size");
            if (g > gb) {
                CHECK_ARGUMENT(grp.page == groups_[g - 1].page + groups_[g - 1].pages_4k,
                               "tail groups within term must be physically contiguous");
                CHECK_ARGUMENT(grp.peak <= groups_[g - 1].peak,
                               "tail group peaks within term must be non-increasing");
            }
        }
    }
}

template <typename IOTmpl>
void
SkeletonDiskSindiTermDataCell<IOTmpl>::SerializeTermLayout(StreamWriter& writer,
                                                           uint32_t term_dict_count) const {
    std::shared_lock lock(layout_mutex_);
    CHECK_ARGUMENT(groups_.empty() || payloads_validated_,
                   "SINDI_V2 skeleton tail payloads have not been validated");
    CHECK_ARGUMENT(term_dict_count == term_dict_count_,
                   "SINDI_V2 skeleton term dict count mismatch");
    StreamWriter::WriteObj(writer, sindi_skeleton_utils::kSkeletonTailFormatVersion);
    StreamWriter::WriteObj(writer, term_dict_count_);
    StreamWriter::WriteObj(writer, tail_group_cap_bytes_);
    StreamWriter::WriteVector(writer, skel_head_);
    StreamWriter::WriteVector(writer, skel_ids_);
    StreamWriter::WriteVector(writer, skel_values_);
    StreamWriter::WriteVector(writer, term_first_group_);
    StreamWriter::WriteVector(writer, groups_);
    if (not payload_layout_.IsBound()) {
        CHECK_ARGUMENT(groups_.empty(), "SINDI_V2 skeleton term data cell is not bound to IO");
        StreamWriter::WriteObj(writer, uint64_t{0});
        return;
    }
    payload_layout_.Serialize(writer);
}

template <typename IOTmpl>
void
SkeletonDiskSindiTermDataCell<IOTmpl>::DeserializeTermLayout(StreamReader& reader,
                                                             uint32_t window_count,
                                                             uint64_t total_count) {
    std::unique_lock lock(layout_mutex_);
    payloads_validated_ = false;
    window_count_ = window_count;
    total_count_ = total_count;

    uint32_t version = 0;
    StreamReader::ReadObj(reader, version);
    CHECK_ARGUMENT(version == sindi_skeleton_utils::kSkeletonTailFormatVersion,
                   "unsupported SINDI_V2 skeleton tail layout version");
    StreamReader::ReadObj(reader, term_dict_count_);
    CHECK_ARGUMENT(
        static_cast<uint64_t>(term_dict_count_) <= static_cast<uint64_t>(term_id_limit_) + 1ULL,
        "SINDI_V2 skeleton term_dict_count exceeds term_id_limit");
    StreamReader::ReadObj(reader, tail_group_cap_bytes_);
    CHECK_ARGUMENT(tail_group_cap_bytes_ >= sindi_skeleton_utils::kSkeletonPageSize &&
                       tail_group_cap_bytes_ <= 65536 &&
                       (tail_group_cap_bytes_ % sindi_skeleton_utils::kSkeletonPageSize) == 0,
                   "invalid SINDI_V2 tail_group_cap_bytes");

    // Both dimensions are uint32_t, so the product and sentinel fit in uint64_t.
    const uint64_t terms = term_dict_count_;
    read_skeleton_vector(reader, skel_head_, terms * window_count_ + 1, "skel_head");
    // Each (document, term) occurs at most once. Both terminal offsets are uint32_t.
    const auto max_entries =
        terms * std::min<uint64_t>(total_count_, std::numeric_limits<uint32_t>::max());
    CHECK_ARGUMENT(skel_head_.back() <= max_entries, "invalid SINDI_V2 skeleton posting count");
    read_skeleton_vector(reader, skel_ids_, skel_head_.back(), "skel_ids");
    read_skeleton_vector(reader, skel_values_, skel_head_.back(), "skel_values");
    read_skeleton_vector(reader, term_first_group_, terms + 1, "term_first_group");
    CHECK_ARGUMENT(term_first_group_.back() <= max_entries,
                   "invalid SINDI_V2 skeleton group count");
    read_skeleton_vector(reader, groups_, term_first_group_.back(), "groups");

    this->init_io(io_param_);
    CHECK_ARGUMENT(payload_layout_.IsBound(), "SINDI_V2 skeleton term data cell has no IO");
    payload_layout_.Deserialize(reader);
    payload_size_ = payload_layout_.GetByteSize();
    this->validate_directory(payload_size_);

    // Precompute decoded group peaks and per-term cumulative 4 KiB page counts
    group_peaks_.resize(groups_.size());
    group_cum_pages_.resize(groups_.size());
    for (uint32_t t = 0; t < term_dict_count_; ++t) {
        uint32_t cum = 0;
        for (uint32_t g = term_first_group_[t]; g < term_first_group_[t + 1]; ++g) {
            cum += groups_[g].pages_4k;
            group_peaks_[g] = this->decode_sq8(groups_[g].peak);
            group_cum_pages_[g] = cum;
        }
    }
    if constexpr (not std::is_same_v<IOTmpl, ReaderIO>) {
        this->validate_bound_payloads();
        payloads_validated_ = true;
    }
}

template <typename IOTmpl>
void
SkeletonDiskSindiTermDataCell<IOTmpl>::validate_bound_payloads() const {
    CHECK_ARGUMENT(payload_layout_.IsBound(), "SINDI_V2 skeleton tail payload IO is not bound");
    if (groups_.empty()) {
        return;
    }
    // Mirrors DiskSindiTermDataCell::validate_bound_payloads(): eagerly verifies tail payload
    // integrity on load so hot-path SIMD accumulation never writes out-of-bounds on corrupt files.
    std::vector<uint8_t> term_buf;
    std::vector<uint64_t> term_seen;
    for (uint32_t t = 0; t < term_dict_count_; ++t) {
        const uint32_t gb = term_first_group_[t];
        const uint32_t ge = term_first_group_[t + 1];
        if (gb >= ge) {
            continue;
        }
        term_seen.clear();
        // Collect skeleton (window, local_id) keys for term t
        for (uint32_t w = 0; w < window_count_; ++w) {
            const uint64_t cell = static_cast<uint64_t>(w) * term_dict_count_ + t;
            const uint64_t w_key = static_cast<uint64_t>(w) << 16U;
            for (uint32_t k = skel_head_[cell]; k < skel_head_[cell + 1]; ++k) {
                term_seen.push_back(w_key | skel_ids_[k]);
            }
        }
        const uint64_t offset =
            static_cast<uint64_t>(groups_[gb].page) * sindi_skeleton_utils::kSkeletonPageSize;
        const uint64_t len = static_cast<uint64_t>(group_cum_pages_[ge - 1]) *
                             sindi_skeleton_utils::kSkeletonPageSize;
        const uint8_t* data_ptr = nullptr;
        typename IOTmpl::Lease lease{};
        if constexpr (std::is_same_v<IOTmpl, MMapIO>) {
            lease = payload_layout_.Acquire(offset, len);
            CHECK_ARGUMENT(
                static_cast<bool>(lease),
                "failed to acquire mmap SINDI_V2 skeleton tail payload during validation");
            data_ptr = lease.Data();
        } else {
            term_buf.resize(len);
            const bool ok = payload_layout_.Read(offset, len, term_buf.data());
            CHECK_ARGUMENT(ok, "failed to read SINDI_V2 skeleton tail payload during validation");
            data_ptr = term_buf.data();
        }

        uint64_t off_in_term = 0;
        for (uint32_t g = gb; g < ge; ++g) {
            const auto& grp = groups_[g];
            const uint8_t* ptr = data_ptr + off_in_term;
            const uint8_t* end = ptr + grp.bytes;
            while (ptr < end) {
                CHECK_ARGUMENT(end - ptr >= 6, "truncated SINDI_V2 tail group window header");
                const uint32_t w = decode_le<uint32_t>(ptr);
                const uint16_t cnt = decode_le<uint16_t>(ptr + 4);
                ptr += 6;
                const uint64_t run_bytes = tail_run_payload_bytes(cnt);
                CHECK_ARGUMENT(w < window_count_ && static_cast<uint64_t>(end - ptr) >= run_bytes,
                               "corrupted SINDI_V2 tail group window run");
                const uint32_t w_docs = this->window_doc_count(w);
                const uint64_t w_key = static_cast<uint64_t>(w) << 16U;
                for (uint16_t j = 0; j < cnt; ++j) {
                    const uint16_t lid =
                        decode_le<uint16_t>(ptr + static_cast<size_t>(j) * sizeof(uint16_t));
                    CHECK_ARGUMENT(lid < w_docs, "SINDI_V2 tail posting local_id out of range");
                    term_seen.push_back(w_key | lid);
                }
                ptr += run_bytes;
            }
            CHECK_ARGUMENT(ptr == end, "SINDI_V2 tail group trailing bytes mismatch");
            off_in_term +=
                static_cast<uint64_t>(grp.pages_4k) * sindi_skeleton_utils::kSkeletonPageSize;
        }
        std::sort(term_seen.begin(), term_seen.end());
        CHECK_ARGUMENT(std::adjacent_find(term_seen.begin(), term_seen.end()) == term_seen.end(),
                       "SINDI_V2 duplicate posting local_id across skeleton/tail");
    }
}

template <typename IOTmpl>
void
SkeletonDiskSindiTermDataCell<IOTmpl>::SetIO(const std::shared_ptr<Reader>& reader) {
    if constexpr (std::is_same_v<IOTmpl, ReaderIO>) {
        std::unique_lock lock(layout_mutex_);
        payloads_validated_ = false;
        auto reader_param = std::make_shared<ReaderIOParameter>();
        reader_param->reader = reader;
        io_param_ = reader_param;
        if (not payload_layout_.IsBound()) {
            auto io = std::make_shared<ReaderIO>(allocator_);
            io->InitIO(reader_param);
            payload_layout_.SetIO(std::move(io));
        } else {
            payload_layout_.InitIO(reader_param);
        }
        payload_size_ = payload_layout_.GetByteSize();
        this->validate_directory(payload_size_);
        this->validate_bound_payloads();
        payloads_validated_ = true;
    }
}

template <typename IOTmpl>
QueryTermBuffers
SkeletonDiskSindiTermDataCell<IOTmpl>::LoadQueryTermBuffers(const Vector<uint32_t>& query_term_ids,
                                                            Allocator* query_allocator) const {
    std::shared_lock lock(layout_mutex_);
    CHECK_ARGUMENT(groups_.empty() || payloads_validated_,
                   "SINDI_V2 skeleton tail payloads have not been validated");
    auto* alloc = query_allocator == nullptr ? allocator_ : query_allocator;
    QueryTermBuffers buffers(alloc);
    Vector<uint32_t> terms(alloc);
    Vector<uint64_t> offsets(alloc), sizes(alloc);
    constexpr uint64_t page_size = sindi_skeleton_utils::kSkeletonPageSize;
    uint64_t total = 0;
    for (const auto t : query_term_ids) {
        if (t >= term_dict_count_) {
            continue;
        }
        const auto gb = term_first_group_[t];
        const auto ge = term_first_group_[t + 1];
        if (gb == ge || not buffers.try_emplace(t, alloc).second) {
            continue;
        }
        terms.push_back(t);
        offsets.push_back(groups_[gb].page * page_size);
        sizes.push_back(group_cum_pages_[ge - 1] * page_size);
        total += sizes.back();
    }
    if (terms.empty()) {
        return buffers;
    }
    Vector<uint8_t> data(alloc);
    data.resize(total);
    if (not payload_layout_.MultiRead(offsets.data(), sizes.data(), terms.size(), data.data())) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "failed to batch read SINDI_V2 skeleton tails");
    }

    // Impact order can split one window across many groups. Count first, then scatter
    // into contiguous per-window ranges without reading the tails again.
    const uint8_t* base = data.data();
    for (size_t i = 0; i < terms.size(); ++i) {
        const auto t = terms[i];
        auto& buf = buffers.at(t);
        buf.window_offsets.resize(window_count_ + 1, 0);
        const auto visit_runs = [&](auto visit) {
            for (auto g = term_first_group_[t]; g < term_first_group_[t + 1]; ++g) {
                const auto* ptr = base + (groups_[g].page * page_size - offsets[i]);
                const auto* end = ptr + groups_[g].bytes;
                while (ptr < end) {
                    CHECK_ARGUMENT(end - ptr >= 6, "truncated SINDI_V2 tail group window header");
                    const auto w = decode_le<uint32_t>(ptr);
                    const auto count = decode_le<uint16_t>(ptr + 4);
                    ptr += 6;
                    const auto bytes = tail_run_payload_bytes(count);
                    CHECK_ARGUMENT(w < window_count_ && static_cast<uint64_t>(end - ptr) >= bytes,
                                   "corrupted SINDI_V2 tail group window run");
                    visit(w, count, ptr);
                    ptr += bytes;
                }
            }
        };
        visit_runs([&](uint32_t w, uint16_t count, const uint8_t*) {
            buf.window_offsets[w + 1] += count;
        });
        auto& ranges = buf.window_offsets;
        std::partial_sum(ranges.begin(), ranges.end(), ranges.begin());
        buf.ids.resize(ranges.back());
        buf.values.resize(ranges.back());
        auto next = ranges;
        visit_runs([&](uint32_t w, uint16_t count, const uint8_t* ptr) {
            for (uint32_t j = 0; j < count; ++j) {
                buf.ids[next[w] + j] = decode_le<uint16_t>(ptr + j * sizeof(uint16_t));
            }
            std::memcpy(buf.values.data() + next[w], ptr + count * sizeof(uint16_t), count);
            next[w] += count;
        });
        base += sizes[i];
    }
    return buffers;
}

template <typename IOTmpl>
float
SkeletonDiskSindiTermDataCell<IOTmpl>::compute_skeleton_anchor(
    const SparseTermComputerPtr& computer, uint32_t probe_terms, Allocator* query_allocator) const {
    if (window_count_ == 0 || term_dict_count_ == 0 || computer->sorted_query_.empty()) {
        return 0.0F;
    }
    const size_t total_terms =
        std::min<size_t>(computer->pruned_len_, computer->sorted_query_.size());
    const size_t limit_terms =
        (probe_terms == 0) ? total_terms : std::min<size_t>(probe_terms, total_terms);

    Vector<float> win_scores(window_size_, 0.0F, query_allocator);
    Vector<uint16_t> touched(query_allocator);
    touched.reserve(std::min<size_t>(window_size_, 4096));

    float top10[10];
    int nt = 0;
    auto push_top10 = [&](float s) {
        if (nt < 10) {
            top10[nt++] = s;
            if (nt == 10) {
                std::make_heap(top10, top10 + 10, std::greater<float>());
            }
        } else if (s > top10[0]) {
            std::pop_heap(top10, top10 + 10, std::greater<float>());
            top10[9] = s;
            std::push_heap(top10, top10 + 10, std::greater<float>());
        }
    };

    const float min_val = quantization_params_->min_val;
    const float step = quantization_params_->diff / 255.0F;

    for (uint32_t w = 0; w < window_count_; ++w) {
        touched.clear();
        const uint64_t win_base = static_cast<uint64_t>(w) * term_dict_count_;
        for (size_t i = 0; i < limit_terms; ++i) {
            const uint32_t t = computer->sorted_query_[i].first;
            // SparseTermComputer negates query weights for distance minimization; restore positive weight
            const float qw = -computer->sorted_query_[i].second;
            if (t >= term_dict_count_ || qw <= 0.0F) {
                continue;
            }
            const uint64_t cell = win_base + t;
            const uint32_t kb = skel_head_[cell];
            const uint32_t ke = skel_head_[cell + 1];
            if (kb == ke) {
                continue;
            }
            const float sc = qw * step;
            const float bi = qw * min_val;
            for (uint32_t k = kb; k < ke; ++k) {
                const uint16_t lid = skel_ids_[k];
                const float contrib = sc * static_cast<float>(skel_values_[k]) + bi;
                if (contrib <= 0.0F) {
                    continue;
                }
                if (win_scores[lid] == 0.0F) {
                    touched.push_back(lid);
                }
                win_scores[lid] += contrib;
            }
        }
        for (uint16_t lid : touched) {
            push_top10(win_scores[lid]);
            win_scores[lid] = 0.0F;
        }
    }

    double sum10 = 0.0;
    for (int i = 0; i < nt; ++i) {
        sum10 += top10[i];
    }
    return static_cast<float>(sum10 / 10.0);
}

template <typename IOTmpl>
void
SkeletonDiskSindiTermDataCell<IOTmpl>::PrepareQueryContext(
    const SparseTermComputerPtr& computer,
    const Vector<uint32_t>& query_term_ids,
    const SINDIV2SearchParameter& search_param,
    SindiQueryContext& query_context,
    Allocator* query_allocator) const {
    CHECK_ARGUMENT(search_param.term_prune_ratio == 0.0F && search_param.term_retain_threshold == 0,
                   "SINDI_V2 skeleton layout does not support per-window term_prune_ratio or "
                   "term_retain_threshold at search time; use skeleton_anchor_lambda and "
                   "tail_io_budget_bytes instead");
    (void)query_term_ids;
    auto* alloc = query_allocator == nullptr ? allocator_ : query_allocator;
    std::shared_lock lock(layout_mutex_);
    CHECK_ARGUMENT(groups_.empty() || payloads_validated_,
                   "SINDI_V2 skeleton tail payloads have not been validated");
    auto state = std::make_shared<SkeletonQueryState>();
    state->runs_by_window.resize(window_count_);
    query_context.custom_query_state = state;

    if (not payload_layout_.IsBound() || groups_.empty() || computer->sorted_query_.empty()) {
        return;
    }

    // 1. Scale-invariant Skeleton Anchor A_skel(q) (epsilon = 0)
    const auto n_terms = std::min<uint64_t>(computer->pruned_len_, computer->sorted_query_.size());
    // SparseTermComputer sorts by descending weight before negating. The last retained
    // term is the minimum, so checking the prefix for negative weights takes O(1).
    state->signed_query = n_terms != 0 && -computer->sorted_query_[n_terms - 1].second < 0.0F;
    // A peak is not an impact bound for a negative weight. Bypass both pruning and the cap.
    const bool prune_tail = not query_context.disable_tail_pruning && not state->signed_query;
    const double lambda =
        prune_tail ? static_cast<double>(search_param.skeleton_anchor_lambda) : 0.0;
    double theta = 0.0;
    if (lambda > 0.0) {
        const float anchor =
            this->compute_skeleton_anchor(computer, search_param.skeleton_probe_terms, alloc);
        theta = lambda * static_cast<double>(anchor);
    }

    // 2. Independent per-term binary search over descending tail group peaks
    struct TermPrefix {
        uint32_t query_index;
        float pos_weight;
        float neg_weight;
        uint32_t gb;
        uint32_t lt;
        uint32_t pages;
    };
    std::vector<TermPrefix> prefixes;
    prefixes.reserve(n_terms);
    uint64_t total_pages = 0;
    uint32_t total_groups = 0;

    for (size_t i = 0; i < n_terms; ++i) {
        const uint32_t t = computer->sorted_query_[i].first;
        const float neg_qw = computer->sorted_query_[i].second;
        const float pos_qw = -neg_qw;
        if (t >= term_dict_count_ || pos_qw == 0.0F) {
            continue;
        }
        const uint32_t gb = term_first_group_[t];
        const uint32_t ge = term_first_group_[t + 1];
        if (gb >= ge) {
            continue;
        }
        uint32_t lt = 0;
        if (theta <= 0.0) {
            lt = ge - gb;
        } else {
            const double cut = theta / static_cast<double>(pos_qw);
            uint32_t lo = gb;
            uint32_t hi = ge;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo) / 2;
                if (static_cast<double>(group_peaks_[mid]) > cut) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lt = lo - gb;
        }
        if (lt > 0) {
            const uint32_t pgs = group_cum_pages_[gb + lt - 1];
            prefixes.push_back({static_cast<uint32_t>(i), pos_qw, neg_qw, gb, lt, pgs});
            total_pages += pgs;
            total_groups += lt;
        }
    }

    // Optional Minimax hard budget cap (Exact C4 + Cap): preserves contiguous per-term prefixes!
    const uint64_t bmax_pages =
        prune_tail ? (search_param.tail_io_budget_bytes / sindi_skeleton_utils::kSkeletonPageSize)
                   : 0ULL;
    if (bmax_pages > 0 && total_pages > bmax_pages) {
        struct GroupCandidate {
            float impact;
            uint32_t group_id;
            size_t prefix_slot;
            uint8_t pages;
        };
        std::vector<GroupCandidate> cands;
        cands.reserve(total_groups);
        for (size_t slot = 0; slot < prefixes.size(); ++slot) {
            const auto& pf = prefixes[slot];
            for (uint32_t j = 0; j < pf.lt; ++j) {
                const uint32_t g = pf.gb + j;
                cands.push_back({pf.pos_weight * group_peaks_[g], g, slot, groups_[g].pages_4k});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const GroupCandidate& a, const GroupCandidate& b) {
            return a.impact != b.impact ? a.impact > b.impact : a.group_id < b.group_id;
        });
        std::vector<uint32_t> keep_lt(prefixes.size(), 0);
        uint64_t used = 0;
        for (const auto& c : cands) {
            if (used + c.pages > bmax_pages) {
                break;
            }
            used += c.pages;
            keep_lt[c.prefix_slot]++;
        }
        size_t widx = 0;
        total_pages = 0;
        for (size_t slot = 0; slot < prefixes.size(); ++slot) {
            if (keep_lt[slot] > 0) {
                prefixes[widx] = prefixes[slot];
                prefixes[widx].lt = keep_lt[slot];
                prefixes[widx].pages = group_cum_pages_[prefixes[widx].gb + keep_lt[slot] - 1];
                total_pages += prefixes[widx].pages;
                ++widx;
            }
        }
        prefixes.resize(widx);
    }

    if (prefixes.empty()) {
        return;
    }

    // 3. Coalesce each active term's contiguous prefix into 1 range read & issue single-round I/O
    const uint64_t total_bytes = total_pages * sindi_skeleton_utils::kSkeletonPageSize;
    state->read_bytes = total_bytes;
    state->read_ranges = prefixes.size();

    auto parse_range = [&](const TermPrefix& pf, const uint8_t* base_ptr) {
        uint64_t off_in_req = 0;
        for (uint32_t j = 0; j < pf.lt; ++j) {
            const auto& grp = groups_[pf.gb + j];
            const uint8_t* ptr = base_ptr + off_in_req;
            const uint8_t* end = ptr + grp.bytes;
            while (ptr < end) {
                CHECK_ARGUMENT(end - ptr >= 6, "truncated SINDI_V2 tail group window header");
                const uint32_t w = decode_le<uint32_t>(ptr);
                const uint16_t cnt = decode_le<uint16_t>(ptr + 4);
                ptr += 6;
                const uint64_t run_bytes = tail_run_payload_bytes(cnt);
                CHECK_ARGUMENT(w < window_count_ && static_cast<uint64_t>(end - ptr) >= run_bytes,
                               "corrupted SINDI_V2 tail group window run");
                const uint8_t* vals_ptr = ptr + static_cast<uint64_t>(cnt) * 2ULL;
                const bool ids_aligned =
                    (reinterpret_cast<uintptr_t>(ptr) % alignof(uint16_t)) == 0;
                if (ids_aligned) {
                    state->runs_by_window[w].push_back({pf.neg_weight,
                                                        cnt,
                                                        reinterpret_cast<const uint16_t*>(ptr),
                                                        std::numeric_limits<uint32_t>::max(),
                                                        pf.query_index,
                                                        vals_ptr});
                } else {
                    const auto id_off = static_cast<uint32_t>(state->aligned_ids.size());
                    state->aligned_ids.resize(state->aligned_ids.size() + cnt);
                    if (cnt > 0) {
                        std::memcpy(state->aligned_ids.data() + id_off,
                                    ptr,
                                    static_cast<size_t>(cnt) * sizeof(uint16_t));
                    }
                    state->runs_by_window[w].push_back(
                        {pf.neg_weight, cnt, nullptr, id_off, pf.query_index, vals_ptr});
                }
                ptr += run_bytes;
            }
            off_in_req +=
                static_cast<uint64_t>(grp.pages_4k) * sindi_skeleton_utils::kSkeletonPageSize;
        }
    };

    if constexpr (std::is_same_v<IOTmpl, MMapIO>) {
        state->mmap_leases.reserve(prefixes.size());
        for (const auto& pf : prefixes) {
            const uint64_t offset = static_cast<uint64_t>(groups_[pf.gb].page) *
                                    sindi_skeleton_utils::kSkeletonPageSize;
            const uint64_t len =
                static_cast<uint64_t>(pf.pages) * sindi_skeleton_utils::kSkeletonPageSize;
            auto lease = payload_layout_.Acquire(offset, len);
            CHECK_ARGUMENT(static_cast<bool>(lease), "failed to acquire mmap tail prefix");
            const uint8_t* data = lease.Data();
            state->mmap_leases.push_back(std::move(lease));
            parse_range(pf, data);
        }
    } else {
        std::vector<uint64_t> offsets(prefixes.size());
        std::vector<uint64_t> sizes(prefixes.size());
        std::vector<uint64_t> buf_offs(prefixes.size());
        uint64_t cursor = 0;
        for (size_t i = 0; i < prefixes.size(); ++i) {
            offsets[i] = static_cast<uint64_t>(groups_[prefixes[i].gb].page) *
                         sindi_skeleton_utils::kSkeletonPageSize;
            sizes[i] =
                static_cast<uint64_t>(prefixes[i].pages) * sindi_skeleton_utils::kSkeletonPageSize;
            buf_offs[i] = cursor;
            cursor += sizes[i];
        }
        state->tail_buffer.resize(total_bytes);
        const bool ok = payload_layout_.MultiRead(
            offsets.data(), sizes.data(), prefixes.size(), state->tail_buffer.data());
        if (not ok) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                "failed to batch read SINDI_V2 skeleton tail prefixes");
        }
        for (size_t i = 0; i < prefixes.size(); ++i) {
            parse_range(prefixes[i], state->tail_buffer.data() + buf_offs[i]);
        }
    }
}

template <typename IOTmpl>
void
SkeletonDiskSindiTermDataCell<IOTmpl>::QueryWindow(float* dists,
                                                   uint32_t window_id,
                                                   const SparseTermComputerPtr& computer,
                                                   bool use_term_lists_heap_insert,
                                                   SindiQueryContext& query_context) const {
    (void)use_term_lists_heap_insert;
    std::shared_lock lock(layout_mutex_);
    CHECK_ARGUMENT(groups_.empty() || payloads_validated_,
                   "SINDI_V2 skeleton tail payloads have not been validated");
    if (window_id >= window_count_) {
        return;
    }

    const auto state =
        std::static_pointer_cast<SkeletonQueryState>(query_context.custom_query_state);
    const uint64_t win_base = static_cast<uint64_t>(window_id) * term_dict_count_;
    const auto scan_skeleton = [&](uint32_t it) {
        const uint32_t term = computer->GetTerm(it);
        if (term >= term_dict_count_) {
            return;
        }
        const uint64_t cell = win_base + term;
        const uint32_t kb = skel_head_[cell];
        const uint32_t count = skel_head_[cell + 1] - kb;
        if (count != 0) {
            query_context.has_untracked_approximate_evaluations = true;
            computer->ScanForAccumulateSQ8(
                it, skel_ids_.data() + kb, skel_values_.data() + kb, count, dists);
        }
    };
    const auto scan_run = [&](const QueryTailRun& run) {
        if (run.count != 0) {
            query_context.has_untracked_approximate_evaluations = true;
            const uint16_t* ids_ptr =
                run.ids != nullptr ? run.ids : (state->aligned_ids.data() + run.aligned_id_offset);
            SQ8SparseAccumulate(dists, ids_ptr, run.values, run.neg_query_weight, run.count);
        }
    };

    if (state != nullptr && state->signed_query) {
        // Match the ordinary disk layout's addition order, including cancellation.
        // Prefixes are decoded in query order, with all runs of a term adjacent.
        const auto& runs = state->runs_by_window[window_id];
        auto run = runs.begin();
        while (computer->HasNextTerm()) {
            const auto it = computer->NextTermIter();
            scan_skeleton(it);
            while (run != runs.end() && run->query_index == it) {
                scan_run(*run++);
            }
        }
    } else {
        while (computer->HasNextTerm()) {
            scan_skeleton(computer->NextTermIter());
        }
        if (state != nullptr && window_id < state->runs_by_window.size()) {
            for (const auto& run : state->runs_by_window[window_id]) {
                scan_run(run);
            }
        }
    }
    computer->ResetTerm();
}

template <typename IOTmpl>
template <InnerSearchMode mode, InnerSearchType type>
bool
SkeletonDiskSindiTermDataCell<IOTmpl>::insert_heap_by_dists_impl(
    float* dists,
    uint32_t dists_size,
    MaxHeap& heap,
    const InnerSearchParam& param,
    uint32_t offset_id,
    const uint64_t* filter_callback_remaining) const {
    float cur_heap_top = std::numeric_limits<float>::max();
    const auto n_candidate = param.ef;
    const auto radius = param.radius;
    const auto filter = param.is_inner_id_allowed;
    if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
        if (heap.size() == n_candidate) {
            cur_heap_top = heap.top().first;
        }
    } else {
        cur_heap_top = radius - 1;
    }

    auto process_doc = [&](uint32_t id) -> bool {
        float& dist = dists[id];
        if (param.reasoning_ctx != nullptr) {
            param.reasoning_ctx->RecordVisit(
                id + offset_id, 1.0F + dist, param.reasoning_ctx->CurrentHop());
        }
        if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
            if (param.distance_threshold.has_value() &&
                (not std::isfinite(dist) ||
                 (not param.enable_reorder && 1.0F + dist > param.distance_threshold.value()))) {
                dist = 0.0F;
                return false;
            }
            if (heap.size() < n_candidate) {
                if (dist < 0.0F) {
                    if constexpr (type != InnerSearchType::PURE) {
                        if (not filter->CheckValid(id + offset_id)) {
                            if (param.reasoning_ctx != nullptr) {
                                param.reasoning_ctx->RecordFilterReject(id + offset_id);
                            }
                            dist = 0.0F;
                            return type == InnerSearchType::WITH_FILTER_LIMIT &&
                                   filter_callback_remaining != nullptr &&
                                   *filter_callback_remaining == 0;
                        }
                    }
                    heap.emplace(dist, id + offset_id);
                    cur_heap_top = heap.size() == n_candidate ? heap.top().first
                                                              : std::numeric_limits<float>::max();
                }
                dist = 0.0F;
                return type == InnerSearchType::WITH_FILTER_LIMIT &&
                       filter_callback_remaining != nullptr && *filter_callback_remaining == 0;
            }
        }
        if constexpr (type != InnerSearchType::PURE) {
            if (dist > cur_heap_top || not filter->CheckValid(id + offset_id)) {
                dist = 0.0F;
                return type == InnerSearchType::WITH_FILTER_LIMIT &&
                       filter_callback_remaining != nullptr && *filter_callback_remaining == 0;
            }
        } else {
            if (dist > cur_heap_top) {
                dist = 0.0F;
                return false;
            }
        }
        heap.emplace(dist, id + offset_id);
        if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
            if (heap.size() > n_candidate) {
                heap.pop();
            }
            cur_heap_top =
                heap.size() == n_candidate ? heap.top().first : std::numeric_limits<float>::max();
        }
        dist = 0.0F;
        return type == InnerSearchType::WITH_FILTER_LIMIT && filter_callback_remaining != nullptr &&
               *filter_callback_remaining == 0;
    };

    // Once the heap is full its cutoff can only decrease. Skip a batch only if
    // every distance is strictly worse, preserving scalar order for ties and NaNs.
    if constexpr (mode == InnerSearchMode::KNN_SEARCH && type == InnerSearchType::PURE) {
        if (param.reasoning_ctx == nullptr && not param.distance_threshold.has_value() &&
            n_candidate > 0) {
            constexpr uint32_t batch_size = 16;
            uint32_t i = 0;
            for (; i < dists_size && heap.size() < n_candidate; ++i) {
                process_doc(i);
            }
            for (; dists_size - i >= batch_size; i += batch_size) {
                float* p = dists + i;
                bool skip = true;
                for (uint32_t j = 0; j < batch_size; ++j) {
                    skip &= p[j] > cur_heap_top;
                }
                if (skip) {
                    std::fill_n(p, batch_size, 0.0F);
                } else {
                    for (uint32_t j = 0; j < batch_size; ++j) {
                        process_doc(i + j);
                    }
                }
            }
            for (; i < dists_size; ++i) {
                process_doc(i);
            }
            return false;
        }
    }
    for (uint32_t id = 0; id < dists_size; ++id) {
        if (process_doc(id)) {
            return true;
        }
    }
    return false;
}

template <typename IOTmpl>
bool
SkeletonDiskSindiTermDataCell<IOTmpl>::InsertHeapByDists(
    float* dists,
    uint32_t dists_size,
    MaxHeap& heap,
    const InnerSearchParam& param,
    uint32_t offset_id,
    InnerSearchMode mode,
    bool with_filter,
    const uint64_t* filter_callback_remaining) const {
    if (mode == InnerSearchMode::KNN_SEARCH) {
        if (with_filter) {
            if (filter_callback_remaining != nullptr) {
                return insert_heap_by_dists_impl<InnerSearchMode::KNN_SEARCH,
                                                 InnerSearchType::WITH_FILTER_LIMIT>(
                    dists, dists_size, heap, param, offset_id, filter_callback_remaining);
            }
            return insert_heap_by_dists_impl<InnerSearchMode::KNN_SEARCH,
                                             InnerSearchType::WITH_FILTER>(
                dists, dists_size, heap, param, offset_id, nullptr);
        }
        return insert_heap_by_dists_impl<InnerSearchMode::KNN_SEARCH, InnerSearchType::PURE>(
            dists, dists_size, heap, param, offset_id, nullptr);
    }
    if (with_filter) {
        if (filter_callback_remaining != nullptr) {
            return insert_heap_by_dists_impl<InnerSearchMode::RANGE_SEARCH,
                                             InnerSearchType::WITH_FILTER_LIMIT>(
                dists, dists_size, heap, param, offset_id, filter_callback_remaining);
        }
        return insert_heap_by_dists_impl<InnerSearchMode::RANGE_SEARCH,
                                         InnerSearchType::WITH_FILTER>(
            dists, dists_size, heap, param, offset_id, nullptr);
    }
    return insert_heap_by_dists_impl<InnerSearchMode::RANGE_SEARCH, InnerSearchType::PURE>(
        dists, dists_size, heap, param, offset_id, nullptr);
}

template <typename IOTmpl>
bool
SkeletonDiskSindiTermDataCell<IOTmpl>::InsertHeapByWindow(
    float* dists,
    uint32_t window_id,
    const SparseTermComputerPtr& computer,
    MaxHeap& heap,
    const InnerSearchParam& param,
    uint32_t offset_id,
    InnerSearchMode mode,
    bool with_filter,
    const SindiQueryContext& query_context,
    const uint64_t* filter_callback_remaining) const {
    (void)window_id;
    (void)computer;
    (void)query_context;
    uint32_t valid_size = 0;
    if (offset_id < total_count_) {
        valid_size =
            static_cast<uint32_t>(std::min<uint64_t>(window_size_, total_count_ - offset_id));
    }
    return this->InsertHeapByDists(
        dists, valid_size, heap, param, offset_id, mode, with_filter, filter_callback_remaining);
}

template <typename IOTmpl>
float
SkeletonDiskSindiTermDataCell<IOTmpl>::CalcDistanceByInnerId(
    const SparseTermComputerPtr& computer,
    uint32_t base_id,
    const QueryTermBuffers& query_term_buffers) const {
    std::shared_lock lock(layout_mutex_);
    if (not groups_.empty()) {
        CHECK_ARGUMENT(payloads_validated_,
                       "SINDI_V2 skeleton tail payloads have not been validated");
    }
    const uint32_t window_id = base_id / window_size_;
    const auto local_id = static_cast<uint16_t>(base_id % window_size_);
    if (window_id >= window_count_) {
        return 1.0F;
    }
    float ip = 0.0F;
    const uint64_t win_base = static_cast<uint64_t>(window_id) * term_dict_count_;
    std::vector<uint8_t> tmp;
    while (computer->HasNextTerm()) {
        const auto it = computer->NextTermIter();
        const uint32_t t = computer->GetTerm(it);
        if (t >= term_dict_count_) {
            continue;
        }
        const float qw = -computer->sorted_query_[it].second;
        // Check skeleton first
        bool found = false;
        const uint64_t cell = win_base + t;
        for (uint32_t k = skel_head_[cell]; k < skel_head_[cell + 1]; ++k) {
            if (skel_ids_[k] == local_id) {
                ip += qw * this->decode_sq8(skel_values_[k]);
                found = true;
                break;
            }
        }
        if (found || not payload_layout_.IsBound()) {
            continue;
        }
        const auto entry = query_term_buffers.find(t);
        if (entry != query_term_buffers.end()) {
            const auto& buf = entry->second;
            const auto [begin, count] = buf.GetPostingRange(window_id);
            for (uint32_t j = begin; j < begin + count; ++j) {
                if (buf.ids[j] == local_id) {
                    ip += qw * this->decode_sq8(buf.values[j]);
                    break;
                }
            }
            continue;
        }
        // Single-ID callers only need the tails of terms missing from the skeleton.
        const uint32_t gb = term_first_group_[t];
        const uint32_t ge = term_first_group_[t + 1];
        if (gb >= ge) {
            continue;
        }
        const uint64_t offset =
            static_cast<uint64_t>(groups_[gb].page) * sindi_skeleton_utils::kSkeletonPageSize;
        const uint64_t len = static_cast<uint64_t>(group_cum_pages_[ge - 1]) *
                             sindi_skeleton_utils::kSkeletonPageSize;
        tmp.resize(len);
        if (not payload_layout_.Read(offset, len, tmp.data())) {
            continue;
        }
        uint64_t off_in_req = 0;
        for (uint32_t g = gb; g < ge && not found; ++g) {
            const uint8_t* ptr = tmp.data() + off_in_req;
            const uint8_t* end = ptr + groups_[g].bytes;
            while (ptr < end) {
                const uint32_t w = decode_le<uint32_t>(ptr);
                const uint16_t cnt = decode_le<uint16_t>(ptr + 4);
                ptr += 6;
                if (w == window_id) {
                    const uint8_t* vals_ptr = ptr + static_cast<uint64_t>(cnt) * 2ULL;
                    for (uint16_t j = 0; j < cnt; ++j) {
                        const uint16_t lid =
                            decode_le<uint16_t>(ptr + static_cast<size_t>(j) * sizeof(uint16_t));
                        if (lid == local_id) {
                            ip += qw * this->decode_sq8(vals_ptr[j]);
                            found = true;
                            break;
                        }
                    }
                    if (found) {
                        break;
                    }
                }
                ptr += tail_run_payload_bytes(cnt);
            }
            off_in_req += static_cast<uint64_t>(groups_[g].pages_4k) *
                          sindi_skeleton_utils::kSkeletonPageSize;
        }
    }
    computer->ResetTerm();
    return 1.0F - ip;
}

template <typename IOTmpl>
void
SkeletonDiskSindiTermDataCell<IOTmpl>::GetSparseVector(uint32_t inner_id,
                                                       SparseVector* data,
                                                       Allocator* specified_allocator) const {
    Allocator* alloc = specified_allocator != nullptr ? specified_allocator : allocator_;
    std::shared_lock lock(layout_mutex_);
    if (not groups_.empty()) {
        CHECK_ARGUMENT(payloads_validated_,
                       "SINDI_V2 skeleton tail payloads have not been validated");
    }
    const uint32_t window_id = inner_id / window_size_;
    const auto local_id = static_cast<uint16_t>(inner_id % window_size_);
    Vector<uint32_t> ids(alloc);
    Vector<float> vals(alloc);
    if (window_id < window_count_) {
        const uint64_t win_base = static_cast<uint64_t>(window_id) * term_dict_count_;
        std::vector<uint8_t> tmp;
        for (uint32_t t = 0; t < term_dict_count_; ++t) {
            bool found = false;
            const uint64_t cell = win_base + t;
            for (uint32_t k = skel_head_[cell]; k < skel_head_[cell + 1]; ++k) {
                if (skel_ids_[k] == local_id) {
                    ids.push_back(t);
                    vals.push_back(this->decode_sq8(skel_values_[k]));
                    found = true;
                    break;
                }
            }
            if (found || not payload_layout_.IsBound()) {
                continue;
            }
            const uint32_t gb = term_first_group_[t];
            const uint32_t ge = term_first_group_[t + 1];
            if (gb >= ge) {
                continue;
            }
            const uint64_t offset =
                static_cast<uint64_t>(groups_[gb].page) * sindi_skeleton_utils::kSkeletonPageSize;
            const uint64_t len = static_cast<uint64_t>(group_cum_pages_[ge - 1]) *
                                 sindi_skeleton_utils::kSkeletonPageSize;
            tmp.resize(len);
            if (not payload_layout_.Read(offset, len, tmp.data())) {
                continue;
            }
            uint64_t off_in_req = 0;
            for (uint32_t g = gb; g < ge && not found; ++g) {
                const uint8_t* ptr = tmp.data() + off_in_req;
                const uint8_t* end = ptr + groups_[g].bytes;
                while (ptr < end) {
                    const uint32_t w = decode_le<uint32_t>(ptr);
                    const uint16_t cnt = decode_le<uint16_t>(ptr + 4);
                    ptr += 6;
                    if (w == window_id) {
                        const uint8_t* vals_ptr = ptr + static_cast<uint64_t>(cnt) * 2ULL;
                        for (uint16_t j = 0; j < cnt; ++j) {
                            const uint16_t lid = decode_le<uint16_t>(ptr + static_cast<size_t>(j) *
                                                                               sizeof(uint16_t));
                            if (lid == local_id) {
                                ids.push_back(t);
                                vals.push_back(this->decode_sq8(vals_ptr[j]));
                                found = true;
                                break;
                            }
                        }
                        if (found) {
                            break;
                        }
                    }
                    ptr += tail_run_payload_bytes(cnt);
                }
                off_in_req += static_cast<uint64_t>(groups_[g].pages_4k) *
                              sindi_skeleton_utils::kSkeletonPageSize;
            }
        }
    }
    data->len_ = ids.size();
    if (data->len_ == 0) {
        data->ids_ = nullptr;
        data->vals_ = nullptr;
        return;
    }
    data->ids_ = static_cast<uint32_t*>(alloc->Allocate(sizeof(uint32_t) * data->len_));
    data->vals_ = static_cast<float*>(alloc->Allocate(sizeof(float) * data->len_));
    std::memcpy(data->ids_, ids.data(), data->len_ * sizeof(uint32_t));
    std::memcpy(data->vals_, vals.data(), data->len_ * sizeof(float));
}

template <typename IOTmpl>
uint64_t
SkeletonDiskSindiTermDataCell<IOTmpl>::GetMemoryUsage() const {
    std::shared_lock lock(layout_mutex_);
    uint64_t mem = sizeof(SkeletonDiskSindiTermDataCell<IOTmpl>);
    mem += skel_head_.size() * sizeof(uint32_t);
    mem += skel_ids_.size() * sizeof(uint16_t);
    mem += skel_values_.size() * sizeof(uint8_t);
    mem += term_first_group_.size() * sizeof(uint32_t);
    mem += groups_.size() * sizeof(TailPageGroup);
    mem += group_peaks_.size() * sizeof(float);
    mem += group_cum_pages_.size() * sizeof(uint32_t);
    return mem;
}

template class SkeletonDiskSindiTermDataCell<BufferIO>;
template class SkeletonDiskSindiTermDataCell<MMapIO>;
template class SkeletonDiskSindiTermDataCell<ReaderIO>;
#if HAVE_LIBAIO
template class SkeletonDiskSindiTermDataCell<AsyncIO>;
#endif

}  // namespace vsag
