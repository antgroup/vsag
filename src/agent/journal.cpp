// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "journal.h"

#include <openssl/rand.h>

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string_view>

#include "encoding.h"

namespace vsag::agent {
namespace {

using Json = nlohmann::json;
constexpr uint64_t POINTER_SIZE = 65;
constexpr auto RETIRED = "compacted\n";

// Python preserves arbitrarily large integers. The JSON parser promotes an
// overflowing integer to double. Check integer tokens before re-encoding a record
// so compaction cannot silently round metadata (e.g. a large external ID).
Json
parse_record(const std::string& data) {
    bool check_numbers = false;
    auto parsed = Json::parse(data, [&](int, Json::parse_event_t, Json& value) {
        if (value.is_number_float()) {
            const double number = value.get<double>();
            check_numbers |= number >= 0x1p64 || number <= -0x1p63;
        }
        return true;
    });
    if (!check_numbers) {
        return parsed;
    }
    // Only inspect the already validated JSON on the rare overflow path.
    bool quoted = false;
    for (uint64_t i = 0; i < data.size(); ++i) {
        if (quoted && data[i] == '\\') {
            ++i;
        } else if (data[i] == '"') {
            quoted = !quoted;
        } else if (!quoted && (data[i] == '-' || (data[i] >= '0' && data[i] <= '9'))) {
            const auto end = data.find_first_not_of("0123456789.-+Ee", i);
            const auto token = std::string_view(data).substr(i, end - i);
            if (token.find_first_of(".eE") == std::string_view::npos) {
                const auto* first = token.data();
                const auto* last = first + token.size();
                int64_t negative = 0;
                uint64_t positive = 0;
                const auto result = token.front() == '-' ? std::from_chars(first, last, negative)
                                                         : std::from_chars(first, last, positive);
                if (result.ec != std::errc{}) {
                    throw std::invalid_argument("Store integers outside 64-bit range as strings");
                }
            }
            i += token.size() - 1;
        }
    }
    return parsed;
}

void
require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool
is_hex(const std::string& value, uint64_t length) {
    return value.size() == length &&
           value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

std::string
decode_digest(const std::string& value) {
    require(is_hex(value, 64), "Invalid snapshot digest");
    std::string result;
    constexpr std::string_view digits{"0123456789abcdef"};
    for (uint64_t i = 0; i < value.size(); i += 2) {
        result.push_back(static_cast<char>(digits.find(value[i]) * 16 + digits.find(value[i + 1])));
    }
    return result;
}

std::string
segment_header(const std::string& digest) {
    return "VSAGLOG2 " + Hex(digest) + "\n";
}

std::string
segment(const std::string& scope, const std::string& name) {
    require(is_hex(name, 32), "Invalid journal segment name");
    return scope + "/segments/" + name;
}

// The Python journal stores IEEE-754 float32 in little-endian byte order.
void
convert_byte_order(char* data, uint64_t length) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const uint16_t marker = 1;
    if (*reinterpret_cast<const unsigned char*>(&marker) == 0) {
        for (uint64_t i = 0; i < length; i += sizeof(float)) {
            std::reverse(data + i, data + i + sizeof(float));
        }
    }
}

std::string
encode_vector(const std::vector<float>& values) {
    const auto length = values.size() * sizeof(float);
    require(length < INT_MAX / 2, "Vector too large");
    std::string bytes(reinterpret_cast<const char*>(values.data()), length);
    convert_byte_order(bytes.data(), length);
    std::string result(4 * ((length + 2) / 3) + 1, '\0');
    const int size = EVP_EncodeBlock(reinterpret_cast<unsigned char*>(result.data()),
                                     reinterpret_cast<const unsigned char*>(bytes.data()),
                                     static_cast<int>(length));
    require(size > 0, "Failed to encode vector");
    result.resize(size);
    return result;
}

std::vector<float>
decode_vector(const std::string& data, uint64_t dim) {
    require(!data.empty() && data.size() % 4 == 0 && data.size() <= INT_MAX, "Invalid vector");
    const auto padding = data.back() == '=' ? (data[data.size() - 2] == '=' ? 2 : 1) : 0;
    const auto length = data.size() / 4 * 3 - padding;
    require(length % sizeof(float) == 0 && (dim == 0 || length / sizeof(float) == dim) &&
                data.find_first_not_of(
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") >=
                    data.size() - padding,
            "Invalid vector encoding or dimension");
    std::string bytes(length + padding, '\0');
    const int decoded = EVP_DecodeBlock(reinterpret_cast<unsigned char*>(bytes.data()),
                                        reinterpret_cast<const unsigned char*>(data.data()),
                                        static_cast<int>(data.size()));
    require(decoded == static_cast<int>(bytes.size()), "Invalid vector data");
    convert_byte_order(bytes.data(), length);
    std::vector<float> values(length / sizeof(float));
    std::memcpy(values.data(), bytes.data(), length);
    check_vector(values);
    return values;
}

Json
dump(const Row& row) {
    const auto& info = row.info;
    Json fields = {{"id", info.id},
                   {"text", info.text ? Json(*info.text) : Json(nullptr)},
                   {"metadata", Json::parse(info.metadata)},
                   {"created_at", info.created_at},
                   {"updated_at", info.updated_at}};
    return {{"info", std::move(fields)}, {"vector", encode_vector(row.vector)}};
}

RowPtr
load(const Json& item, uint64_t dim) {
    const auto& fields = item.at("info");
    auto row = std::make_shared<Row>();
    auto& info = row->info;
    info.id = fields.at("id").get<std::string>();
    check_id(info.id);
    if (!fields.at("text").is_null()) {
        info.text = fields.at("text").get<std::string>();
    }
    require(fields.at("metadata").is_object(), "Invalid journal metadata");
    info.metadata = fields.at("metadata").dump();
    info.created_at = fields.at("created_at").get<std::string>();
    info.updated_at = fields.at("updated_at").get<std::string>();
    row->vector = decode_vector(item.at("vector").get_ref<const std::string&>(), dim);
    return row;
}

std::string
line(const Json& event, std::string& digest) {
    auto payload = event.dump();
    digest = Sha256(digest + payload);
    return Hex(digest) + " " + payload + "\n";
}

// A retry can encounter its own committed bytes after the append response was lost.
// Only an exact match at the original offset is sufficient, including every row.
void
append_confirmed(AgentStore& store,
                 const std::string& key,
                 uint64_t offset,
                 const std::string& payload,
                 bool manifest = false) {
    try {
        store.Append(key, offset, payload);
    } catch (...) {
        std::optional<std::string> tail;
        try {
            tail = store.Get(key, offset);
        } catch (const AgentInvalidOffset&) {
            tail.reset();
        }
        if (tail && tail->size() >= payload.size() &&
            std::equal(payload.begin(), payload.end(), tail->begin())) {
            return;
        }
        if (manifest && tail && tail->size() >= POINTER_SIZE) {
            throw ManifestConflict("Another writer published an OSS snapshot");
        }
        throw;
    }
}
}  // namespace

void
check_text(const std::string& text) {
    if (text.find_first_not_of(" \t\n\r\v\f") == std::string::npos) {
        throw std::invalid_argument("Expected non-empty text");
    }
    try {
        (void)Json(text).dump();
    } catch (const Json::exception&) {
        throw std::invalid_argument("Expected UTF-8 text");
    }
}

void
check_id(const std::string& id) {
    constexpr auto allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    if (id.empty() || id.size() > 128 || id.find_first_not_of(allowed) != std::string::npos) {
        throw std::invalid_argument("Invalid memory ID");
    }
}

void
check_vector(const std::vector<float>& values) {
    float norm = 0;
    for (float value : values) {
        norm += value * value;
    }
    if (!std::isfinite(norm) || norm <= 0) {
        throw std::invalid_argument("Vector must have finite nonzero float32 norm");
    }
}

std::string
new_id() {
    std::string bytes(16, '\0');
    require(RAND_bytes(reinterpret_cast<unsigned char*>(bytes.data()), 16) == 1,
            "Failed to generate ID");
    return Hex(bytes);
}

std::string
canonical_metadata(const std::string& metadata) {
    try {
        const auto value = parse_record(metadata);
        if (value.is_object()) {
            return value.dump();
        }
    } catch (const Json::exception&) {
        throw std::invalid_argument("Invalid JSON metadata");
    }
    throw std::invalid_argument("Expected a JSON object");
}

Journal::Journal(std::shared_ptr<AgentStore> storage, PersonAgentOptions config)
    : store(std::move(storage)),
      options(std::move(config)),
      scope(Hex(Sha256(Json::array({options.user_id, options.agent_id}).dump()))),
      digest(decode_digest(scope)),
      first_(scope + "/events"),
      manifest_(scope + "/manifest"),
      key_(first_) {
    if (!store || options.segment_events == 0 || options.segment_bytes == 0 ||
        options.compact_after_segments == 0) {
        throw std::invalid_argument("Expected a store and positive journal thresholds");
    }
    check_text(options.user_id);
    check_text(options.agent_id);
    check_text(options.model);
}

RowPtr
Journal::Find(const std::string& id) const {
    auto it = by_id_.find(id);
    return it == by_id_.end() ? nullptr : *it->second;
}

View
Journal::Capture() const {
    return {rows.begin(), rows.end()};
}

void
Journal::apply(const std::string& id, const RowPtr& row) {
    auto it = by_id_.find(id);
    if (it != by_id_.end()) {
        rows.erase(it->second);
        by_id_.erase(it);
    }
    if (row) {
        dim = row->vector.size();
        rows.push_back(row);
        by_id_.emplace(id, std::prev(rows.end()));
    }
    ++count_;
}

void
Journal::Commit(const View& changes, const std::string& deleted) {
    std::string next = digest;
    std::string data;
    for (const auto& row : changes) {
        auto event = dump(*row);
        event.update({{"v", 1}, {"model", options.model}, {"op", "upsert"}, {"id", row->info.id}});
        data += line(event, next);
    }
    if (!deleted.empty()) {
        data += line({{"v", 1}, {"model", options.model}, {"op", "delete"}, {"id", deleted}}, next);
    }
    append_confirmed(*store, key_, position_, data);
    for (const auto& row : changes) {
        apply(row->info.id, row);
    }
    if (!deleted.empty()) {
        apply(deleted, nullptr);
    }
    digest = std::move(next);
    position_ += data.size();
}

void
Journal::restore(bool require_new) {
    const auto pointer = store->Tail(manifest_, POINTER_SIZE);
    if (!pointer && !require_new && end_ == 0) {
        return;
    }
    if (!pointer || pointer->second <= end_) {
        throw std::runtime_error("OSS journal disappeared or shrank");
    }
    const auto& line = pointer->first;
    const auto end = pointer->second;
    require(end % POINTER_SIZE == 0 && line.size() == POINTER_SIZE && line.back() == '\n' &&
                is_hex(line.substr(0, 64), 64),
            "Invalid OSS manifest");
    auto name = line.substr(0, 64);
    auto key = scope + "/snapshots/" + name;
    auto data = store->Get(key);
    if (!data) {
        throw AgentInvalidOffset("Snapshot retired during recovery");
    }
    require(Hex(Sha256(*data)) == name, "Invalid OSS snapshot checksum");

    std::istringstream stream(*data);
    std::string entry;
    std::getline(stream, entry);
    auto meta = Json::parse(entry);
    require(meta.at("v") == 1 && meta.at("scope") == scope && meta.at("end") == end &&
                meta.at("model") == options.model && meta.at("dim").is_number_unsigned() &&
                meta.at("dim") > 0,
            "Invalid OSS snapshot or model mismatch");
    auto next = segment(scope, meta.at("next"));
    auto hash = decode_digest(meta.at("digest"));
    auto dimension = meta.at("dim").get<uint64_t>();
    decltype(rows) restored;
    decltype(by_id_) ids;
    while (std::getline(stream, entry)) {
        auto row = load(parse_record(entry), dimension);
        restored.push_back(row);
        require(ids.emplace(row->info.id, std::prev(restored.end())).second,
                "Duplicate ID in snapshot");
    }
    require(meta.at("count") == restored.size(), "Invalid snapshot count");
    rows.swap(restored);
    by_id_.swap(ids);
    dim = dimension;
    digest = std::move(hash);
    key_ = std::move(next);
    end_ = end;
    snapshot_ = std::move(key);
    closed_.clear();
    scheduled_ = 0;
    position_ = count_ = 0;
    reload_ = false;
}

void
Journal::Refresh() {
    // A racing publisher can retire the snapshot or a segment between two GETs.
    for (int attempt = 0; attempt < 3; ++attempt) {
        try {
            if (reload_ || (key_ == first_ && position_ == 0)) {
                restore(reload_);
            }
            while (replay()) {
            }
            return;
        } catch (const AgentInvalidOffset&) {
            reload_ = true;
        }
    }
    throw std::runtime_error("OSS journal disappeared during recovery");
}

bool
Journal::replay() {
    if (position_ != 0) {
        auto size = store->Size(key_);
        if (!size || *size < position_) {
            throw AgentInvalidOffset("segment retired during recovery");
        }
        if (*size == position_) {
            return false;
        }
    }
    const auto data = store->Get(key_, position_);
    if (!data && key_ == first_ && position_ == 0) {
        return false;
    }
    if (!data || *data == RETIRED) {
        throw AgentInvalidOffset("segment retired during recovery");
    }
    require(!data->empty() && data->back() == '\n', "Incomplete journal data");
    uint64_t cursor = 0;
    if (position_ == 0 && key_ != first_) {
        const auto header = segment_header(digest);
        require(data->size() >= header.size() &&
                    std::equal(header.begin(), header.end(), data->begin()),
                "Invalid segment header");
        cursor = position_ = header.size();
    }
    while (cursor < data->size()) {
        const auto end = data->find('\n', cursor);
        const auto length = end - cursor + 1;
        require(length > 66 && data->at(cursor + 64) == ' ', "Invalid journal line");
        const auto payload = data->substr(cursor + 65, length - 66);
        auto hash = Sha256(digest + payload);
        require(data->compare(cursor, 64, Hex(hash)) == 0, "Invalid journal checksum or order");
        const auto event = parse_record(payload);
        require(event.at("model") == options.model, "Persisted embedding model differs");
        if (event.at("v") == 2 && event.at("op") == "seal") {
            require(count_ != 0 && end + 1 == data->size(), "Misplaced segment seal");
            switch_segment(segment(scope, event.at("next")), std::move(hash), 0);
            return true;
        }
        require(event.at("v") == 1, "Unsupported journal version");
        auto id = event.at("id").get<std::string>();
        RowPtr row;
        if (event.at("op") == "upsert") {
            row = load(event, dim);
            require(row->info.id == id, "Inconsistent memory ID");
        } else {
            require(event.at("op") == "delete" && Find(id), "Invalid journal operation");
        }
        apply(id, row);
        position_ += length;
        digest = std::move(hash);
        cursor = end + 1;
    }
    return false;
}

void
Journal::switch_segment(std::string next, std::string hash, uint64_t offset) {
    closed_.push_back(key_);
    key_ = std::move(next);
    digest = std::move(hash);
    position_ = offset;
    count_ = 0;
}

void
Journal::rotate() {
    auto name = new_id();
    auto next = segment(scope, name);
    auto hash = digest;
    const auto seal =
        line({{"v", 2}, {"model", options.model}, {"op", "seal"}, {"next", name}}, hash);
    // Initialize the successor before making it reachable. Never remove it after
    // an ambiguous seal, since another writer may already be appending there.
    const auto header = segment_header(hash);
    append_confirmed(*store, next, 0, header);
    append_confirmed(*store, key_, position_, seal);
    switch_segment(std::move(next), std::move(hash), header.size());
}

std::optional<Checkpoint>
Journal::Seal(bool force) {
    if (!force && count_ < options.segment_events && position_ < options.segment_bytes) {
        return std::nullopt;
    }
    if (count_ != 0) {
        rotate();
    }
    if (closed_.empty() ||
        (!force && closed_.size() - scheduled_ < options.compact_after_segments)) {
        return std::nullopt;
    }
    Checkpoint view{key_, digest, dim, Capture()};
    scheduled_ = closed_.size();
    return view;
}

std::optional<Publication>
Journal::Prepare(const Checkpoint& view) const {
    // Earlier publications may have advanced the manifest while this view waited.
    const auto end = std::find(closed_.begin(), closed_.end(), view.successor);
    if (reload_ || end == closed_.begin() || (end == closed_.end() && view.successor != key_)) {
        return std::nullopt;
    }
    return Publication{end_, snapshot_, {closed_.begin(), end}};
}

std::string
Journal::Publish(const Checkpoint& view, const Publication& publication) const {
    const Json meta = {{"v", 1},
                       {"scope", scope},
                       {"model", options.model},
                       {"dim", view.dim},
                       {"digest", Hex(view.digest)},
                       {"count", view.rows.size()},
                       {"end", publication.position + POINTER_SIZE},
                       {"next", view.successor.substr(view.successor.rfind('/') + 1)}};
    auto data = meta.dump() + '\n';
    for (const auto& row : view.rows) {
        data += dump(*row).dump() + '\n';
    }
    const auto name = Hex(Sha256(data));
    auto key = scope + "/snapshots/" + name;
    store->Put(key, data);
    require(store->Get(key) == data, "OSS snapshot verification failed");
    append_confirmed(*store, manifest_, publication.position, name + "\n", true);
    return key;
}

void
Journal::Failed(const Publication& publication, bool conflict) {
    if (publication.position == end_) {
        reload_ = conflict;
        if (scheduled_ == publication.segments.size()) {
            scheduled_ = 0;
        }
    }
}

void
Journal::Published(const Publication& publication, const std::string& key) {
    // Keep foreground changes that arrived after the checkpoint boundary.
    if (publication.position == end_) {
        snapshot_ = key;
        end_ += POINTER_SIZE;
        scheduled_ -= std::min<uint64_t>(scheduled_, publication.segments.size());
        closed_.erase(closed_.begin(),
                      closed_.begin() + static_cast<std::ptrdiff_t>(publication.segments.size()));
    }
}

void
Journal::Retire(const Publication& publication) const {
    for (const auto& key : publication.segments) {
        if (key == first_) {
            // Fence a stale client that still expects to create the first segment.
            store->Put(key, RETIRED);
        } else {
            store->Delete(key);
        }
    }
    if (!publication.previous.empty()) {
        store->Delete(publication.previous);
    }
}

}  // namespace vsag::agent
