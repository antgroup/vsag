// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <list>
#include <unordered_map>

#include "vsag/person_agent.h"

namespace vsag::agent {

void
check_text(const std::string& text);
void
check_id(const std::string& id);
void
check_vector(const std::vector<float>& values);
std::string
new_id();
std::string
canonical_metadata(const std::string& metadata);

struct Row {
    AgentMemory info;
    std::vector<float> vector;
};

using RowPtr = std::shared_ptr<const Row>;
using View = std::vector<RowPtr>;

// Copy only references while holding the foreground lock. Rows are never edited in place.
struct Checkpoint {
    std::string successor;
    std::string digest;
    uint64_t dim;
    View rows;
};

struct Publication {
    uint64_t position;
    std::string previous;
    std::vector<std::string> segments;
};

class ManifestConflict : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The caller serializes access except for Publish and Retire, which use detached views.
class Journal {
public:
    Journal(std::shared_ptr<AgentStore> storage, PersonAgentOptions config);
    void
    Refresh();
    void
    Commit(const View& changes, const std::string& deleted = {});
    std::optional<Checkpoint>
    Seal(bool force);
    std::optional<Publication>
    Prepare(const Checkpoint& view) const;
    std::string
    Publish(const Checkpoint& view, const Publication& publication) const;
    void
    Published(const Publication& publication, const std::string& key);
    void
    Failed(const Publication& publication, bool conflict);
    void
    Retire(const Publication& publication) const;
    RowPtr
    Find(const std::string& id) const;
    View
    Capture() const;

    const std::shared_ptr<AgentStore> store;
    const PersonAgentOptions options;
    const std::string scope;
    std::string digest;
    uint64_t dim{0};
    std::list<RowPtr> rows;

private:
    void
    apply(const std::string& id, const RowPtr& row);
    void
    restore(bool require_new);
    bool
    replay();
    void
    switch_segment(std::string next, std::string hash, uint64_t offset);
    void
    rotate();

    const std::string first_;
    const std::string manifest_;
    std::unordered_map<std::string, std::list<RowPtr>::iterator> by_id_;
    std::string key_;
    uint64_t position_{0};
    uint64_t count_{0};
    std::vector<std::string> closed_;
    uint64_t scheduled_{0};
    std::string snapshot_;
    uint64_t end_{0};
    bool reload_{false};
};

}  // namespace vsag::agent
