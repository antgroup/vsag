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

#pragma once

#include <array>

#include "uhg_legal_alpha.h"

namespace vsag::uhg_detail {

// The cut is L/(L+R), where L and R are nonnegative exact differences of the
// supplied binary64 values. Keeping the operands preserves non-dyadic roots.
struct RngCut {
    double left_hi, left_lo, right_hi, right_lo;
};

// Atom 2*i is the point cuts[i]; atom 2*i+1 is (cuts[i], cuts[i+1]).
struct RngSpan {
    uint32_t first, last;  // inclusive atom indices
};

struct RngEdge {
    uint32_t node;
    std::vector<RngSpan> spans;
};

struct RngRow {
    std::vector<RngCut> cuts;
    std::vector<RngEdge> edges;
};

bool
ValidRngCut(const RngCut& cut);

int
CompareRngCuts(const RngCut& a, const RngCut& b);

uint32_t
LocateRngCell(const std::vector<RngCut>& cuts, double alpha);

uint32_t
LocateRngCell(const std::vector<RngCut>& cuts, const RngCut& alpha);

bool
RngEdgeActive(const std::vector<RngSpan>& spans, uint32_t cell);

// PairDistance is symmetric and takes internal node IDs. Candidate labels only
// break distance ties; equally distant candidates cannot occlude one another.
RngRow
BuildExactRngRow(const std::vector<BuildCandidate>& candidates, const PairDistance& distance);

constexpr uint32_t kGridRngSteps = 20;
constexpr uint32_t kGridRngAll = (uint32_t{1} << (kGridRngSteps + 1)) - 1;
constexpr uint32_t kGridCng8Slots = 8;

struct GridRngEdge {
    uint32_t node;
    uint32_t mask;  // bit k selects the neighbor at alpha = k / (slots - 1)
};

using GridRngRow = std::vector<GridRngEdge>;

// The input is a frozen dual-guide pool per center. Add at most budget new
// reverse proposals per row. No proposal becomes an edge without RNG pruning.
void
ExpandGridCandidates(std::vector<std::vector<uint32_t>>& rows, uint64_t budget);

uint32_t
GridRngSlot(double alpha, uint32_t slots = kGridRngSteps + 1);

// Decimal r thresholds use integer millionths so the fallback predicate can
// compare weighted distances exactly. Coefficient masks exist only during build.
constexpr uint32_t kCngScale = 1000000;
struct GridCngOptions {
    std::vector<uint32_t> alpha_r_ppm{1000000, 1010000, 1020000, 1050000, 1100000};
    double tau{0};
    uint32_t target_degree{18};
    std::vector<uint32_t> by_slot_ppm;
    uint32_t alpha_slots{kGridRngSteps + 1};

    bool
    IsValid() const;

    bool
    operator==(const GridCngOptions& other) const;
};

// Only the first alpha_slots entries describe the configured grid.
using GridCngChoices = std::array<uint32_t, kGridRngSteps + 1>;

GridRngRow
BuildGridRngRow(const std::vector<BuildCandidate>& candidates,
                const PairDistance& distance,
                uint32_t candidates_per_alpha = 0,
                const GridCngOptions* cng = nullptr,
                GridCngChoices* chosen = nullptr);

}  // namespace vsag::uhg_detail
