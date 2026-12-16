#pragma once

#include "ClothScenes.h"
#include "ClothTypes.h"
#include "SparseLinear.h"

#include <vector>

namespace cloth {

// Paper convention (Section 3.2.1, Algorithm 2):
//   level = 0 : coarsest resolution
//   level = L : finest resolution (L = numLevels)
struct HierarchyLevel {
    int level = 0; // 0 = coarsest, L = finest
    int nSeg = 20;
    ClothState state;

    // P_L^l: maps this level l -> finest level L
    ProlongationMatrix pToFinest;

    // P_{l+1}^l: maps this level l -> next finer level l+1 (empty at finest level L)
    ProlongationMatrix pToNextFiner;

    // Pre-allocated 3x3 block-CSR matrix for Newton & sensitivity solves at this level.
    BlockCSRMatrix hessian;

    // Stored trajectory {x_l^0, ..., x_l^T} for velocity prolongation and Phase 3 inverse pass.
    std::vector<std::vector<Vec3>> trajectory;
};

struct ProgressiveRolloutStats {
    int finestLevel = 0; // L
    int numSteps = 0;
    std::vector<int> newtonItersByLevel; // indexed 0 (coarsest) .. L (finest)
    std::vector<int> pcgItersByLevel;
    std::vector<int> vertexCountByLevel;
    double elapsedMs = 0.0;
};

class ProgressiveHierarchy {
public:
    static int maxSupportedLevels(int nSeg);

    // Builds bilinear grid prolongation between a coarse grid (segsCoarse) and fine grid (segsFine).
    static ProlongationMatrix buildBilinearGridProlongation(int segsCoarse, int segsFine);

    // Builds levels 0 (coarsest) through L (finest) from `finestState`.
    void build(const ClothState& finestState, int requestedLevels);

    // Copies runtime physical/material/wind/solver parameters from `src` to every level
    // while preserving each level's mesh topology and nodal masses.
    void syncParamsFromFinest(const ClothState& src);

    // Resets kinematics (positions, prevPositions, velocities, tildeX, elapsedTime) across all levels.
    void resetKinematics();

    int levelCount() const { return static_cast<int>(levels_.size()); }
    int finestLevelIndex() const { return levelCount() > 0 ? levelCount() - 1 : 0; }

    HierarchyLevel& level(int l) { return levels_[l]; }
    const HierarchyLevel& level(int l) const { return levels_[l]; }

    HierarchyLevel& finestLevel() { return levels_[finestLevelIndex()]; }
    const HierarchyLevel& finestLevel() const { return levels_[finestLevelIndex()]; }

    BlockCSRMatrix& finestProxyHessian() { return finestProxyHessian_; }
    const BlockCSRMatrix& finestProxyHessian() const { return finestProxyHessian_; }

private:
    std::vector<HierarchyLevel> levels_;
    BlockCSRMatrix finestProxyHessian_;
};

} // namespace cloth
