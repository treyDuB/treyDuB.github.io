#include "ProgressiveHierarchy.h"

#include <algorithm>

namespace cloth {

namespace {

void copyRuntimeParams(const ClothState& src, ClothState& dst) {
    dst.membraneStretch = src.membraneStretch;
    dst.membraneCompress = src.membraneCompress;
    dst.bendingStiffness = src.bendingStiffness;
    dst.nuBending = src.nuBending;
    dst.gravity = src.gravity;
    dst.windType = src.windType;
    dst.windDir = src.windDir;
    dst.windOmega = src.windOmega;
    dst.windPhi = src.windPhi;
    dst.dt = src.dt;
    dst.newtonTol = src.newtonTol;
    dst.maxNewtonIters = src.maxNewtonIters;
    dst.pcgTol = src.pcgTol;
    dst.maxPcgIters = src.maxPcgIters;

    dst.hasFloor = src.hasFloor;
    dst.floorY = src.floorY;
    dst.dHat = src.dHat;
    dst.selfDHat = src.selfDHat;
    dst.kappa = src.kappa;
    dst.muFriction = src.muFriction;
    dst.epsVFriction = src.epsVFriction;
    dst.enableSelfCollision = src.enableSelfCollision;
    dst.cube = src.cube;
    dst.initialVelocity = src.initialVelocity;
    dst.initVelocities.assign(dst.numVertices, src.initialVelocity);
    dst.targetAngleDeg = src.targetAngleDeg;
    dst.twistRate = src.twistRate;
    dst.twistMaxAngle = src.twistMaxAngle;
    dst.twistCenterY = src.twistCenterY;
}

} // namespace

int ProgressiveHierarchy::maxSupportedLevels(int nSeg) {
    int levels = 0;
    int seg = nSeg;
    while (seg >= 4 && (seg % 2) == 0) {
        seg /= 2;
        ++levels;
    }
    return levels;
}

ProlongationMatrix ProgressiveHierarchy::buildBilinearGridProlongation(int segsCoarse, int segsFine) {
    ProlongationMatrix P;
    P.numCoarseNodes = (segsCoarse + 1) * (segsCoarse + 1);
    P.numFineNodes = (segsFine + 1) * (segsFine + 1);
    if (segsCoarse <= 0 || segsFine < segsCoarse || (segsFine % segsCoarse) != 0) {
        P.buildLookup();
        return P;
    }

    const int stride = segsFine / segsCoarse;
    const int coarseVerts1D = segsCoarse + 1;
    P.triplets.reserve(static_cast<size_t>(P.numFineNodes) * 4);

    for (int J = 0; J <= segsFine; ++J) {
        for (int I = 0; I <= segsFine; ++I) {
            const int fine = J * (segsFine + 1) + I;
            const int ci = I / stride;
            const int cj = J / stride;
            const int ri = I % stride;
            const int rj = J % stride;
            const double u = static_cast<double>(ri) / static_cast<double>(stride);
            const double v = static_cast<double>(rj) / static_cast<double>(stride);

            auto add = [&](int ii, int jj, double w) {
                const int coarse = jj * coarseVerts1D + ii;
                P.triplets.push_back(ProlongationMatrix::Triplet{coarse, fine, w});
            };

            if (ri == 0 && rj == 0) {
                add(ci, cj, 1.0);
            } else if (ri == 0) {
                add(ci, cj, 1.0 - v);
                add(ci, cj + 1, v);
            } else if (rj == 0) {
                add(ci, cj, 1.0 - u);
                add(ci + 1, cj, u);
            } else {
                add(ci, cj, (1.0 - u) * (1.0 - v));
                add(ci + 1, cj, u * (1.0 - v));
                add(ci, cj + 1, (1.0 - u) * v);
                add(ci + 1, cj + 1, u * v);
            }
        }
    }

    P.buildLookup();
    return P;
}

void ProgressiveHierarchy::build(const ClothState& finestState, int requestedLevels) {
    const int maxL = maxSupportedLevels(finestState.nSeg);
    const int L = std::clamp(requestedLevels, 0, maxL);

    levels_.clear();
    levels_.resize(L + 1);

    // Pre-allocate finest proxy Hessian sparsity (edges + hinge opposite couplings).
    finestProxyHessian_.initSparsity(finestState.numVertices, buildHessianCouplings(finestState));

    // Paper numbering: l = 0 (coarsest) ... l = L (finest)
    for (int l = 0; l <= L; ++l) {
        HierarchyLevel& lvl = levels_[l];
        lvl.level = l;
        const int coarsenShift = L - l;
        lvl.nSeg = finestState.nSeg / (1 << coarsenShift);

        if (l == L) {
            lvl.state = finestState;
            lvl.pToFinest = buildBilinearGridProlongation(lvl.nSeg, finestState.nSeg);
            lvl.hessian.initSparsity(lvl.state.numVertices, buildHessianCouplings(lvl.state));
        } else {
            buildScene(finestState.sceneId, lvl.state, lvl.nSeg);
            lvl.state.density = finestState.density;
            lvl.state.thickness = finestState.thickness;
            computeRestGeometry(lvl.state);
            copyRuntimeParams(finestState, lvl.state);

            lvl.pToFinest = buildBilinearGridProlongation(lvl.nSeg, finestState.nSeg);
            lvl.hessian.initProxySparsity(lvl.pToFinest, finestProxyHessian_, {});
        }
    }

    // Build level-to-level velocity prolongation P_{l+1}^l (coarser l -> next finer l+1).
    for (int l = 0; l < L; ++l) {
        levels_[l].pToNextFiner =
            buildBilinearGridProlongation(levels_[l].nSeg, levels_[l + 1].nSeg);
    }
}

void ProgressiveHierarchy::syncParamsFromFinest(const ClothState& src) {
    for (auto& lvl : levels_) {
        copyRuntimeParams(src, lvl.state);
    }
}

void ProgressiveHierarchy::resetKinematics() {
    for (auto& lvl : levels_) {
        lvl.state.positions = lvl.state.restPositions;
        lvl.state.prevPositions = lvl.state.restPositions;
        lvl.state.velocities = lvl.state.initVelocities;
        if (static_cast<int>(lvl.state.velocities.size()) != lvl.state.numVertices) {
            lvl.state.velocities.assign(lvl.state.numVertices, lvl.state.initialVelocity);
        }
        lvl.state.tildeX = lvl.state.restPositions;
        lvl.state.elapsedTime = 0.0;
        lvl.state.kDBC = 1e6;
        updateSceneDBCs(lvl.state, 0.0);
        lvl.state.dbcSatisfied.assign(lvl.state.dbcs.size(), 1);
        lvl.state.frictionContacts.clear();
        lvl.trajectory.clear();
    }
}

} // namespace cloth
