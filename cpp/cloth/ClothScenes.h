#pragma once

#include "ClothTypes.h"
#include <vector>

namespace cloth {

// Generates a unit square cloth grid of (nSeg+1) x (nSeg+1) vertices in XZ [-0.5, 0.5]^2.
void makeClothGrid(int nSeg, std::vector<Vec3>& outPositions, std::vector<TriFace>& outFaces);

// Recomputes rest triangle areas, 2x2 DmInv frames, unique edges, dihedral hinges,
// and lumped nodal areas/masses from state.restPositions and state.faces.
void computeRestGeometry(ClothState& state);

// Returns all node-pair couplings (triangle edges + hinge opposite-vertex pairs)
// needed to pre-allocate BlockCSRMatrix sparsity.
std::vector<EdgePair> buildHessianCouplings(const ClothState& state);

// Builds Scene 1: Hanging Cloth (unit square hanging in y in [0, 1], z = 0, top row pinned).
void buildHangingClothScene(ClothState& state, int nSeg);

// Builds Scene 2: Cloth Toss onto Flat Surface (ground plane at y = -0.5).
void buildClothTossFlatScene(ClothState& state, int nSeg);

// Builds Scene 3: Cloth Toss onto a Cube (ground plane + rigid cube collider).
void buildClothTossCubeScene(ClothState& state, int nSeg);

// Builds Scene 4: Classic Cloth Twist (two opposite edges pinned and rotated in opposite directions).
void buildClothTwistScene(ClothState& state, int nSeg);

// Updates time-varying Dirichlet boundary condition targets (e.g., ClothTwist rotation) for time t.
void updateSceneDBCs(ClothState& state, double t);

// Updates the Hanging Cloth bottom-row target positions for a desired swing angle (degrees).
void updateHangingClothTargetAngle(ClothState& state, double angleDeg);

// Assigns spatially varying initial velocities from 4 corner velocities [v00, v10, v01, v11] (12 floats).
void applyCornerVelocities(ClothState& state, const double vCorners[12]);

// Dispatches scene construction.
void buildScene(SceneId sceneId, ClothState& state, int nSeg);

} // namespace cloth
