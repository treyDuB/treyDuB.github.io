#include "ClothScenes.h"
#include "MathHelpers.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <utility>

namespace cloth {

namespace {
constexpr double kPi = 3.14159265358979323846;
} // namespace

void makeClothGrid(int nSeg, std::vector<Vec3>& outPositions, std::vector<TriFace>& outFaces) {
    outPositions.clear();
    outFaces.clear();
    const int nVerts1D = nSeg + 1;
    outPositions.reserve(static_cast<size_t>(nVerts1D) * nVerts1D);
    outFaces.reserve(static_cast<size_t>(nSeg) * nSeg * 2);

    const double step = 1.0 / static_cast<double>(nSeg);
    for (int j = 0; j <= nSeg; ++j) {
        for (int i = 0; i <= nSeg; ++i) {
            outPositions.emplace_back(0.5 - i * step, 0.0, 0.5 - j * step);
        }
    }

    for (int j = 0; j < nSeg; ++j) {
        for (int i = 0; i < nSeg; ++i) {
            int idx = j * nVerts1D + i;
            TriFace f0;
            f0.v[0] = idx;
            f0.v[1] = idx + 1;
            f0.v[2] = idx + nVerts1D;
            outFaces.push_back(f0);

            TriFace f1;
            f1.v[0] = idx + 1;
            f1.v[1] = idx + nVerts1D + 1;
            f1.v[2] = idx + nVerts1D;
            outFaces.push_back(f1);
        }
    }
}

void computeRestGeometry(ClothState& state) {
    const int nV = state.numVertices;
    state.nodalAreas.assign(nV, 0.0);
    state.nodalMasses.assign(nV, 0.0);
    state.edges.clear();
    state.hinges.clear();

    // Directed half-edge map (u -> v) -> opposite vertex, matching scene_setup.cpp.
    std::map<std::pair<int, int>, int> halfEdge;
    std::set<std::pair<int, int>> uniqueEdges;

    for (size_t fIdx = 0; fIdx < state.faces.size(); ++fIdx) {
        TriFace& face = state.faces[fIdx];
        const Vec3& p0 = state.restPositions[face.v[0]];
        const Vec3& p1 = state.restPositions[face.v[1]];
        const Vec3& p2 = state.restPositions[face.v[2]];

        Vec3 e1 = p1 - p0;
        Vec3 e2 = p2 - p0;
        Vec3 n = cross(e1, e2);
        double dblArea = n.norm();
        face.restArea = 0.5 * dblArea;

        // Build orthonormal tangent basis (t1, t2) in the triangle plane for 2x2 Dm.
        double e1Len = e1.norm();
        if (e1Len > 1e-12 && dblArea > 1e-12) {
            Vec3 t1 = e1 / e1Len;
            Vec3 nHat = n / dblArea;
            Vec3 t2 = cross(nHat, t1);
            double dm00 = dot(e1, t1);
            double dm01 = dot(e2, t1);
            double dm10 = dot(e1, t2); // 0
            double dm11 = dot(e2, t2);
            double det = dm00 * dm11 - dm01 * dm10;
            if (std::abs(det) > 1e-12) {
                double invDet = 1.0 / det;
                face.dmInv[0][0] = dm11 * invDet;
                face.dmInv[0][1] = -dm01 * invDet;
                face.dmInv[1][0] = -dm10 * invDet;
                face.dmInv[1][1] = dm00 * invDet;
            }
        }

        double thirdArea = face.restArea / 3.0;
        for (int k = 0; k < 3; ++k) {
            state.nodalAreas[face.v[k]] += thirdArea;
        }

        for (int k = 0; k < 3; ++k) {
            int a = face.v[k];
            int b = face.v[(k + 1) % 3];
            int opp = face.v[(k + 2) % 3];
            uniqueEdges.insert((a < b) ? std::make_pair(a, b) : std::make_pair(b, a));

            auto finder = halfEdge.find(std::make_pair(b, a));
            if (finder == halfEdge.end()) {
                halfEdge[std::make_pair(a, b)] = opp;
            } else {
                const Vec3& X0 = state.restPositions[opp];
                const Vec3& X1 = state.restPositions[a];
                const Vec3& X2 = state.restPositions[b];
                const Vec3& X3 = state.restPositions[finder->second];
                Vec3 n1 = cross(X1 - X0, X2 - X0);
                Vec3 n2 = cross(X2 - X3, X1 - X3);
                double lenEdge = (X2 - X1).norm();
                if (lenEdge > 1e-12 && n1.norm() > 1e-12 && n2.norm() > 1e-12) {
                    HingeStencil h;
                    h.v[0] = opp;
                    h.v[1] = a;
                    h.v[2] = b;
                    h.v[3] = finder->second;
                    h.restEdgeLen = lenEdge;
                    h.restH = (n1.norm() + n2.norm()) / (lenEdge * 6.0);
                    h.restAngle = computeDihedralAngle(X0, X1, X2, X3);
                    state.hinges.push_back(h);
                }
            }
        }
    }

    for (int i = 0; i < nV; ++i) {
        state.nodalMasses[i] = state.density * state.thickness * state.nodalAreas[i];
    }

    state.edges.reserve(uniqueEdges.size());
    for (const auto& e : uniqueEdges) {
        state.edges.push_back(EdgePair{e.first, e.second});
    }
}

std::vector<EdgePair> buildHessianCouplings(const ClothState& state) {
    std::vector<EdgePair> couplings;
    couplings.reserve(state.edges.size() + state.hinges.size());
    for (const auto& e : state.edges) {
        couplings.push_back(e);
    }
    // Dihedral bending couples opposite vertices (v0, v3) across shared edge (v1, v2).
    for (const auto& h : state.hinges) {
        couplings.push_back(EdgePair{h.v[0], h.v[3]});
    }
    return couplings;
}

namespace {

void applyCommonMaterialDefaults(ClothState& state) {
    state.density = 4.72e3;
    state.thickness = 3.18e-2;
    state.membraneStretch = 5e5;
    state.membraneCompress = 5e3;
    state.bendingStiffness = 2e2;
    state.gravity = Vec3{0.0, -9.81, 0.0};
    state.dt = 0.02;
    state.newtonTol = 1e-3;
    state.maxNewtonIters = 50;
    state.pcgTol = 1e-6;
    state.maxPcgIters = 500;
}

void initFlatTossBase(ClothState& state, SceneId sceneId, int nSeg,
                      const Vec3& offset, const Vec3& initVel) {
    state = ClothState{};
    state.sceneId = sceneId;
    state.nSeg = std::max(2, nSeg);

    std::vector<Vec3> gridPos;
    std::vector<TriFace> gridFaces;
    makeClothGrid(state.nSeg, gridPos, gridFaces);
    for (auto& p : gridPos) {
        p += offset;
    }

    state.numVertices = static_cast<int>(gridPos.size());
    state.restPositions = gridPos;
    state.positions = gridPos;
    state.prevPositions = gridPos;
    state.initialVelocity = initVel;
    state.initVelocities.assign(state.numVertices, initVel);
    state.velocities = state.initVelocities;
    state.tildeX = gridPos;
    state.faces = std::move(gridFaces);

    applyCommonMaterialDefaults(state);
    state.windType = 0;
    state.windDir = Vec3{0.0, 0.0, 0.0};
    state.hasFloor = true;
    state.floorY = -0.5;
    state.dHat = 0.008;
    state.selfDHat = 0.004;
    state.kappa = 2e5;
    state.muFriction = 0.35;
    state.epsVFriction = 0.02;
    state.enableSelfCollision = true;

    computeRestGeometry(state);

    state.pinnedMask.assign(state.numVertices, 0);
    state.dbcs.clear();
    state.dbcSatisfied.clear();
}

} // namespace

void buildHangingClothScene(ClothState& state, int nSeg) {
    state = ClothState{};
    state.sceneId = SceneId::HangingCloth;
    state.nSeg = std::max(2, nSeg);

    std::vector<Vec3> gridPos;
    std::vector<TriFace> gridFaces;
    makeClothGrid(state.nSeg, gridPos, gridFaces);

    // Rotate from horizontal XZ [-0.5, 0.5] to vertical XY (y in [0, 1], z = 0)
    // matching dir_pd_cloth.cpp Case 1 / Case 11.
    for (auto& p : gridPos) {
        p.y = p.z + 0.5;
        p.z = 0.0;
    }

    state.numVertices = static_cast<int>(gridPos.size());
    state.restPositions = gridPos;
    state.positions = gridPos;
    state.prevPositions = gridPos;
    state.initialVelocity = Vec3{0.0, 0.0, 0.0};
    state.initVelocities.assign(state.numVertices, Vec3{0.0, 0.0, 0.0});
    state.velocities = state.initVelocities;
    state.tildeX = gridPos;
    state.faces = std::move(gridFaces);

    // Material & solver defaults tuned for realistic ~5-10% stretch under gravity + wind
    applyCommonMaterialDefaults(state);
    state.windType = 1;
    state.windDir = Vec3{0.0, 1.0, 5.0};
    state.hasFloor = false;
    state.cube.enabled = false;
    state.enableSelfCollision = false;

    computeRestGeometry(state);

    // Pin top edge (j = 0 -> vertices 0 .. nSeg, at y = 1.0)
    state.pinnedMask.assign(state.numVertices, 0);
    state.dbcs.clear();
    for (int i = 0; i <= state.nSeg; ++i) {
        state.pinnedMask[i] = 1;
        state.dbcs.push_back(DBCConstraint{i, state.positions[i]});
    }
    state.dbcSatisfied.assign(state.dbcs.size(), 1);

    // Preview target pose for bottom row (default 40 degrees in +Z, matches thesis Case 11)
    updateHangingClothTargetAngle(state, 40.0);
}

void updateHangingClothTargetAngle(ClothState& state, double angleDeg) {
    state.targetAngleDeg = angleDeg;
    if (state.sceneId != SceneId::HangingCloth || state.restPositions.empty()) return;

    const int nSeg = state.nSeg;
    const int lastRowStart = nSeg * (nSeg + 1);
    const double angle = angleDeg * kPi / 180.0;
    const double topY = state.restPositions[0].y;
    const double startZ = state.restPositions[0].z;
    const double length = std::abs(topY - state.restPositions[lastRowStart].y);
    const double goalY = topY - length * std::cos(angle);
    const double goalZ = startZ + length * std::sin(angle);

    state.targetIndices.clear();
    state.targetPositions.clear();
    for (int i = 0; i <= nSeg; ++i) {
        int idx = lastRowStart + i;
        state.targetIndices.push_back(idx);
        state.targetPositions.emplace_back(state.restPositions[idx].x, goalY, goalZ);
    }
}

void applyCornerVelocities(ClothState& state, const double vCorners[12]) {
    const int nSeg = std::max(1, state.nSeg);
    const int verts1D = nSeg + 1;
    state.initVelocities.resize(state.numVertices);
    const Vec3 v00{vCorners[0], vCorners[1], vCorners[2]};
    const Vec3 v10{vCorners[3], vCorners[4], vCorners[5]};
    const Vec3 v01{vCorners[6], vCorners[7], vCorners[8]};
    const Vec3 v11{vCorners[9], vCorners[10], vCorners[11]};

    for (int j = 0; j <= nSeg; ++j) {
        const double v = static_cast<double>(j) / static_cast<double>(nSeg);
        for (int i = 0; i <= nSeg; ++i) {
            const double u = static_cast<double>(i) / static_cast<double>(nSeg);
            const int idx = j * verts1D + i;
            if (idx < state.numVertices) {
                state.initVelocities[idx] =
                    ((1.0 - u) * (1.0 - v)) * v00 +
                    (u * (1.0 - v)) * v10 +
                    ((1.0 - u) * v) * v01 +
                    (u * v) * v11;
            }
        }
    }
    state.velocities = state.initVelocities;
    state.initialVelocity = (v00 + v10 + v01 + v11) * 0.25;
}

void buildClothTossFlatScene(ClothState& state, int nSeg) {
    initFlatTossBase(state, SceneId::ClothTossFlat, nSeg,
                     Vec3{0.0, 0.35, -0.70}, Vec3{0.0, 0.8, 1.8});
    state.cube.enabled = false;

    // Preview target footprint on the floor along the edge perimeter
    const double targetY = state.floorY + 0.005;
    const double targetOffsetZ = 1.15;
    state.targetIndices.clear();
    state.targetPositions.clear();
    for (int i = 0; i <= state.nSeg; ++i) {
        int topIdx = i;
        int botIdx = state.nSeg * (state.nSeg + 1) + i;
        state.targetIndices.push_back(topIdx);
        state.targetPositions.emplace_back(
            state.restPositions[topIdx].x, targetY, state.restPositions[topIdx].z + targetOffsetZ);
        state.targetIndices.push_back(botIdx);
        state.targetPositions.emplace_back(
            state.restPositions[botIdx].x, targetY, state.restPositions[botIdx].z + targetOffsetZ);
    }
}

void buildClothTossCubeScene(ClothState& state, int nSeg) {
    initFlatTossBase(state, SceneId::ClothTossCube, nSeg,
                     Vec3{0.0, 0.45, -0.60}, Vec3{0.0, 0.6, 1.55});
    state.cube.enabled = true;
    state.cube.center = Vec3{0.0, -0.25, 0.15};
    state.cube.halfExtents = Vec3{0.25, 0.25, 0.25};

    // Preview target markers along top corners of the cube drape envelope
    const double topY = state.cube.center.y + state.cube.halfExtents.y + 0.005;
    state.targetIndices.clear();
    state.targetPositions.clear();
    const int mid = state.nSeg / 2;
    const int centerIdx = mid * (state.nSeg + 1) + mid;
    state.targetIndices.push_back(centerIdx);
    state.targetPositions.emplace_back(state.cube.center.x, topY, state.cube.center.z);
}

void buildClothTwistScene(ClothState& state, int nSeg) {
    state = ClothState{};
    state.sceneId = SceneId::ClothTwist;
    state.nSeg = std::max(2, nSeg);
    state.twistRate = 1.5;
    state.twistCenterY = 0.35;

    std::vector<Vec3> gridPos;
    std::vector<TriFace> gridFaces;
    makeClothGrid(state.nSeg, gridPos, gridFaces);
    for (auto& p : gridPos) {
        p.y += state.twistCenterY;
    }

    state.numVertices = static_cast<int>(gridPos.size());
    state.restPositions = gridPos;
    state.positions = gridPos;
    state.prevPositions = gridPos;
    state.initialVelocity = Vec3{0.0, 0.0, 0.0};
    state.initVelocities.assign(state.numVertices, Vec3{0.0, 0.0, 0.0});
    state.velocities = state.initVelocities;
    state.tildeX = gridPos;
    state.faces = std::move(gridFaces);

    applyCommonMaterialDefaults(state);
    state.windType = 0;
    state.windDir = Vec3{0.0, 0.0, 0.0};
    state.hasFloor = false;
    state.cube.enabled = false;
    state.dHat = 0.008;
    state.selfDHat = 0.006;
    state.kappa = 2e5;
    state.muFriction = 0.2;
    state.epsVFriction = 0.02;
    state.enableSelfCollision = true;

    computeRestGeometry(state);

    // Pin opposite X edges: right edge (i = 0, x = +0.5) and left edge (i = nSeg, x = -0.5)
    const int verts1D = state.nSeg + 1;
    state.pinnedMask.assign(state.numVertices, 0);
    state.dbcs.clear();
    state.dbcs.reserve(static_cast<size_t>(verts1D) * 2);
    for (int j = 0; j <= state.nSeg; ++j) {
        const int rightIdx = j * verts1D;
        state.pinnedMask[rightIdx] = 1;
        state.dbcs.push_back(DBCConstraint{rightIdx, state.restPositions[rightIdx]});

        const int leftIdx = j * verts1D + state.nSeg;
        state.pinnedMask[leftIdx] = 1;
        state.dbcs.push_back(DBCConstraint{leftIdx, state.restPositions[leftIdx]});
    }
    state.dbcSatisfied.assign(state.dbcs.size(), 1);

    // Preview target markers: twisted edge poses after 1.2s (60 steps at dt=0.02)
    const double previewTheta = state.twistRate * 1.2;
    const double cosT = std::cos(previewTheta);
    const double sinT = std::sin(previewTheta);
    state.targetIndices.clear();
    state.targetPositions.clear();
    for (int j = 0; j <= state.nSeg; ++j) {
        const int rightIdx = j * verts1D;
        const Vec3& rP = state.restPositions[rightIdx];
        const double z0 = rP.z;
        state.targetIndices.push_back(rightIdx);
        state.targetPositions.emplace_back(rP.x, state.twistCenterY - z0 * sinT, z0 * cosT);

        const int leftIdx = j * verts1D + state.nSeg;
        const Vec3& lP = state.restPositions[leftIdx];
        const double lz0 = lP.z;
        state.targetIndices.push_back(leftIdx);
        state.targetPositions.emplace_back(lP.x, state.twistCenterY + lz0 * sinT, lz0 * cosT);
    }
}

void updateSceneDBCs(ClothState& state, double t) {
    if (state.sceneId != SceneId::ClothTwist || state.dbcs.empty()) return;

    const int verts1D = state.nSeg + 1;
    const double theta = std::min(std::max(0.0, state.twistRate) * t, state.twistMaxAngle);
    const double cosT = std::cos(theta);
    const double sinT = std::sin(theta);

    for (auto& c : state.dbcs) {
        const int v = c.vertex;
        if (v < 0 || v >= state.numVertices) continue;
        const int i = v % verts1D;
        const double sign = (i == 0) ? 1.0 : -1.0; // i=0 (+X) rotates +theta, i=nSeg (-X) rotates -theta
        const Vec3& rest = state.restPositions[v];
        const double y0 = rest.y - state.twistCenterY;
        const double z0 = rest.z;
        const double ang = sign * theta;
        const double ca = cosT;
        const double sa = sign * sinT;
        (void)ang;
        c.target.x = rest.x;
        c.target.y = state.twistCenterY + y0 * ca - z0 * sa;
        c.target.z = y0 * sa + z0 * ca;
    }
}

void buildScene(SceneId sceneId, ClothState& state, int nSeg) {
    switch (sceneId) {
        case SceneId::HangingCloth:
            buildHangingClothScene(state, nSeg);
            break;
        case SceneId::ClothTossFlat:
            buildClothTossFlatScene(state, nSeg);
            break;
        case SceneId::ClothTossCube:
            buildClothTossCubeScene(state, nSeg);
            break;
        case SceneId::ClothTwist:
            buildClothTwistScene(state, nSeg);
            break;
    }
}

} // namespace cloth
