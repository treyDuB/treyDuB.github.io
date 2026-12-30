#include "cloth/ClothScenes.h"
#include "cloth/ClothSolver.h"
#include "cloth/EnergyTerm.h"
#include "cloth/InverseDynamics.h"
#include "cloth/ProgressiveHierarchy.h"
#include "cloth/SparseLinear.h"
#include "cloth/energies/BarrierEnergy.h"
#include "cloth/energies/FrictionEnergy.h"
#include "cloth/energies/WindEnergy.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace cloth;

namespace {

bool checkLinearSolver() {
    // Build a 3D spring lattice SPD system: A = M + k * L
    const int n = 9;
    std::vector<EdgePair> edges;
    for (int i = 0; i < n - 1; ++i) {
        edges.push_back(EdgePair{i, i + 1});
    }
    edges.push_back(EdgePair{0, 4});
    edges.push_back(EdgePair{2, 6});

    BlockCSRMatrix A;
    A.initSparsity(n, edges);
    A.zero();

    for (int i = 0; i < n; ++i) {
        A.addDiagonal(i, Mat3::diag(2.0 + 0.1 * i, 2.5, 3.0));
    }
    for (const auto& e : edges) {
        Mat3 k = Mat3::diag(1.5, 1.2, 0.9);
        A.addDiagonal(e.u, k);
        A.addDiagonal(e.v, k);
        A.addBlock(e.u, e.v, k * -1.0);
        A.addBlock(e.v, e.u, k * -1.0);
    }

    std::vector<Vec3> xTrue(n);
    for (int i = 0; i < n; ++i) {
        xTrue[i] = Vec3{0.1 * (i + 1), -0.05 * i, 0.2 * std::sin(i)};
    }
    std::vector<Vec3> b;
    A.multiply(xTrue, b);

    std::vector<Vec3> xSol;
    double relRes = 1.0;
    int iters = solvePCG(A, b, xSol, 1e-12, 200, &relRes);

    double maxErr = 0.0;
    for (int i = 0; i < n; ++i) {
        maxErr = std::max(maxErr, (xSol[i] - xTrue[i]).norm());
    }
    std::cout << "[Test] LinearSolver PCG iters=" << iters
              << " relRes=" << relRes << " maxErr=" << maxErr << "\n";
    return relRes < 1e-10 && maxErr < 1e-9;
}

bool checkSceneTopology() {
    ClothState state;
    buildHangingClothScene(state, 8);
    const int expectedVerts = 9 * 9;
    const int expectedFaces = 8 * 8 * 2;
    if (state.numVertices != expectedVerts) return false;
    if (static_cast<int>(state.faces.size()) != expectedFaces) return false;
    if (static_cast<int>(state.dbcs.size()) != 9) return false;

    double totalArea = 0.0;
    for (double a : state.nodalAreas) totalArea += a;
    double totalMass = 0.0;
    for (double m : state.nodalMasses) totalMass += m;

    double expectedMass = state.density * state.thickness * 1.0;
    std::cout << "[Test] Scene nSeg=8 verts=" << state.numVertices
              << " faces=" << state.faces.size()
              << " hinges=" << state.hinges.size()
              << " area=" << totalArea
              << " mass=" << totalMass << " (expected " << expectedMass << ")\n";
    return std::abs(totalArea - 1.0) < 1e-10 && std::abs(totalMass - expectedMass) < 1e-6;
}

// Reusable finite-difference derivative verifier for any EnergyTerm.
// As you implement each energy in Phase 1, run this check with random perturbed x
// to validate both analytic gradient and analytic Hessian (with projectPD = false).
bool checkEnergyDerivatives(const EnergyTerm& energy, const ClothState& state,
                            const std::vector<Vec3>& x, double scale,
                            double eps = 1e-6, double tol = 1e-4) {
    const int nV = state.numVertices;
    std::vector<Vec3> grad(nV, Vec3{0.0, 0.0, 0.0});
    energy.addGrad(state, x, scale, grad);

    BlockCSRMatrix H;
    auto couplings = buildHessianCouplings(state);
    auto dyn = BarrierEnergy::collectDynamicCouplings(state, x);
    couplings.insert(couplings.end(), dyn.begin(), dyn.end());
    H.initSparsity(nV, couplings);
    H.zero();
    energy.addHess(state, x, scale, H, /*projectPD=*/false);

    // 1. Directional gradient check: (E(x + eps*d) - E(x - eps*d)) / (2*eps) == dot(grad, d)
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<Vec3> d(nV);
    for (int i = 0; i < nV; ++i) {
        d[i] = Vec3{dist(rng), dist(rng), dist(rng)};
    }

    std::vector<Vec3> xPlus(nV), xMinus(nV);
    for (int i = 0; i < nV; ++i) {
        xPlus[i] = x[i] + eps * d[i];
        xMinus[i] = x[i] - eps * d[i];
    }
    double ePlus = energy.val(state, xPlus, scale);
    double eMinus = energy.val(state, xMinus, scale);
    double fdDirDeriv = (ePlus - eMinus) / (2.0 * eps);

    double anDirDeriv = 0.0;
    for (int i = 0; i < nV; ++i) anDirDeriv += dot(grad[i], d[i]);

    double gradScale = std::max(1.0, std::max(std::abs(fdDirDeriv), std::abs(anDirDeriv)));
    double gradErr = std::abs(fdDirDeriv - anDirDeriv) / gradScale;

    // 2. Directional Hessian-vector product check: (g(x + eps*d) - g(x - eps*d)) / (2*eps) == H*d
    std::vector<Vec3> gPlus(nV, Vec3{0.0, 0.0, 0.0});
    std::vector<Vec3> gMinus(nV, Vec3{0.0, 0.0, 0.0});
    energy.addGrad(state, xPlus, scale, gPlus);
    energy.addGrad(state, xMinus, scale, gMinus);

    std::vector<Vec3> Hd;
    H.multiply(d, Hd);

    double maxFdH = 0.0;
    double maxDiffH = 0.0;
    for (int i = 0; i < nV; ++i) {
        Vec3 fdH = (gPlus[i] - gMinus[i]) / (2.0 * eps);
        maxFdH = std::max(maxFdH, fdH.norm());
        maxDiffH = std::max(maxDiffH, (fdH - Hd[i]).norm());
    }
    double hessErr = maxDiffH / std::max(1.0, maxFdH);

    std::cout << "[DiffTest] " << energy.name()
              << " gradRelErr=" << gradErr << " hessRelErr=" << hessErr << "\n";
    return gradErr < tol && hessErr < tol;
}

bool checkSolverSmoke() {
    ClothSolver solver;
    solver.initScene(SceneId::HangingCloth, 6);
    WindEnergy::updateWind(solver.state, 0.0);

    // Perturbed positions so derivative checks exercise non-rest configurations once implemented.
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> dist(-0.02, 0.02);
    std::vector<Vec3> xPerturbed = solver.state.positions;
    for (auto& p : xPerturbed) {
        p += Vec3{dist(rng), dist(rng), dist(rng)};
    }
    for (auto& t : solver.state.tildeX) {
        t += Vec3{dist(rng), dist(rng), dist(rng)};
    }

    const double scale = solver.state.dt * solver.state.dt;
    for (const auto& e : solver.energies()) {
        if (!checkEnergyDerivatives(*e, solver.state, xPerturbed, scale)) {
            return false;
        }
    }

    for (int step = 0; step < 5; ++step) {
        solver.step(0.02, 1);
        for (const auto& p : solver.state.positions) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                return false;
            }
        }
    }
    std::cout << "[Test] ClothSolver 5-step smoke test passed (totalEnergy="
              << solver.stats.totalEnergy << ")\n";
    return true;
}

bool checkPhysicsBehavior() {
    // 1. Free-fall under Inertia + Gravity (no pins)
    {
        ClothSolver solver;
        solver.initScene(SceneId::HangingCloth, 4);
        solver.setEnergyMask(ENERGY_INERTIA | ENERGY_GRAVITY);
        double y0 = solver.state.positions[0].y;
        const double dt = 0.02;
        for (int s = 0; s < 10; ++s) {
            solver.step(dt, 1);
        }
        double expectedVy = solver.state.gravity.y * (10 * dt);
        double actualVy = solver.state.velocities[0].y;
        std::cout << "[Test] FreeFall y0=" << y0 << " -> y=" << solver.state.positions[0].y
                  << " vy=" << actualVy << " (expected " << expectedVy << ")\n";
        if (std::abs(actualVy - expectedVy) > 1e-4) return false;
    }

    // 2. Full Hanging Cloth with Gravity + DBC + ARAP Membrane + Dihedral Bending + Wind
    {
        ClothSolver solver;
        solver.initScene(SceneId::HangingCloth, 8);
        solver.setEnergyMask(ENERGY_ALL);
        solver.state.windType = 1;
        solver.state.windDir = Vec3{0.0, 2.0, 10.0};

        const int bottomLeft = solver.state.nSeg * (solver.state.nSeg + 1);
        for (int s = 0; s < 50; ++s) {
            solver.step(0.02, 1);
            if (solver.stats.newtonIters >= solver.state.maxNewtonIters) {
                std::cerr << "Newton did not converge at step " << s << "\n";
                return false;
            }
        }

        // Top row stays pinned
        for (int i = 0; i <= solver.state.nSeg; ++i) {
            if ((solver.state.positions[i] - solver.state.dbcs[i].target).norm() > 1e-6) {
                std::cerr << "Pinned vertex " << i << " drifted!\n";
                return false;
            }
        }

        // Bottom edge swings in +Z under wind without excessive stretch
        double bottomZ = solver.state.positions[bottomLeft].z;
        double bottomY = solver.state.positions[bottomLeft].y;
        double clothLen = (solver.state.positions[bottomLeft] - solver.state.positions[0]).norm();
        std::cout << "[Test] HangingCloth 50 steps: bottom=("
                  << solver.state.positions[bottomLeft].x << ", "
                  << bottomY << ", " << bottomZ << ") len=" << clothLen
                  << " lastNewton=" << solver.stats.newtonIters
                  << " lastPCG=" << solver.stats.pcgIters << "\n";
        if (bottomZ <= 0.2 || clothLen > 1.35 || !std::isfinite(bottomY)) return false;
    }

    return true;
}

bool checkProlongationOperators() {
    ClothState fine;
    buildHangingClothScene(fine, 8);

    ProgressiveHierarchy hier;
    hier.build(fine, 2); // Paper convention: L0=2x2 (coarsest), L1=4x4, L2=8x8 (finest)
    if (hier.levelCount() != 3 || hier.finestLevelIndex() != 2) return false;

    const auto& l0 = hier.level(0); // coarsest (2x2)
    const auto& l1 = hier.level(1); // middle (4x4)

    // 1. Partition of unity & affine reproduction: P_2^0 * rest_0 == rest_2
    std::vector<Vec3> projFrom0, projFrom1;
    l0.pToFinest.apply(l0.state.restPositions, projFrom0);
    l1.pToFinest.apply(l1.state.restPositions, projFrom1);

    double err0 = 0.0, err1 = 0.0;
    for (int i = 0; i < fine.numVertices; ++i) {
        err0 = std::max(err0, (projFrom0[i] - fine.restPositions[i]).norm());
        err1 = std::max(err1, (projFrom1[i] - fine.restPositions[i]).norm());
    }

    // 2. Composition consistency: P_2^0 x_0 == P_2^1 (P_1^0 x_0)
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<Vec3> x0(l0.state.numVertices);
    for (auto& v : x0) v = Vec3{dist(rng), dist(rng), dist(rng)};

    std::vector<Vec3> x1From0, x2Composed, x2Direct;
    l0.pToNextFiner.apply(x0, x1From0);
    l1.pToFinest.apply(x1From0, x2Composed);
    l0.pToFinest.apply(x0, x2Direct);

    double compErr = 0.0;
    for (int i = 0; i < fine.numVertices; ++i) {
        compErr = std::max(compErr, (x2Composed[i] - x2Direct[i]).norm());
    }

    std::cout << "[Test] Prolongation err0=" << err0 << " err1=" << err1
              << " compErr=" << compErr << "\n";
    return err0 < 1e-12 && err1 < 1e-12 && compErr < 1e-12;
}

bool checkProxyDerivatives() {
    ClothSolver solver;
    solver.initScene(SceneId::HangingCloth, 8);
    solver.initProgressive(2);
    WindEnergy::updateWind(solver.state, 0.0);
    // Paper numbering: level 0 (coarsest) and level 1 (middle)
    for (int level = 0; level <= 1; ++level) {
        HierarchyLevel& lvl = const_cast<ProgressiveHierarchy&>(solver.hierarchy()).level(level);
        WindEnergy::updateWind(lvl.state, 0.0);

        const int nC = lvl.state.numVertices;
        std::mt19937 rng(99 + level);
        std::uniform_real_distribution<double> dist(-0.02, 0.02);

        std::vector<Vec3> xC = lvl.state.positions;
        std::vector<Vec3> d(nC);
        for (int i = 0; i < nC; ++i) {
            xC[i] += Vec3{dist(rng), dist(rng), dist(rng)};
            lvl.state.tildeX[i] += Vec3{dist(rng), dist(rng), dist(rng)};
            d[i] = Vec3{dist(rng) * 50.0, dist(rng) * 50.0, dist(rng) * 50.0};
        }

        const double scale = solver.state.dt * solver.state.dt;
        const double eps = 1e-6;

        std::vector<Vec3> gradC;
        solver.evalProxyGradient(level, xC, scale, gradC);

        BlockCSRMatrix Hc;
        Hc.initProxySparsity(lvl.pToFinest, solver.hierarchy().finestProxyHessian(), {});
        solver.evalProxyHessian(level, xC, scale, Hc, /*projectPD=*/false);

        std::vector<Vec3> xPlus(nC), xMinus(nC);
        for (int i = 0; i < nC; ++i) {
            xPlus[i] = xC[i] + eps * d[i];
            xMinus[i] = xC[i] - eps * d[i];
        }

        double ePlus = solver.evalProxyEnergy(level, xPlus, scale);
        double eMinus = solver.evalProxyEnergy(level, xMinus, scale);
        double fdDir = (ePlus - eMinus) / (2.0 * eps);
        double anDir = 0.0;
        for (int i = 0; i < nC; ++i) anDir += dot(gradC[i], d[i]);

        double gradErr = std::abs(fdDir - anDir) /
            std::max(1.0, std::max(std::abs(fdDir), std::abs(anDir)));

        std::vector<Vec3> gPlus, gMinus, Hd;
        solver.evalProxyGradient(level, xPlus, scale, gPlus);
        solver.evalProxyGradient(level, xMinus, scale, gMinus);
        Hc.multiply(d, Hd);

        double maxFd = 0.0, maxDiff = 0.0;
        for (int i = 0; i < nC; ++i) {
            Vec3 fdH = (gPlus[i] - gMinus[i]) / (2.0 * eps);
            maxFd = std::max(maxFd, fdH.norm());
            maxDiff = std::max(maxDiff, (fdH - Hd[i]).norm());
        }
        double hessErr = maxDiff / std::max(1.0, maxFd);

        std::cout << "[ProxyDiffTest] Level " << level
                  << " (nVerts=" << nC << ") gradRelErr=" << gradErr
                  << " hessRelErr=" << hessErr << "\n";
        if (gradErr > 1e-4 || hessErr > 1e-4) return false;
    }
    return true;
}

bool checkProgressiveRollout() {
    const int nSeg = 16;
    const int steps = 25;
    const double dt = 0.02;

    // Direct full-resolution baseline
    ClothSolver directSolver;
    directSolver.initScene(SceneId::HangingCloth, nSeg);
    int directNewtonTotal = 0;
    for (int s = 0; s < steps; ++s) {
        directSolver.step(dt, 1);
        directNewtonTotal += directSolver.stats.newtonIters;
    }

    // Progressive Dynamics rollout (paper convention: L0=4x4 coarse -> L1=8x8 -> L2=16x16 fine)
    ClothSolver pdSolver;
    pdSolver.initScene(SceneId::HangingCloth, nSeg);
    pdSolver.initProgressive(2);
    pdSolver.startProgressiveRollout(steps, dt);

    std::vector<int> seenLevels;
    while (pdSolver.stepProgressiveRollout()) {
        int activeL = pdSolver.getActiveLevelIndex();
        if (seenLevels.empty() || seenLevels.back() != activeL) {
            seenLevels.push_back(activeL);
        }
    }
    int finalActive = pdSolver.getActiveLevelIndex();
    if (seenLevels.empty() || seenLevels.back() != finalActive) {
        seenLevels.push_back(finalActive);
    }

    if (seenLevels.size() != 3 || seenLevels[0] != 0 || seenLevels[1] != 1 || seenLevels[2] != 2) {
        std::cerr << "Unexpected PD level sequence!\n";
        return false;
    }

    const ProgressiveRolloutStats& r = pdSolver.progressiveStats();
    if (pdSolver.getRolloutFrameCount() != steps + 1) return false;

    double maxDiff = 0.0;
    double sumDiffSq = 0.0;
    for (int i = 0; i < pdSolver.state.numVertices; ++i) {
        double d = (pdSolver.state.positions[i] - directSolver.state.positions[i]).norm();
        maxDiff = std::max(maxDiff, d);
        sumDiffSq += d * d;
    }
    double rmsDiff = std::sqrt(sumDiffSq / pdSolver.state.numVertices);

    std::cout << "[Test] ProgressiveRollout (nSeg=" << nSeg << ", steps=" << steps << "): "
              << "L0_newton=" << r.newtonItersByLevel[0]
              << " L1_newton=" << r.newtonItersByLevel[1]
              << " L2_newton=" << r.newtonItersByLevel[2]
              << " vs Direct_newton=" << directNewtonTotal
              << " rmsDiff=" << rmsDiff << " maxDiff=" << maxDiff
              << " ms=" << r.elapsedMs << "\n";

    // Velocity prolongation should reduce fine-level (L2) Newton iterations and stay close to baseline
    return r.newtonItersByLevel[2] <= directNewtonTotal && rmsDiff < 0.05;
}

bool checkPhase4DerivativesAndCCD() {
    const double scale = 0.02 * 0.02;
    BarrierEnergy barrier;
    FrictionEnergy friction;

    // 1. Floor barrier FD check
    {
        ClothState s;
        buildClothTossFlatScene(s, 4);
        std::vector<Vec3> x = s.positions;
        for (int i = 0; i < s.numVertices; ++i) {
            x[i].y = s.floorY + 0.003 + 0.0005 * (i % 5);
        }
        if (!checkEnergyDerivatives(barrier, s, x, scale, 1e-7, 1e-4)) {
            std::cerr << "FAILED: Floor BarrierEnergy FD\n";
            return false;
        }
    }

    // 2. Cube collider (Vertex-Box + Cube-Corner PT + Cloth-Edge/Cube-Edge EE) FD check
    {
        ClothState s;
        buildClothTossCubeScene(s, 4);
        s.enableSelfCollision = false;
        s.dHat = 0.05;
        std::vector<Vec3> x = s.positions;
        // Shift cloth just above top & overhanging side edge of cube so face/edge/corner contact triggers
        for (int i = 0; i < s.numVertices; ++i) {
            x[i].x += 0.12;
            x[i].y = s.cube.center.y + s.cube.halfExtents.y + 0.015 + 0.002 * ((i * 7) % 5);
            x[i].z = s.cube.center.z + 0.10 + (s.positions[i].z - (-0.60));
        }
        if (!checkEnergyDerivatives(barrier, s, x, scale, 1e-7, 1e-4)) {
            std::cerr << "FAILED: Cube BarrierEnergy FD\n";
            return false;
        }
    }

    // 3. Self-collision PT & EE FD check
    {
        ClothState s;
        buildClothTossFlatScene(s, 4);
        s.hasFloor = false;
        s.cube.enabled = false;
        s.enableSelfCollision = true;
        s.selfDHat = 0.05;
        // Fold upper rows cleanly back over lower rows with 0.015 m vertical separation
        std::vector<Vec3> x = s.positions;
        for (int j = 0; j <= s.nSeg; ++j) {
            for (int i = 0; i <= s.nSeg; ++i) {
                int idx = j * (s.nSeg + 1) + i;
                if (j >= 3) {
                    x[idx].z = s.positions[(2 * 2 - j) * (s.nSeg + 1) + i].z + 0.013;
                    x[idx].y += 0.018;
                    x[idx].x += 0.011;
                }
            }
        }
        if (!checkEnergyDerivatives(barrier, s, x, scale, 1e-7, 1e-4)) {
            std::cerr << "FAILED: Self-collision BarrierEnergy FD\n";
            return false;
        }
    }

    // 4. FrictionEnergy FD check (both u < u0 stick and u >= u0 slip)
    {
        ClothState s;
        buildClothTossFlatScene(s, 4);
        std::vector<Vec3> xRef = s.positions;
        for (int i = 0; i < s.numVertices; ++i) {
            xRef[i].y = s.floorY + 0.003;
        }
        BarrierEnergy::updateFrictionContacts(s, xRef);
        if (s.frictionContacts.empty()) {
            std::cerr << "FAILED: Expected non-empty floor friction contacts\n";
            return false;
        }
        std::vector<Vec3> x = xRef;
        // Mix stick (< dt*eps_v) and slip (>= dt*eps_v) displacements
        for (int i = 0; i < s.numVertices; ++i) {
            const double disp = (i % 2 == 0) ? 1e-4 : 2e-3;
            x[i].x += disp;
            x[i].z += 0.5 * disp;
        }
        if (!checkEnergyDerivatives(friction, s, x, scale, 1e-8, 1e-4)) {
            std::cerr << "FAILED: FrictionEnergy FD\n";
            return false;
        }
    }

    // 5. CCD intersection-free step filter verification (floor + cube)
    {
        ClothState s;
        buildClothTossCubeScene(s, 4);
        std::vector<Vec3> x = s.positions;
        for (int i = 0; i < s.numVertices; ++i) {
            x[i].y = s.cube.center.y + s.cube.halfExtents.y + 0.01;
            x[i].z = s.cube.center.z + (s.positions[i].z - (-0.60));
        }
        std::vector<Vec3> p(s.numVertices, Vec3{0.0, -2.0, 0.0});
        double alpha = barrier.initStepSize(s, x, p);
        std::cout << "[Test] CCD Floor+Cube alpha=" << alpha << "\n";
        if (!(alpha > 0.0 && alpha < 0.02)) {
            std::cerr << "FAILED: Expected CCD alpha in (0, 0.02), got " << alpha << "\n";
            return false;
        }
        for (int i = 0; i < s.numVertices; ++i) {
            Vec3 next = x[i] + alpha * p[i];
            if (next.y <= s.floorY) return false;
            const bool inCubeX = std::abs(next.x - s.cube.center.x) <= s.cube.halfExtents.x;
            const bool inCubeY = std::abs(next.y - s.cube.center.y) <= s.cube.halfExtents.y;
            const bool inCubeZ = std::abs(next.z - s.cube.center.z) <= s.cube.halfExtents.z;
            if (inCubeX && inCubeY && inCubeZ) return false;
        }
    }

    // 6. Edge-Edge and Cube-Corner Point-Triangle CCD tests (ALL vertices outside cube!)
    {
        ClothState s;
        buildClothTossCubeScene(s, 2); // edge step 0.5m -> vertices at x in {-0.5, 0, +0.5} or scale to {-0.3, +0.3}
        // Position all vertices at |x - c.x| >= 0.30 (> halfExtent 0.25) so boxVertexCCD == 1.0,
        // while middle cloth quads/edges straddle over the cube top corners/edges and move down.
        std::vector<Vec3> x = s.positions;
        for (int j = 0; j <= 2; ++j) {
            for (int i = 0; i <= 2; ++i) {
                int idx = j * 3 + i;
                x[idx].x = s.cube.center.x + (i == 0 ? -0.35 : (i == 1 ? 0.35 : 0.70));
                x[idx].y = s.cube.center.y + s.cube.halfExtents.y + 0.01;
                x[idx].z = s.cube.center.z + (j - 1) * 0.35;
            }
        }
        std::vector<Vec3> p(s.numVertices, Vec3{0.0, -0.5, 0.0});
        double alpha = barrier.initStepSize(s, x, p);
        if (!(alpha > 0.0 && alpha < 0.05)) {
            std::cerr << "FAILED: Expected Cube Edge/Corner CCD alpha in (0, 0.05), got " << alpha << "\n";
            return false;
        }
    }

    return true;
}

bool checkPhase4ScenesAndPD() {
    // 1. Scene 2: Cloth Toss onto Flat Surface (forward simulation + friction + floor barrier)
    {
        ClothSolver solver;
        solver.initScene(SceneId::ClothTossFlat, 8);
        double minY = 1e9;
        double maxZ = -1e9;
        for (int s = 0; s < 55; ++s) {
            solver.step(0.02, 1);
            for (const auto& p : solver.state.positions) {
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
                minY = std::min(minY, p.y);
                maxZ = std::max(maxZ, p.z);
            }
        }
        double avgY = 0.0;
        for (const auto& p : solver.state.positions) avgY += p.y;
        avgY /= solver.state.numVertices;

        std::cout << "[Test] Scene 2 (ClothTossFlat, 55 steps): minY=" << minY
                  << " avgY=" << avgY << " maxZ=" << maxZ
                  << " barrierE=" << solver.stats.energyBarrier
                  << " frictionE=" << solver.stats.energyFriction << "\n";
        if (minY <= solver.state.floorY || avgY > solver.state.floorY + 0.06 || maxZ < 0.2) {
            std::cerr << "FAILED: ClothTossFlat landing/travel assertion\n";
            return false;
        }
    }

    // 2. Scene 3: Cloth Toss onto Cube (forward simulation + cube barrier + draping + PD)
    {
        auto segIntersectsBox = [](const Vec3& a, const Vec3& b, const CubeCollider& c) {
            double tMin = 0.0, tMax = 1.0;
            const Vec3 d = b - a;
            for (int k = 0; k < 3; ++k) {
                const double lo = c.center[k] - c.halfExtents[k] + 1e-6;
                const double hi = c.center[k] + c.halfExtents[k] - 1e-6;
                if (std::abs(d[k]) < 1e-12) {
                    if (a[k] < lo || a[k] > hi) return false;
                } else {
                    double t0 = (lo - a[k]) / d[k];
                    double t1 = (hi - a[k]) / d[k];
                    if (t0 > t1) std::swap(t0, t1);
                    tMin = std::max(tMin, t0);
                    tMax = std::min(tMax, t1);
                    if (tMin > tMax) return false;
                }
            }
            return tMin <= tMax;
        };

        ClothSolver solver;
        solver.initScene(SceneId::ClothTossCube, 8);
        const CubeCollider cube = solver.state.cube;
        double minDistFromCubeTop = 1e9;
        double maxY = -1e9;
        double minY = 1e9;
        for (int s = 0; s < 60; ++s) {
            solver.step(0.02, 1);
            for (const auto& p : solver.state.positions) {
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
                minY = std::min(minY, p.y);
                maxY = std::max(maxY, p.y);
                if (p.y <= solver.state.floorY) {
                    std::cerr << "FAILED: Scene 3 floor penetration y=" << p.y << "\n";
                    return false;
                }
                const bool inX = std::abs(p.x - cube.center.x) < cube.halfExtents.x - 1e-6;
                const bool inY = std::abs(p.y - cube.center.y) < cube.halfExtents.y - 1e-6;
                const bool inZ = std::abs(p.z - cube.center.z) < cube.halfExtents.z - 1e-6;
                if (inX && inY && inZ) {
                    std::cerr << "FAILED: Scene 3 vertex penetrated cube!\n";
                    return false;
                }
            }
            for (const auto& e : solver.state.edges) {
                if (segIntersectsBox(solver.state.positions[e.u], solver.state.positions[e.v], cube)) {
                    std::cerr << "FAILED: Scene 3 edge intersected cube interior!\n";
                    return false;
                }
            }
            if (!std::isfinite(solver.stats.totalEnergy)) {
                std::cerr << "FAILED: Scene 3 non-finite energy (triangle/edge cube intersection)!\n";
                return false;
            }
        }
        const double cubeTop = cube.center.y + cube.halfExtents.y;
        minDistFromCubeTop = maxY - cubeTop;
        std::cout << "[Test] Scene 3 (ClothTossCube, 60 steps): minY=" << minY
                  << " maxY=" << maxY << " (cubeTop=" << cubeTop
                  << ", clearance=" << minDistFromCubeTop
                  << ") barrierE=" << solver.stats.energyBarrier << "\n";
        // Center stays above cube top while overhanging sides drape downward below cube top
        if (maxY <= cubeTop || minY >= cubeTop - 0.05) {
            std::cerr << "FAILED: Scene 3 expected drape over cube (maxY > cubeTop and minY < cubeTop)\n";
            return false;
        }

        // Verify Progressive Dynamics rollout works on Scene 3 (inherits initialVelocity + cube + floor)
        ClothSolver pdSolver;
        pdSolver.initScene(SceneId::ClothTossCube, 8);
        pdSolver.initProgressive(1);
        ProgressiveRolloutStats pdStats = pdSolver.runProgressiveRollout(55, 0.02);
        double pdMaxY = -1e9;
        for (const auto& p : pdSolver.state.positions) {
            if (!std::isfinite(p.y) || p.y <= pdSolver.state.floorY) return false;
            pdMaxY = std::max(pdMaxY, p.y);
        }
        std::cout << "[Test] Scene 3 PD Rollout (L0->L1): L0_newton=" << pdStats.newtonItersByLevel[0]
                  << " L1_newton=" << pdStats.newtonItersByLevel[1]
                  << " pdMaxY=" << pdMaxY << "\n";
        if (pdMaxY <= cubeTop) return false;
    }

    // 3. Scene 4: Cloth Twist (moving opposite-edge DBCs + self-collision + PD hierarchy)
    {
        const int nSeg = 8;
        const int steps = 60;
        const double dt = 0.02;

        ClothSolver solver;
        solver.initScene(SceneId::ClothTwist, nSeg);
        if (static_cast<int>(solver.state.dbcs.size()) != 2 * (nSeg + 1)) {
            std::cerr << "FAILED: Scene 4 expected 2*(nSeg+1) DBCs\n";
            return false;
        }
        for (int s = 0; s < steps; ++s) {
            solver.step(dt, 1);
            for (const auto& p : solver.state.positions) {
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                    std::cerr << "FAILED: Scene 4 non-finite vertex\n";
                    return false;
                }
            }
        }
        // Verify moving DBC targets tracked the twisted endpoints at t = steps * dt
        double maxDbcErr = 0.0;
        for (const auto& c : solver.state.dbcs) {
            maxDbcErr = std::max(maxDbcErr, (solver.state.positions[c.vertex] - c.target).norm());
        }
        // Verify right corner (j=0, i=0 -> z0=+0.5) rotated by +theta around twistCenterY
        const double theta = std::min(solver.state.twistRate * (steps * dt), solver.state.twistMaxAngle);
        const double expectedRightY = solver.state.twistCenterY - 0.5 * std::sin(theta);
        const double expectedLeftY = solver.state.twistCenterY + 0.5 * std::sin(theta);
        const double rightCornerErr = std::abs(solver.state.positions[0].y - expectedRightY);
        const double leftCornerErr = std::abs(solver.state.positions[nSeg].y - expectedLeftY);

        // Verify twist cap holds at twistMaxAngle (pi rad/end => 360 deg relative)
        ClothState capCheck = solver.state;
        updateSceneDBCs(capCheck, 10.0);
        if (std::abs(capCheck.dbcs[0].target.z - (-0.5)) > 1e-12 ||
            std::abs(capCheck.dbcs[0].target.y - capCheck.twistCenterY) > 1e-12) {
            std::cerr << "FAILED: Scene 4 twist cap assertion\n";
            return false;
        }

        std::cout << "[Test] Scene 4 (ClothTwist, 60 steps): maxDbcErr=" << maxDbcErr
                  << " rightY=" << solver.state.positions[0].y
                  << " leftY=" << solver.state.positions[nSeg].y
                  << " barrierE=" << solver.stats.energyBarrier << "\n";
        if (maxDbcErr > 1e-4 || rightCornerErr > 1e-3 || leftCornerErr > 1e-3) {
            std::cerr << "FAILED: Scene 4 moving DBC tracking error\n";
            return false;
        }

        // Verify Progressive Dynamics rollout across hierarchy levels (L0=2x2 -> L1=4x4 -> L2=8x8)
        ClothSolver pdSolver;
        pdSolver.initScene(SceneId::ClothTwist, nSeg);
        pdSolver.initProgressive(2);
        ProgressiveRolloutStats pdStats = pdSolver.runProgressiveRollout(steps, dt);
        if (pdSolver.getRolloutFrameCount() != steps + 1) return false;

        double maxPdDbcErr = 0.0;
        for (const auto& c : pdSolver.state.dbcs) {
            maxPdDbcErr = std::max(maxPdDbcErr, (pdSolver.state.positions[c.vertex] - c.target).norm());
        }
        double sumDiffSq = 0.0;
        for (int i = 0; i < pdSolver.state.numVertices; ++i) {
            if (!std::isfinite(pdSolver.state.positions[i].x)) return false;
            const double d = (pdSolver.state.positions[i] - solver.state.positions[i]).norm();
            sumDiffSq += d * d;
        }
        const double rmsDiff = std::sqrt(sumDiffSq / pdSolver.state.numVertices);
        std::cout << "[Test] Scene 4 PD Rollout (L0->L1->L2): L0_newton=" << pdStats.newtonItersByLevel[0]
                  << " L1_newton=" << pdStats.newtonItersByLevel[1]
                  << " L2_newton=" << pdStats.newtonItersByLevel[2]
                  << " rmsDiff=" << rmsDiff << " maxPdDbcErr=" << maxPdDbcErr << "\n";
        if (maxPdDbcErr > 1e-4 || rmsDiff > 0.05) {
            std::cerr << "FAILED: Scene 4 PD rollout accuracy/DBC check\n";
            return false;
        }
    }

    return true;
}

bool verifySensitivityFD(ClothSolver& solver, int level, const InverseOptConfig& cfg,
                         const std::vector<double>& theta, const char* label,
                         double eps = 1e-5, double tol = 1e-4) {
    solver.state.newtonTol = 1e-8;
    solver.state.pcgTol = 1e-10;
    InverseOptimizer opt;
    std::vector<double> gradAn;
    opt.evaluateRolloutAndGradient(solver, level, cfg, theta, theta, gradAn);

    const int dim = static_cast<int>(theta.size());
    std::vector<double> gradFD(dim, 0.0);
    std::vector<double> dummyGrad;
    for (int p = 0; p < dim; ++p) {
        std::vector<double> tp = theta, tm = theta;
        tp[p] += eps;
        tm[p] -= eps;
        double lp = opt.evaluateRolloutAndGradient(solver, level, cfg, tp, theta, dummyGrad);
        double lm = opt.evaluateRolloutAndGradient(solver, level, cfg, tm, theta, dummyGrad);
        gradFD[p] = (lp - lm) / (2.0 * eps);
    }

    double maxDiff = 0.0;
    double maxMag = 0.0;
    for (int p = 0; p < dim; ++p) {
        maxDiff = std::max(maxDiff, std::abs(gradAn[p] - gradFD[p]));
        maxMag = std::max({maxMag, std::abs(gradAn[p]), std::abs(gradFD[p])});
    }
    double relErr = maxDiff / std::max(1.0, maxMag);
    std::cout << "[InverseFD] " << label << " relErr=" << relErr
              << " (an0=" << gradAn[0] << " fd0=" << gradFD[0] << ")\n";
    return relErr < tol;
}

bool checkInverseSensitivityFD() {
    // 1. HangingCloth WIND on Direct Finest Mesh (L=0, 8 steps)
    {
        ClothSolver solver;
        solver.initScene(SceneId::HangingCloth, 6);
        solver.initProgressive(0);
        InverseOptConfig cfg;
        cfg.hierarchyLevels = 0;
        cfg.paramType = InverseContext::ParameterType::WIND;
        cfg.numSteps = 8;
        cfg.dt = 0.02;
        cfg.regWeight = 1e-3;
        std::vector<double> theta = {0.3, 0.5, 2.5};
        if (!verifySensitivityFD(solver, 0, cfg, theta, "Hanging WIND (Fine L=0)")) return false;
    }

    // 2. HangingCloth WIND on Coarse Proxy Level (l=0 of L=1, 8 steps)
    {
        ClothSolver solver;
        solver.initScene(SceneId::HangingCloth, 8);
        solver.initProgressive(1);
        InverseOptConfig cfg;
        cfg.hierarchyLevels = 1;
        cfg.paramType = InverseContext::ParameterType::WIND;
        cfg.numSteps = 8;
        cfg.dt = 0.02;
        cfg.regWeight = 1e-3;
        std::vector<double> theta = {0.2, 0.8, 3.0};
        if (!verifySensitivityFD(solver, 0, cfg, theta, "Hanging WIND (Coarse l=0)")) return false;
    }

    // 3. ClothTossFlat V0 (10 steps)
    {
        ClothSolver solver;
        solver.initScene(SceneId::ClothTossFlat, 6);
        solver.initProgressive(0);
        InverseOptConfig cfg;
        cfg.hierarchyLevels = 0;
        cfg.paramType = InverseContext::ParameterType::V0;
        cfg.numSteps = 10;
        cfg.dt = 0.02;
        cfg.regWeight = 1e-3;
        std::vector<double> theta = {0.1, 0.7, 1.6};
        if (!verifySensitivityFD(solver, 0, cfg, theta, "Toss V0 (Fine L=0)")) return false;
    }

    // 4. V0_WIND (6 params)
    {
        ClothSolver solver;
        solver.initScene(SceneId::ClothTossFlat, 4);
        solver.initProgressive(0);
        InverseOptConfig cfg;
        cfg.hierarchyLevels = 0;
        cfg.paramType = InverseContext::ParameterType::V0_WIND;
        cfg.numSteps = 6;
        cfg.dt = 0.02;
        cfg.regWeight = 1e-3;
        std::vector<double> theta = {0.1, 0.6, 1.4, 0.5, 0.2, -0.3};
        if (!verifySensitivityFD(solver, 0, cfg, theta, "Toss V0_WIND (6-DOF)")) return false;
    }

    // 5. V0_4 (12 params)
    {
        ClothSolver solver;
        solver.initScene(SceneId::ClothTossFlat, 4);
        solver.initProgressive(0);
        InverseOptConfig cfg;
        cfg.hierarchyLevels = 0;
        cfg.paramType = InverseContext::ParameterType::V0_4;
        cfg.numSteps = 6;
        cfg.dt = 0.02;
        cfg.regWeight = 1e-3;
        std::vector<double> theta = {
            0.0, 0.6, 1.5,
            0.1, 0.7, 1.6,
           -0.1, 0.5, 1.4,
            0.2, 0.8, 1.7
        };
        if (!verifySensitivityFD(solver, 0, cfg, theta, "Toss V0_4 (12-DOF)")) return false;
    }

    return true;
}

bool checkInverseOptimization() {
    // 1. Direct Fine Optimization (L = 0, ADAM) on Hanging Cloth -> 40 deg target
    {
        ClothSolver solver;
        solver.initScene(SceneId::HangingCloth, 8);
        solver.state.windDir = Vec3{0.0, 0.0, 1.0};
        solver.state.windType = 1;

        InverseOptConfig cfg;
        cfg.hierarchyLevels = 0;
        cfg.paramType = InverseContext::ParameterType::WIND;
        cfg.optimizerType = OptimizerType::ADAM;
        cfg.numSteps = 30;
        cfg.dt = 0.02;
        cfg.maxIters = 15;
        cfg.learningRate = 1.25;
        cfg.lossTol = 1e-3;
        cfg.regWeight = 1e-5;

        InverseOptimizer opt;
        opt.start(solver, cfg);
        while (opt.step(solver)) {
        }
        const auto& st = opt.status();
        double initLoss = st.history.front().loss;
        double finalLoss = st.loss;
        std::cout << "[InverseOpt] Hanging Direct (L=0, ADAM): iters=" << st.iteration
                  << " initLoss=" << initLoss << " finalLoss=" << finalLoss
                  << " wind=(" << st.params[0] << ", " << st.params[1] << ", " << st.params[2] << ")\n";
        if (!(finalLoss < 0.05 * initLoss && st.history.size() >= 2)) return false;
    }

    // 2. Unified Progressive Inverse Pipeline (L = 2, ADAM) on Hanging Cloth
    {
        ClothSolver solver;
        solver.initScene(SceneId::HangingCloth, 8);
        solver.state.windDir = Vec3{0.0, 0.0, 1.0};
        solver.state.windType = 1;

        InverseOptConfig cfg;
        cfg.hierarchyLevels = 2;
        cfg.paramType = InverseContext::ParameterType::WIND;
        cfg.optimizerType = OptimizerType::ADAM;
        cfg.numSteps = 30;
        cfg.dt = 0.02;
        cfg.maxIters = 15;
        cfg.learningRate = 1.25;
        cfg.lossTol = 1e-3;
        cfg.regWeight = 1e-5;

        InverseOptimizer opt;
        opt.start(solver, cfg);
        while (opt.step(solver)) {
        }
        const auto& st = opt.status();
        double initLoss = st.history.front().loss;
        double finalLoss = st.loss;
        std::cout << "[InverseOpt] Hanging Progressive (L=2, ADAM): iters=" << st.iteration
                  << " startLvl=" << st.history.front().level
                  << " endLvl=" << st.history.back().level
                  << " initLoss=" << initLoss << " finalLoss=" << finalLoss << "\n";
        if (st.history.front().level != 0 || st.history.back().level != 2) return false;
        if (!(finalLoss < 0.05 * initLoss)) return false;
    }

    // 3. L-BFGS Optimizer Check (L = 0)
    {
        ClothSolver solver;
        solver.initScene(SceneId::HangingCloth, 8);
        solver.state.windDir = Vec3{0.0, 0.0, 1.0};
        solver.state.windType = 1;

        InverseOptConfig cfg;
        cfg.hierarchyLevels = 0;
        cfg.paramType = InverseContext::ParameterType::WIND;
        cfg.optimizerType = OptimizerType::LBFGS;
        cfg.numSteps = 30;
        cfg.dt = 0.02;
        cfg.maxIters = 15;
        cfg.learningRate = 1.0;
        cfg.lossTol = 1e-3;
        cfg.regWeight = 1e-5;

        InverseOptimizer opt;
        opt.start(solver, cfg);
        while (opt.step(solver)) {
        }
        const auto& st = opt.status();
        double initLoss = st.history.front().loss;
        double finalLoss = st.loss;
        std::cout << "[InverseOpt] Hanging Direct (L=0, L-BFGS): iters=" << st.iteration
                  << " initLoss=" << initLoss << " finalLoss=" << finalLoss << "\n";
        if (!(finalLoss < 0.1 * initLoss)) return false;
    }

    // 4. Cloth Toss Flat V0 Optimization (Progressive L = 1)
    {
        ClothSolver solver;
        solver.initScene(SceneId::ClothTossFlat, 8);
        const Vec3 perturbedV0{0.2, 0.7, 1.1};
        solver.state.initialVelocity = perturbedV0;
        solver.state.initVelocities.assign(solver.state.numVertices, perturbedV0);

        InverseOptConfig cfg;
        cfg.hierarchyLevels = 1;
        cfg.paramType = InverseContext::ParameterType::V0;
        cfg.optimizerType = OptimizerType::ADAM;
        cfg.numSteps = 25;
        cfg.dt = 0.02;
        cfg.maxIters = 15;
        cfg.learningRate = 0.25;
        cfg.lossTol = 5e-3;
        cfg.regWeight = 1e-5;

        InverseOptimizer opt;
        opt.start(solver, cfg);
        while (opt.step(solver)) {
        }
        const auto& st = opt.status();
        double initLoss = st.history.front().loss;
        double finalLoss = st.loss;
        std::cout << "[InverseOpt] TossFlat Progressive (L=1, V0): iters=" << st.iteration
                  << " initLoss=" << initLoss << " finalLoss=" << finalLoss
                  << " v0=(" << st.params[0] << ", " << st.params[1] << ", " << st.params[2] << ")\n";
        if (!(finalLoss < 0.15 * initLoss)) return false;
    }

    // 5. Incremental per-step rollout API matches synchronous InverseOptimizer::step
    {
        ClothSolver sSync, sInc;
        sSync.initScene(SceneId::HangingCloth, 6);
        sSync.state.windDir = Vec3{0.0, 0.0, 1.0};
        sSync.state.windType = 1;
        sInc.initScene(SceneId::HangingCloth, 6);
        sInc.state.windDir = Vec3{0.0, 0.0, 1.0};
        sInc.state.windType = 1;

        InverseOptConfig cfg;
        cfg.hierarchyLevels = 1;
        cfg.paramType = InverseContext::ParameterType::WIND;
        cfg.optimizerType = OptimizerType::LBFGS;
        cfg.numSteps = 10;
        cfg.dt = 0.02;
        cfg.maxIters = 3;
        cfg.learningRate = 1.0;

        InverseOptimizer optSync, optInc;
        optSync.start(sSync, cfg);
        while (optSync.step(sSync)) {
        }

        int stepCalls = 0;
        optInc.startIncremental(sInc, cfg);
        while (optInc.isRunning()) {
            bool iterDone = false;
            optInc.stepIncremental(sInc, &iterDone);
            stepCalls++;
        }
        if (stepCalls < cfg.numSteps * cfg.maxIters) {
            std::cerr << "FAILED: Expected >= " << (cfg.numSteps * cfg.maxIters)
                      << " incremental steps, got " << stepCalls << "\n";
            return false;
        }
        const double diff = std::abs(optSync.status().loss - optInc.status().loss);
        if (diff > 1e-10) {
            std::cerr << "FAILED: Incremental vs sync inverse loss mismatch " << diff << "\n";
            return false;
        }
    }

    return true;
}

} // namespace

int main() {
    if (!checkLinearSolver()) {
        std::cerr << "FAILED: checkLinearSolver\n";
        return 1;
    }
    if (!checkSceneTopology()) {
        std::cerr << "FAILED: checkSceneTopology\n";
        return 1;
    }
    if (!checkSolverSmoke()) {
        std::cerr << "FAILED: checkSolverSmoke\n";
        return 1;
    }
    if (!checkPhysicsBehavior()) {
        std::cerr << "FAILED: checkPhysicsBehavior\n";
        return 1;
    }
    if (!checkProlongationOperators()) {
        std::cerr << "FAILED: checkProlongationOperators\n";
        return 1;
    }
    if (!checkProxyDerivatives()) {
        std::cerr << "FAILED: checkProxyDerivatives\n";
        return 1;
    }
    if (!checkProgressiveRollout()) {
        std::cerr << "FAILED: checkProgressiveRollout\n";
        return 1;
    }
    if (!checkPhase4DerivativesAndCCD()) {
        std::cerr << "FAILED: checkPhase4DerivativesAndCCD\n";
        return 1;
    }
    if (!checkPhase4ScenesAndPD()) {
        std::cerr << "FAILED: checkPhase4ScenesAndPD\n";
        return 1;
    }
    if (!checkInverseSensitivityFD()) {
        std::cerr << "FAILED: checkInverseSensitivityFD\n";
        return 1;
    }
    if (!checkInverseOptimization()) {
        std::cerr << "FAILED: checkInverseOptimization\n";
        return 1;
    }
    std::cout << "ALL CLOTH PHASE 1 + PHASE 2 + PHASE 3 + PHASE 4 TESTS PASSED\n";
    return 0;
}
