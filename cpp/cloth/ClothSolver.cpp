#include "ClothSolver.h"

#include "energies/ARAPMembraneEnergy.h"
#include "energies/BarrierEnergy.h"
#include "energies/BodyForceEnergy.h"
#include "energies/DBCEnergy.h"
#include "energies/DihedralBendingEnergy.h"
#include "energies/FrictionEnergy.h"
#include "energies/InertiaEnergy.h"
#include "energies/WindEnergy.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace cloth {

namespace {
constexpr uint32_t kFineProxyEnergyMask = ENERGY_MEMBRANE | ENERGY_BENDING;

bool isFineProxyEnergy(uint32_t flag) {
    return (flag & kFineProxyEnergyMask) != 0;
}

void recordEnergyStat(uint32_t flag, double v, SolverStats* outBreakdown) {
    if (!outBreakdown) return;
    switch (flag) {
        case ENERGY_INERTIA:  outBreakdown->energyInertia = v; break;
        case ENERGY_GRAVITY:  outBreakdown->energyGravity = v; break;
        case ENERGY_DBC:      outBreakdown->energyDBC = v; break;
        case ENERGY_MEMBRANE: outBreakdown->energyMembrane = v; break;
        case ENERGY_BENDING:  outBreakdown->energyBending = v; break;
        case ENERGY_WIND:     outBreakdown->energyWind = v; break;
        case ENERGY_BARRIER:  outBreakdown->energyBarrier = v; break;
        case ENERGY_FRICTION: outBreakdown->energyFriction = v; break;
        default: break;
    }
}

void resetBreakdownStats(SolverStats* outBreakdown) {
    if (!outBreakdown) return;
    outBreakdown->energyInertia = 0.0;
    outBreakdown->energyGravity = 0.0;
    outBreakdown->energyDBC = 0.0;
    outBreakdown->energyMembrane = 0.0;
    outBreakdown->energyBending = 0.0;
    outBreakdown->energyWind = 0.0;
    outBreakdown->energyBarrier = 0.0;
    outBreakdown->energyFriction = 0.0;
}
} // namespace

ClothSolver::ClothSolver() {
    energies_.push_back(std::make_unique<InertiaEnergy>());
    energies_.push_back(std::make_unique<BodyForceEnergy>());
    energies_.push_back(std::make_unique<DBCEnergy>());
    energies_.push_back(std::make_unique<ARAPMembraneEnergy>());
    energies_.push_back(std::make_unique<DihedralBendingEnergy>());
    energies_.push_back(std::make_unique<WindEnergy>());
    energies_.push_back(std::make_unique<BarrierEnergy>());
    energies_.push_back(std::make_unique<FrictionEnergy>());

    initScene(SceneId::HangingCloth, 20);
}

void ClothSolver::initScene(SceneId sceneId, int nSeg) {
    buildScene(sceneId, state, nSeg);
    for (auto& e : energies_) {
        e->precompute(state);
    }

    auto couplings = buildHessianCouplings(state);
    hessian_.initSparsity(state.numVertices, couplings);

    grad_.assign(state.numVertices, Vec3{0.0, 0.0, 0.0});
    negGrad_.assign(state.numVertices, Vec3{0.0, 0.0, 0.0});
    searchDir_.assign(state.numVertices, Vec3{0.0, 0.0, 0.0});
    trialX_.assign(state.numVertices, Vec3{0.0, 0.0, 0.0});

    pdRunning_ = false;
    pdCurrentLevel_ = 0;
    pdLastSteppedLevel_ = 0;
    pdCurrentStep_ = 0;
    pdTargetSteps_ = 0;
    inverseRunning_ = false;
    inverseActiveLevel_ = 0;
    hierarchy_.build(state, 0);

    stats = SolverStats{};
    stats.totalEnergy = evalEnergy(state.positions, state.dt * state.dt, &stats);
}

void ClothSolver::reset() {
    const int numCoarse = hierarchy_.finestLevelIndex();
    initScene(state.sceneId, state.nSeg);
    if (numCoarse > 0) {
        initProgressive(numCoarse);
    }
}

void ClothSolver::initProgressive(int numCoarseLevels) {
    pdRunning_ = false;
    hierarchy_.build(state, numCoarseLevels);
    pdCurrentLevel_ = hierarchy_.finestLevelIndex();
    pdLastSteppedLevel_ = hierarchy_.finestLevelIndex();
    pdCurrentStep_ = 0;
    proxyFineX_.assign(state.numVertices, Vec3{0.0, 0.0, 0.0});
    proxyFineGrad_.assign(state.numVertices, Vec3{0.0, 0.0, 0.0});
}

int ClothSolver::getActiveLevelIndex() const {
    if (pdRunning_) return pdLastSteppedLevel_;
    if (inverseRunning_) return inverseActiveLevel_;
    return hierarchy_.finestLevelIndex();
}

const ClothState& ClothSolver::activeLevelState() const {
    if (pdRunning_ && pdLastSteppedLevel_ >= 0 && pdLastSteppedLevel_ < hierarchy_.levelCount()) {
        return hierarchy_.level(pdLastSteppedLevel_).state;
    }
    if (inverseRunning_ && inverseActiveLevel_ >= 0 && inverseActiveLevel_ < hierarchy_.levelCount()) {
        return hierarchy_.level(inverseActiveLevel_).state;
    }
    return state;
}

void ClothSolver::setTargetAngle(double angleDeg) {
    updateHangingClothTargetAngle(state, angleDeg);
    for (int l = 0; l < hierarchy_.levelCount(); ++l) {
        hierarchy_.level(l).state.targetAngleDeg = angleDeg;
        if (l == hierarchy_.finestLevelIndex()) {
            updateHangingClothTargetAngle(hierarchy_.level(l).state, angleDeg);
        }
    }
}

void ClothSolver::setInverseActiveLevel(bool running, int level) {
    inverseRunning_ = running;
    inverseActiveLevel_ = std::clamp(level, 0, std::max(0, hierarchy_.levelCount() - 1));
}

void ClothSolver::stepLevelForInverse(int level, double dt, const std::vector<Vec3>* customTildeX) {
    stepLevelSingle(level, dt, customTildeX);
}

void ClothSolver::assembleEndOfStepHessian(int level, double dt, BlockCSRMatrix& H, bool projectPD,
                                           std::vector<uint8_t>& outSatisfiedMask) const {
    const HierarchyLevel& lvl = hierarchy_.level(level);
    const ClothState& lState = lvl.state;
    const int nV = lState.numVertices;
    const double scale = dt * dt;
    const bool enforceDBC = (energyMask & ENERGY_DBC) != 0;

    outSatisfiedMask.assign(nV, 0);
    if (enforceDBC) {
        for (size_t i = 0; i < lState.dbcs.size(); ++i) {
            if (lState.dbcSatisfied[i]) {
                outSatisfiedMask[lState.dbcs[i].vertex] = 1;
            }
        }
    }

    std::vector<EdgePair> dyn;
    if ((energyMask & ENERGY_BARRIER) != 0 && lState.enableSelfCollision) {
        dyn = BarrierEnergy::collectDynamicCouplings(lState, lState.positions);
    }

    if (level == hierarchy_.finestLevelIndex()) {
        auto couplings = buildHessianCouplings(lState);
        couplings.insert(couplings.end(), dyn.begin(), dyn.end());
        H.initSparsity(nV, couplings);
    } else {
        H.initProxySparsity(lvl.pToFinest, hierarchy_.finestProxyHessian(), dyn);
    }

    evalProxyHessian(level, lState.positions, scale, H, projectPD);
}

double ClothSolver::evalEnergy(const std::vector<Vec3>& x, double scale,
                               SolverStats* outBreakdown) const {
    double total = 0.0;
    resetBreakdownStats(outBreakdown);

    for (const auto& e : energies_) {
        if ((energyMask & e->flag()) == 0) continue;
        double v = e->val(state, x, scale);
        total += v;
        recordEnergyStat(e->flag(), v, outBreakdown);
    }
    return total;
}

void ClothSolver::evalGradient(const std::vector<Vec3>& x, double scale,
                               std::vector<Vec3>& grad) const {
    grad.assign(state.numVertices, Vec3{0.0, 0.0, 0.0});
    for (const auto& e : energies_) {
        if ((energyMask & e->flag()) == 0) continue;
        e->addGrad(state, x, scale, grad);
    }
}

void ClothSolver::evalHessian(const std::vector<Vec3>& x, double scale,
                              BlockCSRMatrix& H, bool projectPD) const {
    H.zero();
    for (const auto& e : energies_) {
        if ((energyMask & e->flag()) == 0) continue;
        e->addHess(state, x, scale, H, projectPD);
    }
}

double ClothSolver::evalProxyEnergy(int level, const std::vector<Vec3>& xCoarse, double scale,
                                    SolverStats* outBreakdown) const {
    const int L = hierarchy_.finestLevelIndex();
    if (level < 0 || level >= L) {
        const ClothState& targetState = (level == L && hierarchy_.levelCount() > 0)
            ? hierarchy_.finestLevel().state
            : state;
        double total = 0.0;
        resetBreakdownStats(outBreakdown);
        for (const auto& e : energies_) {
            if ((energyMask & e->flag()) == 0) continue;
            double v = e->val(targetState, xCoarse, scale);
            total += v;
            recordEnergyStat(e->flag(), v, outBreakdown);
        }
        return total;
    }

    const HierarchyLevel& lvl = hierarchy_.level(level);
    const ClothState& fineState = hierarchy_.finestLevel().state;
    lvl.pToFinest.apply(xCoarse, proxyFineX_);

    double total = 0.0;
    resetBreakdownStats(outBreakdown);

    for (const auto& e : energies_) {
        if ((energyMask & e->flag()) == 0) continue;
        double v = isFineProxyEnergy(e->flag())
            ? e->val(fineState, proxyFineX_, scale)
            : e->val(lvl.state, xCoarse, scale);
        total += v;
        recordEnergyStat(e->flag(), v, outBreakdown);
    }
    return total;
}

void ClothSolver::evalProxyGradient(int level, const std::vector<Vec3>& xCoarse, double scale,
                                    std::vector<Vec3>& gradCoarse) const {
    const int L = hierarchy_.finestLevelIndex();
    if (level < 0 || level >= L) {
        const ClothState& targetState = (level == L && hierarchy_.levelCount() > 0)
            ? hierarchy_.finestLevel().state
            : state;
        gradCoarse.assign(targetState.numVertices, Vec3{0.0, 0.0, 0.0});
        for (const auto& e : energies_) {
            if ((energyMask & e->flag()) == 0) continue;
            e->addGrad(targetState, xCoarse, scale, gradCoarse);
        }
        return;
    }

    const HierarchyLevel& lvl = hierarchy_.level(level);
    const ClothState& fineState = hierarchy_.finestLevel().state;
    gradCoarse.assign(lvl.state.numVertices, Vec3{0.0, 0.0, 0.0});

    bool hasFine = false;
    for (const auto& e : energies_) {
        if ((energyMask & e->flag()) == 0) continue;
        if (isFineProxyEnergy(e->flag())) {
            hasFine = true;
        } else {
            e->addGrad(lvl.state, xCoarse, scale, gradCoarse);
        }
    }

    if (hasFine) {
        lvl.pToFinest.apply(xCoarse, proxyFineX_);
        proxyFineGrad_.assign(fineState.numVertices, Vec3{0.0, 0.0, 0.0});
        for (const auto& e : energies_) {
            if ((energyMask & e->flag()) == 0) continue;
            if (isFineProxyEnergy(e->flag())) {
                e->addGrad(fineState, proxyFineX_, scale, proxyFineGrad_);
            }
        }
        lvl.pToFinest.applyTransposeAccum(proxyFineGrad_, gradCoarse);
    }
}

void ClothSolver::evalProxyHessian(int level, const std::vector<Vec3>& xCoarse, double scale,
                                   BlockCSRMatrix& HCoarse, bool projectPD) const {
    const int L = hierarchy_.finestLevelIndex();
    if (level < 0 || level >= L) {
        const ClothState& targetState = (level == L && hierarchy_.levelCount() > 0)
            ? hierarchy_.finestLevel().state
            : state;
        HCoarse.zero();
        for (const auto& e : energies_) {
            if ((energyMask & e->flag()) == 0) continue;
            e->addHess(targetState, xCoarse, scale, HCoarse, projectPD);
        }
        return;
    }

    const HierarchyLevel& lvl = hierarchy_.level(level);
    const ClothState& fineState = hierarchy_.finestLevel().state;
    HCoarse.zero();

    bool hasFine = false;
    for (const auto& e : energies_) {
        if ((energyMask & e->flag()) == 0) continue;
        if (isFineProxyEnergy(e->flag())) {
            hasFine = true;
        } else {
            e->addHess(lvl.state, xCoarse, scale, HCoarse, projectPD);
        }
    }

    if (hasFine) {
        lvl.pToFinest.apply(xCoarse, proxyFineX_);
        BlockCSRMatrix& hFine = const_cast<ProgressiveHierarchy&>(hierarchy_).finestProxyHessian();
        hFine.zero();
        for (const auto& e : energies_) {
            if ((energyMask & e->flag()) == 0) continue;
            if (isFineProxyEnergy(e->flag())) {
                e->addHess(fineState, proxyFineX_, scale, hFine, projectPD);
            }
        }
        BlockCSRMatrix::tripleProductAccum(lvl.pToFinest, hFine, HCoarse);
    }
}

void ClothSolver::step(double dt, int substeps) {
    if (substeps < 1) substeps = 1;
    double subDt = dt / static_cast<double>(substeps);
    for (int s = 0; s < substeps; ++s) {
        stepSingle(subDt);
    }
}

void ClothSolver::stepSingle(double dt) {
    state.dt = dt;
    const int nV = state.numVertices;
    const double scale = dt * dt;

    // Implicit Backward Euler inertial predictor: tildeX = x^k + dt * v^k
    state.prevPositions = state.positions;
    state.tildeX.resize(nV);
    for (int i = 0; i < nV; ++i) {
        state.tildeX[i] = state.positions[i] + dt * state.velocities[i];
    }

    updateSceneDBCs(state, state.elapsedTime + dt);
    WindEnergy::updateWind(state, state.elapsedTime);
    if ((energyMask & ENERGY_BARRIER) != 0 && (energyMask & ENERGY_FRICTION) != 0) {
        BarrierEnergy::updateFrictionContacts(state, state.positions);
    } else {
        state.frictionContacts.clear();
    }

    std::vector<Vec3> x = state.positions;
    int totalLineSearch = 0;
    int lastPcgIters = 0;
    double lastRes = 0.0;
    int iter = 0;
    const bool enforceDBC = (energyMask & ENERGY_DBC) != 0;
    const bool trackSelfDyn = (energyMask & ENERGY_BARRIER) != 0 && state.enableSelfCollision;
    bool hadDynCouplings = false;

    for (; iter < state.maxNewtonIters; ++iter) {
        int satisfiedCount = 0;
        std::vector<uint8_t> satisfiedMask(nV, 0);
        if (enforceDBC) {
            satisfiedCount = DBCEnergy::updateSatisfaction(state, x, state.newtonTol);
            for (size_t i = 0; i < state.dbcs.size(); ++i) {
                if (state.dbcSatisfied[i]) {
                    satisfiedMask[state.dbcs[i].vertex] = 1;
                }
            }
        }

        if (trackSelfDyn) {
            auto dyn = BarrierEnergy::collectDynamicCouplings(state, x);
            if (!dyn.empty() || hadDynCouplings) {
                auto couplings = buildHessianCouplings(state);
                couplings.insert(couplings.end(), dyn.begin(), dyn.end());
                hessian_.initSparsity(nV, couplings);
                hadDynCouplings = !dyn.empty();
            }
        }

        evalGradient(x, scale, grad_);
        evalHessian(x, scale, hessian_, /*projectPD=*/true);

        for (int i = 0; i < nV; ++i) {
            negGrad_[i] = -grad_[i];
        }
        if (enforceDBC) {
            hessian_.applyDBCProjection(satisfiedMask, negGrad_);
        }

        lastPcgIters = solvePCG(hessian_, negGrad_, searchDir_, state.pcgTol, state.maxPcgIters);

        double maxDisp = 0.0;
        for (int i = 0; i < nV; ++i) {
            maxDisp = std::max(maxDisp, searchDir_[i].maxAbs());
        }
        lastRes = (dt > 0.0) ? (maxDisp / dt) : maxDisp;
        const bool allDBCsSatisfied = !enforceDBC || (satisfiedCount == static_cast<int>(state.dbcs.size()));
        if (lastRes < state.newtonTol && allDBCsSatisfied) {
            ++iter;
            break;
        }

        double E0 = evalEnergy(x, scale);
        double alpha = 1.0;
        for (const auto& e : energies_) {
            if ((energyMask & e->flag()) == 0) continue;
            alpha = std::min(alpha, e->initStepSize(state, x, searchDir_));
        }

        while (alpha > 1e-6) {
            for (int i = 0; i < nV; ++i) {
                trialX_[i] = x[i] + alpha * searchDir_[i];
            }
            double E1 = evalEnergy(trialX_, scale);
            if (std::isfinite(E1) && E1 <= E0) {
                x.swap(trialX_);
                break;
            }
            alpha *= 0.5;
            ++totalLineSearch;
        }

        if (enforceDBC && lastRes < state.newtonTol && !allDBCsSatisfied) {
            DBCEnergy::updateStiffness(state);
        }

        if (alpha <= 1e-6) {
            break;
        }
    }

    state.positions = std::move(x);
    if (dt > 0.0) {
        for (int i = 0; i < nV; ++i) {
            state.velocities[i] = (state.positions[i] - state.prevPositions[i]) / dt;
        }
    }
    state.elapsedTime += dt;

    stats.stepCount += 1;
    stats.newtonIters = iter;
    stats.lineSearchSteps = totalLineSearch;
    stats.pcgIters = lastPcgIters;
    stats.residual = lastRes;
    stats.totalEnergy = evalEnergy(state.positions, scale, &stats);
}

void ClothSolver::stepLevelSingle(int level, double dt, const std::vector<Vec3>* customTildeX) {
    HierarchyLevel& lvl = hierarchy_.level(level);
    ClothState& lState = lvl.state;
    lState.dt = dt;
    const int nV = lState.numVertices;
    const double scale = dt * dt;

    lState.prevPositions = lState.positions;
    lState.tildeX.resize(nV);
    if (customTildeX && static_cast<int>(customTildeX->size()) == nV) {
        lState.tildeX = *customTildeX;
    } else {
        for (int i = 0; i < nV; ++i) {
            lState.tildeX[i] = lState.positions[i] + dt * lState.velocities[i];
        }
    }

    updateSceneDBCs(lState, lState.elapsedTime + dt);
    WindEnergy::updateWind(lState, lState.elapsedTime);
    if ((energyMask & ENERGY_BARRIER) != 0 && (energyMask & ENERGY_FRICTION) != 0) {
        BarrierEnergy::updateFrictionContacts(lState, lState.positions);
    } else {
        lState.frictionContacts.clear();
    }

    std::vector<Vec3> x = lState.positions;
    std::vector<Vec3> gradL(nV), negGradL(nV), dirL(nV), trialL(nV);
    int totalLineSearch = 0;
    int lastPcgIters = 0;
    double lastRes = 0.0;
    int iter = 0;
    const bool enforceDBC = (energyMask & ENERGY_DBC) != 0;
    const bool trackSelfDyn = (energyMask & ENERGY_BARRIER) != 0 && lState.enableSelfCollision;
    bool hadDynCouplings = false;

    for (; iter < lState.maxNewtonIters; ++iter) {
        int satisfiedCount = 0;
        std::vector<uint8_t> satisfiedMask(nV, 0);
        if (enforceDBC) {
            satisfiedCount = DBCEnergy::updateSatisfaction(lState, x, lState.newtonTol);
            for (size_t i = 0; i < lState.dbcs.size(); ++i) {
                if (lState.dbcSatisfied[i]) {
                    satisfiedMask[lState.dbcs[i].vertex] = 1;
                }
            }
        }

        if (trackSelfDyn) {
            auto dyn = BarrierEnergy::collectDynamicCouplings(lState, x);
            if (!dyn.empty() || hadDynCouplings) {
                if (level == hierarchy_.finestLevelIndex()) {
                    auto couplings = buildHessianCouplings(lState);
                    couplings.insert(couplings.end(), dyn.begin(), dyn.end());
                    lvl.hessian.initSparsity(nV, couplings);
                } else {
                    lvl.hessian.initProxySparsity(
                        lvl.pToFinest, hierarchy_.finestProxyHessian(), dyn);
                }
                hadDynCouplings = !dyn.empty();
            }
        }

        evalProxyGradient(level, x, scale, gradL);
        evalProxyHessian(level, x, scale, lvl.hessian, /*projectPD=*/true);

        for (int i = 0; i < nV; ++i) {
            negGradL[i] = -gradL[i];
        }
        if (enforceDBC) {
            lvl.hessian.applyDBCProjection(satisfiedMask, negGradL);
        }

        lastPcgIters = solvePCG(lvl.hessian, negGradL, dirL, lState.pcgTol, lState.maxPcgIters);

        double maxDisp = 0.0;
        for (int i = 0; i < nV; ++i) {
            maxDisp = std::max(maxDisp, dirL[i].maxAbs());
        }
        lastRes = (dt > 0.0) ? (maxDisp / dt) : maxDisp;
        const bool allDBCsSatisfied = !enforceDBC || (satisfiedCount == static_cast<int>(lState.dbcs.size()));
        if (lastRes < lState.newtonTol && allDBCsSatisfied) {
            ++iter;
            break;
        }

        double E0 = evalProxyEnergy(level, x, scale);
        double alpha = 1.0;
        for (const auto& e : energies_) {
            if ((energyMask & e->flag()) == 0) continue;
            alpha = std::min(alpha, e->initStepSize(lState, x, dirL));
        }

        while (alpha > 1e-6) {
            for (int i = 0; i < nV; ++i) {
                trialL[i] = x[i] + alpha * dirL[i];
            }
            double E1 = evalProxyEnergy(level, trialL, scale);
            if (std::isfinite(E1) && E1 <= E0) {
                x.swap(trialL);
                break;
            }
            alpha *= 0.5;
            ++totalLineSearch;
        }

        if (enforceDBC && lastRes < lState.newtonTol && !allDBCsSatisfied) {
            DBCEnergy::updateStiffness(lState);
        }

        if (alpha <= 1e-6) {
            break;
        }
    }

    lState.positions = std::move(x);
    if (dt > 0.0) {
        for (int i = 0; i < nV; ++i) {
            lState.velocities[i] = (lState.positions[i] - lState.prevPositions[i]) / dt;
        }
    }
    lState.elapsedTime += dt;

    // Prolongate coarse solution to finest mesh positions so renderer always has fine surface.
    if (level < hierarchy_.finestLevelIndex()) {
        lvl.pToFinest.apply(lState.positions, state.positions);
    } else {
        state.positions = lState.positions;
    }
    state.elapsedTime = lState.elapsedTime;

    stats.stepCount += 1;
    stats.newtonIters = iter;
    stats.lineSearchSteps = totalLineSearch;
    stats.pcgIters = lastPcgIters;
    stats.residual = lastRes;
    stats.totalEnergy = evalProxyEnergy(level, lState.positions, scale, &stats);
}

void ClothSolver::startProgressiveRollout(int numSteps, double dt) {
    if (hierarchy_.levelCount() == 0) {
        initProgressive(2);
    }

    const int nLevels = hierarchy_.levelCount();
    const int L = hierarchy_.finestLevelIndex();

    hierarchy_.syncParamsFromFinest(state);
    hierarchy_.resetKinematics();

    for (int l = 0; l < nLevels; ++l) {
        hierarchy_.level(l).trajectory.reserve(static_cast<size_t>(numSteps) + 1);
    }

    pdRunning_ = true;
    pdCurrentLevel_ = 0; // Coarsest level first (paper convention: 0 -> 1 -> ... -> L)
    pdLastSteppedLevel_ = 0;
    pdCurrentStep_ = 0;
    pdTargetSteps_ = std::max(1, numSteps);
    pdDt_ = dt;
    pdStartTime_ = std::chrono::steady_clock::now();

    pdStats_ = ProgressiveRolloutStats{};
    pdStats_.finestLevel = L;
    pdStats_.numSteps = pdTargetSteps_;
    pdStats_.newtonItersByLevel.assign(nLevels, 0);
    pdStats_.pcgItersByLevel.assign(nLevels, 0);
    pdStats_.vertexCountByLevel.assign(nLevels, 0);
    for (int l = 0; l < nLevels; ++l) {
        pdStats_.vertexCountByLevel[l] = hierarchy_.level(l).state.numVertices;
    }

    // Seed level 0 initial frame and sync rest state
    HierarchyLevel& lvl0 = hierarchy_.level(0);
    lvl0.trajectory.push_back(lvl0.state.positions);
    if (0 < L) {
        lvl0.pToFinest.apply(lvl0.state.positions, state.positions);
    } else {
        state.positions = lvl0.state.positions;
    }
    stats.stepCount = 0;
    stats.newtonIters = 0;
    stats.pcgIters = 0;
    stats.totalEnergy = evalProxyEnergy(0, lvl0.state.positions, dt * dt, &stats);
}

bool ClothSolver::stepProgressiveRollout() {
    if (!pdRunning_) return false;

    const int l = pdCurrentLevel_;
    const int L = hierarchy_.finestLevelIndex();
    HierarchyLevel& lvl = hierarchy_.level(l);
    pdLastSteppedLevel_ = l;

    if (l == 0) {
        stepLevelSingle(0, pdDt_, nullptr);
    } else {
        const HierarchyLevel& coarser = hierarchy_.level(l - 1);
        const int nCoarse = coarser.state.numVertices;
        const int nV = lvl.state.numVertices;

        pdDxCoarse_.resize(nCoarse);
        const auto& cCurr = coarser.trajectory[pdCurrentStep_];
        const auto& cNext = coarser.trajectory[pdCurrentStep_ + 1];
        for (int i = 0; i < nCoarse; ++i) {
            pdDxCoarse_[i] = cNext[i] - cCurr[i];
        }
        coarser.pToNextFiner.apply(pdDxCoarse_, pdDxFine_);

        pdCustomTildeX_.resize(nV);
        for (int i = 0; i < nV; ++i) {
            pdCustomTildeX_[i] = lvl.state.positions[i] + pdDxFine_[i];
        }
        stepLevelSingle(l, pdDt_, &pdCustomTildeX_);
    }

    lvl.trajectory.push_back(lvl.state.positions);
    pdStats_.newtonItersByLevel[l] += stats.newtonIters;
    pdStats_.pcgItersByLevel[l] += stats.pcgIters;

    pdCurrentStep_ += 1;

    if (pdCurrentStep_ >= pdTargetSteps_) {
        if (l < L) {
            pdCurrentLevel_ = l + 1;
            pdCurrentStep_ = 0;
            HierarchyLevel& nextLvl = hierarchy_.level(pdCurrentLevel_);
            nextLvl.trajectory.push_back(nextLvl.state.positions);
        } else {
            pdRunning_ = false;
            const HierarchyLevel& fineLvl = hierarchy_.finestLevel();
            state.positions = fineLvl.state.positions;
            state.prevPositions = fineLvl.state.prevPositions;
            state.velocities = fineLvl.state.velocities;
            state.elapsedTime = fineLvl.state.elapsedTime;
            state.dbcs = fineLvl.state.dbcs;
            state.dbcSatisfied = fineLvl.state.dbcSatisfied;
            const auto t1 = std::chrono::steady_clock::now();
            pdStats_.elapsedMs =
                std::chrono::duration<double, std::milli>(t1 - pdStartTime_).count();
        }
    }

    return pdRunning_;
}

ProgressiveRolloutStats ClothSolver::runProgressiveRollout(int numSteps, double dt) {
    startProgressiveRollout(numSteps, dt);
    while (stepProgressiveRollout()) {
    }
    return pdStats_;
}

int ClothSolver::getRolloutFrameCount() const {
    if (hierarchy_.levelCount() == 0) return 0;
    return static_cast<int>(hierarchy_.finestLevel().trajectory.size());
}

bool ClothSolver::loadRolloutFrame(int frameIdx) {
    if (hierarchy_.levelCount() == 0) return false;
    const auto& traj = hierarchy_.finestLevel().trajectory;
    if (frameIdx < 0 || frameIdx >= static_cast<int>(traj.size())) return false;
    state.positions = traj[frameIdx];
    return true;
}

} // namespace cloth
