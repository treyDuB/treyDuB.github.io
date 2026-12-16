#include "InverseDynamics.h"
#include "ClothScenes.h"
#include "energies/FrictionEnergy.h"
#include "energies/WindEnergy.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace cloth {

namespace {

inline void computeBilinearCornerWeights(int i, int j, int nSeg, double w[4]) {
    const double seg = static_cast<double>(std::max(1, nSeg));
    const double u = static_cast<double>(i) / seg;
    const double v = static_cast<double>(j) / seg;
    w[0] = (1.0 - u) * (1.0 - v);
    w[1] = u * (1.0 - v);
    w[2] = (1.0 - u) * v;
    w[3] = u * v;
}

inline double computeVectorNorm(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

} // namespace

int InverseOptimizer::paramDimension(InverseContext::ParameterType type) {
    switch (type) {
        case InverseContext::ParameterType::V0:      return 3;
        case InverseContext::ParameterType::WIND:    return 3;
        case InverseContext::ParameterType::V0_WIND: return 6;
        case InverseContext::ParameterType::V0_4:    return 12;
    }
    return 3;
}

void InverseOptimizer::extractParams(const ClothState& state,
                                     InverseContext::ParameterType type,
                                     std::vector<double>& outTheta) {
    const int dim = paramDimension(type);
    outTheta.assign(dim, 0.0);

    if (type == InverseContext::ParameterType::V0) {
        outTheta[0] = state.initialVelocity.x;
        outTheta[1] = state.initialVelocity.y;
        outTheta[2] = state.initialVelocity.z;
    } else if (type == InverseContext::ParameterType::WIND) {
        outTheta[0] = state.windDir.x;
        outTheta[1] = state.windDir.y;
        outTheta[2] = state.windDir.z;
    } else if (type == InverseContext::ParameterType::V0_WIND) {
        outTheta[0] = state.initialVelocity.x;
        outTheta[1] = state.initialVelocity.y;
        outTheta[2] = state.initialVelocity.z;
        outTheta[3] = state.windDir.x;
        outTheta[4] = state.windDir.y;
        outTheta[5] = state.windDir.z;
    } else if (type == InverseContext::ParameterType::V0_4) {
        const int nSeg = std::max(1, state.nSeg);
        const int verts1D = nSeg + 1;
        const int corners[4] = {
            0,
            nSeg,
            nSeg * verts1D,
            nSeg * verts1D + nSeg
        };
        for (int c = 0; c < 4; ++c) {
            Vec3 vc = state.initialVelocity;
            if (corners[c] < static_cast<int>(state.initVelocities.size())) {
                vc = state.initVelocities[corners[c]];
            }
            outTheta[c * 3 + 0] = vc.x;
            outTheta[c * 3 + 1] = vc.y;
            outTheta[c * 3 + 2] = vc.z;
        }
    }
}

void InverseOptimizer::applyParams(ClothState& state,
                                   InverseContext::ParameterType type,
                                   const std::vector<double>& theta) {
    if (static_cast<int>(theta.size()) < paramDimension(type)) return;

    if (type == InverseContext::ParameterType::V0) {
        state.initialVelocity = Vec3{theta[0], theta[1], theta[2]};
        state.initVelocities.assign(state.numVertices, state.initialVelocity);
        state.velocities = state.initVelocities;
    } else if (type == InverseContext::ParameterType::WIND) {
        state.windDir = Vec3{theta[0], theta[1], theta[2]};
        if (state.windType == 0) state.windType = 1;
    } else if (type == InverseContext::ParameterType::V0_WIND) {
        state.initialVelocity = Vec3{theta[0], theta[1], theta[2]};
        state.initVelocities.assign(state.numVertices, state.initialVelocity);
        state.velocities = state.initVelocities;
        state.windDir = Vec3{theta[3], theta[4], theta[5]};
        if (state.windType == 0) state.windType = 1;
    } else if (type == InverseContext::ParameterType::V0_4) {
        applyCornerVelocities(state, theta.data());
    }
}

void InverseOptimizer::beginRollout(ClothSolver& solver, int level,
                                    const InverseOptConfig& cfg,
                                    const std::vector<double>& theta,
                                    bool storeTrajToFinest) {
    ProgressiveHierarchy& hierarchy = solver.mutableHierarchy();
    const int L = hierarchy.finestLevelIndex();
    rolloutLevel_ = std::clamp(level, 0, L);
    rolloutNumSteps_ = std::max(1, cfg.numSteps);
    rolloutStep_ = 0;
    rolloutStoreTraj_ = storeTrajToFinest;

    const int dim = paramDimension(cfg.paramType);

    applyParams(solver.state, cfg.paramType, theta);
    hierarchy.syncParamsFromFinest(solver.state);

    HierarchyLevel& lvl = hierarchy.level(rolloutLevel_);
    ClothState& lState = lvl.state;
    const int nV = lState.numVertices;

    lState.positions = lState.restPositions;
    lState.prevPositions = lState.restPositions;
    lState.velocities = lState.initVelocities;
    if (static_cast<int>(lState.velocities.size()) != nV) {
        lState.velocities.assign(nV, lState.initialVelocity);
    }
    lState.tildeX = lState.restPositions;
    lState.elapsedTime = 0.0;
    lState.kDBC = 1e6;
    lState.dbcSatisfied.assign(lState.dbcs.size(), 1);
    lState.frictionContacts.clear();
    applyParams(lState, cfg.paramType, theta);
    lvl.trajectory.clear();
    lvl.trajectory.reserve(static_cast<size_t>(rolloutNumSteps_) + 1);
    lvl.trajectory.push_back(lState.positions);

    if (rolloutLevel_ < L) {
        std::vector<Vec3> fineFrame;
        lvl.pToFinest.apply(lState.positions, fineFrame);
        solver.state.positions = fineFrame;
        if (rolloutStoreTraj_) {
            auto& fineTraj = hierarchy.finestLevel().trajectory;
            fineTraj.clear();
            fineTraj.reserve(static_cast<size_t>(rolloutNumSteps_) + 1);
            fineTraj.push_back(std::move(fineFrame));
        }
    } else {
        solver.state.positions = lState.positions;
    }
    solver.state.elapsedTime = 0.0;
    solver.stats.stepCount = 0;

    rolloutGPos_.assign(dim, std::vector<Vec3>(nV, Vec3{0.0, 0.0, 0.0}));
    rolloutGVel_.assign(dim, std::vector<Vec3>(nV, Vec3{0.0, 0.0, 0.0}));

    const bool hasV0 = (cfg.paramType == InverseContext::ParameterType::V0 ||
                        cfg.paramType == InverseContext::ParameterType::V0_WIND);
    const bool hasV0_4 = (cfg.paramType == InverseContext::ParameterType::V0_4);

    if (hasV0) {
        for (int i = 0; i < nV; ++i) {
            rolloutGVel_[0][i].x = 1.0;
            rolloutGVel_[1][i].y = 1.0;
            rolloutGVel_[2][i].z = 1.0;
        }
    } else if (hasV0_4) {
        const int nSeg = std::max(1, lState.nSeg);
        const int verts1D = nSeg + 1;
        for (int j = 0; j <= nSeg; ++j) {
            for (int i = 0; i <= nSeg; ++i) {
                const int idx = j * verts1D + i;
                if (idx >= nV) continue;
                double w[4];
                computeBilinearCornerWeights(i, j, nSeg, w);
                for (int c = 0; c < 4; ++c) {
                    rolloutGVel_[c * 3 + 0][idx].x = w[c];
                    rolloutGVel_[c * 3 + 1][idx].y = w[c];
                    rolloutGVel_[c * 3 + 2][idx].z = w[c];
                }
            }
        }
    }
    inRollout_ = true;
}

void InverseOptimizer::stepRolloutForwardAndSens(ClothSolver& solver, const InverseOptConfig& cfg) {
    ProgressiveHierarchy& hierarchy = solver.mutableHierarchy();
    const int L = hierarchy.finestLevelIndex();
    HierarchyLevel& lvl = hierarchy.level(rolloutLevel_);
    ClothState& lState = lvl.state;
    const int nV = lState.numVertices;
    const double dt = cfg.dt;
    const int dim = paramDimension(cfg.paramType);

    const bool hasWind = (cfg.paramType == InverseContext::ParameterType::WIND ||
                          cfg.paramType == InverseContext::ParameterType::V0_WIND);
    const int windColOffset = (cfg.paramType == InverseContext::ParameterType::V0_WIND) ? 3 : 0;
    const bool windEnabled = hasWind && ((solver.energyMask & ENERGY_WIND) != 0);

    const double tStep = lState.elapsedTime;
    double windFactor = 0.0;
    if (windEnabled) {
        if (lState.windType == 1) {
            windFactor = 1.0;
        } else if (lState.windType == 2) {
            windFactor = 0.5 * (std::sin(lState.windOmega * tStep + lState.windPhi) + 1.0);
        }
    }

    solver.stepLevelForInverse(rolloutLevel_, dt, nullptr);
    lvl.trajectory.push_back(lState.positions);
    if (rolloutLevel_ < L) {
        std::vector<Vec3> fineFrame;
        lvl.pToFinest.apply(lState.positions, fineFrame);
        solver.state.positions = fineFrame;
        if (rolloutStoreTraj_) {
            hierarchy.finestLevel().trajectory.push_back(std::move(fineFrame));
        }
    } else {
        solver.state.positions = lState.positions;
    }
    solver.state.elapsedTime = lState.elapsedTime;
    rolloutStep_ += 1;
    solver.stats.stepCount = rolloutStep_;

    solver.assembleEndOfStepHessian(rolloutLevel_, dt, rolloutHSens_, /*projectPD=*/false, rolloutSatisfiedMask_);
    const bool enforceDBC = (solver.energyMask & ENERGY_DBC) != 0;
    bool assembledFallbackPD = false;

    BlockCSRMatrix hFric;
    std::vector<Vec3> fricRhs;
    const bool hasFricSens =
        (solver.energyMask & ENERGY_FRICTION) != 0 && !lState.frictionContacts.empty();
    if (hasFricSens) {
        hFric.initSparsity(nV, {});
        FrictionEnergy fricTerm;
        fricTerm.addHess(lState, lState.positions, dt * dt, hFric, false);
    }

    std::vector<Vec3> rhs(nV);
    std::vector<Vec3> gNext(nV);
    for (int p = 0; p < dim; ++p) {
        for (int i = 0; i < nV; ++i) {
            rhs[i] = lState.nodalMasses[i] * (rolloutGPos_[p][i] + dt * rolloutGVel_[p][i]);
        }
        if (hasFricSens) {
            hFric.multiply(rolloutGPos_[p], fricRhs);
            for (int i = 0; i < nV; ++i) {
                rhs[i] += fricRhs[i];
            }
        }
        if (windEnabled && p >= windColOffset && p < windColOffset + 3) {
            const int axis = p - windColOffset;
            const double wScale = dt * dt * windFactor;
            for (int i = 0; i < nV; ++i) {
                rhs[i][axis] += lState.nodalMasses[i] * wScale;
            }
        }
        if (enforceDBC) {
            rolloutHSens_.applyDBCProjection(rolloutSatisfiedMask_, rhs);
        }

        double relRes = 1.0;
        solvePCG(rolloutHSens_, rhs, gNext, std::min(lState.pcgTol, 1e-8), lState.maxPcgIters, &relRes);

        if (relRes > 1e-2 || !std::isfinite(relRes)) {
            if (!assembledFallbackPD) {
                solver.assembleEndOfStepHessian(rolloutLevel_, dt, rolloutHFallbackPD_, /*projectPD=*/true, rolloutSatisfiedMask_);
                assembledFallbackPD = true;
            }
            std::vector<Vec3> rhsPD = rhs;
            if (enforceDBC) {
                rolloutHFallbackPD_.applyDBCProjection(rolloutSatisfiedMask_, rhsPD);
            }
            solvePCG(rolloutHFallbackPD_, rhsPD, gNext, std::min(lState.pcgTol, 1e-8), lState.maxPcgIters);
        }

        if (dt > 0.0) {
            for (int i = 0; i < nV; ++i) {
                rolloutGVel_[p][i] = (gNext[i] - rolloutGPos_[p][i]) / dt;
            }
        }
        rolloutGPos_[p] = gNext;
    }
}

double InverseOptimizer::finishRolloutAndGrad(ClothSolver& solver, const InverseOptConfig& cfg,
                                              const std::vector<double>& theta,
                                              const std::vector<double>& theta0,
                                              std::vector<double>& outGrad) {
    ProgressiveHierarchy& hierarchy = solver.mutableHierarchy();
    const int L = hierarchy.finestLevelIndex();
    HierarchyLevel& lvl = hierarchy.level(rolloutLevel_);
    const ClothState& lState = lvl.state;
    const int nV = lState.numVertices;
    const int dim = paramDimension(cfg.paramType);

    const ClothState& fineState = hierarchy.finestLevel().state;
    const int nFine = fineState.numVertices;
    std::vector<Vec3> xFine;
    if (rolloutLevel_ < L) {
        lvl.pToFinest.apply(lState.positions, xFine);
    } else {
        xFine = lState.positions;
    }

    double loss = 0.0;
    std::vector<Vec3> gradFine(nFine, Vec3{0.0, 0.0, 0.0});
    const int nTargets = static_cast<int>(
        std::min(fineState.targetIndices.size(), fineState.targetPositions.size()));
    for (int m = 0; m < nTargets; ++m) {
        const int vIdx = fineState.targetIndices[m];
        if (vIdx < 0 || vIdx >= nFine) continue;
        const Vec3 diff = xFine[vIdx] - fineState.targetPositions[m];
        loss += 0.5 * diff.normSq();
        gradFine[vIdx] += diff;
    }

    std::vector<Vec3> gradCoarse;
    if (rolloutLevel_ < L) {
        gradCoarse.assign(nV, Vec3{0.0, 0.0, 0.0});
        lvl.pToFinest.applyTransposeAccum(gradFine, gradCoarse);
    } else {
        gradCoarse = std::move(gradFine);
    }

    outGrad.assign(dim, 0.0);
    for (int p = 0; p < dim; ++p) {
        double gVal = 0.0;
        for (int i = 0; i < nV; ++i) {
            gVal += dot(gradCoarse[i], rolloutGPos_[p][i]);
        }
        const double regDiff = (p < static_cast<int>(theta0.size())) ? (theta[p] - theta0[p]) : 0.0;
        loss += 0.5 * cfg.regWeight * regDiff * regDiff;
        outGrad[p] = gVal + cfg.regWeight * regDiff;
    }

    solver.state.positions = xFine;
    solver.state.elapsedTime = lState.elapsedTime;
    inRollout_ = false;
    return loss;
}

double InverseOptimizer::evaluateRolloutAndGradient(ClothSolver& solver, int level,
                                                    const InverseOptConfig& cfg,
                                                    const std::vector<double>& theta,
                                                    const std::vector<double>& theta0,
                                                    std::vector<double>& outGrad,
                                                    bool storeTrajToFinest) {
    beginRollout(solver, level, cfg, theta, storeTrajToFinest);
    for (int step = 0; step < rolloutNumSteps_; ++step) {
        stepRolloutForwardAndSens(solver, cfg);
    }
    return finishRolloutAndGrad(solver, cfg, theta, theta0, outGrad);
}

void InverseOptimizer::resetOptimizerState() {
    const int dim = static_cast<int>(theta_.size());
    adamM_.assign(dim, 0.0);
    adamV_.assign(dim, 0.0);
    adamStep_ = 0;
    lrScale_ = 1.0;
    lbfgsS_.clear();
    lbfgsY_.clear();
    hasLbfgsPrev_ = false;
    lbfgsLastTheta_.clear();
    lbfgsLastGrad_.clear();
}

void InverseOptimizer::computeSearchDirection(const std::vector<double>& grad,
                                              std::vector<double>& outStep) {
    const int dim = static_cast<int>(grad.size());
    outStep.assign(dim, 0.0);
    const double lr = config_.learningRate * lrScale_;

    if (config_.optimizerType == OptimizerType::ADAM) {
        ++adamStep_;
        const double b1 = 0.9;
        const double b2 = 0.999;
        const double eps = 1e-8;
        const double inv1 = 1.0 / (1.0 - std::pow(b1, adamStep_));
        const double inv2 = 1.0 / (1.0 - std::pow(b2, adamStep_));
        for (int i = 0; i < dim; ++i) {
            adamM_[i] = b1 * adamM_[i] + (1.0 - b1) * grad[i];
            adamV_[i] = b2 * adamV_[i] + (1.0 - b2) * grad[i] * grad[i];
            const double mHat = adamM_[i] * inv1;
            const double vHat = adamV_[i] * inv2;
            outStep[i] = -lr * mHat / (std::sqrt(vHat) + eps);
        }
        return;
    }

    if (config_.optimizerType == OptimizerType::LBFGS) {
        if (hasLbfgsPrev_) {
            std::vector<double> s(dim), y(dim);
            double sy = 0.0;
            double yy = 0.0;
            for (int i = 0; i < dim; ++i) {
                s[i] = theta_[i] - lbfgsLastTheta_[i];
                y[i] = grad[i] - lbfgsLastGrad_[i];
                sy += s[i] * y[i];
                yy += y[i] * y[i];
            }
            if (sy > 1e-12 && yy > 1e-24) {
                if (static_cast<int>(lbfgsS_.size()) >= kLbfgsHistory) {
                    lbfgsS_.erase(lbfgsS_.begin());
                    lbfgsY_.erase(lbfgsY_.begin());
                }
                lbfgsS_.push_back(std::move(s));
                lbfgsY_.push_back(std::move(y));
            }
        }
        lbfgsLastTheta_ = theta_;
        lbfgsLastGrad_ = grad;
        hasLbfgsPrev_ = true;

        std::vector<double> q = grad;
        const int k = static_cast<int>(lbfgsS_.size());
        std::vector<double> alpha(k, 0.0);
        std::vector<double> rho(k, 0.0);

        for (int j = k - 1; j >= 0; --j) {
            double sy = 0.0;
            for (int i = 0; i < dim; ++i) sy += lbfgsS_[j][i] * lbfgsY_[j][i];
            rho[j] = 1.0 / sy;
            double sq = 0.0;
            for (int i = 0; i < dim; ++i) sq += lbfgsS_[j][i] * q[i];
            alpha[j] = rho[j] * sq;
            for (int i = 0; i < dim; ++i) q[i] -= alpha[j] * lbfgsY_[j][i];
        }

        double gamma = 1.0;
        if (k > 0) {
            double sy = 0.0, yy = 0.0;
            for (int i = 0; i < dim; ++i) {
                sy += lbfgsS_.back()[i] * lbfgsY_.back()[i];
                yy += lbfgsY_.back()[i] * lbfgsY_.back()[i];
            }
            if (yy > 1e-20) gamma = std::clamp(sy / yy, 1e-3, 10.0);
        }
        for (int i = 0; i < dim; ++i) q[i] *= gamma;

        for (int j = 0; j < k; ++j) {
            double yq = 0.0;
            for (int i = 0; i < dim; ++i) yq += lbfgsY_[j][i] * q[i];
            const double beta = rho[j] * yq;
            for (int i = 0; i < dim; ++i) q[i] += lbfgsS_[j][i] * (alpha[j] - beta);
        }

        // Guard L-BFGS step magnitude via learning rate cap
        const double qNorm = computeVectorNorm(q);
        const double maxStep = std::max(0.5, lr * 4.0);
        const double scale = (qNorm > maxStep && qNorm > 1e-12) ? (maxStep / qNorm) : 1.0;
        for (int i = 0; i < dim; ++i) {
            outStep[i] = -scale * q[i];
        }
        return;
    }

    // GD: normalized/capped step to prevent divergent overshoot with steep barriers
    const double gNorm = computeVectorNorm(grad);
    const double cap = std::max(1.0, lr * 5.0);
    const double stepScale = (lr * gNorm > cap && gNorm > 1e-12) ? (cap / gNorm) : lr;
    for (int i = 0; i < dim; ++i) {
        outStep[i] = -stepScale * grad[i];
    }
}

void InverseOptimizer::advanceParameters() {
    std::vector<double> delta;
    computeSearchDirection(grad_, delta);
    for (size_t i = 0; i < theta_.size(); ++i) {
        theta_[i] += delta[i];
    }
}

void InverseOptimizer::finalizeRun(ClothSolver& solver) {
    status_.running = false;
    solver.setInverseActiveLevel(false, status_.finestLevel);
    applyParams(solver.state, config_.paramType, bestTheta_);
    solver.mutableHierarchy().syncParamsFromFinest(solver.state);
    status_.params = bestTheta_;
    const auto tEnd = std::chrono::steady_clock::now();
    status_.elapsedMs =
        std::chrono::duration<double, std::milli>(tEnd - startTime_).count();
}

void InverseOptimizer::prepareNextIteration(ClothSolver& solver) {
    const int L = status_.finestLevel;
    int l = status_.activeLevel;

    // Decide whether to advance level l -> l + 1 before starting next rollout (Algorithm 2)
    if (status_.iteration > 0 && l < L) {
        const int remIters = status_.maxIters - status_.iteration;
        const int remLevels = L - l;
        const double relImprove =
            (prevLevelLoss_ < 1e20 && prevLevelLoss_ > 1e-12)
                ? ((prevLevelLoss_ - status_.loss) / prevLevelLoss_)
                : 1.0;
        const bool plateau = (itersAtLevel_ >= 2 && relImprove >= 0.0 && relImprove < 0.02);
        const bool levelTolMet = (status_.loss < config_.lossTol || status_.gradNorm < config_.gradTol);

        if (remIters <= remLevels || levelTolMet || plateau) {
            theta_ = bestTheta_;
            bestLoss_ = 1e30;
            prevLevelLoss_ = 1e30;
            itersAtLevel_ = 0;
            resetOptimizerState();
            l += 1;
            status_.activeLevel = l;
        }
    }

    if (status_.iteration > 0 && itersAtLevel_ > 0) {
        advanceParameters();
    }

    solver.setInverseActiveLevel(true, l);
}

void InverseOptimizer::recordIterationResult(ClothSolver& solver, double loss, double rolloutMs) {
    const int L = status_.finestLevel;
    const int l = status_.activeLevel;
    const double gradNorm = computeVectorNorm(grad_);

    if (itersAtLevel_ > 0) {
        prevLevelLoss_ = status_.loss;
    }
    if (loss < bestLoss_) {
        bestLoss_ = loss;
        bestTheta_ = theta_;
    } else if (itersAtLevel_ > 0 && loss > 1.5 * prevLevelLoss_) {
        lrScale_ = std::max(0.1, lrScale_ * 0.5);
    }

    status_.iteration += 1;
    itersAtLevel_ += 1;
    status_.loss = loss;
    status_.gradNorm = gradNorm;
    status_.params = theta_;
    status_.elapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startTime_).count();
    status_.history.push_back(InverseRolloutRecord{
        status_.iteration,
        l,
        loss,
        gradNorm,
        rolloutMs
    });

    const bool doneOnFinest = (l == L) &&
        (loss < config_.lossTol || gradNorm < config_.gradTol);
    const bool budgetExhausted = (status_.iteration >= status_.maxIters);

    if (doneOnFinest || budgetExhausted) {
        const bool needBestReload = (l == L) && (bestLoss_ < loss);
        if (needBestReload) {
            std::vector<double> dummyGrad;
            evaluateRolloutAndGradient(solver, L, config_, bestTheta_, theta0_, dummyGrad, true);
            status_.loss = bestLoss_;
        }
        finalizeRun(solver);
    }
}

void InverseOptimizer::start(ClothSolver& solver, const InverseOptConfig& cfg) {
    config_ = cfg;
    config_.maxIters = std::max(1, config_.maxIters);
    config_.numSteps = std::max(1, config_.numSteps);
    config_.hierarchyLevels = std::max(0, config_.hierarchyLevels);

    solver.initProgressive(config_.hierarchyLevels);
    const int finestLevel = solver.getFinestLevelIndex();

    extractParams(solver.state, config_.paramType, theta_);
    theta0_ = theta_;
    bestTheta_ = theta_;
    bestLoss_ = 1e30;
    itersAtLevel_ = 0;
    prevLevelLoss_ = 1e30;
    inRollout_ = false;
    rolloutStep_ = 0;
    resetOptimizerState();

    startTime_ = std::chrono::steady_clock::now();
    status_ = InverseOptStatus{};
    status_.running = true;
    status_.iteration = 0;
    status_.maxIters = config_.maxIters;
    status_.activeLevel = 0;
    status_.finestLevel = finestLevel;
    status_.params = theta_;

    // Run iteration 1 immediately on coarsest level 0
    step(solver);
}

bool InverseOptimizer::step(ClothSolver& solver) {
    if (!status_.running) return false;
    prepareNextIteration(solver);
    const auto r0 = std::chrono::steady_clock::now();
    const bool storeTraj = (status_.activeLevel == status_.finestLevel || status_.iteration + 1 >= status_.maxIters);
    const double loss = evaluateRolloutAndGradient(solver, status_.activeLevel, config_, theta_, theta0_, grad_, storeTraj);
    const auto r1 = std::chrono::steady_clock::now();
    const double rolloutMs = std::chrono::duration<double, std::milli>(r1 - r0).count();
    recordIterationResult(solver, loss, rolloutMs);
    return status_.running;
}

void InverseOptimizer::startIncremental(ClothSolver& solver, const InverseOptConfig& cfg) {
    config_ = cfg;
    config_.maxIters = std::max(1, config_.maxIters);
    config_.numSteps = std::max(1, config_.numSteps);
    config_.hierarchyLevels = std::max(0, config_.hierarchyLevels);

    solver.initProgressive(config_.hierarchyLevels);
    const int finestLevel = solver.getFinestLevelIndex();

    extractParams(solver.state, config_.paramType, theta_);
    theta0_ = theta_;
    bestTheta_ = theta_;
    bestLoss_ = 1e30;
    itersAtLevel_ = 0;
    prevLevelLoss_ = 1e30;
    inRollout_ = false;
    rolloutStep_ = 0;
    resetOptimizerState();

    startTime_ = std::chrono::steady_clock::now();
    status_ = InverseOptStatus{};
    status_.running = true;
    status_.iteration = 0;
    status_.maxIters = config_.maxIters;
    status_.activeLevel = 0;
    status_.finestLevel = finestLevel;
    status_.params = theta_;

    prepareNextIteration(solver);
    rolloutStartTime_ = std::chrono::steady_clock::now();
    const bool storeTraj = (status_.activeLevel == status_.finestLevel || status_.iteration + 1 >= status_.maxIters);
    beginRollout(solver, status_.activeLevel, config_, theta_, storeTraj);
}

bool InverseOptimizer::stepIncremental(ClothSolver& solver, bool* outIterCompleted) {
    if (outIterCompleted) *outIterCompleted = false;
    if (!status_.running) return false;

    if (!inRollout_) {
        prepareNextIteration(solver);
        rolloutStartTime_ = std::chrono::steady_clock::now();
        const bool storeTraj = (status_.activeLevel == status_.finestLevel || status_.iteration + 1 >= status_.maxIters);
        beginRollout(solver, status_.activeLevel, config_, theta_, storeTraj);
        return true;
    }

    stepRolloutForwardAndSens(solver, config_);
    if (rolloutStep_ < rolloutNumSteps_) {
        return true;
    }

    const double loss = finishRolloutAndGrad(solver, config_, theta_, theta0_, grad_);
    const double rolloutMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rolloutStartTime_).count();
    recordIterationResult(solver, loss, rolloutMs);
    if (outIterCompleted) *outIterCompleted = true;
    return status_.running;
}

} // namespace cloth
