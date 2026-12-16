#pragma once

#include "ClothSolver.h"
#include <chrono>
#include <vector>

namespace cloth {

enum class OptimizerType : int {
    GD = 0,
    ADAM = 1,
    LBFGS = 2,
};

struct InverseOptConfig {
    int hierarchyLevels = 2; // 0 = direct fine mesh (no PD), >=1 = Unified Progressive Inverse Pipeline
    InverseContext::ParameterType paramType = InverseContext::ParameterType::WIND;
    OptimizerType optimizerType = OptimizerType::ADAM;
    int numSteps = 30;
    double dt = 0.02;
    int maxIters = 15;
    double learningRate = 0.5;
    double lossTol = 1e-3;
    double gradTol = 1e-7;
    double regWeight = 1e-4;
};

struct InverseRolloutRecord {
    int iteration = 0;
    int level = 0;
    double loss = 0.0;
    double gradNorm = 0.0;
    double rolloutMs = 0.0;
};

struct InverseOptStatus {
    bool running = false;
    int iteration = 0;
    int maxIters = 0;
    int activeLevel = 0;
    int finestLevel = 0;
    double loss = 0.0;
    double gradNorm = 0.0;
    double elapsedMs = 0.0;
    std::vector<double> params;
    std::vector<InverseRolloutRecord> history;
};

// Manages forward trajectory sensitivity propagation, objective evaluation,
// first/quasi-Newton optimization (GD, ADAM, L-BFGS), and Unified Progressive
// coarse-to-fine optimization (Algorithm 2).
class InverseOptimizer {
public:
    static int paramDimension(InverseContext::ParameterType type);
    static void extractParams(const ClothState& state, InverseContext::ParameterType type,
                              std::vector<double>& outTheta);
    static void applyParams(ClothState& state, InverseContext::ParameterType type,
                            const std::vector<double>& theta);

    // Evaluates objective L(theta) and trajectory sensitivity gradient dL/dtheta at hierarchy `level`.
    // Publicly exposed for native finite-difference gradient verification.
    double evaluateRolloutAndGradient(ClothSolver& solver, int level,
                                      const InverseOptConfig& cfg,
                                      const std::vector<double>& theta,
                                      const std::vector<double>& theta0,
                                      std::vector<double>& outGrad,
                                      bool storeTrajToFinest = false);

    // Iterative step-by-step optimization API (non-blocking in browser Web Worker).
    void start(ClothSolver& solver, const InverseOptConfig& cfg);
    bool step(ClothSolver& solver);

    // Step-by-step rollout API: advances 1 rollout step at a time so UI renders every step.
    void startIncremental(ClothSolver& solver, const InverseOptConfig& cfg);
    bool stepIncremental(ClothSolver& solver, bool* outIterCompleted = nullptr);

    bool isRunning() const { return status_.running; }
    const InverseOptStatus& status() const { return status_; }
    int rolloutStep() const { return rolloutStep_; }
    int rolloutNumSteps() const { return rolloutNumSteps_; }

private:
    InverseOptConfig config_;
    InverseOptStatus status_;
    std::vector<double> theta_;
    std::vector<double> theta0_;
    std::vector<double> grad_;
    std::vector<double> bestTheta_;
    double bestLoss_ = 1e30;
    int itersAtLevel_ = 0;
    double prevLevelLoss_ = 1e30;
    double lrScale_ = 1.0;

    // ADAM state
    std::vector<double> adamM_;
    std::vector<double> adamV_;
    int adamStep_ = 0;

    // L-BFGS two-loop state
    static constexpr int kLbfgsHistory = 6;
    std::vector<double> lbfgsLastTheta_;
    std::vector<double> lbfgsLastGrad_;
    bool hasLbfgsPrev_ = false;
    std::vector<std::vector<double>> lbfgsS_;
    std::vector<std::vector<double>> lbfgsY_;

    std::chrono::steady_clock::time_point startTime_;

    // Rollout stepping state (shared between synchronous evaluateRolloutAndGradient & incremental UI mode)
    bool inRollout_ = false;
    int rolloutLevel_ = 0;
    int rolloutStep_ = 0;
    int rolloutNumSteps_ = 0;
    bool rolloutStoreTraj_ = false;
    std::vector<std::vector<Vec3>> rolloutGPos_;
    std::vector<std::vector<Vec3>> rolloutGVel_;
    BlockCSRMatrix rolloutHSens_;
    BlockCSRMatrix rolloutHFallbackPD_;
    std::vector<uint8_t> rolloutSatisfiedMask_;
    std::chrono::steady_clock::time_point rolloutStartTime_;

    void resetOptimizerState();
    void computeSearchDirection(const std::vector<double>& grad, std::vector<double>& outStep);
    void advanceParameters();
    void prepareNextIteration(ClothSolver& solver);
    void recordIterationResult(ClothSolver& solver, double loss, double rolloutMs);
    void beginRollout(ClothSolver& solver, int level, const InverseOptConfig& cfg,
                      const std::vector<double>& theta, bool storeTrajToFinest);
    void stepRolloutForwardAndSens(ClothSolver& solver, const InverseOptConfig& cfg);
    double finishRolloutAndGrad(ClothSolver& solver, const InverseOptConfig& cfg,
                                const std::vector<double>& theta,
                                const std::vector<double>& theta0,
                                std::vector<double>& outGrad);
    void finalizeRun(ClothSolver& solver);
};

} // namespace cloth
