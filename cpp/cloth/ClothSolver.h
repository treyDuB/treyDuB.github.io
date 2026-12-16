#pragma once

#include "ClothScenes.h"
#include "ClothTypes.h"
#include "EnergyTerm.h"
#include "ProgressiveHierarchy.h"
#include "SparseLinear.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace cloth {

// Phase 3 placeholder for Inverse Dynamics sensitivity & parameter optimization.
struct InverseContext {
    enum class ParameterType { V0 = 0, WIND = 1, V0_WIND = 2, V0_4 = 3 };
    bool enabled = false;
    ParameterType paramType = ParameterType::WIND;
    std::vector<double> params;
    std::vector<double> sensitivityG; // |3N| x |params|
};

class ClothSolver {
public:
    ClothState state;
    SolverStats stats;
    uint32_t energyMask = ENERGY_ALL;

    InverseContext inverse;

    ClothSolver();

    void initScene(SceneId sceneId, int nSeg = 20);
    void reset();
    void setEnergyMask(uint32_t mask) { energyMask = mask; }

    // Normal forward simulation always steps the finest-resolution cloth mesh.
    void step(double dt, int substeps = 1);

    // Evaluates total energy and per-energy breakdown at candidate positions `x` on `state`.
    double evalEnergy(const std::vector<Vec3>& x, double scale, SolverStats* outBreakdown = nullptr) const;
    void evalGradient(const std::vector<Vec3>& x, double scale, std::vector<Vec3>& grad) const;
    void evalHessian(const std::vector<Vec3>& x, double scale, BlockCSRMatrix& H, bool projectPD) const;

    // Phase 2: Progressive Dynamics API (paper convention: 0 = coarsest .. L = finest)
    void initProgressive(int numCoarseLevels);
    int getProgressiveLevelCount() const { return hierarchy_.levelCount(); }
    int getFinestLevelIndex() const { return hierarchy_.finestLevelIndex(); }
    const ProgressiveHierarchy& hierarchy() const { return hierarchy_; }
    ProgressiveHierarchy& mutableHierarchy() { return hierarchy_; }

    // Phase 3: Differentiable step & sensitivity assembly helpers
    void stepLevelForInverse(int level, double dt, const std::vector<Vec3>* customTildeX = nullptr);
    void assembleEndOfStepHessian(int level, double dt, BlockCSRMatrix& H, bool projectPD,
                                  std::vector<uint8_t>& outSatisfiedMask) const;
    void setTargetAngle(double angleDeg);
    void setInverseActiveLevel(bool running, int level);

    // Evaluates proxy energy/grad/hessian for hierarchy level `l` in [0, L]:
    //   Global terms on level `l` + Membrane/Bending on finest mesh L via P_L^l.
    double evalProxyEnergy(int level, const std::vector<Vec3>& xCoarse, double scale,
                           SolverStats* outBreakdown = nullptr) const;
    void evalProxyGradient(int level, const std::vector<Vec3>& xCoarse, double scale,
                           std::vector<Vec3>& gradCoarse) const;
    void evalProxyHessian(int level, const std::vector<Vec3>& xCoarse, double scale,
                          BlockCSRMatrix& HCoarse, bool projectPD) const;

    // Step-by-step Progressive Dynamics rollout state machine:
    //   Simulates level 0 (coarsest) for `numSteps`, then level 1 with VelPro, ..., up to level L (finest).
    void startProgressiveRollout(int numSteps, double dt);
    bool stepProgressiveRollout(); // returns true while PD still has steps remaining
    ProgressiveRolloutStats runProgressiveRollout(int numSteps, double dt);

    bool isProgressiveRunning() const { return pdRunning_; }
    int getActiveLevelIndex() const; // Returns 0..L during PD, or L (finest) during normal sim
    int getProgressiveCurrentStep() const { return pdCurrentStep_; }
    int getProgressiveTargetSteps() const { return pdTargetSteps_; }
    const ProgressiveRolloutStats& progressiveStats() const { return pdStats_; }
    const ClothState& activeLevelState() const;

    // Loads frame `frameIdx` from the finest level's rollout trajectory into `state.positions`.
    int getRolloutFrameCount() const;
    bool loadRolloutFrame(int frameIdx);

    const std::vector<std::unique_ptr<EnergyTerm>>& energies() const { return energies_; }

private:
    std::vector<std::unique_ptr<EnergyTerm>> energies_;
    BlockCSRMatrix hessian_;
    std::vector<Vec3> grad_;
    std::vector<Vec3> negGrad_;
    std::vector<Vec3> searchDir_;
    std::vector<Vec3> trialX_;

    // Progressive Dynamics state (Phase 2)
    ProgressiveHierarchy hierarchy_;
    bool pdRunning_ = false;
    int pdCurrentLevel_ = 0;
    int pdLastSteppedLevel_ = 0;
    int pdCurrentStep_ = 0;
    int pdTargetSteps_ = 0;
    double pdDt_ = 0.02;
    ProgressiveRolloutStats pdStats_;
    std::chrono::steady_clock::time_point pdStartTime_;

    // Phase 3 active-level tracking for renderer
    bool inverseRunning_ = false;
    int inverseActiveLevel_ = 0;

    mutable std::vector<Vec3> proxyFineX_;
    mutable std::vector<Vec3> proxyFineGrad_;
    std::vector<Vec3> pdDxCoarse_;
    std::vector<Vec3> pdDxFine_;
    std::vector<Vec3> pdCustomTildeX_;

    void stepSingle(double dt);
    void stepLevelSingle(int level, double dt, const std::vector<Vec3>* customTildeX);
};

} // namespace cloth
