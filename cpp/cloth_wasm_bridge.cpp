#include <emscripten/bind.h>
#include <emscripten/val.h>

#include "cloth/ClothScenes.h"
#include "cloth/ClothSolver.h"
#include "cloth/ClothTypes.h"
#include "cloth/InverseDynamics.h"

#include <cstdint>
#include <vector>

class ClothSimEngine {
public:
    cloth::ClothSolver solver;
    cloth::InverseOptimizer inverseOpt;

    ClothSimEngine() : solver() {
        syncRenderBuffers();
    }

    int getVertexCount() const {
        return solver.state.numVertices;
    }

    int getFaceCount() const {
        return static_cast<int>(solver.state.faces.size());
    }

    int getPinnedCount() const {
        return static_cast<int>(solver.state.dbcs.size());
    }

    void reset(int sceneId, int nSeg) {
        auto id = static_cast<cloth::SceneId>(sceneId);
        solver.initScene(id, nSeg);
        syncRenderBuffers();
    }

    void initProgressive(int numCoarseLevels) {
        solver.initProgressive(numCoarseLevels);
        syncActiveMeshBuffers();
    }

    int getProgressiveLevelCount() const {
        return solver.getProgressiveLevelCount();
    }

    int getFinestLevelIndex() const {
        return solver.getFinestLevelIndex();
    }

    int getActiveLevelIndex() const {
        return solver.getActiveLevelIndex();
    }

    void startProgressiveRollout(int numSteps, float dt) {
        solver.startProgressiveRollout(numSteps, static_cast<double>(dt));
        syncPositions();
        syncActiveMeshBuffers();
    }

    bool stepProgressiveRollout() {
        const int prevLevel = solver.getActiveLevelIndex();
        const bool stillRunning = solver.stepProgressiveRollout();
        const int currLevel = solver.getActiveLevelIndex();
        syncPositions();
        if (currLevel != prevLevel || !stillRunning) {
            syncActiveMeshBuffers();
        } else {
            syncActivePositions();
        }
        return stillRunning;
    }

    emscripten::val runProgressiveRollout(int numSteps, float dt) {
        solver.runProgressiveRollout(numSteps, static_cast<double>(dt));
        syncPositions();
        syncActiveMeshBuffers();
        return getProgressiveStatus();
    }

    bool loadRolloutFrame(int frameIdx) {
        bool ok = solver.loadRolloutFrame(frameIdx);
        if (ok) {
            syncPositions();
            syncActivePositions();
        }
        return ok;
    }

    void setTargetAngle(float angleDeg) {
        solver.setTargetAngle(static_cast<double>(angleDeg));
        syncTargetPositions();
    }

    void startInverseOpt(int hierarchyLevels, int paramType, int optimizerType,
                         int numSteps, float dt, int maxIters,
                         float learningRate, float lossTol, float regWeight) {
        cloth::InverseOptConfig cfg;
        cfg.hierarchyLevels = hierarchyLevels;
        cfg.paramType = static_cast<cloth::InverseContext::ParameterType>(paramType);
        cfg.optimizerType = static_cast<cloth::OptimizerType>(optimizerType);
        cfg.numSteps = numSteps;
        cfg.dt = static_cast<double>(dt);
        cfg.maxIters = maxIters;
        cfg.learningRate = static_cast<double>(learningRate);
        cfg.lossTol = static_cast<double>(lossTol);
        cfg.regWeight = static_cast<double>(regWeight);
        inverseOpt.start(solver, cfg);
        syncPositions();
        syncActiveMeshBuffers();
    }

    bool stepInverseOpt() {
        const int prevLevel = solver.getActiveLevelIndex();
        const bool stillRunning = inverseOpt.step(solver);
        const int currLevel = solver.getActiveLevelIndex();
        syncPositions();
        if (currLevel != prevLevel || !stillRunning) {
            syncActiveMeshBuffers();
        } else {
            syncActivePositions();
        }
        return stillRunning;
    }

    void startInverseIncremental(int hierarchyLevels, int paramType, int optimizerType,
                                 int numSteps, float dt, int maxIters,
                                 float learningRate, float lossTol, float regWeight) {
        cloth::InverseOptConfig cfg;
        cfg.hierarchyLevels = hierarchyLevels;
        cfg.paramType = static_cast<cloth::InverseContext::ParameterType>(paramType);
        cfg.optimizerType = static_cast<cloth::OptimizerType>(optimizerType);
        cfg.numSteps = numSteps;
        cfg.dt = static_cast<double>(dt);
        cfg.maxIters = maxIters;
        cfg.learningRate = static_cast<double>(learningRate);
        cfg.lossTol = static_cast<double>(lossTol);
        cfg.regWeight = static_cast<double>(regWeight);
        inverseOpt.startIncremental(solver, cfg);
        syncPositions();
        syncActiveMeshBuffers();
    }

    emscripten::val stepInverseIncremental() {
        const int prevLevel = solver.getActiveLevelIndex();
        bool iterCompleted = false;
        const bool stillRunning = inverseOpt.stepIncremental(solver, &iterCompleted);
        const int currLevel = solver.getActiveLevelIndex();
        syncPositions();
        if (currLevel != prevLevel || !stillRunning) {
            syncActiveMeshBuffers();
        } else {
            syncActivePositions();
        }
        emscripten::val out = emscripten::val::object();
        out.set("stillRunning", stillRunning);
        out.set("iterCompleted", iterCompleted);
        out.set("rolloutStep", inverseOpt.rolloutStep());
        out.set("rolloutNumSteps", inverseOpt.rolloutNumSteps());
        return out;
    }

    void step(float dt, int substeps) {
        solver.step(static_cast<double>(dt), substeps);
        syncPositions();
        syncActivePositions();
    }

    void setEnergyMask(uint32_t mask) {
        solver.setEnergyMask(mask);
    }

    void setParams(float gravityY,
                   float windX, float windY, float windZ, int windType,
                   float membraneStretch, float membraneCompress, float bendingStiffness,
                   float newtonTol, int maxNewtonIters, float pcgTol) {
        solver.state.gravity = cloth::Vec3{0.0, static_cast<double>(gravityY), 0.0};
        solver.state.windDir = cloth::Vec3{
            static_cast<double>(windX),
            static_cast<double>(windY),
            static_cast<double>(windZ)
        };
        solver.state.windType = windType;
        solver.state.membraneStretch = static_cast<double>(membraneStretch);
        solver.state.membraneCompress = static_cast<double>(membraneCompress);
        solver.state.bendingStiffness = static_cast<double>(bendingStiffness);
        solver.state.newtonTol = static_cast<double>(newtonTol);
        solver.state.maxNewtonIters = maxNewtonIters;
        solver.state.pcgTol = static_cast<double>(pcgTol);
    }

    void setContactParams(float kappa, float dHat, float muFriction, bool enableSelfCollision) {
        solver.state.kappa = static_cast<double>(kappa);
        solver.state.dHat = static_cast<double>(dHat);
        solver.state.muFriction = static_cast<double>(muFriction);
        solver.state.enableSelfCollision = enableSelfCollision;
    }

    void setInitialVelocity(float vx, float vy, float vz) {
        const cloth::Vec3 v{static_cast<double>(vx), static_cast<double>(vy), static_cast<double>(vz)};
        solver.state.initialVelocity = v;
        solver.state.initVelocities.assign(solver.state.numVertices, v);
        if (solver.stats.stepCount == 0) {
            solver.state.velocities = solver.state.initVelocities;
        }
    }

    void setTwistRate(float twistRate) {
        solver.state.twistRate = static_cast<double>(twistRate);
        solver.mutableHierarchy().syncParamsFromFinest(solver.state);
    }

    emscripten::val getColliderInfo() const {
        emscripten::val out = emscripten::val::object();
        out.set("hasFloor", solver.state.hasFloor);
        out.set("floorY", solver.state.floorY);
        out.set("cubeEnabled", solver.state.cube.enabled);
        out.set("cubeCenterX", solver.state.cube.center.x);
        out.set("cubeCenterY", solver.state.cube.center.y);
        out.set("cubeCenterZ", solver.state.cube.center.z);
        out.set("cubeHalfX", solver.state.cube.halfExtents.x);
        out.set("cubeHalfY", solver.state.cube.halfExtents.y);
        out.set("cubeHalfZ", solver.state.cube.halfExtents.z);
        return out;
    }

    emscripten::val getPositionView() {
        return emscripten::val(
            emscripten::typed_memory_view(positionsF32_.size(), positionsF32_.data())
        );
    }

    emscripten::val getIndexView() {
        return emscripten::val(
            emscripten::typed_memory_view(indicesU32_.size(), indicesU32_.data())
        );
    }

    emscripten::val getActivePositionView() {
        return emscripten::val(
            emscripten::typed_memory_view(activePositionsF32_.size(), activePositionsF32_.data())
        );
    }

    emscripten::val getActiveIndexView() {
        return emscripten::val(
            emscripten::typed_memory_view(activeIndicesU32_.size(), activeIndicesU32_.data())
        );
    }

    emscripten::val getPinnedIndexView() {
        return emscripten::val(
            emscripten::typed_memory_view(pinnedU32_.size(), pinnedU32_.data())
        );
    }

    emscripten::val getTargetPositionView() {
        return emscripten::val(
            emscripten::typed_memory_view(targetPositionsF32_.size(), targetPositionsF32_.data())
        );
    }

    emscripten::val getStats() const {
        emscripten::val obj = emscripten::val::object();
        obj.set("stepCount", solver.stats.stepCount);
        obj.set("newtonIters", solver.stats.newtonIters);
        obj.set("lineSearchSteps", solver.stats.lineSearchSteps);
        obj.set("pcgIters", solver.stats.pcgIters);
        obj.set("residual", solver.stats.residual);
        obj.set("totalEnergy", solver.stats.totalEnergy);
        obj.set("energyInertia", solver.stats.energyInertia);
        obj.set("energyGravity", solver.stats.energyGravity);
        obj.set("energyDBC", solver.stats.energyDBC);
        obj.set("energyMembrane", solver.stats.energyMembrane);
        obj.set("energyBending", solver.stats.energyBending);
        obj.set("energyWind", solver.stats.energyWind);
        obj.set("energyBarrier", solver.stats.energyBarrier);
        obj.set("energyFriction", solver.stats.energyFriction);
        return obj;
    }

    emscripten::val getProgressiveStatus() const {
        const auto& ps = solver.progressiveStats();
        emscripten::val out = emscripten::val::object();
        out.set("running", solver.isProgressiveRunning());
        out.set("activeLevel", solver.getActiveLevelIndex());
        out.set("finestLevel", solver.getFinestLevelIndex());
        out.set("levelCount", solver.getProgressiveLevelCount());
        out.set("currentStep", solver.getProgressiveCurrentStep());
        out.set("targetSteps", solver.getProgressiveTargetSteps());
        out.set("frameCount", solver.getRolloutFrameCount());
        out.set("elapsedMs", ps.elapsedMs);

        emscripten::val newtonArr = emscripten::val::array();
        emscripten::val pcgArr = emscripten::val::array();
        emscripten::val vertArr = emscripten::val::array();
        for (size_t i = 0; i < ps.newtonItersByLevel.size(); ++i) {
            newtonArr.call<void>("push", ps.newtonItersByLevel[i]);
            pcgArr.call<void>("push", ps.pcgItersByLevel[i]);
            vertArr.call<void>("push", ps.vertexCountByLevel[i]);
        }
        out.set("newtonItersByLevel", newtonArr);
        out.set("pcgItersByLevel", pcgArr);
        out.set("vertexCountByLevel", vertArr);
        return out;
    }

    emscripten::val getInverseStatus() const {
        const auto& st = inverseOpt.status();
        emscripten::val out = emscripten::val::object();
        out.set("running", st.running);
        out.set("iteration", st.iteration);
        out.set("maxIters", st.maxIters);
        out.set("activeLevel", st.activeLevel);
        out.set("finestLevel", st.finestLevel);
        out.set("loss", st.loss);
        out.set("gradNorm", st.gradNorm);
        out.set("elapsedMs", st.elapsedMs);
        out.set("frameCount", solver.getRolloutFrameCount());

        emscripten::val paramsArr = emscripten::val::array();
        for (double p : st.params) {
            paramsArr.call<void>("push", p);
        }
        out.set("params", paramsArr);

        emscripten::val histArr = emscripten::val::array();
        for (const auto& rec : st.history) {
            emscripten::val item = emscripten::val::object();
            item.set("iteration", rec.iteration);
            item.set("level", rec.level);
            item.set("loss", rec.loss);
            item.set("gradNorm", rec.gradNorm);
            item.set("rolloutMs", rec.rolloutMs);
            histArr.call<void>("push", item);
        }
        out.set("history", histArr);
        return out;
    }

private:
    std::vector<float> positionsF32_;
    std::vector<uint32_t> indicesU32_;
    std::vector<float> activePositionsF32_;
    std::vector<uint32_t> activeIndicesU32_;
    std::vector<uint32_t> pinnedU32_;
    std::vector<float> targetPositionsF32_;

    void syncPositions() {
        const auto& pos = solver.state.positions;
        positionsF32_.resize(pos.size() * 3);
        for (size_t i = 0; i < pos.size(); ++i) {
            positionsF32_[i * 3 + 0] = static_cast<float>(pos[i].x);
            positionsF32_[i * 3 + 1] = static_cast<float>(pos[i].y);
            positionsF32_[i * 3 + 2] = static_cast<float>(pos[i].z);
        }
    }

    void syncActivePositions() {
        const auto& pos = solver.activeLevelState().positions;
        activePositionsF32_.resize(pos.size() * 3);
        for (size_t i = 0; i < pos.size(); ++i) {
            activePositionsF32_[i * 3 + 0] = static_cast<float>(pos[i].x);
            activePositionsF32_[i * 3 + 1] = static_cast<float>(pos[i].y);
            activePositionsF32_[i * 3 + 2] = static_cast<float>(pos[i].z);
        }
    }

    void syncActiveMeshBuffers() {
        syncActivePositions();
        const auto& faces = solver.activeLevelState().faces;
        activeIndicesU32_.resize(faces.size() * 3);
        for (size_t i = 0; i < faces.size(); ++i) {
            activeIndicesU32_[i * 3 + 0] = static_cast<uint32_t>(faces[i].v[0]);
            activeIndicesU32_[i * 3 + 1] = static_cast<uint32_t>(faces[i].v[1]);
            activeIndicesU32_[i * 3 + 2] = static_cast<uint32_t>(faces[i].v[2]);
        }
    }

    void syncRenderBuffers() {
        syncPositions();

        const auto& faces = solver.state.faces;
        indicesU32_.resize(faces.size() * 3);
        for (size_t i = 0; i < faces.size(); ++i) {
            indicesU32_[i * 3 + 0] = static_cast<uint32_t>(faces[i].v[0]);
            indicesU32_[i * 3 + 1] = static_cast<uint32_t>(faces[i].v[1]);
            indicesU32_[i * 3 + 2] = static_cast<uint32_t>(faces[i].v[2]);
        }

        syncActiveMeshBuffers();

        const auto& dbcs = solver.state.dbcs;
        pinnedU32_.resize(dbcs.size());
        for (size_t i = 0; i < dbcs.size(); ++i) {
            pinnedU32_[i] = static_cast<uint32_t>(dbcs[i].vertex);
        }

        syncTargetPositions();
    }

    void syncTargetPositions() {
        const auto& targets = solver.state.targetPositions;
        targetPositionsF32_.resize(targets.size() * 3);
        for (size_t i = 0; i < targets.size(); ++i) {
            targetPositionsF32_[i * 3 + 0] = static_cast<float>(targets[i].x);
            targetPositionsF32_[i * 3 + 1] = static_cast<float>(targets[i].y);
            targetPositionsF32_[i * 3 + 2] = static_cast<float>(targets[i].z);
        }
    }
};

EMSCRIPTEN_BINDINGS(cloth_module) {
    emscripten::class_<ClothSimEngine>("ClothSimEngine")
        .constructor<>()
        .function("getVertexCount", &ClothSimEngine::getVertexCount)
        .function("getFaceCount", &ClothSimEngine::getFaceCount)
        .function("getPinnedCount", &ClothSimEngine::getPinnedCount)
        .function("reset", &ClothSimEngine::reset)
        .function("initProgressive", &ClothSimEngine::initProgressive)
        .function("getProgressiveLevelCount", &ClothSimEngine::getProgressiveLevelCount)
        .function("getFinestLevelIndex", &ClothSimEngine::getFinestLevelIndex)
        .function("getActiveLevelIndex", &ClothSimEngine::getActiveLevelIndex)
        .function("startProgressiveRollout", &ClothSimEngine::startProgressiveRollout)
        .function("stepProgressiveRollout", &ClothSimEngine::stepProgressiveRollout)
        .function("runProgressiveRollout", &ClothSimEngine::runProgressiveRollout)
        .function("loadRolloutFrame", &ClothSimEngine::loadRolloutFrame)
        .function("setTargetAngle", &ClothSimEngine::setTargetAngle)
        .function("startInverseOpt", &ClothSimEngine::startInverseOpt)
        .function("stepInverseOpt", &ClothSimEngine::stepInverseOpt)
        .function("startInverseIncremental", &ClothSimEngine::startInverseIncremental)
        .function("stepInverseIncremental", &ClothSimEngine::stepInverseIncremental)
        .function("getInverseStatus", &ClothSimEngine::getInverseStatus)
        .function("step", &ClothSimEngine::step)
        .function("setEnergyMask", &ClothSimEngine::setEnergyMask)
        .function("setParams", &ClothSimEngine::setParams)
        .function("setContactParams", &ClothSimEngine::setContactParams)
        .function("setInitialVelocity", &ClothSimEngine::setInitialVelocity)
        .function("setTwistRate", &ClothSimEngine::setTwistRate)
        .function("getColliderInfo", &ClothSimEngine::getColliderInfo)
        .function("getPositionView", &ClothSimEngine::getPositionView)
        .function("getIndexView", &ClothSimEngine::getIndexView)
        .function("getActivePositionView", &ClothSimEngine::getActivePositionView)
        .function("getActiveIndexView", &ClothSimEngine::getActiveIndexView)
        .function("getPinnedIndexView", &ClothSimEngine::getPinnedIndexView)
        .function("getTargetPositionView", &ClothSimEngine::getTargetPositionView)
        .function("getStats", &ClothSimEngine::getStats)
        .function("getProgressiveStatus", &ClothSimEngine::getProgressiveStatus);
}
