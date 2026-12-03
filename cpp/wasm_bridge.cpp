#include <emscripten/bind.h>
#include <emscripten/val.h>
#include "solvers/SPHFluidSolver.h"
#include "solvers/ImplicitSPHSolver.h"
#include "solvers/AdaptiveMLSSPHSolver.h"

class SimEngine {
public:
    SPHFluidSolver solver;

    SimEngine() : solver() {}

    int getParticleCount() const {
        return solver.getParticleCount();
    }

    float getSpacing() const {
        return solver.getSpacing();
    }

    void step(float dt, int substeps) {
        solver.step(dt, substeps);
    }

    void reset() {
        solver.resetDamBreak();
    }

    void setParams(float gasConstant, float viscosity, float gravityY) {
        solver.gasConstant = gasConstant;
        solver.viscosity = viscosity;
        solver.gravityY = gravityY;
    }

    void applyMouseForce(float ox, float oy, float oz,
                         float dx, float dy, float dz,
                         float vx, float vy, float vz) {
        solver.applyMouseForce(ox, oy, oz, dx, dy, dz, vx, vy, vz);
    }

    emscripten::val getPositionView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.positions.size(), solver.positions.data())
        );
    }

    emscripten::val getVelocityView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.velocities.size(), solver.velocities.data())
        );
    }

    emscripten::val getDeformationView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.defGrad.size(), solver.defGrad.data())
        );
    }

    void setDeformParams(float relaxation) {
        solver.deformRelaxation = relaxation;
    }

    void updateVolumeGrid(int nx, int ny, int nz, float radiusScale) {
        solver.computeVolumeGrid(nx, ny, nz, radiusScale);
    }

    emscripten::val getVolumeGridView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.volumeGrid.rgba16f.size(), solver.volumeGrid.rgba16f.data())
        );
    }

    void updateSplatBuffer(float radiusScale) {
        solver.computeSplatBuffer(radiusScale);
    }

    emscripten::val getSplatBufferView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.gpuSplatData.size(), solver.gpuSplatData.data())
        );
    }

    void setWaveWall(bool enabled, float frequency, float distance) {
        solver.setWaveWall(enabled, frequency, distance);
    }

    float getRightWallX() const {
        return solver.getRightWallX();
    }

    float getVolumeMaxX() const {
        return solver.getVolumeMaxX();
    }
};

class ImplicitSimEngine {
public:
    ImplicitSPHSolver solver;

    ImplicitSimEngine() : solver() {}

    int getParticleCount() const {
        return solver.getParticleCount();
    }

    float getSpacing() const {
        return solver.getSpacing();
    }

    void step(float dt, int substeps) {
        solver.step(dt, substeps);
    }

    void reset() {
        solver.resetDamBreak();
    }

    void setParams(float kI, float viscosity, float gravityY) {
        solver.kI = kI;
        solver.viscosity = viscosity;
        solver.gravityY = gravityY;
    }

    void applyMouseForce(float ox, float oy, float oz,
                         float dx, float dy, float dz,
                         float vx, float vy, float vz) {
        solver.applyMouseForce(ox, oy, oz, dx, dy, dz, vx, vy, vz);
    }

    emscripten::val getPositionView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.positions.size(), solver.positions.data())
        );
    }

    emscripten::val getVelocityView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.velocities.size(), solver.velocities.data())
        );
    }

    emscripten::val getDeformationView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.defGrad.size(), solver.defGrad.data())
        );
    }

    void setDeformParams(float relaxation) {
        solver.deformRelaxation = relaxation;
    }

    void updateVolumeGrid(int nx, int ny, int nz, float radiusScale) {
        solver.computeVolumeGrid(nx, ny, nz, radiusScale);
    }

    emscripten::val getVolumeGridView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.volumeGrid.rgba16f.size(), solver.volumeGrid.rgba16f.data())
        );
    }

    void updateSplatBuffer(float radiusScale) {
        solver.computeSplatBuffer(radiusScale);
    }

    emscripten::val getSplatBufferView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.gpuSplatData.size(), solver.gpuSplatData.data())
        );
    }

    void setWaveWall(bool enabled, float frequency, float distance) {
        solver.setWaveWall(enabled, frequency, distance);
    }

    float getRightWallX() const {
        return solver.getRightWallX();
    }

    float getVolumeMaxX() const {
        return solver.getVolumeMaxX();
    }
};

class AdaptiveMLSSimEngine {
public:
    AdaptiveMLSSPHSolver solver;

    AdaptiveMLSSimEngine() : solver() {}

    int getParticleCount() const {
        return solver.getParticleCount();
    }

    float getSpacing() const {
        return solver.getSpacing();
    }

    void step(float dt, int substeps) {
        solver.step(dt, substeps);
    }

    void reset() {
        solver.resetDamBreak();
    }

    void setParams(float kI, float viscosity, float gravityY, int kNeighbors) {
        solver.kI = kI;
        solver.viscosity = viscosity;
        solver.gravityY = gravityY;
        solver.kNeighbors = kNeighbors;
    }

    void setUseAdaptiveRadius(bool enabled) {
        solver.useAdaptiveRadius = enabled;
    }

    void applyMouseForce(float ox, float oy, float oz,
                         float dx, float dy, float dz,
                         float vx, float vy, float vz) {
        solver.applyMouseForce(ox, oy, oz, dx, dy, dz, vx, vy, vz);
    }

    emscripten::val getPositionView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.positions.size(), solver.positions.data())
        );
    }

    emscripten::val getVelocityView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.velocities.size(), solver.velocities.data())
        );
    }

    emscripten::val getDeformationView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.defGrad.size(), solver.defGrad.data())
        );
    }

    void setDeformParams(float relaxation) {
        solver.deformRelaxation = relaxation;
    }

    void updateVolumeGrid(int nx, int ny, int nz, float radiusScale) {
        solver.computeVolumeGrid(nx, ny, nz, radiusScale);
    }

    emscripten::val getVolumeGridView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.volumeGrid.rgba16f.size(), solver.volumeGrid.rgba16f.data())
        );
    }

    void updateSplatBuffer(float radiusScale) {
        solver.computeSplatBuffer(radiusScale);
    }

    emscripten::val getSplatBufferView() {
        return emscripten::val(
            emscripten::typed_memory_view(solver.gpuSplatData.size(), solver.gpuSplatData.data())
        );
    }

    void setWaveWall(bool enabled, float frequency, float distance) {
        solver.setWaveWall(enabled, frequency, distance);
    }

    float getRightWallX() const {
        return solver.getRightWallX();
    }

    float getVolumeMaxX() const {
        return solver.getVolumeMaxX();
    }
};

EMSCRIPTEN_BINDINGS(sim_module) {
    emscripten::class_<SimEngine>("SimEngine")
        .constructor<>()
        .function("getParticleCount", &SimEngine::getParticleCount)
        .function("getSpacing", &SimEngine::getSpacing)
        .function("step", &SimEngine::step)
        .function("reset", &SimEngine::reset)
        .function("setParams", &SimEngine::setParams)
        .function("applyMouseForce", &SimEngine::applyMouseForce)
        .function("getPositionView", &SimEngine::getPositionView)
        .function("getVelocityView", &SimEngine::getVelocityView)
        .function("getDeformationView", &SimEngine::getDeformationView)
        .function("setDeformParams", &SimEngine::setDeformParams)
        .function("updateVolumeGrid", &SimEngine::updateVolumeGrid)
        .function("getVolumeGridView", &SimEngine::getVolumeGridView)
        .function("updateSplatBuffer", &SimEngine::updateSplatBuffer)
        .function("getSplatBufferView", &SimEngine::getSplatBufferView)
        .function("setWaveWall", &SimEngine::setWaveWall)
        .function("getRightWallX", &SimEngine::getRightWallX)
        .function("getVolumeMaxX", &SimEngine::getVolumeMaxX);

    emscripten::class_<ImplicitSimEngine>("ImplicitSimEngine")
        .constructor<>()
        .function("getParticleCount", &ImplicitSimEngine::getParticleCount)
        .function("getSpacing", &ImplicitSimEngine::getSpacing)
        .function("step", &ImplicitSimEngine::step)
        .function("reset", &ImplicitSimEngine::reset)
        .function("setParams", &ImplicitSimEngine::setParams)
        .function("applyMouseForce", &ImplicitSimEngine::applyMouseForce)
        .function("getPositionView", &ImplicitSimEngine::getPositionView)
        .function("getVelocityView", &ImplicitSimEngine::getVelocityView)
        .function("getDeformationView", &ImplicitSimEngine::getDeformationView)
        .function("setDeformParams", &ImplicitSimEngine::setDeformParams)
        .function("updateVolumeGrid", &ImplicitSimEngine::updateVolumeGrid)
        .function("getVolumeGridView", &ImplicitSimEngine::getVolumeGridView)
        .function("updateSplatBuffer", &ImplicitSimEngine::updateSplatBuffer)
        .function("getSplatBufferView", &ImplicitSimEngine::getSplatBufferView)
        .function("setWaveWall", &ImplicitSimEngine::setWaveWall)
        .function("getRightWallX", &ImplicitSimEngine::getRightWallX)
        .function("getVolumeMaxX", &ImplicitSimEngine::getVolumeMaxX);

    emscripten::class_<AdaptiveMLSSimEngine>("AdaptiveMLSSimEngine")
        .constructor<>()
        .function("getParticleCount", &AdaptiveMLSSimEngine::getParticleCount)
        .function("getSpacing", &AdaptiveMLSSimEngine::getSpacing)
        .function("step", &AdaptiveMLSSimEngine::step)
        .function("reset", &AdaptiveMLSSimEngine::reset)
        .function("setParams", &AdaptiveMLSSimEngine::setParams)
        .function("setUseAdaptiveRadius", &AdaptiveMLSSimEngine::setUseAdaptiveRadius)
        .function("applyMouseForce", &AdaptiveMLSSimEngine::applyMouseForce)
        .function("getPositionView", &AdaptiveMLSSimEngine::getPositionView)
        .function("getVelocityView", &AdaptiveMLSSimEngine::getVelocityView)
        .function("getDeformationView", &AdaptiveMLSSimEngine::getDeformationView)
        .function("setDeformParams", &AdaptiveMLSSimEngine::setDeformParams)
        .function("updateVolumeGrid", &AdaptiveMLSSimEngine::updateVolumeGrid)
        .function("getVolumeGridView", &AdaptiveMLSSimEngine::getVolumeGridView)
        .function("updateSplatBuffer", &AdaptiveMLSSimEngine::updateSplatBuffer)
        .function("getSplatBufferView", &AdaptiveMLSSimEngine::getSplatBufferView)
        .function("setWaveWall", &AdaptiveMLSSimEngine::setWaveWall)
        .function("getRightWallX", &AdaptiveMLSSimEngine::getRightWallX)
        .function("getVolumeMaxX", &AdaptiveMLSSimEngine::getVolumeMaxX);
}