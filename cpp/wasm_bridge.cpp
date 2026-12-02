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
        .function("getPositionView", &SimEngine::getPositionView);

    emscripten::class_<ImplicitSimEngine>("ImplicitSimEngine")
        .constructor<>()
        .function("getParticleCount", &ImplicitSimEngine::getParticleCount)
        .function("getSpacing", &ImplicitSimEngine::getSpacing)
        .function("step", &ImplicitSimEngine::step)
        .function("reset", &ImplicitSimEngine::reset)
        .function("setParams", &ImplicitSimEngine::setParams)
        .function("applyMouseForce", &ImplicitSimEngine::applyMouseForce)
        .function("getPositionView", &ImplicitSimEngine::getPositionView);

    emscripten::class_<AdaptiveMLSSimEngine>("AdaptiveMLSSimEngine")
        .constructor<>()
        .function("getParticleCount", &AdaptiveMLSSimEngine::getParticleCount)
        .function("getSpacing", &AdaptiveMLSSimEngine::getSpacing)
        .function("step", &AdaptiveMLSSimEngine::step)
        .function("reset", &AdaptiveMLSSimEngine::reset)
        .function("setParams", &AdaptiveMLSSimEngine::setParams)
        .function("setUseAdaptiveRadius", &AdaptiveMLSSimEngine::setUseAdaptiveRadius)
        .function("applyMouseForce", &AdaptiveMLSSimEngine::applyMouseForce)
        .function("getPositionView", &AdaptiveMLSSimEngine::getPositionView);
}