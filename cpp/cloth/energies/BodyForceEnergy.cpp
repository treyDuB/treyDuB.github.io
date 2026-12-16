#include "BodyForceEnergy.h"

namespace cloth {

double BodyForceEnergy::val(const ClothState& state, const std::vector<Vec3>& x,
                            double scale) const {
    double energy = 0.0;
    for (int i = 0; i < state.numVertices; ++i) {
        energy += -state.nodalMasses[i] * dot(state.gravity, x[i]) * scale;
    }
    return energy;
}

void BodyForceEnergy::addGrad(const ClothState& state, const std::vector<Vec3>& /*x*/,
                              double scale, std::vector<Vec3>& grad) const {
    for (int i = 0; i < state.numVertices; ++i) {
        grad[i] += (-state.nodalMasses[i] * scale) * state.gravity;
    }
}

void BodyForceEnergy::addHess(const ClothState& /*state*/, const std::vector<Vec3>& /*x*/,
                              double /*scale*/, BlockCSRMatrix& /*H*/, bool /*projectPD*/) const {
    // Hessian is identically zero for constant body forces.
}

} // namespace cloth
