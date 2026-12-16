#include "WindEnergy.h"
#include <cmath>

namespace cloth {

void WindEnergy::updateWind(ClothState& state, double t) {
    if (state.windType == 0) {
        state.currentWind = Vec3{0.0, 0.0, 0.0};
    } else if (state.windType == 1) {
        state.currentWind = state.windDir;
    } else if (state.windType == 2) {
        double s = (std::sin(state.windOmega * t + state.windPhi) + 1.0) * 0.5;
        state.currentWind = state.windDir * s;
    }
}

double WindEnergy::val(const ClothState& state, const std::vector<Vec3>& x,
                       double scale) const {
    if (state.windType == 0) return 0.0;
    double energy = 0.0;
    for (int i = 0; i < state.numVertices; ++i) {
        energy += -state.nodalMasses[i] * dot(state.currentWind, x[i]) * scale;
    }
    return energy;
}

void WindEnergy::addGrad(const ClothState& state, const std::vector<Vec3>& /*x*/,
                         double scale, std::vector<Vec3>& grad) const {
    if (state.windType == 0) return;
    for (int i = 0; i < state.numVertices; ++i) {
        grad[i] += (-state.nodalMasses[i] * scale) * state.currentWind;
    }
}

void WindEnergy::addHess(const ClothState& /*state*/, const std::vector<Vec3>& /*x*/,
                         double /*scale*/, BlockCSRMatrix& /*H*/, bool /*projectPD*/) const {
    // Hessian is identically zero for spatially uniform wind forces.
}

} // namespace cloth
