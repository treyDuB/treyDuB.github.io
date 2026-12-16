#include "InertiaEnergy.h"

namespace cloth {

double InertiaEnergy::val(const ClothState& state, const std::vector<Vec3>& x,
                          double /*scale*/) const {
    double energy = 0.0;
    for (int i = 0; i < state.numVertices; ++i) {
        Vec3 diff = x[i] - state.tildeX[i];
        energy += 0.5 * state.nodalMasses[i] * diff.normSq();
    }
    return energy;
}

void InertiaEnergy::addGrad(const ClothState& state, const std::vector<Vec3>& x,
                            double /*scale*/, std::vector<Vec3>& grad) const {
    for (int i = 0; i < state.numVertices; ++i) {
        grad[i] += state.nodalMasses[i] * (x[i] - state.tildeX[i]);
    }
}

void InertiaEnergy::addHess(const ClothState& state, const std::vector<Vec3>& /*x*/,
                            double /*scale*/, BlockCSRMatrix& H, bool /*projectPD*/) const {
    for (int i = 0; i < state.numVertices; ++i) {
        double m = state.nodalMasses[i];
        H.addDiagonal(i, Mat3::diag(m, m, m));
    }
}

} // namespace cloth
