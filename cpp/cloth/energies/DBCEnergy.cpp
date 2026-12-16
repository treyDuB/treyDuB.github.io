#include "DBCEnergy.h"

namespace cloth {

double DBCEnergy::val(const ClothState& state, const std::vector<Vec3>& x,
                      double /*scale*/) const {
    double energy = 0.0;
    for (const auto& c : state.dbcs) {
        double m = state.nodalMasses[c.vertex];
        Vec3 diff = x[c.vertex] - c.target;
        energy += 0.5 * state.kDBC * m * diff.normSq();
    }
    return energy;
}

void DBCEnergy::addGrad(const ClothState& state, const std::vector<Vec3>& x,
                        double /*scale*/, std::vector<Vec3>& grad) const {
    for (const auto& c : state.dbcs) {
        double m = state.nodalMasses[c.vertex];
        grad[c.vertex] += (state.kDBC * m) * (x[c.vertex] - c.target);
    }
}

void DBCEnergy::addHess(const ClothState& state, const std::vector<Vec3>& /*x*/,
                        double /*scale*/, BlockCSRMatrix& H, bool /*projectPD*/) const {
    for (const auto& c : state.dbcs) {
        double k = state.kDBC * state.nodalMasses[c.vertex];
        H.addDiagonal(c.vertex, Mat3::diag(k, k, k));
    }
}

int DBCEnergy::updateSatisfaction(ClothState& state, const std::vector<Vec3>& x, double tol) {
    int satisfiedCount = 0;
    state.dbcSatisfied.assign(state.dbcs.size(), 0);
    const double invDt = (state.dt > 0.0) ? (1.0 / state.dt) : 1.0;
    for (size_t i = 0; i < state.dbcs.size(); ++i) {
        const auto& c = state.dbcs[i];
        if ((x[c.vertex] - c.target).maxAbs() * invDt <= tol) {
            state.dbcSatisfied[i] = 1;
            ++satisfiedCount;
        }
    }
    return satisfiedCount;
}

void DBCEnergy::updateStiffness(ClothState& state) {
    if (state.kDBC < 1e12) {
        state.kDBC *= 2.0;
    }
}

} // namespace cloth
