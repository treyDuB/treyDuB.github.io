#include "FrictionEnergy.h"

#include <algorithm>
#include <cmath>

namespace cloth {

namespace {

inline double frictionThresh(const ClothState& state) {
    return std::max(state.dt * state.epsVFriction, 1e-8);
}

inline double f0Smooth(double u, double u0) {
    if (u >= u0) {
        return u - u0 / 3.0;
    }
    const double invU0 = 1.0 / u0;
    const double u2 = u * u;
    return -(u2 * u) * (invU0 * invU0) / 3.0 + u2 * invU0;
}

inline double f1Smooth(double u, double u0) {
    if (u >= u0) {
        return 1.0 / std::max(u, 1e-16);
    }
    return 2.0 / u0 - u / (u0 * u0);
}

} // namespace

double FrictionEnergy::val(const ClothState& state, const std::vector<Vec3>& x, double scale) const {
    if (scale == 0.0 || state.muFriction <= 0.0 || state.frictionContacts.empty()) return 0.0;
    const double u0 = frictionThresh(state);
    double sum = 0.0;
    for (const auto& fc : state.frictionContacts) {
        if (fc.normalForce <= 0.0) continue;
        const Vec3 dx = x[fc.vertex] - fc.refPos;
        const double ux = dot(dx, fc.t0);
        const double uy = dot(dx, fc.t1);
        const double u = std::sqrt(ux * ux + uy * uy);
        sum += fc.normalForce * f0Smooth(u, u0);
    }
    return scale * state.muFriction * sum;
}

void FrictionEnergy::addGrad(const ClothState& state, const std::vector<Vec3>& x,
                             double scale, std::vector<Vec3>& grad) const {
    if (scale == 0.0 || state.muFriction <= 0.0 || state.frictionContacts.empty()) return;
    const double u0 = frictionThresh(state);
    const double prefix = scale * state.muFriction;

    for (const auto& fc : state.frictionContacts) {
        if (fc.normalForce <= 0.0) continue;
        const Vec3 dx = x[fc.vertex] - fc.refPos;
        const double ux = dot(dx, fc.t0);
        const double uy = dot(dx, fc.t1);
        const double u = std::sqrt(ux * ux + uy * uy);
        const double f1 = f1Smooth(u, u0);
        const double coeff = prefix * fc.normalForce * f1;
        grad[fc.vertex] += coeff * (ux * fc.t0 + uy * fc.t1);
    }
}

void FrictionEnergy::addHess(const ClothState& state, const std::vector<Vec3>& x,
                             double scale, BlockCSRMatrix& H, bool /*projectPD*/) const {
    if (scale == 0.0 || state.muFriction <= 0.0 || state.frictionContacts.empty()) return;
    const double u0 = frictionThresh(state);
    const double invU0Sq = 1.0 / (u0 * u0);
    const double prefix = scale * state.muFriction;

    for (const auto& fc : state.frictionContacts) {
        if (fc.normalForce <= 0.0) continue;
        const Vec3 dx = x[fc.vertex] - fc.refPos;
        const double ux = dot(dx, fc.t0);
        const double uy = dot(dx, fc.t1);
        const double uSq = ux * ux + uy * uy;
        const double u = std::sqrt(uSq);
        const double w = prefix * fc.normalForce;

        double h00 = 0.0, h01 = 0.0, h11 = 0.0;
        if (u < u0) {
            const double f1 = 2.0 / u0 - u * invU0Sq;
            if (u > 1e-16) {
                const double c = invU0Sq / u;
                h00 = f1 - c * ux * ux;
                h01 = -c * ux * uy;
                h11 = f1 - c * uy * uy;
            } else {
                h00 = 2.0 / u0;
                h11 = 2.0 / u0;
            }
        } else {
            const double invU = 1.0 / u;
            const double invU3 = invU / uSq;
            h00 = invU - ux * ux * invU3;
            h01 = -ux * uy * invU3;
            h11 = invU - uy * uy * invU3;
        }

        const Mat3 block = (Mat3::outer(fc.t0, fc.t0) * h00
                          + (Mat3::outer(fc.t0, fc.t1) + Mat3::outer(fc.t1, fc.t0)) * h01
                          + Mat3::outer(fc.t1, fc.t1) * h11) * w;
        H.addDiagonal(fc.vertex, block);
    }
}

} // namespace cloth
