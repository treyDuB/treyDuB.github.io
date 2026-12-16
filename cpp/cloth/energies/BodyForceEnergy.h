#pragma once

#include "../EnergyTerm.h"

namespace cloth {

// Gravity / body force potential: E(x) = -sum_i m_i * dot(g, x_i) * scale
class BodyForceEnergy final : public EnergyTerm {
public:
    const char* name() const override { return "Gravity"; }
    EnergyMask flag() const override { return ENERGY_GRAVITY; }

    double val(const ClothState& state, const std::vector<Vec3>& x, double scale) const override;
    void addGrad(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 std::vector<Vec3>& grad) const override;
    void addHess(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 BlockCSRMatrix& H, bool projectPD) const override;
};

} // namespace cloth
