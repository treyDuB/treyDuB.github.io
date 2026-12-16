#pragma once

#include "../EnergyTerm.h"

namespace cloth {

// Inertial potential: E(x) = 0.5 * sum_i m_i * ||x_i - tildeX_i||^2
// Note: Inertia does NOT multiply by `scale = dt^2` (matches phyverse inertia_energy_x).
class InertiaEnergy final : public EnergyTerm {
public:
    const char* name() const override { return "Inertia"; }
    EnergyMask flag() const override { return ENERGY_INERTIA; }

    double val(const ClothState& state, const std::vector<Vec3>& x, double scale) const override;
    void addGrad(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 std::vector<Vec3>& grad) const override;
    void addHess(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 BlockCSRMatrix& H, bool projectPD) const override;
};

} // namespace cloth
