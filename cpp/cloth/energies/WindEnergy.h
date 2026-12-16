#pragma once

#include "../EnergyTerm.h"

namespace cloth {

// External wind potential: E(x) = -sum_i m_i * dot(currentWind, x_i) * scale
// Matches phyverse/core/dir_pd_cloth/energy/wind_energy.cpp.
class WindEnergy final : public EnergyTerm {
public:
    const char* name() const override { return "Wind"; }
    EnergyMask flag() const override { return ENERGY_WIND; }

    static void updateWind(ClothState& state, double t);

    double val(const ClothState& state, const std::vector<Vec3>& x, double scale) const override;
    void addGrad(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 std::vector<Vec3>& grad) const override;
    void addHess(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 BlockCSRMatrix& H, bool projectPD) const override;
};

} // namespace cloth
