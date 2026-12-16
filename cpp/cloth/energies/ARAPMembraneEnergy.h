#pragma once

#include "../EnergyTerm.h"

namespace cloth {

// Triangle membrane elasticity (Psi(x) in thesis; arap_membrane_energy in phyverse).
// Uses state.faces[f].dmInv, state.faces[f].restArea, state.thickness,
// state.membraneStretch, and state.membraneCompress.
class ARAPMembraneEnergy final : public EnergyTerm {
public:
    const char* name() const override { return "ARAPMembrane"; }
    EnergyMask flag() const override { return ENERGY_MEMBRANE; }

    void precompute(ClothState& state) override;
    double val(const ClothState& state, const std::vector<Vec3>& x, double scale) const override;
    void addGrad(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 std::vector<Vec3>& grad) const override;
    void addHess(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 BlockCSRMatrix& H, bool projectPD) const override;
};

} // namespace cloth
