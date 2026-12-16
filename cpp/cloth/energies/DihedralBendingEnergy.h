#pragma once

#include "../EnergyTerm.h"

namespace cloth {

// Hinge / dihedral angle bending energy (Phi(x) in thesis; dihedral_bending_energy in phyverse).
// Uses 4-vertex stencils state.hinges[h]: shared edge (v0, v1), opposite vertices (v2, v3).
class DihedralBendingEnergy final : public EnergyTerm {
public:
    const char* name() const override { return "DihedralBending"; }
    EnergyMask flag() const override { return ENERGY_BENDING; }

    void precompute(ClothState& state) override;
    double val(const ClothState& state, const std::vector<Vec3>& x, double scale) const override;
    void addGrad(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 std::vector<Vec3>& grad) const override;
    void addHess(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 BlockCSRMatrix& H, bool projectPD) const override;
};

} // namespace cloth
