#pragma once

#include "../EnergyTerm.h"

namespace cloth {

// Phase 4: IPC C1 smooth lagged tangential friction dissipation potential D(x).
// Uses frozen contact normal forces and tangent frames stored in state.frictionContacts.
class FrictionEnergy final : public EnergyTerm {
public:
    const char* name() const override { return "Friction"; }
    EnergyMask flag() const override { return ENERGY_FRICTION; }

    double val(const ClothState& state, const std::vector<Vec3>& x, double scale) const override;
    void addGrad(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 std::vector<Vec3>& grad) const override;
    void addHess(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 BlockCSRMatrix& H, bool projectPD) const override;
};

} // namespace cloth
