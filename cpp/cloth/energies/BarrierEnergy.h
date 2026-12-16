#pragma once

#include "../EnergyTerm.h"
#include <vector>

namespace cloth {

// Phase 4: IPC C2 log-barrier contact energy B(x) + conservative CCD step filtering.
// Supports:
//   - Half-space floor collider (y >= floorY)
//   - Rigid AABB cube collider (vertex-box SDF + cube-corner PT + cloth-edge/cube-edge EE)
//   - Self-collision (cloth PT + EE with sweep-and-prune broadphase & ACCD)
class BarrierEnergy final : public EnergyTerm {
public:
    const char* name() const override { return "Barrier"; }
    EnergyMask flag() const override { return ENERGY_BARRIER; }

    double val(const ClothState& state, const std::vector<Vec3>& x, double scale) const override;
    void addGrad(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 std::vector<Vec3>& grad) const override;
    void addHess(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 BlockCSRMatrix& H, bool projectPD) const override;
    double initStepSize(const ClothState& state, const std::vector<Vec3>& x,
                        const std::vector<Vec3>& p) const override;

    // Collects off-diagonal vertex couplings needed in BlockCSRMatrix for active self-collision.
    static std::vector<EdgePair> collectDynamicCouplings(const ClothState& state,
                                                         const std::vector<Vec3>& x);

    // Populates lagged tangential friction contacts on `state` from active barriers at `x`.
    static void updateFrictionContacts(ClothState& state, const std::vector<Vec3>& x);
};

} // namespace cloth
