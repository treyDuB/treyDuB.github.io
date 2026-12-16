#pragma once

#include "ClothTypes.h"
#include "SparseLinear.h"
#include <cstdint>
#include <vector>

namespace cloth {

enum EnergyMask : uint32_t {
    ENERGY_NONE     = 0u,
    ENERGY_INERTIA  = 1u << 0,
    ENERGY_GRAVITY  = 1u << 1,
    ENERGY_DBC      = 1u << 2,
    ENERGY_MEMBRANE = 1u << 3,
    ENERGY_BENDING  = 1u << 4,
    ENERGY_WIND     = 1u << 5,
    ENERGY_BARRIER  = 1u << 6, // Phase 4: IPC log-barrier contact
    ENERGY_FRICTION = 1u << 7, // Phase 4: IPC lagged tangential friction
    ENERGY_ALL      = ENERGY_INERTIA | ENERGY_GRAVITY | ENERGY_DBC |
                      ENERGY_MEMBRANE | ENERGY_BENDING | ENERGY_WIND |
                      ENERGY_BARRIER | ENERGY_FRICTION
};

// Uniform interface for each composable energy term in the Implicit Backward Euler objective:
//   E_total(x) = E_inertia(x) + sum_k E_k(x, scale = dt^2)
class EnergyTerm {
public:
    virtual ~EnergyTerm() = default;

    virtual const char* name() const = 0;
    virtual EnergyMask flag() const = 0;

    // Optional setup when scene / rest mesh changes.
    virtual void precompute(ClothState& /*state*/) {}

    // Returns scalar potential contribution at candidate positions `x`.
    virtual double val(const ClothState& state, const std::vector<Vec3>& x, double scale) const = 0;

    // Accumulates gradient contribution into `grad` (sized state.numVertices).
    virtual void addGrad(const ClothState& state, const std::vector<Vec3>& x, double scale,
                         std::vector<Vec3>& grad) const = 0;

    // Accumulates 3x3 Hessian blocks into `H`.
    // When `projectPD` is true (forward Newton solve), local element Hessians should be projected SPD.
    // When `projectPD` is false (Phase 3 inverse sensitivity solve), assemble exact unprojected Hessian.
    virtual void addHess(const ClothState& state, const std::vector<Vec3>& x, double scale,
                         BlockCSRMatrix& H, bool projectPD) const = 0;

    // Maximum intersection/inversion-free step size alpha in (0, 1] along direction `p`.
    virtual double initStepSize(const ClothState& /*state*/, const std::vector<Vec3>& /*x*/,
                                const std::vector<Vec3>& /*p*/) const {
        return 1.0;
    }
};

} // namespace cloth
