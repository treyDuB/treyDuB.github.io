#pragma once

#include "../EnergyTerm.h"

namespace cloth {

// Dirichlet boundary condition (pinning) penalty energy:
//   E(x) = 0.5 * sum_c kDBC * m_i * ||x_i - target_i||^2
// Combined with BlockCSRMatrix::applyDBCProjection for satisfied pins.
class DBCEnergy final : public EnergyTerm {
public:
    const char* name() const override { return "DBC"; }
    EnergyMask flag() const override { return ENERGY_DBC; }

    double val(const ClothState& state, const std::vector<Vec3>& x, double scale) const override;
    void addGrad(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 std::vector<Vec3>& grad) const override;
    void addHess(const ClothState& state, const std::vector<Vec3>& x, double scale,
                 BlockCSRMatrix& H, bool projectPD) const override;

    static int updateSatisfaction(ClothState& state, const std::vector<Vec3>& x, double tol = 1e-6);
    static void updateStiffness(ClothState& state);
};

} // namespace cloth
