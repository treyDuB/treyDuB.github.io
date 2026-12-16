#include "ARAPMembraneEnergy.h"
#include "../MathHelpers.h"

#include <algorithm>
#include <cmath>

namespace cloth {

namespace {

double fARAP(double s, double stretchStiff, double compressStiff) {
    double f = (s - 1.0) * (s - 1.0);
    if (s <= 1.0) f *= compressStiff / stretchStiff;
    return f;
}

double gARAP(double s, double stretchStiff, double compressStiff) {
    double g = 2.0 * (s - 1.0);
    if (s <= 1.0) g *= compressStiff / stretchStiff;
    return g;
}

double hARAP(double s, double stretchStiff, double compressStiff) {
    double h = 2.0;
    if (s <= 1.0) h *= compressStiff / stretchStiff;
    return h;
}

void computeDeformationGradient(const Vec3& x0, const Vec3& x1, const Vec3& x2,
                                  const double IB[2][2], double F[3][2]) {
    Vec3 e1 = x1 - x0;
    Vec3 e2 = x2 - x0;
    for (int r = 0; r < 3; ++r) {
        F[r][0] = e1[r] * IB[0][0] + e2[r] * IB[1][0];
        F[r][1] = e1[r] * IB[0][1] + e2[r] * IB[1][1];
    }
}

void computeDUAndDVDivDF(const double U[3][3], const double sigma2[2], const double V2[2][2],
                           double dU_div_dF[9][6], double dV_div_dF[4][6]) {
    double V[3][3] = {};
    V[0][0] = V2[0][0]; V[0][1] = V2[0][1];
    V[1][0] = V2[1][0]; V[1][1] = V2[1][1];
    double sigma[3] = {sigma2[0], sigma2[1], 0.0};

    double dU_ext[9][9] = {};
    double dV_ext[9][9] = {};

    for (int cI = 0; cI < 3; ++cI) {
        int cI_post = (cI + 1) % 3;
        double a00, a01, a10, a11;
        if (std::abs(sigma[cI] - sigma[cI_post]) < 2e-6) {
            a00 = sigma[cI] + 1e-6;
            a01 = sigma[cI_post] - 1e-6;
            a10 = sigma[cI_post] - 1e-6;
            a11 = sigma[cI] + 1e-6;
        } else {
            a00 = sigma[cI];
            a01 = sigma[cI_post];
            a10 = sigma[cI_post];
            a11 = sigma[cI];
        }
        double det = a00 * a11 - a01 * a10;
        if (std::abs(det) < 1e-18) continue;
        double invDet = 1.0 / det;

        for (int rowI = 0; rowI < 3; ++rowI) {
            for (int colI = 0; colI < 3; ++colI) {
                double b0 = U[rowI][cI_post] * V[colI][cI];
                double b1 = -U[rowI][cI] * V[colI][cI_post];
                double w0 = (a11 * b0 - a01 * b1) * invDet;
                double w1 = (-a10 * b0 + a00 * b1) * invDet;

                int fIdx = rowI + colI * 3;
                for (int r = 0; r < 3; ++r) {
                    dU_ext[cI * 3 + r][fIdx] += w0 * U[r][cI_post];
                    dU_ext[cI_post * 3 + r][fIdx] += -w0 * U[r][cI];
                    dV_ext[cI * 3 + r][fIdx] += -w1 * V[r][cI_post];
                    dV_ext[cI_post * 3 + r][fIdx] += w1 * V[r][cI];
                }
            }
        }
    }

    for (int r = 0; r < 9; ++r)
        for (int c = 0; c < 6; ++c)
            dU_div_dF[r][c] = dU_ext[r][c];

    for (int c = 0; c < 6; ++c) {
        dV_div_dF[0][c] = dV_ext[0][c];
        dV_div_dF[1][c] = dV_ext[1][c];
        dV_div_dF[2][c] = dV_ext[3][c];
        dV_div_dF[3][c] = dV_ext[4][c];
    }
}

} // namespace

void ARAPMembraneEnergy::precompute(ClothState& /*state*/) {
    // Rest areas and dmInv are already computed by ClothScenes::computeRestGeometry.
}

double ARAPMembraneEnergy::val(const ClothState& state, const std::vector<Vec3>& x,
                               double scale) const {
    double energy = 0.0;
    const double stretchStiff = state.membraneStretch;
    const double compressStiff = state.membraneCompress;
    if (stretchStiff <= 0.0) return 0.0;

    for (const auto& face : state.faces) {
        double F[3][2];
        computeDeformationGradient(
            x[face.v[0]], x[face.v[1]], x[face.v[2]], face.dmInv, F);

        double U[3][3], sigma[2], V[2][2];
        svd3x2(F, U, sigma, V);

        double vol = face.restArea * state.thickness;
        double coeff = scale * vol * stretchStiff;
        double density = fARAP(sigma[0], stretchStiff, compressStiff)
                       + fARAP(sigma[1], stretchStiff, compressStiff);
        energy += coeff * density;
    }
    return energy;
}

void ARAPMembraneEnergy::addGrad(const ClothState& state, const std::vector<Vec3>& x,
                                 double scale, std::vector<Vec3>& grad) const {
    const double stretchStiff = state.membraneStretch;
    const double compressStiff = state.membraneCompress;
    if (stretchStiff <= 0.0) return;

    for (const auto& face : state.faces) {
        const auto& IB = face.dmInv;
        double F[3][2];
        computeDeformationGradient(
            x[face.v[0]], x[face.v[1]], x[face.v[2]], IB, F);

        double U[3][3], sigma[2], V[2][2];
        svd3x2(F, U, sigma, V);

        double vol = face.restArea * state.thickness;
        double coeff = scale * vol * stretchStiff;

        double dPsi_dF[3][2] = {};
        for (int i = 0; i < 2; ++i) {
            double dS = coeff * gARAP(sigma[i], stretchStiff, compressStiff);
            for (int r = 0; r < 3; ++r) {
                dPsi_dF[r][0] += U[r][i] * dS * V[0][i];
                dPsi_dF[r][1] += U[r][i] * dS * V[1][i];
            }
        }

        Vec3 col0{dPsi_dF[0][0], dPsi_dF[1][0], dPsi_dF[2][0]};
        Vec3 col1{dPsi_dF[0][1], dPsi_dF[1][1], dPsi_dF[2][1]};

        grad[face.v[0]] += -(IB[0][0] + IB[1][0]) * col0 - (IB[0][1] + IB[1][1]) * col1;
        grad[face.v[1]] += IB[0][0] * col0 + IB[0][1] * col1;
        grad[face.v[2]] += IB[1][0] * col0 + IB[1][1] * col1;
    }
}

void ARAPMembraneEnergy::addHess(const ClothState& state, const std::vector<Vec3>& x,
                                 double scale, BlockCSRMatrix& H, bool projectPD) const {
    const double stretchStiff = state.membraneStretch;
    const double compressStiff = state.membraneCompress;
    if (stretchStiff <= 0.0) return;

    for (const auto& face : state.faces) {
        const auto& IB = face.dmInv;
        double F[3][2];
        computeDeformationGradient(
            x[face.v[0]], x[face.v[1]], x[face.v[2]], IB, F);

        double U[3][3], sigma[2], V[2][2];
        svd3x2(F, U, sigma, V);

        double dU_div_dF[9][6];
        double dV_div_dF[4][6];
        computeDUAndDVDivDF(U, sigma, V, dU_div_dF, dV_div_dF);

        double vol = face.restArea * state.thickness;
        double coeff = scale * vol * stretchStiff;

        double d2b_dF2[36] = {};
        for (int i = 0; i < 2; ++i) {
            double d2b_dS2 = coeff * hARAP(sigma[i], stretchStiff, compressStiff);
            double db_dS = coeff * gARAP(sigma[i], stretchStiff, compressStiff);

            double dS_dF[6] = {
                U[0][i] * V[0][i], U[1][i] * V[0][i], U[2][i] * V[0][i],
                U[0][i] * V[1][i], U[1][i] * V[1][i], U[2][i] * V[1][i]
            };

            for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 6; ++c) {
                    d2b_dF2[r * 6 + c] += d2b_dS2 * dS_dF[r] * dS_dF[c];
                }
            }

            for (int Fij = 0; Fij < 6; ++Fij) {
                for (int r = 0; r < 3; ++r) {
                    double dU_r = dU_div_dF[i * 3 + r][Fij];
                    double d2_0 = dU_r * V[0][i] + U[r][i] * dV_div_dF[i * 2 + 0][Fij];
                    double d2_1 = dU_r * V[1][i] + U[r][i] * dV_div_dF[i * 2 + 1][Fij];
                    d2b_dF2[(0 + r) * 6 + Fij] += db_dS * d2_0;
                    d2b_dF2[(3 + r) * 6 + Fij] += db_dS * d2_1;
                }
            }
        }

        if (projectPD) {
            makePDJacobi<6>(d2b_dF2);
        }

        const double w[3][2] = {
            {-(IB[0][0] + IB[1][0]), -(IB[0][1] + IB[1][1])},
            {IB[0][0], IB[0][1]},
            {IB[1][0], IB[1][1]}
        };

        // Chain rule: intermediate(9 x 6) = J_dx^T * d2b_dF2
        double intermediate[9][6] = {};
        for (int a = 0; a < 3; ++a) {
            for (int d = 0; d < 3; ++d) {
                for (int c = 0; c < 6; ++c) {
                    intermediate[a * 3 + d][c] =
                        w[a][0] * d2b_dF2[d * 6 + c] + w[a][1] * d2b_dF2[(3 + d) * 6 + c];
                }
            }
        }

        // Hessian(9 x 9) = intermediate * J_dx
        Mat3 localBlocks[9];
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                Mat3& blk = localBlocks[a * 3 + b];
                for (int da = 0; da < 3; ++da) {
                    for (int db = 0; db < 3; ++db) {
                        blk.m[da][db] =
                            intermediate[a * 3 + da][db] * w[b][0] +
                            intermediate[a * 3 + da][3 + db] * w[b][1];
                    }
                }
            }
        }

        H.addLocalHessian(face.v, 3, localBlocks);
    }
}

} // namespace cloth
