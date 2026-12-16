#include "DihedralBendingEnergy.h"
#include "../MathHelpers.h"

#include <cmath>

namespace cloth {

namespace {

Vec3 computeMHat(const Vec3& xp, const Vec3& xe0, const Vec3& xe1) {
    Vec3 e = xe1 - xe0;
    double eSq = e.normSq();
    if (eSq < 1e-24) return Vec3{0.0, 0.0, 0.0};
    Vec3 m = xe0 + (dot(xp - xe0, e) / eSq) * e - xp;
    double mLen = m.norm();
    return (mLen > 1e-12) ? (m / mLen) : Vec3{0.0, 0.0, 0.0};
}

void dihedralAngleGradient(const Vec3& v0, const Vec3& v1,
                           const Vec3& v2, const Vec3& v3,
                           double grad[12]) {
    Vec3 e0 = v2 - v1;
    Vec3 e1 = v0 - v1;
    Vec3 e2 = v3 - v1;
    Vec3 e3 = v0 - v2;
    Vec3 e4 = v3 - v2;

    Vec3 n1 = cross(e0, e1);
    Vec3 n2 = cross(e2, e0);
    double n1Sq = n1.normSq();
    double n2Sq = n2.normSq();
    double e0Norm = e0.norm();
    if (e0Norm < 1e-12 || n1Sq < 1e-24 || n2Sq < 1e-24) {
        for (int i = 0; i < 12; ++i) grad[i] = 0.0;
        return;
    }

    Vec3 g0 = (-e0Norm / n1Sq) * n1;
    Vec3 g1 = (-dot(e0, e3) / (e0Norm * n1Sq)) * n1 - (dot(e0, e4) / (e0Norm * n2Sq)) * n2;
    Vec3 g2 = (dot(e0, e1) / (e0Norm * n1Sq)) * n1 + (dot(e0, e2) / (e0Norm * n2Sq)) * n2;
    Vec3 g3 = (-e0Norm / n2Sq) * n2;

    for (int d = 0; d < 3; ++d) {
        grad[0 * 3 + d] = g0[d];
        grad[1 * 3 + d] = g1[d];
        grad[2 * 3 + d] = g2[d];
        grad[3 * 3 + d] = g3[d];
    }
}

void dihedralAngleHessian(const Vec3& v0, const Vec3& v1,
                          const Vec3& v2, const Vec3& v3,
                          double hess[144]) {
    for (int i = 0; i < 144; ++i) hess[i] = 0.0;

    Vec3 e[5] = {v2 - v1, v0 - v1, v3 - v1, v0 - v2, v3 - v2};
    double normE[5] = {e[0].norm(), e[1].norm(), e[2].norm(), e[3].norm(), e[4].norm()};
    Vec3 n1 = cross(e[0], e[1]);
    Vec3 n2 = cross(e[2], e[0]);
    double n1Norm = n1.norm();
    double n2Norm = n2.norm();
    for (int i = 0; i < 5; ++i) {
        if (normE[i] < 1e-12) return;
    }
    if (n1Norm < 1e-12 || n2Norm < 1e-12) return;

    Vec3 mHat1 = computeMHat(v2, v1, v0);
    Vec3 mHat2 = computeMHat(v2, v1, v3);
    Vec3 mHat3 = computeMHat(v1, v2, v0);
    Vec3 mHat4 = computeMHat(v1, v2, v3);
    Vec3 mHat01 = computeMHat(v0, v1, v2);
    Vec3 mHat02 = computeMHat(v3, v1, v2);

    double cosalpha1 = dot(e[0], e[1]) / (normE[0] * normE[1]);
    double cosalpha2 = dot(e[0], e[2]) / (normE[0] * normE[2]);
    double cosalpha3 = -dot(e[0], e[3]) / (normE[0] * normE[3]);
    double cosalpha4 = -dot(e[0], e[4]) / (normE[0] * normE[4]);

    double h1 = n1Norm / normE[1];
    double h2 = n2Norm / normE[2];
    double h3 = n1Norm / normE[3];
    double h4 = n2Norm / normE[4];
    double h01 = n1Norm / normE[0];
    double h02 = n2Norm / normE[0];

    Mat3 N1_01 = Mat3::outer(n1, mHat01 * (1.0 / (h01 * h01 * n1Norm)));
    Mat3 N2_02 = Mat3::outer(n2, mHat02 * (1.0 / (h02 * h02 * n2Norm)));
    Mat3 N1_3 = Mat3::outer(n1, mHat3 * (1.0 / (h01 * h3 * n1Norm)));
    Mat3 N1_1 = Mat3::outer(n1, mHat1 * (1.0 / (h01 * h1 * n1Norm)));
    Mat3 N2_4 = Mat3::outer(n2, mHat4 * (1.0 / (h02 * h4 * n2Norm)));
    Mat3 N2_2 = Mat3::outer(n2, mHat2 * (1.0 / (h02 * h2 * n2Norm)));

    Mat3 M3_01_1 = Mat3::outer(mHat01 * (cosalpha3 / (h3 * h01 * n1Norm)), n1);
    Mat3 M1_01_1 = Mat3::outer(mHat01 * (cosalpha1 / (h1 * h01 * n1Norm)), n1);
    Mat3 M1_1_1 = Mat3::outer(mHat1 * (cosalpha1 / (h1 * h1 * n1Norm)), n1);
    Mat3 M3_3_1 = Mat3::outer(mHat3 * (cosalpha3 / (h3 * h3 * n1Norm)), n1);
    Mat3 M3_1_1 = Mat3::outer(mHat1 * (cosalpha3 / (h3 * h1 * n1Norm)), n1);
    Mat3 M1_3_1 = Mat3::outer(mHat3 * (cosalpha1 / (h1 * h3 * n1Norm)), n1);

    Mat3 M4_02_2 = Mat3::outer(mHat02 * (cosalpha4 / (h4 * h02 * n2Norm)), n2);
    Mat3 M2_02_2 = Mat3::outer(mHat02 * (cosalpha2 / (h2 * h02 * n2Norm)), n2);
    Mat3 M4_4_2 = Mat3::outer(mHat4 * (cosalpha4 / (h4 * h4 * n2Norm)), n2);
    Mat3 M2_4_2 = Mat3::outer(mHat4 * (cosalpha2 / (h2 * h4 * n2Norm)), n2);
    Mat3 M4_2_2 = Mat3::outer(mHat2 * (cosalpha4 / (h4 * h2 * n2Norm)), n2);
    Mat3 M2_2_2 = Mat3::outer(mHat2 * (cosalpha2 / (h2 * h2 * n2Norm)), n2);

    Mat3 B1 = Mat3::outer(n1, mHat01 * (1.0 / (normE[0] * normE[0] * n1Norm)));
    Mat3 B2 = Mat3::outer(n2, mHat02 * (1.0 / (normE[0] * normE[0] * n2Norm)));

    auto setBlock = [&](int bi, int bj, const Mat3& M) {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                hess[(bi * 3 + r) * 12 + (bj * 3 + c)] = M.m[r][c];
    };

    Mat3 H00 = (N1_01 + N1_01.transpose()) * -1.0;
    Mat3 H10 = M3_01_1 - N1_3;
    Mat3 H20 = M1_01_1 - N1_1;
    Mat3 H11 = M3_3_1 + M3_3_1.transpose() - B1 + M4_4_2 + M4_4_2.transpose() - B2;
    Mat3 H12 = M3_1_1 + M1_3_1.transpose() + B1 + M4_2_2 + M2_4_2.transpose() + B2;
    Mat3 H13 = M4_02_2 - N2_4;
    Mat3 H22 = M1_1_1 + M1_1_1.transpose() - B1 + M2_2_2 + M2_2_2.transpose() - B2;
    Mat3 H23 = M2_02_2 - N2_2;
    Mat3 H33 = (N2_02 + N2_02.transpose()) * -1.0;

    setBlock(0, 0, H00);
    setBlock(1, 0, H10); setBlock(0, 1, H10.transpose());
    setBlock(2, 0, H20); setBlock(0, 2, H20.transpose());
    setBlock(1, 1, H11);
    setBlock(1, 2, H12); setBlock(2, 1, H12.transpose());
    setBlock(1, 3, H13); setBlock(3, 1, H13.transpose());
    setBlock(2, 2, H22);
    setBlock(2, 3, H23); setBlock(3, 2, H23.transpose());
    setBlock(3, 3, H33);
}

double effectiveKBend(const ClothState& state) {
    double t3 = state.thickness * state.thickness * state.thickness;
    return state.bendingStiffness / (24.0 * (1.0 - state.nuBending * state.nuBending)) * t3;
}

} // namespace

void DihedralBendingEnergy::precompute(ClothState& /*state*/) {
    // Hinge rest angles, edge lengths, and restH are initialized in ClothScenes.
}

double DihedralBendingEnergy::val(const ClothState& state, const std::vector<Vec3>& x,
                                  double scale) const {
    const double kBend = effectiveKBend(state);
    if (kBend <= 0.0) return 0.0;

    double energy = 0.0;
    for (const auto& h : state.hinges) {
        if (h.restH <= 1e-18) continue;
        double theta = computeDihedralAngle(
            x[h.v[0]], x[h.v[1]], x[h.v[2]], x[h.v[3]]);
        double dTheta = theta - h.restAngle;
        energy += scale * kBend * (dTheta * dTheta) * h.restEdgeLen / h.restH;
    }
    return energy;
}

void DihedralBendingEnergy::addGrad(const ClothState& state, const std::vector<Vec3>& x,
                                    double scale, std::vector<Vec3>& grad) const {
    const double kBend = effectiveKBend(state);
    if (kBend <= 0.0) return;

    for (const auto& h : state.hinges) {
        if (h.restH <= 1e-18) continue;
        double theta = computeDihedralAngle(
            x[h.v[0]], x[h.v[1]], x[h.v[2]], x[h.v[3]]);
        double localGrad[12];
        dihedralAngleGradient(x[h.v[0]], x[h.v[1]], x[h.v[2]], x[h.v[3]], localGrad);

        double coeff = scale * kBend * 2.0 * (theta - h.restAngle) * h.restEdgeLen / h.restH;
        for (int i = 0; i < 4; ++i) {
            grad[h.v[i]] += Vec3{
                coeff * localGrad[i * 3 + 0],
                coeff * localGrad[i * 3 + 1],
                coeff * localGrad[i * 3 + 2]
            };
        }
    }
}

void DihedralBendingEnergy::addHess(const ClothState& state, const std::vector<Vec3>& x,
                                    double scale, BlockCSRMatrix& H, bool projectPD) const {
    const double kBend = effectiveKBend(state);
    if (kBend <= 0.0) return;

    for (const auto& h : state.hinges) {
        if (h.restH <= 1e-18) continue;
        double theta = computeDihedralAngle(
            x[h.v[0]], x[h.v[1]], x[h.v[2]], x[h.v[3]]);
        double localGrad[12];
        dihedralAngleGradient(x[h.v[0]], x[h.v[1]], x[h.v[2]], x[h.v[3]], localGrad);

        double localHess[144];
        dihedralAngleHessian(x[h.v[0]], x[h.v[1]], x[h.v[2]], x[h.v[3]], localHess);

        double coeff0 = scale * kBend * 2.0 * (theta - h.restAngle) * h.restEdgeLen / h.restH;
        double coeff1 = scale * kBend * 2.0 * h.restEdgeLen / h.restH;
        for (int i = 0; i < 12; ++i) {
            for (int j = 0; j < 12; ++j) {
                localHess[i * 12 + j] =
                    coeff0 * localHess[i * 12 + j] + coeff1 * localGrad[i] * localGrad[j];
            }
        }

        if (projectPD) {
            makePDJacobi<12>(localHess, 1e-12);
        }

        Mat3 localBlocks[16];
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                Mat3& blk = localBlocks[a * 4 + b];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        blk.m[r][c] = localHess[(a * 3 + r) * 12 + (b * 3 + c)];
                    }
                }
            }
        }
        H.addLocalHessian(h.v, 4, localBlocks);
    }
}

} // namespace cloth
