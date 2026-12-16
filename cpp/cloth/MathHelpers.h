#pragma once

#include "ClothTypes.h"
#include <algorithm>
#include <cmath>

namespace cloth {

// Jacobi eigenvalue projection of an N x N symmetric matrix onto the PSD cone.
// Matches phyverse make_pd_jacobi<double, N>.
template <int N>
void makePDJacobi(double* S, double tol = 1e-9) {
    // Symmetrize first
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double avg = 0.5 * (S[i * N + j] + S[j * N + i]);
            S[i * N + j] = avg;
            S[j * N + i] = avg;
        }
    }

    double maxS = 0.0;
    for (int i = 0; i < N * N; ++i) {
        maxS = std::max(maxS, std::abs(S[i]));
    }
    if (maxS < 1e-18) return;

    auto maxInd = [&](int k) {
        int m = k + 1;
        for (int i = k + 2; i < N; ++i) {
            if (std::abs(S[k * N + i]) > std::abs(S[k * N + m])) {
                m = i;
            }
        }
        return m;
    };

    double E[N * N];
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            E[i * N + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    double e[N];
    int ind[N];
    bool changed[N];
    int state = N;
    for (int k = 0; k < N; ++k) {
        ind[k] = (k < N - 1) ? maxInd(k) : (N - 1);
        e[k] = S[k * N + k];
        changed[k] = true;
    }

    auto update = [&](int k, double t) {
        double y = e[k];
        e[k] = y + t;
        if (changed[k] && y == e[k]) {
            changed[k] = false;
            --state;
        } else if (!changed[k] && y != e[k]) {
            changed[k] = true;
            ++state;
        }
    };

    auto rotate = [&](int k, int l, int i, int j, double s, double c) {
        double skl = S[k * N + l];
        double sij = S[i * N + j];
        S[k * N + l] = c * skl - s * sij;
        S[i * N + j] = s * skl + c * sij;
    };

    const int maxSweeps = 50 * N * N;
    for (int iter = 0; iter < maxSweeps && state != 0; ++iter) {
        int m = 0;
        for (int k = 1; k < N - 1; ++k) {
            if (std::abs(S[k * N + ind[k]]) > std::abs(S[m * N + ind[m]])) {
                m = k;
            }
        }
        int k = m;
        int l = ind[m];
        double p = S[k * N + l];
        if (std::abs(p) < maxS * tol) break;

        double y = 0.5 * (e[l] - e[k]);
        double d = std::abs(y) + std::sqrt(p * p + y * y);
        double r = std::sqrt(p * p + d * d);
        double c = d / r;
        double s = p / r;
        double t = p * p / d;
        if (y < 0.0) {
            s = -s;
            t = -t;
        }
        S[k * N + l] = 0.0;
        update(k, -t);
        update(l, t);

        for (int i = 0; i <= k - 1; ++i) rotate(i, k, i, l, s, c);
        for (int i = k + 1; i <= l - 1; ++i) rotate(k, i, i, l, s, c);
        for (int i = l + 1; i < N; ++i) rotate(k, i, l, i, s, c);
        for (int i = 0; i < N; ++i) {
            double eik = E[i * N + k];
            double eil = E[i * N + l];
            E[i * N + k] = c * eik - s * eil;
            E[i * N + l] = s * eik + c * eil;
        }
        for (int i = 0; i < N - 1; ++i) {
            ind[i] = maxInd(i);
        }
    }

    for (int i = 0; i < N; ++i) {
        e[i] = std::max(e[i], 0.0);
    }
    for (int i = 0; i < N * N; ++i) {
        S[i] = 0.0;
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double ejEij = E[i * N + j] * e[j];
            for (int k = 0; k < N; ++k) {
                S[i * N + k] += ejEij * E[k * N + j];
            }
        }
    }
}

// Exact analytical SVD of a 3x2 matrix F = U * diag(sigma[0], sigma[1], 0) * V^T
// with U orthonormal 3x3 (det U = +1), sigma[0] >= sigma[1] >= 0, V orthonormal 2x2.
inline void svd3x2(const double F[3][2], double U[3][3], double sigma[2], double V[2][2]) {
    double c00 = F[0][0] * F[0][0] + F[1][0] * F[1][0] + F[2][0] * F[2][0];
    double c01 = F[0][0] * F[0][1] + F[1][0] * F[1][1] + F[2][0] * F[2][1];
    double c11 = F[0][1] * F[0][1] + F[1][1] * F[1][1] + F[2][1] * F[2][1];

    double c = 1.0, s = 0.0;
    double lam0 = c00, lam1 = c11;
    if (std::abs(c01) > 1e-16 * (c00 + c11 + 1e-30)) {
        double tau = 0.5 * (c11 - c00) / c01;
        double t = -(tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        c = 1.0 / std::sqrt(1.0 + t * t);
        s = c * t;
        lam0 = c * c * c00 + 2.0 * c * s * c01 + s * s * c11;
        lam1 = s * s * c00 - 2.0 * c * s * c01 + c * c * c11;
        // V = [c -s; s c]
        V[0][0] = c;  V[0][1] = -s;
        V[1][0] = s;  V[1][1] = c;
    } else {
        V[0][0] = 1.0; V[0][1] = 0.0;
        V[1][0] = 0.0; V[1][1] = 1.0;
    }

    if (lam0 < lam1) {
        std::swap(lam0, lam1);
        std::swap(V[0][0], V[0][1]);
        std::swap(V[1][0], V[1][1]);
    }

    sigma[0] = std::sqrt(std::max(0.0, lam0));
    sigma[1] = std::sqrt(std::max(0.0, lam1));

    Vec3 u0{0.0, 0.0, 0.0}, u1{0.0, 0.0, 0.0};
    if (sigma[0] > 1e-12) {
        for (int r = 0; r < 3; ++r) {
            u0[r] = (F[r][0] * V[0][0] + F[r][1] * V[1][0]) / sigma[0];
        }
        double n = u0.norm();
        if (n > 1e-12) u0 = u0 / n;
    } else {
        u0 = Vec3{1.0, 0.0, 0.0};
    }

    if (sigma[1] > 1e-12) {
        for (int r = 0; r < 3; ++r) {
            u1[r] = (F[r][0] * V[0][1] + F[r][1] * V[1][1]) / sigma[1];
        }
        u1 -= dot(u0, u1) * u0;
        double n = u1.norm();
        if (n > 1e-12) {
            u1 = u1 / n;
        } else {
            Vec3 axis = (std::abs(u0.x) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
            u1 = cross(u0, axis);
            u1 = u1 / u1.norm();
        }
    } else {
        Vec3 axis = (std::abs(u0.x) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        u1 = cross(u0, axis);
        u1 = u1 / u1.norm();
    }

    Vec3 u2 = cross(u0, u1);
    for (int r = 0; r < 3; ++r) {
        U[r][0] = u0[r];
        U[r][1] = u1[r];
        U[r][2] = u2[r];
    }
}

// Signed dihedral angle between triangles (v0, v1, v2) and (v2, v1, v3),
// matching phyverse/geometry/dihedral_angle.h.
inline double computeDihedralAngle(const Vec3& v0, const Vec3& v1,
                                   const Vec3& v2, const Vec3& v3) {
    Vec3 n1 = cross(v1 - v0, v2 - v0);
    Vec3 n2 = cross(v2 - v3, v1 - v3);
    double denom = std::sqrt(n1.normSq() * n2.normSq());
    if (denom < 1e-24) return 0.0;
    double cosTheta = std::clamp(dot(n1, n2) / denom, -1.0, 1.0);
    double angle = std::acos(cosTheta);
    if (dot(cross(n2, n1), v1 - v2) < 0.0) {
        angle = -angle;
    }
    return angle;
}

} // namespace cloth
