#include "AdaptiveMLSSPHSolver.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr float kPi = 3.14159265359f;

float wallKernelFraction1D(float d, float h) {
    if (d >= h) return 0.0f;
    if (d <= 0.0f) return 0.5f;
    float s = d / h;
    if (s <= 0.5f) {
        float s2 = s * s;
        float s3 = s2 * s;
        float s5 = s3 * s2;
        float s6 = s5 * s;
        return 0.5f - 1.4f * s + (8.0f / 3.0f) * s3 - 4.8f * s5 + 3.2f * s6;
    }
    float t = 1.0f - s;
    float t5 = t * t * t * t * t;
    return 1.6f * t5 - (16.0f / 15.0f) * (t5 * t);
}

float computeAnalyticalWallDensity(float px, float py, float pz,
                                   float bx, float by, float bz,
                                   float h, float restDensity) {
    float fx = std::min(1.0f, wallKernelFraction1D(px + bx, h) + wallKernelFraction1D(bx - px, h));
    float fy = std::min(1.0f, wallKernelFraction1D(py + by, h) + wallKernelFraction1D(by - py, h));
    float fz = std::min(1.0f, wallKernelFraction1D(pz + bz, h) + wallKernelFraction1D(bz - pz, h));
    float wallFrac = 1.0f - (1.0f - fx) * (1.0f - fy) * (1.0f - fz);
    return restDensity * wallFrac;
}

// Invert a 4x4 matrix in double precision using Gauss-Jordan with partial pivoting.
// Returns false if the matrix is near-singular (minPivot < pivotTol).
bool invert4x4(const double in[4][4], double out[4][4], double pivotTol = 1e-4) {
    double a[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            a[r][c] = in[r][c];
            out[r][c] = (r == c) ? 1.0 : 0.0;
        }
    }

    for (int col = 0; col < 4; ++col) {
        int pivotRow = col;
        double maxVal = std::abs(a[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            double v = std::abs(a[r][col]);
            if (v > maxVal) {
                maxVal = v;
                pivotRow = r;
            }
        }
        if (maxVal < pivotTol) {
            return false;
        }

        if (pivotRow != col) {
            for (int c = 0; c < 4; ++c) {
                std::swap(a[col][c], a[pivotRow][c]);
                std::swap(out[col][c], out[pivotRow][c]);
            }
        }

        double invPivot = 1.0 / a[col][col];
        for (int c = 0; c < 4; ++c) {
            a[col][c] *= invPivot;
            out[col][c] *= invPivot;
        }

        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            double factor = a[r][col];
            if (factor == 0.0) continue;
            for (int c = 0; c < 4; ++c) {
                a[r][c] -= factor * a[col][c];
                out[r][c] -= factor * out[col][c];
            }
        }
    }

    return true;
}
} // namespace

AdaptiveMLSSPHSolver::AdaptiveMLSSPHSolver() {
    int nx = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int ny = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int nz = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));

    numParticles = nx * ny * nz;
    restVolume = spacing * spacing * spacing;
    mass = restDensity * restVolume;

    positions.assign(numParticles * 3, 0.0f);
    velocities.assign(numParticles * 3, 0.0f);
    densities.assign(numParticles, restDensity);
    jPrev.assign(numParticles, 1.0f);
    hAdaptive.assign(numParticles, hbar);

    adjOffsets.assign(numParticles + 1, 0);
    selfD.assign(numParticles * 3, 0.0f);

    xPrev.assign(numParticles * 3, 0.0f);
    xHat.assign(numParticles * 3, 0.0f);
    jCurr.assign(numParticles, 1.0f);
    grad.assign(numParticles * 3, 0.0f);
    stepDir.assign(numParticles * 3, 0.0f);
    diagH.assign(numParticles * 3, 0.0f);
    pcgR.assign(numParticles * 3, 0.0f);
    pcgZ.assign(numParticles * 3, 0.0f);
    pcgP.assign(numParticles * 3, 0.0f);
    pcgAp.assign(numParticles * 3, 0.0f);
    xTrial.assign(numParticles * 3, 0.0f);

    resetDamBreak();
}

void AdaptiveMLSSPHSolver::resetDamBreak() {
    int nx = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int ny = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int nz = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int idx = 0;

    for (int y = 0; y < ny && idx < numParticles; ++y) {
        for (int x = 0; x < nx && idx < numParticles; ++x) {
            for (int z = 0; z < nz && idx < numParticles; ++z) {
                positions[idx * 3 + 0] = -boundsHalfX + (x + 0.5f) * spacing;
                positions[idx * 3 + 1] = 0.0f + (y + 0.5f) * spacing;
                positions[idx * 3 + 2] = -boundsHalfZ + (z + 0.5f) * spacing;

                velocities[idx * 3 + 0] = 0.0f;
                velocities[idx * 3 + 1] = 0.0f;
                velocities[idx * 3 + 2] = 0.0f;
                ++idx;
            }
        }
    }

    std::fill(jPrev.begin(), jPrev.end(), 1.0f);
    std::fill(jCurr.begin(), jCurr.end(), 1.0f);
}

void AdaptiveMLSSPHSolver::buildNeighborGraphAndPrecompute(float dt) {
    const float searchRadius = useAdaptiveRadius ? std::max(hMax, hbar) : hbar;
    const float searchR2 = searchRadius * searchRadius;
    const float hMax2 = hMax * hMax;

    // Fixed-radius SPH constants for the density pass (Thesis Section: Density Calculations)
    const float hRho = hbar;
    const float hRho2 = hRho * hRho;
    const float sigma3Rho = 8.0f / (kPi * hRho * hRho * hRho);

    // Bounded 3D spatial grid covering the tank with cell size = searchRadius
    const float invCell = 1.0f / searchRadius;
    const int gx = std::max(1, static_cast<int>(std::ceil(2.0f * boundsHalfX * invCell)));
    const int gy = std::max(1, static_cast<int>(std::ceil(2.0f * boundsHalfY * invCell)));
    const int gz = std::max(1, static_cast<int>(std::ceil(2.0f * boundsHalfZ * invCell)));
    const int totalCells = gx * gy * gz;

    cellCount.assign(totalCells, 0);
    particleCell.resize(numParticles);
    cellStart.assign(totalCells + 1, 0);
    cellCursor.resize(totalCells + 1);
    sortedParticles.resize(numParticles);

    auto coordToCell = [&](float px, float py, float pz, int& cx, int& cy, int& cz) {
        cx = std::clamp(static_cast<int>(std::floor((px + boundsHalfX) * invCell)), 0, gx - 1);
        cy = std::clamp(static_cast<int>(std::floor((py + boundsHalfY) * invCell)), 0, gy - 1);
        cz = std::clamp(static_cast<int>(std::floor((pz + boundsHalfZ) * invCell)), 0, gz - 1);
    };

    for (int i = 0; i < numParticles; ++i) {
        int cx, cy, cz;
        coordToCell(xPrev[i * 3 + 0], xPrev[i * 3 + 1], xPrev[i * 3 + 2], cx, cy, cz);
        int cid = (cz * gy + cy) * gx + cx;
        particleCell[i] = cid;
        cellCount[cid]++;
    }

    for (int c = 0; c < totalCells; ++c) {
        cellStart[c + 1] = cellStart[c] + cellCount[c];
        cellCursor[c] = cellStart[c];
    }

    for (int i = 0; i < numParticles; ++i) {
        int cid = particleCell[i];
        sortedParticles[cellCursor[cid]++] = i;
    }

    // Pass 1a: Fixed-radius SPH density rho_i^n AND (if adaptive) K-th nearest neighbor radius h_i
    const int kTarget = std::max(1, kNeighbors);
    if (!useAdaptiveRadius) {
        adjOffsets[0] = 0;
        adjIds.clear();
        adjIds.reserve(numParticles * 40);
    }

    for (int i = 0; i < numParticles; ++i) {
        float xi = xPrev[i * 3 + 0];
        float yi = xPrev[i * 3 + 1];
        float zi = xPrev[i * 3 + 2];

        float rho = mass * sigma3Rho;
        if (useAdaptiveRadius) {
            candScratch.clear();
        }

        int cx, cy, cz;
        coordToCell(xi, yi, zi, cx, cy, cz);

        for (int dz = -1; dz <= 1; ++dz) {
            int nz = cz + dz;
            if (nz < 0 || nz >= gz) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = cy + dy;
                if (ny < 0 || ny >= gy) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = cx + dx;
                    if (nx < 0 || nx >= gx) continue;

                    int cid = (nz * gy + ny) * gx + nx;
                    int begin = cellStart[cid];
                    int end = cellStart[cid + 1];
                    for (int k = begin; k < end; ++k) {
                        int j = sortedParticles[k];
                        if (j == i) continue;

                        float rx = xi - xPrev[j * 3 + 0];
                        float ry = yi - xPrev[j * 3 + 1];
                        float rz = zi - xPrev[j * 3 + 2];
                        float r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 > searchR2 || r2 <= 1e-12f) continue;

                        if (r2 < hRho2) {
                            float q = std::sqrt(r2) / hRho;
                            float w = 0.0f;
                            if (q <= 0.5f) {
                                w = sigma3Rho * (6.0f * (q * q * q - q * q) + 1.0f);
                            } else {
                                float oneMinusQ = 1.0f - q;
                                w = sigma3Rho * 2.0f * oneMinusQ * oneMinusQ * oneMinusQ;
                            }
                            rho += mass * w;
                            if (!useAdaptiveRadius) {
                                adjIds.push_back(j);
                            }
                        }

                        if (useAdaptiveRadius && r2 < hMax2) {
                            candScratch.push_back({ r2, j });
                        }
                    }
                }
            }
        }

        if (useAdaptiveRadius) {
            // Set h_i to the distance of the K-th nearest neighbor, clamped to [hMin, hMax]
            if (static_cast<int>(candScratch.size()) >= kTarget) {
                auto nthIt = candScratch.begin() + (kTarget - 1);
                std::nth_element(candScratch.begin(), nthIt, candScratch.end(),
                                 [](const NeighborCand& a, const NeighborCand& b) {
                                     return a.r2 < b.r2;
                                 });
                float dK = std::sqrt(nthIt->r2);
                hAdaptive[i] = std::clamp(dK, hMin, hMax);
            } else {
                hAdaptive[i] = hMax;
            }
        } else {
            hAdaptive[i] = hbar;
            adjOffsets[i + 1] = static_cast<int>(adjIds.size());
        }

        // Add analytical wall density contribution to rho_i^n
        rho += computeAnalyticalWallDensity(xi, yi, zi, boundsHalfX, boundsHalfY, boundsHalfZ, hRho, restDensity);
        densities[i] = std::max(rho, restDensity);
    }

    // Pass 1b: Build symmetric adaptive adjacency using h_ij = max(h_i, h_j)
    if (useAdaptiveRadius) {
        adjOffsets[0] = 0;
        adjIds.clear();
        adjIds.reserve(numParticles * std::max(16, kTarget * 2));

        for (int i = 0; i < numParticles; ++i) {
            float xi = xPrev[i * 3 + 0];
            float yi = xPrev[i * 3 + 1];
            float zi = xPrev[i * 3 + 2];
            float hi = hAdaptive[i];

            int cx, cy, cz;
            coordToCell(xi, yi, zi, cx, cy, cz);

            for (int dz = -1; dz <= 1; ++dz) {
                int nz = cz + dz;
                if (nz < 0 || nz >= gz) continue;
                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = cy + dy;
                    if (ny < 0 || ny >= gy) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = cx + dx;
                        if (nx < 0 || nx >= gx) continue;

                        int cid = (nz * gy + ny) * gx + nx;
                        int begin = cellStart[cid];
                        int end = cellStart[cid + 1];
                        for (int k = begin; k < end; ++k) {
                            int j = sortedParticles[k];
                            if (j == i) continue;

                            float rx = xi - xPrev[j * 3 + 0];
                            float ry = yi - xPrev[j * 3 + 1];
                            float rz = zi - xPrev[j * 3 + 2];
                            float r2 = rx * rx + ry * ry + rz * rz;
                            float hij = std::max(hi, hAdaptive[j]);

                            if (r2 < hij * hij && r2 > 1e-12f) {
                                adjIds.push_back(j);
                            }
                        }
                    }
                }
            }

            adjOffsets[i + 1] = static_cast<int>(adjIds.size());
        }
    }

    // Pass 2: Precompute MLS shape function gradients grad_x phi_j(x_i) / dt -> adjD, selfD
    const int numPairs = static_cast<int>(adjIds.size());
    adjD.resize(numPairs * 3);
    const float invDt = 1.0f / dt;

    for (int i = 0; i < numParticles; ++i) {
        float xi = xPrev[i * 3 + 0];
        float yi = xPrev[i * 3 + 1];
        float zi = xPrev[i * 3 + 2];
        float hi = hAdaptive[i];
        double invHi = 1.0 / static_cast<double>(hi);

        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        int deg = end - begin;

        localP.resize(deg * 4);
        localW.resize(deg);
        localDW.resize(deg * 3);

        // Normalized shifted MLS moment matrix A_hat(0) and its derivatives dA_hat / dxi_a
        // Include self-particle j = i: p_hat(0) = [1, 0, 0, 0]^T, w_hat(0) = 1.0, dw_hat = 0
        double A[4][4] = {};
        A[0][0] = 1.0;
        double dA[3][4][4] = {};

        for (int localIdx = 0; localIdx < deg; ++localIdx) {
            int idx = begin + localIdx;
            int j = adjIds[idx];

            float rx = xi - xPrev[j * 3 + 0];
            float ry = yi - xPrev[j * 3 + 1];
            float rz = zi - xPrev[j * 3 + 2];
            float r2 = rx * rx + ry * ry + rz * rz;
            float r = std::sqrt(r2);

            float hij = std::max(hi, hAdaptive[j]);
            float q = r / hij;

            // Dimensionless cubic spline w_hat(q) and dw_hat/dq
            double wHat = 0.0;
            double dwDq = 0.0;
            if (q <= 0.5f) {
                wHat = 6.0 * (q * q * q - q * q) + 1.0;
                dwDq = 6.0 * (3.0 * q * q - 2.0 * q);
            } else {
                double oneMinusQ = 1.0 - static_cast<double>(q);
                wHat = 2.0 * oneMinusQ * oneMinusQ * oneMinusQ;
                dwDq = -6.0 * oneMinusQ * oneMinusQ;
            }

            // Shifted normalized basis p_hat_j = [1, (x_j - x_i) / h_i]
            double p0 = 1.0;
            double p1 = -static_cast<double>(rx) * invHi;
            double p2 = -static_cast<double>(ry) * invHi;
            double p3 = -static_cast<double>(rz) * invHi;
            double p[4] = { p0, p1, p2, p3 };

            double dwScale = (static_cast<double>(hi) / (static_cast<double>(hij) * static_cast<double>(r))) * dwDq;
            double dwx = dwScale * static_cast<double>(rx);
            double dwy = dwScale * static_cast<double>(ry);
            double dwz = dwScale * static_cast<double>(rz);

            localP[localIdx * 4 + 0] = p0;
            localP[localIdx * 4 + 1] = p1;
            localP[localIdx * 4 + 2] = p2;
            localP[localIdx * 4 + 3] = p3;
            localW[localIdx] = wHat;
            localDW[localIdx * 3 + 0] = dwx;
            localDW[localIdx * 3 + 1] = dwy;
            localDW[localIdx * 3 + 2] = dwz;

            for (int m = 0; m < 4; ++m) {
                for (int n = 0; n < 4; ++n) {
                    double pmn = p[m] * p[n];
                    A[m][n] += pmn * wHat;
                    dA[0][m][n] += pmn * dwx;
                    dA[1][m][n] += pmn * dwy;
                    dA[2][m][n] += pmn * dwz;
                }
            }
        }

        double invA[4][4];
        bool mlsValid = (deg >= 4) && invert4x4(A, invA, 1e-4);

        float diiX = 0.0f, diiY = 0.0f, diiZ = 0.0f;

        if (mlsValid) {
            // c0 = A^{-1} e_0 (first column of invA)
            double c0[4] = { invA[0][0], invA[1][0], invA[2][0], invA[3][0] };

            // b_a = A^{-1} (e_{a+1} - dA_a * c0) for a = 0, 1, 2
            double b[3][4];
            for (int a = 0; a < 3; ++a) {
                double rhs[4];
                for (int m = 0; m < 4; ++m) {
                    double dAc = 0.0;
                    for (int n = 0; n < 4; ++n) {
                        dAc += dA[a][m][n] * c0[n];
                    }
                    rhs[m] = ((m == a + 1) ? 1.0 : 0.0) - dAc;
                }
                for (int m = 0; m < 4; ++m) {
                    double sum = 0.0;
                    for (int n = 0; n < 4; ++n) {
                        sum += invA[m][n] * rhs[n];
                    }
                    b[a][m] = sum;
                }
            }

            for (int localIdx = 0; localIdx < deg; ++localIdx) {
                int idx = begin + localIdx;
                const double* p = &localP[localIdx * 4];
                double wHat = localW[localIdx];

                double c0DotP = c0[0] * p[0] + c0[1] * p[1] + c0[2] * p[2] + c0[3] * p[3];

                float gPhi[3];
                for (int a = 0; a < 3; ++a) {
                    double baDotP = b[a][0] * p[0] + b[a][1] * p[1] + b[a][2] * p[2] + b[a][3] * p[3];
                    double dPhiDx = invHi * (baDotP * wHat + c0DotP * localDW[localIdx * 3 + a]);
                    gPhi[a] = static_cast<float>(dPhiDx) * invDt;
                }

                adjD[idx * 3 + 0] = gPhi[0];
                adjD[idx * 3 + 1] = gPhi[1];
                adjD[idx * 3 + 2] = gPhi[2];

                diiX -= gPhi[0];
                diiY -= gPhi[1];
                diiZ -= gPhi[2];
            }
        } else {
            // Degenerate / isolated neighborhood fallback: standard SPH divergence gradient with h_ij
            for (int localIdx = 0; localIdx < deg; ++localIdx) {
                int idx = begin + localIdx;
                int j = adjIds[idx];

                float rx = xi - xPrev[j * 3 + 0];
                float ry = yi - xPrev[j * 3 + 1];
                float rz = zi - xPrev[j * 3 + 2];
                float r = std::sqrt(rx * rx + ry * ry + rz * rz);

                float hij = std::max(hi, hAdaptive[j]);
                float hij4 = hij * hij * hij * hij;
                float q = r / hij;

                float dwDq = 0.0f;
                if (q <= 0.5f) {
                    dwDq = 6.0f * (3.0f * q * q - 2.0f * q);
                } else {
                    float oneMinusQ = 1.0f - q;
                    dwDq = -6.0f * oneMinusQ * oneMinusQ;
                }

                float gScale = (8.0f / (kPi * hij4)) * dwDq / r;
                float dScale = (mass / (dt * densities[j])) * gScale;

                float dxVal = dScale * rx;
                float dyVal = dScale * ry;
                float dzVal = dScale * rz;

                adjD[idx * 3 + 0] = dxVal;
                adjD[idx * 3 + 1] = dyVal;
                adjD[idx * 3 + 2] = dzVal;

                diiX -= dxVal;
                diiY -= dyVal;
                diiZ -= dzVal;
            }
        }

        selfD[i * 3 + 0] = diiX;
        selfD[i * 3 + 1] = diiY;
        selfD[i * 3 + 2] = diiZ;
    }
}

void AdaptiveMLSSPHSolver::computeStrainRateTensor(int i, const std::vector<float>& vec, const std::vector<float>* ref, float outD[6]) const {
    auto getVal = [&](int p, int a) -> float {
        int k = p * 3 + a;
        return ref ? (vec[k] - (*ref)[k]) : vec[k];
    };

    float l00 = 0.0f, l01 = 0.0f, l02 = 0.0f;
    float l10 = 0.0f, l11 = 0.0f, l12 = 0.0f;
    float l20 = 0.0f, l21 = 0.0f, l22 = 0.0f;

    auto accum = [&](int p, float dx, float dy, float dz) {
        float vx = getVal(p, 0);
        float vy = getVal(p, 1);
        float vz = getVal(p, 2);
        l00 += vx * dx; l01 += vx * dy; l02 += vx * dz;
        l10 += vy * dx; l11 += vy * dy; l12 += vy * dz;
        l20 += vz * dx; l21 += vz * dy; l22 += vz * dz;
    };

    accum(i, selfD[i * 3 + 0], selfD[i * 3 + 1], selfD[i * 3 + 2]);

    int begin = adjOffsets[i];
    int end = adjOffsets[i + 1];
    for (int idx = begin; idx < end; ++idx) {
        accum(adjIds[idx], adjD[idx * 3 + 0], adjD[idx * 3 + 1], adjD[idx * 3 + 2]);
    }

    outD[0] = l00;
    outD[1] = l11;
    outD[2] = l22;
    outD[3] = 0.5f * (l01 + l10);
    outD[4] = 0.5f * (l02 + l20);
    outD[5] = 0.5f * (l12 + l21);
}

void AdaptiveMLSSPHSolver::scatterStrainRateGradient(int i, float scale, const float d[6], std::vector<float>& out) const {
    auto scatterNode = [&](int p, float dx, float dy, float dz) {
        out[p * 3 + 0] += scale * (d[0] * dx + d[3] * dy + d[4] * dz);
        out[p * 3 + 1] += scale * (d[3] * dx + d[1] * dy + d[5] * dz);
        out[p * 3 + 2] += scale * (d[4] * dx + d[5] * dy + d[2] * dz);
    };

    scatterNode(i, selfD[i * 3 + 0], selfD[i * 3 + 1], selfD[i * 3 + 2]);

    int begin = adjOffsets[i];
    int end = adjOffsets[i + 1];
    for (int idx = begin; idx < end; ++idx) {
        scatterNode(adjIds[idx], adjD[idx * 3 + 0], adjD[idx * 3 + 1], adjD[idx * 3 + 2]);
    }
}

float AdaptiveMLSSPHSolver::evaluateEnergyAndGrad(float dt, bool computeGrad, const std::vector<float>& x, std::vector<float>& outGrad) {
    float energy = 0.0f;
    const float dt2 = dt * dt;
    const float dt3 = dt2 * dt;
    const float bounds[3] = { boundsHalfX, boundsHalfY, boundsHalfZ };

    if (computeGrad) {
        std::fill(outGrad.begin(), outGrad.end(), 0.0f);
    }

    // 1. Inertia energy & gradient + Log-barrier wall energy & gradient
    for (int i = 0; i < numParticles; ++i) {
        for (int a = 0; a < 3; ++a) {
            int k = i * 3 + a;
            float diffHat = x[k] - xHat[k];
            energy += 0.5f * mass * diffHat * diffHat;
            if (computeGrad) {
                outGrad[k] += mass * diffHat;
            }

            float dLow = x[k] + bounds[a];
            if (dLow <= 0.0f) {
                return std::numeric_limits<float>::infinity();
            }
            if (dLow < wallDHat) {
                float u = dLow - wallDHat;
                float logRatio = std::log(dLow / wallDHat);
                energy += -wallKappa * u * u * logRatio;
                if (computeGrad) {
                    outGrad[k] += -wallKappa * (2.0f * u * logRatio + (u * u) / dLow);
                }
            }

            float dHigh = bounds[a] - x[k];
            if (dHigh <= 0.0f) {
                return std::numeric_limits<float>::infinity();
            }
            if (dHigh < wallDHat) {
                float u = dHigh - wallDHat;
                float logRatio = std::log(dHigh / wallDHat);
                energy += -wallKappa * u * u * logRatio;
                if (computeGrad) {
                    outGrad[k] -= -wallKappa * (2.0f * u * logRatio + (u * u) / dHigh);
                }
            }
        }
    }

    // 2. Incompressibility potential dt^2 * P_I(x) using MLS displacement divergence
    for (int i = 0; i < numParticles; ++i) {
        float dxSelf = x[i * 3 + 0] - xPrev[i * 3 + 0];
        float dySelf = x[i * 3 + 1] - xPrev[i * 3 + 1];
        float dzSelf = x[i * 3 + 2] - xPrev[i * 3 + 2];

        float divV = selfD[i * 3 + 0] * dxSelf
                   + selfD[i * 3 + 1] * dySelf
                   + selfD[i * 3 + 2] * dzSelf;

        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        for (int idx = begin; idx < end; ++idx) {
            int j = adjIds[idx];
            float dxN = x[j * 3 + 0] - xPrev[j * 3 + 0];
            float dyN = x[j * 3 + 1] - xPrev[j * 3 + 1];
            float dzN = x[j * 3 + 2] - xPrev[j * 3 + 2];
            divV += adjD[idx * 3 + 0] * dxN
                  + adjD[idx * 3 + 1] * dyN
                  + adjD[idx * 3 + 2] * dzN;
        }

        float Ji = jPrev[i] * (1.0f + dt * divV);
        jCurr[i] = Ji;

        float err = Ji - 1.0f;
        energy += 0.5f * kI * restVolume * dt2 * err * err;

        if (computeGrad) {
            float s = kI * restVolume * dt3 * err * jPrev[i];
            outGrad[i * 3 + 0] += s * selfD[i * 3 + 0];
            outGrad[i * 3 + 1] += s * selfD[i * 3 + 1];
            outGrad[i * 3 + 2] += s * selfD[i * 3 + 2];

            for (int idx = begin; idx < end; ++idx) {
                int j = adjIds[idx];
                outGrad[j * 3 + 0] += s * adjD[idx * 3 + 0];
                outGrad[j * 3 + 1] += s * adjD[idx * 3 + 1];
                outGrad[j * 3 + 2] += s * adjD[idx * 3 + 2];
            }
        }
    }

    // 3. Implicit MLS continuum viscosity potential dt^2 * P_V(x) = m * nu * dt^3 * sum_i ||D_i(v)||_F^2
    if (viscosity > 0.0f) {
        const float vCoeff = mass * viscosity * dt3;
        const float vGradScale = 2.0f * vCoeff;

        for (int i = 0; i < numParticles; ++i) {
            float d[6];
            computeStrainRateTensor(i, x, &xPrev, d);
            float normF2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                         + 2.0f * (d[3] * d[3] + d[4] * d[4] + d[5] * d[5]);
            energy += vCoeff * normF2;
            if (computeGrad) {
                scatterStrainRateGradient(i, vGradScale, d, outGrad);
            }
        }
    }

    // 4. Short-range MLS-weighted quadratic pairwise repulsion dt^2 * P_rep(x)
    if (kRep > 0.0f) {
        const float repBase = kRep * spacing * dt2;
        const float repD2 = repDHat * repDHat;
        const float hbar3 = hbar * hbar * hbar;

        for (int i = 0; i < numParticles; ++i) {
            float hi = hAdaptive[i];
            float ji = jPrev[i];
            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];

            for (int idx = begin; idx < end; ++idx) {
                int j = adjIds[idx];
                if (j <= i) continue;

                float rx = x[i * 3 + 0] - x[j * 3 + 0];
                float ry = x[i * 3 + 1] - x[j * 3 + 1];
                float rz = x[i * 3 + 2] - x[j * 3 + 2];
                float r2 = rx * rx + ry * ry + rz * rz;
                if (r2 >= repD2 || r2 <= 1e-12f) continue;

                float hij = std::max(hi, hAdaptive[j]);
                float mlsWeight = 0.5f * (ji + jPrev[j]) * (hbar3 / (hij * hij * hij));
                float repScale = repBase * mlsWeight;

                float r = std::sqrt(r2);
                float diff = repDHat - r;
                energy += 0.5f * repScale * diff * diff;

                if (computeGrad) {
                    float gCoeff = -repScale * diff / r;
                    float gx = gCoeff * rx;
                    float gy = gCoeff * ry;
                    float gz = gCoeff * rz;

                    outGrad[i * 3 + 0] += gx;
                    outGrad[i * 3 + 1] += gy;
                    outGrad[i * 3 + 2] += gz;
                    outGrad[j * 3 + 0] -= gx;
                    outGrad[j * 3 + 1] -= gy;
                    outGrad[j * 3 + 2] -= gz;
                }
            }
        }
    }

    return energy;
}

void AdaptiveMLSSPHSolver::multiplyHessian(float dt, const std::vector<float>& q, std::vector<float>& outHq) const {
    const float dt2 = dt * dt;
    const float dt4 = dt2 * dt2;
    const float bounds[3] = { boundsHalfX, boundsHalfY, boundsHalfZ };

    // 1. Inertia M*q + Wall log-barrier diagonal H_wall*q
    for (int i = 0; i < numParticles; ++i) {
        for (int a = 0; a < 3; ++a) {
            int k = i * 3 + a;
            float hDiag = mass;

            float dLow = positions[k] + bounds[a];
            if (dLow > 0.0f && dLow < wallDHat) {
                float u = wallDHat - dLow;
                hDiag += wallKappa * (-2.0f * std::log(dLow / wallDHat) + (u * (wallDHat + 3.0f * dLow)) / (dLow * dLow));
            }

            float dHigh = bounds[a] - positions[k];
            if (dHigh > 0.0f && dHigh < wallDHat) {
                float u = wallDHat - dHigh;
                hDiag += wallKappa * (-2.0f * std::log(dHigh / wallDHat) + (u * (wallDHat + 3.0f * dHigh)) / (dHigh * dHigh));
            }

            outHq[k] = hDiag * q[k];
        }
    }

    // 2. Symmetric PSD Incompressibility Hessian dt^2 * H_I * q
    for (int i = 0; i < numParticles; ++i) {
        float c = selfD[i * 3 + 0] * q[i * 3 + 0]
                + selfD[i * 3 + 1] * q[i * 3 + 1]
                + selfD[i * 3 + 2] * q[i * 3 + 2];

        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        for (int idx = begin; idx < end; ++idx) {
            int j = adjIds[idx];
            c += adjD[idx * 3 + 0] * q[j * 3 + 0]
               + adjD[idx * 3 + 1] * q[j * 3 + 1]
               + adjD[idx * 3 + 2] * q[j * 3 + 2];
        }

        float w = kI * restVolume * jPrev[i] * jPrev[i] * dt4 * c;
        outHq[i * 3 + 0] += w * selfD[i * 3 + 0];
        outHq[i * 3 + 1] += w * selfD[i * 3 + 1];
        outHq[i * 3 + 2] += w * selfD[i * 3 + 2];

        for (int idx = begin; idx < end; ++idx) {
            int j = adjIds[idx];
            outHq[j * 3 + 0] += w * adjD[idx * 3 + 0];
            outHq[j * 3 + 1] += w * adjD[idx * 3 + 1];
            outHq[j * 3 + 2] += w * adjD[idx * 3 + 2];
        }
    }

    // 3. Implicit MLS continuum viscosity Hessian dt^2 * H_V * q
    if (viscosity > 0.0f) {
        const float vGradScale = 2.0f * mass * viscosity * dt2 * dt;
        for (int i = 0; i < numParticles; ++i) {
            float dq[6];
            computeStrainRateTensor(i, q, nullptr, dq);
            scatterStrainRateGradient(i, vGradScale, dq, outHq);
        }
    }

    // 4. Gauss-Newton SPD Hessian for MLS-weighted pairwise repulsion dt^2 * H_rep * q
    if (kRep > 0.0f) {
        const float repBase = kRep * spacing * dt2;
        const float repD2 = repDHat * repDHat;
        const float hbar3 = hbar * hbar * hbar;

        for (int i = 0; i < numParticles; ++i) {
            float hi = hAdaptive[i];
            float ji = jPrev[i];
            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];

            for (int idx = begin; idx < end; ++idx) {
                int j = adjIds[idx];
                if (j <= i) continue;

                float rx = positions[i * 3 + 0] - positions[j * 3 + 0];
                float ry = positions[i * 3 + 1] - positions[j * 3 + 1];
                float rz = positions[i * 3 + 2] - positions[j * 3 + 2];
                float r2 = rx * rx + ry * ry + rz * rz;
                if (r2 >= repD2 || r2 <= 1e-12f) continue;

                float hij = std::max(hi, hAdaptive[j]);
                float mlsWeight = 0.5f * (ji + jPrev[j]) * (hbar3 / (hij * hij * hij));
                float repScale = repBase * mlsWeight;

                float qdot = rx * (q[i * 3 + 0] - q[j * 3 + 0])
                           + ry * (q[i * 3 + 1] - q[j * 3 + 1])
                           + rz * (q[i * 3 + 2] - q[j * 3 + 2]);
                float hCoeff = (repScale / r2) * qdot;

                float hx = hCoeff * rx;
                float hy = hCoeff * ry;
                float hz = hCoeff * rz;

                outHq[i * 3 + 0] += hx;
                outHq[i * 3 + 1] += hy;
                outHq[i * 3 + 2] += hz;
                outHq[j * 3 + 0] -= hx;
                outHq[j * 3 + 1] -= hy;
                outHq[j * 3 + 2] -= hz;
            }
        }
    }
}

int AdaptiveMLSSPHSolver::solvePCG(float dt) {
    const int nDof = numParticles * 3;
    const float dt2 = dt * dt;
    const float dt4 = dt2 * dt2;
    const float bounds[3] = { boundsHalfX, boundsHalfY, boundsHalfZ };

    // Assemble Jacobi preconditioner (exact diagonal of H)
    for (int i = 0; i < numParticles; ++i) {
        for (int a = 0; a < 3; ++a) {
            int k = i * 3 + a;
            float d = mass;

            float dLow = positions[k] + bounds[a];
            if (dLow > 0.0f && dLow < wallDHat) {
                float u = wallDHat - dLow;
                d += wallKappa * (-2.0f * std::log(dLow / wallDHat) + (u * (wallDHat + 3.0f * dLow)) / (dLow * dLow));
            }
            float dHigh = bounds[a] - positions[k];
            if (dHigh > 0.0f && dHigh < wallDHat) {
                float u = wallDHat - dHigh;
                d += wallKappa * (-2.0f * std::log(dHigh / wallDHat) + (u * (wallDHat + 3.0f * dHigh)) / (dHigh * dHigh));
            }
            diagH[k] = d;
        }
    }

    for (int i = 0; i < numParticles; ++i) {
        {
            float a = kI * restVolume * jPrev[i] * jPrev[i] * dt4;
            diagH[i * 3 + 0] += a * selfD[i * 3 + 0] * selfD[i * 3 + 0];
            diagH[i * 3 + 1] += a * selfD[i * 3 + 1] * selfD[i * 3 + 1];
            diagH[i * 3 + 2] += a * selfD[i * 3 + 2] * selfD[i * 3 + 2];

            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];
            for (int idx = begin; idx < end; ++idx) {
                int j = adjIds[idx];
                diagH[j * 3 + 0] += a * adjD[idx * 3 + 0] * adjD[idx * 3 + 0];
                diagH[j * 3 + 1] += a * adjD[idx * 3 + 1] * adjD[idx * 3 + 1];
                diagH[j * 3 + 2] += a * adjD[idx * 3 + 2] * adjD[idx * 3 + 2];
            }
        }

        if (viscosity > 0.0f) {
            const float vCoeff = mass * viscosity * dt2 * dt;
            auto addViscDiag = [&](int p, float dx, float dy, float dz) {
                float norm2 = dx * dx + dy * dy + dz * dz;
                diagH[p * 3 + 0] += vCoeff * (norm2 + dx * dx);
                diagH[p * 3 + 1] += vCoeff * (norm2 + dy * dy);
                diagH[p * 3 + 2] += vCoeff * (norm2 + dz * dz);
            };

            addViscDiag(i, selfD[i * 3 + 0], selfD[i * 3 + 1], selfD[i * 3 + 2]);
            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];
            for (int idx = begin; idx < end; ++idx) {
                addViscDiag(adjIds[idx], adjD[idx * 3 + 0], adjD[idx * 3 + 1], adjD[idx * 3 + 2]);
            }
        }

        if (kRep > 0.0f) {
            const float repBase = kRep * spacing * dt2;
            const float repD2 = repDHat * repDHat;
            const float hbar3 = hbar * hbar * hbar;
            float hi = hAdaptive[i];
            float ji = jPrev[i];
            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];

            for (int idx = begin; idx < end; ++idx) {
                int j = adjIds[idx];
                if (j <= i) continue;

                float rx = positions[i * 3 + 0] - positions[j * 3 + 0];
                float ry = positions[i * 3 + 1] - positions[j * 3 + 1];
                float rz = positions[i * 3 + 2] - positions[j * 3 + 2];
                float r2 = rx * rx + ry * ry + rz * rz;
                if (r2 >= repD2 || r2 <= 1e-12f) continue;

                float hij = std::max(hi, hAdaptive[j]);
                float mlsWeight = 0.5f * (ji + jPrev[j]) * (hbar3 / (hij * hij * hij));
                float c = (repBase * mlsWeight) / r2;

                float dxx = c * rx * rx;
                float dyy = c * ry * ry;
                float dzz = c * rz * rz;
                diagH[i * 3 + 0] += dxx;
                diagH[i * 3 + 1] += dyy;
                diagH[i * 3 + 2] += dzz;
                diagH[j * 3 + 0] += dxx;
                diagH[j * 3 + 1] += dyy;
                diagH[j * 3 + 2] += dzz;
            }
        }
    }

    std::fill(stepDir.begin(), stepDir.end(), 0.0f);
    double rDotZ = 0.0;
    double gNorm2 = 0.0;

    for (int k = 0; k < nDof; ++k) {
        float r = -grad[k];
        pcgR[k] = r;
        float z = r / std::max(diagH[k], 1e-8f);
        pcgZ[k] = z;
        pcgP[k] = z;
        rDotZ += static_cast<double>(r) * z;
        gNorm2 += static_cast<double>(r) * r;
    }

    if (gNorm2 < 1e-16) {
        return 0;
    }

    const double tol2 = 1e-5 * gNorm2;
    const int maxIters = 25;
    int iter = 0;

    for (; iter < maxIters; ++iter) {
        multiplyHessian(dt, pcgP, pcgAp);

        double pDotAp = 0.0;
        for (int k = 0; k < nDof; ++k) {
            pDotAp += static_cast<double>(pcgP[k]) * pcgAp[k];
        }
        if (pDotAp <= 1e-20) break;

        double alpha = rDotZ / pDotAp;
        double newRDotZ = 0.0;
        double newRNorm2 = 0.0;

        for (int k = 0; k < nDof; ++k) {
            stepDir[k] += static_cast<float>(alpha * pcgP[k]);
            float rNew = pcgR[k] - static_cast<float>(alpha * pcgAp[k]);
            pcgR[k] = rNew;
            float zNew = rNew / std::max(diagH[k], 1e-8f);
            pcgZ[k] = zNew;
            newRDotZ += static_cast<double>(rNew) * zNew;
            newRNorm2 += static_cast<double>(rNew) * rNew;
        }

        if (newRNorm2 <= tol2) {
            ++iter;
            break;
        }

        double beta = newRDotZ / std::max(rDotZ, 1e-30);
        for (int k = 0; k < nDof; ++k) {
            pcgP[k] = pcgZ[k] + static_cast<float>(beta * pcgP[k]);
        }
        rDotZ = newRDotZ;
    }

    return iter;
}

void AdaptiveMLSSPHSolver::step(float dt, int substeps) {
    float subDt = dt / static_cast<float>(std::max(1, substeps));
    const float bounds[3] = { boundsHalfX, boundsHalfY, boundsHalfZ };
    const float eps = 5e-3f;
    const int maxNewtonIters = 5;

    for (int s = 0; s < std::max(1, substeps); ++s) {
        xPrev = positions;
        for (int i = 0; i < numParticles; ++i) {
            for (int a = 0; a < 3; ++a) {
                int k = i * 3 + a;
                float margin = 1e-4f;
                xPrev[k] = std::clamp(xPrev[k], -bounds[a] + margin, bounds[a] - margin);
                positions[k] = xPrev[k];
            }
            xHat[i * 3 + 0] = xPrev[i * 3 + 0] + subDt * velocities[i * 3 + 0];
            xHat[i * 3 + 1] = xPrev[i * 3 + 1] + subDt * velocities[i * 3 + 1] + subDt * subDt * gravityY;
            xHat[i * 3 + 2] = xPrev[i * 3 + 2] + subDt * velocities[i * 3 + 2];
        }

        // Precompute adaptive K-NN graph, fixed-radius SPH density, MLS shape gradients, and V_ij
        buildNeighborGraphAndPrecompute(subDt);

        // Projected Newton optimization loop
        for (int it = 0; it < maxNewtonIters; ++it) {
            float e0 = evaluateEnergyAndGrad(subDt, true, positions, grad);
            solvePCG(subDt);

            double gDotP = 0.0;
            float alphaMax = 1.0f;
            float maxStepInf = 0.0f;

            for (int i = 0; i < numParticles; ++i) {
                for (int a = 0; a < 3; ++a) {
                    int k = i * 3 + a;
                    float pk = stepDir[k];
                    gDotP += static_cast<double>(grad[k]) * pk;
                    maxStepInf = std::max(maxStepInf, std::abs(pk));

                    if (pk < 0.0f) {
                        float dLow = positions[k] + bounds[a];
                        if (dLow + pk <= 0.1f * dLow) {
                            alphaMax = std::min(alphaMax, 0.9f * dLow / (-pk));
                        }
                    } else if (pk > 0.0f) {
                        float dHigh = bounds[a] - positions[k];
                        if (dHigh - pk <= 0.1f * dHigh) {
                            alphaMax = std::min(alphaMax, 0.9f * dHigh / pk);
                        }
                    }
                }
            }

            if (maxStepInf / subDt <= eps || gDotP >= 0.0) {
                break;
            }

            // Backtracking Armijo line search
            float alpha = alphaMax;
            bool accepted = false;
            for (int ls = 0; ls < 16; ++ls) {
                for (int k = 0; k < numParticles * 3; ++k) {
                    xTrial[k] = positions[k] + alpha * stepDir[k];
                }
                float eTrial = evaluateEnergyAndGrad(subDt, false, xTrial, grad);
                if (eTrial <= e0 + 1e-4 * alpha * gDotP) {
                    positions = xTrial;
                    accepted = true;
                    break;
                }
                alpha *= 0.5f;
            }

            if (!accepted) {
                break;
            }

            if ((alpha * maxStepInf) / subDt <= eps) {
                break;
            }
        }

        // Advect Updated-Lagrangian volume ratio J^{n+1} = max(0.2, J^n * (1 + dt * div(v)))
        evaluateEnergyAndGrad(subDt, false, positions, grad);
        for (int i = 0; i < numParticles; ++i) {
            jPrev[i] = std::max(0.2f, jCurr[i]);
        }

        // Update velocity: v^{n+1} = (x^{n+1} - x^n) / subDt
        float invDt = 1.0f / subDt;
        for (int k = 0; k < numParticles * 3; ++k) {
            velocities[k] = (positions[k] - xPrev[k]) * invDt;
        }
    }
}

void AdaptiveMLSSPHSolver::applyMouseForce(float ox, float oy, float oz,
                                           float dx, float dy, float dz,
                                           float vx, float vy, float vz) {
    float radius = hbar * 2.0f;
    float r2Max = radius * radius;

    for (int i = 0; i < numParticles; ++i) {
        float px = positions[i * 3 + 0] - ox;
        float py = positions[i * 3 + 1] - oy;
        float pz = positions[i * 3 + 2] - oz;

        float t = std::max(0.0f, px * dx + py * dy + pz * dz);
        float cx = px - t * dx;
        float cy = py - t * dy;
        float cz = pz - t * dz;
        float dist2 = cx * cx + cy * cy + cz * cz;

        if (dist2 < r2Max) {
            float falloff = 1.0f - (std::sqrt(dist2) / radius);
            velocities[i * 3 + 0] += vx * falloff * 0.5f;
            velocities[i * 3 + 1] += vy * falloff * 0.5f;
            velocities[i * 3 + 2] += vz * falloff * 0.5f;
        }
    }
}
