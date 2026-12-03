#include "AdaptiveMLSSPHSolver.h"
#include "SimdUtils.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr float kPi = 3.14159265359f;

inline float wallKernelFraction1D(float d, float h) {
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

inline float computeAnalyticalWallDensity(float px, float py, float pz,
                                          float bx, float by, float bz,
                                          float h, float restDensity) {
    float fx = std::min(1.0f, wallKernelFraction1D(px + bx, h) + wallKernelFraction1D(bx - px, h));
    float fy = std::min(1.0f, wallKernelFraction1D(py + by, h) + wallKernelFraction1D(by - py, h));
    float fz = std::min(1.0f, wallKernelFraction1D(pz + bz, h) + wallKernelFraction1D(bz - pz, h));
    float wallFrac = 1.0f - (1.0f - fx) * (1.0f - fy) * (1.0f - fz);
    return restDensity * wallFrac;
}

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

inline float evalWallBarrierAxis(float x, float bound, float wallDHat, float wallKappa,
                                 float& gradOut, bool computeGrad, bool& outOfBounds) {
    float e = 0.0f;
    float dLow = x + bound;
    if (dLow <= 0.0f) {
        outOfBounds = true;
        return 0.0f;
    }
    if (dLow < wallDHat) {
        float u = dLow - wallDHat;
        float logRatio = std::log(dLow / wallDHat);
        e += -wallKappa * u * u * logRatio;
        if (computeGrad) {
            gradOut += -wallKappa * (2.0f * u * logRatio + (u * u) / dLow);
        }
    }

    float dHigh = bound - x;
    if (dHigh <= 0.0f) {
        outOfBounds = true;
        return 0.0f;
    }
    if (dHigh < wallDHat) {
        float u = dHigh - wallDHat;
        float logRatio = std::log(dHigh / wallDHat);
        e += -wallKappa * u * u * logRatio;
        if (computeGrad) {
            gradOut -= -wallKappa * (2.0f * u * logRatio + (u * u) / dHigh);
        }
    }
    return e;
}

inline float evalWallDiagAxis(float x, float bound, float wallDHat, float wallKappa) {
    float d = 0.0f;
    float dLow = x + bound;
    if (dLow > 0.0f && dLow < wallDHat) {
        float u = wallDHat - dLow;
        d += wallKappa * (-2.0f * std::log(dLow / wallDHat) + (u * (wallDHat + 3.0f * dLow)) / (dLow * dLow));
    }
    float dHigh = bound - x;
    if (dHigh > 0.0f && dHigh < wallDHat) {
        float u = wallDHat - dHigh;
        d += wallKappa * (-2.0f * std::log(dHigh / wallDHat) + (u * (wallDHat + 3.0f * dHigh)) / (dHigh * dHigh));
    }
    return d;
}
} // namespace

AdaptiveMLSSPHSolver::AdaptiveMLSSPHSolver() {
    int nx = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int ny = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int nz = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));

    numParticles = nx * ny * nz;
    nPad = sph_simd::pad4(numParticles);
    restVolume = spacing * spacing * spacing;
    mass = restDensity * restVolume;

    positions.assign(numParticles * 3, 0.0f);
    velocities.assign(numParticles * 3, 0.0f);
    densities.assign(numParticles, restDensity);
    jPrev.assign(nPad, 1.0f);
    hAdaptive.assign(nPad, hbar);

    adjOffsets.assign(numParticles + 1, 0);
    candOffsets.assign(numParticles + 1, 0);

    selfDX.assign(nPad, 0.0f); selfDY.assign(nPad, 0.0f); selfDZ.assign(nPad, 0.0f);
    posX.assign(nPad, 0.0f); posY.assign(nPad, 0.0f); posZ.assign(nPad, 0.0f);
    xPrevX.assign(nPad, 0.0f); xPrevY.assign(nPad, 0.0f); xPrevZ.assign(nPad, 0.0f);
    xHatX.assign(nPad, 0.0f); xHatY.assign(nPad, 0.0f); xHatZ.assign(nPad, 0.0f);
    xTrialX.assign(nPad, 0.0f); xTrialY.assign(nPad, 0.0f); xTrialZ.assign(nPad, 0.0f);
    gradX.assign(nPad, 0.0f); gradY.assign(nPad, 0.0f); gradZ.assign(nPad, 0.0f);
    stepDirX.assign(nPad, 0.0f); stepDirY.assign(nPad, 0.0f); stepDirZ.assign(nPad, 0.0f);
    staticDiagHX.assign(nPad, 0.0f); staticDiagHY.assign(nPad, 0.0f); staticDiagHZ.assign(nPad, 0.0f);
    wallMassDiagX.assign(nPad, mass); wallMassDiagY.assign(nPad, mass); wallMassDiagZ.assign(nPad, mass);
    diagHX.assign(nPad, 0.0f); diagHY.assign(nPad, 0.0f); diagHZ.assign(nPad, 0.0f);
    pcgRX.assign(nPad, 0.0f); pcgRY.assign(nPad, 0.0f); pcgRZ.assign(nPad, 0.0f);
    pcgZX.assign(nPad, 0.0f); pcgZY.assign(nPad, 0.0f); pcgZZ.assign(nPad, 0.0f);
    pcgPX.assign(nPad, 0.0f); pcgPY.assign(nPad, 0.0f); pcgPZ.assign(nPad, 0.0f);
    pcgApX.assign(nPad, 0.0f); pcgApY.assign(nPad, 0.0f); pcgApZ.assign(nPad, 0.0f);
    jCurr.assign(nPad, 1.0f);
    q4Buf.assign(nPad, Q4{ 0.0f, 0.0f, 0.0f, 0.0f });
    wsBuf.assign(nPad, WS8{});

    tmpXPrevX.assign(numParticles, 0.0f); tmpXPrevY.assign(numParticles, 0.0f); tmpXPrevZ.assign(numParticles, 0.0f);
    tmpXHatX.assign(numParticles, 0.0f); tmpXHatY.assign(numParticles, 0.0f); tmpXHatZ.assign(numParticles, 0.0f);
    tmpJPrev.assign(numParticles, 1.0f);
    tmpDefGrad.assign(static_cast<size_t>(numParticles) * 9, 0.0f);
    sph_volume::initDeformationBuffers(numParticles, defGrad, invDefGrad, foamAttr);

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
    std::fill(hAdaptive.begin(), hAdaptive.end(), hbar);
    sph_volume::initDeformationBuffers(numParticles, defGrad, invDefGrad, foamAttr);
}

void AdaptiveMLSSPHSolver::buildNeighborGraphAndPrecompute(float dt) {
    const float searchRadius = useAdaptiveRadius ? std::max(hMax, hbar) : hbar;
    const float searchR2 = searchRadius * searchRadius;
    const float hMax2 = hMax * hMax;

    const float hRho = hbar;
    const float hRho2 = hRho * hRho;
    const float invHRho = 1.0f / hRho;
    const float sigma3Rho = 8.0f / (kPi * hRho * hRho * hRho);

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
        coordToCell(tmpXPrevX[i], tmpXPrevY[i], tmpXPrevZ[i], cx, cy, cz);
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

    for (int i = 0; i < numParticles; ++i) {
        tmpJPrev[i] = jPrev[i];
    }
    std::copy(defGrad.begin(), defGrad.end(), tmpDefGrad.begin());
    for (int newIdx = 0; newIdx < numParticles; ++newIdx) {
        int oldIdx = sortedParticles[newIdx];
        float px = tmpXPrevX[oldIdx];
        float py = tmpXPrevY[oldIdx];
        float pz = tmpXPrevZ[oldIdx];
        xPrevX[newIdx] = px; xPrevY[newIdx] = py; xPrevZ[newIdx] = pz;
        posX[newIdx] = px;   posY[newIdx] = py;   posZ[newIdx] = pz;
        xHatX[newIdx] = tmpXHatX[oldIdx];
        xHatY[newIdx] = tmpXHatY[oldIdx];
        xHatZ[newIdx] = tmpXHatZ[oldIdx];
        jPrev[newIdx] = tmpJPrev[oldIdx];
        std::copy_n(&tmpDefGrad[static_cast<size_t>(oldIdx) * 9], 9,
                    &defGrad[static_cast<size_t>(newIdx) * 9]);
    }

    // Pass 1a: Fixed-radius SPH density rho_i^n AND (if adaptive) K-th nearest neighbor radius h_i
    const int kTarget = std::max(1, kNeighbors);
    if (useAdaptiveRadius) {
        candOffsets[0] = 0;
        candAll.clear();
        candAll.reserve(numParticles * 64);
    } else {
        adjOffsets[0] = 0;
        adjIds.clear();
        adjIds.reserve(numParticles * 40);
    }

    for (int i = 0; i < numParticles; ++i) {
        float xi = xPrevX[i];
        float yi = xPrevY[i];
        float zi = xPrevZ[i];

        float rho = mass * sigma3Rho;
        int candStart = useAdaptiveRadius ? static_cast<int>(candAll.size()) : 0;

        int cx, cy, cz;
        coordToCell(xi, yi, zi, cx, cy, cz);

        int rowStart = useAdaptiveRadius ? 0 : static_cast<int>(adjIds.size());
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
                    for (int j = begin; j < end; ++j) {
                        if (j == i) continue;

                        float rx = xi - xPrevX[j];
                        float ry = yi - xPrevY[j];
                        float rz = zi - xPrevZ[j];
                        float r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 > searchR2 || r2 <= 1e-12f) continue;

                        if (r2 < hRho2) {
                            float q = std::sqrt(r2) * invHRho;
                            float w;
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
                            candAll.push_back({ r2, j });
                        }
                    }
                }
            }
        }

        if (useAdaptiveRadius) {
            int candEnd = static_cast<int>(candAll.size());
            candOffsets[i + 1] = candEnd;
            int candCount = candEnd - candStart;
            if (candCount >= kTarget) {
                auto nthIt = candAll.begin() + candStart + (kTarget - 1);
                std::nth_element(candAll.begin() + candStart, nthIt, candAll.begin() + candEnd,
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
            int realEnd = static_cast<int>(adjIds.size());
            std::sort(adjIds.begin() + rowStart, adjIds.begin() + realEnd);
            adjOffsets[i + 1] = realEnd;
        }

        rho += computeAnalyticalWallDensity(xi, yi, zi, boundsHalfX, boundsHalfY, boundsHalfZ, hRho, restDensity);
        densities[i] = std::max(rho, restDensity);
    }

    // Pass 1b: Build sorted symmetric adaptive adjacency from cached candAll (avoids 2nd 27-cell scan)
    if (useAdaptiveRadius) {
        adjOffsets[0] = 0;
        adjIds.clear();
        adjIds.reserve(numParticles * std::max(16, kTarget * 2));

        for (int i = 0; i < numParticles; ++i) {
            float hi = hAdaptive[i];
            int rowStart = static_cast<int>(adjIds.size());
            int cBegin = candOffsets[i];
            int cEnd = candOffsets[i + 1];
            for (int cIdx = cBegin; cIdx < cEnd; ++cIdx) {
                const NeighborCand& cand = candAll[cIdx];
                float hij = std::max(hi, hAdaptive[cand.id]);
                if (cand.r2 < hij * hij) {
                    adjIds.push_back(cand.id);
                }
            }

            int realEnd = static_cast<int>(adjIds.size());
            std::sort(adjIds.begin() + rowStart, adjIds.begin() + realEnd);
            adjOffsets[i + 1] = realEnd;
        }
    }

    // Pass 2: Precompute MLS shape function gradients grad_x phi_j(x_i) / dt into packed EdgeD
    const int numEdges = static_cast<int>(adjIds.size());
    edgesD.resize(numEdges);
    edgesDT.resize(numEdges);
    const float invDt = 1.0f / dt;

    for (int i = 0; i < numParticles; ++i) {
        float xi = xPrevX[i];
        float yi = xPrevY[i];
        float zi = xPrevZ[i];
        float hi = hAdaptive[i];
        float invHi = 1.0f / hi;

        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        int deg = end - begin;

        localP.resize(deg * 4);
        localW.resize(deg);
        localDWx.resize(deg);
        localDWy.resize(deg);
        localDWz.resize(deg);

        alignas(16) float A[4][4] = {};
        A[0][0] = 1.0f;
        alignas(16) float dAx[4][4] = {};
        alignas(16) float dAy[4][4] = {};
        alignas(16) float dAz[4][4] = {};

        for (int localIdx = 0; localIdx < deg; ++localIdx) {
            int idx = begin + localIdx;
            int j = adjIds[idx];

            float rx = xi - xPrevX[j];
            float ry = yi - xPrevY[j];
            float rz = zi - xPrevZ[j];
            float r = std::sqrt(rx * rx + ry * ry + rz * rz);

            float hij = std::max(hi, hAdaptive[j]);
            float q = r / hij;

            float wHat;
            float dwDq;
            if (q <= 0.5f) {
                wHat = 6.0f * (q * q * q - q * q) + 1.0f;
                dwDq = 6.0f * (3.0f * q * q - 2.0f * q);
            } else {
                float oneMinusQ = 1.0f - q;
                wHat = 2.0f * oneMinusQ * oneMinusQ * oneMinusQ;
                dwDq = -6.0f * oneMinusQ * oneMinusQ;
            }

            float p0 = 1.0f;
            float p1 = -rx * invHi;
            float p2 = -ry * invHi;
            float p3 = -rz * invHi;

            float dwScale = (hi / (hij * r)) * dwDq;
            float dwx = dwScale * rx;
            float dwy = dwScale * ry;
            float dwz = dwScale * rz;

            localP[localIdx * 4 + 0] = p0;
            localP[localIdx * 4 + 1] = p1;
            localP[localIdx * 4 + 2] = p2;
            localP[localIdx * 4 + 3] = p3;
            localW[localIdx] = wHat;
            localDWx[localIdx] = dwx;
            localDWy[localIdx] = dwy;
            localDWz[localIdx] = dwz;

#ifdef __wasm_simd128__
            v128_t pVec = wasm_f32x4_make(p0, p1, p2, p3);
            v128_t pW = wasm_f32x4_mul(pVec, wasm_f32x4_splat(wHat));
            v128_t pDWx = wasm_f32x4_mul(pVec, wasm_f32x4_splat(dwx));
            v128_t pDWy = wasm_f32x4_mul(pVec, wasm_f32x4_splat(dwy));
            v128_t pDWz = wasm_f32x4_mul(pVec, wasm_f32x4_splat(dwz));
            const float pArr[4] = { p0, p1, p2, p3 };
            for (int m = 0; m < 4; ++m) {
                v128_t pm = wasm_f32x4_splat(pArr[m]);
                wasm_v128_store(A[m], wasm_f32x4_add(wasm_v128_load(A[m]), wasm_f32x4_mul(pm, pW)));
                wasm_v128_store(dAx[m], wasm_f32x4_add(wasm_v128_load(dAx[m]), wasm_f32x4_mul(pm, pDWx)));
                wasm_v128_store(dAy[m], wasm_f32x4_add(wasm_v128_load(dAy[m]), wasm_f32x4_mul(pm, pDWy)));
                wasm_v128_store(dAz[m], wasm_f32x4_add(wasm_v128_load(dAz[m]), wasm_f32x4_mul(pm, pDWz)));
            }
#else
            const float p[4] = { p0, p1, p2, p3 };
            for (int m = 0; m < 4; ++m) {
                float pmW = p[m] * wHat;
                float pmDWx = p[m] * dwx;
                float pmDWy = p[m] * dwy;
                float pmDWz = p[m] * dwz;
                for (int n = 0; n < 4; ++n) {
                    A[m][n] += pmW * p[n];
                    dAx[m][n] += pmDWx * p[n];
                    dAy[m][n] += pmDWy * p[n];
                    dAz[m][n] += pmDWz * p[n];
                }
            }
#endif
        }

        double Ad[4][4], invAd[4][4];
        for (int m = 0; m < 4; ++m) {
            for (int n = 0; n < 4; ++n) {
                Ad[m][n] = static_cast<double>(A[m][n]);
            }
        }

        bool mlsValid = (deg >= 4) && invert4x4(Ad, invAd, 1e-4);
        float diiX = 0.0f, diiY = 0.0f, diiZ = 0.0f;

        if (mlsValid) {
            float invAf[4][4];
            for (int m = 0; m < 4; ++m) {
                for (int n = 0; n < 4; ++n) {
                    invAf[m][n] = static_cast<float>(invAd[m][n]);
                }
            }
            alignas(16) float c0[4] = { invAf[0][0], invAf[1][0], invAf[2][0], invAf[3][0] };

            auto computeB = [&](const float dA[4][4], int axisPlus1, float bOut[4]) {
                float rhs[4];
                for (int m = 0; m < 4; ++m) {
                    float dAc = dA[m][0] * c0[0] + dA[m][1] * c0[1] + dA[m][2] * c0[2] + dA[m][3] * c0[3];
                    rhs[m] = ((m == axisPlus1) ? 1.0f : 0.0f) - dAc;
                }
                for (int m = 0; m < 4; ++m) {
                    bOut[m] = invAf[m][0] * rhs[0] + invAf[m][1] * rhs[1] + invAf[m][2] * rhs[2] + invAf[m][3] * rhs[3];
                }
            };

            alignas(16) float bx[4], by[4], bz[4];
            computeB(dAx, 1, bx);
            computeB(dAy, 2, by);
            computeB(dAz, 3, bz);

            const float invHiDt = invHi * invDt;
#ifdef __wasm_simd128__
            const v128_t vC0 = wasm_v128_load(c0);
            const v128_t vBx = wasm_v128_load(bx);
            const v128_t vBy = wasm_v128_load(by);
            const v128_t vBz = wasm_v128_load(bz);
#endif
            for (int localIdx = 0; localIdx < deg; ++localIdx) {
                int idx = begin + localIdx;
                int j = adjIds[idx];
                const float* p = &localP[localIdx * 4];
                float wHat = localW[localIdx];

#ifdef __wasm_simd128__
                v128_t vp = wasm_v128_load(p);
                float c0DotP = sph_simd::hsum_f32x4(wasm_f32x4_mul(vC0, vp));
                float bxDotP = sph_simd::hsum_f32x4(wasm_f32x4_mul(vBx, vp));
                float byDotP = sph_simd::hsum_f32x4(wasm_f32x4_mul(vBy, vp));
                float bzDotP = sph_simd::hsum_f32x4(wasm_f32x4_mul(vBz, vp));
#else
                float c0DotP = c0[0] * p[0] + c0[1] * p[1] + c0[2] * p[2] + c0[3] * p[3];
                float bxDotP = bx[0] * p[0] + bx[1] * p[1] + bx[2] * p[2] + bx[3] * p[3];
                float byDotP = by[0] * p[0] + by[1] * p[1] + by[2] * p[2] + by[3] * p[3];
                float bzDotP = bz[0] * p[0] + bz[1] * p[1] + bz[2] * p[2] + bz[3] * p[3];
#endif

                float gx = invHiDt * (bxDotP * wHat + c0DotP * localDWx[localIdx]);
                float gy = invHiDt * (byDotP * wHat + c0DotP * localDWy[localIdx]);
                float gz = invHiDt * (bzDotP * wHat + c0DotP * localDWz[localIdx]);

                edgesD[idx] = { gx, gy, gz, j };
                edgesDT[idx] = { 0.0f, 0.0f, 0.0f, j };

                diiX -= gx;
                diiY -= gy;
                diiZ -= gz;
            }
        } else {
            for (int localIdx = 0; localIdx < deg; ++localIdx) {
                int idx = begin + localIdx;
                int j = adjIds[idx];

                float rx = xi - xPrevX[j];
                float ry = yi - xPrevY[j];
                float rz = zi - xPrevZ[j];
                float r = std::sqrt(rx * rx + ry * ry + rz * rz);

                float hij = std::max(hi, hAdaptive[j]);
                float hij4 = hij * hij * hij * hij;
                float q = r / hij;

                float dwDq;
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

                edgesD[idx] = { dxVal, dyVal, dzVal, j };
                edgesDT[idx] = { 0.0f, 0.0f, 0.0f, j };

                diiX -= dxVal;
                diiY -= dyVal;
                diiZ -= dzVal;
            }
        }

        selfDX[i] = diiX;
        selfDY[i] = diiY;
        selfDZ[i] = diiZ;
    }

    // Pass 3: Populate transpose gradient edgesDT[k] = d_{j, i} via sorted-row binary search
    for (int i = 0; i < numParticles; ++i) {
        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        for (int idx = begin; idx < end; ++idx) {
            int j = edgesD[idx].j;
            if (j <= i) continue;

            int jBegin = adjOffsets[j];
            int jEnd = adjOffsets[j + 1];
            auto it = std::lower_bound(adjIds.begin() + jBegin, adjIds.begin() + jEnd, i);
            if (it != adjIds.begin() + jEnd && *it == i) {
                int revIdx = static_cast<int>(it - adjIds.begin());
                edgesDT[idx].dtx = edgesD[revIdx].dx;
                edgesDT[idx].dty = edgesD[revIdx].dy;
                edgesDT[idx].dtz = edgesD[revIdx].dz;
                edgesDT[revIdx].dtx = edgesD[idx].dx;
                edgesDT[revIdx].dty = edgesD[idx].dy;
                edgesDT[revIdx].dtz = edgesD[idx].dz;
            }
        }
    }

    // Pass 4: Hoist Newton-invariant diagonal Hessian terms (mass + H_I diag + H_V diag)
    const float dt2 = dt * dt;
    const float dt4 = dt2 * dt2;
    const float kIVolDt4 = kI * restVolume * dt4;
    const float vCoeff = mass * viscosity * dt2 * dt;

    for (int i = 0; i < numParticles; ++i) {
        float ai = kIVolDt4 * jPrev[i] * jPrev[i];
        float sdx = selfDX[i], sdy = selfDY[i], sdz = selfDZ[i];
        float dx = mass + ai * sdx * sdx;
        float dy = mass + ai * sdy * sdy;
        float dz = mass + ai * sdz * sdz;

        if (viscosity > 0.0f) {
            float norm2 = sdx * sdx + sdy * sdy + sdz * sdz;
            dx += vCoeff * (norm2 + sdx * sdx);
            dy += vCoeff * (norm2 + sdy * sdy);
            dz += vCoeff * (norm2 + sdz * sdz);
        }

        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        for (int idx = begin; idx < end; ++idx) {
            const EdgeDT& e = edgesDT[idx];
            float aj = kIVolDt4 * jPrev[e.j] * jPrev[e.j];
            dx += aj * e.dtx * e.dtx;
            dy += aj * e.dty * e.dty;
            dz += aj * e.dtz * e.dtz;

            if (viscosity > 0.0f) {
                float norm2 = e.dtx * e.dtx + e.dty * e.dty + e.dtz * e.dtz;
                dx += vCoeff * (norm2 + e.dtx * e.dtx);
                dy += vCoeff * (norm2 + e.dty * e.dty);
                dz += vCoeff * (norm2 + e.dtz * e.dtz);
            }
        }

        staticDiagHX[i] = dx;
        staticDiagHY[i] = dy;
        staticDiagHZ[i] = dz;
    }
}

float AdaptiveMLSSPHSolver::evaluateEnergyAndGrad(float dt, bool computeGrad,
                                                  const std::vector<float>& xX,
                                                  const std::vector<float>& xY,
                                                  const std::vector<float>& xZ) {
    float energy = 0.0f;
    const float dt2 = dt * dt;
    const float dt3 = dt2 * dt;
    const float kIVolDt2 = 0.5f * kI * restVolume * dt2;
    const float kIVolDt3 = kI * restVolume * dt3;
    const float vCoeff = mass * viscosity * dt3;
    const float vGradScale = 2.0f * vCoeff;
    const float repBase = kRep * spacing * dt2;
    const float repD2 = repDHat * repDHat;
    const float hbar3 = hbar * hbar * hbar;

    // 1. Inertia + Log-barrier wall energy & gradient (early-out on wall violation before CSR work)
    for (int i = 0; i < numParticles; ++i) {
        float xi = xX[i], yi = xY[i], zi = xZ[i];
        float dHx = xi - xHatX[i];
        float dHy = yi - xHatY[i];
        float dHz = zi - xHatZ[i];

        energy += 0.5f * mass * (dHx * dHx + dHy * dHy + dHz * dHz);

        float gx = computeGrad ? mass * dHx : 0.0f;
        float gy = computeGrad ? mass * dHy : 0.0f;
        float gz = computeGrad ? mass * dHz : 0.0f;

        bool oob = false;
        energy += evalWallBarrierAxis(xi, boundsHalfX, wallDHat, wallKappa, gx, computeGrad, oob);
        if (oob) return std::numeric_limits<float>::infinity();
        energy += evalWallBarrierAxis(yi, boundsHalfY, wallDHat, wallKappa, gy, computeGrad, oob);
        if (oob) return std::numeric_limits<float>::infinity();
        energy += evalWallBarrierAxis(zi, boundsHalfZ, wallDHat, wallKappa, gz, computeGrad, oob);
        if (oob) return std::numeric_limits<float>::infinity();

        if (computeGrad) {
            gradX[i] = gx;
            gradY[i] = gy;
            gradZ[i] = gz;
        }
        q4Buf[i] = { xi - xPrevX[i], yi - xPrevY[i], zi - xPrevZ[i], 0.0f };
    }

    const Q4* __restrict__ pDx = q4Buf.data();
    const EdgeD* __restrict__ pED = edgesD.data();
    const EdgeDT* __restrict__ pEDT = edgesDT.data();

    // 2. Pass 1: Incompressibility + Strain-rate tensor (folded M_i = s_i*I + vGradScale*D_i)
    for (int i = 0; i < numParticles; ++i) {
        float xi = xX[i], yi = xY[i], zi = xZ[i];
        float dxi = pDx[i].x, dyi = pDx[i].y, dzi = pDx[i].z;

        float sdx = selfDX[i], sdy = selfDY[i], sdz = selfDZ[i];
        float divV = sdx * dxi + sdy * dyi + sdz * dzi;

        float l00 = 0.0f, l01 = 0.0f, l02 = 0.0f;
        float l10 = 0.0f, l11 = 0.0f, l12 = 0.0f;
        float l20 = 0.0f, l21 = 0.0f, l22 = 0.0f;
        if (viscosity > 0.0f) {
            l00 = dxi * sdx; l01 = dxi * sdy; l02 = dxi * sdz;
            l10 = dyi * sdx; l11 = dyi * sdy; l12 = dyi * sdz;
            l20 = dzi * sdx; l21 = dzi * sdy; l22 = dzi * sdz;
        }

        float hi = hAdaptive[i];
        float ji = jPrev[i];
        float repEnergy = 0.0f;

        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        for (int idx = begin; idx < end; ++idx) {
            const EdgeD& ed = pED[idx];
            int j = ed.j;
            const Q4& dxj = pDx[j];

            divV += ed.dx * dxj.x + ed.dy * dxj.y + ed.dz * dxj.z;

            if (viscosity > 0.0f) {
                l00 += dxj.x * ed.dx; l01 += dxj.x * ed.dy; l02 += dxj.x * ed.dz;
                l10 += dxj.y * ed.dx; l11 += dxj.y * ed.dy; l12 += dxj.y * ed.dz;
                l20 += dxj.z * ed.dx; l21 += dxj.z * ed.dy; l22 += dxj.z * ed.dz;
            }

            if (!computeGrad && kRep > 0.0f) {
                float rx = xi - xX[j];
                float ry = yi - xY[j];
                float rz = zi - xZ[j];
                float r2 = rx * rx + ry * ry + rz * rz;
                if (r2 < repD2 && r2 > 1e-12f) {
                    float hij = std::max(hi, hAdaptive[j]);
                    float mlsWeight = 0.5f * (ji + jPrev[j]) * (hbar3 / (hij * hij * hij));
                    float diff = repDHat - std::sqrt(r2);
                    repEnergy += mlsWeight * diff * diff;
                }
            }
        }

        float Ji = ji * (1.0f + dt * divV);
        jCurr[i] = Ji;
        float err = Ji - 1.0f;
        energy += kIVolDt2 * err * err;

        float si = kIVolDt3 * err * ji;
        if (viscosity > 0.0f) {
            float d0 = l00, d1 = l11, d2 = l22;
            float d3 = 0.5f * (l01 + l10);
            float d4 = 0.5f * (l02 + l20);
            float d5 = 0.5f * (l12 + l21);
            float normF2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0f * (d3 * d3 + d4 * d4 + d5 * d5);
            energy += vCoeff * normF2;
            if (computeGrad) {
                wsBuf[i] = { si, vGradScale * d0, vGradScale * d1, vGradScale * d2,
                             vGradScale * d3, vGradScale * d4, vGradScale * d5, 0.0f };
            }
        } else if (computeGrad) {
            wsBuf[i].w = si;
        }

        if (!computeGrad) {
            energy += 0.25f * repBase * repEnergy;
        }
    }

    if (!computeGrad) {
        return energy;
    }

    // 3. Pass 2 (gather-only): Incompressibility + MLS viscosity grad via WS8 + Repulsion
    const WS8* __restrict__ pWS = wsBuf.data();
    const bool hasVisc = (viscosity > 0.0f);
    for (int i = 0; i < numParticles; ++i) {
        float xi = xX[i], yi = xY[i], zi = xZ[i];
        float hi = hAdaptive[i];
        float ji = jPrev[i];

        const WS8& wi = pWS[i];
        float sdx = selfDX[i], sdy = selfDY[i], sdz = selfDZ[i];
        float gx = gradX[i] + wi.w * sdx;
        float gy = gradY[i] + wi.w * sdy;
        float gz = gradZ[i] + wi.w * sdz;

        if (hasVisc) {
            gx += wi.s0 * sdx + wi.s3 * sdy + wi.s4 * sdz;
            gy += wi.s3 * sdx + wi.s1 * sdy + wi.s5 * sdz;
            gz += wi.s4 * sdx + wi.s5 * sdy + wi.s2 * sdz;
        }

        float repEnergy = 0.0f;
        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        for (int idx = begin; idx < end; ++idx) {
            const EdgeDT& edt = pEDT[idx];
            int j = edt.j;
            const WS8& wj = pWS[j];
            gx += wj.w * edt.dtx;
            gy += wj.w * edt.dty;
            gz += wj.w * edt.dtz;

            if (hasVisc) {
                gx += wj.s0 * edt.dtx + wj.s3 * edt.dty + wj.s4 * edt.dtz;
                gy += wj.s3 * edt.dtx + wj.s1 * edt.dty + wj.s5 * edt.dtz;
                gz += wj.s4 * edt.dtx + wj.s5 * edt.dty + wj.s2 * edt.dtz;
            }

            if (kRep > 0.0f) {
                float rx = xi - xX[j];
                float ry = yi - xY[j];
                float rz = zi - xZ[j];
                float r2 = rx * rx + ry * ry + rz * rz;
                if (r2 < repD2 && r2 > 1e-12f) {
                    float hij = std::max(hi, hAdaptive[j]);
                    float mlsWeight = 0.5f * (ji + jPrev[j]) * (hbar3 / (hij * hij * hij));
                    float repScale = repBase * mlsWeight;

                    float r = std::sqrt(r2);
                    float diff = repDHat - r;
                    repEnergy += mlsWeight * diff * diff;

                    float gCoeff = -repScale * diff / r;
                    gx += gCoeff * rx;
                    gy += gCoeff * ry;
                    gz += gCoeff * rz;
                }
            }
        }

        energy += 0.25f * repBase * repEnergy;
        gradX[i] = gx;
        gradY[i] = gy;
        gradZ[i] = gz;
    }

    return energy;
}

void AdaptiveMLSSPHSolver::multiplyHessian(float dt,
                                           const std::vector<float>& qX,
                                           const std::vector<float>& qY,
                                           const std::vector<float>& qZ,
                                           std::vector<float>& outX,
                                           std::vector<float>& outY,
                                           std::vector<float>& outZ) const {
    const float dt2 = dt * dt;
    const float dt4 = dt2 * dt2;
    const float kIVolDt4 = kI * restVolume * dt4;
    const float vGradScale = 2.0f * mass * viscosity * dt2 * dt;

    const int* __restrict__ pOffsets = adjOffsets.data();
    const EdgeD* __restrict__ pED = edgesD.data();
    const EdgeDT* __restrict__ pEDT = edgesDT.data();
    const float* __restrict__ pSelfDx = selfDX.data();
    const float* __restrict__ pSelfDy = selfDY.data();
    const float* __restrict__ pSelfDz = selfDZ.data();
    const float* __restrict__ pJPrev = jPrev.data();
    const float* __restrict__ pWMX = wallMassDiagX.data();
    const float* __restrict__ pWMY = wallMassDiagY.data();
    const float* __restrict__ pWMZ = wallMassDiagZ.data();
    const float* __restrict__ pQX = qX.data();
    const float* __restrict__ pQY = qY.data();
    const float* __restrict__ pQZ = qZ.data();
    float* __restrict__ pOutX = outX.data();
    float* __restrict__ pOutY = outY.data();
    float* __restrict__ pOutZ = outZ.data();
    Q4* __restrict__ pQ4 = q4Buf.data();
    WS8* __restrict__ pWS = wsBuf.data();

    for (int i = 0; i < numParticles; ++i) {
        pQ4[i] = { pQX[i], pQY[i], pQZ[i], 0.0f };
    }

    const bool hasVisc = (viscosity > 0.0f);

    // Pass 1: Fused gather for H_I (w_i) + H_V (D_i) into 32-byte WS8
#ifdef __wasm_simd128__
    const v128_t maskXYZ = wasm_i32x4_make(-1, -1, -1, 0);
#endif
    for (int i = 0; i < numParticles; ++i) {
        const Q4& qi = pQ4[i];
        float sdx = pSelfDx[i], sdy = pSelfDy[i], sdz = pSelfDz[i];
        float c = sdx * qi.x + sdy * qi.y + sdz * qi.z;

        int begin = pOffsets[i];
        int end = pOffsets[i + 1];
        float jp = pJPrev[i];
        float wiScale = kIVolDt4 * jp * jp;

        if (hasVisc) {
            float l00 = qi.x * sdx, l01 = qi.x * sdy, l02 = qi.x * sdz;
            float l10 = qi.y * sdx, l11 = qi.y * sdy, l12 = qi.y * sdz;
            float l20 = qi.z * sdx, l21 = qi.z * sdy, l22 = qi.z * sdz;

#ifdef __wasm_simd128__
            v128_t r0 = wasm_f32x4_make(l00, l01, l02, 0.0f);
            v128_t r1 = wasm_f32x4_make(l10, l11, l12, 0.0f);
            v128_t r2 = wasm_f32x4_make(l20, l21, l22, 0.0f);
            for (int idx = begin; idx < end; ++idx) {
                v128_t ed = wasm_v128_and(wasm_v128_load(&pED[idx]), maskXYZ);
                const Q4& qj = pQ4[pED[idx].j];
                r0 = wasm_f32x4_add(r0, wasm_f32x4_mul(wasm_f32x4_splat(qj.x), ed));
                r1 = wasm_f32x4_add(r1, wasm_f32x4_mul(wasm_f32x4_splat(qj.y), ed));
                r2 = wasm_f32x4_add(r2, wasm_f32x4_mul(wasm_f32x4_splat(qj.z), ed));
            }
            alignas(16) float outR0[4], outR1[4], outR2[4];
            wasm_v128_store(outR0, r0);
            wasm_v128_store(outR1, r1);
            wasm_v128_store(outR2, r2);
            l00 = outR0[0]; l01 = outR0[1]; l02 = outR0[2];
            l10 = outR1[0]; l11 = outR1[1]; l12 = outR1[2];
            l20 = outR2[0]; l21 = outR2[1]; l22 = outR2[2];
            float wi = wiScale * (l00 + l11 + l22);
#else
            for (int idx = begin; idx < end; ++idx) {
                const EdgeD& ed = pED[idx];
                const Q4& qj = pQ4[ed.j];
                c += ed.dx * qj.x + ed.dy * qj.y + ed.dz * qj.z;
                l00 += qj.x * ed.dx; l01 += qj.x * ed.dy; l02 += qj.x * ed.dz;
                l10 += qj.y * ed.dx; l11 += qj.y * ed.dy; l12 += qj.y * ed.dz;
                l20 += qj.z * ed.dx; l21 += qj.z * ed.dy; l22 += qj.z * ed.dz;
            }
            float wi = wiScale * c;
#endif
            pWS[i] = { wi, vGradScale * l00, vGradScale * l11, vGradScale * l22,
                       vGradScale * 0.5f * (l01 + l10),
                       vGradScale * 0.5f * (l02 + l20),
                       vGradScale * 0.5f * (l12 + l21), 0.0f };
        } else {
            for (int idx = begin; idx < end; ++idx) {
                const EdgeD& ed = pED[idx];
                const Q4& qj = pQ4[ed.j];
                c += ed.dx * qj.x + ed.dy * qj.y + ed.dz * qj.z;
            }
            pWS[i].w = wiScale * c;
        }
    }

    // Pass 2: Gather-only Inertia + Wall + H_I + H_V via cache-aligned WS8
    for (int i = 0; i < numParticles; ++i) {
        const Q4& qi = pQ4[i];
        const WS8& wi = pWS[i];
        float sdx = pSelfDx[i], sdy = pSelfDy[i], sdz = pSelfDz[i];
        float hx = pWMX[i] * qi.x + wi.w * sdx;
        float hy = pWMY[i] * qi.y + wi.w * sdy;
        float hz = pWMZ[i] * qi.z + wi.w * sdz;

        if (hasVisc) {
            hx += wi.s0 * sdx + wi.s3 * sdy + wi.s4 * sdz;
            hy += wi.s3 * sdx + wi.s1 * sdy + wi.s5 * sdz;
            hz += wi.s4 * sdx + wi.s5 * sdy + wi.s2 * sdz;
        }

        int begin = pOffsets[i];
        int end = pOffsets[i + 1];
#ifdef __wasm_simd128__
        v128_t accH = wasm_f32x4_splat(0.0f);
        if (hasVisc) {
            for (int idx = begin; idx < end; ++idx) {
                const EdgeDT& edt = pEDT[idx];
                v128_t dT = wasm_v128_and(wasm_v128_load(&edt), maskXYZ);
                const WS8& wj = pWS[edt.j];
                v128_t a = wasm_v128_load(&wj.w);
                v128_t b = wasm_v128_load(&wj.s3);

                v128_t diag = wasm_f32x4_add(wasm_i32x4_shuffle(a, a, 0, 0, 0, 0),
                                             wasm_i32x4_shuffle(a, a, 1, 2, 3, 3));
                v128_t off1 = wasm_i32x4_shuffle(b, b, 0, 0, 1, 3);
                v128_t dT1 = wasm_i32x4_shuffle(dT, dT, 1, 0, 0, 3);
                v128_t off2 = wasm_i32x4_shuffle(b, b, 1, 2, 2, 3);
                v128_t dT2 = wasm_i32x4_shuffle(dT, dT, 2, 2, 1, 3);

                v128_t term = wasm_f32x4_add(wasm_f32x4_mul(diag, dT),
                              wasm_f32x4_add(wasm_f32x4_mul(off1, dT1),
                                             wasm_f32x4_mul(off2, dT2)));
                accH = wasm_f32x4_add(accH, term);
            }
        } else {
            for (int idx = begin; idx < end; ++idx) {
                const EdgeDT& edt = pEDT[idx];
                v128_t dT = wasm_v128_and(wasm_v128_load(&edt), maskXYZ);
                v128_t wj = wasm_f32x4_splat(pWS[edt.j].w);
                accH = wasm_f32x4_add(accH, wasm_f32x4_mul(wj, dT));
            }
        }
        alignas(16) float outH[4];
        wasm_v128_store(outH, accH);
        hx += outH[0];
        hy += outH[1];
        hz += outH[2];
#else
        if (hasVisc) {
            for (int idx = begin; idx < end; ++idx) {
                const EdgeDT& edt = pEDT[idx];
                const WS8& wj = pWS[edt.j];
                hx += (wj.w + wj.s0) * edt.dtx + wj.s3 * edt.dty + wj.s4 * edt.dtz;
                hy += wj.s3 * edt.dtx + (wj.w + wj.s1) * edt.dty + wj.s5 * edt.dtz;
                hz += wj.s4 * edt.dtx + wj.s5 * edt.dty + (wj.w + wj.s2) * edt.dtz;
            }
        } else {
            for (int idx = begin; idx < end; ++idx) {
                const EdgeDT& edt = pEDT[idx];
                float wj = pWS[edt.j].w;
                hx += wj * edt.dtx;
                hy += wj * edt.dty;
                hz += wj * edt.dtz;
            }
        }
#endif

        pOutX[i] = hx;
        pOutY[i] = hy;
        pOutZ[i] = hz;
    }

    // Pass 3: Sparse active repulsion pairs
    const int nRep = static_cast<int>(activeRepPairs.size());
    const ActiveRepPair* __restrict__ repPtr = activeRepPairs.data();
    for (int k = 0; k < nRep; ++k) {
        const ActiveRepPair& p = repPtr[k];
        const Q4& qi = pQ4[p.i];
        const Q4& qj = pQ4[p.j];
        float dot = p.ux * (qi.x - qj.x)
                  + p.uy * (qi.y - qj.y)
                  + p.uz * (qi.z - qj.z);
        float hx = dot * p.ux;
        float hy = dot * p.uy;
        float hz = dot * p.uz;
        pOutX[p.i] += hx; pOutY[p.i] += hy; pOutZ[p.i] += hz;
        pOutX[p.j] -= hx; pOutY[p.j] -= hy; pOutZ[p.j] -= hz;
    }
}

int AdaptiveMLSSPHSolver::solvePCG(float dt) {
    const float dt2 = dt * dt;
    const float repBase = kRep * spacing * dt2;
    const float repD2 = repDHat * repDHat;
    const float hbar3 = hbar * hbar * hbar;

    activeRepPairs.clear();

    for (int i = 0; i < numParticles; ++i) {
        float pxi = posX[i], pyi = posY[i], pzi = posZ[i];
        float wx = evalWallDiagAxis(pxi, boundsHalfX, wallDHat, wallKappa);
        float wy = evalWallDiagAxis(pyi, boundsHalfY, wallDHat, wallKappa);
        float wz = evalWallDiagAxis(pzi, boundsHalfZ, wallDHat, wallKappa);

        wallMassDiagX[i] = mass + wx;
        wallMassDiagY[i] = mass + wy;
        wallMassDiagZ[i] = mass + wz;

        diagHX[i] = staticDiagHX[i] + wx;
        diagHY[i] = staticDiagHY[i] + wy;
        diagHZ[i] = staticDiagHZ[i] + wz;
    }

    if (kRep > 0.0f) {
        for (int i = 0; i < numParticles; ++i) {
            float pxi = posX[i], pyi = posY[i], pzi = posZ[i];
            float hi = hAdaptive[i];
            float ji = jPrev[i];
            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];
            for (int idx = begin; idx < end; ++idx) {
                int j = edgesD[idx].j;
                if (j <= i) continue;
                float rx = pxi - posX[j];
                float ry = pyi - posY[j];
                float rz = pzi - posZ[j];
                float r2 = rx * rx + ry * ry + rz * rz;
                if (r2 < repD2 && r2 > 1e-12f) {
                    float hij = std::max(hi, hAdaptive[j]);
                    float mlsWeight = 0.5f * (ji + jPrev[j]) * (hbar3 / (hij * hij * hij));
                    float s = std::sqrt((repBase * mlsWeight) / r2);
                    float ux = s * rx;
                    float uy = s * ry;
                    float uz = s * rz;
                    activeRepPairs.push_back({ i, j, ux, uy, uz });

                    float dxx = ux * ux;
                    float dyy = uy * uy;
                    float dzz = uz * uz;
                    diagHX[i] += dxx; diagHY[i] += dyy; diagHZ[i] += dzz;
                    diagHX[j] += dxx; diagHY[j] += dyy; diagHZ[j] += dzz;
                }
            }
        }
    }

    double rDotZ = 0.0;
    double gNorm2 = 0.0;
    sph_simd::pcg_init_soa(numParticles, nPad,
                           gradX.data(), gradY.data(), gradZ.data(),
                           diagHX.data(), diagHY.data(), diagHZ.data(),
                           pcgRX.data(), pcgRY.data(), pcgRZ.data(),
                           pcgZX.data(), pcgZY.data(), pcgZZ.data(),
                           pcgPX.data(), pcgPY.data(), pcgPZ.data(),
                           stepDirX.data(), stepDirY.data(), stepDirZ.data(),
                           rDotZ, gNorm2);

    if (gNorm2 < 1e-16) {
        return 0;
    }

    const double tol2 = 1e-5 * gNorm2;
    const int maxIters = 25;
    int iter = 0;

    for (; iter < maxIters; ++iter) {
        multiplyHessian(dt, pcgPX, pcgPY, pcgPZ, pcgApX, pcgApY, pcgApZ);

        double pDotAp = sph_simd::dot3_soa(nPad,
                                           pcgPX.data(), pcgPY.data(), pcgPZ.data(),
                                           pcgApX.data(), pcgApY.data(), pcgApZ.data());
        if (pDotAp <= 1e-20) break;

        float alpha = static_cast<float>(rDotZ / pDotAp);
        double newRDotZ = 0.0;
        double newRNorm2 = 0.0;
        sph_simd::pcg_update_rz_soa(numParticles, nPad, alpha,
                                    diagHX.data(), diagHY.data(), diagHZ.data(),
                                    pcgPX.data(), pcgPY.data(), pcgPZ.data(),
                                    pcgApX.data(), pcgApY.data(), pcgApZ.data(),
                                    stepDirX.data(), stepDirY.data(), stepDirZ.data(),
                                    pcgRX.data(), pcgRY.data(), pcgRZ.data(),
                                    pcgZX.data(), pcgZY.data(), pcgZZ.data(),
                                    newRDotZ, newRNorm2);

        if (newRNorm2 <= tol2) {
            ++iter;
            break;
        }

        float beta = static_cast<float>(newRDotZ / std::max(rDotZ, 1e-30));
        sph_simd::pcg_update_p_soa(numParticles, nPad, beta,
                                   pcgZX.data(), pcgZY.data(), pcgZZ.data(),
                                   pcgPX.data(), pcgPY.data(), pcgPZ.data());
        rDotZ = newRDotZ;
    }

    return iter;
}

void AdaptiveMLSSPHSolver::step(float dt, int substeps) {
    float subDt = dt / static_cast<float>(std::max(1, substeps));
    const float eps = 5e-3f;
    const int maxNewtonIters = 5;
    const float margin = 1e-4f;
    const float invDt = 1.0f / subDt;

    for (int s = 0; s < std::max(1, substeps); ++s) {
        for (int i = 0; i < numParticles; ++i) {
            float px = std::clamp(positions[i * 3 + 0], -boundsHalfX + margin, boundsHalfX - margin);
            float py = std::clamp(positions[i * 3 + 1], -boundsHalfY + margin, boundsHalfY - margin);
            float pz = std::clamp(positions[i * 3 + 2], -boundsHalfZ + margin, boundsHalfZ - margin);

            tmpXPrevX[i] = px;
            tmpXPrevY[i] = py;
            tmpXPrevZ[i] = pz;

            tmpXHatX[i] = px + subDt * velocities[i * 3 + 0];
            tmpXHatY[i] = py + subDt * velocities[i * 3 + 1] + subDt * subDt * gravityY;
            tmpXHatZ[i] = pz + subDt * velocities[i * 3 + 2];
        }

        buildNeighborGraphAndPrecompute(subDt);

        for (int it = 0; it < maxNewtonIters; ++it) {
            float e0 = evaluateEnergyAndGrad(subDt, true, posX, posY, posZ);
            solvePCG(subDt);

            double gDotP = 0.0;
            float alphaMax = 1.0f;
            float maxStepInf = 0.0f;

            auto checkWallStep = [&](float pos, float bound, float pk) {
                if (pk < 0.0f) {
                    float dLow = pos + bound;
                    if (dLow + pk <= 0.1f * dLow) {
                        alphaMax = std::min(alphaMax, 0.9f * dLow / (-pk));
                    }
                } else if (pk > 0.0f) {
                    float dHigh = bound - pos;
                    if (dHigh - pk <= 0.1f * dHigh) {
                        alphaMax = std::min(alphaMax, 0.9f * dHigh / pk);
                    }
                }
            };

            for (int i = 0; i < numParticles; ++i) {
                float pkx = stepDirX[i], pky = stepDirY[i], pkz = stepDirZ[i];
                gDotP += static_cast<double>(gradX[i]) * pkx
                       + static_cast<double>(gradY[i]) * pky
                       + static_cast<double>(gradZ[i]) * pkz;
                maxStepInf = std::max(maxStepInf, std::max(std::abs(pkx), std::max(std::abs(pky), std::abs(pkz))));

                checkWallStep(posX[i], boundsHalfX, pkx);
                checkWallStep(posY[i], boundsHalfY, pky);
                checkWallStep(posZ[i], boundsHalfZ, pkz);
            }

            if (maxStepInf / subDt <= eps || gDotP >= 0.0) {
                break;
            }

            float alpha = alphaMax;
            bool accepted = false;
            for (int ls = 0; ls < 16; ++ls) {
                sph_simd::axpy3_soa(numParticles, nPad, alpha,
                                    posX.data(), posY.data(), posZ.data(),
                                    stepDirX.data(), stepDirY.data(), stepDirZ.data(),
                                    xTrialX.data(), xTrialY.data(), xTrialZ.data());
                float eTrial = evaluateEnergyAndGrad(subDt, false, xTrialX, xTrialY, xTrialZ);
                if (eTrial <= e0 + 1e-4 * alpha * gDotP) {
                    posX.swap(xTrialX);
                    posY.swap(xTrialY);
                    posZ.swap(xTrialZ);
                    accepted = true;
                    break;
                }
                alpha *= 0.5f;
            }

            if (!accepted || (alpha * maxStepInf) / subDt <= eps) {
                break;
            }
        }

        evaluateEnergyAndGrad(subDt, false, posX, posY, posZ);
        for (int i = 0; i < numParticles; ++i) {
            jPrev[i] = std::max(0.2f, jCurr[i]);
        }

        // Compute converged velocity gradient L_i = grad(v_i) from q4Buf (dx_j) and update F_i
        const Q4* __restrict__ pDx = q4Buf.data();
        const EdgeD* __restrict__ pED = edgesD.data();
        for (int i = 0; i < numParticles; ++i) {
            float dxi = pDx[i].x, dyi = pDx[i].y, dzi = pDx[i].z;
            float sdx = selfDX[i], sdy = selfDY[i], sdz = selfDZ[i];
            float L[9] = {
                dxi * sdx, dxi * sdy, dxi * sdz,
                dyi * sdx, dyi * sdy, dyi * sdz,
                dzi * sdx, dzi * sdy, dzi * sdz
            };
            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];
            for (int idx = begin; idx < end; ++idx) {
                const EdgeD& ed = pED[idx];
                const Q4& dxj = pDx[ed.j];
                L[0] += dxj.x * ed.dx; L[1] += dxj.x * ed.dy; L[2] += dxj.x * ed.dz;
                L[3] += dxj.y * ed.dx; L[4] += dxj.y * ed.dy; L[5] += dxj.y * ed.dz;
                L[6] += dxj.z * ed.dx; L[7] += dxj.z * ed.dy; L[8] += dxj.z * ed.dz;
            }
            sph_volume::updateDeformationFromVelGrad(
                L, subDt, jPrev[i], deformRelaxation,
                &defGrad[static_cast<size_t>(i) * 9],
                &invDefGrad[static_cast<size_t>(i) * 9],
                foamAttr[i]
            );
        }

        for (int i = 0; i < numParticles; ++i) {
            float px = posX[i], py = posY[i], pz = posZ[i];
            positions[i * 3 + 0] = px;
            positions[i * 3 + 1] = py;
            positions[i * 3 + 2] = pz;
            velocities[i * 3 + 0] = (px - xPrevX[i]) * invDt;
            velocities[i * 3 + 1] = (py - xPrevY[i]) * invDt;
            velocities[i * 3 + 2] = (pz - xPrevZ[i]) * invDt;
        }
    }
}

void AdaptiveMLSSPHSolver::computeVolumeGrid(int nx, int ny, int nz, float radiusScale) {
    sph_volume::splatParticlesToVolumeGrid(
        numParticles,
        positions.data(),
        velocities.data(),
        jPrev.data(),
        useAdaptiveRadius ? hAdaptive.data() : nullptr,
        hbar,
        defGrad.data(),
        invDefGrad.data(),
        foamAttr.data(),
        restVolume,
        boundsHalfX,
        boundsHalfY,
        boundsHalfZ,
        nx,
        ny,
        nz,
        radiusScale,
        volumeGrid
    );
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
