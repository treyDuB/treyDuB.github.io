#include "ImplicitSPHSolver.h"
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

bool invert3x3(const double in[3][3], double out[3][3], double pivotTol = 1e-3) {
    double a[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            a[r][c] = in[r][c];
            out[r][c] = (r == c) ? 1.0 : 0.0;
        }
    }

    for (int col = 0; col < 3; ++col) {
        int pivotRow = col;
        double maxVal = std::abs(a[col][col]);
        for (int r = col + 1; r < 3; ++r) {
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
            for (int c = 0; c < 3; ++c) {
                std::swap(a[col][c], a[pivotRow][c]);
                std::swap(out[col][c], out[pivotRow][c]);
            }
        }

        double invPivot = 1.0 / a[col][col];
        for (int c = 0; c < 3; ++c) {
            a[col][c] *= invPivot;
            out[col][c] *= invPivot;
        }

        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            double factor = a[r][col];
            if (factor == 0.0) continue;
            for (int c = 0; c < 3; ++c) {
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

ImplicitSPHSolver::ImplicitSPHSolver() {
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

    adjOffsets.assign(numParticles + 1, 0);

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
    workScalar.assign(nPad, 0.0f);
    q4wBuf.assign(nPad, Q4W{ 0.0f, 0.0f, 0.0f, 0.0f });

    tmpXPrevX.assign(numParticles, 0.0f); tmpXPrevY.assign(numParticles, 0.0f); tmpXPrevZ.assign(numParticles, 0.0f);
    tmpXHatX.assign(numParticles, 0.0f); tmpXHatY.assign(numParticles, 0.0f); tmpXHatZ.assign(numParticles, 0.0f);
    tmpJPrev.assign(numParticles, 1.0f);
    tmpDefGrad.assign(static_cast<size_t>(numParticles) * 9, 0.0f);
    sph_volume::initDeformationBuffers(numParticles, defGrad, invDefGrad, foamAttr);

    resetDamBreak();
}

void ImplicitSPHSolver::resetDamBreak() {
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
    sph_volume::initDeformationBuffers(numParticles, defGrad, invDefGrad, foamAttr);
}

void ImplicitSPHSolver::buildNeighborGraphAndPrecompute(float dt) {
    const float h = hbar;
    const float h2 = h * h;
    const float h3 = h2 * h;
    const float h4 = h2 * h2;
    const float h5 = h4 * h;
    const float sigma3 = 8.0f / (kPi * h3);
    const float gradCoeffA = 48.0f / (kPi * h5);
    const float gradCoeffB = -48.0f / (kPi * h4);

    const float invCell = 1.0f / h;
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

    // Spatially reorder particle SoA buffers so particles in the same cell are contiguous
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

    // Pass 1: Build sorted neighbor CSR list and compute cubic-spline density rho_i^n
    adjOffsets[0] = 0;
    adjIds.clear();
    adjIds.reserve(numParticles * 40);

    for (int i = 0; i < numParticles; ++i) {
        float xi = xPrevX[i];
        float yi = xPrevY[i];
        float zi = xPrevZ[i];

        float rho = mass * sigma3;
        int cx, cy, cz;
        coordToCell(xi, yi, zi, cx, cy, cz);

        int rowStart = static_cast<int>(adjIds.size());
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

                        if (r2 < h2 && r2 > 1e-12f) {
                            float q = std::sqrt(r2) / h;
                            float w;
                            if (q <= 0.5f) {
                                w = sigma3 * (6.0f * (q * q * q - q * q) + 1.0f);
                            } else {
                                float oneMinusQ = 1.0f - q;
                                w = sigma3 * 2.0f * oneMinusQ * oneMinusQ * oneMinusQ;
                            }
                            rho += mass * w;
                            adjIds.push_back(j);
                        }
                    }
                }
            }
        }

        int realEnd = static_cast<int>(adjIds.size());
        std::sort(adjIds.begin() + rowStart, adjIds.begin() + realEnd);
        adjOffsets[i + 1] = realEnd;

        rho += computeAnalyticalWallDensity(xi, yi, zi, boundsHalfX, boundsHalfY, boundsHalfZ, h, restDensity);
        densities[i] = std::max(rho, restDensity);
    }

    // Pass 2: Precompute packed Edge1 (d_ij) and Edge2 (d_ji + V_ij)
    const int numEdges = static_cast<int>(adjIds.size());
    edges1.resize(numEdges);
    edges2.resize(numEdges);

    const float epsV = 0.01f * h2;
    const float invH = 1.0f / h;

    for (int i = 0; i < numParticles; ++i) {
        float xi = xPrevX[i];
        float yi = xPrevY[i];
        float zi = xPrevZ[i];
        float rhoi = densities[i];

        float diiX = 0.0f, diiY = 0.0f, diiZ = 0.0f;
        double B[3][3] = {};
        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];

        for (int idx = begin; idx < end; ++idx) {
            int j = adjIds[idx];
            float rx = xi - xPrevX[j];
            float ry = yi - xPrevY[j];
            float rz = zi - xPrevZ[j];
            float r2 = rx * rx + ry * ry + rz * rz;
            float r = std::sqrt(r2);
            float q = r * invH;

            float gScale;
            if (q <= 0.5f) {
                gScale = gradCoeffA * (3.0f * q - 2.0f);
            } else {
                float oneMinusQ = 1.0f - q;
                gScale = gradCoeffB * (oneMinusQ * oneMinusQ) / r;
            }
            float gWx = gScale * rx;
            float gWy = gScale * ry;
            float gWz = gScale * rz;

            float dScale = mass / (dt * densities[j]);
            float dxVal = dScale * gWx;
            float dyVal = dScale * gWy;
            float dzVal = dScale * gWz;

            edges1[idx].dx = dxVal;
            edges1[idx].dy = dyVal;
            edges1[idx].dz = dzVal;
            edges1[idx].j = j;

            diiX -= dxVal;
            diiY -= dyVal;
            diiZ -= dzVal;

            double dtDx = static_cast<double>(dt) * dxVal;
            double dtDy = static_cast<double>(dt) * dyVal;
            double dtDz = static_cast<double>(dt) * dzVal;
            B[0][0] += (-rx) * dtDx; B[0][1] += (-rx) * dtDy; B[0][2] += (-rx) * dtDz;
            B[1][0] += (-ry) * dtDx; B[1][1] += (-ry) * dtDy; B[1][2] += (-ry) * dtDz;
            B[2][0] += (-rz) * dtDx; B[2][1] += (-rz) * dtDy; B[2][2] += (-rz) * dtDz;

            float vCoeff = 20.0f * (mass * mass / (rhoi + densities[j])) * (-gScale) / (r2 + epsV);
            Edge2& e2 = edges2[idx];
            e2.j = j;
            e2.dtx = 0.0f; e2.dty = 0.0f; e2.dtz = 0.0f;
            e2.v0 = vCoeff * rx * rx;
            e2.v1 = vCoeff * ry * ry;
            e2.v2 = vCoeff * rz * rz;
            e2.v3 = vCoeff * rx * ry;
            e2.v4 = vCoeff * rx * rz;
            e2.v5 = vCoeff * ry * rz;
            e2.pad0 = 0.0f;
            e2.pad1 = 0.0f;
        }

        double invB[3][3];
        if ((end - begin) >= 3 && invert3x3(B, invB, 1e-3)) {
            diiX = 0.0f;
            diiY = 0.0f;
            diiZ = 0.0f;
            for (int idx = begin; idx < end; ++idx) {
                double dxOld = edges1[idx].dx;
                double dyOld = edges1[idx].dy;
                double dzOld = edges1[idx].dz;

                float dxNew = static_cast<float>(invB[0][0] * dxOld + invB[1][0] * dyOld + invB[2][0] * dzOld);
                float dyNew = static_cast<float>(invB[0][1] * dxOld + invB[1][1] * dyOld + invB[2][1] * dzOld);
                float dzNew = static_cast<float>(invB[0][2] * dxOld + invB[1][2] * dyOld + invB[2][2] * dzOld);

                edges1[idx].dx = dxNew;
                edges1[idx].dy = dyNew;
                edges1[idx].dz = dzNew;

                diiX -= dxNew;
                diiY -= dyNew;
                diiZ -= dzNew;
            }
        }

        selfDX[i] = diiX;
        selfDY[i] = diiY;
        selfDZ[i] = diiZ;
    }

    // Pass 3: Populate transpose gradient edges2[k].dtx/y/z = d_{j, i} via sorted-row binary search
    for (int i = 0; i < numParticles; ++i) {
        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        for (int idx = begin; idx < end; ++idx) {
            int j = edges1[idx].j;
            if (j <= i) continue;

            int jBegin = adjOffsets[j];
            int jEnd = adjOffsets[j + 1];
            auto it = std::lower_bound(adjIds.begin() + jBegin, adjIds.begin() + jEnd, i);
            if (it != adjIds.begin() + jEnd && *it == i) {
                int revIdx = static_cast<int>(it - adjIds.begin());
                edges2[idx].dtx = edges1[revIdx].dx;
                edges2[idx].dty = edges1[revIdx].dy;
                edges2[idx].dtz = edges1[revIdx].dz;
                edges2[revIdx].dtx = edges1[idx].dx;
                edges2[revIdx].dty = edges1[idx].dy;
                edges2[revIdx].dtz = edges1[idx].dz;
            }
        }
    }

    // Pass 4: Hoist Newton-invariant diagonal Hessian terms (mass + H_I diag + H_V diag)
    const float dt2 = dt * dt;
    const float dt4 = dt2 * dt2;
    const float kIVolDt4 = kI * restVolume * dt4;
    const float vScale = viscosity * dt;

    for (int i = 0; i < numParticles; ++i) {
        float ai = kIVolDt4 * jPrev[i] * jPrev[i];
        float sdx = selfDX[i], sdy = selfDY[i], sdz = selfDZ[i];
        float dx = mass + ai * sdx * sdx;
        float dy = mass + ai * sdy * sdy;
        float dz = mass + ai * sdz * sdz;

        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        for (int idx = begin; idx < end; ++idx) {
            const Edge2& e2 = edges2[idx];
            float aj = kIVolDt4 * jPrev[e2.j] * jPrev[e2.j];
            dx += aj * e2.dtx * e2.dtx;
            dy += aj * e2.dty * e2.dty;
            dz += aj * e2.dtz * e2.dtz;

            if (viscosity > 0.0f) {
                dx += vScale * e2.v0;
                dy += vScale * e2.v1;
                dz += vScale * e2.v2;
            }
        }

        staticDiagHX[i] = dx;
        staticDiagHY[i] = dy;
        staticDiagHZ[i] = dz;
    }
}

float ImplicitSPHSolver::evaluateEnergyAndGrad(float dt, bool computeGrad,
                                               const std::vector<float>& xX,
                                               const std::vector<float>& xY,
                                               const std::vector<float>& xZ) {
    float energy = 0.0f;
    const float dt2 = dt * dt;
    const float dt3 = dt2 * dt;
    const float kIVolDt2 = 0.5f * kI * restVolume * dt2;
    const float kIVolDt3 = kI * restVolume * dt3;
    const float vEnergyScale = 0.25f * viscosity * dt;
    const float vGradScale = viscosity * dt;
    const float repScale = kRep * spacing * dt2;
    const float repD2 = repDHat * repDHat;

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
        q4wBuf[i].x = xi - xPrevX[i];
        q4wBuf[i].y = yi - xPrevY[i];
        q4wBuf[i].z = zi - xPrevZ[i];
        q4wBuf[i].w = 0.0f;
    }

    const Q4W* __restrict__ pDx = q4wBuf.data();
    const Edge1* __restrict__ pE1 = edges1.data();
    const Edge2* __restrict__ pE2 = edges2.data();

    // 2. Pass 1: Incompressibility energy (and if !computeGrad, fused viscosity + repulsion energy)
    for (int i = 0; i < numParticles; ++i) {
        float xi = xX[i], yi = xY[i], zi = xZ[i];
        float dxi = pDx[i].x, dyi = pDx[i].y, dzi = pDx[i].z;

        float divV = selfDX[i] * dxi + selfDY[i] * dyi + selfDZ[i] * dzi;
        float vEnergy = 0.0f;
        float repEnergy = 0.0f;

        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];

        if (!computeGrad) {
            for (int idx = begin; idx < end; ++idx) {
                const Edge1& e1 = pE1[idx];
                const Edge2& e2 = pE2[idx];
                int j = e1.j;
                const Q4W& dxj = pDx[j];

                divV += e1.dx * dxj.x + e1.dy * dxj.y + e1.dz * dxj.z;

                if (viscosity > 0.0f) {
                    float ux = dxi - dxj.x;
                    float uy = dyi - dxj.y;
                    float uz = dzi - dxj.z;
                    float vux = e2.v0 * ux + e2.v3 * uy + e2.v4 * uz;
                    float vuy = e2.v3 * ux + e2.v1 * uy + e2.v5 * uz;
                    float vuz = e2.v4 * ux + e2.v5 * uy + e2.v2 * uz;
                    vEnergy += ux * vux + uy * vuy + uz * vuz;
                }

                if (kRep > 0.0f) {
                    float rx = xi - xX[j];
                    float ry = yi - xY[j];
                    float rz = zi - xZ[j];
                    float r2 = rx * rx + ry * ry + rz * rz;
                    if (r2 < repD2 && r2 > 1e-12f) {
                        float diff = repDHat - std::sqrt(r2);
                        repEnergy += diff * diff;
                    }
                }
            }
            energy += vEnergyScale * vEnergy + 0.25f * repScale * repEnergy;
        } else {
#ifdef __wasm_simd128__
            const v128_t maskXYZ = wasm_i32x4_make(-1, -1, -1, 0);
            v128_t accDiv = wasm_f32x4_splat(0.0f);
            for (int idx = begin; idx < end; ++idx) {
                v128_t e = wasm_v128_and(wasm_v128_load(&pE1[idx]), maskXYZ);
                v128_t dxj = wasm_v128_load(&pDx[pE1[idx].j]);
                accDiv = wasm_f32x4_add(accDiv, wasm_f32x4_mul(e, dxj));
            }
            divV += sph_simd::hsum_f32x4(accDiv);
#else
            for (int idx = begin; idx < end; ++idx) {
                const Edge1& e1 = pE1[idx];
                const Q4W& dxj = pDx[e1.j];
                divV += e1.dx * dxj.x + e1.dy * dxj.y + e1.dz * dxj.z;
            }
#endif
        }

        float jPrevI = jPrev[i];
        float Ji = jPrevI * (1.0f + dt * divV);
        jCurr[i] = Ji;

        float err = Ji - 1.0f;
        energy += kIVolDt2 * err * err;

        if (computeGrad) {
            q4wBuf[i].w = kIVolDt3 * err * jPrevI;
        }
    }

    if (!computeGrad) {
        return energy;
    }

    // 3. Pass 2 (gather-only): Incompressibility grad + Viscosity energy/grad + Repulsion energy/grad
    for (int i = 0; i < numParticles; ++i) {
        float xi = xX[i], yi = xY[i], zi = xZ[i];
        float dxi = pDx[i].x, dyi = pDx[i].y, dzi = pDx[i].z;

        float si = pDx[i].w;
        float gx = gradX[i] + si * selfDX[i];
        float gy = gradY[i] + si * selfDY[i];
        float gz = gradZ[i] + si * selfDZ[i];

        float vEnergy = 0.0f;
        float repEnergy = 0.0f;

        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];
        for (int idx = begin; idx < end; ++idx) {
            const Edge2& e2 = pE2[idx];
            int j = e2.j;
            const Q4W& dj = pDx[j];
            gx += dj.w * e2.dtx;
            gy += dj.w * e2.dty;
            gz += dj.w * e2.dtz;

            if (viscosity > 0.0f) {
                float ux = dxi - dj.x;
                float uy = dyi - dj.y;
                float uz = dzi - dj.z;
                float vux = e2.v0 * ux + e2.v3 * uy + e2.v4 * uz;
                float vuy = e2.v3 * ux + e2.v1 * uy + e2.v5 * uz;
                float vuz = e2.v4 * ux + e2.v5 * uy + e2.v2 * uz;
                vEnergy += ux * vux + uy * vuy + uz * vuz;
                gx += vGradScale * vux;
                gy += vGradScale * vuy;
                gz += vGradScale * vuz;
            }

            if (kRep > 0.0f) {
                float rx = xi - xX[j];
                float ry = yi - xY[j];
                float rz = zi - xZ[j];
                float r2 = rx * rx + ry * ry + rz * rz;
                if (r2 < repD2 && r2 > 1e-12f) {
                    float r = std::sqrt(r2);
                    float diff = repDHat - r;
                    repEnergy += diff * diff;
                    float gCoeff = -repScale * diff / r;
                    gx += gCoeff * rx;
                    gy += gCoeff * ry;
                    gz += gCoeff * rz;
                }
            }
        }

        energy += vEnergyScale * vEnergy + 0.25f * repScale * repEnergy;
        gradX[i] = gx;
        gradY[i] = gy;
        gradZ[i] = gz;
    }

    return energy;
}

void ImplicitSPHSolver::multiplyHessian(float dt,
                                        const std::vector<float>& qX,
                                        const std::vector<float>& qY,
                                        const std::vector<float>& qZ,
                                        std::vector<float>& outX,
                                        std::vector<float>& outY,
                                        std::vector<float>& outZ) const {
    const float dt2 = dt * dt;
    const float dt4 = dt2 * dt2;
    const float kIVolDt4 = kI * restVolume * dt4;
    const float vScale = viscosity * dt;

    const int* __restrict__ pOffsets = adjOffsets.data();
    const Edge1* __restrict__ pE1 = edges1.data();
    const Edge2* __restrict__ pE2 = edges2.data();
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
    Q4W* __restrict__ pQ4W = q4wBuf.data();

    // Pack qX/Y/Z into compact 16-byte Q4W for 1-cache-line indirect neighbor loads
    for (int i = 0; i < numParticles; ++i) {
        pQ4W[i].x = pQX[i];
        pQ4W[i].y = pQY[i];
        pQ4W[i].z = pQZ[i];
        pQ4W[i].w = 0.0f;
    }

    // Pass 1: Gather D*q -> q4wBuf[i].w = kI * V0 * J_prev^2 * dt^4 * (D*q)_i
#ifdef __wasm_simd128__
    const v128_t maskXYZ = wasm_i32x4_make(-1, -1, -1, 0);
#endif
    for (int i = 0; i < numParticles; ++i) {
        const Q4W& qi = pQ4W[i];
        float c = pSelfDx[i] * qi.x + pSelfDy[i] * qi.y + pSelfDz[i] * qi.z;
        int begin = pOffsets[i];
        int end = pOffsets[i + 1];
#ifdef __wasm_simd128__
        v128_t accC = wasm_f32x4_splat(0.0f);
        for (int idx = begin; idx < end; ++idx) {
            v128_t e = wasm_v128_and(wasm_v128_load(&pE1[idx]), maskXYZ);
            v128_t qj = wasm_v128_load(&pQ4W[pE1[idx].j]);
            accC = wasm_f32x4_add(accC, wasm_f32x4_mul(e, qj));
        }
        c += sph_simd::hsum_f32x4(accC);
#else
        for (int idx = begin; idx < end; ++idx) {
            const Edge1& e1 = pE1[idx];
            const Q4W& qj = pQ4W[e1.j];
            c += e1.dx * qj.x + e1.dy * qj.y + e1.dz * qj.z;
        }
#endif
        float jp = pJPrev[i];
        pQ4W[i].w = kIVolDt4 * jp * jp * c;
    }

    // Pass 2: Gather-only Inertia + Wall + H_I + H_V (only 2 memory streams: Edge2 + Q4W[j])
    const bool hasVisc = (viscosity > 0.0f);
    for (int i = 0; i < numParticles; ++i) {
        const Q4W& qi = pQ4W[i];
        float hx = pWMX[i] * qi.x + qi.w * pSelfDx[i];
        float hy = pWMY[i] * qi.y + qi.w * pSelfDy[i];
        float hz = pWMZ[i] * qi.z + qi.w * pSelfDz[i];

        int begin = pOffsets[i];
        int end = pOffsets[i + 1];
#ifdef __wasm_simd128__
        const v128_t vQi = wasm_v128_load(&qi);
        v128_t accH = wasm_f32x4_splat(0.0f);
        if (hasVisc) {
            v128_t accV = wasm_f32x4_splat(0.0f);
            for (int idx = begin; idx < end; ++idx) {
                const Edge2& e2 = pE2[idx];
                v128_t dT = wasm_v128_and(wasm_v128_load(&e2.dtx), maskXYZ);
                v128_t qj = wasm_v128_load(&pQ4W[e2.j]);
                v128_t wj = wasm_i32x4_shuffle(qj, qj, 3, 3, 3, 3);
                accH = wasm_f32x4_add(accH, wasm_f32x4_mul(wj, dT));

                v128_t u = wasm_f32x4_sub(vQi, qj);
                v128_t va = wasm_v128_load(&e2.v0);
                v128_t vb = wasm_v128_load(&e2.v4);

                v128_t off1 = wasm_i32x4_shuffle(va, vb, 3, 3, 4, 6);
                v128_t u1 = wasm_i32x4_shuffle(u, u, 1, 0, 0, 3);
                v128_t off2 = wasm_i32x4_shuffle(vb, vb, 0, 1, 1, 2);
                v128_t u2 = wasm_i32x4_shuffle(u, u, 2, 2, 1, 3);

                v128_t term = wasm_f32x4_add(wasm_f32x4_mul(va, u),
                              wasm_f32x4_add(wasm_f32x4_mul(off1, u1),
                                             wasm_f32x4_mul(off2, u2)));
                accV = wasm_f32x4_add(accV, term);
            }
            alignas(16) float outH[4], outV[4];
            wasm_v128_store(outH, accH);
            wasm_v128_store(outV, accV);
            hx += outH[0] + vScale * outV[0];
            hy += outH[1] + vScale * outV[1];
            hz += outH[2] + vScale * outV[2];
        } else {
            for (int idx = begin; idx < end; ++idx) {
                const Edge2& e2 = pE2[idx];
                v128_t dT = wasm_v128_and(wasm_v128_load(&e2.dtx), maskXYZ);
                v128_t qj = wasm_v128_load(&pQ4W[e2.j]);
                v128_t wj = wasm_i32x4_shuffle(qj, qj, 3, 3, 3, 3);
                accH = wasm_f32x4_add(accH, wasm_f32x4_mul(wj, dT));
            }
            alignas(16) float outH[4];
            wasm_v128_store(outH, accH);
            hx += outH[0];
            hy += outH[1];
            hz += outH[2];
        }
#else
        if (hasVisc) {
            float vxSum = 0.0f, vySum = 0.0f, vzSum = 0.0f;
            for (int idx = begin; idx < end; ++idx) {
                const Edge2& e2 = pE2[idx];
                const Q4W& qj = pQ4W[e2.j];
                hx += qj.w * e2.dtx;
                hy += qj.w * e2.dty;
                hz += qj.w * e2.dtz;

                float ux = qi.x - qj.x;
                float uy = qi.y - qj.y;
                float uz = qi.z - qj.z;
                vxSum += e2.v0 * ux + e2.v3 * uy + e2.v4 * uz;
                vySum += e2.v3 * ux + e2.v1 * uy + e2.v5 * uz;
                vzSum += e2.v4 * ux + e2.v5 * uy + e2.v2 * uz;
            }
            hx += vScale * vxSum;
            hy += vScale * vySum;
            hz += vScale * vzSum;
        } else {
            for (int idx = begin; idx < end; ++idx) {
                const Edge2& e2 = pE2[idx];
                float wj = pQ4W[e2.j].w;
                hx += wj * e2.dtx;
                hy += wj * e2.dty;
                hz += wj * e2.dtz;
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
        const Q4W& qi = pQ4W[p.i];
        const Q4W& qj = pQ4W[p.j];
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

int ImplicitSPHSolver::solvePCG(float dt) {
    const float dt2 = dt * dt;
    const float repScale = kRep * spacing * dt2;
    const float repD2 = repDHat * repDHat;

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
            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];
            for (int idx = begin; idx < end; ++idx) {
                int j = edges1[idx].j;
                if (j <= i) continue;
                float rx = pxi - posX[j];
                float ry = pyi - posY[j];
                float rz = pzi - posZ[j];
                float r2 = rx * rx + ry * ry + rz * rz;
                if (r2 < repD2 && r2 > 1e-12f) {
                    float s = std::sqrt(repScale / r2);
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

void ImplicitSPHSolver::step(float dt, int substeps) {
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

        // Compute converged velocity gradient L_i = grad(v_i) from q4wBuf (dx_j) and update F_i
        const Q4W* __restrict__ pDx = q4wBuf.data();
        const Edge1* __restrict__ pE1 = edges1.data();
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
                const Edge1& e1 = pE1[idx];
                const Q4W& dxj = pDx[e1.j];
                L[0] += dxj.x * e1.dx; L[1] += dxj.x * e1.dy; L[2] += dxj.x * e1.dz;
                L[3] += dxj.y * e1.dx; L[4] += dxj.y * e1.dy; L[5] += dxj.y * e1.dz;
                L[6] += dxj.z * e1.dx; L[7] += dxj.z * e1.dy; L[8] += dxj.z * e1.dz;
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

void ImplicitSPHSolver::computeVolumeGrid(int nx, int ny, int nz, float radiusScale) {
    sph_volume::splatParticlesToVolumeGrid(
        numParticles,
        positions.data(),
        velocities.data(),
        jPrev.data(),
        nullptr,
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

void ImplicitSPHSolver::applyMouseForce(float ox, float oy, float oz,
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
