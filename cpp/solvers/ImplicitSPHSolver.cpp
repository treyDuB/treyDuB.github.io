#include "ImplicitSPHSolver.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr float kPi = 3.14159265359f;
} // namespace

ImplicitSPHSolver::ImplicitSPHSolver() {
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
}

void ImplicitSPHSolver::buildNeighborGraphAndPrecompute(float dt) {
    const float h = hbar;
    const float h2 = h * h;
    const float h3 = h2 * h;
    const float h4 = h2 * h2;
    const float h5 = h4 * h;
    const float sigma3 = 8.0f / (kPi * h3);
    const float gradCoeffA = 48.0f / (kPi * h5);   // For q <= 0.5: (3q - 2) * x_ij
    const float gradCoeffB = -48.0f / (kPi * h4);  // For 0.5 < q < 1: (1 - q)^2 / r * x_ij

    // Bounded 3D spatial grid covering the tank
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

    // Pass 1: Build neighbor adjacency list and compute Spiky density rho_i^n
    adjOffsets[0] = 0;
    adjIds.clear();
    adjIds.reserve(numParticles * 40);

    for (int i = 0; i < numParticles; ++i) {
        float xi = xPrev[i * 3 + 0];
        float yi = xPrev[i * 3 + 1];
        float zi = xPrev[i * 3 + 2];

        // Self-contribution at q = 0: W_cubic(0) = 8 / (pi * h^3)
        float rho = mass * sigma3;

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

                        if (r2 < h2 && r2 > 1e-12f) {
                            float q = std::sqrt(r2) / h;
                            float w = 0.0f;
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

        adjOffsets[i + 1] = static_cast<int>(adjIds.size());
        // Clamp density below at restDensity to prevent negative-pressure surface tension & clumping
        densities[i] = std::max(rho, restDensity);
        jPrev[i] = restDensity / densities[i]; // <= 1.0
    }

    // Pass 2: Precompute divergence gradient d_ij, d_ii, and symmetric 3x3 viscosity matrix V_ij
    const int numPairs = static_cast<int>(adjIds.size());
    adjD.resize(numPairs * 3);
    adjV.resize(numPairs * 6);
    const float epsV = 0.01f * h2;

    for (int i = 0; i < numParticles; ++i) {
        float xi = xPrev[i * 3 + 0];
        float yi = xPrev[i * 3 + 1];
        float zi = xPrev[i * 3 + 2];

        float diiX = 0.0f, diiY = 0.0f, diiZ = 0.0f;
        int begin = adjOffsets[i];
        int end = adjOffsets[i + 1];

        for (int idx = begin; idx < end; ++idx) {
            int j = adjIds[idx];
            float rx = xi - xPrev[j * 3 + 0];
            float ry = yi - xPrev[j * 3 + 1];
            float rz = zi - xPrev[j * 3 + 2];
            float r2 = rx * rx + ry * ry + rz * rz;
            float r = std::sqrt(r2);
            float q = r / h;

            // grad_i W_cubic = gScale * x_ij (with gScale <= 0)
            float gScale = 0.0f;
            if (q <= 0.5f) {
                gScale = gradCoeffA * (3.0f * q - 2.0f);
            } else {
                float oneMinusQ = 1.0f - q;
                gScale = gradCoeffB * (oneMinusQ * oneMinusQ) / r;
            }
            float gWx = gScale * rx;
            float gWy = gScale * ry;
            float gWz = gScale * rz;

            // d_ij = (m_j / (dt * rho_j^n)) * grad_i W_ij
            float dScale = mass / (dt * densities[j]);
            float dxVal = dScale * gWx;
            float dyVal = dScale * gWy;
            float dzVal = dScale * gWz;

            adjD[idx * 3 + 0] = dxVal;
            adjD[idx * 3 + 1] = dyVal;
            adjD[idx * 3 + 2] = dzVal;

            diiX -= dxVal;
            diiY -= dyVal;
            diiZ -= dzVal;

            // V_ij = 4*(d+2) * (m_i*m_j / (rho_i + rho_j)) * (-grad_i W_ij) * (x_ij)^T / (||x_ij||^2 + 0.01 * h^2)
            // For d = 3, 4*(d+2) = 20, and -grad_i W_ij = (-gScale) * x_ij (positive scalar * x_ij)
            float vCoeff = 20.0f * (mass * mass / (densities[i] + densities[j])) * (-gScale) / (r2 + epsV);
            adjV[idx * 6 + 0] = vCoeff * rx * rx; // xx
            adjV[idx * 6 + 1] = vCoeff * ry * ry; // yy
            adjV[idx * 6 + 2] = vCoeff * rz * rz; // zz
            adjV[idx * 6 + 3] = vCoeff * rx * ry; // xy
            adjV[idx * 6 + 4] = vCoeff * rx * rz; // xz
            adjV[idx * 6 + 5] = vCoeff * ry * rz; // yz
        }

        selfD[i * 3 + 0] = diiX;
        selfD[i * 3 + 1] = diiY;
        selfD[i * 3 + 2] = diiZ;
    }
}

float ImplicitSPHSolver::evaluateEnergyAndGrad(float dt, bool computeGrad, const std::vector<float>& x, std::vector<float>& outGrad) {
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

            // Lower wall: d = x - (-B) = x + B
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

            // Upper wall: d = B - x
            float dHigh = bounds[a] - x[k];
            if (dHigh <= 0.0f) {
                return std::numeric_limits<float>::infinity();
            }
            if (dHigh < wallDHat) {
                float u = dHigh - wallDHat;
                float logRatio = std::log(dHigh / wallDHat);
                energy += -wallKappa * u * u * logRatio;
                if (computeGrad) {
                    // ddHigh / dx = -1
                    outGrad[k] -= -wallKappa * (2.0f * u * logRatio + (u * u) / dHigh);
                }
            }
        }
    }

    // 2. Incompressibility potential dt^2 * P_I(x), clamped to compression (J_i < 1)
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

        if (Ji < 1.0f) {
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
    }

    // 3. Implicit viscosity potential dt^2 * P_V(x) = 0.25 * nu * dt * sum_{i,j} (dx_i - dx_j)^T V_ij (dx_i - dx_j)
    if (viscosity > 0.0f) {
        const float vEnergyScale = 0.25f * viscosity * dt;
        const float vGradScale = viscosity * dt;

        for (int i = 0; i < numParticles; ++i) {
            float dxi = x[i * 3 + 0] - xPrev[i * 3 + 0];
            float dyi = x[i * 3 + 1] - xPrev[i * 3 + 1];
            float dzi = x[i * 3 + 2] - xPrev[i * 3 + 2];

            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];
            for (int idx = begin; idx < end; ++idx) {
                int j = adjIds[idx];
                float ux = dxi - (x[j * 3 + 0] - xPrev[j * 3 + 0]);
                float uy = dyi - (x[j * 3 + 1] - xPrev[j * 3 + 1]);
                float uz = dzi - (x[j * 3 + 2] - xPrev[j * 3 + 2]);

                const float* V = &adjV[idx * 6];
                float vux = V[0] * ux + V[3] * uy + V[4] * uz;
                float vuy = V[3] * ux + V[1] * uy + V[5] * uz;
                float vuz = V[4] * ux + V[5] * uy + V[2] * uz;

                energy += vEnergyScale * (ux * vux + uy * vuy + uz * vuz);
                if (computeGrad) {
                    outGrad[i * 3 + 0] += vGradScale * vux;
                    outGrad[i * 3 + 1] += vGradScale * vuy;
                    outGrad[i * 3 + 2] += vGradScale * vuz;
                }
            }
        }
    }

    return energy;
}

void ImplicitSPHSolver::multiplyHessian(float dt, const std::vector<float>& q, std::vector<float>& outHq) const {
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

    // 2. Incompressibility Hessian dt^2 * H_I * q (only active when jCurr[i] < 1.0)
    for (int i = 0; i < numParticles; ++i) {
        if (jCurr[i] >= 1.0f) continue;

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

    // 3. Viscosity Hessian dt^2 * H_V * q
    if (viscosity > 0.0f) {
        const float vScale = viscosity * dt;
        for (int i = 0; i < numParticles; ++i) {
            float qxi = q[i * 3 + 0];
            float qyi = q[i * 3 + 1];
            float qzi = q[i * 3 + 2];

            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];
            for (int idx = begin; idx < end; ++idx) {
                int j = adjIds[idx];
                float ux = qxi - q[j * 3 + 0];
                float uy = qyi - q[j * 3 + 1];
                float uz = qzi - q[j * 3 + 2];

                const float* V = &adjV[idx * 6];
                outHq[i * 3 + 0] += vScale * (V[0] * ux + V[3] * uy + V[4] * uz);
                outHq[i * 3 + 1] += vScale * (V[3] * ux + V[1] * uy + V[5] * uz);
                outHq[i * 3 + 2] += vScale * (V[4] * ux + V[5] * uy + V[2] * uz);
            }
        }
    }
}

int ImplicitSPHSolver::solvePCG(float dt) {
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
        if (jCurr[i] < 1.0f) {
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
            const float vScale = viscosity * dt;
            int begin = adjOffsets[i];
            int end = adjOffsets[i + 1];
            for (int idx = begin; idx < end; ++idx) {
                const float* V = &adjV[idx * 6];
                diagH[i * 3 + 0] += vScale * V[0];
                diagH[i * 3 + 1] += vScale * V[1];
                diagH[i * 3 + 2] += vScale * V[2];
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

void ImplicitSPHSolver::step(float dt, int substeps) {
    float subDt = dt / static_cast<float>(std::max(1, substeps));
    const float bounds[3] = { boundsHalfX, boundsHalfY, boundsHalfZ };
    const float eps = 5e-3f;
    const int maxNewtonIters = 5;

    for (int s = 0; s < std::max(1, substeps); ++s) {
        // Store x^n and compute predictive position x_hat = x^n + h*v^n + h^2 * g
        xPrev = positions;
        for (int i = 0; i < numParticles; ++i) {
            // Keep strictly interior in case external interaction pushed a particle near wall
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

        // Precompute neighbor graph, Spiky density, d_ij, and V_ij at x^n
        buildNeighborGraphAndPrecompute(subDt);

        // Newton optimization loop
        for (int it = 0; it < maxNewtonIters; ++it) {
            float e0 = evaluateEnergyAndGrad(subDt, true, positions, grad);
            solvePCG(subDt);

            // Compute directional derivative g^T p and max wall-safe step alphaMax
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

        // Update velocity: v^{n+1} = (x^{n+1} - x^n) / h
        float invDt = 1.0f / subDt;
        for (int k = 0; k < numParticles * 3; ++k) {
            velocities[k] = (positions[k] - xPrev[k]) * invDt;
        }
    }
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
