#include "SPHFluidSolver.h"
#include <cmath>
#include <algorithm>

SPHFluidSolver::SPHFluidSolver() {
    int nx = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int ny = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int nz = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));

    numParticles = nx * ny * nz;
    mass = restDensity * spacing * spacing * spacing;

    positions.assign(numParticles * 3, 0.0f);
    velocities.assign(numParticles * 3, 0.0f);
    forces.assign(numParticles * 3, 0.0f);
    densities.assign(numParticles, 0.0f);
    pressures.assign(numParticles, 0.0f);

    resetDamBreak();
}

void SPHFluidSolver::resetDamBreak() {
    int nx = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int ny = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int nz = std::max(1, static_cast<int>(std::floor(0.5f / spacing)));
    int idx = 0;

    for (int y = 0; y < ny && idx < numParticles; ++y) {
        for (int x = 0; x < nx && idx < numParticles; ++x) {
            for (int z = 0; z < nz && idx < numParticles; ++z) {
                positions[idx * 3 + 0] = -boundsHalfX + (x + 0.5f) * spacing;
                positions[idx * 3 + 1] = 0.0f + (y + 0.5f) * spacing; // Midair 0.5x0.5x0.5 box
                positions[idx * 3 + 2] = -boundsHalfZ + (z + 0.5f) * spacing;

                velocities[idx * 3 + 0] = 0.0f;
                velocities[idx * 3 + 1] = 0.0f;
                velocities[idx * 3 + 2] = 0.0f;
                ++idx;
            }
        }
    }
}

void SPHFluidSolver::step(float dt, int substeps) {
    const float PI = 3.14159265359f;
    const float h2 = h * h;
    const float h6 = h2 * h2 * h2;
    const float h9 = h6 * h2 * h;

    // Precomputed kernel normalization constants
    const float poly6Factor = 315.0f / (64.0f * PI * h9);
    const float spikyGradFactor = -45.0f / (PI * h6);
    const float viscLapFactor = 45.0f / (PI * h6);

    float subDt = dt / static_cast<float>(substeps);

    for (int s = 0; s < substeps; ++s) {
        // 1. Compute Density & Pressure (Poly6 Kernel)
        for (int i = 0; i < numParticles; ++i) {
            float rho = 0.0f;
            float xi = positions[i * 3 + 0];
            float yi = positions[i * 3 + 1];
            float zi = positions[i * 3 + 2];

            for (int j = 0; j < numParticles; ++j) {
                float dx = xi - positions[j * 3 + 0];
                float dy = yi - positions[j * 3 + 1];
                float dz = zi - positions[j * 3 + 2];
                float r2 = dx * dx + dy * dy + dz * dz;

                if (r2 < h2) {
                    float diff = h2 - r2;
                    rho += mass * poly6Factor * diff * diff * diff;
                }
            }
            densities[i] = std::max(rho, restDensity);
            pressures[i] = gasConstant * (densities[i] - restDensity);
        }

        // 2. Compute Pressure (Spiky) & Viscosity Forces
        for (int i = 0; i < numParticles; ++i) {
            float fx = 0.0f, fy = 0.0f, fz = 0.0f;
            float xi = positions[i * 3 + 0];
            float yi = positions[i * 3 + 1];
            float zi = positions[i * 3 + 2];

            for (int j = 0; j < numParticles; ++j) {
                if (i == j) continue;

                float dx = xi - positions[j * 3 + 0];
                float dy = yi - positions[j * 3 + 1];
                float dz = zi - positions[j * 3 + 2];
                float r2 = dx * dx + dy * dy + dz * dz;

                if (r2 < h2 && r2 > 1e-8f) {
                    float r = std::sqrt(r2);
                    float hr = h - r;

                    // Symmetric pressure force
                    float pTerm = -mass * (pressures[i] + pressures[j]) / (2.0f * densities[j])
                                  * spikyGradFactor * hr * hr / r;
                    fx += pTerm * dx;
                    fy += pTerm * dy;
                    fz += pTerm * dz;

                    // Viscosity force
                    float vTerm = viscosity * mass / densities[j] * viscLapFactor * hr;
                    fx += vTerm * (velocities[j * 3 + 0] - velocities[i * 3 + 0]);
                    fy += vTerm * (velocities[j * 3 + 1] - velocities[i * 3 + 1]);
                    fz += vTerm * (velocities[j * 3 + 2] - velocities[i * 3 + 2]);
                }
            }

            // Add external gravity force
            forces[i * 3 + 0] = fx;
            forces[i * 3 + 1] = fy + densities[i] * gravityY;
            forces[i * 3 + 2] = fz;
        }

        // 3. Symplectic Euler Integration & Tank Boundary Collisions
        const float damping = -0.4f;
        const float bounds[3] = { boundsHalfX, boundsHalfY, boundsHalfZ };
        for (int i = 0; i < numParticles; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                int idx = i * 3 + axis;
                velocities[idx] += subDt * (forces[idx] / densities[i]);
                positions[idx] += subDt * velocities[idx];

                if (positions[idx] < -bounds[axis]) {
                    positions[idx] = -bounds[axis];
                    velocities[idx] *= damping;
                } else if (positions[idx] > bounds[axis]) {
                    positions[idx] = bounds[axis];
                    velocities[idx] *= damping;
                }
            }
        }
    }
}

void SPHFluidSolver::applyMouseForce(float ox, float oy, float oz,
                                     float dx, float dy, float dz,
                                     float vx, float vy, float vz) {
    float radius = h * 2.2f;
    float r2Max = radius * radius;

    for (int i = 0; i < numParticles; ++i) {
        float px = positions[i * 3 + 0] - ox;
        float py = positions[i * 3 + 1] - oy;
        float pz = positions[i * 3 + 2] - oz;

        // Closest point on mouse ray (ox, oy, oz) + t * (dx, dy, dz)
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
