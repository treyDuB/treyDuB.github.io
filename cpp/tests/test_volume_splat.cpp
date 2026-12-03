#include "../solvers/VolumeSplatter.h"
#include "../solvers/AdaptiveMLSSPHSolver.h"
#include "../solvers/ImplicitSPHSolver.h"
#include "../solvers/SPHFluidSolver.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

float halfToFloat(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;

    uint32_t fBits = 0;
    if (exp == 0) {
        if (mant == 0) {
            fBits = sign;
        } else {
            int shift = 0;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                ++shift;
            }
            mant &= 0x03FFu;
            fBits = sign | (static_cast<uint32_t>(127 - 15 + 1 - shift) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fBits = sign | 0x7F800000u | (mant << 13);
    } else {
        fBits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &fBits, sizeof(out));
    return out;
}

void testHalfConversion() {
    const float cases[] = { 0.0f, 1.0f, -0.25f, 0.5f, 2.75f, 0.001f };
    for (float v : cases) {
        float decoded = halfToFloat(sph_volume::floatToHalf(v));
        assert(std::isfinite(decoded));
        assert(std::abs(decoded - v) <= std::max(1e-3f, std::abs(v) * 2e-3f));
    }
    std::cout << "[PASS] floatToHalf roundtrip\n";
}

void testDeformationUpdateAndBounds() {
    float F[9], invF[9];
    sph_volume::setIdentity3x3(F);
    sph_volume::setIdentity3x3(invF);

    // Pure shear + stretch velocity gradient
    float L[9] = {
        4.0f,  12.0f, 0.0f,
        0.0f, -4.0f,  0.0f,
        0.0f,  0.0f,  0.0f
    };

    float foam = 0.0f;
    for (int step = 0; step < 100; ++step) {
        sph_volume::updateDeformationFromVelGrad(L, 0.016f, 1.0f, 0.05f, F, invF, foam);
    }

    // Verify foam is positive and matches expected strain + vorticity
    assert(std::isfinite(foam) && foam > 8.0f);

    // Verify F * invF == I
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            float prod = F[r * 3 + 0] * invF[0 * 3 + c]
                       + F[r * 3 + 1] * invF[1 * 3 + c]
                       + F[r * 3 + 2] * invF[2 * 3 + c];
            float expected = (r == c) ? 1.0f : 0.0f;
            assert(std::abs(prod - expected) < 1e-3f);
        }
    }

    // Verify principal stretches stay bounded in [0.45, 2.0]
    float bSym[6] = {
        F[0]*F[0] + F[1]*F[1] + F[2]*F[2],
        F[3]*F[3] + F[4]*F[4] + F[5]*F[5],
        F[6]*F[6] + F[7]*F[7] + F[8]*F[8],
        F[0]*F[3] + F[1]*F[4] + F[2]*F[5],
        F[0]*F[6] + F[1]*F[7] + F[2]*F[8],
        F[3]*F[6] + F[4]*F[7] + F[5]*F[8]
    };
    float evals[3], U[3][3];
    sph_volume::jacobiEigenSym3x3(bSym, evals, U);
    for (int k = 0; k < 3; ++k) {
        float sig = std::sqrt(evals[k]);
        assert(sig >= 0.44f && sig <= 2.01f);
    }
    std::cout << "[PASS] updateDeformationFromVelGrad clamping and inverse\n";
}

void testAnisotropicSplatMassConservation() {
    float pos[3] = { 0.0f, 0.0f, 0.0f };
    float vel[3] = { 1.5f, 0.0f, 0.0f };
    float jVal[1] = { 0.9f };
    float foam[1] = { 2.0f };
    float F[9] = {
        1.6f, 0.0f, 0.0f,
        0.0f, 0.625f, 0.0f,
        0.0f, 0.0f, 1.0f
    };
    float invF[9];
    assert(sph_volume::invert3x3(F, invF));

    const float restVol = 0.05f * 0.05f * 0.05f;
    const int nx = 48, ny = 48, nz = 24;
    sph_volume::VolumeGrid grid;
    sph_volume::splatParticlesToVolumeGrid(
        1, pos, vel, jVal, nullptr, 0.10f, F, invF, foam,
        restVol, -0.5f, 0.5f, 0.5f, 0.25f, nx, ny, nz, 1.35f, grid
    );

    const float dV = (1.0f / nx) * (1.0f / ny) * (0.5f / nz);
    double integral = 0.0;
    float maxRho = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(nx) * ny * nz; ++i) {
        float r = halfToFloat(grid.rgba16f[i * 4 + 0]);
        float g = halfToFloat(grid.rgba16f[i * 4 + 1]);
        float b = halfToFloat(grid.rgba16f[i * 4 + 2]);
        float a = halfToFloat(grid.rgba16f[i * 4 + 3]);
        assert(std::isfinite(r) && std::isfinite(g) && std::isfinite(b) && std::isfinite(a));
        integral += static_cast<double>(r) * dV;
        maxRho = std::max(maxRho, r);
        if (r > 0.01f) {
            assert(std::abs(a - 1.5f) < 0.05f);
            assert(std::abs(b - 0.1f) < 0.02f);
        }
    }
    assert(maxRho > 0.05f);
    assert(std::abs(integral - restVol) < restVol * 0.05);

    std::vector<float> descriptors;
    sph_volume::packGPUSplatDescriptors(
        1, pos, vel, jVal, nullptr, 0.10f, F, invF, foam, restVol, 1.35f, descriptors
    );
    assert(descriptors.size() == 20u);
    assert(std::abs(descriptors[0] - 0.0f) < 1e-6f);
    assert(std::abs(descriptors[3] - 0.135f) < 1e-6f);
    assert(std::abs(descriptors[16] - 0.135f * 1.6f) < 1e-5f);
    assert(std::abs(descriptors[17] - 0.135f * 0.625f) < 1e-5f);
    assert(std::abs(descriptors[18] - 0.135f * 1.0f) < 1e-5f);
    assert(descriptors[7] > 0.0f);
    assert(std::abs(descriptors[11] - (2.0f + 0.5f * 1.5f)) < 1e-5f);

    std::cout << "[PASS] anisotropic splat mass conservation (integral=" << integral
              << ", expected=" << restVol << ")\n";
}

template <typename SolverT>
void testSolverStepsAndSplat(const char* name) {
    SolverT solver;
    for (int frame = 0; frame < 8; ++frame) {
        solver.step(0.016f, 1);
    }
    solver.computeVolumeGrid(48, 48, 24, 1.35f);
    assert(solver.volumeGrid.rgba16f.size() == 48u * 48u * 24u * 4u);

    float maxRho = 0.0f;
    for (size_t i = 0; i < 48u * 48u * 24u; ++i) {
        float r = halfToFloat(solver.volumeGrid.rgba16f[i * 4 + 0]);
        assert(std::isfinite(r) && r >= 0.0f);
        maxRho = std::max(maxRho, r);
    }
    assert(maxRho > 0.5f && maxRho < 3.0f);

    solver.resetDamBreak();
    for (int i = 0; i < solver.getParticleCount(); ++i) {
        assert(solver.defGrad[i * 9 + 0] == 1.0f);
        assert(solver.defGrad[i * 9 + 4] == 1.0f);
        assert(solver.defGrad[i * 9 + 8] == 1.0f);
    }
    std::cout << "[PASS] " << name << " step + splat + reset (maxRho=" << maxRho << ")\n";
}

template <typename SolverT>
void testWaveWallMotionAndBounds(const char* name) {
    SolverT solver;
    solver.setWaveWall(true, 1.0f, 0.24f); // Oscillates in [0.38, 0.62] around 0.5

    float minWallX = 1.0f;
    float maxWallX = -1.0f;
    const float dt = 0.01f; // 100 steps = 1.0 second = 1 full cycle at 1 Hz
    for (int step = 0; step < 100; ++step) {
        solver.step(dt, 1);
        float rx = solver.getRightWallX();
        minWallX = std::min(minWallX, rx);
        maxWallX = std::max(maxWallX, rx);

        for (int i = 0; i < solver.getParticleCount(); ++i) {
            float px = solver.positions[i * 3 + 0];
            float py = solver.positions[i * 3 + 1];
            float pz = solver.positions[i * 3 + 2];
            assert(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz));
            assert(px >= -solver.boundsHalfX - 1e-4f && px <= rx + 1e-4f);
        }
    }
    assert(maxWallX > 0.61f && maxWallX <= 0.621f);
    assert(minWallX < 0.39f && minWallX >= 0.379f);

    // Advance into outward half-cycle (0.15s -> x > 0.5), then disable and verify it stops at 0.5
    for (int step = 0; step < 15; ++step) {
        solver.step(dt, 1);
    }
    assert(solver.getRightWallX() > 0.55f);
    solver.setWaveWall(false, 1.0f, 0.24f);
    for (int step = 0; step < 60; ++step) {
        solver.step(dt, 1);
    }
    assert(std::abs(solver.getRightWallX() - 0.5f) < 1e-5f);

    solver.computeVolumeGrid(48, 48, 24, 1.35f);
    solver.resetDamBreak();
    assert(solver.getRightWallX() == 0.5f);
    std::cout << "[PASS] " << name << " waveWall (minX=" << minWallX << ", maxX=" << maxWallX << ")\n";
}

} // namespace

int main() {
    testHalfConversion();
    testDeformationUpdateAndBounds();
    testAnisotropicSplatMassConservation();
    testSolverStepsAndSplat<AdaptiveMLSSPHSolver>("AdaptiveMLSSPHSolver");
    testSolverStepsAndSplat<ImplicitSPHSolver>("ImplicitSPHSolver");
    testSolverStepsAndSplat<SPHFluidSolver>("SPHFluidSolver");
    testWaveWallMotionAndBounds<AdaptiveMLSSPHSolver>("AdaptiveMLSSPHSolver");
    testWaveWallMotionAndBounds<ImplicitSPHSolver>("ImplicitSPHSolver");
    testWaveWallMotionAndBounds<SPHFluidSolver>("SPHFluidSolver");
    return 0;
}
