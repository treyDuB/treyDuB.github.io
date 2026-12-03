#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace sph_volume {

constexpr float kPi = 3.14159265359f;
// 3D normalization for W(q) = (1 - q^2)^3 on ||q|| <= 1: 315 / (64 * pi)
constexpr float kPoly6Norm = 315.0f / (64.0f * kPi);

inline uint16_t floatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }

    int newExp = static_cast<int>(exp) - 127 + 15;
    if (newExp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (newExp <= 0) {
        if (newExp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - newExp);
        uint32_t halfMant = mant >> shift;
        uint32_t roundBit = (mant >> (shift - 1)) & 1u;
        return static_cast<uint16_t>(sign | (halfMant + roundBit));
    }

    uint32_t halfExp = static_cast<uint32_t>(newExp) << 10;
    uint32_t halfMant = mant >> 13;
    uint32_t roundBit = (mant >> 12) & 1u;
    return static_cast<uint16_t>(sign | halfExp | (halfMant + roundBit));
}

inline void setIdentity3x3(float* m) {
    m[0] = 1.0f; m[1] = 0.0f; m[2] = 0.0f;
    m[3] = 0.0f; m[4] = 1.0f; m[5] = 0.0f;
    m[6] = 0.0f; m[7] = 0.0f; m[8] = 1.0f;
}

inline void initDeformationBuffers(int numParticles,
                                   std::vector<float>& defGrad,
                                   std::vector<float>& invDefGrad,
                                   std::vector<float>& foamAttr) {
    defGrad.resize(static_cast<size_t>(numParticles) * 9);
    invDefGrad.resize(static_cast<size_t>(numParticles) * 9);
    foamAttr.assign(static_cast<size_t>(numParticles), 0.0f);
    for (int i = 0; i < numParticles; ++i) {
        setIdentity3x3(&defGrad[static_cast<size_t>(i) * 9]);
        setIdentity3x3(&invDefGrad[static_cast<size_t>(i) * 9]);
    }
}

inline bool invert3x3(const float* m, float* invOut) {
    float c00 = m[4] * m[8] - m[5] * m[7];
    float c01 = m[5] * m[6] - m[3] * m[8];
    float c02 = m[3] * m[7] - m[4] * m[6];

    float det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (!std::isfinite(det) || std::abs(det) < 1e-6f) {
        return false;
    }

    float invDet = 1.0f / det;
    invOut[0] = c00 * invDet;
    invOut[1] = (m[2] * m[7] - m[1] * m[8]) * invDet;
    invOut[2] = (m[1] * m[5] - m[2] * m[4]) * invDet;

    invOut[3] = c01 * invDet;
    invOut[4] = (m[0] * m[8] - m[2] * m[6]) * invDet;
    invOut[5] = (m[2] * m[3] - m[0] * m[5]) * invDet;

    invOut[6] = c02 * invDet;
    invOut[7] = (m[1] * m[6] - m[0] * m[7]) * invDet;
    invOut[8] = (m[0] * m[4] - m[1] * m[3]) * invDet;
    return true;
}

// 4-sweep cyclic Jacobi eigendecomposition of symmetric 3x3 matrix B = V * diag(lambda) * V^T
inline void jacobiEigenSym3x3(const float bIn[6], float evals[3], float V[3][3]) {
    float A[3][3] = {
        { bIn[0], bIn[3], bIn[4] },
        { bIn[3], bIn[1], bIn[5] },
        { bIn[4], bIn[5], bIn[2] }
    };
    V[0][0] = 1.0f; V[0][1] = 0.0f; V[0][2] = 0.0f;
    V[1][0] = 0.0f; V[1][1] = 1.0f; V[1][2] = 0.0f;
    V[2][0] = 0.0f; V[2][1] = 0.0f; V[2][2] = 1.0f;

    constexpr int pairs[3][2] = { { 0, 1 }, { 0, 2 }, { 1, 2 } };
    for (int sweep = 0; sweep < 4; ++sweep) {
        for (int k = 0; k < 3; ++k) {
            int p = pairs[k][0];
            int q = pairs[k][1];
            float apq = A[p][q];
            if (std::abs(apq) < 1e-8f) continue;

            float tau = (A[q][q] - A[p][p]) / (2.0f * apq);
            float t = (tau >= 0.0f)
                ? (1.0f / (tau + std::sqrt(1.0f + tau * tau)))
                : (-1.0f / (-tau + std::sqrt(1.0f + tau * tau)));
            float c = 1.0f / std::sqrt(1.0f + t * t);
            float s = t * c;

            float app = A[p][p];
            float aqq = A[q][q];
            A[p][p] = app - t * apq;
            A[q][q] = aqq + t * apq;
            A[p][q] = 0.0f;
            A[q][p] = 0.0f;

            int r = 3 - p - q;
            float arp = A[r][p];
            float arq = A[r][q];
            A[r][p] = c * arp - s * arq;
            A[p][r] = A[r][p];
            A[r][q] = s * arp + c * arq;
            A[q][r] = A[r][q];

            for (int row = 0; row < 3; ++row) {
                float vrp = V[row][p];
                float vrq = V[row][q];
                V[row][p] = c * vrp - s * vrq;
                V[row][q] = s * vrp + c * vrq;
            }
        }
    }

    evals[0] = A[0][0];
    evals[1] = A[1][1];
    evals[2] = A[2][2];
}

/**
 * Updates per-particle deformation gradient F_i from velocity gradient L = grad(v_i),
 * regularizing singular values via symmetric left Cauchy-Green B = F_raw * F_raw^T
 * with [0.45, 2.0] stretch clamping and fluid relaxation toward J_i^(1/3) * I.
 */
inline void updateDeformationFromVelGrad(const float L[9],
                                         float dt,
                                         float jCurr,
                                         float relaxRate,
                                         float* F,
                                         float* invF,
                                         float& outFoamAttr) {
    // Symmetric strain-rate Frobenius norm + vorticity magnitude for aeration/foam
    float d00 = L[0], d11 = L[4], d22 = L[8];
    float d01 = 0.5f * (L[1] + L[3]);
    float d02 = 0.5f * (L[2] + L[6]);
    float d12 = 0.5f * (L[5] + L[7]);
    float strainNorm = std::sqrt(d00 * d00 + d11 * d11 + d22 * d22
                                 + 2.0f * (d01 * d01 + d02 * d02 + d12 * d12));

    float wx = L[7] - L[5];
    float wy = L[2] - L[6];
    float wz = L[3] - L[1];
    float vortMag = std::sqrt(wx * wx + wy * wy + wz * wz);
    outFoamAttr = strainNorm + 0.6f * vortMag;

    // F_raw = (I + dt * L) * F
    float A[9] = {
        1.0f + dt * L[0], dt * L[1],        dt * L[2],
        dt * L[3],        1.0f + dt * L[4], dt * L[5],
        dt * L[6],        dt * L[7],        1.0f + dt * L[8]
    };

    float Fraw[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            Fraw[r * 3 + c] = A[r * 3 + 0] * F[0 * 3 + c]
                            + A[r * 3 + 1] * F[1 * 3 + c]
                            + A[r * 3 + 2] * F[2 * 3 + c];
        }
    }

    // B = F_raw * F_raw^T (symmetric: [b00, b11, b22, b01, b02, b12])
    float bSym[6] = {
        Fraw[0] * Fraw[0] + Fraw[1] * Fraw[1] + Fraw[2] * Fraw[2],
        Fraw[3] * Fraw[3] + Fraw[4] * Fraw[4] + Fraw[5] * Fraw[5],
        Fraw[6] * Fraw[6] + Fraw[7] * Fraw[7] + Fraw[8] * Fraw[8],
        Fraw[0] * Fraw[3] + Fraw[1] * Fraw[4] + Fraw[2] * Fraw[5],
        Fraw[0] * Fraw[6] + Fraw[1] * Fraw[7] + Fraw[2] * Fraw[8],
        Fraw[3] * Fraw[6] + Fraw[4] * Fraw[7] + Fraw[5] * Fraw[8]
    };

    float evals[3];
    float U[3][3];
    jacobiEigenSym3x3(bSym, evals, U);

    // Frame-rate-independent relaxation toward target isotropic stretch J^(1/3)
    float relaxClamped = std::max(0.0f, relaxRate);
    float alpha = 1.0f - std::exp(-relaxClamped * 60.0f * dt);
    float targetIso = std::cbrt(std::clamp(jCurr, 0.4f, 1.8f));

    constexpr float kSigmaMin = 0.45f;
    constexpr float kSigmaMax = 2.0f;

    float scaleRatio[3];
    for (int k = 0; k < 3; ++k) {
        float sig = std::sqrt(std::max(evals[k], 1e-8f));
        float sigNew = std::clamp(sig, kSigmaMin, kSigmaMax);
        sigNew = sigNew + alpha * (targetIso - sigNew);
        scaleRatio[k] = sigNew / sig;
    }

    // Left stretch adjustment S_adj = U * diag(scaleRatio) * U^T; F_new = S_adj * F_raw
    float Sadj[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            Sadj[r * 3 + c] = U[r][0] * scaleRatio[0] * U[c][0]
                            + U[r][1] * scaleRatio[1] * U[c][1]
                            + U[r][2] * scaleRatio[2] * U[c][2];
        }
    }

    float Fnew[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            Fnew[r * 3 + c] = Sadj[r * 3 + 0] * Fraw[0 * 3 + c]
                            + Sadj[r * 3 + 1] * Fraw[1 * 3 + c]
                            + Sadj[r * 3 + 2] * Fraw[2 * 3 + c];
        }
    }

    if (!invert3x3(Fnew, invF)) {
        setIdentity3x3(F);
        setIdentity3x3(invF);
        return;
    }

    for (int k = 0; k < 9; ++k) {
        F[k] = Fnew[k];
    }
}

struct VolumeGrid {
    int nx = 0;
    int ny = 0;
    int nz = 0;
    std::vector<float> accumR;
    std::vector<float> accumG;
    std::vector<float> accumB;
    std::vector<float> accumA;
    std::vector<uint16_t> rgba16f;

    void resize(int inNx, int inNy, int inNz) {
        if (nx == inNx && ny == inNy && nz == inNz) return;
        nx = std::max(1, inNx);
        ny = std::max(1, inNy);
        nz = std::max(1, inNz);
        size_t total = static_cast<size_t>(nx) * ny * nz;
        // +4 tail padding allows safe unmasked 4-wide SIMD load/store on row boundaries
        accumR.assign(total + 4, 0.0f);
        accumG.assign(total + 4, 0.0f);
        accumB.assign(total + 4, 0.0f);
        accumA.assign(total + 4, 0.0f);
        rgba16f.assign(total * 4, 0);
    }
};

struct ParticleSplatParams {
    float px, py, pz, hi;
    float ex, ey, ez;
    float m00, m01, m02;
    float m10, m11, m12;
    float m20, m21, m22;
    float weightScale;
    float valG;
    float valB;
    float valA;
};

inline ParticleSplatParams computeParticleSplatParams(int i,
                                                    const float* positions,
                                                    const float* velocities,
                                                    const float* jValues,
                                                    const float* hPerParticle,
                                                    float fixedH,
                                                    const float* defGrad,
                                                    const float* invDefGrad,
                                                    const float* foamAttr,
                                                    float restVolume,
                                                    float clampedScale) {
    ParticleSplatParams out{};
    out.px = positions[i * 3 + 0];
    out.py = positions[i * 3 + 1];
    out.pz = positions[i * 3 + 2];

    const float vx = velocities[i * 3 + 0];
    const float vy = velocities[i * 3 + 1];
    const float vz = velocities[i * 3 + 2];
    const float speed = std::sqrt(vx * vx + vy * vy + vz * vz);

    out.hi = ((hPerParticle != nullptr) ? hPerParticle[i] : fixedH) * clampedScale;
    const float invHi = 1.0f / out.hi;

    const float* F = &defGrad[static_cast<size_t>(i) * 9];
    const float* invF = &invDefGrad[static_cast<size_t>(i) * 9];

    // Exact tight world-space half-extents of ellipsoid ||F^-1 r|| <= h_i:
    // max |r_a| = h_i * ||row_a(F)||_2
    out.ex = out.hi * std::sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]);
    out.ey = out.hi * std::sqrt(F[3] * F[3] + F[4] * F[4] + F[5] * F[5]);
    out.ez = out.hi * std::sqrt(F[6] * F[6] + F[7] * F[7] + F[8] * F[8]);

    // Volume-preserving anisotropic normalization: det(invF / hi)
    out.m00 = invF[0] * invHi; out.m01 = invF[1] * invHi; out.m02 = invF[2] * invHi;
    out.m10 = invF[3] * invHi; out.m11 = invF[4] * invHi; out.m12 = invF[5] * invHi;
    out.m20 = invF[6] * invHi; out.m21 = invF[7] * invHi; out.m22 = invF[8] * invHi;

    const float detM = std::abs(out.m00 * (out.m11 * out.m22 - out.m12 * out.m21)
                              - out.m01 * (out.m10 * out.m22 - out.m12 * out.m20)
                              + out.m02 * (out.m10 * out.m21 - out.m11 * out.m20));
    out.weightScale = restVolume * kPoly6Norm * detM;
    out.valG = (foamAttr != nullptr ? foamAttr[i] : 0.0f) + 0.5f * speed;
    out.valB = (jValues != nullptr) ? (1.0f - jValues[i]) : 0.0f;
    out.valA = speed;
    return out;
}

/**
 * Packs per-particle anisotropic ellipsoid descriptors (20 floats = 5 x vec4 per particle)
 * for GPU instanced volume splatting.
 */
inline void packGPUSplatDescriptors(int numParticles,
                                    const float* positions,
                                    const float* velocities,
                                    const float* jValues,
                                    const float* hPerParticle,
                                    float fixedH,
                                    const float* defGrad,
                                    const float* invDefGrad,
                                    const float* foamAttr,
                                    float restVolume,
                                    float radiusScale,
                                    std::vector<float>& outDescriptors) {
    outDescriptors.resize(static_cast<size_t>(numParticles) * 20);
    const float clampedScale = std::max(0.5f, radiusScale);
    float* __restrict__ pOut = outDescriptors.data();

    for (int i = 0; i < numParticles; ++i) {
        const ParticleSplatParams sp = computeParticleSplatParams(
            i, positions, velocities, jValues, hPerParticle, fixedH,
            defGrad, invDefGrad, foamAttr, restVolume, clampedScale
        );
        const size_t base = static_cast<size_t>(i) * 20;
        pOut[base + 0] = sp.px;  pOut[base + 1] = sp.py;  pOut[base + 2] = sp.pz;  pOut[base + 3] = sp.hi;
        pOut[base + 4] = sp.m00; pOut[base + 5] = sp.m01; pOut[base + 6] = sp.m02; pOut[base + 7] = sp.weightScale;
        pOut[base + 8] = sp.m10; pOut[base + 9] = sp.m11; pOut[base + 10] = sp.m12; pOut[base + 11] = sp.valG;
        pOut[base + 12] = sp.m20; pOut[base + 13] = sp.m21; pOut[base + 14] = sp.m22; pOut[base + 15] = 0.0f;
        pOut[base + 16] = sp.ex;  pOut[base + 17] = sp.ey;  pOut[base + 18] = sp.ez;  pOut[base + 19] = 0.0f;
    }
}

/**
 * Splats anisotropic SPH kernels using F_i^-1 into a 3D grid and packs RGBA16F output:
 *   R: Normalized density (rho / rho_0)
 *   G: Weighted aeration/foam attribute (strain rate + vorticity + speed)
 *   B: Weighted compression deviation (1 - J_i)
 *   A: Weighted particle speed ||v_i||
 */
inline void splatParticlesToVolumeGrid(int numParticles,
                                       const float* positions,
                                       const float* velocities,
                                       const float* jValues,
                                       const float* hPerParticle,
                                       float fixedH,
                                       const float* defGrad,
                                       const float* invDefGrad,
                                       const float* foamAttr,
                                       float restVolume,
                                       float boundsMinX,
                                       float boundsMaxX,
                                       float boundsHalfY,
                                       float boundsHalfZ,
                                       int nx,
                                       int ny,
                                       int nz,
                                       float radiusScale,
                                       VolumeGrid& grid) {
    grid.resize(nx, ny, nz);
    const size_t totalVoxels = static_cast<size_t>(nx) * ny * nz;
    std::fill(grid.accumR.begin(), grid.accumR.begin() + totalVoxels, 0.0f);
    std::fill(grid.accumG.begin(), grid.accumG.begin() + totalVoxels, 0.0f);
    std::fill(grid.accumB.begin(), grid.accumB.begin() + totalVoxels, 0.0f);
    std::fill(grid.accumA.begin(), grid.accumA.begin() + totalVoxels, 0.0f);

    const float minX = boundsMinX;
    const float minY = -boundsHalfY;
    const float minZ = -boundsHalfZ;

    const float dxGrid = (boundsMaxX - boundsMinX) / static_cast<float>(nx);
    const float dyGrid = (2.0f * boundsHalfY) / static_cast<float>(ny);
    const float dzGrid = (2.0f * boundsHalfZ) / static_cast<float>(nz);
    const float invDx = 1.0f / dxGrid;
    const float invDy = 1.0f / dyGrid;
    const float invDz = 1.0f / dzGrid;

    const float x0Center = minX + 0.5f * dxGrid;
    const float y0Center = minY + 0.5f * dyGrid;
    const float z0Center = minZ + 0.5f * dzGrid;

    float* __restrict__ pR = grid.accumR.data();
    float* __restrict__ pG = grid.accumG.data();
    float* __restrict__ pB = grid.accumB.data();
    float* __restrict__ pA = grid.accumA.data();

    const float clampedScale = std::max(0.5f, radiusScale);

#ifdef __wasm_simd128__
    const v128_t vOne = wasm_f32x4_splat(1.0f);
    const v128_t vZero = wasm_f32x4_splat(0.0f);
    const v128_t vStepX4 = wasm_f32x4_splat(4.0f * dxGrid);
    const v128_t vOffsetsX = wasm_f32x4_make(0.0f, dxGrid, 2.0f * dxGrid, 3.0f * dxGrid);
#endif

    for (int i = 0; i < numParticles; ++i) {
        const ParticleSplatParams sp = computeParticleSplatParams(
            i, positions, velocities, jValues, hPerParticle, fixedH,
            defGrad, invDefGrad, foamAttr, restVolume, clampedScale
        );
        const float px = sp.px, py = sp.py, pz = sp.pz;
        const float m00 = sp.m00, m01 = sp.m01, m02 = sp.m02;
        const float m10 = sp.m10, m11 = sp.m11, m12 = sp.m12;
        const float m20 = sp.m20, m21 = sp.m21, m22 = sp.m22;
        const float weightScale = sp.weightScale;
        const float valG = sp.valG;
        const float valB = sp.valB;
        const float valA = sp.valA;

        int ixMin = std::clamp(static_cast<int>(std::floor((px - sp.ex - minX) * invDx)), 0, nx - 1);
        int ixMax = std::clamp(static_cast<int>(std::ceil((px + sp.ex - minX) * invDx)), 0, nx - 1);
        int iyMin = std::clamp(static_cast<int>(std::floor((py - sp.ey - minY) * invDy)), 0, ny - 1);
        int iyMax = std::clamp(static_cast<int>(std::ceil((py + sp.ey - minY) * invDy)), 0, ny - 1);
        int izMin = std::clamp(static_cast<int>(std::floor((pz - sp.ez - minZ) * invDz)), 0, nz - 1);
        int izMax = std::clamp(static_cast<int>(std::ceil((pz + sp.ez - minZ) * invDz)), 0, nz - 1);

#ifdef __wasm_simd128__
        const v128_t vM00 = wasm_f32x4_splat(m00);
        const v128_t vM10 = wasm_f32x4_splat(m10);
        const v128_t vM20 = wasm_f32x4_splat(m20);
        const v128_t vWScale = wasm_f32x4_splat(weightScale);
        const v128_t vValG = wasm_f32x4_splat(valG);
        const v128_t vValB = wasm_f32x4_splat(valB);
        const v128_t vValA = wasm_f32x4_splat(valA);
#endif

        for (int iz = izMin; iz <= izMax; ++iz) {
            const float dz = (z0Center + static_cast<float>(iz) * dzGrid) - pz;
            const float qxZ = m02 * dz;
            const float qyZ = m12 * dz;
            const float qzZ = m22 * dz;
            const size_t zBase = static_cast<size_t>(iz) * ny * nx;

            for (int iy = iyMin; iy <= iyMax; ++iy) {
                const float dy = (y0Center + static_cast<float>(iy) * dyGrid) - py;
                const float qxYZ = qxZ + m01 * dy;
                const float qyYZ = qyZ + m11 * dy;
                const float qzYZ = qzZ + m21 * dy;
                const size_t rowBase = zBase + static_cast<size_t>(iy) * nx;

                int ix = ixMin;
#ifdef __wasm_simd128__
                const v128_t vQxYZ = wasm_f32x4_splat(qxYZ);
                const v128_t vQyYZ = wasm_f32x4_splat(qyYZ);
                const v128_t vQzYZ = wasm_f32x4_splat(qzYZ);
                v128_t vDx = wasm_f32x4_add(
                    wasm_f32x4_splat((x0Center + static_cast<float>(ixMin) * dxGrid) - px),
                    vOffsetsX
                );

                for (; ix + 3 <= ixMax; ix += 4) {
                    v128_t qx = wasm_f32x4_add(vQxYZ, wasm_f32x4_mul(vM00, vDx));
                    v128_t qy = wasm_f32x4_add(vQyYZ, wasm_f32x4_mul(vM10, vDx));
                    v128_t qz = wasm_f32x4_add(vQzYZ, wasm_f32x4_mul(vM20, vDx));

                    v128_t q2 = wasm_f32x4_add(wasm_f32x4_mul(qx, qx),
                                wasm_f32x4_add(wasm_f32x4_mul(qy, qy),
                                               wasm_f32x4_mul(qz, qz)));
                    v128_t diff = wasm_f32x4_max(vZero, wasm_f32x4_sub(vOne, q2));
                    v128_t diff2 = wasm_f32x4_mul(diff, diff);
                    v128_t w = wasm_f32x4_mul(vWScale, wasm_f32x4_mul(diff2, diff));

                    const size_t idx = rowBase + static_cast<size_t>(ix);
                    wasm_v128_store(&pR[idx], wasm_f32x4_add(wasm_v128_load(&pR[idx]), w));
                    wasm_v128_store(&pG[idx], wasm_f32x4_add(wasm_v128_load(&pG[idx]), wasm_f32x4_mul(w, vValG)));
                    wasm_v128_store(&pB[idx], wasm_f32x4_add(wasm_v128_load(&pB[idx]), wasm_f32x4_mul(w, vValB)));
                    wasm_v128_store(&pA[idx], wasm_f32x4_add(wasm_v128_load(&pA[idx]), wasm_f32x4_mul(w, vValA)));

                    vDx = wasm_f32x4_add(vDx, vStepX4);
                }
#endif
                for (; ix <= ixMax; ++ix) {
                    const float dx = (x0Center + static_cast<float>(ix) * dxGrid) - px;
                    const float qx = qxYZ + m00 * dx;
                    const float qy = qyYZ + m10 * dx;
                    const float qz = qzYZ + m20 * dx;
                    const float q2 = qx * qx + qy * qy + qz * qz;
                    if (q2 < 1.0f) {
                        const float diff = 1.0f - q2;
                        const float w = weightScale * diff * diff * diff;
                        const size_t idx = rowBase + static_cast<size_t>(ix);
                        pR[idx] += w;
                        pG[idx] += w * valG;
                        pB[idx] += w * valB;
                        pA[idx] += w * valA;
                    }
                }
            }
        }
    }

    uint16_t* __restrict__ pOut = grid.rgba16f.data();
    for (size_t idx = 0; idx < totalVoxels; ++idx) {
        const float r = pR[idx];
        const float invR = (r > 1e-4f) ? (1.0f / r) : 0.0f;
        const float g = pG[idx] * invR;
        const float b = pB[idx] * invR;
        const float a = pA[idx] * invR;

        const size_t outIdx = idx * 4;
        pOut[outIdx + 0] = floatToHalf(r);
        pOut[outIdx + 1] = floatToHalf(g);
        pOut[outIdx + 2] = floatToHalf(b);
        pOut[outIdx + 3] = floatToHalf(a);
    }
}

} // namespace sph_volume
