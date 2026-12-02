#pragma once

#include <cstddef>

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace sph_simd {

inline int pad4(int n) {
    return (n + 3) & ~3;
}

#ifdef __wasm_simd128__
inline float hsum_f32x4(v128_t v) {
    v128_t shuf = wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
    v128_t sum1 = wasm_f32x4_add(v, shuf);
    v128_t shuf2 = wasm_i32x4_shuffle(sum1, sum1, 1, 0, 3, 2);
    v128_t sum2 = wasm_f32x4_add(sum1, shuf2);
    return wasm_f32x4_extract_lane(sum2, 0);
}

inline v128_t gather4_f32(const float* base, const int* idx) {
    return wasm_f32x4_make(base[idx[0]], base[idx[1]], base[idx[2]], base[idx[3]]);
}
#endif

// Dot product over padded-to-4 arrays of 3 SoA components
inline double dot3_soa(int nPad,
                       const float* ax, const float* ay, const float* az,
                       const float* bx, const float* by, const float* bz) {
    double sum = 0.0;
#ifdef __wasm_simd128__
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    v128_t acc2 = wasm_f32x4_splat(0.0f);
    for (int i = 0; i < nPad; i += 4) {
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(&ax[i]), wasm_v128_load(&bx[i])));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_v128_load(&ay[i]), wasm_v128_load(&by[i])));
        acc2 = wasm_f32x4_add(acc2, wasm_f32x4_mul(wasm_v128_load(&az[i]), wasm_v128_load(&bz[i])));
    }
    v128_t total = wasm_f32x4_add(wasm_f32x4_add(acc0, acc1), acc2);
    sum = static_cast<double>(hsum_f32x4(total));
#else
    for (int i = 0; i < nPad; ++i) {
        sum += static_cast<double>(ax[i]) * bx[i]
             + static_cast<double>(ay[i]) * by[i]
             + static_cast<double>(az[i]) * bz[i];
    }
#endif
    return sum;
}

// Initialize PCG residuals and preconditioned direction:
// r = -grad, z = r / max(diag, 1e-8), p = z; returns (rDotZ, gNorm2)
inline void pcg_init_soa(int n, int nPad,
                         const float* gradX, const float* gradY, const float* gradZ,
                         const float* diagX, const float* diagY, const float* diagZ,
                         float* rX, float* rY, float* rZ,
                         float* zX, float* zY, float* zZ,
                         float* pX, float* pY, float* pZ,
                         float* stepX, float* stepY, float* stepZ,
                         double& outRDotZ, double& outGNorm2) {
    double rDotZ = 0.0;
    double gNorm2 = 0.0;
#ifdef __wasm_simd128__
    const v128_t vZero = wasm_f32x4_splat(0.0f);
    const v128_t vMinDiag = wasm_f32x4_splat(1e-8f);
    v128_t accRZ = vZero;
    v128_t accGG = vZero;
    for (int i = 0; i < nPad; i += 4) {
        wasm_v128_store(&stepX[i], vZero);
        wasm_v128_store(&stepY[i], vZero);
        wasm_v128_store(&stepZ[i], vZero);

        v128_t rx = wasm_f32x4_neg(wasm_v128_load(&gradX[i]));
        v128_t ry = wasm_f32x4_neg(wasm_v128_load(&gradY[i]));
        v128_t rz = wasm_f32x4_neg(wasm_v128_load(&gradZ[i]));

        v128_t dx = wasm_f32x4_max(wasm_v128_load(&diagX[i]), vMinDiag);
        v128_t dy = wasm_f32x4_max(wasm_v128_load(&diagY[i]), vMinDiag);
        v128_t dz = wasm_f32x4_max(wasm_v128_load(&diagZ[i]), vMinDiag);

        v128_t zx = wasm_f32x4_div(rx, dx);
        v128_t zy = wasm_f32x4_div(ry, dy);
        v128_t zz = wasm_f32x4_div(rz, dz);

        wasm_v128_store(&rX[i], rx);
        wasm_v128_store(&rY[i], ry);
        wasm_v128_store(&rZ[i], rz);
        wasm_v128_store(&zX[i], zx);
        wasm_v128_store(&zY[i], zy);
        wasm_v128_store(&zZ[i], zz);
        wasm_v128_store(&pX[i], zx);
        wasm_v128_store(&pY[i], zy);
        wasm_v128_store(&pZ[i], zz);

        accRZ = wasm_f32x4_add(accRZ, wasm_f32x4_add(wasm_f32x4_mul(rx, zx),
                                      wasm_f32x4_add(wasm_f32x4_mul(ry, zy),
                                                     wasm_f32x4_mul(rz, zz))));
        accGG = wasm_f32x4_add(accGG, wasm_f32x4_add(wasm_f32x4_mul(rx, rx),
                                      wasm_f32x4_add(wasm_f32x4_mul(ry, ry),
                                                     wasm_f32x4_mul(rz, rz))));
    }
    rDotZ = static_cast<double>(hsum_f32x4(accRZ));
    gNorm2 = static_cast<double>(hsum_f32x4(accGG));
    (void)n;
#else
    for (int i = 0; i < n; ++i) {
        stepX[i] = 0.0f;
        stepY[i] = 0.0f;
        stepZ[i] = 0.0f;

        float rx = -gradX[i], ry = -gradY[i], rz = -gradZ[i];
        rX[i] = rx; rY[i] = ry; rZ[i] = rz;

        float zx = rx / (diagX[i] > 1e-8f ? diagX[i] : 1e-8f);
        float zy = ry / (diagY[i] > 1e-8f ? diagY[i] : 1e-8f);
        float zz = rz / (diagZ[i] > 1e-8f ? diagZ[i] : 1e-8f);
        zX[i] = zx; zY[i] = zy; zZ[i] = zz;
        pX[i] = zx; pY[i] = zy; pZ[i] = zz;

        rDotZ += static_cast<double>(rx) * zx + static_cast<double>(ry) * zy + static_cast<double>(rz) * zz;
        gNorm2 += static_cast<double>(rx) * rx + static_cast<double>(ry) * ry + static_cast<double>(rz) * rz;
    }
#endif
    outRDotZ = rDotZ;
    outGNorm2 = gNorm2;
    (void)nPad;
}

// PCG step update:
// step += alpha * p; r -= alpha * ap; z = r / max(diag, 1e-8); returns (newRDotZ, newRNorm2)
inline void pcg_update_rz_soa(int n, int nPad, float alpha,
                              const float* diagX, const float* diagY, const float* diagZ,
                              const float* pX, const float* pY, const float* pZ,
                              const float* apX, const float* apY, const float* apZ,
                              float* stepX, float* stepY, float* stepZ,
                              float* rX, float* rY, float* rZ,
                              float* zX, float* zY, float* zZ,
                              double& outNewRDotZ, double& outNewRNorm2) {
    double newRDotZ = 0.0;
    double newRNorm2 = 0.0;
#ifdef __wasm_simd128__
    const v128_t vAlpha = wasm_f32x4_splat(alpha);
    const v128_t vMinDiag = wasm_f32x4_splat(1e-8f);
    v128_t accRZ = wasm_f32x4_splat(0.0f);
    v128_t accRR = wasm_f32x4_splat(0.0f);
    for (int i = 0; i < nPad; i += 4) {
        v128_t px = wasm_v128_load(&pX[i]);
        v128_t py = wasm_v128_load(&pY[i]);
        v128_t pz = wasm_v128_load(&pZ[i]);

        wasm_v128_store(&stepX[i], wasm_f32x4_add(wasm_v128_load(&stepX[i]), wasm_f32x4_mul(vAlpha, px)));
        wasm_v128_store(&stepY[i], wasm_f32x4_add(wasm_v128_load(&stepY[i]), wasm_f32x4_mul(vAlpha, py)));
        wasm_v128_store(&stepZ[i], wasm_f32x4_add(wasm_v128_load(&stepZ[i]), wasm_f32x4_mul(vAlpha, pz)));

        v128_t rx = wasm_f32x4_sub(wasm_v128_load(&rX[i]), wasm_f32x4_mul(vAlpha, wasm_v128_load(&apX[i])));
        v128_t ry = wasm_f32x4_sub(wasm_v128_load(&rY[i]), wasm_f32x4_mul(vAlpha, wasm_v128_load(&apY[i])));
        v128_t rz = wasm_f32x4_sub(wasm_v128_load(&rZ[i]), wasm_f32x4_mul(vAlpha, wasm_v128_load(&apZ[i])));

        v128_t zx = wasm_f32x4_div(rx, wasm_f32x4_max(wasm_v128_load(&diagX[i]), vMinDiag));
        v128_t zy = wasm_f32x4_div(ry, wasm_f32x4_max(wasm_v128_load(&diagY[i]), vMinDiag));
        v128_t zz = wasm_f32x4_div(rz, wasm_f32x4_max(wasm_v128_load(&diagZ[i]), vMinDiag));

        wasm_v128_store(&rX[i], rx);
        wasm_v128_store(&rY[i], ry);
        wasm_v128_store(&rZ[i], rz);
        wasm_v128_store(&zX[i], zx);
        wasm_v128_store(&zY[i], zy);
        wasm_v128_store(&zZ[i], zz);

        accRZ = wasm_f32x4_add(accRZ, wasm_f32x4_add(wasm_f32x4_mul(rx, zx),
                                      wasm_f32x4_add(wasm_f32x4_mul(ry, zy),
                                                     wasm_f32x4_mul(rz, zz))));
        accRR = wasm_f32x4_add(accRR, wasm_f32x4_add(wasm_f32x4_mul(rx, rx),
                                      wasm_f32x4_add(wasm_f32x4_mul(ry, ry),
                                                     wasm_f32x4_mul(rz, rz))));
    }
    newRDotZ = static_cast<double>(hsum_f32x4(accRZ));
    newRNorm2 = static_cast<double>(hsum_f32x4(accRR));
    (void)n;
#else
    for (int i = 0; i < n; ++i) {
        stepX[i] += alpha * pX[i];
        stepY[i] += alpha * pY[i];
        stepZ[i] += alpha * pZ[i];

        float rx = rX[i] - alpha * apX[i];
        float ry = rY[i] - alpha * apY[i];
        float rz = rZ[i] - alpha * apZ[i];
        rX[i] = rx; rY[i] = ry; rZ[i] = rz;

        float zx = rx / (diagX[i] > 1e-8f ? diagX[i] : 1e-8f);
        float zy = ry / (diagY[i] > 1e-8f ? diagY[i] : 1e-8f);
        float zz = rz / (diagZ[i] > 1e-8f ? diagZ[i] : 1e-8f);
        zX[i] = zx; zY[i] = zy; zZ[i] = zz;

        newRDotZ += static_cast<double>(rx) * zx + static_cast<double>(ry) * zy + static_cast<double>(rz) * zz;
        newRNorm2 += static_cast<double>(rx) * rx + static_cast<double>(ry) * ry + static_cast<double>(rz) * rz;
    }
#endif
    outNewRDotZ = newRDotZ;
    outNewRNorm2 = newRNorm2;
    (void)nPad;
}

// p = z + beta * p
inline void pcg_update_p_soa(int n, int nPad, float beta,
                             const float* zX, const float* zY, const float* zZ,
                             float* pX, float* pY, float* pZ) {
#ifdef __wasm_simd128__
    const v128_t vBeta = wasm_f32x4_splat(beta);
    for (int i = 0; i < nPad; i += 4) {
        wasm_v128_store(&pX[i], wasm_f32x4_add(wasm_v128_load(&zX[i]), wasm_f32x4_mul(vBeta, wasm_v128_load(&pX[i]))));
        wasm_v128_store(&pY[i], wasm_f32x4_add(wasm_v128_load(&zY[i]), wasm_f32x4_mul(vBeta, wasm_v128_load(&pY[i]))));
        wasm_v128_store(&pZ[i], wasm_f32x4_add(wasm_v128_load(&zZ[i]), wasm_f32x4_mul(vBeta, wasm_v128_load(&pZ[i]))));
    }
    (void)n;
#else
    for (int i = 0; i < n; ++i) {
        pX[i] = zX[i] + beta * pX[i];
        pY[i] = zY[i] + beta * pY[i];
        pZ[i] = zZ[i] + beta * pZ[i];
    }
    (void)nPad;
#endif
}

// out = base + alpha * dir
inline void axpy3_soa(int n, int nPad, float alpha,
                      const float* baseX, const float* baseY, const float* baseZ,
                      const float* dirX, const float* dirY, const float* dirZ,
                      float* outX, float* outY, float* outZ) {
#ifdef __wasm_simd128__
    const v128_t vAlpha = wasm_f32x4_splat(alpha);
    for (int i = 0; i < nPad; i += 4) {
        wasm_v128_store(&outX[i], wasm_f32x4_add(wasm_v128_load(&baseX[i]), wasm_f32x4_mul(vAlpha, wasm_v128_load(&dirX[i]))));
        wasm_v128_store(&outY[i], wasm_f32x4_add(wasm_v128_load(&baseY[i]), wasm_f32x4_mul(vAlpha, wasm_v128_load(&dirY[i]))));
        wasm_v128_store(&outZ[i], wasm_f32x4_add(wasm_v128_load(&baseZ[i]), wasm_f32x4_mul(vAlpha, wasm_v128_load(&dirZ[i]))));
    }
    (void)n;
#else
    for (int i = 0; i < n; ++i) {
        outX[i] = baseX[i] + alpha * dirX[i];
        outY[i] = baseY[i] + alpha * dirY[i];
        outZ[i] = baseZ[i] + alpha * dirZ[i];
    }
    (void)nPad;
#endif
}

} // namespace sph_simd
