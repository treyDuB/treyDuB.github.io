// Element-parallel energy, gradient, and SPD-projected local Hessian kernels:
//   - evalTriangles (ARAP Membrane + Cube-Corner PT barrier)
//   - evalHinges (Dihedral Bending, workgroup_size 64)
//   - evalClothEdges (Cloth-Edge vs Cube-Edge IPC barrier + mollifier)

var<workgroup> wgElemDF: array<vec2<f32>, 256>;
var<workgroup> wgElemDF1: array<vec2<f32>, 256>;

fn reduceElemDF(tid: u32, wgSize: u32, val: vec2<f32>) -> vec2<f32> {
    wgElemDF[tid] = val;
    var s = wgSize >> 1u;
    while (s > 0u) {
        workgroupBarrier();
        if (tid < s) {
            wgElemDF[tid] = dfAdd(wgElemDF[tid], wgElemDF[tid + s]);
        }
        s = s >> 1u;
    }
    workgroupBarrier();
    return wgElemDF[0];
}

fn reduceElemPairDF(tid: u32, wgSize: u32, v0: vec2<f32>, v1: vec2<f32>) {
    wgElemDF[tid] = v0;
    wgElemDF1[tid] = v1;
    var s = wgSize >> 1u;
    while (s > 0u) {
        workgroupBarrier();
        if (tid < s) {
            wgElemDF[tid] = dfAdd(wgElemDF[tid], wgElemDF[tid + s]);
            wgElemDF1[tid] = dfAdd(wgElemDF1[tid], wgElemDF1[tid + s]);
        }
        s = s >> 1u;
    }
    workgroupBarrier();
}

// 6x6 symmetric Jacobi SPD projection (makePDJacobi12 lives in common.wgsl)
fn makePDJacobi6(S: ptr<function, array<f32, 36>>) {
    for (var i = 0u; i < 6u; i++) {
        for (var j = i + 1u; j < 6u; j++) {
            let avg = 0.5 * ((*S)[i * 6u + j] + (*S)[j * 6u + i]);
            (*S)[i * 6u + j] = avg;
            (*S)[j * 6u + i] = avg;
        }
    }
    var maxS: f32 = 0.0;
    for (var i = 0u; i < 36u; i++) { maxS = max(maxS, abs((*S)[i])); }
    if (maxS < 1e-16) { return; }

    var V: array<f32, 36>;
    for (var i = 0u; i < 6u; i++) {
        for (var j = 0u; j < 6u; j++) { V[i * 6u + j] = select(0.0, 1.0, i == j); }
    }
    for (var sweep = 0u; sweep < 12u; sweep++) {
        var maxOff: f32 = 0.0;
        for (var p = 0u; p < 5u; p++) {
            for (var q = p + 1u; q < 6u; q++) {
                let apq = (*S)[p * 6u + q];
                maxOff = max(maxOff, abs(apq));
                if (abs(apq) <= maxS * 1e-6) { continue; }
                let app = (*S)[p * 6u + p];
                let aqq = (*S)[q * 6u + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);
                let c = 1.0 / sqrt(1.0 + t * t);
                let s = t * c;
                (*S)[p * 6u + p] = app - t * apq;
                (*S)[q * 6u + q] = aqq + t * apq;
                (*S)[p * 6u + q] = 0.0;
                (*S)[q * 6u + p] = 0.0;
                for (var r = 0u; r < 6u; r++) {
                    if (r != p && r != q) {
                        let arp = (*S)[r * 6u + p];
                        let arq = (*S)[r * 6u + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        (*S)[r * 6u + p] = nrp; (*S)[p * 6u + r] = nrp;
                        (*S)[r * 6u + q] = nrq; (*S)[q * 6u + r] = nrq;
                    }
                    let vrp = V[r * 6u + p];
                    let vrq = V[r * 6u + q];
                    V[r * 6u + p] = c * vrp - s * vrq;
                    V[r * 6u + q] = s * vrp + c * vrq;
                }
            }
        }
        if (maxOff <= maxS * 1e-6) { break; }
    }
    var lam: array<f32, 6>;
    for (var i = 0u; i < 6u; i++) { lam[i] = max((*S)[i * 6u + i], 0.0); }
    for (var i = 0u; i < 6u; i++) {
        for (var j = i; j < 6u; j++) {
            var sum: f32 = 0.0;
            for (var k = 0u; k < 6u; k++) {
                sum += lam[k] * V[i * 6u + k] * V[j * 6u + k];
            }
            (*S)[i * 6u + j] = sum;
            (*S)[j * 6u + i] = sum;
        }
    }
}

// 9x9 symmetric Jacobi SPD projection (for Cube-Corner PT Barrier 9x9 Hessian)
fn makePDJacobi9(S: ptr<function, array<f32, 81>>) {
    for (var i = 0u; i < 9u; i++) {
        for (var j = i + 1u; j < 9u; j++) {
            let avg = 0.5 * ((*S)[i * 9u + j] + (*S)[j * 9u + i]);
            (*S)[i * 9u + j] = avg;
            (*S)[j * 9u + i] = avg;
        }
    }
    var maxS: f32 = 0.0;
    for (var i = 0u; i < 81u; i++) { maxS = max(maxS, abs((*S)[i])); }
    if (maxS < 1e-16) { return; }

    var V: array<f32, 81>;
    for (var i = 0u; i < 9u; i++) {
        for (var j = 0u; j < 9u; j++) { V[i * 9u + j] = select(0.0, 1.0, i == j); }
    }
    for (var sweep = 0u; sweep < 10u; sweep++) {
        var maxOff: f32 = 0.0;
        for (var p = 0u; p < 8u; p++) {
            for (var q = p + 1u; q < 9u; q++) {
                let apq = (*S)[p * 9u + q];
                maxOff = max(maxOff, abs(apq));
                if (abs(apq) <= maxS * 1e-6) { continue; }
                let app = (*S)[p * 9u + p];
                let aqq = (*S)[q * 9u + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = select(-1.0 / (-tau + sqrt(1.0 + tau * tau)), 1.0 / (tau + sqrt(1.0 + tau * tau)), tau >= 0.0);
                let c = 1.0 / sqrt(1.0 + t * t);
                let s = t * c;
                (*S)[p * 9u + p] = app - t * apq;
                (*S)[q * 9u + q] = aqq + t * apq;
                (*S)[p * 9u + q] = 0.0;
                (*S)[q * 9u + p] = 0.0;
                for (var r = 0u; r < 9u; r++) {
                    if (r != p && r != q) {
                        let arp = (*S)[r * 9u + p];
                        let arq = (*S)[r * 9u + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        (*S)[r * 9u + p] = nrp; (*S)[p * 9u + r] = nrp;
                        (*S)[r * 9u + q] = nrq; (*S)[q * 9u + r] = nrq;
                    }
                    let vrp = V[r * 9u + p];
                    let vrq = V[r * 9u + q];
                    V[r * 9u + p] = c * vrp - s * vrq;
                    V[r * 9u + q] = s * vrp + c * vrq;
                }
            }
        }
        if (maxOff <= maxS * 1e-6) { break; }
    }
    var lam: array<f32, 9>;
    for (var i = 0u; i < 9u; i++) { lam[i] = max((*S)[i * 9u + i], 0.0); }
    for (var i = 0u; i < 9u; i++) {
        for (var j = i; j < 9u; j++) {
            var sum: f32 = 0.0;
            for (var k = 0u; k < 9u; k++) {
                sum += lam[k] * V[i * 9u + k] * V[j * 9u + k];
            }
            (*S)[i * 9u + j] = sum;
            (*S)[j * 9u + i] = sum;
        }
    }
}

// 12x12 Jacobi SPD projection lives in common.wgsl.

fn fARAP(s: f32, ratio: f32) -> f32 {
    let f = (s - 1.0) * (s - 1.0);
    return select(f, f * ratio, s <= 1.0);
}
fn gARAP(s: f32, ratio: f32) -> f32 {
    let g = 2.0 * (s - 1.0);
    return select(g, g * ratio, s <= 1.0);
}
fn hARAP(s: f32, ratio: f32) -> f32 {
    return select(2.0, 2.0 * ratio, s <= 1.0);
}

fn svd3x2(F0: vec3<f32>, F1: vec3<f32>) -> array<f32, 15> {
    // Returns [U(9 cols-or-rows U[r][c] at r*3+c), sigma(2), V(4 V[r][c] at r*2+c)]
    let c00 = dot(F0, F0);
    let c01 = dot(F0, F1);
    let c11 = dot(F1, F1);

    var V00 = 1.0; var V01 = 0.0; var V10 = 0.0; var V11 = 1.0;
    var lam0 = c00; var lam1 = c11;
    if (abs(c01) > 1e-12 * (c00 + c11 + 1e-24)) {
        let tau = 0.5 * (c11 - c00) / c01;
        let t = -select(-1.0, 1.0, tau >= 0.0) / (abs(tau) + sqrt(1.0 + tau * tau));
        let c = 1.0 / sqrt(1.0 + t * t);
        let s = c * t;
        lam0 = c * c * c00 + 2.0 * c * s * c01 + s * s * c11;
        lam1 = s * s * c00 - 2.0 * c * s * c01 + c * c * c11;
        V00 = c; V01 = -s; V10 = s; V11 = c;
    }
    if (lam0 < lam1) {
        let tmpL = lam0; lam0 = lam1; lam1 = tmpL;
        let t0 = V00; V00 = V01; V01 = t0;
        let t1 = V10; V10 = V11; V11 = t1;
    }
    let s0 = sqrt(max(0.0, lam0));
    let s1 = sqrt(max(0.0, lam1));

    var u0 = vec3<f32>(1.0, 0.0, 0.0);
    if (s0 > 1e-8) {
        u0 = (F0 * V00 + F1 * V10) / s0;
        let n = length(u0);
        if (n > 1e-8) { u0 /= n; } else { u0 = vec3<f32>(1.0, 0.0, 0.0); }
    }
    var u1 = vec3<f32>(0.0, 1.0, 0.0);
    if (s1 > 1e-8) {
        u1 = (F0 * V01 + F1 * V11) / s1;
        u1 -= dot(u0, u1) * u0;
        let n = length(u1);
        if (n > 1e-8) {
            u1 /= n;
        } else {
            let ax = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(u0.x) < 0.9);
            u1 = normalize(cross(u0, ax));
        }
    } else {
        let ax = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(u0.x) < 0.9);
        u1 = normalize(cross(u0, ax));
    }
    let u2 = cross(u0, u1);
    var res: array<f32, 15>;
    res[0] = u0.x; res[1] = u1.x; res[2] = u2.x;
    res[3] = u0.y; res[4] = u1.y; res[5] = u2.y;
    res[6] = u0.z; res[7] = u1.z; res[8] = u2.z;
    res[9] = s0;   res[10] = s1;
    res[11] = V00; res[12] = V01; res[13] = V10; res[14] = V11;
    return res;
}

@compute @workgroup_size(256)
fn evalTriangles(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let fIdx = gid.x;
    let isAct = isGuardActive();

    var eMemLocal = vec2<f32>(0.0);
    var eBarLocal = vec2<f32>(0.0);

    if (isAct && fIdx < params.numFaces) {
        let fBase = params.offFaceIndices + fIdx * 3u;
        let i0 = topoBuf[fBase + 0u];
        let i1 = topoBuf[fBase + 1u];
        let i2 = topoBuf[fBase + 2u];
        let p0 = getPos(i0);
        let p1 = getPos(i1);
        let p2 = getPos(i2);

        let dBase = params.offFaceData + fIdx * 8u;
        let ib00 = restBuf[dBase + 0u];
        let ib01 = restBuf[dBase + 1u];
        let ib10 = restBuf[dBase + 2u];
        let ib11 = restBuf[dBase + 3u];
        let restArea = restBuf[dBase + 4u];

        var triG: array<vec3<f32>, 3>;
        triG[0] = vec3<f32>(0.0); triG[1] = vec3<f32>(0.0); triG[2] = vec3<f32>(0.0);

        var H9: array<f32, 81>;
        if (mode.computeHess != 0u) {
            for (var k = 0u; k < 81u; k++) { H9[k] = 0.0; }
        }

        let sc = activeScale();

        // 1. ARAP Membrane
        if ((params.energyMask & ENERGY_MEMBRANE) != 0u && params.stretchStiff > 0.0) {
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let F0 = e1 * ib00 + e2 * ib10;
            let F1 = e1 * ib01 + e2 * ib11;
            let sv = svd3x2(F0, F1);

            let U0 = vec3<f32>(sv[0], sv[3], sv[6]);
            let U1 = vec3<f32>(sv[1], sv[4], sv[7]);
            let U2 = vec3<f32>(sv[2], sv[5], sv[8]);
            let s0 = sv[9]; let s1 = sv[10];
            let V00 = sv[11]; let V01 = sv[12]; let V10 = sv[13]; let V11 = sv[14];

            let ratio = params.compressStiff / params.stretchStiff;
            let coeff = sc * (restArea * params.thickness) * params.stretchStiff;
            let eTri = coeff * (fARAP(s0, ratio) + fARAP(s1, ratio));
            eMemLocal = dfFromF32(eTri);

            if (mode.computeGrad != 0u) {
                let dS0 = coeff * gARAP(s0, ratio);
                let dS1 = coeff * gARAP(s1, ratio);
                let col0 = U0 * (dS0 * V00) + U1 * (dS1 * V01);
                let col1 = U0 * (dS0 * V10) + U1 * (dS1 * V11);
                triG[0] += -(ib00 + ib10) * col0 - (ib01 + ib11) * col1;
                triG[1] += ib00 * col0 + ib01 * col1;
                triG[2] += ib10 * col0 + ib11 * col1;
            }

            if (mode.computeHess != 0u) {
                var Umat: array<f32, 9>;
                for (var r = 0u; r < 9u; r++) { Umat[r] = sv[r]; }
                var Vmat: array<f32, 9>;
                Vmat[0] = V00; Vmat[1] = V01; Vmat[2] = 0.0;
                Vmat[3] = V10; Vmat[4] = V11; Vmat[5] = 0.0;
                Vmat[6] = 0.0; Vmat[7] = 0.0; Vmat[8] = 0.0;
                var sig = array<f32, 3>(s0, s1, 0.0);

                var dU_ext: array<f32, 81>;
                var dV_ext: array<f32, 81>;
                for (var k = 0u; k < 81u; k++) { dU_ext[k] = 0.0; dV_ext[k] = 0.0; }

                for (var cI = 0u; cI < 3u; cI++) {
                    let cIp = (cI + 1u) % 3u;
                    var a00 = sig[cI]; var a01 = sig[cIp];
                    var a10 = sig[cIp]; var a11 = sig[cI];
                    if (abs(sig[cI] - sig[cIp]) < 2e-5) {
                        a00 += 1e-5; a01 -= 1e-5; a10 -= 1e-5; a11 += 1e-5;
                    }
                    let det = a00 * a11 - a01 * a10;
                    if (abs(det) < 1e-14) { continue; }
                    let invDet = 1.0 / det;
                    for (var rowI = 0u; rowI < 3u; rowI++) {
                        for (var colI = 0u; colI < 3u; colI++) {
                            let b0 = Umat[rowI * 3u + cIp] * Vmat[colI * 3u + cI];
                            let b1 = -Umat[rowI * 3u + cI] * Vmat[colI * 3u + cIp];
                            let w0 = (a11 * b0 - a01 * b1) * invDet;
                            let w1 = (-a10 * b0 + a00 * b1) * invDet;
                            let fIdx9 = rowI + colI * 3u;
                            for (var r = 0u; r < 3u; r++) {
                                dU_ext[(cI * 3u + r) * 9u + fIdx9] += w0 * Umat[r * 3u + cIp];
                                dU_ext[(cIp * 3u + r) * 9u + fIdx9] += -w0 * Umat[r * 3u + cI];
                                dV_ext[(cI * 3u + r) * 9u + fIdx9] += -w1 * Vmat[r * 3u + cIp];
                                dV_ext[(cIp * 3u + r) * 9u + fIdx9] += w1 * Vmat[r * 3u + cI];
                            }
                        }
                    }
                }

                var d2b: array<f32, 36>;
                for (var k = 0u; k < 36u; k++) { d2b[k] = 0.0; }

                for (var i = 0u; i < 2u; i++) {
                    let sg = select(s1, s0, i == 0u);
                    let hS = coeff * hARAP(sg, ratio);
                    let gS = coeff * gARAP(sg, ratio);
                    var Ui = array<f32, 3>(Umat[i], Umat[3u + i], Umat[6u + i]);
                    let Vi0 = Vmat[i]; let Vi1 = Vmat[3u + i];
                    var dSdF = array<f32, 6>(
                        Ui[0] * Vi0, Ui[1] * Vi0, Ui[2] * Vi0,
                        Ui[0] * Vi1, Ui[1] * Vi1, Ui[2] * Vi1
                    );
                    for (var r = 0u; r < 6u; r++) {
                        for (var c = 0u; c < 6u; c++) {
                            d2b[r * 6u + c] += hS * dSdF[r] * dSdF[c];
                        }
                    }
                    let dvRow0 = select(3u, 0u, i == 0u);
                    let dvRow1 = select(4u, 1u, i == 0u);
                    for (var Fij = 0u; Fij < 6u; Fij++) {
                        for (var r = 0u; r < 3u; r++) {
                            let dUr = dU_ext[(i * 3u + r) * 9u + Fij];
                            let d20 = dUr * Vi0 + Ui[r] * dV_ext[dvRow0 * 9u + Fij];
                            let d21 = dUr * Vi1 + Ui[r] * dV_ext[dvRow1 * 9u + Fij];
                            d2b[r * 6u + Fij] += gS * d20;
                            d2b[(3u + r) * 6u + Fij] += gS * d21;
                        }
                    }
                }
                if (mode.projectPD != 0u) {
                    makePDJacobi6(&d2b);
                }

                var w = array<vec2<f32>, 3>(
                    vec2<f32>(-(ib00 + ib10), -(ib01 + ib11)),
                    vec2<f32>(ib00, ib01),
                    vec2<f32>(ib10, ib11)
                );
                var inter: array<f32, 54>;
                for (var a = 0u; a < 3u; a++) {
                    for (var d = 0u; d < 3u; d++) {
                        for (var c = 0u; c < 6u; c++) {
                            inter[(a * 3u + d) * 6u + c] =
                                w[a].x * d2b[d * 6u + c] + w[a].y * d2b[(3u + d) * 6u + c];
                        }
                    }
                }
                for (var a = 0u; a < 3u; a++) {
                    for (var b = 0u; b < 3u; b++) {
                        for (var da = 0u; da < 3u; da++) {
                            for (var db = 0u; db < 3u; db++) {
                                let row = a * 3u + da;
                                let col = b * 3u + db;
                                H9[row * 9u + col] +=
                                    inter[row * 6u + db] * w[b].x +
                                    inter[row * 6u + 3u + db] * w[b].y;
                            }
                        }
                    }
                }
            }
        }

        // 2. Rigid Cube-Corner vs Cloth Triangle PT Barrier
        if ((params.energyMask & ENERGY_BARRIER) != 0u && params.cubeEnabled != 0u && params.kappa > 0.0) {
            let dHat = max(params.dHat, 1e-6);
            let sHat = dHat * dHat;
            let cLo = vec3<f32>(params.cubeCenterX - params.cubeHalfX - dHat, params.cubeCenterY - params.cubeHalfY - dHat, params.cubeCenterZ - params.cubeHalfZ - dHat);
            let cHi = vec3<f32>(params.cubeCenterX + params.cubeHalfX + dHat, params.cubeCenterY + params.cubeHalfY + dHat, params.cubeCenterZ + params.cubeHalfZ + dHat);
            let tLo = min(min(p0, p1), p2);
            let tHi = max(max(p0, p1), p2);
            if (all(tLo <= cHi) && all(tHi >= cLo)) {
                if (triIntersectsBoxSAT(p0, p1, p2, 1e-5)) {
                    simState.penetrationFlag = 1u;
                    eBarLocal = dfFromF32(1e30);
                } else {
                    let wArea = sc * params.kappa * (restArea / 3.0);
                    for (var ci = 0u; ci < 8u; ci++) {
                        let corner = cubeCornerPos(ci);
                        let pt = computePTDistance(corner, p0, p1, p2);
                        if (pt.distSq <= 0.0) {
                            simState.penetrationFlag = 1u;
                            eBarLocal = dfFromF32(1e30);
                            break;
                        }
                        if (pt.distSq < sHat) {
                            eBarLocal = dfAdd(eBarLocal, dfFromF32(wArea * barrierSquaredVal(pt.distSq, sHat)));
                            if (mode.computeGrad != 0u || mode.computeHess != 0u) {
                                let bp = wArea * barrierSquaredDeriv(pt.distSq, sHat);
                                let bpp = wArea * barrierSquaredHess(pt.distSq, sHat);
                                var gS = array<vec3<f32>, 3>(
                                    (-2.0 * pt.bary.x) * pt.diff,
                                    (-2.0 * pt.bary.y) * pt.diff,
                                    (-2.0 * pt.bary.z) * pt.diff
                                );
                                if (mode.computeGrad != 0u) {
                                    triG[0] += bp * gS[0];
                                    triG[1] += bp * gS[1];
                                    triG[2] += bp * gS[2];
                                }
                                if (mode.computeHess != 0u) {
                                    var Hpt: array<f32, 81>;
                                    for (var k = 0u; k < 81u; k++) { Hpt[k] = 0.0; }
                                    var bc = array<f32, 3>(-pt.bary.x, -pt.bary.y, -pt.bary.z);
                                    for (var a = 0u; a < 3u; a++) {
                                        for (var b = 0u; b < 3u; b++) {
                                            let m = 2.0 * bc[a] * bc[b] * bp;
                                            for (var d = 0u; d < 3u; d++) {
                                                Hpt[(a * 3u + d) * 9u + (b * 3u + d)] += m;
                                            }
                                        }
                                    }
                                    if (pt.regionType == 1u) {
                                        let qa = select(select(p2, p1, pt.idxA == 1u), p0, pt.idxA == 0u);
                                        let qb = select(select(p2, p1, pt.idxB == 1u), p0, pt.idxB == 0u);
                                        let e = qb - qa;
                                        let fuu = 2.0 * dot(e, e);
                                        if (fuu > 1e-16) {
                                            let invFuu = 1.0 / fuu;
                                            var fqu: array<vec3<f32>, 3>;
                                            for (var a = 0u; a < 3u; a++) {
                                                var dc: f32 = 0.0;
                                                if (a == pt.idxA) { dc = 1.0; }
                                                if (a == pt.idxB) { dc = -1.0; }
                                                fqu[a] = (2.0 * dc) * pt.diff - (2.0 * bc[a]) * e;
                                            }
                                            for (var a = 0u; a < 3u; a++) {
                                                for (var b = 0u; b < 3u; b++) {
                                                    let M = outerMat3(fqu[a], fqu[b]) * (-bp * invFuu);
                                                    for (var r = 0u; r < 3u; r++) {
                                                        for (var c = 0u; c < 3u; c++) {
                                                            Hpt[(a * 3u + r) * 9u + (b * 3u + c)] += M[c][r];
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    } else if (pt.regionType == 2u) {
                                        let e1 = p1 - p0; let e2 = p2 - p0;
                                        let g00 = 2.0 * dot(e1, e1); let g01 = 2.0 * dot(e1, e2); let g11 = 2.0 * dot(e2, e2);
                                        let det = g00 * g11 - g01 * g01;
                                        if (abs(det) > 1e-18) {
                                            let invDet = 1.0 / det;
                                            let iG00 = g11 * invDet; let iG01 = -g01 * invDet; let iG11 = g00 * invDet;
                                            var dcu = array<f32, 3>(1.0, -1.0, 0.0);
                                            var dcv = array<f32, 3>(1.0, 0.0, -1.0);
                                            var fqu: array<vec3<f32>, 3>; var fqv: array<vec3<f32>, 3>;
                                            for (var a = 0u; a < 3u; a++) {
                                                fqu[a] = (2.0 * dcu[a]) * pt.diff - (2.0 * bc[a]) * e1;
                                                fqv[a] = (2.0 * dcv[a]) * pt.diff - (2.0 * bc[a]) * e2;
                                            }
                                            for (var a = 0u; a < 3u; a++) {
                                                for (var b = 0u; b < 3u; b++) {
                                                    let M = (outerMat3(fqu[a], fqu[b]) * iG00 +
                                                             outerMat3(fqu[a], fqv[b]) * iG01 +
                                                             outerMat3(fqv[a], fqu[b]) * iG01 +
                                                             outerMat3(fqv[a], fqv[b]) * iG11) * (-bp);
                                                    for (var r = 0u; r < 3u; r++) {
                                                        for (var c = 0u; c < 3u; c++) {
                                                            Hpt[(a * 3u + r) * 9u + (b * 3u + c)] += M[c][r];
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    var gFlat = array<f32, 9>(
                                        gS[0].x, gS[0].y, gS[0].z,
                                        gS[1].x, gS[1].y, gS[1].z,
                                        gS[2].x, gS[2].y, gS[2].z
                                    );
                                    for (var r = 0u; r < 9u; r++) {
                                        for (var c = 0u; c < 9u; c++) {
                                            Hpt[r * 9u + c] += bpp * gFlat[r] * gFlat[c];
                                        }
                                    }
                                    if (mode.projectPD != 0u) {
                                        makePDJacobi9(&Hpt);
                                    }
                                    for (var k = 0u; k < 81u; k++) { H9[k] += Hpt[k]; }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Write triangle grad + upper-tri Hessian to elemCacheBuf
        let outBase = params.offTriCache + fIdx * TRI_STRIDE;
        if (mode.computeGrad != 0u) {
            elemCacheBuf[outBase + 0u] = triG[0].x; elemCacheBuf[outBase + 1u] = triG[0].y; elemCacheBuf[outBase + 2u] = triG[0].z;
            elemCacheBuf[outBase + 3u] = triG[1].x; elemCacheBuf[outBase + 4u] = triG[1].y; elemCacheBuf[outBase + 5u] = triG[1].z;
            elemCacheBuf[outBase + 6u] = triG[2].x; elemCacheBuf[outBase + 7u] = triG[2].y; elemCacheBuf[outBase + 8u] = triG[2].z;
        }
        if (mode.computeHess != 0u) {
            var kSym = 0u;
            for (var r = 0u; r < 9u; r++) {
                for (var c = r; c < 9u; c++) {
                    elemCacheBuf[outBase + 9u + kSym] = 0.5 * (H9[r * 9u + c] + H9[c * 9u + r]);
                    kSym++;
                }
            }
        }
    }

    reduceElemPairDF(tid, 256u, eMemLocal, eBarLocal);
    if (tid == 0u && isAct && wgid.x < params.wgFaces) {
        let rBase = params.offReduceVec4 + wgid.x;
        vertVecBuf[rBase] = vec4<f32>(wgElemDF[0], wgElemDF1[0]);
    }
}

fn computeMHat(xp: vec3<f32>, xe0: vec3<f32>, xe1: vec3<f32>) -> vec3<f32> {
    let e = xe1 - xe0;
    let eSq = dot(e, e);
    if (eSq < 1e-18) { return vec3<f32>(0.0); }
    let m = xe0 + (dot(xp - xe0, e) / eSq) * e - xp;
    let mLen = length(m);
    return select(vec3<f32>(0.0), m / mLen, mLen > 1e-8);
}

fn computeDihedralAngleWGSL(v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>, v3: vec3<f32>) -> f32 {
    let n1 = cross(v1 - v0, v2 - v0);
    let n2 = cross(v2 - v3, v1 - v3);
    let denom = sqrt(dot(n1, n1) * dot(n2, n2));
    if (denom < 1e-18) { return 0.0; }
    let cosTheta = clamp(dot(n1, n2) / denom, -1.0, 1.0);
    var angle = acos(cosTheta);
    if (dot(cross(n2, n1), v1 - v2) < 0.0) {
        angle = -angle;
    }
    return angle;
}

@compute @workgroup_size(64)
fn evalHinges(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let hIdx = gid.x;
    let isAct = isGuardActive() && ((params.energyMask & ENERGY_BENDING) != 0u) && (params.effectiveKBend > 0.0);

    var eBendLocal = vec2<f32>(0.0);

    if (isAct && hIdx < params.numHinges) {
        let dBase = params.offHingeData + hIdx * 4u;
        let restAngle = restBuf[dBase + 0u];
        let restEdgeLen = restBuf[dBase + 1u];
        let restH = restBuf[dBase + 2u];
        if (restH > 1e-14) {
            let vBase = params.offHingeVerts + hIdx * 4u;
            let v0 = getPos(topoBuf[vBase + 0u]);
            let v1 = getPos(topoBuf[vBase + 1u]);
            let v2 = getPos(topoBuf[vBase + 2u]);
            let v3 = getPos(topoBuf[vBase + 3u]);

            let theta = computeDihedralAngleWGSL(v0, v1, v2, v3);
            let dTheta = theta - restAngle;
            let basePref = activeScale() * params.effectiveKBend * restEdgeLen / restH;
            eBendLocal = dfFromF32(basePref * dTheta * dTheta);

            let outBase = params.offHingeCache + hIdx * HINGE_STRIDE;

            let e0 = v2 - v1; let e1 = v0 - v1; let e2 = v3 - v1; let e3 = v0 - v2; let e4 = v3 - v2;
            let n1 = cross(e0, e1); let n2 = cross(e2, e0);
            let n1Sq = dot(n1, n1); let n2Sq = dot(n2, n2);
            let e0Norm = length(e0);

            var g12: array<f32, 12>;
            for (var k = 0u; k < 12u; k++) { g12[k] = 0.0; }
            if (e0Norm >= 1e-8 && n1Sq >= 1e-16 && n2Sq >= 1e-16) {
                let g0 = (-e0Norm / n1Sq) * n1;
                let g1 = (-dot(e0, e3) / (e0Norm * n1Sq)) * n1 - (dot(e0, e4) / (e0Norm * n2Sq)) * n2;
                let g2 = (dot(e0, e1) / (e0Norm * n1Sq)) * n1 + (dot(e0, e2) / (e0Norm * n2Sq)) * n2;
                let g3 = (-e0Norm / n2Sq) * n2;
                g12[0] = g0.x; g12[1] = g0.y; g12[2] = g0.z;
                g12[3] = g1.x; g12[4] = g1.y; g12[5] = g1.z;
                g12[6] = g2.x; g12[7] = g2.y; g12[8] = g2.z;
                g12[9] = g3.x; g12[10] = g3.y; g12[11] = g3.z;
            }

            let coeff0 = basePref * 2.0 * dTheta;
            if (mode.computeGrad != 0u) {
                for (var k = 0u; k < 12u; k++) {
                    elemCacheBuf[outBase + k] = coeff0 * g12[k];
                }
            }

            if (mode.computeHess != 0u) {
                var H12: array<f32, 144>;
                for (var k = 0u; k < 144u; k++) { H12[k] = 0.0; }

                let ne1 = length(e1); let ne2 = length(e2); let ne3 = length(e3); let ne4 = length(e4);
                let n1Norm = sqrt(n1Sq); let n2Norm = sqrt(n2Sq);
                if (e0Norm >= 1e-8 && ne1 >= 1e-8 && ne2 >= 1e-8 && ne3 >= 1e-8 && ne4 >= 1e-8 && n1Norm >= 1e-8 && n2Norm >= 1e-8) {
                    let mH1 = computeMHat(v2, v1, v0);
                    let mH2 = computeMHat(v2, v1, v3);
                    let mH3 = computeMHat(v1, v2, v0);
                    let mH4 = computeMHat(v1, v2, v3);
                    let mH01 = computeMHat(v0, v1, v2);
                    let mH02 = computeMHat(v3, v1, v2);

                    let ca1 = dot(e0, e1) / (e0Norm * ne1);
                    let ca2 = dot(e0, e2) / (e0Norm * ne2);
                    let ca3 = -dot(e0, e3) / (e0Norm * ne3);
                    let ca4 = -dot(e0, e4) / (e0Norm * ne4);

                    let h1 = n1Norm / ne1; let h2 = n2Norm / ne2;
                    let h3 = n1Norm / ne3; let h4 = n2Norm / ne4;
                    let h01 = n1Norm / e0Norm; let h02 = n2Norm / e0Norm;

                    let N1_01 = outerMat3(n1, mH01 * (1.0 / (h01 * h01 * n1Norm)));
                    let N2_02 = outerMat3(n2, mH02 * (1.0 / (h02 * h02 * n2Norm)));
                    let N1_3 = outerMat3(n1, mH3 * (1.0 / (h01 * h3 * n1Norm)));
                    let N1_1 = outerMat3(n1, mH1 * (1.0 / (h01 * h1 * n1Norm)));
                    let N2_4 = outerMat3(n2, mH4 * (1.0 / (h02 * h4 * n2Norm)));
                    let N2_2 = outerMat3(n2, mH2 * (1.0 / (h02 * h2 * n2Norm)));

                    let M3_01 = outerMat3(mH01 * (ca3 / (h3 * h01 * n1Norm)), n1);
                    let M1_01 = outerMat3(mH01 * (ca1 / (h1 * h01 * n1Norm)), n1);
                    let M1_1 = outerMat3(mH1 * (ca1 / (h1 * h1 * n1Norm)), n1);
                    let M3_3 = outerMat3(mH3 * (ca3 / (h3 * h3 * n1Norm)), n1);
                    let M3_1 = outerMat3(mH1 * (ca3 / (h3 * h1 * n1Norm)), n1);
                    let M1_3 = outerMat3(mH3 * (ca1 / (h1 * h3 * n1Norm)), n1);

                    let M4_02 = outerMat3(mH02 * (ca4 / (h4 * h02 * n2Norm)), n2);
                    let M2_02 = outerMat3(mH02 * (ca2 / (h2 * h02 * n2Norm)), n2);
                    let M4_4 = outerMat3(mH4 * (ca4 / (h4 * h4 * n2Norm)), n2);
                    let M2_4 = outerMat3(mH4 * (ca2 / (h2 * h4 * n2Norm)), n2);
                    let M4_2 = outerMat3(mH2 * (ca4 / (h4 * h2 * n2Norm)), n2);
                    let M2_2 = outerMat3(mH2 * (ca2 / (h2 * h2 * n2Norm)), n2);

                    let B1 = outerMat3(n1, mH01 * (1.0 / (e0Norm * e0Norm * n1Norm)));
                    let B2 = outerMat3(n2, mH02 * (1.0 / (e0Norm * e0Norm * n2Norm)));

                    let bH00 = (N1_01 + transpose(N1_01)) * -1.0;
                    let bH10 = M3_01 - N1_3;
                    let bH20 = M1_01 - N1_1;
                    let bH11 = M3_3 + transpose(M3_3) - B1 + M4_4 + transpose(M4_4) - B2;
                    let bH12 = M3_1 + transpose(M1_3) + B1 + M4_2 + transpose(M2_4) + B2;
                    let bH13 = M4_02 - N2_4;
                    let bH22 = M1_1 + transpose(M1_1) - B1 + M2_2 + transpose(M2_2) - B2;
                    let bH23 = M2_02 - N2_2;
                    let bH33 = (N2_02 + transpose(N2_02)) * -1.0;

                    var blks: array<mat3x3<f32>, 16>;
                    for (var k = 0u; k < 16u; k++) { blks[k] = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0)); }
                    blks[0] = bH00;
                    blks[4] = bH10; blks[1] = transpose(bH10);
                    blks[8] = bH20; blks[2] = transpose(bH20);
                    blks[5] = bH11;
                    blks[6] = bH12; blks[9] = transpose(bH12);
                    blks[7] = bH13; blks[13] = transpose(bH13);
                    blks[10] = bH22;
                    blks[11] = bH23; blks[14] = transpose(bH23);
                    blks[15] = bH33;

                    for (var bi = 0u; bi < 4u; bi++) {
                        for (var bj = 0u; bj < 4u; bj++) {
                            let M = blks[bi * 4u + bj];
                            for (var r = 0u; r < 3u; r++) {
                                for (var c = 0u; c < 3u; c++) {
                                    H12[(bi * 3u + r) * 12u + (bj * 3u + c)] = M[c][r];
                                }
                            }
                        }
                    }
                }

                let coeff1 = basePref * 2.0;
                for (var r = 0u; r < 12u; r++) {
                    for (var c = 0u; c < 12u; c++) {
                        H12[r * 12u + c] = coeff0 * H12[r * 12u + c] + coeff1 * g12[r] * g12[c];
                    }
                }
                if (mode.projectPD != 0u) {
                    makePDJacobi12(&H12);
                }
                var kSym = 0u;
                for (var r = 0u; r < 12u; r++) {
                    for (var c = r; c < 12u; c++) {
                        elemCacheBuf[outBase + 12u + kSym] = 0.5 * (H12[r * 12u + c] + H12[c * 12u + r]);
                        kSym++;
                    }
                }
            }
        }
    }

    let wgSum = reduceElemDF(tid, 64u, eBendLocal);
    if (tid == 0u && isGuardActive() && wgid.x < params.wgHinges) {
        let rBase = params.offReduceVec4 + params.maxWG + wgid.x;
        vertVecBuf[rBase] = vec4<f32>(wgSum, 0.0, 0.0);
    }
}

@compute @workgroup_size(256)
fn evalClothEdges(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let eIdx = gid.x;
    let isAct = isGuardActive() && ((params.energyMask & ENERGY_BARRIER) != 0u) && (params.cubeEnabled != 0u) && (params.kappa > 0.0);

    var eBarLocal = vec2<f32>(0.0);

    if (isAct && eIdx < params.numEdges) {
        let uIdx = topoBuf[params.offEdgeIndices + eIdx * 2u + 0u];
        let vIdx = topoBuf[params.offEdgeIndices + eIdx * 2u + 1u];
        let a = getPos(uIdx);
        let b = getPos(vIdx);
        let dHat = max(params.dHat, 1e-6);
        let sHat = dHat * dHat;

        var gE0 = vec3<f32>(0.0);
        var gE1 = vec3<f32>(0.0);
        var H6: array<f32, 36>;
        if (mode.computeHess != 0u) {
            for (var k = 0u; k < 36u; k++) { H6[k] = 0.0; }
        }

        let cLo = vec3<f32>(params.cubeCenterX - params.cubeHalfX - dHat, params.cubeCenterY - params.cubeHalfY - dHat, params.cubeCenterZ - params.cubeHalfZ - dHat);
        let cHi = vec3<f32>(params.cubeCenterX + params.cubeHalfX + dHat, params.cubeCenterY + params.cubeHalfY + dHat, params.cubeCenterZ + params.cubeHalfZ + dHat);
        let eLo = min(a, b);
        let eHi = max(a, b);

        if (all(eLo <= cHi) && all(eHi >= cLo)) {
            if (segmentIntersectsBox(a, b, 1e-5)) {
                simState.penetrationFlag = 1u;
                eBarLocal = dfFromF32(1e30);
            } else {
            let areaU = restBuf[params.offNodalArea + uIdx];
            let areaV = restBuf[params.offNodalArea + vIdx];
            let wEdge = activeScale() * params.kappa * 0.5 * (areaU + areaV);
            let lenSqCloth = restBuf[params.offEdgeRestLenSq + eIdx];

            for (var ce = 0u; ce < 12u; ce++) {
                let cIds = cubeEdgeIndices(ce);
                let ca = cubeCornerPos(cIds.x);
                let cb = cubeCornerPos(cIds.y);
                let info = computeEEDistance(a, b, ca, cb);
                if (info.distSq <= 0.0) {
                    simState.penetrationFlag = 1u;
                    eBarLocal = dfFromF32(1e30);
                    break;
                }
                if (info.distSq < sHat) {
                    // Eval mollifier
                    let ea = b - a;
                    let eb = cb - ca;
                    let cVec = cross(ea, eb);
                    let cVal = dot(cVec, cVec);
                    let cBar = 1e-3 * lenSqCloth * dot(eb, eb);
                    var mVal = 1.0; var mcVal = 0.0; var mccVal = 0.0;
                    var molActive = false;
                    var gradC0 = vec3<f32>(0.0); var gradC1 = vec3<f32>(0.0);
                    if (cBar > 1e-18 && cVal < cBar) {
                        molActive = true;
                        let t = cVal / cBar;
                        mVal = -t * t + 2.0 * t;
                        mcVal = 2.0 * (1.0 - t) / cBar;
                        mccVal = -2.0 / (cBar * cBar);
                        let Sb = skewMat(eb);
                        gradC0 = transpose(Sb) * cVec * 2.0;
                        gradC1 = -gradC0;
                    }

                    let bVal = wEdge * barrierSquaredVal(info.distSq, sHat);
                    eBarLocal = dfAdd(eBarLocal, dfFromF32(mVal * bVal));

                    if (mode.computeGrad != 0u || mode.computeHess != 0u) {
                        let bDeriv = wEdge * barrierSquaredDeriv(info.distSq, sHat);
                        let bHess = wEdge * barrierSquaredHess(info.distSq, sHat);
                        let c0 = 1.0 - info.u; let c1 = info.u;
                        let gS0 = (2.0 * c0) * info.diff;
                        let gS1 = (2.0 * c1) * info.diff;

                        if (mode.computeGrad != 0u) {
                            gE0 += (mVal * bDeriv) * gS0;
                            gE1 += (mVal * bDeriv) * gS1;
                            if (molActive) {
                                gE0 += (bVal * mcVal) * gradC0;
                                gE1 += (bVal * mcVal) * gradC1;
                            }
                        }

                        if (mode.computeHess != 0u) {
                            // Construct 6x6 Schur Hessian for cloth vertices (a, b)
                            var HS: array<f32, 36>;
                            for (var k = 0u; k < 36u; k++) { HS[k] = 0.0; }
                            var cs = array<f32, 2>(c0, c1);
                            for (var ia = 0u; ia < 2u; ia++) {
                                for (var ib = 0u; ib < 2u; ib++) {
                                    let diagM = 2.0 * cs[ia] * cs[ib];
                                    for (var d = 0u; d < 3u; d++) {
                                        HS[(ia * 3u + d) * 6u + (ib * 3u + d)] += diagM;
                                    }
                                }
                            }
                            if (info.uFree && info.vFree) {
                                let g00 = 2.0 * dot(ea, ea);
                                let g01 = -2.0 * dot(ea, eb);
                                let g11 = 2.0 * dot(eb, eb);
                                let det = g00 * g11 - g01 * g01;
                                var dcu = array<f32, 2>(-1.0, 1.0);
                                let fqu0 = (2.0 * dcu[0]) * info.diff + (2.0 * c0) * ea;
                                let fqu1 = (2.0 * dcu[1]) * info.diff + (2.0 * c1) * ea;
                                let fqv0 = (-2.0 * c0) * eb;
                                let fqv1 = (-2.0 * c1) * eb;
                                var fqus = array<vec3<f32>, 2>(fqu0, fqu1);
                                var fqvs = array<vec3<f32>, 2>(fqv0, fqv1);
                                if (det > 1e-14 * (g00 * g11 + 1e-18)) {
                                    let invD = 1.0 / det;
                                    let iG00 = g11 * invD; let iG01 = -g01 * invD; let iG11 = g00 * invD;
                                    for (var ia = 0u; ia < 2u; ia++) {
                                        for (var ib = 0u; ib < 2u; ib++) {
                                            let M = (outerMat3(fqus[ia], fqus[ib]) * iG00 +
                                                      outerMat3(fqus[ia], fqvs[ib]) * iG01 +
                                                      outerMat3(fqvs[ia], fqus[ib]) * iG01 +
                                                      outerMat3(fqvs[ia], fqvs[ib]) * iG11) * -1.0;
                                            for (var r = 0u; r < 3u; r++) {
                                                for (var c = 0u; c < 3u; c++) {
                                                    HS[(ia * 3u + r) * 6u + (ib * 3u + c)] += M[c][r];
                                                }
                                            }
                                        }
                                    }
                                } else if (g00 > 1e-16) {
                                    let invFuu = 1.0 / g00;
                                    for (var ia = 0u; ia < 2u; ia++) {
                                        for (var ib = 0u; ib < 2u; ib++) {
                                            let M = outerMat3(fqus[ia], fqus[ib]) * (-invFuu);
                                            for (var r = 0u; r < 3u; r++) {
                                                for (var c = 0u; c < 3u; c++) {
                                                    HS[(ia * 3u + r) * 6u + (ib * 3u + c)] += M[c][r];
                                                }
                                            }
                                        }
                                    }
                                }
                            } else if (info.uFree) {
                                let fuu = 2.0 * dot(ea, ea);
                                if (fuu > 1e-16) {
                                    let invFuu = 1.0 / fuu;
                                    var fqus = array<vec3<f32>, 2>(
                                        (-2.0) * info.diff + (2.0 * c0) * ea,
                                        (2.0) * info.diff + (2.0 * c1) * ea
                                    );
                                    for (var ia = 0u; ia < 2u; ia++) {
                                        for (var ib = 0u; ib < 2u; ib++) {
                                            let M = outerMat3(fqus[ia], fqus[ib]) * (-invFuu);
                                            for (var r = 0u; r < 3u; r++) {
                                                for (var c = 0u; c < 3u; c++) {
                                                    HS[(ia * 3u + r) * 6u + (ib * 3u + c)] += M[c][r];
                                                }
                                            }
                                        }
                                    }
                                }
                            } else if (info.vFree) {
                                let fvv = 2.0 * dot(eb, eb);
                                if (fvv > 1e-16) {
                                    let invFvv = 1.0 / fvv;
                                    var fqvs = array<vec3<f32>, 2>((-2.0 * c0) * eb, (-2.0 * c1) * eb);
                                    for (var ia = 0u; ia < 2u; ia++) {
                                        for (var ib = 0u; ib < 2u; ib++) {
                                            let M = outerMat3(fqvs[ia], fqvs[ib]) * (-invFvv);
                                            for (var r = 0u; r < 3u; r++) {
                                                for (var c = 0u; c < 3u; c++) {
                                                    HS[(ia * 3u + r) * 6u + (ib * 3u + c)] += M[c][r];
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            var gFlat = array<f32, 6>(gS0.x, gS0.y, gS0.z, gS1.x, gS1.y, gS1.z);
                            var gCFlat = array<f32, 6>(gradC0.x, gradC0.y, gradC0.z, gradC1.x, gradC1.y, gradC1.z);
                            var Hloc: array<f32, 36>;
                            for (var r = 0u; r < 6u; r++) {
                                for (var c = 0u; c < 6u; c++) {
                                    var valH = mVal * (bHess * gFlat[r] * gFlat[c] + bDeriv * HS[r * 6u + c]);
                                    if (molActive) {
                                        valH += (bDeriv * mcVal) * (gFlat[r] * gCFlat[c] + gCFlat[r] * gFlat[c])
                                              + (bVal * mccVal) * gCFlat[r] * gCFlat[c];
                                    }
                                    Hloc[r * 6u + c] = valH;
                                }
                            }
                            if (molActive) {
                                let Sb = skewMat(eb);
                                let J0 = Sb; let J1 = Sb * -1.0;
                                var Js = array<mat3x3<f32>, 2>(J0, J1);
                                for (var ia = 0u; ia < 2u; ia++) {
                                    for (var ib = 0u; ib < 2u; ib++) {
                                        let HC = (transpose(Js[ia]) * Js[ib]) * 2.0 * (bVal * mcVal);
                                        for (var r = 0u; r < 3u; r++) {
                                            for (var c = 0u; c < 3u; c++) {
                                                Hloc[(ia * 3u + r) * 6u + (ib * 3u + c)] += HC[c][r];
                                            }
                                        }
                                    }
                                }
                            }
                            if (mode.projectPD != 0u) {
                                makePDJacobi6(&Hloc);
                            }
                            for (var k = 0u; k < 36u; k++) { H6[k] += Hloc[k]; }
                        }
                    }
                }
            }
            }
        }

        let outBase = params.offEdgeCache + eIdx * EDGE_STRIDE;
        if (mode.computeGrad != 0u) {
            elemCacheBuf[outBase + 0u] = gE0.x; elemCacheBuf[outBase + 1u] = gE0.y; elemCacheBuf[outBase + 2u] = gE0.z;
            elemCacheBuf[outBase + 3u] = gE1.x; elemCacheBuf[outBase + 4u] = gE1.y; elemCacheBuf[outBase + 5u] = gE1.z;
        }
        if (mode.computeHess != 0u) {
            var kSym = 0u;
            for (var r = 0u; r < 6u; r++) {
                for (var c = r; c < 6u; c++) {
                    elemCacheBuf[outBase + 6u + kSym] = 0.5 * (H6[r * 6u + c] + H6[c * 6u + r]);
                    kSym++;
                }
            }
        }
    }

    let wgSum = reduceElemDF(tid, 256u, eBarLocal);
    if (tid == 0u && isGuardActive() && wgid.x < params.wgEdges) {
        let rBase = params.offReduceVec4 + 2u * params.maxWG + wgid.x;
        vertVecBuf[rBase] = vec4<f32>(wgSum, 0.0, 0.0);
    }
}
