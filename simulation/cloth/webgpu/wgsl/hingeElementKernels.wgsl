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
