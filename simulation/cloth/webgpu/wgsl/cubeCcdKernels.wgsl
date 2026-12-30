var<workgroup> wgConMin: array<f32, 256>;
fn reduceConMin(tid: u32, val: f32) -> f32 {
    wgConMin[tid] = val;
    for (var s = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) {
            wgConMin[tid] = min(wgConMin[tid], wgConMin[tid + s]);
        }
    }
    workgroupBarrier();
    return wgConMin[0];
}
fn accdPTPair(p0: array<vec3<f32>, 4>, d: array<vec3<f32>, 4>) -> f32 {
    let avgD = (d[0] + d[1] + d[2] + d[3]) * 0.25;
    let lA = length(d[0] - avgD);
    let lB = max(length(d[1] - avgD), max(length(d[2] - avgD), length(d[3] - avgD)));
    let L = lA + lB;
    if (L < 1e-12) { return 1.0; }
    var cur = computePTDistance(p0[0], p0[1], p0[2], p0[3]);
    var dist = sqrt(max(0.0, cur.distSq));
    if (dist <= 1e-12) { return 1e-6; }
    let g = 0.1 * dist;
    var toc = 0.0;
    for (var it = 0u; it < 16u; it++) {
        toc += (0.9 * dist) / L;
        if (toc >= 1.0) { return 1.0; }
        cur = computePTDistance(p0[0] + toc * d[0], p0[1] + toc * d[1], p0[2] + toc * d[2], p0[3] + toc * d[3]);
        dist = sqrt(max(0.0, cur.distSq));
        if (dist <= g) { return max(1e-6, 0.9 * toc); }
    }
    return max(1e-6, 0.9 * toc);
}

@compute @workgroup_size(256)
fn ccdCubePT(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let fIdx = gid.x;
    let isAct = (simState.newtonActive != 0u) && ((params.energyMask & ENERGY_BARRIER) != 0u) && (params.cubeEnabled != 0u);
    var localAlpha = 1.0;

    if (isAct && fIdx < params.numFaces) {
        let nPad = params.nPad;
        let fBase = params.offFaceIndices + fIdx * 3u;
        let v0 = topoBuf[fBase + 0u];
        let v1 = topoBuf[fBase + 1u];
        let v2 = topoBuf[fBase + 2u];
        let x0 = vertVecBuf[VV_POS * nPad + v0].xyz;
        let x1 = vertVecBuf[VV_POS * nPad + v1].xyz;
        let x2 = vertVecBuf[VV_POS * nPad + v2].xyz;
        let d0 = vertVecBuf[VV_SEARCH_DIR * nPad + v0].xyz;
        let d1 = vertVecBuf[VV_SEARCH_DIR * nPad + v1].xyz;
        let d2 = vertVecBuf[VV_SEARCH_DIR * nPad + v2].xyz;

        let tLo = min(min(min(x0, x0 + d0), min(x1, x1 + d1)), min(x2, x2 + d2)) - vec3<f32>(1e-4);
        let tHi = max(max(max(x0, x0 + d0), max(x1, x1 + d1)), max(x2, x2 + d2)) + vec3<f32>(1e-4);
        let c = vec3<f32>(params.cubeCenterX, params.cubeCenterY, params.cubeCenterZ);
        let r = vec3<f32>(params.cubeHalfX, params.cubeHalfY, params.cubeHalfZ);
        if (all(tLo <= c + r) && all(tHi >= c - r)) {
            let zero = vec3<f32>(0.0);
            for (var ci = 0u; ci < 8u; ci++) {
                let corner = cubeCornerPos(ci);
                localAlpha = min(localAlpha, accdPTPair(
                    array<vec3<f32>, 4>(corner, x0, x1, x2),
                    array<vec3<f32>, 4>(zero, d0, d1, d2)
                ));
            }
        }
    }

    let wgMin = reduceConMin(tid, localAlpha);
    if (tid == 0u && wgid.x < params.wgFaces) {
        vertVecBuf[params.offReduceVec4 + 8u * params.maxWG + wgid.x].x = wgMin;
    }
}
fn accdEEPair(p0: array<vec3<f32>, 4>, d: array<vec3<f32>, 4>) -> f32 {
    let avgD = (d[0] + d[1] + d[2] + d[3]) * 0.25;
    let lA = max(length(d[0] - avgD), length(d[1] - avgD));
    let lB = max(length(d[2] - avgD), length(d[3] - avgD));
    let L = lA + lB;
    if (L < 1e-12) { return 1.0; }
    var cur = computeEEDistance(p0[0], p0[1], p0[2], p0[3]);
    var dist = sqrt(max(0.0, cur.distSq));
    if (dist <= 1e-12) { return 1e-6; }
    let g = 0.1 * dist;
    var toc = 0.0;
    for (var it = 0u; it < 16u; it++) {
        toc += (0.9 * dist) / L;
        if (toc >= 1.0) { return 1.0; }
        cur = computeEEDistance(p0[0] + toc * d[0], p0[1] + toc * d[1], p0[2] + toc * d[2], p0[3] + toc * d[3]);
        dist = sqrt(max(0.0, cur.distSq));
        if (dist <= g) { return max(1e-6, 0.9 * toc); }
    }
    return max(1e-6, 0.9 * toc);
}

@compute @workgroup_size(256)
fn ccdCubeEE(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let eIdx = gid.x;
    let isAct = (simState.newtonActive != 0u) && ((params.energyMask & ENERGY_BARRIER) != 0u) && (params.cubeEnabled != 0u);
    var localAlpha = 1.0;

    if (isAct && eIdx < params.numEdges) {
        let nPad = params.nPad;
        let u = topoBuf[params.offEdgeIndices + eIdx * 2u + 0u];
        let v = topoBuf[params.offEdgeIndices + eIdx * 2u + 1u];
        let x0 = vertVecBuf[VV_POS * nPad + u].xyz;
        let x1 = vertVecBuf[VV_POS * nPad + v].xyz;
        let d0 = vertVecBuf[VV_SEARCH_DIR * nPad + u].xyz;
        let d1 = vertVecBuf[VV_SEARCH_DIR * nPad + v].xyz;
        let loE = min(min(x0, x0 + d0), min(x1, x1 + d1)) - vec3<f32>(1e-4);
        let hiE = max(max(x0, x0 + d0), max(x1, x1 + d1)) + vec3<f32>(1e-4);
        let c = vec3<f32>(params.cubeCenterX, params.cubeCenterY, params.cubeCenterZ);
        let r = vec3<f32>(params.cubeHalfX, params.cubeHalfY, params.cubeHalfZ);
        if (all(loE <= c + r) && all(hiE >= c - r)) {
            let zero = vec3<f32>(0.0);
            for (var ce = 0u; ce < 12u; ce++) {
                let cIds = cubeEdgeIndices(ce);
                let ca = cubeCornerPos(cIds.x);
                let cb = cubeCornerPos(cIds.y);
                localAlpha = min(localAlpha, accdEEPair(
                    array<vec3<f32>, 4>(x0, x1, ca, cb),
                    array<vec3<f32>, 4>(d0, d1, zero, zero)
                ));
            }
        }
    }

    let wgMin = reduceConMin(tid, localAlpha);
    if (tid == 0u && wgid.x < params.wgEdges) {
        vertVecBuf[params.offReduceVec4 + 8u * params.maxWG + wgid.x].y = wgMin;
    }
}

