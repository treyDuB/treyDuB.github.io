// Progressive Dynamics prolongation/restriction, velocity prolongation (VelPro),
// proxy diagonal Hessian assembly, sensitivity RHS/step updates, and target loss gradient.

const VV_POS: u32        = 0u;
const VV_PREV_POS: u32   = 1u;
const VV_TILDE_X: u32    = 2u;
const VV_VEL: u32        = 3u;
const VV_TRIAL_X: u32    = 4u;
const VV_GRAD: u32       = 5u;
const VV_SEARCH_DIR: u32 = 6u;
const VV_PCG_P: u32      = 9u;
const VV_PCG_AP: u32     = 10u;
const VV_DIAG_A: u32     = 11u;
const VV_DIAG_B: u32     = 12u;
const VV_INV_DIAG_A: u32 = 13u;
const VV_INV_DIAG_B: u32 = 14u;
const VV_FRIC_T0: u32    = 15u;
const VV_FRIC_T1: u32    = 16u;
const VV_FRIC_REF: u32   = 17u;
const VV_SENS_RHS: u32   = 18u;

struct ProlongParams {
    coarseVerts: u32,
    fineVerts: u32,
    coarseNPad: u32,
    fineNPad: u32,

    srcSlice: u32,
    dstSlice: u32,
    colIdx: u32,
    dim: u32,

    numTargets: u32,
    wgCoarse: u32,
    maxWG: u32,
    offCoarseReduceVec4: u32,

    dt: f32,
    scale: f32,
    muFriction: f32,
    epsVFriction: f32,

    hasFriction: u32,
    hasBarrier: u32,
    hasWind: u32,
    windColOffset: u32,

    windFactor: f32,
    offNodalMass: u32,
    offFineParentIdx: u32,
    offFineParentWt: u32,

    offCoarseChildOff: u32,
    offCoarseChildIdx: u32,
    offCoarseChildWt: u32,
    offTargetIdx: u32,

    offTargetPos4: u32,
    offNextFineParentIdx: u32,
    offNextFineParentWt: u32,
    isCoarseProxy: u32, // 1 if l < L, 0 if l == L
};

@group(0) @binding(0) var<uniform> pp: ProlongParams;
@group(0) @binding(1) var<storage, read> pDataU32: array<u32>;
@group(0) @binding(2) var<storage, read> pDataF32: array<f32>;
@group(0) @binding(3) var<storage, read_write> coarseVertVec: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> fineVertVec: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> coarseRest: array<f32>;
@group(0) @binding(6) var<storage, read_write> gPosBuf: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> gVelBuf: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> miscBuf: array<vec4<f32>>;

var<workgroup> wgPISum: array<vec2<f32>, 256>;

fn dfFromF32PI(x: f32) -> vec2<f32> { return vec2<f32>(x, 0.0); }
fn dfToF32PI(a: vec2<f32>) -> f32 { return a.x + a.y; }
fn dfAddPI(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = a.x + b.x;
    let v = s - a.x;
    let t = (b.x - v) + (a.x - (s - v)) + a.y + b.y;
    let hi = s + t;
    let lo = t - (hi - s);
    return vec2<f32>(hi, lo);
}

fn invert3x3PI(m: mat3x3<f32>) -> mat3x3<f32> {
    let c0 = cross(m[1], m[2]);
    let c1 = cross(m[2], m[0]);
    let c2 = cross(m[0], m[1]);
    let det = dot(m[0], c0);
    if (abs(det) < 1e-20) {
        return mat3x3<f32>(
            vec3<f32>(1.0 / max(m[0][0], 1e-8), 0.0, 0.0),
            vec3<f32>(0.0, 1.0 / max(m[1][1], 1e-8), 0.0),
            vec3<f32>(0.0, 0.0, 1.0 / max(m[2][2], 1e-8))
        );
    }
    let invDet = 1.0 / det;
    return transpose(mat3x3<f32>(c0 * invDet, c1 * invDet, c2 * invDet));
}

// 1. Prolongate slice srcSlice from coarseVertVec -> fineVertVec dstSlice (P_L^l * v)
@compute @workgroup_size(256)
fn prolongateVec(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= pp.fineVerts) { return; }
    let iBase = pp.offFineParentIdx + f * 4u;
    let wBase = pp.offFineParentWt + f * 4u;
    let sOff = pp.srcSlice * pp.coarseNPad;
    var acc = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let w = pDataF32[wBase + k];
        if (w != 0.0) {
            let c = pDataU32[iBase + k];
            acc += w * coarseVertVec[sOff + c].xyz;
        }
    }
    fineVertVec[pp.dstSlice * pp.fineNPad + f] = vec4<f32>(acc, 0.0);
}

// 2. Restrict & accumulate fineVertVec[srcSlice] via (P_L^l)^T onto coarseVertVec[dstSlice]
@compute @workgroup_size(256)
fn restrictVecAccum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= pp.coarseVerts) { return; }
    let begin = pDataU32[pp.offCoarseChildOff + c];
    let end = pDataU32[pp.offCoarseChildOff + c + 1u];
    let sOff = pp.srcSlice * pp.fineNPad;
    var acc = vec3<f32>(0.0);
    for (var k = begin; k < end; k++) {
        let f = pDataU32[pp.offCoarseChildIdx + k];
        let w = pDataF32[pp.offCoarseChildWt + k];
        acc += w * fineVertVec[sOff + f].xyz;
    }
    let dIdx = pp.dstSlice * pp.coarseNPad + c;
    coarseVertVec[dIdx] = vec4<f32>(coarseVertVec[dIdx].xyz + acc, 0.0);
}

// 3. Restrict fine diagonal blocks (sum_f w_{fc}^2 H_fine[f]) onto coarse diagA/B & update invDiagH
@compute @workgroup_size(256)
fn restrictProxyDiagH(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= pp.coarseVerts) { return; }
    let begin = pDataU32[pp.offCoarseChildOff + c];
    let end = pDataU32[pp.offCoarseChildOff + c + 1u];
    var addA = vec4<f32>(0.0);
    var addB = vec4<f32>(0.0);
    for (var k = begin; k < end; k++) {
        let f = pDataU32[pp.offCoarseChildIdx + k];
        let w = pDataF32[pp.offCoarseChildWt + k];
        let w2 = w * w;
        addA += w2 * fineVertVec[VV_DIAG_A * pp.fineNPad + f];
        addB += w2 * fineVertVec[VV_DIAG_B * pp.fineNPad + f];
    }
    // Combine coarse + restricted fine diagonals only for the Jacobi preconditioner (VV_INV_DIAG);
    // preserve VV_DIAG_A/B as purely coarse-level Hessian diagonal so spmvCloth does not double-count.
    let dA = coarseVertVec[VV_DIAG_A * pp.coarseNPad + c] + addA;
    let dB = coarseVertVec[VV_DIAG_B * pp.coarseNPad + c] + addB;

    let diagM = mat3x3<f32>(
        vec3<f32>(dA.x, dA.w, dB.x),
        vec3<f32>(dA.w, dA.y, dB.y),
        vec3<f32>(dB.x, dB.y, dA.z)
    );
    let invM = invert3x3PI(diagM);
    coarseVertVec[VV_INV_DIAG_A * pp.coarseNPad + c] = vec4<f32>(invM[0][0], invM[1][1], invM[2][2], invM[0][1]);
    coarseVertVec[VV_INV_DIAG_B * pp.coarseNPad + c] = vec4<f32>(invM[0][2], invM[1][2], 0.0, 0.0);
}

// 4. Recompute dot(p_coarse, Ap_coarse) into coarse reduction scratch after Proxy SpMV restrict
@compute @workgroup_size(256)
fn reduceProxyPAp(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let v = gid.x;
    var pAp = vec2<f32>(0.0);
    if (v < pp.coarseVerts) {
        let pv = coarseVertVec[VV_PCG_P * pp.coarseNPad + v].xyz;
        let apv = coarseVertVec[VV_PCG_AP * pp.coarseNPad + v].xyz;
        pAp = dfFromF32PI(dot(pv, apv));
    }
    wgPISum[tid] = pAp;
    for (var s = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) { wgPISum[tid] = dfAddPI(wgPISum[tid], wgPISum[tid + s]); }
    }
    workgroupBarrier();
    if (tid == 0u && wgid.x < pp.wgCoarse) {
        coarseVertVec[pp.offCoarseReduceVec4 + 7u * pp.maxWG + wgid.x] = vec4<f32>(wgPISum[0], 0.0, 0.0);
    }
}

// 5. Velocity Prolongation (VelPro): tildeX_finer = x_finer + P_{l+1}^l (x_coarse_next - x_coarse_curr)
// miscBuf[0 .. coarseVerts) = x_coarse_curr, miscBuf[coarseNPad .. coarseNPad + coarseVerts) = x_coarse_next
// fineVertVec holds the finer level buffers here!
@compute @workgroup_size(256)
fn velProBuildTildeX(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= pp.fineVerts) { return; }
    let iBase = pp.offNextFineParentIdx + f * 4u;
    let wBase = pp.offNextFineParentWt + f * 4u;
    var dx = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let w = pDataF32[wBase + k];
        if (w != 0.0) {
            let c = pDataU32[iBase + k];
            let x0 = miscBuf[c].xyz;
            let x1 = miscBuf[pp.coarseNPad + c].xyz;
            dx += w * (x1 - x0);
        }
    }
    let xf = fineVertVec[VV_POS * pp.fineNPad + f].xyz;
    fineVertVec[VV_PREV_POS * pp.fineNPad + f] = vec4<f32>(xf, 0.0);
    fineVertVec[VV_TILDE_X * pp.fineNPad + f] = vec4<f32>(xf + dx, 0.0);
}

// 6. Inverse Sensitivity RHS Builder: rhs = M * (G_pos + dt * G_vel) + H_fric * G_pos + directWind
@compute @workgroup_size(256)
fn buildSensitivityRHS(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= pp.coarseVerts) { return; }
    let cPad = pp.coarseNPad;
    let col = pp.colIdx;
    let mass = coarseRest[pp.offNodalMass + v];
    let gp = gPosBuf[col * cPad + v].xyz;
    let gv = gVelBuf[col * cPad + v].xyz;
    var rhs = mass * (gp + pp.dt * gv);

    // Lagged friction reference sensitivity (+H_fric * G_pos)
    if (pp.hasFriction != 0u && pp.hasBarrier != 0u && pp.muFriction > 0.0) {
        let fT0 = coarseVertVec[VV_FRIC_T0 * cPad + v];
        let fT1 = coarseVertVec[VV_FRIC_T1 * cPad + v];
        let lam = fT0.w;
        if (lam > 0.0 && fT1.w > 0.5) {
            let x = coarseVertVec[VV_POS * cPad + v].xyz;
            let refPos = coarseVertVec[VV_FRIC_REF * cPad + v].xyz;
            let t0 = fT0.xyz;
            let t1 = fT1.xyz;
            let dx = x - refPos;
            let ux = dot(dx, t0);
            let uy = dot(dx, t1);
            let uSq = ux * ux + uy * uy;
            let u = sqrt(uSq);
            let u0 = max(pp.dt * pp.epsVFriction, 1e-6);
            let pref = pp.scale * pp.muFriction * lam;

            var h00 = 0.0; var h01 = 0.0; var h11 = 0.0;
            if (u < u0) {
                let invU0Sq = 1.0 / (u0 * u0);
                let f1 = 2.0 / u0 - u * invU0Sq;
                if (u > 1e-10) {
                    let c = invU0Sq / u;
                    h00 = f1 - c * ux * ux;
                    h01 = -c * ux * uy;
                    h11 = f1 - c * uy * uy;
                } else {
                    h00 = 2.0 / u0; h11 = 2.0 / u0;
                }
            } else {
                let invU = 1.0 / max(u, 1e-12);
                let invU3 = invU / max(uSq, 1e-24);
                h00 = invU - ux * ux * invU3;
                h01 = -ux * uy * invU3;
                h11 = invU - uy * uy * invU3;
            }
            let g0 = dot(t0, gp);
            let g1 = dot(t1, gp);
            let wg0 = (h00 * g0 + h01 * g1) * pref;
            let wg1 = (h01 * g0 + h11 * g1) * pref;
            rhs += wg0 * t0 + wg1 * t1;
        }
    }

    // Direct wind sensitivity: +scale * mass * windFactor * e_axis
    if (pp.hasWind != 0u && col >= pp.windColOffset && col < pp.windColOffset + 3u) {
        let axis = col - pp.windColOffset;
        let wVal = pp.scale * mass * pp.windFactor;
        if (axis == 0u) { rhs.x += wVal; }
        else if (axis == 1u) { rhs.y += wVal; }
        else { rhs.z += wVal; }
    }

    coarseVertVec[VV_SENS_RHS * cPad + v] = vec4<f32>(rhs, 0.0);
}

@compute @workgroup_size(256)
fn commitSensitivityCol(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= pp.coarseVerts) { return; }
    let cPad = pp.coarseNPad;
    let col = pp.colIdx;
    let gNext = coarseVertVec[VV_SEARCH_DIR * cPad + v].xyz;
    let gPrev = gPosBuf[col * cPad + v].xyz;
    if (pp.dt > 0.0) {
        gVelBuf[col * cPad + v] = vec4<f32>((gNext - gPrev) / pp.dt, 0.0);
    }
    gPosBuf[col * cPad + v] = vec4<f32>(gNext, 0.0);
}

// 7. Prolongate sensitivity column `colIdx` onto miscBuf[colIdx * fineNPad + f] when l < L
@compute @workgroup_size(256)
fn prolongateSensCol(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= pp.fineVerts) { return; }
    let iBase = pp.offFineParentIdx + f * 4u;
    let wBase = pp.offFineParentWt + f * 4u;
    let cOff = pp.colIdx * pp.coarseNPad;
    var acc = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let w = pDataF32[wBase + k];
        if (w != 0.0) {
            let c = pDataU32[iBase + k];
            acc += w * gPosBuf[cOff + c].xyz;
        }
    }
    miscBuf[pp.colIdx * pp.fineNPad + f] = vec4<f32>(acc, 0.0);
}

// Clear a slice in coarseVertVec (or zero gPos/gVel across columns)
@compute @workgroup_size(256)
fn zeroCoarseSlice(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= pp.coarseVerts) { return; }
    coarseVertVec[pp.dstSlice * pp.coarseNPad + v] = vec4<f32>(0.0);
}

// Initialize gPos = 0, gVel for V0 / V0_WIND / V0_4 / WIND on active level
// pp.colIdx encodes paramType: 0=V0, 1=WIND, 2=V0_WIND, 3=V0_4; pp.dim = nSeg on coarse level
@compute @workgroup_size(256)
fn initSensConditions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= pp.coarseVerts) { return; }
    let cPad = pp.coarseNPad;
    let pType = pp.colIdx;
    for (var d = 0u; d < 12u; d++) {
        gPosBuf[d * cPad + v] = vec4<f32>(0.0);
        gVelBuf[d * cPad + v] = vec4<f32>(0.0);
    }
    if (pType == 0u || pType == 2u) {
        gVelBuf[0u * cPad + v].x = 1.0;
        gVelBuf[1u * cPad + v].y = 1.0;
        gVelBuf[2u * cPad + v].z = 1.0;
    } else if (pType == 3u) {
        let nSeg = max(1u, pp.dim);
        let verts1D = nSeg + 1u;
        let i = v % verts1D;
        let j = v / verts1D;
        let uCoord = f32(i) / f32(nSeg);
        let vCoord = f32(j) / f32(nSeg);
        var w = array<f32, 4>(
            (1.0 - uCoord) * (1.0 - vCoord),
            uCoord * (1.0 - vCoord),
            (1.0 - uCoord) * vCoord,
            uCoord * vCoord
        );
        for (var c = 0u; c < 4u; c++) {
            gVelBuf[(c * 3u + 0u) * cPad + v].x = w[c];
            gVelBuf[(c * 3u + 1u) * cPad + v].y = w[c];
            gVelBuf[(c * 3u + 2u) * cPad + v].z = w[c];
        }
    }
}

// 8. Evaluate Target Position Loss & Sensitivity Gradient (single workgroup covers up to 256 targets cleanly)
@compute @workgroup_size(256)
fn evalTargetObjective(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let nT = pp.numTargets;
    let invT = select(1.0, 1.0 / f32(nT), nT > 0u);

    var lossLocal = vec2<f32>(0.0);
    var gradLocal: array<vec2<f32>, 12>;
    for (var d = 0u; d < 12u; d++) { gradLocal[d] = vec2<f32>(0.0); }

    for (var t = tid; t < nT; t += 256u) {
        let vFine = pDataU32[pp.offTargetIdx + t];
        var xF: vec3<f32>;
        if (pp.isCoarseProxy != 0u) {
            xF = fineVertVec[VV_POS * pp.fineNPad + vFine].xyz;
        } else {
            xF = coarseVertVec[VV_POS * pp.coarseNPad + vFine].xyz;
        }
        let tb = pp.offTargetPos4 + t * 4u;
        let xStar = vec3<f32>(pDataF32[tb], pDataF32[tb + 1u], pDataF32[tb + 2u]);
        let diff = xF - xStar;
        lossLocal = dfAddPI(lossLocal, dfFromF32PI(0.5 * invT * dot(diff, diff)));

        for (var d = 0u; d < pp.dim; d++) {
            var gd: vec3<f32>;
            if (pp.isCoarseProxy != 0u) {
                // Fine prolongated sensitivity columns sit in miscBuf (starting at d * fineNPad)
                gd = miscBuf[d * pp.fineNPad + vFine].xyz;
            } else {
                gd = gPosBuf[d * pp.coarseNPad + vFine].xyz;
            }
            gradLocal[d] = dfAddPI(gradLocal[d], dfFromF32PI(invT * dot(diff, gd)));
        }
    }

    wgPISum[tid] = lossLocal;
    for (var s = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) { wgPISum[tid] = dfAddPI(wgPISum[tid], wgPISum[tid + s]); }
    }
    workgroupBarrier();
    if (tid == 0u) {
        // Store result in miscBuf[13 * fineNPad + 0 .. 3]
        let outBase = 13u * pp.fineNPad;
        miscBuf[outBase + 0u].x = dfToF32PI(wgPISum[0]);
    }

    for (var d = 0u; d < pp.dim; d++) {
        wgPISum[tid] = gradLocal[d];
        for (var s = 128u; s > 0u; s = s >> 1u) {
            workgroupBarrier();
            if (tid < s) { wgPISum[tid] = dfAddPI(wgPISum[tid], wgPISum[tid + s]); }
        }
        workgroupBarrier();
        if (tid == 0u) {
            let outBase = 13u * pp.fineNPad + 1u + (d / 4u);
            let val = dfToF32PI(wgPISum[0]);
            let lane = d % 4u;
            if (lane == 0u) { miscBuf[outBase].x = val; }
            else if (lane == 1u) { miscBuf[outBase].y = val; }
            else if (lane == 2u) { miscBuf[outBase].z = val; }
            else { miscBuf[outBase].w = val; }
        }
    }
}
