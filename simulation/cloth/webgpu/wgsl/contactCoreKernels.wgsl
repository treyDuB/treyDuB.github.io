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

// ---------------------------------------------------------------------------
// Lagged Friction Contact Capture (called once at start of step)
// ---------------------------------------------------------------------------
@compute @workgroup_size(256)
fn updateFrictionContacts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= params.numVerts) { return; }

    let nPad = params.nPad;
    if ((params.energyMask & ENERGY_BARRIER) == 0u || (params.energyMask & ENERGY_FRICTION) == 0u || params.muFriction <= 0.0 || params.kappa <= 0.0) {
        vertVecBuf[VV_FRIC_T0 * nPad + v] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        vertVecBuf[VV_FRIC_T1 * nPad + v] = vec4<f32>(0.0, 0.0, 1.0, 0.0);
        return;
    }

    let x = vertVecBuf[VV_POS * nPad + v].xyz;
    let area = restBuf[params.offNodalArea + v];
    let dHat = max(params.dHat, 1e-6);

    var bestLambda = 0.0;
    var bestT0 = vec3<f32>(1.0, 0.0, 0.0);
    var bestT1 = vec3<f32>(0.0, 0.0, 1.0);

    if (params.hasFloor != 0u) {
        let d = x.y - params.floorY;
        if (d > 0.0 && d < dHat) {
            let lam = -params.kappa * area * barrierLinearDeriv(d, dHat);
            if (lam > bestLambda) {
                bestLambda = lam;
                bestT0 = vec3<f32>(1.0, 0.0, 0.0);
                bestT1 = vec3<f32>(0.0, 0.0, 1.0);
            }
        }
    }

    if (params.cubeEnabled != 0u) {
        let bd = evalBoxDistance(x);
        if (bd.dist > 0.0 && bd.dist < dHat) {
            let lam = -params.kappa * area * barrierLinearDeriv(bd.dist, dHat);
            if (lam > 0.0) {
                let seed = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(bd.normal.x) < 0.8);
                let t0 = normalize(cross(bd.normal, seed));
                let t1 = cross(bd.normal, t0);
                // Combine cube normal force with floor if near both
                bestLambda += lam;
                bestT0 = t0;
                bestT1 = t1;
            }
        }
    }

    vertVecBuf[VV_FRIC_T0 * nPad + v] = vec4<f32>(bestT0, bestLambda);
    vertVecBuf[VV_FRIC_T1 * nPad + v] = vec4<f32>(bestT1, select(0.0, 1.0, bestLambda > 0.0));
    vertVecBuf[VV_FRIC_REF * nPad + v] = vec4<f32>(x, 0.0);
}

// ---------------------------------------------------------------------------
// Conservative CCD Step Size Filtering (Floor + Cube AABB + Self ACCD)
// ---------------------------------------------------------------------------
@compute @workgroup_size(256)
fn ccdVertices(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let v = gid.x;
    let isAct = (simState.newtonActive != 0u) && ((params.energyMask & ENERGY_BARRIER) != 0u);
    var localAlpha = 1.0;

    if (isAct && v < params.numVerts) {
        let nPad = params.nPad;
        let x = vertVecBuf[VV_POS * nPad + v].xyz;
        let p = vertVecBuf[VV_SEARCH_DIR * nPad + v].xyz;

        if (params.hasFloor != 0u && p.y < -1e-12) {
            let d = x.y - params.floorY;
            if (d <= 0.0) {
                localAlpha = min(localAlpha, 1e-6);
            } else {
                let hit = 0.9 * (d / (-p.y));
                if (hit < 1.0) { localAlpha = min(localAlpha, max(hit, 1e-6)); }
            }
        }

        if (params.cubeEnabled != 0u) {
            var tMin = 0.0;
            var tMax = 1.0;
            var hitPossible = true;
            let c = vec3<f32>(params.cubeCenterX, params.cubeCenterY, params.cubeCenterZ);
            let r = vec3<f32>(params.cubeHalfX, params.cubeHalfY, params.cubeHalfZ);
            let lo = c - r;
            let hi = c + r;
            for (var k = 0u; k < 3u; k++) {
                let pk = p[k];
                let xk = x[k];
                if (abs(pk) < 1e-12) {
                    if (xk <= lo[k] || xk >= hi[k]) { hitPossible = false; }
                } else {
                    let invD = 1.0 / pk;
                    var t0 = (lo[k] - xk) * invD;
                    var t1 = (hi[k] - xk) * invD;
                    if (t0 > t1) { let tmp = t0; t0 = t1; t1 = tmp; }
                    tMin = max(tMin, t0);
                    tMax = min(tMax, t1);
                    if (tMin > tMax) { hitPossible = false; }
                }
            }
            if (hitPossible && tMin <= tMax && tMax >= 0.0 && tMin <= 1.0) {
                let aCube = select(1e-6, 0.9 * tMin, tMin > 0.0);
                localAlpha = min(localAlpha, max(aCube, 1e-6));
            }
        }
    }

    let wgMin = reduceConMin(tid, localAlpha);
    if (tid == 0u && wgid.x < params.wgVerts) {
        vertVecBuf[params.offReduceVec4 + 7u * params.maxWG + wgid.x].z = wgMin;
    }
}
