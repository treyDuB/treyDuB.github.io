// Vertex-gather energy/gradient/Hessian assembly, matrix-free SpMV, block-Jacobi PCG,
// Newton convergence check, Armijo line search, and kinematics finalization.

var<workgroup> wgVDF0: array<vec2<f32>, 256>;
var<workgroup> wgVDF1: array<vec2<f32>, 256>;
var<workgroup> wgVMax: array<f32, 256>;

fn reduceVDF(tid: u32, val: vec2<f32>) -> vec2<f32> {
    wgVDF0[tid] = val;
    for (var s = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) { wgVDF0[tid] = dfAdd(wgVDF0[tid], wgVDF0[tid + s]); }
    }
    workgroupBarrier();
    return wgVDF0[0];
}

fn reduceVPairDF(tid: u32, v0: vec2<f32>, v1: vec2<f32>) {
    wgVDF0[tid] = v0;
    wgVDF1[tid] = v1;
    for (var s = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) {
            wgVDF0[tid] = dfAdd(wgVDF0[tid], wgVDF0[tid + s]);
            wgVDF1[tid] = dfAdd(wgVDF1[tid], wgVDF1[tid + s]);
        }
    }
    workgroupBarrier();
}

fn reduceVMax(tid: u32, val: f32) -> f32 {
    wgVMax[tid] = val;
    for (var s = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) { wgVMax[tid] = max(wgVMax[tid], wgVMax[tid + s]); }
    }
    workgroupBarrier();
    return wgVMax[0];
}

@compute @workgroup_size(256)
fn evalVertices(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let v = gid.x;
    let isAct = isGuardActive();

    var eInertia = vec2<f32>(0.0);
    var eGravity = vec2<f32>(0.0);
    var eDBC     = vec2<f32>(0.0);
    var eWind    = vec2<f32>(0.0);
    var eBarV    = vec2<f32>(0.0);
    var eFric    = vec2<f32>(0.0);

    if (isAct && v < params.numVerts) {
        let nPad = params.nPad;
        let x = getPos(v);
        let mass = restBuf[params.offNodalMass + v];
        let area = restBuf[params.offNodalArea + v];
        let sc = activeScale();

        var g = vec3<f32>(0.0);
        // Symmetric 3x3 diag: Hxx, Hyy, Hzz, Hxy, Hxz, Hyz
        var dA = vec4<f32>(0.0);
        var dB = vec4<f32>(0.0);

        // 1. Inertia
        if ((params.energyMask & ENERGY_INERTIA) != 0u) {
            let tilde = vertVecBuf[VV_TILDE_X * nPad + v].xyz;
            let diff = x - tilde;
            eInertia = dfFromF32(0.5 * mass * dot(diff, diff));
            if (mode.computeGrad != 0u) { g += mass * diff; }
            if (mode.computeHess != 0u) {
                dA.x += mass; dA.y += mass; dA.z += mass;
            }
        }

        // 2. Gravity
        if ((params.energyMask & ENERGY_GRAVITY) != 0u) {
            let grav = vec3<f32>(0.0, params.gravityY, 0.0);
            eGravity = dfFromF32(-mass * dot(grav, x) * sc);
            if (mode.computeGrad != 0u) { g += (-mass * sc) * grav; }
        }

        // 3. DBC Penalty
        if ((params.energyMask & ENERGY_DBC) != 0u && topoBuf[params.offDbcMask + v] != 0u) {
            let tb = params.offDbcTargets4 + v * 4u;
            let tgt = vec3<f32>(restBuf[tb], restBuf[tb + 1u], restBuf[tb + 2u]);
            let diff = x - tgt;
            let k = simState.kDBC * mass;
            eDBC = dfFromF32(0.5 * k * dot(diff, diff));
            if (mode.computeGrad != 0u) { g += k * diff; }
            if (mode.computeHess != 0u) { dA.x += k; dA.y += k; dA.z += k; }
        }

        // 4. Wind
        if ((params.energyMask & ENERGY_WIND) != 0u && params.windType != 0u) {
            let wind = vec3<f32>(params.windX, params.windY, params.windZ);
            eWind = dfFromF32(-mass * dot(wind, x) * sc);
            if (mode.computeGrad != 0u) { g += (-mass * sc) * wind; }
        }

        // 5. Nodal Barriers (Floor + Cube Vertex-Box SDF)
        if ((params.energyMask & ENERGY_BARRIER) != 0u && params.kappa > 0.0) {
            let dHat = max(params.dHat, 1e-6);
            if (params.hasFloor != 0u) {
                let d = x.y - params.floorY;
                if (d <= 0.0) {
                    simState.penetrationFlag = 1u;
                    eBarV = dfFromF32(1e30);
                } else if (d < dHat) {
                    let w = sc * params.kappa * area;
                    eBarV = dfAdd(eBarV, dfFromF32(w * barrierLinearVal(d, dHat)));
                    if (mode.computeGrad != 0u) { g.y += w * barrierLinearDeriv(d, dHat); }
                    if (mode.computeHess != 0u) { dA.y += w * barrierLinearHess(d, dHat); }
                }
            }
            if (params.cubeEnabled != 0u) {
                let bd = evalBoxDistance(x);
                if (bd.dist <= 0.0) {
                    simState.penetrationFlag = 1u;
                    eBarV = dfFromF32(1e30);
                } else if (bd.dist < dHat) {
                    let w = sc * params.kappa * area;
                    eBarV = dfAdd(eBarV, dfFromF32(w * barrierLinearVal(bd.dist, dHat)));
                    let bp = w * barrierLinearDeriv(bd.dist, dHat);
                    let bpp = w * barrierLinearHess(bd.dist, dHat);
                    if (mode.computeGrad != 0u) { g += bp * bd.normal; }
                    if (mode.computeHess != 0u) {
                        let invD = 1.0 / bd.dist;
                        let n = bd.normal;
                        let coef = bp * invD;
                        let Hn = outerMat3(n, n) * (bpp - coef) +
                            mat3x3<f32>(
                                vec3<f32>(coef * bd.activeMask.x, 0.0, 0.0),
                                vec3<f32>(0.0, coef * bd.activeMask.y, 0.0),
                                vec3<f32>(0.0, 0.0, coef * bd.activeMask.z)
                            );
                        dA.x += Hn[0][0]; dA.y += Hn[1][1]; dA.z += Hn[2][2];
                        dA.w += Hn[0][1]; dB.x += Hn[0][2]; dB.y += Hn[1][2];
                    }
                }
            }
        }

        // 6. Lagged Friction
        if ((params.energyMask & ENERGY_FRICTION) != 0u && (params.energyMask & ENERGY_BARRIER) != 0u && params.muFriction > 0.0) {
            let fT0 = vertVecBuf[VV_FRIC_T0 * nPad + v];
            let fT1 = vertVecBuf[VV_FRIC_T1 * nPad + v];
            let lam = fT0.w;
            if (lam > 0.0 && fT1.w > 0.5) {
                let refPos = vertVecBuf[VV_FRIC_REF * nPad + v].xyz;
                let t0 = fT0.xyz;
                let t1 = fT1.xyz;
                let dx = x - refPos;
                let ux = dot(dx, t0);
                let uy = dot(dx, t1);
                let uSq = ux * ux + uy * uy;
                let u = sqrt(uSq);
                let u0 = max(params.dt * params.epsVFriction, 1e-6);
                let pref = sc * params.muFriction * lam;

                var f0 = 0.0;
                if (u >= u0) {
                    f0 = u - u0 / 3.0;
                } else {
                    let invU0 = 1.0 / u0;
                    f0 = -(uSq * u) * (invU0 * invU0) / 3.0 + uSq * invU0;
                }
                eFric = dfFromF32(pref * f0);

                if (mode.computeGrad != 0u) {
                    let f1 = select(2.0 / u0 - u / (u0 * u0), 1.0 / max(u, 1e-12), u >= u0);
                    g += (pref * f1) * (ux * t0 + uy * t1);
                }
                if (mode.computeHess != 0u) {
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
                            h00 = 2.0 / u0;
                            h11 = 2.0 / u0;
                        }
                    } else {
                        let invU = 1.0 / max(u, 1e-12);
                        let invU3 = invU / max(uSq, 1e-24);
                        h00 = invU - ux * ux * invU3;
                        h01 = -ux * uy * invU3;
                        h11 = invU - uy * uy * invU3;
                    }
                    let M = (outerMat3(t0, t0) * h00 +
                             (outerMat3(t0, t1) + outerMat3(t1, t0)) * h01 +
                             outerMat3(t1, t1) * h11) * pref;
                    dA.x += M[0][0]; dA.y += M[1][1]; dA.z += M[2][2];
                    dA.w += M[0][1]; dB.x += M[0][2]; dB.y += M[1][2];
                }
            }
        }

        // Gather incident triangle contributions (Membrane + Cube-Corner PT Barrier)
        let hasTriContrib = ((params.energyMask & ENERGY_MEMBRANE) != 0u && params.stretchStiff > 0.0) ||
                            ((params.energyMask & ENERGY_BARRIER) != 0u && params.cubeEnabled != 0u && params.kappa > 0.0);
        if (mode.computeGrad != 0u || mode.computeHess != 0u) {
            if (hasTriContrib) {
                let triB = topoBuf[params.offVertTriOffsets + v];
                let triE = topoBuf[params.offVertTriOffsets + v + 1u];
                for (var k = triB; k < triE; k++) {
                    let triIdx = topoBuf[params.offVertTriItems + k * 2u + 0u];
                    let slot = topoBuf[params.offVertTriItems + k * 2u + 1u];
                    let cBase = params.offTriCache + triIdx * TRI_STRIDE;
                    if (mode.computeGrad != 0u) {
                        let s3 = slot * 3u;
                        g += vec3<f32>(elemCacheBuf[cBase + s3], elemCacheBuf[cBase + s3 + 1u], elemCacheBuf[cBase + s3 + 2u]);
                    }
                    if (mode.computeHess != 0u) {
                        let hOff = cBase + 9u;
                        let r0 = slot * 3u;
                        dA.x += elemCacheBuf[hOff + symOffset(r0, r0, 9u)];
                        dA.y += elemCacheBuf[hOff + symOffset(r0 + 1u, r0 + 1u, 9u)];
                        dA.z += elemCacheBuf[hOff + symOffset(r0 + 2u, r0 + 2u, 9u)];
                        dA.w += elemCacheBuf[hOff + symOffset(r0, r0 + 1u, 9u)];
                        dB.x += elemCacheBuf[hOff + symOffset(r0, r0 + 2u, 9u)];
                        dB.y += elemCacheBuf[hOff + symOffset(r0 + 1u, r0 + 2u, 9u)];
                    }
                }
            }

            // Gather incident hinge contributions
            if ((params.energyMask & ENERGY_BENDING) != 0u && params.effectiveKBend > 0.0) {
                let hB = topoBuf[params.offVertHingeOffsets + v];
                let hE = topoBuf[params.offVertHingeOffsets + v + 1u];
                for (var k = hB; k < hE; k++) {
                    let hIdx = topoBuf[params.offVertHingeItems + k * 2u + 0u];
                    let slot = topoBuf[params.offVertHingeItems + k * 2u + 1u];
                    let cBase = params.offHingeCache + hIdx * HINGE_STRIDE;
                    if (mode.computeGrad != 0u) {
                        let s3 = slot * 3u;
                        g += vec3<f32>(elemCacheBuf[cBase + s3], elemCacheBuf[cBase + s3 + 1u], elemCacheBuf[cBase + s3 + 2u]);
                    }
                    if (mode.computeHess != 0u) {
                        let hOff = cBase + 12u;
                        let r0 = slot * 3u;
                        dA.x += elemCacheBuf[hOff + symOffset(r0, r0, 12u)];
                        dA.y += elemCacheBuf[hOff + symOffset(r0 + 1u, r0 + 1u, 12u)];
                        dA.z += elemCacheBuf[hOff + symOffset(r0 + 2u, r0 + 2u, 12u)];
                        dA.w += elemCacheBuf[hOff + symOffset(r0, r0 + 1u, 12u)];
                        dB.x += elemCacheBuf[hOff + symOffset(r0, r0 + 2u, 12u)];
                        dB.y += elemCacheBuf[hOff + symOffset(r0 + 1u, r0 + 2u, 12u)];
                    }
                }
            }

            // Gather incident cloth-edge cube EE contributions
            if ((params.energyMask & ENERGY_BARRIER) != 0u && params.cubeEnabled != 0u && params.kappa > 0.0) {
                let eB = topoBuf[params.offVertEdgeOffsets + v];
                let eE = topoBuf[params.offVertEdgeOffsets + v + 1u];
                for (var k = eB; k < eE; k++) {
                    let eIdx = topoBuf[params.offVertEdgeItems + k * 2u + 0u];
                    let slot = topoBuf[params.offVertEdgeItems + k * 2u + 1u];
                    let cBase = params.offEdgeCache + eIdx * EDGE_STRIDE;
                    if (mode.computeGrad != 0u) {
                        let s3 = slot * 3u;
                        g += vec3<f32>(elemCacheBuf[cBase + s3], elemCacheBuf[cBase + s3 + 1u], elemCacheBuf[cBase + s3 + 2u]);
                    }
                    if (mode.computeHess != 0u) {
                        let hOff = cBase + 6u;
                        let r0 = slot * 3u;
                        dA.x += elemCacheBuf[hOff + symOffset(r0, r0, 6u)];
                        dA.y += elemCacheBuf[hOff + symOffset(r0 + 1u, r0 + 1u, 6u)];
                        dA.z += elemCacheBuf[hOff + symOffset(r0 + 2u, r0 + 2u, 6u)];
                        dA.w += elemCacheBuf[hOff + symOffset(r0, r0 + 1u, 6u)];
                        dB.x += elemCacheBuf[hOff + symOffset(r0, r0 + 2u, 6u)];
                        dB.y += elemCacheBuf[hOff + symOffset(r0 + 1u, r0 + 2u, 6u)];
                    }
                }
            }

            // Gather dynamic self-collision linked-list contributions
            if ((params.energyMask & ENERGY_BARRIER) != 0u && params.selfCollision != 0u) {
                let nV = params.numVerts;
                let maxP = params.maxActivePairs;
                var node = atomicLoad(&contactU32Buf[v]);
                var guard = 0u;
                while (node != 0xffffffffu && guard < 128u) {
                    guard++;
                    let pairIdx = node >> 2u;
                    let slot = node & 3u;
                    let fBase = pairIdx * PAIR_STRIDE;
                    if (mode.computeGrad != 0u) {
                        let s3 = slot * 3u;
                        g += vec3<f32>(contactF32Buf[fBase + s3], contactF32Buf[fBase + s3 + 1u], contactF32Buf[fBase + s3 + 2u]);
                    }
                    if (mode.computeHess != 0u) {
                        let hOff = fBase + 12u;
                        let r0 = slot * 3u;
                        dA.x += contactF32Buf[hOff + symOffset(r0, r0, 12u)];
                        dA.y += contactF32Buf[hOff + symOffset(r0 + 1u, r0 + 1u, 12u)];
                        dA.z += contactF32Buf[hOff + symOffset(r0 + 2u, r0 + 2u, 12u)];
                        dA.w += contactF32Buf[hOff + symOffset(r0, r0 + 1u, 12u)];
                        dB.x += contactF32Buf[hOff + symOffset(r0, r0 + 2u, 12u)];
                        dB.y += contactF32Buf[hOff + symOffset(r0 + 1u, r0 + 2u, 12u)];
                    }
                    node = atomicLoad(&contactU32Buf[nV + maxP * 4u + pairIdx * 4u + slot]);
                }
            }
        }

        if (mode.computeGrad != 0u) {
            vertVecBuf[VV_GRAD * nPad + v] = vec4<f32>(g, 0.0);
        }
        if (mode.computeHess != 0u) {
            vertVecBuf[VV_DIAG_A * nPad + v] = dA;
            vertVecBuf[VV_DIAG_B * nPad + v] = dB;
            let diagM = mat3x3<f32>(
                vec3<f32>(dA.x, dA.w, dB.x),
                vec3<f32>(dA.w, dA.y, dB.y),
                vec3<f32>(dB.x, dB.y, dA.z)
            );
            let invM = invert3x3Safe(diagM);
            vertVecBuf[VV_INV_DIAG_A * nPad + v] = vec4<f32>(invM[0][0], invM[1][1], invM[2][2], invM[0][1]);
            vertVecBuf[VV_INV_DIAG_B * nPad + v] = vec4<f32>(invM[0][2], invM[1][2], 0.0, 0.0);
        }
    }

    reduceVPairDF(tid, eInertia, eGravity);
    if (tid == 0u && isAct && wgid.x < params.wgVerts) {
        vertVecBuf[params.offReduceVec4 + 4u * params.maxWG + wgid.x] = vec4<f32>(wgVDF0[0], wgVDF1[0]);
    }
    reduceVPairDF(tid, eDBC, eWind);
    if (tid == 0u && isAct && wgid.x < params.wgVerts) {
        vertVecBuf[params.offReduceVec4 + 5u * params.maxWG + wgid.x] = vec4<f32>(wgVDF0[0], wgVDF1[0]);
    }
    reduceVPairDF(tid, eBarV, eFric);
    if (tid == 0u && isAct && wgid.x < params.wgVerts) {
        vertVecBuf[params.offReduceVec4 + 6u * params.maxWG + wgid.x] = vec4<f32>(wgVDF0[0], wgVDF1[0]);
    }
}

@compute @workgroup_size(64)
fn finalizeEnergy(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x != 0u || !isGuardActive()) { return; }

    var sIn = vec2<f32>(0.0);
    var sGr = vec2<f32>(0.0);
    var sDB = vec2<f32>(0.0);
    var sMe = vec2<f32>(0.0);
    var sBe = vec2<f32>(0.0);
    var sWi = vec2<f32>(0.0);
    var sBa = vec2<f32>(0.0);
    var sFr = vec2<f32>(0.0);

    let off = params.offReduceVec4;
    let maxW = params.maxWG;

    for (var k = 0u; k < params.wgVerts; k++) {
        let v4 = vertVecBuf[off + 4u * maxW + k];
        let v5 = vertVecBuf[off + 5u * maxW + k];
        let v6 = vertVecBuf[off + 6u * maxW + k];
        sIn = dfAdd(sIn, v4.xy);
        sGr = dfAdd(sGr, v4.zw);
        sDB = dfAdd(sDB, v5.xy);
        sWi = dfAdd(sWi, v5.zw);
        sBa = dfAdd(sBa, v6.xy);
        sFr = dfAdd(sFr, v6.zw);
    }
    for (var k = 0u; k < params.wgFaces; k++) {
        let v0 = vertVecBuf[off + k];
        sMe = dfAdd(sMe, v0.xy);
        sBa = dfAdd(sBa, v0.zw);
    }
    if ((params.energyMask & ENERGY_BENDING) != 0u && params.effectiveKBend > 0.0) {
        for (var k = 0u; k < params.wgHinges; k++) {
            sBe = dfAdd(sBe, vertVecBuf[off + maxW + k].xy);
        }
    }
    if ((params.energyMask & ENERGY_BARRIER) != 0u && params.cubeEnabled != 0u && params.kappa > 0.0) {
        for (var k = 0u; k < params.wgEdges; k++) {
            sBa = dfAdd(sBa, vertVecBuf[off + 2u * maxW + k].xy);
        }
    }
    if ((params.energyMask & ENERGY_BARRIER) != 0u && params.selfCollision != 0u) {
        let wgPairs = (simState.numActivePairs + 63u) / 64u;
        for (var k = 0u; k < wgPairs; k++) {
            sBa = dfAdd(sBa, vertVecBuf[off + 3u * maxW + k].xy);
        }
    }

    var tot = dfAdd(sIn, sGr);
    tot = dfAdd(tot, sDB);
    tot = dfAdd(tot, sMe);
    tot = dfAdd(tot, sBe);
    tot = dfAdd(tot, sWi);
    tot = dfAdd(tot, sBa);
    tot = dfAdd(tot, sFr);
    if (simState.penetrationFlag != 0u) {
        tot = dfFromF32(1e30);
    }

    if (mode.energyTarget == 0u) {
        simState.e0 = tot;
        simState.energyBreakdown[0] = sIn;
        simState.energyBreakdown[1] = sGr;
        simState.energyBreakdown[2] = sDB;
        simState.energyBreakdown[3] = sMe;
        simState.energyBreakdown[4] = sBe;
        simState.energyBreakdown[5] = sWi;
        simState.energyBreakdown[6] = sBa;
        simState.energyBreakdown[7] = sFr;
    } else {
        simState.eTrial = tot;
    }
}

// ---------------------------------------------------------------------------
// DBC Satisfaction + Preconditioned Conjugate Gradient
// ---------------------------------------------------------------------------
@compute @workgroup_size(256)
fn updateDbcSatisfaction(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (simState.newtonActive == 0u) { return; }
    if (v == 0u) {
        simState.dbcSatisfiedCount = 0u;
    }
    if (v >= params.numVerts) { return; }
    let nPad = params.nPad;
    var sat = 0u;
    if ((params.energyMask & ENERGY_DBC) != 0u && topoBuf[params.offDbcMask + v] != 0u) {
        let x = vertVecBuf[VV_POS * nPad + v].xyz;
        let tb = params.offDbcTargets4 + v * 4u;
        let tgt = vec3<f32>(restBuf[tb], restBuf[tb + 1u], restBuf[tb + 2u]);
        let invDt = select(1.0, 1.0 / params.dt, params.dt > 0.0);
        let diff = abs(x - tgt) * invDt;
        let maxAbs = max(diff.x, max(diff.y, diff.z));
        if (maxAbs <= params.newtonTol) { sat = 1u; }
    }
    simState.dbcSatisfied[v] = sat;
}

@compute @workgroup_size(64)
fn checkAllDbcSatisfied(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x != 0u || simState.newtonActive == 0u) { return; }
    if ((params.energyMask & ENERGY_DBC) == 0u || params.numDBCs == 0u) {
        simState.allDBCsSatisfied = 1u;
        return;
    }
    var cnt = 0u;
    for (var v = 0u; v < params.numVerts; v++) {
        cnt += simState.dbcSatisfied[v];
    }
    simState.dbcSatisfiedCount = cnt;
    simState.allDBCsSatisfied = select(0u, 1u, cnt == params.numDBCs);
}

fn applyInvDiagBlock(v: u32, r: vec3<f32>) -> vec3<f32> {
    let nPad = params.nPad;
    let mA = vertVecBuf[VV_INV_DIAG_A * nPad + v];
    let mB = vertVecBuf[VV_INV_DIAG_B * nPad + v];
    return vec3<f32>(
        mA.x * r.x + mA.w * r.y + mB.x * r.z,
        mA.w * r.x + mA.y * r.y + mB.y * r.z,
        mB.x * r.x + mB.y * r.y + mA.z * r.z
    );
}

@compute @workgroup_size(256)
fn pcgInit(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let v = gid.x;
    let isAct = (simState.newtonActive != 0u);
    var rzLocal = vec2<f32>(0.0);
    var rrLocal = vec2<f32>(0.0);

    if (isAct && v < params.numVerts) {
        let nPad = params.nPad;
        let isPin = ((params.energyMask & ENERGY_DBC) != 0u) && (simState.dbcSatisfied[v] != 0u);
        var r = select(-vertVecBuf[VV_GRAD * nPad + v].xyz, vec3<f32>(0.0), isPin);
        if (mode.isTrial == 2u) {
            // Sensitivity solve mode: RHS already sits in VV_SENS_RHS
            r = select(vertVecBuf[VV_SENS_RHS * nPad + v].xyz, vec3<f32>(0.0), isPin);
        }
        let z = select(applyInvDiagBlock(v, r), vec3<f32>(0.0), isPin);
        vertVecBuf[VV_SEARCH_DIR * nPad + v] = vec4<f32>(0.0);
        vertVecBuf[VV_PCG_R * nPad + v] = vec4<f32>(r, 0.0);
        vertVecBuf[VV_PCG_Z * nPad + v] = vec4<f32>(z, 0.0);
        vertVecBuf[VV_PCG_P * nPad + v] = vec4<f32>(z, 0.0);
        rzLocal = dfFromF32(dot(r, z));
        rrLocal = dfFromF32(dot(r, r));
    }

    reduceVPairDF(tid, rzLocal, rrLocal);
    if (tid == 0u && isAct && wgid.x < params.wgVerts) {
        vertVecBuf[params.offReduceVec4 + 7u * params.maxWG + wgid.x] = vec4<f32>(wgVDF0[0], wgVDF1[0]);
    }
}

@compute @workgroup_size(64)
fn finalizePcgInit(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x != 0u || simState.newtonActive == 0u) { return; }
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);
    let base = params.offReduceVec4 + 7u * params.maxWG;
    for (var k = 0u; k < params.wgVerts; k++) {
        let v = vertVecBuf[base + k];
        rz = dfAdd(rz, v.xy);
        rr = dfAdd(rr, v.zw);
    }
    simState.rz = rz;
    simState.rr = rr;
    let rNorm = sqrt(max(0.0, dfToF32(rr)));
    simState.r0Norm = rNorm;
    simState.pcgIter = 0u;
    simState.pcgActive = select(0u, 1u, rNorm > 1e-18);
}

fn matMulBlock3(elemBufPtr: u32, isContact: bool, hOff: u32, rBase: u32, cBase: u32, nDim: u32, pVec: vec3<f32>) -> vec3<f32> {
    var out = vec3<f32>(0.0);
    if (!isContact) {
        let m00 = elemCacheBuf[hOff + symOffset(rBase + 0u, cBase + 0u, nDim)];
        let m01 = elemCacheBuf[hOff + symOffset(rBase + 0u, cBase + 1u, nDim)];
        let m02 = elemCacheBuf[hOff + symOffset(rBase + 0u, cBase + 2u, nDim)];
        let m10 = elemCacheBuf[hOff + symOffset(rBase + 1u, cBase + 0u, nDim)];
        let m11 = elemCacheBuf[hOff + symOffset(rBase + 1u, cBase + 1u, nDim)];
        let m12 = elemCacheBuf[hOff + symOffset(rBase + 1u, cBase + 2u, nDim)];
        let m20 = elemCacheBuf[hOff + symOffset(rBase + 2u, cBase + 0u, nDim)];
        let m21 = elemCacheBuf[hOff + symOffset(rBase + 2u, cBase + 1u, nDim)];
        let m22 = elemCacheBuf[hOff + symOffset(rBase + 2u, cBase + 2u, nDim)];
        out.x = m00 * pVec.x + m01 * pVec.y + m02 * pVec.z;
        out.y = m10 * pVec.x + m11 * pVec.y + m12 * pVec.z;
        out.z = m20 * pVec.x + m21 * pVec.y + m22 * pVec.z;
    } else {
        let m00 = contactF32Buf[hOff + symOffset(rBase + 0u, cBase + 0u, nDim)];
        let m01 = contactF32Buf[hOff + symOffset(rBase + 0u, cBase + 1u, nDim)];
        let m02 = contactF32Buf[hOff + symOffset(rBase + 0u, cBase + 2u, nDim)];
        let m10 = contactF32Buf[hOff + symOffset(rBase + 1u, cBase + 0u, nDim)];
        let m11 = contactF32Buf[hOff + symOffset(rBase + 1u, cBase + 1u, nDim)];
        let m12 = contactF32Buf[hOff + symOffset(rBase + 1u, cBase + 2u, nDim)];
        let m20 = contactF32Buf[hOff + symOffset(rBase + 2u, cBase + 0u, nDim)];
        let m21 = contactF32Buf[hOff + symOffset(rBase + 2u, cBase + 1u, nDim)];
        let m22 = contactF32Buf[hOff + symOffset(rBase + 2u, cBase + 2u, nDim)];
        out.x = m00 * pVec.x + m01 * pVec.y + m02 * pVec.z;
        out.y = m10 * pVec.x + m11 * pVec.y + m12 * pVec.z;
        out.z = m20 * pVec.x + m21 * pVec.y + m22 * pVec.z;
    }
    return out;
}

@compute @workgroup_size(256)
fn spmvCloth(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let v = gid.x;
    let isAct = (simState.newtonActive != 0u) && (simState.pcgActive != 0u);
    var pDotAp = vec2<f32>(0.0);

    if (isAct && v < params.numVerts) {
        let isPin = ((params.energyMask & ENERGY_DBC) != 0u) && (simState.dbcSatisfied[v] != 0u);
        let nPad = params.nPad;
        let pv = vertVecBuf[VV_PCG_P * nPad + v].xyz;

        if (isPin) {
            vertVecBuf[VV_PCG_AP * nPad + v] = vec4<f32>(0.0);
        } else {
            let dA = vertVecBuf[VV_DIAG_A * nPad + v];
            let dB = vertVecBuf[VV_DIAG_B * nPad + v];
            var h = vec3<f32>(
                dA.x * pv.x + dA.w * pv.y + dB.x * pv.z,
                dA.w * pv.x + dA.y * pv.y + dB.y * pv.z,
                dB.x * pv.x + dB.y * pv.y + dA.z * pv.z
            );

            // Off-diagonal triangle blocks (Membrane + Cube-Corner PT Barrier)
            let hasTriHess = ((params.energyMask & ENERGY_MEMBRANE) != 0u && params.stretchStiff > 0.0) ||
                             ((params.energyMask & ENERGY_BARRIER) != 0u && params.cubeEnabled != 0u && params.kappa > 0.0);
            if (hasTriHess) {
                let triB = topoBuf[params.offVertTriOffsets + v];
                let triE = topoBuf[params.offVertTriOffsets + v + 1u];
                for (var k = triB; k < triE; k++) {
                    let triIdx = topoBuf[params.offVertTriItems + k * 2u + 0u];
                    let slot = topoBuf[params.offVertTriItems + k * 2u + 1u];
                    let fBase = params.offFaceIndices + triIdx * 3u;
                    let hOff = params.offTriCache + triIdx * TRI_STRIDE + 9u;
                    let rBase = slot * 3u;
                    for (var s = 0u; s < 3u; s++) {
                        if (s == slot) { continue; }
                        let u = topoBuf[fBase + s];
                        if (((params.energyMask & ENERGY_DBC) != 0u) && (simState.dbcSatisfied[u] != 0u)) { continue; }
                        let pu = vertVecBuf[VV_PCG_P * nPad + u].xyz;
                        h += matMulBlock3(0u, false, hOff, rBase, s * 3u, 9u, pu);
                    }
                }
            }

            // Off-diagonal hinge blocks
            if ((params.energyMask & ENERGY_BENDING) != 0u && params.effectiveKBend > 0.0) {
                let hB = topoBuf[params.offVertHingeOffsets + v];
                let hE = topoBuf[params.offVertHingeOffsets + v + 1u];
                for (var k = hB; k < hE; k++) {
                    let hIdx = topoBuf[params.offVertHingeItems + k * 2u + 0u];
                    let slot = topoBuf[params.offVertHingeItems + k * 2u + 1u];
                    let vBase = params.offHingeVerts + hIdx * 4u;
                    let hOff = params.offHingeCache + hIdx * HINGE_STRIDE + 12u;
                    let rBase = slot * 3u;
                    for (var s = 0u; s < 4u; s++) {
                        if (s == slot) { continue; }
                        let u = topoBuf[vBase + s];
                        if (((params.energyMask & ENERGY_DBC) != 0u) && (simState.dbcSatisfied[u] != 0u)) { continue; }
                        let pu = vertVecBuf[VV_PCG_P * nPad + u].xyz;
                        h += matMulBlock3(0u, false, hOff, rBase, s * 3u, 12u, pu);
                    }
                }
            }

            // Off-diagonal cloth-edge cube EE blocks
            if ((params.energyMask & ENERGY_BARRIER) != 0u && params.cubeEnabled != 0u && params.kappa > 0.0) {
                let eB = topoBuf[params.offVertEdgeOffsets + v];
                let eE = topoBuf[params.offVertEdgeOffsets + v + 1u];
                for (var k = eB; k < eE; k++) {
                    let eIdx = topoBuf[params.offVertEdgeItems + k * 2u + 0u];
                    let slot = topoBuf[params.offVertEdgeItems + k * 2u + 1u];
                    let otherSlot = 1u - slot;
                    let u = topoBuf[params.offEdgeIndices + eIdx * 2u + otherSlot];
                    if (((params.energyMask & ENERGY_DBC) == 0u) || (simState.dbcSatisfied[u] == 0u)) {
                        let hOff = params.offEdgeCache + eIdx * EDGE_STRIDE + 6u;
                        let pu = vertVecBuf[VV_PCG_P * nPad + u].xyz;
                        h += matMulBlock3(0u, false, hOff, slot * 3u, otherSlot * 3u, 6u, pu);
                    }
                }
            }

            // Off-diagonal dynamic self-collision blocks
            if ((params.energyMask & ENERGY_BARRIER) != 0u && params.selfCollision != 0u) {
                let nV = params.numVerts;
                let maxP = params.maxActivePairs;
                var node = atomicLoad(&contactU32Buf[v]);
                var guard = 0u;
                while (node != 0xffffffffu && guard < 128u) {
                    guard++;
                    let pairIdx = node >> 2u;
                    let slot = node & 3u;
                    let vOff = nV + pairIdx * 4u;
                    let hOff = pairIdx * PAIR_STRIDE + 12u;
                    let rBase = slot * 3u;
                    for (var s = 0u; s < 4u; s++) {
                        if (s == slot) { continue; }
                        let u = atomicLoad(&contactU32Buf[vOff + s]);
                        if (((params.energyMask & ENERGY_DBC) != 0u) && (simState.dbcSatisfied[u] != 0u)) { continue; }
                        let pu = vertVecBuf[VV_PCG_P * nPad + u].xyz;
                        h += matMulBlock3(0u, true, hOff, rBase, s * 3u, 12u, pu);
                    }
                    node = atomicLoad(&contactU32Buf[nV + maxP * 4u + pairIdx * 4u + slot]);
                }
            }

            vertVecBuf[VV_PCG_AP * nPad + v] = vec4<f32>(h, 0.0);
            pDotAp = dfFromF32(dot(pv, h));
        }
    }

    let wgSum = reduceVDF(tid, pDotAp);
    if (tid == 0u && isAct && wgid.x < params.wgVerts) {
        vertVecBuf[params.offReduceVec4 + 7u * params.maxWG + wgid.x] = vec4<f32>(wgSum, 0.0, 0.0);
    }
}

@compute @workgroup_size(64)
fn pcgComputeAlpha(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x != 0u || simState.newtonActive == 0u || simState.pcgActive == 0u) { return; }
    let base = params.offReduceVec4 + 7u * params.maxWG;
    var accPAp = vec2<f32>(0.0);
    for (var k = 0u; k < params.wgVerts; k++) {
        accPAp = dfAdd(accPAp, vertVecBuf[base + k].xy);
    }
    simState.pAp = accPAp;
    let pApVal = dfToF32(accPAp);
    if (pApVal <= 1e-24) {
        simState.pcgAlpha = 0.0;
        simState.pcgActive = 0u;
    } else {
        simState.pcgAlpha = dfToF32(simState.rz) / pApVal;
    }
}

@compute @workgroup_size(256)
fn pcgUpdateRZ(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let v = gid.x;
    let isAct = (simState.newtonActive != 0u) && (simState.pcgActive != 0u);
    let alpha = simState.pcgAlpha;

    var newRZ = vec2<f32>(0.0);
    var newRR = vec2<f32>(0.0);
    if (isAct && v < params.numVerts) {
        let isPin = ((params.energyMask & ENERGY_DBC) != 0u) && (simState.dbcSatisfied[v] != 0u);
        if (!isPin) {
            let nPad = params.nPad;
            let p = vertVecBuf[VV_PCG_P * nPad + v].xyz;
            let ap = vertVecBuf[VV_PCG_AP * nPad + v].xyz;
            let dx = vertVecBuf[VV_SEARCH_DIR * nPad + v].xyz + alpha * p;
            let r = vertVecBuf[VV_PCG_R * nPad + v].xyz - alpha * ap;
            let z = applyInvDiagBlock(v, r);
            vertVecBuf[VV_SEARCH_DIR * nPad + v] = vec4<f32>(dx, 0.0);
            vertVecBuf[VV_PCG_R * nPad + v] = vec4<f32>(r, 0.0);
            vertVecBuf[VV_PCG_Z * nPad + v] = vec4<f32>(z, 0.0);
            newRZ = dfFromF32(dot(r, z));
            newRR = dfFromF32(dot(r, r));
        }
    }

    reduceVPairDF(tid, newRZ, newRR);
    if (tid == 0u && isAct && wgid.x < params.wgVerts) {
        vertVecBuf[params.offReduceVec4 + 6u * params.maxWG + wgid.x] = vec4<f32>(wgVDF0[0], wgVDF1[0]);
    }
}

@compute @workgroup_size(64)
fn pcgComputeBeta(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x != 0u || simState.newtonActive == 0u || simState.pcgActive == 0u) { return; }
    let base = params.offReduceVec4 + 6u * params.maxWG;
    var accRZ = vec2<f32>(0.0);
    var accRR = vec2<f32>(0.0);
    for (var k = 0u; k < params.wgVerts; k++) {
        let item = vertVecBuf[base + k];
        accRZ = dfAdd(accRZ, item.xy);
        accRR = dfAdd(accRR, item.zw);
    }
    let rNorm = sqrt(max(0.0, dfToF32(accRR)));
    let tol = params.pcgTol * max(1.0, simState.r0Norm);
    let keepGoing = (rNorm > tol) && (simState.pcgIter + 1u < params.maxPcgIters);
    let rzOld = dfToF32(simState.rz);
    let beta = select(0.0, dfToF32(accRZ) / rzOld, keepGoing && abs(rzOld) > 1e-30);
    simState.rz = accRZ;
    simState.rr = accRR;
    simState.pcgIter += 1u;
    simState.lastPcgIters = simState.pcgIter;
    simState.pcgBeta = beta;
    if (!keepGoing) {
        simState.pcgActive = 0u;
    }
}

@compute @workgroup_size(256)
fn pcgUpdateP(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (simState.newtonActive == 0u || simState.pcgActive == 0u || v >= params.numVerts) { return; }
    let isPin = ((params.energyMask & ENERGY_DBC) != 0u) && (simState.dbcSatisfied[v] != 0u);
    if (!isPin) {
        let nPad = params.nPad;
        let beta = simState.pcgBeta;
        let z = vertVecBuf[VV_PCG_Z * nPad + v].xyz;
        let p = vertVecBuf[VV_PCG_P * nPad + v].xyz;
        vertVecBuf[VV_PCG_P * nPad + v] = vec4<f32>(z + beta * p, 0.0);
    }
}

// ---------------------------------------------------------------------------
// Newton Convergence Check + CCD Merge + Armijo Line Search
// ---------------------------------------------------------------------------
@compute @workgroup_size(256)
fn newtonCheckStep(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let v = gid.x;
    let isAct = (simState.newtonActive != 0u);
    var localMax = 0.0;
    if (isAct && v < params.numVerts) {
        let p = vertVecBuf[VV_SEARCH_DIR * params.nPad + v].xyz;
        localMax = max(abs(p.x), max(abs(p.y), abs(p.z)));
    }
    let wgMax = reduceVMax(tid, localMax);
    if (tid == 0u && isAct && wgid.x < params.wgVerts) {
        vertVecBuf[params.offReduceVec4 + 7u * params.maxWG + wgid.x].x = wgMax;
    }
}

@compute @workgroup_size(64)
fn finalizeNewtonCheck(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x != 0u || simState.newtonActive == 0u) { return; }
    var maxDisp = 0.0;
    let base = params.offReduceVec4 + 7u * params.maxWG;
    for (var k = 0u; k < params.wgVerts; k++) {
        maxDisp = max(maxDisp, vertVecBuf[base + k].x);
    }
    let res = select(maxDisp, maxDisp / params.dt, params.dt > 0.0);
    simState.maxDisp = maxDisp;
    simState.lastResidual = res;

    if (res < params.newtonTol && simState.allDBCsSatisfied != 0u) {
        simState.newtonIter += 1u;
        simState.newtonActive = 0u;
        simState.lsActive = 0u;
    } else {
        simState.lsActive = 1u;
        simState.lsSteps = 0u;
        simState.lsAlpha = 1.0;
        simState.penetrationFlag = 0u;
    }
}

@compute @workgroup_size(64)
fn finalizeCCDAlpha(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x != 0u || simState.newtonActive == 0u || simState.lsActive == 0u) { return; }
    var alpha = 1.0;
    if ((params.energyMask & ENERGY_BARRIER) != 0u) {
        let base = params.offReduceVec4 + 7u * params.maxWG;
        for (var k = 0u; k < params.wgVerts; k++) {
            alpha = min(alpha, vertVecBuf[base + k].z);
        }
        if (params.cubeEnabled != 0u) {
            let cubeBase = params.offReduceVec4 + 8u * params.maxWG;
            for (var k = 0u; k < params.wgFaces; k++) {
                alpha = min(alpha, vertVecBuf[cubeBase + k].x);
            }
            for (var k = 0u; k < params.wgEdges; k++) {
                alpha = min(alpha, vertVecBuf[cubeBase + k].y);
            }
        }
        if (params.selfCollision != 0u) {
            for (var k = 0u; k < params.wgFaces; k++) {
                alpha = min(alpha, vertVecBuf[base + k].w);
            }
            for (var k = 0u; k < params.wgEdges; k++) {
                alpha = min(alpha, vertVecBuf[base + k].y);
            }
        }
        alpha = max(alpha, 1e-6);
    }
    simState.ccdAlpha = alpha;
    simState.lsAlpha = alpha;
}

@compute @workgroup_size(256)
fn buildTrialPositions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (simState.newtonActive == 0u || simState.lsActive == 0u || v >= params.numVerts) { return; }
    if (v == 0u) { simState.penetrationFlag = 0u; }
    let nPad = params.nPad;
    let x = vertVecBuf[VV_POS * nPad + v].xyz;
    let p = vertVecBuf[VV_SEARCH_DIR * nPad + v].xyz;
    vertVecBuf[VV_TRIAL_X * nPad + v] = vec4<f32>(x + simState.lsAlpha * p, 0.0);
}

@compute @workgroup_size(64)
fn lsCheckAccept(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x != 0u || simState.newtonActive == 0u || simState.lsActive == 0u) { return; }
    let e0 = dfToF32(simState.e0);
    let eT = dfToF32(simState.eTrial);
    if (simState.penetrationFlag == 0u && eT <= e0) {
        simState.lsActive = 0u; // Accepted!
    } else {
        simState.lsAlpha *= 0.5;
        simState.lsSteps += 1u;
        simState.totalLsSteps += 1u;
        if (simState.lsAlpha <= 1e-6) {
            simState.lsActive = 0u;
        }
    }
}

@compute @workgroup_size(256)
fn lsCommitOrEscalate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (simState.newtonActive == 0u) { return; }
    let accepted = (simState.penetrationFlag == 0u) && (dfToF32(simState.eTrial) <= dfToF32(simState.e0));
    if (accepted && v < params.numVerts) {
        let nPad = params.nPad;
        vertVecBuf[VV_POS * nPad + v] = vertVecBuf[VV_TRIAL_X * nPad + v];
    }
    if (v == 0u) {
        if ((params.energyMask & ENERGY_DBC) != 0u && simState.lastResidual < params.newtonTol && simState.allDBCsSatisfied == 0u) {
            if (simState.kDBC < 1e8) { simState.kDBC *= 2.0; }
        }
        simState.newtonIter += 1u;
        if (!accepted) {
            simState.newtonActive = 0u;
        } else if (simState.newtonIter >= params.maxNewtonIters) {
            simState.newtonActive = 0u;
        }
    }
}

@compute @workgroup_size(256)
fn prepStepKinematics(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v == 0u) {
        simState.newtonActive = 1u;
        simState.newtonIter = 0u;
        simState.totalLsSteps = 0u;
        simState.lastPcgIters = 0u;
        simState.penetrationFlag = 0u;
    }
    if (v >= params.numVerts) { return; }
    if (mode.isTrial == 0u) {
        let nPad = params.nPad;
        let x = vertVecBuf[VV_POS * nPad + v].xyz;
        let vel = vertVecBuf[VV_VEL * nPad + v].xyz;
        vertVecBuf[VV_PREV_POS * nPad + v] = vec4<f32>(x, 0.0);
        vertVecBuf[VV_TILDE_X * nPad + v] = vec4<f32>(x + params.dt * vel, 0.0);
    }
}

@compute @workgroup_size(256)
fn finalizeStepVelocities(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= params.numVerts || params.dt <= 0.0) { return; }
    let nPad = params.nPad;
    let x = vertVecBuf[VV_POS * nPad + v].xyz;
    let xPrev = vertVecBuf[VV_PREV_POS * nPad + v].xyz;
    vertVecBuf[VV_VEL * nPad + v] = vec4<f32>((x - xPrev) / params.dt, 0.0);
}
