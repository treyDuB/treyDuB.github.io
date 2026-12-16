// Dynamic self-collision pair collection (PT + EE), 12x12 barrier evaluation,
// lagged friction contact update, and conservative CCD step filtering (Floor, Cube AABB, ACCD).

var<workgroup> wgConDF: array<vec2<f32>, 256>;
var<workgroup> wgConMin: array<f32, 256>;

fn reduceConDF(tid: u32, wgSize: u32, val: vec2<f32>) -> vec2<f32> {
    wgConDF[tid] = val;
    var s = wgSize >> 1u;
    while (s > 0u) {
        workgroupBarrier();
        if (tid < s) {
            wgConDF[tid] = dfAdd(wgConDF[tid], wgConDF[tid + s]);
        }
        s = s >> 1u;
    }
    workgroupBarrier();
    return wgConDF[0];
}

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

fn pairCountSlot() -> u32 {
    return params.numVerts + params.maxActivePairs * 8u;
}

fn pushSelfPair(v0: u32, v1: u32, v2: u32, v3: u32, pairWeight: f32, cBar: f32, pairKind: u32) {
    let pairIdx = atomicAdd(&contactU32Buf[pairCountSlot()], 1u);
    if (pairIdx >= params.maxActivePairs) {
        return;
    }
    let nV = params.numVerts;
    let maxP = params.maxActivePairs;
    let vOff = nV + pairIdx * 4u;
    let nOff = nV + maxP * 4u + pairIdx * 4u;
    atomicStore(&contactU32Buf[vOff + 0u], v0);
    atomicStore(&contactU32Buf[vOff + 1u], v1);
    atomicStore(&contactU32Buf[vOff + 2u], v2);
    atomicStore(&contactU32Buf[vOff + 3u], v3);

    let fBase = pairIdx * PAIR_STRIDE;
    contactF32Buf[fBase + 89u] = pairWeight;
    contactF32Buf[fBase + 90u] = cBar;
    contactF32Buf[fBase + 91u] = f32(pairKind);

    if (mode.computeGrad != 0u || mode.computeHess != 0u) {
        var vs = array<u32, 4>(v0, v1, v2, v3);
        for (var slot = 0u; slot < 4u; slot++) {
            let v = vs[slot];
            let encoded = (pairIdx << 2u) | slot;
            let oldHead = atomicExchange(&contactU32Buf[v], encoded);
            atomicStore(&contactU32Buf[nOff + slot], oldHead);
        }
    }
}

@compute @workgroup_size(256)
fn clearSelfPairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (!isGuardActive()) { return; }
    if (i == 0u) {
        atomicStore(&contactU32Buf[pairCountSlot()], 0u);
        simState.numActivePairs = 0u;
    }
    if (i < params.numVerts) {
        atomicStore(&contactU32Buf[i], 0xffffffffu);
    }
}

@compute @workgroup_size(256)
fn findSelfPTPairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fIdx = gid.x;
    if (!isGuardActive() || (params.energyMask & ENERGY_BARRIER) == 0u || params.selfCollision == 0u) {
        return;
    }
    if (fIdx >= params.numFaces || params.selfDHat <= 0.0) { return; }

    let fBase = params.offFaceIndices + fIdx * 3u;
    let v0 = topoBuf[fBase + 0u];
    let v1 = topoBuf[fBase + 1u];
    let v2 = topoBuf[fBase + 2u];
    let a = getPos(v0);
    let b = getPos(v1);
    let c = getPos(v2);

    let pad = params.selfDHat;
    let lo = min(min(a, b), c) - vec3<f32>(pad);
    let hi = max(max(a, b), c) + vec3<f32>(pad);
    let ssHat = pad * pad;
    let triThirdArea = restBuf[params.offFaceData + fIdx * 8u + 4u] / 3.0;

    for (var p = 0u; p < params.numVerts; p++) {
        if (p == v0 || p == v1 || p == v2) { continue; }
        let vp = getPos(p);
        if (any(vp < lo) || any(vp > hi)) { continue; }
        let pt = computePTDistance(vp, a, b, c);
        if (pt.distSq <= 0.0) {
            simState.penetrationFlag = 1u;
            continue;
        }
        if (pt.distSq < ssHat) {
            let w = params.kappa * 0.5 * (restBuf[params.offNodalArea + p] + triThirdArea);
            pushSelfPair(p, v0, v1, v2, w, 0.0, 0u);
        }
    }
}

@compute @workgroup_size(256)
fn findSelfEEPairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let eAIdx = gid.x;
    if (!isGuardActive() || (params.energyMask & ENERGY_BARRIER) == 0u || params.selfCollision == 0u) {
        return;
    }
    if (eAIdx >= params.numEdges || params.selfDHat <= 0.0) { return; }

    let uA = topoBuf[params.offEdgeIndices + eAIdx * 2u + 0u];
    let vA = topoBuf[params.offEdgeIndices + eAIdx * 2u + 1u];
    let pA0 = getPos(uA);
    let pA1 = getPos(vA);

    let pad = params.selfDHat;
    let loA = min(pA0, pA1) - vec3<f32>(pad);
    let hiA = max(pA0, pA1) + vec3<f32>(pad);
    let ssHat = pad * pad;
    let areaA = restBuf[params.offNodalArea + uA] + restBuf[params.offNodalArea + vA];
    let lenSqA = restBuf[params.offEdgeRestLenSq + eAIdx];

    for (var eBIdx = eAIdx + 1u; eBIdx < params.numEdges; eBIdx++) {
        let uB = topoBuf[params.offEdgeIndices + eBIdx * 2u + 0u];
        let vB = topoBuf[params.offEdgeIndices + eBIdx * 2u + 1u];
        if (uA == uB || uA == vB || vA == uB || vA == vB) { continue; }
        let pB0 = getPos(uB);
        let pB1 = getPos(vB);
        let loB = min(pB0, pB1);
        let hiB = max(pB0, pB1);
        if (any(hiA < loB) || any(loA > hiB)) { continue; }

        let ee = computeEEDistance(pA0, pA1, pB0, pB1);
        if (ee.distSq <= 0.0) {
            simState.penetrationFlag = 1u;
            continue;
        }
        if (ee.distSq < ssHat) {
            let areaB = restBuf[params.offNodalArea + uB] + restBuf[params.offNodalArea + vB];
            let w = params.kappa * 0.25 * (areaA + areaB);
            let cBar = 1e-3 * lenSqA * restBuf[params.offEdgeRestLenSq + eBIdx];
            pushSelfPair(uA, vA, uB, vB, w, cBar, 1u);
        }
    }
}

@compute @workgroup_size(1)
fn finalizeSelfPairCount() {
    if (!isGuardActive()) { return; }
    let rawCount = atomicLoad(&contactU32Buf[pairCountSlot()]);
    simState.numActivePairs = min(rawCount, params.maxActivePairs);
    // Clear self-collision reduction slice in case evalSelfPairs has 0 pairs
    let maxS = min(params.maxWG, 64u);
    for (var k = 0u; k < maxS; k++) {
        vertVecBuf[params.offReduceVec4 + 3u * params.maxWG + k] = vec4<f32>(0.0);
    }
}

@compute @workgroup_size(64)
fn evalSelfPairs(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let pIdx = gid.x;
    let isAct = isGuardActive() && ((params.energyMask & ENERGY_BARRIER) != 0u) && (params.selfCollision != 0u);
    let nPairs = simState.numActivePairs;
    let wgCount = (nPairs + 63u) / 64u;

    var eLocal = vec2<f32>(0.0);

    if (isAct && pIdx < nPairs) {
        let nV = params.numVerts;
        let vOff = nV + pIdx * 4u;
        let i0 = atomicLoad(&contactU32Buf[vOff + 0u]);
        let i1 = atomicLoad(&contactU32Buf[vOff + 1u]);
        let i2 = atomicLoad(&contactU32Buf[vOff + 2u]);
        let i3 = atomicLoad(&contactU32Buf[vOff + 3u]);

        var q = array<vec3<f32>, 4>(getPos(i0), getPos(i1), getPos(i2), getPos(i3));
        let fBase = pIdx * PAIR_STRIDE;
        let w = activeScale() * contactF32Buf[fBase + 89u];
        let cBar = contactF32Buf[fBase + 90u];
        let pKind = u32(contactF32Buf[fBase + 91u] + 0.5);
        let sdHat = max(params.selfDHat, 1e-6);
        let ssHat = sdHat * sdHat;

        var g12: array<f32, 12>;
        var H12: array<f32, 144>;
        for (var k = 0u; k < 12u; k++) { g12[k] = 0.0; }
        if (mode.computeHess != 0u) {
            for (var k = 0u; k < 144u; k++) { H12[k] = 0.0; }
        }

        if (pKind == 0u) {
            // Self-PT
            let pt = computePTDistance(q[0], q[1], q[2], q[3]);
            if (pt.distSq <= 0.0) {
                simState.penetrationFlag = 1u;
                eLocal = dfFromF32(1e30);
            } else if (pt.distSq < ssHat) {
                eLocal = dfFromF32(w * barrierSquaredVal(pt.distSq, ssHat));
                if (mode.computeGrad != 0u || mode.computeHess != 0u) {
                    let bp = w * barrierSquaredDeriv(pt.distSq, ssHat);
                    let bpp = w * barrierSquaredHess(pt.distSq, ssHat);
                    var c = array<f32, 4>(1.0, -pt.bary.x, -pt.bary.y, -pt.bary.z);
                    var gS = array<vec3<f32>, 4>(
                        (2.0 * c[0]) * pt.diff,
                        (2.0 * c[1]) * pt.diff,
                        (2.0 * c[2]) * pt.diff,
                        (2.0 * c[3]) * pt.diff
                    );
                    for (var i = 0u; i < 4u; i++) {
                        g12[i * 3u + 0u] = bp * gS[i].x;
                        g12[i * 3u + 1u] = bp * gS[i].y;
                        g12[i * 3u + 2u] = bp * gS[i].z;
                    }
                    if (mode.computeHess != 0u) {
                        var HS: array<f32, 144>;
                        for (var k = 0u; k < 144u; k++) { HS[k] = 0.0; }
                        for (var a = 0u; a < 4u; a++) {
                            for (var b = 0u; b < 4u; b++) {
                                let diagM = 2.0 * c[a] * c[b];
                                for (var d = 0u; d < 3u; d++) {
                                    HS[(a * 3u + d) * 12u + (b * 3u + d)] += diagM;
                                }
                            }
                        }
                        if (pt.regionType == 1u) {
                            let nA = 1u + pt.idxA; let nB = 1u + pt.idxB;
                            let e = q[nB] - q[nA];
                            let fuu = 2.0 * dot(e, e);
                            if (fuu > 1e-16) {
                                let invFuu = 1.0 / fuu;
                                var fqu: array<vec3<f32>, 4>;
                                for (var a = 0u; a < 4u; a++) {
                                    var dc: f32 = 0.0;
                                    if (a == nA) { dc = 1.0; }
                                    if (a == nB) { dc = -1.0; }
                                    fqu[a] = (2.0 * dc) * pt.diff - (2.0 * c[a]) * e;
                                }
                                for (var a = 0u; a < 4u; a++) {
                                    for (var b = 0u; b < 4u; b++) {
                                        let M = outerMat3(fqu[a], fqu[b]) * (-invFuu);
                                        for (var r = 0u; r < 3u; r++) {
                                            for (var cl = 0u; cl < 3u; cl++) {
                                                HS[(a * 3u + r) * 12u + (b * 3u + cl)] += M[cl][r];
                                            }
                                        }
                                    }
                                }
                            }
                        } else if (pt.regionType == 2u) {
                            let e1 = q[2] - q[1]; let e2 = q[3] - q[1];
                            let g00 = 2.0 * dot(e1, e1); let g01 = 2.0 * dot(e1, e2); let g11 = 2.0 * dot(e2, e2);
                            let det = g00 * g11 - g01 * g01;
                            if (abs(det) > 1e-18) {
                                let invD = 1.0 / det;
                                let iG00 = g11 * invD; let iG01 = -g01 * invD; let iG11 = g00 * invD;
                                var dcu = array<f32, 4>(0.0, 1.0, -1.0, 0.0);
                                var dcv = array<f32, 4>(0.0, 1.0, 0.0, -1.0);
                                var fqu: array<vec3<f32>, 4>; var fqv: array<vec3<f32>, 4>;
                                for (var a = 0u; a < 4u; a++) {
                                    fqu[a] = (2.0 * dcu[a]) * pt.diff - (2.0 * c[a]) * e1;
                                    fqv[a] = (2.0 * dcv[a]) * pt.diff - (2.0 * c[a]) * e2;
                                }
                                for (var a = 0u; a < 4u; a++) {
                                    for (var b = 0u; b < 4u; b++) {
                                        let M = (outerMat3(fqu[a], fqu[b]) * iG00 +
                                                  outerMat3(fqu[a], fqv[b]) * iG01 +
                                                  outerMat3(fqv[a], fqu[b]) * iG01 +
                                                  outerMat3(fqv[a], fqv[b]) * iG11) * -1.0;
                                        for (var r = 0u; r < 3u; r++) {
                                            for (var cl = 0u; cl < 3u; cl++) {
                                                HS[(a * 3u + r) * 12u + (b * 3u + cl)] += M[cl][r];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        var gFlat = array<f32, 12>(
                            gS[0].x, gS[0].y, gS[0].z, gS[1].x, gS[1].y, gS[1].z,
                            gS[2].x, gS[2].y, gS[2].z, gS[3].x, gS[3].y, gS[3].z
                        );
                        for (var r = 0u; r < 12u; r++) {
                            for (var cl = 0u; cl < 12u; cl++) {
                                H12[r * 12u + cl] = bpp * gFlat[r] * gFlat[cl] + bp * HS[r * 12u + cl];
                            }
                        }
                        if (mode.projectPD != 0u) {
                            makePDJacobi12(&H12);
                        }
                    }
                }
            }
        } else {
            // Self-EE with mollifier
            let ee = computeEEDistance(q[0], q[1], q[2], q[3]);
            if (ee.distSq <= 0.0) {
                simState.penetrationFlag = 1u;
                eLocal = dfFromF32(1e30);
            } else if (ee.distSq < ssHat) {
                let ea = q[1] - q[0]; let eb = q[3] - q[2];
                let cVec = cross(ea, eb);
                let cVal = dot(cVec, cVec);
                var mVal = 1.0; var mcVal = 0.0; var mccVal = 0.0;
                var molActive = false;
                var gradC: array<vec3<f32>, 4>;
                gradC[0] = vec3<f32>(0.0); gradC[1] = vec3<f32>(0.0); gradC[2] = vec3<f32>(0.0); gradC[3] = vec3<f32>(0.0);
                if (cBar > 1e-18 && cVal < cBar) {
                    molActive = true;
                    let t = cVal / cBar;
                    mVal = -t * t + 2.0 * t;
                    mcVal = 2.0 * (1.0 - t) / cBar;
                    mccVal = -2.0 / (cBar * cBar);
                    let Sb = skewMat(eb); let Sa = skewMat(ea);
                    gradC[0] = transpose(Sb) * cVec * 2.0;
                    gradC[1] = -gradC[0];
                    gradC[2] = transpose(Sa * -1.0) * cVec * 2.0;
                    gradC[3] = -gradC[2];
                }
                let bVal = w * barrierSquaredVal(ee.distSq, ssHat);
                eLocal = dfFromF32(mVal * bVal);

                if (mode.computeGrad != 0u || mode.computeHess != 0u) {
                    let bp = w * barrierSquaredDeriv(ee.distSq, ssHat);
                    let bpp = w * barrierSquaredHess(ee.distSq, ssHat);
                    var c = array<f32, 4>(1.0 - ee.u, ee.u, -(1.0 - ee.v), -ee.v);
                    var gS = array<vec3<f32>, 4>(
                        (2.0 * c[0]) * ee.diff,
                        (2.0 * c[1]) * ee.diff,
                        (2.0 * c[2]) * ee.diff,
                        (2.0 * c[3]) * ee.diff
                    );
                    for (var i = 0u; i < 4u; i++) {
                        let gi = (mVal * bp) * gS[i] + select(vec3<f32>(0.0), (bVal * mcVal) * gradC[i], molActive);
                        g12[i * 3u + 0u] = gi.x;
                        g12[i * 3u + 1u] = gi.y;
                        g12[i * 3u + 2u] = gi.z;
                    }
                    if (mode.computeHess != 0u) {
                        var HS: array<f32, 144>;
                        for (var k = 0u; k < 144u; k++) { HS[k] = 0.0; }
                        for (var a = 0u; a < 4u; a++) {
                            for (var b = 0u; b < 4u; b++) {
                                let diagM = 2.0 * c[a] * c[b];
                                for (var d = 0u; d < 3u; d++) {
                                    HS[(a * 3u + d) * 12u + (b * 3u + d)] += diagM;
                                }
                            }
                        }
                        var dcu = array<f32, 4>(-1.0, 1.0, 0.0, 0.0);
                        var dcv = array<f32, 4>(0.0, 0.0, 1.0, -1.0);
                        if (ee.uFree && ee.vFree) {
                            let g00 = 2.0 * dot(ea, ea); let g01 = -2.0 * dot(ea, eb); let g11 = 2.0 * dot(eb, eb);
                            let det = g00 * g11 - g01 * g01;
                            var fqu: array<vec3<f32>, 4>; var fqv: array<vec3<f32>, 4>;
                            for (var a = 0u; a < 4u; a++) {
                                fqu[a] = (2.0 * dcu[a]) * ee.diff + (2.0 * c[a]) * ea;
                                fqv[a] = (2.0 * dcv[a]) * ee.diff - (2.0 * c[a]) * eb;
                            }
                            if (det > 1e-14 * (g00 * g11 + 1e-18)) {
                                let invD = 1.0 / det;
                                let iG00 = g11 * invD; let iG01 = -g01 * invD; let iG11 = g00 * invD;
                                for (var a = 0u; a < 4u; a++) {
                                    for (var b = 0u; b < 4u; b++) {
                                        let M = (outerMat3(fqu[a], fqu[b]) * iG00 +
                                                  outerMat3(fqu[a], fqv[b]) * iG01 +
                                                  outerMat3(fqv[a], fqu[b]) * iG01 +
                                                  outerMat3(fqv[a], fqv[b]) * iG11) * -1.0;
                                        for (var r = 0u; r < 3u; r++) {
                                            for (var cl = 0u; cl < 3u; cl++) {
                                                HS[(a * 3u + r) * 12u + (b * 3u + cl)] += M[cl][r];
                                            }
                                        }
                                    }
                                }
                            } else if (g00 > 1e-16) {
                                let invFuu = 1.0 / g00;
                                for (var a = 0u; a < 4u; a++) {
                                    for (var b = 0u; b < 4u; b++) {
                                        let M = outerMat3(fqu[a], fqu[b]) * (-invFuu);
                                        for (var r = 0u; r < 3u; r++) {
                                            for (var cl = 0u; cl < 3u; cl++) {
                                                HS[(a * 3u + r) * 12u + (b * 3u + cl)] += M[cl][r];
                                            }
                                        }
                                    }
                                }
                            }
                        } else if (ee.uFree) {
                            let fuu = 2.0 * dot(ea, ea);
                            if (fuu > 1e-16) {
                                let invFuu = 1.0 / fuu;
                                var fqu: array<vec3<f32>, 4>;
                                for (var a = 0u; a < 4u; a++) { fqu[a] = (2.0 * dcu[a]) * ee.diff + (2.0 * c[a]) * ea; }
                                for (var a = 0u; a < 4u; a++) {
                                    for (var b = 0u; b < 4u; b++) {
                                        let M = outerMat3(fqu[a], fqu[b]) * (-invFuu);
                                        for (var r = 0u; r < 3u; r++) {
                                            for (var cl = 0u; cl < 3u; cl++) {
                                                HS[(a * 3u + r) * 12u + (b * 3u + cl)] += M[cl][r];
                                            }
                                        }
                                    }
                                }
                            }
                        } else if (ee.vFree) {
                            let fvv = 2.0 * dot(eb, eb);
                            if (fvv > 1e-16) {
                                let invFvv = 1.0 / fvv;
                                var fqv: array<vec3<f32>, 4>;
                                for (var a = 0u; a < 4u; a++) { fqv[a] = (2.0 * dcv[a]) * ee.diff - (2.0 * c[a]) * eb; }
                                for (var a = 0u; a < 4u; a++) {
                                    for (var b = 0u; b < 4u; b++) {
                                        let M = outerMat3(fqv[a], fqv[b]) * (-invFvv);
                                        for (var r = 0u; r < 3u; r++) {
                                            for (var cl = 0u; cl < 3u; cl++) {
                                                HS[(a * 3u + r) * 12u + (b * 3u + cl)] += M[cl][r];
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        var gFlat = array<f32, 12>(
                            gS[0].x, gS[0].y, gS[0].z, gS[1].x, gS[1].y, gS[1].z,
                            gS[2].x, gS[2].y, gS[2].z, gS[3].x, gS[3].y, gS[3].z
                        );
                        var gCFlat = array<f32, 12>(
                            gradC[0].x, gradC[0].y, gradC[0].z, gradC[1].x, gradC[1].y, gradC[1].z,
                            gradC[2].x, gradC[2].y, gradC[2].z, gradC[3].x, gradC[3].y, gradC[3].z
                        );
                        for (var r = 0u; r < 12u; r++) {
                            for (var cl = 0u; cl < 12u; cl++) {
                                var valH = mVal * (bpp * gFlat[r] * gFlat[cl] + bp * HS[r * 12u + cl]);
                                if (molActive) {
                                    valH += (bp * mcVal) * (gFlat[r] * gCFlat[cl] + gCFlat[r] * gFlat[cl])
                                          + (bVal * mccVal) * gCFlat[r] * gCFlat[cl];
                                }
                                H12[r * 12u + cl] = valH;
                            }
                        }
                        if (molActive) {
                            let Sb = skewMat(eb); let Sa = skewMat(ea);
                            let Sv = skewMat(cVec);
                            var J = array<mat3x3<f32>, 4>(Sb, Sb * -1.0, Sa * -1.0, Sa);
                            var ca = array<f32, 4>(-1.0, 1.0, 0.0, 0.0);
                            var cb = array<f32, 4>(0.0, 0.0, -1.0, 1.0);
                            for (var a = 0u; a < 4u; a++) {
                                for (var b = 0u; b < 4u; b++) {
                                    var blk = (transpose(J[a]) * J[b]) * 2.0;
                                    if (a < 2u && b >= 2u) { blk += Sv * (-2.0 * ca[a] * cb[b]); }
                                    else if (a >= 2u && b < 2u) { blk += Sv * (2.0 * ca[b] * cb[a]); }
                                    blk = blk * (bVal * mcVal);
                                    for (var r = 0u; r < 3u; r++) {
                                        for (var cl = 0u; cl < 3u; cl++) {
                                            H12[(a * 3u + r) * 12u + (b * 3u + cl)] += blk[cl][r];
                                        }
                                    }
                                }
                            }
                        }
                        if (mode.projectPD != 0u) {
                            makePDJacobi12(&H12);
                        }
                    }
                }
            }
        }

        if (mode.computeGrad != 0u) {
            for (var k = 0u; k < 12u; k++) { contactF32Buf[fBase + k] = g12[k]; }
        }
        if (mode.computeHess != 0u) {
            var kSym = 0u;
            for (var r = 0u; r < 12u; r++) {
                for (var c = r; c < 12u; c++) {
                    contactF32Buf[fBase + 12u + kSym] = 0.5 * (H12[r * 12u + c] + H12[c * 12u + r]);
                    kSym++;
                }
            }
        }
    }

    let wgSum = reduceConDF(tid, 64u, eLocal);
    if (tid == 0u && isGuardActive() && wgid.x < params.maxWG) {
        if (wgid.x < wgCount) {
            vertVecBuf[params.offReduceVec4 + 3u * params.maxWG + wgid.x] = vec4<f32>(wgSum, 0.0, 0.0);
        }
    }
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

@compute @workgroup_size(256)
fn ccdSelfPT(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let fIdx = gid.x;
    let isAct = (simState.newtonActive != 0u) && ((params.energyMask & ENERGY_BARRIER) != 0u) && (params.selfCollision != 0u);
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

        for (var q = 0u; q < params.numVerts; q++) {
            if (q == v0 || q == v1 || q == v2) { continue; }
            let xq = vertVecBuf[VV_POS * nPad + q].xyz;
            let dq = vertVecBuf[VV_SEARCH_DIR * nPad + q].xyz;
            let qLo = min(xq, xq + dq);
            let qHi = max(xq, xq + dq);
            if (any(qHi < tLo) || any(qLo > tHi)) { continue; }
            localAlpha = min(localAlpha, accdPTPair(array<vec3<f32>, 4>(xq, x0, x1, x2), array<vec3<f32>, 4>(dq, d0, d1, d2)));
        }
    }

    let wgMin = reduceConMin(tid, localAlpha);
    if (tid == 0u && wgid.x < params.wgFaces) {
        vertVecBuf[params.offReduceVec4 + 7u * params.maxWG + wgid.x].w = wgMin;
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

@compute @workgroup_size(256)
fn ccdSelfEE(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let eAIdx = gid.x;
    let isAct = (simState.newtonActive != 0u) && ((params.energyMask & ENERGY_BARRIER) != 0u) && (params.selfCollision != 0u);
    var localAlpha = 1.0;

    if (isAct && eAIdx < params.numEdges) {
        let nPad = params.nPad;
        let uA = topoBuf[params.offEdgeIndices + eAIdx * 2u + 0u];
        let vA = topoBuf[params.offEdgeIndices + eAIdx * 2u + 1u];
        let xA0 = vertVecBuf[VV_POS * nPad + uA].xyz;
        let xA1 = vertVecBuf[VV_POS * nPad + vA].xyz;
        let dA0 = vertVecBuf[VV_SEARCH_DIR * nPad + uA].xyz;
        let dA1 = vertVecBuf[VV_SEARCH_DIR * nPad + vA].xyz;
        let loA = min(min(xA0, xA0 + dA0), min(xA1, xA1 + dA1)) - vec3<f32>(1e-4);
        let hiA = max(max(xA0, xA0 + dA0), max(xA1, xA1 + dA1)) + vec3<f32>(1e-4);

        for (var eBIdx = eAIdx + 1u; eBIdx < params.numEdges; eBIdx++) {
            let uB = topoBuf[params.offEdgeIndices + eBIdx * 2u + 0u];
            let vB = topoBuf[params.offEdgeIndices + eBIdx * 2u + 1u];
            if (uA == uB || uA == vB || vA == uB || vA == vB) { continue; }
            let xB0 = vertVecBuf[VV_POS * nPad + uB].xyz;
            let xB1 = vertVecBuf[VV_POS * nPad + vB].xyz;
            let dB0 = vertVecBuf[VV_SEARCH_DIR * nPad + uB].xyz;
            let dB1 = vertVecBuf[VV_SEARCH_DIR * nPad + vB].xyz;
            let loB = min(min(xB0, xB0 + dB0), min(xB1, xB1 + dB1));
            let hiB = max(max(xB0, xB0 + dB0), max(xB1, xB1 + dB1));
            if (any(hiA < loB) || any(loA > hiB)) { continue; }
            localAlpha = min(localAlpha, accdEEPair(
                array<vec3<f32>, 4>(xA0, xA1, xB0, xB1),
                array<vec3<f32>, 4>(dA0, dA1, dB0, dB1)
            ));
        }
    }

    let wgMin = reduceConMin(tid, localAlpha);
    if (tid == 0u && wgid.x < params.wgEdges) {
        vertVecBuf[params.offReduceVec4 + 7u * params.maxWG + wgid.x].y = wgMin;
    }
}
