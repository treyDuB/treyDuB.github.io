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
