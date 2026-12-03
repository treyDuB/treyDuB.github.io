// Energy/gradient evaluation, gather-only Hessian-vector product, PCG, Newton check, and Armijo line search

struct EvalMode {
    computeGrad: u32,
    isTrial: u32,
    energyTarget: u32,  // 0 = energy0, 1 = energyTrial
    guardKind: u32,     // 0 = always, 1 = newtonActive, 2 = lsActive
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> simState: SimState;
@group(0) @binding(2) var<storage, read_write> kinematics: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> solverVec: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> csrMeta: array<u32>;
@group(0) @binding(5) var<storage, read_write> adjIds: array<u32>;
@group(0) @binding(6) var<storage, read_write> edgeD: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> edgeVisc: array<vec4<f32>>;

@group(1) @binding(0) var<uniform> mode: EvalMode;

// Reduction scratch lives in solverVec starting at 14 * nPad:
// Slice 0: [14*nPad + 0*maxWG ..]
// Slice 1: [14*nPad + 1*maxWG ..]
// Slice 2: [14*nPad + 2*maxWG ..]
var<workgroup> wgDF0: array<vec2<f32>, 256>;
var<workgroup> wgDF1: array<vec2<f32>, 256>;
var<workgroup> wgScalar: array<f32, 256>;

fn isGuardActive() -> bool {
    if (mode.guardKind == 1u) {
        return simState.newtonActive != 0u;
    }
    if (mode.guardKind == 2u) {
        return (simState.newtonActive != 0u) && (simState.lsActive != 0u);
    }
    return true;
}

fn reduceDF0(tid: u32, val: vec2<f32>) -> vec2<f32> {
    wgDF0[tid] = val;
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) {
            wgDF0[tid] = dfAdd(wgDF0[tid], wgDF0[tid + s]);
        }
    }
    workgroupBarrier();
    return wgDF0[0];
}

fn reducePairDF(tid: u32, v0: vec2<f32>, v1: vec2<f32>) {
    wgDF0[tid] = v0;
    wgDF1[tid] = v1;
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) {
            wgDF0[tid] = dfAdd(wgDF0[tid], wgDF0[tid + s]);
            wgDF1[tid] = dfAdd(wgDF1[tid], wgDF1[tid + s]);
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn evalWallInertia(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let i = gid.x;
    let isActive = isGuardActive();

    var eLocal = vec2<f32>(0.0, 0.0);

    if (isActive && i < params.numParticles) {
        let nPad = params.nPad;
        var xi: vec3<f32>;
        if (mode.isTrial != 0u) {
            xi = kinematics[i].xyz + simState.alpha * solverVec[2u * nPad + i].xyz;
            solverVec[i] = vec4<f32>(xi, solverVec[i].w);
        } else {
            xi = kinematics[i].xyz;
        }
        let xPrev = kinematics[2u * nPad + i].xyz;
        let xHat = kinematics[3u * nPad + i].xyz;
        let dH = xi - xHat;

        var e: f32 = 0.5 * params.mass * dot(dH, dH);
        let doGrad = (mode.computeGrad != 0u);
        var g = select(vec3<f32>(0.0), params.mass * dH, doGrad);

        let bx = evalWallBarrierAxis(xi.x, -params.boundsHalfX, params.rightBoundX, params.wallDHat, params.wallKappa, doGrad);
        let by = evalWallBarrierAxis(xi.y, -params.boundsHalfY, params.boundsHalfY, params.wallDHat, params.wallKappa, doGrad);
        let bz = evalWallBarrierAxis(xi.z, -params.boundsHalfZ, params.boundsHalfZ, params.wallDHat, params.wallKappa, doGrad);

        if ((bx.oob | by.oob | bz.oob) != 0u) {
            atomicStore(&simState.oobFlag, 1u);
        } else {
            e += bx.energy + by.energy + bz.energy;
            g += vec3<f32>(bx.grad, by.grad, bz.grad);
        }

        if (doGrad) {
            solverVec[nPad + i] = vec4<f32>(g, 0.0);
        }
        solverVec[11u * nPad + i] = vec4<f32>(xi - xPrev, 0.0);
        eLocal = dfFromF32(e);
    }

    let wgSum = reduceDF0(tid, eLocal);
    if (tid == 0u && isActive && wgid.x < params.numWorkgroups) {
        let base = 14u * params.nPad;
        solverVec[base + wgid.x] = vec4<f32>(wgSum, 0.0, 0.0);
    }
}

@compute @workgroup_size(256)
fn evalIncompViscEnergy(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let i = gid.x;
    let isActive = isGuardActive() && (atomicLoad(&simState.oobFlag) == 0u);

    var eLocal = vec2<f32>(0.0, 0.0);

    if (isActive && i < params.numParticles) {
        let nPad = params.nPad;
        let dt = params.subDt;
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let kIVolDt2 = 0.5 * params.kI * params.restVolume * dt2;
        let kIVolDt3 = params.kI * params.restVolume * dt3;
        let repD2 = params.repDHat * params.repDHat;
        let doGrad = (mode.computeGrad != 0u);
        let isImplicit = (params.engineMode == ENGINE_IMPLICIT);

        let xi = select(kinematics[i].xyz, solverVec[i].xyz, mode.isTrial != 0u);
        let dxi = solverVec[11u * nPad + i].xyz;
        let sd = solverVec[3u * nPad + i].xyz;
        var divV = dot(sd, dxi);

        let begin = csrMeta[params.offAdjOffsets + i];
        let end = csrMeta[params.offAdjOffsets + i + 1u];

        var e: f32 = 0.0;

        if (isImplicit) {
            var vEnergy: f32 = 0.0;
            var repEnergy: f32 = 0.0;
            let vEnergyScale = 0.25 * params.viscosity * dt;
            let repScale = params.kRep * params.spacing * dt2;

            for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
                let j = adjIds[idx];
                let dxj = solverVec[11u * nPad + j].xyz;
                let e1 = edgeD[idx].xyz;
                divV += dot(e1, dxj);

                if (!doGrad) {
                    if (params.viscosity > 0.0) {
                        let u = dxi - dxj;
                        let v0 = edgeVisc[idx];
                        let v1 = edgeVisc[params.maxEdges + idx];
                        let vu = vec3<f32>(
                            v0.x * u.x + v0.w * u.y + v1.x * u.z,
                            v0.w * u.x + v0.y * u.y + v1.y * u.z,
                            v1.x * u.x + v1.y * u.y + v0.z * u.z
                        );
                        vEnergy += dot(u, vu);
                    }
                    if (params.kRep > 0.0) {
                        let xj = select(kinematics[j].xyz, solverVec[j].xyz, mode.isTrial != 0u);
                        let r = xi - xj;
                        let r2 = dot(r, r);
                        if (r2 < repD2 && r2 > 1e-12) {
                            let diff = params.repDHat - sqrt(r2);
                            repEnergy += diff * diff;
                        }
                    }
                }
            }

            let jPrevI = kinematics[i].w;
            let Ji = jPrevI * (1.0 + dt * divV);
            solverVec[i].w = Ji; // jCurr

            let err = Ji - 1.0;
            e += kIVolDt2 * err * err;

            if (doGrad) {
                solverVec[11u * nPad + i].w = kIVolDt3 * err * jPrevI;
            } else {
                e += vEnergyScale * vEnergy + 0.25 * repScale * repEnergy;
            }
        } else {
            // Fixed & Adaptive MLS-SPH
            let hasVisc = (params.viscosity > 0.0);
            var l0 = select(vec3<f32>(0.0), dxi.x * sd, hasVisc);
            var l1 = select(vec3<f32>(0.0), dxi.y * sd, hasVisc);
            var l2 = select(vec3<f32>(0.0), dxi.z * sd, hasVisc);

            let hi = kinematics[nPad + i].w;
            let ji = kinematics[i].w;
            let hbar3 = params.hbar * params.hbar * params.hbar;
            let repBase = params.kRep * params.spacing * dt2;
            var repEnergy: f32 = 0.0;

            for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
                let j = adjIds[idx];
                let dxj = solverVec[11u * nPad + j].xyz;
                let ed = edgeD[idx].xyz;
                divV += dot(ed, dxj);

                if (hasVisc) {
                    l0 += dxj.x * ed;
                    l1 += dxj.y * ed;
                    l2 += dxj.z * ed;
                }

                if (!doGrad && params.kRep > 0.0) {
                    let xj = select(kinematics[j].xyz, solverVec[j].xyz, mode.isTrial != 0u);
                    let r = xi - xj;
                    let r2 = dot(r, r);
                    if (r2 < repD2 && r2 > 1e-12) {
                        let hij = max(hi, kinematics[nPad + j].w);
                        let mlsWeight = 0.5 * (ji + kinematics[j].w) * (hbar3 / (hij * hij * hij));
                        let diff = params.repDHat - sqrt(r2);
                        repEnergy += mlsWeight * diff * diff;
                    }
                }
            }

            let Ji = ji * (1.0 + dt * divV);
            solverVec[i].w = Ji;
            let err = Ji - 1.0;
            e += kIVolDt2 * err * err;
            let si = kIVolDt3 * err * ji;

            if (hasVisc) {
                let vCoeff = params.mass * params.viscosity * dt3;
                let vGradScale = 2.0 * vCoeff;
                let d0 = l0.x;
                let d1 = l1.y;
                let d2 = l2.z;
                let d3 = 0.5 * (l0.y + l1.x);
                let d4 = 0.5 * (l0.z + l2.x);
                let d5 = 0.5 * (l1.z + l2.y);
                let normF2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * (d3 * d3 + d4 * d4 + d5 * d5);
                e += vCoeff * normF2;
                if (doGrad) {
                    solverVec[12u * nPad + i] = vec4<f32>(vGradScale * d0, vGradScale * d1, vGradScale * d2, si);
                    solverVec[13u * nPad + i] = vec4<f32>(vGradScale * d3, vGradScale * d4, vGradScale * d5, 0.0);
                }
            } else if (doGrad) {
                solverVec[12u * nPad + i].w = si;
            }

            if (!doGrad) {
                e += 0.25 * repBase * repEnergy;
            }
        }

        eLocal = dfFromF32(e);
    }

    let wgSum = reduceDF0(tid, eLocal);
    if (tid == 0u && isActive && wgid.x < params.numWorkgroups) {
        let base = 14u * params.nPad + params.maxWorkgroups;
        solverVec[base + wgid.x] = vec4<f32>(wgSum, 0.0, 0.0);
    }
}

@compute @workgroup_size(256)
fn evalGradGather(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let i = gid.x;
    let isActive = isGuardActive() && (mode.computeGrad != 0u) && (atomicLoad(&simState.oobFlag) == 0u);

    var eLocal = vec2<f32>(0.0, 0.0);

    if (isActive && i < params.numParticles) {
        let nPad = params.nPad;
        let dt = params.subDt;
        let dt2 = dt * dt;
        let repD2 = params.repDHat * params.repDHat;
        let isImplicit = (params.engineMode == ENGINE_IMPLICIT);
        let hasVisc = (params.viscosity > 0.0);

        let xi = kinematics[i].xyz;
        let sd = solverVec[3u * nPad + i].xyz;
        var g = solverVec[nPad + i].xyz;

        let begin = csrMeta[params.offAdjOffsets + i];
        let end = csrMeta[params.offAdjOffsets + i + 1u];

        var e: f32 = 0.0;

        if (isImplicit) {
            let dxi = solverVec[11u * nPad + i].xyz;
            let si = solverVec[11u * nPad + i].w;
            g += si * sd;

            let vEnergyScale = 0.25 * params.viscosity * dt;
            let vGradScale = params.viscosity * dt;
            let repScale = params.kRep * params.spacing * dt2;
            var vEnergy: f32 = 0.0;
            var repEnergy: f32 = 0.0;

            for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
                let j = adjIds[idx];
                let dj = solverVec[11u * nPad + j];
                let dtVec = edgeD[params.maxEdges + idx].xyz;
                g += dj.w * dtVec;

                if (hasVisc) {
                    let u = dxi - dj.xyz;
                    let v0 = edgeVisc[idx];
                    let v1 = edgeVisc[params.maxEdges + idx];
                    let vu = vec3<f32>(
                        v0.x * u.x + v0.w * u.y + v1.x * u.z,
                        v0.w * u.x + v0.y * u.y + v1.y * u.z,
                        v1.x * u.x + v1.y * u.y + v0.z * u.z
                    );
                    vEnergy += dot(u, vu);
                    g += vGradScale * vu;
                }

                if (params.kRep > 0.0) {
                    let r = xi - kinematics[j].xyz;
                    let r2 = dot(r, r);
                    if (r2 < repD2 && r2 > 1e-12) {
                        let rLen = sqrt(r2);
                        let diff = params.repDHat - rLen;
                        repEnergy += diff * diff;
                        let gCoeff = -repScale * diff / rLen;
                        g += gCoeff * r;
                    }
                }
            }
            e += vEnergyScale * vEnergy + 0.25 * repScale * repEnergy;
        } else {
            let hi = kinematics[nPad + i].w;
            let ji = kinematics[i].w;
            let hbar3 = params.hbar * params.hbar * params.hbar;
            let repBase = params.kRep * params.spacing * dt2;
            let wiA = solverVec[12u * nPad + i];
            let wiB = solverVec[13u * nPad + i];

            g += wiA.w * sd;
            if (hasVisc) {
                g += vec3<f32>(
                    wiA.x * sd.x + wiB.x * sd.y + wiB.y * sd.z,
                    wiB.x * sd.x + wiA.y * sd.y + wiB.z * sd.z,
                    wiB.y * sd.x + wiB.z * sd.y + wiA.z * sd.z
                );
            }

            var repEnergy: f32 = 0.0;
            for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
                let j = adjIds[idx];
                let dtVec = edgeD[params.maxEdges + idx].xyz;
                let wjA = solverVec[12u * nPad + j];
                let wjB = solverVec[13u * nPad + j];
                g += wjA.w * dtVec;

                if (hasVisc) {
                    g += vec3<f32>(
                        wjA.x * dtVec.x + wjB.x * dtVec.y + wjB.y * dtVec.z,
                        wjB.x * dtVec.x + wjA.y * dtVec.y + wjB.z * dtVec.z,
                        wjB.y * dtVec.x + wjB.z * dtVec.y + wjA.z * dtVec.z
                    );
                }

                if (params.kRep > 0.0) {
                    let r = xi - kinematics[j].xyz;
                    let r2 = dot(r, r);
                    if (r2 < repD2 && r2 > 1e-12) {
                        let hij = max(hi, kinematics[nPad + j].w);
                        let mlsWeight = 0.5 * (ji + kinematics[j].w) * (hbar3 / (hij * hij * hij));
                        let repScale = repBase * mlsWeight;
                        let rLen = sqrt(r2);
                        let diff = params.repDHat - rLen;
                        repEnergy += mlsWeight * diff * diff;
                        let gCoeff = -repScale * diff / rLen;
                        g += gCoeff * r;
                    }
                }
            }
            e += 0.25 * repBase * repEnergy;
        }

        solverVec[nPad + i] = vec4<f32>(g, 0.0);
        eLocal = dfFromF32(e);
    }

    let wgSum = reduceDF0(tid, eLocal);
    if (tid == 0u && isActive && wgid.x < params.numWorkgroups) {
        let base = 14u * params.nPad + 2u * params.maxWorkgroups;
        solverVec[base + wgid.x] = vec4<f32>(wgSum, 0.0, 0.0);
    }
}

@compute @workgroup_size(256)
fn finalizeEnergy(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let isActive = isGuardActive();
    let numWG = params.numWorkgroups;
    let numSlices = select(2u, 3u, mode.computeGrad != 0u);
    let base = 14u * params.nPad;

    var acc = vec2<f32>(0.0, 0.0);
    if (isActive && atomicLoad(&simState.oobFlag) == 0u) {
        for (var s: u32 = 0u; s < numSlices; s = s + 1u) {
            let sliceBase = base + s * params.maxWorkgroups;
            for (var k: u32 = tid; k < numWG; k = k + 256u) {
                acc = dfAdd(acc, solverVec[sliceBase + k].xy);
            }
        }
    }

    let total = reduceDF0(tid, acc);
    if (tid == 0u && isActive) {
        if (mode.energyTarget == 0u) {
            simState.energy0 = total;
        } else {
            simState.energyTrial = total;
        }
    }
}

// Setup wall diagonal, repulsion diagonal (gather-only), and initial PCG vectors
@compute @workgroup_size(256)
fn pcgSetupAndInit(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let i = gid.x;
    let isActive = (simState.newtonActive != 0u);

    var rDotZLocal = vec2<f32>(0.0, 0.0);
    var gNorm2Local = vec2<f32>(0.0, 0.0);

    if (isActive && i < params.numParticles) {
        let nPad = params.nPad;
        let xi = kinematics[i].xyz;

        let wx = evalWallDiagAxis(xi.x, -params.boundsHalfX, params.rightBoundX, params.wallDHat, params.wallKappa);
        let wy = evalWallDiagAxis(xi.y, -params.boundsHalfY, params.boundsHalfY, params.wallDHat, params.wallKappa);
        let wz = evalWallDiagAxis(xi.z, -params.boundsHalfZ, params.boundsHalfZ, params.wallDHat, params.wallKappa);
        let wDiag = vec3<f32>(wx, wy, wz);

        solverVec[5u * nPad + i] = vec4<f32>(vec3<f32>(params.mass) + wDiag, 0.0); // wallMassDiag
        var dH = solverVec[4u * nPad + i].xyz + wDiag; // staticDiagH + wDiag

        if (params.kRep > 0.0) {
            let dt2 = params.subDt * params.subDt;
            let repBase = params.kRep * params.spacing * dt2;
            let repD2 = params.repDHat * params.repDHat;
            let isImplicit = (params.engineMode == ENGINE_IMPLICIT);
            let hi = kinematics[nPad + i].w;
            let ji = kinematics[i].w;
            let hbar3 = params.hbar * params.hbar * params.hbar;

            let begin = csrMeta[params.offAdjOffsets + i];
            let end = csrMeta[params.offAdjOffsets + i + 1u];
            for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
                let j = adjIds[idx];
                let r = xi - kinematics[j].xyz;
                let r2 = dot(r, r);
                if (r2 < repD2 && r2 > 1e-12) {
                    var repScale = repBase;
                    if (!isImplicit) {
                        let hij = max(hi, kinematics[nPad + j].w);
                        let mlsWeight = 0.5 * (ji + kinematics[j].w) * (hbar3 / (hij * hij * hij));
                        repScale = repBase * mlsWeight;
                    }
                    let u2 = (repScale / r2) * (r * r);
                    dH += u2;
                }
            }
        }

        solverVec[6u * nPad + i] = vec4<f32>(dH, 0.0); // diagH

        let r = -solverVec[nPad + i].xyz;
        let invD = 1.0 / max(dH, vec3<f32>(1e-8));
        let z = r * invD;

        solverVec[2u * nPad + i] = vec4<f32>(0.0); // stepDir = 0
        solverVec[7u * nPad + i] = vec4<f32>(r, 0.0); // pcgR
        solverVec[8u * nPad + i] = vec4<f32>(z, 0.0); // pcgZ
        solverVec[9u * nPad + i] = vec4<f32>(z, 0.0); // pcgP

        rDotZLocal = dfFromF32(dot(r, z));
        gNorm2Local = dfFromF32(dot(r, r));
    }

    reducePairDF(tid, rDotZLocal, gNorm2Local);
    if (tid == 0u && isActive && wgid.x < params.numWorkgroups) {
        let base = 14u * params.nPad;
        solverVec[base + wgid.x] = vec4<f32>(wgDF0[0], wgDF1[0]);
    }
}

@compute @workgroup_size(256)
fn finalizePcgInit(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let isActive = (simState.newtonActive != 0u);
    let numWG = params.numWorkgroups;
    let base = 14u * params.nPad;

    var accRZ = vec2<f32>(0.0, 0.0);
    var accGN = vec2<f32>(0.0, 0.0);
    if (isActive) {
        for (var k: u32 = tid; k < numWG; k = k + 256u) {
            let v = solverVec[base + k];
            accRZ = dfAdd(accRZ, v.xy);
            accGN = dfAdd(accGN, v.zw);
        }
    }
    reducePairDF(tid, accRZ, accGN);
    if (tid == 0u && isActive) {
        simState.rDotZ = wgDF0[0];
        simState.gNorm2 = wgDF1[0];
        let gNorm2Val = dfToF32(wgDF1[0]);
        simState.pcgActive = select(0u, 1u, gNorm2Val >= 1e-16);
    }
}

// Hessian-vector product Pass 1: compute D * q -> q4w.w or wsA/wsB
@compute @workgroup_size(256)
fn spmvPass1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (simState.newtonActive == 0u || simState.pcgActive == 0u || i >= params.numParticles) {
        return;
    }
    let nPad = params.nPad;
    let dt = params.subDt;
    let dt2 = dt * dt;
    let dt4 = dt2 * dt2;
    let kIVolDt4 = params.kI * params.restVolume * dt4;
    let isImplicit = (params.engineMode == ENGINE_IMPLICIT);
    let hasVisc = (params.viscosity > 0.0);

    let qi = solverVec[9u * nPad + i].xyz; // pcgP
    let sd = solverVec[3u * nPad + i].xyz;
    let jp = kinematics[i].w;
    let wiScale = kIVolDt4 * jp * jp;

    let begin = csrMeta[params.offAdjOffsets + i];
    let end = csrMeta[params.offAdjOffsets + i + 1u];

    if (isImplicit) {
        var c = dot(sd, qi);
        for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
            let j = adjIds[idx];
            let qj = solverVec[9u * nPad + j].xyz;
            c += dot(edgeD[idx].xyz, qj);
        }
        solverVec[11u * nPad + i] = vec4<f32>(qi, wiScale * c);
    } else {
        var c = dot(sd, qi);
        if (hasVisc) {
            let vGradScale = 2.0 * params.mass * params.viscosity * dt2 * dt;
            var l0 = qi.x * sd;
            var l1 = qi.y * sd;
            var l2 = qi.z * sd;
            for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
                let j = adjIds[idx];
                let qj = solverVec[9u * nPad + j].xyz;
                let ed = edgeD[idx].xyz;
                l0 += qj.x * ed;
                l1 += qj.y * ed;
                l2 += qj.z * ed;
            }
            let wi = wiScale * (l0.x + l1.y + l2.z);
            solverVec[12u * nPad + i] = vec4<f32>(vGradScale * l0.x, vGradScale * l1.y, vGradScale * l2.z, wi);
            solverVec[13u * nPad + i] = vec4<f32>(
                vGradScale * 0.5 * (l0.y + l1.x),
                vGradScale * 0.5 * (l0.z + l2.x),
                vGradScale * 0.5 * (l1.z + l2.y),
                0.0
            );
        } else {
            for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
                let j = adjIds[idx];
                let qj = solverVec[9u * nPad + j].xyz;
                c += dot(edgeD[idx].xyz, qj);
            }
            solverVec[12u * nPad + i].w = wiScale * c;
        }
        solverVec[11u * nPad + i] = vec4<f32>(qi, 0.0);
    }
}

// Hessian-vector product Pass 2: Gather Inertia + Wall + H_I + H_V + symmetric gather repulsion, AND reduce pDotAp
@compute @workgroup_size(256)
fn spmvPass2AndDot(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let i = gid.x;
    let isActive = (simState.newtonActive != 0u) && (simState.pcgActive != 0u);

    var pDotApLocal = vec2<f32>(0.0, 0.0);

    if (isActive && i < params.numParticles) {
        let nPad = params.nPad;
        let dt = params.subDt;
        let dt2 = dt * dt;
        let isImplicit = (params.engineMode == ENGINE_IMPLICIT);
        let hasVisc = (params.viscosity > 0.0);
        let hasRep = (params.kRep > 0.0);

        let qi = solverVec[11u * nPad + i];
        let sd = solverVec[3u * nPad + i].xyz;
        let wm = solverVec[5u * nPad + i].xyz;
        let begin = csrMeta[params.offAdjOffsets + i];
        let end = csrMeta[params.offAdjOffsets + i + 1u];

        var h = wm * qi.xyz;
        let xi = kinematics[i].xyz;
        let repBase = params.kRep * params.spacing * dt2;
        let repD2 = params.repDHat * params.repDHat;
        let hi = kinematics[nPad + i].w;
        let ji = kinematics[i].w;
        let hbar3 = params.hbar * params.hbar * params.hbar;

        if (isImplicit) {
            h += qi.w * sd;
            let vScale = params.viscosity * dt;
            var vSum = vec3<f32>(0.0);

            for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
                let j = adjIds[idx];
                let qj = solverVec[11u * nPad + j];
                let dtVec = edgeD[params.maxEdges + idx].xyz;
                h += qj.w * dtVec;

                if (hasVisc) {
                    let u = qi.xyz - qj.xyz;
                    let v0 = edgeVisc[idx];
                    let v1 = edgeVisc[params.maxEdges + idx];
                    vSum += vec3<f32>(
                        v0.x * u.x + v0.w * u.y + v1.x * u.z,
                        v0.w * u.x + v0.y * u.y + v1.y * u.z,
                        v1.x * u.x + v1.y * u.y + v0.z * u.z
                    );
                }

                if (hasRep) {
                    let r = xi - kinematics[j].xyz;
                    let r2 = dot(r, r);
                    if (r2 < repD2 && r2 > 1e-12) {
                        let s2 = repBase / r2;
                        h += (s2 * dot(r, qi.xyz - qj.xyz)) * r;
                    }
                }
            }
            if (hasVisc) {
                h += vScale * vSum;
            }
        } else {
            let wiA = solverVec[12u * nPad + i];
            let wiB = solverVec[13u * nPad + i];
            h += wiA.w * sd;
            if (hasVisc) {
                h += vec3<f32>(
                    wiA.x * sd.x + wiB.x * sd.y + wiB.y * sd.z,
                    wiB.x * sd.x + wiA.y * sd.y + wiB.z * sd.z,
                    wiB.y * sd.x + wiB.z * sd.y + wiA.z * sd.z
                );
            }

            for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
                let j = adjIds[idx];
                let dtVec = edgeD[params.maxEdges + idx].xyz;
                let wjA = solverVec[12u * nPad + j];
                let wjB = solverVec[13u * nPad + j];
                h += wjA.w * dtVec;

                if (hasVisc) {
                    h += vec3<f32>(
                        wjA.x * dtVec.x + wjB.x * dtVec.y + wjB.y * dtVec.z,
                        wjB.x * dtVec.x + wjA.y * dtVec.y + wjB.z * dtVec.z,
                        wjB.y * dtVec.x + wjB.z * dtVec.y + wjA.z * dtVec.z
                    );
                }

                if (hasRep) {
                    let r = xi - kinematics[j].xyz;
                    let r2 = dot(r, r);
                    if (r2 < repD2 && r2 > 1e-12) {
                        let hij = max(hi, kinematics[nPad + j].w);
                        let mlsWeight = 0.5 * (ji + kinematics[j].w) * (hbar3 / (hij * hij * hij));
                        let s2 = (repBase * mlsWeight) / r2;
                        let qj = solverVec[11u * nPad + j].xyz;
                        h += (s2 * dot(r, qi.xyz - qj)) * r;
                    }
                }
            }
        }

        solverVec[10u * nPad + i] = vec4<f32>(h, 0.0); // pcgAp
        pDotApLocal = dfFromF32(dot(qi.xyz, h));
    }

    let wgSum = reduceDF0(tid, pDotApLocal);
    if (tid == 0u && isActive && wgid.x < params.numWorkgroups) {
        let base = 14u * params.nPad;
        solverVec[base + wgid.x] = vec4<f32>(wgSum, 0.0, 0.0);
    }
}

@compute @workgroup_size(256)
fn finalizePcgAlpha(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let isActive = (simState.newtonActive != 0u) && (simState.pcgActive != 0u);
    let numWG = params.numWorkgroups;
    let base = 14u * params.nPad;

    var acc = vec2<f32>(0.0, 0.0);
    if (isActive) {
        for (var k: u32 = tid; k < numWG; k = k + 256u) {
            acc = dfAdd(acc, solverVec[base + k].xy);
        }
    }
    let pDotApDF = reduceDF0(tid, acc);
    if (tid == 0u && isActive) {
        simState.pDotAp = pDotApDF;
        let pDotApVal = dfToF32(pDotApDF);
        if (pDotApVal <= 1e-20) {
            simState.pcgActive = 0u;
        } else {
            simState.pcgAlpha = dfToF32(simState.rDotZ) / pDotApVal;
        }
    }
}

@compute @workgroup_size(256)
fn pcgUpdateRZ(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let i = gid.x;
    let wasActive = (simState.newtonActive != 0u) && (simState.pcgActive != 0u);
    let nPad = params.nPad;
    let numWG = params.numWorkgroups;
    let base = 14u * nPad;

    // Inline reduction of pDotAp from spmvPass2AndDot (avoids separate finalizePcgAlpha dispatch)
    var accPAp = vec2<f32>(0.0, 0.0);
    if (wasActive) {
        for (var k: u32 = tid; k < numWG; k = k + 256u) {
            accPAp = dfAdd(accPAp, solverVec[base + k].xy);
        }
    }
    let pDotApDF = reduceDF0(tid, accPAp);
    let pDotApVal = dfToF32(pDotApDF);
    let canStep = wasActive && (pDotApVal > 1e-20);
    let alpha = select(0.0, dfToF32(simState.rDotZ) / pDotApVal, canStep);

    if (wgid.x == 0u && tid == 0u && wasActive) {
        simState.pDotAp = pDotApDF;
        if (pDotApVal <= 1e-20) {
            simState.pcgActive = 0u;
        } else {
            simState.pcgAlpha = alpha;
        }
    }

    var newRZLocal = vec2<f32>(0.0, 0.0);
    var newRRLocal = vec2<f32>(0.0, 0.0);

    if (canStep && i < params.numParticles) {
        let p = solverVec[9u * nPad + i].xyz;
        let ap = solverVec[10u * nPad + i].xyz;
        let dH = solverVec[6u * nPad + i].xyz;

        let step = solverVec[2u * nPad + i].xyz + alpha * p;
        let r = solverVec[7u * nPad + i].xyz - alpha * ap;
        let z = r / max(dH, vec3<f32>(1e-8));

        solverVec[2u * nPad + i] = vec4<f32>(step, 0.0);
        solverVec[7u * nPad + i] = vec4<f32>(r, 0.0);
        solverVec[8u * nPad + i] = vec4<f32>(z, 0.0);

        newRZLocal = dfFromF32(dot(r, z));
        newRRLocal = dfFromF32(dot(r, r));
    }

    reducePairDF(tid, newRZLocal, newRRLocal);
    if (tid == 0u && canStep && wgid.x < numWG) {
        // Write into slice 1 (base + maxWorkgroups) so slice 0 pDotAp isn't clobbered mid-flight across workgroups
        solverVec[base + params.maxWorkgroups + wgid.x] = vec4<f32>(wgDF0[0], wgDF1[0]);
    }
}

@compute @workgroup_size(256)
fn finalizePcgBeta(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let isActive = (simState.newtonActive != 0u) && (simState.pcgActive != 0u);
    let numWG = params.numWorkgroups;
    let base = 14u * params.nPad + params.maxWorkgroups;

    var accRZ = vec2<f32>(0.0, 0.0);
    var accRR = vec2<f32>(0.0, 0.0);
    if (isActive) {
        for (var k: u32 = tid; k < numWG; k = k + 256u) {
            let v = solverVec[base + k];
            accRZ = dfAdd(accRZ, v.xy);
            accRR = dfAdd(accRR, v.zw);
        }
    }
    reducePairDF(tid, accRZ, accRR);
    if (tid == 0u && isActive) {
        let newRZ = wgDF0[0];
        let newRR = wgDF1[0];
        simState.newRDotZ = newRZ;
        simState.newRNorm2 = newRR;

        let tol2 = 1e-5 * dfToF32(simState.gNorm2);
        if (dfToF32(newRR) <= tol2) {
            simState.pcgActive = 0u;
        } else {
            let oldRZ = max(dfToF32(simState.rDotZ), 1e-30);
            simState.pcgBeta = dfToF32(newRZ) / oldRZ;
            simState.rDotZ = newRZ;
        }
    }
}

@compute @workgroup_size(256)
fn pcgUpdateP(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let i = gid.x;
    let wasActive = (simState.newtonActive != 0u) && (simState.pcgActive != 0u);
    let nPad = params.nPad;
    let numWG = params.numWorkgroups;
    let base = 14u * nPad + params.maxWorkgroups;

    // Inline reduction of (newRDotZ, newRNorm2) from pcgUpdateRZ (avoids separate finalizePcgBeta dispatch)
    var accRZ = vec2<f32>(0.0, 0.0);
    var accRR = vec2<f32>(0.0, 0.0);
    if (wasActive) {
        for (var k: u32 = tid; k < numWG; k = k + 256u) {
            let v = solverVec[base + k];
            accRZ = dfAdd(accRZ, v.xy);
            accRR = dfAdd(accRR, v.zw);
        }
    }
    reducePairDF(tid, accRZ, accRR);
    let newRZ = wgDF0[0];
    let newRR = wgDF1[0];
    let tol2 = 1e-5 * dfToF32(simState.gNorm2);
    let converged = (dfToF32(newRR) <= tol2);
    let oldRZ = max(dfToF32(simState.rDotZ), 1e-30);
    let beta = select(dfToF32(newRZ) / oldRZ, 0.0, converged);

    if (wgid.x == 0u && tid == 0u && wasActive) {
        simState.newRDotZ = newRZ;
        simState.newRNorm2 = newRR;
        if (converged) {
            simState.pcgActive = 0u;
        } else {
            simState.pcgBeta = beta;
            simState.rDotZ = newRZ;
        }
    }

    if (wasActive && !converged && i < params.numParticles) {
        let z = solverVec[8u * nPad + i].xyz;
        let p = solverVec[9u * nPad + i].xyz;
        solverVec[9u * nPad + i] = vec4<f32>(z + beta * p, 0.0);
    }
}

// Compute Newton gDotP, maxStepInf, alphaMax for Armijo line search
@compute @workgroup_size(256)
fn newtonCheckStep(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let i = gid.x;
    let isActive = (simState.newtonActive != 0u);

    var gDotPLocal = vec2<f32>(0.0, 0.0);
    var maxStepLocal: f32 = 0.0;
    var alphaMaxLocal: f32 = 1.0;

    if (isActive && i < params.numParticles) {
        let nPad = params.nPad;
        let pos = kinematics[i].xyz;
        let grad = solverVec[nPad + i].xyz;
        let pk = solverVec[2u * nPad + i].xyz;

        gDotPLocal = dfFromF32(dot(grad, pk));
        maxStepLocal = max(abs(pk.x), max(abs(pk.y), abs(pk.z)));

        alphaMaxLocal = checkWallStepAsym(pos.x, -params.boundsHalfX, params.rightBoundX, pk.x, alphaMaxLocal);
        alphaMaxLocal = checkWallStepAsym(pos.y, -params.boundsHalfY, params.boundsHalfY, pk.y, alphaMaxLocal);
        alphaMaxLocal = checkWallStepAsym(pos.z, -params.boundsHalfZ, params.boundsHalfZ, pk.z, alphaMaxLocal);
    }

    wgDF0[tid] = gDotPLocal;
    wgDF1[tid] = vec2<f32>(maxStepLocal, alphaMaxLocal);
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) {
            wgDF0[tid] = dfAdd(wgDF0[tid], wgDF0[tid + s]);
            wgDF1[tid].x = max(wgDF1[tid].x, wgDF1[tid + s].x);
            wgDF1[tid].y = min(wgDF1[tid].y, wgDF1[tid + s].y);
        }
    }
    workgroupBarrier();

    if (tid == 0u && isActive && wgid.x < params.numWorkgroups) {
        let base = 14u * params.nPad;
        solverVec[base + wgid.x] = vec4<f32>(wgDF0[0], wgDF1[0].x, wgDF1[0].y);
    }
}

@compute @workgroup_size(256)
fn finalizeNewtonCheck(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let isActive = (simState.newtonActive != 0u);
    let numWG = params.numWorkgroups;
    let base = 14u * params.nPad;

    var accGP = vec2<f32>(0.0, 0.0);
    var maxStep: f32 = 0.0;
    var minAlpha: f32 = 1.0;

    if (isActive) {
        for (var k: u32 = tid; k < numWG; k = k + 256u) {
            let v = solverVec[base + k];
            accGP = dfAdd(accGP, v.xy);
            maxStep = max(maxStep, v.z);
            minAlpha = min(minAlpha, v.w);
        }
    }

    wgDF0[tid] = accGP;
    wgDF1[tid] = vec2<f32>(maxStep, minAlpha);
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) {
            wgDF0[tid] = dfAdd(wgDF0[tid], wgDF0[tid + s]);
            wgDF1[tid].x = max(wgDF1[tid].x, wgDF1[tid + s].x);
            wgDF1[tid].y = min(wgDF1[tid].y, wgDF1[tid + s].y);
        }
    }
    workgroupBarrier();

    if (tid == 0u && isActive) {
        let gDotPDF = wgDF0[0];
        let gDotPVal = dfToF32(gDotPDF);
        let maxStepVal = wgDF1[0].x;
        let alphaMaxVal = wgDF1[0].y;

        simState.gDotP = gDotPDF;
        simState.maxStepInf = maxStepVal;
        simState.alphaMax = alphaMaxVal;
        simState.alpha = alphaMaxVal;
        simState.lsAccepted = 0u;
        atomicStore(&simState.oobFlag, 0u);

        let eps: f32 = 5e-3;
        if ((maxStepVal * params.invDt) <= eps || gDotPVal >= 0.0) {
            simState.newtonActive = 0u;
            simState.lsActive = 0u;
        } else {
            simState.lsActive = 1u;
        }
    }
}

@compute @workgroup_size(256)
fn axpyTrial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (simState.newtonActive == 0u || simState.lsActive == 0u || i >= params.numParticles) {
        return;
    }
    let nPad = params.nPad;
    let pos = kinematics[i].xyz;
    let pk = solverVec[2u * nPad + i].xyz;
    solverVec[i] = vec4<f32>(pos + simState.alpha * pk, solverVec[i].w);
}

@compute @workgroup_size(256)
fn lsCheckAccept(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let isActive = (simState.newtonActive != 0u) && (simState.lsActive != 0u);
    let oob = atomicLoad(&simState.oobFlag);
    let numWG = params.numWorkgroups;
    let base = 14u * params.nPad;

    var acc = vec2<f32>(0.0, 0.0);
    if (isActive && oob == 0u) {
        for (var s: u32 = 0u; s < 2u; s = s + 1u) {
            let sliceBase = base + s * params.maxWorkgroups;
            for (var k: u32 = tid; k < numWG; k = k + 256u) {
                acc = dfAdd(acc, solverVec[sliceBase + k].xy);
            }
        }
    }
    let total = reduceDF0(tid, acc);

    if (tid == 0u && isActive) {
        simState.energyTrial = total;
        if (oob == 0u) {
            let eTrial = dfToF32(total);
            let e0 = dfToF32(simState.energy0);
            let gDotPVal = dfToF32(simState.gDotP);
            if (eTrial <= e0 + 1e-4 * simState.alpha * gDotPVal) {
                simState.lsAccepted = 1u;
                simState.lsActive = 0u;
                return;
            }
        }
        simState.alpha *= 0.5;
        atomicStore(&simState.oobFlag, 0u);
    }
}

@compute @workgroup_size(256)
fn lsCommitOrStop(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (simState.newtonActive == 0u) {
        return;
    }
    if (simState.lsAccepted != 0u && i < params.numParticles) {
        kinematics[i] = vec4<f32>(solverVec[i].xyz, kinematics[i].w);
    }
    if (i == 0u) {
        atomicStore(&simState.oobFlag, 0u);
        let eps: f32 = 5e-3;
        if (simState.lsAccepted == 0u || ((simState.alpha * simState.maxStepInf) * params.invDt) <= eps) {
            simState.newtonActive = 0u;
        } else {
            simState.pcgActive = 1u;
        }
    }
}
