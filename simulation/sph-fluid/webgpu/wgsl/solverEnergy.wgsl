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
