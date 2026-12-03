// Neighbor search, Adaptive K-NN radius, CSR graph build, precomputed gradient edges, and static Hessian diagonal

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> simState: SimState;
@group(0) @binding(2) var<storage, read_write> kinematics: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> solverVec: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> csrMeta: array<u32>;
@group(0) @binding(5) var<storage, read_write> adjIds: array<u32>;
@group(0) @binding(6) var<storage, read_write> edgeD: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> edgeVisc: array<vec4<f32>>;

// solverVec slab offsets (multiples of nPad):
// 0: xTrial (xyz, w=jCurr)
// 1: grad
// 2: stepDir
// 3: selfD
// 4: staticDiagH
// 5: wallMassDiag
// 6: diagH
// 7: pcgR
// 8: pcgZ
// 9: pcgP
// 10: pcgAp
// 11: q4w
// 12: wsA
// 13: wsB

fn evalCubicSplineW(r2: f32, h: f32, invH: f32, sigma3: f32) -> f32 {
    let q = sqrt(r2) * invH;
    if (q <= 0.5) {
        return sigma3 * (6.0 * (q * q * q - q * q) + 1.0);
    }
    let oneMinusQ = 1.0 - q;
    return sigma3 * 2.0 * oneMinusQ * oneMinusQ * oneMinusQ;
}

// Pass 1a: Fixed-radius density + (if Adaptive MLS) K-th nearest neighbor h_i via 32-entry max-heap
// Also writes deg[i] directly for ImplicitSPH and Fixed-MLS.
@compute @workgroup_size(256)
fn countAndDensity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles) {
        return;
    }
    let nPad = params.nPad;
    let xi = kinematics[2u * nPad + i].xyz;
    let hRho = params.hbar;
    let hRho2 = hRho * hRho;
    let invHRho = 1.0 / hRho;
    let sigma3Rho = 8.0 / (PI * hRho * hRho * hRho);
    let hMax2 = params.hMax * params.hMax;
    let isAdaptive = (params.engineMode == ENGINE_ADAPTIVE_MLS);
    let kTarget = max(1u, min(params.kNeighbors, 32u));

    var rho: f32 = params.mass * sigma3Rho;
    var degCount: u32 = 0u;

    var heap: array<f32, 32>;
    var heapSize: u32 = 0u;
    var candCount: u32 = 0u;

    let cell = coordToCell(xi, params);
    let gx = i32(params.gridX);
    let gy = i32(params.gridY);
    let gz = i32(params.gridZ);

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        let nz = i32(cell.z) + dz;
        if (nz < 0 || nz >= gz) { continue; }
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            let ny = i32(cell.y) + dy;
            if (ny < 0 || ny >= gy) { continue; }
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let nx = i32(cell.x) + dx;
                if (nx < 0 || nx >= gx) { continue; }

                let cid = (u32(nz) * params.gridY + u32(ny)) * params.gridX + u32(nx);
                let cBegin = csrMeta[params.offCellStart + cid];
                let cEnd = csrMeta[params.offCellStart + cid + 1u];

                for (var j: u32 = cBegin; j < cEnd; j = j + 1u) {
                    if (j == i) { continue; }
                    let r = xi - kinematics[2u * nPad + j].xyz;
                    let r2 = dot(r, r);
                    if (r2 <= 1e-12) { continue; }

                    if (r2 < hRho2) {
                        rho += params.mass * evalCubicSplineW(r2, hRho, invHRho, sigma3Rho);
                        if (!isAdaptive) {
                            degCount += 1u;
                        }
                    }

                    if (isAdaptive && r2 < hMax2) {
                        candCount += 1u;
                        if (heapSize < kTarget) {
                            var cur = heapSize;
                            heap[cur] = r2;
                            heapSize += 1u;
                            while (cur > 0u) {
                                let parent = (cur - 1u) >> 1u;
                                if (heap[parent] < heap[cur]) {
                                    let tmp = heap[parent];
                                    heap[parent] = heap[cur];
                                    heap[cur] = tmp;
                                    cur = parent;
                                } else {
                                    break;
                                }
                            }
                        } else if (r2 < heap[0]) {
                            heap[0] = r2;
                            var cur: u32 = 0u;
                            loop {
                                let left = (cur << 1u) + 1u;
                                let right = left + 1u;
                                var largest = cur;
                                if (left < kTarget && heap[left] > heap[largest]) {
                                    largest = left;
                                }
                                if (right < kTarget && heap[right] > heap[largest]) {
                                    largest = right;
                                }
                                if (largest == cur) { break; }
                                let tmp = heap[cur];
                                heap[cur] = heap[largest];
                                heap[largest] = tmp;
                                cur = largest;
                            }
                        }
                    }
                }
            }
        }
    }

    rho += computeAnalyticalWallDensity(
        xi, -params.boundsHalfX, params.rightBoundX,
        params.boundsHalfY, params.boundsHalfZ, hRho, params.restDensity
    );
    kinematics[2u * nPad + i].w = max(rho, params.restDensity);

    if (isAdaptive) {
        var hi = params.hMax;
        if (candCount >= kTarget) {
            hi = clamp(sqrt(heap[0]), params.hMin, params.hMax);
        }
        kinematics[nPad + i].w = hi;
    } else {
        kinematics[nPad + i].w = hRho;
        csrMeta[params.offDeg + i] = degCount;
    }
}

// Pass 1b (Adaptive MLS only): Count symmetric adaptive neighbors where r2 < max(h_i, h_j)^2
@compute @workgroup_size(256)
fn countAdaptiveNeighbors(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles || params.engineMode != ENGINE_ADAPTIVE_MLS) {
        return;
    }
    let nPad = params.nPad;
    let xi = kinematics[2u * nPad + i].xyz;
    let hi = kinematics[nPad + i].w;
    var degCount: u32 = 0u;

    let cell = coordToCell(xi, params);
    let gx = i32(params.gridX);
    let gy = i32(params.gridY);
    let gz = i32(params.gridZ);

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        let nz = i32(cell.z) + dz;
        if (nz < 0 || nz >= gz) { continue; }
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            let ny = i32(cell.y) + dy;
            if (ny < 0 || ny >= gy) { continue; }
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let nx = i32(cell.x) + dx;
                if (nx < 0 || nx >= gx) { continue; }

                let cid = (u32(nz) * params.gridY + u32(ny)) * params.gridX + u32(nx);
                let cBegin = csrMeta[params.offCellStart + cid];
                let cEnd = csrMeta[params.offCellStart + cid + 1u];

                for (var j: u32 = cBegin; j < cEnd; j = j + 1u) {
                    if (j == i) { continue; }
                    let r = xi - kinematics[2u * nPad + j].xyz;
                    let r2 = dot(r, r);
                    let hij = max(hi, kinematics[nPad + j].w);
                    if (r2 < hij * hij && r2 > 1e-12) {
                        degCount += 1u;
                    }
                }
            }
        }
    }
    csrMeta[params.offDeg + i] = degCount;
}

// Fill CSR adjIds + edgeOwner and insertion-sort each row for fast binary-search transpose lookup
@compute @workgroup_size(256)
fn fillAndSortCSR(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles) {
        return;
    }
    let nPad = params.nPad;
    let xi = kinematics[2u * nPad + i].xyz;
    let hi = kinematics[nPad + i].w;
    let isAdaptive = (params.engineMode == ENGINE_ADAPTIVE_MLS);
    let hRho2 = params.hbar * params.hbar;

    let rowStart = csrMeta[params.offAdjOffsets + i];
    var writeIdx = rowStart;

    let cell = coordToCell(xi, params);
    let gx = i32(params.gridX);
    let gy = i32(params.gridY);
    let gz = i32(params.gridZ);

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        let nz = i32(cell.z) + dz;
        if (nz < 0 || nz >= gz) { continue; }
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            let ny = i32(cell.y) + dy;
            if (ny < 0 || ny >= gy) { continue; }
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let nx = i32(cell.x) + dx;
                if (nx < 0 || nx >= gx) { continue; }

                let cid = (u32(nz) * params.gridY + u32(ny)) * params.gridX + u32(nx);
                let cBegin = csrMeta[params.offCellStart + cid];
                let cEnd = csrMeta[params.offCellStart + cid + 1u];

                for (var j: u32 = cBegin; j < cEnd; j = j + 1u) {
                    if (j == i) { continue; }
                    let r = xi - kinematics[2u * nPad + j].xyz;
                    let r2 = dot(r, r);
                    let r2Max = select(hRho2, max(hi, kinematics[nPad + j].w) * max(hi, kinematics[nPad + j].w), isAdaptive);
                    if (r2 < r2Max && r2 > 1e-12) {
                        if (writeIdx < params.maxEdges) {
                            adjIds[writeIdx] = j;
                            adjIds[params.maxEdges + writeIdx] = i;
                            writeIdx += 1u;
                        } else {
                            atomicStore(&simState.edgeOverflow, 1u);
                        }
                    }
                }
            }
        }
    }

    // Insertion sort [rowStart .. writeIdx)
    for (var k: u32 = rowStart + 1u; k < writeIdx; k = k + 1u) {
        let key = adjIds[k];
        var m = k;
        while (m > rowStart && adjIds[m - 1u] > key) {
            adjIds[m] = adjIds[m - 1u];
            m -= 1u;
        }
        adjIds[m] = key;
    }
}

// Pass 2 (ImplicitSPH): Precompute kernel-corrected gradient d_ij and symmetric viscosity tensor V_ij
@compute @workgroup_size(256)
fn precomputeEdgesImplicit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles || params.engineMode != ENGINE_IMPLICIT) {
        return;
    }
    let nPad = params.nPad;
    let xi = kinematics[2u * nPad + i].xyz;
    let rhoi = kinematics[2u * nPad + i].w;

    let h = params.hbar;
    let h2 = h * h;
    let h4 = h2 * h2;
    let h5 = h4 * h;
    let invH = 1.0 / h;
    let gradCoeffA = 48.0 / (PI * h5);
    let gradCoeffB = -48.0 / (PI * h4);
    let epsV = 0.01 * h2;
    let dt = params.subDt;

    let begin = csrMeta[params.offAdjOffsets + i];
    let end = csrMeta[params.offAdjOffsets + i + 1u];
    let deg = end - begin;

    var dii = vec3<f32>(0.0);
    var bRow0 = vec3<f32>(0.0);
    var bRow1 = vec3<f32>(0.0);
    var bRow2 = vec3<f32>(0.0);

    for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
        let j = adjIds[idx];
        let xjRho = kinematics[2u * nPad + j];
        let rVec = xi - xjRho.xyz;
        let r2 = dot(rVec, rVec);
        let r = sqrt(r2);
        let q = r * invH;

        var gScale: f32;
        if (q <= 0.5) {
            gScale = gradCoeffA * (3.0 * q - 2.0);
        } else {
            let oneMinusQ = 1.0 - q;
            gScale = gradCoeffB * (oneMinusQ * oneMinusQ) / r;
        }
        let dScale = params.mass / (dt * xjRho.w);
        let dVal = (dScale * gScale) * rVec;

        edgeD[idx] = vec4<f32>(dVal, 0.0);
        edgeD[params.maxEdges + idx] = vec4<f32>(0.0);
        dii -= dVal;

        let dtD = dt * dVal;
        bRow0 += (-rVec.x) * dtD;
        bRow1 += (-rVec.y) * dtD;
        bRow2 += (-rVec.z) * dtD;

        let vCoeff = 20.0 * (params.mass * params.mass / (rhoi + xjRho.w)) * (-gScale) / (r2 + epsV);
        edgeVisc[idx] = vec4<f32>(
            vCoeff * rVec.x * rVec.x,
            vCoeff * rVec.y * rVec.y,
            vCoeff * rVec.z * rVec.z,
            vCoeff * rVec.x * rVec.y
        );
        edgeVisc[params.maxEdges + idx] = vec4<f32>(
            vCoeff * rVec.x * rVec.z,
            vCoeff * rVec.y * rVec.z,
            0.0, 0.0
        );
    }

    if (deg >= 3u) {
        let invRes = invert3x3Pivot(Mat3(bRow0, bRow1, bRow2), 1e-3);
        if (invRes.ok) {
            let invB = invRes.m;
            dii = vec3<f32>(0.0);
            for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
                let dOld = edgeD[idx].xyz;
                let dNew = vec3<f32>(
                    invB.r0.x * dOld.x + invB.r1.x * dOld.y + invB.r2.x * dOld.z,
                    invB.r0.y * dOld.x + invB.r1.y * dOld.y + invB.r2.y * dOld.z,
                    invB.r0.z * dOld.x + invB.r1.z * dOld.y + invB.r2.z * dOld.z
                );
                edgeD[idx] = vec4<f32>(dNew, 0.0);
                dii -= dNew;
            }
        }
    }

    solverVec[3u * nPad + i] = vec4<f32>(dii, 0.0);
}

// Pass 2 (Fixed & Adaptive MLS-SPH): Precompute MLS shape function gradients grad_x phi_j(x_i) / dt
@compute @workgroup_size(256)
fn precomputeEdgesMLS(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles || params.engineMode == ENGINE_IMPLICIT) {
        return;
    }
    let nPad = params.nPad;
    let xi = kinematics[2u * nPad + i].xyz;
    let hi = kinematics[nPad + i].w;
    let invHi = 1.0 / hi;
    let invDt = params.invDt;

    let begin = csrMeta[params.offAdjOffsets + i];
    let end = csrMeta[params.offAdjOffsets + i + 1u];
    let deg = end - begin;

    var A = array<vec4<f32>, 4>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0)
    );
    var dAx = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var dAy = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var dAz = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));

    for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
        let j = adjIds[idx];
        let rVec = xi - kinematics[2u * nPad + j].xyz;
        let r = length(rVec);
        let hij = max(hi, kinematics[nPad + j].w);
        let q = r / hij;

        var wHat: f32;
        var dwDq: f32;
        if (q <= 0.5) {
            wHat = 6.0 * (q * q * q - q * q) + 1.0;
            dwDq = 6.0 * (3.0 * q * q - 2.0 * q);
        } else {
            let oneMinusQ = 1.0 - q;
            wHat = 2.0 * oneMinusQ * oneMinusQ * oneMinusQ;
            dwDq = -6.0 * oneMinusQ * oneMinusQ;
        }

        let pVec = vec4<f32>(1.0, -rVec.x * invHi, -rVec.y * invHi, -rVec.z * invHi);
        let dwScale = (hi / (hij * r)) * dwDq;
        let dw = dwScale * rVec;

        let pW = pVec * wHat;
        let pDWx = pVec * dw.x;
        let pDWy = pVec * dw.y;
        let pDWz = pVec * dw.z;

        A[0] += pVec.x * pW;  A[1] += pVec.y * pW;  A[2] += pVec.z * pW;  A[3] += pVec.w * pW;
        dAx[0] += pVec.x * pDWx; dAx[1] += pVec.y * pDWx; dAx[2] += pVec.z * pDWx; dAx[3] += pVec.w * pDWx;
        dAy[0] += pVec.x * pDWy; dAy[1] += pVec.y * pDWy; dAy[2] += pVec.z * pDWy; dAy[3] += pVec.w * pDWy;
        dAz[0] += pVec.x * pDWz; dAz[1] += pVec.y * pDWz; dAz[2] += pVec.z * pDWz; dAz[3] += pVec.w * pDWz;
    }

    var mlsValid = false;
    var invA: Inv4Res;
    if (deg >= 4u) {
        invA = invert4x4Pivot(A[0], A[1], A[2], A[3], 1e-4);
        mlsValid = invA.ok;
    }

    var dii = vec3<f32>(0.0);

    if (mlsValid) {
        let c0 = vec4<f32>(invA.r0.x, invA.r1.x, invA.r2.x, invA.r3.x);

        let rhsX = vec4<f32>(0.0, 1.0, 0.0, 0.0) - vec4<f32>(dot(dAx[0], c0), dot(dAx[1], c0), dot(dAx[2], c0), dot(dAx[3], c0));
        let rhsY = vec4<f32>(0.0, 0.0, 1.0, 0.0) - vec4<f32>(dot(dAy[0], c0), dot(dAy[1], c0), dot(dAy[2], c0), dot(dAy[3], c0));
        let rhsZ = vec4<f32>(0.0, 0.0, 0.0, 1.0) - vec4<f32>(dot(dAz[0], c0), dot(dAz[1], c0), dot(dAz[2], c0), dot(dAz[3], c0));

        let bx = vec4<f32>(dot(invA.r0, rhsX), dot(invA.r1, rhsX), dot(invA.r2, rhsX), dot(invA.r3, rhsX));
        let by = vec4<f32>(dot(invA.r0, rhsY), dot(invA.r1, rhsY), dot(invA.r2, rhsY), dot(invA.r3, rhsY));
        let bz = vec4<f32>(dot(invA.r0, rhsZ), dot(invA.r1, rhsZ), dot(invA.r2, rhsZ), dot(invA.r3, rhsZ));

        let invHiDt = invHi * invDt;

        for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
            let j = adjIds[idx];
            let rVec = xi - kinematics[2u * nPad + j].xyz;
            let r = length(rVec);
            let hij = max(hi, kinematics[nPad + j].w);
            let q = r / hij;

            var wHat: f32;
            var dwDq: f32;
            if (q <= 0.5) {
                wHat = 6.0 * (q * q * q - q * q) + 1.0;
                dwDq = 6.0 * (3.0 * q * q - 2.0 * q);
            } else {
                let oneMinusQ = 1.0 - q;
                wHat = 2.0 * oneMinusQ * oneMinusQ * oneMinusQ;
                dwDq = -6.0 * oneMinusQ * oneMinusQ;
            }

            let pVec = vec4<f32>(1.0, -rVec.x * invHi, -rVec.y * invHi, -rVec.z * invHi);
            let dwScale = (hi / (hij * r)) * dwDq;
            let dw = dwScale * rVec;

            let c0DotP = dot(c0, pVec);
            let gVal = invHiDt * vec3<f32>(
                dot(bx, pVec) * wHat + c0DotP * dw.x,
                dot(by, pVec) * wHat + c0DotP * dw.y,
                dot(bz, pVec) * wHat + c0DotP * dw.z
            );

            edgeD[idx] = vec4<f32>(gVal, 0.0);
            edgeD[params.maxEdges + idx] = vec4<f32>(0.0);
            dii -= gVal;
        }
    } else {
        for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
            let j = adjIds[idx];
            let xjRho = kinematics[2u * nPad + j];
            let rVec = xi - xjRho.xyz;
            let r = length(rVec);
            let hij = max(hi, kinematics[nPad + j].w);
            let hij4 = hij * hij * hij * hij;
            let q = r / hij;

            var dwDq: f32;
            if (q <= 0.5) {
                dwDq = 6.0 * (3.0 * q * q - 2.0 * q);
            } else {
                let oneMinusQ = 1.0 - q;
                dwDq = -6.0 * oneMinusQ * oneMinusQ;
            }

            let gScale = (8.0 / (PI * hij4)) * dwDq / r;
            let dScale = (params.mass / (params.subDt * xjRho.w)) * gScale;
            let dVal = dScale * rVec;

            edgeD[idx] = vec4<f32>(dVal, 0.0);
            edgeD[params.maxEdges + idx] = vec4<f32>(0.0);
            dii -= dVal;
        }
    }

    solverVec[3u * nPad + i] = vec4<f32>(dii, 0.0);
}

// Pass 3: 1 thread per edge conflict-free transpose lookup edgeDT[idx] = edgeD[revIdx]
@compute @workgroup_size(256)
fn populateTransposeEdges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let totalEdges = min(simState.totalEdges, params.maxEdges);
    if (idx >= totalEdges) {
        return;
    }
    let j = adjIds[idx];
    let i = adjIds[params.maxEdges + idx];

    let jBegin = csrMeta[params.offAdjOffsets + j];
    let jEnd = csrMeta[params.offAdjOffsets + j + 1u];

    // Binary search for i in sorted adjIds[jBegin .. jEnd)
    var lo = jBegin;
    var hi = jEnd;
    while (lo < hi) {
        let mid = lo + ((hi - lo) >> 1u);
        let val = adjIds[mid];
        if (val < i) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }

    if (lo < jEnd && adjIds[lo] == i) {
        edgeD[params.maxEdges + idx] = edgeD[lo];
    } else {
        edgeD[params.maxEdges + idx] = vec4<f32>(0.0);
    }
}

// Pass 4: Hoist Newton-invariant diagonal Hessian terms (mass + H_I diag + H_V diag)
@compute @workgroup_size(256)
fn computeStaticDiagH(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles) {
        return;
    }
    let nPad = params.nPad;
    let dt = params.subDt;
    let dt2 = dt * dt;
    let dt4 = dt2 * dt2;
    let kIVolDt4 = params.kI * params.restVolume * dt4;
    let isImplicit = (params.engineMode == ENGINE_IMPLICIT);

    let jPrevI = kinematics[i].w;
    let ai = kIVolDt4 * jPrevI * jPrevI;
    let sd = solverVec[3u * nPad + i].xyz;
    var d = vec3<f32>(params.mass) + ai * (sd * sd);

    let begin = csrMeta[params.offAdjOffsets + i];
    let end = csrMeta[params.offAdjOffsets + i + 1u];

    if (isImplicit) {
        let vScale = params.viscosity * dt;
        for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
            let j = adjIds[idx];
            let dtVec = edgeD[params.maxEdges + idx].xyz;
            let jp = kinematics[j].w;
            let aj = kIVolDt4 * jp * jp;
            d += aj * (dtVec * dtVec);
            if (params.viscosity > 0.0) {
                let v0 = edgeVisc[idx].xyz;
                d += vScale * v0;
            }
        }
    } else {
        let vCoeff = params.mass * params.viscosity * dt2 * dt;
        if (params.viscosity > 0.0) {
            let norm2Self = dot(sd, sd);
            d += vCoeff * (vec3<f32>(norm2Self) + sd * sd);
        }
        for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
            let j = adjIds[idx];
            let dtVec = edgeD[params.maxEdges + idx].xyz;
            let jp = kinematics[j].w;
            let aj = kIVolDt4 * jp * jp;
            d += aj * (dtVec * dtVec);
            if (params.viscosity > 0.0) {
                let norm2 = dot(dtVec, dtVec);
                d += vCoeff * (vec3<f32>(norm2) + dtVec * dtVec);
            }
        }
    }

    solverVec[4u * nPad + i] = vec4<f32>(d, 0.0);
}
