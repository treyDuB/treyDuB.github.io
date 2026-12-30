// Neighbor search, Adaptive K-NN radius, CSR graph build, precomputed gradient edges, and static Hessian diagonal

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> simState: SimState;
@group(0) @binding(2) var<storage, read_write> kinematics: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> solverVec: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> csrMeta: array<u32>;
@group(0) @binding(5) var<storage, read_write> adjIds: array<u32>;
@group(0) @binding(6) var<storage, read_write> edgeD: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> edgeVisc: array<vec4<f32>>;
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

