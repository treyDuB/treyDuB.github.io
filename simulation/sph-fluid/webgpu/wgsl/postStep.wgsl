// Post-Newton deformation gradient update (Jacobi SVD + clamping + relaxation), velocity update, and mouse force

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> simState: SimState;
@group(0) @binding(2) var<storage, read_write> kinematics: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> deform: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> solverVec: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> csrMeta: array<u32>;
@group(0) @binding(6) var<storage, read_write> adjIds: array<u32>;
@group(0) @binding(7) var<storage, read_write> edgeD: array<vec4<f32>>;

// Recompute final q4w = pos - xPrev and divV -> jCurr after Newton loop converges
@compute @workgroup_size(256)
fn evalFinalDx(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles) {
        return;
    }
    let nPad = params.nPad;
    let pos = kinematics[i].xyz;
    let xPrev = kinematics[2u * nPad + i].xyz;
    solverVec[11u * nPad + i] = vec4<f32>(pos - xPrev, 0.0);
}

@compute @workgroup_size(256)
fn updateDeformationAndVelocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles) {
        return;
    }
    let nPad = params.nPad;
    let dt = params.subDt;
    let invDt = params.invDt;

    let pos = kinematics[i].xyz;
    let jPrevI = kinematics[i].w;
    let xPrev = kinematics[2u * nPad + i].xyz;
    let dxi = solverVec[11u * nPad + i].xyz;
    let sd = solverVec[3u * nPad + i].xyz;

    var divV = dot(sd, dxi);
    var L0 = dxi.x * sd;
    var L1 = dxi.y * sd;
    var L2 = dxi.z * sd;

    let begin = csrMeta[params.offAdjOffsets + i];
    let end = csrMeta[params.offAdjOffsets + i + 1u];

    for (var idx: u32 = begin; idx < end; idx = idx + 1u) {
        let j = adjIds[idx];
        let dxj = solverVec[11u * nPad + j].xyz;
        let ed = edgeD[idx].xyz;
        divV += dot(ed, dxj);
        L0 += dxj.x * ed;
        L1 += dxj.y * ed;
        L2 += dxj.z * ed;
    }

    let jCurrI = jPrevI * (1.0 + dt * divV);
    let jClamped = max(0.2, jCurrI);

    // Strain rate Frobenius norm + vorticity magnitude for aeration/foam
    let d00 = L0.x; let d11 = L1.y; let d22 = L2.z;
    let d01 = 0.5 * (L0.y + L1.x);
    let d02 = 0.5 * (L0.z + L2.x);
    let d12 = 0.5 * (L1.z + L2.y);
    let strainNorm = sqrt(d00 * d00 + d11 * d11 + d22 * d22 + 2.0 * (d01 * d01 + d02 * d02 + d12 * d12));

    let wx = L2.y - L1.z;
    let wy = L0.z - L2.x;
    let wz = L1.x - L0.y;
    let vortMag = sqrt(wx * wx + wy * wy + wz * wz);
    let foamAttr = strainNorm + 0.6 * vortMag;

    // F_raw = (I + dt * L) * F
    let A0 = vec3<f32>(1.0 + dt * L0.x, dt * L0.y, dt * L0.z);
    let A1 = vec3<f32>(dt * L1.x, 1.0 + dt * L1.y, dt * L1.z);
    let A2 = vec3<f32>(dt * L2.x, dt * L2.y, 1.0 + dt * L2.z);

    let F0 = deform[i * 3u + 0u].xyz;
    let F1 = deform[i * 3u + 1u].xyz;
    let F2 = deform[i * 3u + 2u].xyz;

    // Columns of F: [F0.x, F1.x, F2.x], etc.
    let Fc0 = vec3<f32>(F0.x, F1.x, F2.x);
    let Fc1 = vec3<f32>(F0.y, F1.y, F2.y);
    let Fc2 = vec3<f32>(F0.z, F1.z, F2.z);

    let Fr0 = vec3<f32>(dot(A0, Fc0), dot(A0, Fc1), dot(A0, Fc2));
    let Fr1 = vec3<f32>(dot(A1, Fc0), dot(A1, Fc1), dot(A1, Fc2));
    let Fr2 = vec3<f32>(dot(A2, Fc0), dot(A2, Fc1), dot(A2, Fc2));

    // B = F_raw * F_raw^T (symmetric)
    let bDiag = vec3<f32>(dot(Fr0, Fr0), dot(Fr1, Fr1), dot(Fr2, Fr2));
    let bOff = vec3<f32>(dot(Fr0, Fr1), dot(Fr0, Fr2), dot(Fr1, Fr2));

    let eig = jacobiEigenSym3x3(bDiag, bOff);

    let relaxClamped = max(0.0, params.deformRelaxation);
    let alpha = 1.0 - exp(-relaxClamped * 60.0 * dt);
    let targetIso = pow(clamp(jClamped, 0.4, 1.8), 1.0 / 3.0);

    let sig = sqrt(max(eig.evals, vec3<f32>(1e-8)));
    var sigNew = clamp(sig, vec3<f32>(0.45), vec3<f32>(2.0));
    sigNew = sigNew + alpha * (vec3<f32>(targetIso) - sigNew);
    let scaleRatio = sigNew / sig;

    let U0 = eig.U.r0;
    let U1 = eig.U.r1;
    let U2 = eig.U.r2;

    let S0 = vec3<f32>(
        dot(U0 * scaleRatio, U0),
        dot(U0 * scaleRatio, U1),
        dot(U0 * scaleRatio, U2)
    );
    let S1 = vec3<f32>(
        S0.y,
        dot(U1 * scaleRatio, U1),
        dot(U1 * scaleRatio, U2)
    );
    let S2 = vec3<f32>(
        S0.z,
        S1.z,
        dot(U2 * scaleRatio, U2)
    );

    let Frc0 = vec3<f32>(Fr0.x, Fr1.x, Fr2.x);
    let Frc1 = vec3<f32>(Fr0.y, Fr1.y, Fr2.y);
    let Frc2 = vec3<f32>(Fr0.z, Fr1.z, Fr2.z);

    let Fn0 = vec3<f32>(dot(S0, Frc0), dot(S0, Frc1), dot(S0, Frc2));
    let Fn1 = vec3<f32>(dot(S1, Frc0), dot(S1, Frc1), dot(S1, Frc2));
    let Fn2 = vec3<f32>(dot(S2, Frc0), dot(S2, Frc1), dot(S2, Frc2));

    let invRes = invert3x3Analytic(Mat3(Fn0, Fn1, Fn2));
    if (invRes.ok) {
        deform[i * 3u + 0u] = vec4<f32>(Fn0, 0.0);
        deform[i * 3u + 1u] = vec4<f32>(Fn1, 0.0);
        deform[i * 3u + 2u] = vec4<f32>(Fn2, 0.0);

        deform[3u * nPad + i * 3u + 0u] = vec4<f32>(invRes.m.r0, 0.0);
        deform[3u * nPad + i * 3u + 1u] = vec4<f32>(invRes.m.r1, 0.0);
        deform[3u * nPad + i * 3u + 2u] = vec4<f32>(invRes.m.r2, 0.0);
    } else {
        deform[i * 3u + 0u] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        deform[i * 3u + 1u] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        deform[i * 3u + 2u] = vec4<f32>(0.0, 0.0, 1.0, 0.0);

        deform[3u * nPad + i * 3u + 0u] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        deform[3u * nPad + i * 3u + 1u] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        deform[3u * nPad + i * 3u + 2u] = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    }

    // Update pos.w = jClamped, vel.xyz = (pos - xPrev) * invDt, xHat.w = foamAttr
    kinematics[i].w = jClamped;
    let vel = (pos - xPrev) * invDt;
    kinematics[nPad + i] = vec4<f32>(vel, kinematics[nPad + i].w);
    kinematics[3u * nPad + i].w = foamAttr;
}

@compute @workgroup_size(256)
fn applyMouseForce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles) {
        return;
    }
    let nPad = params.nPad;
    let radius = params.hbar * 2.0;
    let r2Max = radius * radius;

    let origin = vec3<f32>(params.mouseOx, params.mouseOy, params.mouseOz);
    let dir = vec3<f32>(params.mouseDx, params.mouseDy, params.mouseDz);
    let forceVel = vec3<f32>(params.mouseVx, params.mouseVy, params.mouseVz);

    let p = kinematics[i].xyz - origin;
    let t = max(0.0, dot(p, dir));
    let c = p - t * dir;
    let dist2 = dot(c, c);

    if (dist2 < r2Max) {
        let falloff = 1.0 - (sqrt(dist2) / radius);
        var v = kinematics[nPad + i].xyz;
        v += forceVel * (falloff * 0.5);
        kinematics[nPad + i] = vec4<f32>(v, kinematics[nPad + i].w);
    }
}
