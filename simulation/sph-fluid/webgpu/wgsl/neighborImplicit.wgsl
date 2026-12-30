// Neighbor search, Adaptive K-NN radius, CSR graph build, precomputed gradient edges, and static Hessian diagonal

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> simState: SimState;
@group(0) @binding(2) var<storage, read_write> kinematics: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> solverVec: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> csrMeta: array<u32>;
@group(0) @binding(5) var<storage, read_write> adjIds: array<u32>;
@group(0) @binding(6) var<storage, read_write> edgeD: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> edgeVisc: array<vec4<f32>>;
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

