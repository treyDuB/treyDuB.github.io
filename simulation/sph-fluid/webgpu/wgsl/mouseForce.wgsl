// Post-Newton deformation gradient update (Jacobi SVD + clamping + relaxation), velocity update, and mouse force

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> simState: SimState;
@group(0) @binding(2) var<storage, read_write> kinematics: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> deform: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> solverVec: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> csrMeta: array<u32>;
@group(0) @binding(6) var<storage, read_write> adjIds: array<u32>;
@group(0) @binding(7) var<storage, read_write> edgeD: array<vec4<f32>>;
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
