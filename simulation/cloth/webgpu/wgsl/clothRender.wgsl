// Native WebGPU rendering & vertex-normal computation for Cloth Simulation.

struct RenderUniforms {
    viewProj: mat4x4<f32>,
    lightViewProj: mat4x4<f32>,
    cameraPos: vec4<f32>,      // xyz = eye, w = flatShading (0 or 1)
    floorParams: vec4<f32>,    // x = floorY, y = showBackdrop, z = showPinned, w = showTarget
    cubeCenter: vec4<f32>,     // xyz = center, w = cubeEnabled (0 or 1)
    cubeHalf: vec4<f32>,       // xyz = halfExtents, w = showWireframe
    counts: vec4<u32>,         // x = numVerts, y = numPinned, z = numTargets, w = 0
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> normals: array<vec4<f32>>;

@group(1) @binding(0) var shadowTex: texture_depth_2d;
@group(1) @binding(1) var shadowSampler: sampler_comparison;
@group(1) @binding(2) var<storage, read> pinnedIndices: array<u32>;
@group(1) @binding(3) var<storage, read> targetPositions: array<vec4<f32>>;

fn sampleShadow(worldPos: vec3<f32>) -> f32 {
    let lp = u.lightViewProj * vec4<f32>(worldPos, 1.0);
    let ndc = lp.xyz / max(lp.w, 1e-5);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depthRef = ndc.z - 0.0015;
    let inBounds = (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && depthRef >= 0.0 && depthRef <= 1.0);

    // 3x3 PCF filter
    let texel = 1.0 / 1024.0;
    var sum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let off = vec2<f32>(f32(dx), f32(dy)) * texel;
            sum += textureSampleCompare(shadowTex, shadowSampler, uv + off, depthRef);
        }
    }
    let lit = sum / 9.0;
    return select(1.0, lit, inBounds);
}

fn shadeLitSurface(worldPos: vec3<f32>, rawN: vec3<f32>, baseAlbedo: vec3<f32>, roughness: f32, shadowFactor: f32) -> vec3<f32> {
    let nLenSq = dot(rawN, rawN);
    let N = select(vec3<f32>(0.0, 1.0, 0.0), rawN * inverseSqrt(nLenSq), nLenSq > 1e-12);
    let V = normalize(u.cameraPos.xyz - worldPos);

    let keyDir = normalize(vec3<f32>(2.5, 4.0, 3.0));
    let rimDir = normalize(vec3<f32>(-2.5, 1.5, -2.0));

    let ambient = vec3<f32>(0.859, 0.918, 0.996) * 0.55;
    let nDotKey = max(dot(N, keyDir), 0.0);
    let nDotRim = max(dot(N, rimDir), 0.0);

    let H = normalize(keyDir + V);
    let specPower = mix(8.0, 96.0, 1.0 - roughness);
    let spec = pow(max(dot(N, H), 0.0), specPower) * (0.22 * (1.0 - roughness));

    let diffuse =
        ambient * baseAlbedo +
        (vec3<f32>(1.0, 1.0, 1.0) * 1.15 * nDotKey * shadowFactor) * baseAlbedo +
        (vec3<f32>(0.220, 0.741, 0.973) * 0.45 * nDotRim) * baseAlbedo +
        vec3<f32>(spec * shadowFactor);

    return diffuse;
}

// ---------------------------------------------------------------------------
// 1. Directional Shadow Map Pass
// ---------------------------------------------------------------------------
@vertex
fn shadowClothVS(@builtin(vertex_index) vIdx: u32) -> @builtin(position) vec4<f32> {
    let pos = positions[vIdx].xyz;
    return u.lightViewProj * vec4<f32>(pos, 1.0);
}

@vertex
fn shadowBoxVS(@location(0) localPos: vec3<f32>) -> @builtin(position) vec4<f32> {
    let wp = u.cubeCenter.xyz + localPos * (2.0 * u.cubeHalf.xyz);
    return u.lightViewProj * vec4<f32>(wp, 1.0);
}

// ---------------------------------------------------------------------------
// 2. Lit Two-Sided Cloth Pass
// ---------------------------------------------------------------------------
struct ClothVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
    @location(1) worldNormal: vec3<f32>,
};

@vertex
fn clothVS(@builtin(vertex_index) vIdx: u32) -> ClothVSOut {
    var out: ClothVSOut;
    let wp = positions[vIdx].xyz;
    out.clipPos = u.viewProj * vec4<f32>(wp, 1.0);
    out.worldPos = wp;
    out.worldNormal = normals[vIdx].xyz;
    return out;
}

@fragment
fn clothFS(in: ClothVSOut, @builtin(front_facing) isFront: bool) -> @location(0) vec4<f32> {
    var smoothN = normalize(in.worldNormal);
    var N = smoothN;
    if (u.cameraPos.w > 0.5) {
        let dpdxP = dpdx(in.worldPos);
        let dpdyP = dpdy(in.worldPos);
        var flatN = cross(dpdxP, dpdyP);
        let fLenSq = dot(flatN, flatN);
        if (fLenSq > 1e-16) {
            flatN *= inverseSqrt(fLenSq);
            if (dot(flatN, smoothN) < 0.0) {
                flatN = -flatN;
            }
            N = flatN;
        }
    }
    if (!isFront) {
        N = -N;
    }

    var albedo = vec3<f32>(0.231, 0.510, 0.965); // 0x3b82f6
    if (!isFront) {
        albedo *= vec3<f32>(0.68, 0.78, 0.92);
    }
    let shadow = mix(0.35, 1.0, sampleShadow(in.worldPos));
    let lit = shadeLitSurface(in.worldPos, N, albedo, 0.52, shadow);
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// ---------------------------------------------------------------------------
// 3. Active-Level Wireframe Overlay
// ---------------------------------------------------------------------------
@vertex
fn wireVS(@builtin(vertex_index) vIdx: u32) -> @builtin(position) vec4<f32> {
    let wp = positions[vIdx].xyz;
    var cp = u.viewProj * vec4<f32>(wp, 1.0);
    cp.z -= 0.0005 * cp.w;
    return cp;
}

@fragment
fn wireFS() -> @location(0) vec4<f32> {
    let col = vec3<f32>(0.576, 0.773, 0.992); // 0x93c5fd
    let alpha = 0.45;
    return vec4<f32>(col * alpha, alpha);
}

// ---------------------------------------------------------------------------
// 4. Procedural Grid Floor + Cast Shadow
// ---------------------------------------------------------------------------
struct FloorVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
};

@vertex
fn floorVS(@location(0) localXZ: vec3<f32>) -> FloorVSOut {
    var out: FloorVSOut;
    let wp = vec3<f32>(localXZ.x * 8.0, u.floorParams.x, localXZ.z * 8.0);
    out.worldPos = wp;
    out.clipPos = u.viewProj * vec4<f32>(wp, 1.0);
    return out;
}

fn gridLineFactor(coord: vec2<f32>, spacing: f32, width: f32) -> f32 {
    let p = coord / spacing;
    let fw = fwidth(p) * width + vec2<f32>(1e-4);
    let grid = abs(fract(p - vec2<f32>(0.5)) - vec2<f32>(0.5)) / fw;
    let line = min(grid.x, grid.y);
    return 1.0 - clamp(line, 0.0, 1.0);
}

@fragment
fn floorFS(in: FloorVSOut) -> @location(0) vec4<f32> {
    let dist = length(in.worldPos.xz);
    let fade = 1.0 - smoothstep(1.5, 3.8, dist);
    if (fade <= 0.001) {
        discard;
    }
    let minor = gridLineFactor(in.worldPos.xz, 0.125, 1.0);
    let major = gridLineFactor(in.worldPos.xz, 0.5, 1.35);
    let base = vec3<f32>(0.055, 0.068, 0.095);
    var col = base
        + vec3<f32>(0.06, 0.10, 0.16) * minor * 0.65
        + vec3<f32>(0.11, 0.20, 0.30) * major * 0.9;

    // Darken by cast shadow on floor
    let lit = sampleShadow(in.worldPos + vec3<f32>(0.0, 0.002, 0.0));
    col *= mix(0.65, 1.0, lit);
    let alpha = fade * 0.92;
    return vec4<f32>(col * alpha, alpha);
}

// ---------------------------------------------------------------------------
// 5. Rigid Cube Collider (Shaded Box + Crisp Edges)
// ---------------------------------------------------------------------------
struct BoxVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
    @location(1) worldNormal: vec3<f32>,
};

@vertex
fn boxVS(@location(0) localPos: vec3<f32>, @location(1) localNormal: vec3<f32>) -> BoxVSOut {
    var out: BoxVSOut;
    let wp = u.cubeCenter.xyz + localPos * (2.0 * u.cubeHalf.xyz);
    out.worldPos = wp;
    out.worldNormal = localNormal;
    out.clipPos = u.viewProj * vec4<f32>(wp, 1.0);
    return out;
}

@fragment
fn boxFS(in: BoxVSOut) -> @location(0) vec4<f32> {
    let albedo = vec3<f32>(0.278, 0.333, 0.412); // 0x475569
    let shadow = mix(0.45, 1.0, sampleShadow(in.worldPos));
    let lit = shadeLitSurface(in.worldPos, in.worldNormal, albedo, 0.62, shadow);
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@vertex
fn boxEdgeVS(@location(0) localPos: vec3<f32>) -> @builtin(position) vec4<f32> {
    let wp = u.cubeCenter.xyz + localPos * (2.0 * u.cubeHalf.xyz);
    var cp = u.viewProj * vec4<f32>(wp, 1.0);
    cp.z -= 0.0004 * cp.w;
    return cp;
}

@fragment
fn boxEdgeFS() -> @location(0) vec4<f32> {
    let col = vec3<f32>(0.580, 0.639, 0.722); // 0x94a3b8
    let alpha = 0.65;
    return vec4<f32>(col * alpha, alpha);
}

// ---------------------------------------------------------------------------
// 6. Instanced Pin & Target Spheres
// ---------------------------------------------------------------------------
@vertex
fn pinSphereVS(@location(0) unitPos: vec3<f32>, @builtin(instance_index) inst: u32) -> @builtin(position) vec4<f32> {
    let vIdx = pinnedIndices[inst];
    let center = positions[vIdx].xyz;
    let wp = center + unitPos * 0.015;
    return u.viewProj * vec4<f32>(wp, 1.0);
}

@fragment
fn pinSphereFS() -> @location(0) vec4<f32> {
    return vec4<f32>(0.063, 0.725, 0.506, 1.0); // 0x10b981
}

@vertex
fn targetSphereVS(@location(0) unitPos: vec3<f32>, @builtin(instance_index) inst: u32) -> @builtin(position) vec4<f32> {
    let center = targetPositions[inst].xyz;
    let wp = center + unitPos * 0.014;
    return u.viewProj * vec4<f32>(wp, 1.0);
}

@fragment
fn targetSphereFS() -> @location(0) vec4<f32> {
    return vec4<f32>(0.937, 0.267, 0.267, 1.0); // 0xef4444
}
