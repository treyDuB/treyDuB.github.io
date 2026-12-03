// WebGPU render shaders: backdrop floor, tank/piston wireframe, instanced particles, volumetric DDA raymarch, and composite

struct SceneUniforms {
    viewProj: mat4x4<f32>,
    viewMatrix: mat4x4<f32>,
    cameraPos: vec3<f32>,
    clipMaxX: f32,

    boxMin: vec3<f32>,
    isoLevel: f32,

    boxMax: vec3<f32>,
    absorptionScale: f32,

    texSize: vec3<f32>,
    foamStrength: f32,

    occSize: vec3<f32>,
    refractStrength: f32,

    resolution: vec2<f32>,
    frameJitter: f32,
    fastNormals: u32,

    useOccupancy: u32,
    rightWallX: f32,
    nPad: u32,
    pad0: u32,
};

struct ColorPush {
    color: vec4<f32>,
    modelScale: vec3<f32>,
    pad0: f32,
    modelOffset: vec3<f32>,
    pad1: f32,
};

@group(0) @binding(0) var<uniform> uScene: SceneUniforms;
@group(0) @binding(1) var<uniform> uObj: ColorPush;

@group(1) @binding(0) var<storage, read> kinematics: array<vec4<f32>>;
@group(1) @binding(1) var volTex: texture_3d<f32>;
@group(1) @binding(2) var occTex: texture_3d<f32>;
@group(1) @binding(3) var bgTex: texture_2d<f32>;
@group(1) @binding(4) var volSampler: sampler;
@group(1) @binding(5) var bgSampler: sampler;

fn toWebGPUClip(p: vec4<f32>) -> vec4<f32> {
    // Convert Three.js OpenGL clip z [-w, w] -> WebGPU [0, w]
    return vec4<f32>(p.x, p.y, p.z * 0.5 + p.w * 0.5, p.w);
}

// ---------- Backdrop Floor ----------
struct BackdropOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
};

@vertex
fn backdropVS(@location(0) position: vec3<f32>) -> BackdropOut {
    let wp = position * uObj.modelScale + uObj.modelOffset;
    var out: BackdropOut;
    out.worldPos = wp;
    out.pos = toWebGPUClip(uScene.viewProj * vec4<f32>(wp, 1.0));
    return out;
}

fn gridLine(coord: vec2<f32>, spacing: f32, width: f32) -> f32 {
    let p = coord / spacing;
    let fw = fwidth(p) * width + 1e-4;
    let g = abs(fract(p - 0.5) - 0.5) / fw;
    let line = min(g.x, g.y);
    return 1.0 - clamp(line, 0.0, 1.0);
}

@fragment
fn backdropFS(in: BackdropOut) -> @location(0) vec4<f32> {
    let dist = length(in.worldPos.xz);
    let fade = 1.0 - smoothstep(1.2, 2.9, dist);
    if (fade <= 0.001) {
        discard;
    }

    let minor = gridLine(in.worldPos.xz, 0.125, 1.0);
    let major = gridLine(in.worldPos.xz, 0.5, 1.35);

    let inTank = (abs(in.worldPos.x) <= 0.5) && (abs(in.worldPos.z) <= 0.25);
    let base = select(vec3<f32>(0.055, 0.068, 0.095), vec3<f32>(0.08, 0.11, 0.17), inTank);
    let col = base
        + vec3<f32>(0.06, 0.10, 0.16) * minor * 0.65
        + vec3<f32>(0.11, 0.20, 0.30) * major * 0.9;

    let a = fade * 0.92;
    return vec4<f32>(col * a, a);
}

// ---------- Wireframe & Piston ----------
@vertex
fn lineVS(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    let wp = position * uObj.modelScale + uObj.modelOffset;
    return toWebGPUClip(uScene.viewProj * vec4<f32>(wp, 1.0));
}

@fragment
fn lineFS() -> @location(0) vec4<f32> {
    return vec4<f32>(uObj.color.rgb * uObj.color.a, uObj.color.a);
}

// ---------- Instanced Particle Spheres ----------
struct ParticleOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) worldNormal: vec3<f32>,
    @location(1) worldPos: vec3<f32>,
};

@vertex
fn particleVS(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @builtin(instance_index) instIdx: u32
) -> ParticleOut {
    let center = kinematics[instIdx].xyz;
    let wp = position + center;
    var out: ParticleOut;
    out.worldPos = wp;
    out.worldNormal = normal;
    out.pos = toWebGPUClip(uScene.viewProj * vec4<f32>(wp, 1.0));
    return out;
}

@fragment
fn particleFS(in: ParticleOut) -> @location(0) vec4<f32> {
    let N = normalize(in.worldNormal);
    let V = normalize(uScene.cameraPos - in.worldPos);
    let keyDir = normalize(vec3<f32>(3.0, 5.0, 4.0));
    let fillDir = normalize(vec3<f32>(-3.0, -2.0, -3.0));

    let baseCol = vec3<f32>(0.18, 0.66, 1.0);
    let diffKey = max(dot(N, keyDir), 0.0) * 1.1;
    let diffFill = max(dot(N, fillDir), 0.0) * 0.4;
    let H = normalize(keyDir + V);
    let spec = pow(max(dot(N, H), 0.0), 48.0) * 0.55;

    let col = baseCol * (0.28 + diffKey) + vec3<f32>(0.27, 0.53, 1.0) * diffFill + vec3<f32>(1.0) * spec;
    return vec4<f32>(col, 1.0);
}

// ---------- Volumetric Raymarch ----------
struct RaymarchOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
};

@vertex
fn raymarchVS(@location(0) position: vec3<f32>) -> RaymarchOut {
    let wp = position * uObj.modelScale + uObj.modelOffset;
    var out: RaymarchOut;
    out.worldPos = wp;
    out.pos = toWebGPUClip(uScene.viewProj * vec4<f32>(wp, 1.0));
    return out;
}

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn worldToUVW(p: vec3<f32>) -> vec3<f32> {
    return (p - uScene.boxMin) / (uScene.boxMax - uScene.boxMin);
}

fn sampleDensityTricubic(uvw: vec3<f32>) -> f32 {
    let coord = uvw * uScene.texSize - 0.5;
    let f = fract(coord);
    let i = coord - f;

    let f2 = f * f;
    let f3 = f2 * f;

    let w0 = (1.0 / 6.0) * (1.0 - 3.0 * f + 3.0 * f2 - f3);
    let w1 = (1.0 / 6.0) * (4.0 - 6.0 * f2 + 3.0 * f3);
    let w2 = (1.0 / 6.0) * (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3);
    let w3 = (1.0 / 6.0) * f3;

    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let invTex = 1.0 / uScene.texSize;

    let t0 = (i - 0.5 + (w1 / max(g0, vec3<f32>(1e-5)))) * invTex;
    let t1 = (i + 1.5 + (w3 / max(g1, vec3<f32>(1e-5)))) * invTex;

    let c000 = textureSampleLevel(volTex, volSampler, vec3<f32>(t0.x, t0.y, t0.z), 0.0).r;
    let c100 = textureSampleLevel(volTex, volSampler, vec3<f32>(t1.x, t0.y, t0.z), 0.0).r;
    let c010 = textureSampleLevel(volTex, volSampler, vec3<f32>(t0.x, t1.y, t0.z), 0.0).r;
    let c110 = textureSampleLevel(volTex, volSampler, vec3<f32>(t1.x, t1.y, t0.z), 0.0).r;
    let c001 = textureSampleLevel(volTex, volSampler, vec3<f32>(t0.x, t0.y, t1.z), 0.0).r;
    let c101 = textureSampleLevel(volTex, volSampler, vec3<f32>(t1.x, t0.y, t1.z), 0.0).r;
    let c011 = textureSampleLevel(volTex, volSampler, vec3<f32>(t0.x, t1.y, t1.z), 0.0).r;
    let c111 = textureSampleLevel(volTex, volSampler, vec3<f32>(t1.x, t1.y, t1.z), 0.0).r;

    let x00 = mix(c100, c000, g0.x);
    let x10 = mix(c110, c010, g0.x);
    let x01 = mix(c101, c001, g0.x);
    let x11 = mix(c111, c011, g0.x);

    let y0 = mix(x10, x00, g0.y);
    let y1 = mix(x11, x01, g0.y);

    return mix(y1, y0, g0.z);
}

fn computeSurfaceNormal(worldPos: vec3<f32>) -> vec3<f32> {
    if (uScene.fastNormals != 0u) {
        let h = 0.75 * (uScene.boxMax - uScene.boxMin) / uScene.texSize;
        let invSpan = 1.0 / (uScene.boxMax - uScene.boxMin);
        let uvw = (worldPos - uScene.boxMin) * invSpan;
        let duvw = h * invSpan;

        let rx1 = textureSampleLevel(volTex, volSampler, clamp(uvw + vec3<f32>(duvw.x, 0.0, 0.0), vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;
        let rx0 = textureSampleLevel(volTex, volSampler, clamp(uvw - vec3<f32>(duvw.x, 0.0, 0.0), vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;
        let ry1 = textureSampleLevel(volTex, volSampler, clamp(uvw + vec3<f32>(0.0, duvw.y, 0.0), vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;
        let ry0 = textureSampleLevel(volTex, volSampler, clamp(uvw - vec3<f32>(0.0, duvw.y, 0.0), vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;
        let rz1 = textureSampleLevel(volTex, volSampler, clamp(uvw + vec3<f32>(0.0, 0.0, duvw.z), vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;
        let rz0 = textureSampleLevel(volTex, volSampler, clamp(uvw - vec3<f32>(0.0, 0.0, duvw.z), vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;

        let grad = vec3<f32>((rx1 - rx0) / h.x, (ry1 - ry0) / h.y, (rz1 - rz0) / h.z);
        let len = length(grad);
        return select(vec3<f32>(0.0, 1.0, 0.0), -grad / len, len > 1e-5);
    }

    let stepWorld = 0.75 * (uScene.boxMax - uScene.boxMin) / uScene.texSize;
    let k0 = vec3<f32>( 1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0,  1.0);
    let k2 = vec3<f32>(-1.0,  1.0, -1.0);
    let k3 = vec3<f32>( 1.0,  1.0,  1.0);

    let d0 = sampleDensityTricubic(clamp(worldToUVW(worldPos + k0 * stepWorld), vec3<f32>(0.0), vec3<f32>(1.0)));
    let d1 = sampleDensityTricubic(clamp(worldToUVW(worldPos + k1 * stepWorld), vec3<f32>(0.0), vec3<f32>(1.0)));
    let d2 = sampleDensityTricubic(clamp(worldToUVW(worldPos + k2 * stepWorld), vec3<f32>(0.0), vec3<f32>(1.0)));
    let d3 = sampleDensityTricubic(clamp(worldToUVW(worldPos + k3 * stepWorld), vec3<f32>(0.0), vec3<f32>(1.0)));

    let grad = k0 * d0 + k1 * d1 + k2 * d2 + k3 * d3;
    let len = length(grad);
    return select(vec3<f32>(0.0, 1.0, 0.0), -grad / len, len > 1e-5);
}

fn sampleEnvironment(dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    let nadir = vec3<f32>(0.04, 0.06, 0.10);
    let horizon = vec3<f32>(0.14, 0.21, 0.32);
    let zenith = vec3<f32>(0.32, 0.52, 0.78);
    var env = mix(nadir, horizon, smoothstep(0.0, 0.52, up));
    env = mix(env, zenith, smoothstep(0.48, 1.0, up));

    let keyDir = normalize(vec3<f32>(3.0, 5.0, 4.0));
    let fillDir = normalize(vec3<f32>(-3.0, -2.0, -3.0));
    env += vec3<f32>(1.0, 0.98, 0.94) * pow(max(dot(dir, keyDir), 0.0), 18.0) * 0.55;
    env += vec3<f32>(0.25, 0.55, 1.0) * pow(max(dot(dir, fillDir), 0.0), 8.0) * 0.22;
    return env;
}

fn computeSpecular(n: vec3<f32>, V: vec3<f32>) -> vec3<f32> {
    let keyDir = normalize(vec3<f32>(3.0, 5.0, 4.0));
    let fillDir = normalize(vec3<f32>(-3.0, -2.0, -3.0));
    let hKey = normalize(keyDir + V);
    let hFill = normalize(fillDir + V);
    let sKey = pow(max(dot(n, hKey), 0.0), 160.0) * 1.4;
    let sFill = pow(max(dot(n, hFill), 0.0), 48.0) * 0.3;
    return vec3<f32>(1.0) * sKey + vec3<f32>(0.35, 0.65, 1.0) * sFill;
}

fn bisectHit(rayOrigin: vec3<f32>, rayDir: vec3<f32>, aIn: f32, bIn: f32) -> f32 {
    var a = aIn;
    var b = bIn;
    for (var k: i32 = 0; k < 4; k = k + 1) {
        let mid = 0.5 * (a + b);
        let midRho = textureSampleLevel(volTex, volSampler, worldToUVW(rayOrigin + rayDir * mid), 0.0).r;
        if (midRho >= uScene.isoLevel) {
            b = mid;
        } else {
            a = mid;
        }
    }
    return 0.5 * (a + b);
}

@fragment
fn raymarchFS(in: RaymarchOut) -> @location(0) vec4<f32> {
    let rayOrigin = uScene.cameraPos;
    let rayDir = normalize(in.worldPos - rayOrigin);

    let safeDir = vec3<f32>(
        select(rayDir.x, select(-1e-6, 1e-6, rayDir.x >= 0.0), abs(rayDir.x) < 1e-6),
        select(rayDir.y, select(-1e-6, 1e-6, rayDir.y >= 0.0), abs(rayDir.y) < 1e-6),
        select(rayDir.z, select(-1e-6, 1e-6, rayDir.z >= 0.0), abs(rayDir.z) < 1e-6)
    );
    let invDir = 1.0 / safeDir;

    let clipMax = vec3<f32>(uScene.clipMaxX, uScene.boxMax.y, uScene.boxMax.z);
    let t0 = (uScene.boxMin - rayOrigin) * invDir;
    let t1 = (clipMax - rayOrigin) * invDir;
    let tMinV = min(t0, t1);
    let tMaxV = max(t0, t1);

    let tEnter = max(max(tMinV.x, tMinV.y), tMinV.z);
    let tNear = max(tEnter, 0.0);
    let tFar = min(min(tMaxV.x, tMaxV.y), tMaxV.z);

    if (tNear >= tFar) {
        discard;
    }

    var boxEntryNormal = vec3<f32>(0.0, 0.0, -sign(rayDir.z));
    if (tMinV.x >= tMinV.y && tMinV.x >= tMinV.z) {
        boxEntryNormal = vec3<f32>(-sign(rayDir.x), 0.0, 0.0);
    } else if (tMinV.y >= tMinV.x && tMinV.y >= tMinV.z) {
        boxEntryNormal = vec3<f32>(0.0, -sign(rayDir.y), 0.0);
    }

    var hasSurfaceHit = false;
    var tHit = tFar;
    var hitAtWall = false;

    let voxelSize = (uScene.boxMax - uScene.boxMin) / uScene.texSize;
    let minVoxel = min(voxelSize.x, min(voxelSize.y, voxelSize.z));
    let fineDt = minVoxel * 0.75;
    let jitter = hash12(in.pos.xy + uScene.frameJitter * 17.3) * fineDt;

    let entryRho = textureSampleLevel(volTex, volSampler, clamp(worldToUVW(rayOrigin + rayDir * (tNear + 1e-4)), vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;
    if (entryRho >= uScene.isoLevel) {
        hasSurfaceHit = true;
        tHit = tNear;
        hitAtWall = (tEnter > 0.0);
    } else if (uScene.useOccupancy != 0u) {
        let boxSpan = uScene.boxMax - uScene.boxMin;
        let occCellSize = boxSpan / uScene.occSize;
        let occDims = vec3<i32>(uScene.occSize);
        let stepSign = vec3<i32>(
            select(-1, 1, safeDir.x >= 0.0),
            select(-1, 1, safeDir.y >= 0.0),
            select(-1, 1, safeDir.z >= 0.0)
        );
        let tDelta = abs(occCellSize * invDir);

        let startWorld = rayOrigin + rayDir * (tNear + 1e-5);
        let startUVW = clamp((startWorld - uScene.boxMin) / boxSpan, vec3<f32>(0.0), vec3<f32>(0.9999));
        var cell = clamp(vec3<i32>(floor(startUVW * uScene.occSize)), vec3<i32>(0), occDims - 1);

        let nextBound = uScene.boxMin + (vec3<f32>(cell) + vec3<f32>(
            select(0.0, 1.0, stepSign.x > 0),
            select(0.0, 1.0, stepSign.y > 0),
            select(0.0, 1.0, stepSign.z > 0)
        )) * occCellSize;
        var tMax = (nextBound - rayOrigin) * invDir;

        var tCurr = tNear;
        let occThresh = uScene.isoLevel * 0.8;

        for (var ddaStep: i32 = 0; ddaStep < 72; ddaStep = ddaStep + 1) {
            let tCellExit = min(min(tMax.x, tMax.y), min(tMax.z, tFar));
            let cellMaxRho = textureLoad(occTex, cell, 0).r;

            if (cellMaxRho >= occThresh && tCellExit > tCurr) {
                var tPrev = tCurr;
                var t = tCurr + jitter * 0.5;
                for (var sub: i32 = 0; sub < 20; sub = sub + 1) {
                    if (t > tCellExit) { break; }
                    let rho = textureSampleLevel(volTex, volSampler, worldToUVW(rayOrigin + rayDir * t), 0.0).r;
                    if (rho >= uScene.isoLevel) {
                        tHit = bisectHit(rayOrigin, rayDir, tPrev, t);
                        hasSurfaceHit = true;
                        break;
                    }
                    tPrev = t;
                    t += fineDt;
                }
                if (hasSurfaceHit) { break; }
            }

            if (tCellExit >= tFar) { break; }

            if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
                tCurr = tMax.x;
                tMax.x += tDelta.x;
                cell.x += stepSign.x;
                if (cell.x < 0 || cell.x >= occDims.x) { break; }
            } else if (tMax.y <= tMax.z) {
                tCurr = tMax.y;
                tMax.y += tDelta.y;
                cell.y += stepSign.y;
                if (cell.y < 0 || cell.y >= occDims.y) { break; }
            } else {
                tCurr = tMax.z;
                tMax.z += tDelta.z;
                cell.z += stepSign.z;
                if (cell.z < 0 || cell.z >= occDims.z) { break; }
            }
        }
    } else {
        let NUM_STEPS: i32 = 72;
        let dt = (tFar - tNear) / f32(NUM_STEPS);
        let j = hash12(in.pos.xy + uScene.frameJitter * 17.3) * dt;
        var tPrev = tNear;
        for (var stepIdx: i32 = 0; stepIdx < NUM_STEPS; stepIdx = stepIdx + 1) {
            let t = min(tNear + (f32(stepIdx) + 0.5) * dt + j, tFar);
            let rho = textureSampleLevel(volTex, volSampler, worldToUVW(rayOrigin + rayDir * t), 0.0).r;
            if (rho >= uScene.isoLevel) {
                tHit = bisectHit(rayOrigin, rayDir, tPrev, t);
                hasSurfaceHit = true;
                break;
            }
            tPrev = t;
        }
    }

    if (!hasSurfaceHit) {
        discard;
    }

    let sigmaBase = vec3<f32>(3.1, 0.95, 0.32) * uScene.absorptionScale;
    var transmittance = vec3<f32>(1.0);
    var scatterAccum = vec3<f32>(0.0);

    if (tHit < tFar) {
        let intSpan = tFar - tHit;
        let VOL_STEPS: i32 = 32;
        let vDt = intSpan / f32(VOL_STEPS);

        for (var stepIdx: i32 = 0; stepIdx < VOL_STEPS; stepIdx = stepIdx + 1) {
            let t = tHit + (f32(stepIdx) + 0.5) * vDt;
            let sampleVal = textureSampleLevel(volTex, volSampler, worldToUVW(rayOrigin + rayDir * t), 0.0);
            let rho = sampleVal.r;

            if (rho > 0.03) {
                let foamAttr = sampleVal.g / max(rho, 1e-4);
                let foam = clamp(foamAttr * 0.075 * uScene.foamStrength, 0.0, 1.5);
                let surfaceFactor = smoothstep(0.04, 0.55, rho) * (1.0 - 0.45 * smoothstep(0.65, 1.25, rho));
                let localEmission = vec3<f32>(0.86, 0.94, 1.0) * foam * surfaceFactor * 1.45;

                let stepAtten = exp(-sigmaBase * rho * vDt);
                scatterAccum += transmittance * localEmission * vDt;
                transmittance *= stepAtten;

                if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 0.02) {
                    break;
                }
            }
        }
    }

    let screenUV = in.pos.xy / uScene.resolution;
    let V = -rayDir;

    let hitWorldPos = rayOrigin + rayDir * tHit;
    var normal = select(computeSurfaceNormal(hitWorldPos), boxEntryNormal, hitAtWall);
    if (dot(normal, V) < 0.0) {
        normal = -normal;
    }

    let viewNormal = (uScene.viewMatrix * vec4<f32>(normal, 0.0)).xyz;
    // WebGPU UV y=0 is top, so flip viewNormal.y relative to WebGL2 bottom-left UV
    let refractUV = clamp(screenUV + vec2<f32>(-viewNormal.x, viewNormal.y) * uScene.refractStrength, vec2<f32>(0.002), vec2<f32>(0.998));
    let refractedBg = textureSampleLevel(bgTex, bgSampler, refractUV, 0.0).rgb;

    let ndotv = clamp(dot(normal, V), 0.0, 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - ndotv, 5.0);

    let reflDir = reflect(-V, normal);
    let envRefl = sampleEnvironment(reflDir);
    let spec = computeSpecular(normal, V);

    let waterBody = refractedBg * transmittance + scatterAccum;
    let finalColor = mix(waterBody, envRefl, fresnel) + spec;

    return vec4<f32>(finalColor, 1.0);
}
