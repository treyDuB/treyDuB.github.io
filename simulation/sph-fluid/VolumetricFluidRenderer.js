import * as THREE from 'three';

export const VOLUMETRIC_QUALITY_PRESETS = {
  'Low (48×48×24)': [48, 48, 24],
  'Medium (64×64×32)': [64, 64, 32],
  'High (96×96×48)': [96, 96, 48],
};

export const RAYMARCH_SCALE_PRESETS = {
  '0.5x CSS': 0.5,
  '0.75x CSS': 0.75,
  '1.0x CSS': 1.0,
  'Full DPR': -1,
};

const SPLAT_VERTEX_SHADER = /* glsl */ `
attribute vec4 aSplat0; // px, py, pz, hi
attribute vec4 aSplat1; // m00, m01, m02, weightScale
attribute vec4 aSplat2; // m10, m11, m12, valG
attribute vec4 aSplat3; // m20, m21, m22, unused
attribute vec4 aSplat4; // ex, ey, ez, unused

uniform vec3 uBoxMin;
uniform vec3 uBoxMax;
uniform vec3 uTexSize;
uniform int uSliceIdx;

out vec3 vCenter;
out vec3 vRow0;
out vec3 vRow1;
out vec3 vRow2;
out float vWeightScale;
out float vValG;
out vec3 vWorldPos;

void main() {
  vec3 center = aSplat0.xyz;
  vec3 ext = aSplat4.xyz;
  vec3 boxSpan = uBoxMax - uBoxMin;
  float dzGrid = boxSpan.z / uTexSize.z;
  float zSlice = uBoxMin.z + (float(uSliceIdx) + 0.5) * dzGrid;

  if (abs(zSlice - center.z) > ext.z) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec2 gridXY = uTexSize.xy;
  vec2 invCell = gridXY / boxSpan.xy;
  vec2 iMin = clamp(floor((center.xy - ext.xy - uBoxMin.xy) * invCell), vec2(0.0), gridXY - 1.0);
  vec2 iMax = clamp(ceil((center.xy + ext.xy - uBoxMin.xy) * invCell), vec2(0.0), gridXY - 1.0);

  vec2 uv0 = iMin / gridXY;
  vec2 uv1 = (iMax + 1.0) / gridXY;
  vec2 uv = mix(uv0, uv1, position.xy * 0.5 + 0.5);

  gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);

  vCenter = center;
  vRow0 = aSplat1.xyz;
  vRow1 = aSplat2.xyz;
  vRow2 = aSplat3.xyz;
  vWeightScale = aSplat1.w;
  vValG = aSplat2.w;
  vWorldPos = vec3(uBoxMin.xy + uv * boxSpan.xy, zSlice);
}
`;

const SPLAT_FRAGMENT_SHADER = /* glsl */ `
precision highp float;

in vec3 vCenter;
in vec3 vRow0;
in vec3 vRow1;
in vec3 vRow2;
in float vWeightScale;
in float vValG;
in vec3 vWorldPos;

out vec4 fragColor;

void main() {
  vec3 d = vWorldPos - vCenter;
  vec3 q = vec3(dot(vRow0, d), dot(vRow1, d), dot(vRow2, d));
  float q2 = dot(q, q);
  if (q2 >= 1.0) {
    discard;
  }
  float diff = 1.0 - q2;
  float w = vWeightScale * diff * diff * diff;
  fragColor = vec4(w, w * vValG, 0.0, 0.0);
}
`;

const OCC_VERTEX_SHADER = /* glsl */ `
void main() {
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const OCC_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
precision highp sampler3D;

uniform sampler3D uVolume;
uniform ivec3 uVolDims;
uniform int uOccSliceZ;

out vec4 fragColor;

void main() {
  ivec2 oxy = ivec2(gl_FragCoord.xy);
  ivec3 base = ivec3(oxy * 4, uOccSliceZ * 4);
  ivec3 maxCoord = uVolDims - 1;

  float maxRho = 0.0;
  for (int dz = 0; dz < 4; ++dz) {
    int z = min(base.z + dz, maxCoord.z);
    for (int dy = 0; dy < 4; ++dy) {
      int y = min(base.y + dy, maxCoord.y);
      for (int dx = 0; dx < 4; ++dx) {
        int x = min(base.x + dx, maxCoord.x);
        maxRho = max(maxRho, texelFetch(uVolume, ivec3(x, y, z), 0).r);
      }
    }
  }
  fragColor = vec4(maxRho, 0.0, 0.0, 1.0);
}
`;

const RAYMARCH_VERTEX_SHADER = /* glsl */ `
out vec3 vWorldPos;

void main() {
  vec4 worldPos = modelMatrix * vec4(position, 1.0);
  vWorldPos = worldPos.xyz;
  gl_Position = projectionMatrix * viewMatrix * worldPos;
}
`;

const RAYMARCH_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
precision highp sampler3D;

in vec3 vWorldPos;
out vec4 fragColor;

uniform sampler3D uVolume;
uniform sampler3D uOccupancy;
uniform sampler2D uBgTex;
uniform vec2 uResolution;
uniform vec3 uTexSize;
uniform vec3 uOccSize;
uniform vec3 uBoxMin;
uniform vec3 uBoxMax;
uniform float uClipMaxX;
uniform mat4 uViewMatrix;

uniform float uIsoLevel;
uniform float uAbsorptionScale;
uniform float uFoamStrength;
uniform float uRefractStrength;
uniform float uFrameJitter;
uniform bool uFastNormals;
uniform bool uUseOccupancy;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

vec3 worldToUVW(vec3 p) {
  return (p - uBoxMin) / (uBoxMax - uBoxMin);
}

// Fast 8-tap GPU tricubic B-spline filter (optional high-precision normal mode)
float sampleDensityTricubic(vec3 uvw) {
  vec3 coord = uvw * uTexSize - 0.5;
  vec3 f = fract(coord);
  vec3 i = coord - f;

  vec3 f2 = f * f;
  vec3 f3 = f2 * f;

  vec3 w0 = (1.0 / 6.0) * (1.0 - 3.0 * f + 3.0 * f2 - f3);
  vec3 w1 = (1.0 / 6.0) * (4.0 - 6.0 * f2 + 3.0 * f3);
  vec3 w2 = (1.0 / 6.0) * (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3);
  vec3 w3 = (1.0 / 6.0) * f3;

  vec3 g0 = w0 + w1;
  vec3 g1 = w2 + w3;
  vec3 invTex = 1.0 / uTexSize;

  vec3 t0 = (i - 0.5 + (w1 / max(g0, vec3(1e-5)))) * invTex;
  vec3 t1 = (i + 1.5 + (w3 / max(g1, vec3(1e-5)))) * invTex;

  float c000 = texture(uVolume, vec3(t0.x, t0.y, t0.z)).r;
  float c100 = texture(uVolume, vec3(t1.x, t0.y, t0.z)).r;
  float c010 = texture(uVolume, vec3(t0.x, t1.y, t0.z)).r;
  float c110 = texture(uVolume, vec3(t1.x, t1.y, t0.z)).r;
  float c001 = texture(uVolume, vec3(t0.x, t0.y, t1.z)).r;
  float c101 = texture(uVolume, vec3(t1.x, t0.y, t1.z)).r;
  float c011 = texture(uVolume, vec3(t0.x, t1.y, t1.z)).r;
  float c111 = texture(uVolume, vec3(t1.x, t1.y, t1.z)).r;

  float x00 = mix(c100, c000, g0.x);
  float x10 = mix(c110, c010, g0.x);
  float x01 = mix(c101, c001, g0.x);
  float x11 = mix(c111, c011, g0.x);

  float y0 = mix(x10, x00, g0.y);
  float y1 = mix(x11, x01, g0.y);

  return mix(y1, y0, g0.z);
}

vec3 computeSurfaceNormal(vec3 worldPos) {
  if (uFastNormals) {
    // 6-tap hardware trilinear central-difference gradient
    vec3 h = 0.75 * (uBoxMax - uBoxMin) / uTexSize;
    vec3 invSpan = 1.0 / (uBoxMax - uBoxMin);
    vec3 uvw = (worldPos - uBoxMin) * invSpan;
    vec3 duvw = h * invSpan;

    float rx1 = texture(uVolume, clamp(uvw + vec3(duvw.x, 0.0, 0.0), 0.0, 1.0)).r;
    float rx0 = texture(uVolume, clamp(uvw - vec3(duvw.x, 0.0, 0.0), 0.0, 1.0)).r;
    float ry1 = texture(uVolume, clamp(uvw + vec3(0.0, duvw.y, 0.0), 0.0, 1.0)).r;
    float ry0 = texture(uVolume, clamp(uvw - vec3(0.0, duvw.y, 0.0), 0.0, 1.0)).r;
    float rz1 = texture(uVolume, clamp(uvw + vec3(0.0, 0.0, duvw.z), 0.0, 1.0)).r;
    float rz0 = texture(uVolume, clamp(uvw - vec3(0.0, 0.0, duvw.z), 0.0, 1.0)).r;

    vec3 grad = vec3((rx1 - rx0) / h.x, (ry1 - ry0) / h.y, (rz1 - rz0) / h.z);
    float len = length(grad);
    return (len > 1e-5) ? (-grad / len) : vec3(0.0, 1.0, 0.0);
  }

  vec3 stepWorld = 0.75 * (uBoxMax - uBoxMin) / uTexSize;
  const vec3 k0 = vec3( 1.0, -1.0, -1.0);
  const vec3 k1 = vec3(-1.0, -1.0,  1.0);
  const vec3 k2 = vec3(-1.0,  1.0, -1.0);
  const vec3 k3 = vec3( 1.0,  1.0,  1.0);

  float d0 = sampleDensityTricubic(clamp(worldToUVW(worldPos + k0 * stepWorld), 0.0, 1.0));
  float d1 = sampleDensityTricubic(clamp(worldToUVW(worldPos + k1 * stepWorld), 0.0, 1.0));
  float d2 = sampleDensityTricubic(clamp(worldToUVW(worldPos + k2 * stepWorld), 0.0, 1.0));
  float d3 = sampleDensityTricubic(clamp(worldToUVW(worldPos + k3 * stepWorld), 0.0, 1.0));

  vec3 grad = k0 * d0 + k1 * d1 + k2 * d2 + k3 * d3;
  float len = length(grad);
  return (len > 1e-5) ? (-grad / len) : vec3(0.0, 1.0, 0.0);
}

vec3 sampleEnvironment(vec3 dir) {
  float up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 nadir = vec3(0.04, 0.06, 0.10);
  vec3 horizon = vec3(0.14, 0.21, 0.32);
  vec3 zenith = vec3(0.32, 0.52, 0.78);
  vec3 env = mix(nadir, horizon, smoothstep(0.0, 0.52, up));
  env = mix(env, zenith, smoothstep(0.48, 1.0, up));

  vec3 keyDir = normalize(vec3(3.0, 5.0, 4.0));
  vec3 fillDir = normalize(vec3(-3.0, -2.0, -3.0));
  env += vec3(1.0, 0.98, 0.94) * pow(max(dot(dir, keyDir), 0.0), 18.0) * 0.55;
  env += vec3(0.25, 0.55, 1.0) * pow(max(dot(dir, fillDir), 0.0), 8.0) * 0.22;
  return env;
}

vec3 computeSpecular(vec3 n, vec3 V) {
  vec3 keyDir = normalize(vec3(3.0, 5.0, 4.0));
  vec3 fillDir = normalize(vec3(-3.0, -2.0, -3.0));
  vec3 hKey = normalize(keyDir + V);
  vec3 hFill = normalize(fillDir + V);
  float sKey = pow(max(dot(n, hKey), 0.0), 160.0) * 1.4;
  float sFill = pow(max(dot(n, hFill), 0.0), 48.0) * 0.3;
  return vec3(1.0) * sKey + vec3(0.35, 0.65, 1.0) * sFill;
}

float bisectHit(vec3 rayOrigin, vec3 rayDir, float a, float b) {
  for (int k = 0; k < 4; ++k) {
    float mid = 0.5 * (a + b);
    float midRho = texture(uVolume, worldToUVW(rayOrigin + rayDir * mid)).r;
    if (midRho >= uIsoLevel) {
      b = mid;
    } else {
      a = mid;
    }
  }
  return 0.5 * (a + b);
}

void main() {
  vec3 rayOrigin = cameraPosition;
  vec3 rayDir = normalize(vWorldPos - cameraPosition);

  vec3 safeDir = vec3(
    abs(rayDir.x) < 1e-6 ? (rayDir.x >= 0.0 ? 1e-6 : -1e-6) : rayDir.x,
    abs(rayDir.y) < 1e-6 ? (rayDir.y >= 0.0 ? 1e-6 : -1e-6) : rayDir.y,
    abs(rayDir.z) < 1e-6 ? (rayDir.z >= 0.0 ? 1e-6 : -1e-6) : rayDir.z
  );
  vec3 invDir = 1.0 / safeDir;

  vec3 clipMax = vec3(uClipMaxX, uBoxMax.y, uBoxMax.z);
  vec3 t0 = (uBoxMin - rayOrigin) * invDir;
  vec3 t1 = (clipMax - rayOrigin) * invDir;
  vec3 tMinV = min(t0, t1);
  vec3 tMaxV = max(t0, t1);

  float tEnter = max(max(tMinV.x, tMinV.y), tMinV.z);
  float tNear = max(tEnter, 0.0);
  float tFar = min(min(tMaxV.x, tMaxV.y), tMaxV.z);

  if (tNear >= tFar) {
    discard;
  }

  vec3 boxEntryNormal = vec3(0.0, 1.0, 0.0);
  if (tMinV.x >= tMinV.y && tMinV.x >= tMinV.z) {
    boxEntryNormal = vec3(-sign(rayDir.x), 0.0, 0.0);
  } else if (tMinV.y >= tMinV.x && tMinV.y >= tMinV.z) {
    boxEntryNormal = vec3(0.0, -sign(rayDir.y), 0.0);
  } else {
    boxEntryNormal = vec3(0.0, 0.0, -sign(rayDir.z));
  }

  bool hasSurfaceHit = false;
  float tHit = tFar;
  bool hitAtWall = false;

  vec3 voxelSize = (uBoxMax - uBoxMin) / uTexSize;
  float minVoxel = min(voxelSize.x, min(voxelSize.y, voxelSize.z));
  float fineDt = minVoxel * 0.75;
  float jitter = hash12(gl_FragCoord.xy + uFrameJitter * 17.3) * fineDt;

  float entryRho = texture(uVolume, clamp(worldToUVW(rayOrigin + rayDir * (tNear + 1e-4)), 0.0, 1.0)).r;
  if (entryRho >= uIsoLevel) {
    hasSurfaceHit = true;
    tHit = tNear;
    hitAtWall = (tEnter > 0.0);
  } else if (uUseOccupancy) {
    // 3D DDA traversal over 4x4x4 occupancy macro-grid for empty-space skipping
    vec3 boxSpan = uBoxMax - uBoxMin;
    vec3 occCellSize = boxSpan / uOccSize;
    ivec3 occDims = ivec3(uOccSize);
    ivec3 stepSign = ivec3(
      safeDir.x >= 0.0 ? 1 : -1,
      safeDir.y >= 0.0 ? 1 : -1,
      safeDir.z >= 0.0 ? 1 : -1
    );
    vec3 tDelta = abs(occCellSize * invDir);

    vec3 startWorld = rayOrigin + rayDir * (tNear + 1e-5);
    vec3 startUVW = clamp((startWorld - uBoxMin) / boxSpan, 0.0, 0.9999);
    ivec3 cell = clamp(ivec3(floor(startUVW * uOccSize)), ivec3(0), occDims - 1);

    vec3 nextBound = uBoxMin + (vec3(cell) + vec3(stepSign.x > 0 ? 1.0 : 0.0,
                                                 stepSign.y > 0 ? 1.0 : 0.0,
                                                 stepSign.z > 0 ? 1.0 : 0.0)) * occCellSize;
    vec3 tMax = (nextBound - rayOrigin) * invDir;

    float tCurr = tNear;
    float occThresh = uIsoLevel * 0.8;

    for (int ddaStep = 0; ddaStep < 72; ++ddaStep) {
      float tCellExit = min(min(tMax.x, tMax.y), min(tMax.z, tFar));
      float cellMaxRho = texelFetch(uOccupancy, cell, 0).r;

      if (cellMaxRho >= occThresh && tCellExit > tCurr) {
        float tPrev = tCurr;
        float t = tCurr + jitter * 0.5;
        for (int sub = 0; sub < 20; ++sub) {
          if (t > tCellExit) break;
          float rho = texture(uVolume, worldToUVW(rayOrigin + rayDir * t)).r;
          if (rho >= uIsoLevel) {
            tHit = bisectHit(rayOrigin, rayDir, tPrev, t);
            hasSurfaceHit = true;
            break;
          }
          tPrev = t;
          t += fineDt;
        }
        if (hasSurfaceHit) break;
      }

      if (tCellExit >= tFar) break;

      if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
        tCurr = tMax.x;
        tMax.x += tDelta.x;
        cell.x += stepSign.x;
        if (cell.x < 0 || cell.x >= occDims.x) break;
      } else if (tMax.y <= tMax.z) {
        tCurr = tMax.y;
        tMax.y += tDelta.y;
        cell.y += stepSign.y;
        if (cell.y < 0 || cell.y >= occDims.y) break;
      } else {
        tCurr = tMax.z;
        tMax.z += tDelta.z;
        cell.z += stepSign.z;
        if (cell.z < 0 || cell.z >= occDims.z) break;
      }
    }
  } else {
    const int NUM_STEPS = 72;
    float dt = (tFar - tNear) / float(NUM_STEPS);
    float j = hash12(gl_FragCoord.xy + uFrameJitter * 17.3) * dt;
    float tPrev = tNear;
    for (int stepIdx = 0; stepIdx < NUM_STEPS; ++stepIdx) {
      float t = min(tNear + (float(stepIdx) + 0.5) * dt + j, tFar);
      float rho = texture(uVolume, worldToUVW(rayOrigin + rayDir * t)).r;
      if (rho >= uIsoLevel) {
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

  // Interior volumetric Beer-Lambert absorption + aerated foam scattering
  vec3 sigmaBase = vec3(3.1, 0.95, 0.32) * uAbsorptionScale;
  vec3 transmittance = vec3(1.0);
  vec3 scatterAccum = vec3(0.0);

  if (tHit < tFar) {
    float intSpan = tFar - tHit;
    const int VOL_STEPS = 32;
    float vDt = intSpan / float(VOL_STEPS);

    for (int stepIdx = 0; stepIdx < VOL_STEPS; ++stepIdx) {
      float t = tHit + (float(stepIdx) + 0.5) * vDt;
      vec4 sampleVal = texture(uVolume, worldToUVW(rayOrigin + rayDir * t));
      float rho = sampleVal.r;

      if (rho > 0.03) {
        float foamAttr = sampleVal.g / max(rho, 1e-4);
        float foam = clamp(foamAttr * 0.075 * uFoamStrength, 0.0, 1.5);
        float surfaceFactor = smoothstep(0.04, 0.55, rho) * (1.0 - 0.45 * smoothstep(0.65, 1.25, rho));
        vec3 localEmission = vec3(0.86, 0.94, 1.0) * foam * surfaceFactor * 1.45;

        vec3 stepAtten = exp(-sigmaBase * rho * vDt);
        scatterAccum += transmittance * localEmission * vDt;
        transmittance *= stepAtten;

        if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 0.02) {
          break;
        }
      }
    }
  }

  vec2 screenUV = gl_FragCoord.xy / uResolution;
  vec3 V = -rayDir;

  vec3 hitWorldPos = rayOrigin + rayDir * tHit;
  vec3 normal = hitAtWall ? boxEntryNormal : computeSurfaceNormal(hitWorldPos);
  if (dot(normal, V) < 0.0) {
    normal = -normal;
  }

  vec3 viewNormal = mat3(uViewMatrix) * normal;
  vec2 refractUV = clamp(screenUV - viewNormal.xy * uRefractStrength, vec2(0.002), vec2(0.998));
  vec3 refractedBg = texture(uBgTex, refractUV).rgb;

  float ndotv = clamp(dot(normal, V), 0.0, 1.0);
  float fresnel = 0.02 + 0.98 * pow(1.0 - ndotv, 5.0);

  vec3 reflDir = reflect(-V, normal);
  vec3 envRefl = sampleEnvironment(reflDir);
  vec3 spec = computeSpecular(normal, V);

  vec3 waterBody = refractedBg * transmittance + scatterAccum;
  vec3 finalColor = mix(waterBody, envRefl, fresnel) + spec;

  fragColor = vec4(finalColor, 1.0);
}
`;

const COMPOSITE_VERTEX_SHADER = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const COMPOSITE_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
in vec2 vUv;
uniform sampler2D uBgTex;
uniform sampler2D uVolTex;
out vec4 fragColor;

void main() {
  vec4 bg = texture(uBgTex, vUv);
  vec4 vol = texture(uVolTex, vUv);
  fragColor = vec4(mix(bg.rgb, vol.rgb, vol.a), 1.0);
}
`;

export class VolumetricFluidRenderer {
  constructor(renderer, scene, bounds = { x: 1.0, y: 1.0, z: 0.5 }, particleCount = 1000) {
    this.renderer = renderer;
    this.scene = scene;
    this.bounds = bounds;
    this.particleCount = particleCount;
    this.gridDims = [64, 64, 32];
    this.occDims = [16, 16, 8];
    this.frameCounter = 0;
    this.cssWidth = window.innerWidth;
    this.cssHeight = window.innerHeight;
    this.raymarchScaleKey = '0.75x CSS';

    const gl = renderer.getContext();
    const isWebGL2 = renderer.capabilities.isWebGL2;
    const hasFloatColor = isWebGL2 && (
      !!gl.getExtension('EXT_color_buffer_float') ||
      !!gl.getExtension('EXT_color_buffer_half_float')
    );
    if (isWebGL2) {
      gl.getExtension('EXT_float_blend');
    }
    this.canGpuSplat = hasFloatColor;
    this.gpuSplatVerified = false;
    this._lastSplatBuffer = null;
    this._lastDomainMaxX = null;

    this.cpuVolumeData = null;
    this.cpuVolumeTexture = null;
    this.volumeRT = null;
    this.occRT = null;

    this.orthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    // GPU Splatting pipeline (InstancedInterleavedBuffer: 20 floats = 5 x vec4 per particle)
    this.splatData = new Float32Array(particleCount * 20);
    this.splatInterleaved = new THREE.InstancedInterleavedBuffer(this.splatData, 20);
    this.splatInterleaved.setUsage(THREE.DynamicDrawUsage);

    const baseQuad = new THREE.PlaneGeometry(2, 2);
    const splatGeo = new THREE.InstancedBufferGeometry();
    splatGeo.index = baseQuad.index;
    splatGeo.attributes.position = baseQuad.attributes.position;
    splatGeo.instanceCount = particleCount;
    splatGeo.setAttribute('aSplat0', new THREE.InterleavedBufferAttribute(this.splatInterleaved, 4, 0));
    splatGeo.setAttribute('aSplat1', new THREE.InterleavedBufferAttribute(this.splatInterleaved, 4, 4));
    splatGeo.setAttribute('aSplat2', new THREE.InterleavedBufferAttribute(this.splatInterleaved, 4, 8));
    splatGeo.setAttribute('aSplat3', new THREE.InterleavedBufferAttribute(this.splatInterleaved, 4, 12));
    splatGeo.setAttribute('aSplat4', new THREE.InterleavedBufferAttribute(this.splatInterleaved, 4, 16));

    this.splatUniforms = {
      uBoxMin: { value: new THREE.Vector3(-bounds.x * 0.5, -bounds.y * 0.5, -bounds.z * 0.5) },
      uBoxMax: { value: new THREE.Vector3(bounds.x * 0.5, bounds.y * 0.5, bounds.z * 0.5) },
      uTexSize: { value: new THREE.Vector3(...this.gridDims) },
      uSliceIdx: { value: 0 },
    };

    this.splatMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: SPLAT_VERTEX_SHADER,
      fragmentShader: SPLAT_FRAGMENT_SHADER,
      uniforms: this.splatUniforms,
      depthTest: false,
      depthWrite: false,
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneFactor,
      blendEquationAlpha: THREE.AddEquation,
      blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneFactor,
    });

    this.splatMesh = new THREE.Mesh(splatGeo, this.splatMaterial);
    this.splatMesh.frustumCulled = false;
    this.splatScene = new THREE.Scene();
    this.splatScene.add(this.splatMesh);

    // Coarse 4x4x4 occupancy max-pool pass
    this.occUniforms = {
      uVolume: { value: null },
      uVolDims: { value: new THREE.Vector3(...this.gridDims) },
      uOccSliceZ: { value: 0 },
    };
    this.occMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: OCC_VERTEX_SHADER,
      fragmentShader: OCC_FRAGMENT_SHADER,
      uniforms: this.occUniforms,
      depthTest: false,
      depthWrite: false,
    });
    this.occQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.occMaterial);
    this.occQuad.frustumCulled = false;
    this.occScene = new THREE.Scene();
    this.occScene.add(this.occQuad);

    this._createVolumeTargets(...this.gridDims);

    const dpr = renderer.getPixelRatio();
    const bgW = Math.max(1, Math.floor(this.cssWidth * dpr));
    const bgH = Math.max(1, Math.floor(this.cssHeight * dpr));
    this.bgTarget = new THREE.WebGLRenderTarget(bgW, bgH, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      depthBuffer: true,
    });

    const volSize = this._computeVolSize(this.cssWidth, this.cssHeight, dpr, this.raymarchScaleKey);
    this.volTarget = new THREE.WebGLRenderTarget(volSize.w, volSize.h, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      depthBuffer: false,
    });

    const activeVolumeTex = this.canGpuSplat ? this.volumeRT.texture : this.cpuVolumeTexture;
    this.uniforms = {
      uVolume: { value: activeVolumeTex },
      uOccupancy: { value: this.occRT.texture },
      uBgTex: { value: this.bgTarget.texture },
      uResolution: { value: new THREE.Vector2(volSize.w, volSize.h) },
      uTexSize: { value: new THREE.Vector3(...this.gridDims) },
      uOccSize: { value: new THREE.Vector3(...this.occDims) },
      uBoxMin: { value: new THREE.Vector3(-bounds.x * 0.5, -bounds.y * 0.5, -bounds.z * 0.5) },
      uBoxMax: { value: new THREE.Vector3(bounds.x * 0.5, bounds.y * 0.5, bounds.z * 0.5) },
      uClipMaxX: { value: bounds.x * 0.5 },
      uViewMatrix: { value: new THREE.Matrix4() },
      uIsoLevel: { value: 0.42 },
      uAbsorptionScale: { value: 1.0 },
      uFoamStrength: { value: 1.0 },
      uRefractStrength: { value: 0.045 },
      uFrameJitter: { value: 0.0 },
      uFastNormals: { value: true },
      uUseOccupancy: { value: true },
    };

    const boxGeo = new THREE.BoxGeometry(bounds.x, bounds.y, bounds.z);
    const raymarchMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: RAYMARCH_VERTEX_SHADER,
      fragmentShader: RAYMARCH_FRAGMENT_SHADER,
      uniforms: this.uniforms,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
      depthTest: false,
    });

    this.mesh = new THREE.Mesh(boxGeo, raymarchMat);
    this.mesh.visible = false;
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 10;
    this.scene.add(this.mesh);

    // Standalone raymarch scene for scaled offscreen pass (avoids re-rendering backdrop)
    this.raymarchOnlyMesh = new THREE.Mesh(boxGeo, raymarchMat);
    this.raymarchOnlyMesh.frustumCulled = false;
    this.raymarchOnlyScene = new THREE.Scene();
    this.raymarchOnlyScene.add(this.raymarchOnlyMesh);

    this.compositeUniforms = {
      uBgTex: { value: this.bgTarget.texture },
      uVolTex: { value: this.volTarget.texture },
    };
    this.compositeMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: COMPOSITE_VERTEX_SHADER,
      fragmentShader: COMPOSITE_FRAGMENT_SHADER,
      uniforms: this.compositeUniforms,
      depthTest: false,
      depthWrite: false,
    });
    this.compositeQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.compositeMat);
    this.compositeQuad.frustumCulled = false;
    this.compositeScene = new THREE.Scene();
    this.compositeScene.add(this.compositeQuad);
  }

  _computeVolSize(width, height, dpr, scaleKey) {
    const scale = RAYMARCH_SCALE_PRESETS[scaleKey] ?? 0.75;
    const effScale = scale < 0 ? dpr : scale;
    return {
      w: Math.max(1, Math.floor(width * effScale)),
      h: Math.max(1, Math.floor(height * effScale)),
    };
  }

  _createVolumeTargets(nx, ny, nz) {
    if (this.volumeRT) {
      this.volumeRT.dispose();
      this.volumeRT = null;
    }
    if (this.occRT) {
      this.occRT.dispose();
      this.occRT = null;
    }
    if (this.cpuVolumeTexture) {
      this.cpuVolumeTexture.dispose();
      this.cpuVolumeTexture = null;
    }

    this.gridDims = [nx, ny, nz];
    this.occDims = [Math.ceil(nx / 4), Math.ceil(ny / 4), Math.ceil(nz / 4)];
    this._lastSplatBuffer = null;

    if (this.canGpuSplat) {
      this.volumeRT = new THREE.WebGL3DRenderTarget(nx, ny, nz, {
        type: THREE.HalfFloatType,
        format: THREE.RGBAFormat,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        wrapS: THREE.ClampToEdgeWrapping,
        wrapT: THREE.ClampToEdgeWrapping,
        wrapR: THREE.ClampToEdgeWrapping,
        depthBuffer: false,
      });
      this.volumeRT.texture.generateMipmaps = false;
    } else {
      this.cpuVolumeData = new Uint16Array(nx * ny * nz * 4);
      const tex = new THREE.Data3DTexture(this.cpuVolumeData, nx, ny, nz);
      tex.format = THREE.RGBAFormat;
      tex.type = THREE.HalfFloatType;
      tex.minFilter = THREE.LinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.wrapR = THREE.ClampToEdgeWrapping;
      tex.unpackAlignment = 1;
      tex.generateMipmaps = false;
      tex.needsUpdate = true;
      this.cpuVolumeTexture = tex;
    }

    this.occRT = new THREE.WebGL3DRenderTarget(this.occDims[0], this.occDims[1], this.occDims[2], {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
      wrapR: THREE.ClampToEdgeWrapping,
      depthBuffer: false,
    });
    this.occRT.texture.generateMipmaps = false;

    const activeTex = this.canGpuSplat ? this.volumeRT.texture : this.cpuVolumeTexture;
    if (this.occUniforms) {
      this.occUniforms.uVolume.value = activeTex;
      this.occUniforms.uVolDims.value.set(nx, ny, nz);
    }
    if (this.splatUniforms) {
      this.splatUniforms.uTexSize.value.set(nx, ny, nz);
    }
    if (this.uniforms) {
      this.uniforms.uVolume.value = activeTex;
      this.uniforms.uOccupancy.value = this.occRT.texture;
      this.uniforms.uTexSize.value.set(nx, ny, nz);
      this.uniforms.uOccSize.value.set(...this.occDims);
    }
  }

  setGridDimensions(nx, ny, nz) {
    if (
      this.gridDims[0] === nx &&
      this.gridDims[1] === ny &&
      this.gridDims[2] === nz
    ) {
      return;
    }
    this._createVolumeTargets(nx, ny, nz);
  }

  setVisible(visible) {
    this.mesh.visible = visible;
  }

  resize(width, height, pixelRatio) {
    this.cssWidth = width;
    this.cssHeight = height;
    const bgW = Math.max(1, Math.floor(width * pixelRatio));
    const bgH = Math.max(1, Math.floor(height * pixelRatio));
    this.bgTarget.setSize(bgW, bgH);

    const volSize = this._computeVolSize(width, height, pixelRatio, this.raymarchScaleKey);
    this.volTarget.setSize(volSize.w, volSize.h);
  }

  _updateOccupancyGrid(prevClearColor, prevClearAlpha) {
    const [, , ozCount] = this.occDims;
    this.occUniforms.uVolume.value = this.canGpuSplat ? this.volumeRT.texture : this.cpuVolumeTexture;
    this.renderer.setClearColor(0x000000, 0);
    for (let oz = 0; oz < ozCount; ++oz) {
      this.occUniforms.uOccSliceZ.value = oz;
      this.renderer.setRenderTarget(this.occRT, oz);
      this.renderer.render(this.occScene, this.orthoCam);
    }
    this.renderer.setClearColor(prevClearColor, prevClearAlpha);
  }

  _splatOnGPU(splatBuffer) {
    if (splatBuffer && splatBuffer.length === this.splatData.length) {
      this.splatData.set(splatBuffer);
      this.splatInterleaved.needsUpdate = true;
    }

    const prevTarget = this.renderer.getRenderTarget();
    const prevClearColor = new THREE.Color();
    this.renderer.getClearColor(prevClearColor);
    const prevClearAlpha = this.renderer.getClearAlpha();

    this.renderer.setClearColor(0x000000, 0);

    const [, , nz] = this.gridDims;
    for (let z = 0; z < nz; ++z) {
      this.splatUniforms.uSliceIdx.value = z;
      this.renderer.setRenderTarget(this.volumeRT, z);
      if (z === 0 && !this.gpuSplatVerified) {
        const gl = this.renderer.getContext();
        const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        if (status !== gl.FRAMEBUFFER_COMPLETE) {
          this.canGpuSplat = false;
          this.gpuSplatVerified = true;
          this.renderer.setClearColor(prevClearColor, prevClearAlpha);
          this.renderer.setRenderTarget(prevTarget);
          this._createVolumeTargets(...this.gridDims);
          return false;
        }
        this.gpuSplatVerified = true;
      }
      this.renderer.render(this.splatScene, this.orthoCam);
    }

    this._updateOccupancyGrid(prevClearColor, prevClearAlpha);
    this.renderer.setClearColor(prevClearColor, prevClearAlpha);
    this.renderer.setRenderTarget(prevTarget);
    return true;
  }

  render(camera, state, params) {
    const dims = VOLUMETRIC_QUALITY_PRESETS[params.volQuality] || [64, 64, 32];
    this.setGridDimensions(dims[0], dims[1], dims[2]);

    const scaleKey = params.raymarchScale || '0.75x CSS';
    if (scaleKey !== this.raymarchScaleKey) {
      this.raymarchScaleKey = scaleKey;
      const volSize = this._computeVolSize(this.cssWidth, this.cssHeight, this.renderer.getPixelRatio(), scaleKey);
      this.volTarget.setSize(volSize.w, volSize.h);
    }

    const minX = -this.bounds.x * 0.5;
    const domainMaxX = state.volumeMaxX ?? this.bounds.x * 0.5;
    const rightWallX = state.rightWallX ?? this.bounds.x * 0.5;

    this.uniforms.uBoxMax.value.x = domainMaxX;
    this.uniforms.uClipMaxX.value = rightWallX;
    this.splatUniforms.uBoxMax.value.x = domainMaxX;

    const scaleX = (domainMaxX - minX) / this.bounds.x;
    const centerX = 0.5 * (minX + domainMaxX);
    this.mesh.scale.x = scaleX;
    this.mesh.position.x = centerX;
    this.raymarchOnlyMesh.scale.x = scaleX;
    this.raymarchOnlyMesh.position.x = centerX;

    let splatReady = false;
    if (this.canGpuSplat && state.splatBuffer) {
      if (state.splatBuffer === this._lastSplatBuffer && domainMaxX === this._lastDomainMaxX) {
        splatReady = true;
      } else {
        splatReady = this._splatOnGPU(state.splatBuffer);
        if (splatReady) {
          this._lastSplatBuffer = state.splatBuffer;
          this._lastDomainMaxX = domainMaxX;
        }
      }
    }
    if (!splatReady && state.cpuVolumeBuffer) {
      if (this.cpuVolumeData && state.cpuVolumeBuffer.length === this.cpuVolumeData.length) {
        this.cpuVolumeData.set(state.cpuVolumeBuffer);
        this.cpuVolumeTexture.needsUpdate = true;
      }
      const prevTarget = this.renderer.getRenderTarget();
      const prevClearColor = new THREE.Color();
      this.renderer.getClearColor(prevClearColor);
      const prevClearAlpha = this.renderer.getClearAlpha();
      this._updateOccupancyGrid(prevClearColor, prevClearAlpha);
      this.renderer.setRenderTarget(prevTarget);
    }

    this.uniforms.uIsoLevel.value = params.isoThreshold;
    this.uniforms.uAbsorptionScale.value = params.absorption;
    this.uniforms.uFoamStrength.value = params.foamStrength;
    this.uniforms.uRefractStrength.value = params.refraction;
    this.uniforms.uFastNormals.value = params.fastNormals !== false;
    this.uniforms.uUseOccupancy.value = params.emptySpaceSkip !== false;
    this.uniforms.uViewMatrix.value.copy(camera.matrixWorldInverse);
    this.frameCounter = (this.frameCounter + 1) % 64;
    this.uniforms.uFrameJitter.value = this.frameCounter;

    // Pass 1: Render backdrop scene (without fluid box) into full-DPR bgTarget
    this.mesh.visible = false;
    const prevTarget = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.bgTarget);
    this.renderer.clear();
    this.renderer.render(this.scene, camera);

    const isFullDpr = (RAYMARCH_SCALE_PRESETS[this.raymarchScaleKey] ?? 0.75) < 0;
    if (isFullDpr) {
      this.uniforms.uResolution.value.set(this.bgTarget.width, this.bgTarget.height);
      this.renderer.setRenderTarget(prevTarget);
      this.mesh.visible = true;
      this.renderer.render(this.scene, camera);
      return;
    }

    // Pass 2: Scaled raymarch pass into volTarget (1x or fractional CSS resolution)
    this.uniforms.uResolution.value.set(this.volTarget.width, this.volTarget.height);
    const prevClearColor = new THREE.Color();
    this.renderer.getClearColor(prevClearColor);
    const prevClearAlpha = this.renderer.getClearAlpha();
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setRenderTarget(this.volTarget);
    this.renderer.clear();
    this.renderer.render(this.raymarchOnlyScene, camera);

    // Pass 3: Composite scaled fluid over full-DPR crisp backdrop
    this.renderer.setClearColor(prevClearColor, prevClearAlpha);
    this.renderer.setRenderTarget(prevTarget);
    this.renderer.render(this.compositeScene, this.orthoCam);
  }

  dispose() {
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
    this.splatMesh.geometry.dispose();
    this.splatMaterial.dispose();
    this.occQuad.geometry.dispose();
    this.occMaterial.dispose();
    this.compositeQuad.geometry.dispose();
    this.compositeMat.dispose();
    if (this.volumeRT) this.volumeRT.dispose();
    if (this.occRT) this.occRT.dispose();
    if (this.cpuVolumeTexture) this.cpuVolumeTexture.dispose();
    this.bgTarget.dispose();
    this.volTarget.dispose();
  }
}
