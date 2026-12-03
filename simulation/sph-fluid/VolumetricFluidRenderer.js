import * as THREE from 'three';

export const VOLUMETRIC_QUALITY_PRESETS = {
  'Low (48×48×24)': [48, 48, 24],
  'Medium (64×64×32)': [64, 64, 32],
  'High (96×96×48)': [96, 96, 48],
};

export const VOLUMETRIC_SHADING_MODES = {
  'Water (Hybrid)': 0,
  'Absorption Only': 1,
  'Compression (J)': 2,
  'Velocity / Turbulence': 3,
};

const VERTEX_SHADER = /* glsl */ `
out vec3 vWorldPos;

void main() {
  vec4 worldPos = modelMatrix * vec4(position, 1.0);
  vWorldPos = worldPos.xyz;
  gl_Position = projectionMatrix * viewMatrix * worldPos;
}
`;

const FRAGMENT_SHADER = /* glsl */ `
precision highp float;
precision highp sampler3D;

in vec3 vWorldPos;
out vec4 fragColor;

uniform sampler3D uVolume;
uniform sampler2D uBgTex;
uniform vec2 uResolution;
uniform vec3 uTexSize;
uniform vec3 uBoxMin;
uniform vec3 uBoxMax;
uniform float uClipMaxX;
uniform mat4 uViewMatrix;

uniform int uShadingMode;
uniform float uIsoLevel;
uniform float uAbsorptionScale;
uniform float uFoamStrength;
uniform float uRefractStrength;
uniform float uFrameJitter;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// Fast 8-tap GPU tricubic B-spline filter (Sigg & Hadwiger / GPU Gems 3 Ch. 30.3.2)
vec4 sampleTricubic(vec3 uvw) {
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

  vec4 c000 = texture(uVolume, vec3(t0.x, t0.y, t0.z));
  vec4 c100 = texture(uVolume, vec3(t1.x, t0.y, t0.z));
  vec4 c010 = texture(uVolume, vec3(t0.x, t1.y, t0.z));
  vec4 c110 = texture(uVolume, vec3(t1.x, t1.y, t0.z));
  vec4 c001 = texture(uVolume, vec3(t0.x, t0.y, t1.z));
  vec4 c101 = texture(uVolume, vec3(t1.x, t0.y, t1.z));
  vec4 c011 = texture(uVolume, vec3(t0.x, t1.y, t1.z));
  vec4 c111 = texture(uVolume, vec3(t1.x, t1.y, t1.z));

  vec4 x00 = mix(c100, c000, g0.x);
  vec4 x10 = mix(c110, c010, g0.x);
  vec4 x01 = mix(c101, c001, g0.x);
  vec4 x11 = mix(c111, c011, g0.x);

  vec4 y0 = mix(x10, x00, g0.y);
  vec4 y1 = mix(x11, x01, g0.y);

  return mix(y1, y0, g0.z);
}

vec3 worldToUVW(vec3 p) {
  return (p - uBoxMin) / (uBoxMax - uBoxMin);
}

// Tetrahedral finite-difference normal using tricubic density samples
vec3 computeSurfaceNormal(vec3 worldPos) {
  vec3 stepWorld = 0.75 * (uBoxMax - uBoxMin) / uTexSize;
  const vec3 k0 = vec3( 1.0, -1.0, -1.0);
  const vec3 k1 = vec3(-1.0, -1.0,  1.0);
  const vec3 k2 = vec3(-1.0,  1.0, -1.0);
  const vec3 k3 = vec3( 1.0,  1.0,  1.0);

  float d0 = sampleTricubic(clamp(worldToUVW(worldPos + k0 * stepWorld), 0.0, 1.0)).r;
  float d1 = sampleTricubic(clamp(worldToUVW(worldPos + k1 * stepWorld), 0.0, 1.0)).r;
  float d2 = sampleTricubic(clamp(worldToUVW(worldPos + k2 * stepWorld), 0.0, 1.0)).r;
  float d3 = sampleTricubic(clamp(worldToUVW(worldPos + k3 * stepWorld), 0.0, 1.0)).r;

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

  // Studio softbox highlights matching scene key/fill lighting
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

void main() {
  vec3 rayOrigin = cameraPosition;
  vec3 rayDir = normalize(vWorldPos - cameraPosition);

  vec3 safeDir = mix(rayDir, vec3(1e-6), lessThan(abs(rayDir), vec3(1e-6)));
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

  // Outward normal of the box face where the ray enters (for fluid pressed against walls)
  vec3 boxEntryNormal = vec3(0.0, 1.0, 0.0);
  if (tMinV.x >= tMinV.y && tMinV.x >= tMinV.z) {
    boxEntryNormal = vec3(-sign(rayDir.x), 0.0, 0.0);
  } else if (tMinV.y >= tMinV.x && tMinV.y >= tMinV.z) {
    boxEntryNormal = vec3(0.0, -sign(rayDir.y), 0.0);
  } else {
    boxEntryNormal = vec3(0.0, 0.0, -sign(rayDir.z));
  }

  const int NUM_STEPS = 72;
  float span = tFar - tNear;
  float dt = span / float(NUM_STEPS);
  float jitter = hash12(gl_FragCoord.xy + uFrameJitter * 17.3) * dt;

  bool hasSurfaceHit = false;
  float tHit = tFar;
  bool hitAtWall = false;

  // Ch. 30.3.2 Surface intersection search (skipped in Absorption Only mode)
  if (uShadingMode != 1) {
    float entryRho = texture(uVolume, clamp(worldToUVW(rayOrigin + rayDir * (tNear + 1e-4)), 0.0, 1.0)).r;
    if (entryRho >= uIsoLevel) {
      hasSurfaceHit = true;
      tHit = tNear;
      hitAtWall = (tEnter > 0.0);
    } else {
      float tPrev = tNear;
      for (int stepIdx = 0; stepIdx < NUM_STEPS; ++stepIdx) {
        float t = min(tNear + (float(stepIdx) + 0.5) * dt + jitter, tFar);
        vec3 uvw = worldToUVW(rayOrigin + rayDir * t);
        float rho = texture(uVolume, uvw).r;
        if (rho >= uIsoLevel) {
          // 4-step bisection refinement for smooth silhouette & normal stability
          float a = tPrev;
          float b = t;
          for (int k = 0; k < 4; ++k) {
            float mid = 0.5 * (a + b);
            float midRho = texture(uVolume, worldToUVW(rayOrigin + rayDir * mid)).r;
            if (midRho >= uIsoLevel) {
              b = mid;
            } else {
              a = mid;
            }
          }
          tHit = 0.5 * (a + b);
          hasSurfaceHit = true;
          break;
        }
        tPrev = t;
      }
    }
  }

  // Ch. 30.3.1 Interior volumetric raymarch (Beer-Lambert absorption + foam + solver fields)
  float marchStart = (uShadingMode == 1) ? (tNear + jitter) : tHit;
  vec3 sigmaBase = vec3(3.1, 0.95, 0.32) * uAbsorptionScale;
  vec3 transmittance = vec3(1.0);
  vec3 scatterAccum = vec3(0.0);
  float maxRhoSeen = 0.0;

  if (marchStart < tFar) {
    float intSpan = tFar - marchStart;
    const int VOL_STEPS = 48;
    float vDt = intSpan / float(VOL_STEPS);

    for (int stepIdx = 0; stepIdx < VOL_STEPS; ++stepIdx) {
      float t = marchStart + (float(stepIdx) + 0.5) * vDt;
      vec3 uvw = worldToUVW(rayOrigin + rayDir * t);
      vec4 sampleVal = texture(uVolume, uvw);
      float rho = sampleVal.r;
      maxRhoSeen = max(maxRhoSeen, rho);

      if (rho > 0.03) {
        float foam = clamp(sampleVal.g * 0.075 * uFoamStrength, 0.0, 1.5);
        float comp = sampleVal.b;   // 1 - J_i (positive under compression)
        float speed = sampleVal.a;

        vec3 localSigma = sigmaBase;
        vec3 localEmission = vec3(0.0);

        if (uShadingMode == 2) {
          // Compression (J): warm orange/red for J < 1, cool cyan for J > 1
          float compMag = clamp(abs(comp) * 6.0, 0.0, 1.0);
          vec3 compTint = (comp >= 0.0) ? vec3(1.0, 0.38, 0.12) : vec3(0.18, 0.85, 1.0);
          localSigma = mix(vec3(1.8, 0.85, 0.45), vec3(0.9, 1.2, 1.5), compMag) * uAbsorptionScale;
          localEmission = compTint * compMag * rho * 2.2;
        } else if (uShadingMode == 3) {
          // Velocity / Turbulence: speed + vorticity/strain
          float spdNorm = clamp(speed * 0.45, 0.0, 1.0);
          vec3 velTint = mix(vec3(0.08, 0.38, 0.88), vec3(0.25, 0.92, 1.0), spdNorm);
          velTint = mix(velTint, vec3(1.0), clamp(foam * 0.65, 0.0, 1.0));
          localSigma = vec3(1.4, 1.0, 0.65) * uAbsorptionScale;
          localEmission = velTint * (0.55 + 1.8 * spdNorm) * rho;
        } else {
          // Water / Absorption: aerated foam scattering in turbulent splashes
          float surfaceFactor = smoothstep(0.04, 0.55, rho) * (1.0 - 0.45 * smoothstep(0.65, 1.25, rho));
          localEmission = vec3(0.86, 0.94, 1.0) * foam * surfaceFactor * 1.45;
        }

        vec3 stepAtten = exp(-localSigma * rho * vDt);
        scatterAccum += transmittance * localEmission * vDt;
        transmittance *= stepAtten;

        if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 0.02) {
          break;
        }
      }
    }
  }

  if (!hasSurfaceHit && uShadingMode != 1) {
    discard;
  }
  if (uShadingMode == 1 && maxRhoSeen <= 0.03) {
    discard;
  }

  vec2 screenUV = gl_FragCoord.xy / uResolution;
  vec3 V = -rayDir;

  if (uShadingMode == 1) {
    vec3 bgCol = texture(uBgTex, screenUV).rgb;
    vec3 finalCol = bgCol * transmittance + scatterAccum;
    float alpha = clamp(1.0 - min(transmittance.r, min(transmittance.g, transmittance.b)) + length(scatterAccum), 0.0, 1.0);
    fragColor = vec4(finalCol, alpha);
    return;
  }

  vec3 hitWorldPos = rayOrigin + rayDir * tHit;
  vec3 normal = hitAtWall ? boxEntryNormal : computeSurfaceNormal(hitWorldPos);
  if (dot(normal, V) < 0.0) {
    normal = -normal;
  }

  // Screen-space background refraction (Ch. 30.3.2)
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

export class VolumetricFluidRenderer {
  constructor(renderer, scene, bounds = { x: 1.0, y: 1.0, z: 0.5 }) {
    this.renderer = renderer;
    this.scene = scene;
    this.bounds = bounds;
    this.gridDims = [64, 64, 32];
    this.frameCounter = 0;

    this.volumeData = null;
    this.volumeTexture = null;
    this._createVolumeTexture(...this.gridDims);

    const dpr = renderer.getPixelRatio();
    const width = Math.max(1, Math.floor(window.innerWidth * dpr));
    const height = Math.max(1, Math.floor(window.innerHeight * dpr));
    this.bgTarget = new THREE.WebGLRenderTarget(width, height, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      depthBuffer: true,
    });

    this.uniforms = {
      uVolume: { value: this.volumeTexture },
      uBgTex: { value: this.bgTarget.texture },
      uResolution: { value: new THREE.Vector2(width, height) },
      uTexSize: { value: new THREE.Vector3(...this.gridDims) },
      uBoxMin: { value: new THREE.Vector3(-bounds.x * 0.5, -bounds.y * 0.5, -bounds.z * 0.5) },
      uBoxMax: { value: new THREE.Vector3(bounds.x * 0.5, bounds.y * 0.5, bounds.z * 0.5) },
      uClipMaxX: { value: bounds.x * 0.5 },
      uViewMatrix: { value: new THREE.Matrix4() },
      uShadingMode: { value: 0 },
      uIsoLevel: { value: 0.42 },
      uAbsorptionScale: { value: 1.0 },
      uFoamStrength: { value: 1.0 },
      uRefractStrength: { value: 0.045 },
      uFrameJitter: { value: 0.0 },
    };

    const boxGeo = new THREE.BoxGeometry(bounds.x, bounds.y, bounds.z);
    const material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      uniforms: this.uniforms,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
      depthTest: false,
    });

    this.mesh = new THREE.Mesh(boxGeo, material);
    this.mesh.visible = false;
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 10;
    this.scene.add(this.mesh);
  }

  _createVolumeTexture(nx, ny, nz) {
    if (this.volumeTexture) {
      this.volumeTexture.dispose();
    }
    this.gridDims = [nx, ny, nz];
    this.volumeData = new Uint16Array(nx * ny * nz * 4);
    const tex = new THREE.Data3DTexture(this.volumeData, nx, ny, nz);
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
    this.volumeTexture = tex;

    if (this.uniforms) {
      this.uniforms.uVolume.value = tex;
      this.uniforms.uTexSize.value.set(nx, ny, nz);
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
    this._createVolumeTexture(nx, ny, nz);
  }

  setVisible(visible) {
    this.mesh.visible = visible;
  }

  resize(width, height, pixelRatio) {
    const w = Math.max(1, Math.floor(width * pixelRatio));
    const h = Math.max(1, Math.floor(height * pixelRatio));
    this.bgTarget.setSize(w, h);
    this.uniforms.uResolution.value.set(w, h);
  }

  render(camera, engine, params) {
    const dims = VOLUMETRIC_QUALITY_PRESETS[params.volQuality] || [64, 64, 32];
    this.setGridDimensions(dims[0], dims[1], dims[2]);

    const minX = -this.bounds.x * 0.5;
    const domainMaxX = typeof engine.getVolumeMaxX === 'function' ? engine.getVolumeMaxX() : this.bounds.x * 0.5;
    const rightWallX = typeof engine.getRightWallX === 'function' ? engine.getRightWallX() : this.bounds.x * 0.5;
    this.uniforms.uBoxMax.value.x = domainMaxX;
    this.uniforms.uClipMaxX.value = rightWallX;
    this.mesh.scale.x = (domainMaxX - minX) / this.bounds.x;
    this.mesh.position.x = 0.5 * (minX + domainMaxX);

    if (typeof engine.setDeformParams === 'function') {
      engine.setDeformParams(params.deformRelax);
    }
    if (typeof engine.updateVolumeGrid === 'function' && typeof engine.getVolumeGridView === 'function') {
      engine.updateVolumeGrid(dims[0], dims[1], dims[2], params.splatScale);
      const wasmView = engine.getVolumeGridView();
      if (wasmView.length === this.volumeData.length) {
        this.volumeData.set(wasmView);
        this.volumeTexture.needsUpdate = true;
      }
    }

    this.uniforms.uShadingMode.value = VOLUMETRIC_SHADING_MODES[params.volShading] ?? 0;
    this.uniforms.uIsoLevel.value = params.isoThreshold;
    this.uniforms.uAbsorptionScale.value = params.absorption;
    this.uniforms.uFoamStrength.value = params.foamStrength;
    this.uniforms.uRefractStrength.value = params.refraction;
    this.uniforms.uViewMatrix.value.copy(camera.matrixWorldInverse);
    this.frameCounter = (this.frameCounter + 1) % 64;
    this.uniforms.uFrameJitter.value = this.frameCounter;

    // Pass 1: Render scene without fluid volume into bgTarget for Ch. 30.3.2 refraction
    this.mesh.visible = false;
    const prevTarget = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.bgTarget);
    this.renderer.clear();
    this.renderer.render(this.scene, camera);
    this.renderer.setRenderTarget(prevTarget);

    // Pass 2: Render scene + volumetric fluid raymarch box to screen
    this.mesh.visible = true;
    this.renderer.render(this.scene, camera);
  }

  dispose() {
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
    if (this.volumeTexture) this.volumeTexture.dispose();
    this.bgTarget.dispose();
  }
}
