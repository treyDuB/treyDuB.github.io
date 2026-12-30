import * as THREE from 'three';
import {
  createComputePipelinesAsync,
  createRenderPipelinesAsync,
  createStorageBuffer,
  createUniformBuffer,
} from './WebGPUContext.js';
import { ENGINE_MODE } from './WebGPUSimSolver.js';
import splatComputeWgsl from './wgsl/splatCompute.wgsl?raw';
import volumeRenderWgsl from './wgsl/volumeRender.wgsl?raw';
import compositeWgsl from './wgsl/composite.wgsl?raw';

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

function createVertexBufferFromFloat32(device, data, label = '') {
  const buf = device.createBuffer({
    label,
    size: Math.max(16, data.byteLength),
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buf, 0, data);
  return buf;
}

function createIndexBufferFromUint16(device, data, label = '') {
  const paddedLen = Math.ceil(data.byteLength / 4) * 4;
  const buf = device.createBuffer({
    label,
    size: Math.max(4, paddedLen),
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  const padded = new Uint8Array(paddedLen);
  padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buf, 0, padded);
  return buf;
}

function geometryToPosBuffer(device, geometry, label) {
  const posAttr = geometry.getAttribute('position');
  const idx = geometry.getIndex();
  let arr;
  if (idx) {
    const indices = idx.array;
    arr = new Float32Array(indices.length * 3);
    for (let i = 0; i < indices.length; ++i) {
      const vi = indices[i];
      arr[i * 3 + 0] = posAttr.getX(vi);
      arr[i * 3 + 1] = posAttr.getY(vi);
      arr[i * 3 + 2] = posAttr.getZ(vi);
    }
  } else {
    arr = new Float32Array(posAttr.array);
  }
  return {
    buffer: createVertexBufferFromFloat32(device, arr, label),
    vertexCount: arr.length / 3,
  };
}

export class WebGPUFluidRenderer {
  constructor(gpuCtx, bounds = { x: 1.0, y: 1.0, z: 0.5 }, options = {}) {
    this.gpuCtx = gpuCtx;
    this.device = gpuCtx.device;
    this.context = gpuCtx.context;
    this.format = gpuCtx.format;
    this.bounds = bounds;

    this.gridDims = [64, 64, 32];
    this.occDims = [16, 16, 8];
    this.frameCounter = 0;
    this.cssWidth = window.innerWidth;
    this.cssHeight = window.innerHeight;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.raymarchScaleKey = '0.75x CSS';

    this._lastParticleSpacing = -1;
    this._boundSolverKinematics = null;
    this._boundSolverDeform = null;
    this._lastSimVersion = -1;
    this._lastSplatScale = -1;
    this._lastEngineMode = -1;
    this._splatDirty = true;
    this._lastRaymarchDomainMaxX = null;
    this._lastRightWallX = null;

    const initParticles = Math.max(1000, options.particleCount || 1000);
    this.maxSplatParticles = Math.max(4096, initParticles);
    this.maxBrickEntries = Math.min(2000000, Math.max(131072, initParticles * 64));

    this.isReady = false;
    this._initPromise = null;
    this._modePromises = {};
    this._shaderMods = {};

    this.sceneUniformsBuf = createUniformBuffer(this.device, 256, 'sceneUniforms');
    this.splatUniformsBuf = createUniformBuffer(this.device, 112, 'splatUniforms');

    this.sceneAB = new ArrayBuffer(256);
    this.sceneF32 = new Float32Array(this.sceneAB);
    this.sceneU32 = new Uint32Array(this.sceneAB);

    this.splatAB = new ArrayBuffer(112);
    this.splatF32 = new Float32Array(this.splatAB);
    this.splatU32 = new Uint32Array(this.splatAB);

    this._viewProjMat = new THREE.Matrix4();

    this._initSamplersAndMeshes();
    this._initLayouts();
    this._createVolumeTargets(...this.gridDims);
    this.resize(this.cssWidth, this.cssHeight, this.dpr);
  }

  _initSamplersAndMeshes() {
    const d = this.device;

    this.linearSampler = d.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    // 1. Backdrop floor (6x6 XZ plane at y = -0.502)
    const floorGeo = new THREE.PlaneGeometry(6.0, 6.0);
    floorGeo.rotateX(-Math.PI / 2);
    this.floorMesh = geometryToPosBuffer(d, floorGeo, 'floorMesh');
    floorGeo.dispose();

    // 2. Tank wireframe (1.0 x 1.0 x 0.5)
    const boxGeo = new THREE.BoxGeometry(this.bounds.x, this.bounds.y, this.bounds.z);
    const tankEdges = new THREE.EdgesGeometry(boxGeo);
    this.tankMesh = geometryToPosBuffer(d, tankEdges, 'tankWire');
    tankEdges.dispose();

    // 3. Raymarch unit box (1.0 x 1.0 x 0.5)
    this.raymarchBoxMesh = geometryToPosBuffer(d, boxGeo, 'raymarchBox');
    boxGeo.dispose();

    // 4. Wave piston plane, edges, and guide lines
    const pistonGeo = new THREE.PlaneGeometry(0.5, 1.0);
    pistonGeo.rotateY(Math.PI / 2);
    this.pistonPlaneMesh = geometryToPosBuffer(d, pistonGeo, 'pistonPlane');
    const pistonEdges = new THREE.EdgesGeometry(pistonGeo);
    this.pistonWireMesh = geometryToPosBuffer(d, pistonEdges, 'pistonWire');
    pistonGeo.dispose();
    pistonEdges.dispose();

    const guideVerts = new Float32Array([
      0,  0.5,  0.25,  1,  0.5,  0.25,
      0,  0.5, -0.25,  1,  0.5, -0.25,
      0, -0.5,  0.25,  1, -0.5,  0.25,
      0, -0.5, -0.25,  1, -0.5, -0.25,
    ]);
    this.pistonGuidesMesh = {
      buffer: createVertexBufferFromFloat32(d, guideVerts, 'pistonGuides'),
      vertexCount: 8,
    };

    // Per-object uniform buffers (48 bytes = vec4 color + vec3 scale + pad + vec3 offset + pad)
    this.objBufs = {
      floor: createUniformBuffer(d, 48, 'objFloor'),
      tank: createUniformBuffer(d, 48, 'objTank'),
      pistonPlane: createUniformBuffer(d, 48, 'objPistonPlane'),
      pistonWire: createUniformBuffer(d, 48, 'objPistonWire'),
      pistonGuides: createUniformBuffer(d, 48, 'objPistonGuides'),
      particles: createUniformBuffer(d, 48, 'objParticles'),
      raymarch: createUniformBuffer(d, 48, 'objRaymarch'),
    };

    this._writeObjUniform(this.objBufs.floor, [1, 1, 1, 1], [1, 1, 1], [0, -0.502, 0]);
    this._writeObjUniform(this.objBufs.tank, [0.231, 0.290, 0.420, 0.65], [1, 1, 1], [0, 0, 0]);
    this._writeObjUniform(this.objBufs.pistonPlane, [0.220, 0.741, 0.973, 0.12], [1, 1, 1], [0.5, 0, 0]);
    this._writeObjUniform(this.objBufs.pistonWire, [0.220, 0.741, 0.973, 0.85], [1, 1, 1], [0.5, 0, 0]);
    this._writeObjUniform(this.objBufs.pistonGuides, [0.220, 0.741, 0.973, 0.85], [0, 1, 1], [0.5, 0, 0]);
    this._writeObjUniform(this.objBufs.particles, [1, 1, 1, 1], [1, 1, 1], [0, 0, 0]);
    this._writeObjUniform(this.objBufs.raymarch, [1, 1, 1, 1], [1, 1, 1], [0, 0, 0]);
  }

  _writeObjUniform(buf, color, scale, offset) {
    const data = new Float32Array([
      color[0], color[1], color[2], color[3],
      scale[0], scale[1], scale[2], 0,
      offset[0], offset[1], offset[2], 0,
    ]);
    this.device.queue.writeBuffer(buf, 0, data);
  }

  _ensureParticleSphereMesh(spacing) {
    if (Math.abs(spacing - this._lastParticleSpacing) < 1e-7 && this.spherePosBuf) {
      return;
    }
    this._lastParticleSpacing = spacing;
    this.spherePosBuf?.destroy();
    this.sphereNormBuf?.destroy();
    this.sphereIdxBuf?.destroy();

    const sphereGeo = new THREE.SphereGeometry(spacing * 0.5, 12, 10);
    const pos = sphereGeo.getAttribute('position').array;
    const norm = sphereGeo.getAttribute('normal').array;
    const idx = sphereGeo.getIndex().array;

    this.spherePosBuf = createVertexBufferFromFloat32(this.device, new Float32Array(pos), 'spherePos');
    this.sphereNormBuf = createVertexBufferFromFloat32(this.device, new Float32Array(norm), 'sphereNorm');
    this.sphereIdxBuf = createIndexBufferFromUint16(this.device, new Uint16Array(idx), 'sphereIdx');
    this.sphereIndexCount = idx.length;
    sphereGeo.dispose();
  }

  _initLayouts() {
    const d = this.device;

    // Compute Splat Bind Group Layouts (Brick-binned zero-atomic gather)
    this.splatBGL0 = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.splatOutBGL1 = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } },
      ],
    });

    this.splatPrepPL = d.createPipelineLayout({ bindGroupLayouts: [this.splatBGL0] });
    this.splatGatherPL = d.createPipelineLayout({ bindGroupLayouts: [this.splatBGL0, this.splatOutBGL1] });

    // Render Bind Group Layouts
    this.sceneBGL = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });

    this.particleBGL = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.raymarchBGL = d.createBindGroupLayout({
      entries: [
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });

    this.compositeBGL = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });

    this.scenePL = d.createPipelineLayout({ bindGroupLayouts: [this.sceneBGL] });
    this.particlePL = d.createPipelineLayout({ bindGroupLayouts: [this.sceneBGL, this.particleBGL] });
    this.raymarchPL = d.createPipelineLayout({ bindGroupLayouts: [this.sceneBGL, this.raymarchBGL] });
    this.compositePL = d.createPipelineLayout({ bindGroupLayouts: [this.compositeBGL] });

    this.objBindGroups = {};
    for (const [k, buf] of Object.entries(this.objBufs)) {
      this.objBindGroups[k] = d.createBindGroup({
        layout: this.sceneBGL,
        entries: [
          { binding: 0, resource: { buffer: this.sceneUniformsBuf } },
          { binding: 1, resource: { buffer: buf } },
        ],
      });
    }
  }

  _getRenderMod() {
    if (!this._shaderMods.render) {
      this._shaderMods.render = this.device.createShaderModule({ label: 'volumeRender', code: volumeRenderWgsl });
    }
    return this._shaderMods.render;
  }

  _getSplatMod() {
    if (!this._shaderMods.splat) {
      this._shaderMods.splat = this.device.createShaderModule({ label: 'splatCompute', code: splatComputeWgsl });
    }
    return this._shaderMods.splat;
  }

  _getCompMod() {
    if (!this._shaderMods.comp) {
      this._shaderMods.comp = this.device.createShaderModule({ label: 'composite', code: compositeWgsl });
    }
    return this._shaderMods.comp;
  }

  _buildVolumetricSpecs() {
    const splatMod = this._getSplatMod();
    const renderMod = this._getRenderMod();
    const compMod = this._getCompMod();
    const posBufferLayout = {
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
    };

    const computeSpecs = {};
    if (!this.clearBrickCountsPipeline) {
      computeSpecs.clearBrickCountsPipeline = {
        label: 'clearBrickCounts',
        layout: this.splatPrepPL,
        compute: { module: splatMod, entryPoint: 'clearBrickCounts' },
      };
      computeSpecs.precomputeBricksPipeline = {
        label: 'precomputeAndCountBricks',
        layout: this.splatPrepPL,
        compute: { module: splatMod, entryPoint: 'precomputeAndCountBricks' },
      };
      computeSpecs.brickScanLocalPipeline = {
        label: 'brickScanLocal',
        layout: this.splatPrepPL,
        compute: { module: splatMod, entryPoint: 'brickScanLocal' },
      };
      computeSpecs.brickScanBlocksPipeline = {
        label: 'brickScanBlocks',
        layout: this.splatPrepPL,
        compute: { module: splatMod, entryPoint: 'brickScanBlocks' },
      };
      computeSpecs.brickScanAddPipeline = {
        label: 'brickScanAddOffsets',
        layout: this.splatPrepPL,
        compute: { module: splatMod, entryPoint: 'brickScanAddOffsets' },
      };
      computeSpecs.fillBrickParticlesPipeline = {
        label: 'fillBrickParticles',
        layout: this.splatPrepPL,
        compute: { module: splatMod, entryPoint: 'fillBrickParticles' },
      };
      computeSpecs.splatBrickGatherPipeline = {
        label: 'splatBrickGather',
        layout: this.splatGatherPL,
        compute: { module: splatMod, entryPoint: 'splatBrickGather' },
      };
    }

    const renderSpecs = {};
    if (!this.raymarchPipeline) {
      renderSpecs.raymarchPipeline = {
        label: 'raymarch',
        layout: this.raymarchPL,
        vertex: { module: renderMod, entryPoint: 'raymarchVS', buffers: [posBufferLayout] },
        fragment: {
          module: renderMod,
          entryPoint: 'raymarchFS',
          targets: [{
            format: this.format,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'front' },
      };
    }
    if (!this.compositePipeline) {
      renderSpecs.compositePipeline = {
        label: 'composite',
        layout: this.compositePL,
        vertex: { module: compMod, entryPoint: 'compositeVS' },
        fragment: {
          module: compMod,
          entryPoint: 'compositeFS',
          targets: [{ format: this.format }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      };
    }
    return { computeSpecs, renderSpecs };
  }

  _buildParticleSpec() {
    if (this.particlePipeline) return {};
    const renderMod = this._getRenderMod();
    return {
      particlePipeline: {
        label: 'particle',
        layout: this.particlePL,
        vertex: {
          module: renderMod,
          entryPoint: 'particleVS',
          buffers: [
            { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] },
            { arrayStride: 12, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x3' }] },
          ],
        },
        fragment: {
          module: renderMod,
          entryPoint: 'particleFS',
          targets: [{ format: this.format }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'back' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      },
    };
  }

  _buildPistonSpec() {
    if (this.pistonTriPipeline) return {};
    const renderMod = this._getRenderMod();
    const posBufferLayout = {
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
    };
    const premulAlphaBlend = {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
    return {
      pistonTriPipeline: {
        label: 'pistonTri',
        layout: this.scenePL,
        vertex: { module: renderMod, entryPoint: 'lineVS', buffers: [posBufferLayout] },
        fragment: {
          module: renderMod,
          entryPoint: 'lineFS',
          targets: [{ format: this.format, blend: premulAlphaBlend }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
      },
    };
  }

  async init(initialRenderMode = 'Volumetric', onProgress) {
    if (this.isReady) return;
    if (this._initPromise) return this._initPromise;

    this._initPromise = (async () => {
      const renderMod = this._getRenderMod();
      const posBufferLayout = {
        arrayStride: 12,
        attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
      };
      const premulAlphaBlend = {
        color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      };

      let computeSpecs = {};
      const renderSpecs = {
        backdropPipeline: {
          label: 'backdrop',
          layout: this.scenePL,
          vertex: { module: renderMod, entryPoint: 'backdropVS', buffers: [posBufferLayout] },
          fragment: {
            module: renderMod,
            entryPoint: 'backdropFS',
            targets: [{ format: this.format, blend: premulAlphaBlend }],
          },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
        },
        linePipeline: {
          label: 'line',
          layout: this.scenePL,
          vertex: { module: renderMod, entryPoint: 'lineVS', buffers: [posBufferLayout] },
          fragment: {
            module: renderMod,
            entryPoint: 'lineFS',
            targets: [{ format: this.format, blend: premulAlphaBlend }],
          },
          primitive: { topology: 'line-list' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
        },
      };

      if (initialRenderMode === 'Volumetric') {
        const vol = this._buildVolumetricSpecs();
        computeSpecs = vol.computeSpecs;
        Object.assign(renderSpecs, vol.renderSpecs);
      } else {
        Object.assign(renderSpecs, this._buildParticleSpec());
      }

      const total = Object.keys(computeSpecs).length + Object.keys(renderSpecs).length;
      let done = 0;
      const tick = () => {
        done += 1;
        if (onProgress) onProgress(done, total);
      };

      const [compiledCompute, compiledRender] = await Promise.all([
        Object.keys(computeSpecs).length > 0
          ? createComputePipelinesAsync(this.device, computeSpecs, tick)
          : Promise.resolve({}),
        createRenderPipelinesAsync(this.device, renderSpecs, tick),
      ]);

      Object.assign(this, compiledCompute, compiledRender);
      this.isReady = true;
    })();

    return this._initPromise;
  }

  async ensureModePipelines(renderMode, waveWall = false) {
    if (!this.isReady && this._initPromise) {
      await this._initPromise;
    }
    const tasks = [];

    if (renderMode === 'Volumetric' && (!this.raymarchPipeline || !this.clearBrickCountsPipeline)) {
      if (!this._modePromises.volumetric) {
        const { computeSpecs, renderSpecs } = this._buildVolumetricSpecs();
        this._modePromises.volumetric = Promise.all([
          Object.keys(computeSpecs).length > 0
            ? createComputePipelinesAsync(this.device, computeSpecs)
            : Promise.resolve({}),
          Object.keys(renderSpecs).length > 0
            ? createRenderPipelinesAsync(this.device, renderSpecs)
            : Promise.resolve({}),
        ])
          .then(([c, r]) => {
            Object.assign(this, c, r);
          })
          .catch((err) => {
            delete this._modePromises.volumetric;
            throw err;
          });
      }
      tasks.push(this._modePromises.volumetric);
    } else if (renderMode !== 'Volumetric' && !this.particlePipeline) {
      if (!this._modePromises.particles) {
        const specs = this._buildParticleSpec();
        this._modePromises.particles = createRenderPipelinesAsync(this.device, specs)
          .then((r) => {
            Object.assign(this, r);
          })
          .catch((err) => {
            delete this._modePromises.particles;
            throw err;
          });
      }
      tasks.push(this._modePromises.particles);
    }

    if (waveWall && !this.pistonTriPipeline) {
      tasks.push(this.ensurePistonPipeline());
    }

    if (tasks.length > 0) {
      await Promise.all(tasks);
    }
  }

  async ensurePistonPipeline() {
    if (this.pistonTriPipeline) return;
    if (!this._modePromises.piston) {
      this._modePromises.piston = createRenderPipelinesAsync(this.device, this._buildPistonSpec())
        .then((r) => {
          Object.assign(this, r);
        })
        .catch((err) => {
          delete this._modePromises.piston;
          throw err;
        });
    }
    return this._modePromises.piston;
  }

  _ensureSplatCapacity(particleCount) {
    const reqParticles = Math.max(4096, particleCount);
    const reqBricks = Math.min(2000000, Math.max(131072, reqParticles * 64));
    let grew = false;
    if (reqParticles > this.maxSplatParticles) {
      this.maxSplatParticles = Math.max(reqParticles, this.maxSplatParticles * 2);
      this.splatDescsBuf?.destroy();
      this.splatDescsBuf = createStorageBuffer(this.device, this.maxSplatParticles * 5 * 16, 0, 'splatDescs');
      grew = true;
    }
    if (reqBricks > this.maxBrickEntries) {
      this.maxBrickEntries = Math.min(2000000, Math.max(reqBricks, this.maxBrickEntries * 2));
      this.brickParticleIdsBuf?.destroy();
      this.brickParticleIdsBuf = createStorageBuffer(this.device, this.maxBrickEntries * 4, 0, 'brickParticleIds');
      grew = true;
    }
    if (grew) {
      this._boundSolverKinematics = null;
      this._splatDirty = true;
    }
  }

  _createVolumeTargets(nx, ny, nz) {
    this.volumeTex?.destroy();
    this.occTex?.destroy();
    this.brickMetaBuf?.destroy();

    this.gridDims = [nx, ny, nz];
    this.occDims = [Math.ceil(nx / 4), Math.ceil(ny / 4), Math.ceil(nz / 4)];
    this.numBricks = this.occDims[0] * this.occDims[1] * this.occDims[2];
    this.offBrickStart = this.numBricks;
    this.offBrickCursor = this.offBrickStart + this.numBricks + 1;
    this.offScanSums = this.offBrickCursor + this.numBricks;

    const d = this.device;
    if (!this.splatDescsBuf) {
      this.splatDescsBuf = createStorageBuffer(d, this.maxSplatParticles * 5 * 16, 0, 'splatDescs');
    }
    if (!this.brickParticleIdsBuf) {
      this.brickParticleIdsBuf = createStorageBuffer(d, this.maxBrickEntries * 4, 0, 'brickParticleIds');
    }
    this.brickMetaBuf = createStorageBuffer(d, (this.offScanSums + 64) * 4, 0, 'brickMeta');

    this.volumeTex = d.createTexture({
      label: 'volumeTex',
      size: { width: nx, height: ny, depthOrArrayLayers: nz },
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.volumeView = this.volumeTex.createView({ dimension: '3d' });

    this.occTex = d.createTexture({
      label: 'occTex',
      size: { width: this.occDims[0], height: this.occDims[1], depthOrArrayLayers: this.occDims[2] },
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.occView = this.occTex.createView({ dimension: '3d' });

    this.splatOutBG1 = d.createBindGroup({
      layout: this.splatOutBGL1,
      entries: [
        { binding: 0, resource: this.volumeView },
        { binding: 1, resource: this.occView },
      ],
    });

    this._boundSolverKinematics = null; // Force rebind of splatBG0
    this._splatDirty = true;
    this._rebuildScreenBindGroups();
  }

  _rebuildScreenBindGroups() {
    if (!this.bgTex || !this.volTex || !this.volumeView || !this.occView) return;
    const d = this.device;

    this.raymarchBG1 = d.createBindGroup({
      layout: this.raymarchBGL,
      entries: [
        { binding: 1, resource: this.volumeView },
        { binding: 2, resource: this.occView },
        { binding: 3, resource: this.bgView },
        { binding: 4, resource: this.linearSampler },
        { binding: 5, resource: this.linearSampler },
      ],
    });

    this.compositeBG = d.createBindGroup({
      layout: this.compositeBGL,
      entries: [
        { binding: 0, resource: this.bgView },
        { binding: 1, resource: this.volView },
        { binding: 2, resource: this.linearSampler },
      ],
    });
  }

  setGridDimensions(nx, ny, nz) {
    if (this.gridDims[0] === nx && this.gridDims[1] === ny && this.gridDims[2] === nz) {
      return;
    }
    this._createVolumeTargets(nx, ny, nz);
  }

  _computeVolSize(width, height, dpr, scaleKey) {
    const scale = RAYMARCH_SCALE_PRESETS[scaleKey] ?? 0.75;
    const effScale = scale < 0 ? dpr : scale;
    return {
      w: Math.max(1, Math.floor(width * effScale)),
      h: Math.max(1, Math.floor(height * effScale)),
    };
  }

  resize(width, height, pixelRatio) {
    this.cssWidth = width;
    this.cssHeight = height;
    this.dpr = pixelRatio;

    const fullW = Math.max(1, Math.floor(width * pixelRatio));
    const fullH = Math.max(1, Math.floor(height * pixelRatio));

    this.depthTex?.destroy();
    this.bgTex?.destroy();

    const d = this.device;
    this.depthTex = d.createTexture({
      label: 'depthTex',
      size: { width: fullW, height: fullH },
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTex.createView();

    this.bgTex = d.createTexture({
      label: 'bgTex',
      size: { width: fullW, height: fullH },
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.bgView = this.bgTex.createView();

    const volSize = this._computeVolSize(width, height, pixelRatio, this.raymarchScaleKey);
    this._resizeVolTarget(volSize.w, volSize.h);
    this._rebuildScreenBindGroups();
  }

  _resizeVolTarget(w, h) {
    if (this.volTex && this.volWidth === w && this.volHeight === h) return;
    this.volTex?.destroy();
    this.volWidth = w;
    this.volHeight = h;
    this.volTex = this.device.createTexture({
      label: 'volTex',
      size: { width: w, height: h },
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.volView = this.volTex.createView();
    this._rebuildScreenBindGroups();
  }

  _ensureSolverBindGroups(solver) {
    if (
      this._boundSolverKinematics === solver.kinematicsBuf &&
      this._boundSolverDeform === solver.deformBuf
    ) {
      return;
    }
    this._boundSolverKinematics = solver.kinematicsBuf;
    this._boundSolverDeform = solver.deformBuf;

    this.splatBG0 = this.device.createBindGroup({
      layout: this.splatBGL0,
      entries: [
        { binding: 0, resource: { buffer: this.splatUniformsBuf } },
        { binding: 1, resource: { buffer: solver.kinematicsBuf } },
        { binding: 2, resource: { buffer: solver.deformBuf } },
        { binding: 3, resource: { buffer: this.splatDescsBuf } },
        { binding: 4, resource: { buffer: this.brickMetaBuf } },
        { binding: 5, resource: { buffer: this.brickParticleIdsBuf } },
      ],
    });

    this.particleBG1 = this.device.createBindGroup({
      layout: this.particleBGL,
      entries: [
        { binding: 0, resource: { buffer: solver.kinematicsBuf } },
      ],
    });
  }

  _drawBackdropAndTank(pass, params, rightWallX) {
    if (params.showBackdrop) {
      pass.setPipeline(this.backdropPipeline);
      pass.setBindGroup(0, this.objBindGroups.floor);
      pass.setVertexBuffer(0, this.floorMesh.buffer);
      pass.draw(this.floorMesh.vertexCount);
    }

    pass.setPipeline(this.linePipeline);
    pass.setBindGroup(0, this.objBindGroups.tank);
    pass.setVertexBuffer(0, this.tankMesh.buffer);
    pass.draw(this.tankMesh.vertexCount);

    const showPiston = params.waveWall || Math.abs(rightWallX - 0.5) > 1e-4;
    if (showPiston) {
      if (this._lastRightWallX !== rightWallX) {
        this._lastRightWallX = rightWallX;
        this._writeObjUniform(this.objBufs.pistonPlane, [0.220, 0.741, 0.973, 0.12], [1, 1, 1], [rightWallX, 0, 0]);
        this._writeObjUniform(this.objBufs.pistonWire, [0.220, 0.741, 0.973, 0.85], [1, 1, 1], [rightWallX, 0, 0]);
        this._writeObjUniform(this.objBufs.pistonGuides, [0.220, 0.741, 0.973, 0.85], [0.5 - rightWallX, 1, 1], [rightWallX, 0, 0]);
      }

      if (this.pistonTriPipeline) {
        pass.setPipeline(this.pistonTriPipeline);
        pass.setBindGroup(0, this.objBindGroups.pistonPlane);
        pass.setVertexBuffer(0, this.pistonPlaneMesh.buffer);
        pass.draw(this.pistonPlaneMesh.vertexCount);
      } else {
        this.ensurePistonPipeline();
      }

      pass.setPipeline(this.linePipeline);
      pass.setBindGroup(0, this.objBindGroups.pistonWire);
      pass.setVertexBuffer(0, this.pistonWireMesh.buffer);
      pass.draw(this.pistonWireMesh.vertexCount);

      pass.setBindGroup(0, this.objBindGroups.pistonGuides);
      pass.setVertexBuffer(0, this.pistonGuidesMesh.buffer);
      pass.draw(this.pistonGuidesMesh.vertexCount);
    }
  }

  render(camera, solver, params) {
    if (!this.isReady) return;
    const isVolumetric = params.renderMode === 'Volumetric';
    if (isVolumetric && (!this.raymarchPipeline || !this.clearBrickCountsPipeline)) {
      this.ensureModePipelines('Volumetric', params.waveWall);
      return;
    }
    if (!isVolumetric && !this.particlePipeline) {
      this.ensureModePipelines('Particles', params.waveWall);
      return;
    }

    const dims = VOLUMETRIC_QUALITY_PRESETS[params.volQuality] || [64, 64, 32];
    if (isVolumetric) {
      this._ensureSplatCapacity(solver.getParticleCount());
      this.setGridDimensions(dims[0], dims[1], dims[2]);
    }

    const scaleKey = params.raymarchScale || '0.75x CSS';
    if (scaleKey !== this.raymarchScaleKey) {
      this.raymarchScaleKey = scaleKey;
      const volSize = this._computeVolSize(this.cssWidth, this.cssHeight, this.dpr, scaleKey);
      this._resizeVolTarget(volSize.w, volSize.h);
    }

    this._ensureSolverBindGroups(solver);

    const minX = -this.bounds.x * 0.5;
    const domainMaxX = solver.getVolumeMaxX();
    const rightWallX = solver.getRightWallX();

    if (this._lastRaymarchDomainMaxX !== domainMaxX) {
      this._lastRaymarchDomainMaxX = domainMaxX;
      const scaleX = (domainMaxX - minX) / this.bounds.x;
      const centerX = 0.5 * (minX + domainMaxX);
      this._writeObjUniform(this.objBufs.raymarch, [1, 1, 1, 1], [scaleX, 1, 1], [centerX, 0, 0]);
    }

    camera.updateMatrixWorld();
    this._viewProjMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);

    const isFullDpr = (RAYMARCH_SCALE_PRESETS[this.raymarchScaleKey] ?? 0.75) < 0;
    const rmW = isFullDpr ? this.bgTex.width : this.volWidth;
    const rmH = isFullDpr ? this.bgTex.height : this.volHeight;

    this.frameCounter = (this.frameCounter + 1) % 64;

    const sf32 = this.sceneF32;
    const su32 = this.sceneU32;
    sf32.set(this._viewProjMat.elements, 0);
    sf32.set(camera.matrixWorldInverse.elements, 16);
    sf32[32] = camera.position.x;
    sf32[33] = camera.position.y;
    sf32[34] = camera.position.z;
    sf32[35] = rightWallX;

    sf32[36] = minX;
    sf32[37] = -this.bounds.y * 0.5;
    sf32[38] = -this.bounds.z * 0.5;
    sf32[39] = params.isoThreshold;

    sf32[40] = domainMaxX;
    sf32[41] = this.bounds.y * 0.5;
    sf32[42] = this.bounds.z * 0.5;
    sf32[43] = params.absorption;

    sf32[44] = this.gridDims[0];
    sf32[45] = this.gridDims[1];
    sf32[46] = this.gridDims[2];
    sf32[47] = params.foamStrength;

    sf32[48] = this.occDims[0];
    sf32[49] = this.occDims[1];
    sf32[50] = this.occDims[2];
    sf32[51] = params.refraction;

    sf32[52] = rmW;
    sf32[53] = rmH;
    sf32[54] = this.frameCounter;
    su32[55] = params.fastNormals !== false ? 1 : 0;

    su32[56] = params.emptySpaceSkip !== false ? 1 : 0;
    sf32[57] = rightWallX;
    su32[58] = solver.nPad;
    su32[59] = 0;

    this.device.queue.writeBuffer(this.sceneUniformsBuf, 0, this.sceneAB);

    const swapView = this.context.getCurrentTexture().createView();
    const encoder = this.device.createCommandEncoder({ label: 'renderFrame' });

    if (!isVolumetric) {
      this._ensureParticleSphereMesh(solver.getSpacing());

      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: swapView,
          clearValue: { r: 0.059, g: 0.067, b: 0.090, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: this.depthView,
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });

      this._drawBackdropAndTank(pass, params, rightWallX);

      pass.setPipeline(this.particlePipeline);
      pass.setBindGroup(0, this.objBindGroups.particles);
      pass.setBindGroup(1, this.particleBG1);
      pass.setVertexBuffer(0, this.spherePosBuf);
      pass.setVertexBuffer(1, this.sphereNormBuf);
      pass.setIndexBuffer(this.sphereIdxBuf, 'uint16');
      pass.drawIndexed(this.sphereIndexCount, solver.getParticleCount());
      pass.end();

      this.device.queue.submit([encoder.finish()]);
      return;
    }

    // Volumetric Mode:
    const simVer = solver.simVersion ?? -1;
    const needSplat =
      this._splatDirty ||
      simVer !== this._lastSimVersion ||
      params.splatScale !== this._lastSplatScale ||
      solver.engineMode !== this._lastEngineMode;

    if (needSplat) {
      this._splatDirty = false;
      this._lastSimVersion = simVer;
      this._lastSplatScale = params.splatScale;
      this._lastEngineMode = solver.engineMode;

      const spF32 = this.splatF32;
      const spU32 = this.splatU32;
      spF32[0] = minX;
      spF32[1] = -this.bounds.y * 0.5;
      spF32[2] = -this.bounds.z * 0.5;
      spF32[3] = params.splatScale;
      spF32[4] = domainMaxX;
      spF32[5] = this.bounds.y * 0.5;
      spF32[6] = this.bounds.z * 0.5;
      spF32[7] = solver.restVolume;
      spU32[8] = this.gridDims[0];
      spU32[9] = this.gridDims[1];
      spU32[10] = this.gridDims[2];
      spU32[11] = solver.getParticleCount();
      spU32[12] = this.occDims[0];
      spU32[13] = this.occDims[1];
      spU32[14] = this.occDims[2];
      spU32[15] = solver.nPad;
      spF32[16] = solver.hbar;
      spU32[17] = solver.engineMode === ENGINE_MODE.ADAPTIVE_MLS ? 1 : 0;
      spU32[18] = this.numBricks;
      spU32[19] = this.maxBrickEntries;
      spU32[20] = this.offBrickStart;
      spU32[21] = this.offBrickCursor;
      spU32[22] = this.offScanSums;
      spU32[23] = 0;
      this.device.queue.writeBuffer(this.splatUniformsBuf, 0, this.splatAB);

      const cPass = encoder.beginComputePass({ label: 'brickSplatAndOccupancy' });
      cPass.setBindGroup(0, this.splatBG0);

      cPass.setPipeline(this.clearBrickCountsPipeline);
      cPass.dispatchWorkgroups(Math.ceil(this.numBricks / 256));

      const wgParticles = Math.ceil(solver.getParticleCount() / 256);
      cPass.setPipeline(this.precomputeBricksPipeline);
      cPass.dispatchWorkgroups(wgParticles);

      const scanBlocks = Math.max(1, Math.ceil(this.numBricks / 512));
      cPass.setPipeline(this.brickScanLocalPipeline);
      cPass.dispatchWorkgroups(scanBlocks);

      cPass.setPipeline(this.brickScanBlocksPipeline);
      cPass.dispatchWorkgroups(1);

      if (scanBlocks > 1) {
        cPass.setPipeline(this.brickScanAddPipeline);
        cPass.dispatchWorkgroups(scanBlocks);
      }

      cPass.setPipeline(this.fillBrickParticlesPipeline);
      cPass.dispatchWorkgroups(wgParticles);

      cPass.setPipeline(this.splatBrickGatherPipeline);
      cPass.setBindGroup(1, this.splatOutBG1);
      cPass.dispatchWorkgroups(this.occDims[0], this.occDims[1], this.occDims[2]);
      cPass.end();
    }

    // Render Pass 1: Backdrop + Tank + Piston into full-DPR bgTex
    {
      const bgPass = encoder.beginRenderPass({
        colorAttachments: [{
          view: this.bgView,
          clearValue: { r: 0.059, g: 0.067, b: 0.090, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: this.depthView,
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      this._drawBackdropAndTank(bgPass, params, rightWallX);
      bgPass.end();
    }

    // Render Pass 2: Scaled raymarch into volTex
    {
      const rmPass = encoder.beginRenderPass({
        colorAttachments: [{
          view: this.volView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      rmPass.setPipeline(this.raymarchPipeline);
      rmPass.setBindGroup(0, this.objBindGroups.raymarch);
      rmPass.setBindGroup(1, this.raymarchBG1);
      rmPass.setVertexBuffer(0, this.raymarchBoxMesh.buffer);
      rmPass.draw(this.raymarchBoxMesh.vertexCount);
      rmPass.end();
    }

    // Render Pass 3: Composite volTex over full-DPR crisp bgTex to swapchain
    {
      const compPass = encoder.beginRenderPass({
        colorAttachments: [{
          view: swapView,
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      compPass.setPipeline(this.compositePipeline);
      compPass.setBindGroup(0, this.compositeBG);
      compPass.draw(3);
      compPass.end();
    }

    this.device.queue.submit([encoder.finish()]);
  }

  dispose() {
    this.sceneUniformsBuf?.destroy();
    this.splatUniformsBuf?.destroy();
    this.splatDescsBuf?.destroy();
    this.brickMetaBuf?.destroy();
    this.brickParticleIdsBuf?.destroy();
    this.volumeTex?.destroy();
    this.occTex?.destroy();
    this.depthTex?.destroy();
    this.bgTex?.destroy();
    this.volTex?.destroy();
    this.floorMesh?.buffer?.destroy();
    this.tankMesh?.buffer?.destroy();
    this.raymarchBoxMesh?.buffer?.destroy();
    this.pistonPlaneMesh?.buffer?.destroy();
    this.pistonWireMesh?.buffer?.destroy();
    this.pistonGuidesMesh?.buffer?.destroy();
    this.spherePosBuf?.destroy();
    this.sphereNormBuf?.destroy();
    this.sphereIdxBuf?.destroy();
    for (const buf of Object.values(this.objBufs)) {
      buf.destroy();
    }
  }
}
