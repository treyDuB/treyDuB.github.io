import * as THREE from 'three';
import {
  createBufferWithData,
  createComputePipelinesAsync,
  createRenderPipelinesAsync,
  createShaderModule,
  createUniformBuffer,
} from './WebGPUContext.js';
import clothRenderWgsl from './wgsl/clothRender.wgsl?raw';

const SHADOW_MAP_SIZE = 1024;
const MSAA_SAMPLES = 4;

function buildBoxGeometryData() {
  // Unit box centered at 0 in [-0.5, 0.5]^3 with normals
  const faces = [
    // +Z
    { n: [0, 0, 1], c: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]] },
    // -Z
    { n: [0, 0, -1], c: [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]] },
    // +X
    { n: [1, 0, 0], c: [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]] },
    // -X
    { n: [-1, 0, 0], c: [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]] },
    // +Y
    { n: [0, 1, 0], c: [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]] },
    // -Y
    { n: [0, -1, 0], c: [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]] },
  ];
  const verts = [];
  const shadowVerts = [];
  for (const f of faces) {
    const tri = [0, 1, 2, 0, 2, 3];
    for (const i of tri) {
      verts.push(f.c[i][0], f.c[i][1], f.c[i][2], f.n[0], f.n[1], f.n[2]);
      shadowVerts.push(f.c[i][0], f.c[i][1], f.c[i][2]);
    }
  }
  const edgePts = [
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5],
    [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5], [-0.5, -0.5, 0.5], [-0.5, -0.5, -0.5],
    [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5],
    [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5],
    [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5],
  ];
  const edges = new Float32Array(edgePts.length * 3);
  for (let i = 0; i < edgePts.length; i++) {
    edges[i * 3 + 0] = edgePts[i][0];
    edges[i * 3 + 1] = edgePts[i][1];
    edges[i * 3 + 2] = edgePts[i][2];
  }
  return {
    vertices: new Float32Array(verts),
    shadowVertices: new Float32Array(shadowVerts),
    edges,
    vertexCount: 36,
    edgeVertexCount: 24,
  };
}

function buildSphereVertices(latSeg = 8, lonSeg = 12) {
  const verts = [];
  for (let i = 0; i < latSeg; i++) {
    const t0 = (i / latSeg) * Math.PI;
    const t1 = ((i + 1) / latSeg) * Math.PI;
    for (let j = 0; j < lonSeg; j++) {
      const p0 = (j / lonSeg) * Math.PI * 2;
      const p1 = ((j + 1) / lonSeg) * Math.PI * 2;
      const pt = (t, p) => [
        Math.sin(t) * Math.cos(p),
        Math.cos(t),
        Math.sin(t) * Math.sin(p),
      ];
      const a = pt(t0, p0);
      const b = pt(t1, p0);
      const c = pt(t1, p1);
      const d = pt(t0, p1);
      verts.push(...a, ...b, ...c, ...a, ...c, ...d);
    }
  }
  return { data: new Float32Array(verts), count: verts.length / 3 };
}

const NORMALS_CS_WGSL = /* wgsl */ `
struct NormalUniforms {
    viewProj: mat4x4<f32>,
    lightViewProj: mat4x4<f32>,
    cameraPos: vec4<f32>,
    floorParams: vec4<f32>,
    cubeCenter: vec4<f32>,
    cubeHalf: vec4<f32>,
    counts: vec4<u32>,
};
@group(0) @binding(0) var<uniform> u: NormalUniforms;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> normals: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> faceIndices: array<u32>;
@group(0) @binding(4) var<storage, read> vertTriOffsets: array<u32>;
@group(0) @binding(5) var<storage, read> vertTriItems: array<u32>;

@compute @workgroup_size(256)
fn computeVertexNormals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= u.counts.x) { return; }
    let begin = vertTriOffsets[v];
    let end = vertTriOffsets[v + 1u];
    var sumN = vec3<f32>(0.0, 0.0, 0.0);
    for (var k = begin; k < end; k = k + 1u) {
        let triIdx = vertTriItems[k * 2u];
        let i0 = faceIndices[triIdx * 3u + 0u];
        let i1 = faceIndices[triIdx * 3u + 1u];
        let i2 = faceIndices[triIdx * 3u + 2u];
        sumN += cross(positions[i1].xyz - positions[i0].xyz, positions[i2].xyz - positions[i0].xyz);
    }
    let lenSq = dot(sumN, sumN);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), sumN * inverseSqrt(lenSq), lenSq > 1e-16);
    normals[v] = vec4<f32>(n, 0.0);
}
`;

export class WebGPUClothRenderer {
  constructor(gpuCtx, options = {}) {
    this.gpuCtx = gpuCtx;
    this.device = gpuCtx.device;
    this.context = gpuCtx.context;
    this.format = gpuCtx.format;

    this.displayOpts = {
      showWireframe: options.showWireframe ?? false,
      flatShading: options.flatShading ?? false,
      useProlonged: options.useProlonged ?? false,
      showPinned: options.showPinned ?? true,
      showTarget: options.showTarget ?? true,
      showBackdrop: options.showBackdrop ?? true,
    };

    this.width = 1;
    this.height = 1;
    this.msaaTex = null;
    this.msaaView = null;
    this.depthTex = null;
    this.depthView = null;
    this.renderCount = 0;

    this._drawBgCache = new WeakMap();
    this._normalsBgCache = new WeakMap();
    this._bg1Cache = new WeakMap();
    this._lastSimVersion = -1;
    this._lastMeshPosBuf = null;
    this._lastCubeEnabled = null;

    this.uniformBuf = createUniformBuffer(this.device, 208, 'clothRenderUniforms');
    this.uniformAB = new ArrayBuffer(208);
    this.uniformF32 = new Float32Array(this.uniformAB);
    this.uniformU32 = new Uint32Array(this.uniformAB);

    this._viewProj = new THREE.Matrix4();
    this._lightViewProj = new THREE.Matrix4();
    this.isReady = false;
    this._initPromise = null;
    this._setupLightMatrix();
    this._initResources();
    this._initLayouts();
  }

  _setupLightMatrix() {
    const lightCam = new THREE.OrthographicCamera(-2.0, 2.0, 2.5, -1.5, 0.5, 12.0);
    lightCam.position.set(2.5, 4.0, 3.0);
    lightCam.lookAt(0, 0, 0);
    lightCam.updateMatrixWorld();
    lightCam.updateProjectionMatrix();
    this._lightViewProj.multiplyMatrices(lightCam.projectionMatrix, lightCam.matrixWorldInverse);
  }

  _initResources() {
    const d = this.device;

    this.shadowTex = d.createTexture({
      label: 'clothShadowDepth',
      size: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowView = this.shadowTex.createView();
    this.shadowSampler = d.createSampler({
      compare: 'less-equal',
      magFilter: 'linear',
      minFilter: 'linear',
    });

    // Floor unit quad [-0.5, 0.5] in XZ
    const floorVerts = new Float32Array([
      -0.5, 0, -0.5, 0.5, 0, -0.5, 0.5, 0, 0.5,
      -0.5, 0, -0.5, 0.5, 0, 0.5, -0.5, 0, 0.5,
    ]);
    this.floorVertBuf = createBufferWithData(d, floorVerts, GPUBufferUsage.VERTEX, 'floorVerts');

    const box = buildBoxGeometryData();
    this.boxVertCount = box.vertexCount;
    this.boxEdgeVertCount = box.edgeVertexCount;
    this.boxVertBuf = createBufferWithData(d, box.vertices, GPUBufferUsage.VERTEX, 'cubeVerts');
    this.boxShadowBuf = createBufferWithData(d, box.shadowVertices, GPUBufferUsage.VERTEX, 'cubeShadowVerts');
    this.boxEdgeBuf = createBufferWithData(d, box.edges, GPUBufferUsage.VERTEX, 'cubeEdgeVerts');

    const sphere = buildSphereVertices(8, 12);
    this.sphereVertCount = sphere.count;
    this.sphereVertBuf = createBufferWithData(d, sphere.data, GPUBufferUsage.VERTEX, 'sphereVerts');
  }

  _initLayouts() {
    const d = this.device;

    this.bg0Layout = d.createBindGroupLayout({
      label: 'clothRenderBG0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    // Separate vertex-safe layout for render passes since compute storage binding(2) is read_write
    this.renderBg0Layout = d.createBindGroupLayout({
      label: 'clothRenderDrawBG0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.bg1Layout = d.createBindGroupLayout({
      label: 'clothRenderBG1',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.csLayout = d.createPipelineLayout({ bindGroupLayouts: [this.bg0Layout] });
    this.shadowLayout = d.createPipelineLayout({ bindGroupLayouts: [this.renderBg0Layout] });
    this.renderLayout = d.createPipelineLayout({ bindGroupLayouts: [this.renderBg0Layout, this.bg1Layout] });
  }

  async initPipelines(onProgress) {
    if (this.isReady) return;
    if (this._initPromise) return this._initPromise;

    this._initPromise = (async () => {
      const d = this.device;
      const csModule = createShaderModule(d, '', NORMALS_CS_WGSL, 'clothNormalsCS');
      const module = createShaderModule(d, '', clothRenderWgsl, 'clothRender');

      const blendAlpha = {
        color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      };
      const sphereVertexLayout = [{
        arrayStride: 12,
        attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
      }];

      const computeSpecs = {
        normalsPipeline: {
          label: 'computeVertexNormals',
          layout: this.csLayout,
          compute: { module: csModule, entryPoint: 'computeVertexNormals' },
        },
      };

      const renderSpecs = {
        shadowClothPipeline: {
          label: 'shadowCloth',
          layout: this.shadowLayout,
          vertex: { module, entryPoint: 'shadowClothVS' },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
          depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
        },
        shadowBoxPipeline: {
          label: 'shadowBox',
          layout: this.shadowLayout,
          vertex: {
            module,
            entryPoint: 'shadowBoxVS',
            buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
          },
          primitive: { topology: 'triangle-list', cullMode: 'back' },
          depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
        },
        clothPipeline: {
          label: 'clothLit',
          layout: this.renderLayout,
          vertex: { module, entryPoint: 'clothVS' },
          fragment: { module, entryPoint: 'clothFS', targets: [{ format: this.format }] },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
          multisample: { count: MSAA_SAMPLES },
        },
        wirePipeline: {
          label: 'clothWire',
          layout: this.renderLayout,
          vertex: { module, entryPoint: 'wireVS' },
          fragment: { module, entryPoint: 'wireFS', targets: [{ format: this.format, blend: blendAlpha }] },
          primitive: { topology: 'line-list' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
          multisample: { count: MSAA_SAMPLES },
        },
        floorPipeline: {
          label: 'clothFloor',
          layout: this.renderLayout,
          vertex: {
            module,
            entryPoint: 'floorVS',
            buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
          },
          fragment: { module, entryPoint: 'floorFS', targets: [{ format: this.format, blend: blendAlpha }] },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
          multisample: { count: MSAA_SAMPLES },
        },
        boxPipeline: {
          label: 'cubeCollider',
          layout: this.renderLayout,
          vertex: {
            module,
            entryPoint: 'boxVS',
            buffers: [{
              arrayStride: 24,
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x3' },
                { shaderLocation: 1, offset: 12, format: 'float32x3' },
              ],
            }],
          },
          fragment: { module, entryPoint: 'boxFS', targets: [{ format: this.format }] },
          primitive: { topology: 'triangle-list', cullMode: 'back' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
          multisample: { count: MSAA_SAMPLES },
        },
        boxEdgePipeline: {
          label: 'cubeColliderEdges',
          layout: this.renderLayout,
          vertex: {
            module,
            entryPoint: 'boxEdgeVS',
            buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
          },
          fragment: { module, entryPoint: 'boxEdgeFS', targets: [{ format: this.format, blend: blendAlpha }] },
          primitive: { topology: 'line-list' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
          multisample: { count: MSAA_SAMPLES },
        },
        pinPipeline: {
          label: 'pinSpheres',
          layout: this.renderLayout,
          vertex: { module, entryPoint: 'pinSphereVS', buffers: sphereVertexLayout },
          fragment: { module, entryPoint: 'pinSphereFS', targets: [{ format: this.format }] },
          primitive: { topology: 'triangle-list', cullMode: 'back' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
          multisample: { count: MSAA_SAMPLES },
        },
        targetPipeline: {
          label: 'targetSpheres',
          layout: this.renderLayout,
          vertex: { module, entryPoint: 'targetSphereVS', buffers: sphereVertexLayout },
          fragment: { module, entryPoint: 'targetSphereFS', targets: [{ format: this.format }] },
          primitive: { topology: 'triangle-list', cullMode: 'back' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
          multisample: { count: MSAA_SAMPLES },
        },
      };

      const total = Object.keys(computeSpecs).length + Object.keys(renderSpecs).length;
      let done = 0;
      const tick = () => {
        done += 1;
        if (onProgress) onProgress(done, total);
      };

      const [compiledCompute, compiledRender] = await Promise.all([
        createComputePipelinesAsync(d, computeSpecs, tick),
        createRenderPipelinesAsync(d, renderSpecs, tick),
      ]);
      Object.assign(this, compiledCompute, compiledRender);
      this.isReady = true;
    })();

    return this._initPromise;
  }

  resize(cssWidth, cssHeight, dpr = 1) {
    const w = Math.max(1, Math.floor(cssWidth * dpr));
    const h = Math.max(1, Math.floor(cssHeight * dpr));
    if (w === this.width && h === this.height && this.msaaTex) return;
    this.width = w;
    this.height = h;

    if (this.msaaTex) this.msaaTex.destroy();
    if (this.depthTex) this.depthTex.destroy();

    this.msaaTex = this.device.createTexture({
      label: 'clothMSAA',
      size: [w, h, 1],
      format: this.format,
      sampleCount: MSAA_SAMPLES,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.msaaView = this.msaaTex.createView();
    this.depthTex = this.device.createTexture({
      label: 'clothDepth',
      size: [w, h, 1],
      format: 'depth24plus',
      sampleCount: MSAA_SAMPLES,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTex.createView();
  }

  setDisplayOptions(opts) {
    Object.assign(this.displayOpts, opts);
  }

  render(camera, solver) {
    if (!this.isReady) return;
    const viewData = solver?.getRenderResources(this.displayOpts.useProlonged);
    if (!viewData) return;

    camera.updateMatrixWorld();
    this._viewProj.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);

    const f32 = this.uniformF32;
    const u32 = this.uniformU32;
    f32.set(this._viewProj.elements, 0);
    f32.set(this._lightViewProj.elements, 16);

    f32[32] = camera.position.x;
    f32[33] = camera.position.y;
    f32[34] = camera.position.z;
    f32[35] = this.displayOpts.flatShading ? 1.0 : 0.0;

    f32[36] = viewData.floorY;
    f32[37] = this.displayOpts.showBackdrop ? 1.0 : 0.0;
    f32[38] = this.displayOpts.showPinned ? 1.0 : 0.0;
    f32[39] = this.displayOpts.showTarget ? 1.0 : 0.0;

    f32[40] = viewData.cubeCenter[0];
    f32[41] = viewData.cubeCenter[1];
    f32[42] = viewData.cubeCenter[2];
    f32[43] = viewData.cubeEnabled ? 1.0 : 0.0;

    f32[44] = viewData.cubeHalf[0];
    f32[45] = viewData.cubeHalf[1];
    f32[46] = viewData.cubeHalf[2];
    f32[47] = this.displayOpts.showWireframe ? 1.0 : 0.0;

    u32[48] = viewData.meshNumVerts;
    u32[49] = viewData.numPinned;
    u32[50] = viewData.numTargets;
    u32[51] = 0;

    this.device.queue.writeBuffer(this.uniformBuf, 0, this.uniformAB);

    const getDrawBg0 = (posBuf, normalBuf) => {
      const cached = this._drawBgCache.get(posBuf);
      if (cached && cached.normalBuf === normalBuf) return cached.bg;
      const bg = this.device.createBindGroup({
        layout: this.renderBg0Layout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: posBuf } },
          { binding: 2, resource: { buffer: normalBuf } },
        ],
      });
      this._drawBgCache.set(posBuf, { normalBuf, bg });
      return bg;
    };

    const clothDrawBg0 = getDrawBg0(viewData.meshPosBuf, viewData.meshNormalBuf);

    let clothNormalsBg0 = this._normalsBgCache.get(viewData.meshPosBuf);
    if (
      !clothNormalsBg0 ||
      clothNormalsBg0.normalBuf !== viewData.meshNormalBuf ||
      clothNormalsBg0.faceBuf !== viewData.meshFaceIndexBuf ||
      clothNormalsBg0.offBuf !== viewData.meshVertTriOffsetsBuf ||
      clothNormalsBg0.itemsBuf !== viewData.meshVertTriItemsBuf
    ) {
      clothNormalsBg0 = {
        normalBuf: viewData.meshNormalBuf,
        faceBuf: viewData.meshFaceIndexBuf,
        offBuf: viewData.meshVertTriOffsetsBuf,
        itemsBuf: viewData.meshVertTriItemsBuf,
        bg: this.device.createBindGroup({
          layout: this.bg0Layout,
          entries: [
            { binding: 0, resource: { buffer: this.uniformBuf } },
            { binding: 1, resource: { buffer: viewData.meshPosBuf } },
            { binding: 2, resource: { buffer: viewData.meshNormalBuf } },
            { binding: 3, resource: { buffer: viewData.meshFaceIndexBuf } },
            { binding: 4, resource: { buffer: viewData.meshVertTriOffsetsBuf } },
            { binding: 5, resource: { buffer: viewData.meshVertTriItemsBuf } },
          ],
        }),
      };
      this._normalsBgCache.set(viewData.meshPosBuf, clothNormalsBg0);
    }

    const wireDrawBg0 =
      viewData.wirePosBuf === viewData.meshPosBuf
        ? clothDrawBg0
        : getDrawBg0(viewData.wirePosBuf, viewData.wireNormalBuf);

    let cachedBg1 = this._bg1Cache.get(viewData.pinnedIndexBuf);
    if (!cachedBg1 || cachedBg1.targetPosBuf !== viewData.targetPosBuf) {
      cachedBg1 = {
        targetPosBuf: viewData.targetPosBuf,
        bg: this.device.createBindGroup({
          layout: this.bg1Layout,
          entries: [
            { binding: 0, resource: this.shadowView },
            { binding: 1, resource: this.shadowSampler },
            { binding: 2, resource: { buffer: viewData.pinnedIndexBuf } },
            { binding: 3, resource: { buffer: viewData.targetPosBuf } },
          ],
        }),
      };
      this._bg1Cache.set(viewData.pinnedIndexBuf, cachedBg1);
    }
    const bg1 = cachedBg1.bg;

    const pinDrawBg0 =
      viewData.finePosBuf === viewData.meshPosBuf
        ? clothDrawBg0
        : getDrawBg0(viewData.finePosBuf, viewData.fineNormalBuf);

    const simVersion = viewData.simVersion ?? -1;
    const needsPreRender =
      simVersion < 0 ||
      simVersion !== this._lastSimVersion ||
      viewData.meshPosBuf !== this._lastMeshPosBuf ||
      viewData.cubeEnabled !== this._lastCubeEnabled;

    const encoder = this.device.createCommandEncoder({ label: 'clothRenderFrame' });

    if (needsPreRender) {
      // Compute smooth normals on GPU
      const csPass = encoder.beginComputePass();
      csPass.setBindGroup(0, clothNormalsBg0.bg);
      csPass.setPipeline(this.normalsPipeline);
      csPass.dispatchWorkgroups(Math.max(1, Math.ceil(viewData.meshNumVerts / 256)));
      csPass.end();

      // Shadow depth pass
      const shadowPass = encoder.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.shadowView,
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      shadowPass.setBindGroup(0, clothDrawBg0);
      shadowPass.setPipeline(this.shadowClothPipeline);
      shadowPass.setIndexBuffer(viewData.meshFaceIndexBuf, 'uint32');
      shadowPass.drawIndexed(viewData.meshFaceIndexCount);

      if (viewData.cubeEnabled) {
        shadowPass.setPipeline(this.shadowBoxPipeline);
        shadowPass.setVertexBuffer(0, this.boxShadowBuf);
        shadowPass.draw(this.boxVertCount);
      }
      shadowPass.end();

      this._lastSimVersion = simVersion;
      this._lastMeshPosBuf = viewData.meshPosBuf;
      this._lastCubeEnabled = viewData.cubeEnabled;
    }

    // Main MSAA render pass
    const swapView = this.context.getCurrentTexture().createView();
    const renderPass = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.msaaView || this.msaaTex.createView(),
        resolveTarget: swapView,
        clearValue: { r: 15 / 255, g: 17 / 255, b: 23 / 255, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'discard',
      }],
      depthStencilAttachment: {
        view: this.depthView || this.depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    });

    renderPass.setBindGroup(1, bg1);

    if (this.displayOpts.showBackdrop) {
      renderPass.setBindGroup(0, clothDrawBg0);
      renderPass.setPipeline(this.floorPipeline);
      renderPass.setVertexBuffer(0, this.floorVertBuf);
      renderPass.draw(6);
    }

    if (viewData.cubeEnabled) {
      renderPass.setBindGroup(0, clothDrawBg0);
      renderPass.setPipeline(this.boxPipeline);
      renderPass.setVertexBuffer(0, this.boxVertBuf);
      renderPass.draw(this.boxVertCount);

      renderPass.setPipeline(this.boxEdgePipeline);
      renderPass.setVertexBuffer(0, this.boxEdgeBuf);
      renderPass.draw(this.boxEdgeVertCount);
    }

    // Lit cloth mesh
    renderPass.setBindGroup(0, clothDrawBg0);
    renderPass.setPipeline(this.clothPipeline);
    renderPass.setIndexBuffer(viewData.meshFaceIndexBuf, 'uint32');
    renderPass.drawIndexed(viewData.meshFaceIndexCount);

    // Wireframe overlay
    if (this.displayOpts.showWireframe && viewData.wireEdgeIndexCount > 0) {
      renderPass.setBindGroup(0, wireDrawBg0);
      renderPass.setPipeline(this.wirePipeline);
      renderPass.setIndexBuffer(viewData.wireEdgeIndexBuf, 'uint32');
      renderPass.drawIndexed(viewData.wireEdgeIndexCount);
    }

    // Pinned vertices
    if (this.displayOpts.showPinned && viewData.numPinned > 0) {
      renderPass.setBindGroup(0, pinDrawBg0);
      renderPass.setPipeline(this.pinPipeline);
      renderPass.setVertexBuffer(0, this.sphereVertBuf);
      renderPass.draw(this.sphereVertCount, viewData.numPinned);
    }

    // Target pose markers
    if (this.displayOpts.showTarget && viewData.numTargets > 0) {
      renderPass.setBindGroup(0, clothDrawBg0);
      renderPass.setPipeline(this.targetPipeline);
      renderPass.setVertexBuffer(0, this.sphereVertBuf);
      renderPass.draw(this.sphereVertCount, viewData.numTargets);
    }

    renderPass.end();
    this.device.queue.submit([encoder.finish()]);
    this.renderCount += 1;
  }

  dispose() {
    if (this.msaaTex) this.msaaTex.destroy();
    if (this.depthTex) this.depthTex.destroy();
    this.shadowTex.destroy();
    this.uniformBuf.destroy();
    this.floorVertBuf.destroy();
    this.boxVertBuf.destroy();
    this.boxShadowBuf.destroy();
    this.boxEdgeBuf.destroy();
    this.sphereVertBuf.destroy();
  }
}
