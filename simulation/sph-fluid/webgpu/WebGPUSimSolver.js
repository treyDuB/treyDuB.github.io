import {
  createComputePipelinesAsync,
  createShaderModule,
  createStorageBuffer,
  createUniformBuffer,
} from './WebGPUContext.js';
import commonCoreWgsl from './wgsl/commonCore.wgsl?raw';
import commonMatrixWgsl from './wgsl/commonMatrix.wgsl?raw';
import spatialHashWgsl from './wgsl/spatialHash.wgsl?raw';
import neighborCommonWgsl from './wgsl/neighborCommon.wgsl?raw';
import neighborAdaptiveWgsl from './wgsl/neighborAdaptive.wgsl?raw';
import neighborImplicitWgsl from './wgsl/neighborImplicit.wgsl?raw';
import solverEnergyWgsl from './wgsl/solverEnergy.wgsl?raw';
import solverPcgWgsl from './wgsl/solverPcg.wgsl?raw';
import postStepMainWgsl from './wgsl/postStepMain.wgsl?raw';
import mouseForceWgsl from './wgsl/mouseForce.wgsl?raw';

export const ENGINE_MODE = {
  IMPLICIT: 0,
  FIXED_MLS: 1,
  ADAPTIVE_MLS: 2,
};

export const PARTICLE_PRESETS = {
  '1k (10×10×10)': { spacing: 0.05 },
  '8k (20×20×20)': { spacing: 0.025 },
  '15.6k (25×25×25)': { spacing: 0.02 },
  '32.8k (32×32×32)': { spacing: 0.015625 },
};

const MAX_AVG_DEG = 80;
const MAX_SCAN_BLOCKS = 512;
const WG_SIZE = 256;
const SCAN_BLOCK_ELEMS = 512;

export class WaveWallState {
  constructor() {
    this.enabled = false;
    this.frequency = 1.0;
    this.distance = 0.4;
    this.phase = 0.0;
    this.rightBoundX = 0.5;
    this.rightWallVelX = 0.0;
  }

  reset(boundsHalfX) {
    this.phase = 0.0;
    this.rightBoundX = boundsHalfX;
    this.rightWallVelX = 0.0;
  }

  setParams(enabled, frequency, distance) {
    this.enabled = !!enabled;
    this.frequency = Math.min(5.0, Math.max(0.05, frequency));
    this.distance = Math.min(0.6, Math.max(0.0, distance));
  }

  getVolumeMaxX(boundsHalfX) {
    if (this.enabled || this.phase > 0.0) {
      return boundsHalfX + 0.5 * this.distance;
    }
    return Math.max(boundsHalfX, this.rightBoundX);
  }

  advance(dt, boundsHalfX) {
    const halfAmp = 0.5 * this.distance;
    if (this.enabled) {
      if (halfAmp <= 1e-6 || this.frequency <= 0.0) {
        this.rightWallVelX = 0.0;
        this.rightBoundX = boundsHalfX;
        return;
      }
      this.phase = (this.phase + 2.0 * Math.PI * this.frequency * dt) % (2.0 * Math.PI);
      const nextRightX = boundsHalfX + halfAmp * Math.sin(this.phase);
      this.rightWallVelX = dt > 0.0 ? (nextRightX - this.rightBoundX) / dt : 0.0;
      this.rightBoundX = nextRightX;
      return;
    }

    if (this.phase <= 0.0) {
      this.rightBoundX = boundsHalfX;
      this.rightWallVelX = 0.0;
      return;
    }

    const targetPhase = this.phase < Math.PI ? Math.PI : 2.0 * Math.PI;
    const retFreq = Math.max(this.frequency, 0.25);
    const nextPhase = this.phase + 2.0 * Math.PI * retFreq * dt;
    if (nextPhase >= targetPhase) {
      this.phase = 0.0;
      this.rightWallVelX = dt > 0.0 ? (boundsHalfX - this.rightBoundX) / dt : 0.0;
      this.rightBoundX = boundsHalfX;
    } else {
      this.phase = nextPhase;
      const nextRightX = boundsHalfX + halfAmp * Math.sin(this.phase);
      this.rightWallVelX = dt > 0.0 ? (nextRightX - this.rightBoundX) / dt : 0.0;
      this.rightBoundX = nextRightX;
    }
  }
}

export class WebGPUSimSolver {
  constructor(gpuCtx, options = {}) {
    this.gpuCtx = gpuCtx;
    this.device = gpuCtx.device;
    this.hasTimestampQuery = gpuCtx.hasTimestampQuery;

    // Tank & physics constants
    this.boundsHalfX = 0.5;
    this.boundsHalfY = 0.5;
    this.boundsHalfZ = 0.25;
    this.restDensity = 1000.0;
    this.gravityY = -9.81;
    this.kI = 300000.0;
    this.viscosity = 0.0001;
    this.kRep = 50000.0;
    this.baseWallKappa = 1.0;
    this.deformRelaxation = 0.08;
    this.kNeighbors = 12;
    this.engineMode = ENGINE_MODE.ADAPTIVE_MLS;
    this.splatScale = 1.35;

    this.waveWall = new WaveWallState();

    this.numParticles = 0;
    this.nPad = 0;
    this.spacing = 0.05;
    this.restVolume = 0.0;
    this.mass = 0.0;
    this.hbar = 0.1;
    this.hMin = 0.06;
    this.hMax = 0.14;
    this.wallDHat = 0.024;
    this.wallKappa = 1.0;
    this.repDHat = 0.04;

    this.maxCells = 65536;
    this.maxEdges = 0;
    this.numWorkgroups = 1;
    this.maxWorkgroups = 256;

    // Buffers
    this.simParamsBuf = createUniformBuffer(this.device, 224, 'simParams');
    this.scanCellsUniformBuf = createUniformBuffer(this.device, 32, 'scanCellsUniform');
    this.scanDegUniformBuf = createUniformBuffer(this.device, 32, 'scanDegUniform');
    this.evalModePosGradBuf = createUniformBuffer(this.device, 16, 'evalModePosGrad');
    this.evalModePosNoGradBuf = createUniformBuffer(this.device, 16, 'evalModePosNoGrad');
    this.evalModeTrialNoGradBuf = createUniformBuffer(this.device, 16, 'evalModeTrialNoGrad');

    // Write static eval mode uniforms:
    // (computeGrad, isTrial, energyTarget, guardKind)
    this.device.queue.writeBuffer(this.evalModePosGradBuf, 0, new Uint32Array([1, 0, 0, 1]));
    this.device.queue.writeBuffer(this.evalModePosNoGradBuf, 0, new Uint32Array([0, 0, 0, 0]));
    this.device.queue.writeBuffer(this.evalModeTrialNoGradBuf, 0, new Uint32Array([0, 1, 1, 2]));

    this.simStateBuf = createStorageBuffer(this.device, 128, 0, 'simState');
    this.indirectTransposeBuf = this.device.createBuffer({
      label: 'indirectTranspose',
      size: 16,
      usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });
    this.kinematicsBuf = null;
    this.deformBuf = null;
    this.solverVecBuf = null;
    this.csrMetaBuf = null;
    this.adjIdsBuf = null;
    this.edgeDBuf = null;
    this.edgeViscBuf = null;
    this.simVersion = 0;

    // CPU backing views for Uniform uploads
    this.simParamsAB = new ArrayBuffer(224);
    this.simParamsU32 = new Uint32Array(this.simParamsAB);
    this.simParamsF32 = new Float32Array(this.simParamsAB);
    this.scanCellsU32 = new Uint32Array(8);
    this.scanDegU32 = new Uint32Array(8);
    this._lastScanCellsTotal = -1;
    this._lastScanDegCount = -1;

    // GPU Timing
    this.lastSimMs = 0;
    this._timingPending = false;
    if (this.hasTimestampQuery) {
      this.tsQuerySet = this.device.createQuerySet({ type: 'timestamp', count: 2 });
      this.tsResolveBuf = this.device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.tsReadBuf = this.device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    }

    this.pipelines = {};
    this._shaderMods = {};
    this._enginePromises = {};
    this._mouseForcePromise = null;
    this._initPromise = null;
    this.isReady = false;
    this._engineSwitching = false;

    this._initLayouts();
    this.setParticlePreset(options.presetKey || '1k (10×10×10)');
  }

  _initLayouts() {
    const d = this.device;

    const storageEntry = (binding, type = 'storage') => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type },
    });
    const uniformEntry = (binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type: 'uniform' },
    });

    this.spatialBGL = d.createBindGroupLayout({
      entries: [
        uniformEntry(0),
        storageEntry(1),
        storageEntry(2),
        storageEntry(3),
        storageEntry(4),
        uniformEntry(5),
      ],
    });
    this.spatialPL = d.createPipelineLayout({ bindGroupLayouts: [this.spatialBGL] });

    this.neighborBGL = d.createBindGroupLayout({
      entries: [
        uniformEntry(0),
        storageEntry(1),
        storageEntry(2),
        storageEntry(3),
        storageEntry(4),
        storageEntry(5),
        storageEntry(6),
        storageEntry(7),
      ],
    });
    this.neighborPL = d.createPipelineLayout({ bindGroupLayouts: [this.neighborBGL] });

    this.solverBGL = d.createBindGroupLayout({
      entries: [
        uniformEntry(0),
        storageEntry(1),
        storageEntry(2),
        storageEntry(3),
        storageEntry(4),
        storageEntry(5),
        storageEntry(6),
        storageEntry(7),
      ],
    });
    this.solverModeBGL = d.createBindGroupLayout({
      entries: [uniformEntry(0)],
    });
    this.solverPL = d.createPipelineLayout({ bindGroupLayouts: [this.solverBGL, this.solverModeBGL] });

    this.postBGL = d.createBindGroupLayout({
      entries: [
        uniformEntry(0),
        storageEntry(1),
        storageEntry(2),
        storageEntry(3),
        storageEntry(4),
        storageEntry(5),
        storageEntry(6),
        storageEntry(7),
      ],
    });
    this.postPL = d.createPipelineLayout({ bindGroupLayouts: [this.postBGL] });

    this.bgModePosGrad = d.createBindGroup({
      layout: this.solverModeBGL,
      entries: [{ binding: 0, resource: { buffer: this.evalModePosGradBuf } }],
    });
    this.bgModePosNoGrad = d.createBindGroup({
      layout: this.solverModeBGL,
      entries: [{ binding: 0, resource: { buffer: this.evalModePosNoGradBuf } }],
    });
    this.bgModeTrialNoGrad = d.createBindGroup({
      layout: this.solverModeBGL,
      entries: [{ binding: 0, resource: { buffer: this.evalModeTrialNoGradBuf } }],
    });
  }

  _getNeighborAdaptiveMod() {
    if (!this._shaderMods.neighborAdaptive) {
      this._shaderMods.neighborAdaptive = createShaderModule(
        this.device,
        `${commonCoreWgsl}\n${commonMatrixWgsl}`,
        neighborAdaptiveWgsl,
        'neighborAdaptive'
      );
    }
    return this._shaderMods.neighborAdaptive;
  }

  _getNeighborImplicitMod() {
    if (!this._shaderMods.neighborImplicit) {
      this._shaderMods.neighborImplicit = createShaderModule(
        this.device,
        `${commonCoreWgsl}\n${commonMatrixWgsl}`,
        neighborImplicitWgsl,
        'neighborImplicit'
      );
    }
    return this._shaderMods.neighborImplicit;
  }

  _buildEnginePipelineSpecs(engineMode) {
    const specs = {};
    if (engineMode === ENGINE_MODE.IMPLICIT) {
      if (!this.pipelines.precomputeEdgesImplicit) {
        const mod = this._getNeighborImplicitMod();
        specs.precomputeEdgesImplicit = {
          label: 'precomputeEdgesImplicit',
          layout: this.neighborPL,
          compute: { module: mod, entryPoint: 'precomputeEdgesImplicit' },
        };
      }
    } else {
      const mod = this._getNeighborAdaptiveMod();
      if (engineMode === ENGINE_MODE.ADAPTIVE_MLS && !this.pipelines.countAdaptiveNeighbors) {
        specs.countAdaptiveNeighbors = {
          label: 'countAdaptiveNeighbors',
          layout: this.neighborPL,
          compute: { module: mod, entryPoint: 'countAdaptiveNeighbors' },
        };
      }
      if (!this.pipelines.precomputeEdgesMLS) {
        specs.precomputeEdgesMLS = {
          label: 'precomputeEdgesMLS',
          layout: this.neighborPL,
          compute: { module: mod, entryPoint: 'precomputeEdgesMLS' },
        };
      }
    }
    return specs;
  }

  async init(onProgress) {
    if (this.isReady) return;
    if (this._initPromise) return this._initPromise;

    this._initPromise = (async () => {
      const d = this.device;
      const spatialMod = createShaderModule(d, commonCoreWgsl, spatialHashWgsl, 'spatialHash');
      const neighborCommonMod = createShaderModule(d, commonCoreWgsl, neighborCommonWgsl, 'neighborCommon');
      const solverEnergyMod = createShaderModule(d, commonCoreWgsl, solverEnergyWgsl, 'solverEnergy');
      const solverPcgMod = createShaderModule(d, commonCoreWgsl, solverPcgWgsl, 'solverPcg');
      const postMainMod = createShaderModule(
        d,
        `${commonCoreWgsl}\n${commonMatrixWgsl}`,
        postStepMainWgsl,
        'postStepMain'
      );

      const cp = (layout, module, entryPoint) => ({
        label: entryPoint,
        layout,
        compute: { module, entryPoint },
      });

      const specs = {
        clearCells: cp(this.spatialPL, spatialMod, 'clearCells'),
        prepSubstepAndCountCells: cp(this.spatialPL, spatialMod, 'prepSubstepAndCountCells'),
        blellochScanLocal: cp(this.spatialPL, spatialMod, 'blellochScanLocal'),
        blellochScanBlocks: cp(this.spatialPL, spatialMod, 'blellochScanBlocks'),
        blellochAddOffsets: cp(this.spatialPL, spatialMod, 'blellochAddOffsets'),
        scatterSortedIndices: cp(this.spatialPL, spatialMod, 'scatterSortedIndices'),
        reorderParticles: cp(this.spatialPL, spatialMod, 'reorderParticles'),

        countAndDensity: cp(this.neighborPL, neighborCommonMod, 'countAndDensity'),
        fillAndSortCSR: cp(this.neighborPL, neighborCommonMod, 'fillAndSortCSR'),
        populateTransposeEdges: cp(this.neighborPL, neighborCommonMod, 'populateTransposeEdges'),
        computeStaticDiagH: cp(this.neighborPL, neighborCommonMod, 'computeStaticDiagH'),

        evalWallInertia: cp(this.solverPL, solverEnergyMod, 'evalWallInertia'),
        evalIncompViscEnergy: cp(this.solverPL, solverEnergyMod, 'evalIncompViscEnergy'),
        evalGradGather: cp(this.solverPL, solverEnergyMod, 'evalGradGather'),
        finalizeEnergy: cp(this.solverPL, solverEnergyMod, 'finalizeEnergy'),

        pcgSetupAndInit: cp(this.solverPL, solverPcgMod, 'pcgSetupAndInit'),
        finalizePcgInit: cp(this.solverPL, solverPcgMod, 'finalizePcgInit'),
        spmvPass1: cp(this.solverPL, solverPcgMod, 'spmvPass1'),
        spmvPass2AndDot: cp(this.solverPL, solverPcgMod, 'spmvPass2AndDot'),
        pcgUpdateRZ: cp(this.solverPL, solverPcgMod, 'pcgUpdateRZ'),
        pcgUpdateP: cp(this.solverPL, solverPcgMod, 'pcgUpdateP'),
        newtonCheckStep: cp(this.solverPL, solverPcgMod, 'newtonCheckStep'),
        finalizeNewtonCheck: cp(this.solverPL, solverPcgMod, 'finalizeNewtonCheck'),
        lsCheckAccept: cp(this.solverPL, solverPcgMod, 'lsCheckAccept'),
        lsCommitOrStop: cp(this.solverPL, solverPcgMod, 'lsCommitOrStop'),

        evalFinalDx: cp(this.postPL, postMainMod, 'evalFinalDx'),
        updateDeformationAndVelocity: cp(this.postPL, postMainMod, 'updateDeformationAndVelocity'),
        ...this._buildEnginePipelineSpecs(this.engineMode),
      };

      const compiled = await createComputePipelinesAsync(d, specs, onProgress);
      Object.assign(this.pipelines, compiled);
      this.isReady = true;
    })();

    return this._initPromise;
  }

  async ensureEnginePipelines(engineMode) {
    if (!this.isReady && this._initPromise) {
      await this._initPromise;
    }
    const specs = this._buildEnginePipelineSpecs(engineMode);
    const keys = Object.keys(specs);
    if (keys.length === 0) return;

    const cacheKey = `mode_${engineMode}`;
    if (!this._enginePromises[cacheKey]) {
      this._enginePromises[cacheKey] = createComputePipelinesAsync(this.device, specs)
        .then((compiled) => {
          Object.assign(this.pipelines, compiled);
        })
        .catch((err) => {
          delete this._enginePromises[cacheKey];
          throw err;
        });
    }
    return this._enginePromises[cacheKey];
  }

  async ensureMouseForcePipeline() {
    if (this.pipelines.applyMouseForce) return;
    if (!this._mouseForcePromise) {
      const mod = createShaderModule(this.device, commonCoreWgsl, mouseForceWgsl, 'mouseForce');
      this._mouseForcePromise = createComputePipelinesAsync(this.device, {
        applyMouseForce: {
          label: 'applyMouseForce',
          layout: this.postPL,
          compute: { module: mod, entryPoint: 'applyMouseForce' },
        },
      })
        .then((compiled) => {
          Object.assign(this.pipelines, compiled);
        })
        .catch((err) => {
          this._mouseForcePromise = null;
          throw err;
        });
    }
    return this._mouseForcePromise;
  }

  _allocateParticleBuffers() {
    if (this.kinematicsBuf) this.kinematicsBuf.destroy();
    if (this.deformBuf) this.deformBuf.destroy();
    if (this.solverVecBuf) this.solverVecBuf.destroy();
    if (this.csrMetaBuf) this.csrMetaBuf.destroy();
    if (this.adjIdsBuf) this.adjIdsBuf.destroy();
    if (this.edgeDBuf) this.edgeDBuf.destroy();
    if (this.edgeViscBuf) this.edgeViscBuf.destroy();

    const d = this.device;
    const nPad = this.nPad;
    const maxEdges = this.maxEdges;
    const maxCells = this.maxCells;

    this.kinematicsBuf = createStorageBuffer(d, 6 * nPad * 16, 0, 'kinematics');
    this.deformBuf = createStorageBuffer(d, 9 * nPad * 16, 0, 'deform');
    this.solverVecBuf = createStorageBuffer(d, (14 * nPad + 4 * this.maxWorkgroups) * 16, 0, 'solverVec');

    // csrMeta offsets (u32 elements)
    this.offAdjOffsets = 0;
    this.offDeg = this.offAdjOffsets + (this.numParticles + 1);
    this.offCellCount = this.offDeg + this.numParticles;
    this.offCellStart = this.offCellCount + maxCells;
    this.offParticleCell = this.offCellStart + (maxCells + 1);
    this.offSlotOffset = this.offParticleCell + this.numParticles;
    this.offSortedToOld = this.offSlotOffset + this.numParticles;
    this.offScanSums = this.offSortedToOld + this.numParticles;
    const totalMetaU32 = this.offScanSums + MAX_SCAN_BLOCKS;

    this.csrMetaBuf = createStorageBuffer(d, totalMetaU32 * 4, 0, 'csrMeta');
    this.adjIdsBuf = createStorageBuffer(d, 2 * maxEdges * 4, 0, 'adjIds');
    this.edgeDBuf = createStorageBuffer(d, 2 * maxEdges * 16, 0, 'edgeD');
    this.edgeViscBuf = createStorageBuffer(d, 2 * maxEdges * 16, 0, 'edgeVisc');

    // Build shared bind groups
    this.bgSpatialCells = d.createBindGroup({
      layout: this.spatialBGL,
      entries: [
        { binding: 0, resource: { buffer: this.simParamsBuf } },
        { binding: 1, resource: { buffer: this.simStateBuf } },
        { binding: 2, resource: { buffer: this.kinematicsBuf } },
        { binding: 3, resource: { buffer: this.deformBuf } },
        { binding: 4, resource: { buffer: this.csrMetaBuf } },
        { binding: 5, resource: { buffer: this.scanCellsUniformBuf } },
      ],
    });

    this.bgSpatialDeg = d.createBindGroup({
      layout: this.spatialBGL,
      entries: [
        { binding: 0, resource: { buffer: this.simParamsBuf } },
        { binding: 1, resource: { buffer: this.simStateBuf } },
        { binding: 2, resource: { buffer: this.kinematicsBuf } },
        { binding: 3, resource: { buffer: this.deformBuf } },
        { binding: 4, resource: { buffer: this.csrMetaBuf } },
        { binding: 5, resource: { buffer: this.scanDegUniformBuf } },
      ],
    });

    this.bgNeighbor = d.createBindGroup({
      layout: this.neighborBGL,
      entries: [
        { binding: 0, resource: { buffer: this.simParamsBuf } },
        { binding: 1, resource: { buffer: this.simStateBuf } },
        { binding: 2, resource: { buffer: this.kinematicsBuf } },
        { binding: 3, resource: { buffer: this.solverVecBuf } },
        { binding: 4, resource: { buffer: this.csrMetaBuf } },
        { binding: 5, resource: { buffer: this.adjIdsBuf } },
        { binding: 6, resource: { buffer: this.edgeDBuf } },
        { binding: 7, resource: { buffer: this.edgeViscBuf } },
      ],
    });

    this.bgSolver = d.createBindGroup({
      layout: this.solverBGL,
      entries: [
        { binding: 0, resource: { buffer: this.simParamsBuf } },
        { binding: 1, resource: { buffer: this.simStateBuf } },
        { binding: 2, resource: { buffer: this.kinematicsBuf } },
        { binding: 3, resource: { buffer: this.solverVecBuf } },
        { binding: 4, resource: { buffer: this.csrMetaBuf } },
        { binding: 5, resource: { buffer: this.adjIdsBuf } },
        { binding: 6, resource: { buffer: this.edgeDBuf } },
        { binding: 7, resource: { buffer: this.edgeViscBuf } },
      ],
    });

    this.bgPost = d.createBindGroup({
      layout: this.postBGL,
      entries: [
        { binding: 0, resource: { buffer: this.simParamsBuf } },
        { binding: 1, resource: { buffer: this.simStateBuf } },
        { binding: 2, resource: { buffer: this.kinematicsBuf } },
        { binding: 3, resource: { buffer: this.deformBuf } },
        { binding: 4, resource: { buffer: this.solverVecBuf } },
        { binding: 5, resource: { buffer: this.csrMetaBuf } },
        { binding: 6, resource: { buffer: this.adjIdsBuf } },
        { binding: 7, resource: { buffer: this.edgeDBuf } },
      ],
    });
  }

  setParticlePreset(presetKey) {
    const preset = PARTICLE_PRESETS[presetKey] || PARTICLE_PRESETS['1k (10×10×10)'];
    this.spacing = preset.spacing;

    const nx = Math.max(1, Math.floor(0.5 / this.spacing));
    const ny = Math.max(1, Math.floor(0.5 / this.spacing));
    const nz = Math.max(1, Math.floor(0.5 / this.spacing));

    this.numParticles = nx * ny * nz;
    this.nPad = (this.numParticles + 3) & ~3;
    this.numWorkgroups = Math.max(1, Math.ceil(this.numParticles / WG_SIZE));
    this.maxEdges = this.numParticles * MAX_AVG_DEG;

    this.restVolume = this.spacing * this.spacing * this.spacing;
    this.mass = this.restDensity * this.restVolume;
    this.hbar = 2.0 * this.spacing;
    this.hMin = 1.2 * this.spacing;
    this.hMax = 2.8 * this.spacing;
    this.wallDHat = 0.48 * this.spacing;
    this.repDHat = 0.8 * this.spacing;
    this.wallKappa = this.baseWallKappa * (this.spacing / 0.05);

    this._allocateParticleBuffers();
    this._lastScanCellsTotal = -1;
    this._lastScanDegCount = -1;
    this.resetDamBreak();
  }

  resetDamBreak() {
    const nx = Math.max(1, Math.floor(0.5 / this.spacing));
    const ny = Math.max(1, Math.floor(0.5 / this.spacing));
    const nz = Math.max(1, Math.floor(0.5 / this.spacing));

    const kinInit = new Float32Array(6 * this.nPad * 4);
    const defInit = new Float32Array(9 * this.nPad * 4);

    let idx = 0;
    for (let y = 0; y < ny && idx < this.numParticles; ++y) {
      for (let x = 0; x < nx && idx < this.numParticles; ++x) {
        for (let z = 0; z < nz && idx < this.numParticles; ++z) {
          const px = -this.boundsHalfX + (x + 0.5) * this.spacing;
          const py = 0.0 + (y + 0.5) * this.spacing;
          const pz = -this.boundsHalfZ + (z + 0.5) * this.spacing;

          // pos (0) + jPrev = 1.0
          const pOff = idx * 4;
          kinInit[pOff + 0] = px;
          kinInit[pOff + 1] = py;
          kinInit[pOff + 2] = pz;
          kinInit[pOff + 3] = 1.0;

          // vel (nPad) + hAdaptive = hbar
          const vOff = (this.nPad + idx) * 4;
          kinInit[vOff + 0] = 0.0;
          kinInit[vOff + 1] = 0.0;
          kinInit[vOff + 2] = 0.0;
          kinInit[vOff + 3] = this.hbar;

          // xPrev (2*nPad) + density = restDensity
          const xpOff = (2 * this.nPad + idx) * 4;
          kinInit[xpOff + 0] = px;
          kinInit[xpOff + 1] = py;
          kinInit[xpOff + 2] = pz;
          kinInit[xpOff + 3] = this.restDensity;

          // Identity F_i (0) and invF_i (3*nPad)
          const fBase = idx * 12;
          defInit[fBase + 0] = 1.0;
          defInit[fBase + 5] = 1.0;
          defInit[fBase + 10] = 1.0;

          const invBase = (3 * this.nPad + idx * 3) * 4;
          defInit[invBase + 0] = 1.0;
          defInit[invBase + 5] = 1.0;
          defInit[invBase + 10] = 1.0;

          ++idx;
        }
      }
    }

    this.waveWall.reset(this.boundsHalfX);
    this.device.queue.writeBuffer(this.kinematicsBuf, 0, kinInit);
    this.device.queue.writeBuffer(this.deformBuf, 0, defInit);
    this._uploadParams(0.016, this.boundsHalfX);
    this.simVersion++;
  }

  async setEngine(engineName) {
    const nextMode =
      engineName === 'Implicit SPH'
        ? ENGINE_MODE.IMPLICIT
        : engineName === 'Fixed-Radius MLS-SPH'
          ? ENGINE_MODE.FIXED_MLS
          : ENGINE_MODE.ADAPTIVE_MLS;

    if (this.isReady && Object.keys(this._buildEnginePipelineSpecs(nextMode)).length > 0) {
      this._engineSwitching = true;
      try {
        await this.ensureEnginePipelines(nextMode);
      } finally {
        this._engineSwitching = false;
      }
    }
    this.engineMode = nextMode;
    this.simVersion++;
  }

  setParams(p) {
    if (!p) return;
    if (p.stiffness !== undefined) this.kI = p.stiffness;
    if (p.viscosity !== undefined) this.viscosity = p.viscosity;
    if (p.gravityY !== undefined) this.gravityY = p.gravityY;
    if (p.kNeighbors !== undefined) this.kNeighbors = p.kNeighbors;
    if (p.deformRelax !== undefined) this.deformRelaxation = p.deformRelax;
    if (p.splatScale !== undefined) this.splatScale = p.splatScale;
    if (p.waveWall !== undefined) {
      this.waveWall.setParams(p.waveWall, p.waveFrequency, p.waveDistance);
    }
  }

  getParticleCount() {
    return this.numParticles;
  }

  getSpacing() {
    return this.spacing;
  }

  getRightWallX() {
    return this.waveWall.rightBoundX;
  }

  getVolumeMaxX() {
    return this.waveWall.getVolumeMaxX(this.boundsHalfX);
  }

  _computeGridMeta() {
    const searchRadius =
      this.engineMode === ENGINE_MODE.ADAPTIVE_MLS
        ? Math.max(this.hMax, this.hbar)
        : this.hbar;
    const invCell = 1.0 / searchRadius;
    const maxBoundX = Math.max(this.boundsHalfX, this.getVolumeMaxX());
    const gx = Math.max(1, Math.ceil((maxBoundX + this.boundsHalfX) * invCell));
    const gy = Math.max(1, Math.ceil(2.0 * this.boundsHalfY * invCell));
    const gz = Math.max(1, Math.ceil(2.0 * this.boundsHalfZ * invCell));
    const totalCells = Math.min(this.maxCells - 1, gx * gy * gz);
    return { invCell, gx, gy, gz, totalCells };
  }

  _uploadParams(subDt, clampMaxPrevX, mouseArgs = null) {
    const { invCell, gx, gy, gz, totalCells } = this._computeGridMeta();
    const u32 = this.simParamsU32;
    const f32 = this.simParamsF32;

    u32[0] = this.numParticles;
    u32[1] = this.nPad;
    u32[2] = this.engineMode;
    u32[3] = this.kNeighbors;

    f32[4] = subDt;
    f32[5] = subDt > 0 ? 1.0 / subDt : 60.0;
    f32[6] = this.spacing;
    f32[7] = this.mass;

    f32[8] = this.restVolume;
    f32[9] = this.restDensity;
    f32[10] = this.hbar;
    f32[11] = this.hMin;

    f32[12] = this.hMax;
    f32[13] = this.kI;
    f32[14] = this.viscosity;
    f32[15] = this.gravityY;

    f32[16] = this.boundsHalfX;
    f32[17] = this.boundsHalfY;
    f32[18] = this.boundsHalfZ;
    f32[19] = this.waveWall.rightBoundX;

    f32[20] = this.getVolumeMaxX();
    f32[21] = this.wallDHat;
    f32[22] = this.wallKappa;
    f32[23] = this.repDHat;

    f32[24] = this.kRep;
    f32[25] = this.deformRelaxation;
    f32[26] = invCell;
    u32[27] = this.maxEdges;

    u32[28] = gx;
    u32[29] = gy;
    u32[30] = gz;
    u32[31] = totalCells;

    u32[32] = this.offAdjOffsets;
    u32[33] = this.offDeg;
    u32[34] = this.offCellCount;
    u32[35] = this.offCellStart;

    u32[36] = this.offParticleCell;
    u32[37] = this.offSlotOffset;
    u32[38] = this.offSortedToOld;
    u32[39] = this.offScanSums;

    u32[40] = 1;
    u32[41] = this.numWorkgroups;
    u32[42] = this.maxWorkgroups;
    f32[43] = this.splatScale;

    if (mouseArgs) {
      f32[44] = mouseArgs[0];
      f32[45] = mouseArgs[1];
      f32[46] = mouseArgs[2];
      f32[47] = mouseArgs[3];
      f32[48] = mouseArgs[4];
      f32[49] = mouseArgs[5];
      f32[50] = mouseArgs[6];
      f32[51] = mouseArgs[7];
      f32[52] = mouseArgs[8];
    }

    f32[53] = this.waveWall.rightBoundX - Math.min(0.002, 0.25 * this.wallDHat);
    f32[54] = clampMaxPrevX;
    u32[55] = 0;

    this.device.queue.writeBuffer(this.simParamsBuf, 0, this.simParamsAB);

    if (this._lastScanCellsTotal !== totalCells) {
      this._lastScanCellsTotal = totalCells;
      this.scanCellsU32.set([totalCells, this.offCellCount, this.offCellStart, this.offScanSums, 1, 0, 0, 0]);
      this.device.queue.writeBuffer(this.scanCellsUniformBuf, 0, this.scanCellsU32);
    }

    if (this._lastScanDegCount !== this.numParticles) {
      this._lastScanDegCount = this.numParticles;
      this.scanDegU32.set([this.numParticles, this.offDeg, this.offAdjOffsets, this.offScanSums, 1, 1, 0, 0]);
      this.device.queue.writeBuffer(this.scanDegUniformBuf, 0, this.scanDegU32);
    }

    return totalCells;
  }

  _encodeScan(pass, bindGroup, count) {
    const blocks = Math.max(1, Math.ceil(count / SCAN_BLOCK_ELEMS));
    pass.setBindGroup(0, bindGroup);
    pass.setPipeline(this.pipelines.blellochScanLocal);
    pass.dispatchWorkgroups(blocks);

    if (blocks > 1) {
      pass.setPipeline(this.pipelines.blellochScanBlocks);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pipelines.blellochAddOffsets);
      pass.dispatchWorkgroups(blocks);
    }
  }

  _encodeEvalEnergy(pass, modeBG, computeGrad, skipFinalize = false) {
    const wgP = this.numWorkgroups;
    pass.setBindGroup(0, this.bgSolver);
    pass.setBindGroup(1, modeBG);

    pass.setPipeline(this.pipelines.evalWallInertia);
    pass.dispatchWorkgroups(wgP);

    pass.setPipeline(this.pipelines.evalIncompViscEnergy);
    pass.dispatchWorkgroups(wgP);

    if (computeGrad) {
      pass.setPipeline(this.pipelines.evalGradGather);
      pass.dispatchWorkgroups(wgP);
    }

    if (!skipFinalize) {
      pass.setPipeline(this.pipelines.finalizeEnergy);
      pass.dispatchWorkgroups(1);
    }
  }

  step(dt, substeps = 1) {
    if (!this.isReady || this._engineSwitching) return;
    if (this.engineMode === ENGINE_MODE.IMPLICIT && !this.pipelines.precomputeEdgesImplicit) return;
    if (this.engineMode !== ENGINE_MODE.IMPLICIT && !this.pipelines.precomputeEdgesMLS) return;
    if (this.engineMode === ENGINE_MODE.ADAPTIVE_MLS && !this.pipelines.countAdaptiveNeighbors) return;

    const nSubs = Math.max(1, substeps | 0);
    const subDt = dt / nSubs;
    const margin = 1e-4;
    const wgP = this.numWorkgroups;
    const wgMaxEdges = Math.max(1, Math.ceil(this.maxEdges / WG_SIZE));
    const recordFrameStart = performance.now();

    for (let s = 0; s < nSubs; ++s) {
      const prevRightX = this.waveWall.rightBoundX;
      this.waveWall.advance(subDt, this.boundsHalfX);
      const clampMaxPrevX = Math.max(prevRightX, this.waveWall.rightBoundX) - margin;

      const totalCells = this._uploadParams(subDt, clampMaxPrevX);
      const wgCells = Math.max(1, Math.ceil(totalCells / WG_SIZE));

      const encoder = this.device.createCommandEncoder({ label: `sph_substep_${s}` });
      const passDesc = {};
      if (this.hasTimestampQuery && s === 0 && !this._timingPending) {
        passDesc.timestampWrites = {
          querySet: this.tsQuerySet,
          beginningOfPassWriteIndex: 0,
        };
      }

      const pass = encoder.beginComputePass(passDesc);

      // 1. Spatial Hash + Counting Sort + Particle Reorder
      pass.setBindGroup(0, this.bgSpatialCells);
      pass.setPipeline(this.pipelines.clearCells);
      pass.dispatchWorkgroups(wgCells);

      pass.setPipeline(this.pipelines.prepSubstepAndCountCells);
      pass.dispatchWorkgroups(wgP);

      this._encodeScan(pass, this.bgSpatialCells, totalCells);

      pass.setPipeline(this.pipelines.scatterSortedIndices);
      pass.dispatchWorkgroups(wgP);

      pass.setPipeline(this.pipelines.reorderParticles);
      pass.dispatchWorkgroups(wgP);

      // 2. Neighbor Search, Adaptive K-NN, CSR Build, Edge Precompute
      pass.setBindGroup(0, this.bgNeighbor);
      pass.setPipeline(this.pipelines.countAndDensity);
      pass.dispatchWorkgroups(wgP);

      if (this.engineMode === ENGINE_MODE.ADAPTIVE_MLS) {
        pass.setPipeline(this.pipelines.countAdaptiveNeighbors);
        pass.dispatchWorkgroups(wgP);
      }

      this._encodeScan(pass, this.bgSpatialDeg, this.numParticles);

      pass.setBindGroup(0, this.bgNeighbor);
      pass.setPipeline(this.pipelines.fillAndSortCSR);
      pass.dispatchWorkgroups(wgP);

      if (this.engineMode === ENGINE_MODE.IMPLICIT) {
        pass.setPipeline(this.pipelines.precomputeEdgesImplicit);
      } else {
        pass.setPipeline(this.pipelines.precomputeEdgesMLS);
      }
      pass.dispatchWorkgroups(wgP);
      pass.end();

      encoder.copyBufferToBuffer(this.simStateBuf, 112, this.indirectTransposeBuf, 0, 12);

      const pass2Desc = {};
      if (this.hasTimestampQuery && s === 0 && !this._timingPending) {
        pass2Desc.timestampWrites = {
          querySet: this.tsQuerySet,
          endOfPassWriteIndex: 1,
        };
      }
      const pass2 = encoder.beginComputePass(pass2Desc);
      pass2.setBindGroup(0, this.bgNeighbor);
      pass2.setPipeline(this.pipelines.populateTransposeEdges);
      pass2.dispatchWorkgroupsIndirect(this.indirectTransposeBuf, 0);

      pass2.setPipeline(this.pipelines.computeStaticDiagH);
      pass2.dispatchWorkgroups(wgP);

      // 3. Outer Newton Loop (full-GPU multi-workgroup with fused reductions)
      const maxNewtonIters = 4;
      const maxPcgIters = 20;
      const maxLineSearch = 8;

      for (let it = 0; it < maxNewtonIters; ++it) {
        this._encodeEvalEnergy(pass2, this.bgModePosGrad, true, false);

        pass2.setBindGroup(0, this.bgSolver);
        pass2.setBindGroup(1, this.bgModePosGrad);
        pass2.setPipeline(this.pipelines.pcgSetupAndInit);
        pass2.dispatchWorkgroups(wgP);

        pass2.setPipeline(this.pipelines.finalizePcgInit);
        pass2.dispatchWorkgroups(1);

        for (let pcg = 0; pcg < maxPcgIters; ++pcg) {
          pass2.setPipeline(this.pipelines.spmvPass1);
          pass2.dispatchWorkgroups(wgP);

          pass2.setPipeline(this.pipelines.spmvPass2AndDot);
          pass2.dispatchWorkgroups(wgP);

          pass2.setPipeline(this.pipelines.pcgUpdateRZ);
          pass2.dispatchWorkgroups(wgP);

          pass2.setPipeline(this.pipelines.pcgUpdateP);
          pass2.dispatchWorkgroups(wgP);
        }

        pass2.setPipeline(this.pipelines.newtonCheckStep);
        pass2.dispatchWorkgroups(wgP);

        pass2.setPipeline(this.pipelines.finalizeNewtonCheck);
        pass2.dispatchWorkgroups(1);

        for (let ls = 0; ls < maxLineSearch; ++ls) {
          this._encodeEvalEnergy(pass2, this.bgModeTrialNoGrad, false, true);

          pass2.setBindGroup(0, this.bgSolver);
          pass2.setBindGroup(1, this.bgModeTrialNoGrad);
          pass2.setPipeline(this.pipelines.lsCheckAccept);
          pass2.dispatchWorkgroups(1);
        }

        pass2.setBindGroup(0, this.bgSolver);
        pass2.setBindGroup(1, this.bgModePosGrad);
        pass2.setPipeline(this.pipelines.lsCommitOrStop);
        pass2.dispatchWorkgroups(wgP);
      }

      // 4. Finalize J, update deformation gradient F_i / invF_i, foam, and velocity
      pass2.setBindGroup(0, this.bgPost);
      pass2.setPipeline(this.pipelines.evalFinalDx);
      pass2.dispatchWorkgroups(wgP);

      pass2.setPipeline(this.pipelines.updateDeformationAndVelocity);
      pass2.dispatchWorkgroups(wgP);

      pass2.end();

      if (this.hasTimestampQuery && s === 0 && !this._timingPending) {
        encoder.resolveQuerySet(this.tsQuerySet, 0, 2, this.tsResolveBuf, 0);
        encoder.copyBufferToBuffer(this.tsResolveBuf, 0, this.tsReadBuf, 0, 16);
      }

      this.device.queue.submit([encoder.finish()]);
    }

    this.simVersion++;
    this._sampleSimTiming(recordFrameStart, nSubs);
  }

  _sampleSimTiming(tStartMs, nSubs) {
    if (this._timingPending) return;
    this._timingPending = true;

    if (this.hasTimestampQuery) {
      this.device.queue.onSubmittedWorkDone().then(() => {
        if (!this.tsReadBuf) {
          this._timingPending = false;
          return;
        }
        return this.tsReadBuf.mapAsync(GPUMapMode.READ).then(() => {
          const times = new BigUint64Array(this.tsReadBuf.getMappedRange());
          const deltaNs = Number(times[1] - times[0]);
          this.tsReadBuf.unmap();
          if (Number.isFinite(deltaNs) && deltaNs >= 0) {
            this.lastSimMs = (deltaNs * 1e-6) * nSubs;
          }
          this._timingPending = false;
        });
      }).catch(() => {
        this._timingPending = false;
      });
    } else {
      this.device.queue.onSubmittedWorkDone().then(() => {
        this.lastSimMs = performance.now() - tStartMs;
        this._timingPending = false;
      }).catch(() => {
        this._timingPending = false;
      });
    }
  }

  applyMouseForce(ox, oy, oz, dx, dy, dz, vx, vy, vz) {
    if (!this.isReady) return;
    if (!this.pipelines.applyMouseForce) {
      this.ensureMouseForcePipeline().then(() => {
        if (this.pipelines.applyMouseForce) {
          this.applyMouseForce(ox, oy, oz, dx, dy, dz, vx, vy, vz);
        }
      });
      return;
    }
    this._uploadParams(0.016, this.waveWall.rightBoundX, [ox, oy, oz, dx, dy, dz, vx, vy, vz]);
    const encoder = this.device.createCommandEncoder({ label: 'mouseForce' });
    const pass = encoder.beginComputePass();
    pass.setBindGroup(0, this.bgPost);
    pass.setPipeline(this.pipelines.applyMouseForce);
    pass.dispatchWorkgroups(this.numWorkgroups);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this.simVersion++;
  }

  async readbackState() {
    const kinBytes = 6 * this.nPad * 16;
    const stateBytes = 128;

    const kinStage = this.device.createBuffer({
      size: kinBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const stateStage = this.device.createBuffer({
      size: stateBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.kinematicsBuf, 0, kinStage, 0, kinBytes);
    enc.copyBufferToBuffer(this.simStateBuf, 0, stateStage, 0, stateBytes);
    this.device.queue.submit([enc.finish()]);

    await Promise.all([
      kinStage.mapAsync(GPUMapMode.READ),
      stateStage.mapAsync(GPUMapMode.READ),
    ]);

    const kinF32 = new Float32Array(kinStage.getMappedRange().slice(0));
    const stateU32 = new Uint32Array(stateStage.getMappedRange().slice(0));

    kinStage.unmap();
    stateStage.unmap();
    kinStage.destroy();
    stateStage.destroy();

    const positions = new Float32Array(this.numParticles * 3);
    const velocities = new Float32Array(this.numParticles * 3);
    const jPrev = new Float32Array(this.numParticles);

    for (let i = 0; i < this.numParticles; ++i) {
      positions[i * 3 + 0] = kinF32[i * 4 + 0];
      positions[i * 3 + 1] = kinF32[i * 4 + 1];
      positions[i * 3 + 2] = kinF32[i * 4 + 2];
      jPrev[i] = kinF32[i * 4 + 3];

      const vBase = (this.nPad + i) * 4;
      velocities[i * 3 + 0] = kinF32[vBase + 0];
      velocities[i * 3 + 1] = kinF32[vBase + 1];
      velocities[i * 3 + 2] = kinF32[vBase + 2];
    }

    return {
      positions,
      velocities,
      jPrev,
      oobFlag: stateU32[0],
      edgeOverflow: stateU32[1],
      totalEdges: stateU32[2],
    };
  }

  dispose() {
    this.simParamsBuf?.destroy();
    this.scanCellsUniformBuf?.destroy();
    this.scanDegUniformBuf?.destroy();
    this.evalModePosGradBuf?.destroy();
    this.evalModePosNoGradBuf?.destroy();
    this.evalModeTrialNoGradBuf?.destroy();
    this.simStateBuf?.destroy();
    this.indirectTransposeBuf?.destroy();
    this.kinematicsBuf?.destroy();
    this.deformBuf?.destroy();
    this.solverVecBuf?.destroy();
    this.csrMetaBuf?.destroy();
    this.adjIdsBuf?.destroy();
    this.edgeDBuf?.destroy();
    this.edgeViscBuf?.destroy();
    this.tsQuerySet?.destroy();
    this.tsResolveBuf?.destroy();
    this.tsReadBuf?.destroy();
  }
}
