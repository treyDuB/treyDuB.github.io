import {
  createBufferWithData,
  createComputePipelinesAsync,
  createShaderModule,
  createStorageBuffer,
  createUniformBuffer,
} from './WebGPUContext.js';
import {
  SCENE_ID,
  applyCornerVelocities,
  buildClothScene,
  buildProgressiveHierarchy,
  packTwistDBCTargets4,
  updateHangingClothTargetAngle,
} from './ClothMeshBuilder.js';
import commonBaseWgsl from './wgsl/commonBase.wgsl?raw';
import commonContactWgsl from './wgsl/commonContact.wgsl?raw';
import commonJacobiWgsl from './wgsl/commonJacobi.wgsl?raw';
import membraneElemWgsl from './wgsl/membraneElementKernels.wgsl?raw';
import hingeElemWgsl from './wgsl/hingeElementKernels.wgsl?raw';
import cubeEdgeWgsl from './wgsl/cubeEdgeKernels.wgsl?raw';
import contactCoreWgsl from './wgsl/contactCoreKernels.wgsl?raw';
import cubeCcdWgsl from './wgsl/cubeCcdKernels.wgsl?raw';
import selfCollisionWgsl from './wgsl/selfCollisionKernels.wgsl?raw';
import vertexSolverWgsl from './wgsl/vertexSolverKernels.wgsl?raw';
import progressiveInverseWgsl from './wgsl/progressiveAndInverse.wgsl?raw';

const MAX_ACTIVE_PAIRS = 4096;
const MAX_LINE_SEARCH = 16;
const PCG_CHUNK_ITERS = 64;
const NEWTON_CHUNK_ITERS = 2;

const PROXY_MERGE_WGSL = /* wgsl */ `
struct MergeMode {
    energyTarget: u32, // 0 = e0, 1 = eTrial
    guardKind: u32,    // 0 = always, 1 = newtonActive, 2 = lsActive
    pad0: u32,
    pad1: u32,
};
struct SimStateHead {
    newtonActive: u32, pcgActive: u32, lsActive: u32, allDBCsSatisfied: u32,
    newtonIter: u32, pcgIter: u32, lsSteps: u32, totalLsSteps: u32,
    lastPcgIters: u32, numActivePairs: u32, penetrationFlag: u32, dbcSatisfiedCount: u32,
    kDBC: f32, lsAlpha: f32, ccdAlpha: f32, maxDisp: f32,
    lastResidual: f32, r0Norm: f32, pcgAlpha: f32, pcgBeta: f32,
    e0: vec2<f32>, eTrial: vec2<f32>, rz: vec2<f32>, rzNew: vec2<f32>, pAp: vec2<f32>, rr: vec2<f32>,
    energyBreakdown: array<vec2<f32>, 8>,
};
@group(0) @binding(0) var<uniform> mm: MergeMode;
@group(0) @binding(1) var<storage, read_write> coarseState: SimStateHead;
@group(0) @binding(2) var<storage, read> fineState: SimStateHead;

fn dfAddM(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = a.x + b.x;
    let v = s - a.x;
    let t = (b.x - v) + (a.x - (s - v)) + a.y + b.y;
    let hi = s + t;
    let lo = t - (hi - s);
    return vec2<f32>(hi, lo);
}

@compute @workgroup_size(1)
fn mergeProxyEnergy() {
    if (mm.guardKind == 1u && coarseState.newtonActive == 0u) { return; }
    if (mm.guardKind == 2u && (coarseState.newtonActive == 0u || coarseState.lsActive == 0u)) { return; }
    if (mm.energyTarget == 0u) {
        coarseState.e0 = dfAddM(coarseState.e0, fineState.e0);
        coarseState.energyBreakdown[3] = fineState.energyBreakdown[3];
        coarseState.energyBreakdown[4] = fineState.energyBreakdown[4];
    } else {
        coarseState.eTrial = dfAddM(coarseState.eTrial, fineState.eTrial);
    }
    if (fineState.penetrationFlag != 0u) {
        coarseState.penetrationFlag = 1u;
    }
}
`;

function alignPad(n, align = 64) {
  return Math.max(align, Math.ceil(n / align) * align);
}

function packVec3ToVec4(arr, count) {
  const out = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    out[i * 4 + 0] = arr[i * 3 + 0];
    out[i * 4 + 1] = arr[i * 3 + 1];
    out[i * 4 + 2] = arr[i * 3 + 2];
    out[i * 4 + 3] = 0.0;
  }
  return out;
}

export class WebGPUClothSolver {
  constructor(gpuCtx) {
    this.gpuCtx = gpuCtx;
    this.device = gpuCtx.device;
    this.hasTimestampQuery = gpuCtx.hasTimestampQuery;

    this.sceneId = SCENE_ID.HangingCloth;
    this.nSeg = 20;
    this.energyMask = 0xff;
    this.finestLevel = 0;
    this.levels = [];

    // Runtime tunable params (synced via setParams)
    this.runtimeParams = {
      energyMask: 0xff,
      gravityY: -9.81,
      windX: 0.0,
      windY: 1.0,
      windZ: 5.0,
      windType: 1,
      windOmega: 2.0,
      windPhi: 0.0,
      membraneStretch: 5e5,
      membraneCompress: 5e3,
      bendingStiffness: 2e2,
      newtonTol: 1e-3,
      maxNewtonIters: 50,
      pcgTol: 1e-6,
      kappa: 2e5,
      dHat: 0.008,
      muFriction: 0.35,
      enableSelfCollision: false,
      initVelX: 0.0,
      initVelY: 0.0,
      initVelZ: 0.0,
      twistRate: 1.5,
    };

    this.stats = {
      stepCount: 0,
      newtonIters: 0,
      lineSearchSteps: 0,
      pcgIters: 0,
      residual: 0.0,
      totalEnergy: 0.0,
      energyInertia: 0.0,
      energyGravity: 0.0,
      energyDBC: 0.0,
      energyMembrane: 0.0,
      energyBending: 0.0,
      energyWind: 0.0,
      energyBarrier: 0.0,
      energyFriction: 0.0,
    };

    // Progressive Dynamics state (Phase 2)
    this.pdState = {
      running: false,
      activeLevel: 0,
      lastSteppedLevel: 0,
      finestLevel: 0,
      currentStep: 0,
      targetSteps: 0,
      dt: 0.02,
      newtonItersByLevel: [],
      pcgItersByLevel: [],
      vertexCountByLevel: [],
      stepTimeSumByLevel: [],
      stepCountByLevel: [],
      elapsedMs: 0,
      trajectories: [], // Array of per-level GPU or CPU snapshots for VelPro + scrub
      finestTrajectory: [],
      loadedFrame: -1,
    };

    // Inverse Dynamics state (Phase 3)
    this.invState = {
      running: false,
      config: null,
      theta: [],
      theta0: [],
      grad: [],
      bestTheta: [],
      bestLoss: 1e30,
      iteration: 0,
      activeLevel: 0,
      finestLevel: 0,
      itersAtLevel: 0,
      prevLevelLoss: 1e30,
      lrScale: 1.0,
      adamM: [],
      adamV: [],
      adamStep: 0,
      lbfgsS: [],
      lbfgsY: [],
      lbfgsLastTheta: [],
      lbfgsLastGrad: [],
      hasLbfgsPrev: false,
      loss: 0.0,
      gradNorm: 0.0,
      elapsedMs: 0.0,
      startTimeMs: 0.0,
      history: [],
    };

    this.lastSimMs = 0.0;
    this.simVersion = 0;
    this._sceneEpoch = 0;
    this._gpuInFlight = false;
    this._timingPending = false;
    this._statsPending = false;
    this.onGpuStepComplete = null;
    this.onAsyncStats = null;
    this.onInverseRolloutStep = null;
    this.requestedHierarchyLevels = 2;
    this.pipelines = {};
    this.piPipelines = {};
    this.mergePipeline = null;
    this.isReady = false;
    this._initPromise = null;
    this._lazyPromises = {};
    this._initLayoutsAndBuffers();
  }

  get isBusy() {
    return this._gpuInFlight;
  }

  _initLayoutsAndBuffers() {
    const d = this.device;

    // 1. Solver bind group layouts (group 0 = solver buffers, group 1 = evalMode uniform)
    this.bg0SolverLayout = d.createBindGroupLayout({
      label: 'clothSolverBG0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.bg1ModeLayout = d.createBindGroupLayout({
      label: 'clothEvalModeBG1',
      entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }],
    });
    this.solverLayout = d.createPipelineLayout({ bindGroupLayouts: [this.bg0SolverLayout, this.bg1ModeLayout] });

    // 2. Progressive / Inverse bind group layout
    this.bgProlongLayout = d.createBindGroupLayout({
      label: 'clothProlongBG',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.piLayout = d.createPipelineLayout({ bindGroupLayouts: [this.bgProlongLayout] });

    // 3. Proxy energy merge bind group layout
    this.bgMergeLayout = d.createBindGroupLayout({
      label: 'clothProxyMergeBG',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.mergeLayout = d.createPipelineLayout({ bindGroupLayouts: [this.bgMergeLayout] });

    // Shared EvalMode uniform buffers
    const makeModeBuf = (cGrad, cHess, projPD, isTrial, eTgt, guard, customScale = 0.0) => {
      const ab = new ArrayBuffer(32);
      const u = new Uint32Array(ab);
      const f = new Float32Array(ab);
      u[0] = cGrad; u[1] = cHess; u[2] = projPD; u[3] = isTrial;
      u[4] = eTgt; u[5] = guard; u[6] = 0; f[7] = customScale;
      const buf = createUniformBuffer(d, 32, 'evalMode');
      d.queue.writeBuffer(buf, 0, ab);
      return d.createBindGroup({ layout: this.bg1ModeLayout, entries: [{ binding: 0, resource: { buffer: buf } }] });
    };

    this.modeBGs = {
      posEvalOnly: makeModeBuf(0, 0, 0, 0, 0, 0),
      posGradHessPD: makeModeBuf(1, 1, 1, 0, 0, 1),
      posGradHessRaw: makeModeBuf(1, 1, 0, 0, 0, 0),
      posGradHessAlwaysPD: makeModeBuf(1, 1, 1, 0, 0, 0),
      trialEnergyLs: makeModeBuf(0, 0, 0, 1, 1, 2),
      prepDefault: makeModeBuf(0, 0, 0, 0, 0, 0),
      prepCustomTilde: makeModeBuf(0, 0, 0, 1, 0, 0),
      pcgNormalInit: makeModeBuf(0, 0, 0, 0, 0, 1),
      pcgSensInit: makeModeBuf(0, 0, 0, 2, 0, 1),
    };

    const makeMergeBG = (eTgt, guard) => {
      const ab = new ArrayBuffer(16);
      const u = new Uint32Array(ab);
      u[0] = eTgt; u[1] = guard;
      const buf = createUniformBuffer(d, 16, 'mergeMode');
      d.queue.writeBuffer(buf, 0, ab);
      return buf;
    };
    this.mergeModeE0Buf = makeMergeBG(0, 1);
    this.mergeModeETrialBuf = makeMergeBG(1, 2);
    this.mergeModeAlwaysBuf = makeMergeBG(0, 0);

    this.prolongUniformBuf = createUniformBuffer(d, 128, 'prolongParams');
    this.prolongAB = new ArrayBuffer(128);
    this.prolongU32 = new Uint32Array(this.prolongAB);
    this.prolongF32 = new Float32Array(this.prolongAB);

    this.statusReadBuf = d.createBuffer({
      label: 'clothStatusRead',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.asyncStatsReadBuf = d.createBuffer({
      label: 'clothAsyncStatsRead',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.lossReadBuf = d.createBuffer({
      label: 'clothLossRead',
      size: 64,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.dummyVertVecBuf = createStorageBuffer(d, 64, 0, 'dummyFineVertVec');

    if (this.hasTimestampQuery) {
      this.tsQuerySet = d.createQuerySet({ type: 'timestamp', count: 2 });
      this.tsResolveBuf = d.createBuffer({
        label: 'clothTsResolve',
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.tsReadBuf = d.createBuffer({
        label: 'clothTsRead',
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }
  }

  async initPipelines(onProgress) {
    if (this.isReady) return;
    if (this._initPromise) return this._initPromise;

    this._initPromise = (async () => {
      const d = this.device;
      const memMod = createShaderModule(d, `${commonBaseWgsl}\n${commonContactWgsl}`, membraneElemWgsl, 'clothMembraneKernels');
      const hingeMod = createShaderModule(d, `${commonBaseWgsl}\n${commonJacobiWgsl}`, hingeElemWgsl, 'clothHingeKernels');
      const conCoreMod = createShaderModule(d, commonBaseWgsl, contactCoreWgsl, 'clothContactCore');
      const vertMod = createShaderModule(d, commonBaseWgsl, vertexSolverWgsl, 'clothVertexSolverKernels');

      const cp = (mod, entry) => ({
        label: entry,
        layout: this.solverLayout,
        compute: { module: mod, entryPoint: entry },
      });

      const specs = {
        evalTriangles: cp(memMod, 'evalTriangles'),
        evalHinges: cp(hingeMod, 'evalHinges'),
        updateFrictionContacts: cp(conCoreMod, 'updateFrictionContacts'),
        ccdVertices: cp(conCoreMod, 'ccdVertices'),

        evalVertices: cp(vertMod, 'evalVertices'),
        finalizeEnergy: cp(vertMod, 'finalizeEnergy'),
        updateDbcSatisfaction: cp(vertMod, 'updateDbcSatisfaction'),
        checkAllDbcSatisfied: cp(vertMod, 'checkAllDbcSatisfied'),
        pcgInit: cp(vertMod, 'pcgInit'),
        finalizePcgInit: cp(vertMod, 'finalizePcgInit'),
        spmvCloth: cp(vertMod, 'spmvCloth'),
        pcgComputeAlpha: cp(vertMod, 'pcgComputeAlpha'),
        pcgUpdateRZ: cp(vertMod, 'pcgUpdateRZ'),
        pcgComputeBeta: cp(vertMod, 'pcgComputeBeta'),
        pcgUpdateP: cp(vertMod, 'pcgUpdateP'),
        newtonCheckStep: cp(vertMod, 'newtonCheckStep'),
        finalizeNewtonCheck: cp(vertMod, 'finalizeNewtonCheck'),
        finalizeCCDAlpha: cp(vertMod, 'finalizeCCDAlpha'),
        buildTrialPositions: cp(vertMod, 'buildTrialPositions'),
        lsCheckAccept: cp(vertMod, 'lsCheckAccept'),
        lsCommitOrEscalate: cp(vertMod, 'lsCommitOrEscalate'),
        prepStepKinematics: cp(vertMod, 'prepStepKinematics'),
        finalizeStepVelocities: cp(vertMod, 'finalizeStepVelocities'),
      };

      const compiled = await createComputePipelinesAsync(d, specs, onProgress);
      Object.assign(this.pipelines, compiled);
      this.isReady = true;
    })();

    return this._initPromise;
  }

  async ensureCubePipelines() {
    if (this.pipelines.evalClothEdges && this.pipelines.ccdCubePT && this.pipelines.ccdCubeEE) return;
    if (!this._lazyPromises.cube) {
      const d = this.device;
      const edgeMod = createShaderModule(d, `${commonBaseWgsl}\n${commonContactWgsl}`, cubeEdgeWgsl, 'clothCubeEdge');
      const ccdMod = createShaderModule(d, `${commonBaseWgsl}\n${commonContactWgsl}`, cubeCcdWgsl, 'clothCubeCcd');
      const cp = (mod, entry) => ({
        label: entry,
        layout: this.solverLayout,
        compute: { module: mod, entryPoint: entry },
      });
      this._lazyPromises.cube = createComputePipelinesAsync(d, {
        evalClothEdges: cp(edgeMod, 'evalClothEdges'),
        ccdCubePT: cp(ccdMod, 'ccdCubePT'),
        ccdCubeEE: cp(ccdMod, 'ccdCubeEE'),
      })
        .then((compiled) => {
          Object.assign(this.pipelines, compiled);
        })
        .catch((err) => {
          delete this._lazyPromises.cube;
          throw err;
        });
    }
    return this._lazyPromises.cube;
  }

  async ensureSelfCollisionPipelines() {
    if (this.pipelines.evalSelfPairs && this.pipelines.ccdSelfPT && this.pipelines.ccdSelfEE) return;
    if (!this._lazyPromises.selfCol) {
      const d = this.device;
      const scMod = createShaderModule(
        d,
        `${commonBaseWgsl}\n${commonContactWgsl}\n${commonJacobiWgsl}`,
        selfCollisionWgsl,
        'clothSelfCollision'
      );
      const cp = (entry) => ({
        label: entry,
        layout: this.solverLayout,
        compute: { module: scMod, entryPoint: entry },
      });
      this._lazyPromises.selfCol = createComputePipelinesAsync(d, {
        clearSelfPairs: cp('clearSelfPairs'),
        findSelfPTPairs: cp('findSelfPTPairs'),
        findSelfEEPairs: cp('findSelfEEPairs'),
        finalizeSelfPairCount: cp('finalizeSelfPairCount'),
        evalSelfPairs: cp('evalSelfPairs'),
        ccdSelfPT: cp('ccdSelfPT'),
        ccdSelfEE: cp('ccdSelfEE'),
      })
        .then((compiled) => {
          Object.assign(this.pipelines, compiled);
        })
        .catch((err) => {
          delete this._lazyPromises.selfCol;
          throw err;
        });
    }
    return this._lazyPromises.selfCol;
  }

  async ensureProgressiveInversePipelines() {
    if (this.mergePipeline && this.piPipelines.prolongateVec && this.piPipelines.evalTargetObjective) return;
    if (!this._lazyPromises.pi) {
      const d = this.device;
      const piMod = createShaderModule(d, '', progressiveInverseWgsl, 'clothProgressiveInverse');
      const mergeMod = createShaderModule(d, '', PROXY_MERGE_WGSL, 'clothProxyMerge');
      const pip = (entry) => ({
        label: entry,
        layout: this.piLayout,
        compute: { module: piMod, entryPoint: entry },
      });
      const specs = {
        prolongateVec: pip('prolongateVec'),
        restrictVecAccum: pip('restrictVecAccum'),
        restrictProxyDiagH: pip('restrictProxyDiagH'),
        reduceProxyPAp: pip('reduceProxyPAp'),
        velProBuildTildeX: pip('velProBuildTildeX'),
        buildSensitivityRHS: pip('buildSensitivityRHS'),
        commitSensitivityCol: pip('commitSensitivityCol'),
        prolongateSensCol: pip('prolongateSensCol'),
        zeroCoarseSlice: pip('zeroCoarseSlice'),
        initSensConditions: pip('initSensConditions'),
        evalTargetObjective: pip('evalTargetObjective'),
        mergeProxyEnergy: {
          label: 'mergeProxyEnergy',
          layout: this.mergeLayout,
          compute: { module: mergeMod, entryPoint: 'mergeProxyEnergy' },
        },
      };
      this._lazyPromises.pi = createComputePipelinesAsync(d, specs)
        .then(({ mergeProxyEnergy, ...piCompiled }) => {
          Object.assign(this.piPipelines, piCompiled);
          this.mergePipeline = mergeProxyEnergy;
        })
        .catch((err) => {
          delete this._lazyPromises.pi;
          throw err;
        });
    }
    return this._lazyPromises.pi;
  }

  async ensureActiveFeatures() {
    const fineLvl = this.levels[this.finestLevel];
    const tasks = [];
    if (fineLvl?.state?.cube?.enabled) {
      tasks.push(this.ensureCubePipelines());
    }
    if ((this.energyMask & (1 << 6)) !== 0 && this.runtimeParams.enableSelfCollision) {
      tasks.push(this.ensureSelfCollisionPipelines());
    }
    if (tasks.length > 0) {
      await Promise.all(tasks);
    }
  }

  _destroyLevelBuffers() {
    this._sceneEpoch += 1;
    this._gpuInFlight = false;
    for (const lvl of this.levels) {
      lvl.paramsBuf?.destroy();
      lvl.proxyFineParamsBuf?.destroy();
      lvl.simStateBuf?.destroy();
      lvl.proxyFineSimStateBuf?.destroy();
      lvl.topoBuf?.destroy();
      lvl.restBuf?.destroy();
      lvl.vertVecBuf?.destroy();
      lvl.elemCacheBuf?.destroy();
      lvl.contactU32Buf?.destroy();
      lvl.contactF32Buf?.destroy();
      lvl.normalBuf?.destroy();
      lvl.faceIndexBuf?.destroy();
      lvl.wireEdgeIndexBuf?.destroy();
      lvl.vertTriOffsetsBuf?.destroy();
      lvl.vertTriItemsBuf?.destroy();
      lvl.pDataU32Buf?.destroy();
      lvl.pDataF32Buf?.destroy();
      lvl.gPosBuf?.destroy();
      lvl.gVelBuf?.destroy();
      lvl.miscBuf?.destroy();
      lvl.posReadBuf?.destroy();
      lvl.uProlongPos?.destroy();
      lvl.uProlongTrial?.destroy();
      lvl.uProlongPcgP?.destroy();
      lvl.uRestrictGrad?.destroy();
      lvl.uRestrictAp?.destroy();
      lvl.uSensInit?.destroy();
      lvl.uEvalObj?.destroy();
      lvl.uVelPro?.destroy();
      if (lvl.uSensCols) {
        for (const uc of lvl.uSensCols) uc?.destroy();
      }
    }
    this.pinnedIndexBuf?.destroy();
    this.targetPosBuf?.destroy();
    this.levels = [];
  }

  _createLevelGpuResources(lvlData, fineData, { allocateProlong = false, allocateSensitivity = false } = {}) {
    const d = this.device;
    const st = lvlData.state;
    const nV = st.numVertices;
    const nPad = alignPad(nV, 64);
    const nFaces = st.numFaces;
    const nHinges = st.numHinges;
    const nEdges = st.numEdges;

    const wgVerts = Math.max(1, Math.ceil(nV / 256));
    const wgFaces = Math.max(1, Math.ceil(nFaces / 256));
    const wgHinges = Math.max(1, Math.ceil(nHinges / 64));
    const wgEdges = Math.max(1, Math.ceil(nEdges / 256));
    const maxWG = Math.max(wgVerts, wgFaces, wgHinges, wgEdges, 1);

    // Pack topoBuf
    const topoArrays = [
      st.faceIndices,
      st.hingeVerts,
      st.edgeIndices,
      st.vertTriOffsets,
      st.vertTriItems,
      st.vertHingeOffsets,
      st.vertHingeItems,
      st.vertEdgeOffsets,
      st.vertEdgeItems,
      st.dbcVertexMask,
    ];
    let topoTotal = 0;
    const topoOffsets = [];
    for (const a of topoArrays) {
      topoOffsets.push(topoTotal);
      topoTotal += a.length;
    }
    const topoPacked = new Uint32Array(Math.max(4, topoTotal));
    topoArrays.forEach((a, i) => topoPacked.set(a, topoOffsets[i]));
    const topoBuf = createBufferWithData(d, topoPacked, GPUBufferUsage.STORAGE, `topo_L${lvlData.level}`);

    // Pack restBuf
    const restPos4 = packVec3ToVec4(st.restPositions, nV);
    const nodalAreas = new Float32Array(nV);
    const denomMass = st.density * st.thickness;
    for (let i = 0; i < nV; i++) {
      nodalAreas[i] = denomMass > 0 ? st.nodalMasses[i] / denomMass : 0;
    }
    const dbcTargets4 = packVec3ToVec4(st.dbcTargets, nV);
    const initVel4 = packVec3ToVec4(st.initVelocities, nV);
    const edgeRestLenSq = new Float32Array(nEdges);
    for (let e = 0; e < nEdges; e++) {
      const u = st.edgeIndices[e * 2 + 0];
      const v = st.edgeIndices[e * 2 + 1];
      const dx = st.restPositions[v * 3 + 0] - st.restPositions[u * 3 + 0];
      const dy = st.restPositions[v * 3 + 1] - st.restPositions[u * 3 + 1];
      const dz = st.restPositions[v * 3 + 2] - st.restPositions[u * 3 + 2];
      edgeRestLenSq[e] = dx * dx + dy * dy + dz * dz;
    }

    const restArrays = [
      restPos4,
      st.nodalMasses,
      nodalAreas,
      dbcTargets4,
      st.faceData,
      st.hingeData,
      initVel4,
      edgeRestLenSq,
    ];
    let restTotal = 0;
    const restOffsets = [];
    for (const a of restArrays) {
      restOffsets.push(restTotal);
      restTotal += a.length;
    }
    const restPacked = new Float32Array(Math.max(4, restTotal));
    restArrays.forEach((a, i) => restPacked.set(a, restOffsets[i]));
    const restBuf = createBufferWithData(d, restPacked, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `rest_L${lvlData.level}`);

    // vertVecBuf: 19 slices * nPad + 9 * maxWG reduction vec4
    const offReduceVec4 = 19 * nPad;
    const totalVertVec4 = offReduceVec4 + 9 * maxWG;
    const vertVecInit = new Float32Array(totalVertVec4 * 4);
    const pos4 = packVec3ToVec4(st.positions, nV);
    vertVecInit.set(pos4, 0); // VV_POS
    vertVecInit.set(pos4, 1 * nPad * 4); // VV_PREV_POS
    vertVecInit.set(pos4, 2 * nPad * 4); // VV_TILDE_X
    vertVecInit.set(initVel4, 3 * nPad * 4); // VV_VEL
    const vertVecBuf = createBufferWithData(d, vertVecInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `vertVec_L${lvlData.level}`);

    // elemCacheBuf
    const offTriCache = 0;
    const offHingeCache = nFaces * 56;
    const offEdgeCache = offHingeCache + nHinges * 92;
    const totalElemF32 = Math.max(16, offEdgeCache + nEdges * 28);
    const elemCacheBuf = createStorageBuffer(d, totalElemF32 * 4, 0, `elemCache_L${lvlData.level}`);

    // contactU32Buf & contactF32Buf
    const contactU32Len = nV + MAX_ACTIVE_PAIRS * 8 + 4;
    const contactU32Buf = createStorageBuffer(d, contactU32Len * 4, 0, `contactU32_L${lvlData.level}`);
    const contactF32Buf = createStorageBuffer(d, MAX_ACTIVE_PAIRS * 92 * 4, 0, `contactF32_L${lvlData.level}`);

    // simStateBuf (192-byte header + nV u32)
    const simStateInit = new ArrayBuffer(192 + nV * 4);
    new Float32Array(simStateInit)[12] = 1e6; // kDBC
    const simStateBuf = createBufferWithData(d, new Uint32Array(simStateInit), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `simState_L${lvlData.level}`);

    const proxyStateInit = new Uint32Array(48 + nV);
    proxyStateInit[0] = 1; // newtonActive = 1
    proxyStateInit[1] = 1; // pcgActive = 1
    proxyStateInit[2] = 1; // lsActive = 1
    const proxyFineSimStateBuf = createBufferWithData(d, proxyStateInit, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, `proxyFineState_L${lvlData.level}`);

    const paramsBuf = createUniformBuffer(d, 288, `params_L${lvlData.level}`);
    const proxyFineParamsBuf = createUniformBuffer(d, 288, `proxyFineParams_L${lvlData.level}`);

    const solverBG = d.createBindGroup({
      layout: this.bg0SolverLayout,
      entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: simStateBuf } },
        { binding: 2, resource: { buffer: topoBuf } },
        { binding: 3, resource: { buffer: restBuf } },
        { binding: 4, resource: { buffer: vertVecBuf } },
        { binding: 5, resource: { buffer: elemCacheBuf } },
        { binding: 6, resource: { buffer: contactU32Buf } },
        { binding: 7, resource: { buffer: contactF32Buf } },
      ],
    });

    const proxyFineBG = d.createBindGroup({
      layout: this.bg0SolverLayout,
      entries: [
        { binding: 0, resource: { buffer: proxyFineParamsBuf } },
        { binding: 1, resource: { buffer: proxyFineSimStateBuf } },
        { binding: 2, resource: { buffer: topoBuf } },
        { binding: 3, resource: { buffer: restBuf } },
        { binding: 4, resource: { buffer: vertVecBuf } },
        { binding: 5, resource: { buffer: elemCacheBuf } },
        { binding: 6, resource: { buffer: contactU32Buf } },
        { binding: 7, resource: { buffer: contactF32Buf } },
      ],
    });

    // Prolongation & Sensitivity buffers (allocated only when PD or Inverse Opt is requested)
    const pFin = lvlData.pToFinest;
    const pNext = lvlData.pToNextFiner;
    let puOffsets = null;
    let pfOffsets = null;
    let pDataU32Buf = null;
    let pDataF32Buf = null;
    let gPosBuf = null;
    let gVelBuf = null;
    let miscBuf = null;

    if (allocateProlong || allocateSensitivity) {
      const u32List = [
        pFin.fineParentIndices,
        pFin.coarseChildOffsets,
        pFin.coarseChildIndices,
        fineData.targetIndices,
        pNext ? pNext.fineParentIndices : new Uint32Array(0),
      ];
      let puOff = 0;
      puOffsets = [];
      for (const a of u32List) { puOffsets.push(puOff); puOff += a.length; }
      const pU32 = new Uint32Array(Math.max(4, puOff));
      u32List.forEach((a, i) => pU32.set(a, puOffsets[i]));
      pDataU32Buf = createBufferWithData(d, pU32, GPUBufferUsage.STORAGE, `pDataU32_L${lvlData.level}`);

      const tgtPos4 = packVec3ToVec4(fineData.targetPositions, fineData.targetIndices.length);
      const f32List = [
        pFin.fineParentWeights,
        pFin.coarseChildWeights,
        tgtPos4,
        pNext ? pNext.fineParentWeights : new Float32Array(0),
      ];
      let pfOff = 0;
      pfOffsets = [];
      for (const a of f32List) { pfOffsets.push(pfOff); pfOff += a.length; }
      const pF32 = new Float32Array(Math.max(4, pfOff));
      f32List.forEach((a, i) => pF32.set(a, pfOffsets[i]));
      pDataF32Buf = createBufferWithData(d, pF32, GPUBufferUsage.STORAGE, `pDataF32_L${lvlData.level}`);

      const finePad = alignPad(fineData.numVertices, 64);
      miscBuf = createStorageBuffer(d, (14 * Math.max(nPad, finePad) + 16) * 16, 0, `misc_L${lvlData.level}`);
      if (allocateSensitivity) {
        gPosBuf = createStorageBuffer(d, 12 * nPad * 16, 0, `gPos_L${lvlData.level}`);
        gVelBuf = createStorageBuffer(d, 12 * nPad * 16, 0, `gVel_L${lvlData.level}`);
      } else {
        gPosBuf = createStorageBuffer(d, 64, 0, `gPosMin_L${lvlData.level}`);
        gVelBuf = createStorageBuffer(d, 64, 0, `gVelMin_L${lvlData.level}`);
      }
    }

    // Dedicated render buffers (normals + face/edge/tri-adj buffers for WebGPUClothRenderer)
    const normalBuf = createStorageBuffer(d, nPad * 16, 0, `normals_L${lvlData.level}`);
    const faceIndexBuf = createBufferWithData(d, st.faceIndices, GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE, `faceIdx_L${lvlData.level}`);
    const wireEdgeIndexBuf = createBufferWithData(d, st.edgeIndices, GPUBufferUsage.INDEX, `edgeIdx_L${lvlData.level}`);
    const vertTriOffsetsBuf = createBufferWithData(d, st.vertTriOffsets, GPUBufferUsage.STORAGE, `vTriOff_L${lvlData.level}`);
    const vertTriItemsBuf = createBufferWithData(d, st.vertTriItems, GPUBufferUsage.STORAGE, `vTriItems_L${lvlData.level}`);

    return {
      level: lvlData.level,
      nSeg: lvlData.nSeg,
      state: st,
      nV, nPad, nFaces, nHinges, nEdges,
      wgVerts, wgFaces, wgHinges, wgEdges, maxWG,
      topoOffsets, restOffsets,
      offReduceVec4, offTriCache, offHingeCache, offEdgeCache,
      puOffsets, pfOffsets,
      pFin, pNext,
      paramsBuf, proxyFineParamsBuf,
      simStateBuf, proxyFineSimStateBuf,
      topoBuf, restBuf, vertVecBuf, elemCacheBuf, contactU32Buf, contactF32Buf,
      solverBG, proxyFineBG,
      pDataU32Buf, pDataF32Buf, gPosBuf, gVelBuf, miscBuf,
      normalBuf, faceIndexBuf, wireEdgeIndexBuf, vertTriOffsetsBuf, vertTriItemsBuf,
      cpuPositions: new Float32Array(st.positions),
    };
  }

  initScene(sceneId, nSeg = 20, hierarchyLevels = 2, options = {}) {
    this._destroyLevelBuffers();
    this.sceneId = sceneId;
    this.nSeg = nSeg;
    this.requestedHierarchyLevels = hierarchyLevels ?? 2;

    const allocateProlong = options.allocateProlong ?? false;
    const allocateSensitivity = options.allocateSensitivity ?? false;
    const effectiveLevels = (allocateProlong || allocateSensitivity) ? (hierarchyLevels ?? 2) : 0;

    const finestState = buildClothScene(sceneId, nSeg);
    this._applyRuntimeParamsToState(finestState);

    const hier = buildProgressiveHierarchy(finestState, effectiveLevels);
    this.finestLevel = hier.finestLevel;
    this.levels = hier.levels.map((lvlData) =>
      this._createLevelGpuResources(lvlData, finestState, { allocateProlong, allocateSensitivity })
    );

    // Create shared pinned & target render buffers
    const d = this.device;
    this.pinnedIndexBuf = createBufferWithData(
      d,
      finestState.pinnedIndices.length > 0 ? finestState.pinnedIndices : new Uint32Array(1),
      GPUBufferUsage.STORAGE,
      'clothPinnedIndices'
    );
    const tgt4 = packVec3ToVec4(finestState.targetPositions, Math.max(1, finestState.targetIndices.length));
    this.targetPosBuf = createBufferWithData(d, tgt4, GPUBufferUsage.STORAGE, 'clothTargetPositions');

    const fineLvl = this.levels[this.finestLevel];
    if (allocateProlong || allocateSensitivity) {
      const makeProlongUniform = (lvl, srcSlice, dstSlice, colIdx, fineTargetLvl) => {
        const ab = new ArrayBuffer(128);
        const u32 = new Uint32Array(ab);
        const f32 = new Float32Array(ab);
        const fine = fineTargetLvl ?? fineLvl;
        u32[0] = lvl.nV;
        u32[1] = fine.nV;
        u32[2] = lvl.nPad;
        u32[3] = fine.nPad;
        u32[4] = srcSlice;
        u32[5] = dstSlice;
        u32[6] = colIdx;
        u32[7] = 3;
        u32[8] = fineLvl.state.targetIndices.length;
        u32[9] = lvl.wgVerts;
        u32[10] = lvl.maxWG;
        u32[11] = lvl.offReduceVec4;
        f32[12] = this.runtimeParams.dt ?? 0.02;
        f32[13] = f32[12] * f32[12];
        f32[14] = this.runtimeParams.muFriction;
        f32[15] = lvl.state.epsVFriction;
        u32[16] = (this.energyMask & (1 << 7)) ? 1 : 0;
        u32[17] = (this.energyMask & (1 << 6)) ? 1 : 0;
        u32[18] = 0;
        u32[19] = 0;
        f32[20] = 1.0;
        u32[21] = lvl.restOffsets[1];
        u32[22] = lvl.puOffsets[0];
        u32[23] = lvl.pfOffsets[0];
        u32[24] = lvl.puOffsets[1];
        u32[25] = lvl.puOffsets[2];
        u32[26] = lvl.pfOffsets[1];
        u32[27] = lvl.puOffsets[3];
        u32[28] = lvl.pfOffsets[2];
        u32[29] = lvl.puOffsets[4];
        u32[30] = lvl.pfOffsets[3];
        u32[31] = lvl.level < this.finestLevel ? 1 : 0;
        return createBufferWithData(d, new Uint32Array(ab), GPUBufferUsage.UNIFORM, 'prolongU');
      };

      const makeProlongBG = (lvl, uBuf, targetLvl = fineLvl) => {
        const fineBuf = targetLvl === lvl ? this.dummyVertVecBuf : targetLvl.vertVecBuf;
        return d.createBindGroup({
          layout: this.bgProlongLayout,
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: lvl.pDataU32Buf } },
            { binding: 2, resource: { buffer: lvl.pDataF32Buf } },
            { binding: 3, resource: { buffer: lvl.vertVecBuf } },
            { binding: 4, resource: { buffer: fineBuf } },
            { binding: 5, resource: { buffer: lvl.restBuf } },
            { binding: 6, resource: { buffer: lvl.gPosBuf } },
            { binding: 7, resource: { buffer: lvl.gVelBuf } },
            { binding: 8, resource: { buffer: lvl.miscBuf } },
          ],
        });
      };

      // Link Prolongation & Merge BindGroups between each level l and finest level L (and next finer l+1)
      for (let l = 0; l <= this.finestLevel; l++) {
        const lvl = this.levels[l];
        lvl.uProlongPos = makeProlongUniform(lvl, 0, 0, 0);
        lvl.uProlongTrial = makeProlongUniform(lvl, 4, 4, 0);
        lvl.uProlongPcgP = makeProlongUniform(lvl, 9, 9, 0);
        lvl.uRestrictGrad = makeProlongUniform(lvl, 5, 5, 0);
        lvl.uRestrictAp = makeProlongUniform(lvl, 10, 10, 0);

        lvl.prolongPosBG = makeProlongBG(lvl, lvl.uProlongPos);
        lvl.prolongTrialBG = makeProlongBG(lvl, lvl.uProlongTrial);
        lvl.prolongPcgPBG = makeProlongBG(lvl, lvl.uProlongPcgP);
        lvl.restrictGradBG = makeProlongBG(lvl, lvl.uRestrictGrad);
        lvl.restrictApBG = makeProlongBG(lvl, lvl.uRestrictAp);

        if (allocateSensitivity) {
          lvl.uSensInit = makeProlongUniform(lvl, 0, 0, 0);
          lvl.uEvalObj = makeProlongUniform(lvl, 0, 0, 0);
          lvl.sensInitBG = makeProlongBG(lvl, lvl.uSensInit);
          lvl.evalObjBG = makeProlongBG(lvl, lvl.uEvalObj);
          lvl.uSensCols = [];
          lvl.sensColBGs = [];
          for (let col = 0; col < 12; col++) {
            const uC = makeProlongUniform(lvl, 0, 0, col);
            lvl.uSensCols.push(uC);
            lvl.sensColBGs.push(makeProlongBG(lvl, uC));
          }
        }

        if (l < this.finestLevel) {
          const nextLvl = this.levels[l + 1];
          lvl.uVelPro = makeProlongUniform(lvl, 0, 0, 0, nextLvl);
          lvl.prolongNextBG = makeProlongBG(lvl, lvl.uVelPro, nextLvl);
          lvl.mergeE0BG = d.createBindGroup({
            layout: this.bgMergeLayout,
            entries: [
              { binding: 0, resource: { buffer: this.mergeModeE0Buf } },
              { binding: 1, resource: { buffer: lvl.simStateBuf } },
              { binding: 2, resource: { buffer: fineLvl.proxyFineSimStateBuf } },
            ],
          });
          lvl.mergeETrialBG = d.createBindGroup({
            layout: this.bgMergeLayout,
            entries: [
              { binding: 0, resource: { buffer: this.mergeModeETrialBuf } },
              { binding: 1, resource: { buffer: lvl.simStateBuf } },
              { binding: 2, resource: { buffer: fineLvl.proxyFineSimStateBuf } },
            ],
          });
          lvl.mergeAlwaysBG = d.createBindGroup({
            layout: this.bgMergeLayout,
            entries: [
              { binding: 0, resource: { buffer: this.mergeModeAlwaysBuf } },
              { binding: 1, resource: { buffer: lvl.simStateBuf } },
              { binding: 2, resource: { buffer: fineLvl.proxyFineSimStateBuf } },
            ],
          });
        }
      }
    }

    for (let l = 0; l <= this.finestLevel; l++) {
      this._uploadLevelParams(this.levels[l], this.runtimeParams.dt ?? 0.02, 0.0);
    }

    this.stats.stepCount = 0;
    this.stats.newtonIters = 0;
    this.stats.pcgIters = 0;
    this.stats.lineSearchSteps = 0;
    this.stats.residual = 0;
    this.pdState.running = false;
    this.pdState.activeLevel = this.finestLevel;
    this.pdState.lastSteppedLevel = this.finestLevel;
    this.pdState.finestLevel = this.finestLevel;
    this.invState.running = false;
    this.invState.activeLevel = this.finestLevel;
    this.invState.finestLevel = this.finestLevel;

    // Evaluate initial energy breakdown at t=0 when core pipelines are compiled
    if (this.isReady) {
      const encE = this.device.createCommandEncoder({ label: 'initEnergy' });
      this._encodeEvalLevel(encE, fineLvl, 'posEvalOnly', false, false, false);
      this.device.queue.submit([encE.finish()]);
    }
    this.simVersion++;
  }

  async refreshInitialStats() {
    const fineLvl = this.levels[this.finestLevel];
    if (!fineLvl) return this.getStatusSnapshot();
    const epochAtCall = this._sceneEpoch;
    const readBuf = this.device.createBuffer({
      label: 'clothInitStatsRead',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(fineLvl.simStateBuf, 0, readBuf, 0, 192);
      this.device.queue.submit([enc.finish()]);
      await readBuf.mapAsync(GPUMapMode.READ);
      const st = this._parseSimStatus(readBuf.getMappedRange());
      readBuf.unmap();
      if (epochAtCall === this._sceneEpoch) {
        this.stats.totalEnergy = st.totalEnergy;
        this.stats.energyInertia = st.energyInertia;
        this.stats.energyGravity = st.energyGravity;
        this.stats.energyDBC = st.energyDBC;
        this.stats.energyMembrane = st.energyMembrane;
        this.stats.energyBending = st.energyBending;
        this.stats.energyWind = st.energyWind;
        this.stats.energyBarrier = st.energyBarrier;
        this.stats.energyFriction = st.energyFriction;
      }
      return this.getStatusSnapshot();
    } finally {
      readBuf.destroy();
    }
  }

  _applyRuntimeParamsToState(state) {
    const p = this.runtimeParams;
    this.energyMask = p.energyMask;
    state.gravityY = p.gravityY;
    state.windType = p.windType;
    state.windDir = [p.windX, p.windY, p.windZ];
    state.membraneStretch = p.membraneStretch;
    state.membraneCompress = p.membraneCompress;
    state.bendingStiffness = p.bendingStiffness;
    state.newtonTol = p.newtonTol;
    state.maxNewtonIters = p.maxNewtonIters;
    state.pcgTol = p.pcgTol;
    state.kappa = p.kappa;
    state.dHat = p.dHat;
    state.muFriction = p.muFriction;
    state.enableSelfCollision = p.enableSelfCollision;
    state.initialVelocity = [p.initVelX, p.initVelY, p.initVelZ];
    state.twistRate = p.twistRate ?? 1.5;
  }

  _syncTwistDBCTargets(lvl, t) {
    if (this.sceneId !== SCENE_ID.ClothTwist || !lvl) return;
    lvl.state.twistRate = this.runtimeParams.twistRate ?? 1.5;
    const dbc4 = packTwistDBCTargets4(lvl.state, t);
    this.device.queue.writeBuffer(lvl.restBuf, lvl.restOffsets[3] * 4, dbc4);
  }

  setParams(p) {
    Object.assign(this.runtimeParams, p);
    this.energyMask = this.runtimeParams.energyMask >>> 0;
    for (const lvl of this.levels) {
      this._applyRuntimeParamsToState(lvl.state);
      // Sync initial velocity into restBuf offInitVel4 if not stepping or for reset
      const iv = new Float32Array(lvl.nV * 4);
      for (let i = 0; i < lvl.nV; i++) {
        iv[i * 4 + 0] = this.runtimeParams.initVelX;
        iv[i * 4 + 1] = this.runtimeParams.initVelY;
        iv[i * 4 + 2] = this.runtimeParams.initVelZ;
      }
      this.device.queue.writeBuffer(lvl.restBuf, lvl.restOffsets[6] * 4, iv);
      if (this.stats.stepCount === 0) {
        this.device.queue.writeBuffer(lvl.vertVecBuf, 3 * lvl.nPad * 16, iv);
      }
      this._uploadLevelParams(lvl, lvl.state.dt, lvl.state.elapsedTime ?? 0.0);
    }
  }

  setTargetAngle(angleDeg) {
    const fine = this.levels[this.finestLevel];
    if (!fine || this.sceneId !== SCENE_ID.HangingCloth) return;
    updateHangingClothTargetAngle(fine.state, angleDeg);
    const tgt4 = packVec3ToVec4(fine.state.targetPositions, Math.max(1, fine.state.targetIndices.length));
    this.device.queue.writeBuffer(this.targetPosBuf, 0, tgt4);
    for (const lvl of this.levels) {
      if (lvl.pDataF32Buf && lvl.pfOffsets) {
        const fOff = lvl.pfOffsets[2] * 4;
        this.device.queue.writeBuffer(lvl.pDataF32Buf, fOff, tgt4);
      }
    }
    this.simVersion++;
  }

  setProgressive(numCoarseLevels) {
    this.requestedHierarchyLevels = numCoarseLevels;
    if (this.pdState.running || this.invState.running) {
      this.initScene(this.sceneId, this.nSeg, numCoarseLevels, {
        allocateProlong: true,
        allocateSensitivity: this.invState.running,
      });
    }
  }

  _uploadLevelParams(lvl, dt, elapsedTime = 0.0) {
    const st = lvl.state;
    const p = this.runtimeParams;
    const ab = new ArrayBuffer(288);
    const u32 = new Uint32Array(ab);
    const f32 = new Float32Array(ab);

    let wx = 0, wy = 0, wz = 0;
    if (p.windType === 1) {
      wx = p.windX; wy = p.windY; wz = p.windZ;
    } else if (p.windType === 2) {
      const s = 0.5 * (Math.sin((st.windOmega ?? 2.0) * elapsedTime + (st.windPhi ?? 0.0)) + 1.0);
      wx = p.windX * s; wy = p.windY * s; wz = p.windZ * s;
    }

    const t3 = st.thickness * st.thickness * st.thickness;
    const effKBend = (p.bendingStiffness / (24.0 * (1.0 - 0.09))) * t3; // nuBending = 0.3 -> nu^2 = 0.09

    const writeCommon = (mask) => {
      u32[0] = lvl.nV; u32[1] = lvl.nPad; u32[2] = lvl.nFaces; u32[3] = lvl.nHinges;
      u32[4] = lvl.nEdges; u32[5] = st.pinnedIndices.length; u32[6] = mask >>> 0; u32[7] = p.windType;
      f32[8] = dt; f32[9] = dt * dt; f32[10] = p.gravityY; f32[11] = st.density;
      f32[12] = st.thickness; f32[13] = p.membraneStretch; f32[14] = p.membraneCompress; f32[15] = p.bendingStiffness;
      f32[16] = 0.3; f32[17] = effKBend; f32[18] = p.newtonTol; f32[19] = p.pcgTol;
      u32[20] = p.maxNewtonIters; u32[21] = 250; u32[22] = st.hasFloor ? 1 : 0; u32[23] = st.cube.enabled ? 1 : 0;
      u32[24] = p.enableSelfCollision ? 1 : 0; u32[25] = (mask & (1 << 7)) ? 1 : 0; u32[26] = MAX_ACTIVE_PAIRS; u32[27] = lvl.wgVerts;
      u32[28] = lvl.wgFaces; u32[29] = lvl.wgHinges; u32[30] = lvl.wgEdges; u32[31] = lvl.maxWG;
      f32[32] = st.floorY; f32[33] = p.dHat; f32[34] = st.selfDHat; f32[35] = p.kappa;
      f32[36] = p.muFriction; f32[37] = st.epsVFriction; f32[38] = 1.0 / Math.max(p.dHat, 1e-4); u32[39] = 32;
      f32[40] = wx; f32[41] = wy; f32[42] = wz; f32[43] = elapsedTime;
      f32[44] = st.cube.center[0]; f32[45] = st.cube.center[1]; f32[46] = st.cube.center[2]; f32[47] = st.cube.halfExtents[0];
      f32[48] = st.cube.halfExtents[1]; f32[49] = st.cube.halfExtents[2]; u32[50] = lvl.offReduceVec4; u32[51] = lvl.offTriCache;
      u32[52] = lvl.offHingeCache; u32[53] = lvl.offEdgeCache; u32[54] = lvl.topoOffsets[0]; u32[55] = lvl.topoOffsets[1];
      u32[56] = lvl.topoOffsets[2]; u32[57] = lvl.topoOffsets[3]; u32[58] = lvl.topoOffsets[4]; u32[59] = lvl.topoOffsets[5];
      u32[60] = lvl.topoOffsets[6]; u32[61] = lvl.topoOffsets[7]; u32[62] = lvl.topoOffsets[8]; u32[63] = lvl.topoOffsets[9];
      u32[64] = lvl.restOffsets[0]; u32[65] = lvl.restOffsets[1]; u32[66] = lvl.restOffsets[2]; u32[67] = lvl.restOffsets[3];
      u32[68] = lvl.restOffsets[4]; u32[69] = lvl.restOffsets[5]; u32[70] = lvl.restOffsets[6]; u32[71] = lvl.restOffsets[7];
    };

    // Coarse levels exclude Membrane (1<<3) & Bending (1<<4) directly; fine proxy evaluates them.
    const isCoarse = lvl.level < this.finestLevel;
    const directMask = isCoarse ? (this.energyMask & ~((1 << 3) | (1 << 4))) : this.energyMask;
    writeCommon(directMask);
    this.device.queue.writeBuffer(lvl.paramsBuf, 0, ab);

    // Proxy fine params only activate Membrane (1<<3) | Bending (1<<4)
    writeCommon(this.energyMask & ((1 << 3) | (1 << 4)));
    this.device.queue.writeBuffer(lvl.proxyFineParamsBuf, 0, ab);
  }

  _writeProlongBuf(lvl, buf, opts = {}) {
    const fineLvl = this.levels[this.finestLevel];
    const targetLvl = opts.fineTargetLevel ?? fineLvl;
    const u32 = this.prolongU32;
    const f32 = this.prolongF32;

    u32[0] = lvl.nV;
    u32[1] = targetLvl.nV;
    u32[2] = lvl.nPad;
    u32[3] = targetLvl.nPad;
    u32[4] = opts.srcSlice ?? 0;
    u32[5] = opts.dstSlice ?? 0;
    u32[6] = opts.colIdx ?? 0;
    u32[7] = opts.dim ?? 3;
    u32[8] = fineLvl.state.targetIndices.length;
    u32[9] = lvl.wgVerts;
    u32[10] = lvl.maxWG;
    u32[11] = lvl.offReduceVec4;

    f32[12] = opts.dt ?? this.runtimeParams.dt ?? 0.02;
    f32[13] = f32[12] * f32[12];
    f32[14] = this.runtimeParams.muFriction;
    f32[15] = lvl.state.epsVFriction;

    u32[16] = (this.energyMask & (1 << 7)) ? 1 : 0;
    u32[17] = (this.energyMask & (1 << 6)) ? 1 : 0;
    u32[18] = opts.hasWind ? 1 : 0;
    u32[19] = opts.windColOffset ?? 0;

    f32[20] = opts.windFactor ?? 1.0;
    u32[21] = lvl.restOffsets[1];
    u32[22] = lvl.puOffsets[0];
    u32[23] = lvl.pfOffsets[0];
    u32[24] = lvl.puOffsets[1];
    u32[25] = lvl.puOffsets[2];
    u32[26] = lvl.pfOffsets[1];
    u32[27] = lvl.puOffsets[3];
    u32[28] = lvl.pfOffsets[2];
    u32[29] = lvl.puOffsets[4];
    u32[30] = lvl.pfOffsets[3];
    u32[31] = lvl.level < this.finestLevel ? 1 : 0;

    this.device.queue.writeBuffer(buf, 0, this.prolongAB);
  }

  _encodeEvalDirect(pass, lvl, solverBG, modeBG, doSelfPairs, computeGrad, computeHess) {
    const p = this.pipelines;
    if (doSelfPairs && p.clearSelfPairs && p.evalSelfPairs) {
      pass.setBindGroup(0, solverBG);
      pass.setBindGroup(1, modeBG);
      pass.setPipeline(p.clearSelfPairs);
      pass.dispatchWorkgroups(lvl.wgVerts);
      pass.setPipeline(p.findSelfPTPairs);
      pass.dispatchWorkgroups(lvl.wgFaces);
      pass.setPipeline(p.findSelfEEPairs);
      pass.dispatchWorkgroups(lvl.wgEdges);
      pass.setPipeline(p.finalizeSelfPairCount);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(p.evalSelfPairs);
      pass.dispatchWorkgroups(Math.ceil(MAX_ACTIVE_PAIRS / 64));
    }
    pass.setBindGroup(0, solverBG);
    pass.setBindGroup(1, modeBG);
    pass.setPipeline(p.evalTriangles);
    pass.dispatchWorkgroups(lvl.wgFaces);
    pass.setPipeline(p.evalHinges);
    pass.dispatchWorkgroups(lvl.wgHinges);
    if (lvl.state.cube.enabled && p.evalClothEdges) {
      pass.setPipeline(p.evalClothEdges);
      pass.dispatchWorkgroups(lvl.wgEdges);
    }
    pass.setPipeline(p.evalVertices);
    pass.dispatchWorkgroups(lvl.wgVerts);
    pass.setPipeline(p.finalizeEnergy);
    pass.dispatchWorkgroups(1);
    void computeGrad; void computeHess;
  }

  _encodeEvalLevelOnPass(pass, lvl, modeName, isTrial, computeGrad, computeHess) {
    const isCoarse = lvl.level < this.finestLevel;
    const fineLvl = this.levels[this.finestLevel];
    const selfEnabled = (this.energyMask & (1 << 6)) !== 0 && this.runtimeParams.enableSelfCollision;
    const modeBG = this.modeBGs[modeName];

    if (isCoarse) {
      pass.setBindGroup(0, isTrial ? lvl.prolongTrialBG : lvl.prolongPosBG);
      pass.setPipeline(this.piPipelines.prolongateVec);
      pass.dispatchWorkgroups(fineLvl.wgVerts);
    }

    this._encodeEvalDirect(pass, lvl, lvl.solverBG, modeBG, selfEnabled, computeGrad, computeHess);

    if (isCoarse) {
      this._encodeEvalDirect(pass, fineLvl, fineLvl.proxyFineBG, modeBG, false, computeGrad, computeHess);

      pass.setPipeline(this.mergePipeline);
      const mergeBG = isTrial ? lvl.mergeETrialBG : modeName === 'posEvalOnly' ? lvl.mergeAlwaysBG : lvl.mergeE0BG;
      pass.setBindGroup(0, mergeBG);
      pass.dispatchWorkgroups(1);

      if (computeGrad) {
        pass.setBindGroup(0, lvl.restrictGradBG);
        pass.setPipeline(this.piPipelines.restrictVecAccum);
        pass.dispatchWorkgroups(lvl.wgVerts);
      }
      if (computeHess) {
        pass.setBindGroup(0, lvl.restrictGradBG);
        pass.setPipeline(this.piPipelines.restrictProxyDiagH);
        pass.dispatchWorkgroups(lvl.wgVerts);
      }
    }
  }

  _encodeEvalLevel(encoder, lvl, modeName, isTrial, computeGrad, computeHess) {
    const pass = encoder.beginComputePass();
    this._encodeEvalLevelOnPass(pass, lvl, modeName, isTrial, computeGrad, computeHess);
    pass.end();
  }

  _encodePcgIterationsOnPass(pass, lvl, numIters) {
    const p = this.pipelines;
    const isCoarse = lvl.level < this.finestLevel;
    const fineLvl = this.levels[this.finestLevel];
    const modeBG = this.modeBGs.posEvalOnly; // guard inside spmvCloth / pcgUpdate checks newtonActive & pcgActive

    for (let k = 0; k < numIters; k++) {
      pass.setBindGroup(0, lvl.solverBG);
      pass.setBindGroup(1, modeBG);
      pass.setPipeline(p.spmvCloth);
      pass.dispatchWorkgroups(lvl.wgVerts);

      if (isCoarse) {
        pass.setBindGroup(0, lvl.prolongPcgPBG);
        pass.setPipeline(this.piPipelines.prolongateVec);
        pass.dispatchWorkgroups(fineLvl.wgVerts);

        pass.setBindGroup(0, fineLvl.proxyFineBG);
        pass.setBindGroup(1, modeBG);
        pass.setPipeline(p.spmvCloth);
        pass.dispatchWorkgroups(fineLvl.wgVerts);

        pass.setBindGroup(0, lvl.restrictApBG);
        pass.setPipeline(this.piPipelines.restrictVecAccum);
        pass.dispatchWorkgroups(lvl.wgVerts);
        pass.setPipeline(this.piPipelines.reduceProxyPAp);
        pass.dispatchWorkgroups(lvl.wgVerts);
      }

      pass.setBindGroup(0, lvl.solverBG);
      pass.setBindGroup(1, modeBG);
      pass.setPipeline(p.pcgComputeAlpha);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(p.pcgUpdateRZ);
      pass.dispatchWorkgroups(lvl.wgVerts);
      pass.setPipeline(p.pcgComputeBeta);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(p.pcgUpdateP);
      pass.dispatchWorkgroups(lvl.wgVerts);
    }
  }

  _encodePcgIterations(encoder, lvl, numIters) {
    const pass = encoder.beginComputePass();
    this._encodePcgIterationsOnPass(pass, lvl, numIters);
    pass.end();
  }

  _encodeNewtonIterationOnPass(pass, lvl, pcgCount, lsCount, selfEnabled) {
    const p = this.pipelines;
    pass.setBindGroup(0, lvl.solverBG);
    pass.setBindGroup(1, this.modeBGs.posGradHessPD);
    pass.setPipeline(p.updateDbcSatisfaction);
    pass.dispatchWorkgroups(lvl.wgVerts);
    pass.setPipeline(p.checkAllDbcSatisfied);
    pass.dispatchWorkgroups(1);

    this._encodeEvalLevelOnPass(pass, lvl, 'posGradHessPD', false, true, true);

    pass.setBindGroup(0, lvl.solverBG);
    pass.setBindGroup(1, this.modeBGs.pcgNormalInit);
    pass.setPipeline(p.pcgInit);
    pass.dispatchWorkgroups(lvl.wgVerts);
    pass.setPipeline(p.finalizePcgInit);
    pass.dispatchWorkgroups(1);

    this._encodePcgIterationsOnPass(pass, lvl, pcgCount);

    pass.setBindGroup(0, lvl.solverBG);
    pass.setBindGroup(1, this.modeBGs.posGradHessPD);
    pass.setPipeline(p.newtonCheckStep);
    pass.dispatchWorkgroups(lvl.wgVerts);
    pass.setPipeline(p.finalizeNewtonCheck);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(p.ccdVertices);
    pass.dispatchWorkgroups(lvl.wgVerts);
    if ((this.energyMask & (1 << 6)) !== 0 && lvl.state.cube.enabled && p.ccdCubePT && p.ccdCubeEE) {
      pass.setPipeline(p.ccdCubePT);
      pass.dispatchWorkgroups(lvl.wgFaces);
      pass.setPipeline(p.ccdCubeEE);
      pass.dispatchWorkgroups(lvl.wgEdges);
    }
    if (selfEnabled && p.ccdSelfPT && p.ccdSelfEE) {
      pass.setPipeline(p.ccdSelfPT);
      pass.dispatchWorkgroups(lvl.wgFaces);
      pass.setPipeline(p.ccdSelfEE);
      pass.dispatchWorkgroups(lvl.wgEdges);
    }
    pass.setPipeline(p.finalizeCCDAlpha);
    pass.dispatchWorkgroups(1);

    for (let ls = 0; ls < lsCount; ls++) {
      pass.setBindGroup(0, lvl.solverBG);
      pass.setBindGroup(1, this.modeBGs.trialEnergyLs);
      pass.setPipeline(p.buildTrialPositions);
      pass.dispatchWorkgroups(lvl.wgVerts);

      this._encodeEvalLevelOnPass(pass, lvl, 'trialEnergyLs', true, false, false);

      pass.setBindGroup(0, lvl.solverBG);
      pass.setBindGroup(1, this.modeBGs.trialEnergyLs);
      pass.setPipeline(p.lsCheckAccept);
      pass.dispatchWorkgroups(1);
    }

    pass.setBindGroup(0, lvl.solverBG);
    pass.setBindGroup(1, this.modeBGs.posGradHessPD);
    pass.setPipeline(p.lsCommitOrEscalate);
    pass.dispatchWorkgroups(lvl.wgVerts);
  }

  _parseSimStatus(ab) {
    const u = new Uint32Array(ab.slice(0));
    const f = new Float32Array(u.buffer);
    const df = (idx) => f[idx] + f[idx + 1];
    return {
      newtonActive: u[0] !== 0,
      pcgActive: u[1] !== 0,
      lsActive: u[2] !== 0,
      allDBCsSatisfied: u[3] !== 0,
      newtonIter: u[4],
      pcgIter: u[5],
      lastPcgIters: u[8],
      totalLsSteps: u[7],
      numActivePairs: u[9],
      lsAlpha: f[13],
      maxDisp: f[15],
      residual: f[16],
      r0Norm: f[17],
      rr: Math.sqrt(Math.max(0, df(30))),
      totalEnergy: df(20),
      eTrial: df(22),
      energyInertia: df(32),
      energyGravity: df(34),
      energyDBC: df(36),
      energyMembrane: df(38),
      energyBending: df(40),
      energyWind: df(42),
      energyBarrier: df(44),
      energyFriction: df(46),
    };
  }

  _applyStatsSnapshot(st) {
    if (!st) return;
    this.stats.newtonIters = st.newtonIter;
    this.stats.lineSearchSteps = st.totalLsSteps;
    this.stats.pcgIters = st.lastPcgIters;
    this.stats.residual = st.residual;
    this.stats.totalEnergy = st.totalEnergy;
    this.stats.energyInertia = st.energyInertia;
    this.stats.energyGravity = st.energyGravity;
    this.stats.energyDBC = st.energyDBC;
    this.stats.energyMembrane = st.energyMembrane;
    this.stats.energyBending = st.energyBending;
    this.stats.energyWind = st.energyWind;
    this.stats.energyBarrier = st.energyBarrier;
    this.stats.energyFriction = st.energyFriction;
  }

  async _readSimStatus(lvl) {
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(lvl.simStateBuf, 0, this.statusReadBuf, 0, 192);
    this.device.queue.submit([enc.finish()]);
    await this.statusReadBuf.mapAsync(GPUMapMode.READ);
    const st = this._parseSimStatus(this.statusReadBuf.getMappedRange());
    this.statusReadBuf.unmap();
    return st;
  }

  async _solveLevelStep(lvl, dt, customTilde = false) {
    const p = this.pipelines;
    const t0 = performance.now();
    const elapsed = lvl.state.elapsedTime ?? 0.0;
    this._syncTwistDBCTargets(lvl, elapsed + dt);
    this._uploadLevelParams(lvl, dt, elapsed);
    if (lvl.level < this.finestLevel) {
      this._uploadLevelParams(this.levels[this.finestLevel], dt, elapsed);
    }

    const maxNewton = this.runtimeParams.maxNewtonIters;
    const selfEnabled = (this.energyMask & (1 << 6)) !== 0 && this.runtimeParams.enableSelfCollision;
    const hasBarrier = (this.energyMask & (1 << 6)) !== 0 && (lvl.state.hasFloor || lvl.state.cube.enabled || selfEnabled);
    const pcgChunk = lvl.nV <= 64 ? 20 : (lvl.nV <= 150 ? 32 : 52);
    const lsCount = hasBarrier ? 12 : 3;
    let status = null;

    for (let chunk = 0; chunk < Math.ceil(maxNewton / NEWTON_CHUNK_ITERS); chunk++) {
      const enc = this.device.createCommandEncoder({ label: `clothNewtonChunk_${chunk}` });
      const pass = enc.beginComputePass();
      if (chunk === 0) {
        pass.setBindGroup(0, lvl.solverBG);
        pass.setBindGroup(1, customTilde ? this.modeBGs.prepCustomTilde : this.modeBGs.prepDefault);
        pass.setPipeline(p.prepStepKinematics);
        pass.dispatchWorkgroups(lvl.wgVerts);
        pass.setPipeline(p.updateFrictionContacts);
        pass.dispatchWorkgroups(lvl.wgVerts);
      }
      for (let sub = 0; sub < NEWTON_CHUNK_ITERS; sub++) {
        this._encodeNewtonIterationOnPass(pass, lvl, pcgChunk, lsCount, selfEnabled);
      }
      pass.end();
      this.device.queue.submit([enc.finish()]);
      status = await this._readSimStatus(lvl);
      if (!status.newtonActive || status.newtonIter >= maxNewton) {
        break;
      }
    }

    // Finalize velocities & refresh clean energy breakdown at final VV_POS in one compute pass
    const encEnd = this.device.createCommandEncoder({ label: 'clothFinalizeStep' });
    const passEnd = encEnd.beginComputePass();
    passEnd.setBindGroup(0, lvl.solverBG);
    passEnd.setBindGroup(1, this.modeBGs.posEvalOnly);
    passEnd.setPipeline(p.finalizeStepVelocities);
    passEnd.dispatchWorkgroups(lvl.wgVerts);
    this._encodeEvalLevelOnPass(passEnd, lvl, 'posEvalOnly', false, false, false);
    passEnd.end();
    this.device.queue.submit([encEnd.finish()]);

    lvl.state.elapsedTime = elapsed + dt;
    this.simVersion++;
    status = await this._readSimStatus(lvl);
    this.lastSimMs = performance.now() - t0;

    return status;
  }

  /**
   * Synchronous fire-and-forget GPU forward simulation step (SPH-aligned):
   * encodes the full substep Newton/PCG/LS loop in a single ComputePass,
   * submits immediately with zero blocking mapAsync, and reads timing/stats asynchronously.
   */
  stepSync(dt, substeps = 1) {
    if (!this.isReady) return false;
    const fineLvl = this.levels[this.finestLevel];
    if (!fineLvl) return false;

    const p = this.pipelines;
    const selfEnabled = (this.energyMask & (1 << 6)) !== 0 && this.runtimeParams.enableSelfCollision;
    const needCube = fineLvl.state.cube.enabled && (!p.evalClothEdges || !p.ccdCubePT || !p.ccdCubeEE);
    const needSelf = selfEnabled && (!p.evalSelfPairs || !p.ccdSelfPT || !p.ccdSelfEE);
    if (needCube || needSelf) {
      this.ensureActiveFeatures().then(() => {
        this.onFeaturesReady?.();
      });
      return false;
    }

    const nSubs = Math.max(1, substeps | 0);
    const subDt = dt / nSubs;
    const recordStart = performance.now();
    const hasBarrier = (this.energyMask & (1 << 6)) !== 0 && (fineLvl.state.hasFloor || fineLvl.state.cube.enabled || selfEnabled);
    const hasMovingDBC = this.sceneId === SCENE_ID.ClothTwist;
    const maxForwardNewton = Math.min(this.runtimeParams.maxNewtonIters, (hasBarrier || hasMovingDBC) ? 28 : 6);
    const pcgCount = fineLvl.nV <= 150 ? 28 : (hasBarrier ? 56 : 36);
    const lsCount = hasBarrier ? 14 : 3;

    const epochAtSubmit = this._sceneEpoch;
    const doTiming =
      this.hasTimestampQuery && !this._timingPending && this.tsReadBuf?.mapState === 'unmapped';
    const doStats = !this._statsPending && this.asyncStatsReadBuf?.mapState === 'unmapped';
    if (doTiming) this._timingPending = true;
    if (doStats) this._statsPending = true;

    for (let s = 0; s < nSubs; s++) {
      const elapsed = fineLvl.state.elapsedTime ?? 0.0;
      this._syncTwistDBCTargets(fineLvl, elapsed + subDt);
      this._uploadLevelParams(fineLvl, subDt, elapsed);

      const enc = this.device.createCommandEncoder({ label: `clothForward_${s}` });
      const passDesc = {};
      if (doTiming && s === 0 && this.tsQuerySet) {
        passDesc.timestampWrites = {
          querySet: this.tsQuerySet,
          beginningOfPassWriteIndex: 0,
          endOfPassWriteIndex: 1,
        };
      }
      const pass = enc.beginComputePass(passDesc);
      pass.setBindGroup(0, fineLvl.solverBG);
      pass.setBindGroup(1, this.modeBGs.prepDefault);
      pass.setPipeline(p.prepStepKinematics);
      pass.dispatchWorkgroups(fineLvl.wgVerts);
      pass.setPipeline(p.updateFrictionContacts);
      pass.dispatchWorkgroups(fineLvl.wgVerts);

      for (let it = 0; it < maxForwardNewton; it++) {
        this._encodeNewtonIterationOnPass(pass, fineLvl, pcgCount, lsCount, selfEnabled);
      }

      pass.setBindGroup(0, fineLvl.solverBG);
      pass.setBindGroup(1, this.modeBGs.posEvalOnly);
      pass.setPipeline(p.finalizeStepVelocities);
      pass.dispatchWorkgroups(fineLvl.wgVerts);
      this._encodeEvalLevelOnPass(pass, fineLvl, 'posEvalOnly', false, false, false);
      pass.end();

      if (doTiming && s === 0 && this.tsQuerySet) {
        enc.resolveQuerySet(this.tsQuerySet, 0, 2, this.tsResolveBuf, 0);
        enc.copyBufferToBuffer(this.tsResolveBuf, 0, this.tsReadBuf, 0, 16);
      }
      if (doStats && s === nSubs - 1) {
        enc.copyBufferToBuffer(fineLvl.simStateBuf, 0, this.asyncStatsReadBuf, 0, 192);
      }
      this.device.queue.submit([enc.finish()]);
      fineLvl.state.elapsedTime = elapsed + subDt;
    }

    this.simVersion++;
    this.stats.stepCount += 1;
    this._gpuInFlight = true;

    this.device.queue.onSubmittedWorkDone().then(() => {
      if (epochAtSubmit === this._sceneEpoch) {
        this._gpuInFlight = false;
        if (!this.hasTimestampQuery || this.lastSimMs === 0) {
          this.lastSimMs = performance.now() - recordStart;
        }
        this.onGpuStepComplete?.(this.lastSimMs);
      }
      if (doTiming && this.tsReadBuf) {
        this.tsReadBuf.mapAsync(GPUMapMode.READ).then(() => {
          const times = new BigUint64Array(this.tsReadBuf.getMappedRange());
          const deltaNs = Number(times[1] - times[0]);
          this.tsReadBuf.unmap();
          if (epochAtSubmit === this._sceneEpoch && Number.isFinite(deltaNs) && deltaNs >= 0) {
            this.lastSimMs = (deltaNs * 1e-6) * nSubs;
            this.onGpuTiming?.(this.lastSimMs);
          }
          this._timingPending = false;
        }).catch(() => {
          this._timingPending = false;
        });
      }
      if (doStats && this.asyncStatsReadBuf) {
        this.asyncStatsReadBuf.mapAsync(GPUMapMode.READ).then(() => {
          const st = this._parseSimStatus(this.asyncStatsReadBuf.getMappedRange());
          this.asyncStatsReadBuf.unmap();
          if (epochAtSubmit === this._sceneEpoch) {
            this._applyStatsSnapshot(st);
            this.onAsyncStats?.(this.getStatusSnapshot(), this.lastSimMs);
          }
          this._statsPending = false;
        }).catch(() => {
          this._statsPending = false;
        });
      }
    }).catch(() => {
      if (epochAtSubmit === this._sceneEpoch) this._gpuInFlight = false;
      if (doTiming) this._timingPending = false;
      if (doStats) this._statsPending = false;
    });

    return true;
  }

  async step(dt, substeps = 1) {
    const fineLvl = this.levels[this.finestLevel];
    if (!fineLvl) return null;
    const nSubs = Math.max(1, substeps | 0);
    const subDt = dt / nSubs;
    let st = null;
    const t0 = performance.now();
    for (let s = 0; s < nSubs; s++) {
      st = await this._solveLevelStep(fineLvl, subDt, false);
    }
    this.lastSimMs = performance.now() - t0;
    this.stats.stepCount += 1;
    this._applyStatsSnapshot(st);
    return this.getStatusSnapshot();
  }

  async _resetAllLevelKinematicsOnGpu() {
    const d = this.device;
    const enc = d.createCommandEncoder({ label: 'resetKinematics' });
    for (const lvl of this.levels) {
      const nV = lvl.nV;
      const nPad = lvl.nPad;
      // Copy restPos4 -> VV_POS, VV_PREV_POS, VV_TILDE_X; initVel4 -> VV_VEL
      enc.copyBufferToBuffer(lvl.restBuf, lvl.restOffsets[0] * 4, lvl.vertVecBuf, 0, nV * 16);
      enc.copyBufferToBuffer(lvl.restBuf, lvl.restOffsets[0] * 4, lvl.vertVecBuf, nPad * 16, nV * 16);
      enc.copyBufferToBuffer(lvl.restBuf, lvl.restOffsets[0] * 4, lvl.vertVecBuf, 2 * nPad * 16, nV * 16);
      enc.copyBufferToBuffer(lvl.restBuf, lvl.restOffsets[6] * 4, lvl.vertVecBuf, 3 * nPad * 16, nV * 16);
      // Reset kDBC = 1e6 in simStateBuf
      d.queue.writeBuffer(lvl.simStateBuf, 48, new Float32Array([1e6]));
      lvl.state.elapsedTime = 0.0;
      this._syncTwistDBCTargets(lvl, 0.0);
    }
    d.queue.submit([enc.finish()]);
  }

  async _capturePositionsSnapshot(lvl) {
    if (!lvl.posReadBuf) {
      lvl.posReadBuf = this.device.createBuffer({
        size: lvl.nV * 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }
    const readBuf = lvl.posReadBuf;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(lvl.vertVecBuf, 0, readBuf, 0, lvl.nV * 16);
    this.device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const f4 = new Float32Array(readBuf.getMappedRange());
    const out = new Float32Array(lvl.nV * 4);
    out.set(f4);
    readBuf.unmap();
    return out;
  }

  // -------------------------------------------------------------------------
  // Phase 2: Progressive Dynamics Rollout (0 -> 1 -> ... -> L)
  // -------------------------------------------------------------------------
  async startProgressiveRollout(hierarchyLevels, numSteps, dt) {
    await this.ensureProgressiveInversePipelines();
    this.initScene(this.sceneId, this.nSeg, hierarchyLevels, {
      allocateProlong: true,
      allocateSensitivity: false,
    });
    await this.ensureActiveFeatures();
    await this._resetAllLevelKinematicsOnGpu();
    const L = this.finestLevel;
    this.pdState = {
      running: true,
      activeLevel: 0,
      lastSteppedLevel: 0,
      finestLevel: L,
      currentStep: 0,
      targetSteps: Math.max(1, numSteps | 0),
      dt,
      newtonItersByLevel: new Array(L + 1).fill(0),
      pcgItersByLevel: new Array(L + 1).fill(0),
      vertexCountByLevel: this.levels.map((l) => l.nV),
      stepTimeSumByLevel: new Array(L + 1).fill(0),
      stepCountByLevel: new Array(L + 1).fill(0),
      elapsedMs: 0,
      startTimeMs: performance.now(),
      trajectories: Array.from({ length: L + 1 }, () => []),
      finestTrajectory: [],
      loadedFrame: 0,
    };
    // Record frame 0 rest state across all levels
    for (let l = 0; l <= L; l++) {
      const snap = await this._capturePositionsSnapshot(this.levels[l]);
      this.pdState.trajectories[l].push(snap);
    }
    this.pdState.finestTrajectory = this.pdState.trajectories[L];
    this.stats.stepCount = 0;
    this.simVersion++;
  }

  async stepProgressiveRollout() {
    const pd = this.pdState;
    if (!pd.running) return { stillRunning: false, snapshot: this.getStatusSnapshot() };

    const l = pd.activeLevel;
    const lvl = this.levels[l];
    const stepIdx = pd.currentStep;

    let useCustomTilde = false;
    if (l > 0) {
      const prevLvl = this.levels[l - 1];
      const x0 = pd.trajectories[l - 1][stepIdx];
      const x1 = pd.trajectories[l - 1][stepIdx + 1];
      if (x0 && x1) {
        this.device.queue.writeBuffer(prevLvl.miscBuf, 0, x0);
        this.device.queue.writeBuffer(prevLvl.miscBuf, prevLvl.nPad * 16, x1);
        this._writeProlongBuf(prevLvl, prevLvl.uVelPro, { fineTargetLevel: lvl, dt: pd.dt });
        const enc = this.device.createCommandEncoder({ label: 'velPro' });
        const pass = enc.beginComputePass();
        pass.setBindGroup(0, prevLvl.prolongNextBG);
        pass.setPipeline(this.piPipelines.velProBuildTildeX);
        pass.dispatchWorkgroups(lvl.wgVerts);
        pass.end();
        this.device.queue.submit([enc.finish()]);
        useCustomTilde = true;
      }
    }

    const t0 = performance.now();
    const st = await this._solveLevelStep(lvl, pd.dt, useCustomTilde);
    const stepMs = performance.now() - t0;
    this.lastSimMs = stepMs;

    pd.lastSteppedLevel = l;
    pd.newtonItersByLevel[l] += st.newtonIter;
    pd.pcgItersByLevel[l] += st.lastPcgIters;
    pd.stepTimeSumByLevel[l] += stepMs;
    pd.stepCountByLevel[l] += 1;
    pd.currentStep += 1;

    const snap = await this._capturePositionsSnapshot(lvl);
    pd.trajectories[l].push(snap);

    // Prolongate coarse frame onto finest mesh for Prolonged Mesh render toggle
    if (l < pd.finestLevel) {
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setBindGroup(0, lvl.prolongPosBG);
      pass.setPipeline(this.piPipelines.prolongateVec);
      pass.dispatchWorkgroups(this.levels[pd.finestLevel].wgVerts);
      pass.end();
      this.device.queue.submit([enc.finish()]);
    }

    this.stats.stepCount = pd.currentStep;
    this.stats.newtonIters = st.newtonIter;
    this.stats.pcgIters = st.lastPcgIters;
    this.stats.totalEnergy = st.totalEnergy;
    this.stats.energyInertia = st.energyInertia;
    this.stats.energyGravity = st.energyGravity;
    this.stats.energyDBC = st.energyDBC;
    this.stats.energyMembrane = st.energyMembrane;
    this.stats.energyBending = st.energyBending;
    this.stats.energyWind = st.energyWind;
    this.stats.energyBarrier = st.energyBarrier;
    this.stats.energyFriction = st.energyFriction;

    if (pd.currentStep >= pd.targetSteps) {
      if (pd.activeLevel < pd.finestLevel) {
        pd.activeLevel += 1;
        pd.currentStep = 0;
      } else {
        pd.running = false;
        pd.elapsedMs = performance.now() - pd.startTimeMs;
      }
    }
    return { stillRunning: pd.running, stepMs, snapshot: this.getStatusSnapshot() };
  }

  loadRolloutFrame(frameIdx) {
    const pd = this.pdState;
    const fineLvl = this.levels[this.finestLevel];
    if (!fineLvl || !pd.finestTrajectory || pd.finestTrajectory.length === 0) return false;
    const idx = Math.max(0, Math.min(frameIdx | 0, pd.finestTrajectory.length - 1));
    const frame4 = pd.finestTrajectory[idx];
    this.device.queue.writeBuffer(fineLvl.vertVecBuf, 0, frame4);
    pd.loadedFrame = idx;
    this.simVersion++;
    return true;
  }

  // -------------------------------------------------------------------------
  // Phase 3: GPU Inverse Dynamics & Unified Progressive Inverse Pipeline
  // -------------------------------------------------------------------------
  _paramDimension(paramType) {
    if (paramType === 2) return 6;
    if (paramType === 3) return 12;
    return 3;
  }

  _extractTheta(paramType) {
    const p = this.runtimeParams;
    if (paramType === 0) return [p.initVelX, p.initVelY, p.initVelZ];
    if (paramType === 1) return [p.windX, p.windY, p.windZ];
    if (paramType === 2) return [p.initVelX, p.initVelY, p.initVelZ, p.windX, p.windY, p.windZ];
    return [
      p.initVelX, p.initVelY, p.initVelZ,
      p.initVelX, p.initVelY, p.initVelZ,
      p.initVelX, p.initVelY, p.initVelZ,
      p.initVelX, p.initVelY, p.initVelZ,
    ];
  }

  _applyTheta(paramType, theta) {
    const p = this.runtimeParams;
    if (paramType === 0) {
      p.initVelX = theta[0]; p.initVelY = theta[1]; p.initVelZ = theta[2];
    } else if (paramType === 1) {
      p.windX = theta[0]; p.windY = theta[1]; p.windZ = theta[2];
      if (p.windType === 0) p.windType = 1;
    } else if (paramType === 2) {
      p.initVelX = theta[0]; p.initVelY = theta[1]; p.initVelZ = theta[2];
      p.windX = theta[3]; p.windY = theta[4]; p.windZ = theta[5];
      if (p.windType === 0) p.windType = 1;
    }
    for (const lvl of this.levels) {
      this._applyRuntimeParamsToState(lvl.state);
      let iv4;
      if (paramType === 3) {
        const iv3 = applyCornerVelocities(lvl.nSeg, lvl.nV, theta);
        iv4 = packVec3ToVec4(iv3, lvl.nV);
      } else {
        iv4 = new Float32Array(lvl.nV * 4);
        for (let i = 0; i < lvl.nV; i++) {
          iv4[i * 4 + 0] = p.initVelX;
          iv4[i * 4 + 1] = p.initVelY;
          iv4[i * 4 + 2] = p.initVelZ;
        }
      }
      this.device.queue.writeBuffer(lvl.restBuf, lvl.restOffsets[6] * 4, iv4);
    }
  }

  async _evaluateRolloutAndGradient(level, cfg, theta, theta0, storeTraj) {
    const epochAtStart = this._sceneEpoch;
    const inv = this.invState;
    const lvl = this.levels[level];
    const fineLvl = this.levels[this.finestLevel];
    const dim = this._paramDimension(cfg.paramType);
    const dt = cfg.dt;
    const nSteps = cfg.numSteps;

    this._applyTheta(cfg.paramType, theta);
    await this._resetAllLevelKinematicsOnGpu();

    // Init G_pos = 0, G_vel for parameter type
    this._writeProlongBuf(lvl, lvl.uSensInit, { colIdx: cfg.paramType, dim: lvl.nSeg });
    const encInit = this.device.createCommandEncoder();
    const pInit = encInit.beginComputePass();
    pInit.setBindGroup(0, lvl.sensInitBG);
    pInit.setPipeline(this.piPipelines.initSensConditions);
    pInit.dispatchWorkgroups(lvl.wgVerts);
    pInit.end();
    if (level < this.finestLevel) {
      const pPr0 = encInit.beginComputePass();
      pPr0.setBindGroup(0, lvl.prolongPosBG);
      pPr0.setPipeline(this.piPipelines.prolongateVec);
      pPr0.dispatchWorkgroups(fineLvl.wgVerts);
      pPr0.end();
    }
    this.device.queue.submit([encInit.finish()]);

    this.stats.stepCount = 0;
    this.simVersion++;

    const hasWind = cfg.paramType === 1 || cfg.paramType === 2;
    const windColOffset = cfg.paramType === 2 ? 3 : 0;
    const windEnabled = hasWind && (this.energyMask & (1 << 5)) !== 0;

    if (storeTraj) {
      this.pdState.finestTrajectory = [];
      const snap0 = await this._capturePositionsSnapshot(level < this.finestLevel ? fineLvl : lvl);
      this.pdState.finestTrajectory.push(snap0);
    }

    if (this.onInverseRolloutStep) {
      await this.onInverseRolloutStep(
        {
          iteration: (inv?.iteration ?? 0) + 1,
          maxIters: cfg.maxIters,
          activeLevel: level,
          finestLevel: this.finestLevel,
          step: 0,
          numSteps: nSteps,
          snapshot: this.getStatusSnapshot(),
        },
        epochAtStart
      );
      if (this._sceneEpoch !== epochAtStart) {
        return { loss: 0, grad: new Array(dim).fill(0), aborted: true };
      }
    }

    for (let step = 0; step < nSteps; step++) {
      const tStep = lvl.state.elapsedTime ?? 0.0;
      let windFactor = 0.0;
      if (windEnabled) {
        if (this.runtimeParams.windType === 1) windFactor = 1.0;
        else if (this.runtimeParams.windType === 2) {
          windFactor = 0.5 * (Math.sin(2.0 * tStep) + 1.0);
        }
      }

      const st = await this._solveLevelStep(lvl, dt, false);
      this._applyStatsSnapshot(st);
      this.stats.stepCount = step + 1;

      // Assemble unprojected end-of-step Hessian at VV_POS (with SPD fallback per column if needed)
      if (lvl.level < this.finestLevel) {
        this._uploadLevelParams(fineLvl, dt, lvl.state.elapsedTime ?? 0.0);
      }
      let usePD = false;
      const assembleHessian = (projPD) => {
        const encH = this.device.createCommandEncoder();
        const pH = encH.beginComputePass();
        pH.setBindGroup(0, lvl.solverBG);
        pH.setBindGroup(1, projPD ? this.modeBGs.posGradHessAlwaysPD : this.modeBGs.posGradHessRaw);
        pH.setPipeline(this.pipelines.updateDbcSatisfaction);
        pH.dispatchWorkgroups(lvl.wgVerts);
        pH.setPipeline(this.pipelines.checkAllDbcSatisfied);
        pH.dispatchWorkgroups(1);
        pH.end();
        this._encodeEvalLevel(encH, lvl, projPD ? 'posGradHessAlwaysPD' : 'posGradHessRaw', false, false, true);
        this.device.queue.submit([encH.finish()]);
      };
      assembleHessian(false);

      const solveSensColPcg = async (needInit) => {
        const batch = 16;
        let doneIters = 0;
        if (needInit) {
          this.device.queue.writeBuffer(lvl.simStateBuf, 0, new Uint32Array([1]));
          const encS = this.device.createCommandEncoder();
          const pInitC = encS.beginComputePass();
          pInitC.setBindGroup(0, lvl.solverBG);
          pInitC.setBindGroup(1, this.modeBGs.pcgSensInit);
          pInitC.setPipeline(this.pipelines.pcgInit);
          pInitC.dispatchWorkgroups(lvl.wgVerts);
          pInitC.setPipeline(this.pipelines.finalizePcgInit);
          pInitC.dispatchWorkgroups(1);
          pInitC.end();
          this._encodePcgIterations(encS, lvl, batch);
          this.device.queue.submit([encS.finish()]);
          doneIters = batch;
        }
        let st = await this._readSimStatus(lvl);
        while (st.pcgActive && doneIters < 64) {
          const encMore = this.device.createCommandEncoder();
          this._encodePcgIterations(encMore, lvl, batch);
          this.device.queue.submit([encMore.finish()]);
          doneIters += batch;
          st = await this._readSimStatus(lvl);
        }
        return st;
      };

      let sensPcgIters = 20;
      const encodeSensCol = (pass, col, numPcg) => {
        pass.setBindGroup(0, lvl.sensColBGs[col]);
        pass.setPipeline(this.piPipelines.buildSensitivityRHS);
        pass.dispatchWorkgroups(lvl.wgVerts);

        pass.setBindGroup(0, lvl.solverBG);
        pass.setBindGroup(1, this.modeBGs.pcgSensInit);
        pass.setPipeline(this.pipelines.pcgInit);
        pass.dispatchWorkgroups(lvl.wgVerts);
        pass.setPipeline(this.pipelines.finalizePcgInit);
        pass.dispatchWorkgroups(1);

        this._encodePcgIterationsOnPass(pass, lvl, numPcg);

        pass.setBindGroup(0, lvl.sensColBGs[col]);
        pass.setPipeline(this.piPipelines.commitSensitivityCol);
        pass.dispatchWorkgroups(lvl.wgVerts);
      };

      for (let col = 0; col < dim; col++) {
        this._writeProlongBuf(lvl, lvl.uSensCols[col], {
          colIdx: col,
          dim,
          dt,
          hasWind: windEnabled,
          windColOffset,
          windFactor,
        });
      }

      // Run col 0 first with adaptive check + SPD fallback check; then batch remaining cols in 1 ComputePass
      this.device.queue.writeBuffer(lvl.simStateBuf, 0, new Uint32Array([1]));
      const enc0 = this.device.createCommandEncoder();
      const pass0 = enc0.beginComputePass();
      pass0.setBindGroup(0, lvl.sensColBGs[0]);
      pass0.setPipeline(this.piPipelines.buildSensitivityRHS);
      pass0.dispatchWorkgroups(lvl.wgVerts);

      pass0.setBindGroup(0, lvl.solverBG);
      pass0.setBindGroup(1, this.modeBGs.pcgSensInit);
      pass0.setPipeline(this.pipelines.pcgInit);
      pass0.dispatchWorkgroups(lvl.wgVerts);
      pass0.setPipeline(this.pipelines.finalizePcgInit);
      pass0.dispatchWorkgroups(1);

      this._encodePcgIterationsOnPass(pass0, lvl, sensPcgIters);
      pass0.end();
      this.device.queue.submit([enc0.finish()]);

      let st0 = await this._readSimStatus(lvl);
      let doneIters = sensPcgIters;
      while (st0.pcgActive && doneIters < 64) {
        const encMore = this.device.createCommandEncoder();
        this._encodePcgIterations(encMore, lvl, 16);
        this.device.queue.submit([encMore.finish()]);
        doneIters += 16;
        st0 = await this._readSimStatus(lvl);
      }
      if (st0.rr > 1e-2 * Math.max(1.0, st0.r0Norm)) {
        usePD = true;
        assembleHessian(true);
        st0 = await solveSensColPcg(true);
        doneIters = Math.max(doneIters, st0.pcgIter || 32);
      }
      sensPcgIters = Math.max(16, Math.min(64, (st0.pcgIter || sensPcgIters) + 4));

      const encBatch = this.device.createCommandEncoder();
      const passBatch = encBatch.beginComputePass();
      passBatch.setBindGroup(0, lvl.sensColBGs[0]);
      passBatch.setPipeline(this.piPipelines.commitSensitivityCol);
      passBatch.dispatchWorkgroups(lvl.wgVerts);

      for (let col = 1; col < dim; col++) {
        encodeSensCol(passBatch, col, sensPcgIters);
      }
      passBatch.end();
      this.device.queue.submit([encBatch.finish()]);

      if (level < this.finestLevel) {
        const encP = this.device.createCommandEncoder();
        const pP = encP.beginComputePass();
        pP.setBindGroup(0, lvl.prolongPosBG);
        pP.setPipeline(this.piPipelines.prolongateVec);
        pP.dispatchWorkgroups(fineLvl.wgVerts);
        pP.end();
        this.device.queue.submit([encP.finish()]);
        this.simVersion++;
      }
      if (storeTraj) {
        const snap = await this._capturePositionsSnapshot(level < this.finestLevel ? fineLvl : lvl);
        this.pdState.finestTrajectory.push(snap);
      }
      if (this.onInverseRolloutStep) {
        await this.onInverseRolloutStep(
          {
            iteration: (inv?.iteration ?? 0) + 1,
            maxIters: cfg.maxIters,
            activeLevel: level,
            finestLevel: this.finestLevel,
            step: step + 1,
            numSteps: nSteps,
            snapshot: this.getStatusSnapshot(),
          },
          epochAtStart
        );
        if (this._sceneEpoch !== epochAtStart) {
          return { loss: 0, grad: new Array(dim).fill(0), aborted: true };
        }
      }
    }

    // Prolongate G_pos columns if level < L, then compute target loss & grad
    const encObj = this.device.createCommandEncoder();
    if (level < this.finestLevel) {
      for (let col = 0; col < dim; col++) {
        const pS = encObj.beginComputePass();
        pS.setBindGroup(0, lvl.sensColBGs[col]);
        pS.setPipeline(this.piPipelines.prolongateSensCol);
        pS.dispatchWorkgroups(fineLvl.wgVerts);
        pS.end();
      }
    }
    this._writeProlongBuf(lvl, lvl.uEvalObj, { dim });
    const pObj = encObj.beginComputePass();
    pObj.setBindGroup(0, lvl.evalObjBG);
    pObj.setPipeline(this.piPipelines.evalTargetObjective);
    pObj.dispatchWorkgroups(1);
    pObj.end();
    encObj.copyBufferToBuffer(lvl.miscBuf, 13 * fineLvl.nPad * 16, this.lossReadBuf, 0, 64);
    this.device.queue.submit([encObj.finish()]);

    await this.lossReadBuf.mapAsync(GPUMapMode.READ);
    const outF = new Float32Array(this.lossReadBuf.getMappedRange().slice(0));
    this.lossReadBuf.unmap();

    let loss = outF[0];
    const grad = new Array(dim).fill(0);
    for (let d = 0; d < dim; d++) {
      grad[d] = outF[4 + d] + cfg.regWeight * (theta[d] - theta0[d]);
      loss += 0.5 * cfg.regWeight * (theta[d] - theta0[d]) * (theta[d] - theta0[d]);
    }
    return { loss, grad };
  }

  async startInverseOpt(cfg) {
    await this.ensureProgressiveInversePipelines();
    this.initScene(this.sceneId, this.nSeg, cfg.hierarchyLevels, {
      allocateProlong: true,
      allocateSensitivity: true,
    });
    await this.ensureActiveFeatures();
    const L = this.finestLevel;
    const theta0 = this._extractTheta(cfg.paramType);
    this.invState = {
      running: true,
      config: { ...cfg },
      theta: [...theta0],
      theta0: [...theta0],
      grad: new Array(theta0.length).fill(0),
      bestTheta: [...theta0],
      bestLoss: 1e30,
      iteration: 0,
      activeLevel: 0,
      finestLevel: L,
      itersAtLevel: 0,
      prevLevelLoss: 1e30,
      lrScale: 1.0,
      adamM: new Array(theta0.length).fill(0),
      adamV: new Array(theta0.length).fill(0),
      adamStep: 0,
      lbfgsS: [],
      lbfgsY: [],
      lbfgsLastTheta: [],
      lbfgsLastGrad: [],
      hasLbfgsPrev: false,
      loss: 0,
      gradNorm: 0,
      elapsedMs: 0,
      startTimeMs: performance.now(),
      history: [],
    };
    return await this.stepInverseOpt();
  }

  _advanceInverseTheta() {
    const iv = this.invState;
    const cfg = iv.config;
    const dim = iv.theta.length;
    const lr = cfg.learningRate * iv.lrScale;
    const g = iv.grad;
    const step = new Array(dim).fill(0);

    if (cfg.optimizerType === 1) {
      // ADAM
      iv.adamStep += 1;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      const inv1 = 1.0 / (1.0 - Math.pow(b1, iv.adamStep));
      const inv2 = 1.0 / (1.0 - Math.pow(b2, iv.adamStep));
      for (let i = 0; i < dim; i++) {
        iv.adamM[i] = b1 * iv.adamM[i] + (1 - b1) * g[i];
        iv.adamV[i] = b2 * iv.adamV[i] + (1 - b2) * g[i] * g[i];
        step[i] = (-lr * (iv.adamM[i] * inv1)) / (Math.sqrt(iv.adamV[i] * inv2) + eps);
      }
    } else if (cfg.optimizerType === 2) {
      // L-BFGS
      if (iv.hasLbfgsPrev) {
        const s = [], y = [];
        let sy = 0, yy = 0;
        for (let i = 0; i < dim; i++) {
          const si = iv.theta[i] - iv.lbfgsLastTheta[i];
          const yi = g[i] - iv.lbfgsLastGrad[i];
          s.push(si); y.push(yi);
          sy += si * yi; yy += yi * yi;
        }
        if (sy > 1e-12 && yy > 1e-24) {
          if (iv.lbfgsS.length >= 8) { iv.lbfgsS.shift(); iv.lbfgsY.shift(); }
          iv.lbfgsS.push(s); iv.lbfgsY.push(y);
        }
      }
      iv.lbfgsLastTheta = [...iv.theta];
      iv.lbfgsLastGrad = [...g];
      iv.hasLbfgsPrev = true;

      const q = [...g];
      const k = iv.lbfgsS.length;
      const alpha = new Array(k).fill(0);
      const rho = new Array(k).fill(0);
      for (let j = k - 1; j >= 0; j--) {
        let sy = 0, sq = 0;
        for (let i = 0; i < dim; i++) { sy += iv.lbfgsS[j][i] * iv.lbfgsY[j][i]; sq += iv.lbfgsS[j][i] * q[i]; }
        rho[j] = 1.0 / sy;
        alpha[j] = rho[j] * sq;
        for (let i = 0; i < dim; i++) q[i] -= alpha[j] * iv.lbfgsY[j][i];
      }
      let gamma = 1.0;
      if (k > 0) {
        let sy = 0, yy = 0;
        for (let i = 0; i < dim; i++) { sy += iv.lbfgsS[k - 1][i] * iv.lbfgsY[k - 1][i]; yy += iv.lbfgsY[k - 1][i] * iv.lbfgsY[k - 1][i]; }
        if (yy > 1e-20) gamma = Math.max(1e-3, Math.min(10.0, sy / yy));
      }
      for (let i = 0; i < dim; i++) q[i] *= gamma;
      for (let j = 0; j < k; j++) {
        let yq = 0;
        for (let i = 0; i < dim; i++) yq += iv.lbfgsY[j][i] * q[i];
        const beta = rho[j] * yq;
        for (let i = 0; i < dim; i++) q[i] += iv.lbfgsS[j][i] * (alpha[j] - beta);
      }
      const qNorm = Math.hypot(...q);
      const maxStep = Math.max(0.5, lr * 4.0);
      const scale = qNorm > maxStep && qNorm > 1e-12 ? maxStep / qNorm : 1.0;
      for (let i = 0; i < dim; i++) step[i] = -scale * q[i];
    } else {
      // GD
      const gNorm = Math.hypot(...g);
      const cap = Math.max(1.0, lr * 5.0);
      const stepScale = lr * gNorm > cap && gNorm > 1e-12 ? cap / gNorm : lr;
      for (let i = 0; i < dim; i++) step[i] = -stepScale * g[i];
    }

    for (let i = 0; i < dim; i++) iv.theta[i] += step[i];
  }

  async stepInverseOpt() {
    const iv = this.invState;
    if (!iv.running) return { stillRunning: false, stepMs: 0, snapshot: this.getStatusSnapshot() };

    const cfg = iv.config;
    const L = iv.finestLevel;
    let l = iv.activeLevel;

    if (iv.iteration > 0 && l < L) {
      const remIters = cfg.maxIters - iv.iteration;
      const remLevels = L - l;
      const relImprove =
        iv.prevLevelLoss < 1e20 && iv.prevLevelLoss > 1e-12
          ? (iv.prevLevelLoss - iv.loss) / iv.prevLevelLoss
          : 1.0;
      const plateau = iv.itersAtLevel >= 2 && relImprove >= 0 && relImprove < 0.02;
      const tolMet = iv.loss < cfg.lossTol || iv.gradNorm < 1e-7;
      if (remIters <= remLevels || tolMet || plateau) {
        iv.theta = [...iv.bestTheta];
        iv.bestLoss = 1e30;
        iv.prevLevelLoss = 1e30;
        iv.itersAtLevel = 0;
        iv.lrScale = 1.0;
        iv.adamM.fill(0); iv.adamV.fill(0); iv.adamStep = 0;
        iv.lbfgsS = []; iv.lbfgsY = []; iv.hasLbfgsPrev = false;
        l += 1;
        iv.activeLevel = l;
      }
    }

    if (iv.iteration > 0 && iv.itersAtLevel > 0) {
      this._advanceInverseTheta();
    }

    const t0 = performance.now();
    const epochAtStart = this._sceneEpoch;
    const storeTraj = l === L || iv.iteration + 1 >= cfg.maxIters;
    const { loss, grad, aborted } = await this._evaluateRolloutAndGradient(l, cfg, iv.theta, iv.theta0, storeTraj);
    if (aborted || this._sceneEpoch !== epochAtStart) {
      return { stillRunning: false, stepMs: 0, snapshot: null };
    }
    const rolloutMs = performance.now() - t0;
    const gradNorm = Math.hypot(...grad);

    if (iv.itersAtLevel > 0) iv.prevLevelLoss = iv.loss;
    if (loss < iv.bestLoss) {
      iv.bestLoss = loss;
      iv.bestTheta = [...iv.theta];
    } else if (iv.itersAtLevel > 0 && loss > 1.5 * iv.prevLevelLoss) {
      iv.lrScale = Math.max(0.1, iv.lrScale * 0.5);
    }

    iv.grad = grad;
    iv.iteration += 1;
    iv.itersAtLevel += 1;
    iv.loss = loss;
    iv.gradNorm = gradNorm;
    iv.elapsedMs = performance.now() - iv.startTimeMs;
    iv.history.push({ iteration: iv.iteration, level: l, loss, gradNorm, rolloutMs });
    this.lastSimMs = rolloutMs;

    const doneOnFinest = l === L && (loss < cfg.lossTol || gradNorm < 1e-7);
    const budgetExhausted = iv.iteration >= cfg.maxIters;
    if (doneOnFinest || budgetExhausted) {
      if (l === L && iv.bestLoss < loss) {
        await this._evaluateRolloutAndGradient(L, cfg, iv.bestTheta, iv.theta0, true);
        iv.loss = iv.bestLoss;
      }
      this._applyTheta(cfg.paramType, iv.bestTheta);
      iv.theta = [...iv.bestTheta];
      iv.running = false;
    }

    return { stillRunning: iv.running, stepMs: rolloutMs, snapshot: this.getStatusSnapshot() };
  }

  getActiveLevelIndex() {
    if (this.pdState.running) return this.pdState.lastSteppedLevel;
    if (this.invState.running) return this.invState.activeLevel;
    return this.finestLevel;
  }

  getStatusSnapshot() {
    const pd = this.pdState;
    const iv = this.invState;
    const fineLvl = this.levels[this.finestLevel];
    const fineSt = fineLvl?.state;
    const activeLvl = this.levels[this.getActiveLevelIndex()] ?? fineLvl;
    const avgStepMsByLevel = pd.stepTimeSumByLevel.map((s, i) =>
      pd.stepCountByLevel[i] > 0 ? s / pd.stepCountByLevel[i] : 0
    );

    return {
      stats: { ...this.stats },
      collider: fineSt
        ? {
            hasFloor: fineSt.hasFloor,
            floorY: fineSt.floorY,
            cubeEnabled: fineSt.cube.enabled,
            cubeCenterX: fineSt.cube.center[0],
            cubeCenterY: fineSt.cube.center[1],
            cubeCenterZ: fineSt.cube.center[2],
            cubeHalfX: fineSt.cube.halfExtents[0],
            cubeHalfY: fineSt.cube.halfExtents[1],
            cubeHalfZ: fineSt.cube.halfExtents[2],
          }
        : null,
      pdStatus: {
        running: pd.running,
        activeLevel: activeLvl ? activeLvl.level : 0,
        finestLevel: pd.finestLevel,
        levelCount: this.levels.length,
        currentStep: pd.currentStep,
        targetSteps: pd.targetSteps,
        frameCount: pd.finestTrajectory ? pd.finestTrajectory.length : 0,
        elapsedMs: pd.elapsedMs,
        newtonItersByLevel: [...pd.newtonItersByLevel],
        pcgItersByLevel: [...pd.pcgItersByLevel],
        vertexCountByLevel: [...pd.vertexCountByLevel],
        avgStepMsByLevel,
        stepTimeSumByLevel: [...pd.stepTimeSumByLevel],
      },
      inverseStatus: {
        running: iv.running,
        iteration: iv.iteration,
        maxIters: iv.config ? iv.config.maxIters : 0,
        activeLevel: iv.activeLevel,
        finestLevel: iv.finestLevel,
        loss: iv.loss,
        gradNorm: iv.gradNorm,
        elapsedMs: iv.elapsedMs,
        params: [...iv.theta],
        history: iv.history.map((r) => ({ ...r })),
        frameCount: pd.finestTrajectory ? pd.finestTrajectory.length : 0,
      },
    };
  }

  getRenderResources(useProlonged = false) {
    const fineLvl = this.levels[this.finestLevel];
    if (!fineLvl) return null;
    const activeLvl = this.levels[this.getActiveLevelIndex()] ?? fineLvl;
    const useFine = useProlonged || activeLvl.level === fineLvl.level;
    const meshLvl = useFine ? fineLvl : activeLvl;

    return {
      simVersion: this.simVersion,
      meshPosBuf: meshLvl.vertVecBuf,
      meshNormalBuf: meshLvl.normalBuf,
      meshFaceIndexBuf: meshLvl.faceIndexBuf,
      meshFaceIndexCount: meshLvl.nFaces * 3,
      meshVertTriOffsetsBuf: meshLvl.vertTriOffsetsBuf,
      meshVertTriItemsBuf: meshLvl.vertTriItemsBuf,
      meshNumVerts: meshLvl.nV,

      wirePosBuf: activeLvl.vertVecBuf,
      wireNormalBuf: activeLvl.normalBuf,
      wireEdgeIndexBuf: activeLvl.wireEdgeIndexBuf,
      wireEdgeIndexCount: activeLvl.nEdges * 2,

      finePosBuf: fineLvl.vertVecBuf,
      fineNormalBuf: fineLvl.normalBuf,
      pinnedIndexBuf: this.pinnedIndexBuf,
      numPinned: fineLvl.state.pinnedIndices.length,
      targetPosBuf: this.targetPosBuf,
      numTargets: fineLvl.state.targetIndices.length,

      floorY: fineLvl.state.floorY,
      cubeEnabled: fineLvl.state.cube.enabled,
      cubeCenter: fineLvl.state.cube.center,
      cubeHalf: fineLvl.state.cube.halfExtents,
    };
  }

  dispose() {
    this._destroyLevelBuffers();
    this.prolongUniformBuf?.destroy();
    this.mergeModeE0Buf?.destroy();
    this.mergeModeETrialBuf?.destroy();
    this.mergeModeAlwaysBuf?.destroy();
    this.statusReadBuf?.destroy();
    this.asyncStatsReadBuf?.destroy();
    this.lossReadBuf?.destroy();
    this.dummyVertVecBuf?.destroy();
    this.tsQuerySet?.destroy();
    this.tsResolveBuf?.destroy();
    this.tsReadBuf?.destroy();
  }
}
