import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GUI } from 'lil-gui';
import { ClothTriangleRenderer } from './ClothTriangleRenderer.js';
import { initWebGPUContext } from './webgpu/WebGPUContext.js';
import { WebGPUClothSolver } from './webgpu/WebGPUClothSolver.js';
import { WebGPUClothRenderer } from './webgpu/WebGPUClothRenderer.js';
import { WebGPUClothBridge } from './webgpu/WebGPUClothBridge.js';

const SCENE_OPTIONS = {
  'Hanging Cloth': 0,
  'Cloth Toss: Flat Surface': 1,
  'Cloth Toss: Cube': 2,
  'Cloth Twist': 3,
};

const SCENE_DEFAULTS = {
  0: {
    windType: 1,
    windX: 0.0,
    windY: 1.0,
    windZ: 5.0,
    initVelX: 0.0,
    initVelY: 0.0,
    initVelZ: 0.0,
    enableDBC: true,
    enableSelfCollision: false,
    inverseParamType: 1,
    inverseLR: 1.25,
    target: [0, 0.45, 0],
    camera: [1.35, 0.9, 1.85],
  },
  1: {
    windType: 0,
    windX: 0.0,
    windY: 0.0,
    windZ: 0.0,
    initVelX: 0.0,
    initVelY: 0.8,
    initVelZ: 1.8,
    enableDBC: false,
    enableSelfCollision: true,
    inverseParamType: 0,
    inverseLR: 0.25,
    target: [0, -0.1, 0.0],
    camera: [1.85, 0.75, 1.75],
  },
  2: {
    windType: 0,
    windX: 0.0,
    windY: 0.0,
    windZ: 0.0,
    initVelX: 0.0,
    initVelY: 0.6,
    initVelZ: 1.55,
    enableDBC: false,
    enableSelfCollision: true,
    inverseParamType: 0,
    inverseLR: 0.25,
    target: [0, -0.15, 0.05],
    camera: [1.75, 0.65, 1.65],
  },
  3: {
    windType: 0,
    windX: 0.0,
    windY: 0.0,
    windZ: 0.0,
    initVelX: 0.0,
    initVelY: 0.0,
    initVelZ: 0.0,
    enableDBC: true,
    enableSelfCollision: true,
    twistRate: 1.5,
    inverseParamType: 0,
    inverseLR: 0.25,
    target: [0, 0.35, 0.0],
    camera: [1.35, 0.95, 1.85],
  },
};

const WIND_TYPES = {
  Off: 0,
  Constant: 1,
  Sinusoidal: 2,
};

const INVERSE_PARAM_TYPES = {
  'Init Vel (V0)': 0,
  'Wind (WIND)': 1,
  'V0 + Wind': 2,
  'Corner V0 (V0_4)': 3,
};

const OPTIMIZER_TYPES = {
  GD: 0,
  ADAM: 1,
  'L-BFGS': 2,
};

const ENERGY_BITS = {
  INERTIA: 1 << 0,
  GRAVITY: 1 << 1,
  DBC: 1 << 2,
  MEMBRANE: 1 << 3,
  BENDING: 1 << 4,
  WIND: 1 << 5,
  BARRIER: 1 << 6,
  FRICTION: 1 << 7,
};

function computeEnergyMask(params) {
  let mask = 0;
  if (params.enableInertia) mask |= ENERGY_BITS.INERTIA;
  if (params.enableGravity) mask |= ENERGY_BITS.GRAVITY;
  if (params.enableDBC) mask |= ENERGY_BITS.DBC;
  if (params.enableMembrane) mask |= ENERGY_BITS.MEMBRANE;
  if (params.enableBending) mask |= ENERGY_BITS.BENDING;
  if (params.enableWind) mask |= ENERGY_BITS.WIND;
  if (params.enableBarrier) mask |= ENERGY_BITS.BARRIER;
  if (params.enableFriction) mask |= ENERGY_BITS.FRICTION;
  return mask >>> 0;
}

function buildSolverPayload(params) {
  return {
    energyMask: computeEnergyMask(params),
    gravityY: params.gravityY,
    windX: params.windX,
    windY: params.windY,
    windZ: params.windZ,
    windType: params.windType,
    membraneStretch: params.membraneStretch,
    membraneCompress: params.membraneCompress,
    bendingStiffness: params.bendingStiffness,
    newtonTol: params.newtonTol,
    maxNewtonIters: params.maxNewtonIters,
    pcgTol: params.pcgTol,
    kappa: params.kappa,
    dHat: params.dHat,
    muFriction: params.muFriction,
    enableSelfCollision: params.enableSelfCollision,
    initVelX: params.initVelX,
    initVelY: params.initVelY,
    initVelZ: params.initVelZ,
    twistRate: params.twistRate,
  };
}

function updateEnergyPanel(stats) {
  if (!stats) return;
  const solverBadge = document.getElementById('solver-badge');
  const stepCounter = document.getElementById('step-counter');
  const rowsEl = document.getElementById('energy-rows');

  if (solverBadge) {
    solverBadge.textContent = `Newton: ${stats.newtonIters} · PCG: ${stats.pcgIters}`;
  }
  if (stepCounter) {
    stepCounter.textContent = `Step ${stats.stepCount}`;
  }
  if (rowsEl) {
    const entries = [
      ['Inertia', stats.energyInertia],
      ['Gravity', stats.energyGravity],
      ['DBC Pin', stats.energyDBC],
      ['ARAP Membrane', stats.energyMembrane],
      ['Dihedral Bend', stats.energyBending],
      ['Wind', stats.energyWind],
      ['Barrier', stats.energyBarrier ?? 0],
      ['Friction', stats.energyFriction ?? 0],
    ];
    rowsEl.innerHTML =
      entries
        .map(
          ([label, val]) =>
            `<div class="row"><span>${label}</span><span>${Number(val).toExponential(2)}</span></div>`
        )
        .join('') +
      `<div class="row total"><span>Total</span><span>${Number(stats.totalEnergy).toExponential(2)}</span></div>`;
  }
}

function updateLevelIndicator(pdStatus, visible) {
  const badge = document.getElementById('level-badge');
  if (!badge) return;
  if (!visible || !pdStatus) {
    badge.hidden = true;
    return;
  }

  badge.hidden = false;
  const L = Math.max(0, pdStatus.finestLevel ?? 0);
  const active = Math.max(0, Math.min(L, pdStatus.activeLevel ?? L));
  const running = !!pdStatus.running;

  const chips = [];
  for (let l = 0; l <= L; l++) {
    let cls = 'lvl-chip';
    if (l === active) {
      cls += ' active';
    } else if (running && l < active) {
      cls += ' done';
    } else if (!running) {
      cls += ' done';
    }
    chips.push(`<span class="${cls}">${l}</span>`);
  }

  const stepSuffix = running
    ? ` &middot; Step ${pdStatus.currentStep}/${pdStatus.targetSteps}`
    : ' &middot; Done';
  badge.innerHTML =
    `<span>Level: (Coarse)</span>` +
    chips.join('<span>&rarr;</span>') +
    `<span>(Fine)${stepSuffix}</span>`;
}

const LEVEL_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#f472b6'];

function updateLossPanel(invStatus, visible) {
  const panel = document.getElementById('loss-panel');
  const metaEl = document.getElementById('loss-meta');
  const chartEl = document.getElementById('loss-chart');
  const logEl = document.getElementById('loss-log');
  if (!panel) return;
  if (!visible || !invStatus) {
    panel.hidden = true;
    return;
  }

  panel.hidden = false;
  const hist = invStatus.history || [];
  if (metaEl) {
    const modeLabel = invStatus.finestLevel > 0 ? `L${invStatus.activeLevel}/${invStatus.finestLevel}` : 'Direct';
    metaEl.textContent = invStatus.running
      ? `Iter ${invStatus.iteration}/${invStatus.maxIters} · ${modeLabel}`
      : `Done ${invStatus.iteration}/${invStatus.maxIters} · ${(invStatus.elapsedMs / 1000).toFixed(1)}s`;
  }

  if (chartEl) {
    const w = 256;
    const h = 76;
    const padX = 8;
    const padY = 8;
    if (hist.length === 0) {
      chartEl.innerHTML = '';
    } else {
      const logVals = hist.map((r) => Math.log10(Math.max(r.loss, 1e-10)));
      let minLog = Math.min(...logVals);
      let maxLog = Math.max(...logVals);
      if (Math.abs(maxLog - minLog) < 0.25) {
        minLog -= 0.25;
        maxLog += 0.25;
      }
      const n = hist.length;
      const toX = (i) =>
        n === 1 ? w * 0.5 : padX + (i / (n - 1)) * (w - 2 * padX);
      const toY = (lv) =>
        h - padY - ((lv - minLog) / (maxLog - minLog)) * (h - 2 * padY);

      let svg = '';
      for (let i = 1; i < n; i++) {
        const col = LEVEL_COLORS[hist[i].level % LEVEL_COLORS.length];
        svg += `<line x1="${toX(i - 1).toFixed(1)}" y1="${toY(logVals[i - 1]).toFixed(1)}" x2="${toX(i).toFixed(1)}" y2="${toY(logVals[i]).toFixed(1)}" stroke="${col}" stroke-width="2" />`;
      }
      for (let i = 0; i < n; i++) {
        const col = LEVEL_COLORS[hist[i].level % LEVEL_COLORS.length];
        svg += `<circle cx="${toX(i).toFixed(1)}" cy="${toY(logVals[i]).toFixed(1)}" r="2.6" fill="${col}" />`;
      }
      chartEl.innerHTML = svg;
    }
  }

  if (logEl) {
    logEl.innerHTML = hist
      .map((r) => {
        const col = LEVEL_COLORS[r.level % LEVEL_COLORS.length];
        return `<div class="log-row"><span style="color:${col}">#${r.iteration} L${r.level}</span><span>${r.loss.toExponential(3)} · |g|=${r.gradNorm.toExponential(1)}</span></div>`;
      })
      .join('');
    logEl.scrollTop = logEl.scrollHeight;
  }
}

function createHudUpdater() {
  const fpsBadge = document.getElementById('fps-badge');
  const frameSamples = [];
  const FPS_WINDOW_MS = 1000;
  const HUD_UPDATE_MS = 250;
  let lastHudUpdate = 0;
  let wasIdle = false;

  const update = (frameTime, frameMs, stepMs, isStepping, renderCount) => {
    if (fpsBadge && renderCount !== undefined) {
      fpsBadge.dataset.renders = String(renderCount);
    }
    if (frameSamples.length > 0 && frameTime - frameSamples[frameSamples.length - 1].time > 1000) {
      frameSamples.length = 0;
    }
    frameSamples.push({ time: frameTime, frameMs, stepMs, isStepping });
    while (frameSamples.length > 2 && frameTime - frameSamples[0].time > FPS_WINDOW_MS) {
      frameSamples.shift();
    }

    if (!fpsBadge) return;
    if (wasIdle && frameSamples.length < 2) {
      wasIdle = false;
      const simSuffix = isStepping
        ? `${stepMs.toFixed(1)} ms sim`
        : stepMs > 0
          ? `${stepMs.toFixed(1)} ms last sim · paused`
          : 'paused';
      fpsBadge.textContent = `-- FPS · ${frameMs.toFixed(1)} ms frame · ${simSuffix}`;
      lastHudUpdate = frameTime;
      return;
    }

    if (frameSamples.length >= 2 && (wasIdle || frameTime - lastHudUpdate >= HUD_UPDATE_MS)) {
      wasIdle = false;
      const spanMs = frameSamples[frameSamples.length - 1].time - frameSamples[0].time;
      if (spanMs > 0) {
        const fps = ((frameSamples.length - 1) * 1000) / spanMs;
        let frameSum = 0;
        let stepSum = 0;
        let stepCount = 0;
        for (let i = 0; i < frameSamples.length; i++) {
          frameSum += frameSamples[i].frameMs;
          if (frameSamples[i].isStepping) {
            stepSum += frameSamples[i].stepMs;
            stepCount++;
          }
        }
        const avgFrameMs = frameSum / frameSamples.length;
        if (isStepping) {
          const avgStepMs = stepCount > 0 ? stepSum / stepCount : stepMs;
          fpsBadge.textContent =
            `${fps.toFixed(1)} FPS · ${avgFrameMs.toFixed(1)} ms frame · ${avgStepMs.toFixed(1)} ms sim`;
        } else {
          const simText = stepMs > 0 ? `${stepMs.toFixed(1)} ms last sim · paused` : 'paused';
          fpsBadge.textContent = `${fps.toFixed(1)} FPS · ${avgFrameMs.toFixed(1)} ms frame · ${simText}`;
        }
        lastHudUpdate = frameTime;
      }
    }
  };

  const setIdle = (stepMs, renderCount) => {
    frameSamples.length = 0;
    wasIdle = true;
    if (!fpsBadge) return;
    if (renderCount !== undefined) {
      fpsBadge.dataset.renders = String(renderCount);
    }
    const simText = stepMs > 0 ? `${stepMs.toFixed(1)} ms last sim · paused` : 'paused';
    fpsBadge.textContent = `Idle · 0 FPS · ${simText}`;
  };

  return { update, setIdle };
}

async function init() {
  const params = {
    scene: SCENE_OPTIONS['Hanging Cloth'],
    nSeg: 20,
    dt: 0.02,
    substeps: 1,
    paused: false,
    showWireframe: false,
    flatShading: false,
    useProlonged: false,
    showPinned: false,
    showTarget: false,
    showBackdrop: true,

    // 1-by-1 Energy Toggles (Phase 1 + Phase 4)
    enableInertia: true,
    enableGravity: true,
    enableDBC: true,
    enableMembrane: true,
    enableBending: true,
    enableWind: true,
    enableBarrier: true,
    enableFriction: true,

    // Contact & Toss (Phase 4)
    initVelX: 0.0,
    initVelY: 0.0,
    initVelZ: 0.0,
    muFriction: 0.35,
    kappa: 2e5,
    dHat: 0.008,
    enableSelfCollision: false,
    twistRate: 1.5,

    // Physics & Material
    gravityY: -9.81,
    windType: WIND_TYPES.Constant,
    windX: 0.0,
    windY: 1.0,
    windZ: 5.0,
    membraneStretch: 5e5,
    membraneCompress: 5e3,
    bendingStiffness: 2e2,

    // Newton & PCG Solver
    newtonTol: 1e-3,
    maxNewtonIters: 50,
    pcgTol: 1e-6,

    // Progressive Dynamics (Phase 2: paper numbering 0=coarse .. L=fine)
    hierarchyLevels: 2,
    rolloutSteps: 60,
    simulatingLevelText: '2 (Fine)',
    rolloutFrame: 0,
    rolloutSummary: 'Not run',
    avgStepTimeSummary: 'Not run',

    // Inverse Dynamics (Phase 3)
    inverseParamType: INVERSE_PARAM_TYPES['Wind (WIND)'],
    inverseOptimizer: OPTIMIZER_TYPES['L-BFGS'],
    inverseLR: 1.25,
    inverseSteps: 30,
    inverseMaxIters: 15,
    inverseLossTol: 1e-3,
    inverseRegWeight: 1e-4,
    targetAngleDeg: 40,
    inverseLastLoss: 'Not run',
    inverseParamsText: '-',

    stepOnce: () => {},
    reset: () => {},
    runPD: () => {},
    runOptimization: () => {},
  };

  const backendBadge = document.getElementById('backend-badge');
  const wasmNote = document.getElementById('wasm-note');
  const searchParams = new URLSearchParams(window.location.search);
  const forceWasm = searchParams.get('backend') === 'wasm';

  let webgpuCtx = null;
  let webgpuCanvas = null;
  if (!forceWasm) {
    if (backendBadge) backendBadge.textContent = 'Requesting GPU...';
    webgpuCanvas = document.createElement('canvas');
    webgpuCanvas.style.display = 'block';
    webgpuCanvas.style.width = '100%';
    webgpuCanvas.style.height = '100%';
    webgpuCtx = await initWebGPUContext(webgpuCanvas);
    if (!webgpuCtx) {
      webgpuCanvas = null;
    }
  }

  const useWebGPU = Boolean(webgpuCtx);
  const camera = new THREE.PerspectiveCamera(
    45,
    window.innerWidth / window.innerHeight,
    0.05,
    100
  );
  camera.position.set(1.35, 0.9, 1.85);

  let renderer = null;
  let gpuSolver = null;
  let gpuRenderer = null;
  let domCanvas = null;
  let clothRenderer = null;
  let worker = null;

  if (useWebGPU) {
    document.body.appendChild(webgpuCanvas);
    const setCanvasSize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      webgpuCanvas.width = Math.max(1, Math.floor(window.innerWidth * dpr));
      webgpuCanvas.height = Math.max(1, Math.floor(window.innerHeight * dpr));
      return dpr;
    };
    const initDpr = setCanvasSize();
    gpuSolver = new WebGPUClothSolver(webgpuCtx);
    gpuRenderer = new WebGPUClothRenderer(webgpuCtx, {
      showWireframe: params.showWireframe,
      flatShading: params.flatShading,
      useProlonged: params.useProlonged,
      showPinned: params.showPinned,
      showTarget: params.showTarget,
      showBackdrop: params.showBackdrop,
    });
    gpuRenderer.resize(window.innerWidth, window.innerHeight, initDpr);
    domCanvas = webgpuCanvas;
    clothRenderer = {
      setDisplayOptions: (opts) => gpuRenderer.setDisplayOptions(opts),
      updateMesh: () => {},
      render: (cam) => gpuRenderer.render(cam, gpuSolver),
    };
    worker = new WebGPUClothBridge(gpuSolver, gpuRenderer);
    worker.onInitProgress = (done, total) => {
      if (backendBadge) {
        backendBadge.textContent = `Compiling shaders (${done}/${total})...`;
      }
    };
    gpuSolver.onFeaturesReady = () => markDirty();
    window.__clothDebug = {
      backend: 'webgpu',
      solver: gpuSolver,
      renderer: gpuRenderer,
      gpuCtx: webgpuCtx,
      params,
      getStats: () => gpuSolver.getStatusSnapshot(),
      getPositions: () => gpuSolver._capturePositionsSnapshot(gpuSolver.levels[gpuSolver.finestLevel]),
    };
  } else {
    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setClearColor(0x0f1117, 1);
    document.body.appendChild(renderer.domElement);
    domCanvas = renderer.domElement;

    clothRenderer = new ClothTriangleRenderer(renderer, {
      showWireframe: params.showWireframe,
      flatShading: params.flatShading,
      useProlonged: params.useProlonged,
      showPinned: params.showPinned,
      showTarget: params.showTarget,
      showBackdrop: params.showBackdrop,
    });
    worker = new Worker(new URL('./clothWorker.js', import.meta.url), {
      type: 'module',
    });
    window.__clothDebug = {
      backend: 'wasm',
      renderer: clothRenderer,
      params,
      getLastSnapshot: () => lastWasmSnapshot,
    };
  }

  let lastWasmSnapshot = null;
  const controls = new OrbitControls(camera, domCanvas);
  controls.enableDamping = true;
  controls.target.set(0, 0.45, 0);
  controls.update();

  const wasmUrl = new URL('../../shared/cloth.wasm', window.location.href).href;
  let workerBusy = false;
  let pdActive = false;
  let pdUiVisible = false;
  let inverseActive = false;
  let simEpoch = 0;
  let lastStepMs = 0;

  const hud = createHudUpdater();
  let dirty = true;
  let isLoopScheduled = false;
  let pendingNextStep = null; // 'pd' | 'inverse' | null
  let cameraInteracting = false;
  let settleFramesLeft = 0;
  let readyReceived = false;
  let renderCount = 0;
  let lastRenderFrameMs = 0;
  const camLastPos = camera.position.clone();
  const camLastTarget = controls.target.clone();

  const wakeLoop = () => {
    if (!isLoopScheduled) {
      isLoopScheduled = true;
      requestAnimationFrame(tick);
    }
  };

  const markDirty = () => {
    dirty = true;
    wakeLoop();
  };

  if (window.__clothDebug) {
    window.__clothDebug.getRenderCount = () => renderCount;
  }

  if (useWebGPU && gpuSolver) {
    gpuSolver.onGpuStepComplete = (stepMs) => {
      if (pdActive || inverseActive) return;
      if (stepMs > 0) lastStepMs = stepMs;
      const stepEl = document.getElementById('step-counter');
      if (stepEl && gpuSolver.stats) {
        stepEl.textContent = `Step ${gpuSolver.stats.stepCount}`;
      }
      if (!params.paused) {
        wakeLoop();
      } else if (!dirty && !cameraInteracting && settleFramesLeft === 0) {
        hud.setIdle(lastStepMs, renderCount);
      }
    };
    gpuSolver.onGpuTiming = (stepMs) => {
      if (!pdActive && !inverseActive && stepMs > 0) {
        lastStepMs = stepMs;
      }
    };
    gpuSolver.onAsyncStats = (snapshot, stepMs) => {
      if (pdActive || inverseActive) return;
      if (stepMs > 0) lastStepMs = stepMs;
      updateEnergyPanel(snapshot?.stats);
      updateLevelIndicator(snapshot?.pdStatus, pdActive);
      syncLevelText(snapshot?.pdStatus);
    };
    gpuSolver.onInverseRolloutStep = (info) => {
      if (!inverseActive || !info) return Promise.resolve();
      updateEnergyPanel(info.snapshot?.stats);
      if (info.finestLevel > 0) {
        updateLevelIndicator(
          {
            activeLevel: info.activeLevel,
            finestLevel: info.finestLevel,
            running: true,
            currentStep: info.step,
            targetSteps: info.numSteps,
          },
          true
        );
      }
      renderNow();
      return new Promise((resolve) => requestAnimationFrame(() => resolve()));
    };
  }

  let levelTextController = null;
  let rolloutFrameController = null;
  let rolloutSummaryController = null;
  let avgStepTimeSummaryController = null;
  let inverseLastLossController = null;
  let inverseParamsController = null;
  let targetPoseController = null;
  let pausedController = null;

  const syncLevelText = (pdStatus) => {
    if (!levelTextController) return;
    if (!pdUiVisible || !pdStatus) {
      levelTextController.hide();
      return;
    }
    levelTextController.show();
    const L = pdStatus.finestLevel ?? 0;
    const active = pdStatus.activeLevel ?? L;
    const tag = active === 0 && L > 0 ? 'Coarse' : active === L ? 'Fine' : 'Mid';
    params.simulatingLevelText = pdStatus.running
      ? `${active} / ${L} (${tag}) · ${pdStatus.currentStep}/${pdStatus.targetSteps}`
      : `${active} / ${L} (${tag})`;
    levelTextController.updateDisplay();
  };

  const requestStep = () => {
    if (useWebGPU) {
      if (!pdActive && !inverseActive) wakeLoop();
      return;
    }
    if (workerBusy || pdActive || inverseActive) return;
    workerBusy = true;
    worker.postMessage({
      type: 'step',
      dt: params.dt,
      substeps: params.substeps,
    });
  };

  const requestPDStep = () => {
    if (workerBusy || !pdActive) return;
    workerBusy = true;
    worker.postMessage({ type: 'stepPD' });
  };

  const requestInverseStep = () => {
    if (workerBusy || !inverseActive) return;
    workerBusy = true;
    worker.postMessage({ type: 'stepInverseOpt' });
  };

  const syncParams = () => {
    worker.postMessage({
      type: 'setParams',
      params: buildSolverPayload(params),
    });
    markDirty();
  };

  const resetSim = () => {
    simEpoch++;
    workerBusy = false;
    pendingNextStep = null;
    pdActive = false;
    pdUiVisible = false;
    inverseActive = false;
    lastStepMs = 0;
    updateLevelIndicator(null, false);
    updateLossPanel(null, false);
    syncLevelText(null);
    clothRenderer.setDisplayOptions({ showWireframe: params.showWireframe });
    worker.postMessage({
      type: 'reset',
      sceneId: params.scene,
      nSeg: params.nSeg,
      params: buildSolverPayload(params),
      progressive: {
        hierarchyLevels: params.hierarchyLevels,
      },
    });
    if (params.scene === 0 && params.targetAngleDeg !== 40) {
      worker.postMessage({ type: 'setTargetAngle', angleDeg: params.targetAngleDeg });
    }
    markDirty();
  };

  params.stepOnce = () => {
    if (pdActive || inverseActive) return;
    if (useWebGPU) {
      if (!readyReceived || gpuSolver.isBusy || worker.hasPendingOps()) return;
      pdUiVisible = false;
      updateLevelIndicator(null, false);
      syncLevelText(null);
      if (gpuSolver.stepSync(params.dt, params.substeps)) {
        const stepEl = document.getElementById('step-counter');
        if (stepEl) stepEl.textContent = `Step ${gpuSolver.stats.stepCount}`;
        markDirty();
      }
      return;
    }
    if (!workerBusy) {
      pdUiVisible = false;
      updateLevelIndicator(null, false);
      syncLevelText(null);
      requestStep();
    }
  };
  params.reset = resetSim;
  params.runPD = () => {
    simEpoch++;
    workerBusy = true;
    pendingNextStep = null;
    pdActive = true;
    inverseActive = false;
    pdUiVisible = true;
    params.paused = true;
    if (pausedController) pausedController.updateDisplay();
    updateLossPanel(null, false);
    // Show active level's wireframe while PD steps 0 -> 1 -> ... -> L
    clothRenderer.setDisplayOptions({ showWireframe: true });
    worker.postMessage({
      type: 'startPD',
      sceneId: params.scene,
      nSeg: params.nSeg,
      hierarchyLevels: params.hierarchyLevels,
      numSteps: params.rolloutSteps,
      dt: params.dt,
      params: buildSolverPayload(params),
    });
  };
  params.runOptimization = () => {
    simEpoch++;
    workerBusy = true;
    pendingNextStep = null;
    pdActive = false;
    pdUiVisible = false;
    inverseActive = true;
    params.paused = true;
    params.showTarget = true;
    if (pausedController) pausedController.updateDisplay();
    if (targetPoseController) targetPoseController.updateDisplay();
    syncLevelText(null);
    clothRenderer.setDisplayOptions({
      showTarget: true,
      showWireframe: params.showWireframe,
    });
    params.inverseLastLoss = 'Running...';
    if (inverseLastLossController) inverseLastLossController.updateDisplay();
    worker.postMessage({
      type: 'startInverseOpt',
      sceneId: params.scene,
      nSeg: params.nSeg,
      hierarchyLevels: params.hierarchyLevels,
      paramType: params.inverseParamType,
      optimizerType: params.inverseOptimizer,
      numSteps: params.inverseSteps,
      dt: params.dt,
      maxIters: params.inverseMaxIters,
      learningRate: params.inverseLR,
      lossTol: params.inverseLossTol,
      regWeight: params.inverseRegWeight,
      targetAngle: params.targetAngleDeg,
      params: buildSolverPayload(params),
    });
  };

  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.snapshot) lastWasmSnapshot = msg.snapshot;
    if (msg.type === 'ready') {
      if (backendBadge) {
        if (msg.usingWebGPU) {
          backendBadge.textContent = 'WebGPU · WGSL';
        } else {
          backendBadge.textContent = msg.usingWasm ? 'WASM · WebGL2' : 'Scaffold Preview (No WASM)';
        }
      }
      if (wasmNote) {
        if ((msg.usingWebGPU || msg.usingWasm) && !(window.__wgslErrors && window.__wgslErrors.length > 0)) {
          wasmNote.hidden = true;
        } else if (window.__wgslErrors && window.__wgslErrors.length > 0) {
          wasmNote.hidden = false;
          wasmNote.textContent = window.__wgslErrors.slice(0, 3).join(' | ');
        } else {
          wasmNote.hidden = false;
          wasmNote.textContent = msg.lastWasmError
            ? `WASM fallback (${msg.lastWasmError}). Run \`npm run build:wasm:cloth\`.`
            : 'Run `npm run build:wasm:cloth` (Emscripten) to enable the C++/WASM solver.';
        }
      }
      readyReceived = true;
      clothRenderer.updateMesh(msg.snapshot);
      markDirty();
      updateEnergyPanel(msg.snapshot?.stats);
      updateLevelIndicator(msg.snapshot?.pdStatus, pdActive);
      syncLevelText(msg.snapshot?.pdStatus);
      if (!params.paused) requestStep();
    } else if (msg.type === 'frame') {
      workerBusy = false;
      if (pdActive || inverseActive) return; // ignore stale normal frames during PD or Inverse Opt
      if (msg.stepMs > 0) lastStepMs = msg.stepMs;
      clothRenderer.updateMesh(msg.snapshot);
      markDirty();
      updateEnergyPanel(msg.snapshot?.stats);
      updateLevelIndicator(msg.snapshot?.pdStatus, pdActive);
      syncLevelText(msg.snapshot?.pdStatus);
      if (!params.paused && !useWebGPU) requestStep();
    } else if (msg.type === 'pdFrame') {
      if (!pdActive) return;
      workerBusy = false;
      if (msg.stepMs > 0) lastStepMs = msg.stepMs;
      clothRenderer.updateMesh(msg.snapshot);
      markDirty();
      updateEnergyPanel(msg.snapshot?.stats);
      const pd = msg.snapshot?.pdStatus;
      syncLevelText(pd);

      if (msg.stillRunning) {
        updateLevelIndicator(pd, true);
        pendingNextStep = 'pd';
        markDirty();
      } else {
        pendingNextStep = null;
        pdActive = false;
        updateLevelIndicator(null, false);
        clothRenderer.setDisplayOptions({ showWireframe: params.showWireframe });
        markDirty();
        if (pd) {
          const parts = [];
          const stepTimeParts = [];
          let totalStepMs = 0;
          for (let l = 0; l <= pd.finestLevel; l++) {
            parts.push(`L${l}:${pd.newtonItersByLevel[l]}`);
            const avgMs = pd.avgStepMsByLevel?.[l] ?? 0;
            const sumMs = pd.stepTimeSumByLevel?.[l] ?? 0;
            totalStepMs += sumMs;
            const formattedAvg = avgMs < 10 ? avgMs.toFixed(2) : avgMs.toFixed(1);
            stepTimeParts.push(`L${l}:${formattedAvg}ms`);
          }
          params.rolloutSummary = `${parts.join(' → ')} (${pd.elapsedMs.toFixed(0)}ms)`;
          params.avgStepTimeSummary = `${stepTimeParts.join(' → ')} (${totalStepMs.toFixed(0)}ms)`;
          params.rolloutFrame = Math.max(0, pd.frameCount - 1);
          if (rolloutFrameController) {
            rolloutFrameController.max(Math.max(0, pd.frameCount - 1));
            rolloutFrameController.updateDisplay();
          }
          if (rolloutSummaryController) rolloutSummaryController.updateDisplay();
          if (avgStepTimeSummaryController) avgStepTimeSummaryController.updateDisplay();
        }
      }
    } else if (msg.type === 'inverseStepFrame') {
      if (!inverseActive) return;
      workerBusy = false;
      clothRenderer.updateMesh(msg.snapshot);
      updateEnergyPanel(msg.snapshot?.stats);
      const inv = msg.snapshot?.inverseStatus;
      if (inv && inv.finestLevel > 0) {
        updateLevelIndicator(
          {
            activeLevel: inv.activeLevel,
            finestLevel: inv.finestLevel,
            running: true,
            currentStep: msg.rolloutStep ?? 0,
            targetSteps: msg.rolloutNumSteps ?? params.inverseSteps,
          },
          true
        );
      }
      pendingNextStep = 'inverse';
      markDirty();
    } else if (msg.type === 'inverseFrame') {
      if (!inverseActive) return;
      workerBusy = false;
      if (msg.stepMs > 0) lastStepMs = msg.stepMs;
      clothRenderer.updateMesh(msg.snapshot);
      markDirty();
      updateEnergyPanel(msg.snapshot?.stats);

      const inv = msg.snapshot?.inverseStatus;
      if (inv) {
        const thetaStr = (inv.params || []).map((v) => Number(v).toFixed(3)).join(', ');
        console.log(
          `[Inverse] Iter ${inv.iteration}/${inv.maxIters} | Level ${inv.activeLevel}/${inv.finestLevel} | Loss=${Number(inv.loss).toExponential(4)} | |grad|=${Number(inv.gradNorm).toExponential(3)} | rollout=${Number(msg.stepMs).toFixed(1)}ms | theta=[${thetaStr}]`
        );
        params.inverseLastLoss = `#${inv.iteration} (L${inv.activeLevel}): ${Number(inv.loss).toExponential(3)}`;
        params.inverseParamsText = (inv.params || []).map((v) => Number(v).toFixed(2)).join(', ');
        if (inverseLastLossController) inverseLastLossController.updateDisplay();
        if (inverseParamsController) inverseParamsController.updateDisplay();
        updateLossPanel(inv, true);

        if (inv.finestLevel > 0 && msg.stillRunning) {
          updateLevelIndicator(
            {
              activeLevel: inv.activeLevel,
              finestLevel: inv.finestLevel,
              running: true,
              currentStep: inv.iteration,
              targetSteps: inv.maxIters,
            },
            true
          );
        }
      }

      if (msg.stillRunning) {
        pendingNextStep = 'inverse';
        markDirty();
      } else {
        pendingNextStep = null;
        inverseActive = false;
        updateLevelIndicator(null, false);
        if (inv) {
          const p = inv.params || [];
          if (params.inverseParamType === INVERSE_PARAM_TYPES['Wind (WIND)'] && p.length >= 3) {
            params.windType = params.windType === 0 ? 1 : params.windType;
            params.windX = p[0];
            params.windY = p[1];
            params.windZ = p[2];
          } else if (params.inverseParamType === INVERSE_PARAM_TYPES['Init Vel (V0)'] && p.length >= 3) {
            params.initVelX = p[0];
            params.initVelY = p[1];
            params.initVelZ = p[2];
          } else if (params.inverseParamType === INVERSE_PARAM_TYPES['V0 + Wind'] && p.length >= 6) {
            params.initVelX = p[0];
            params.initVelY = p[1];
            params.initVelZ = p[2];
            params.windType = params.windType === 0 ? 1 : params.windType;
            params.windX = p[3];
            params.windY = p[4];
            params.windZ = p[5];
          }
          for (const c of sceneSyncControllers) c.updateDisplay();

          if (rolloutFrameController && inv.frameCount > 0) {
            params.rolloutFrame = Math.max(0, inv.frameCount - 1);
            rolloutFrameController.max(Math.max(0, inv.frameCount - 1));
            rolloutFrameController.updateDisplay();
          }
        }
      }
    } else if (msg.type === 'error') {
      workerBusy = false;
      pendingNextStep = null;
      pdActive = false;
      inverseActive = false;
      pdUiVisible = false;
      updateLevelIndicator(null, false);
      syncLevelText(null);
      console.error('Cloth worker error:', msg.message);
    }
  };

  worker.postMessage({
    type: 'init',
    wasmUrl,
    sceneId: params.scene,
    nSeg: params.nSeg,
    params: buildSolverPayload(params),
    progressive: {
      hierarchyLevels: params.hierarchyLevels,
    },
  });

  // lil-gui controls
  const gui = new GUI({ title: 'Cloth Simulation' });
  const sceneSyncControllers = [];
  const onSceneChange = (sceneId) => {
    const preset = SCENE_DEFAULTS[sceneId];
    if (preset) {
      params.windType = preset.windType;
      params.windX = preset.windX;
      params.windY = preset.windY;
      params.windZ = preset.windZ;
      params.initVelX = preset.initVelX;
      params.initVelY = preset.initVelY;
      params.initVelZ = preset.initVelZ;
      params.enableDBC = preset.enableDBC;
      params.enableSelfCollision = preset.enableSelfCollision;
      if (preset.twistRate !== undefined) params.twistRate = preset.twistRate;
      if (preset.inverseParamType !== undefined) params.inverseParamType = preset.inverseParamType;
      if (preset.inverseLR !== undefined) params.inverseLR = preset.inverseLR;
      for (const c of sceneSyncControllers) c.updateDisplay();
      if (preset.camera) {
        camera.position.set(preset.camera[0], preset.camera[1], preset.camera[2]);
      }
      if (preset.target) {
        controls.target.set(preset.target[0], preset.target[1], preset.target[2]);
      }
      controls.update();
    }
    resetSim();
  };

  const simFolder = gui.addFolder('Simulation');
  simFolder.add(params, 'scene', SCENE_OPTIONS).name('Scene').onChange(onSceneChange);
  simFolder.add(params, 'nSeg', [8, 12, 16, 20, 32]).name('Grid Res').onChange(resetSim);
  simFolder.add(params, 'dt', 0.002, 0.04, 0.002).name('Timestep (dt)');
  simFolder.add(params, 'substeps', 1, 5, 1).name('Substeps');
  pausedController = simFolder
    .add(params, 'paused')
    .name('Paused')
    .onChange((paused) => {
      if (!paused) {
        pendingNextStep = null;
        pdActive = false;
        inverseActive = false;
        pdUiVisible = false;
        updateLevelIndicator(null, false);
        syncLevelText(null);
        clothRenderer.setDisplayOptions({ showWireframe: params.showWireframe });
        requestStep();
        markDirty();
      } else {
        wakeLoop();
      }
    });
  simFolder.add(params, 'stepOnce').name('Step Once');
  simFolder.add(params, 'reset').name('Reset');

  const setDisplayOpt = (opts) => {
    clothRenderer.setDisplayOptions(opts);
    markDirty();
  };

  const viewFolder = gui.addFolder('Display');
  viewFolder
    .add(params, 'showWireframe')
    .name('Wireframe')
    .onChange((v) => setDisplayOpt({ showWireframe: v }));
  viewFolder
    .add(params, 'flatShading')
    .name('Flat Triangles')
    .onChange((v) => setDisplayOpt({ flatShading: v }));
  viewFolder
    .add(params, 'useProlonged')
    .name('Prolonged Mesh')
    .onChange((v) => setDisplayOpt({ useProlonged: v }));
  viewFolder
    .add(params, 'showPinned')
    .name('Pinned Vertices')
    .onChange((v) => setDisplayOpt({ showPinned: v }));
  targetPoseController = viewFolder
    .add(params, 'showTarget')
    .name('Target Pose')
    .onChange((v) => setDisplayOpt({ showTarget: v }));
  viewFolder
    .add(params, 'showBackdrop')
    .name('Floor Grid')
    .onChange((v) => setDisplayOpt({ showBackdrop: v }));

  const energyFolder = gui.addFolder('Active Energies (1-by-1)');
  energyFolder.add(params, 'enableInertia').name('1. Inertia').onChange(syncParams);
  energyFolder.add(params, 'enableGravity').name('2. Gravity').onChange(syncParams);
  sceneSyncControllers.push(energyFolder.add(params, 'enableDBC').name('3. Pinned DBC').onChange(syncParams));
  energyFolder.add(params, 'enableMembrane').name('4. ARAP Membrane').onChange(syncParams);
  energyFolder.add(params, 'enableBending').name('5. Dihedral Bend').onChange(syncParams);
  energyFolder.add(params, 'enableWind').name('6. Wind').onChange(syncParams);
  energyFolder.add(params, 'enableBarrier').name('7. IPC Barrier').onChange(syncParams);
  energyFolder.add(params, 'enableFriction').name('8. IPC Friction').onChange(syncParams);

  const physFolder = gui.addFolder('Physics & Wind');
  physFolder.add(params, 'gravityY', -30, 0, 0.1).name('Gravity Y').onChange(syncParams);
  sceneSyncControllers.push(physFolder.add(params, 'windType', WIND_TYPES).name('Wind Mode').onChange(syncParams));
  sceneSyncControllers.push(physFolder.add(params, 'windX', -30, 30, 0.5).name('Wind X').onChange(syncParams));
  sceneSyncControllers.push(physFolder.add(params, 'windY', -30, 30, 0.5).name('Wind Y').onChange(syncParams));
  sceneSyncControllers.push(physFolder.add(params, 'windZ', -30, 30, 0.5).name('Wind Z').onChange(syncParams));
  physFolder.add(params, 'membraneStretch', 1e2, 2e6, 1e3).name('Stretch k').onChange(syncParams);
  physFolder.add(params, 'membraneCompress', 1, 5e4, 100).name('Compress k').onChange(syncParams);
  physFolder.add(params, 'bendingStiffness', 0, 5e3, 10).name('Bending k').onChange(syncParams);

  const contactFolder = gui.addFolder('Contact, Toss & Twist');
  sceneSyncControllers.push(contactFolder.add(params, 'initVelX', -5, 5, 0.1).name('Init Vel X').onChange(syncParams));
  sceneSyncControllers.push(contactFolder.add(params, 'initVelY', -5, 5, 0.1).name('Init Vel Y').onChange(syncParams));
  sceneSyncControllers.push(contactFolder.add(params, 'initVelZ', -5, 5, 0.1).name('Init Vel Z').onChange(syncParams));
  sceneSyncControllers.push(contactFolder.add(params, 'twistRate', 0, 4, 0.1).name('Twist Rate (rad/s)').onChange(syncParams));
  contactFolder.add(params, 'muFriction', 0, 1, 0.05).name('Friction (mu)').onChange(syncParams);
  contactFolder.add(params, 'kappa', 1e3, 2e6, 1e4).name('Barrier k').onChange(syncParams);
  contactFolder.add(params, 'dHat', 0.002, 0.03, 0.001).name('Barrier dHat').onChange(syncParams);
  sceneSyncControllers.push(contactFolder.add(params, 'enableSelfCollision').name('Self-Collision').onChange(syncParams));

  const solverFolder = gui.addFolder('Newton / PCG');
  solverFolder.add(params, 'maxNewtonIters', 1, 100, 1).name('Max Newton').onChange(syncParams);
  solverFolder.add(params, 'newtonTol', 1e-5, 1e-1, 1e-4).name('Newton Tol').onChange(syncParams);
  solverFolder.add(params, 'pcgTol', 1e-8, 1e-2, 1e-6).name('PCG Tol').onChange(syncParams);

  const pdFolder = gui.addFolder('Progressive Dynamics');
  pdFolder
    .add(params, 'hierarchyLevels', [0, 1, 2, 3, 4])
    .name('Coarse Levels (L)')
    .onChange(() => {
      pendingNextStep = null;
      pdActive = false;
      inverseActive = false;
      pdUiVisible = false;
      updateLevelIndicator(null, false);
      syncLevelText(null);
      worker.postMessage({
        type: 'setProgressive',
        hierarchyLevels: params.hierarchyLevels,
      });
    });
  pdFolder.add(params, 'rolloutSteps', 20, 120, 5).name('Rollout Steps');
  pdFolder.add(params, 'runPD').name('Run PD');
  levelTextController = pdFolder.add(params, 'simulatingLevelText').name('Simulating Level').disable();
  levelTextController.hide();
  rolloutFrameController = pdFolder
    .add(params, 'rolloutFrame', 0, params.rolloutSteps, 1)
    .name('Scrub Frame')
    .onChange((idx) => {
      if (!pdActive && !inverseActive) {
        worker.postMessage({ type: 'loadRolloutFrame', frameIdx: idx });
      }
    });
  rolloutSummaryController = pdFolder.add(params, 'rolloutSummary').name('Newton Summary').disable();
  avgStepTimeSummaryController = pdFolder
    .add(params, 'avgStepTimeSummary')
    .name('Avg Step Time')
    .disable();

  const invFolder = gui.addFolder('Inverse Dynamics');
  sceneSyncControllers.push(
    invFolder.add(params, 'inverseParamType', INVERSE_PARAM_TYPES).name('Param Type')
  );
  invFolder.add(params, 'inverseOptimizer', OPTIMIZER_TYPES).name('Optimizer');
  sceneSyncControllers.push(
    invFolder.add(params, 'inverseLR', 0.01, 3.0, 0.05).name('Learning Rate')
  );
  invFolder.add(params, 'inverseSteps', 10, 90, 5).name('Opt Steps');
  invFolder.add(params, 'inverseMaxIters', 1, 50, 1).name('Max Iters');
  invFolder.add(params, 'inverseLossTol', 1e-5, 1e-1, 1e-4).name('Loss Tol');
  invFolder.add(params, 'inverseRegWeight', 0, 1e-1, 1e-4).name('Reg Weight (λ)');
  invFolder
    .add(params, 'targetAngleDeg', 5, 80, 1)
    .name('Target Angle (°)')
    .onChange((deg) => {
      worker.postMessage({ type: 'setTargetAngle', angleDeg: deg });
    });
  invFolder.add(params, 'runOptimization').name('Run Optimization');
  inverseLastLossController = invFolder.add(params, 'inverseLastLoss').name('Last Loss').disable();
  inverseParamsController = invFolder.add(params, 'inverseParamsText').name('Optimized Params').disable();

  viewFolder.close();
  energyFolder.close();
  physFolder.close();
  contactFolder.close();
  solverFolder.close();
  pdFolder.close();
  invFolder.close();

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    if (useWebGPU && webgpuCanvas && gpuRenderer) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      webgpuCanvas.width = Math.max(1, Math.floor(window.innerWidth * dpr));
      webgpuCanvas.height = Math.max(1, Math.floor(window.innerHeight * dpr));
      gpuRenderer.resize(window.innerWidth, window.innerHeight, dpr);
    } else if (renderer) {
      renderer.setSize(window.innerWidth, window.innerHeight);
    }
    markDirty();
  });

  controls.addEventListener('start', () => {
    cameraInteracting = true;
    markDirty();
  });
  controls.addEventListener('change', () => {
    markDirty();
  });
  controls.addEventListener('end', () => {
    cameraInteracting = false;
    settleFramesLeft = 4;
    wakeLoop();
  });

  const renderNow = (frameStart = performance.now()) => {
    clothRenderer.render(camera);
    renderCount += 1;
    dirty = false;
    lastRenderFrameMs = performance.now() - frameStart;
    const isStepping = !params.paused || pdActive || inverseActive;
    hud.update(performance.now(), lastRenderFrameMs, lastStepMs, isStepping, renderCount);
  };

  function tick() {
    isLoopScheduled = false;
    const frameStart = performance.now();

    if (
      useWebGPU &&
      readyReceived &&
      !params.paused &&
      !pdActive &&
      !inverseActive &&
      !gpuSolver.isBusy &&
      !worker.hasPendingOps()
    ) {
      if (gpuSolver.stepSync(params.dt, params.substeps)) {
        const stepEl = document.getElementById('step-counter');
        if (stepEl) stepEl.textContent = `Step ${gpuSolver.stats.stepCount}`;
        dirty = true;
      }
    }

    const controlsChanged = controls.update();
    const camMoved =
      controlsChanged ||
      camera.position.distanceToSquared(camLastPos) > 1e-10 ||
      controls.target.distanceToSquared(camLastTarget) > 1e-10;
    if (camMoved) {
      camLastPos.copy(camera.position);
      camLastTarget.copy(controls.target);
      dirty = true;
    }
    if (settleFramesLeft > 0) {
      settleFramesLeft -= 1;
    }

    if (dirty) {
      renderNow(frameStart);
    }

    if (pendingNextStep === 'pd' && pdActive && !workerBusy) {
      pendingNextStep = null;
      requestPDStep();
    } else if (pendingNextStep === 'inverse' && inverseActive && !workerBusy) {
      pendingNextStep = null;
      requestInverseStep();
    }

    const needMoreForWebGPU =
      useWebGPU && !params.paused && !pdActive && !inverseActive && !gpuSolver.isBusy;
    const keepAnimatingCamera = cameraInteracting || camMoved || settleFramesLeft > 0;
    if (dirty || needMoreForWebGPU || keepAnimatingCamera) {
      wakeLoop();
    } else if (params.paused && !pdActive && !inverseActive) {
      hud.setIdle(lastStepMs, renderCount);
    }
  }

  wakeLoop();
}

init().catch((err) => {
  console.error('Failed to initialize cloth simulation:', err);
});
