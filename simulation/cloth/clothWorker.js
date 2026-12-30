const clothModules = import.meta.glob('../../src/shared/cloth.js');

let Module = null;
let engine = null;
let usingWasm = false;
let fallbackState = null;
let lastActiveLevelSent = -1;
let pdStepTimeSumByLevel = [];
let pdStepCountByLevel = [];

function buildFallbackClothGrid(nSeg, sceneId = 0) {
  const verts1D = nSeg + 1;
  const numVertices = verts1D * verts1D;
  const positions = new Float32Array(numVertices * 3);
  const step = 1.0 / nSeg;
  const isToss = sceneId === 1 || sceneId === 2;
  const isTwist = sceneId === 3;
  const offY = sceneId === 2 ? 0.45 : 0.35;
  const offZ = sceneId === 2 ? -0.6 : -0.7;

  for (let j = 0; j <= nSeg; j++) {
    for (let i = 0; i <= nSeg; i++) {
      const idx = (j * verts1D + i) * 3;
      if (isToss) {
        positions[idx + 0] = 0.5 - i * step;
        positions[idx + 1] = offY;
        positions[idx + 2] = 0.5 - j * step + offZ;
      } else if (isTwist) {
        positions[idx + 0] = 0.5 - i * step;
        positions[idx + 1] = 0.35;
        positions[idx + 2] = 0.5 - j * step;
      } else {
        positions[idx + 0] = 0.5 - i * step;
        positions[idx + 1] = 0.5 - j * step + 0.5;
        positions[idx + 2] = 0.0;
      }
    }
  }

  const indices = new Uint32Array(nSeg * nSeg * 6);
  let ptr = 0;
  for (let j = 0; j < nSeg; j++) {
    for (let i = 0; i < nSeg; i++) {
      const idx = j * verts1D + i;
      indices[ptr++] = idx;
      indices[ptr++] = idx + 1;
      indices[ptr++] = idx + verts1D;
      indices[ptr++] = idx + 1;
      indices[ptr++] = idx + verts1D + 1;
      indices[ptr++] = idx + verts1D;
    }
  }

  let pinned = new Uint32Array(0);
  if (isTwist) {
    pinned = new Uint32Array(verts1D * 2);
    for (let j = 0; j <= nSeg; j++) {
      pinned[j * 2 + 0] = j * verts1D;
      pinned[j * 2 + 1] = j * verts1D + nSeg;
    }
  } else if (!isToss) {
    pinned = new Uint32Array(verts1D);
    for (let i = 0; i <= nSeg; i++) {
      pinned[i] = i;
    }
  }

  let targetPositions = new Float32Array(0);
  if (isTwist) {
    targetPositions = new Float32Array(verts1D * 2 * 3);
    const theta = 1.5 * 1.2;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    for (let j = 0; j <= nSeg; j++) {
      const rIdx = j * verts1D;
      const lIdx = j * verts1D + nSeg;
      const rz0 = positions[rIdx * 3 + 2];
      targetPositions[j * 6 + 0] = positions[rIdx * 3 + 0];
      targetPositions[j * 6 + 1] = 0.35 - rz0 * sinT;
      targetPositions[j * 6 + 2] = rz0 * cosT;

      const lz0 = positions[lIdx * 3 + 2];
      targetPositions[j * 6 + 3] = positions[lIdx * 3 + 0];
      targetPositions[j * 6 + 4] = 0.35 + lz0 * sinT;
      targetPositions[j * 6 + 5] = lz0 * cosT;
    }
  } else if (!isToss) {
    targetPositions = new Float32Array(verts1D * 3);
    const lastRowStart = nSeg * verts1D;
    const angle = (40.0 * Math.PI) / 180.0;
    const topY = positions[1];
    const startZ = positions[2];
    const length = Math.abs(topY - positions[lastRowStart * 3 + 1]);
    const goalY = topY - length * Math.cos(angle);
    const goalZ = startZ + length * Math.sin(angle);
    for (let i = 0; i <= nSeg; i++) {
      const src = (lastRowStart + i) * 3;
      targetPositions[i * 3 + 0] = positions[src + 0];
      targetPositions[i * 3 + 1] = goalY;
      targetPositions[i * 3 + 2] = goalZ;
    }
  }

  const collider = {
    hasFloor: isToss,
    floorY: -0.5,
    cubeEnabled: sceneId === 2,
    cubeCenterX: 0.0,
    cubeCenterY: -0.25,
    cubeCenterZ: 0.15,
    cubeHalfX: 0.25,
    cubeHalfY: 0.25,
    cubeHalfZ: 0.25,
  };

  return {
    sceneId,
    nSeg,
    positions,
    indices,
    pinned,
    targetPositions,
    collider,
    stepCount: 0,
  };
}

function copyWasmMesh(isTopologyChange) {
  const posView = engine.getPositionView();
  const positions = new Float32Array(posView.length);
  positions.set(posView);
  const transfer = [positions.buffer];

  let indices = null;
  let pinned = null;
  let targetPositions = null;
  let activePositions = null;
  let activeIndices = null;

  if (isTopologyChange) {
    const idxView = engine.getIndexView();
    indices = new Uint32Array(idxView.length);
    indices.set(idxView);
    transfer.push(indices.buffer);

    const pinView = engine.getPinnedIndexView();
    pinned = new Uint32Array(pinView.length);
    pinned.set(pinView);
    transfer.push(pinned.buffer);

    const tgtView = engine.getTargetPositionView();
    targetPositions = new Float32Array(tgtView.length);
    targetPositions.set(tgtView);
    transfer.push(targetPositions.buffer);
  }

  const pdStatus =
    typeof engine.getProgressiveStatus === 'function'
      ? engine.getProgressiveStatus()
      : {
          running: false,
          activeLevel: 0,
          finestLevel: 0,
          levelCount: 1,
          currentStep: 0,
          targetSteps: 0,
          frameCount: 0,
          elapsedMs: 0,
          newtonItersByLevel: [],
          pcgItersByLevel: [],
          vertexCountByLevel: [],
        };

  pdStatus.avgStepMsByLevel = pdStepTimeSumByLevel.map((sum, i) =>
    pdStepCountByLevel[i] > 0 ? sum / pdStepCountByLevel[i] : 0
  );
  pdStatus.stepTimeSumByLevel = [...pdStepTimeSumByLevel];
  pdStatus.stepCountByLevel = [...pdStepCountByLevel];

  if (typeof engine.getActivePositionView === 'function') {
    const actPosView = engine.getActivePositionView();
    activePositions = new Float32Array(actPosView.length);
    activePositions.set(actPosView);
    transfer.push(activePositions.buffer);
  }

  const levelChanged = isTopologyChange || pdStatus.activeLevel !== lastActiveLevelSent;
  if (levelChanged && typeof engine.getActiveIndexView === 'function') {
    const actIdxView = engine.getActiveIndexView();
    activeIndices = new Uint32Array(actIdxView.length);
    activeIndices.set(actIdxView);
    transfer.push(activeIndices.buffer);
    lastActiveLevelSent = pdStatus.activeLevel;
  }

  const collider =
    isTopologyChange && typeof engine.getColliderInfo === 'function'
      ? engine.getColliderInfo()
      : undefined;

  const inverseStatus =
    typeof engine.getInverseStatus === 'function' ? engine.getInverseStatus() : null;

  return {
    snapshot: {
      positions,
      indices,
      activePositions,
      activeIndices,
      pinned,
      targetPositions,
      collider,
      stats: engine.getStats(),
      pdStatus,
      inverseStatus,
    },
    transfer,
  };
}

function copyFallbackMesh(isTopologyChange) {
  const positions = new Float32Array(fallbackState.positions);
  const transfer = [positions.buffer];
  let indices = null;
  let pinned = null;
  let targetPositions = null;

  if (isTopologyChange) {
    indices = new Uint32Array(fallbackState.indices);
    pinned = new Uint32Array(fallbackState.pinned);
    targetPositions = new Float32Array(fallbackState.targetPositions);
    transfer.push(indices.buffer, pinned.buffer, targetPositions.buffer);
  }

  return {
    snapshot: {
      positions,
      indices,
      activePositions: null,
      activeIndices: null,
      pinned,
      targetPositions,
      collider: isTopologyChange ? fallbackState.collider : undefined,
      stats: {
        stepCount: fallbackState.stepCount,
        newtonIters: 0,
        lineSearchSteps: 0,
        pcgIters: 0,
        residual: 0,
        totalEnergy: 0,
        energyInertia: 0,
        energyGravity: 0,
        energyDBC: 0,
        energyMembrane: 0,
        energyBending: 0,
        energyWind: 0,
        energyBarrier: 0,
        energyFriction: 0,
      },
      pdStatus: {
        running: false,
        activeLevel: 0,
        finestLevel: 0,
        levelCount: 1,
        currentStep: 0,
        targetSteps: 0,
        frameCount: 0,
        elapsedMs: 0,
        newtonItersByLevel: [],
        pcgItersByLevel: [],
        vertexCountByLevel: [],
      },
    },
    transfer,
  };
}

function applyParams(p) {
  if (!usingWasm || !engine || !p) return;
  engine.setEnergyMask(p.energyMask >>> 0);
  engine.setParams(
    p.gravityY,
    p.windX,
    p.windY,
    p.windZ,
    p.windType,
    p.membraneStretch,
    p.membraneCompress,
    p.bendingStiffness,
    p.newtonTol,
    p.maxNewtonIters,
    p.pcgTol
  );
  if (typeof engine.setContactParams === 'function') {
    engine.setContactParams(p.kappa, p.dHat, p.muFriction, !!p.enableSelfCollision);
  }
  if (typeof engine.setInitialVelocity === 'function') {
    engine.setInitialVelocity(p.initVelX, p.initVelY, p.initVelZ);
  }
  if (typeof engine.setTwistRate === 'function' && p.twistRate !== undefined) {
    engine.setTwistRate(p.twistRate);
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === 'init') {
      const loader = clothModules['../../src/shared/cloth.js'];
      let lastWasmError = null;
      if (loader) {
        try {
          const mod = await loader();
          const createClothModule = mod.default;
          Module = await createClothModule({
            locateFile(path) {
              if (path.endsWith('.wasm')) return msg.wasmUrl;
              return path;
            },
          });
          engine = new Module.ClothSimEngine();
          engine.reset(msg.sceneId, msg.nSeg);
          applyParams(msg.params);
          if (typeof engine.initProgressive === 'function' && msg.progressive) {
            engine.initProgressive(msg.progressive.hierarchyLevels);
          }
          lastActiveLevelSent = -1;
          usingWasm = true;
        } catch (wasmErr) {
          lastWasmError = wasmErr?.message || String(wasmErr);
          console.warn('cloth.wasm load failed, using JS scaffold preview:', wasmErr);
          usingWasm = false;
        }
      } else {
        lastWasmError = 'src/shared/cloth.js not found';
      }

      if (!usingWasm) {
        fallbackState = buildFallbackClothGrid(msg.nSeg, msg.sceneId);
      }

      const { snapshot, transfer } = usingWasm
        ? copyWasmMesh(true)
        : copyFallbackMesh(true);

      self.postMessage(
        {
          type: 'ready',
          usingWasm,
          lastWasmError,
          snapshot,
        },
        transfer
      );
      return;
    }

    if (msg.type === 'step') {
      const t0 = performance.now();
      if (usingWasm && engine) {
        engine.step(msg.dt, msg.substeps);
      } else if (fallbackState) {
        fallbackState.stepCount += 1;
      }
      const stepMs = performance.now() - t0;
      const { snapshot, transfer } = usingWasm
        ? copyWasmMesh(false)
        : copyFallbackMesh(false);
      self.postMessage({ type: 'frame', snapshot, stepMs }, transfer);
    } else if (msg.type === 'reset') {
      if (usingWasm && engine) {
        engine.reset(msg.sceneId, msg.nSeg);
        applyParams(msg.params);
        if (typeof engine.initProgressive === 'function' && msg.progressive) {
          engine.initProgressive(msg.progressive.hierarchyLevels);
        }
        lastActiveLevelSent = -1;
      } else {
        fallbackState = buildFallbackClothGrid(msg.nSeg, msg.sceneId);
      }
      const { snapshot, transfer } = usingWasm
        ? copyWasmMesh(true)
        : copyFallbackMesh(true);
      self.postMessage({ type: 'frame', snapshot, stepMs: 0 }, transfer);
    } else if (msg.type === 'setParams') {
      applyParams(msg.params);
    } else if (msg.type === 'setProgressive') {
      if (usingWasm && engine && typeof engine.initProgressive === 'function') {
        engine.initProgressive(msg.hierarchyLevels);
        lastActiveLevelSent = -1;
        const { snapshot, transfer } = copyWasmMesh(true);
        self.postMessage({ type: 'frame', snapshot, stepMs: 0 }, transfer);
      }
    } else if (msg.type === 'startPD') {
      if (usingWasm && engine && typeof engine.startProgressiveRollout === 'function') {
        engine.reset(msg.sceneId, msg.nSeg);
        applyParams(msg.params);
        engine.initProgressive(msg.hierarchyLevels);
        engine.startProgressiveRollout(msg.numSteps, msg.dt);
        const levelCount =
          typeof engine.getProgressiveLevelCount === 'function'
            ? engine.getProgressiveLevelCount()
            : msg.hierarchyLevels + 1;
        pdStepTimeSumByLevel = new Array(levelCount).fill(0);
        pdStepCountByLevel = new Array(levelCount).fill(0);
        lastActiveLevelSent = -1;
        const { snapshot, transfer } = copyWasmMesh(true);
        self.postMessage({ type: 'pdFrame', stillRunning: true, snapshot, stepMs: 0 }, transfer);
      } else if (usingWasm && engine) {
        self.postMessage({
          type: 'error',
          message: 'Loaded cloth.wasm does not include startProgressiveRollout; run `npm run build` with em++ active.',
        });
      } else if (fallbackState) {
        fallbackState = buildFallbackClothGrid(msg.nSeg, msg.sceneId);
        const { snapshot, transfer } = copyFallbackMesh(true);
        self.postMessage({ type: 'pdFrame', stillRunning: false, snapshot, stepMs: 0 }, transfer);
      }
    } else if (msg.type === 'stepPD') {
      if (usingWasm && engine && typeof engine.stepProgressiveRollout === 'function') {
        const t0 = performance.now();
        const stillRunning = engine.stepProgressiveRollout();
        const stepMs = performance.now() - t0;
        const steppedLevel =
          typeof engine.getActiveLevelIndex === 'function' ? engine.getActiveLevelIndex() : 0;
        if (steppedLevel >= 0 && steppedLevel < pdStepTimeSumByLevel.length) {
          pdStepTimeSumByLevel[steppedLevel] += stepMs;
          pdStepCountByLevel[steppedLevel] += 1;
        }
        const { snapshot, transfer } = copyWasmMesh(false);
        self.postMessage({ type: 'pdFrame', stillRunning, snapshot, stepMs }, transfer);
      }
    } else if (msg.type === 'loadRolloutFrame') {
      if (usingWasm && engine && typeof engine.loadRolloutFrame === 'function') {
        engine.loadRolloutFrame(msg.frameIdx);
        const { snapshot, transfer } = copyWasmMesh(false);
        self.postMessage({ type: 'frame', snapshot, stepMs: 0 }, transfer);
      }
    } else if (msg.type === 'setTargetAngle') {
      if (usingWasm && engine && typeof engine.setTargetAngle === 'function') {
        engine.setTargetAngle(msg.angleDeg);
        const { snapshot, transfer } = copyWasmMesh(true);
        self.postMessage({ type: 'frame', snapshot, stepMs: 0 }, transfer);
      }
    } else if (msg.type === 'startInverseOpt') {
      if (usingWasm && engine && typeof engine.startInverseIncremental === 'function') {
        const t0 = performance.now();
        engine.reset(msg.sceneId, msg.nSeg);
        applyParams(msg.params);
        if (typeof engine.setTargetAngle === 'function' && msg.targetAngle !== undefined) {
          engine.setTargetAngle(msg.targetAngle);
        }
        engine.startInverseIncremental(
          msg.hierarchyLevels,
          msg.paramType,
          msg.optimizerType,
          msg.numSteps,
          msg.dt,
          msg.maxIters,
          msg.learningRate,
          msg.lossTol,
          msg.regWeight
        );
        const stepMs = performance.now() - t0;
        const invStatus = engine.getInverseStatus();
        lastActiveLevelSent = -1;
        const { snapshot, transfer } = copyWasmMesh(true);
        self.postMessage(
          {
            type: 'inverseStepFrame',
            stillRunning: !!invStatus.running,
            rolloutStep: 0,
            rolloutNumSteps: msg.numSteps ?? 30,
            snapshot,
            stepMs,
          },
          transfer
        );
      } else if (usingWasm && engine && typeof engine.startInverseOpt === 'function') {
        const t0 = performance.now();
        engine.reset(msg.sceneId, msg.nSeg);
        applyParams(msg.params);
        if (typeof engine.setTargetAngle === 'function' && msg.targetAngle !== undefined) {
          engine.setTargetAngle(msg.targetAngle);
        }
        engine.startInverseOpt(
          msg.hierarchyLevels,
          msg.paramType,
          msg.optimizerType,
          msg.numSteps,
          msg.dt,
          msg.maxIters,
          msg.learningRate,
          msg.lossTol,
          msg.regWeight
        );
        const stepMs = performance.now() - t0;
        const invStatus = engine.getInverseStatus();
        lastActiveLevelSent = -1;
        const { snapshot, transfer } = copyWasmMesh(true);
        self.postMessage(
          { type: 'inverseFrame', stillRunning: !!invStatus.running, snapshot, stepMs },
          transfer
        );
      } else if (usingWasm && engine) {
        self.postMessage({
          type: 'error',
          message: 'Loaded cloth.wasm does not include startInverseOpt; run `npm run build` with em++ active.',
        });
      }
    } else if (msg.type === 'stepInverseOpt') {
      if (usingWasm && engine && typeof engine.stepInverseIncremental === 'function') {
        const t0 = performance.now();
        const res = engine.stepInverseIncremental();
        const stepMs = performance.now() - t0;
        const { snapshot, transfer } = copyWasmMesh(false);
        if (res.iterCompleted) {
          self.postMessage(
            { type: 'inverseFrame', stillRunning: !!res.stillRunning, snapshot, stepMs },
            transfer
          );
        } else {
          self.postMessage(
            {
              type: 'inverseStepFrame',
              stillRunning: !!res.stillRunning,
              rolloutStep: res.rolloutStep,
              rolloutNumSteps: res.rolloutNumSteps,
              snapshot,
              stepMs,
            },
            transfer
          );
        }
      } else if (usingWasm && engine && typeof engine.stepInverseOpt === 'function') {
        const t0 = performance.now();
        const stillRunning = engine.stepInverseOpt();
        const stepMs = performance.now() - t0;
        const { snapshot, transfer } = copyWasmMesh(false);
        self.postMessage({ type: 'inverseFrame', stillRunning, snapshot, stepMs }, transfer);
      }
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err?.message || String(err) });
  }
};
