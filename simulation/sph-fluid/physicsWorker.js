import createPhysicsModule from '../../src/shared/physics.js';

let Module = null;
let engine = null;
let hasAdaptiveMLS = false;
let currentEngineType = '';

const ENGINE_OPTIONS = {
  ADAPTIVE_MLS: 'Adaptive MLS-SPH',
  FIXED_MLS: 'Fixed-Radius MLS-SPH',
  IMPLICIT_SPH: 'Implicit SPH',
};

function isMLSEngine(engineType) {
  return engineType === ENGINE_OPTIONS.ADAPTIVE_MLS || engineType === ENGINE_OPTIONS.FIXED_MLS;
}

function createEngine(engineType) {
  if (isMLSEngine(engineType) && hasAdaptiveMLS) {
    const mlsEngine = new Module.AdaptiveMLSSimEngine();
    if (typeof mlsEngine.setUseAdaptiveRadius === 'function') {
      mlsEngine.setUseAdaptiveRadius(engineType === ENGINE_OPTIONS.ADAPTIVE_MLS);
    }
    return mlsEngine;
  }
  return new Module.ImplicitSimEngine();
}

function applyParams(p) {
  if (!engine || !p) return;
  if (isMLSEngine(currentEngineType) && hasAdaptiveMLS) {
    engine.setParams(p.stiffness, p.viscosity, p.gravityY, p.kNeighbors);
  } else {
    engine.setParams(p.stiffness, p.viscosity, p.gravityY);
  }
  if (typeof engine.setDeformParams === 'function') {
    engine.setDeformParams(p.deformRelax);
  }
  if (typeof engine.setWaveWall === 'function') {
    engine.setWaveWall(p.waveWall, p.waveFrequency, p.waveDistance);
  }
}

function buildSnapshot({ needParticles, needSplat, cpuGridDims, splatScale }) {
  const transfer = [];
  let positions = null;
  let splatBuffer = null;
  let cpuVolumeBuffer = null;

  if (needParticles) {
    const posView = engine.getPositionView();
    positions = new Float32Array(posView.length);
    positions.set(posView);
    transfer.push(positions.buffer);
  }

  if (needSplat && typeof engine.updateSplatBuffer === 'function' && typeof engine.getSplatBufferView === 'function') {
    engine.updateSplatBuffer(splatScale);
    const splatView = engine.getSplatBufferView();
    splatBuffer = new Float32Array(splatView.length);
    splatBuffer.set(splatView);
    transfer.push(splatBuffer.buffer);
  } else if (cpuGridDims && typeof engine.updateVolumeGrid === 'function' && typeof engine.getVolumeGridView === 'function') {
    engine.updateVolumeGrid(cpuGridDims[0], cpuGridDims[1], cpuGridDims[2], splatScale);
    const volView = engine.getVolumeGridView();
    cpuVolumeBuffer = new Uint16Array(volView.length);
    cpuVolumeBuffer.set(volView);
    transfer.push(cpuVolumeBuffer.buffer);
  }

  const rightWallX = typeof engine.getRightWallX === 'function' ? engine.getRightWallX() : 0.5;
  const volumeMaxX = typeof engine.getVolumeMaxX === 'function' ? engine.getVolumeMaxX() : 0.5;

  return {
    snapshot: { positions, splatBuffer, cpuVolumeBuffer, rightWallX, volumeMaxX },
    transfer,
  };
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === 'init') {
      Module = await createPhysicsModule({
        locateFile(path) {
          if (path.endsWith('.wasm')) return msg.wasmUrl;
          return path;
        },
      });
      hasAdaptiveMLS = typeof Module.AdaptiveMLSSimEngine === 'function';
      currentEngineType = msg.engineType;
      engine = createEngine(currentEngineType);
      applyParams(msg.params);

      const hasVolumetricWasm = typeof engine.updateVolumeGrid === 'function';
      const hasGpuSplat = typeof engine.updateSplatBuffer === 'function';
      const { snapshot, transfer } = buildSnapshot(msg.snapshotReq);

      self.postMessage(
        {
          type: 'ready',
          particleCount: engine.getParticleCount(),
          spacing: engine.getSpacing(),
          hasAdaptiveMLS,
          hasVolumetricWasm,
          hasGpuSplat,
          snapshot,
        },
        transfer
      );
      return;
    }

    if (!engine) return;

    if (msg.type === 'step') {
      const t0 = performance.now();
      engine.step(msg.dt, msg.substeps);
      const { snapshot, transfer } = buildSnapshot(msg.snapshotReq);
      const stepMs = performance.now() - t0;
      self.postMessage({ type: 'frame', snapshot, stepMs }, transfer);
    } else if (msg.type === 'snapshot') {
      const { snapshot, transfer } = buildSnapshot(msg.snapshotReq);
      self.postMessage({ type: 'frame', snapshot, stepMs: 0 }, transfer);
    } else if (msg.type === 'setEngine') {
      engine.delete();
      currentEngineType = msg.engineType;
      engine = createEngine(currentEngineType);
      applyParams(msg.params);
      const { snapshot, transfer } = buildSnapshot(msg.snapshotReq);
      self.postMessage({ type: 'frame', snapshot, stepMs: 0 }, transfer);
    } else if (msg.type === 'reset') {
      engine.reset();
      const { snapshot, transfer } = buildSnapshot(msg.snapshotReq);
      self.postMessage({ type: 'frame', snapshot, stepMs: 0 }, transfer);
    } else if (msg.type === 'setParams') {
      applyParams(msg.params);
    } else if (msg.type === 'mouseForce') {
      const a = msg.args;
      engine.applyMouseForce(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err?.message || String(err) });
  }
};
