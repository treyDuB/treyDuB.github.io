import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GUI } from 'lil-gui';
import createPhysicsModule from '../../src/shared/physics.js';

async function init() {
  const Module = await createPhysicsModule({
    locateFile(path) {
      if (path.endsWith('.wasm')) {
        return '../../shared/physics.wasm';
      }
      return path;
    },
  });

  const ENGINE_OPTIONS = {
    ADAPTIVE_MLS: 'Adaptive MLS-SPH',
    FIXED_MLS: 'Fixed-Radius MLS-SPH',
    IMPLICIT_SPH: 'Implicit SPH',
  };

  const hasAdaptiveMLS = typeof Module.AdaptiveMLSSimEngine === 'function';
  if (!hasAdaptiveMLS) {
    console.warn('AdaptiveMLSSimEngine not found in physics.wasm; rebuild WASM with em++ to enable it.');
  }

  const params = {
    engine: hasAdaptiveMLS ? ENGINE_OPTIONS.ADAPTIVE_MLS : ENGINE_OPTIONS.IMPLICIT_SPH,
    kNeighbors: 12,
    stiffness: 300000.0,
    viscosity: 0.0001,
    gravityY: -9.81,
    substeps: 1,
    paused: false,
    reset: () => engine.reset(),
  };

  const isMLSEngine = (engineType) =>
    engineType === ENGINE_OPTIONS.ADAPTIVE_MLS || engineType === ENGINE_OPTIONS.FIXED_MLS;

  const createEngine = (engineType) => {
    if (isMLSEngine(engineType) && hasAdaptiveMLS) {
      const mlsEngine = new Module.AdaptiveMLSSimEngine();
      if (typeof mlsEngine.setUseAdaptiveRadius === 'function') {
        mlsEngine.setUseAdaptiveRadius(engineType === ENGINE_OPTIONS.ADAPTIVE_MLS);
      }
      return mlsEngine;
    }
    return new Module.ImplicitSimEngine();
  };

  let engine = createEngine(params.engine);
  const PARTICLE_COUNT = engine.getParticleCount();

  // Scene, Camera, Renderer
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0f1117);

  const camera = new THREE.PerspectiveCamera(
    50,
    window.innerWidth / window.innerHeight,
    0.1,
    100
  );
  camera.position.set(1.2, 0.85, 1.6);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  document.body.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, -0.05, 0);
  controls.update();

  // Lighting
  scene.add(new THREE.AmbientLight(0xffffff, 0.6));
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
  keyLight.position.set(3, 5, 4);
  scene.add(keyLight);
  const fillLight = new THREE.DirectionalLight(0x4488ff, 0.45);
  fillLight.position.set(-3, -2, -3);
  scene.add(fillLight);

  // Bounding tank wireframe: 1.0 (X) x 1.0 (Y) x 0.5 (Z)
  const boxGeo = new THREE.BoxGeometry(1.0, 1.0, 0.5);
  const edgesGeo = new THREE.EdgesGeometry(boxGeo);
  const tankWireframe = new THREE.LineSegments(
    edgesGeo,
    new THREE.LineBasicMaterial({ color: 0x3b4a6b, transparent: true, opacity: 0.65 })
  );
  scene.add(tankWireframe);

  // InstancedMesh for fluid particles (single draw call)
  const particleRadius = engine.getSpacing() * 0.5;
  const particleGeo = new THREE.SphereGeometry(particleRadius, 12, 10);
  const particleMat = new THREE.MeshStandardMaterial({
    color: 0x2ea8ff,
    roughness: 0.2,
    metalness: 0.1,
  });
  const particleMesh = new THREE.InstancedMesh(particleGeo, particleMat, PARTICLE_COUNT);
  particleMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

  // Initialize all instance matrices to identity
  const identity = new THREE.Matrix4();
  for (let i = 0; i < PARTICLE_COUNT; i++) {
    particleMesh.setMatrixAt(i, identity);
  }
  scene.add(particleMesh);

  // GUI Controls
  const syncSolverParams = () => {
    if (isMLSEngine(params.engine) && hasAdaptiveMLS) {
      engine.setParams(params.stiffness, params.viscosity, params.gravityY, params.kNeighbors);
    } else {
      engine.setParams(params.stiffness, params.viscosity, params.gravityY);
    }
  };
  syncSolverParams();

  const gui = new GUI({ title: 'SPH Fluid Simulation' });
  let kNeighborsController = null;

  const updateKNeighborsVisibility = () => {
    if (!kNeighborsController) return;
    if (params.engine === ENGINE_OPTIONS.ADAPTIVE_MLS) {
      kNeighborsController.show();
    } else {
      kNeighborsController.hide();
    }
  };

  const availableEngines = hasAdaptiveMLS
    ? [ENGINE_OPTIONS.ADAPTIVE_MLS, ENGINE_OPTIONS.FIXED_MLS, ENGINE_OPTIONS.IMPLICIT_SPH]
    : [ENGINE_OPTIONS.IMPLICIT_SPH];

  gui
    .add(params, 'engine', availableEngines)
    .name('Engine')
    .onChange((nextEngine) => {
      engine.delete();
      engine = createEngine(nextEngine);
      syncSolverParams();
      updateKNeighborsVisibility();
    });

  kNeighborsController = gui
    .add(params, 'kNeighbors', 6, 32, 1)
    .name('K Neighbors')
    .onChange(syncSolverParams);
  updateKNeighborsVisibility();

  gui.add(params, 'stiffness', 10000.0, 1500000.0, 10000.0).name('Bulk Modulus (k_I)').onChange(syncSolverParams);
  gui.add(params, 'viscosity', 0.0, 0.002, 0.00005).name('Viscosity (nu)').onChange(syncSolverParams);
  gui.add(params, 'gravityY', -20.0, 5.0, 0.1).name('Gravity Y').onChange(syncSolverParams);
  gui.add(params, 'substeps', 1, 4, 1).name('Substeps');
  gui.add(params, 'paused').name('Pause');
  gui.add(params, 'reset').name('Reset Dam Break');

  // Shift + Drag Raycast Mouse Force Interaction
  const raycaster = new THREE.Raycaster();
  const pointerNDC = new THREE.Vector2();
  const prevNDC = new THREE.Vector2();
  const camRight = new THREE.Vector3();
  const camUp = new THREE.Vector3();
  let isDraggingForce = false;

  const updateNDC = (event, target) => {
    const rect = renderer.domElement.getBoundingClientRect();
    target.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    target.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
  };

  renderer.domElement.addEventListener('pointerdown', (event) => {
    if (event.shiftKey) {
      isDraggingForce = true;
      controls.enabled = false;
      updateNDC(event, prevNDC);
    }
  });

  renderer.domElement.addEventListener('pointermove', (event) => {
    if (!isDraggingForce) return;
    updateNDC(event, pointerNDC);

    const dxNdc = pointerNDC.x - prevNDC.x;
    const dyNdc = pointerNDC.y - prevNDC.y;
    prevNDC.copy(pointerNDC);

    raycaster.setFromCamera(pointerNDC, camera);
    const { origin, direction } = raycaster.ray;

    camRight.setFromMatrixColumn(camera.matrixWorld, 0);
    camUp.setFromMatrixColumn(camera.matrixWorld, 1);

    const forceScale = 25.0;
    const vx = (camRight.x * dxNdc + camUp.x * dyNdc) * forceScale;
    const vy = (camRight.y * dxNdc + camUp.y * dyNdc) * forceScale;
    const vz = (camRight.z * dxNdc + camUp.z * dyNdc) * forceScale;

    engine.applyMouseForce(
      origin.x,
      origin.y,
      origin.z,
      direction.x,
      direction.y,
      direction.z,
      vx,
      vy,
      vz
    );
  });

  const endForceDrag = () => {
    if (isDraggingForce) {
      isDraggingForce = false;
      controls.enabled = true;
    }
  };
  window.addEventListener('pointerup', endForceDrag);
  window.addEventListener('pointercancel', endForceDrag);

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  // Render & Simulation Loop with ~1s sliding-window FPS + step timer
  const fpsBadge = document.getElementById('fps-badge');
  const frameSamples = [];
  const FPS_WINDOW_MS = 1000;
  const HUD_UPDATE_MS = 250;
  let lastHudUpdate = 0;

  function animate() {
    requestAnimationFrame(animate);

    const frameTime = performance.now();
    if (frameSamples.length > 0 && frameTime - frameSamples[frameSamples.length - 1].time > 1000) {
      frameSamples.length = 0;
    }

    let stepMs = 0;
    const isStepping = !params.paused;
    if (isStepping) {
      const t0 = performance.now();
      engine.step(0.016, params.substeps);
      stepMs = performance.now() - t0;
    }

    const positions = engine.getPositionView();
    const matrixArray = particleMesh.instanceMatrix.array;
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const pIdx = i * 3;
      const mIdx = i * 16;
      matrixArray[mIdx + 12] = positions[pIdx];
      matrixArray[mIdx + 13] = positions[pIdx + 1];
      matrixArray[mIdx + 14] = positions[pIdx + 2];
    }
    particleMesh.instanceMatrix.needsUpdate = true;

    controls.update();
    renderer.render(scene, camera);

    frameSamples.push({ time: frameTime, stepMs, isStepping });
    while (frameSamples.length > 2 && frameTime - frameSamples[0].time > FPS_WINDOW_MS) {
      frameSamples.shift();
    }

    if (fpsBadge && frameSamples.length >= 2 && frameTime - lastHudUpdate >= HUD_UPDATE_MS) {
      const spanMs = frameSamples[frameSamples.length - 1].time - frameSamples[0].time;
      if (spanMs > 0) {
        const fps = ((frameSamples.length - 1) * 1000) / spanMs;
        let stepSum = 0;
        let stepCount = 0;
        for (let i = 0; i < frameSamples.length; i++) {
          if (frameSamples[i].isStepping) {
            stepSum += frameSamples[i].stepMs;
            stepCount++;
          }
        }
        if (stepCount > 0) {
          const avgStepMs = stepSum / stepCount;
          fpsBadge.textContent = `${fps.toFixed(1)} FPS · ${avgStepMs.toFixed(1)} ms step`;
        } else {
          fpsBadge.textContent = `${fps.toFixed(1)} FPS · paused`;
        }
        lastHudUpdate = frameTime;
      }
    }
  }

  animate();
}

init().catch((err) => {
  console.error('Failed to initialize SPH fluid simulation:', err);
});
