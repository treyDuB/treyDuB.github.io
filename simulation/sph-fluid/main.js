import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GUI } from 'lil-gui';
import createPhysicsModule from '../../src/shared/physics.js';
import {
  VolumetricFluidRenderer,
  VOLUMETRIC_QUALITY_PRESETS,
  VOLUMETRIC_SHADING_MODES,
} from './VolumetricFluidRenderer.js';

function createBackdropFloor() {
  const geo = new THREE.PlaneGeometry(6.0, 6.0);
  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uTankHalf: { value: new THREE.Vector2(0.5, 0.25) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      varying vec3 vWorldPos;
      uniform vec2 uTankHalf;

      float gridLine(vec2 coord, float spacing, float width) {
        vec2 p = coord / spacing;
        vec2 grid = abs(fract(p - 0.5) - 0.5) / (fwidth(p) * width + 1e-4);
        float line = min(grid.x, grid.y);
        return 1.0 - clamp(line, 0.0, 1.0);
      }

      void main() {
        float dist = length(vWorldPos.xz);
        float fade = 1.0 - smoothstep(1.2, 2.9, dist);
        if (fade <= 0.001) discard;

        float minor = gridLine(vWorldPos.xz, 0.125, 1.0);
        float major = gridLine(vWorldPos.xz, 0.5, 1.35);

        // Highlight tank footprint with subtle slate-teal tint for refraction contrast
        bool inTank = abs(vWorldPos.x) <= uTankHalf.x && abs(vWorldPos.z) <= uTankHalf.y;
        vec3 base = inTank ? vec3(0.08, 0.11, 0.17) : vec3(0.055, 0.068, 0.095);
        vec3 col = base
          + vec3(0.06, 0.10, 0.16) * minor * 0.65
          + vec3(0.11, 0.20, 0.30) * major * 0.9;

        gl_FragColor = vec4(col, fade * 0.92);
      }
    `,
  });

  const floor = new THREE.Mesh(geo, mat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.502;
  floor.renderOrder = -1;
  return floor;
}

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

  const RENDER_MODES = {
    PARTICLES: 'Particles',
    VOLUMETRIC: 'Volumetric',
  };

  const hasAdaptiveMLS = typeof Module.AdaptiveMLSSimEngine === 'function';
  if (!hasAdaptiveMLS) {
    console.warn('AdaptiveMLSSimEngine not found in physics.wasm; rebuild WASM with em++ to enable it.');
  }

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

  const initialEngineType = hasAdaptiveMLS ? ENGINE_OPTIONS.ADAPTIVE_MLS : ENGINE_OPTIONS.IMPLICIT_SPH;
  let engine = createEngine(initialEngineType);
  const hasVolumetricWasm = typeof engine.updateVolumeGrid === 'function';
  if (!hasVolumetricWasm) {
    console.warn('Volume grid APIs not found in physics.wasm; rebuild WASM with em++ to enable Volumetric mode.');
  }

  const params = {
    engine: initialEngineType,
    renderMode: hasVolumetricWasm ? RENDER_MODES.VOLUMETRIC : RENDER_MODES.PARTICLES,
    showBackdrop: true,
    volShading: 'Water (Hybrid)',
    volQuality: 'Medium (64×64×32)',
    isoThreshold: 0.42,
    splatScale: 1.35,
    deformRelax: 0.08,
    absorption: 1.0,
    foamStrength: 1.0,
    refraction: 0.045,
    waveWall: false,
    waveFrequency: 1.0,
    waveDistance: 0.4,
    kNeighbors: 12,
    stiffness: 300000.0,
    viscosity: 0.0001,
    gravityY: -9.81,
    substeps: 1,
    paused: false,
    reset: () => engine.reset(),
  };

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

  // Moving right-wall wave piston (oscillates around x = 0.5)
  const wavePiston = new THREE.Group();
  const pistonPlaneGeo = new THREE.PlaneGeometry(0.5, 1.0);
  pistonPlaneGeo.rotateY(Math.PI / 2);
  wavePiston.add(
    new THREE.Mesh(
      pistonPlaneGeo,
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.12,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
    )
  );
  wavePiston.add(
    new THREE.LineSegments(
      new THREE.EdgesGeometry(pistonPlaneGeo),
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 })
    )
  );
  // 4 horizontal blue corner rails linking the moving wall corners to x = 0.5
  const guideGeo = new THREE.BufferGeometry();
  guideGeo.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(
      [
        0,  0.5,  0.25,  1,  0.5,  0.25,
        0,  0.5, -0.25,  1,  0.5, -0.25,
        0, -0.5,  0.25,  1, -0.5,  0.25,
        0, -0.5, -0.25,  1, -0.5, -0.25,
      ],
      3
    )
  );
  const waveGuideLines = new THREE.LineSegments(
    guideGeo,
    new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 })
  );
  wavePiston.add(waveGuideLines);
  wavePiston.position.x = 0.5;
  wavePiston.visible = false;
  scene.add(wavePiston);

  // Subtle floor grid backdrop (for volumetric refraction contrast)
  const backdropFloor = createBackdropFloor();
  backdropFloor.visible = params.showBackdrop;
  scene.add(backdropFloor);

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

  // Volumetric Fluid Renderer (GPU Gems 3 Ch. 30 Hybrid Raymarcher)
  const volumetricRenderer = new VolumetricFluidRenderer(renderer, scene, {
    x: 1.0,
    y: 1.0,
    z: 0.5,
  });

  // GUI Controls
  const syncSolverParams = () => {
    if (isMLSEngine(params.engine) && hasAdaptiveMLS) {
      engine.setParams(params.stiffness, params.viscosity, params.gravityY, params.kNeighbors);
    } else {
      engine.setParams(params.stiffness, params.viscosity, params.gravityY);
    }
    if (typeof engine.setDeformParams === 'function') {
      engine.setDeformParams(params.deformRelax);
    }
    if (typeof engine.setWaveWall === 'function') {
      engine.setWaveWall(params.waveWall, params.waveFrequency, params.waveDistance);
    }
  };
  syncSolverParams();

  const gui = new GUI({ title: 'SPH Fluid Simulation' });
  let kNeighborsController = null;
  let volumetricFolder = null;

  const updateKNeighborsVisibility = () => {
    if (!kNeighborsController) return;
    if (params.engine === ENGINE_OPTIONS.ADAPTIVE_MLS) {
      kNeighborsController.show();
    } else {
      kNeighborsController.hide();
    }
  };

  const updateRendererVisibility = () => {
    const isVolumetric = params.renderMode === RENDER_MODES.VOLUMETRIC && typeof engine.updateVolumeGrid === 'function';
    particleMesh.visible = !isVolumetric;
    volumetricRenderer.setVisible(isVolumetric);
    if (volumetricFolder) {
      if (isVolumetric) {
        volumetricFolder.show();
      } else {
        volumetricFolder.hide();
      }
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
      updateRendererVisibility();
    });

  const renderModes = hasVolumetricWasm
    ? [RENDER_MODES.PARTICLES, RENDER_MODES.VOLUMETRIC]
    : [RENDER_MODES.PARTICLES];

  gui
    .add(params, 'renderMode', renderModes)
    .name('Renderer')
    .onChange(updateRendererVisibility);

  gui
    .add(params, 'showBackdrop')
    .name('Show Backdrop')
    .onChange((visible) => {
      backdropFloor.visible = visible;
    });

  volumetricFolder = gui.addFolder('Volumetric');
  volumetricFolder
    .add(params, 'volShading', Object.keys(VOLUMETRIC_SHADING_MODES))
    .name('Shading');
  volumetricFolder
    .add(params, 'volQuality', Object.keys(VOLUMETRIC_QUALITY_PRESETS))
    .name('Quality');
  volumetricFolder.add(params, 'isoThreshold', 0.2, 0.8, 0.01).name('Iso Threshold');
  volumetricFolder.add(params, 'splatScale', 0.8, 2.2, 0.05).name('Splat Scale');
  volumetricFolder
    .add(params, 'deformRelax', 0.0, 0.5, 0.01)
    .name('Deform Relax')
    .onChange(syncSolverParams);
  volumetricFolder.add(params, 'absorption', 0.2, 4.0, 0.05).name('Absorption');
  volumetricFolder.add(params, 'foamStrength', 0.0, 3.0, 0.05).name('Foam Strength');
  volumetricFolder.add(params, 'refraction', 0.0, 0.15, 0.005).name('Refraction');
  volumetricFolder.close();
  updateRendererVisibility();

  const waveFolder = gui.addFolder('Wave Maker');
  waveFolder.add(params, 'waveWall').name('Wave Wall').onChange(syncSolverParams);
  waveFolder.add(params, 'waveFrequency', 0.1, 2.5, 0.05).name('Frequency (Hz)').onChange(syncSolverParams);
  waveFolder.add(params, 'waveDistance', 0.02, 0.5, 0.01).name('Distance').onChange(syncSolverParams);
  waveFolder.domElement.style.borderBottom = '1px solid var(--widget-color)';
  waveFolder.close();

  kNeighborsController = gui
    .add(params, 'kNeighbors', 6, 32, 1)
    .name('K Neighbors')
    .onChange(syncSolverParams);
  kNeighborsController.domElement.style.borderTop = 'none';
  updateKNeighborsVisibility();

  gui.add(params, 'stiffness', 10000.0, 1500000.0, 10000.0).name('Bulk Modulus (k_I)').onChange(syncSolverParams);
  gui.add(params, 'viscosity', 0.0, 0.002, 0.00005).name('Viscosity (nu)').onChange(syncSolverParams);
  gui.add(params, 'gravityY', -20.0, 5.0, 0.1).name('Gravity Y').onChange(syncSolverParams);
  const substepsController = gui.add(params, 'substeps', 1, 4, 1).name('Substeps');
  substepsController.domElement.style.borderBottom = '1px solid var(--widget-color)';
  substepsController.domElement.style.paddingBottom = 'var(--spacing)';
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
    volumetricRenderer.resize(window.innerWidth, window.innerHeight, renderer.getPixelRatio());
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

    controls.update();

    const rightWallX = typeof engine.getRightWallX === 'function' ? engine.getRightWallX() : 0.5;
    wavePiston.position.x = rightWallX;
    waveGuideLines.scale.x = 0.5 - rightWallX;
    wavePiston.visible = params.waveWall || Math.abs(rightWallX - 0.5) > 1e-4;

    const useVolumetric =
      params.renderMode === RENDER_MODES.VOLUMETRIC && typeof engine.updateVolumeGrid === 'function';

    if (useVolumetric) {
      particleMesh.visible = false;
      volumetricRenderer.render(camera, engine, params);
    } else {
      volumetricRenderer.setVisible(false);
      particleMesh.visible = true;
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
      renderer.render(scene, camera);
    }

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
