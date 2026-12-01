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

  const engine = new Module.ImplicitSimEngine();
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
  const params = {
    stiffness: 300000.0,
    viscosity: 0.0001,
    gravityY: -9.81,
    substeps: 1,
    paused: false,
    reset: () => engine.reset(),
  };

  const syncSolverParams = () => {
    engine.setParams(params.stiffness, params.viscosity, params.gravityY);
  };

  const gui = new GUI({ title: 'Implicit SPH Fluid' });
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

  // Render & Simulation Loop
  function animate() {
    requestAnimationFrame(animate);

    if (!params.paused) {
      engine.step(0.016, params.substeps);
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
  }

  animate();
}

init().catch((err) => {
  console.error('Failed to initialize SPH fluid simulation:', err);
});
