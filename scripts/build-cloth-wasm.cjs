const { spawnSync } = require('child_process');
const fs = require('fs');
const path = require('path');

const rootDir = path.resolve(__dirname, '..');
const srcSharedDir = path.join(rootDir, 'src', 'shared');
const publicSharedDir = path.join(rootDir, 'public', 'shared');

fs.mkdirSync(srcSharedDir, { recursive: true });
fs.mkdirSync(publicSharedDir, { recursive: true });

const sources = [
  'cpp/cloth_wasm_bridge.cpp',
  'cpp/cloth/SparseLinear.cpp',
  'cpp/cloth/ClothScenes.cpp',
  'cpp/cloth/ProgressiveHierarchy.cpp',
  'cpp/cloth/InverseDynamics.cpp',
  'cpp/cloth/ClothSolver.cpp',
  'cpp/cloth/energies/InertiaEnergy.cpp',
  'cpp/cloth/energies/BodyForceEnergy.cpp',
  'cpp/cloth/energies/DBCEnergy.cpp',
  'cpp/cloth/energies/ARAPMembraneEnergy.cpp',
  'cpp/cloth/energies/DihedralBendingEnergy.cpp',
  'cpp/cloth/energies/WindEnergy.cpp',
  'cpp/cloth/energies/BarrierEnergy.cpp',
  'cpp/cloth/energies/FrictionEnergy.cpp',
];

const args = [
  ...sources,
  '-O3',
  '-std=c++17',
  '-msimd128',
  '-fno-math-errno',
  '-flto',
  '-lembind',
  '-s', 'MODULARIZE=1',
  '-s', 'EXPORT_ES6=1',
  '-s', 'ALLOW_MEMORY_GROWTH=1',
  '-Icpp',
  '-o', 'src/shared/cloth.js',
];

const res = spawnSync('em++', args, {
  cwd: rootDir,
  stdio: 'inherit',
  shell: process.platform === 'win32',
});

if (res.error) {
  if (res.error.code === 'ENOENT') {
    console.error(
      'Error: `em++` was not found on PATH. Activate your Emscripten SDK (emsdk_env.bat / emsdk_env.sh) and retry.'
    );
  } else {
    console.error('Failed to invoke em++:', res.error.message);
  }
  process.exit(1);
}

if (res.status !== 0) {
  process.exit(res.status ?? 1);
}

const builtWasm = path.join(srcSharedDir, 'cloth.wasm');
const targetWasm = path.join(publicSharedDir, 'cloth.wasm');
if (fs.existsSync(builtWasm)) {
  if (fs.existsSync(targetWasm)) {
    fs.unlinkSync(targetWasm);
  }
  fs.renameSync(builtWasm, targetWasm);
}
