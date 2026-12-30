// Shared constants, structs, buffer bindings, double-float helpers, and small dense math for Cloth WGSL.

const PI: f32 = 3.14159265359;

const ENERGY_INERTIA: u32  = 1u << 0u;
const ENERGY_GRAVITY: u32  = 1u << 1u;
const ENERGY_DBC: u32      = 1u << 2u;
const ENERGY_MEMBRANE: u32 = 1u << 3u;
const ENERGY_BENDING: u32  = 1u << 4u;
const ENERGY_WIND: u32     = 1u << 5u;
const ENERGY_BARRIER: u32  = 1u << 6u;
const ENERGY_FRICTION: u32 = 1u << 7u;

// vertVecBuf vec4<f32> slice indices (each slice has stride nPad):
const VV_POS: u32        = 0u;
const VV_PREV_POS: u32   = 1u;
const VV_TILDE_X: u32    = 2u;
const VV_VEL: u32        = 3u;
const VV_TRIAL_X: u32    = 4u;
const VV_GRAD: u32       = 5u;
const VV_SEARCH_DIR: u32 = 6u;
const VV_PCG_R: u32      = 7u;
const VV_PCG_Z: u32      = 8u;
const VV_PCG_P: u32      = 9u;
const VV_PCG_AP: u32     = 10u;
const VV_DIAG_A: u32     = 11u; // (Hxx, Hyy, Hzz, Hxy)
const VV_DIAG_B: u32     = 12u; // (Hxz, Hyz, 0, 0)
const VV_INV_DIAG_A: u32 = 13u; // (Mxx, Myy, Mzz, Mxy)
const VV_INV_DIAG_B: u32 = 14u; // (Mxz, Myz, 0, 0)
const VV_FRIC_T0: u32    = 15u; // (t0.xyz, normalForce)
const VV_FRIC_T1: u32    = 16u; // (t1.xyz, activeFlag)
const VV_FRIC_REF: u32   = 17u; // (refPos.xyz, 0)
const VV_SENS_RHS: u32   = 18u; // Sensitivity solve RHS / scratch
const VV_COUNT_SLICES: u32 = 19u;

const TRI_STRIDE: u32   = 56u; // 9 grad + 45 sym hess + 1 energy + 1 pad
const HINGE_STRIDE: u32 = 92u; // 12 grad + 78 sym hess + 1 energy + 1 pad
const EDGE_STRIDE: u32  = 28u; // 6 grad + 21 sym hess + 1 energy
const PAIR_STRIDE: u32  = 92u; // 12 grad + 78 sym hess + 1 energy + 1 type/flag

struct ClothSimParams {
    numVerts: u32,
    nPad: u32,
    numFaces: u32,
    numHinges: u32,

    numEdges: u32,
    numDBCs: u32,
    energyMask: u32,
    windType: u32,

    dt: f32,
    scale: f32,
    gravityY: f32,
    density: f32,

    thickness: f32,
    stretchStiff: f32,
    compressStiff: f32,
    bendStiff: f32,

    nuBending: f32,
    effectiveKBend: f32,
    newtonTol: f32,
    pcgTol: f32,

    maxNewtonIters: u32,
    maxPcgIters: u32,
    hasFloor: u32,
    cubeEnabled: u32,

    selfCollision: u32,
    hasFriction: u32,
    maxActivePairs: u32,
    wgVerts: u32,

    wgFaces: u32,
    wgHinges: u32,
    wgEdges: u32,
    maxWG: u32,

    floorY: f32,
    dHat: f32,
    selfDHat: f32,
    kappa: f32,

    muFriction: f32,
    epsVFriction: f32,
    invCellSize: f32,
    gridDim: u32,

    // Current wind vector (xyz) & elapsed time
    windX: f32,
    windY: f32,
    windZ: f32,
    elapsedTime: f32,

    // Cube collider
    cubeCenterX: f32,
    cubeCenterY: f32,
    cubeCenterZ: f32,
    cubeHalfX: f32,

    cubeHalfY: f32,
    cubeHalfZ: f32,
    offReduceVec4: u32, // vec4 offset inside vertVecBuf for WG reductions
    offTriCache: u32,   // f32 offset inside elemCacheBuf

    offHingeCache: u32,
    offEdgeCache: u32,
    // u32 offsets inside topoBuf
    offFaceIndices: u32,
    offHingeVerts: u32,

    offEdgeIndices: u32,
    offVertTriOffsets: u32,
    offVertTriItems: u32,
    offVertHingeOffsets: u32,

    offVertHingeItems: u32,
    offVertEdgeOffsets: u32,
    offVertEdgeItems: u32,
    offDbcMask: u32,

    // f32 offsets inside restBuf
    offRestPos4: u32,
    offNodalMass: u32,
    offNodalArea: u32,
    offDbcTargets4: u32,

    offFaceData: u32,
    offHingeData: u32,
    offInitVel4: u32,
    offEdgeRestLenSq: u32,
};

struct EvalMode {
    computeGrad: u32,
    computeHess: u32,
    projectPD: u32,
    isTrial: u32,       // 0 = VV_POS, 1 = VV_TRIAL_X
    energyTarget: u32,  // 0 = e0, 1 = eTrial
    guardKind: u32,     // 0 = always, 1 = newtonActive, 2 = lsActive, 3 = pcgActive
    pcgResetIter: u32,
    customScale: f32,   // if > 0 uses customScale instead of params.scale
};

struct SimState {
    newtonActive: u32,
    pcgActive: u32,
    lsActive: u32,
    allDBCsSatisfied: u32,

    newtonIter: u32,
    pcgIter: u32,
    lsSteps: u32,
    totalLsSteps: u32,

    lastPcgIters: u32,
    numActivePairs: u32,
    penetrationFlag: u32,
    dbcSatisfiedCount: u32,

    kDBC: f32,
    lsAlpha: f32,
    ccdAlpha: f32,
    maxDisp: f32,

    lastResidual: f32,
    r0Norm: f32,
    pcgAlpha: f32,
    pcgBeta: f32,

    e0: vec2<f32>,
    eTrial: vec2<f32>,
    rz: vec2<f32>,
    rzNew: vec2<f32>,
    pAp: vec2<f32>,
    rr: vec2<f32>,

    // 8 energy breakdown accumulators (df): 0=Inertia..7=Friction
    energyBreakdown: array<vec2<f32>, 8>,

    // Trailing per-vertex DBC satisfaction mask (0 or 1)
    dbcSatisfied: array<u32>,
};

@group(0) @binding(0) var<uniform> params: ClothSimParams;
@group(0) @binding(1) var<storage, read_write> simState: SimState;
@group(0) @binding(2) var<storage, read> topoBuf: array<u32>;
@group(0) @binding(3) var<storage, read> restBuf: array<f32>;
@group(0) @binding(4) var<storage, read_write> vertVecBuf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> elemCacheBuf: array<f32>;
@group(0) @binding(6) var<storage, read_write> contactU32Buf: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> contactF32Buf: array<f32>;

@group(1) @binding(0) var<uniform> mode: EvalMode;

// ---------------------------------------------------------------------------
// Dekker double-float (df) arithmetic for deterministic f32 reductions
// ---------------------------------------------------------------------------
fn dfFromF32(x: f32) -> vec2<f32> {
    return vec2<f32>(x, 0.0);
}

fn dfToF32(a: vec2<f32>) -> f32 {
    return a.x + a.y;
}

fn dfAdd(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = a.x + b.x;
    let v = s - a.x;
    let t = (b.x - v) + (a.x - (s - v)) + a.y + b.y;
    let hi = s + t;
    let lo = t - (hi - s);
    return vec2<f32>(hi, lo);
}

fn isGuardActive() -> bool {
    if (mode.guardKind == 1u) { return simState.newtonActive != 0u; }
    if (mode.guardKind == 2u) { return (simState.newtonActive != 0u) && (simState.lsActive != 0u); }
    if (mode.guardKind == 3u) { return (simState.newtonActive != 0u) && (simState.pcgActive != 0u); }
    return true;
}

fn activeScale() -> f32 {
    return select(params.scale, mode.customScale, mode.customScale > 0.0);
}

fn getPos(v: u32) -> vec3<f32> {
    let slice = select(VV_POS, VV_TRIAL_X, mode.isTrial != 0u);
    return vertVecBuf[slice * params.nPad + v].xyz;
}

fn getRestPos(v: u32) -> vec3<f32> {
    let b = params.offRestPos4 + v * 4u;
    return vec3<f32>(restBuf[b], restBuf[b + 1u], restBuf[b + 2u]);
}

fn skewMat(w: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(
        vec3<f32>(0.0,  w.z, -w.y),
        vec3<f32>(-w.z, 0.0,  w.x),
        vec3<f32>(w.y, -w.x,  0.0)
    );
}

fn outerMat3(a: vec3<f32>, b: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(a * b.x, a * b.y, a * b.z);
}

fn invert3x3Safe(m: mat3x3<f32>) -> mat3x3<f32> {
    // Columns are m[0], m[1], m[2]
    let c0 = cross(m[1], m[2]);
    let c1 = cross(m[2], m[0]);
    let c2 = cross(m[0], m[1]);
    let det = dot(m[0], c0);
    if (abs(det) < 1e-20) {
        return mat3x3<f32>(
            vec3<f32>(1.0 / max(m[0][0], 1e-8), 0.0, 0.0),
            vec3<f32>(0.0, 1.0 / max(m[1][1], 1e-8), 0.0),
            vec3<f32>(0.0, 0.0, 1.0 / max(m[2][2], 1e-8))
        );
    }
    let invDet = 1.0 / det;
    return transpose(mat3x3<f32>(c0 * invDet, c1 * invDet, c2 * invDet));
}

// Symmetric upper-triangle offset helper for N x N block matrix
fn symOffset(row: u32, col: u32, n: u32) -> u32 {
    let r = min(row, col);
    let c = max(row, col);
    return r * n - (r * (r - 1u)) / 2u + (c - r);
}

// ---------------------------------------------------------------------------
// IPC Barrier & Distance Helpers (shared by vertex, edge, and pair kernels)
// ---------------------------------------------------------------------------
fn barrierLinearVal(d: f32, dHat: f32) -> f32 {
    if (d <= 0.0) { return 1e30; }
    if (d >= dHat) { return 0.0; }
    let u = d - dHat;
    return -u * u * log(d / dHat);
}

fn barrierLinearDeriv(d: f32, dHat: f32) -> f32 {
    if (d >= dHat) { return 0.0; }
    let dd = max(d, 1e-9);
    let u = dd - dHat;
    return -2.0 * u * log(dd / dHat) - (u * u) / dd;
}

fn barrierLinearHess(d: f32, dHat: f32) -> f32 {
    if (d >= dHat) { return 0.0; }
    let dd = max(d, 1e-9);
    let u = dd - dHat;
    return -2.0 * log(dd / dHat) - (4.0 * u) / dd + (u * u) / (dd * dd);
}


struct BoxDist {
    dist: f32,
    normal: vec3<f32>,
    activeMask: vec3<f32>,
};

fn evalBoxDistance(p: vec3<f32>) -> BoxDist {
    var res: BoxDist;
    res.dist = 0.0;
    res.normal = vec3<f32>(0.0);
    res.activeMask = vec3<f32>(0.0);
    let c = vec3<f32>(params.cubeCenterX, params.cubeCenterY, params.cubeCenterZ);
    let r = vec3<f32>(params.cubeHalfX, params.cubeHalfY, params.cubeHalfZ);
    let delta = p - c;
    let q = abs(delta) - r;
    var w = vec3<f32>(0.0);
    var sgn = vec3<f32>(0.0);
    if (q.x > 0.0) { w.x = q.x; sgn.x = select(-1.0, 1.0, delta.x >= 0.0); res.activeMask.x = 1.0; }
    if (q.y > 0.0) { w.y = q.y; sgn.y = select(-1.0, 1.0, delta.y >= 0.0); res.activeMask.y = 1.0; }
    if (q.z > 0.0) { w.z = q.z; sgn.z = select(-1.0, 1.0, delta.z >= 0.0); res.activeMask.z = 1.0; }
    let dSq = dot(w, w);
    if (dSq <= 0.0) { return res; }
    res.dist = sqrt(dSq);
    res.normal = sgn * (w / res.dist);
    return res;
}

