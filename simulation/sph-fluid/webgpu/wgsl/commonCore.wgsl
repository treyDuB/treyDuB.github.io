// Shared constants, structs, double-float reductions, wall barriers, and 3x3/4x4 matrix math

const PI: f32 = 3.14159265359;
const POLY6_NORM: f32 = 1.56668147106; // 315 / (64 * pi)

const ENGINE_IMPLICIT: u32 = 0u;
const ENGINE_FIXED_MLS: u32 = 1u;
const ENGINE_ADAPTIVE_MLS: u32 = 2u;

struct SimParams {
    numParticles: u32,
    nPad: u32,
    engineMode: u32,        // 0 = ImplicitSPH, 1 = Fixed-MLS, 2 = Adaptive-MLS
    kNeighbors: u32,

    subDt: f32,
    invDt: f32,
    spacing: f32,
    mass: f32,

    restVolume: f32,
    restDensity: f32,
    hbar: f32,
    hMin: f32,

    hMax: f32,
    kI: f32,
    viscosity: f32,
    gravityY: f32,

    boundsHalfX: f32,
    boundsHalfY: f32,
    boundsHalfZ: f32,
    rightBoundX: f32,

    volumeMaxX: f32,
    wallDHat: f32,
    wallKappa: f32,
    repDHat: f32,

    kRep: f32,
    deformRelaxation: f32,
    invCell: f32,
    maxEdges: u32,

    gridX: u32,
    gridY: u32,
    gridZ: u32,
    totalCells: u32,

    // Offsets into csrMetaBuf (in u32 elements)
    offAdjOffsets: u32,
    offDeg: u32,
    offCellCount: u32,
    offCellStart: u32,

    offParticleCell: u32,
    offSlotOffset: u32,
    offSortedToOld: u32,
    offScanSums: u32,

    // Step/dispatch flags
    computeGrad: u32,
    numWorkgroups: u32,
    maxWorkgroups: u32,
    splatScale: f32,

    // Mouse force parameters
    mouseOx: f32,
    mouseOy: f32,
    mouseOz: f32,
    mouseDx: f32,

    mouseDy: f32,
    mouseDz: f32,
    mouseVx: f32,
    mouseVy: f32,

    mouseVz: f32,
    newtonMaxX: f32,
    clampMaxPrevX: f32,
    pad1: u32,
};

struct ScanParams {
    count: u32,
    srcOffset: u32,
    dstOffset: u32,
    sumOffset: u32,
    writeTotalToDstEnd: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

struct SimState {
    oobFlag: atomic<u32>,
    edgeOverflow: atomic<u32>,
    totalEdges: u32,
    newtonActive: u32,

    pcgActive: u32,
    lsActive: u32,
    lsAccepted: u32,
    reduceSliceCount: u32,

    // Double-float (hi, lo) scalars for 48-bit accuracy in f32
    energy0: vec2<f32>,
    energyTrial: vec2<f32>,

    gDotP: vec2<f32>,
    rDotZ: vec2<f32>,

    gNorm2: vec2<f32>,
    pDotAp: vec2<f32>,

    newRDotZ: vec2<f32>,
    newRNorm2: vec2<f32>,

    alphaMax: f32,
    alpha: f32,
    maxStepInf: f32,
    pcgAlpha: f32,

    indirectX: u32,
    indirectY: u32,
    indirectZ: u32,
    pcgBeta: f32,
};

// Error-free TwoSum and double-float addition (Knuth/Dekker)
fn twoSum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    return vec2<f32>(s, e);
}

fn dfAdd(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = twoSum(a.x, b.x);
    let t = a.y + b.y + s.y;
    return twoSum(s.x, t);
}

fn dfFromF32(a: f32) -> vec2<f32> {
    return vec2<f32>(a, 0.0);
}

fn dfToF32(a: vec2<f32>) -> f32 {
    return a.x + a.y;
}

// Analytical wall kernel fraction matching WaveWallUtils.h
fn wallKernelFraction1D(d: f32, h: f32) -> f32 {
    if (d >= h) { return 0.0; }
    if (d <= 0.0) { return 0.5; }
    let s = d / h;
    if (s <= 0.5) {
        let s2 = s * s;
        let s3 = s2 * s;
        let s5 = s3 * s2;
        let s6 = s5 * s;
        return 0.5 - 1.4 * s + (8.0 / 3.0) * s3 - 4.8 * s5 + 3.2 * s6;
    }
    let t = 1.0 - s;
    let t5 = t * t * t * t * t;
    return 1.6 * t5 - (16.0 / 15.0) * (t5 * t);
}

fn computeAnalyticalWallDensity(p: vec3<f32>, minX: f32, maxX: f32, by: f32, bz: f32, h: f32, restDensity: f32) -> f32 {
    let fx = min(1.0, wallKernelFraction1D(p.x - minX, h) + wallKernelFraction1D(maxX - p.x, h));
    let fy = min(1.0, wallKernelFraction1D(p.y + by, h) + wallKernelFraction1D(by - p.y, h));
    let fz = min(1.0, wallKernelFraction1D(p.z + bz, h) + wallKernelFraction1D(bz - p.z, h));
    let wallFrac = 1.0 - (1.0 - fx) * (1.0 - fy) * (1.0 - fz);
    return restDensity * wallFrac;
}

struct WallBarrierRes {
    energy: f32,
    grad: f32,
    oob: u32,
};

fn evalWallBarrierAxis(x: f32, boundLow: f32, boundHigh: f32, wallDHat: f32, wallKappa: f32, computeGrad: bool) -> WallBarrierRes {
    var res = WallBarrierRes(0.0, 0.0, 0u);
    let dLow = x - boundLow;
    if (dLow <= 0.0) {
        res.oob = 1u;
        return res;
    }
    if (dLow < wallDHat) {
        let u = dLow - wallDHat;
        let logRatio = log(dLow / wallDHat);
        res.energy += -wallKappa * u * u * logRatio;
        if (computeGrad) {
            res.grad += -wallKappa * (2.0 * u * logRatio + (u * u) / dLow);
        }
    }

    let dHigh = boundHigh - x;
    if (dHigh <= 0.0) {
        res.oob = 1u;
        return res;
    }
    if (dHigh < wallDHat) {
        let u = dHigh - wallDHat;
        let logRatio = log(dHigh / wallDHat);
        res.energy += -wallKappa * u * u * logRatio;
        if (computeGrad) {
            res.grad -= -wallKappa * (2.0 * u * logRatio + (u * u) / dHigh);
        }
    }
    return res;
}

fn evalWallDiagAxis(x: f32, boundLow: f32, boundHigh: f32, wallDHat: f32, wallKappa: f32) -> f32 {
    var d: f32 = 0.0;
    let dLow = x - boundLow;
    if (dLow > 0.0 && dLow < wallDHat) {
        let u = wallDHat - dLow;
        d += wallKappa * (-2.0 * log(dLow / wallDHat) + (u * (wallDHat + 3.0 * dLow)) / (dLow * dLow));
    }
    let dHigh = boundHigh - x;
    if (dHigh > 0.0 && dHigh < wallDHat) {
        let u = wallDHat - dHigh;
        d += wallKappa * (-2.0 * log(dHigh / wallDHat) + (u * (wallDHat + 3.0 * dHigh)) / (dHigh * dHigh));
    }
    return d;
}

fn checkWallStepAsym(pos: f32, boundLow: f32, boundHigh: f32, pk: f32, alphaIn: f32) -> f32 {
    var alphaMax = alphaIn;
    if (pk < 0.0) {
        let dLow = pos - boundLow;
        if (dLow + pk <= 0.1 * dLow) {
            alphaMax = min(alphaMax, max(0.0, 0.9 * dLow / (-pk)));
        }
    } else if (pk > 0.0) {
        let dHigh = boundHigh - pos;
        if (dHigh - pk <= 0.1 * dHigh) {
            alphaMax = min(alphaMax, max(0.0, 0.9 * dHigh / pk));
        }
    }
    return alphaMax;
}

fn coordToCell(p: vec3<f32>, params: SimParams) -> vec3<u32> {
    let cx = u32(clamp(i32(floor((p.x + params.boundsHalfX) * params.invCell)), 0, i32(params.gridX) - 1));
    let cy = u32(clamp(i32(floor((p.y + params.boundsHalfY) * params.invCell)), 0, i32(params.gridY) - 1));
    let cz = u32(clamp(i32(floor((p.z + params.boundsHalfZ) * params.invCell)), 0, i32(params.gridZ) - 1));
    return vec3<u32>(cx, cy, cz);
}
