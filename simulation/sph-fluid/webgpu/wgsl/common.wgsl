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

// 3x3 matrix stored as 3 rows (vec3<f32>)
struct Mat3 {
    r0: vec3<f32>,
    r1: vec3<f32>,
    r2: vec3<f32>,
};

struct Inv3Res {
    ok: bool,
    m: Mat3,
};

// Partial-pivoted Gauss-Jordan 3x3 inversion (matching ImplicitSPHSolver::invert3x3)
fn invert3x3Pivot(inM: Mat3, pivotTol: f32) -> Inv3Res {
    var a: array<array<f32, 3>, 3>;
    var out: array<array<f32, 3>, 3>;
    a[0][0] = inM.r0.x; a[0][1] = inM.r0.y; a[0][2] = inM.r0.z;
    a[1][0] = inM.r1.x; a[1][1] = inM.r1.y; a[1][2] = inM.r1.z;
    a[2][0] = inM.r2.x; a[2][1] = inM.r2.y; a[2][2] = inM.r2.z;

    out[0][0] = 1.0; out[0][1] = 0.0; out[0][2] = 0.0;
    out[1][0] = 0.0; out[1][1] = 1.0; out[1][2] = 0.0;
    out[2][0] = 0.0; out[2][1] = 0.0; out[2][2] = 1.0;

    for (var col: u32 = 0u; col < 3u; col = col + 1u) {
        var pivotRow = col;
        var maxVal = abs(a[col][col]);
        for (var r: u32 = col + 1u; r < 3u; r = r + 1u) {
            let v = abs(a[r][col]);
            if (v > maxVal) {
                maxVal = v;
                pivotRow = r;
            }
        }
        if (maxVal < pivotTol) {
            return Inv3Res(false, inM);
        }
        if (pivotRow != col) {
            for (var c: u32 = 0u; c < 3u; c = c + 1u) {
                let ta = a[col][c]; a[col][c] = a[pivotRow][c]; a[pivotRow][c] = ta;
                let to = out[col][c]; out[col][c] = out[pivotRow][c]; out[pivotRow][c] = to;
            }
        }
        let invP = 1.0 / a[col][col];
        for (var c: u32 = 0u; c < 3u; c = c + 1u) {
            a[col][c] *= invP;
            out[col][c] *= invP;
        }
        for (var r: u32 = 0u; r < 3u; r = r + 1u) {
            if (r == col) { continue; }
            let factor = a[r][col];
            if (factor == 0.0) { continue; }
            for (var c: u32 = 0u; c < 3u; c = c + 1u) {
                a[r][c] -= factor * a[col][c];
                out[r][c] -= factor * out[col][c];
            }
        }
    }

    let res = Mat3(
        vec3<f32>(out[0][0], out[0][1], out[0][2]),
        vec3<f32>(out[1][0], out[1][1], out[1][2]),
        vec3<f32>(out[2][0], out[2][1], out[2][2])
    );
    return Inv3Res(true, res);
}

// Analytical determinant-based 3x3 inversion for deformation gradients (matching VolumeSplatter.h)
fn invert3x3Analytic(m: Mat3) -> Inv3Res {
    let c00 = m.r1.y * m.r2.z - m.r1.z * m.r2.y;
    let c01 = m.r1.z * m.r2.x - m.r1.x * m.r2.z;
    let c02 = m.r1.x * m.r2.y - m.r1.y * m.r2.x;
    let det = m.r0.x * c00 + m.r0.y * c01 + m.r0.z * c02;
    if (abs(det) < 1e-6 || det != det) {
        return Inv3Res(false, m);
    }
    let invDet = 1.0 / det;
    let r0 = vec3<f32>(
        c00 * invDet,
        (m.r0.z * m.r2.y - m.r0.y * m.r2.z) * invDet,
        (m.r0.y * m.r1.z - m.r0.z * m.r1.y) * invDet
    );
    let r1 = vec3<f32>(
        c01 * invDet,
        (m.r0.x * m.r2.z - m.r0.z * m.r2.x) * invDet,
        (m.r0.z * m.r1.x - m.r0.x * m.r1.z) * invDet
    );
    let r2 = vec3<f32>(
        c02 * invDet,
        (m.r0.y * m.r2.x - m.r0.x * m.r2.y) * invDet,
        (m.r0.x * m.r1.y - m.r0.y * m.r1.x) * invDet
    );
    return Inv3Res(true, Mat3(r0, r1, r2));
}

struct Inv4Res {
    ok: bool,
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    r3: vec4<f32>,
};

// Partial-pivoted Gauss-Jordan 4x4 inversion (matching AdaptiveMLSSPHSolver::invert4x4)
fn invert4x4Pivot(inR0: vec4<f32>, inR1: vec4<f32>, inR2: vec4<f32>, inR3: vec4<f32>, pivotTol: f32) -> Inv4Res {
    var a: array<array<f32, 4>, 4>;
    var out: array<array<f32, 4>, 4>;
    a[0][0] = inR0.x; a[0][1] = inR0.y; a[0][2] = inR0.z; a[0][3] = inR0.w;
    a[1][0] = inR1.x; a[1][1] = inR1.y; a[1][2] = inR1.z; a[1][3] = inR1.w;
    a[2][0] = inR2.x; a[2][1] = inR2.y; a[2][2] = inR2.z; a[2][3] = inR2.w;
    a[3][0] = inR3.x; a[3][1] = inR3.y; a[3][2] = inR3.z; a[3][3] = inR3.w;

    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
        for (var c: u32 = 0u; c < 4u; c = c + 1u) {
            out[r][c] = select(0.0, 1.0, r == c);
        }
    }

    for (var col: u32 = 0u; col < 4u; col = col + 1u) {
        var pivotRow = col;
        var maxVal = abs(a[col][col]);
        for (var r: u32 = col + 1u; r < 4u; r = r + 1u) {
            let v = abs(a[r][col]);
            if (v > maxVal) {
                maxVal = v;
                pivotRow = r;
            }
        }
        if (maxVal < pivotTol) {
            return Inv4Res(false, inR0, inR1, inR2, inR3);
        }
        if (pivotRow != col) {
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                let ta = a[col][c]; a[col][c] = a[pivotRow][c]; a[pivotRow][c] = ta;
                let to = out[col][c]; out[col][c] = out[pivotRow][c]; out[pivotRow][c] = to;
            }
        }
        let invP = 1.0 / a[col][col];
        for (var c: u32 = 0u; c < 4u; c = c + 1u) {
            a[col][c] *= invP;
            out[col][c] *= invP;
        }
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            if (r == col) { continue; }
            let factor = a[r][col];
            if (factor == 0.0) { continue; }
            for (var c: u32 = 0u; c < 4u; c = c + 1u) {
                a[r][c] -= factor * a[col][c];
                out[r][c] -= factor * out[col][c];
            }
        }
    }

    return Inv4Res(
        true,
        vec4<f32>(out[0][0], out[0][1], out[0][2], out[0][3]),
        vec4<f32>(out[1][0], out[1][1], out[1][2], out[1][3]),
        vec4<f32>(out[2][0], out[2][1], out[2][2], out[2][3]),
        vec4<f32>(out[3][0], out[3][1], out[3][2], out[3][3])
    );
}

struct JacobiRes {
    evals: vec3<f32>,
    U: Mat3,
};

// 4-sweep cyclic Jacobi eigendecomposition of symmetric 3x3 matrix
fn jacobiEigenSym3x3(bDiag: vec3<f32>, bOff: vec3<f32>) -> JacobiRes {
    var A: array<array<f32, 3>, 3>;
    var V: array<array<f32, 3>, 3>;

    A[0][0] = bDiag.x; A[0][1] = bOff.x;  A[0][2] = bOff.y;
    A[1][0] = bOff.x;  A[1][1] = bDiag.y; A[1][2] = bOff.z;
    A[2][0] = bOff.y;  A[2][1] = bOff.z;  A[2][2] = bDiag.z;

    V[0][0] = 1.0; V[0][1] = 0.0; V[0][2] = 0.0;
    V[1][0] = 0.0; V[1][1] = 1.0; V[1][2] = 0.0;
    V[2][0] = 0.0; V[2][1] = 0.0; V[2][2] = 1.0;

    let pairP = array<u32, 3>(0u, 0u, 1u);
    let pairQ = array<u32, 3>(1u, 2u, 2u);

    for (var sweep: u32 = 0u; sweep < 4u; sweep = sweep + 1u) {
        for (var k: u32 = 0u; k < 3u; k = k + 1u) {
            let p = pairP[k];
            let q = pairQ[k];
            let apq = A[p][q];
            if (abs(apq) < 1e-8) { continue; }

            let tau = (A[q][q] - A[p][p]) / (2.0 * apq);
            var t: f32;
            if (tau >= 0.0) {
                t = 1.0 / (tau + sqrt(1.0 + tau * tau));
            } else {
                t = -1.0 / (-tau + sqrt(1.0 + tau * tau));
            }
            let c = 1.0 / sqrt(1.0 + t * t);
            let s = t * c;

            let app = A[p][p];
            let aqq = A[q][q];
            A[p][p] = app - t * apq;
            A[q][q] = aqq + t * apq;
            A[p][q] = 0.0;
            A[q][p] = 0.0;

            let r = 3u - p - q;
            let arp = A[r][p];
            let arq = A[r][q];
            A[r][p] = c * arp - s * arq;
            A[p][r] = A[r][p];
            A[r][q] = s * arp + c * arq;
            A[q][r] = A[r][q];

            for (var row: u32 = 0u; row < 3u; row = row + 1u) {
                let vrp = V[row][p];
                let vrq = V[row][q];
                V[row][p] = c * vrp - s * vrq;
                V[row][q] = s * vrp + c * vrq;
            }
        }
    }

    return JacobiRes(
        vec3<f32>(A[0][0], A[1][1], A[2][2]),
        Mat3(
            vec3<f32>(V[0][0], V[0][1], V[0][2]),
            vec3<f32>(V[1][0], V[1][1], V[1][2]),
            vec3<f32>(V[2][0], V[2][1], V[2][2])
        )
    );
}
