// Brick-binned zero-atomic GPU compute volumetric splatting + fused 4x4x4 occupancy max-pool

struct SplatUniforms {
    boxMin: vec3<f32>,
    splatScale: f32,
    boxMax: vec3<f32>,
    restVolume: f32,
    volDims: vec3<u32>,
    numParticles: u32,
    occDims: vec3<u32>,
    nPad: u32,
    hbar: f32,
    isAdaptive: u32,
    numBricks: u32,
    maxBrickEntries: u32,
    offBrickStart: u32,
    offBrickCursor: u32,
    offScanSums: u32,
    pad0: u32,
};

struct SplatDesc {
    posW: vec4<f32>,  // xyz = center, w = weightScale
    m0G: vec4<f32>,   // xyz = row0(M), w = valG
    m1: vec4<f32>,    // xyz = row1(M)
    m2: vec4<f32>,    // xyz = row2(M)
    ext: vec4<f32>,   // xyz = tight world half-extents
};

const SPLAT_POLY6_NORM: f32 = 1.56668147106; // 315 / (64 * pi)

@group(0) @binding(0) var<uniform> uSplat: SplatUniforms;
@group(0) @binding(1) var<storage, read> kinematics: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> deform: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> splatDescs: array<SplatDesc>;
@group(0) @binding(4) var<storage, read_write> brickMeta: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> brickParticleIds: array<u32>;

@group(1) @binding(0) var volumeOutTex: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var occOutTex: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(256)
fn clearBrickCounts(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < uSplat.numBricks) {
        atomicStore(&brickMeta[gid.x], 0u);
    }
    if (gid.x == 0u) {
        atomicStore(&brickMeta[uSplat.offBrickStart + uSplat.numBricks], 0u);
    }
}

@compute @workgroup_size(256)
fn precomputeAndCountBricks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= uSplat.numParticles) {
        return;
    }

    let nPad = uSplat.nPad;
    let p = kinematics[i].xyz;
    let v = kinematics[nPad + i].xyz;
    let hRaw = select(uSplat.hbar, kinematics[nPad + i].w, uSplat.isAdaptive != 0u);
    let hi = hRaw * max(0.5, uSplat.splatScale);
    let invHi = 1.0 / hi;
    let foam = kinematics[3u * nPad + i].w;

    let F0 = deform[i * 3u + 0u].xyz;
    let F1 = deform[i * 3u + 1u].xyz;
    let F2 = deform[i * 3u + 2u].xyz;

    let invF0 = deform[3u * nPad + i * 3u + 0u].xyz;
    let invF1 = deform[3u * nPad + i * 3u + 1u].xyz;
    let invF2 = deform[3u * nPad + i * 3u + 2u].xyz;

    let ext = hi * vec3<f32>(length(F0), length(F1), length(F2));
    let m0 = invF0 * invHi;
    let m1 = invF1 * invHi;
    let m2 = invF2 * invHi;

    let detM = abs(
        m0.x * (m1.y * m2.z - m1.z * m2.y)
      - m0.y * (m1.x * m2.z - m1.z * m2.x)
      + m0.z * (m1.x * m2.y - m1.y * m2.x)
    );
    let weightScale = uSplat.restVolume * SPLAT_POLY6_NORM * detM;
    let valG = max(0.0, foam + 0.5 * length(v));

    splatDescs[i] = SplatDesc(
        vec4<f32>(p, weightScale),
        vec4<f32>(m0, valG),
        vec4<f32>(m1, 0.0),
        vec4<f32>(m2, 0.0),
        vec4<f32>(ext, 0.0)
    );

    let dGrid = (uSplat.boxMax - uSplat.boxMin) / vec3<f32>(uSplat.volDims);
    let invBrick = 1.0 / (4.0 * dGrid);
    let maxBrick = vec3<i32>(uSplat.occDims) - 1;

    let bMin = clamp(vec3<i32>(floor((p - ext - uSplat.boxMin) * invBrick)), vec3<i32>(0), maxBrick);
    let bMax = clamp(vec3<i32>(floor((p + ext - uSplat.boxMin) * invBrick)), vec3<i32>(0), maxBrick);

    let ox = uSplat.occDims.x;
    let oxy = ox * uSplat.occDims.y;

    for (var bz: i32 = bMin.z; bz <= bMax.z; bz = bz + 1) {
        let zOff = u32(bz) * oxy;
        for (var by: i32 = bMin.y; by <= bMax.y; by = by + 1) {
            let yOff = zOff + u32(by) * ox;
            for (var bx: i32 = bMin.x; bx <= bMax.x; bx = bx + 1) {
                atomicAdd(&brickMeta[yOff + u32(bx)], 1u);
            }
        }
    }
}

var<workgroup> wgScan: array<u32, 512>;

@compute @workgroup_size(256)
fn brickScanLocal(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let blockBase = wgid.x * 512u;
    let i0 = blockBase + 2u * tid;
    let i1 = i0 + 1u;

    wgScan[2u * tid] = select(0u, atomicLoad(&brickMeta[i0]), i0 < uSplat.numBricks);
    wgScan[2u * tid + 1u] = select(0u, atomicLoad(&brickMeta[i1]), i1 < uSplat.numBricks);

    var offset: u32 = 1u;
    for (var d: u32 = 256u; d > 0u; d = d >> 1u) {
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            wgScan[bi] += wgScan[ai];
        }
        offset = offset << 1u;
    }

    if (tid == 0u) {
        atomicStore(&brickMeta[uSplat.offScanSums + wgid.x], wgScan[511]);
        wgScan[511] = 0u;
    }

    for (var d: u32 = 1u; d < 512u; d = d << 1u) {
        offset = offset >> 1u;
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            let t = wgScan[ai];
            wgScan[ai] = wgScan[bi];
            wgScan[bi] += t;
        }
    }
    workgroupBarrier();

    if (i0 < uSplat.numBricks) {
        atomicStore(&brickMeta[uSplat.offBrickStart + i0], wgScan[2u * tid]);
        atomicStore(&brickMeta[uSplat.offBrickCursor + i0], wgScan[2u * tid]);
    }
    if (i1 < uSplat.numBricks) {
        atomicStore(&brickMeta[uSplat.offBrickStart + i1], wgScan[2u * tid + 1u]);
        atomicStore(&brickMeta[uSplat.offBrickCursor + i1], wgScan[2u * tid + 1u]);
    }
}

@compute @workgroup_size(256)
fn brickScanBlocks(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let numBlocks = (uSplat.numBricks + 511u) / 512u;
    let i0 = 2u * tid;
    let i1 = i0 + 1u;

    wgScan[i0] = select(0u, atomicLoad(&brickMeta[uSplat.offScanSums + i0]), i0 < numBlocks);
    wgScan[i1] = select(0u, atomicLoad(&brickMeta[uSplat.offScanSums + i1]), i1 < numBlocks);

    var offset: u32 = 1u;
    for (var d: u32 = 256u; d > 0u; d = d >> 1u) {
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            wgScan[bi] += wgScan[ai];
        }
        offset = offset << 1u;
    }

    if (tid == 0u) {
        atomicStore(&brickMeta[uSplat.offBrickStart + uSplat.numBricks], wgScan[511]);
        wgScan[511] = 0u;
    }

    for (var d: u32 = 1u; d < 512u; d = d << 1u) {
        offset = offset >> 1u;
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            let t = wgScan[ai];
            wgScan[ai] = wgScan[bi];
            wgScan[bi] += t;
        }
    }
    workgroupBarrier();

    if (i0 < numBlocks) {
        atomicStore(&brickMeta[uSplat.offScanSums + i0], wgScan[i0]);
    }
    if (i1 < numBlocks) {
        atomicStore(&brickMeta[uSplat.offScanSums + i1], wgScan[i1]);
    }
}

@compute @workgroup_size(256)
fn brickScanAddOffsets(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let blockSum = atomicLoad(&brickMeta[uSplat.offScanSums + wgid.x]);
    let blockBase = wgid.x * 512u;
    let i0 = blockBase + 2u * tid;
    let i1 = i0 + 1u;

    if (i0 < uSplat.numBricks) {
        let v0 = atomicLoad(&brickMeta[uSplat.offBrickStart + i0]) + blockSum;
        atomicStore(&brickMeta[uSplat.offBrickStart + i0], v0);
        atomicStore(&brickMeta[uSplat.offBrickCursor + i0], v0);
    }
    if (i1 < uSplat.numBricks) {
        let v1 = atomicLoad(&brickMeta[uSplat.offBrickStart + i1]) + blockSum;
        atomicStore(&brickMeta[uSplat.offBrickStart + i1], v1);
        atomicStore(&brickMeta[uSplat.offBrickCursor + i1], v1);
    }
}

@compute @workgroup_size(256)
fn fillBrickParticles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= uSplat.numParticles) {
        return;
    }

    let desc = splatDescs[i];
    let p = desc.posW.xyz;
    let ext = desc.ext.xyz;

    let dGrid = (uSplat.boxMax - uSplat.boxMin) / vec3<f32>(uSplat.volDims);
    let invBrick = 1.0 / (4.0 * dGrid);
    let maxBrick = vec3<i32>(uSplat.occDims) - 1;

    let bMin = clamp(vec3<i32>(floor((p - ext - uSplat.boxMin) * invBrick)), vec3<i32>(0), maxBrick);
    let bMax = clamp(vec3<i32>(floor((p + ext - uSplat.boxMin) * invBrick)), vec3<i32>(0), maxBrick);

    let ox = uSplat.occDims.x;
    let oxy = ox * uSplat.occDims.y;

    for (var bz: i32 = bMin.z; bz <= bMax.z; bz = bz + 1) {
        let zOff = u32(bz) * oxy;
        for (var by: i32 = bMin.y; by <= bMax.y; by = by + 1) {
            let yOff = zOff + u32(by) * ox;
            for (var bx: i32 = bMin.x; bx <= bMax.x; bx = bx + 1) {
                let slot = atomicAdd(&brickMeta[uSplat.offBrickCursor + yOff + u32(bx)], 1u);
                if (slot < uSplat.maxBrickEntries) {
                    brickParticleIds[slot] = i;
                }
            }
        }
    }
}

struct GatherDesc {
    posW: vec4<f32>,
    m0G: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
};

var<workgroup> wgDescs: array<GatherDesc, 64>;
var<workgroup> wgRho: array<f32, 64>;
var<workgroup> wgBrickBounds: vec2<u32>;

@compute @workgroup_size(4, 4, 4)
fn splatBrickGather(
    @builtin(workgroup_id) brickCoord: vec3<u32>,
    @builtin(local_invocation_id) localCoord: vec3<u32>,
    @builtin(local_invocation_index) tid: u32
) {
    if (tid == 0u) {
        let brickIdx = (brickCoord.z * uSplat.occDims.y + brickCoord.y) * uSplat.occDims.x + brickCoord.x;
        let s = atomicLoad(&brickMeta[uSplat.offBrickStart + brickIdx]);
        let e = min(atomicLoad(&brickMeta[uSplat.offBrickStart + brickIdx + 1u]), uSplat.maxBrickEntries);
        wgBrickBounds = vec2<u32>(s, e);
    }
    let bounds = workgroupUniformLoad(&wgBrickBounds);
    let bStart = bounds.x;
    let bEnd = bounds.y;

    let voxelCoord = brickCoord * 4u + localCoord;
    let inBounds = all(voxelCoord < uSplat.volDims);

    let dGrid = (uSplat.boxMax - uSplat.boxMin) / vec3<f32>(uSplat.volDims);
    let voxelPos = uSplat.boxMin + (vec3<f32>(voxelCoord) + 0.5) * dGrid;

    var rSum: f32 = 0.0;
    var gSum: f32 = 0.0;

    for (var base: u32 = bStart; base < bEnd; base = base + 64u) {
        let pSlot = base + tid;
        if (pSlot < bEnd) {
            let pid = brickParticleIds[pSlot];
            let sd = splatDescs[pid];
            wgDescs[tid] = GatherDesc(sd.posW, sd.m0G, sd.m1, sd.m2);
        }
        workgroupBarrier();

        let batchCount = min(64u, bEnd - base);
        if (inBounds) {
            for (var k: u32 = 0u; k < batchCount; k = k + 1u) {
                let d = voxelPos - wgDescs[k].posW.xyz;
                let q = vec3<f32>(
                    dot(wgDescs[k].m0G.xyz, d),
                    dot(wgDescs[k].m1.xyz, d),
                    dot(wgDescs[k].m2.xyz, d)
                );
                let q2 = dot(q, q);
                if (q2 < 1.0) {
                    let diff = 1.0 - q2;
                    let w = wgDescs[k].posW.w * diff * diff * diff;
                    rSum += w;
                    gSum += w * wgDescs[k].m0G.w;
                }
            }
        }
        workgroupBarrier();
    }

    if (inBounds) {
        textureStore(volumeOutTex, voxelCoord, vec4<f32>(rSum, gSum, 0.0, 0.0));
    }

    wgRho[tid] = select(0.0, rSum, inBounds);
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (tid < s) {
            wgRho[tid] = max(wgRho[tid], wgRho[tid + s]);
        }
    }
    if (tid == 0u) {
        textureStore(occOutTex, brickCoord, vec4<f32>(wgRho[0], 0.0, 0.0, 0.0));
    }
}
