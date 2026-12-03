// Spatial hash counting sort, Blelloch exclusive prefix scan, and SoA particle reordering

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> simState: SimState;
@group(0) @binding(2) var<storage, read_write> kinematics: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> deform: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> csrMeta: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> scanParams: ScanParams;

@compute @workgroup_size(256)
fn clearCells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx == 0u) {
        atomicStore(&simState.oobFlag, 0u);
        atomicStore(&simState.edgeOverflow, 0u);
        simState.totalEdges = 0u;
        simState.newtonActive = 1u;
        simState.pcgActive = 1u;
        simState.lsActive = 0u;
        simState.lsAccepted = 0u;
        atomicStore(&csrMeta[params.offCellStart + params.totalCells], 0u);
    }
    if (idx < params.totalCells) {
        atomicStore(&csrMeta[params.offCellCount + idx], 0u);
    }
}

@compute @workgroup_size(256)
fn prepSubstepAndCountCells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles) {
        return;
    }
    let nPad = params.nPad;
    let margin: f32 = 1e-4;
    let pRaw = kinematics[i];
    let vRaw = kinematics[nPad + i];
    let foam = kinematics[3u * nPad + i].w;

    let px = clamp(pRaw.x, -params.boundsHalfX + margin, params.clampMaxPrevX);
    let py = clamp(pRaw.y, -params.boundsHalfY + margin, params.boundsHalfY - margin);
    let pz = clamp(pRaw.z, -params.boundsHalfZ + margin, params.boundsHalfZ - margin);

    let subDt = params.subDt;
    let xHx = px + subDt * vRaw.x;
    let xHy = py + subDt * vRaw.y + subDt * subDt * params.gravityY;
    let xHz = pz + subDt * vRaw.z;

    kinematics[4u * nPad + i] = vec4<f32>(px, py, pz, pRaw.w);
    kinematics[5u * nPad + i] = vec4<f32>(xHx, xHy, xHz, foam);

    deform[6u * nPad + i * 3u + 0u] = deform[i * 3u + 0u];
    deform[6u * nPad + i * 3u + 1u] = deform[i * 3u + 1u];
    deform[6u * nPad + i * 3u + 2u] = deform[i * 3u + 2u];

    let cell = coordToCell(vec3<f32>(px, py, pz), params);
    let cid = (cell.z * params.gridY + cell.y) * params.gridX + cell.x;

    atomicStore(&csrMeta[params.offParticleCell + i], cid);
    let slot = atomicAdd(&csrMeta[params.offCellCount + cid], 1u);
    atomicStore(&csrMeta[params.offSlotOffset + i], slot);
}

var<workgroup> wgScanTemp: array<u32, 512>;

@compute @workgroup_size(256)
fn blellochScanLocal(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let blockBase = wgid.x * 512u;
    let i0 = blockBase + 2u * tid;
    let i1 = i0 + 1u;

    wgScanTemp[2u * tid] = select(0u, atomicLoad(&csrMeta[scanParams.srcOffset + i0]), i0 < scanParams.count);
    wgScanTemp[2u * tid + 1u] = select(0u, atomicLoad(&csrMeta[scanParams.srcOffset + i1]), i1 < scanParams.count);

    var offset: u32 = 1u;
    for (var d: u32 = 256u; d > 0u; d = d >> 1u) {
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            wgScanTemp[bi] += wgScanTemp[ai];
        }
        offset = offset << 1u;
    }

    if (tid == 0u) {
        let total = wgScanTemp[511];
        atomicStore(&csrMeta[scanParams.sumOffset + wgid.x], total);
        if (scanParams.count <= 512u) {
            if (scanParams.writeTotalToDstEnd != 0u) {
                atomicStore(&csrMeta[scanParams.dstOffset + scanParams.count], total);
            }
            if (scanParams.pad0 != 0u) {
                simState.totalEdges = total;
                let clamped = min(total, params.maxEdges);
                simState.indirectX = max(1u, (clamped + 255u) / 256u);
                simState.indirectY = 1u;
                simState.indirectZ = 1u;
            }
        }
        wgScanTemp[511] = 0u;
    }

    for (var d: u32 = 1u; d < 512u; d = d << 1u) {
        offset = offset >> 1u;
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            let t = wgScanTemp[ai];
            wgScanTemp[ai] = wgScanTemp[bi];
            wgScanTemp[bi] += t;
        }
    }
    workgroupBarrier();

    if (i0 < scanParams.count) {
        atomicStore(&csrMeta[scanParams.dstOffset + i0], wgScanTemp[2u * tid]);
    }
    if (i1 < scanParams.count) {
        atomicStore(&csrMeta[scanParams.dstOffset + i1], wgScanTemp[2u * tid + 1u]);
    }
}

@compute @workgroup_size(256)
fn blellochScanBlocks(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let numBlocks = (scanParams.count + 511u) / 512u;
    let i0 = 2u * tid;
    let i1 = i0 + 1u;

    wgScanTemp[i0] = select(0u, atomicLoad(&csrMeta[scanParams.sumOffset + i0]), i0 < numBlocks);
    wgScanTemp[i1] = select(0u, atomicLoad(&csrMeta[scanParams.sumOffset + i1]), i1 < numBlocks);

    var offset: u32 = 1u;
    for (var d: u32 = 256u; d > 0u; d = d >> 1u) {
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            wgScanTemp[bi] += wgScanTemp[ai];
        }
        offset = offset << 1u;
    }

    if (tid == 0u) {
        let total = wgScanTemp[511];
        if (scanParams.writeTotalToDstEnd != 0u) {
            atomicStore(&csrMeta[scanParams.dstOffset + scanParams.count], total);
        }
        if (scanParams.pad0 != 0u) {
            simState.totalEdges = total;
            let clamped = min(total, params.maxEdges);
            simState.indirectX = max(1u, (clamped + 255u) / 256u);
            simState.indirectY = 1u;
            simState.indirectZ = 1u;
        }
        wgScanTemp[511] = 0u;
    }

    for (var d: u32 = 1u; d < 512u; d = d << 1u) {
        offset = offset >> 1u;
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            let t = wgScanTemp[ai];
            wgScanTemp[ai] = wgScanTemp[bi];
            wgScanTemp[bi] += t;
        }
    }
    workgroupBarrier();

    if (i0 < numBlocks) {
        atomicStore(&csrMeta[scanParams.sumOffset + i0], wgScanTemp[i0]);
    }
    if (i1 < numBlocks) {
        atomicStore(&csrMeta[scanParams.sumOffset + i1], wgScanTemp[i1]);
    }
}

@compute @workgroup_size(256)
fn blellochAddOffsets(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let tid = lid.x;
    let blockSum = atomicLoad(&csrMeta[scanParams.sumOffset + wgid.x]);
    let blockBase = wgid.x * 512u;
    let i0 = blockBase + 2u * tid;
    let i1 = i0 + 1u;

    if (i0 < scanParams.count) {
        let v0 = atomicLoad(&csrMeta[scanParams.dstOffset + i0]);
        atomicStore(&csrMeta[scanParams.dstOffset + i0], v0 + blockSum);
    }
    if (i1 < scanParams.count) {
        let v1 = atomicLoad(&csrMeta[scanParams.dstOffset + i1]);
        atomicStore(&csrMeta[scanParams.dstOffset + i1], v1 + blockSum);
    }
}

@compute @workgroup_size(256)
fn scatterSortedIndices(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numParticles) {
        return;
    }
    let cid = atomicLoad(&csrMeta[params.offParticleCell + i]);
    let slot = atomicLoad(&csrMeta[params.offSlotOffset + i]);
    let newIdx = atomicLoad(&csrMeta[params.offCellStart + cid]) + slot;
    atomicStore(&csrMeta[params.offSortedToOld + newIdx], i);
}

@compute @workgroup_size(256)
fn reorderParticles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let newIdx = gid.x;
    if (newIdx >= params.numParticles) {
        return;
    }
    let nPad = params.nPad;
    let oldIdx = atomicLoad(&csrMeta[params.offSortedToOld + newIdx]);
    let pJ = kinematics[4u * nPad + oldIdx];
    let xHF = kinematics[5u * nPad + oldIdx];

    let newtonPosX = min(pJ.x, params.newtonMaxX);
    kinematics[newIdx] = vec4<f32>(newtonPosX, pJ.y, pJ.z, pJ.w);
    kinematics[2u * nPad + newIdx] = vec4<f32>(pJ.x, pJ.y, pJ.z, params.restDensity);
    kinematics[3u * nPad + newIdx] = xHF;

    deform[newIdx * 3u + 0u] = deform[6u * nPad + oldIdx * 3u + 0u];
    deform[newIdx * 3u + 1u] = deform[6u * nPad + oldIdx * 3u + 1u];
    deform[newIdx * 3u + 2u] = deform[6u * nPad + oldIdx * 3u + 2u];
}
